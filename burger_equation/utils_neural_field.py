"""Neural-field projected forward solver for Burgers' equation.

This module implements the NumPy-only forward part of the regularized
adjoint-free EDNN method. A small tanh network represents the full spatial
field, and each time step projects the semi-discrete Burgers RHS onto the
network Jacobian with Tikhonov regularization.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .utils_math import burgers_rhs, sensitivity_rhs
from .utils_solve import _validate_rollout_inputs


@dataclass(frozen=True)
class NeuralFieldConfig:
    """Configuration for the neural-field forward solver."""

    hidden_layers: tuple[int, ...] = (16, 16)
    seed: int = 7
    alpha: float = 1.0e-5
    initial_fit_alpha: float = 1.0e-4
    initial_fit_iterations: int = 80
    initial_fit_step: float = 1.0
    initial_weight_scale: float = 0.25
    normalize_inputs: bool = True


@dataclass(frozen=True)
class NeuralFieldFit:
    """Initial neural-field fit result."""

    weights: np.ndarray
    reconstruction: np.ndarray
    relative_error_history: np.ndarray


def layer_sizes(config: NeuralFieldConfig) -> tuple[int, ...]:
    """Return dense-layer sizes for a scalar-input scalar-output field."""
    # The network maps one coordinate x to one scalar value u(x).
    return (1, *config.hidden_layers, 1)


def parameter_count(config: NeuralFieldConfig) -> int:
    """Return the number of trainable scalar parameters."""
    sizes = layer_sizes(config)
    # Each dense layer contributes fan_out * fan_in weights plus fan_out biases.
    return sum((sizes[i] + 1) * sizes[i + 1] for i in range(len(sizes) - 1))


def initialize_weights(config: NeuralFieldConfig) -> np.ndarray:
    """Initialize packed neural-field parameters."""
    rng = np.random.default_rng(config.seed)
    pieces: list[np.ndarray] = []
    sizes = layer_sizes(config)
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        # Scale by fan-in so the initial tanh activations are not immediately saturated.
        scale = config.initial_weight_scale / np.sqrt(fan_in)
        # Store every matrix and bias in one vector so least-squares updates are easy.
        pieces.append(rng.normal(0.0, scale, size=(fan_out, fan_in)).ravel())
        pieces.append(np.zeros(fan_out, dtype=float))
    return np.concatenate(pieces)


def unpack_weights(
                   weights: np.ndarray,
                   config: NeuralFieldConfig,
                   ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert a packed parameter vector into dense weight and bias arrays."""
    layers = []
    offset = 0
    sizes = layer_sizes(config)
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        # Slices are views into the packed vector, shaped back into layer tensors.
        weight_size = fan_out * fan_in
        matrix = weights[offset: offset + weight_size].reshape(fan_out, fan_in)
        offset += weight_size
        bias = weights[offset: offset + fan_out]
        offset += fan_out
        layers.append((matrix, bias))

    if offset != len(weights):
        raise ValueError("packed weights have the wrong length for config")
    return layers


def normalize_grid(x: np.ndarray, config: NeuralFieldConfig) -> np.ndarray:
    """Return network inputs as a two-dimensional array."""
    # Dense-layer code expects samples in rows, so return shape (n_points, 1).
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional grid")
    if not config.normalize_inputs:
        return x[:, None]
    span = float(x[-1] - x[0])
    if span <= 0.0:
        raise ValueError("x must have positive length")
    # Mapping to [-1, 1] keeps tanh inputs in a numerically friendly range.
    return (2.0 * (x - x[0]) / span - 1.0)[:, None]


def neural_field_forward(
                         x: np.ndarray,
                         weights: np.ndarray,
                         config: NeuralFieldConfig,
                         enforce_boundary: bool = True,
                         ) -> np.ndarray:
    """Evaluate the neural field at grid points."""
    activations = normalize_grid(x, config)
    layers = unpack_weights(weights, config)
    for layer_index, (matrix, bias) in enumerate(layers):
        # Vectorized dense layer over all grid points.
        z = activations @ matrix.T + bias
        if layer_index == len(layers) - 1:
            # The output layer is linear because u can have either sign.
            activations = z
        else:
            activations = np.tanh(z)

    state = activations[:, 0].copy()
    if enforce_boundary:
        # Boundary values are constrained by the PDE, not learned freely.
        state[0] = 0.0
        state[-1] = 0.0
    return state


def neural_field_jacobian(
                          x: np.ndarray,
                          weights: np.ndarray,
                          config: NeuralFieldConfig,
                          enforce_boundary: bool = True,
                          ) -> np.ndarray:
    """Return J = du(X; W) / dW for the packed neural-field weights."""
    inputs = normalize_grid(x, config)
    layers = unpack_weights(weights, config)
    param_total = len(weights)
    jacobian = np.empty((len(x), param_total), dtype=float)

    for sample_index, sample in enumerate(inputs):
        # Keep activations from the forward pass; backprop reuses them.
        activations = [sample]
        current = sample
        for layer_index, (matrix, bias) in enumerate(layers):
            z = matrix @ current + bias
            current = z if layer_index == len(layers) - 1 else np.tanh(z)
            activations.append(current)

        row = np.empty(param_total, dtype=float)
        # Scalar output means the seed derivative du/du_output is one.
        delta = np.ones(1, dtype=float)
        layer_grads: list[tuple[np.ndarray, np.ndarray]] = []

        for layer_index in range(len(layers) - 1, -1, -1):
            previous_activation = activations[layer_index]
            # Gradient of the layer output with respect to W and b.
            layer_grads.append(
                (np.outer(delta, previous_activation), delta.copy())
            )
            if layer_index > 0:
                # Propagate through the previous tanh nonlinearity.
                matrix = layers[layer_index][0]
                delta = matrix.T @ delta
                tanh_value = activations[layer_index]
                delta = delta * (1.0 - tanh_value * tanh_value)

        layer_grads.reverse()
        offset = 0
        for weight_grad, bias_grad in layer_grads:
            # Pack gradients in the same order used by initialize/unpack.
            weight_size = weight_grad.size
            row[offset: offset + weight_size] = weight_grad.ravel()
            offset += weight_size
            bias_size = bias_grad.size
            row[offset: offset + bias_size] = bias_grad
            offset += bias_size
        jacobian[sample_index] = row

    if enforce_boundary:
        # Since boundary outputs are clamped to zero, their derivatives are zero too.
        jacobian[0, :] = 0.0
        jacobian[-1, :] = 0.0
    return jacobian


def _regularized_lstsq(
                       matrix: np.ndarray,
                       rhs: np.ndarray,
                       alpha: float,
                       ) -> np.ndarray:
    # Solve min_x ||matrix*x - rhs||^2 / 2 + alpha*||x||^2 / 2.
    lhs = _regularized_normal_matrix(matrix, alpha)
    return np.linalg.solve(lhs, matrix.T @ rhs)


def _regularized_normal_matrix(matrix: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        raise ValueError("regularization alpha must be positive")
    # Tikhonov regularization stabilizes projection when J has small singular values.
    lhs = matrix.T @ matrix
    lhs.flat[:: lhs.shape[0] + 1] += alpha
    return lhs


def relative_l2_error(candidate: np.ndarray, reference: np.ndarray) -> float:
    """Return the relative Euclidean error with a zero-reference guard."""
    denominator = float(np.linalg.norm(reference))
    if denominator == 0.0:
        return float(np.linalg.norm(candidate - reference))
    return float(np.linalg.norm(candidate - reference) / denominator)


def fit_initial_neural_field(
                             x: np.ndarray,
                             target: np.ndarray,
                             config: NeuralFieldConfig | None = None,
                             progress_callback: Callable[[str, int, int], None] | None = None,
                             ) -> NeuralFieldFit:
    """Fit the neural field to an initial condition by regularized Gauss-Newton."""
    config = config or NeuralFieldConfig()
    if target.shape != x.shape:
        raise ValueError("target and x must have the same shape")

    weights = initialize_weights(config)
    target = target.copy()
    # The fitted target must honor the same boundary convention as the PDE solve.
    target[0] = 0.0
    target[-1] = 0.0
    errors: list[float] = []

    for _ in range(config.initial_fit_iterations):
        reconstruction = neural_field_forward(x, weights, config)
        errors.append(relative_l2_error(reconstruction, target))
        jacobian = neural_field_jacobian(x, weights, config)
        # Gauss-Newton update projects the current fitting residual through J.
        delta = _regularized_lstsq(
            jacobian,
            target - reconstruction,
            config.initial_fit_alpha,
        )
        weights = weights + config.initial_fit_step * delta
        if progress_callback is not None:
            progress_callback(
                "EDNN initial fit",
                len(errors),
                config.initial_fit_iterations,
            )

    reconstruction = neural_field_forward(x, weights, config)
    errors.append(relative_l2_error(reconstruction, target))
    return NeuralFieldFit(
        weights=weights,
        reconstruction=reconstruction,
        relative_error_history=np.array(errors),
    )


def solve_neural_field_forward(
                               initial_state: np.ndarray,
                               x: np.ndarray,
                               theta: float,
                               nu: float,
                               d1: np.ndarray,
                               d2: np.ndarray,
                               final_time: float,
                               dt: float,
                               snapshots: int,
                               config: NeuralFieldConfig | None = None,
                               progress_callback: Callable[[str, int, int], None] | None = None,
                               ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Evolve Burgers' equation by projected neural-field weight dynamics."""
    config = config or NeuralFieldConfig()
    if initial_state.shape != x.shape:
        raise ValueError("initial_state and x must have the same shape")

    total_steps = _validate_rollout_inputs(final_time, dt, snapshots)
    # Use the same integer snapshot schedule as the RK4 solver for direct comparison.
    snapshot_steps = np.linspace(0, total_steps, snapshots, dtype=int)
    times = snapshot_steps * dt
    history = np.empty((snapshots, len(initial_state)), dtype=float)

    fit = fit_initial_neural_field(
        x,
        initial_state,
        config,
        progress_callback=progress_callback,
    )
    # The EDNN state is stored in weights; history stores the induced field values.
    weights = fit.weights.copy()
    state = fit.reconstruction.copy()
    history[0] = state
    snapshot_index = 0
    gamma_norms = np.empty(total_steps, dtype=float)
    projection_errors = np.empty(total_steps, dtype=float)

    for step in range(1, total_steps + 1):
        state = neural_field_forward(x, weights, config)
        rhs = burgers_rhs(state, theta, nu, d1, d2)
        # Recompute J at the current weights because the tangent space changes.
        jacobian = neural_field_jacobian(x, weights, config)
        # gamma is the projected weight velocity whose induced field motion approximates RHS.
        gamma = _regularized_lstsq(jacobian, rhs, config.alpha)
        projected_rhs = jacobian @ gamma
        weights = weights + dt * gamma

        gamma_norms[step - 1] = float(np.linalg.norm(gamma))
        projection_errors[step - 1] = relative_l2_error(projected_rhs, rhs)
        if progress_callback is not None:
            progress_callback("EDNN forward solve", step, total_steps)

        # Store only requested snapshots; intermediate weights keep evolving every step.
        next_snapshot = snapshot_index + 1
        if next_snapshot < snapshots and step == snapshot_steps[next_snapshot]:
            snapshot_index += 1
            history[snapshot_index] = neural_field_forward(x, weights, config)

    metadata = {
        "config": config,
        "weights": weights,
        "initial_fit": fit,
        "parameter_count": parameter_count(config),
        "gamma_norms": gamma_norms,
        "projection_errors": projection_errors,
        "method": "regularized_projected_neural_field_forward",
    }
    return times, history, metadata


def solve_neural_field_forward_sensitivity(
                                           initial_state: np.ndarray,
                                           x: np.ndarray,
                                           theta: float,
                                           nu: float,
                                           d1: np.ndarray,
                                           d2: np.ndarray,
                                           final_time: float,
                                           dt: float,
                                           snapshots: int,
                                           config: NeuralFieldConfig | None = None,
                                           progress_callback: Callable[[str, int, int], None] | None = None,
                                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Evolve projected neural-field state and scalar theta sensitivity."""
    config = config or NeuralFieldConfig()
    if initial_state.shape != x.shape:
        raise ValueError("initial_state and x must have the same shape")

    total_steps = _validate_rollout_inputs(final_time, dt, snapshots)
    # State and sensitivity histories share the same snapshot times.
    snapshot_steps = np.linspace(0, total_steps, snapshots, dtype=int)
    times = snapshot_steps * dt
    history = np.empty((snapshots, len(initial_state)), dtype=float)
    sensitivity_history = np.empty_like(history)

    fit = fit_initial_neural_field(
        x,
        initial_state,
        config,
        progress_callback=progress_callback,
    )
    weights = fit.weights.copy()
    state = fit.reconstruction.copy()
    # Initial condition does not depend on theta, so du0/dtheta starts at zero.
    sensitivity = np.zeros_like(initial_state)
    history[0] = state
    sensitivity_history[0] = sensitivity
    snapshot_index = 0
    gamma_norms = np.empty(total_steps, dtype=float)
    sensitivity_rate_norms = np.empty(total_steps, dtype=float)
    projection_errors = np.empty(total_steps, dtype=float)
    sensitivity_projection_errors = np.empty(total_steps, dtype=float)

    for step in range(1, total_steps + 1):
        state = neural_field_forward(x, weights, config)
        # Projection must use the current J_n, not a stale basis from an earlier step.
        jacobian = neural_field_jacobian(x, weights, config)
        # The same regularized normal matrix projects both state and sensitivity rates.
        lhs = _regularized_normal_matrix(jacobian, config.alpha)

        rhs = burgers_rhs(state, theta, nu, d1, d2)
        gamma = np.linalg.solve(lhs, jacobian.T @ rhs)
        projected_rhs = jacobian @ gamma

        # Full semi-discrete sensitivity RHS before projection into range(J_n).
        sensitivity_increment = sensitivity_rhs(
            state,
            sensitivity,
            theta,
            nu,
            d1,
            d2,
        )
        # q is not the sensitivity state; it is only the current projected rate coordinate.
        q = np.linalg.solve(lhs, jacobian.T @ sensitivity_increment)
        projected_sensitivity_increment = jacobian @ q

        # Evolve weights and carry only S_n forward as the sensitivity state.
        weights = weights + dt * gamma
        sensitivity = sensitivity + dt * projected_sensitivity_increment
        # The boundary state is clamped by neural_field_forward; sensitivity is clamped here.
        sensitivity[0] = 0.0
        sensitivity[-1] = 0.0

        gamma_norms[step - 1] = float(np.linalg.norm(gamma))
        sensitivity_rate_norms[step - 1] = float(np.linalg.norm(q))
        projection_errors[step - 1] = relative_l2_error(projected_rhs, rhs)
        sensitivity_projection_errors[step - 1] = relative_l2_error(
            projected_sensitivity_increment,
            sensitivity_increment,
        )
        if progress_callback is not None:
            progress_callback("EDNN forward sensitivity solve", step, total_steps)

        # Save field and sensitivity snapshots on the shared integer time grid.
        next_snapshot = snapshot_index + 1
        if next_snapshot < snapshots and step == snapshot_steps[next_snapshot]:
            snapshot_index += 1
            history[snapshot_index] = neural_field_forward(x, weights, config)
            sensitivity_history[snapshot_index] = sensitivity

    metadata = {
        "config": config,
        "weights": weights,
        "initial_fit": fit,
        "parameter_count": parameter_count(config),
        "gamma_norms": gamma_norms,
        "sensitivity_rate_norms": sensitivity_rate_norms,
        "projection_errors": projection_errors,
        "sensitivity_projection_errors": sensitivity_projection_errors,
        "method": "regularized_projected_neural_field_forward_sensitivity",
        "sensitivity_parameter": "theta",
    }
    return times, history, sensitivity_history, metadata
