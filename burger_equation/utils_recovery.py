"""Shared scalar parameter recovery utilities for Burgers' equation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .utils_neural_field import NeuralFieldConfig, solve_neural_field_forward_sensitivity
from .utils_solve import solve_forward_sensitivity

# Backends may either return the raw solver tuple or an already-normalized result dict.
ForwardSensitivityBackend = Callable[..., dict[str, Any] | tuple[Any, ...]]


def final_time_theta_update(
                            solution: np.ndarray,
                            data: np.ndarray,
                            sensitivity: np.ndarray,
                            dx: float,
                            recovery_lambda: float = 0.0,
                            ) -> tuple[float, float]:
    """Return scalar Gauss-Newton update and final-time objective."""
    if recovery_lambda < 0.0:
        raise ValueError("recovery_lambda must be nonnegative")

    # Match the original RK4 recovery convention: model minus data.
    residual = solution[-1] - data[-1]
    # Approximate the spatial L2 objective with a uniform-grid quadrature weight.
    objective = 0.5 * dx * float(np.dot(residual, residual))
    # Linearized final-time map: u_T(theta + delta) ~= u_T + S_T * delta.
    numerator = dx * float(np.dot(residual, sensitivity[-1]))
    denominator = dx * float(np.dot(sensitivity[-1], sensitivity[-1]))
    # Optional Tikhonov term damps the scalar parameter update.
    denominator += recovery_lambda
    if denominator == 0.0:
        raise ValueError("sensitivity is zero; cannot compute update")
    return -numerator / denominator, objective


def normalize_forward_sensitivity_result(result: dict[str, Any] | tuple[Any, ...]) -> dict[str, Any]:
    """Normalize RK4 and EDNN backend returns to a shared dictionary shape."""
    if isinstance(result, dict):
        # Dict-producing backends must expose the canonical fields used by recovery.
        required = {"times", "solution", "sensitivity"}
        missing = required.difference(result)
        if missing:
            raise ValueError(f"backend result is missing keys: {sorted(missing)}")
        return {
            "times": result["times"],
            "solution": result["solution"],
            "sensitivity": result["sensitivity"],
            "metadata": result.get("metadata", {}),
        }

    if len(result) == 3:
        # RK4-style tuple: no metadata, just the numerical histories.
        times, solution, sensitivity = result
        metadata: dict[str, Any] = {}
    elif len(result) == 4:
        # EDNN-style tuple: fourth element carries projection diagnostics.
        times, solution, sensitivity, metadata = result
    else:
        raise ValueError("backend result must have 3 or 4 tuple entries")

    return {
        "times": times,
        "solution": solution,
        "sensitivity": sensitivity,
        "metadata": metadata,
    }


def rk4_forward_sensitivity_backend(
                                    initial_state: np.ndarray,
                                    theta: float,
                                    nu: float,
                                    d1: np.ndarray,
                                    d2: np.ndarray,
                                    final_time: float,
                                    dt: float,
                                    snapshots: int,
                                    **_: Any,
                                    ) -> dict[str, Any]:
    """Backend adapter for the RK4 forward-sensitivity solver."""
    # Adapt the existing RK4 API to the shared recovery backend contract.
    times, solution, sensitivity = solve_forward_sensitivity(
        initial_state,
        theta,
        nu,
        d1,
        d2,
        final_time,
        dt,
        snapshots,
    )
    return {
        "times": times,
        "solution": solution,
        "sensitivity": sensitivity,
        "metadata": {"backend": "rk4"},
    }


def ednn_forward_sensitivity_backend(
                                     initial_state: np.ndarray,
                                     theta: float,
                                     nu: float,
                                     d1: np.ndarray,
                                     d2: np.ndarray,
                                     final_time: float,
                                     dt: float,
                                     snapshots: int,
                                     *,
                                     x: np.ndarray,
                                     config: NeuralFieldConfig,
                                     progress_callback: Callable[[str, int, int], None] | None = None,
                                     **_: Any,
                                     ) -> dict[str, Any]:
    """Backend adapter for the projected neural-field forward-sensitivity solver."""
    # EDNN additionally needs grid locations and a neural-field configuration.
    times, solution, sensitivity, metadata = solve_neural_field_forward_sensitivity(
        initial_state,
        x,
        theta,
        nu,
        d1,
        d2,
        final_time,
        dt,
        snapshots,
        config,
        progress_callback=progress_callback,
    )
    return {
        "times": times,
        "solution": solution,
        "sensitivity": sensitivity,
        "metadata": metadata,
    }


def recover_theta_from_final_time_data(
                                       forward_sensitivity_solver: ForwardSensitivityBackend,
                                       initial_state: np.ndarray,
                                       theta_guess: float,
                                       nu: float,
                                       d1: np.ndarray,
                                       d2: np.ndarray,
                                       data: np.ndarray,
                                       dx: float,
                                       final_time: float,
                                       dt: float,
                                       snapshots: int,
                                       iterations: int,
                                       *,
                                       recovery_lambda: float = 0.0,
                                       backend_name: str = "forward_sensitivity_backend",
                                       backend_kwargs: dict[str, Any] | None = None,
                                       progress_callback: Callable[[str, int, int], None] | None = None,
                                       ) -> dict[str, Any]:
    """Recover scalar theta using a pluggable forward-sensitivity backend."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    # Copy backend kwargs so callers do not see accidental mutation.
    backend_kwargs = dict(backend_kwargs or {})
    theta = float(theta_guess)
    theta_history = [theta]
    objective_history: list[float] = []
    backend_metadata: list[dict[str, Any]] = []

    normalized: dict[str, Any] | None = None
    for iteration in range(iterations):
        # Backend supplies the trajectory and sensitivity at the current theta.
        normalized = normalize_forward_sensitivity_result(
            forward_sensitivity_solver(
                initial_state,
                theta,
                nu,
                d1,
                d2,
                final_time,
                dt,
                snapshots,
                **backend_kwargs,
            )
        )
        # The recovery loop is backend-agnostic after normalization.
        delta_theta, objective = final_time_theta_update(
            normalized["solution"],
            data,
            normalized["sensitivity"],
            dx,
            recovery_lambda,
        )
        theta += delta_theta
        theta_history.append(theta)
        objective_history.append(objective)
        backend_metadata.append(normalized["metadata"])
        if progress_callback is not None:
            progress_callback("theta recovery", iteration + 1, iterations)

    # Re-solve at the final theta so saved solution/sensitivity match theta_recovered.
    normalized = normalize_forward_sensitivity_result(
        forward_sensitivity_solver(
            initial_state,
            theta,
            nu,
            d1,
            d2,
            final_time,
            dt,
            snapshots,
            **backend_kwargs,
        )
    )
    _, final_objective = final_time_theta_update(
        normalized["solution"],
        data,
        normalized["sensitivity"],
        dx,
        recovery_lambda,
    )
    objective_history.append(final_objective)
    backend_metadata.append(normalized["metadata"])

    # Return arrays for histories so notebooks can plot directly.
    return {
        "backend_name": backend_name,
        "theta_history": np.array(theta_history),
        "objective_history": np.array(objective_history),
        "times": normalized["times"],
        "solution": normalized["solution"],
        "sensitivity": normalized["sensitivity"],
        "backend_metadata": backend_metadata,
        "theta_initial": float(theta_guess),
        "theta_recovered": theta,
        "nu": nu,
        "dt": dt,
        "recovery_lambda": recovery_lambda,
    }
