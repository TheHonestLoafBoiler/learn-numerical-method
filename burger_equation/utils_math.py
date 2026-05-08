"""Numerical math utilities for Burgers' equation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def burgers_rhs(
               u: np.ndarray,
               theta: float,
               nu: float,
               d1: np.ndarray,
               d2: np.ndarray,
               ) -> np.ndarray:
    # Matrix-vector products apply the finite-difference derivative operators.
    ux = d1 @ u
    # Semi-discrete Burgers equation: u_t = -theta * u * u_x + nu * u_xx.
    rhs = -theta * u * ux + nu * (d2 @ u)
    # Boundary values are constrained by homogeneous Dirichlet conditions.
    rhs[0] = 0.0
    rhs[-1] = 0.0
    return rhs


def rk4_update(
              state: np.ndarray,
              rhs: Callable[[np.ndarray], np.ndarray],
              dt: float,
              ) -> np.ndarray:
    # Classical fourth-order Runge-Kutta stages for a single time step.
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    # Weighted stage average gives the fourth-order update.
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def sensitivity_rhs(
                   u: np.ndarray,
                   s: np.ndarray,
                   theta: float,
                   nu: float,
                   d1: np.ndarray,
                   d2: np.ndarray,
                   ) -> np.ndarray:
    # Sensitivity equation needs both state derivatives and sensitivity derivatives.
    ux = d1 @ u
    sx = d1 @ s
    sxx = d2 @ s
    # Differentiate u_t = -theta*u*u_x + nu*u_xx with respect to theta.
    rhs = -u * ux - theta * (s * ux + u * sx) + nu * sxx
    # Since u is pinned to zero at the boundary, du/dtheta is pinned there too.
    rhs[0] = 0.0
    rhs[-1] = 0.0
    return rhs


def final_time_gauss_newton_update(
                                  solution: np.ndarray,
                                  data: np.ndarray,
                                  sensitivity: np.ndarray,
                                  dx: float,
                                  ) -> tuple[float, float]:
    # Final-time residual is the mismatch between model and synthetic data.
    residual = solution[-1] - data[-1]
    # dx turns the vector dot product into a grid-integral approximation.
    objective = 0.5 * dx * float(np.dot(residual, residual))
    # Scalar Gauss-Newton step for minimizing the final-time objective in theta.
    numerator = dx * float(np.dot(residual, sensitivity[-1]))
    denominator = dx * float(np.dot(sensitivity[-1], sensitivity[-1]))
    if denominator == 0.0:
        raise ValueError("sensitivity is zero; cannot compute update")
    return -numerator / denominator, objective
