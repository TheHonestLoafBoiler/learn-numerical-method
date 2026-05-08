"""Small 1D finite-difference operators on uniform Dirichlet grids."""

from __future__ import annotations

import numpy as np


def uniform_grid(n: int, length: float) -> np.ndarray:
    """Return a uniform 1D grid including both endpoints."""
    # The derivative matrices below assume at least one interior point.
    if n < 3:
        raise ValueError("n must be at least 3 so there is an interior point")
    if length <= 0.0:
        raise ValueError("length must be positive")

    # Including both endpoints makes Dirichlet boundary values explicit entries.
    return np.linspace(0.0, length, n)


def _grid_spacing(x: np.ndarray) -> float:
    # The stencil coefficients are only valid for a one-dimensional uniform grid.
    if x.ndim != 1:
        raise ValueError("x must be a 1D grid")
    if len(x) < 3:
        raise ValueError("x must contain at least 3 points")

    spacings = np.diff(x)
    if not np.allclose(spacings, spacings[0]):
        raise ValueError("x must be uniformly spaced")

    # All spacings are equal, so the first spacing represents the whole grid.
    return float(spacings[0])


def first_derivative_dirichlet(x: np.ndarray) -> np.ndarray:
    """Return the dense first-derivative matrix for a uniform grid.

    The grid includes both endpoints. Boundary rows are zero because homogeneous
    Dirichlet boundary values are constrained separately.
    """
    dx = _grid_spacing(x)
    n = len(x)
    d1 = np.zeros((n, n), dtype=float)

    # Centered difference on interior rows: u_x[i] ~= (u[i+1] - u[i-1]) / 2dx.
    for i in range(1, n - 1):
        d1[i, i - 1] = -1.0 / (2.0 * dx)
        d1[i, i + 1] = 1.0 / (2.0 * dx)

    return d1


def second_derivative_dirichlet(x: np.ndarray) -> np.ndarray:
    """Return the dense second-derivative matrix for a uniform grid.

    Interior rows use the centered three-point stencil. Boundary rows are zero
    because the endpoint values are pinned by the homogeneous Dirichlet condition.
    """
    dx = _grid_spacing(x)
    n = len(x)
    d2 = np.zeros((n, n), dtype=float)

    # Three-point centered stencil on interior rows: (u[i-1] - 2u[i] + u[i+1]) / dx^2.
    for i in range(1, n - 1):
        d2[i, i - 1] = 1.0 / (dx * dx)
        d2[i, i] = -2.0 / (dx * dx)
        d2[i, i + 1] = 1.0 / (dx * dx)

    return d2
