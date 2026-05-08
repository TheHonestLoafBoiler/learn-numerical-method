"""Experiment setup, persistence, and plotting for Burgers' equation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from finite_difference_1d import (
    first_derivative_dirichlet,
    second_derivative_dirichlet,
    uniform_grid,
)

ROOT = Path(__file__).resolve().parent

# Keep generated data and figures under the Burgers sandbox folder.
OUTPUT_DIR = ROOT / "output"
FIGURE_DIR = ROOT / "figures"


def dirichlet_grid_and_operators(
                                 n: int,
                                 length: float,
                                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Most notebooks need the grid and both derivative matrices together.
    x = uniform_grid(n, length)
    return x, first_derivative_dirichlet(x), second_derivative_dirichlet(x)


def save_results(path: Path | str, results: dict[str, Any]) -> Path:
    path = Path(path)
    # Create output directories lazily so notebooks can save from a clean checkout.
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **results)
    return path


def load_results(
                 path: Path | str = OUTPUT_DIR / "burgers_run.npz",
                 ) -> dict[str, np.ndarray]:
    # Materialize arrays into a normal dict before the np.load context closes.
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def save_recovery_results(
                          x: np.ndarray,
                          times: np.ndarray,
                          data: np.ndarray,
                          solution: np.ndarray,
                          sensitivity: np.ndarray,
                          theta_history: list[float],
                          objective_history: list[float],
                          theta_true: float,
                          theta_initial: float,
                          theta_recovered: float,
                          nu: float,
                          dt: float,
                          sensitivity_method: str,
                          path: Path | str = OUTPUT_DIR / "burgers_sensitivity_recovery.npz",
                          ) -> Path:
    # Store enough metadata to reproduce the recovery setup from the saved file.
    return save_results(
        path,
        {
            "x": x,
            "times": times,
            "data": data,
            "solution": solution,
            "sensitivity": sensitivity,
            "theta_history": np.array(theta_history),
            "objective_history": np.array(objective_history),
            "theta_true": theta_true,
            "theta_initial": theta_initial,
            "theta_recovered": theta_recovered,
            "nu": nu,
            "dt": dt,
            "boundary_condition": "homogeneous_dirichlet",
            "sensitivity_method": sensitivity_method,
        },
    )


def plot_run(
             result_path: Path | str = OUTPUT_DIR / "burgers_run.npz",
             figure_dir: Path = FIGURE_DIR,
             show: bool = False,
             ) -> Path:
    # File-based plotting path for saved forward runs.
    results = load_results(result_path)
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, _ = plot_solution(
        results["x"],
        results["times"],
        results["solution"],
        float(results["theta"]),
        float(results["nu"]),
    )
    figure_path = figure_dir / "burgers_diagnostics.png"
    fig.savefig(figure_path, dpi=160)
    if show:
        # Nonblocking show is useful from scripts without freezing the process.
        plt.show(block=False)
        plt.pause(0.001)
    plt.close(fig)
    return figure_path


def plot_solution(
                  x: np.ndarray,
                  times: np.ndarray,
                  solution: np.ndarray,
                  theta: float,
                  nu: float,
                  ) -> tuple[Figure, np.ndarray]:
    # Two-panel diagnostic: selected time slices plus the full space-time image.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)

    # Compare initial, midpoint, and final profiles on the same axes.
    axes[0].plot(x, solution[0], "--", label="initial", linewidth=1.8)
    axes[0].plot(x, solution[len(solution) // 2], label="midpoint", linewidth=1.8)
    axes[0].plot(x, solution[-1], label="final", linewidth=2.2)
    axes[0].set_title(f"Burgers evolution (theta={theta:.2f}, nu={nu:.2f})")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].legend()

    # imshow treats rows as time snapshots and columns as spatial grid values.
    image = axes[1].imshow(
        solution,
        aspect="auto",
        origin="lower",
        extent=[x[0], x[-1], times[0], times[-1]],
        cmap="viridis",
    )
    axes[1].set_title("Space-time solution")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("t")
    fig.colorbar(image, ax=axes[1], label="u")

    return fig, axes


def plot_recovery(
                  result_path: Path | str = OUTPUT_DIR / "burgers_sensitivity_recovery.npz",
                  figure_dir: Path = FIGURE_DIR,
                  show: bool = False,
                  ) -> Path:
    # File-based plotting path for saved parameter-recovery runs.
    results = load_results(result_path)
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, _ = plot_recovery_summary(
        results["x"],
        results["data"],
        results["solution"],
        results["sensitivity"],
        results["theta_history"],
        results["objective_history"],
        float(results["theta_true"]),
    )

    figure_path = figure_dir / "burgers_sensitivity_recovery.png"
    fig.savefig(figure_path, dpi=160)
    if show:
        # Nonblocking show is useful from scripts without freezing the process.
        plt.show(block=False)
        plt.pause(0.001)
    plt.close(fig)
    return figure_path


def plot_recovery_summary(
                          x: np.ndarray,
                          data: np.ndarray,
                          solution: np.ndarray,
                          sensitivity: np.ndarray,
                          theta_history: np.ndarray | list[float],
                          objective_history: np.ndarray | list[float],
                          theta_true: float,
                          ) -> tuple[Figure, np.ndarray]:
    # Four-panel summary mirrors the recovery story: data fit, theta path, objective, sensitivity.
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), constrained_layout=True)

    # The recovered model should match the synthetic final-time data.
    axes[0, 0].plot(x, data[0], "--", label="initial condition", linewidth=1.8)
    axes[0, 0].plot(x, data[-1], label="true final data", linewidth=2.0)
    axes[0, 0].plot(x, solution[-1], "--", label="recovered final model", linewidth=2.0)
    axes[0, 0].set_title("Initial and final states")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("u")
    axes[0, 0].legend()

    # Theta history shows whether the local update moves toward the true value.
    axes[0, 1].plot(theta_history, marker="o")
    axes[0, 1].axhline(theta_true, color="black", linestyle="--", linewidth=1.2, label="true theta")
    axes[0, 1].set_title("Parameter recovery")
    axes[0, 1].set_xlabel("iteration")
    axes[0, 1].set_ylabel("theta")
    axes[0, 1].legend()

    # Semilog scale makes late-iteration objective reduction visible.
    axes[1, 0].semilogy(objective_history, marker="o")
    axes[1, 0].set_title("Final-time objective")
    axes[1, 0].set_xlabel("iteration")
    axes[1, 0].set_ylabel("J(theta)")

    # The final sensitivity is the direction used in the scalar Gauss-Newton update.
    axes[1, 1].plot(x, sensitivity[-1], linewidth=2.0)
    axes[1, 1].set_title("Final sensitivity du/dtheta")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("s")

    return fig, axes
