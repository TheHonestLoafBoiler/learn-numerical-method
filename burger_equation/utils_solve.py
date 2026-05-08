"""Solver orchestration utilities for Burgers' equation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .utils_math import burgers_rhs, rk4_update, sensitivity_rhs


def _validate_rollout_inputs(
                             final_time: float,
                             dt: float,
                             snapshots: int,
                             ) -> int:
    # All rollout helpers rely on a positive step size and a finite snapshot plan.
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if final_time < 0.0:
        raise ValueError("final_time must be nonnegative")
    if snapshots < 1:
        raise ValueError("snapshots must be at least 1")

    # The notebooks expect the final saved time to land exactly on final_time.
    raw_steps = final_time / dt
    total_steps = int(round(raw_steps))
    if not np.isclose(raw_steps, total_steps):
        raise ValueError("final_time must be an integer multiple of dt")
    if snapshots > total_steps + 1:
        raise ValueError("snapshots cannot exceed the number of time levels")

    return total_steps


def rollout_with_snapshots(
                          initial_state: np.ndarray,
                          step_fn: Callable[[np.ndarray], np.ndarray],
                          final_time: float,
                          dt: float,
                          snapshots: int,
                          ) -> tuple[np.ndarray, np.ndarray]:
    total_steps = _validate_rollout_inputs(final_time, dt, snapshots)
    # Store evenly spaced integer time levels, including step 0 and final step.
    snapshot_steps = np.linspace(0, total_steps, snapshots, dtype=int)
    times = snapshot_steps * dt
    history = np.empty((snapshots, len(initial_state)), dtype=float)

    # Work on a copy so callers keep their original initial state unchanged.
    state = initial_state.copy()
    snapshot_index = 0
    history[snapshot_index] = state

    for step in range(1, total_steps + 1):
        state = step_fn(state)
        # Only write to history when the current integer step is a requested snapshot.
        next_snapshot = snapshot_index + 1
        if next_snapshot < snapshots and step == snapshot_steps[next_snapshot]:
            snapshot_index += 1
            history[snapshot_index] = state

    return times, history


def solve_forward(
                 initial_state: np.ndarray,
                 theta: float,
                 nu: float,
                 d1: np.ndarray,
                 d2: np.ndarray,
                 final_time: float,
                 dt: float,
                 snapshots: int,
                 ) -> tuple[np.ndarray, np.ndarray]:
    def forward_rhs(state: np.ndarray) -> np.ndarray:
        # Close over fixed PDE parameters and derivative matrices for the RK4 step.
        return burgers_rhs(state, theta, nu, d1, d2)

    def step(u: np.ndarray) -> np.ndarray:
        # RK4 advances the semi-discrete ODE; boundary values are reset afterward.
        u_next = rk4_update(
            u,
            forward_rhs,
            dt,
        )
        u_next[0] = 0.0
        u_next[-1] = 0.0
        return u_next

    return rollout_with_snapshots(
        initial_state,
        step,
        final_time,
        dt,
        snapshots,
    )


def solve_forward_sensitivity(
                             initial_state: np.ndarray,
                             theta: float,
                             nu: float,
                             d1: np.ndarray,
                             d2: np.ndarray,
                             final_time: float,
                             dt: float,
                             snapshots: int,
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(initial_state)
    # Flatten [u, s] into one vector so the generic RK4 helper can advance both.
    augmented_initial_state = np.concatenate([initial_state, np.zeros(n)])

    def rhs(state: np.ndarray) -> np.ndarray:
        # First n entries are the state u; final n entries are s = du/dtheta.
        u, s = state[:n], state[n:]
        # Concatenate the state and sensitivity RHS values back into one vector.
        return np.concatenate(
            [
                burgers_rhs(u, theta, nu, d1, d2),
                sensitivity_rhs(u, s, theta, nu, d1, d2),
            ]
        )

    def step(state: np.ndarray) -> np.ndarray:
        # RK4 sees one augmented vector even though it contains two physical fields.
        next_state = rk4_update(
            state,
            rhs,
            dt,
        )
        # Pin both endpoints of u and both endpoints of s to the Dirichlet boundary.
        next_state[0] = next_state[n - 1] = 0.0
        next_state[n] = next_state[-1] = 0.0
        return next_state

    times, history = rollout_with_snapshots(
        augmented_initial_state,
        step,
        final_time,
        dt,
        snapshots,
    )
    # Split the augmented history back into state snapshots and sensitivity snapshots.
    return times, history[:, :n], history[:, n:]
