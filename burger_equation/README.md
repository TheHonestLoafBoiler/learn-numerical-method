# Burgers' Equation Study Sandbox

This subfolder is the first concrete experiment for learning PDE evolution.

## Files

- `forward_solve.ipynb`: notebook demo for the forward Burgers solve.
- `neural_field_forward_compare.ipynb`: notebook comparing the RK4 forward
  solve with the NumPy neural-field EDNN forward solver.
- `neural_field_parameter_recovery.ipynb`: notebook comparing RK4 and EDNN
  parameter recovery through the shared final-time recovery backend.
- `sensitivity_recovery.ipynb`: notebook demo for local sensitivity parameter
  recovery.
- `utils_math.py`: contains numerical formulas such as Burgers RHS, sensitivity
  RHS, RK4, and the Gauss-Newton update.
- `utils_neural_field.py`: contains the neural-field EDNN representation,
  initial-condition fit, projected weight dynamics, forward rollout, and
  projected forward sensitivity rollout.
- `utils_recovery.py`: contains backend adapters and the shared scalar `nu1`
  recovery loop used by both RK4 and EDNN workflows.
- `utils_experiment.py`: contains experiment setup, save/load helpers, and
  diagnostic plotting.
- `utils_solve.py`: contains rollout and solver wrappers for forward and
  forward-sensitivity runs.
- `../finite_difference_1d.py`: builds dense 1D finite-difference matrices for
  uniform grids with homogeneous Dirichlet boundaries.

## Suggested workflow

From the repository root, after a Python environment is available:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Then open these notebooks in VS Code or Jupyter:

```text
burger_equation/forward_solve.ipynb
burger_equation/neural_field_forward_compare.ipynb
burger_equation/neural_field_parameter_recovery.ipynb
burger_equation/sensitivity_recovery.ipynb
```

The notebooks use the Python modules as a small library. Optional save cells
write numerical output to `burger_equation/output/`.
The solvers require `FINAL_TIME / DT` to be an integer so the saved final state
lands exactly at the requested final time.

In this workspace, Python was installed user-locally at:

```text
C:\Users\quant\AppData\Local\Programs\Python\Python312\python.exe
```

If a fresh shell does not yet see `python`, create the venv with the absolute
path:

```powershell
& 'C:\Users\quant\AppData\Local\Programs\Python\Python312\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## What to inspect first

1. Open `forward_solve.ipynb` and confirm the forward solution evolves smoothly.
2. Check how the midpoint and final states differ from the initial condition.
3. Use the space-time plot to see nonlinear transport and viscous smoothing.
4. Open `neural_field_forward_compare.ipynb` and compare the neural-field EDNN
   forward trajectory against the RK4 reference trajectory.
5. Open `neural_field_parameter_recovery.ipynb` and compare RK4 and EDNN
   recovery with the same backend-agnostic Gauss-Newton loop.
6. Open `sensitivity_recovery.ipynb` and confirm `nu1` is recovered from
   final-time synthetic data.

## Note on the boundary condition

Burgers' equation is often shown with periodic boundary conditions because that
keeps the boundary bookkeeping simple and avoids deciding what should enter or
leave the domain. That is convenient, but not mandatory.

This demo now uses homogeneous Dirichlet boundary conditions:

```text
u(0,t) = 0
u(L,t) = 0
```

That means the solution value is pinned to zero at both endpoints. This is
different from homogeneous Neumann conditions, which would pin the endpoint
slopes `u_x` to zero instead.

The finite-difference stencils are applied on the interior grid points. The
right-hand side and every RK4 step explicitly reset the two boundary values to
zero so the boundary condition remains true throughout the evolution.

The derivative matrices are finite-dimensional operators on grid vectors. In the
notebooks, the discrete derivatives are applied as matrix-vector products:

```python
x = uniform_grid(N, LENGTH)
D1 = first_derivative_dirichlet(x)
D2 = second_derivative_dirichlet(x)
ux = D1 @ u
uxx = D2 @ u
```

This implementation intentionally supports only uniform 1D grids with homogeneous Dirichlet
boundaries. Boundary rows of the matrices are zero because the endpoint values
are constrained rather than evolved as free degrees of freedom.

## Neural-field EDNN forward and sensitivity solve

The EDNN demo keeps the same semi-discrete Burgers RHS as the RK4 solver but
represents the state as a small tanh neural field `u(X; W)`. At each time step,
the method solves the regularized projected dynamics

```text
(J.T @ J + alpha I) gamma = J.T @ F(u, nu1)
W <- W + dt * gamma
```

where `J = du(X; W) / dW`. The notebook treats the existing RK4
`solve_forward` result as the reference forward pass and reports the EDNN
initial-fit error, final relative L2 error, maximum snapshot error, and a
space-time error plot.

The same notebook also compares projected EDNN forward sensitivity accumulation
against the RK4 forward sensitivity reference. At every step, the full
sensitivity RHS is projected onto the current columns of `J`, so the projected
sensitivity uses the neural-field tangent space at the current weights.

## Shared parameter recovery

The RK4 and EDNN recovery workflows use the same final-time scalar
Gauss-Newton update. The shared loop in `utils_recovery.py` accepts a
forward-sensitivity backend, so RK4 and EDNN differ only in how they produce
the state and `du/dnu1` histories.

The EDNN recovery notebook includes a compact projection-settings sweep. It
reports initial fit error, state and sensitivity agreement against the RK4
reference, and mean projection errors so the user can choose `alpha`, network
width, and initial-fit settings before running recovery.

This recovery path is scalar and final-time-only: it recovers `nu1` with
fixed `nu2`. Generic vector-parameter recovery is left for a later extension.

## Parameter naming convention

The Burgers notebooks and helpers use `nu1` for the nonlinear transport
coefficient and `nu2` for viscosity:

```text
u_t + nu1 * u * u_x = nu2 * u_xx
```

Notebook markdown writes these as `\nu_1` and `\nu_2`. Saved forward-run files
use lowercase metadata keys `nu1` and `nu2`, matching the plotting helpers.

## Validation checks

After convention changes, the notebooks were checked for malformed LaTeX and
old `theta` references, Python modules were compiled, and all notebook code
cells were executed in order with Matplotlib's noninteractive backend. The
checks confirmed that the `theta` to `nu1`/`nu2` conversion does not introduce
runtime errors in the forward, sensitivity, EDNN comparison, or recovery
notebooks.

## Local sensitivity recovery

The recovery demo estimates the scalar transport parameter `nu1` in

```text
u_t = -nu1 * u * (D1 u) + nu2 * (D2 u)
```

from noiseless synthetic data. It evolves the sensitivity `s = du/dnu1`:

```text
s_t = -u * (D1 u) - nu1 * (s * (D1 u) + u * (D1 s)) + nu2 * (D2 s)
```

Only the final evolved state is used in the Gauss-Newton update. The full
snapshot history is still saved for plotting and debugging, but the initial
condition is excluded from the recovery objective because it does not depend on
`nu1`.

## Notebook-oriented library use

The notebook demos import the reusable functions directly:

```python
from math import pi
import numpy as np
from burger_equation.utils_experiment import (
    dirichlet_grid_and_operators,
    plot_solution,
)
from burger_equation.utils_solve import solve_forward

x, D1, D2 = dirichlet_grid_and_operators(256, 2*pi)
u0 = 0.8 * np.sin(x) + 0.25 * np.sin(2.0 * x)
u0[0] = u0[-1] = 0.0
times, solution = solve_forward(u0, 1.0, 0.04, D1, D2, 1.0, 5e-4, 101)
fig, axes = plot_solution(x, times, solution, nu1=1.0, nu2=0.04)
```
