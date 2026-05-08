# Learning Plan: PDE Evolution and Local Sensitivity

This folder is organized around the lecture-note path rather than the preprint.
The first goal is to make the abstract pipeline concrete:

1. Start from an evolution PDE.
2. Discretize space to get a finite-dimensional ODE system.
3. Integrate the forward ODE system.
4. Differentiate the semi-discrete ODE with respect to a parameter.
5. Use the sensitivity to understand local parameter recovery.

The first worked example is in `../burger_equation/`. A small 1D finite-difference
operator module lives in `../finite_difference_1d.py`.

## Why Burgers' equation first?

Burgers' equation is small enough to implement directly, but still has the main
features we care about:

- nonlinear transport,
- diffusion or viscosity,
- a parameter that affects the observed evolution,
- a meaningful sensitivity equation,
- a natural inverse question: can we recover the parameter from observations?

We use the viscous Burgers model

```text
u_t + nu1 * u * u_x = nu2 * u_xx
```

where `nu1` controls the strength of nonlinear transport and `nu2` is the
viscosity. After spatial discretization, the PDE becomes

```text
du/dt = F(u, nu1).
```

The local sensitivity is

```text
s = du/dnu1,
ds/dt = F_u(u, nu1) s + F_nu1(u, nu1).
```

For this particular parameterization,

```text
s_t = -u u_x - nu1 * (s u_x + u s_x) + nu2 s_xx.
```

The key inverse-problem idea is that, near a reference parameter, a small
parameter perturbation gives a first-order state perturbation:

```text
u(nu1 + delta) approx u(nu1) + delta * s(nu1).
```

That is the local bridge between a forward solver and parameter recovery.

## Discrete Operator View

For the current 1D demo, derivative stencils are assembled as dense matrices.
These matrices are finite-dimensional operators on grid vectors. With
homogeneous Dirichlet boundaries, the endpoint values are fixed at zero, the
boundary rows of the derivative matrices are zero, and centered finite
differences act on the interior grid points.

The data flow is:

```text
choose a grid x -> build D1 and D2 on x -> apply D1 @ u and D2 @ u
```

## Neural-field EDNN Comparison

The Burgers sandbox also includes a neural-field EDNN comparison. The reference
solvers are still the RK4 discretized forward methods in
`burger_equation.utils_solve`. The EDNN solver represents the state as
`u(X; W)` and advances the weights through regularized projected dynamics:

```text
(J.T @ J + alpha I) gamma = J.T @ F(u, nu1)
W <- W + dt * gamma
```

The comparison notebook at
`../burger_equation/neural_field_forward_compare.ipynb` plots the initial
neural-field fit, the RK4 and EDNN final states, relative L2 error over time,
and the space-time error field. It also compares `du/dnu1` from the RK4
forward sensitivity equation against the EDNN projected sensitivity update.

For EDNN sensitivity, the full semi-discrete sensitivity RHS is projected onto
the current columns of `J = du(X; W) / dW` at every time step.

## Shared Recovery Backend

Parameter recovery now has a backend-agnostic scalar `nu1` loop. The loop
uses final-time state mismatch and a supplied forward sensitivity history, so
RK4 and EDNN use the same Gauss-Newton update and differ only in the
forward-sensitivity backend.

The notebook at `../burger_equation/neural_field_parameter_recovery.ipynb`
generates RK4 synthetic data, sweeps a few EDNN projection settings, then runs
RK4 and EDNN recovery through the same recovery helper. The sweep reports
projection diagnostics to make `alpha`, network size, and initial-fit settings
visible from inside the notebook.

The current recovery implementation is scalar and final-time-only: it recovers
`nu1` with fixed `nu2`. Generic vector-parameter recovery is left as a later
extension.

## Convention and Validation Notes

The repository now uses one Burgers parameter convention throughout:

```text
nu1 = nonlinear transport coefficient
nu2 = viscosity
```

Notebook LaTeX should use `\nu_1` and `\nu_2`; code and saved metadata should
use lowercase `nu1` and `nu2`, except for local notebook constants such as
`NU1_TRUE` and `NU2`.

The notebooks were validated after this convention update by scanning markdown
cells for malformed LaTeX and stale `theta` references, compiling the Python
modules, and executing every code cell in all four Burgers notebooks.
