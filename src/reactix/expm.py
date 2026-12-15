"""Matrix-exponential solver for linear (affine) reactix models.

If the semi-discrete model is affine in the state and its state matrix does not
change in time, it can be written as

    du/dt = A u + B g(t),

where ``u`` is the flattened state, ``A`` the (constant) Jacobian of the right-hand
side and ``g(t)`` a small vector of time-dependent forcings (the inflow rates of
the boundary conditions, or of the inflow of a mixed reactor, plus a constant
term). Such a system can be integrated exactly between output times with a matrix
exponential instead of an adaptive ODE solver.

For a ``TransportSystem`` this holds if

- the advection scheme uses ``limiter_type="upwind"`` (the minmod and MC limiters
  are nonlinear),
- all reactions are first order (linear in the concentrations), with
  time-independent parameters,
- the discharge is constant in time, and
- the ``is_active`` function of every boundary condition is constant in time.

Time-dependent inflow concentrations (``FixedConcentrationBoundary`` with a
callable ``fixed_concentration``) are allowed.

Method
------
With output step ``dt``, ``n`` states and ``m`` forcings, build the augmented
(Van Loan) matrix of size ``n + 2 m``::

    M = [[A dt, B dt, 0],
         [0,    0,    I],
         [0,    0,    0]]

and take ``E = expm(M)``. Then ``Phi = E[:n, :n]``, ``G1 = E[:n, n:n+m]`` and
``G2 = E[:n, n+m:]``, and the solution advances as

    u_{k+1} = Phi u_k + G1 g_k + G2 (g_{k+1} - g_k),

which is exact if ``g`` is linear between output times.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from reactix.species import AbstractSpecies
from reactix.systems import MixedSystem, TransportSystem


class ExpmSolution(eqx.Module):
    """
    Solution returned by the matrix-exponential solver.

    Mirrors the ``ts`` and ``ys`` attributes of a ``diffrax.Solution``, so code
    that post-processes solutions of ``make_solver`` also works with
    ``make_expm_solver``.

    Parameters
    ----------
    ts : jax.Array
        Output times. Shape = (n_times,).
    ys : AbstractSpecies
        States at the output times. Every leaf has a leading time axis.
    """

    ts: jax.Array
    ys: Any


@dataclasses.dataclass(frozen=True)
class AffineModel:
    """
    Affine representation ``du/dt = A u + B g(t)`` of a reactix system.

    Parameters
    ----------
    state_matrix : jax.Array
        The matrix ``A``, shape (n, n).
    forcing_matrix : jax.Array
        The matrix ``B``, shape (n, m).
    forcing : Callable[[jax.Array], jax.Array]
        Function ``g(t)`` returning the forcing vector, shape (m,).
    unravel : Callable[[jax.Array], AbstractSpecies]
        Maps a flat state vector back to the state pytree.
    """

    state_matrix: jax.Array
    forcing_matrix: jax.Array
    forcing: Any
    unravel: Any


def _check_supported(system) -> None:
    """Raise if the system uses a feature that is nonlinear by construction."""
    advection = getattr(system, "advection", None)
    if advection is not None and advection.limiter_type != "upwind":
        raise ValueError(
            "The matrix-exponential solver requires a linear model, but the "
            f"advection scheme uses the nonlinear '{advection.limiter_type}' "
            "limiter. Use Advection.build(limiter_type='upwind')."
        )


def _flatten(tree) -> jax.Array:
    return ravel_pytree(tree)[0]


def _inflow_terms(system, zero_state: AbstractSpecies):
    """
    Split the state-independent part of the right-hand side into its sources.

    Returns a function ``rhs_without_inflow(time, state)``, the columns of ``B``
    for the inflow terms, and a function ``inflow(time)`` with their values, such
    that at zero state

        rhs(t, 0) = rhs_without_inflow(t, 0) + sum_j columns[j] * inflow(t)[j].

    - ``TransportSystem``: one term per boundary condition. Its value is the rate
      contribution of the condition at zero boundary concentration (e.g. the
      inflow of a fixed-concentration boundary), and its column is a unit vector
      at the boundary cell of the selected species.
    - ``MixedSystem``: one term per state entry, the inflow rate Q / V * c_in;
      the columns form the identity matrix.
    """
    if isinstance(system, TransportSystem):
        bcs = system.bcs
        columns = [_flatten(bc.add_at_boundary(zero_state, 1.0)) for bc in bcs]

        def inflow(time):
            return [bc.rate_at_zero_concentration(time, system) for bc in bcs]

        return system._rhs_without_bcs, columns, inflow

    if isinstance(system, MixedSystem):
        flat_zeros = _flatten(zero_state)
        columns = list(jnp.eye(flat_zeros.size, dtype=flat_zeros.dtype))

        def inflow(time):
            return list(_flatten(system._inflow_rate(time, zero_state)))

        return system._rhs_without_inflow, columns, inflow

    # Unknown system type: treat the whole state-independent part as constant.
    return system._rhs, [], lambda time: []


def affine_model(system, y0: AbstractSpecies, time=0.0) -> AffineModel:
    """
    Extract the affine representation ``du/dt = A u + B g(t)`` of a system.

    - ``A`` is the Jacobian of the full right-hand side (boundary conditions
      included) with respect to the state.
    - The first columns of ``B`` belong to the inflow terms: the boundary
      conditions of a ``TransportSystem`` or the inflow of a ``MixedSystem``.
      The matching entries of ``g(t)`` are the rates these terms contribute at
      zero state.
    - The last column of ``B`` is the right-hand side without inflow terms at zero
      state (e.g. zero-order reactions), with a constant forcing of 1.

    The result is only meaningful if the model is affine in the state and ``A`` and
    ``B`` do not depend on time; ``make_expm_solver`` checks this at runtime.

    Parameters
    ----------
    system : TransportSystem or MixedSystem
        The system to linearize.
    y0 : AbstractSpecies
        A state with the right structure (its values are not used).
    time : float, optional
        Time at which ``A`` and ``B`` are evaluated. Default is 0.

    Returns
    -------
    AffineModel
        The matrices ``A`` and ``B``, the forcing function and the unravel function.
    """
    flat_y0, unravel = ravel_pytree(y0)
    dtype = jnp.result_type(flat_y0.dtype, float)
    zeros = jnp.zeros(flat_y0.shape, dtype=dtype)
    zero_state = unravel(zeros)
    time = jnp.asarray(time, dtype=dtype)

    state_matrix = jax.jacfwd(lambda u: _flatten(system._rhs(time, unravel(u))))(zeros)

    rhs_without_inflow, columns, inflow = _inflow_terms(system, zero_state)
    constant_term = _flatten(rhs_without_inflow(time, zero_state))
    forcing_matrix = jnp.stack([*columns, constant_term], axis=1).astype(dtype)

    def forcing(t):
        values = [*inflow(t), jnp.ones((), dtype=dtype)]
        return jnp.stack([jnp.asarray(v, dtype=dtype).reshape(()) for v in values])

    return AffineModel(
        state_matrix=state_matrix,
        forcing_matrix=forcing_matrix,
        forcing=forcing,
        unravel=unravel,
    )


def _check_affine(system, model: AffineModel, t_points, rtol):
    """Return a boolean that is True if the system is NOT reproduced by ``model``.

    At every output time, compare the true right-hand side at a random state with
    the affine model. This detects nonlinear terms, a time-dependent ``A`` (e.g. a
    varying discharge or a boundary condition that switches on and off) and
    forcing terms that are not captured by ``B g(t)``.
    """
    n = model.state_matrix.shape[0]
    dtype = model.state_matrix.dtype
    probe = jax.random.normal(jax.random.PRNGKey(0), (2, n), dtype=dtype)

    def residual(time):
        def flat_rhs(flat_state):
            return ravel_pytree(system._rhs(time, model.unravel(flat_state)))[0]

        forcing = model.forcing_matrix @ model.forcing(time)
        true = jax.vmap(flat_rhs)(probe)
        approx = probe @ model.state_matrix.T + forcing
        scale = jnp.max(jnp.abs(true)) + jnp.max(jnp.abs(approx))
        return jnp.max(jnp.abs(true - approx)), scale

    errors, scales = jax.vmap(residual)(t_points)
    return jnp.max(errors) > rtol * jnp.max(scales)


def _propagators(model: AffineModel, dt, interpolation):
    """Compute ``Phi``, ``G1`` and ``G2`` for one output step via the Van Loan matrix."""
    state_matrix = model.state_matrix
    forcing_matrix = model.forcing_matrix
    n, m = forcing_matrix.shape
    dtype = state_matrix.dtype

    if interpolation == "linear":
        size = n + 2 * m
        augmented = jnp.zeros((size, size), dtype=dtype)
        augmented = augmented.at[:n, :n].set(state_matrix * dt)
        augmented = augmented.at[:n, n : n + m].set(forcing_matrix * dt)
        augmented = augmented.at[n : n + m, n + m :].set(jnp.eye(m, dtype=dtype))
        exponential = jax.scipy.linalg.expm(augmented)
        return (
            exponential[:n, :n],
            exponential[:n, n : n + m],
            exponential[:n, n + m :],
        )

    size = n + m
    augmented = jnp.zeros((size, size), dtype=dtype)
    augmented = augmented.at[:n, :n].set(state_matrix * dt)
    augmented = augmented.at[:n, n:].set(forcing_matrix * dt)
    exponential = jax.scipy.linalg.expm(augmented)
    return exponential[:n, :n], exponential[:n, n:], None


def make_expm_solver(
    *,
    t_points,
    interpolation: Literal["linear", "constant"] = "linear",
    check: bool = True,
    check_rtol: float = 1e-6,
    device=None,
):
    """
    Create a JIT-compiled matrix-exponential solver for linear reactix models.

    Instead of integrating the ODE with diffrax, the solver writes the model as
    ``du/dt = A u + B g(t)`` and advances it from one output time to the next with
    the matrix exponential of ``A``. For linear models this is much faster than an
    adaptive ODE solver, and it is exact up to the treatment of the inflow
    concentrations between output times (see ``interpolation``).

    The model must be linear with a time-independent state matrix: upwind
    advection (``limiter_type="upwind"``), first-order reactions, constant
    discharge and constant ``is_active`` for all boundary conditions. Inflow
    concentrations of ``FixedConcentrationBoundary`` may vary in time.

    The matrix exponential is dense, so the cost grows with the cube of the number
    of states (number of cells times number of species). The solver is practical
    up to a few thousand states. Use 64-bit floats
    (``jax.config.update("jax_enable_x64", True)``) for accurate results.

    Parameters
    ----------
    t_points : array_like
        Equally spaced output times. The initial state is taken to be the state at
        ``t_points[0]``.
    interpolation : {"linear", "constant"}, optional
        How the inflow concentrations are treated between output times.
        ``"linear"`` (default) interpolates linearly between the values at the
        output times; this is exact for piecewise-linear inflow with kinks on the
        output grid. ``"constant"`` holds the value at the start of each interval;
        this is exact for piecewise-constant inflow (e.g. a pulse injection)
        with jumps on the output grid.
    check : bool, optional
        If True (default), verify at runtime that the model is affine with a
        time-independent state matrix by comparing the right-hand side with the
        extracted linear model at each output time. Raises an error otherwise.
    check_rtol : float, optional
        Relative tolerance of the runtime check. Default is 1e-6.
    device : jax.Device, optional
        JAX device to run on. Default is CPU.

    Returns
    -------
    solve : callable
        JIT-compiled function ``solve(y0, system)`` that returns an
        ``ExpmSolution`` with attributes ``ts`` and ``ys``. Like ``make_solver``,
        the result is differentiable with respect to the system parameters.

    Raises
    ------
    ValueError
        If ``t_points`` is not equally spaced, ``interpolation`` is unknown, or
        (when ``solve`` is called) the advection scheme uses a nonlinear limiter.
    """
    if interpolation not in ("linear", "constant"):
        raise ValueError(
            f"Unknown interpolation '{interpolation}'. Use 'linear' or 'constant'."
        )

    t_points_np = np.asarray(t_points, dtype=float)
    if t_points_np.ndim != 1 or t_points_np.size < 2:
        raise ValueError("t_points must be a 1D array with at least two entries.")
    steps = np.diff(t_points_np)
    dt = float(steps.mean())
    if dt <= 0 or not np.allclose(steps, dt, rtol=1e-8, atol=0.0):
        raise ValueError(
            "make_expm_solver currently requires strictly increasing, equally "
            "spaced t_points."
        )

    if not jax.config.read("jax_enable_x64"):
        warnings.warn(
            "64-bit floats are disabled. The matrix-exponential solver may be "
            "inaccurate in 32-bit precision; consider "
            "jax.config.update('jax_enable_x64', True).",
            stacklevel=2,
        )

    if device is None:
        device = jax.devices("cpu")[0]

    @eqx.filter_jit(device=device)
    def solve(y0: AbstractSpecies, system) -> ExpmSolution:
        _check_supported(system)
        ts = jnp.asarray(t_points_np)
        model = affine_model(system, y0, time=ts[0])
        ts = ts.astype(model.state_matrix.dtype)

        if check:
            not_affine = _check_affine(system, model, ts, check_rtol)
            model = dataclasses.replace(
                model,
                state_matrix=eqx.error_if(
                    model.state_matrix,
                    not_affine,
                    "The model is not linear with a time-independent state "
                    "matrix, so it cannot be solved with make_expm_solver. Check "
                    "for nonlinear reactions, a time-dependent discharge, or "
                    "boundary conditions whose is_active changes in time.",
                ),
            )

        phi, gamma1, gamma2 = _propagators(model, dt, interpolation)

        forcing = jax.vmap(model.forcing)(ts)  # (n_times, m)
        precision = jax.lax.Precision.HIGHEST
        increments = jnp.matmul(forcing[:-1], gamma1.T, precision=precision)
        if gamma2 is not None:
            increments = increments + jnp.matmul(
                forcing[1:] - forcing[:-1], gamma2.T, precision=precision
            )

        u0 = ravel_pytree(y0)[0].astype(phi.dtype)

        def step(state, increment):
            new_state = jnp.matmul(phi, state, precision=precision) + increment
            return new_state, new_state

        _, states = jax.lax.scan(step, u0, increments)
        states = jnp.concatenate([u0[None], states])
        return ExpmSolution(ts=ts, ys=jax.vmap(model.unravel)(states))

    return solve
