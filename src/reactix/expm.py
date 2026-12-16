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
- all terms of the right-hand side that do not depend on the state, apart from
  the boundary conditions, are constant in time (e.g. a zero-order source must
  have a constant rate),
- the discharge is constant in time, and
- the ``is_active`` function of every boundary condition is constant in time.

Only the boundary conditions (or, for a ``MixedSystem``, the inflow) may
contribute time-dependent forcing, e.g. a ``FixedConcentrationBoundary`` with a
callable ``fixed_concentration``. All other state-independent terms are evaluated
once at the first output time and treated as constant. This is a limitation of the
implementation, not of the method: such terms cannot be separated from the
right-hand side into a few columns of ``B`` in general.

Method
------
With output step ``dt``, ``n`` states and ``m`` forcings, build the augmented
(Van Loan) matrix of size ``n + 2 m``::

    M = [[A dt, B dt, 0],
         [0,    0,    I],
         [0,    0,    0]]

and take ``E = expm(M)``. For the augmented state
``z_k = [u_k, g_k, g_{k+1} - g_k]``, the solution advances as

    u_{k+1} = (E z_k)[:n],

which is exact if ``g`` is linear between output times. Holding ``g`` constant
over each step amounts to setting the last block of ``z_k`` to zero.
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

    def augmented_matrix(self, dt) -> jax.Array:
        """
        Return the Van Loan matrix ``M`` for a time step ``dt``.

        Parameters
        ----------
        dt : float
            The time step.

        Returns
        -------
        jax.Array
            The matrix ``M``, shape (n + 2 m, n + 2 m).
        """
        n, m = self.forcing_matrix.shape
        dtype = self.state_matrix.dtype

        augmented = jnp.zeros((n + 2 * m, n + 2 * m), dtype=dtype)
        augmented = augmented.at[:n, :n].set(self.state_matrix * dt)
        augmented = augmented.at[:n, n : n + m].set(self.forcing_matrix * dt)
        return augmented.at[n : n + m, n + m :].set(jnp.eye(m, dtype=dtype))

    def step_matrix(self, dt) -> jax.Array:
        """
        Return the first ``n`` rows of ``expm(M)`` for the Van Loan matrix ``M``.

        For the augmented state ``z_k = [u_k, g_k, g_{k+1} - g_k]``, the state at
        the next output time is ``u_{k+1} = step_matrix @ z_k``.

        Parameters
        ----------
        dt : float
            The time step.

        Returns
        -------
        jax.Array
            The step matrix, shape (n, n + 2 m).
        """
        n = self.state_matrix.shape[0]
        return jax.scipy.linalg.expm(self.augmented_matrix(dt))[:n]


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


def _forcing_terms(system, zero_state: AbstractSpecies, time):
    """
    Compute the forcing matrix ``B`` and the forcing function ``g(t)`` of a system.

    The state-independent part of the right-hand side is ``B g(t)``, i.e.
    ``rhs(t, 0) = B g(t)``. ``B`` has one column per inflow term plus a last column
    for everything else (e.g. zero-order reactions), whose forcing is always 1.
    That last column is evaluated once at ``time``, so these remaining terms are
    assumed to be constant in time:

    - ``TransportSystem``: one inflow term per boundary condition. Its column is a
      unit vector at the boundary cell of the selected species, and its forcing is
      the rate contribution of the condition at zero boundary concentration (e.g.
      the inflow of a fixed-concentration boundary).
    - ``MixedSystem``: one inflow term per state entry, with the inflow rate
      Q / V * c_in as forcing; these columns form the identity matrix.

    Parameters
    ----------
    system : TransportSystem or MixedSystem
        The system.
    zero_state : AbstractSpecies
        State with all concentrations zero.
    time : jax.Array
        Time at which the constant column is evaluated.

    Returns
    -------
    forcing_matrix : jax.Array
        The matrix ``B``, shape (n, m).
    forcing : Callable[[jax.Array], jax.Array]
        The function ``g(t)``, returning shape (m,).

    Raises
    ------
    TypeError
        If the system is neither a ``TransportSystem`` nor a ``MixedSystem``.
    """
    flat_zeros = _flatten(zero_state)
    dtype = flat_zeros.dtype

    if isinstance(system, TransportSystem):
        bcs = system.bcs
        inflow_columns = [_flatten(bc.add_at_boundary(zero_state, 1.0)) for bc in bcs]
        constant_column = _flatten(system._rhs_without_bcs(time, zero_state))

        def inflow(t):
            return [bc.rate_at_zero_concentration(t, system) for bc in bcs]

    elif isinstance(system, MixedSystem):
        inflow_columns = list(jnp.eye(flat_zeros.size, dtype=dtype))
        constant_column = _flatten(system._rhs_without_inflow(time, zero_state))

        def inflow(t):
            return list(_flatten(system._inflow_rate(t, zero_state)))

    else:
        raise TypeError(
            "The matrix-exponential solver supports TransportSystem and "
            f"MixedSystem, but got {type(system).__name__}. To support another "
            "system type, define its inflow terms in _forcing_terms."
        )

    forcing_matrix = jnp.stack([*inflow_columns, constant_column], axis=1).astype(dtype)

    def forcing(t):
        values = [*inflow(t), 1.0]
        return jnp.stack([jnp.asarray(v, dtype=dtype).reshape(()) for v in values])

    return forcing_matrix, forcing


def affine_model(
    system, y0: AbstractSpecies, time: float | jax.Array = 0.0
) -> AffineModel:
    """
    Extract the affine representation ``du/dt = A u + B g(t)`` of a system.

    ``A`` is the Jacobian of the full right-hand side (boundary conditions
    included) with respect to the state. ``B`` and ``g(t)`` describe the
    state-independent part, see ``_forcing_terms``.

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
    time = jnp.asarray(time, dtype=dtype)

    state_matrix = jax.jacfwd(lambda u: _flatten(system._rhs(time, unravel(u))))(zeros)
    forcing_matrix, forcing = _forcing_terms(system, unravel(zeros), time)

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
    discharge and constant ``is_active`` for all boundary conditions.

    Only the boundary conditions (or, for a ``MixedSystem``, the inflow) may add
    time-dependent forcing, e.g. a time-dependent inflow concentration of a
    ``FixedConcentrationBoundary``. All other terms that do not depend on the
    state, such as zero-order sources from reactions, must be constant in time:
    they are evaluated once at ``t_points[0]``. With ``check=True``, a violation
    is detected if it shows at one of the output times.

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
                    "for nonlinear reactions, time-dependent reaction parameters "
                    "or source terms, a time-dependent discharge, or boundary "
                    "conditions whose is_active changes in time.",
                ),
            )

        step_matrix = model.step_matrix(dt)

        # Forcing at the start of each step and its change over the step. With
        # "constant" interpolation the change is zero, i.e. g is held constant.
        forcing = jax.vmap(model.forcing)(ts)  # (n_times, m)
        start = forcing[:-1]
        if interpolation == "linear":
            change = forcing[1:] - forcing[:-1]
        else:
            change = jnp.zeros_like(start)
        step_forcing = jnp.concatenate([start, change], axis=1)  # (n_steps, 2 m)

        u0 = _flatten(y0).astype(step_matrix.dtype)

        def step(state, forcing):
            augmented_state = jnp.concatenate([state, forcing])
            new_state = jnp.matmul(
                step_matrix, augmented_state, precision=jax.lax.Precision.HIGHEST
            )
            return new_state, new_state

        _, states = jax.lax.scan(step, u0, step_forcing)
        states = jnp.concatenate([u0[None], states])
        return ExpmSolution(ts=ts, ys=jax.vmap(model.unravel)(states))

    return solve
