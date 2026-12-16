import dataclasses

import jax

jax.config.update("jax_enable_x64", True)

import diffrax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from reactix import (
    Advection,
    Cells,
    Dispersion,
    FixedConcentrationBoundary,
    KineticReaction,
    MixedSystem,
    SpatiallyConst,
    TransportSystem,
    declare_species,
    make_expm_solver,
    make_solver,
    reaction,
    user_system_parameters,
)
from reactix.expm import affine_model

Species = declare_species(["tracer", "mobile_pathogen", "attached_pathogen"])
TracerSpecies = declare_species(["tracer"])


@user_system_parameters
class SystemParameters:
    solid_density: jax.Array

    def bulk_density(self, system):
        return (1 - system.porosity) * self.solid_density


@reaction
class Decay(KineticReaction):
    decay_coefficient: jax.Array

    def rate(self, time, state, system):
        return self.decay_coefficient * state.mobile_pathogen

    def stoichiometry(self, time, state, system):
        return {"mobile_pathogen": -1}


@reaction
class Attachment(KineticReaction):
    attachment_coefficient: jax.Array

    def rate(self, time, state, system):
        return self.attachment_coefficient * state.mobile_pathogen

    def stoichiometry(self, time, state, system):
        bulk_density = system.parameters.bulk_density(system)
        return {
            "mobile_pathogen": -1,
            "attached_pathogen": system.porosity / bulk_density,
        }


@reaction
class Detachment(KineticReaction):
    detachment_coefficient: jax.Array

    def rate(self, time, state, system):
        return self.detachment_coefficient * state.attached_pathogen

    def stoichiometry(self, time, state, system):
        bulk_density = system.parameters.bulk_density(system)
        return {
            "mobile_pathogen": bulk_density / system.porosity,
            "attached_pathogen": -1,
        }


@reaction
class SecondOrderDecay(KineticReaction):
    rate_constant: jax.Array

    def rate(self, time, state, system):
        return self.rate_constant * state.mobile_pathogen**2

    def stoichiometry(self, time, state, system):
        return {"mobile_pathogen": -1}


def _inflow_bcs(inflow):
    return [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=inflow,
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(0.0),
        ),
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.mobile_pathogen,
            fixed_concentration=lambda t: 2.0 * inflow(t),
        ),
    ]


def _pathogen_system(
    *,
    inflow=None,
    bcs=None,
    limiter_type="upwind",
    discharge=lambda t: jnp.array(0.5),
    reactions=None,
    n_cells=40,
):
    """Pathogen transport model on a column with varying area and porosity."""
    cells = Cells.equally_spaced(
        2.0, n_cells, interface_area=jnp.linspace(1.0, 1.5, n_cells + 1)
    )
    if bcs is None:
        bcs = _inflow_bcs(inflow)
    if reactions is None:
        reactions = [
            Attachment(attachment_coefficient=0.5),
            Detachment(detachment_coefficient=0.05),
            Decay(decay_coefficient=0.1),
        ]
    diffusion = jnp.array(1e-4)
    return TransportSystem.build(
        porosity=jnp.linspace(0.3, 0.4, n_cells),
        discharge=discharge,
        cells=cells,
        advection=Advection.build(limiter_type=limiter_type),
        dispersion=Dispersion.build(
            cells=cells,
            dispersivity=jnp.array(0.02),
            pore_diffusion=Species(
                tracer=diffusion, mobile_pathogen=diffusion, attached_pathogen=diffusion
            ),
        ),
        species_is_mobile=Species(
            tracer=True, mobile_pathogen=True, attached_pathogen=False
        ),
        bcs=bcs,
        reactions=reactions,
        parameters=SystemParameters(solid_density=SpatiallyConst(jnp.array(2.65))),
    )


def _zero_state(system):
    zeros = jnp.zeros(system.cells.n_cells)
    return Species(tracer=zeros, mobile_pathogen=zeros, attached_pathogen=zeros)


def _reference_solution(system, y0, t_points, jump_ts=None):
    solver = make_solver(
        t_max=float(t_points[-1]),
        t_points=t_points,
        stepsize_controller=diffrax.PIDController(
            rtol=1e-10, atol=1e-12, jump_ts=jump_ts
        ),
    )
    return solver(y0, system)


def _assert_states_close(actual, expected, atol):
    for name in ("tracer", "mobile_pathogen", "attached_pathogen"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), atol=atol, rtol=0
        )


def test_affine_model_reproduces_rhs():
    """A u + B g(t) must equal the right-hand side for a linear model."""
    system = _pathogen_system(inflow=lambda t: jnp.sin(t))
    y0 = _zero_state(system)
    model = affine_model(system, y0)

    key1, key2 = jax.random.split(jax.random.PRNGKey(42))
    state = jax.tree.map(
        lambda x, k: jax.random.uniform(k, x.shape),
        y0,
        Species(tracer=key1, mobile_pathogen=key2, attached_pathogen=key1),
    )
    flat_state = ravel_pytree(state)[0]
    time = jnp.array(0.7)
    expected = ravel_pytree(system._rhs(time, state))[0]
    actual = model.state_matrix @ flat_state + model.forcing_matrix @ model.forcing(time)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_rhs_splits_into_bc_free_part_and_boundary_inflow():
    """At zero state, the RHS is the BC-free RHS plus the inflow of each BC."""
    system = _pathogen_system(inflow=lambda t: 1.0 + jnp.sin(t))
    zero_state = _zero_state(system)
    time = jnp.array(0.3)

    expected = system._rhs_without_bcs(time, zero_state)
    for bc in system.bcs:
        expected = bc.add_at_boundary(
            expected, bc.rate_at_zero_concentration(time, system)
        )
    actual = system._rhs(time, zero_state)

    np.testing.assert_allclose(ravel_pytree(actual)[0], ravel_pytree(expected)[0])


def test_mixed_system_rhs_splits_into_inflow_and_rest():
    system = MixedSystem.build(
        discharge=2.0,
        inflow_concentration=TracerSpecies(tracer=jnp.array(5.0)),
        volume=jnp.array(10.0),
    )
    state = TracerSpecies(tracer=jnp.array(1.5))
    time = jnp.array(0.0)

    inflow = system._inflow_rate(time, state)
    rest = system._rhs_without_inflow(time, state)
    np.testing.assert_allclose(inflow.tracer, 2.0 / 10.0 * 5.0)
    np.testing.assert_allclose(rest.tracer, -2.0 / 10.0 * 1.5)
    np.testing.assert_allclose(
        system._rhs(time, state).tracer, inflow.tracer + rest.tracer
    )


@pytest.mark.integration
def test_matches_diffrax_piecewise_linear_inflow():
    """Exact for a piecewise-linear inflow with kinks on the output grid."""

    def inflow(t):
        return jnp.clip(1.0 - jnp.abs(t - 1.0), 0.0, None)

    system = _pathogen_system(inflow=inflow)
    y0 = _zero_state(system)
    t_points = jnp.linspace(0.0, 4.0, 41)

    expected = _reference_solution(system, y0, t_points, jump_ts=[0.0, 1.0, 2.0])
    actual = make_expm_solver(t_points=t_points, interpolation="linear")(y0, system)

    np.testing.assert_allclose(actual.ts, t_points)
    assert actual.ys.tracer.shape == (41, system.cells.n_cells)
    _assert_states_close(actual.ys, expected.ys, atol=1e-7)


@pytest.mark.integration
def test_matches_diffrax_pulse_injection():
    """Exact for a piecewise-constant pulse with edges on the output grid."""

    def inflow(t):
        return jnp.where(t < 1.0, 1.0, 0.0)

    system = _pathogen_system(inflow=inflow)
    y0 = _zero_state(system)
    t_points = jnp.linspace(0.0, 4.0, 41)

    expected = _reference_solution(system, y0, t_points, jump_ts=[1.0])
    actual = make_expm_solver(t_points=t_points, interpolation="constant")(y0, system)

    _assert_states_close(actual.ys, expected.ys, atol=1e-7)


@pytest.mark.integration
def test_nonzero_initial_state_and_constant_inflow():
    system = _pathogen_system(inflow=lambda t: 0.3)
    cells = system.cells
    profile = jnp.exp(-((cells.centers - 0.5) ** 2) / 0.01)
    y0 = Species(tracer=profile, mobile_pathogen=2 * profile, attached_pathogen=profile)
    t_points = jnp.linspace(0.0, 2.0, 21)

    expected = _reference_solution(system, y0, t_points)
    actual = make_expm_solver(t_points=t_points)(y0, system)

    _assert_states_close(actual.ys, expected.ys, atol=1e-7)


@pytest.mark.integration
def test_mass_conservation_closed_system():
    """Without reactions and boundary conditions, the total mass stays constant."""
    system = _pathogen_system(bcs=[], reactions=[])
    cells = system.cells
    profile = jnp.where((cells.centers > 0.5) & (cells.centers < 1.0), 1.0, 0.0)
    y0 = Species(tracer=profile, mobile_pathogen=profile, attached_pathogen=profile)
    t_points = jnp.linspace(0.0, 10.0, 51)

    solution = make_expm_solver(t_points=t_points)(y0, system)

    volume = system.porosity * cells.cell_area * cells.face_distances
    for name in ("tracer", "mobile_pathogen", "attached_pathogen"):
        mass = getattr(solution.ys, name) @ volume
        np.testing.assert_allclose(mass, mass[0], rtol=1e-12)


@pytest.mark.integration
def test_mixed_system_against_analytical_solution():
    @reaction
    class TracerDecay(KineticReaction):
        decay_coefficient: jax.Array

        def rate(self, time, state, system):
            return self.decay_coefficient * state.tracer

        def stoichiometry(self, time, state, system):
            return {"tracer": -1}

    discharge, volume, c_in, decay = 2.0, 10.0, 5.0, 0.3
    system = MixedSystem.build(
        reactions=[TracerDecay(decay_coefficient=decay)],
        discharge=discharge,
        inflow_concentration=TracerSpecies(tracer=jnp.array(c_in)),
        volume=jnp.array(volume),
    )
    t_points = jnp.linspace(0.0, 20.0, 11)
    solution = make_expm_solver(t_points=t_points)(
        TracerSpecies(tracer=jnp.array(0.0)), system
    )

    rate = discharge / volume + decay
    steady_state = discharge / volume * c_in / rate
    expected = steady_state * (1 - np.exp(-rate * t_points))
    np.testing.assert_allclose(solution.ys.tracer, expected, rtol=1e-12)


@pytest.mark.integration
def test_gradient_matches_finite_differences():
    def inflow(t):
        return jnp.where(t < 1.0, 1.0, 0.0)

    t_points = jnp.linspace(0.0, 3.0, 31)
    solve = make_expm_solver(t_points=t_points, interpolation="constant")

    def outlet_mass(params):
        attachment, dispersivity = params
        system = _pathogen_system(
            inflow=inflow,
            reactions=[
                Attachment(attachment_coefficient=attachment),
                Decay(decay_coefficient=0.1),
            ],
        )
        system = dataclasses.replace(
            system,
            dispersion=dataclasses.replace(
                system.dispersion,
                dispersivity=dispersivity * jnp.ones(system.cells.n_cells),
            ),
        )
        solution = solve(_zero_state(system), system)
        return solution.ys.mobile_pathogen[:, -1].sum()

    params = jnp.array([0.5, 0.02])
    gradient = jax.grad(outlet_mass)(params)

    eps = 1e-6
    finite_differences = np.array(
        [
            (outlet_mass(params + eps * e) - outlet_mass(params - eps * e)) / (2 * eps)
            for e in jnp.eye(2)
        ]
    )
    np.testing.assert_allclose(gradient, finite_differences, rtol=1e-6)
    assert np.all(np.abs(gradient) > 0)


def test_nonlinear_limiter_raises():
    system = _pathogen_system(inflow=lambda t: 1.0, limiter_type="minmod")
    solve = make_expm_solver(t_points=jnp.linspace(0.0, 1.0, 11))
    with pytest.raises(ValueError, match="upwind"):
        solve(_zero_state(system), system)


def test_unsupported_system_type_raises():
    """Unknown system types are rejected even if their right-hand side is linear."""

    class OtherSystem:
        def _rhs(self, time, state):
            return jax.tree.map(lambda x: -x, state)

    system = OtherSystem()
    y0 = TracerSpecies(tracer=jnp.ones(3))
    with pytest.raises(TypeError, match="OtherSystem"):
        affine_model(system, y0)

    solve = make_expm_solver(t_points=jnp.linspace(0.0, 1.0, 11), check=False)
    with pytest.raises(TypeError, match="OtherSystem"):
        solve(y0, system)


@pytest.mark.integration
@pytest.mark.parametrize(
    "kwargs",
    [
        {"discharge": lambda t: 0.5 + 0.1 * t},
        {"reactions": [SecondOrderDecay(rate_constant=1.0)]},
    ],
    ids=["time-varying-discharge", "nonlinear-reaction"],
)
def test_runtime_check_rejects_unsupported_models(kwargs):
    system = _pathogen_system(inflow=lambda t: 1.0, **kwargs)
    solve = make_expm_solver(t_points=jnp.linspace(0.0, 1.0, 11))
    with pytest.raises(Exception, match="not linear"):
        jax.block_until_ready(solve(_zero_state(system), system))


@pytest.mark.integration
def test_runtime_check_rejects_switching_boundary():
    bcs = [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=1.0,
            is_active=lambda t, system: t < 0.5,
        )
    ]
    system = _pathogen_system(bcs=bcs)
    solve = make_expm_solver(t_points=jnp.linspace(0.0, 1.0, 11))
    with pytest.raises(Exception, match="not linear"):
        jax.block_until_ready(solve(_zero_state(system), system))


def test_uneven_output_times_raise():
    with pytest.raises(ValueError, match="equally spaced"):
        make_expm_solver(t_points=jnp.array([0.0, 1.0, 3.0]))


def test_unknown_interpolation_raises():
    with pytest.raises(ValueError, match="interpolation"):
        make_expm_solver(t_points=jnp.linspace(0.0, 1.0, 3), interpolation="cubic")
