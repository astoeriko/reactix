import jax.numpy as jnp
import jax
import numpy as np
import pytest
import equinox as eqx
import xarray as xr
from scipy.special import erfc

from reactix import (
    Advection,
    Cells,
    Dispersion,
    FixedConcentrationBoundary,
    TransportSystem,
    make_solver,
    declare_species,
    KineticReaction,
    reaction,
    SpatiallyVarying,
    SpatiallyConst,
    user_system_parameters,
)

TracerSpecies = declare_species(["tracer"])
Species = declare_species(["tracer", "reactive_tracer"])


@user_system_parameters
class SystemParameters:
    solid_density: jax.Array


def test_user_system_parameters_const():
    """Test construction of user-defined system parameters with constant value."""
    params = SystemParameters(solid_density=SpatiallyConst(jnp.array(2.65)))
    # TODO: Does this need to be an array?
    # If so, can I enforce this, or give an error if the user does not provide an array?
    assert params.solid_density == 2.65
    assert params.solid_density.shape == ()


def test_user_system_parameters_varying():
    """Test construction of user-defined system parameters with spatially varying value."""
    params = SystemParameters(solid_density=SpatiallyVarying(jnp.array([2.65, 2.7, 2.5])))
    assert params.solid_density.shape == (3,)


def test_cells_equally_spaced_geometry():
    """Test that equally_spaced creates correct cell geometry."""
    cells = Cells.equally_spaced(length=10.0, n_cells=5)

    assert cells.n_cells == 5
    # Nodes should span [0, 10] with 6 nodes for 5 cells
    assert len(cells.nodes) == 6
    assert cells.nodes[0] == 0.0
    assert cells.nodes[-1] == 10.0
    # Check equal spacing
    np.testing.assert_allclose(jnp.diff(cells.nodes), 2.0)
    # Check cell centers are at midpoints
    assert len(cells.centers) == 5
    np.testing.assert_allclose(cells.centers, jnp.array([1.0, 3.0, 5.0, 7.0, 9.0]))


def test_system_discharge_function_from_scalar():
    """Test that System.build converts scalar discharge to function."""
    Species = declare_species(["tracer"])
    cells = Cells.equally_spaced(10.0, 5)

    system = TransportSystem.build(
        cells=cells,
        advection=Advection(),
        dispersion=Dispersion.build(
            cells=cells,
            dispersivity=jnp.array(0.1),
            pore_diffusion=TracerSpecies(
                tracer=jnp.array(1e-9 * 3600 * 24),
            ),
        ),
        discharge=jnp.array(0.5),  # scalar, not a function
        porosity=jnp.array(0.3),
        species_is_mobile=Species(tracer=True),
    )

    # discharge_fn should work with time as input
    result = system.discharge(time=jnp.array(5.0))
    assert result == 0.5


def test_transport_system_linear_solver_configuration():
    cells = Cells.equally_spaced(10.0, 4)
    system = TransportSystem.build(
        cells=cells,
        advection=Advection(),
        dispersion=Dispersion.build(
            cells=cells,
            dispersivity=jnp.array(0.1),
            pore_diffusion=Species(
                tracer=jnp.array(1e-9),
                reactive_tracer=jnp.array(2e-9),
            ),
        ),
        discharge=jnp.array(0.5),
        porosity=jnp.full(cells.n_cells, 0.3),
        species_is_mobile=Species(tracer=True, reactive_tracer=True),
    )
    linear_solver = system.make_linear_solver()
    state = Species(
        tracer=jnp.arange(cells.n_cells, dtype=jnp.float64),
        reactive_tracer=jnp.arange(cells.n_cells, dtype=jnp.float64) + 10,
    )

    flattened = linear_solver.flatten(state)
    restored = linear_solver.unflatten(flattened)

    assert linear_solver.lower == 2 * system.n_species
    assert linear_solver.upper == 2 * system.n_species
    np.testing.assert_array_equal(restored.tracer, state.tracer)
    np.testing.assert_array_equal(restored.reactive_tracer, state.reactive_tracer)

@pytest.mark.integration
def test_tracer():
    cells = Cells.equally_spaced(10, 200)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=TracerSpecies(
            tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection(limiter_type="minmod")
    bcs = [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
    ]
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(1 / 365),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        species_is_mobile=TracerSpecies(tracer=True),
    )
    t_points = jnp.linspace(0, 1000, 123)
    solver = make_solver(t_max=1000, t_points=t_points, rtol=1e-3, atol=1e-3)
    val0 = jnp.zeros(cells.n_cells)
    state = TracerSpecies(
        tracer=val0,
    )
    solution = solver(state, system)
    assert solution.ys.tracer.shape == (123, 200)
    np.testing.assert_allclose(solution.ys.tracer[-1, 0], 10, rtol=1e-3)


def ogata_banks_solution(t, x, u, D, c0):
    """Evaluate analytical solution for 1-D advective-dispersive transport

    The solution is for homogeneous coefficients, steady-state conditions
    and a fixed-concentration (Dirichlet) boundary condition at the left domain
    boundary.

    References
    ----------
    Ogata, A., & Banks, R. B. (1961). A solution of the differential equation of
        longitudinal dispersion in porous media (411-A; Geological Survey
        Professional Paper). U.S. Geological Survey. https://doi.org/10.3133/pp411A
    """
    return (
        c0
        / 2
        * (erfc((x - u * t) / (2 * np.sqrt(D * t))) + np.exp(u * x / D) * erfc((x + u * t) / (2 * np.sqrt(D * t))))
    )


@pytest.mark.integration
def test_against_analytical_solution():
    """Compare numerical solution with analytical Ogata-Banks solution"""
    cells = Cells.equally_spaced(10, 200)
    dispersivity = 0.5
    pore_diffusion = 1e-9 * 3600 * 24
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(dispersivity),
        pore_diffusion=TracerSpecies(
            tracer=jnp.array(pore_diffusion),
        ),
    )
    advection = Advection(limiter_type="minmod")
    c0 = 10.0
    bcs = [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(c0),
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(0.0),
        ),
    ]
    porosity = 0.3
    discharge = 1 / 365
    system = TransportSystem.build(
        porosity=jnp.array(porosity),
        discharge=lambda t: jnp.array(discharge),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        species_is_mobile=TracerSpecies(tracer=True),
    )
    t_points = jnp.linspace(0, 500, 123)
    solver = make_solver(t_max=500, t_points=t_points, rtol=1e-3, atol=1e-3)
    val0 = jnp.zeros(cells.n_cells)
    state = TracerSpecies(
        tracer=val0,
    )
    solution = solver(state, system)
    velocity = discharge / porosity
    D = dispersivity * velocity + pore_diffusion
    analytical_solution = ogata_banks_solution(
        t=xr.DataArray(np.array(solution.ts), dims="time"),
        x=xr.DataArray(np.array(cells.centers), dims="x"),
        u=velocity,
        D=D,
        c0=c0,
    )
    # Compare breakthrough curve
    np.testing.assert_allclose(
        actual=solution.ys.tracer[:, 50],
        desired=analytical_solution.isel(x=50),
        rtol=0.02,
        atol=1e-3,
    )
    # Compare concentration profile, cutting the right edge due to boundary effects
    np.testing.assert_allclose(
        actual=solution.ys.tracer[-1, :-25],
        desired=analytical_solution.isel(time=-1, x=slice(None, -25)),
        rtol=0.02,
        atol=1e-3,
    )

@pytest.mark.integration
def test_negative_velocity():
    cells = Cells.equally_spaced(10, 200)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=TracerSpecies(
            tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection(limiter_type="minmod")
    bcs = [
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(5.0),
        ),
    ]
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(-1 / 365),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        species_is_mobile=TracerSpecies(tracer=True),
    )
    t_points = jnp.linspace(0, 1000, 123)
    solver = make_solver(t_max=1000, t_points=t_points, rtol=1e-3, atol=1e-3)
    val0 = jnp.zeros(cells.n_cells)
    state = TracerSpecies(
        tracer=val0,
    )
    solution = solver(state, system)
    assert solution.ys.tracer.shape == (123, 200)
    np.testing.assert_allclose(solution.ys.tracer[-1, -1], 10, rtol=1e-3)


def test_duplicate_boundaries():
    cells = Cells.equally_spaced(10, 200)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=TracerSpecies(
            tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection(limiter_type="minmod")
    bcs = [
        FixedConcentrationBoundary(
            is_active=lambda t, system: t < 1000,
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            is_active=lambda t, system: t >= 500,
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(3.0),
        ),
    ]
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(1 / 365),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        species_is_mobile=TracerSpecies(tracer=True),
    )
    t_points = jnp.linspace(0, 1000, 123)
    solver = make_solver(t_max=1000, t_points=t_points, rtol=1e-3, atol=1e-3)
    val0 = jnp.zeros(cells.n_cells)
    state = TracerSpecies(
        tracer=val0,
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="Duplicate"):
        solver(state, system)

@pytest.mark.integration
def test_immobile_species():
    k_dec = 1 / 500
    reactions = [FirstOrderDecay(decay_coefficient=k_dec)]
    n_cells = 200
    cells = Cells.equally_spaced(10, n_cells, interface_area=None)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=Species(
            tracer=jnp.array(1e-9 * 3600 * 24),
            reactive_tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection.build(
        limiter_type="minmod",
    )
    bcs = [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(3.0),
        ),
    ]
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(k_dec),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        reactions=reactions,
        species_is_mobile=Species(tracer=True, reactive_tracer=False),
    )
    t_points = jnp.linspace(0, 8000, 123)
    solver = make_solver(t_max=8000, t_points=t_points, rtol=1e-5, atol=1e-5)
    val0 = jnp.zeros(cells.n_cells)
    c0 = 5
    state = Species(tracer=val0, reactive_tracer=jnp.ones(n_cells) * c0)
    solution = solver(state, system)

    # Check that the concentration is still uniform throughout the domain
    # after some simulation time
    np.testing.assert_allclose(
        solution.ys.reactive_tracer[50, :],
        solution.ys.reactive_tracer[50, 0],
        atol=1e-6,
    )

    # Check that the concentration of the immobile reactive tracer at a fixed
    # location decreases exponentially over time
    np.testing.assert_allclose(solution.ys.reactive_tracer[:, 1], c0 * np.exp(-k_dec * solution.ts), atol=1e-3)


def test_bc_for_immobile_species():
    cells = Cells.equally_spaced(10, 200)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=TracerSpecies(
            tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection(limiter_type="minmod")
    bcs = [
        FixedConcentrationBoundary(
            is_active=lambda t, system: t < 1000,
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
    ]
    with pytest.raises(ValueError, match="Cannot apply boundary condition to immobile species."):
        TransportSystem.build(
            porosity=jnp.array(0.3),
            discharge=lambda t: jnp.array(1 / 365),
            cells=cells,
            advection=advection,
            dispersion=dispersion,
            bcs=bcs,
            species_is_mobile=TracerSpecies(tracer=False),
        )

@pytest.mark.integration
def test_mass_conservation():
    """Test that the total mass in the system does not change with no-flux boundaries

    This also needs to hold in a system with unequl cell sizes.
    """
    areas = jnp.linspace(0, 0.1, 201) + 1
    cells = Cells.equally_spaced(10, 200, interface_area=areas)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=TracerSpecies(
            tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection(limiter_type="minmod")
    bcs = []
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(1 / 100) * jnp.cos(2 * np.pi * 1 / 100 * t),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        species_is_mobile=TracerSpecies(tracer=True),
    )
    t_points = jnp.linspace(0, 1000, 123)
    solver = make_solver(t_max=1000, t_points=t_points, rtol=1e-3, atol=1e-3)
    val0 = jnp.zeros(cells.n_cells)
    val0 = val0.at[50:150].set(5)
    state = TracerSpecies(
        tracer=val0,
    )
    solution = solver(state, system)
    y = xr.DataArray(solution.ys.tracer, dims=("time", "x"))
    vol = xr.DataArray(np.array(cells.cell_area) * np.array(cells.face_distances), dims="x")
    np.testing.assert_allclose((y * vol).sum("x"), (val0 * vol).sum(), rtol=1e-6)


@reaction
class FirstOrderDecay(KineticReaction):
    decay_coefficient: jax.Array

    def rate(self, time, state, system):
        return self.decay_coefficient * state.reactive_tracer

    def stoichiometry(self, time, state, system):
        return {
            "reactive_tracer": -1,
        }

@pytest.mark.integration
def test_reactive_tracer_constant_param():
    reactions = [FirstOrderDecay(decay_coefficient=1 / 100)]
    n_cells = 200
    cells = Cells.equally_spaced(10, n_cells, interface_area=None)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=Species(
            tracer=jnp.array(1e-9 * 3600 * 24),
            reactive_tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection.build(
        limiter_type="minmod",
    )
    bcs = [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(3.0),
        ),
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.reactive_tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.reactive_tracer,
            fixed_concentration=lambda t: jnp.array(3.0),
        ),
    ]
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(1 / 100),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        reactions=reactions,
        species_is_mobile=Species(tracer=True, reactive_tracer=True),
    )
    t_points = jnp.linspace(0, 8000, 123)
    solver = make_solver(t_max=8000, t_points=t_points, rtol=1e-5, atol=1e-5)
    val0 = jnp.zeros(cells.n_cells)
    state = Species(tracer=val0, reactive_tracer=val0)
    solution = solver(state, system)
    assert solution.ys.reactive_tracer.shape == (123, 200)

    # Check the steady state profile against the analytical solution for a system
    # without dispersion (advection + decay only)
    x = system.cells.centers
    velocity = system.discharge(0) / system.porosity
    travel_time = x / velocity
    c0 = np.array(system.bcs[2].fixed_concentration(-1))
    analytical_solution = c0 * np.exp(-reactions[0].decay_coefficient * travel_time)
    np.testing.assert_allclose(solution.ys.reactive_tracer[-1, :], analytical_solution, rtol=0.1, atol=0.01)

@pytest.mark.integration
def test_reactive_tracer_variable_param():
    n_cells = 200
    decay_coefficient = jnp.ones(n_cells)
    decay_coefficient = decay_coefficient.at[100:].set(2)
    reactions = [FirstOrderDecay(decay_coefficient=SpatiallyVarying(decay_coefficient / 100))]
    cells = Cells.equally_spaced(10, n_cells, interface_area=None)
    dispersion = Dispersion.build(
        cells=cells,
        dispersivity=jnp.array(0.1),
        pore_diffusion=Species(
            tracer=jnp.array(1e-9 * 3600 * 24),
            reactive_tracer=jnp.array(1e-9 * 3600 * 24),
        ),
    )
    advection = Advection.build(
        limiter_type="minmod",
    )
    bcs = [
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.tracer,
            fixed_concentration=lambda t: jnp.array(3.0),
        ),
        FixedConcentrationBoundary(
            boundary="left",
            species_selector=lambda s: s.reactive_tracer,
            fixed_concentration=lambda t: jnp.array(10.0),
        ),
        FixedConcentrationBoundary(
            boundary="right",
            species_selector=lambda s: s.reactive_tracer,
            fixed_concentration=lambda t: jnp.array(3.0),
        ),
    ]
    system = TransportSystem.build(
        porosity=jnp.array(0.3),
        discharge=lambda t: jnp.array(1 / 100),
        cells=cells,
        advection=advection,
        dispersion=dispersion,
        bcs=bcs,
        reactions=reactions,
        species_is_mobile=Species(tracer=True, reactive_tracer=True),
    )
    t_points = jnp.linspace(0, 8000, 123)
    solver = make_solver(t_max=8000, t_points=t_points, rtol=1e-5, atol=1e-5)
    val0 = jnp.zeros(cells.n_cells)
    state = Species(tracer=val0, reactive_tracer=val0)
    solution = solver(state, system)
    assert solution.ys.reactive_tracer.shape == (123, 200)

    # Make sure that the concentration decreases over the steady state profile
    profile = solution.ys.reactive_tracer[-1, :]
    assert profile[20] < profile[10]

    # Make sure the the concentration decrease is stronger where the decay
    # coefficient is higher
    ratio_high_decay = profile[120] / profile[110]
    ratio_low_decay = profile[20] / profile[10]
    assert ratio_high_decay < ratio_low_decay
