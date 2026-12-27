# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the quadrotor model physics, component catalogues, costs, fleet scaling, and seeds."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation, DesignEvaluator
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.sso import MappingEvaluationMetadata
from examples.application_examples.quadrotor_uav import (
    QUADROTOR_COMPONENTS,
    QuadrotorResult,
    QuadrotorSpeedDiagnostics,
    battery_cost,
    component_hull_facets,
    component_physical_feasibility,
    drone_individual_design_model,
    esc_cost,
    frame_cost,
    motor_cost,
    propeller_cost,
    quadrotor_uav_model,
    reference_design,
    run,
)
from examples.application_examples.uav_seed_search import (
    SeedRepair,
    bridged_deficits,
    repair_seed,
    uav_problem,
    uav_seed_search,
    uav_variant_evaluator,
)

#: Catalogue file name and property names, in column order, of each component. These are the
#: names of the documented catalogue format in ``data/quadrotor_catalogues/README.md``.
_CATALOGUE_PROPERTIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "motor": ("motor_facets.csv", ("kv", "peak_current_a", "mass_g")),
    "frame": ("frame_facets.csv", ("size_in", "mass_g")),
    "esc": ("esc_facets.csv", ("current_rating_a", "mass_g")),
    "battery": ("battery_facets.csv", ("capacity_mah", "maximum_discharge_current_a", "mass_g")),
    "propeller": ("propeller_facets.csv", ("diameter_in", "pitch_in", "mass_g")),
}


def _write_catalogue(
    folder: Path, component: str, points: ArrayLike, normals: ArrayLike, *, file: Path | None = None
) -> None:
    """Write one component catalogue in the documented comma-separated format.

    Parameters
    ----------
    normals : ArrayLike
        Inward unit facet normals, with the shape of ``points``.
    file : Path or None, default=None
        Destination file. None writes the standard component file in ``folder``.
    """
    filename, properties = _CATALOGUE_PROPERTIES[component]
    header = [f"point_{name}" for name in properties] + [f"normal_{name}" for name in properties]
    rows = np.hstack((np.asarray(points, dtype=float), np.asarray(normals, dtype=float)))
    # repr gives the shortest text that reads back to the same double, as in shipped catalogues.
    lines = [",".join(header)] + [",".join(repr(float(value)) for value in row) for row in rows]
    destination = folder / filename if file is None else file
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _component_cost_id(
    value: Callable[[ArrayLike], np.ndarray] | list[float] | int,
) -> str | None:
    """Return the name of a callable cost parameter, or None to let pytest name the others."""
    return getattr(value, "__name__", None)


@pytest.fixture
def component_catalogues(tmp_path: Path) -> Path:
    """Write five box-hull catalogues that bound each component coordinate in ``[1, 5]``."""
    for component, (_, properties) in _CATALOGUE_PROPERTIES.items():
        width = len(properties)
        _write_catalogue(
            tmp_path,
            component,
            np.vstack((np.ones((width, width)), np.full((width, width), 5.0))),
            np.vstack((np.eye(width), -np.eye(width))),
        )
    return tmp_path


def test_reference_design_has_clearance_geometry_and_feasible_components() -> None:
    """The reference design is feasible, with zero clearance and a square-diagonal package width."""
    result = run(results_folder=None)
    assert result.performance.shape == (1, 5)
    assert result.physical_feasibility.shape == (1, 5)
    assert np.all(np.isfinite(result.performance))
    assert np.all(result.physical_feasibility <= 0.0)
    assert result.performance[0, 0] > 1.0
    assert result.performance[0, 1] > 0.0
    assert result.performance[0, 2] > 0.0
    # The package width is frame_size * sqrt(2) + propeller_diameter. Equal five-inch sizes give
    # zero collision clearance.
    assert_allclose(result.performance[0, 3:], [0.0, 5.0 * (np.sqrt(2.0) + 1.0)], atol=1e-12)


def test_payload_scaling_follows_weight_and_ideal_hover_power() -> None:
    """Doubling the weight halves thrust-to-weight and scales hover time by ``2**-1.5``."""
    design = np.array(
        [[2600.0, 48.0, 28.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0]]
    )
    # Component mass is 529 g, so the payloads give 729 g and 1458 g. Thrust is unchanged, and
    # momentum-theory hover power is proportional to weight**1.5.
    light = quadrotor_uav_model(design, 200.0)
    heavy = quadrotor_uav_model(design, 929.0)
    assert_allclose(
        heavy.performance[0, :2] / light.performance[0, :2],
        [0.5, 2.0**-1.5],
        rtol=1e-12,
        atol=1e-12,
    )
    assert heavy.performance[0, 2] < light.performance[0, 2]
    assert_allclose(heavy.performance[0, 3:], light.performance[0, 3:], atol=1e-12)
    assert_allclose(heavy.physical_feasibility, light.physical_feasibility, atol=1e-12)


def test_battery_capacity_scales_hover_time_without_changing_thrust() -> None:
    """Doubling stored charge doubles ideal hover time and keeps the other measures."""
    design = reference_design()
    # Stored energy is charge times voltage. Voltage, weight, and propellers stay fixed.
    baseline = quadrotor_uav_model(design, 200.0)
    design[0, 7] *= 2.0
    doubled = quadrotor_uav_model(design, 200.0)
    assert_allclose(doubled.performance[0, 1] / baseline.performance[0, 1], 2.0, rtol=1e-12)
    assert_allclose(
        doubled.performance[0, [0, 2, 3, 4]], baseline.performance[0, [0, 2, 3, 4]], atol=1e-12
    )


@pytest.mark.parametrize(
    "cost,ratings,direction",
    [
        (motor_cost, [1000, 2000], -1),
        (frame_cost, [2, 4], 1),
        (esc_cost, [10, 20], 1),
        (battery_cost, [1000, 2000], 1),
        (propeller_cost, [2, 4], 1),
    ],
    ids=_component_cost_id,
)
def test_catalogue_costs_follow_rating_trends(
    cost: Callable[[ArrayLike], np.ndarray], ratings: list[float], direction: int
) -> None:
    """Each catalogue cost reads one rating vector and follows it in the fitted direction."""
    costs = cost(ratings)
    assert costs.shape == (2,)
    assert np.all(costs > 0.0)
    assert direction * (costs[1] - costs[0]) > 0.0


def test_frame_cost_uses_the_refit_constant() -> None:
    """A frame costs ``2.7722 * size**2 + 18.855``, the least-squares refit of the supplier rows."""
    # 2.7722 * 25 + 18.855 = 88.16 and 2.7722 * 4 + 18.855 = 29.9438.
    assert_allclose(frame_cost(np.array([5.0, 2.0])), [88.16, 29.9438], rtol=1e-14)


def test_insufficient_thrust_retains_conditional_energy_duration(
    component_catalogues: Path,
) -> None:
    """An overloaded design keeps a positive, charge-proportional hover time but has no speed."""
    design = np.full((1, 13), 2.0)
    overloaded = quadrotor_uav_model(design, 1e6, feasibility_data_folder=component_catalogues)
    # Doubling the charge doubles the conditional duration but restores no missing thrust.
    design[0, 7] = 4.0
    doubled = quadrotor_uav_model(design, 1e6, feasibility_data_folder=component_catalogues)
    assert overloaded.performance[0, 0] < 1.0
    assert doubled.performance[0, 0] < 1.0
    assert overloaded.performance[0, 1] > 0.0
    np.testing.assert_allclose(
        doubled.performance[0, 1] / overloaded.performance[0, 1], 2.0, rtol=1e-12
    )
    np.testing.assert_allclose(overloaded.performance[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(doubled.performance[:, 2], 0.0, atol=1e-12)


@pytest.mark.parametrize("count", [1.5, np.nan, np.inf])
def test_fleet_size_requires_a_finite_integer(count: float) -> None:
    """A fractional or nonfinite fleet count raises before any catalogue loads."""
    with pytest.raises(ValueError, match="number_units"):
        drone_individual_design_model(
            reference_design(),
            payload_mass=200.0,
            number_units=cast(int, count),
            economies_of_scale_factor=0.8,
        )


@pytest.mark.parametrize(
    "exponent",
    [
        complex(-0.1, 0.0),
        np.complex128(0.1j),
        np.array(complex(-0.1, 0.0), dtype=object),
        [-0.1],
        np.array([[-0.1]]),
        np.nan,
        np.inf,
    ],
)
def test_fleet_cost_exponent_requires_a_finite_raw_real_scalar(
    exponent: complex | float | list[float] | np.ndarray, tmp_path: Path
) -> None:
    """A complex, nonscalar, or nonfinite cost exponent raises before any catalogue loads."""
    # A complex exponent, even with a zero imaginary part, would give complex monetary costs.
    with pytest.raises(ValueError, match="economies_of_scale_factor"):
        drone_individual_design_model(
            np.full((1, 13), 2.0),
            payload_mass=0.0,
            number_units=2,
            economies_of_scale_factor=cast(float, exponent),
            feasibility_data_folder=tmp_path / "unavailable",
        )


@pytest.mark.parametrize("exponent", [0.5, np.float64(0.5), np.array(0.5)])
def test_finite_real_scalar_exponent_preserves_manual_fleet_quantity_scaling(
    exponent: complex | float | list[float] | np.ndarray, component_catalogues: Path
) -> None:
    """Each real scalar form of the exponent 1/2 scales four aircraft costs by 16 or 8."""
    # All ratings equal two, inside the [1, 5] hulls. Four aircraft use sixteen motors and
    # propellers, so 4 * sqrt(16) = 16. The other components give 4 * sqrt(4) = 8.
    design = np.full((1, 13), 2.0)
    single = drone_individual_design_model(
        design,
        payload_mass=0.0,
        number_units=1,
        economies_of_scale_factor=0.0,
        feasibility_data_folder=component_catalogues,
    )
    fleet = drone_individual_design_model(
        design,
        payload_mass=0.0,
        number_units=4,
        economies_of_scale_factor=cast(float, exponent),
        feasibility_data_folder=component_catalogues,
    )
    assert np.isrealobj(fleet.performance)
    assert np.all(np.isfinite(fleet.performance))
    np.testing.assert_allclose(
        fleet.performance[:, :5] / single.performance[:, :5],
        [[16.0, 8.0, 8.0, 8.0, 16.0]],
        rtol=1e-12,
    )
    np.testing.assert_allclose(fleet.performance[:, 5:], single.performance[:, 5:], rtol=1e-12)


def test_system_and_fleet_use_all_injected_component_catalogues(tmp_path: Path) -> None:
    """Both model entry points score designs with all injected component catalogues."""
    two_dimensional_points = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 3.0]])
    two_dimensional_normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    three_dimensional_points = np.array(
        [
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0],
        ]
    )
    three_dimensional_normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    for component, (_, properties) in _CATALOGUE_PROPERTIES.items():
        two_dimensional = len(properties) == 2
        points = two_dimensional_points if two_dimensional else three_dimensional_points
        normals = two_dimensional_normals if two_dimensional else three_dimensional_normals
        _write_catalogue(tmp_path, component, points, normals)

    # The box [1, 3] gives the signed distance -1 at 2 and +1 at 4 for every component.
    designs = np.array([[2.0] * 13, [4.0] * 13])
    expected = [[-1.0] * 5, [1.0] * 5]
    system = quadrotor_uav_model(designs, 0.0, feasibility_data_folder=tmp_path)
    fleet = drone_individual_design_model(
        designs,
        payload_mass=0.0,
        number_units=2,
        economies_of_scale_factor=0.0,
        feasibility_data_folder=tmp_path,
    )
    np.testing.assert_allclose(system.physical_feasibility, expected, atol=1e-12)
    np.testing.assert_allclose(fleet.physical_feasibility, expected, atol=1e-12)


def test_replaced_catalogue_file_takes_effect_at_the_next_call(tmp_path: Path) -> None:
    """The catalogue cache reads a replaced file again, so scores follow the current file."""

    def save_square_hull(file: Path, upper: float) -> None:
        """Write the square frame hull ``[1, upper]^2`` with inward unit normals."""
        _write_catalogue(
            file.parent,
            "frame",
            [[1.0, 0.0], [upper, 0.0], [0.0, 1.0], [0.0, upper]],
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            file=file,
        )

    # The hull [1, 3]^2 puts the frame design (4, 4) one unit outside; [1, 5]^2 one unit inside.
    catalogue = tmp_path / "frame_facets.csv"
    save_square_hull(catalogue, 3.0)
    design = np.array([[4.0, 4.0]])
    before = component_physical_feasibility("frame", design, data_folder=tmp_path)
    replacement = tmp_path / "replacement.csv"
    save_square_hull(replacement, 5.0)
    replacement.replace(catalogue)
    after = component_physical_feasibility("frame", design, data_folder=tmp_path)
    np.testing.assert_allclose(before, [1.0], atol=1e-12)
    np.testing.assert_allclose(after, [-1.0], atol=1e-12)


# A valid frame file has the headers point_size_in,point_mass_g,normal_size_in,normal_mass_g.
# Swapped headers would silently exchange the two property columns of every facet.
@pytest.mark.parametrize(
    "text, message",
    [
        ("point_mass_g,point_size_in,normal_size_in,normal_mass_g\n1.0,0.0,1.0,0.0\n", "headers"),
        ("point_size_in,point_mass_g,normal_size_in,normal_mass_g\n1.0,0.0,1.0\n", "4 values"),
        ("point_size_in,point_mass_g,normal_size_in,normal_mass_g\n1.0,inf,1.0,0.0\n", "nonfinite"),
        ("point_size_in,point_mass_g,normal_size_in,normal_mass_g\n", "no facet rows"),
    ],
    ids=["swapped-headers", "short-row", "infinite-value", "no-rows"],
)
def test_malformed_catalogue_file_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    """A frame catalogue with wrong headers, a short row, a nonfinite value, or no rows raises."""
    (tmp_path / "frame_facets.csv").write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=message):
        component_physical_feasibility("frame", [[4.0, 4.0]], data_folder=tmp_path)


def test_quadrotor_result_snapshot_is_owned_equal_and_pickle_readonly() -> None:
    """A result owns copies of its arrays and stays equal and read-only after pickling."""
    source = np.array([[1.0, 2.0]])
    speeds = np.array([3.0])
    diagnostics = QuadrotorSpeedDiagnostics(speeds, np.array([4.0]), np.array([False]), speeds)
    result = QuadrotorResult(source, np.array([[-1.0, -2.0]]), diagnostics)
    source[:] = 7.0
    speeds[:] = 7.0
    assert_allclose(result.performance, [[1.0, 2.0]], atol=1e-12)
    assert_allclose(result.speed_diagnostics.accepted_rotational_speed, [3.0], atol=1e-12)
    restored = pickle.loads(pickle.dumps(result))
    assert restored == result
    with pytest.raises(ValueError):
        restored.performance[0, 0] = 9.0
    with pytest.raises(ValueError):
        restored.speed_diagnostics.accepted_rotational_speed[0] = 9.0


def test_low_speed_constant_activates_the_voltage_speed_bound() -> None:
    """A 1000 rpm/V motor reaches its no-load speed ``Kv*V/60`` before its torque limit."""
    design = reference_design()
    design[0, 0] = 1000.0
    # The torque-limited speed is about 1248 rev/s. The no-load bounds are 400 rev/s at 24 V and
    # 200 rev/s at 12 V, so the voltage sets the speed. At the no-load speed the back-EMF equals
    # the supply voltage, so no torque remains. Thrust grows with the squared speed.
    full = quadrotor_uav_model(design, 200.0)
    half = quadrotor_uav_model(design, 200.0, battery_voltage=12.0)
    for result, voltage in ((full, 24.0), (half, 12.0)):
        speeds = result.speed_diagnostics
        np.testing.assert_array_equal(speeds.voltage_bound_active, [True])
        assert_allclose(speeds.no_load_speed_bound, [1000.0 * voltage / 60.0], rtol=1e-12)
        assert_allclose(speeds.accepted_rotational_speed, speeds.no_load_speed_bound, rtol=1e-12)
    assert_allclose(
        half.speed_diagnostics.torque_limited_speed,
        full.speed_diagnostics.torque_limited_speed,
        rtol=1e-12,
    )
    assert_allclose(half.performance[0, 0] / full.performance[0, 0], 0.25, rtol=1e-12)


def test_battery_voltage_scales_hover_time_while_the_speed_bound_is_inactive() -> None:
    """Doubling the voltage doubles the hover time while the speed bound is inactive."""
    # The torque-limited speed, about 774 rev/s, stays below the bound 2600 * 24 / 60 = 1040 rev/s.
    baseline = quadrotor_uav_model(reference_design(), 200.0)
    doubled = quadrotor_uav_model(reference_design(), 200.0, battery_voltage=48.0)
    assert not np.any(baseline.speed_diagnostics.voltage_bound_active)
    assert_allclose(doubled.performance[0, 1] / baseline.performance[0, 1], 2.0, rtol=1e-12)
    assert_allclose(
        doubled.performance[0, [0, 2, 3, 4]], baseline.performance[0, [0, 2, 3, 4]], atol=1e-12
    )


class _HalfSquareEvaluator:
    """Return the deficits ``x - 0.5`` of two-variable designs with thrust-to-weight two."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the deficits ``[x0 - 0.5, -1, x1 - 0.5]``, physical deficit -1, and T/W 2."""
        designs = np.asarray(samples, dtype=np.float64)
        count = len(designs)
        performance = np.column_stack(
            (designs[:, 0] - 0.5, np.full(count, -1.0), designs[:, 1] - 0.5)
        )
        output = MappingEvaluationMetadata(
            np.full((count, 1), 2.0), np.empty((count, 0)), None, np.ones(1), np.ones(0)
        )
        return DesignEvaluation(performance, np.full((count, 1), -1.0), output)


def test_thrust_bridge_raises_only_positive_speed_deficits() -> None:
    """The bridge adds ``1 - T/W`` only to positive speed deficits below hover and keeps signs."""
    # Row 0 has T/W 0.5 and speed deficit 0.3, so the bridge gives 0.8. Row 1 has a satisfied
    # speed deficit. Row 2 hovers (T/W 1.2). Infinite deficits become -1 and +1.
    count = 3
    evaluation = DesignEvaluation(
        np.array([[0.0, -np.inf, 0.3], [0.0, -np.inf, -0.2], [0.0, -np.inf, 0.3]]),
        np.array([[np.inf], [-1.0], [-2.0]]),
        MappingEvaluationMetadata(
            np.array([[0.5], [0.5], [1.2]]), np.empty((count, 0)), None, np.ones(1), np.ones(0)
        ),
    )
    assert_allclose(
        bridged_deficits(evaluation),
        [[0.0, -1.0, 0.8, 1.0], [0.0, -1.0, -0.2, -1.0], [0.0, -1.0, 0.3, -2.0]],
        atol=1e-15,
    )


def test_qualified_start_skips_the_repair() -> None:
    """A start whose deficits are all nonpositive becomes a seed without a repair call."""

    def unusable_repair(
        evaluator: DesignEvaluator, start: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> SeedRepair:
        """Fail the test if the search calls the repair."""
        raise AssertionError("a qualified start must not be repaired")

    result = uav_seed_search(
        _HalfSquareEvaluator(),
        [0.0, 0.0],
        [1.0, 1.0],
        maximum_attempts=1,
        number_seeds=1,
        initial_samples=[[0.2, 0.1]],
        repair=unusable_repair,
    )
    assert result.complete
    assert result.repairs == (None,)
    assert_allclose(result.seeds, [[0.2, 0.1]])
    assert_allclose(result.best_candidate, [0.2, 0.1])


@pytest.mark.parametrize("variant", [2, 4], ids=["racer", "spot-sprayer"])
def test_stored_failing_start_is_repaired_and_checked_independently(variant: int) -> None:
    """The default repair turns the failing racer and spot-sprayer starts into checked seeds."""
    # The stored racer reaches T/W of about 4.6, below its requirement of five. The stored
    # spot-sprayer has thrust below weight, so its speed is zero, a plateau without a gradient.
    # The default phase I repair minimizes an upper bound on all constraint deficits.
    problem = uav_problem()
    result = uav_seed_search(
        uav_variant_evaluator(problem, variant),
        problem.design_lower,
        problem.design_upper,
        maximum_attempts=1,
        number_seeds=1,
        initial_samples=problem.initial_designs[variant : variant + 1],
    )
    initial_residual = result.initial_residuals[0]
    final_residual = result.residuals[0]
    assert initial_residual is not None
    assert np.max(initial_residual) > 0.0
    assert result.attempts == 1
    assert result.repairs[0] is not None
    assert result.complete
    assert result.seeds.shape == (1, 13)
    seed = result.seeds[0]
    assert final_residual is not None
    assert np.all(final_residual <= 0.0)
    assert np.all((problem.design_lower <= seed) & (seed <= problem.design_upper))
    assert result.repairs[0].largest_deficit == np.max(final_residual)


def test_phase_one_repair_keeps_the_best_design_without_repeat_evaluations() -> None:
    """A limited repair keeps the best measured margin even when the last step loses it."""
    # SLSQP differences the 13 design coordinates and the margin s. The step in s leaves the
    # design unchanged, so the repair must answer it from the base deficits. Three iterations
    # end at the iteration limit, so no stationarity check adds rows.
    problem = uav_problem()
    inner = uav_variant_evaluator(problem, 2)
    rows: list[bytes] = []
    maxima: list[float] = []

    class RecordingEvaluator:
        """Record every evaluated design row and forward it to the racer evaluator."""

        def evaluate(self, designs: ArrayLike) -> DesignEvaluation:
            """Record the rows of one call, then evaluate them with the racer evaluator."""
            values = np.asarray(designs, dtype=np.float64)
            rows.extend(row.tobytes() for row in values)
            evaluation = inner.evaluate(values)
            maxima.extend(np.max(bridged_deficits(evaluation), axis=1).tolist())
            return evaluation

    repair = repair_seed(
        RecordingEvaluator(),
        problem.initial_designs[2],
        problem.design_lower,
        problem.design_upper,
        options=ScipyMinimizeOptions(method="SLSQP", scipy_options={"maxiter": 3}),
    )
    assert len(rows) > 3 * 13
    assert len(set(rows)) == len(rows)
    assert repair.largest_deficit == min(maxima)
    assert maxima[rows.index(repair.design.tobytes())] == repair.largest_deficit


@pytest.mark.parametrize("attempts,seeds", [(-1, 1), (1, 0), (1.5, 1), (True, 1)])
def test_invalid_seed_search_budget_raises(attempts: int | float, seeds: int) -> None:
    """A negative, fractional, or Boolean attempt count, or a zero seed target, raises."""
    with pytest.raises(ValueError, match="budget"):
        uav_seed_search(
            _HalfSquareEvaluator(),
            [0.0, 0.0],
            [1.0, 1.0],
            maximum_attempts=cast(int, attempts),
            number_seeds=cast(int, seeds),
            initial_samples=[[0.2, 0.1]],
        )


def test_preloaded_hulls_give_the_scores_of_the_catalogue_files() -> None:
    """Preloaded catalogue facets give the same scores and measures as the per-call file check."""
    designs = uav_problem().initial_designs
    hulls = {name: component_hull_facets(name) for name in QUADROTOR_COMPONENTS}
    checked = quadrotor_uav_model(designs, 100.0)
    preloaded = quadrotor_uav_model(designs, 100.0, hulls=hulls)
    # Both paths apply the same arithmetic to the same values, so the results are equal exactly.
    np.testing.assert_array_equal(preloaded.physical_feasibility, checked.physical_feasibility)
    np.testing.assert_array_equal(preloaded.performance, checked.performance)
    for name, definition in QUADROTOR_COMPONENTS.items():
        block = designs[:, definition.columns]
        np.testing.assert_array_equal(
            component_physical_feasibility(name, block, hull=hulls[name]),
            component_physical_feasibility(name, block),
        )
