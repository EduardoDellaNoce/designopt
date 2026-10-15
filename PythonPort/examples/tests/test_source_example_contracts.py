"""Check example outputs, real-input validation, and independent stored results.

Use formula-based designs, bounded work, controlled catalogue files, and source-array
mutations to
verify observable behavior.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from examples.application_examples.engineering_applications import (
    bead_slide_time,
    car_crash_2d,
    car_crash_5d,
    solve_brachistochrone,
)
from examples.application_examples.quadrotor_uav import (
    QuadrotorResult,
    battery_cost,
    component_physical_feasibility,
    esc_cost,
    frame_cost,
    motor_cost,
    propeller_cost,
    quadrotor_uav_model,
    reference_design,
)
from examples.application_examples.truss_analysis import run_tube_designs
from examples.simple_examples.data_to_model_to_solution_space import noise_free_system
from examples.simple_examples.geometric_models import two_ellipses_requirement_space
from examples.simple_examples.point_optimization import (
    himmelblau,
    run_constrained_workflows,
    weighted_paraboloid,
)
from examples.simple_examples.visualize_benchmark_functions import (
    compute_benchmark_statistics,
    plot_benchmark,
    plot_benchmark_2d_projection,
    plot_benchmark_2d_surface,
)
from examples.tutorials.starting_recipes import run_budget_limited_point, run_point, run_region
from examples.tutorials.tutorial_01_system_mapping import run as mapping_lesson
from examples.tutorials.tutorial_02_box_solution_space import run as box_lesson
from examples.tutorials.tutorial_03_surrogate_model import run as surrogate_lesson
from examples.tutorials.tutorial_05_compensation import run as compensation_lesson
from examples.tutorials.tutorial_06_point_optimization import run as point_lesson
from examples.tutorials.tutorial_07_batch_analysis import run as batch_lesson
from examples.tutorials.tutorial_08_requirement_spaces import run as requirement_lesson
from examples.tutorials.tutorial_09_component_solution_space import run as component_lesson


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
@pytest.mark.parametrize(
    "model,width",
    [
        (lambda designs: car_crash_2d(designs, [1000.0, 0.5, 0.25, 10.0]), 2),
        (lambda designs: car_crash_5d(designs, 10.0), 5),
        (himmelblau, 2),
        (weighted_paraboloid, 4),
        (noise_free_system, 3),
        (frame_cost, 2),
        (motor_cost, 3),
        (esc_cost, 2),
        (battery_cost, 3),
        (propeller_cost, 3),
    ],
)
def test_physical_and_objective_examples_require_raw_real_designs(
    imaginary: float,
    object_dtype: bool,
    model: Callable[[object], object],
    width: int,
) -> None:
    """Complex inputs, including zero-imaginary object entries, must be rejected before
    conversion
    can remove their complex type.
    """
    values = np.full((1, width), complex(1.0, imaginary), dtype=object if object_dtype else complex)
    with pytest.raises(ValueError, match="real"):
        model(values)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
def test_curve_height_counterpart_rejects_raw_complex_values(
    imaginary: float,
    object_dtype: bool,
) -> None:
    """A caller-provided curve rejects complex curve heights before real-valued conversion."""
    with pytest.raises(ValueError, match="real"):
        bead_slide_time(
            [
                lambda points: np.asarray(
                    1.0 - points + imaginary * 1j, dtype=object if object_dtype else complex
                )
            ],
            [1.0, 1.0, 9],
        )


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
def test_ellipse_parameters_require_raw_real_values(
    imaginary: float,
    object_dtype: bool,
) -> None:
    """Both ellipse definitions preserve complex-input validation."""
    parameters = np.array([[0, 0, 1, 1, 0]] * 2, dtype=object if object_dtype else complex)
    parameters[0, 0] = complex(0.0, imaginary)
    with pytest.raises(ValueError, match="system_parameters"):
        two_ellipses_requirement_space([[0.0, 0.0]], parameters)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
@pytest.mark.parametrize("object_dtype", [False, True])
def test_crash_and_bead_parameter_vectors_require_raw_real_values(
    imaginary: float,
    object_dtype: bool,
) -> None:
    """Complex shared physical parameters retain their type before conversion."""
    dtype = object if object_dtype else complex
    crash_parameters = np.array([1000.0, 0.5, 0.25, 10.0], dtype=dtype)
    crash_parameters[0] = complex(1000.0, imaginary)
    with pytest.raises(ValueError, match="system_parameters"):
        car_crash_2d([[100.0, 200.0]], crash_parameters)
    bead_parameters = np.array([1.0, 1.0, 9.0], dtype=dtype)
    bead_parameters[0] = complex(1.0, imaginary)
    with pytest.raises(ValueError, match="system_parameters"):
        bead_slide_time([lambda points: 1.0 - points], bead_parameters)


@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_crash_speed_and_quadrotor_payload_require_real_scalars(imaginary: float) -> None:
    """NumPy complex scalars must be rejected as an impact speed or payload."""
    with pytest.raises(ValueError, match="initial_vehicle_speed"):
        car_crash_5d([[100.0, 200.0, 1000.0, 0.5, 0.25]], np.complex128(complex(10.0, imaginary)))
    with pytest.raises(ValueError, match="payload_mass"):
        quadrotor_uav_model(reference_design(), np.complex128(complex(200.0, imaginary)))


@pytest.mark.parametrize("field", ["point", "normal"])
@pytest.mark.parametrize("imaginary", [0.0, 1.0])
def test_loaded_catalogue_facets_require_real_values(
    tmp_path: Path,
    field: str,
    imaginary: float,
) -> None:
    """Verify that component feasibility rejects complex points or normals in a catalogue file.

    A complex value, even one with zero imaginary part, is not a real catalogue value."""
    properties = ("kv", "peak_current_a", "mass_g")
    header = [f"point_{name}" for name in properties] + [f"normal_{name}" for name in properties]
    values = ["1.0"] * len(header)
    values[0 if field == "point" else len(properties)] = str(complex(1.0, imaginary))
    text = ",".join(header) + "\n" + ",".join(values) + "\n"
    (tmp_path / "motor_facets.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="nonnumeric"):
        component_physical_feasibility("motor", [[1.0, 1.0, 1.0]], data_folder=tmp_path)


@pytest.mark.parametrize("endpoint", [(1.0, 0.01), (0.01, 1.0), (10.0, 5.0)])
def test_bracketed_cycloid_joins_shallow_and_steep_endpoints(endpoint: tuple[float, float]) -> None:
    """Physical angle and radius solve the endpoint equations without a guess."""
    result = solve_brachistochrone(*endpoint)
    assert result.radius > 0.0
    assert 0.0 < result.terminal_angle < 2.0 * np.pi
    assert_allclose(
        [
            result.radius * (result.terminal_angle - np.sin(result.terminal_angle)),
            result.radius * (1.0 - np.cos(result.terminal_angle)),
        ],
        endpoint,
        rtol=1e-9,
        atol=1e-12,
    )
    assert_allclose(
        result.absolute_height(np.array([0.0, endpoint[0]])), [endpoint[1], 0.0], atol=1e-10
    )


def test_example_result_snapshots_are_owned_equal_and_pickle_readonly() -> None:
    """Mutating source arrays cannot rewrite a saved example result."""
    source = np.array([[1.0, 2.0]])
    result = QuadrotorResult(source, np.array([[-1.0, -2.0]]))
    source[:] = 7.0
    assert_allclose(result.performance, [[1.0, 2.0]], atol=1e-12)
    restored = pickle.loads(pickle.dumps(result))
    assert restored == result
    with pytest.raises(ValueError):
        restored.performance[0, 0] = 9.0
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=3)
    assert pickle.loads(pickle.dumps(statistics)) == statistics
    with pytest.raises(ValueError):
        statistics.design_samples[0, 0] = 9.0


@pytest.mark.parametrize("count", [0, -1, 1.5, True, np.nan, np.inf])
@pytest.mark.parametrize("parameter", ["n_samples_1d", "n_levels_2d", "n_samples_high_d"])
def test_benchmark_sample_counts_fail_at_the_boundary(count: int, parameter: str) -> None:
    """All configured sampling counts require positive integers before selecting a path."""
    with pytest.raises(ValueError, match=parameter):
        compute_benchmark_statistics("Booth", **{parameter: count})


def test_one_level_statistics_use_midpoint_but_surface_requires_two_levels() -> None:
    """One-point statistics are useful while a surface needs a two-dimensional grid."""
    statistics = compute_benchmark_statistics("Booth", n_levels_2d=1)
    assert_allclose(statistics.design_samples, [[0.0, 0.0]], atol=1e-12)
    assert_allclose(statistics.output_values, [[74.0]], atol=1e-12)
    with pytest.raises(ValueError, match="surface"):
        plot_benchmark_2d_surface(statistics)
    with pytest.raises(ValueError, match="max_points"):
        plot_benchmark_2d_projection(statistics, max_points=0)
    with pytest.raises(ValueError, match="benchmark_key"):
        plot_benchmark("Branin", statistics=statistics)


def test_mapping_lesson_returns_analytic_distances() -> None:
    """Verify hand-computed distances from the mapping lesson's teaching fixtures.

    These fixtures are controlled designs with known expected distances.
    The result retains one response column."""
    assert_allclose(mapping_lesson(), [[np.sqrt(3.0)], [0.0], [1.0]], atol=1e-12)


def test_requirement_lesson_returns_inclusive_omega_labels() -> None:
    """The four controlled designs distinguish each requirement-space convention."""
    labels = requirement_lesson()
    assert_array_equal(labels["Omega0"][0], [True, True, False, False])
    assert_array_equal(labels["Omega1"][0], [True, False, False, False])
    assert_array_equal(labels["Omega3"][0], [True, True, False, True])


def test_point_lesson_retains_analytic_optimum() -> None:
    """Direct point return values carry the known quadratic optimum."""
    result = point_lesson()
    assert result.success
    assert_allclose(result.point, [1.0, -2.0], atol=1e-5)


def test_compensation_lesson_retains_feasible_compensating_designs() -> None:
    """Returned optimized B designs satisfy their bounds and physical requirements."""
    compensation = compensation_lesson()
    assert np.all(compensation.performance_deficit <= 1e-6)
    assert compensation.metadata is not None
    for sample in compensation.metadata.samples:
        assert sample.b_space_optimal is not None
        assert np.all((sample.b_space_optimal >= 0.0) & (sample.b_space_optimal <= 1.0))


def test_constrained_example_returns_phase_outcomes() -> None:
    """The hybrid example exposes both statuses and independent final feasibility."""
    hybrid, population = run_constrained_workflows()
    assert hybrid.search_result is not None and hybrid.refinement_result is not None
    assert np.sum(hybrid.point) <= 0.75 + 1e-6
    assert_allclose(hybrid.point, [0.25, 0.25], atol=1e-4)
    assert abs(population.point[0] - round(population.point[0])) <= 1e-12


def test_starting_recipes_bound_work_and_export_owned_headless_figure(tmp_path: Path) -> None:
    """The constrained answer is formula-based and the separate region check stays in its box."""
    point = run_point()
    assert_allclose(point.point, [0.5, 0.5], atol=1e-5)
    assert_allclose(point.objective_value, 0.5, atol=1e-5)
    region = run_region(iterations=2, validation_samples=20, figure_path=tmp_path / "region.png")
    assert 0.0 <= region.purity <= 1.0
    box = region.optimization.candidate_box
    assert np.all(region.validation_samples >= box.lower)
    assert np.all(region.validation_samples <= box.upper)
    assert np.all(box.lower >= -1.25) and np.all(box.upper <= 1.25)
    assert np.isfinite(region.validation_samples).all()
    assert (tmp_path / "region.png").read_bytes().startswith(b"\x89PNG")


def test_bounded_radius_wall_fraction_lesson_produces_evaluable_tubes() -> None:
    """The prescribed sampling domain returns finite channels and satisfied tube deficits."""
    result = run_tube_designs(number_samples=3)
    assert np.isfinite(result.performance).all()
    assert np.all(result.physical_feasibility < 0.0)
    assert "stress_to_yield_ratio[0]" in result.performance_names


def test_budget_limited_recipe_retains_feasible_incumbent_without_convergence() -> None:
    """One objective row preserves a checked design while exposing budget termination."""
    result = run_budget_limited_point()
    assert result.budget_exhausted and not result.converged and not result.success
    assert result.counts.objective <= 1
    assert result.counts.constraints <= 200
    assert np.all((result.point >= 0.0) & (result.point <= 2.0))
    assert np.sum(result.point) <= 1.0 + 1e-6
    assert_allclose(result.point, [0.25, 0.25], atol=1e-12)
    assert_allclose(result.objective_value, 1.125, atol=1e-12)


def test_surrogate_lesson_returns_finite_nonnegative_validation_errors() -> None:
    """Independent held-out errors remain interpretable for both surrogate families."""
    errors = surrogate_lesson()
    assert {"polynomial", "gaussian_process"} <= errors.keys()
    assert all(np.isfinite(error) and error >= 0.0 for error in errors.values())


def test_surrogate_lesson_gaussian_process_follows_the_oscillation() -> None:
    """A constant prediction has validation RMSE 0.31, the spread of the withheld values.

    The fitted Gaussian process must do much better than that collapse.
    """
    errors = surrogate_lesson()
    assert errors["gaussian_process"] < 0.05
    assert 0.1 < errors["gaussian_process_length_scale"] < 2.0


def test_batch_lesson_returns_finite_evidence_for_different_sample_budgets() -> None:
    """Seeded (using a specified random-generator initial value) study outcomes expose each
    requested variant's workload and estimate."""
    study = batch_lesson()
    runs = {run.case.id: run for run in study.runs}
    assert {"small", "large"} <= runs.keys()
    assert (
        runs["small"].case.options["number_samples"] < runs["large"].case.options["number_samples"]
    )
    assert all(np.isfinite(run.result["sample_mean"]) for run in study.runs)


def test_box_lesson_returns_nonempty_region_inside_its_domain() -> None:
    """The stochastic (using random samples or choices) box result stays bounded and has
    positive width."""
    box = box_lesson().candidate_box
    assert np.all(box.lower >= -1.5) and np.all(box.upper <= 1.5)
    assert np.all(box.upper > box.lower)


def test_component_lesson_returns_nonempty_regions_inside_their_domains() -> None:
    """Stochastic (using random samples or choices) component results satisfy physical bounds
    and viable measures."""
    components = component_lesson().candidate_regions
    for region, lower, upper in zip(components, [-2.0, -1.0], [2.0, 1.0], strict=True):
        assert region.measure > 0.0
        assert np.all(region.bounds.lower >= lower)
        assert np.all(region.bounds.upper <= upper)
