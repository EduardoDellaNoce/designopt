"""Check method callbacks, numerical probes, and plot behavior with controlled inputs.

Known coefficients and derivatives expose domain, shape, and representability errors.
Genetic operators must preserve requested row counts and finite values.
Plot and animation limits must reject excessive work before model or frame callbacks run.
Unavailable derivative evidence remains distinct from measured zero values.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from point_stage_fixtures import bayesian_stage_result, population_stage_result

from designopt.core.arrays import FloatArray
from designopt.core.numdiff import DerivativePolicy
from designopt.core.resources import ResourceBudgetPolicy
from designopt.point.coefficients import (
    CoefficientProbeOptions,
    FunctionEvaluation,
    extract_affine_coefficients,
    extract_program_coefficients,
    extract_quadratic_coefficients,
)
from designopt.point.differentiation import (
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_jacobian,
)
from designopt.point.line_search import backtracking_search
from designopt.point.methods.active_set import solve_quadratic_program
from designopt.point.methods.augmented_lagrangian import augmented_lagrangian
from designopt.point.methods.bayesian_optimization import GaussianProcess, expected_improvement
from designopt.point.methods.genetic_algorithm import (
    GeneticAlgorithmOptions,
    genetic_algorithm,
    heuristic_crossover,
    normalized_fitness,
)
from designopt.point.methods.linear_program import LPBackendOptions, solve_linear_program
from designopt.point.methods.pareto_search import ParetoSearchOptions, pareto_search
from designopt.point.methods.penalty_barrier import PenaltyOptions, penalty_barrier
from designopt.point.methods.quasi_newton import quasi_newton
from designopt.point.methods.sequential_linear_programming import (
    SlpOptions,
    sequential_linear_programming,
)
from designopt.point.methods.sequential_quadratic_programming import (
    SqpOptions,
    sequential_quadratic_programming,
)
from designopt.point.methods.steepest_descent import steepest_descent
from designopt.point.options import LocalOptions
from designopt.point.plotting import (
    AnimationOptions,
    PlotOptions,
    ProgressStyleOptions,
    animate_population,
    plot_bayesian_progress_1d,
    plot_create_gif_video_slider,
    plot_gradients,
    plot_point_line_search_progress,
    plot_point_optimization_results,
    plot_population,
)
from designopt.point.plotting.results import plot_point_optimization_contour_2d
from designopt.point.problem import Bounds, NonlinearConstraints, OptimizationProblem
from designopt.point.program_models import LinearProgram, QuadraticProgram
from designopt.point.results import (
    EvaluationCounts,
    GradientIteration,
    LineSearchIteration,
    LineSearchResult,
    OptimizationResult,
    OptimizationStatus,
)


@pytest.fixture(autouse=True)
def close_test_figures() -> Iterator[None]:
    """Close only figures created by a rendering regression case.

    This automatic pytest fixture runs setup and cleanup around each test.
    The local test runner selects a noninteractive backend for its child process.
    Cleanup closes new figures after success or failure and preserves existing figures.
    This cleanup after a test is fixture teardown.
    """
    previous = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - previous:
            plt.close(number)


def _bounded_problem(
    objective: Callable[[FloatArray], FloatArray] | None = None,
    constraints: NonlinearConstraints | None = None,
) -> OptimizationProblem:
    """Create a controlled one-dimensional local or population problem."""
    return OptimizationProblem.from_bounds(
        objective or (lambda points: points[:, 0] ** 2),
        [[0.0]],
        [-2.0],
        [2.0],
        constraints=constraints,
    )


@pytest.mark.parametrize("values", [[0.0, 1e-300, 2e-300], [-1e308, 0.0, 1e308]])
def test_fitness_preserves_ranking_across_objective_units(values: list[float]) -> None:
    """Finite objectives retain strict ordering without overflow or unit floors."""
    np.testing.assert_allclose(normalized_fitness(values), [1.0, 0.5, 0.0], atol=1e-12)


@pytest.mark.parametrize("exponent", [0.0, -1.0, np.inf])
def test_fitness_rejects_invalid_pressure(exponent: float) -> None:
    """Selection pressure is finite and strictly positive."""
    with pytest.raises(ValueError, match="exponent"):
        normalized_fitness([0, 1], exponent=exponent)


@pytest.mark.parametrize(
    "selection",
    [
        np.array([[0.5, 1]]),
        np.array([[-1, 1]]),
        np.array([[0, 4]]),
        np.array([[0, np.nan]]),
        np.array([0, 1]),
        np.array([[0, 1, 2]]),
    ],
)
def test_genetic_selection_rejects_invalid_parent_pairs(selection: FloatArray) -> None:
    """Reject parent indices that require truncation, wrapping, or implicit repetition."""
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    with pytest.raises(ValueError, match="selection_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=1),
            selection_function=lambda fitness, generator: selection,
        )


@pytest.mark.parametrize("kind", ["fitness", "crossover", "mutation"])
def test_genetic_variation_rejects_singleton_broadcast(kind: str) -> None:
    """Each requested parent or mutation row must have its own finite output."""
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    kwargs = {"selection_function": lambda fitness, generator: np.array([[0, 1], [2, 3]])}
    if kind == "fitness":
        kwargs["fitness_function"] = lambda values: np.ones(1)
    elif kind == "crossover":
        kwargs["crossover_function"] = lambda first, second, generator: (
            np.ones((1, 1)),
            np.ones((1, 1)),
        )
    else:
        kwargs["mutation_function"] = lambda parents, lower, upper, generator: np.ones((1, 1))
    with pytest.raises(ValueError, match=f"{kind}_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(population_size=4, max_iterations=1, mutation_rate=1.0),
            **kwargs,
        )


def test_heuristic_crossover_preserves_fitter_parent_and_extrapolates() -> None:
    """Paired matrices retain the fitter copy and extrapolate away from the other parent."""
    first, second = heuristic_crossover(
        np.array([[1.0, 2.0]]),
        np.array([[0.0, 0.0]]),
        np.random.default_rng(4),
        fitness_one=np.array([2.0]),
        fitness_two=np.array([1.0]),
    )
    np.testing.assert_allclose(first, [[1.0, 2.0]], atol=1e-12)
    assert np.all(second >= first)
    assert np.all(second <= [[2.0, 4.0]])
    with pytest.raises(ValueError, match="paired matrices"):
        heuristic_crossover(
            np.array([1.0]),
            np.array([0.0]),
            np.random.default_rng(4),
            fitness_one=np.array([2.0]),
            fitness_two=np.array([1.0]),
        )


def test_gp_response_default_and_acquisition_latent_quantity() -> None:
    """Public noisy-response variance and latent expected improvement (EI) use distinct declared
    quantities.

    Response variance includes observation noise. Expected improvement uses latent function
    variance.
    """
    model = GaussianProcess(np.array([[0.0]]), np.array([0.0]), noise=1.0)
    response = model.predict([[0.0]])
    latent = model.predict([[0.0]], uncertainty_kind="latent")
    np.testing.assert_allclose(response.standard_deviation**2, [1.5], atol=1e-12)
    np.testing.assert_allclose(latent.standard_deviation**2, [0.5], atol=1e-12)
    assert response.uncertainty_kind == "response"
    assert latent.uncertainty_kind == "latent"
    np.testing.assert_allclose(
        expected_improvement([[0.0]], model, 0.0, 0.0), [1 / (2 * np.sqrt(np.pi))], atol=1e-12
    )


def test_physical_domain_affine_and_quadratic_coefficients() -> None:
    """Restricted callbacks recover literal models in original coordinates."""
    bounds = Bounds([2.0, 4.0], [3.0, 6.0])
    controls = CoefficientProbeOptions(bounds=bounds, batch_size=2, retain_probes=False)

    def affine(points: FloatArray) -> FloatArray:
        """Evaluate a literal affine (linear terms plus a constant) model only within its physical
        box.
        """
        assert np.all(bounds.contains(points))
        return 2 * points[:, 0] - 3 * points[:, 1] + 7

    def quadratic(points: FloatArray) -> FloatArray:
        """Evaluate a literal quadratic model only within its physical box."""
        assert np.all(bounds.contains(points))
        return (
            points[:, 0] ** 2
            + 2 * points[:, 0] * points[:, 1]
            + 3 * points[:, 1] ** 2
            + 4 * points[:, 0]
            - 5 * points[:, 1]
            + 6
        )

    model = extract_affine_coefficients(affine, 2, probe_options=controls)
    np.testing.assert_allclose(model.linear, [[2, -3]], atol=1e-10)
    np.testing.assert_allclose(model.constant, [7], atol=1e-10)
    model = extract_quadratic_coefficients(quadratic, 2, probe_options=controls)
    np.testing.assert_allclose(model.quadratic, [[[1, 1], [1, 3]]], atol=1e-10)
    np.testing.assert_allclose(model.linear, [[4, -5]], atol=1e-9)
    np.testing.assert_allclose(model.constant, [6], atol=1e-9)


def test_offset_independent_validation_detects_hidden_nonaffinity() -> None:
    """A large constant cannot permit unresolved or nonlinear coefficient recovery.

    Validation compares variations so a large constant offset cannot conceal a nonlinear
    response.
    """
    with pytest.raises(ValueError, match=r"polynomial degree|resolution"):
        extract_program_coefficients(
            lambda points: 1e16 + 2 * points[:, 0] ** 2,
            None,
            None,
            1,
            probe_options=CoefficientProbeOptions(bounds=Bounds([-10], [10])),
        )


def test_coefficient_resource_limit_precedes_callback() -> None:
    """Oversized coefficient work fails before invoking a restricted model."""

    def forbidden(points: FloatArray) -> NoReturn:
        """Fail if a rejected plan reaches the model."""
        raise RuntimeError("callback reached")

    with pytest.raises(OverflowError, match="maximum_evaluations"):
        extract_quadratic_coefficients(
            forbidden,
            3,
            probe_options=CoefficientProbeOptions(
                resource_policy=ResourceBudgetPolicy(maximum_evaluations=2)
            ),
        )


@pytest.mark.parametrize("method", [finite_difference_gradient, finite_difference_hessian])
def test_scalar_derivatives_reject_vector_callback_outputs(
    method: Callable[..., FloatArray],
) -> None:
    """Scalar derivative functions require a scalar response from every callback evaluation."""
    with pytest.raises(ValueError, match="stable width"):
        method(lambda point: np.array([point[0], point[0] ** 2]), [1.0])


def test_jacobian_rejects_changed_width_and_nonfinite_outputs() -> None:
    """Numerical probes require the same output width and finite values."""
    with pytest.raises(ValueError, match="stable width"):
        finite_difference_jacobian(
            lambda point: np.array([0.0, 1.0]) if point[0] == 0 else np.array([1.0]), [0.0]
        )
    with pytest.raises(ValueError, match="finite outputs"):
        finite_difference_jacobian(lambda point: np.array([np.nan]), [0.0])


def test_derivative_domain_and_representability_precede_callbacks() -> None:
    """Dimension mismatch and collapsed stencils fail at the derivative boundary."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid derivative inputs reach model evaluation."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="bounds"):
        finite_difference_jacobian(forbidden, [0, 0], bounds=Bounds([-1], [1]))
    with pytest.raises(ValueError, match="representable"):
        finite_difference_gradient(forbidden, [1.0], relative_step=1e-30)


def test_armijo_rejects_dimension_broadcast_before_objective() -> None:
    """Armijo validates point, direction and supplied gradient before evaluation."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid line-search inputs reach the objective."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="dimensions"):
        backtracking_search(forbidden, [0, 0], [1], 1.0)
    with pytest.raises(ValueError, match="gradient"):
        backtracking_search(forbidden, [0], [1], 1.0, gradient=[1, 2])


@pytest.mark.parametrize("step", [-1.0, np.inf, 100.0])
def test_local_line_search_rejects_invalid_accepted_multiplier(step: float) -> None:
    """Custom accepted steps remain within the bound-derived line interval."""
    with pytest.raises(ValueError, match="step_size"):
        steepest_descent(
            _bounded_problem(lambda points: (points[:, 0] - 1) ** 2),
            options=LocalOptions(max_iterations=1),
            line_search=lambda *args: LineSearchResult(
                step_size=step, iterations=(), converged=True
            ),
        )


def test_final_stationarity_preserves_selected_derivative_providers() -> None:
    """Analytic providers remain authoritative during convergence verification."""
    constraints = NonlinearConstraints(inequality=lambda points: points[:, 0] - 1)
    problem = _bounded_problem(lambda points: points[:, 0], constraints)
    result = sequential_linear_programming(
        problem,
        options=SlpOptions(
            max_iterations=1,
            line_search=False,
            derivative_policy=DerivativePolicy(gradient_relative_step=1e-3),
        ),
        convergence_function=lambda *args: True,
        gradient_function=lambda objective, point: np.zeros(1),
        jacobian_function=lambda problem, point: (np.ones((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success


def test_qp_infeasibility_is_structured_and_sqp_does_not_certify_nonlinear_infeasibility() -> None:
    """Report mathematical infeasibility as a solver outcome. A failed nonlinear step does not
    certify global infeasibility.
    """
    program = QuadraticProgram(
        quadratic=np.array([[1.0]]),
        linear=np.array([0.0]),
        constant=0.0,
        bounds=Bounds([0], [1]),
        inequality_matrix=np.array([[0.0]]),
        inequality_rhs=np.array([-1.0]),
    )
    result = solve_quadratic_program(program, [0.0])
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] ** 2 + 1)
    )
    result = sequential_quadratic_programming(
        problem,
        options=SqpOptions(max_iterations=1),
        gradient_function=lambda objective, point: np.zeros(1),
        jacobian_function=lambda problem, point: (np.zeros((1, 1)), np.empty((0, 1))),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert not result.success


def test_penalty_preserves_inner_stop_and_scalarizes_vectors_per_row() -> None:
    """A stopped scalar or batched inner solver yields the same scalarized merit."""
    problem = _bounded_problem(
        lambda points: np.column_stack((points[:, 0], 2 * points[:, 0])),
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Verify a literal multiresponse sum and return a user-requested stop."""
        np.testing.assert_allclose(
            subproblem.objective(np.array([[0.0], [0.5]])), [0.0, 1.5], atol=1e-12
        )
        return OptimizationResult(
            problem=subproblem,
            point=np.array([0.0]),
            objective_value=0.0,
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
            status=OptimizationStatus.STOPPED,
            success=False,
            message="controlled stop",
            n_iterations=0,
            counts=EvaluationCounts(),
            history=(),
        )

    result = penalty_barrier(
        problem, base_optimizer=stopped, options=PenaltyOptions(max_iterations=3)
    )
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 1
    assert result.history[0].inner_result.status is OptimizationStatus.STOPPED


def test_empty_pareto_archive_preserves_callback_stop() -> None:
    """Archive feasibility remains separate from the user's termination reason."""
    problem = _bounded_problem(
        lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1) ** 2)),
        NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    result = pareto_search(
        problem,
        options=ParetoSearchOptions(
            population_size=4,
            max_iterations=3,
            stop_callback=lambda iteration: True,
            generator=np.random.default_rng(2),
        ),
    )
    assert result.status is OptimizationStatus.STOPPED
    assert not result.success
    assert not result.feasible


def test_lp_backend_controls_solve_literal_problem() -> None:
    """Scoped HiGHS controls retain a known coefficient optimum."""
    program = LinearProgram(linear=np.array([-1.0]), constant=0.0, bounds=Bounds([0], [2]))
    result = solve_linear_program(
        program,
        options=LPBackendOptions(
            method="highs-ds",
            backend_options={"presolve": False, "primal_feasibility_tolerance": 1e-8},
        ),
    )
    np.testing.assert_allclose(result.point, [2.0], atol=1e-8)
    assert result.success


def test_plot_options_own_nested_configuration_and_survive_pickle() -> None:
    """External mapping mutations cannot modify frozen render configuration."""
    mapping = {"dashes": [1, 2], "array": np.array([3.0])}
    options = PlotOptions(line_options=mapping)
    mapping["dashes"][0] = 5
    mapping["array"][0] = 6
    restored = pickle.loads(pickle.dumps(options))
    assert restored.line_options["dashes"] == (1, 2)
    np.testing.assert_allclose(restored.line_options["array"], [3.0], atol=1e-12)
    assert options == restored


def test_omitted_gradient_evidence_is_unavailable() -> None:
    """Empty retained derivatives never plot as measured zero gradients.

    A missing derivative array cannot be interpreted as a measured stationary gradient.
    """
    result = steepest_descent(
        _bounded_problem(), options=LocalOptions(max_iterations=1, retain_derivatives=False)
    )
    with pytest.raises(ValueError, match="gradient evidence"):
        plot_gradients(result)


def test_native_frame_dpi_override_has_one_effective_value(tmp_path: Path) -> None:
    """Matplotlib still-frame dots per inch (DPI) overrides the typed default without duplicate
    keywords.
    """
    figure, axis = plt.subplots(figsize=(2, 1))
    (line,) = axis.plot([0, 1], [0, 1])
    plot_create_gif_video_slider(
        figure,
        1,
        lambda frame: [line],
        animation_options=AnimationOptions(
            individual_frames_path=tmp_path, dpi=100, frame_save_options={"dpi": 72}
        ),
    )
    with Image.open(tmp_path / "frame_0000.png") as saved:
        assert saved.size == (144, 72)
        np.testing.assert_allclose(saved.info["dpi"], [72.0, 72.0], atol=0.05)


def test_contour_resource_guard_precedes_evaluation() -> None:
    """An oversized Cartesian render grid fails before model work."""

    def forbidden(points: FloatArray) -> NoReturn:
        """Fail if rejected plotting work reaches a model."""
        raise RuntimeError("callback reached")

    with pytest.raises(OverflowError, match="maximum_samples"):
        plot_point_optimization_contour_2d(
            forbidden,
            Bounds([-1, -1], [1, 1]),
            grid_relative_step_size=0.001,
            plot_options=PlotOptions(resource_policy=ResourceBudgetPolicy(maximum_samples=10)),
        )


def test_sparse_bayesian_frames_keep_initial_doe_and_actual_previous_samples() -> None:
    """Capped records cannot relabel earlier acquisition trials as initial design of experiments
    (DOE).

    Evaluation offsets preserve the initial sample set and the chronology of later training
    points.
    """
    result = bayesian_stage_result()
    result = replace(result, history=result.history[1:])
    plots = plot_bayesian_progress_1d(result, number_evaluation_points=8)
    assert any(
        np.shape(line.get_xdata()) == (3,)
        and np.allclose(line.get_xdata(), [-0.5, 0.0, 0.5], rtol=0.0, atol=1e-12)
        for line in plots[0].axes[0].lines
    )
    assert any(
        np.shape(line.get_xdata()) == (4,)
        and np.allclose(line.get_xdata(), [-0.5, 0.0, 0.5, 0.25], rtol=0.0, atol=1e-12)
        for line in plots[1].axes[0].lines
    )


def test_larger_derivative_step_resolves_quantized_objective_descent() -> None:
    """Scoped steps can recover a descent signal in coarsely resolved models."""
    problem = _bounded_problem(
        lambda points: np.round(points[:, 0] * 100) / 100,
        NonlinearConstraints(inequality=lambda points: points[:, 0] - 1),
    )
    fine = sequential_quadratic_programming(
        problem, options=SqpOptions(max_iterations=1, use_bfgs=True)
    )
    coarse = sequential_quadratic_programming(
        problem,
        options=SqpOptions(
            max_iterations=1,
            use_bfgs=True,
            derivative_policy=DerivativePolicy(gradient_relative_step=0.1),
        ),
    )
    assert coarse.objective_value < fine.objective_value - 0.1
    assert np.all(problem.bounds.contains(coarse.point))


def test_animation_memory_limit_precedes_frame_callback() -> None:
    """Reject animation buffers that exceed the memory limit before invoking frame updates."""
    figure, _ = plt.subplots(figsize=(2, 1))

    def forbidden(frame: int) -> NoReturn:
        """Fail if rejected animation work reaches a user callback."""
        raise RuntimeError("frame reached")

    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        plot_create_gif_video_slider(
            figure,
            2,
            forbidden,
            animation_options=AnimationOptions(
                save_path="unused.gif",
                resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=10),
            ),
        )


def test_combined_animation_budget_uses_its_own_dpi_despite_still_frame_override(
    tmp_path: Path,
) -> None:
    """A lower still-frame dots per inch (DPI) cannot understate the combined animation buffer."""
    figure, _ = plt.subplots(figsize=(2, 1))

    def forbidden(frame: int) -> NoReturn:
        """Fail if rejected output work reaches a frame update."""
        raise RuntimeError("frame reached")

    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        plot_create_gif_video_slider(
            figure,
            1,
            forbidden,
            animation_options=AnimationOptions(
                save_path=tmp_path / "unused.gif",
                individual_frames_path=tmp_path / "frames",
                dpi=100,
                frame_save_options={"dpi": 72},
                resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=60000),
            ),
        )


def test_benchmark_boundaries_reject_complex_and_accept_real_object_values() -> None:
    """Raw coordinate validation never discards imaginary components."""
    from designopt.point.benchmarks import sphere

    for value in (np.array([[1 + 0j]]), np.array([[1 + 0j]], dtype=object)):
        with pytest.raises(ValueError, match="points"):
            sphere(value)
    np.testing.assert_allclose(sphere(np.array([[2]], dtype=object)), [4.0], atol=1e-12)


def test_rejected_line_trial_remains_distinct_from_accepted_incumbent() -> None:
    """A failed search renders its rejected trial separately from the zero step."""
    problem = _bounded_problem()
    search = LineSearchResult(
        step_size=0.0,
        converged=False,
        iterations=(
            LineSearchIteration(
                iteration=1,
                search_type="backtracking",
                step_size=0.5,
                point=np.array([0.5]),
                objective=2.0,
                working_interval=(0.0, 1.0),
            ),
        ),
    )
    result = OptimizationResult(
        problem=problem,
        point=np.array([0.0]),
        objective_value=1.0,
        initial_point=np.array([0.0]),
        initial_objective_value=1.0,
        status=OptimizationStatus.NO_FEASIBLE_STEP,
        success=False,
        message="controlled trace",
        n_iterations=1,
        counts=EvaluationCounts(),
        history=(
            GradientIteration(
                iteration=1,
                point=np.array([0.0]),
                objective_value=1.0,
                starting_point=np.array([0.0]),
                gradient=np.array([-1.0]),
                search_direction=np.array([1.0]),
                step_size=0.0,
                line_search=search,
            ),
        ),
    )
    plot = plot_point_line_search_progress(
        result,
        plot_objective_value_along_line=False,
        style_options=ProgressStyleOptions(
            accepted_point={"gid": "incumbent"},
            sectioning_point={"gid": "trial"},
        ),
    )
    collections = {artist.get_gid(): artist for artist in plot.axes[0].collections}
    np.testing.assert_allclose(collections["incumbent"].get_offsets(), [[0.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(collections["trial"].get_offsets(), [[0.5, 2.0]], atol=1e-12)


def test_simple_population_history_uses_retained_iteration_numbers() -> None:
    """Sparse population traces keep their true iteration spacing on the axis."""
    result = population_stage_result("differential_evolution")
    result = replace(
        result,
        history=tuple(
            replace(record, iteration=number)
            for record, number in zip(result.history, (3, 6), strict=True)
        ),
        n_iterations=6,
    )
    plot = plot_population(result)
    np.testing.assert_allclose(plot.axes[1].lines[0].get_xdata(), [0, 3, 6], atol=1e-12)


def test_simple_population_animation_uses_finite_observed_unbounded_extents() -> None:
    """Missing bounds display all recorded populations within finite axes."""
    result = population_stage_result("differential_evolution")
    result = replace(
        result, problem=replace(result.problem, bounds=Bounds([-np.inf, -np.inf], [np.inf, np.inf]))
    )
    animation = animate_population(result)
    figure = plt.gcf()
    figure.canvas.draw()
    for limits in (figure.axes[0].get_xlim(), figure.axes[0].get_ylim()):
        assert np.all(np.isfinite(limits))
        assert limits[0] <= -0.8 and limits[1] >= 0.8
    assert animation.event_source is not None


def test_result_dashboard_preflights_requested_panels() -> None:
    """Before evaluating the objective background, reject dashboards over the panel limit."""
    result = population_stage_result("differential_evolution")

    def forbidden(points: FloatArray) -> NoReturn:
        """Fail if the rejected dashboard reaches the landscape callback."""
        raise RuntimeError("callback reached")

    result = replace(result, problem=replace(result.problem, objective=forbidden))
    with pytest.raises(OverflowError, match="maximum_figures"):
        plot_point_optimization_results(
            result,
            make_individual_design_variable_plots=True,
            plot_options=PlotOptions(resource_policy=ResourceBudgetPolicy(maximum_figures=3)),
        )


@pytest.mark.parametrize("solver", ["quasi_newton", "sqp"])
def test_selected_bfgs_guard_changes_weak_curvature_steps(solver: str) -> None:
    """A stronger curvature guard changes accepted steps on a literal quadratic."""
    problem = replace(
        _bounded_problem(
            lambda points: 0.005 * points[:, 0] ** 2,
            NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
        ),
        initial_design=np.array([[1.0]]),
    )
    results = []
    for tolerance in (1e-12, 1.1):
        if solver == "quasi_newton":
            result = quasi_newton(
                problem,
                options=LocalOptions(max_iterations=2, curvature_tolerance=tolerance),
                gradient_function=lambda objective, point, step: 0.01 * point,
                line_search=lambda *args: LineSearchResult(
                    step_size=0.5,
                    iterations=(),
                    converged=True,
                ),
            )
        else:
            result = sequential_quadratic_programming(
                problem,
                options=SqpOptions(max_iterations=2, use_bfgs=True, curvature_tolerance=tolerance),
                gradient_function=lambda objective, point: 0.01 * point,
                line_search_function=lambda *args: LineSearchResult(
                    step_size=1.0,
                    iterations=(),
                    converged=True,
                ),
            )
        results.append(result.point[0])
    expected = [0.4975, 0.990025] if solver == "quasi_newton" else [0.0, 0.9801]
    np.testing.assert_allclose(results, expected, atol=1e-9)


def test_empty_genetic_extension_batches_preserve_population() -> None:
    """Empty parent selection and mutation batches preserve the population."""
    initial = np.array([[0.0], [0.5], [1.0], [1.5]])
    result = genetic_algorithm(
        replace(_bounded_problem(), initial_design=initial),
        options=GeneticAlgorithmOptions(population_size=4, max_iterations=1, mutation_rate=0.0),
        selection_function=lambda fitness, generator: np.empty((0, 2)),
        mutation_function=lambda parents, lower, upper, generator: np.empty((0, 1)),
    )
    np.testing.assert_allclose(result.final_population, [[0.0], [0.5], [1.0], [1.5]], atol=1e-12)
    assert np.all(result.problem.bounds.contains(result.final_population))


@pytest.mark.parametrize("kind", ["crossover", "mutation"])
@pytest.mark.parametrize("invalid_kind", ["wrong_width", "extra_rows", "nonfinite"])
def test_genetic_extensions_reject_wrong_width_extra_rows_and_nonfinite_values(
    kind: str,
    invalid_kind: str,
) -> None:
    """Exact requested output shape and finite values are mandatory for variation."""
    problem = replace(_bounded_problem(), initial_design=np.array([[0.0], [0.5], [1.0], [1.5]]))
    rows = 2 if kind == "crossover" else 4
    invalid = np.ones((rows, 2)) if invalid_kind == "wrong_width" else np.ones((rows + 1, 1))
    if invalid_kind == "nonfinite":
        invalid = np.full((rows, 1), np.nan)
    kwargs = {"selection_function": lambda fitness, generator: np.array([[0, 1], [2, 3]])}
    if kind == "crossover":
        kwargs["crossover_function"] = lambda first, second, generator: (invalid, invalid)
        rate = 0.0
    else:
        kwargs["mutation_function"] = lambda parents, lower, upper, generator: invalid
        rate = 1.0
    with pytest.raises(ValueError, match=f"{kind}_function"):
        genetic_algorithm(
            problem,
            options=GeneticAlgorithmOptions(
                population_size=4, max_iterations=1, mutation_rate=rate
            ),
            **kwargs,
        )


@pytest.mark.parametrize("solver", [penalty_barrier, augmented_lagrangian])
def test_outer_methods_preserve_unavailable_inner_derivative_counts(
    solver: Callable[..., OptimizationResult],
) -> None:
    """Unavailable solver derivative accounting cannot become a measured zero.

    Unknown work inside the supplied function is reported as unavailable, not as a measured zero
    count.
    """
    problem = _bounded_problem(
        constraints=NonlinearConstraints(inequality=lambda points: -np.ones(points.shape[0])),
    )

    def stopped(subproblem: OptimizationProblem) -> OptimizationResult:
        """Return a finite stopped incumbent (best candidate so far) with unavailable derivative
        counts.
        """
        return OptimizationResult(
            problem=subproblem,
            point=np.array([0.0]),
            objective_value=0.0,
            initial_point=np.array([0.0]),
            initial_objective_value=0.0,
            status=OptimizationStatus.STOPPED,
            success=False,
            message="controlled stop",
            n_iterations=0,
            counts=EvaluationCounts(gradient=None, hessian=None),
        )

    kwargs = (
        {"base_optimizer": stopped} if solver is penalty_barrier else {"inner_optimizer": stopped}
    )
    result = solver(problem, **kwargs)
    assert result.status is OptimizationStatus.STOPPED
    assert result.counts.gradient is None
    assert result.counts.hessian is None


def test_adapter_values_are_owned_and_keep_single_output_group_semantics() -> None:
    """Snapshotting adapter numeric lists does not reinterpret rows as output groups."""
    values = [[1.0], [3.0]]
    evaluation = FunctionEvaluation(values)
    values[0][0] = 9.0
    np.testing.assert_allclose(evaluation.values, [[1.0], [3.0]], atol=1e-12)
    model = extract_affine_coefficients(
        lambda points: 2 * points[:, 0] + 1,
        1,
        evaluation_adapter=lambda function, points: FunctionEvaluation(function(points).tolist()),
    )
    np.testing.assert_allclose(model.linear, [[2.0]], atol=1e-12)
    np.testing.assert_allclose(model.constant, [1.0], atol=1e-12)


def test_population_infeasibility_diagnostic_reports_the_termination_cause() -> None:
    """Failed final feasibility is reported separately from generation completion."""
    result = genetic_algorithm(
        _bounded_problem(
            constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0]))
        ),
        options=GeneticAlgorithmOptions(
            population_size=4, max_iterations=1, generator=np.random.default_rng(2)
        ),
        convergence_function=lambda *args: True,
    )
    assert result.status is OptimizationStatus.INFEASIBLE
    assert not result.success
    assert "constraint" in result.message.casefold()
