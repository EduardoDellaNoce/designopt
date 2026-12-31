# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the quadrotor product-family study: costs, searches, options, figures, and runs."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box
from designoptpy.core.io import read_run_results, write_run_results
from designoptpy.core.plotting import save_figure
from designoptpy.core.plotting.style import GOLDEN_RATIO
from designoptpy.point import OptimizationResult, OptimizationStatus
from designoptpy.sso.family import (
    AssignmentScheme,
    CommonDesignOptions,
    CommonDesignResult,
    SearchOutcome,
    find_common_design,
    scipy_bounded_optimizer,
)
from designoptpy.sso.regions import BoundingBoxRegion, RegionQuery
from examples.application_examples import _uav_product_family_figures, uav_product_family
from examples.application_examples._uav_product_family_figures import draw_family_figures
from examples.application_examples._uav_product_family_results import (
    AssignmentGeometry,
    ComponentFigureData,
    FamilyGeometry,
    GroupBounds,
    Polytope,
    ProductSpaceGeometry,
    UavFigureData,
    figure_data_mapping,
    read_uav_figure_data,
    uav_figure_data,
)
from examples.application_examples.quadrotor_uav import (
    QUADROTOR_COMPONENTS,
    component_physical_feasibility,
)
from examples.application_examples.uav_product_family import (
    COMPONENT_NAMES,
    FAST_FIRST_RUN,
    METAHEURISTIC_STREAM,
    SOLUTION_SPACE_STREAM,
    HybridSearchOutput,
    UavFamilyOptions,
    UavFamilyResult,
    UavFigureOptions,
    _cost_function,
    assignment_cost,
    box_family_search,
    budgeted_score_search,
    candidate_regions,
    component_family_search,
    component_hull_rows,
    grow_solution_spaces,
    hull_constraint,
    hybrid_family_optimizer,
    memoized_common_design,
    metaheuristic_study,
    redraw_figures,
    run,
    unit_stream,
)
from examples.application_examples.uav_seed_search import (
    repair_seed,
    uav_problem,
    uav_variant_evaluator,
)

#: Run every step, including the compensation study: one SSO iteration
#: per phase with ten samples, one start per compensation seed search, one genetic algorithm
#: run with two members and two generations, and allowances of 20 evaluations.
_TINY_STUDY = replace(
    FAST_FIRST_RUN,
    figures=UavFigureOptions(formats=("svg",), pickle_file=False),
    use_compensation=True,
    compensation_seed_attempts=1,
    compensation_max_iterations=5,
    number_metaheuristic_runs=1,
    metaheuristic_population_size=2,
    metaheuristic_generations=2,
    family_maximum_evaluations=20,
    individual_maximum_evaluations=20,
    commonality_max_iterations=5,
    refinement_iterations=5,
    logging_level=None,
)


def _draw_summaries(
    source: UavFigureData,
    *,
    save_folder: Path,
    assignment_figures: bool,
    search_metric_figures: bool,
    keep_figures: bool,
    options: UavFigureOptions,
    product_views: Collection[int] = (),
) -> tuple[Figure, ...]:
    """Check every summary path and export one real figure per format selection."""
    assert assignment_figures and search_metric_figures
    expected: set[Path] = set()
    for index, name in enumerate(QUADROTOR_COMPONENTS, start=1):
        component = save_folder / f"component-{index}-{name}"
        expected.add(component / "solution-spaces-all-products")
        expected.add(component / "cost-vs-number-of-designs")
        expected.add(component / "metaheuristic-run-distributions")
        for product in range(1, len(source.products) + 1):
            expected.add(component / f"solution-spaces-product-{product}")

    def save_sample(
        figure: Figure, path: Path, *, formats: tuple[str, ...], pickle_file: bool
    ) -> None:
        """Check each export request and exercise the real writer on a 3-D summary."""
        expected.remove(path)
        assert formats == options.formats and pickle_file == options.pickle_file
        if path == save_folder / "component-1-motor" / "solution-spaces-all-products":
            save_figure(figure, path, formats=formats, pickle_file=pickle_file)

    with patch.object(_uav_product_family_figures, "save_figure", save_sample):
        figures = draw_family_figures(
            source,
            save_folder=save_folder,
            keep_figures=keep_figures,
            options=options,
            product_views=product_views,
        )
    assert not expected
    return figures


@pytest.fixture(scope="module")
def tiny_study(tmp_path_factory: pytest.TempPathFactory) -> UavFamilyResult:
    """Three products allow shared, mixed and independent assignments in just five partitions."""
    problem = uav_problem(battery_voltage=_TINY_STUDY.battery_voltage)
    small = replace(
        problem,
        performance_lower=problem.performance_lower[:3],
        performance_upper=problem.performance_upper[:3],
        payloads=problem.payloads[:3],
        variant_names=problem.variant_names[:3],
        initial_designs=problem.initial_designs[:3],
        number_units=problem.number_units[:3],
    )
    with (
        patch.object(uav_product_family, "uav_problem", return_value=small),
        patch.object(_uav_product_family_figures, "draw_family_figures", _draw_summaries),
    ):
        return run(_TINY_STUDY, results_folder=tmp_path_factory.mktemp("study"), show_figures=False)


@pytest.fixture(scope="module")
def motor_data(tiny_study: UavFamilyResult) -> UavFigureData:
    """Use only the component whose artists the display tests inspect."""
    data = uav_figure_data(tiny_study)
    return replace(data, components=data.components[:1])


def test_racer_speed_and_surveyor_hover_time_suit_the_capped_model() -> None:
    """The racer and surveyor requirements suit the capped model and keep their character."""
    problem = uav_problem()
    racer, surveyor = 2, 3
    # The model caps the rotor speed at Kv * V / 60. The limits are chosen for that cap.
    assert problem.performance_lower[racer, 2] == 60.0
    assert problem.performance_lower[surveyor, 1] == 50.0
    assert np.argmax(problem.performance_lower[:, 2]) == racer
    assert np.argmax(problem.performance_lower[:, 1]) == surveyor


def test_assignment_cost_scales_motor_demand_and_adds_one_complexity_cost_per_design() -> None:
    """Assignment cost pools four motors per aircraft and adds one complexity cost per design."""
    component = QUADROTOR_COMPONENTS["motor"]
    designs = np.array([[2000.0, 40.0, 30.0], [5000.0, 20.0, 15.0]])
    unit = component.cost(designs[:, component.cost_column])
    exponent = -0.01
    # Design A serves 100 + 300 aircraft (n = 1600 motors), design B 200 (n = 800).
    expected = 1600.0 * unit[0] * 1600.0**exponent + 800.0 * unit[1] * 800.0**exponent + 2 * 1000.0
    cost = assignment_cost(
        designs.reshape(-1),
        AssignmentScheme((0, 0, 1)),
        component=component,
        units=np.array([100.0, 300.0, 200.0]),
        exponent=exponent,
        complexity_cost=1000.0,
    )
    assert_allclose(cost, expected, rtol=1e-14)


@pytest.mark.parametrize("mass", [np.nan, 0.0, -1.0])
def test_assignment_cost_rejects_an_invalid_coordinate_outside_the_cost_column(mass: float) -> None:
    """Assignment cost rejects a priced design with an invalid coordinate the cost fit ignores."""
    with pytest.raises(ValueError, match="positive finite"):
        assignment_cost(
            np.array([2600.0, 48.0, mass]),
            AssignmentScheme((0,)),
            component=QUADROTOR_COMPONENTS["motor"],
            units=np.array([100.0]),
            exponent=-0.01,
            complexity_cost=1000.0,
        )


def test_hull_rows_hold_at_every_accepted_design() -> None:
    """Hull rows hold at every accepted frame design, so they give no false emptiness proof."""
    problem = uav_problem()
    columns = list(QUADROTOR_COMPONENTS["frame"].indices)
    lower, upper = problem.design_lower[columns], problem.design_upper[columns]
    matrix, right_hand_side = component_hull_rows("frame", lower, upper)
    designs = np.random.default_rng(7).uniform(lower, upper, size=(4000, 2))
    accepted = component_physical_feasibility("frame", designs) <= 1e-6
    assert np.count_nonzero(accepted) > 100
    assert np.all(designs[accepted] @ matrix.T <= right_hand_side)
    outside = np.array([[10.5, 30.0]])
    assert component_physical_feasibility("frame", outside)[0] > 0.0
    assert np.any(outside @ matrix.T > right_hand_side)


def test_hybrid_search_returns_a_boundary_optimum_inside_the_constraint() -> None:
    """The hybrid search reaches a boundary optimum without crossing its constraint."""

    def objective(design: np.ndarray) -> float:
        """Return ``-(x0 + x1)`` for one design."""
        return -float(np.sum(design))

    def constraint(design: np.ndarray) -> np.ndarray:
        """Return the residual of ``x0 + x1 <= 1``; nonpositive inside."""
        return np.array([float(np.sum(design)) - 1.0])

    result = hybrid_family_optimizer(
        objective,
        np.array([0.1, 0.1]),
        np.zeros(2),
        np.ones(2),
        constraint,
        constraint_backoff=1e-4,
    )
    assert result.design is not None
    assert constraint(result.design)[0] <= 0.0
    # The optimum lies on x0 + x1 = 1; the back-off keeps it about two back-offs inside.
    assert result.cost <= -1.0 + 3e-4
    output = result.output
    assert getattr(output, "returned_phase", None) in ("search", "refinement")


def test_search_history_limit_keeps_the_search_and_shortens_its_record() -> None:
    """A history limit keeps the search result and stores only the latest records."""

    def objective(design: np.ndarray) -> float:
        """Return the squared distance of one design from (0.3, 0.7)."""
        return float(np.sum((design - np.array([0.3, 0.7])) ** 2))

    # The pattern search reads no stored record, so the limit changes only the result.
    # This objective takes many iterations, so a limit of two drops records.
    results = [
        hybrid_family_optimizer(
            objective, np.array([0.9, 0.1]), np.zeros(2), np.ones(2), None, history_limit=limit
        )
        for limit in (None, 2)
    ]
    outputs = [result.output for result in results]
    assert all(isinstance(output, HybridSearchOutput) for output in outputs)
    full, short = (cast(HybridSearchOutput, output).search for output in outputs)
    assert full.n_iterations == short.n_iterations > 2
    assert len(full.history) > 2 and len(short.history) == 2
    assert results[1].cost == results[0].cost
    np.testing.assert_array_equal(results[1].design, results[0].design)
    np.testing.assert_array_equal(short.history[-1].point, full.history[-1].point)


def test_seed_repair_stops_at_its_evaluation_allowance() -> None:
    """A seed repair with an allowance of 10 callback rows stops with ``MAX_EVALUATIONS``."""
    problem = uav_problem()
    indoor = 0
    evaluator = uav_variant_evaluator(problem, indoor)
    start = problem.initial_designs[indoor]
    hover_time = evaluator.evaluate(start[None, :]).performance_deficit[0, 1]
    # The stored Indoor design hovers 24.9 min against 30 min, so the repair must work.
    assert hover_time > 0.0
    # One SLSQP iteration of the 13 coordinates and the margin needs more than 10 rows.
    repair = repair_seed(
        evaluator, start, problem.design_lower, problem.design_upper, maximum_evaluations=10
    )
    result = repair.solver_result
    assert isinstance(result, OptimizationResult)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective + result.counts.constraints <= 10


def test_budgeted_score_search_matches_slsqp_and_respects_its_allowance() -> None:
    """The budgeted score search returns the SLSQP design and stops at its allowance."""

    def objective(design: np.ndarray) -> float:
        """Return ``(x0 - 0.3)**2 + (x1 - 0.6)**2`` for one design."""
        return float((design[0] - 0.3) ** 2 + (design[1] - 0.6) ** 2)

    def constraint(design: np.ndarray) -> np.ndarray:
        """Return the residual of ``x0 + x1 <= 0.8``; nonpositive inside."""
        return np.array([float(np.sum(design)) - 0.8])

    # The optimum is [0.25, 0.55]. Both calls give SciPy the same values and options.
    start, lower, upper = np.array([0.9, 0.1]), np.zeros(2), np.ones(2)
    budgeted = budgeted_score_search(objective, start, lower, upper, constraint)
    direct = scipy_bounded_optimizer(
        objective, start, lower, upper, constraint, options={"maxiter": 100}
    )
    assert budgeted.design is not None and direct.design is not None
    assert_allclose(budgeted.design, direct.design, rtol=0.0, atol=1e-10)
    # An allowance of 4 rows stops the search before its first iteration ends.
    capped = budgeted_score_search(
        objective, start, lower, upper, constraint, maximum_evaluations=4
    )
    output = capped.output
    assert isinstance(output, OptimizationResult)
    assert output.status is OptimizationStatus.MAX_EVALUATIONS
    assert output.counts.objective + output.counts.constraints <= 4


@pytest.mark.parametrize(
    "field",
    [
        "seed_repair_maximum_evaluations",
        "commonality_maximum_evaluations",
        "compensation_maximum_evaluations",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_options_reject_invalid_evaluation_allowances(field: str, value: float) -> None:
    """Each evaluation allowance rejects zero, negatives, Booleans, and fractions."""
    with pytest.raises(ValueError, match=field):
        UavFamilyOptions(**{field: value})  # type: ignore[arg-type]


def test_tiny_study_gives_valid_independent_designs_no_dearer_than_the_seeds(
    tiny_study: UavFamilyResult,
) -> None:
    """Every step runs, and each independent design is valid and no dearer than its seed."""
    result = tiny_study
    assert result.status == "complete"
    assert result.compensation is not None and result.metaheuristic is not None
    assert result.commonality_heuristic is not None
    independent = result.independent
    assert independent is not None
    # Step 7 keeps the cheapest valid result of several starts; the seed is one start.
    for variant, records in enumerate(independent.starts):
        seed = records[0]
        assert seed.name == "seed" and seed.status == "searched"
        assert seed.start_cost is not None
        assert independent.total_costs[variant] <= seed.start_cost
    problem = result.problem
    measures = independent.performance[:, 5:]
    assert np.all(measures >= problem.performance_lower)
    assert np.all(measures <= problem.performance_upper)
    assert np.all(independent.physical_feasibility <= 0.0)
    summary = result.cost_summary
    assert summary is not None and summary.individual_total is not None
    assert {search.kind for search in summary.searches} == {"box", "component", "compensation"}
    for search in summary.searches:
        if search.total is not None and search.relative_difference is not None:
            assert_allclose(
                search.relative_difference,
                (search.total - summary.individual_total) / summary.individual_total * 100.0,
                rtol=1e-12,
            )


def test_unit_streams_are_reproducible_and_distinct_for_each_unit() -> None:
    """Each study unit gets a reproducible stream that no other unit or the study shares."""
    keys = (
        (SOLUTION_SPACE_STREAM, 0),
        (SOLUTION_SPACE_STREAM, 1),
        (METAHEURISTIC_STREAM, 0, 0),
        (METAHEURISTIC_STREAM, 0, 1),
        (METAHEURISTIC_STREAM, 1, 0),
        (),
    )
    draws = [unit_stream(4, *key).random(4) for key in keys]
    for key, values in zip(keys, draws, strict=True):
        np.testing.assert_array_equal(unit_stream(4, *key).random(4), values)
    assert len({values.tobytes() for values in draws}) == len(keys)


def test_memoized_common_design_returns_the_result_of_a_new_search() -> None:
    """A memoizing commonality finder returns the result of a new search, also when repeated."""
    domain = Box([0.0], [1.0])
    # [0.6, 1] and [0.7, 1] share [0.7, 1]; [0, 0.2] and [0.6, 1] share no point.
    low, high, higher = (
        BoundingBoxRegion(domain, Box(lower, upper))
        for lower, upper in (([0.0], [0.2]), ([0.6], [1.0]), ([0.7], [1.0]))
    )
    options = CommonDesignOptions()
    finder = memoized_common_design(options)
    for regions in ((high, higher), (low, high), (high, higher), (low, high)):
        assert finder(regions) == find_common_design(regions, options)
    assert finder((high, higher)).feasible
    assert not finder((low, high)).feasible


def test_shared_metaheuristic_answers_keep_every_run_and_search_less(
    tiny_study: UavFamilyResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared step 6 answers keep every run, search no subset twice, and evaluate less."""
    spaces = tiny_study.solution_spaces
    family = tiny_study.component_family
    assert spaces is not None and family is not None
    regions = [
        tuple(candidate_regions(space.component)[index] for space in spaces)
        for index in range(len(COMPONENT_NAMES))
    ]
    # The region identities of each actual search; the regions stay alive during the test.
    searched_subsets: list[tuple[int, ...]] = []

    def recording_search(
        members: Sequence[RegionQuery], options: CommonDesignOptions
    ) -> CommonDesignResult:
        """Record the region subset of one search of the shared finder and return its result."""
        searched_subsets.append(tuple(id(region) for region in members))
        return find_common_design(members, options)

    monkeypatch.setattr(uav_product_family, "find_common_design", recording_search)
    independent = metaheuristic_study(
        tiny_study.problem,
        regions,
        family,
        replace(_TINY_STUDY, number_metaheuristic_runs=2),
        _TINY_STUDY.random_seed,
    )
    searched_subsets.clear()
    shared = metaheuristic_study(
        tiny_study.problem,
        regions,
        family,
        replace(_TINY_STUDY, number_metaheuristic_runs=2, share_metaheuristic_answers=True),
        _TINY_STUDY.random_seed,
    )
    requested = 0
    for alone, joint in zip(independent, shared, strict=True):
        hull = hull_constraint(alone.name)
        width = len(QUADROTOR_COMPONENTS[alone.name].indices)
        for first, second in zip(alone.runs, joint.runs, strict=True):
            # The search is deterministic, and the shared finder carries the hull constraint.
            # A finder without the hull constraint accepts other common designs and fails here.
            assert second.candidate.assignment == first.candidate.assignment
            assert second.candidate.optimization.cost == first.candidate.optimization.cost
            design = first.candidate.optimization.design
            assert design is not None
            np.testing.assert_array_equal(second.candidate.optimization.design, design)
            assert [(item.assignment, item.cost) for item in second.assignment_results] == [
                (item.assignment, item.cost) for item in first.assignment_results
            ]
            independent_searches = [(item.members, item.result) for item in first.subset_results]
            # A later run records only the searches that it still needs. The shared finder returns
            # library proofs, which the workflow reports as finder claims and their trusted prunes.
            for item in second.subset_results:
                result = item.result
                if result.reason == "finder-infeasible-subset":
                    result = replace(
                        result,
                        reason="certified-infeasible-subset",
                        certificate="contains-certified-infeasible-subset",
                    )
                if result.finder_infeasible:
                    result = replace(result, outcome=SearchOutcome.CERTIFIED_INFEASIBLE)
                assert (item.members, result) in independent_searches
            for block in design.reshape(-1, width):
                assert hull(block)[0] <= _TINY_STUDY.constraint_tolerance
            first_count = first.diagnostics.common_design_evaluations
            assert second.diagnostics.common_design_evaluations <= first_count
            requested += first_count
        np.testing.assert_array_equal(joint.finite_cost_assignments, alone.finite_cost_assignments)
        # Both runs start with the all-shared and all-unshared assignments, so the second
        # run reuses at least these answers.
        assert (
            joint.runs[1].diagnostics.assignment_evaluations
            < alone.runs[1].diagnostics.assignment_evaluations
        )
    # The second run reuses the answers of the first. Solved assignments alone also
    # cut searches, so only the subset record detects a subset searched again.
    assert 0 < len(searched_subsets) < requested
    assert len(set(searched_subsets)) == len(searched_subsets)


def test_solution_spaces_do_not_depend_on_the_worker_count(tiny_study: UavFamilyResult) -> None:
    """A process pool grows the same step 2 solution spaces as the serial run."""
    problem = tiny_study.problem
    assert tiny_study.seeds is not None and tiny_study.solution_spaces is not None
    seeds = np.vstack([search.seeds[0] for search in tiny_study.seeds])
    evaluators = tuple(
        uav_variant_evaluator(problem, variant) for variant in range(len(problem.variant_names))
    )
    # Each product draws from its own stream (``unit_stream``), so order cannot matter.
    parallel = grow_solution_spaces(
        problem, evaluators, seeds, replace(_TINY_STUDY, workers=2), _TINY_STUDY.random_seed
    )
    for serial, pooled in zip(tiny_study.solution_spaces, parallel, strict=True):
        for bound in ("lower", "upper"):
            np.testing.assert_array_equal(
                getattr(pooled.box.candidate_box, bound), getattr(serial.box.candidate_box, bound)
            )
        assert len(pooled.component.iterations) == len(serial.component.iterations)
        np.testing.assert_array_equal(
            np.asarray(pooled.component.final_component_measure),
            np.asarray(serial.component.final_component_measure),
        )


def test_separable_group_searches_give_each_group_one_checked_design(
    tiny_study: UavFamilyResult,
) -> None:
    """Separable group searches give each group one checked design in both step 3 searches."""
    problem = tiny_study.problem
    assert tiny_study.solution_spaces is not None
    first = tiny_study.solution_spaces[0]
    settings = replace(_TINY_STUDY, separable_group_searches=True)
    columns = list(QUADROTOR_COMPONENTS["motor"].indices)
    lower, upper = first.box.candidate_box.as_array()[:, columns]
    shrink = 0.2 * (upper - lower)
    domain = Box(problem.design_lower[columns], problem.design_upper[columns])
    # Three distinct motor regions: the first motor box, shrunk by 20 percent of its
    # width and shifted along its diagonal from product to product.
    motor_regions = tuple(
        BoundingBoxRegion(domain, Box(lower + shrink * shift, upper - shrink * (1.0 - shift)))
        for shift in np.linspace(0.0, 1.0, 3)
    )
    families = (
        *box_family_search(problem, [first] * 3, settings).components,
        *component_family_search(problem, [motor_regions], ("motor",), settings),
    )
    for family in families:
        width = len(QUADROTOR_COMPONENTS[family.name].indices)
        hull = hull_constraint(family.name)
        cost = _cost_function(problem, family.name)
        regions = family.regions
        blocks: dict[tuple[int, ...], np.ndarray] = {}
        # Every group intersection is nonempty, so all five assignments are available.
        assert len(family.finite_candidates) == len(family.result.candidates) == 5
        for candidate in family.finite_candidates:
            design = candidate.optimization.design
            assert design is not None
            assert candidate.optimization.output == "assembled-group-designs"
            assert candidate.optimization.cost == pytest.approx(
                cost(design, candidate.assignment), rel=1e-12
            )
            for group, members in enumerate(candidate.assignment.memberships):
                block = design[group * width : (group + 1) * width]
                np.testing.assert_array_equal(blocks.setdefault(members, block), block)
                # 1e-6 is the step 3 family tolerance.
                assert hull(block)[0] <= 1e-6
                for member in members:
                    if isinstance(regions, np.ndarray):
                        assert np.all(regions[0][:, member] <= block)
                        assert np.all(block <= regions[1][:, member])
                    else:
                        assert regions[member].classify(block[None, :]).is_inside[0]
        # The family cost is a sum of group costs, so one search per group serves all.
        assert len(blocks) == 7
        if family.validation is not None:
            # Each group search starts at the witness of its pattern and keeps a cheaper design.
            savings: list[float] = []
            for pattern, witness in zip(
                family.validation.patterns, family.validation.designs, strict=True
            ):
                members = tuple(int(index) for index in np.flatnonzero(pattern))
                group_cost = _cost_function(problem, family.name, members)
                one_group = AssignmentScheme((0,) * len(members))
                savings.append(
                    group_cost(witness, one_group) - group_cost(blocks[members], one_group)
                )
            assert min(savings) >= 0.0 and max(savings) > 0.0


def test_case_figures_are_saved_and_closed(tiny_study: UavFamilyResult, tmp_path: Path) -> None:
    """Each search writes its metrics and each searched assignment gets its own figure."""
    data = uav_figure_data(tiny_study)
    assert data.search_metrics is not None
    open_before = set(plt.get_fignums())
    # One product exercises all three search types and the compensation evaluation counts.
    with (
        patch.object(
            _uav_product_family_figures, "plot_box_metrics", autospec=True, return_value=()
        ) as box,
        patch.object(
            _uav_product_family_figures, "plot_component_metrics", autospec=True, return_value=()
        ) as component_metrics,
    ):
        draw_family_figures(
            replace(
                data,
                products=data.products[:1],
                components=(),
                search_metrics=data.search_metrics[:1],
            ),
            save_folder=tmp_path,
            search_metric_figures=True,
            keep_figures=False,
        )
    product = tmp_path / "product-1"
    searches = data.search_metrics[0]
    for kind, search, plot in (
        ("box", searches.box, box),
        ("component", searches.component, component_metrics),
        ("compensation", searches.compensation, component_metrics),
    ):
        assert search is not None
        plot.assert_any_call(
            search.metrics,
            target_accepted_fraction=search.target_accepted_fraction,
            save_folder=product / kind,
            close_after_saving=True,
            save_options={"formats": ("png", "pdf"), "pickle_file": True},
        )
    assert (product / "compensation" / "evaluations-per-iteration.pdf").is_file()
    # The motor and frame cover three and two dimensions, respectively.
    assignments = replace(data, components=data.components[:2], search_metrics=None)
    draw_family_figures(
        assignments,
        save_folder=tmp_path,
        assignment_figures=True,
        keep_figures=False,
        options=_TINY_STUDY.figures,
    )
    for index, component in enumerate(assignments.components, start=1):
        folder = tmp_path / f"component-{index}-{component.name}"
        for family in component.families:
            expected = {
                f"assignment-{number}.svg"
                for number, item in enumerate(family.assignments, start=1)
                if item.searched
            }
            assert expected
            assert {path.name for path in (folder / family.kind).iterdir()} == expected
    assert set(plt.get_fignums()) == open_before


def _summary_figure(figures: Sequence[Figure], title: str) -> Figure:
    """Return the one kept figure whose suptitle or first axes title is ``title``."""
    matches = [
        figure
        for figure in figures
        if figure.get_suptitle() == title or (figure.axes and figure.axes[0].get_title() == title)
    ]
    assert len(matches) == 1, title
    return matches[0]


def test_uav_figure_options_select_panels_lines_and_titles(
    tiny_study: UavFamilyResult,
    motor_data: UavFigureData,
) -> None:
    """Display toggles remove the runtime panel, the median lines, and the cost parameters."""
    assert tiny_study.metaheuristic is not None
    failed = 1 - tiny_study.metaheuristic[0].statistics.number_finite_runs
    runs_title = f"motor metaheuristic runs (N = 1, failed = {failed})"
    reduced = draw_family_figures(
        motor_data,
        keep_figures=True,
        options=UavFigureOptions(
            metaheuristic_median=False,
            metaheuristic_runtime=False,
            cost_parameters_in_title=False,
        ),
    )
    runs = _summary_figure(reduced, runs_title)
    assert len(runs.axes) == 2
    assert all(line.get_label() != "Median" for axes in runs.axes for line in axes.lines)
    _summary_figure(reduced, "motor: cost against the number of designs")
    # Run times are always finite, while the single run can lack a finite cost.
    full = draw_family_figures(motor_data, keep_figures=True)
    runs = _summary_figure(full, runs_title)
    assert len(runs.axes) == 3
    assert "Median" in [line.get_label() for line in runs.axes[2].lines]
    _summary_figure(full, "motor: e = -0.01, complexity cost 3.5e+06")


def test_uav_figure_size_sets_the_cost_figure_and_keeps_the_proportions(
    motor_data: UavFigureData,
) -> None:
    """Half the default cost-figure size halves every default figure size."""
    # The default base size is the golden landscape (6.4, 3.955) inches.
    half = (3.2, 0.5 * 6.4 / GOLDEN_RATIO)
    kept = draw_family_figures(
        motor_data, keep_figures=True, options=UavFigureOptions(figure_size=half)
    )
    cost = _summary_figure(kept, "motor: e = -0.01, complexity cost 3.5e+06")
    assert_allclose(cost.get_size_inches(), half, rtol=0.0, atol=1e-9)
    spaces = _summary_figure(kept, "Component 1: motor solution spaces, all products")
    # The default motor solution-space figure of all products, a 3-D view, keeps its content
    # height, 5.92 inches plus 0.17 per legend row (three rows), tightened to the square.
    assert_allclose(spaces.get_size_inches(), [3.2, 3.2], rtol=0.0, atol=1e-9)


def test_reduced_3d_figure_keeps_its_axis_labels_clear_and_inside(
    motor_data: UavFigureData,
) -> None:
    """At a base size of (3.2, 2.2) inches, the 3-D axis labels stay clear and inside."""
    # Matplotlib leaves 3-D axis labels out of the constrained layout. The text and the
    # label offsets scale with the base size.
    kept = draw_family_figures(
        motor_data, keep_figures=True, options=UavFigureOptions(figure_size=(3.2, 2.2))
    )
    spaces = _summary_figure(kept, "Component 1: motor solution spaces, all products")
    spaces.draw_without_rendering()
    legend = spaces.legends[0].get_window_extent()
    edges = spaces.bbox
    (view,) = spaces.axes
    assert isinstance(view, Axes3D)
    for axis in (view.xaxis, view.yaxis, view.zaxis):
        label = axis.label.get_window_extent()
        name = axis.label.get_text()
        assert not label.overlaps(legend), name
        assert edges.x0 <= label.x0 and label.x1 <= edges.x1, name
        assert edges.y0 <= label.y0 and label.y1 <= edges.y1, name


@pytest.mark.parametrize(
    "settings",
    [
        {"figure_size": (0, 2)},
        {"figure_size": (1, float("nan"))},
        {"formats": ()},
        {"formats": ("png", "png")},
        {"formats": ("jpg",)},
    ],
    ids=["zero-width", "nan-height", "no-format", "repeated-format", "unknown-format"],
)
def test_options_reject_invalid_figure_settings(settings: dict[str, object]) -> None:
    """A figure setting outside its domain raises ``ValueError`` before Matplotlib sees it."""
    with pytest.raises(ValueError, match=next(iter(settings))):
        UavFigureOptions(**settings)  # type: ignore[arg-type]


def test_assignment_count_histogram_has_one_bin_per_integer(
    tiny_study: UavFamilyResult,
    motor_data: UavFigureData,
) -> None:
    """The assignment-count panel puts each integer count into its own unit bin."""
    metaheuristic = tiny_study.metaheuristic
    assert metaheuristic is not None
    motor = metaheuristic[0]
    count = float(motor.finite_cost_assignments[0])
    kept = draw_family_figures(motor_data, keep_figures=True)
    runs = _summary_figure(
        kept,
        f"motor metaheuristic runs (N = 1, failed = {1 - motor.statistics.number_finite_runs})",
    )
    # Bins run from min - 0.5 to max + 0.5; one run gives one bar centered on its count.
    bars = [patch for patch in runs.axes[1].patches if isinstance(patch, Rectangle)]
    heights = [bar.get_height() for bar in bars]
    assert heights.count(1.0) == 1 and sum(heights) == 1.0
    bar = bars[heights.index(1.0)]
    assert bar.get_width() == pytest.approx(1.0, abs=1e-12)
    assert bar.get_x() + bar.get_width() / 2.0 == pytest.approx(count, abs=1e-12)


def test_preview_runs_no_search() -> None:
    """``run_optimization=False`` evaluates the stored designs and runs no study step."""
    result = run(UavFamilyOptions(run_optimization=False), results_folder=None, show_figures=False)
    assert result.status == "model-preview"
    assert result.seeds is None and result.cost_summary is None
    assert result.stored_performance.shape == (5, 5)


def synthetic_figure_data() -> UavFigureData:
    """Return the figure data of the reference vector ``G345-uav-figure-data.json``."""
    square = Polytope(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), ((0, 1, 2, 3),))
    corners = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)], dtype=float
    )
    cube = Polytope(
        corners,
        ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)),
    )
    products = ("indoor", "cinematic", "racer", "surveyor", "spot-sprayer")
    components: list[ComponentFigureData] = []
    for name, component in QUADROTOR_COMPONENTS.items():
        width = len(component.indices)
        polytope = square if width == 2 else cube
        unit = GroupBounds(np.zeros(width), np.ones(width), np.full(width, 0.5))
        box_family = FamilyGeometry(
            "box",
            (
                AssignmentGeometry((0, 0, 0, 0, 0), 10.0, True, np.full(width, 0.5), (unit,)),
                AssignmentGeometry((0, 1, 1, 1, 1), np.inf, False, None, (None, None)),
            ),
        )
        component_family = FamilyGeometry(
            "component",
            (
                AssignmentGeometry(
                    (0, 0, 1, 1, 2), 20.0, True, np.full(3 * width, 0.5), (unit, unit, unit)
                ),
            ),
        )
        components.append(
            ComponentFigureData(
                name,
                tuple(int(column) for column in component.indices),
                2.5,
                polytope,
                tuple(
                    ProductSpaceGeometry(np.zeros(width), np.ones(width), polytope, None)
                    for _ in products
                ),
                (box_family, component_family),
                30.0,
                None,
            )
        )
    return UavFigureData(products, -0.01, tuple(components), None)


def test_saved_run_writes_results_and_checkpoints(tiny_study: UavFamilyResult) -> None:
    """The saved study records every checkpoint and every value needed to redraw the figures."""
    result = tiny_study
    assert result.run_folder is not None
    document = read_run_results(result.run_folder / "Results.json")
    assert document["run_name"] == "uav_product_family"
    assert document["results"]["status"] == "complete"  # type: ignore[index, call-overload]
    assert "figure_data" in document["results"]  # type: ignore[operator]
    for number in range(1, len(result.problem.variant_names) + 1):
        checkpoint = read_run_results(result.run_folder / f"checkpoint-product-{number}.json")
        assert checkpoint["results"]["status"] == "checkpoint"  # type: ignore[index, call-overload]
        assert checkpoint["results"]["product_number"] == number  # type: ignore[index, call-overload]
    saved = read_uav_figure_data(result.run_folder / "Results.json")
    np.testing.assert_equal(
        figure_data_mapping(saved), figure_data_mapping(uav_figure_data(result))
    )


def test_redraw_saves_the_same_views_and_keeps_only_summaries_open(
    tiny_study: UavFamilyResult, tmp_path: Path
) -> None:
    """The redraw changes file formats and keeps only the requested summaries open."""
    folder = tiny_study.run_folder
    assert folder is not None and tiny_study.solution_spaces is not None
    open_before = set(plt.get_fignums())
    with patch.object(_uav_product_family_figures, "draw_family_figures", _draw_summaries):
        kept = redraw_figures(
            folder / "Results.json",
            results_folder=tmp_path / "redraw",
            show_figures=False,
            keep_figures=True,
        )
    assert len(kept) == 3 * len(COMPONENT_NAMES)
    assert set(plt.get_fignums()) - open_before == {figure.number for figure in kept}
    (redraw_folder,) = (tmp_path / "redraw" / "uav_product_family").iterdir()
    assert not (redraw_folder / "Results.json").exists()
    # The study requests SVG alone. The redraw uses the default formats.
    sample = Path("component-1-motor/solution-spaces-all-products")
    assert {path.name for path in (folder / sample.parent).iterdir()} == {sample.name + ".svg"}
    assert {path.name for path in (redraw_folder / sample.parent).iterdir()} == {
        sample.name + suffix for suffix in (".png", ".pdf", ".pickle.gz")
    }


def test_preview_writes_results_without_figure_data(tmp_path: Path) -> None:
    """The preview writes its stored-design responses but no figure data to redraw."""
    result = run(
        UavFamilyOptions(run_optimization=False), results_folder=tmp_path, show_figures=False
    )
    assert result.run_folder is not None
    results_file = result.run_folder / "Results.json"
    values = read_run_results(results_file)["results"]
    assert values["status"] == "model-preview"  # type: ignore[index, call-overload]
    assert np.asarray(values["stored_design_performance"]).shape == (5, 5)  # type: ignore[index, call-overload]
    assert np.asarray(values["stored_design_physical_feasibility"]).shape == (5, 5)  # type: ignore[index, call-overload]
    with pytest.raises(ValueError, match="holds no figure data"):
        redraw_figures(results_file, results_folder=tmp_path / "redraw", show_figures=False)
    assert not (tmp_path / "redraw").exists()


def test_figure_data_round_trips_through_the_results_file(tmp_path: Path) -> None:
    """Synthetic figure data preserves unsearched assignments through the results file."""
    # Unsearched assignments cost +inf, so the round trip also checks the nonfinite tag.
    data = synthetic_figure_data()
    write_run_results(
        tmp_path,
        run_name="uav_product_family",
        elapsed_seconds=0.0,
        settings={},
        results={"status": "complete", "figure_data": figure_data_mapping(data)},
    )
    assert read_uav_figure_data(tmp_path / "Results.json") == data


def test_product_views_open_the_solution_spaces_of_chosen_products() -> None:
    """Without a save folder, ``product_views`` keeps the views of chosen products open."""
    data = synthetic_figure_data()
    kept = draw_family_figures(data, keep_figures=True, product_views=(3,))
    titles = {figure.get_suptitle() for figure in kept}
    # Per component: all products, product 3, and the cost figure (titled on its axes).
    assert len(kept) == 3 * len(data.components)
    for index, component in enumerate(data.components, start=1):
        spaces = f"Component {index}: {component.name} solution spaces"
        assert {f"{spaces}, all products", f"{spaces}, {data.products[2]}"} <= titles
    with pytest.raises(ValueError, match="product_views"):
        draw_family_figures(data, keep_figures=False, product_views=(len(data.products) + 1,))


def _without_product_spaces(component: ComponentFigureData) -> ComponentFigureData:
    """Return a copy of the component with no product space."""
    return replace(component, spaces=())


def _with_short_box_bound(component: ComponentFigureData) -> ComponentFigureData:
    """Return a copy of the component whose first box lower bound has one entry."""
    first = replace(component.spaces[0], box_lower=np.zeros(1))
    return replace(component, spaces=(first, *component.spaces[1:]))


def _with_missing_group_bounds(component: ComponentFigureData) -> ComponentFigureData:
    """Return a copy of the component whose three-group assignment has two group bounds."""
    family = component.families[1]
    assignment = family.assignments[0]
    shorter = replace(assignment, group_bounds=assignment.group_bounds[:2])
    return replace(
        component, families=(component.families[0], replace(family, assignments=(shorter,)))
    )


def _with_faceless_hull(component: ComponentFigureData) -> ComponentFigureData:
    """Return a copy of the component whose 2-D catalogue hull has vertices but no face."""
    return replace(component, catalogue_hull=Polytope(np.zeros((4, 2)), ()))


def _in_frame(
    change: Callable[[ComponentFigureData], ComponentFigureData],
) -> Callable[[UavFigureData], UavFigureData]:
    """Return a figure-data change that applies ``change`` to component ``frame`` only."""

    def changed(data: UavFigureData) -> UavFigureData:
        """Return a copy of the figure data with component ``frame`` (index 1) changed."""
        components = list(data.components)
        components[1] = change(components[1])
        return replace(data, components=tuple(components))

    return changed


def _with_six_products(data: UavFigureData) -> UavFigureData:
    """Return the figure data with a sixth product, one more than the product colors."""
    # Every other length stays consistent, so only the product count is unsupported.
    components = tuple(
        replace(
            component,
            spaces=(*component.spaces, component.spaces[-1]),
            families=tuple(
                replace(
                    family,
                    assignments=tuple(
                        replace(item, groups=(*item.groups, item.groups[-1]))
                        for item in family.assignments
                    ),
                )
                for family in component.families
            ),
        )
        for component in data.components
    )
    return replace(data, products=(*data.products, "sixth"), components=components)


@pytest.mark.parametrize(
    ("change", "key_path"),
    [
        (_in_frame(_without_product_spaces), "figure_data.components[1].spaces"),
        (_in_frame(_with_short_box_bound), "figure_data.components[1].spaces[0].box.lower"),
        (
            _in_frame(_with_missing_group_bounds),
            "figure_data.components[1].families[1].assignments[0].group_bounds",
        ),
        (_in_frame(_with_faceless_hull), "figure_data.components[1].catalogue_hull.faces"),
        (_with_six_products, "figure_data.products"),
    ],
)
def test_redraw_rejects_inconsistent_figure_data_before_it_creates_a_folder(
    tmp_path: Path,
    change: Callable[[UavFigureData], UavFigureData],
    key_path: str,
) -> None:
    """Inconsistent figure data raises with its key path before the redraw creates a folder."""
    # Each change keeps every key and value kind; only dependent lengths reveal it.
    write_run_results(
        tmp_path,
        run_name="uav_product_family",
        elapsed_seconds=0.0,
        settings={},
        results={
            "status": "complete",
            "figure_data": figure_data_mapping(change(synthetic_figure_data())),
        },
    )
    with pytest.raises(ValueError, match=f"malformed at {re.escape(key_path)}$"):
        redraw_figures(
            tmp_path / "Results.json", results_folder=tmp_path / "redraw", show_figures=False
        )
    assert not (tmp_path / "redraw").exists()
