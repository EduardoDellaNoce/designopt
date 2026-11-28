# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the quadrotor product-family study: costs, hull rows, searches, figures, and its run.

The assignment cost follows the economies-of-scale formula ``n * c(x) * n**e`` plus one
complexity cost per design, so a manual calculation checks it. The hull rows must hold at every
design that the hull check accepts. The hybrid cost search must never return a design outside
its constraints. One small run of every step checks the result signals of the study: the
independent designs never cost more than their seeds, and the cost summary agrees with its
totals. Each test passes its own small budgets and writes only into temporary folders.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D
from numpy.testing import assert_allclose

from designoptpy.core.geometry import Box
from designoptpy.core.io import read_run_results, write_run_results
from designoptpy.core.plotting.style import GOLDEN_RATIO
from designoptpy.point import OptimizationResult, OptimizationStatus
from designoptpy.sso.family import (
    AssignmentScheme,
    CommonDesignOptions,
    CommonDesignResult,
    find_common_design,
    scipy_bounded_optimizer,
)
from designoptpy.sso.regions import BoundingBoxRegion, RegionQuery
from examples.application_examples import uav_product_family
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
from examples.application_examples.uav_product_family_figures import draw_family_figures
from examples.application_examples.uav_product_family_results import (
    AssignmentGeometry,
    ComponentFigureData,
    FamilyGeometry,
    GroupBounds,
    Polytope,
    ProductSpaceGeometry,
    UavFigureData,
    figure_data_mapping,
    read_uav_figure_data,
)
from examples.application_examples.uav_seed_search import (
    repair_seed,
    uav_problem,
    uav_variant_evaluator,
)

#: Smallest study that runs every step, including the compensation study: one SSO iteration
#: per phase with ten samples, one start per compensation seed search, one genetic algorithm
#: run with two members and two generations, and allowances of 20 evaluations.
_TINY_STUDY = replace(
    FAST_FIRST_RUN,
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


@pytest.fixture(scope="module")
def tiny_study() -> Iterator[UavFamilyResult]:
    """Run the tiny study once for the tests of this module.

    No inputs.

    Yields
    ------
    UavFamilyResult
        Complete result of every step with the settings of ``_TINY_STUDY``. The run writes no
        file and shows nothing, so it draws no figure.

    Notes
    -----
    The study is the slowest part of these tests, so the module shares one run instead of
    repeating it in every test.
    """
    yield run(_TINY_STUDY, results_folder=None, show_figures=False)


def test_racer_speed_and_surveyor_hover_time_suit_the_capped_model() -> None:
    """The racer needs 60 m/s and the surveyor 50 min, and both keep their character.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The model caps the rotor speed at the no-load speed ``Kv * V / 60``. The former values
    (75 m/s and 90 min) were written for a model without this cap; with the cap, the racer and
    surveyor frame regions could not overlap the frame regions of the other products. The
    racer must stay the fastest product and the surveyor the longest-flying product.

    Regression: the requirements of the uncapped model returning to the product definitions.
    """
    problem = uav_problem()
    racer, surveyor = 2, 3
    assert problem.performance_lower[racer, 2] == 60.0
    assert problem.performance_lower[surveyor, 1] == 50.0
    assert np.argmax(problem.performance_lower[:, 2]) == racer
    assert np.argmax(problem.performance_lower[:, 1]) == surveyor


def test_assignment_cost_scales_motor_demand_and_adds_one_complexity_cost_per_design() -> None:
    """Sharing a motor design pools the demand of four motors per aircraft.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two products with 100 and 300 aircraft share design A; a third product with 200 aircraft
    uses design B. With four motors per aircraft, design A has the demand ``n = 1600`` and
    design B ``n = 800``. The cost is ``n * c(x) * n**e`` per design plus the complexity cost
    of two designs.

    Regression: a missing demand scale, a misapplied exponent, or one complexity cost per
    product instead of per design.
    """
    component = QUADROTOR_COMPONENTS["motor"]
    designs = np.array([[2000.0, 40.0, 30.0], [5000.0, 20.0, 15.0]])
    unit = component.cost(designs)
    exponent = -0.01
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


def test_hull_rows_hold_at_every_accepted_design() -> None:
    """Every frame design that the hull check accepts meets the hull facet rows.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The rows are an outer description of the hull: the linear-program test of the family
    search uses them to prove that regions share no design. A row that excluded an accepted
    design would make that proof false. Random designs inside the bounds are classified by
    the hull check; the accepted ones must meet every row, and the rows must reject a design
    far outside the hull.

    Regression: hull rows that exclude designs the hull check accepts (false emptiness proofs).
    """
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
    """The hybrid search reaches an optimum on a constraint boundary without crossing it.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Minimizing ``-(x0 + x1)`` subject to ``x0 + x1 <= 1`` in the unit square has its optimum
    on the line ``x0 + x1 = 1``. The returned design must meet the constraint exactly
    (tolerance zero), and with the back-off ``1e-4`` it lies at most about two back-offs
    inside the line.

    Regression: a refinement returning a design slightly outside its constraint, or a design
    worse than the pattern-search design.
    """

    def objective(design: np.ndarray) -> float:
        """Return the negated coordinate sum of one design.

        Parameters
        ----------
        design : np.ndarray
            Design of shape (2,) inside the unit square.

        Returns
        -------
        float
            ``-(x0 + x1)``.
        """
        return -float(np.sum(design))

    def constraint(design: np.ndarray) -> np.ndarray:
        """Return the residual of ``x0 + x1 <= 1``.

        Parameters
        ----------
        design : np.ndarray
            Design of shape (2,).

        Returns
        -------
        np.ndarray
            ``[x0 + x1 - 1]``; nonpositive inside.
        """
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
    assert result.cost <= -1.0 + 3e-4
    output = result.output
    assert getattr(output, "returned_phase", None) in ("search", "refinement")


def test_search_history_limit_keeps_the_search_and_shortens_its_record() -> None:
    """A history limit keeps the design, cost, and iterations, and stores the latest records.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The pattern search reads no stored record, so the limit changes only what the result
    keeps. Minimizing the squared distance from ``(0.3, 0.7)`` in the unit square takes many
    iterations, so a limit of two drops records.

    Regression: a history limit that changes a search decision or keeps every record.
    """

    def objective(design: np.ndarray) -> float:
        """Return the squared distance of one design from (0.3, 0.7).

        Parameters
        ----------
        design : np.ndarray
            Design of shape (2,) inside the unit square.

        Returns
        -------
        float
            Squared Euclidean distance from (0.3, 0.7).
        """
        return float(np.sum((design - np.array([0.3, 0.7])) ** 2))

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
    """A seed repair with an allowance of 10 callback rows stops with ``MAX_EVALUATIONS``.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The stored Indoor design hovers for 24.9 min against its requirement of 30 min, so it fails
    and the phase I repair must work. One SLSQP iteration of the 13 coordinates and the margin
    ``s`` alone needs more than 10 rows, so the allowance stops the repair. The objective and
    constraint rows of its counts then stay within the allowance.

    Regression: the evaluation allowance of the seed repair is ignored.
    """
    problem = uav_problem()
    indoor = 0
    evaluator = uav_variant_evaluator(problem, indoor)
    start = problem.initial_designs[indoor]
    hover_time = evaluator.evaluate(start[None, :]).performance_deficit[0, 1]
    assert hover_time > 0.0
    repair = repair_seed(
        evaluator, start, problem.design_lower, problem.design_upper, maximum_evaluations=10
    )
    result = repair.solver_result
    assert isinstance(result, OptimizationResult)
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective + result.counts.constraints <= 10


def test_budgeted_score_search_matches_slsqp_and_respects_its_allowance() -> None:
    """The budgeted score search returns the SLSQP design and stops at its allowance.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The toy problem minimizes ``(x0 - 0.3)**2 + (x1 - 0.6)**2`` subject to ``x0 + x1 <= 0.8``
    in the unit square from ``[0.9, 0.1]``; its optimum is ``[0.25, 0.55]``. SciPy receives the
    same objective and constraint values through the point adapter as in a direct call of
    ``scipy_bounded_optimizer`` with ``maxiter=100``, so both calls return the same design. An
    allowance of 4 rows stops the search before its first iteration ends.

    Regression: a changed score-search path, or an ignored allowance.
    """

    def objective(design: np.ndarray) -> float:
        """Return the squared distance of one design from (0.3, 0.6).

        Parameters
        ----------
        design : np.ndarray
            Design of shape (2,) inside the unit square.

        Returns
        -------
        float
            ``(x0 - 0.3)**2 + (x1 - 0.6)**2``.
        """
        return float((design[0] - 0.3) ** 2 + (design[1] - 0.6) ** 2)

    def constraint(design: np.ndarray) -> np.ndarray:
        """Return the residual of ``x0 + x1 <= 0.8``.

        Parameters
        ----------
        design : np.ndarray
            Design of shape (2,).

        Returns
        -------
        np.ndarray
            ``[x0 + x1 - 0.8]``; nonpositive inside.
        """
        return np.array([float(np.sum(design)) - 0.8])

    start, lower, upper = np.array([0.9, 0.1]), np.zeros(2), np.ones(2)
    budgeted = budgeted_score_search(objective, start, lower, upper, constraint)
    direct = scipy_bounded_optimizer(
        objective, start, lower, upper, constraint, options={"maxiter": 100}
    )
    assert budgeted.design is not None and direct.design is not None
    assert_allclose(budgeted.design, direct.design, rtol=0.0, atol=1e-10)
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
    """Each new evaluation allowance must be a positive integer.

    Parameters
    ----------
    field : str
        Name of the allowance field of ``UavFamilyOptions``.
    value : float
        Invalid allowance: zero, a negative count, a Boolean, or a fraction.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A Boolean is not a count, and a search needs at least one evaluation. The options check
    rejects these values before any run starts.

    Regression: an invalid allowance reaches a solver.
    """
    with pytest.raises(ValueError, match=field):
        UavFamilyOptions(**{field: value})  # type: ignore[arg-type]


def test_tiny_study_gives_valid_independent_designs_no_dearer_than_the_seeds(
    tiny_study: UavFamilyResult,
) -> None:
    """Every step runs, and each independent design is valid and costs no more than its seed.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Step 7 keeps the cheapest valid result of several local searches, and the seed is one of
    its starts. So no independent design may cost more than the cost of its seed, and every
    kept design must meet all requirements and hulls. The relative differences of the cost
    summary must agree with the stored totals.

    Regression: a multi-start reference that is dearer than a valid start, or a cost summary
    whose percentages disagree with its totals.
    """
    result = tiny_study
    assert result.status == "complete"
    assert result.compensation is not None and result.metaheuristic is not None
    assert result.commonality_heuristic is not None
    independent = result.independent
    assert independent is not None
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
    """Each study unit gets a reproducible stream that no other unit shares.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A product of step 2 has the key ``(SOLUTION_SPACE_STREAM, product)`` and a genetic run of
    step 6 the key ``(METAHEURISTIC_STREAM, component, run)``. The same key must give the same
    draws, so the worker count and the number of runs cannot change a unit's stream. Different
    keys, including the empty key of the study stream, must give different draws.

    Regression: two units, or a unit and the study stream, that draw the same random numbers.
    """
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
    """A memoizing commonality finder returns the result of a new search, also when repeated.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``find_common_design`` is deterministic, so a stored answer must equal a new search of the
    same regions. The intervals [0.6, 1] and [0.7, 1] share [0.7, 1], so their subset has a
    witness. The interval [0, 0.2] shares no point with [0.6, 1], so that subset has none. The
    finder must keep both answers apart and return each one again unchanged.

    Regression: a memoizing finder that returns the answer of another subset or changes one.
    """
    domain = Box([0.0], [1.0])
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
    """Shared commonality answers keep the step 6 runs and avoid repeated searches.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study; it supplies the regions and the exhaustive family.
    monkeypatch : pytest.MonkeyPatch
        Records the region subset of each search of the shared finder and restores the module
        afterwards.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two genetic runs per component run once without and once with
    ``share_metaheuristic_answers``. The commonality search is deterministic. The shared
    finder carries the hull constraint of the family runs itself, so it must give every run
    the same selected assignment, cost, and design and the same assignment answers. A finder
    without the hull constraint accepts other common designs and fails these checks. Each
    selected group design must lie inside the component hull. The runs also share their solved
    assignments, so a later run records only the common-design searches that it still needs:
    each of them is a search of the independent run with the same answer, and the counted
    searches of a run do not grow. The searches that the shared finder actually runs are fewer,
    because the second run reuses the answers of the first. The shared finder memoizes its
    answers, so it searches no region subset twice. The solved assignments alone also give
    fewer searches, so only the subset record detects a finder that searches a subset again.

    Regression: a shared step 6 finder that changes a run, or that searches a region subset
    again in a later run.
    """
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
            assert second.candidate.assignment == first.candidate.assignment
            assert second.candidate.optimization.cost == first.candidate.optimization.cost
            design = first.candidate.optimization.design
            assert design is not None
            np.testing.assert_array_equal(second.candidate.optimization.design, design)
            assert [(item.assignment, item.cost) for item in second.assignment_results] == [
                (item.assignment, item.cost) for item in first.assignment_results
            ]
            independent_searches = [(item.members, item.result) for item in first.subset_results]
            for search in ((item.members, item.result) for item in second.subset_results):
                assert search in independent_searches
            for block in design.reshape(-1, width):
                assert hull(block)[0] <= _TINY_STUDY.constraint_tolerance
            first_count = first.diagnostics.common_design_evaluations
            assert second.diagnostics.common_design_evaluations <= first_count
            requested += first_count
    assert 0 < len(searched_subsets) < requested
    assert len(set(searched_subsets)) == len(searched_subsets)


def test_solution_spaces_do_not_depend_on_the_worker_count(tiny_study: UavFamilyResult) -> None:
    """A process pool grows the same step 2 solution spaces as the serial run.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study, grown with one worker.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each product of step 2 draws from its own stream of the seed (``unit_stream``), so the
    order and the process in which the products run cannot change their draws. Two worker
    processes must therefore give the boxes, iteration counts, and component measures of the
    serial run.

    Regression: a worker count that changes the seeded solution spaces of step 2.
    """
    problem = tiny_study.problem
    assert tiny_study.seeds is not None and tiny_study.solution_spaces is not None
    seeds = np.vstack([search.seeds[0] for search in tiny_study.seeds])
    evaluators = tuple(
        uav_variant_evaluator(problem, variant) for variant in range(len(problem.variant_names))
    )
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


def test_shared_metaheuristic_answers_keep_the_runs_and_cut_the_cost_solves(
    tiny_study: UavFamilyResult,
) -> None:
    """Step 6 with shared answers selects the same assignments at the same costs.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study; its regions and component family feed step 6.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The commonality and cost searches of step 6 are deterministic, and each run draws from
    its own stream. A run that reads the answers of an earlier run therefore makes the
    genetic decisions of an independent run. Both genetic runs of a component start with
    the all-shared and the all-unshared assignment, so the second run reuses at least these
    answers and makes fewer assignment evaluations.

    Regression: a study flag that changes a selected assignment or cost of step 6, or that
    does not reach the shared store of solved assignments.
    """
    assert tiny_study.solution_spaces is not None and tiny_study.component_family is not None
    regions = [
        tuple(candidate_regions(space.component)[index] for space in tiny_study.solution_spaces)
        for index in range(len(QUADROTOR_COMPONENTS))
    ]
    studies = [
        metaheuristic_study(
            tiny_study.problem,
            regions,
            tiny_study.component_family,
            replace(_TINY_STUDY, number_metaheuristic_runs=2, share_metaheuristic_answers=share),
            4,
        )
        for share in (False, True)
    ]
    independent, shared = studies
    for alone, together in zip(independent, shared, strict=True):
        for first, reused in zip(alone.runs, together.runs, strict=True):
            assert reused.candidate.assignment == first.candidate.assignment
            assert reused.candidate.optimization.cost == first.candidate.optimization.cost
        np.testing.assert_array_equal(
            together.finite_cost_assignments, alone.finite_cost_assignments
        )
        assert (
            together.runs[1].diagnostics.assignment_evaluations
            < alone.runs[1].diagnostics.assignment_evaluations
        )


def test_separable_group_searches_give_each_group_one_checked_design(
    tiny_study: UavFamilyResult,
) -> None:
    """With separable group searches, both step 3 searches join one checked design per group.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study; the box of its first product forms the product boxes
        and the product regions.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The study option ``separable_group_searches`` must reach both family searches of step 3.
    The box search (:func:`box_family_search`) gets five products with the spaces of the first
    product. The component search (:func:`component_family_search`) gets five distinct motor
    regions: the motor box of the first product, shrunk by 20 percent of its width and shifted
    along its diagonal from product to product. Every group intersection is nonempty, so all
    52 assignments are available, and the 31 groups occur in 1 to 15 assignments each. The
    family cost is a sum of group costs, so one search per group serves all assignments. Each
    group must therefore have the same block in every assembled design, and each record must
    hold the check of the assembled design (``"assembled-group-designs"``), not a joint search
    output. Each block must lie in the box or the region of every member and inside the hull at
    the step 3 family tolerance ``1e-6``. The recomputed cost must match the assignment cost.
    In the component search, the search of a group starts at the witness of its pattern and
    keeps a design only when it is cheaper. So no group block may cost more than its witness,
    and at least one block must cost less, which shows that the group searches ran.

    Regression: a study search that ignores the option; a separable route that searches a group
    again per assignment, mixes the blocks of different groups, or keeps the witnesses instead
    of the group designs; or an unchecked design.
    """
    problem = tiny_study.problem
    assert tiny_study.solution_spaces is not None
    first = tiny_study.solution_spaces[0]
    settings = replace(_TINY_STUDY, separable_group_searches=True)
    columns = list(QUADROTOR_COMPONENTS["motor"].indices)
    lower, upper = first.box.candidate_box.as_array()[:, columns]
    shrink = 0.2 * (upper - lower)
    domain = Box(problem.design_lower[columns], problem.design_upper[columns])
    motor_regions = tuple(
        BoundingBoxRegion(domain, Box(lower + shrink * shift, upper - shrink * (1.0 - shift)))
        for shift in np.linspace(0.0, 1.0, 5)
    )
    families = (
        *box_family_search(problem, [first] * 5, settings).components,
        *component_family_search(problem, [motor_regions], ("motor",), settings),
    )
    for family in families:
        width = len(QUADROTOR_COMPONENTS[family.name].indices)
        hull = hull_constraint(family.name)
        cost = _cost_function(problem, family.name)
        regions = family.regions
        blocks: dict[tuple[int, ...], np.ndarray] = {}
        assert len(family.finite_candidates) == len(family.result.candidates) == 52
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
                assert hull(block)[0] <= 1e-6
                for member in members:
                    if isinstance(regions, np.ndarray):
                        assert np.all(regions[0][:, member] <= block)
                        assert np.all(block <= regions[1][:, member])
                    else:
                        assert regions[member].classify(block[None, :]).is_inside[0]
        assert len(blocks) == 31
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


def test_saved_figures_are_written_and_only_kept_summary_figures_stay_open(
    tiny_study: UavFamilyResult, tmp_path: Path
) -> None:
    """With a save folder, every figure is written, and only the kept summary figures stay open.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study.
    tmp_path : Path
        Temporary folder of the figure files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression. The autouse fixture of
        ``conftest.py`` closes the kept figures after the test.

    Notes
    -----
    A saved run draws the summary figures of each component, the assignment figures, and the
    convergence figures of every search, with the compensation study also of its A-space
    searches. With ``keep_figures``, it returns the summary figures of the tiny study (a
    solution-space, a cost, and a run-distribution figure per component) as open pyplot
    figures, so ``plt.show()`` can display them. The case figures, which number in the
    hundreds in a full study, are saved and released at once, so no other figure stays open.
    A summary figure that is not kept follows the same release path as the case figures.
    Every figure is saved in each requested format: PNG and PDF by default, and only SVG
    when the display settings ask for SVG alone (summary figures only, to keep the test
    short). Each image also has its editable figure file ``<name>.pickle.gz``.

    Regression: saved runs that skip the summary figures or the compensation convergence
    figures, keep case figures open, close the summary figures that the caller asked to
    keep, skip a requested format, or write a format that was not requested.
    """
    open_before = set(plt.get_fignums())
    default_folder = tmp_path / "default"
    kept = draw_family_figures(
        tiny_study,
        save_folder=default_folder,
        assignment_figures=True,
        search_metric_figures=True,
        keep_figures=True,
    )
    assert len(kept) == 3 * len(COMPONENT_NAMES)
    assert set(plt.get_fignums()) - open_before == {figure.number for figure in kept}
    for index, name in enumerate(QUADROTOR_COMPONENTS, start=1):
        folder = default_folder / f"component-{index}-{name}"
        assert (folder / "solution-spaces.png").is_file()
        assert (folder / "solution-spaces.pdf").is_file()
        assert (folder / "cost-vs-number-of-designs.pdf").is_file()
    product = default_folder / "product-1"
    assert (product / "box" / "TotalMeasure.pdf").is_file()
    assert (product / "compensation" / "TotalMeasure.png").is_file()
    assert (product / "compensation" / "evaluations-per-iteration.pdf").is_file()
    svg_folder = tmp_path / "svg"
    draw_family_figures(
        tiny_study,
        save_folder=svg_folder,
        keep_figures=False,
        options=UavFigureOptions(formats=("svg",)),
    )
    # Beside each image, the editable figure file <name>.pickle.gz holds the figure itself.
    images = [
        path
        for path in svg_folder.rglob("*")
        if path.is_file() and not path.name.endswith(".pickle.gz")
    ]
    assert {path.suffix for path in images} == {".svg"}
    assert all(path.with_suffix(".pickle.gz").is_file() for path in images)


def _summary_figure(figures: Sequence[Figure], title: str) -> Figure:
    """Return the one kept figure whose figure title or first axes title is ``title``.

    Parameters
    ----------
    figures : sequence of Figure
        Kept summary figures of one drawing call.
    title : str
        Exact figure title (``suptitle``) or title of the first axes.

    Returns
    -------
    Figure
        The only figure with that title.
    """
    matches = [
        figure
        for figure in figures
        if figure.get_suptitle() == title or (figure.axes and figure.axes[0].get_title() == title)
    ]
    assert len(matches) == 1, title
    return matches[0]


def test_uav_figure_options_select_panels_lines_and_titles(
    tiny_study: UavFamilyResult,
) -> None:
    """The display toggles remove the runtime panel, the median lines, and the cost parameters.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study (one genetic run per component).

    Returns
    -------
    None
        No return value. Failed assertions report a regression. The autouse fixture of
        ``conftest.py`` closes the kept figures.

    Notes
    -----
    With every toggle off, the motor run-distribution figure has two panels and no
    ``Median`` line, and the cost title names no parameter. With the defaults it has three
    panels and a ``Median`` line in the runtime panel: run times are always finite, while the
    single run of the tiny study can lack a finite cost. The default cost title states
    ``e = -0.01`` and the complexity cost 3,500,000 with four significant digits.

    Regression: a display toggle that does not reach its figure.
    """
    assert tiny_study.metaheuristic is not None
    failed = 1 - tiny_study.metaheuristic[0].statistics.number_finite_runs
    runs_title = f"motor metaheuristic runs (N = 1, failed = {failed})"
    reduced = draw_family_figures(
        tiny_study,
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
    # Close the first set, so the open pyplot figures stay below the warning limit of 20.
    for figure in reduced:
        plt.close(figure)
    full = draw_family_figures(tiny_study, keep_figures=True)
    runs = _summary_figure(full, runs_title)
    assert len(runs.axes) == 3
    assert "Median" in [line.get_label() for line in runs.axes[2].lines]
    _summary_figure(full, "motor: e = -0.01, complexity cost 3.5e+06")


def test_uav_figure_size_sets_the_cost_figure_and_keeps_the_proportions(
    tiny_study: UavFamilyResult,
) -> None:
    """A base size of half the default cost figure halves every default figure size.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The base size is the cost-figure size; the default is the golden landscape (6.4, 3.955)
    inches. Half of it scales every width and every height by one half, so the cost figure is
    (3.2, 1.978) and the solution-space figure of the three-coordinate motor is half of its
    default (8.4, 14.6).

    Regression: a size that applies to one figure only, or swaps width and height.
    """
    half = (3.2, 0.5 * 6.4 / GOLDEN_RATIO)
    kept = draw_family_figures(
        tiny_study, keep_figures=True, options=UavFigureOptions(figure_size=half)
    )
    cost = _summary_figure(kept, "motor: e = -0.01, complexity cost 3.5e+06")
    assert_allclose(cost.get_size_inches(), half, rtol=0.0, atol=1e-9)
    spaces = _summary_figure(kept, "Component 1: motor solution spaces")
    assert_allclose(spaces.get_size_inches(), [4.2, 7.3], rtol=0.0, atol=1e-9)


def test_reduced_3d_figure_keeps_its_axis_labels_clear_and_inside(
    tiny_study: UavFamilyResult,
) -> None:
    """At a base size of (3.2, 2.2) inches, the 3-D axis labels stay clear and inside the figure.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study.

    Returns
    -------
    None
        No return value. Failed assertions report a regression. The autouse fixture of
        ``conftest.py`` closes the kept figures.

    Notes
    -----
    Matplotlib leaves the axis labels of 3-D axes out of the constrained layout, so the
    layout alone does not keep them clear. The text therefore scales with the base size, and
    a reduced 3-D solution-space figure gets a right margin. The test draws the kept motor
    solution-space figure (six 3-D tiles and one legend below them) without rendering and
    measures the drawn boxes: no x, y, or z axis label overlaps the legend or the title of
    another tile, and every axis label lies inside the figure.

    Regression: 3-D axis labels of a reduced figure that overlap the legend below the axes or
    the title of the next tile, or reach past the right edge of the figure, as with 12-point
    text at every base size.
    """
    kept = draw_family_figures(
        tiny_study, keep_figures=True, options=UavFigureOptions(figure_size=(3.2, 2.2))
    )
    spaces = _summary_figure(kept, "Component 1: motor solution spaces")
    spaces.draw_without_rendering()
    legend = spaces.legends[0].get_window_extent()
    edges = spaces.bbox
    tiles = [axes for axes in spaces.axes if isinstance(axes, Axes3D)]
    assert len(tiles) == 6
    for number, tile in enumerate(tiles):
        titles = [other.title.get_window_extent() for other in tiles if other is not tile]
        for axis in (tile.xaxis, tile.yaxis, tile.zaxis):
            label = axis.label.get_window_extent()
            name = f"tile {number}: {axis.label.get_text()}"
            assert not label.overlaps(legend), name
            assert not any(label.overlaps(title) for title in titles), name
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
    """A figure setting outside its domain raises ``ValueError`` when the record is built.

    Parameters
    ----------
    settings : dict of str to object
        One invalid field of ``UavFigureOptions``.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A figure size needs two positive finite numbers. The formats must be a nonempty tuple of
    distinct values from ``png``, ``pdf``, and ``svg``.

    Regression: an invalid setting reaches Matplotlib.
    """
    with pytest.raises(ValueError, match=next(iter(settings))):
        UavFigureOptions(**settings)  # type: ignore[arg-type]


def test_assignment_count_histogram_has_one_bin_per_integer(
    tiny_study: UavFamilyResult,
) -> None:
    """The assignment-count panel puts each integer count into its own unit bin.

    Parameters
    ----------
    tiny_study : UavFamilyResult
        Shared result of the tiny study (one genetic run per component).

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The bins of the count panel run from ``min - 0.5`` to ``max + 0.5`` in steps of 1. With
    one run, the panel holds one bar of width 1 centered on the count of that run.

    Regression: integer counts in fractional bins.
    """
    metaheuristic = tiny_study.metaheuristic
    assert metaheuristic is not None
    motor = metaheuristic[0]
    count = float(motor.finite_cost_assignments[0])
    kept = draw_family_figures(tiny_study, keep_figures=True)
    runs = _summary_figure(
        kept,
        f"motor metaheuristic runs (N = 1, failed = {1 - motor.statistics.number_finite_runs})",
    )
    bars = [patch for patch in runs.axes[1].patches if isinstance(patch, Rectangle)]
    heights = [bar.get_height() for bar in bars]
    assert heights.count(1.0) == 1 and sum(heights) == 1.0
    bar = bars[heights.index(1.0)]
    assert bar.get_width() == pytest.approx(1.0, abs=1e-12)
    assert bar.get_x() + bar.get_width() / 2.0 == pytest.approx(count, abs=1e-12)


@pytest.mark.slow
def test_create_figures_false_draws_no_figure(tmp_path: Path) -> None:
    """``create_figures=False`` saves no figure file, also with a run folder.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The run folder records the console log. Without figures, it holds no PNG or PDF file,
    and the step times have no ``"figures"`` entry.

    Regression: a run folder forces figures.
    """
    result = run(
        replace(_TINY_STUDY, create_figures=False), results_folder=tmp_path, show_figures=False
    )
    assert result.run_folder is not None
    assert not [path for path in result.run_folder.rglob("*") if path.suffix in (".png", ".pdf")]
    assert "figures" not in result.step_seconds


def test_preview_runs_no_search() -> None:
    """``run_optimization=False`` evaluates the stored designs and runs no step.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The preview shows the stored designs without the long search. Its status says so, and the
    step results stay unavailable.

    Regression: the preview starting the study or reporting a complete status.
    """
    result = run(UavFamilyOptions(run_optimization=False), results_folder=None, show_figures=False)
    assert result.status == "model-preview"
    assert result.seeds is None and result.cost_summary is None
    assert result.stored_performance.shape == (5, 5)


#: Tiny study with a run folder: PNG files only, so saving stays short.
_SAVED_TINY_STUDY = replace(_TINY_STUDY, figures=UavFigureOptions(formats=("png",)))


def _figure_files(folder: Path) -> set[str]:
    """Return the relative paths of the PNG figure files below a run folder.

    Parameters
    ----------
    folder : pathlib.Path
        Run folder.

    Returns
    -------
    set of str
        Relative paths with forward slashes.
    """
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*.png")}


def synthetic_figure_data() -> UavFigureData:
    """Return the synthetic figure data of the reference vector ``G345-uav-figure-data.json``.

    No inputs.

    Returns
    -------
    UavFigureData
        Five products; two-coordinate components as unit squares (one face) and
        three-coordinate components as unit cubes (six faces). Each component has a box family
        with one searched assignment (all products share one design) and one unsearched
        assignment (cost ``+inf``, no design), and a component family with one searched
        assignment of three groups. No compensation, metaheuristic, or search metrics.
    """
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


def test_saved_run_writes_results_checkpoints_and_redraws_its_figures(tmp_path: Path) -> None:
    """A saved run writes its results file and five checkpoints, and a redraw draws its figures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Parent of the run folder and of the redraw folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``Results.json`` holds every value that a figure draws, so the redraw writes the same set
    of summary and case figure files as the run, without any search. Each checkpoint holds its
    own product, numbered from one.

    Regression: a missing file, or a redraw whose figure set differs from the run.
    """
    result = run(_SAVED_TINY_STUDY, results_folder=tmp_path / "run", show_figures=False)
    assert result.run_folder is not None
    document = read_run_results(result.run_folder / "Results.json")
    assert document["run_name"] == "uav_product_family"
    assert document["results"]["status"] == "complete"  # type: ignore[index, call-overload]
    assert "figure_data" in document["results"]  # type: ignore[operator]
    for number in range(1, 6):
        checkpoint = read_run_results(result.run_folder / f"checkpoint-product-{number}.json")
        assert checkpoint["results"]["status"] == "checkpoint"  # type: ignore[index, call-overload]
        assert checkpoint["results"]["product_number"] == number  # type: ignore[index, call-overload]
    redraw_figures(
        result.run_folder / "Results.json",
        results_folder=tmp_path / "redraw",
        show_figures=False,
        options=UavFigureOptions(formats=("png",)),
    )
    (redraw_folder,) = (tmp_path / "redraw" / "uav_product_family").iterdir()
    assert not (redraw_folder / "Results.json").exists()
    assert _figure_files(redraw_folder) == _figure_files(result.run_folder)


def test_preview_writes_results_without_figure_data(tmp_path: Path) -> None:
    """The preview writes its stored-design responses, which hold no figure data to redraw.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The preview evaluates only the stored designs, so its results file has the two ``5 x 5``
    response matrices and no figure data; a redraw of it raises before it creates a folder.

    Regression: the preview writes no file, or a redraw draws figures of a run that never ran.
    """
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
    """Figure data written to a results file reads back equal and draws the summary figures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Run folder of the file and of the figures.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The synthetic figure data is the reference vector ``G345-uav-figure-data.json``. Its
    unsearched assignments have the nonfinite cost ``+inf``, so the round trip also checks the
    nonfinite tag. Each of the five components draws two summary figures (solution spaces and
    cost); there is no metaheuristic figure.

    Regression: a key, a kind, or a tag that does not round-trip, or a figure that the figure
    data cannot reach.
    """
    data = synthetic_figure_data()
    write_run_results(
        tmp_path,
        run_name="uav_product_family",
        elapsed_seconds=0.0,
        settings={},
        results={"status": "complete", "figure_data": figure_data_mapping(data)},
    )
    assert read_uav_figure_data(tmp_path / "Results.json") == data
    draw_family_figures(
        data,
        keep_figures=False,
        save_folder=tmp_path / "figures",
        options=UavFigureOptions(formats=("png",)),
    )
    assert len(_figure_files(tmp_path / "figures")) == 10


def _without_product_spaces(component: ComponentFigureData) -> ComponentFigureData:
    """Return the component with no product space: ``spaces`` is empty.

    Parameters
    ----------
    component : ComponentFigureData
        Component of the synthetic figure data.

    Returns
    -------
    ComponentFigureData
        Copy of ``component`` with the change; every key and value kind stays.
    """
    return replace(component, spaces=())


def _with_short_box_bound(component: ComponentFigureData) -> ComponentFigureData:
    """Return the component whose first box space has a lower bound of one entry.

    Parameters
    ----------
    component : ComponentFigureData
        Component of the synthetic figure data.

    Returns
    -------
    ComponentFigureData
        Copy of ``component`` with the change; every key and value kind stays.
    """
    first = replace(component.spaces[0], box_lower=np.zeros(1))
    return replace(component, spaces=(first, *component.spaces[1:]))


def _with_missing_group_bounds(component: ComponentFigureData) -> ComponentFigureData:
    """Return the component whose three-group assignment has the bounds of two groups only.

    Parameters
    ----------
    component : ComponentFigureData
        Component of the synthetic figure data.

    Returns
    -------
    ComponentFigureData
        Copy of ``component`` with the change; every key and value kind stays.
    """
    family = component.families[1]
    assignment = family.assignments[0]
    shorter = replace(assignment, group_bounds=assignment.group_bounds[:2])
    return replace(
        component, families=(component.families[0], replace(family, assignments=(shorter,)))
    )


def _with_faceless_hull(component: ComponentFigureData) -> ComponentFigureData:
    """Return the component whose 2-D catalogue hull has vertices but no face.

    Parameters
    ----------
    component : ComponentFigureData
        Component of the synthetic figure data.

    Returns
    -------
    ComponentFigureData
        Copy of ``component`` with the change; every key and value kind stays.
    """
    return replace(component, catalogue_hull=Polytope(np.zeros((4, 2)), ()))


def _in_frame(
    change: Callable[[ComponentFigureData], ComponentFigureData],
) -> Callable[[UavFigureData], UavFigureData]:
    """Return the change of the figure data that changes only its component ``frame`` (index 1).

    Parameters
    ----------
    change : callable
        Change of one component, for example :func:`_with_short_box_bound`.

    Returns
    -------
    callable
        Function that returns a copy of the figure data with ``change`` applied to the
        two-coordinate component ``frame``.
    """

    def changed(data: UavFigureData) -> UavFigureData:
        """Return a copy of the figure data with its component ``frame`` changed.

        Parameters
        ----------
        data : UavFigureData
            Synthetic figure data.

        Returns
        -------
        UavFigureData
            Copy of ``data``; only the component at index 1 differs.
        """
        components = list(data.components)
        components[1] = change(components[1])
        return replace(data, components=tuple(components))

    return changed


def _with_six_products(data: UavFigureData) -> UavFigureData:
    """Return the figure data with a sixth product, one more than the product colors.

    Parameters
    ----------
    data : UavFigureData
        Synthetic figure data with five products.

    Returns
    -------
    UavFigureData
        Copy of ``data`` with a sixth product name, a copy of the last product space in every
        component, and the last group label repeated in every assignment. The group count and
        every other length stay consistent, so only the product count is unsupported.
    """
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
    """A results file whose lengths or widths disagree raises with the key path and draws nothing.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder of the results file and parent of the redraw folder.
    change : callable
        Change of the synthetic figure data.
    key_path : str
        Key path that the error must name.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each change keeps every key and every value kind, so only the dependent lengths and widths
    reveal it: one product space per product, the component width for bounds, one entry per
    group label for the group bounds, one face for a 2-D polytope, and at most five products,
    one per product color.

    Regression: such a file decodes, and the redraw creates its run folder before it fails with
    an ``IndexError`` or draws figures that do not match the products.
    """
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
