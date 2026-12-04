# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check golden-section and backtracking line searches, their traces, bounds, and options."""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    BacktrackingOptions,
    Bounds,
    GoldenSectionOptions,
    LineSearchResult,
    NonlinearConstraints,
    ObjectiveEvaluator,
    OptimizationProblem,
    backtracking_search,
    golden_section_search,
)


def _golden_options(**changes: int | float) -> GoldenSectionOptions:
    """Return accurate golden-section options with per-test overrides."""

    values: dict[str, int | float] = {
        "initial_step_relative_factor": 0.1,
        "sectioning_relative_tolerance": 1e-4,
        "max_iterations": 40,
    }
    values.update(changes)
    return GoldenSectionOptions(**values)  # type: ignore[arg-type]


def test_golden_section_finds_quadratic_minimum_with_trials_inside_the_step_limit() -> None:
    """Golden-section search finds each captured quadratic target and keeps trials in [0, 4]."""

    def captured_quadratic(target: float) -> Callable[[FloatArray], float]:
        """Return a quadratic whose minimizer is the captured target."""

        def objective(design: FloatArray) -> float:
            """Evaluate the squared distance to the captured target."""
            return float((design[0] - target) ** 2)

        return objective

    for target in (2.0, 1.5):
        objective = captured_quadratic(target)
        result = golden_section_search(
            objective, np.array([0.0]), np.array([1.0]), 4.0, options=_golden_options()
        )
        assert result.step_size == pytest.approx(target, abs=1e-2)
        assert objective(np.array([result.step_size])) < 1e-4
        assert result.iterations
        assert all(0.0 <= item.step_size <= 4.0 for item in result.iterations)


def test_golden_section_respects_maximum_step() -> None:
    """A minimizer beyond the maximum step 3 returns the endpoint 3."""

    result = golden_section_search(
        lambda design: float((design[0] - 10.0) ** 2),
        np.array([0.0]),
        np.array([1.0]),
        3.0,
        options=_golden_options(),
    )

    assert result.step_size >= 0.0
    assert result.step_size <= 3.0
    assert result.step_size == pytest.approx(3.0, abs=1e-2)


def test_golden_section_retains_scaled_quadratic_curvature() -> None:
    """An objective scale of 1e-20 does not disable quadratic interpolation."""

    result = golden_section_search(
        lambda design: float(1e-20 * (design[0] - 2.0) ** 2),
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        options=_golden_options(),
    )

    assert result.step_size == pytest.approx(2.0, abs=1e-10)


@pytest.mark.parametrize(("initial_step", "first_trial"), [(0.125, 0.125), (10.0, 0.5)])
def test_golden_section_bracketing_controls_expansion_and_evaluates_the_returned_step(
    initial_step: float, first_trial: float
) -> None:
    """The first trial is initial_step if it fits, else a fraction of the line."""

    def objective(design: FloatArray) -> float:
        """Evaluate (x - 1.5)**2."""
        return float((design[0] - 1.5) ** 2)

    result = golden_section_search(
        objective,
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        options=_golden_options(
            initial_step=initial_step,
            initial_step_relative_factor=0.125,
            bracketing_update_factor=3.0,
        ),
    )

    assert result.converged
    assert result.step_size == pytest.approx(1.5, abs=1e-2)
    final = result.iterations[-1]
    assert final.step_size == result.step_size
    assert final.objective == pytest.approx(objective(final.point), abs=1e-15)
    bracketing_steps = [
        item.step_size for item in result.iterations if item.search_type.casefold() == "bracketing"
    ]
    # On [0, 4] the trial 0.125 fits. The trial 10 does not, so the first is 0.125 * 4.
    assert bracketing_steps[1] == pytest.approx(first_trial, abs=1e-15)
    assert all(0.0 <= value <= 4.0 for value in bracketing_steps)
    assert all(np.diff(bracketing_steps) >= 0.0)


def test_golden_section_rejects_a_step_without_strict_decrease() -> None:
    """An increasing line returns the rejected step zero, without strict decrease."""
    # Every positive trial of f = t lies above f(0) = 0.
    result = golden_section_search(lambda design: float(design[0]), [0.0], [1.0], 1.0)
    assert not result.converged
    assert result.step_size == 0.0
    trial = result.last_rejected_trial
    assert trial is not None
    assert trial.search_type == "quadratic_interpolation"
    assert trial.objective is not None
    assert trial.objective >= 0.0


def test_golden_section_accepts_an_infinite_maximum_step() -> None:
    """An infinite maximum step expands from the unit trial to bracket the minimum t = 10."""
    result = golden_section_search(
        lambda design: float((design[0] - 10.0) ** 2), [0.0], [1.0], np.inf
    )
    assert result.converged
    assert result.step_size == pytest.approx(10.0, abs=1e-8)


@pytest.mark.parametrize("direction,maximum", [(1.0, 1.0), (1e-200, 1e200), (1e200, 1e-200)])
@pytest.mark.parametrize("target", [0.25, 1.0])
def test_golden_search_preserves_equivalent_finite_lines(
    direction: float, maximum: float, target: float
) -> None:
    """Reciprocal direction and step scales reach the same interior minimum or endpoint."""
    # initial_step = maximum scales with the line, so every pair samples the same designs.
    # The default first trial 1 would move only 1e-200 along the direction 1e-200.
    result = golden_section_search(
        lambda point: float((point[0] - target) ** 2),
        [0.0],
        [direction],
        maximum,
        options=GoldenSectionOptions(initial_step=maximum),
    )
    point = result.step_size * direction
    assert result.converged
    assert np.isfinite(point)
    assert_allclose(point, target, atol=1e-6, rtol=0.0)


def test_golden_search_keeps_actual_zero_direction_stationary() -> None:
    """A zero direction keeps the start and its objective and does not claim decrease."""
    result = golden_section_search(lambda point: float((point[0] - 1) ** 2), [0.0], [0.0], 1.0)
    assert not result.converged
    assert_allclose(result.step_size, 0.0, atol=1e-12)
    assert_allclose(result.iterations[-1].point, [0.0], atol=1e-12)
    assert_allclose(result.iterations[-1].objective, 1.0, atol=1e-12)


def test_golden_section_zero_length_returns_zero_step() -> None:
    """A zero-length line returns the rejected zero step as explicit evidence."""

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 1)**2."""
        return float((point[0] - 1.0) ** 2)

    zero = golden_section_search(objective, np.array([0.0]), np.array([1.0]), 0.0)
    assert zero.step_size == pytest.approx(0.0, abs=1e-12)
    assert not zero.converged
    assert zero.iterations[0].search_type == "zero_length"
    # The start is the only admissible point, so it is the rejected zero step.
    rejected = zero.last_rejected_trial
    assert rejected is not None
    assert rejected.step_size == 0.0
    assert_allclose(rejected.point, [0.0])


def test_line_searches_find_descent_step_and_record_work() -> None:
    """Both searches find a descent step, and each trace value equals its trial objective."""

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 2)**2."""
        return float((point[0] - 2.0) ** 2)

    golden = golden_section_search(objective, np.array([0.0]), np.array([1.0]), 4.0)
    backtracking = backtracking_search(
        objective,
        np.array([0.0]),
        np.array([1.0]),
        4.0,
        directional_derivative=-4.0,
        options=BacktrackingOptions(sufficient_decrease_fraction=0.3),
    )
    assert golden.step_size == pytest.approx(2.0, abs=5e-5)
    assert golden.converged
    assert objective(np.array([golden.step_size])) < 1e-8
    for search in (golden, backtracking):
        assert search.iterations
        for record in search.iterations:
            assert_allclose(record.point, [record.step_size], atol=1e-12)
            assert record.objective is not None
            assert record.objective == pytest.approx(objective(record.point), abs=5e-11)
    assert backtracking.step_size > 0.0
    assert backtracking.converged
    # Armijo: f(t) <= f(0) + c * t * slope, with f(0) = 4, c = 0.3, and slope -4.
    assert objective(np.array([backtracking.step_size])) <= (
        4.0 - 0.3 * backtracking.step_size * 4.0 + 1e-12
    )


@pytest.mark.parametrize("backtracking", [False, True])
def test_line_search_objective_receives_one_design_vector(backtracking: bool) -> None:
    """Both line searches pass one design vector, not a row matrix, to the objective."""

    def objective(point: FloatArray) -> float:
        """Reject non-vector input and evaluate the squared distance to (1, 1)."""
        if point.shape != (2,):
            raise ValueError("design vector")
        return float(np.sum((point - 1.0) ** 2))

    if backtracking:
        result = backtracking_search(
            objective, [0.0, 0.0], [1.0, 1.0], 1.0, directional_derivative=-4.0
        )
    else:
        result = golden_section_search(objective, [0.0, 0.0], [1.0, 1.0], 1.0)
    assert result.converged
    assert_allclose(result.step_size, 1.0, atol=1e-6, rtol=0.0)


def test_armijo_boundary_accepts_equality_and_failed_search_retains_last_trial() -> None:
    """Armijo accepts exact threshold equality, and a failed search keeps its last trial."""
    # With the default fraction 0.3, f = -0.3 t equals the Armijo threshold at every step.
    accepted = backtracking_search(
        lambda x: -0.3 * x[0], [0.0], [1.0], 1.0, directional_derivative=-1.0
    )
    assert accepted.converged
    assert accepted.step_size == pytest.approx(1.0, abs=1e-9)
    failed = backtracking_search(
        lambda x: x[0] ** 2,
        [0.0],
        [1.0],
        1.0,
        directional_derivative=-1.0,
        options=BacktrackingOptions(max_iterations=2, step_contraction_factor=0.5),
    )
    assert not failed.converged
    assert failed.step_size == pytest.approx(0.0, abs=1e-9)
    assert failed.last_rejected_trial is not None
    assert failed.last_rejected_trial.step_size == pytest.approx(0.5, abs=1e-9)
    assert failed.last_rejected_trial.objective == pytest.approx(0.25, abs=1e-9)


def test_exhausted_backtracking_returns_the_evaluated_start() -> None:
    """Exhausted backtracking returns the evaluated start, not an unevaluated worse step."""
    # The only trial, step 10, moves x**2 from 1 to 81.
    result = backtracking_search(
        lambda x: float(x[0] ** 2),
        [1.0],
        [-1.0],
        10.0,
        directional_derivative=-2.0,
        options=BacktrackingOptions(max_iterations=1, initial_step=10.0),
    )
    assert not result.converged
    assert result.step_size == pytest.approx(0.0, abs=1e-12)


def test_backtracking_starts_at_the_unit_step() -> None:
    """Default backtracking starts at min(1, maximum_step), not the full line length."""
    result = backtracking_search(
        lambda x: float((x[0] - 2.0) ** 2), [0.0], [1.0], 10.0, directional_derivative=-4.0
    )
    assert result.converged
    assert result.step_size == 1.0
    assert result.iterations[1].step_size == 1.0


def test_backtracking_keeps_trials_and_probes_inside_bounds() -> None:
    """Bounded backtracking keeps trials and derivative probes inside the box."""
    calls: list[float] = []

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 2)**2 and fail outside [0, 1]."""
        assert 0.0 <= point[0] <= 1.0
        calls.append(float(point[0]))
        return float((point[0] - 2.0) ** 2)

    # The box shortens the step limit 10 to 0.5. The start value replaces the start call.
    result = backtracking_search(
        objective,
        [0.5],
        [1.0],
        10.0,
        starting_value=2.25,
        bounds=Bounds([0.0], [1.0]),
    )
    assert result.converged
    assert result.step_size == 0.5
    assert 0.5 not in calls


def test_golden_section_bounds_keep_rounded_trials_inside_the_box() -> None:
    """Golden-section search clips rounded endpoint trials onto a finite upper bound."""
    lower, upper = -1.0, 2.5768574068568086
    start, direction = -0.34053656700181567, 0.9792650049457704
    limit = (upper - start) / direction
    # The rounded x + t * d lands one unit in the last place above the upper bound.
    assert start + limit * direction > upper

    def objective(point: FloatArray) -> float:
        """Evaluate -x and fail outside [lower, upper]."""
        assert lower <= point[0] <= upper
        return -float(point[0])

    result = golden_section_search(
        objective, [start], [direction], 10.0, bounds=Bounds([lower], [upper])
    )
    assert result.converged
    assert result.step_size == limit
    assert result.iterations[-1].point[0] == upper


def test_backtracking_rejects_a_non_descent_direction() -> None:
    """An ascent direction returns step zero without convergence."""

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 1)**2."""
        return float((point[0] - 1.0) ** 2)

    # At 0 the gradient is -2, so direction -1 has the directional derivative +2.
    rejected = backtracking_search(
        objective,
        np.array([0.0]),
        np.array([-1.0]),
        1.0,
        directional_derivative=2.0,
    )
    assert rejected.step_size == pytest.approx(0.0, abs=1e-12)
    assert not rejected.converged


def test_armijo_rejects_dimension_broadcast_before_objective() -> None:
    """Mismatched point, direction, and bound dimensions fail before any objective call."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail when invalid inputs reach the objective."""
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="dimensions"):
        backtracking_search(forbidden, [0, 0], [1], 1.0)
    with pytest.raises(ValueError, match="bounds"):
        backtracking_search(forbidden, [0], [1], 1.0, bounds=Bounds([0.0, 0.0], [1.0, 1.0]))


def test_both_searches_reject_a_boolean_maximum_step() -> None:
    """Golden-section and backtracking searches reject a bool maximum step with TypeError."""

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail when invalid inputs reach the objective."""
        raise RuntimeError("callback reached")

    with pytest.raises(TypeError, match="maximum_step"):
        golden_section_search(forbidden, [1.0], [-1.0], True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="maximum_step"):
        backtracking_search(
            forbidden,
            [1.0],
            [-1.0],
            True,
            directional_derivative=-2.0,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("factory", "keywords"),
    [
        (GoldenSectionOptions, {"max_iterations": 0}),
        (GoldenSectionOptions, {"max_iterations": True}),
        (GoldenSectionOptions, {"initial_step_relative_factor": 0.0}),
        (GoldenSectionOptions, {"initial_step_relative_factor": 1.1}),
        (GoldenSectionOptions, {"bracketing_update_factor": 1.0}),
        (GoldenSectionOptions, {"sectioning_relative_tolerance": 0.0}),
        (GoldenSectionOptions, {"sectioning_relative_tolerance": np.inf}),
        (GoldenSectionOptions, {"sectioning_relative_tolerance": 1.5}),
        (GoldenSectionOptions, {"tolerance": 0.1}),
        (GoldenSectionOptions, {"initial_step": 0.0}),
        (BacktrackingOptions, {"sufficient_decrease_fraction": 1.0}),
        (BacktrackingOptions, {"step_contraction_factor": 0.0}),
        (BacktrackingOptions, {"initial_step": np.inf}),
    ],
)
def test_line_search_options_reject_invalid_domains(
    factory: type[GoldenSectionOptions] | type[BacktrackingOptions],
    keywords: dict[str, int | float],
) -> None:
    """Invalid iteration, bracketing, sectioning, and decrease options are rejected."""
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)


def test_golden_section_records_keep_the_design_that_the_objective_received() -> None:
    """An objective that overwrites its argument cannot change the recorded trial designs."""

    def overwriting(point: FloatArray) -> float:
        """Return (x - 1)**2 and then overwrite the argument with NaN."""
        value = float((point[0] - 1.0) ** 2)
        point[:] = np.nan
        return value

    # The known start value keeps the start out of the callback.
    result = golden_section_search(overwriting, [0.0], [1.0], 4.0, starting_value=1.0)
    assert result.converged
    for record in result.iterations:
        assert_allclose(record.point, [record.step_size], atol=1e-15)


def test_reused_bracket_point_saves_one_sectioning_sample() -> None:
    """Reusing the bracket middle saves one objective call and adds one interior sample."""
    calls: list[float] = []

    def parabola(point: FloatArray) -> float:
        """Record one call and evaluate (t - 3)**2."""
        calls.append(float(point[0]))
        return float((point[0] - 3.0) ** 2)

    # From t = 0 bracketing expands to (1, 2, 4) with the interior middle 2.
    default = golden_section_search(parabola, [0.0], [1.0], np.inf, starting_value=9.0)
    default_calls = len(calls)
    calls.clear()
    reused = golden_section_search(
        parabola,
        [0.0],
        [1.0],
        np.inf,
        starting_value=9.0,
        options=GoldenSectionOptions(reuse_bracket_point=True),
    )
    assert default.converged and reused.converged
    assert default.step_size == pytest.approx(3.0, abs=1e-6)
    assert reused.step_size == pytest.approx(3.0, abs=1e-6)
    assert len(calls) == default_calls - 1
    setup = [
        record
        for record in reused.iterations
        if record.search_type == "sectioning" and record.iteration == 0
    ]
    assert len(setup) == 1
    assert 1.0 < setup[0].step_size < 4.0 and setup[0].step_size != 2.0


def test_reused_bracket_point_keeps_the_minimizer_of_an_unequal_bracket() -> None:
    """Bracket reuse keeps the minimizer when the bracket middle has no golden spacing."""
    # Bracketing ends at (0, 1, 2): the middle is at the center, not a golden position.
    for reuse in (False, True):
        result = golden_section_search(
            lambda point: float((point[0] - 1.0) ** 2),
            [0.0],
            [1.0],
            2.0,
            options=GoldenSectionOptions(
                reuse_bracket_point=reuse, sectioning_relative_tolerance=1e-8, max_iterations=100
            ),
        )
        assert result.converged
        assert result.step_size == pytest.approx(1.0, abs=1e-7)
        for record in result.iterations:
            if record.search_type == "sectioning":
                left, right = record.working_interval
                assert left <= 1.0 <= right


def _shifted_square(point: FloatArray) -> float:
    """Return (x - 1)**2 of a one-variable design."""
    return float((point[0] - 1.0) ** 2)


def _history_switch_cases(retain_history: bool) -> dict[str, LineSearchResult]:
    """Run two accepted and three rejected line searches with one history setting."""
    golden = GoldenSectionOptions(retain_history=retain_history)
    backtracking = BacktrackingOptions(retain_history=retain_history)
    one_trial = BacktrackingOptions(max_iterations=1, retain_history=retain_history)
    return {
        "golden": golden_section_search(_shifted_square, [0.0], [1.0], 3.0, options=golden),
        "backtracking": backtracking_search(
            _shifted_square, [0.0], [1.0], 3.0, options=backtracking
        ),
        "flat-golden": golden_section_search(lambda _: 1.0, [0.0], [1.0], 3.0, options=golden),
        "overstated-slope": backtracking_search(
            _shifted_square, [0.0], [1.0], 3.0, directional_derivative=-100.0, options=one_trial
        ),
        "non-descent": backtracking_search(
            _shifted_square, [0.0], [-1.0], 3.0, options=backtracking
        ),
    }


def test_line_search_history_switch_keeps_step_counts_and_trials() -> None:
    """Dropping the line-search trace keeps the steps, decisions, counts, and trial evidence."""
    retained = _history_switch_cases(True)
    dropped = _history_switch_cases(False)
    # Backtracking without a slope evaluates the start, two gradient probes, and one trial.
    assert retained["backtracking"].n_evaluations == 4
    for name in ("golden", "backtracking"):
        accepted = retained[name]
        assert accepted.converged
        assert accepted.step_size == pytest.approx(1.0, abs=1e-12)
        assert accepted.accepted_trial == accepted.iterations[-1]
        assert accepted.last_rejected_trial is None
    flat_trial = retained["flat-golden"].last_rejected_trial
    assert flat_trial is not None and flat_trial.search_type == "quadratic_interpolation"
    # Step 1 gives 0, above the Armijo threshold 1 - 0.3 * 100 = -29.
    overstated_trial = retained["overstated-slope"].last_rejected_trial
    assert overstated_trial is not None and overstated_trial.step_size == 1.0
    # Along -1 the slope is positive, so backtracking evaluates no trial.
    assert retained["non-descent"].last_rejected_trial is None
    for name, kept in retained.items():
        lean = dropped[name]
        assert kept.iterations and lean.iterations == ()
        assert lean.step_size == kept.step_size
        assert lean.converged is kept.converged
        assert lean.n_evaluations == kept.n_evaluations
        assert lean.accepted_trial == kept.accepted_trial
        assert lean.last_rejected_trial == kept.last_rejected_trial


def test_line_search_with_an_evaluator_keeps_the_accepted_evaluation() -> None:
    """A search over an evaluator returns the evaluation record of its accepted design."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 3.0),
    )
    # The default policy has no constraint terms, but the evaluator still evaluates x - 3.
    evaluator = ObjectiveEvaluator(problem)
    result = golden_section_search(evaluator, [0.0], [1.0], 2.0)
    assert result.converged
    trial, evaluation = result.accepted_trial, result.accepted_evaluation
    assert trial is not None and evaluation is not None
    assert np.array_equal(evaluation.point, trial.point)
    assert evaluation.objective == trial.objective
    assert evaluation.constraints is not None
    assert_allclose(evaluation.constraints.inequality, [trial.point - 3.0], atol=1e-12)
    assert evaluator.constraint_evaluations == evaluator.objective_evaluations
    assert result.n_evaluations == evaluator.objective_evaluations
