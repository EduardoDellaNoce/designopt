# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check golden-section and backtracking line searches against analytic line minima.

Controlled quadratics give known minimizers along a line and known curvature at several scales.
Each trace must pair every evaluated trial design with its recorded objective.
A failed search must return the evaluated start, not an unevaluated or worsening step.
Both searches start at the absolute first trial ``initial_step``; both can keep their trials,
and backtracking also its derivative probes, inside a box.
"""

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
    """Construct accurate options while allowing one-test overrides.

    Parameters
    ----------
    **changes : int | float
        Named GoldenSectionOptions overrides of the finite positive search defaults.

    Returns
    -------
    GoldenSectionOptions
        Search options with the selected per-test overrides applied to the
        controlled defaults.

    Notes
    -----
    Defaults use a 0.1 line-relative fallback, a 1e-4 sectioning tolerance, and
    forty iterations. Individual tests replace only controls relevant to their line
    geometry.
    """

    values: dict[str, int | float] = {
        "initial_step_relative_factor": 0.1,
        "sectioning_relative_tolerance": 1e-4,
        "max_iterations": 40,
    }
    values.update(changes)
    return GoldenSectionOptions(**values)  # type: ignore[arg-type]


def test_golden_section_finds_quadratic_minimum_and_retains_all_phases() -> None:
    """Captured quadratic targets retain their analytic minima and admissible trace.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Each captured convex square has its unique minimum at the bound target. All
    trial steps must remain in [0, 4], regardless of which target the callback
    captures.

    Regression: Prevent lost captured targets or trials outside the admissible line.
    """

    def captured_quadratic(target: float) -> Callable[[FloatArray], float]:
        """Bind a target in a callable that the Python search evaluates.

        Parameters
        ----------
        target : float
            Finite scalar target captured by the returned objective; the test uses 2 or
            1.5.

        Returns
        -------
        Callable[[FloatArray], float]
            Scalar quadratic callback whose minimizer is the captured finite target.

        Notes
        -----
        The returned function closes over target. Distinct targets must stay bound to
        their own quadratics instead of sharing a later loop value.
        """

        def objective(design: FloatArray) -> float:
            """Evaluate the quadratic with the captured target.

            Parameters
            ----------
            design : FloatArray
                Finite real design vector, shape (1,), for the stated polynomial or
                derivative callback.

            Returns
            -------
            float
                Real scalar value ``float((design[0] - target) ** 2)`` at the supplied
                design.

            Notes
            -----
            The square is nonnegative and vanishes only at the captured target. The line
            search receives one coordinate, not a batch matrix.
            """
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
    """A minimizer beyond the admissible line returns the maximum step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The square (t - 10)**2 decreases throughout [0, 3]. Its constrained line minimum
    is therefore the upper endpoint three.

    Regression: Prevent an outlying minimizer from producing an inadmissible line step.
    """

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
    """Objective scaling below machine epsilon does not disable quadratic
    interpolation.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Positive objective scaling preserves the minimizer t = 2. Curvature tests must
    use relative information rather than compare tiny function units with an
    absolute epsilon.

    Regression: Prevent tiny objective units from disabling useful quadratic interpolation.
    """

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
    """The first trial is initial_step when it fits, otherwise a fraction of the line.

    Parameters
    ----------
    initial_step : float
        Positive absolute first trial; an oversized trial uses the configured
        fraction of the finite line. Cases: ``0.125``, ``10.0``.
    first_trial : float
        Expected first positive bracketing trial after finite-line fallback. Cases:
        ``0.125``, ``0.5``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    On [0, 4] the trial 0.125 fits. The trial 10 does not, so the search starts at
    0.125 * 4 = 0.5. Expansion by three then brackets the minimum 1.5, and the last
    record holds the evaluated returned step.

    Regression: Prevent ignored bracketing controls or returned steps without evaluated records.
    """

    def objective(design: FloatArray) -> float:
        """Evaluate the shifted quadratic with its minimum at 1.5.

        Parameters
        ----------
        design : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float((design[0] - 1.5) ** 2)`` at the supplied design.

        Notes
        -----
        On the line [0, 4], the convex square has its unique minimum at 1.5. Trial
        records can therefore be checked directly.
        """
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
    assert bracketing_steps[1] == pytest.approx(first_trial, abs=1e-15)
    assert all(0.0 <= value <= 4.0 for value in bracketing_steps)
    assert all(np.diff(bracketing_steps) >= 0.0)


def test_golden_section_rejects_a_step_without_strict_decrease() -> None:
    """An increasing line has no lower value, so the search returns step zero,
    rejected.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Every positive trial of f = t lies above f(0) = 0, so the evaluated returned
    step cannot be strictly lower than the start. The search rejects it and keeps it
    as the last rejected trial.

    Regression: Prevent an increasing line from being accepted without strict objective decrease.
    """
    result = golden_section_search(lambda design: float(design[0]), [0.0], [1.0], 1.0)
    assert not result.converged
    assert result.step_size == 0.0
    trial = result.last_rejected_trial
    assert trial is not None
    assert trial.search_type == "quadratic_interpolation"
    assert trial.objective is not None
    assert trial.objective >= 0.0


def test_golden_section_accepts_an_infinite_maximum_step() -> None:
    """A ray without a restricting bound expands from the unit step to bracket t = 10.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A finite minimum along an infinite ray can still be bracketed by expansion from
    a finite unit trial. The quadratic minimum is t = 10.

    Regression: Prevent an unrestricted ray from failing to bracket a finite minimum.
    """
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
    """Reciprocal scales reach the same analytic interior minimum or boundary endpoint.

    Parameters
    ----------
    direction : float
        Finite search direction; reciprocal test scales represent the same endpoint.
        Cases: ``1.0``, ``1e-200``, ``1e+200``.
    maximum : float
        Nonnegative maximum line step; controlled searches use only min(fixed_step,
        maximum). Cases: ``1.0``, ``1e+200``, ``1e-200``.
    target : float
        Finite scalar minimizer captured by the quadratic callback. Cases: ``0.25``,
        ``1.0``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A first trial at the full line, ``initial_step = maximum``, scales with the
    line, so every pair samples the same designs. The default absolute first trial 1
    would instead move only 1e-200 along the direction 1e-200, where the objective
    cannot resolve any change.

    Regression: Prevent reciprocal direction and step scales from changing the finite line minimum.
    """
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
    """An actual zero direction leaves the initial design and its recorded objective
    intact.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    No positive step exists, so the search holds no evidence of decrease and does
    not accept.

    Regression: Prevent zero directions from inventing decrease or changing the start record.
    """
    result = golden_section_search(lambda point: float((point[0] - 1) ** 2), [0.0], [0.0], 1.0)
    assert not result.converged
    assert_allclose(result.step_size, 0.0, atol=1e-12)
    assert_allclose(result.iterations[-1].point, [0.0], atol=1e-12)
    assert_allclose(result.iterations[-1].objective, 1.0, atol=1e-12)


def test_golden_section_zero_length_returns_zero_step() -> None:
    """A zero admissible line length retains the explicit zero-length outcome.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Only the start is admissible when maximum step is zero. A recorded rejected zero
    step conveys the available evidence without claiming decrease.

    Regression: Prevent a zero-length line from losing its explicit rejected-start evidence.
    """

    def objective(point: FloatArray) -> float:
        """Evaluate a controlled shifted quadratic.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float((point[0] - 1.0) ** 2)`` at the supplied design.

        Notes
        -----
        The unique unconstrained minimum is x = 1. A zero-length admissible line from
        zero cannot reach it.
        """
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
    """Golden-section and Armijo searches produce inspectable evaluation traces.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    On (t - 2)**2 from zero, the slope is -4. An accepted Armijo step must satisfy
    f(t) <= 4 - c*4*t, while each trace value must equal its design's objective.

    Regression: Prevent trace values from disagreeing with trials or Armijo decrease.
    """

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 2)**2 on one scalar design vector.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float((point[0] - 2.0) ** 2)`` at the supplied design.

        Notes
        -----
        The line starts at zero with derivative -4. The analytic minimum at two checks
        both bracketing and Armijo decrease.
        """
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
    assert objective(np.array([backtracking.step_size])) <= (
        4.0 - 0.3 * backtracking.step_size * 4.0 + 1e-12
    )


@pytest.mark.parametrize("backtracking", [False, True])
def test_line_search_objective_receives_one_design_vector(backtracking: bool) -> None:
    """The scalar interface supplies one vector at every evaluated trial design.

    Parameters
    ----------
    backtracking : bool
        True tests Armijo backtracking; False tests golden-section search. Cases:
        ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both search APIs evaluate a scalar function of one design vector. A matrix could
    broadcast through arithmetic while violating that callback contract.

    Regression: Prevent line searches from passing a row matrix instead of one design vector.
    """

    def objective(point: FloatArray) -> float:
        """Reject a matrix interface and evaluate a known two-dimensional quadratic.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (2,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float(np.sum((point - 1.0) ** 2))`` at the supplied
            design.

        Notes
        -----
        The two-dimensional square vanishes at (1, 1). The explicit vector-shape
        assertion rejects a batch interface even when broadcasting could evaluate it.
        """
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
    """Exact threshold equality is accepted while rejection returns zero accepted step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Armijo uses a non-strict <= threshold, so exact equality is accepted. A failed
    two-trial search retains its last evaluated step 0.5 but accepts step zero.

    Regression: Prevent rejected threshold equality or loss of the last failed trial.
    """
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
    """A failed trial cannot return an unevaluated, worsening step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The first trial ``min(initial_step, maximum_step) = 10`` moves x**2 from 1 to
    81, so the only permitted trial fails.

    Regression: Prevent exhausted backtracking from returning an unevaluated worsening step.
    """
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
    """The default first trial is min(1, maximum_step), the natural Newton step.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Along (t - 2)**2 with maximum 10, the unit trial already meets the Armijo
    condition.

    Regression: Prevent default backtracking from starting at the entire allowed line length.
    """
    result = backtracking_search(
        lambda x: float((x[0] - 2.0) ** 2), [0.0], [1.0], 10.0, directional_derivative=-4.0
    )
    assert result.converged
    assert result.step_size == 1.0
    assert result.iterations[1].step_size == 1.0


def test_backtracking_keeps_trials_and_probes_inside_bounds() -> None:
    """With bounds, the box limits the line and the finite-difference probes.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    From x = 0.5 in [0, 1] the box shortens the step limit 10 to 0.5. The objective
    rejects every design outside the box, so any probe or trial outside it would
    raise. The supplied start value replaces the evaluation at the start.

    Regression: Prevent bounded trials or derivative probes from leaving the callback domain.
    """
    calls: list[float] = []

    def objective(point: FloatArray) -> float:
        """Evaluate (x - 2)**2 only inside the declared domain [0, 1].

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float((point[0] - 2.0) ** 2)`` at the supplied design.

        Notes
        -----
        Only [0, 1] is a valid callback domain. The unconstrained minimum at two lies
        outside it, so a bounded search reaches one.
        """
        assert 0.0 <= point[0] <= 1.0
        calls.append(float(point[0]))
        return float((point[0] - 2.0) ** 2)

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
    """With bounds, golden-section search evaluates only designs inside the box.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    From x = -0.34053656700181567 along d = 0.9792650049457704, the step limit to
    the upper bound u = 2.5768574068568086 is t = (u - x) / d. The rounded x + t * d
    lands one unit in the last place above u. The decreasing objective -x drives the
    search to that limit. The box shortens the supplied maximum 10 to t and clips
    the trials at t onto u.

    Regression: Prevent rounded endpoint trials from exceeding a finite upper bound.
    """
    lower, upper = -1.0, 2.5768574068568086
    start, direction = -0.34053656700181567, 0.9792650049457704
    limit = (upper - start) / direction
    assert start + limit * direction > upper

    def objective(point: FloatArray) -> float:
        """Evaluate -x only inside the declared domain [lower, upper].

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``-float(point[0])`` at the supplied design.

        Notes
        -----
        The linear objective decreases toward the finite upper endpoint. A rounded trial
        beyond that endpoint must be clipped before evaluation.
        """
        assert lower <= point[0] <= upper
        return -float(point[0])

    result = golden_section_search(
        objective, [start], [direction], 10.0, bounds=Bounds([lower], [upper])
    )
    assert result.converged
    assert result.step_size == limit
    assert result.iterations[-1].point[0] == upper


def test_backtracking_rejects_a_non_descent_direction() -> None:
    """An ascent direction returns zero accepted step without convergence.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    For (x - 1)**2 at zero, the gradient is -2. Direction -1 has directional
    derivative +2 and cannot be a descent direction.

    Regression: Prevent a supplied ascent derivative from producing an accepted positive step.
    """

    def objective(point: FloatArray) -> float:
        """Evaluate a controlled shifted quadratic.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        float
            Real scalar value ``float((point[0] - 1.0) ** 2)`` at the supplied design.

        Notes
        -----
        At zero, the gradient is -2. Direction -1 therefore has positive directional
        derivative and cannot satisfy a descent precondition.
        """
        return float((point[0] - 1.0) ** 2)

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
    """Armijo validates point, direction, and bounds before evaluation.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Point, direction, and bounds must have the same dimension. Validation precedes
    callbacks because NumPy broadcasting could otherwise hide a malformed line.

    Regression: Prevent dimension broadcasting from reaching the objective before validation.
    """

    def forbidden(point: FloatArray) -> NoReturn:
        """Fail if invalid line-search inputs reach the objective.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        None
            This callback never returns.

        Raises
        ------
        RuntimeError
            Any invocation means that validation failed to reject the input first.

        Notes
        -----
        The enclosing test checks that input validation runs before this callback.
        """
        raise RuntimeError("callback reached")

    with pytest.raises(ValueError, match="dimensions"):
        backtracking_search(forbidden, [0, 0], [1], 1.0)
    with pytest.raises(ValueError, match="bounds"):
        backtracking_search(forbidden, [0], [1], 1.0, bounds=Bounds([0.0, 0.0], [1.0, 1.0]))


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
    """Iteration, bracketing, sectioning, and decrease controls have explicit domains.

    Parameters
    ----------
    factory : type[GoldenSectionOptions] | type[BacktrackingOptions]
        Options constructor selected by pytest to validate the accompanying invalid
        control. Cases: ``GoldenSectionOptions``, ``BacktrackingOptions``.
    keywords : dict[str, int | float]
        Deliberately invalid keyword values. The test checks the named field and
        documented exception family.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Iteration counts must be positive integers. Search fractions, expansion factors,
    and tolerances must satisfy their separate documented domains; obsolete keywords
    raise TypeError.

    Regression: Prevent invalid iteration, bracketing, or decrease controls from being accepted.
    """
    with pytest.raises((TypeError, ValueError), match=next(iter(keywords))):
        factory(**keywords)


def test_golden_section_records_keep_the_design_that_the_objective_received() -> None:
    """An objective that overwrites its argument cannot change the recorded trial designs.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The search builds each trial design once and copies it before the callback. The objective
    writes NaN into its argument after it reads the value, so a record built from the same
    array would hold NaN. The known start value keeps the start out of the callback. Every
    record must hold ``start + step * direction`` instead.

    Regression: Prevent the single trial construction of the golden-section search from
    exposing its records to a callback that changes its argument.
    """

    def overwriting(point: FloatArray) -> float:
        """Return (x - 1)**2 and then overwrite the argument.

        Parameters
        ----------
        point : FloatArray
            Trial design, shape (1,).

        Returns
        -------
        float
            ``(x - 1)**2`` at the received design.
        """
        value = float((point[0] - 1.0) ** 2)
        point[:] = np.nan
        return value

    result = golden_section_search(overwriting, [0.0], [1.0], 4.0, starting_value=1.0)
    assert result.converged
    for record in result.iterations:
        assert_allclose(record.point, [record.step_size], atol=1e-15)


def test_reused_bracket_point_saves_one_sectioning_sample() -> None:
    """Sectioning from the bracket middle evaluates one setup sample instead of two.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Along the parabola (t - 3)**2 from t = 0, the unit first trial decreases the value, so
    bracketing expands to (1, 2, 4) with the interior middle 2. With the option, the middle is
    one sectioning point and only the other is new. The default sectioning evaluates two new
    interior points. Both searches accept a step near the minimizer 3, and the reused form makes
    exactly one objective call fewer.

    Regression: Prevent the bracket-reuse option from evaluating both setup points again, or
    from keeping a non-interior middle sample.
    """
    calls: list[float] = []

    def parabola(point: FloatArray) -> float:
        """Record one call and evaluate (t - 3)**2.

        Parameters
        ----------
        point : FloatArray
            Design on the line, shape (1,).

        Returns
        -------
        float
            ``(t - 3)**2``.
        """
        calls.append(float(point[0]))
        return float((point[0] - 3.0) ** 2)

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
    """Sectioning from a bracket middle at the interval center still finds the minimizer 1.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Along the parabola (t - 1)**2 from t = 0 with the maximum step 2, bracketing ends at
    (0, 1, 2): the middle sits at the center of the interval, not at a golden position. A
    tight sectioning tolerance runs many reductions. Each reduction must keep the retained
    sample interior and place the new one beside it; the fixed golden positions put a new
    sample on the wrong side of the retained one and discarded the minimizer near step 1.146.
    Every sectioning interval must contain the minimizer, and both forms return step 1.

    Regression: Prevent the bracket-reuse option from discarding the minimizer of a strictly
    convex line when the bracket middle has no golden spacing.
    """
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
    """Return ``(x - 1)**2`` of a one-variable design.

    Parameters
    ----------
    point : FloatArray
        Design vector, shape (1,).

    Returns
    -------
    float
        Objective value, zero at ``x = 1``.
    """
    return float((point[0] - 1.0) ** 2)


def _history_switch_cases(retain_history: bool) -> dict[str, LineSearchResult]:
    """Run the accepted and rejected line-search fixtures with one retention setting.

    Parameters
    ----------
    retain_history : bool
        Value of the ``retain_history`` option of every search.

    Returns
    -------
    dict[str, LineSearchResult]
        Results by case name: two accepted searches and three rejected searches.
    """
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
    """Dropping the line-search trace keeps the steps, decisions, calls, and trial evidence.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both searches accept step one on ``(x - 1)**2`` from zero along ``+1``. Backtracking without
    a directional derivative makes four objective calls: the start, two gradient probes, and one
    trial. Golden section on the flat objective ``1`` rejects its selected
    ``"quadratic_interpolation"`` record. With the overstated slope ``-100`` the trial at step
    one has value ``0`` above the Armijo threshold ``1 - 0.3 * 100 = -29``, so it is the last
    rejected trial. Along ``-1`` the slope is positive, so backtracking evaluates no trial and
    has no rejected trial. A retained trace ends with the accepted trial.

    Regression: retention changes decisions, counts, or evidence.
    """
    retained = _history_switch_cases(True)
    dropped = _history_switch_cases(False)
    assert retained["backtracking"].n_evaluations == 4
    for name in ("golden", "backtracking"):
        accepted = retained[name]
        assert accepted.converged
        assert accepted.step_size == pytest.approx(1.0, abs=1e-12)
        assert accepted.accepted_trial == accepted.iterations[-1]
        assert accepted.last_rejected_trial is None
    flat_trial = retained["flat-golden"].last_rejected_trial
    assert flat_trial is not None and flat_trial.search_type == "quadratic_interpolation"
    overstated_trial = retained["overstated-slope"].last_rejected_trial
    assert overstated_trial is not None and overstated_trial.step_size == 1.0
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
    """A search over a problem evaluator returns the evaluation record of its accepted design.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The default evaluator policy has no constraint terms, so the merit is ``(x - 1)**2`` and the
    search accepts a design near one. The evaluator still evaluates the inequality ``x - 3 <= 0``
    with every objective row, so the record holds the residual ``x - 3`` of the accepted design,
    and the constraint and objective row counts agree.

    Regression: no accepted response record, or a record of another design.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda x: (x[:, 0] - 1.0) ** 2,
        initial_design=[0.0],
        lower=[-5.0],
        upper=[5.0],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] - 3.0),
    )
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
