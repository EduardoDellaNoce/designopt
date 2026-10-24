"""Test the box solution space optimization (SSO) workflow.

The box workflow grows a candidate box, samples it, labels the samples, and trims the box. Each
test controls the samples and the requirement deficits. It checks the returned box and the
result signals, such as the termination reason.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

import numpy as np
import pytest

from designopt.core import DesignEvaluation
from designopt.core.geometry import Box
from designopt.sso import (
    BoxSsoOptions,
    BoxTrimmingControls,
    GrowthRateUpdate,
    LeannessPolicy,
    MappingEvaluator,
    SsoTerminationReason,
    TrimmingOrderMode,
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume,
    growth_rate_adaptation_volume_conservative,
    optimize_box,
    postprocess_box,
    trimming_order,
)


def _good(points: np.ndarray) -> DesignEvaluation:
    """Return strictly good, physically feasible labels for every controlled row."""
    return DesignEvaluation(-np.ones((len(points), 1)), -np.ones((len(points), 1)))


def _fixed_sampler(points: object) -> Callable[[Box, int, np.random.Generator], np.ndarray]:
    """Create a box sampler for a controlled example with literal values."""
    values = np.asarray(points, dtype=float)
    return lambda box, count, rng: values.copy()


def _constant(samples: np.ndarray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows."""
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class CountingThresholdEvaluator:
    """Record batch sizes and label designs by their first coordinate."""

    def __init__(self, *, all_acceptable: bool = False) -> None:
        """Initialize an evaluator with optional all-acceptable performance."""

        self.all_acceptable = all_acceptable
        self.batch_sizes: list[int] = []

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance and physical deficits for one sample batch."""

        self.batch_sizes.append(samples.shape[0])
        performance = (
            np.full(samples.shape[0], -1.0) if self.all_acceptable else samples[:, 0] - 0.5
        )
        physical = samples[:, 0] - 0.5 if self.all_acceptable else np.full(samples.shape[0], -1.0)
        return DesignEvaluation(performance[:, None], physical[:, None])


class ThresholdEvaluator:
    """Label designs below one half as acceptable and useful."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the performance deficit of one sample batch."""

        deficit = samples[:, 0][:, None] - 0.5
        return DesignEvaluation(deficit, np.full_like(deficit, -1.0))


class AllBadEvaluator:
    """Reject every supplied sample using a positive performance deficit."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return a strictly positive deficit for every supplied sample."""

        return DesignEvaluation(
            np.ones((samples.shape[0], 1)),
            np.empty((samples.shape[0], 0)),
        )


def test_box_optimizer_reproducible_and_typed() -> None:
    domain = Box(np.full(2, -1.0), np.ones(2))
    options = BoxSsoOptions(
        maximum_exploration_iterations=2,
        maximum_consolidation_iterations=1,
        number_samples=200,
        save_evaluated_samples=True,
        save_evaluation=True,
        save_is_good_performance=True,
        save_candidate_box_after_trim=True,
        apply_leanness=LeannessPolicy.NEVER,
    )
    first = optimize_box(
        CircleEvaluator(),
        np.zeros(2),
        domain,
        options=options,
        rng=np.random.default_rng(3),
    )
    second = optimize_box(
        CircleEvaluator(),
        np.zeros(2),
        domain,
        options=options,
        rng=np.random.default_rng(3),
    )
    np.testing.assert_allclose(first.candidate_box.as_array(), second.candidate_box.as_array())
    assert len(first.iterations) == 3
    assert first.iterations[0].evaluated_samples is not None
    assert np.all(domain.classify(first.candidate_box.as_array())[0])
    for record in first.iterations:
        assert record.evaluated_samples is not None
        assert record.evaluated_samples.shape[0] > 0
        assert record.evaluated_samples.shape == (record.number_evaluated_samples, domain.dimension)
        assert record.evaluation is not None and record.is_good_performance is not None
        assert record.box_after_trim is not None
        # The circle evaluator gives each retained row the analytic deficit |x|**2 - 0.5.
        expected_deficit = np.sum(record.evaluated_samples**2, axis=1) - 0.5
        np.testing.assert_allclose(
            record.evaluation.performance_deficit[:, 0],
            expected_deficit,
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_array_equal(record.is_good_performance, expected_deficit <= 0)
        kept_inside, _ = record.box_after_trim.classify(
            record.evaluated_samples[expected_deficit <= 0]
        )
        assert np.all(kept_inside)
    metrics = postprocess_box(first)
    assert metrics.evaluations.shape == (3,)


def test_box_run_with_default_options_approaches_the_exact_solution_box() -> None:
    """The seeded default run finds the box x0**2 <= 1, x1**2 <= 0.25 within five percent.

    The two independent requirements are satisfied exactly on [-1, 1] x [-0.5, 0.5], whose
    side lengths are 2 and 1. Sampled trimming places each bound between a kept and a
    rejected row, so the run can only approach these bounds.
    """
    evaluator = MappingEvaluator(
        lambda designs: np.column_stack((designs[:, 0] ** 2, designs[:, 1] ** 2)),
        performance_upper=np.array([1.0, 0.25]),
    )
    result = optimize_box(
        evaluator,
        np.array([0.0, 0.0]),
        Box(np.array([-2.0, -1.0]), np.array([2.0, 1.0])),
        options=BoxSsoOptions(),
        rng=np.random.default_rng(19),
    )
    np.testing.assert_allclose(result.candidate_box.lengths, [2.0, 1.0], rtol=0.05)
    np.testing.assert_allclose(
        result.candidate_box.as_array(), [[-1.0, -0.5], [1.0, 0.5]], rtol=0, atol=0.05
    )


def test_box_rejects_outside_samples_before_evaluator() -> None:
    """A caller-supplied sampler cannot send out-of-domain rows to an evaluator."""

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Fail if a rejected proposal reaches expensive evaluation."""
        raise AssertionError("outside samples reached evaluator")

    with pytest.raises(ValueError, match="sampler"):
        optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(
                maximum_iterations=1,
                number_samples=2,
                sampler=lambda box, n, rng: np.full((n, box.dimension), 2.0),
            ),
        )


def test_box_rejects_expanding_trim_result() -> None:
    """A custom trimming strategy must restrict its input candidate."""

    def trimmer(*args: object, **kwargs: object) -> tuple[Box, float]:
        """Return an invalid expanded candidate."""
        return Box([-5], [5]), 10.0

    with pytest.raises(ValueError, match="trimmer"):
        optimize_box(
            lambda x: DesignEvaluation(-np.ones((len(x), 1)), np.empty((len(x), 0))),
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=2,
                trimmer=trimmer,
                apply_leanness=LeannessPolicy.NEVER,
            ),
        )


def test_capped_custom_trimmer_must_report_its_completed_passes() -> None:
    """A capped trim result without pass evidence cannot be reported as complete work."""

    def unreported(
        samples: object,
        is_viable: object,
        order: object,
        candidate_box: Box,
        *,
        measure: object,
        slack: float,
        passes: object,
        controls: BoxTrimmingControls,
    ) -> tuple[Box, float]:
        """Return the input box without completed-pass or completeness evidence."""
        return candidate_box, 1.0

    with pytest.raises(ValueError, match="passes_completed"):
        optimize_box(
            _constant,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(
                trimmer=unreported,
                maximum_trimming_passes=1,
                number_samples=2,
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                adaptive_growth=False,
            ),
        )


def test_cap_that_refuses_the_first_batch_reports_not_run() -> None:
    """A run without an evaluated batch is not-run; the refusing cap stays in the reasons.

    The one-row cap cannot fund a two-row batch, so the run returns its seed without
    evidence. The termination priority puts not-run first, and termination_reasons keeps
    the evaluation limit that stopped the work.
    """

    def forbidden(samples: np.ndarray) -> DesignEvaluation:
        """Fail if the unfunded batch reaches the evaluator."""
        raise AssertionError("unfunded evaluation")

    result = optimize_box(
        forbidden,
        Box([0], [1]),
        Box([0], [1]),
        options=BoxSsoOptions(number_samples=2, maximum_function_evaluations=1),
    )
    assert result.termination_reason is SsoTerminationReason.NOT_RUN
    assert result.termination_reasons == (
        SsoTerminationReason.NOT_RUN,
        SsoTerminationReason.EVALUATION_LIMIT,
    )
    assert result.final_measure == pytest.approx(1.0)
    assert not result.iterations


_CAPPED_BOX_RUNS = {
    "budget": (_constant, BoxSsoOptions(number_samples=2, maximum_function_evaluations=4)),
    "converged": (
        _constant,
        BoxSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            fixed_consolidation_iterations=False,
            maximum_function_evaluations=2,
        ),
    ),
    "invalid": (
        AllBadEvaluator(),
        BoxSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=3,
            maximum_function_evaluations=2,
        ),
    ),
}


@pytest.mark.parametrize(
    ("run", "reasons", "rows"),
    [
        ("budget", (SsoTerminationReason.EVALUATION_LIMIT,), 4),
        (
            "converged",
            (SsoTerminationReason.CONSOLIDATION_COMPLETE, SsoTerminationReason.EVALUATION_LIMIT),
            2,
        ),
        (
            "invalid",
            (SsoTerminationReason.NO_VALID_SAMPLE, SsoTerminationReason.EVALUATION_LIMIT),
            2,
        ),
    ],
)
def test_exact_evaluation_cap_keeps_specific_termination_reasons(
    run: str, reasons: tuple[SsoTerminationReason, ...], rows: int
) -> None:
    """A cap reached at the last iteration is an evaluation limit; specific outcomes persist.

    The cap never sets the iteration limits, so exploration keeps its 20 iterations. Two-row
    batches under a four-row cap fund two exploration iterations; the next whole batch does
    not fit, and consolidation cannot start. Under a two-row cap, the only funded
    consolidation iteration either meets its purity or rejects every sample. Those specific
    outcomes take precedence over the exhausted cap, which stays second in the reasons.
    """
    evaluator, options = _CAPPED_BOX_RUNS[run]
    result = optimize_box(evaluator, Box([0.4], [0.6]), Box([0.0], [1.0]), options=options)
    assert result.termination_reasons == reasons
    assert result.termination_reason is reasons[0]
    assert sum(item.number_evaluated_samples for item in result.iterations) == rows


@pytest.mark.parametrize(("factor", "expected"), [(2.0, 0.15), (0.0, 0.02)])
def test_custom_growth_factor_is_clipped_to_the_configured_range(
    factor: float, expected: float
) -> None:
    """A custom growth policy cannot leave the default factor range [0.2, 1.5].

    The first rate 0.1 becomes 0.1 * 1.5 = 0.15 for factor two and 0.1 * 0.2 = 0.02 for zero.
    The box [0.25, 0.75] grows to [0.15, 0.85], so the measured size increases and the policy
    runs. Half of the two controlled rows are acceptable, so the full-purity exception does not
    apply.
    """
    result = optimize_box(
        lambda samples: DesignEvaluation(samples - 0.5, np.empty((len(samples), 0))),
        Box([0.25], [0.75]),
        Box([0.0], [1.0]),
        options=BoxSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=0,
            growth_adaptation=lambda purity, target, dimension, fraction: factor,
            apply_leanness=LeannessPolicy.NEVER,
            sampler=lambda box, count, rng: box.interpolate(np.array([[0.2], [0.8]])),
        ),
    )
    assert result.iterations[0].purity == pytest.approx(0.5, abs=1e-12)
    assert result.iterations[1].growth_rate == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("policy", "expected_factor"),
    [
        # Linear: p / t.
        (growth_rate_adaptation_linear, 0.75 / 0.7),
        # Volume: ((p * (1 - t)) / (t * (1 - p))) ** (1 / e) with e = 4 / 3.
        (growth_rate_adaptation_volume, ((0.75 * 0.3) / (0.7 * 0.25)) ** 0.75),
        # Conservative volume: ((1 - t) / (1 - p)) ** (1 / e).
        (growth_rate_adaptation_volume_conservative, (0.3 / 0.25) ** 0.75),
    ],
    ids=["linear", "volume", "volume-conservative"],
)
def test_each_built_in_growth_policy_sets_the_second_exploration_rate(
    policy: Callable[[float, float, int, float], float], expected_factor: float
) -> None:
    """Each built-in policy works as ``growth_adaptation`` and gives the hand-calculated rate.

    The initial box [1, 2]**2 grows by 0.125 of the domain width 4 to [0.5, 2.5]**2.
    Relative to the domain volume 16, the grown volume is Vg = 0.25 and the prior volume is
    Vp = 0.0625. Three of the four controlled rows have x0 <= 2, so purity is p = 0.75; the
    default target is t = 0.7. The acceptable fraction of added volume is
    a = (Vg * p - Vp) / (Vg - Vp) = 2 / 3; it does not depend on the volume unit. In d = 2
    dimensions with the minimum exponent m = 1, the exponent is e = d - (d - m) * a = 4 / 3.
    The second rate is 0.125 times the policy factor; every factor and rate lies inside the
    default clip ranges.
    """
    result = optimize_box(
        lambda samples: DesignEvaluation(samples[:, :1] - 2.0, np.empty((len(samples), 0))),
        Box([1.0, 1.0], [2.0, 2.0]),
        Box([0.0, 0.0], [4.0, 4.0]),
        options=BoxSsoOptions(
            number_samples=4,
            growth_rate=0.125,
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=0,
            growth_adaptation=policy,
            apply_leanness=LeannessPolicy.NEVER,
            sampler=lambda box, count, rng: box.interpolate(
                np.array([[0.0, 0.0], [0.25, 1.0], [0.5, 0.5], [1.0, 1.0]])
            ),
        ),
    )
    assert result.iterations[0].purity == pytest.approx(0.75, abs=1e-12)
    assert result.iterations[1].growth_rate == pytest.approx(0.125 * expected_factor, abs=1e-12)


def test_rollback_reduces_the_next_growth_rate_also_at_full_purity() -> None:
    """Every rolled-back batch multiplies the next rate by min(0.5, minimum_growth_factor).

    Every row has good performance but is physically infeasible. In requirement space Omega2,
    purity is then one, but no row is useful, so each batch rolls back. The default minimum
    growth factor 0.2 gives the rates 0.1, 0.02, and 0.004. No batch is accepted, so the
    returned box keeps no evaluated witness and the run reports ``no-valid-sample``.
    """
    result = optimize_box(
        lambda samples: DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1))),
        Box([0.4], [0.6]),
        Box([0.0], [1.0]),
        options=BoxSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
        ),
        rng=0,
    )
    assert [record.purity for record in result.iterations] == [1.0, 1.0, 1.0]
    assert [record.growth_rate for record in result.iterations] == pytest.approx(
        [0.1, 0.02, 0.004], rel=1e-12
    )
    assert all(
        record.growth_rate_update is GrowthRateUpdate.REDUCED_AFTER_ROLLBACK
        for record in result.iterations
    )
    assert [record.growth_rate_after_rollback for record in result.iterations] == pytest.approx(
        [0.02, 0.004, 0.0008], rel=1e-12
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.4], [0.6]], atol=1e-12)
    assert result.termination_reason is SsoTerminationReason.NO_VALID_SAMPLE


def test_custom_box_measure_does_not_change_the_growth_rate() -> None:
    """Growth adaptation compares geometric volumes, not the configured box measure.

    The squared volume is a valid trimming objective, but its ratios are not volume ratios.
    Both runs see the same first batch, so the second rate equals the volume-policy rate of
    ``test_each_built_in_growth_policy_sets_the_second_exploration_rate``.
    """
    expected = 0.125 * ((0.75 * 0.3) / (0.7 * 0.25)) ** 0.75
    rates = []
    for measure in (None, lambda box, fraction: fraction * float(np.prod(box.lengths)) ** 2):
        result = optimize_box(
            lambda samples: DesignEvaluation(samples[:, :1] - 2.0, np.empty((len(samples), 0))),
            Box([1.0, 1.0], [2.0, 2.0]),
            Box([0.0, 0.0], [4.0, 4.0]),
            options=BoxSsoOptions(
                number_samples=4,
                growth_rate=0.125,
                maximum_exploration_iterations=2,
                maximum_consolidation_iterations=0,
                measure=measure,
                apply_leanness=LeannessPolicy.NEVER,
                sampler=lambda box, count, rng: box.interpolate(
                    np.array([[0.0, 0.0], [0.25, 1.0], [0.5, 0.5], [1.0, 1.0]])
                ),
            ),
        )
        assert result.iterations[0].growth_rate_update is GrowthRateUpdate.ADAPTED
        rates.append(result.iterations[1].growth_rate)
    assert rates == pytest.approx([expected, expected], abs=1e-12)


def test_pure_consolidation_batch_still_applies_iteration_leanness() -> None:
    """Purity skips ordinary trimming, not leanness, under ``LeannessPolicy.ALWAYS``.

    Every row has good performance, so purity is one and trimming is skipped. The first row
    of each batch is physically infeasible, so it is not useful, and leanness moves the lower
    bound halfway to the nearest kept row: (0.1 + 0.2) / 2 = 0.15 in the unit box, then
    (0.235 + 0.32) / 2 = 0.2775 in the box [0.15, 1].
    """

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return good performance and an infeasible first row."""
        physical = np.where(np.arange(len(samples)) == 0, 1.0, -1.0)[:, None]
        return DesignEvaluation(-np.ones((len(samples), 1)), physical)

    result = optimize_box(
        evaluator,
        Box([0.0], [1.0]),
        Box([0.0], [1.0]),
        options=BoxSsoOptions(
            number_samples=3,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=2,
            sampler=lambda box, count, rng: box.interpolate(np.array([[0.1], [0.2], [0.9]])),
            save_candidate_box_after_trim=True,
        ),
    )
    boxes = [record.box_after_trim for record in result.iterations]
    assert [box.lower[0] for box in boxes if box is not None] == pytest.approx(
        [0.15, 0.2775], abs=1e-12
    )
    assert all(record.trimming_passes_completed is None for record in result.iterations)
    assert result.candidate_box.lower[0] == pytest.approx(0.2775, abs=1e-12)
    assert result.has_useful_retained_evidence


@pytest.mark.parametrize(
    ("metric", "reason", "count"),
    [
        (None, SsoTerminationReason.ITERATION_LIMIT, 3),
        (lambda previous, current: 0.0, SsoTerminationReason.EXPLORATION_CONVERGED, 1),
    ],
    ids=["normalized-endpoint-change", "custom-zero-change"],
)
def test_custom_geometry_change_controls_exploration_convergence(
    metric: Callable[[Box, Box], float] | None, reason: SsoTerminationReason, count: int
) -> None:
    """A custom metric replaces the normalized endpoint change of the convergence test.

    Every row is acceptable, so each batch keeps its grown box. Growth by 0.1 moves each
    endpoint by 0.1 in unit coordinates, above the default tolerance 0.01, so the default metric
    never converges. A metric that returns zero converges after the first batch.
    """
    result = optimize_box(
        _good,
        Box([0.4], [0.6]),
        Box([0.0], [1.0]),
        options=BoxSsoOptions(
            number_samples=2,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            fixed_exploration_iterations=False,
            adaptive_growth=False,
            geometry_change=metric,
        ),
        rng=0,
    )
    assert result.termination_reason is reason
    assert len(result.iterations) == count
    expected_change = 0.1 if metric is None else 0.0
    assert result.iterations[0].geometry_change == pytest.approx(expected_change, abs=1e-12)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf, [0.0, 0.0], "small"])
def test_invalid_custom_geometry_change_is_rejected(bad: object) -> None:
    """A custom convergence metric must return a finite nonnegative real scalar."""
    with pytest.raises(ValueError, match="geometry_change"):
        optimize_box(
            _good,
            Box([0.4], [0.6]),
            Box([0.0], [1.0]),
            options=BoxSsoOptions(
                number_samples=2,
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                fixed_exploration_iterations=False,
                geometry_change=lambda previous, current: bad,  # type: ignore[arg-type,return-value]
            ),
            rng=0,
        )


def test_saved_geometry_change_is_recorded_under_fixed_iterations() -> None:
    """The save_geometry_change diagnostic records the comparison without convergence.

    Fixed iterations disable exploration convergence, so the comparison runs only on request.
    Growth by 0.1 moves each endpoint by 0.1 in unit coordinates, and every row is acceptable,
    so each accepted batch changes the box by 0.1. The diagnostic changes no decision: both
    runs evaluate both batches and return the same box.
    """
    results = [
        optimize_box(
            _good,
            Box([0.4], [0.6]),
            Box([0.0], [1.0]),
            options=BoxSsoOptions(
                number_samples=2,
                maximum_exploration_iterations=2,
                maximum_consolidation_iterations=0,
                adaptive_growth=False,
                save_geometry_change=save,
            ),
            rng=0,
        )
        for save in (False, True)
    ]
    assert all(record.geometry_change is None for record in results[0].iterations)
    saved = [record.geometry_change for record in results[1].iterations]
    assert saved == pytest.approx([0.1, 0.1], abs=1e-12)
    for result in results:
        assert len(result.iterations) == 2
        assert result.candidate_box.lower[0] == pytest.approx(0.2, abs=1e-12)
        assert result.candidate_box.upper[0] == pytest.approx(0.8, abs=1e-12)


def test_budget_does_not_evaluate_a_partial_final_batch() -> None:
    """Stop when the remaining budget cannot fund the scheduled batch."""

    evaluator = CountingThresholdEvaluator()
    options = BoxSsoOptions(
        maximum_exploration_iterations=3,
        maximum_consolidation_iterations=0,
        maximum_function_evaluations=10,
        number_samples=6,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_box(
        evaluator,
        Box(np.array([0.0]), np.array([1.0])),
        Box(np.array([0.0]), np.array([1.0])),
        options=options,
        rng=np.random.default_rng(1),
    )
    assert evaluator.batch_sizes == [6]
    assert [item.number_evaluated_samples for item in result.iterations] == [6]


def test_end_only_leanness_uses_early_final_consolidation_sample() -> None:
    """Apply final leanness even when purity ends consolidation early."""

    evaluator = CountingThresholdEvaluator(all_acceptable=True)

    def sampler(
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return one useful and one non-useful point."""

        del box, number_samples, rng
        return np.array([[0.2], [0.8]])

    options = BoxSsoOptions(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=4,
        fixed_consolidation_iterations=False,
        number_samples=2,
        sampler=sampler,
        apply_leanness=LeannessPolicy.END_ONLY,
    )
    result = optimize_box(
        evaluator,
        Box(np.array([0.0]), np.array([1.0])),
        Box(np.array([0.0]), np.array([1.0])),
        options=options,
    )
    assert len(result.iterations) == 1
    assert result.candidate_box.upper[0] < 1.0
    np.testing.assert_array_equal(result.candidate_box.classify([[0.2], [0.8]])[0], [True, False])


def test_sampling_order_and_trimming_callbacks_are_used() -> None:
    """Route the box iteration through each configured strategy function."""

    def sampler(
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return a repeatable mixed-performance sample."""

        del box, number_samples, rng
        return np.array([[0.2], [0.8]])

    def orderer(
        is_exclude: object,
        score: object,
        *,
        mode: object,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return the controlled rejected row as the trimming target."""

        del is_exclude, score, mode, rng
        return np.array([[1]])

    def trimmer(
        samples: object,
        is_viable: object,
        order: object,
        candidate_box: Box,
        **kwargs: object,
    ) -> tuple[Box, float]:
        """Return a smaller box from the retained row to expose trimmer forwarding."""

        del candidate_box, kwargs
        points = np.asarray(samples)
        viable = np.asarray(is_viable, dtype=bool)
        np.testing.assert_allclose(points, [[0.2], [0.8]], atol=1e-12)
        np.testing.assert_array_equal(viable, [True, False])
        np.testing.assert_array_equal(order, [[1]])
        upper = 2 * float(points[viable, 0].max())
        return Box([0.0], [upper]), upper

    result = optimize_box(
        CountingThresholdEvaluator(),
        Box(np.array([0.0]), np.array([1.0])),
        Box(np.array([0.0]), np.array([1.0])),
        options=BoxSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=2,
            sampler=sampler,
            trimming_orderer=orderer,  # type: ignore[arg-type]
            trimmer=trimmer,  # type: ignore[arg-type]
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.0], [0.4]], atol=1e-12)


def test_default_box_optimization_orders_both_directions() -> None:
    """Pass the two-direction mode through the default box trimming loop."""

    modes: list[object] = []
    widths: list[int] = []

    def orderer(
        is_exclude: object,
        score: object,
        *,
        mode: object,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Record the requested mode and delegate to the shared orderer."""

        modes.append(mode)
        order = trimming_order(is_exclude, score, mode=mode, rng=rng)  # type: ignore[arg-type]
        widths.append(order.shape[1])
        return order

    def sampler(box: Box, number_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Return a repeatable mixed-performance sample."""

        del box, number_samples, rng
        return np.array([[0.2], [0.4], [0.9]])

    result = optimize_box(
        ThresholdEvaluator(),
        Box(np.array([0.0]), np.array([1.0])),
        Box(np.array([0.0]), np.array([1.0])),
        options=BoxSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=3,
            sampler=sampler,
            trimming_orderer=orderer,  # type: ignore[arg-type]
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    assert modes
    assert all(mode is TrimmingOrderMode.BOTH for mode in modes)
    assert all(width == 2 for width in widths)
    np.testing.assert_array_equal(
        result.candidate_box.classify([[0.2], [0.4], [0.9]])[0], [True, True, False]
    )


def test_box_omega2_trimming_retains_useful_designs() -> None:
    """Acceptable but physically useless rows cannot displace viable anchors."""
    samples = [[0.5], [0.2], [0.1], [0.9]]

    def evaluator(points: np.ndarray) -> DesignEvaluation:
        return DesignEvaluation(np.where((points > 0.3) & (points < 0.7), 1.0, -1.0), 0.6 - points)

    result = optimize_box(
        evaluator,
        Box([0], [1]),
        Box([0], [1]),
        options=BoxSsoOptions(
            number_samples=4,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=1,
            sampler=_fixed_sampler(samples),
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    np.testing.assert_array_equal(
        result.candidate_box.classify([[0.9], [0.2], [0.1]])[0], [True, False, False]
    )


def test_consolidation_accepts_pure_enough_box_before_trim() -> None:
    """Meeting the configured purity preserves the current box before trimming."""
    result = optimize_box(
        lambda points: DesignEvaluation(points - 0.5, -np.ones_like(points)),
        Box([0], [1]),
        Box([0], [1]),
        options=BoxSsoOptions(
            number_samples=3,
            maximum_exploration_iterations=0,
            maximum_consolidation_iterations=2,
            fixed_consolidation_iterations=False,
            consolidation_purity=0.6,
            sampler=_fixed_sampler([[0.1], [0.2], [0.9]]),
            apply_leanness=LeannessPolicy.NEVER,
        ),
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0], [1]], atol=1e-12)
    assert result.termination_reason.value == "consolidation-complete"


def test_failed_exploration_never_claims_convergence() -> None:
    """A rolled-back all-bad sample does not prove successful stabilization.

    Every batch rolls back, so the returned box keeps no evaluated acceptable and useful row.
    The run reports ``no-valid-sample`` instead of a limit.
    """
    result = optimize_box(
        lambda points: DesignEvaluation(np.ones_like(points), -np.ones_like(points)),
        Box([0.4], [0.6]),
        Box([0], [1]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            fixed_exploration_iterations=False,
            number_samples=2,
        ),
    )
    assert result.termination_reason.value == "no-valid-sample"
    assert not result.has_useful_retained_evidence
    assert len(result.iterations) == 3


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, [1.0], 1j, None, "invalid"])
def test_initial_measure_rejects_invalid_callback_results(bad: object) -> None:
    """Even a zero-iteration run validates its measure function."""
    with pytest.raises(ValueError, match="measure"):
        optimize_box(
            _good,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(maximum_iterations=0, measure=lambda box, fraction: bad),
        )


def test_zero_domain_normalization_and_consolidation_growth_are_unavailable() -> None:
    """Undefined normalization is NaN and consolidation records no growth rate."""
    result = optimize_box(
        _good,
        [0.5],
        Box([0.5], [0.5]),
        options=BoxSsoOptions(
            maximum_exploration_iterations=0, maximum_consolidation_iterations=1, number_samples=2
        ),
    )
    metrics = postprocess_box(result)
    assert np.isnan(metrics.normalized_measure).all()
    assert np.isnan(metrics.normalized_interval_size_after_trim).all()
    assert result.iterations[0].growth_rate is None


def test_disabled_adaptation_supports_purity_endpoint_and_zero_geometry_tolerance() -> None:
    """Disabled adaptation permits useful zero-growth and purity endpoint controls."""
    result = optimize_box(
        _good,
        Box([0.4], [0.6]),
        Box([0], [1]),
        options=BoxSsoOptions(
            adaptive_growth=False,
            growth_rate=0,
            maximum_growth_rate=0,
            maximum_growth_factor=0,
            minimum_growth_factor=0,
            maximum_purity_for_adaptation=1,
            target_accepted_fraction=0,
            exploration_geometry_tolerance=0,
            fixed_exploration_iterations=False,
            maximum_exploration_iterations=3,
            maximum_consolidation_iterations=0,
            apply_leanness=LeannessPolicy.NEVER,
            number_samples=2,
        ),
    )
    np.testing.assert_allclose(result.candidate_box.as_array(), [[0.4], [0.6]], atol=1e-12)
    assert result.termination_reason.value == "exploration-converged"
    with pytest.raises(ValueError, match="maximum_purity_for_adaptation"):
        BoxSsoOptions(maximum_purity_for_adaptation=1)


@pytest.mark.parametrize(("exploration_iterations", "evaluation_cap"), [(2, None), (2, 4), (3, 4)])
def test_box_run_continues_after_an_incomplete_trim_and_reports_work_limit(
    exploration_iterations: int, evaluation_cap: int | None
) -> None:
    """A one-pass cap leaves the first trim incomplete; the second trim completes.

    Two-row batches use a four-row evaluation cap in two iterations. The cap therefore
    ends the run at the end of a two-iteration schedule, or before a third iteration.
    The incomplete trim takes precedence over the iteration or evaluation limit.
    """

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Accept designs below 0.5."""
        return DesignEvaluation(samples - 0.5, np.empty((len(samples), 0)))

    options = BoxSsoOptions(
        number_samples=2,
        maximum_exploration_iterations=exploration_iterations,
        maximum_consolidation_iterations=0,
        maximum_function_evaluations=evaluation_cap,
        maximum_trimming_passes=1,
        trimming_passes="full",
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
        sampler=lambda box, count, rng: box.interpolate(np.array([[0.2], [0.8]])),
    )
    result = optimize_box(
        evaluator,
        Box([0.0], [1.0]),
        Box([0.0], [1.0]),
        options=options,
        rng=np.random.default_rng(0),
    )
    assert len(result.iterations) == 2
    assert not result.iterations[0].trimming_search_complete
    assert result.iterations[1].trimming_search_complete
    assert result.termination_reason == SsoTerminationReason.WORK_LIMIT


def test_debug_logging_reports_label_evaluation_counts(caplog: pytest.LogCaptureFixture) -> None:
    """Debug logging includes the observed per-label sample counts.

    The grown box [-0.3, 0.3] lies inside the disk of squared radius 0.5, so all four samples are
    acceptable.
    """

    options = BoxSsoOptions(
        number_samples=4,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=0,
        adaptive_growth=False,
        logging_level="debug",
    )
    with caplog.at_level(logging.DEBUG, logger="designopt.sso.box"):
        optimize_box(
            CircleEvaluator(),
            Box(np.array([-0.1]), np.array([0.1])),
            Box(np.array([-1.0]), np.array([1.0])),
            options=options,
            rng=np.random.default_rng(8),
        )
    messages = "\n".join(record.getMessage() for record in caplog.records)
    counts = dict(re.findall(r"\b(samples|physically_feasible|acceptable)\s*=\s*(\d+)", messages))
    assert counts == {"samples": "4", "physically_feasible": "4", "acceptable": "4"}


def test_box_run_at_standard_info_severity_reports_progress_for_each_iteration(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``logging_level=logging.INFO`` writes one INFO progress record per iteration.

    ``logging.INFO`` is the standard severity 20. The logger admits DEBUG records here, so only
    the option threshold excludes the DEBUG label-count records. The grown box [-0.3, 0.3] lies
    inside the disk of squared radius 0.5, so both iterations sample acceptable designs.
    """

    options = BoxSsoOptions(
        number_samples=4,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        adaptive_growth=False,
        logging_level=logging.INFO,
    )
    with caplog.at_level(logging.DEBUG, logger="designopt.sso.box"):
        result = optimize_box(
            CircleEvaluator(),
            Box(np.array([-0.1]), np.array([0.1])),
            Box(np.array([-1.0]), np.array([1.0])),
            options=options,
            rng=np.random.default_rng(8),
        )
    records = [record for record in caplog.records if record.name == "designopt.sso.box"]
    progress = [record for record in records if "purity=" in record.getMessage()]
    assert len(progress) == len(result.iterations) == 2
    assert [record.levelno for record in records] == [logging.INFO, logging.INFO]


def test_box_consolidation_warns_and_preserves_candidate_box(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An all-rejected consolidation sample logs a warning and keeps the candidate box."""

    domain = Box(np.zeros(1), np.ones(1))
    initial = Box(np.zeros(1), np.ones(1))
    options = BoxSsoOptions(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=3,
        number_samples=8,
        logging_level="warn",
    )
    with caplog.at_level(logging.WARNING, logger="designopt.sso.box"):
        result = optimize_box(
            AllBadEvaluator(),
            initial,
            domain,
            options=options,
            rng=np.random.default_rng(0),
        )
    assert any("unsuitable for trimming" in record.getMessage() for record in caplog.records)
    np.testing.assert_allclose(result.candidate_box.as_array(), initial.as_array())
    assert len(result.iterations) == 1
    assert result.iterations[0].number_acceptable_and_useful_designs == 0
    np.testing.assert_allclose(
        result.iterations[0].measure_after_trim,
        result.iterations[0].measure_before_trim,
    )


def test_box_warning_is_silenced_by_the_logging_level(caplog: pytest.LogCaptureFixture) -> None:
    """``logging_level='off'`` suppresses the diagnostic."""

    domain = Box(np.zeros(1), np.ones(1))
    options = BoxSsoOptions(
        maximum_exploration_iterations=0,
        maximum_consolidation_iterations=3,
        number_samples=8,
        logging_level="off",
    )
    with caplog.at_level(logging.WARNING, logger="designopt.sso.box"):
        optimize_box(
            AllBadEvaluator(),
            Box(np.zeros(1), np.ones(1)),
            domain,
            options=options,
            rng=np.random.default_rng(0),
        )
    assert not [record for record in caplog.records if record.name == "designopt.sso.box"]
