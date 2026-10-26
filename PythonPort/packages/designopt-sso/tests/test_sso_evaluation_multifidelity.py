"""Test multifidelity evaluators and refinement decisions.

A multifidelity evaluator sends selected designs to a more accurate model. A decision function
selects those designs. A low-fidelity deficit of positive infinity rejects a design without an
estimate, for example outside a surrogate's trusted range, so such a design always goes to the
more accurate model.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from functools import partial
from typing import Never

import numpy as np
import pytest

from designopt.core import DeficitScoringPolicy, DesignEvaluation
from designopt.core.arrays import BoolArray, FloatArray
from designopt.sso import (
    FastForwardEvaluator,
    MeasureDeficitOptions,
    ModelWorkLimitError,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    score_threshold_decision,
)
from designopt.sso.evaluation import MultiFidelityOutput


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) containing sum(samples**2) - 0.5 and
            physical shape (n, 0).

        Notes
        -----
        The deficit is sum(samples**2) - 0.5. A nonpositive result satisfies the
        squared-distance limit 0.5 in any input dimension.
        """
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


def _constant(samples: FloatArray) -> DesignEvaluation:
    """Return a satisfying one-requirement evaluation for controlled rows.

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation with one performance column filled with -1 and a physical matrix of shape (n,
        0).

    Notes
    -----
    The deficit is -1 for one performance requirement and the physical matrix has zero columns.
    Every input row is acceptable.
    """
    return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))


def _exact(samples: FloatArray) -> DesignEvaluation:
    """Return the design coordinates as deficits in both requirement groups.

    Parameters
    ----------
    samples : ndarray of float
        Finite real design matrix with one row per sample and one column per coordinate.

    Returns
    -------
    DesignEvaluation
        Evaluation containing independent copies of the (n, d) input coordinates as both
        performance and physical deficit matrices.

    Notes
    -----
    Each coordinate becomes a separate deficit column in both groups. Copies keep the controlled
    output separate from input storage.
    """
    return DesignEvaluation(samples.copy(), samples.copy())


def _forbidden(*args: FloatArray | DesignEvaluation) -> Never:
    """Fail when called; it marks model or decision work that must not happen.

    Parameters
    ----------
    *args : ndarray of float | DesignEvaluation
        Remaining positional arguments of the wrapped callback interface. Ignored by this
        controlled callback.

    Returns
    -------
    Never
        No normal return; this controlled failure always raises the exception described below.

    Raises
    ------
    AssertionError
        Always raised when this deliberately failing callback is invoked.

    Notes
    -----
    This sentinel accepts the possible callback arguments but always raises; successful
    execution would mean forbidden model or decision work occurred.
    """
    raise AssertionError("unexpected model work")


class _Prediction:
    """Provide a constant surrogate prediction."""

    def predict(self, samples: FloatArray) -> FloatArray:
        """Return a finite negative measure for every requested row.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        ndarray of float
            Raw measure matrix of shape (n, 1), filled with the finite prediction -4.

        Notes
        -----
        A constant prediction of -4 isolates the evaluator's trust-range decision from surrogate
        model variation.
        """
        return np.full((len(samples), 1), -4.0)


def test_multifidelity_substitution() -> None:
    """Replace only the selected violating low-fidelity row with the high-fidelity deficit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The low model keeps the origin's -0.5 deficit; only the selected outer row receives -2.

    Regression: High-fidelity substitution replacing unselected rows or losing selected results.
    """
    low = CircleEvaluator()

    class High:
        """Return a satisfied -2 deficit to identify rows replaced by high-fidelity evaluation."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return a satisfied deficit of -2 for each selected high-fidelity row.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with performance shape (n, 1) filled with -2 and physical shape (n,
                0).

            Notes
            -----
            The low model keeps the origin's -0.5 deficit; only the selected outer row receives
            -2.
            """
            return DesignEvaluation(
                np.full((samples.shape[0], 1), -2.0),
                np.empty((samples.shape[0], 0)),
            )

    evaluator = MultiFidelityEvaluator(
        low, High(), lambda samples, result: result.performance_deficit[:, 0] > 0
    )
    output = evaluator.evaluate(np.array([[0.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(output.performance_deficit[:, 0], [-0.5, -2.0])


def test_multifidelity_calls_every_decision_with_sample_and_evaluation() -> None:
    """Every decision is called as ``decision(samples, low_evaluation)``.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The second row requests the high-fidelity result from its design coordinate. Selection
    therefore depends on the design input, not only the low-fidelity response. The built-in
    threshold decision has the same signature. Its band [-1, 1] contains only the first row's
    low-fidelity score 0. A single-argument decision is not adapted.

    Regression: Pass samples and low evaluations to decisions and align both replacement channels.
    """

    class Fixed:
        """Shift the first coordinate into opposite performance and physical deficit signs."""

        def __init__(self, offset: float) -> None:
            """Store the controlled offset used by both requirement channels.

            Parameters
            ----------
            offset : float
                Controlled response value or unit-box translation, as described in the behavior.

            Returns
            -------
            None
                No return value.

            Notes
            -----
            Selection can depend on design coordinates as well as low-fidelity deficits;
            one-argument callbacks are invalid.
            """
            self.offset = offset

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return the offset first coordinate as performance deficit and its negative as
            physical deficit.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with one performance column x0 + offset and one physical column -(x0
                + offset), aligned with the input rows.

            Notes
            -----
            Selection can depend on design coordinates as well as low-fidelity deficits;
            one-argument callbacks are invalid.
            """
            return DesignEvaluation(
                samples[:, :1] + self.offset,
                -samples[:, :1] - self.offset,
            )

    seen: dict[str, np.ndarray] = {}

    def decision(samples: FloatArray, evaluation: DesignEvaluation) -> BoolArray:
        """Record the design batch and select rows whose first coordinate exceeds one.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
        evaluation : DesignEvaluation
            Low-fidelity evaluation aligned with the supplied sample rows. Ignored by this
            controlled callback.

        Returns
        -------
        ndarray of bool
            Boolean vector of length n, true exactly where the first design coordinate exceeds
            one.

        Notes
        -----
        Selection can depend on design coordinates as well as low-fidelity deficits;
        one-argument callbacks are invalid.
        """
        seen["samples"] = samples
        return np.asarray(samples[:, 0] > 1.0, dtype=bool)

    design_sample = np.array([[0.0], [2.0]])
    output = MultiFidelityEvaluator(Fixed(0.0), Fixed(10.0), decision).evaluate(design_sample)
    np.testing.assert_allclose(output.performance_deficit, [[0.0], [12.0]])
    np.testing.assert_allclose(output.physical_feasibility_deficit, [[0.0], [-12.0]])
    assert isinstance(output.metadata, MultiFidelityOutput)
    np.testing.assert_array_equal(output.metadata.is_uncertain, [False, True])
    np.testing.assert_allclose(seen["samples"], design_sample)

    threshold = MultiFidelityEvaluator(
        Fixed(0.0),
        Fixed(10.0),
        partial(score_threshold_decision, performance_threshold=1.0),
    ).evaluate(design_sample)
    np.testing.assert_allclose(threshold.performance_deficit, [[10.0], [2.0]])

    with pytest.raises(TypeError):
        MultiFidelityEvaluator(
            Fixed(0.0),
            Fixed(10.0),
            lambda evaluation: np.asarray(evaluation.performance_deficit[:, 0] > 1.0),
        ).evaluate(design_sample)


@pytest.mark.parametrize("decision", [[np.nan, 0], [1, 0], ["yes", "no"]])
def test_multifidelity_rejects_nonboolean_masks_before_high_work(
    decision: list[float | int] | list[str],
) -> None:
    """An invalid numeric or string decision cannot trigger expensive evaluation.

    Parameters
    ----------
    decision : list[float | int] | list[str]
        Deliberately nonboolean two-row decision mask: numeric or string entries.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Refinement masks require actual Boolean entries rather than truth-value coercion.

    Regression: Prevent numeric or string decision masks from triggering high-fidelity work.
    """

    def low(samples: FloatArray) -> DesignEvaluation:
        """Return aligned low-fidelity rows.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) filled with -1 and physical shape (n, 0).

        Notes
        -----
        Refinement masks require actual Boolean entries rather than truth-value coercion.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    def unexpected(samples: FloatArray) -> Never:
        """Fail if malformed decisions reach high fidelity.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        AssertionError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        Refinement masks require actual Boolean entries rather than truth-value coercion.
        """
        raise AssertionError(f"unexpected high rows {len(samples)}")

    with pytest.raises(TypeError, match="Boolean"):
        MultiFidelityEvaluator(low, unexpected, lambda samples, evaluation: decision).evaluate(
            np.array([[0.0], [1.0]])
        )


@pytest.mark.parametrize(
    "value, diagnostic", [(np.nan, "finite"), (np.inf, "finite"), (1j, "real")]
)
def test_multifidelity_rejects_invalid_samples_before_any_model_work(
    value: float | complex, diagnostic: str
) -> None:
    """The orchestrator validates finite real designs before entering low fidelity.

    Parameters
    ----------
    value : float | complex
        Invalid design coordinate: NaN, positive infinity, or a nonreal complex value.
    diagnostic : str
        Expected validation message: 'finite' or 'real'.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Finite real sample validation belongs to the orchestrator before low-fidelity evaluation.

    Regression: Prevent nonfinite or complex designs from reaching either fidelity model.
    """

    def unexpected(samples: FloatArray) -> Never:
        """Reject an unintended evaluator call.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        AssertionError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        Finite real sample validation belongs to the orchestrator before low-fidelity
        evaluation.
        """
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match=diagnostic):
        MultiFidelityEvaluator(
            unexpected, unexpected, lambda samples, evaluation: np.array([True])
        ).evaluate(np.array([[value]]))


def test_multifidelity_work_cap_preflights_high_rows_and_reports_actual_low_work() -> None:
    """A two-row cap permits low work and rejects selected high work before calling it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Low and high rows share one ledger; selected high rows need remaining allowance before
    evaluation.

    Regression: High-fidelity work crossing the operation cap or erasing completed low work.
    """

    def unexpected(samples: FloatArray) -> Never:
        """Fail if high-fidelity work crosses the hard operation cap.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        AssertionError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        Low and high rows share one ledger; selected high rows need remaining allowance before
        evaluation.
        """
        raise AssertionError("unexpected high model work")

    evaluator = MultiFidelityEvaluator(
        _constant,
        unexpected,
        lambda samples, result: np.ones(2, dtype=bool),
        model_work=ModelWorkPolicy(2),
    )
    with pytest.raises(ModelWorkLimitError) as caught:
        evaluator.evaluate(np.array([[0.0], [1.0]]))
    assert caught.value.summary.total_rows == 2
    assert caught.value.summary.low_rows == 2
    assert caught.value.summary.high_rows == 0
    complete = MultiFidelityEvaluator(
        _constant, _constant, lambda samples, result: np.array([True, False])
    ).evaluate(np.array([[0.0], [1.0]]))
    assert complete.metadata.model_work.total_rows == 3
    assert complete.metadata.model_work.high_rows == 1


def test_multifidelity_sends_rejected_low_fidelity_rows_to_high_fidelity() -> None:
    """A low-fidelity ``+inf`` row goes to high fidelity even when the decision skips it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The low-fidelity scores are -2, +inf, and 3; the threshold band [-0.5, 0.5] selects none of
    them. Only the rejected row 1 reaches high fidelity, and its final deficit is the
    high-fidelity value -5. The other rows keep their low-fidelity deficits.

    Regression: Prevent a decision callback from skipping explicitly rejected low-fidelity rows.
    """
    high_rows: list[np.ndarray] = []

    def low(samples: FloatArray) -> DesignEvaluation:
        """Return an ordinary, a rejected, and a violating row.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.

        Returns
        -------
        DesignEvaluation
            Fixed performance column [-2, positive infinity, 3] and physical shape (3, 0). The
            controlled input must have three rows.

        Notes
        -----
        Positive infinity means the low model has no usable estimate, so high fidelity must
        decide that row.
        """
        return DesignEvaluation(np.array([[-2.0], [np.inf], [3.0]]), np.empty((3, 0)))

    def high(samples: FloatArray) -> DesignEvaluation:
        """Record the high-fidelity rows and return a satisfied deficit for each.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) filled with -5 and physical shape (n, 0).

        Notes
        -----
        Positive infinity means the low model has no usable estimate, so high fidelity must
        decide that row.
        """
        high_rows.append(samples.copy())
        return DesignEvaluation(np.full((len(samples), 1), -5.0), np.empty((len(samples), 0)))

    result = MultiFidelityEvaluator(
        low, high, partial(score_threshold_decision, performance_threshold=0.5)
    ).evaluate(np.array([[0.0], [1.0], [2.0]]))
    np.testing.assert_array_equal(result.metadata.is_uncertain, [False, True, False])
    np.testing.assert_allclose(np.vstack(high_rows), [[1.0]], atol=0)
    np.testing.assert_allclose(result.performance_deficit, [[-2.0], [-5.0], [3.0]], atol=0)
    assert result.metadata.model_work.high_rows == 1


def test_out_of_range_fast_forward_row_reaches_high_fidelity() -> None:
    """A surrogate row outside its trusted range is rejected, so the detailed model decides it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The trusted range is [0, 1]. The query 2 is outside it, so the fast-forward deficit is
    ``+inf``. The decision selects no row, but high fidelity still replaces row 1 with -1.

    Regression: Refine untrusted surrogate rows even when the decision selects none.
    """
    low = FastForwardEvaluator(
        performance_model=_Prediction(),
        performance_deficit_options=MeasureDeficitOptions(normalization_factor=1),
        performance_trusted_range=np.array([[0.0], [1.0]]),
    )

    def high(samples: FloatArray) -> DesignEvaluation:
        """Return the detailed-model deficit -1 for every selected row.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) filled with -1 and physical shape (n, 0).

        Notes
        -----
        Trusted-range rejection forces high fidelity independently of the ordinary decision
        mask.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    result = MultiFidelityEvaluator(
        low, high, lambda samples, evaluation: np.zeros(len(samples), dtype=bool)
    ).evaluate(np.array([[0.5], [2.0]]))
    np.testing.assert_array_equal(result.metadata.is_uncertain, [False, True])
    np.testing.assert_allclose(result.performance_deficit, [[-4.0], [-1.0]], atol=1e-12)


def test_multifidelity_rejects_different_requirement_widths() -> None:
    """High-fidelity rows must replace low-fidelity rows column by column.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Replacement requires matching performance and physical widths for each selected row.

    Regression: Reject high-fidelity replacements with incompatible requirement widths.
    """

    def high(samples: FloatArray) -> DesignEvaluation:
        """Return two actual requirements, unlike the one-requirement low model.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with two performance columns filled with -1 and physical shape (n, 0);
            this deliberately mismatches the low model's width.

        Notes
        -----
        Replacement requires matching performance and physical widths for each selected row.
        """
        return DesignEvaluation(-np.ones((len(samples), 2)), np.empty((len(samples), 0)))

    with pytest.raises(ValueError, match="widths"):
        MultiFidelityEvaluator(
            _constant, high, lambda samples, evaluation: np.array([True])
        ).evaluate(np.array([[2.0]]))


def test_empty_batch_calls_low_fidelity_but_no_decision() -> None:
    """An empty batch keeps the low-fidelity widths and needs no decision or high work.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Zero rows retain the low model's result schema while consuming no model rows.

    Regression: Keep empty low-model schemas without decision or high-model work.
    """
    result = MultiFidelityEvaluator(_constant, _forbidden, _forbidden).evaluate(np.empty((0, 1)))
    assert result.performance_deficit.shape == (0, 1)
    assert result.physical_feasibility_deficit.shape == (0, 0)
    assert result.metadata.high_output is None
    assert result.metadata.model_work.total_rows == 0


def test_explicit_rejected_design_signal_survives_selected_replacement() -> None:
    """A selected row that high fidelity rejects keeps positive infinity in both groups.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Positive infinity remains the explicit rejection signal in both requirement groups.

    Regression: Prevent high-fidelity rejection from being erased during selected-row replacement.
    """

    def high(samples: FloatArray) -> DesignEvaluation:
        """Return the explicit rejection signal for every selected design.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance and physical shapes (n, 1), both filled with positive
            infinity to reject every selected row.

        Notes
        -----
        Positive infinity remains the explicit rejection signal in both requirement groups.
        """
        return DesignEvaluation(
            np.full((len(samples), 1), np.inf), np.full((len(samples), 1), np.inf)
        )

    result = MultiFidelityEvaluator(
        _exact, high, lambda samples, evaluation: samples[:, 0] > 0
    ).evaluate(np.array([[-0.5], [2.0]]))
    np.testing.assert_allclose(result.performance_deficit[0], [-0.5], atol=1e-12)
    assert np.isposinf(result.performance_deficit[1, 0])
    assert np.isposinf(result.physical_feasibility_deficit[1, 0])


def test_multifidelity_threshold_weights_and_independent_bounds() -> None:
    """Threshold decisions honor weights and one-sided bound overrides.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Threshold bands compare channel scores, so weights can move a row outside the performance
    band.

    Regression: Preserve weighted threshold selection and independent physical bound overrides.
    """

    evaluation = DesignEvaluation(
        np.array([[0.1, 0.1], [-0.3, -0.3], [0.8, 0.8]]),
        np.array([[-2.0], [0.0], [2.0]]),
    )
    samples = np.zeros((3, 1))
    unweighted = score_threshold_decision(samples, evaluation, performance_threshold=0.2)
    weighted = score_threshold_decision(
        samples,
        evaluation,
        performance_threshold=0.2,
        performance_deficit_weight=[10.0, 1.0],
    )
    one_sided = score_threshold_decision(
        samples,
        evaluation,
        physical_lower_threshold=-0.1,
        physical_upper_threshold=0.1,
    )
    np.testing.assert_array_equal(unweighted, [True, False, False])
    np.testing.assert_array_equal(weighted, [False, False, False])
    np.testing.assert_array_equal(one_sided, [False, True, False])


def test_multifidelity_threshold_rejects_invalid_contracts() -> None:
    """Negative, reversed, missing-column, and mis-sized options fail early.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A decision band needs ordered bounds and scores from correctly sized existing deficit
    columns.

    Regression: Reject negative or reversed bands, absent channels, and mis-sized weights.
    """

    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation(np.zeros((2, 1)), np.empty((2, 0)))
    with pytest.raises(ValueError, match="nonnegative"):
        score_threshold_decision(samples, evaluation, performance_threshold=-1.0)
    with pytest.raises(ValueError, match="must not exceed"):
        score_threshold_decision(samples, evaluation, performance_threshold=(2.0, 1.0))
    with pytest.raises(ValueError, match="at least one deficit"):
        score_threshold_decision(samples, evaluation, physical_threshold=0.1)
    with pytest.raises(ValueError, match="weights"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_threshold=0.1,
            performance_deficit_weight=[1.0, 2.0],
        )


@pytest.mark.parametrize("channel", ["performance", "physical"])
def test_threshold_decision_uses_the_configured_channel_scoring(channel: str) -> None:
    """The literal worst-case score three belongs to the band while Euclidean does not.

    Parameters
    ----------
    channel : str
        Requirement channel selected by the case: performance, physical, score, or constraint.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Deficits [3, 3] score 3 under maximum aggregation but sqrt(18) under Euclidean aggregation.

    Regression: Prevent threshold selection from ignoring the chosen channel scoring rule.
    """
    deficits = np.array([[3.0, 3.0]])
    empty = np.empty((1, 0))
    evaluation = DesignEvaluation(
        deficits if channel == "performance" else empty,
        deficits if channel == "physical" else empty,
    )
    band = {f"{channel}_threshold": (2.5, 3.5)}
    samples = np.zeros((1, 1))
    assert not score_threshold_decision(samples, evaluation, **band)[0]
    assert score_threshold_decision(
        samples, evaluation, **band, **{f"{channel}_scoring": DeficitScoringPolicy(score_bad="max")}
    )[0]


def test_explicit_infinite_threshold_selects_all_while_omission_disables() -> None:
    """The supplied threshold enables a band even when it is unbounded.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Supplying a threshold enables its channel even when its interval is infinite.

    Regression: Prevent an explicit unbounded band from being treated as an omitted decision rule.
    """
    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation([[-1], [1]], np.empty((2, 0)))
    np.testing.assert_array_equal(score_threshold_decision(samples, evaluation), [False, False])
    np.testing.assert_array_equal(
        score_threshold_decision(samples, evaluation, performance_threshold=np.inf), [True, True]
    )


@pytest.mark.parametrize("status", ["NoErrorsObserved", "InsufficientEvidence"])
def test_unavailable_calibration_with_explicit_status_selects_all(status: str) -> None:
    """Lack of observed calibration errors never silently certifies untested predictions.

    Parameters
    ----------
    status : str
        Calibration status supplied by the parameterized no-error or insufficient-evidence case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    No observed errors or insufficient evidence requires conservative refinement of all rows.

    Regression: Prevent absent calibration evidence from certifying unchecked surrogate predictions.
    """
    samples = np.zeros((3, 1))
    evaluation = DesignEvaluation([[-4.0], [-0.1], [2.0]], np.empty((3, 0)))
    selected = score_threshold_decision(samples, evaluation, performance_calibration_status=status)
    np.testing.assert_array_equal(selected, [True, True, True])
    np.testing.assert_array_equal(
        score_threshold_decision(samples, evaluation), [False, False, False]
    )


def test_empirical_no_error_policy_requires_and_uses_an_explicit_interval() -> None:
    """An explicit empirical band selects only its scored rows and rejects an unavailable band.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An empirical no-error policy requires the caller's interval and applies its ordinary score
    test.

    Regression: Empirical calibration policy inventing a band or selecting outside an explicit band.
    """
    samples = np.zeros((3, 1))
    evaluation = DesignEvaluation([[-4.0], [-0.1], [2.0]], np.empty((3, 0)))
    with pytest.raises(ValueError, match="explicit interval"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_calibration_status="NoErrorsObserved",
            no_errors_observed_policy="empirical",
        )
    selected = score_threshold_decision(
        samples,
        evaluation,
        performance_threshold=0.2,
        performance_calibration_status="NoErrorsObserved",
        no_errors_observed_policy="empirical",
    )
    np.testing.assert_array_equal(selected, [False, True, False])


def test_physical_calibration_status_and_interval_are_independent() -> None:
    """Physical calibration can force refinement independently of disabled performance rules.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each requirement channel owns its calibration status and threshold interval.

    Regression: Prevent physical refinement rules from depending on disabled performance rules.
    """
    samples = np.zeros((2, 1))
    evaluation = DesignEvaluation([[-4.0], [-2.0]], [[-3.0], [0.1]])
    selected = score_threshold_decision(
        samples, evaluation, physical_calibration_status="NoErrorsObserved"
    )
    np.testing.assert_array_equal(selected, [True, True])
    selected = score_threshold_decision(
        samples,
        evaluation,
        physical_threshold=0.2,
        physical_calibration_status="ObservedErrors",
    )
    np.testing.assert_array_equal(selected, [False, True])


def test_conservative_calibration_still_validates_supplied_intervals() -> None:
    """A conservative selection does not hide invalid configuration values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Configuration validation remains necessary even when calibration status forces every row to
    refine.

    Regression: Prevent conservative all-row selection from hiding reversed threshold configuration.
    """
    samples = np.zeros((1, 1))
    evaluation = DesignEvaluation([[-1.0]], np.empty((1, 0)))
    with pytest.raises(ValueError, match="lower bound"):
        score_threshold_decision(
            samples,
            evaluation,
            performance_threshold=(1.0, -1.0),
            performance_calibration_status="NoErrorsObserved",
        )
