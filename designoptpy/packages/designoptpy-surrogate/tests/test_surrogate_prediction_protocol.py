# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the shared prediction record, output selection, and public package exports.

Small affine predictors give literal expected means. Optional prediction capabilities
change only the calls that the documented protocol names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Never

import numpy as np
import pytest
from numpy.testing import assert_allclose

import designoptpy.surrogate as surrogate
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.surrogate import (
    CandidateMode,
    CandidateRequest,
    GaussianProcessSurrogate,
    LimitCandidateStrategy,
    Prediction,
    SklearnRegressorSurrogate,
    predict_measures,
    select_prediction,
    svm_regression_surrogate,
    validate_prediction_batch,
)
from designoptpy.surrogate.model_protocols import MeasureSelection
from designoptpy.surrogate.top_down import AcquisitionModel


class AffinePredictor:
    """Provide only the minimal prediction protocol for the outputs 1 + 2x and 3 - x."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return two analytic outputs without uncertainty.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            Two analytic outputs without uncertainty.
        """
        return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))


class KeywordUncertaintyModel:
    """Accept an uncertainty keyword without the latent prediction method."""

    def predict(
        self,
        designs: FloatArray,
        *,
        uncertainty_kind: Literal["latent", "response"] = "response",
    ) -> Prediction:
        """Use a smaller deviation for the fitted function than for noisy responses.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.
        uncertainty_kind : Literal['latent', 'response'], default='response'
            Requested deviation quantity: latent excludes observation noise; response includes it.

        Returns
        -------
        Prediction
            Use a smaller deviation for the fitted function than for noisy responses.
        """
        deviation = 0.2 if uncertainty_kind == "latent" else 0.5
        return Prediction(designs + 1.0, np.full_like(designs, deviation), uncertainty_kind)


class LatentCapableModel:
    """Provide response deviation 0.5 and latent deviation 0.2 through separate methods."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return the response deviation, which includes observation noise.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The response deviation, which includes observation noise.
        """
        return Prediction(designs + 1.0, np.full_like(designs, 0.5), "response")

    def predict_latent(self, designs: FloatArray) -> Prediction:
        """Return the latent deviation, which excludes observation noise.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            The latent deviation, which excludes observation noise.
        """
        return Prediction(designs + 1.0, np.full_like(designs, 0.2), "latent")


class MeanOnlyModel:
    """Provide the minimal protocol with the single output x + 1."""

    def predict(self, designs: FloatArray) -> Prediction:
        """Return one analytic output without uncertainty.

        Parameters
        ----------
        designs : FloatArray
            Design coordinates with one row per sample and one column per coordinate.

        Returns
        -------
        Prediction
            One analytic output without uncertainty.
        """
        return Prediction(designs + 1.0)


def acquired_prediction(
    model: MeanOnlyModel | KeywordUncertaintyModel | LatentCapableModel,
) -> Prediction:
    """Return the prediction that a limit acquisition receives for the design x = 1.

    Parameters
    ----------
    model : MeanOnlyModel | KeywordUncertaintyModel | LatentCapableModel
        Minimal predictor queried at x = 1; predict_latent supplies latent deviation when available.

    Returns
    -------
    Prediction
        The prediction that a limit acquisition receives for the design x = 1.
    """
    received: list[Prediction] = []

    def acquisition(
        prediction: Prediction, lower: FloatArray, upper: FloatArray, factor: float
    ) -> FloatArray:
        """Record the acquisition input and rank by the mean.

        Parameters
        ----------
        prediction : Prediction
            Mean matrix and optional standard-deviation matrix supplied to acquisition.
        lower : FloatArray
            Lower response bound or per-output bound vector; None or negative infinity disables it.
        upper : FloatArray
            Upper response bound or per-output bound vector; None or positive infinity disables it.
        factor : float
            Nonnegative factor multiplying predictive deviation in acquisition scoring.

        Returns
        -------
        FloatArray
            ``prediction.mean[:, 0]``.
        """
        received.append(prediction)
        return prediction.mean[:, 0]

    strategy = LimitCandidateStrategy(
        number_candidates=1,
        sampler=lambda box, count, rng: np.array([[1.0]]),
        acquisition_function=acquisition,
    )
    strategy(
        CandidateRequest(
            model,  # type: ignore[arg-type]
            Box([0.0], [2.0]),
            np.array([-np.inf]),
            np.array([np.inf]),
            1,
            CandidateMode.LIMIT,
            np.random.default_rng(0),
        )
    )
    return received[0]


def test_public_import_routes_fit_and_select_linear_outputs() -> None:
    """The package root fits 2x + 1 and 3 - x and selects the second output.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent public import routes or output selection from changing fitted affine
    predictions.
    """
    model = surrogate.LinearSurrogate().fit(
        np.array([[0.0], [1.0], [2.0]]), np.array([[1.0, 3.0], [3.0, 2.0], [5.0, 1.0]])
    )
    full = surrogate.predict_measures(model, np.array([[0.5], [1.5]]))
    selected = surrogate.select_prediction(model.predict(np.array([[3.0]])), 1)
    assert_allclose(full.mean, [[2.0, 2.5], [4.0, 1.5]], atol=1e-12)
    assert full.standard_deviation is None
    assert_allclose(selected.mean, [[0.0]], atol=1e-12)


def test_prediction_equality_compares_values_and_uncertainty_kind() -> None:
    """Independent equal predictions compare by value without ambiguous arrays.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent prediction equality from raising ambiguous-array errors or ignoring
    uncertainty names.
    """
    assert Prediction([[1.0], [2.0]], [[0.1], [0.2]], "latent") == Prediction(
        [[1.0], [2.0]], [[0.1], [0.2]], "latent"
    )
    assert Prediction([[1.0]], [[0.1]], "latent") != Prediction([[1.0]], [[0.1]], "response")


def test_prediction_masks_keep_available_uncertainty_and_default_selection() -> None:
    """Boolean masks select columns while empty numeric selections keep all columns.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent output masks, repeated indices, and default selections from losing means or
    matching deviations.
    """
    prediction = Prediction(
        np.array([[1.0, 10.0], [2.0, 20.0]]),
        np.array([[0.1, 1.0], [0.2, 2.0]]),
        "latent",
    )
    empty = select_prediction(prediction, [False, False])
    assert empty.mean.shape == (2, 0)
    assert empty.standard_deviation is not None
    assert empty.standard_deviation.shape == (2, 0)
    assert empty.uncertainty_kind == "latent"
    selected = select_prediction(prediction, [False, True])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)
    assert_allclose(selected.standard_deviation, [[1.0], [2.0]], atol=1e-12)
    ordered = select_prediction(prediction, [1, 0, 1])
    assert_allclose(ordered.mean, [[10.0, 1.0, 10.0], [20.0, 2.0, 20.0]], atol=1e-12)
    assert_allclose(ordered.standard_deviation, [[1.0, 0.1, 1.0], [2.0, 0.2, 2.0]], atol=1e-12)
    for default in (None, []):
        assert_allclose(select_prediction(prediction, default).mean, [[1.0, 10.0], [2.0, 20.0]])


@pytest.mark.parametrize("selection", [True, [False], [[False, False]], 0.9, np.inf])
def test_prediction_selection_rejects_invalid_indices_and_masks(
    selection: bool | list[bool] | list[list[bool]] | float,
) -> None:
    """Scalar, short, matrix, fractional, and infinite selections cannot pick unintended outputs.

    Parameters
    ----------
    selection : bool | list[bool] | list[list[bool]] | float
        Case value: ``True``, ``[False]``, ``[[False, False]]``, ``0.9``, ``np.inf``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed output selections from choosing unintended response columns.
    """
    with pytest.raises(ValueError, match="measure_index"):
        select_prediction(Prediction(np.array([[1.0, 2.0]])), selection)  # type: ignore[arg-type]


@pytest.mark.parametrize("selection", [[1], [False, True]])
def test_minimal_predictor_supports_integer_and_boolean_selection(
    selection: list[int] | list[bool],
) -> None:
    """Third-party predictors need only their existing positional prediction method.

    Parameters
    ----------
    selection : list[int] | list[bool]
        Case value: ``[1]``, ``[False, True]``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent minimal positional predictors from requiring optional selection methods.
    """
    prediction = predict_measures(
        AffinePredictor(),
        np.array([[0.5], [1.5]]),
        selection,  # type: ignore[arg-type]
    )
    assert_allclose(prediction.mean, [[2.5], [1.5]], atol=1e-12)
    assert prediction.standard_deviation is None


def test_positional_selection_parameter_keeps_minimal_prediction_protocol() -> None:
    """An unrelated positional-only parameter does not require a keyword prediction interface.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an unrelated positional-only parameter from triggering keyword-based
    prediction calls.
    """

    class PositionalPredictor:
        """Keep an optional positional selection parameter outside the shared keyword protocol."""

        def predict(
            self, designs: np.ndarray, measure_index: MeasureSelection = None, /
        ) -> Prediction:
            """Return both affine outputs using the existing positional method.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.
            measure_index : MeasureSelection, default=None
                Zero-based output index, ordered index vector, or Boolean output mask; the test
                states supported forms.

            Returns
            -------
            Prediction
                Both affine outputs using the existing positional method.
            """
            del measure_index
            return Prediction(np.column_stack((1 + 2 * designs[:, 0], 3 - designs[:, 0])))

    prediction = predict_measures(PositionalPredictor(), np.array([[0.5]]), [False, True])
    assert_allclose(prediction.mean, [[2.5]], atol=1e-12)


def test_predict_selected_supplies_the_selected_outputs() -> None:
    """A model that provides predict_selected computes the requested columns itself.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent full prediction calls from replacing a model's selective prediction method.
    """

    class SelectingModel:
        """Compute only the requested output columns of y = (x, 10 x)."""

        def predict(self, designs: FloatArray) -> Never:
            """Fail if the full prediction replaces the selective prediction.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Never
                Does not return. Raises AssertionError when invoked.

            Raises
            ------
            AssertionError
                The deliberate failure occurs whenever this callback is invoked.
            """
            raise AssertionError("predict_measures must use predict_selected")

        def predict_selected(
            self, designs: FloatArray, measure_index: MeasureSelection
        ) -> Prediction:
            """Return the selected columns of the manually defined responses.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.
            measure_index : MeasureSelection
                Zero-based output index, ordered index vector, or Boolean output mask; the test
                states supported forms.

            Returns
            -------
            Prediction
                The selected columns of the manually defined responses.
            """
            full = np.column_stack((designs[:, 0], 10.0 * designs[:, 0]))
            return Prediction(full[:, np.atleast_1d(np.asarray(measure_index))])

    selected = predict_measures(SelectingModel(), np.array([[1.0], [2.0]]), [1])
    assert_allclose(selected.mean, [[10.0], [20.0]], atol=1e-12)


def test_selected_latent_prediction_matches_the_full_latent_column() -> None:
    """A one-output latent GP prediction equals that column of the full latent prediction.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: A selected-output acquisition prediction changed the values, or the
    wrapper of ``train_top_down`` returned response instead of latent uncertainty.

    Each GP output has its own fit and its own arithmetic, so the selected column is
    bit-identical to the column of the full prediction. The positive fitted noise makes
    latent and response deviations differ.
    """
    x = np.linspace(0.0, 1.0, 7)[:, None]
    y = np.column_stack((np.sin(3.0 * x[:, 0]), x[:, 0] ** 2))
    gp = GaussianProcessSurrogate(length_scale=0.4, optimize_hyperparameters=False).fit(x, y)
    query = np.array([[0.15], [0.55], [0.95]])
    full = gp.predict_latent(query)
    assert full.standard_deviation is not None
    for selected in (
        gp.predict_latent_selected(query, 1),
        predict_measures(AcquisitionModel(gp), query, 1),
    ):
        assert selected.uncertainty_kind == "latent"
        assert selected.standard_deviation is not None
        np.testing.assert_array_equal(selected.mean, full.mean[:, 1:2])
        np.testing.assert_array_equal(selected.standard_deviation, full.standard_deviation[:, 1:2])


@pytest.mark.parametrize(
    "model,kind,deviation",
    [
        (MeanOnlyModel(), None, None),
        (KeywordUncertaintyModel(), "response", 0.5),
        (LatentCapableModel(), "latent", 0.2),
    ],
)
def test_acquisition_uses_latent_uncertainty_only_from_predict_latent(
    model: MeanOnlyModel | KeywordUncertaintyModel | LatentCapableModel,
    kind: str | None,
    deviation: float | None,
) -> None:
    """Acquisition receives latent deviation 0.2 only from a model with predict_latent.

    Parameters
    ----------
    model : MeanOnlyModel | KeywordUncertaintyModel | LatentCapableModel
        Case value: ``MeanOnlyModel()``, ``KeywordUncertaintyModel()``, ``LatentCapableModel()``.
    kind : str | None
        Case value: ``None``, ``'response'``, ``'latent'``.
    deviation : float | None
        Case value: ``None``, ``0.5``, ``0.2``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A model with an uncertainty keyword alone keeps its ordinary response deviation 0.5.

    Regression: Prevent acquisition from requesting latent uncertainty through an unsupported
    keyword-only convention.
    """
    prediction = acquired_prediction(model)
    assert_allclose(prediction.mean, [[2.0]], atol=1e-12)
    assert prediction.uncertainty_kind == kind
    if deviation is None:
        assert prediction.standard_deviation is None
    else:
        assert_allclose(prediction.standard_deviation, [[deviation]], atol=1e-12)


@pytest.mark.parametrize("route", ["acquisition", "selection"])
def test_predictor_type_error_propagates_without_protocol_fallback(route: str) -> None:
    """A model failure remains the model's error instead of changing its call convention.

    Parameters
    ----------
    route : str
        Case value: ``'acquisition'``, ``'selection'``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent a model's TypeError from being hidden by protocol fallback.
    """

    class ModelFailureError(TypeError):
        """Identify a failure inside prediction, after argument validation."""

    class FailingModel:
        """Provide both optional methods and fail during their prediction work."""

        def predict(self, designs: FloatArray) -> Never:
            """Fail if an optional-method failure falls back to the minimal call.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Never
                Does not return. Raises AssertionError when invoked.

            Raises
            ------
            AssertionError
                The deliberate failure occurs whenever this callback is invoked.
            """
            raise AssertionError("an optional-method failure must not fall back to predict")

        def predict_latent(self, designs: FloatArray) -> Never:
            """Expose the collaborator's own failure.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Never
                Does not return. Raises ModelFailureError when invoked.

            Raises
            ------
            ModelFailureError
                The deliberate failure occurs whenever this callback is invoked.
            """
            raise ModelFailureError("model computation")

        def predict_selected(self, designs: FloatArray, measure_index: MeasureSelection) -> Never:
            """Expose the collaborator's own failure.

            Parameters
            ----------
            designs : FloatArray
                Design coordinates with one row per sample and one column per coordinate.
            measure_index : MeasureSelection
                Zero-based output index, ordered index vector, or Boolean output mask; the test
                states supported forms.

            Returns
            -------
            Never
                Does not return. Raises ModelFailureError when invoked.

            Raises
            ------
            ModelFailureError
                The deliberate failure occurs whenever this callback is invoked.
            """
            raise ModelFailureError("model computation")

    with pytest.raises(ModelFailureError):
        if route == "acquisition":
            acquired_prediction(FailingModel())
        else:
            predict_measures(FailingModel(), np.array([[1.0]]), [0])


def test_prediction_batch_validation_rejects_misaligned_rows_and_outputs() -> None:
    """A one-row result for two queries and a two-output result for one output both fail.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent malformed prediction row or output counts from passing the consumer
    boundary.
    """

    class UndersizedPredictor:
        """Return one fixed two-output prediction row to test requested-batch row validation."""

        def predict(self, designs: np.ndarray) -> Prediction:
            """Return one row regardless of the query size.

            Parameters
            ----------
            designs : np.ndarray
                Design coordinates with one row per sample and one column per coordinate.

            Returns
            -------
            Prediction
                One row regardless of the query size.
            """
            return Prediction([[1.0, 2.0]])

    with pytest.raises(ValueError, match="prediction_batch"):
        predict_measures(UndersizedPredictor(), np.zeros((2, 1)), [1])
    with pytest.raises(ValueError, match="prediction_batch"):
        validate_prediction_batch(Prediction(np.empty((0, 2))), 0, 1)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GaussianProcessSurrogate(optimize_hyperparameters=False),
        lambda: svm_regression_surrogate(kernel="linear"),
    ],
)
def test_empty_selection_does_not_hide_unfitted_models(
    factory: Callable[[], GaussianProcessSurrogate | SklearnRegressorSurrogate],
) -> None:
    """Selecting zero outputs still requires an available fitted model.

    Parameters
    ----------
    factory : Callable[[], GaussianProcessSurrogate | SklearnRegressorSurrogate]
        Case value: ``lambda: GaussianProcessSurrogate(optimize_hyperparameters=False)``, ``lambda:
        svm_regression_surrogate(kernel='linear')``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent an empty output selection from bypassing the fitted-model requirement.
    """
    with pytest.raises(RuntimeError, match="fitted"):
        predict_measures(factory(), np.empty((0, 1)), [False, False])
