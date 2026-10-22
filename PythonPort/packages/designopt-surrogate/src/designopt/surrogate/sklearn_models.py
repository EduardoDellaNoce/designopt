"""Wrap scikit-learn estimators as multi-output surrogate models.

Clone and fit one estimator per response output.
Factories configure model families, optional input standardization, and optional parameter search.
Prediction validates each estimator response before combining output columns.

An estimator is an object with fitting and prediction methods. Cloning creates an
unfitted object with the same settings.
Standardization subtracts each training-column mean and divides by its standard
deviation. The wrapper translates estimator methods into the shared surrogate
interface; this is an adapter.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Literal, Self, cast

import numpy as np

from designopt.core.arrays import FloatArray
from designopt.surrogate.fitting import FitMetadataPolicy, observation_weights
from designopt.surrogate.model_protocols import (
    MeasureSelection,
    Prediction,
    _measure_selection_indices,
    _real_numeric_array,
    _training_matrices,
    validate_prediction_batch,
)


def _supports_return_std(model: object) -> bool:
    """Inspect the effective estimator for an explicit ``return_std`` parameter.

    Parameters
    ----------
    model : object
        Fitted estimator, search wrapper, or pipeline.

    Returns
    -------
    bool
        True when the effective estimator's ``predict`` names a ``return_std``
        parameter. False when it does not, or when its signature cannot be read.

    Notes
    -----
    Follow ``best_estimator_`` of a fitted search and ``_final_estimator`` of a pipeline
    until neither exists, then read the ``predict`` signature. The adapter reports
    standard deviations only when this check is True for every selected output, so an
    estimator without uncertainty never receives a made-up deviation.
    """

    candidate: Any = model
    visited: set[int] = set()
    while id(candidate) not in visited:
        visited.add(id(candidate))
        if hasattr(candidate, "best_estimator_"):
            candidate = candidate.best_estimator_
            continue
        if hasattr(candidate, "_final_estimator"):
            candidate = candidate._final_estimator
            continue
        break
    try:
        return "return_std" in signature(candidate.predict).parameters
    except (AttributeError, TypeError, ValueError):
        return False


class _AdaptiveStepwiseRegressor:
    """Sequential linear selector that also supports one-dimensional data.

    Parameters
    ----------
    number_features : int, float, or {"auto"}, default="auto"
        Number or fraction of features to keep.
    direction : {"forward", "backward"}, default="forward"
        Sequential selection direction.
    tolerance : float or None, default=None
        Score-improvement tolerance for ``number_features="auto"``.
    cross_validation : int, default=5
        Fold count of the selector.
    selector_options : dict or None, default=None
        Extra ``SequentialFeatureSelector`` options.

    Notes
    -----
    Sequential selection adds or removes one predictor at a time using validation
    performance. With one input column, or when ``number_features`` asks for every
    column, the estimator fits plain linear regression on every column, because no
    selection remains to make.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        number_features: int | float | Literal["auto"] = "auto",
        direction: Literal["forward", "backward"] = "forward",
        tolerance: float | None = None,
        cross_validation: int = 5,
        selector_options: dict[str, object] | None = None,
    ) -> None:
        self.number_features = number_features
        self.direction = direction
        self.tolerance = tolerance
        self.cross_validation = cross_validation
        self.selector_options = selector_options
        self.model_: Any | None = None

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters for scikit-learn cloning.

        Parameters
        ----------
        deep : bool, default=True
            Accepted for estimator application programming interface (API)
            compatibility; this estimator has no nested parameters requiring expansion.

        Returns
        -------
        dict[str, object]
            Current feature-selection constructor settings.

        Notes
        -----
        Cloning creates a new unfitted estimator with the same constructor settings.
        """

        del deep
        return {
            "number_features": self.number_features,
            "direction": self.direction,
            "tolerance": self.tolerance,
            "cross_validation": self.cross_validation,
            "selector_options": self.selector_options,
        }

    def __sklearn_tags__(self) -> object:
        """Expose estimator tags without importing scikit-learn eagerly.

        Estimator tags describe requirements and supported capabilities for scikit-learn
        checks.
        The scikit-learn import occurs only when this method is called.
        """

        from sklearn.base import BaseEstimator

        base_tags = getattr(BaseEstimator, "__sklearn_tags__", None)
        if base_tags is None:  # pragma: no cover - scikit-learn before 1.6
            return {"requires_y": True}
        tags: Any = base_tags(self)
        from sklearn.utils import RegressorTags

        tags.estimator_type = "regressor"
        tags.regressor_tags = RegressorTags()
        tags.target_tags.required = True
        return tags

    def _more_tags(self) -> dict[str, bool]:
        """Declare the target-array requirement through the scikit-learn tag interface.

        Returns
        -------
        dict of str to bool
            ``{"requires_y": True}``.

        Notes
        -----
        Estimator tags describe requirements and supported capabilities for scikit-learn
        checks.
        """

        return {"requires_y": True}

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit direct or sequentially selected linear regression.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs.
        measures : ndarray of shape (n_samples,)
            Scalar training target.

        Returns
        -------
        Self
            This fitted scikit-learn-compatible estimator.
        """

        from sklearn.feature_selection import SequentialFeatureSelector
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline

        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures").reshape(-1)
        selects_all = (
            x.shape[1] == 1
            or (isinstance(self.number_features, int) and self.number_features >= x.shape[1])
            or (isinstance(self.number_features, float) and self.number_features >= 1.0)
        )
        if selects_all:
            self.model_ = LinearRegression().fit(x, y)
        else:
            base = LinearRegression()
            selector = SequentialFeatureSelector(
                base,
                n_features_to_select=self.number_features,
                direction=self.direction,
                tol=self.tolerance,
                cv=self.cross_validation,
                **(self.selector_options or {}),
            )
            self.model_ = make_pipeline(selector, LinearRegression()).fit(x, y)
        return self

    def predict(self, design_samples: FloatArray) -> FloatArray:
        """Predict with the fitted selected linear model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted scalar target for each design.

        Raises
        ------
        RuntimeError
            If the estimator has not been fitted.
        """

        if self.model_ is None:
            raise RuntimeError("the stepwise estimator has not been fitted")
        return np.asarray(self.model_.predict(design_samples), dtype=np.float64)


@dataclass(slots=True)
class SklearnRegressorSurrogate:
    """Wrap one cloned scikit-learn regressor per output measure.

    Parameters
    ----------
    estimator : scikit-learn regressor
        Unfitted template estimator, pipeline, or search wrapper. Each fit clones it
        once per output.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training data, one row per sample. None before fitting.
    fitted_models : tuple
        Fitted per-output estimators.

    Notes
    -----
    Clone the configured estimator independently for each response column. Filter paired
    observations once and preserve fitting metadata through later updates.

    An estimator is an object with fitting and prediction methods. Cloning creates an
    unfitted copy of its settings.
    Metadata is additional fitting data or controls aligned with the observations.
    The wrapper translates estimator methods into the shared surrogate interface;
    this is an adapter.
    """

    estimator: Any
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    _models: list[Any] = field(default_factory=list, init=False, repr=False)
    _sample_weight: FloatArray | None = field(default=None, init=False, repr=False)
    _fit_metadata: FitMetadataPolicy = field(
        default_factory=FitMetadataPolicy, init=False, repr=False
    )
    _uncertainty_support: tuple[bool, ...] = field(default=(), init=False, repr=False)

    @property
    def fitted_models(self) -> tuple[Any, ...]:
        """Return fitted per-output estimators, including search diagnostics.

        Returns
        -------
        tuple
            Fitted estimator for each output measure. Search wrappers expose
            their ``cv_results_`` and ``best_params_`` attributes here.
        """

        return tuple(self._models)

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weight: FloatArray | None = None,
        fit_metadata: FitMetadataPolicy | None = None,
    ) -> Self:
        """Clone and fit one regressor per output measure.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs; NaN or infinite rows are removed.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Paired training responses.
        sample_weight : ndarray of shape (n_samples,), optional
            Nonnegative observation weights filtered with NaN or infinite rows.
        fit_metadata : FitMetadataPolicy, optional
            Scoped static and row-aligned fit keyword data.

        Returns
        -------
        Self
            This fitted multi-output adapter.

        Raises
        ------
        ValueError
            If the data are not paired real matrices, no row is finite, or the weights
            or metadata are invalid.

        Notes
        -----
        Cloning creates a new unfitted estimator with the same settings. Metadata is
        additional fitting data or controls. Estimator errors propagate unchanged.
        """
        from sklearn.base import clone

        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures")
        if y.ndim == 1:
            y = y[:, None]
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("training data must be sample-major matrices with matching rows")
        weights = observation_weights(sample_weight, x.shape[0])
        metadata = (fit_metadata or FitMetadataPolicy()).subset(np.arange(x.shape[0]), x.shape[0])
        valid = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(y), axis=1)
        metadata = metadata.subset(valid, x.shape[0])
        weights = (
            None
            if weights is None
            else observation_weights(weights[valid], int(np.count_nonzero(valid)))
        )
        x, y = x[valid], y[valid]
        if x.shape[0] == 0:
            raise ValueError("no finite training samples are available")
        models = []
        for index in range(y.shape[1]):
            estimator = clone(self.estimator)
            models.append(estimator.fit(x, y[:, index], **metadata.keywords(estimator, weights)))
        self._models = models
        self._sample_weight = None if weights is None else weights.copy()
        self._fit_metadata = metadata
        self._uncertainty_support = tuple(_supports_return_std(model) for model in self._models)
        self.design_samples = x.copy()
        self.measures = y.copy()
        return self

    def update(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        *,
        sample_weight: FloatArray | None = None,
        fit_metadata: FitMetadataPolicy | None = None,
    ) -> Self:
        """Append compatible observations and refit all cloned regressors.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New training designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New response rows.
        sample_weight : ndarray of shape (n_new_samples,), optional
            New weights. Missing weights use one; prior weights remain retained.
        fit_metadata : FitMetadataPolicy, optional
            Metadata matching all previously retained row-associated keys.

        Returns
        -------
        Self
            This refitted adapter.

        Raises
        ------
        ValueError
            If shapes disagree, no new row is finite in every column, or the weights
            or metadata are invalid.

        Notes
        -----
        The combined data keep the new rows as supplied, so weights and row metadata
        stay aligned with them. :meth:`fit` then removes rows with NaN or infinite values.
        """
        if self.design_samples is None or self.measures is None:
            return self.fit(
                design_samples, measures, sample_weight=sample_weight, fit_metadata=fit_metadata
            )
        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures")
        if y.ndim == 1:
            y = y[:, None]
        # Apply the shared training-row rule to the new batch: an update must add a finite row.
        _training_matrices(x, y)
        if x.shape[1] != self.design_samples.shape[1] or y.shape[1] != self.measures.shape[1]:
            raise ValueError("new data dimensions must match the fitted data")
        new_weights = observation_weights(sample_weight, x.shape[0])
        if self._sample_weight is None and new_weights is None:
            combined_weights = None
        else:
            old_weights = (
                np.ones(self.design_samples.shape[0])
                if self._sample_weight is None
                else self._sample_weight
            )
            new_weights = np.ones(x.shape[0]) if new_weights is None else new_weights
            combined_weights = np.concatenate((old_weights, new_weights))
        new_metadata = (fit_metadata or FitMetadataPolicy()).subset(
            np.arange(x.shape[0]), x.shape[0]
        )
        return self.fit(
            np.vstack((self.design_samples, x)),
            np.vstack((self.measures, y)),
            sample_weight=combined_weights,
            fit_metadata=self._fit_metadata.appended(new_metadata),
        )

    def predict(
        self,
        design_samples: FloatArray,
        *,
        measure_index: MeasureSelection = None,
    ) -> Prediction:
        """Predict with each fitted regressor.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted input width.
        measure_index : int, sequence of int, or Boolean vector, optional
            Zero-based columns in requested order. None or an empty numeric
            sequence selects all outputs. A Boolean vector selects true columns.
            An all-false mask returns zero columns without querying estimators.

        Returns
        -------
        Prediction
            Mean matrix of shape ``(n_samples, n_selected_measures)`` and standard
            deviations when every selected estimator supports ``return_std``. Otherwise
            the standard deviation is None (unavailable).

        Raises
        ------
        RuntimeError
            If the adapter has not been fitted.
        ValueError
            If the queries are not a finite matrix of the fitted width, ``measure_index``
            is invalid, or an estimator returns a malformed or non-finite prediction.
        IndexError
            If ``measure_index`` names an unavailable output.
        """
        if not self._models:
            raise RuntimeError("the surrogate has not been fitted")
        x = _real_numeric_array(design_samples, "design_samples")
        if x.ndim != 2 or self.design_samples is None:
            raise ValueError("design_samples must be a sample-major matrix")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted data")
        if np.any(~np.isfinite(x)):
            raise ValueError("design_samples must be finite")
        selected = _measure_selection_indices(measure_index, len(self._models))
        uncertainty_columns = selected if selected.size else range(len(self._models))
        supports_uncertainty = all(
            self._uncertainty_support[index] for index in uncertainty_columns
        )
        if x.shape[0] == 0 or selected.size == 0:
            mean = np.empty((x.shape[0], selected.size))
            return Prediction(mean, mean.copy() if supports_uncertainty else None)
        if supports_uncertainty:
            predictions = [self._models[index].predict(x, return_std=True) for index in selected]
            mean = np.column_stack([entry[0] for entry in predictions])
            standard_deviation = np.column_stack([entry[1] for entry in predictions])
        else:
            mean = np.column_stack([self._models[index].predict(x) for index in selected])
            standard_deviation = None
        return validate_prediction_batch(
            Prediction(mean, standard_deviation), x.shape[0], selected.size
        )

    def predict_selected(
        self, design_samples: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Predict only the selected outputs.

        Return ``predict(design_samples, measure_index=measure_index)``. ``predict_measures``
        calls this method, so zero selected outputs query no estimator.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted input width.
        measure_index : int, sequence of int, Boolean vector, or None
            Output selection with the rules of :meth:`predict`.

        Returns
        -------
        Prediction
            Mean matrix of shape ``(n_samples, n_selected_measures)`` and standard
            deviations when every selected estimator supports ``return_std``.

        Raises
        ------
        RuntimeError
            If the adapter has not been fitted.
        ValueError
            If the queries or ``measure_index`` are invalid, as in :meth:`predict`.
        IndexError
            If ``measure_index`` names an unavailable output.
        """
        return self.predict(design_samples, measure_index=measure_index)


def hyperparameter_search_surrogate(
    estimator: object,
    parameter_space: Mapping[str, Sequence[object]],
    *,
    method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
) -> SklearnRegressorSurrogate:
    """Wrap an estimator in cross-validated grid or randomized model search.

    Bare parameter names are accepted when they identify one unique nested
    pipeline parameter, so ``{"alpha": [...]}`` works for the standardized
    kernel-ridge factory without exposing scikit-learn's generated step name.
    Search diagnostics remain available on each entry of
    :attr:`SklearnRegressorSurrogate.fitted_models` through ``cv_results_`` and
    ``best_params_``.

    Parameters
    ----------
    estimator : object
        Scikit-learn-compatible estimator or pipeline to tune.
    parameter_space : mapping of str to sequence
        Candidate values keyed by estimator parameter name. Unambiguous bare
        names are resolved through nested pipeline parameters.
    method : {"grid", "random"}, default="random"
        Exhaustive grid search or randomized search strategy.
    search_options : mapping, optional
        Options forwarded to ``GridSearchCV`` or ``RandomizedSearchCV``.
        Both searches supply ``error_score="raise"`` unless overridden.
        Random search also supplies ``n_iter=20`` and ``random_state=0`` unless overridden.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted multi-output adapter whose cloned estimators perform search.
        A candidate setting whose fit fails stops the fit of this adapter with that error.

    Raises
    ------
    ValueError
        If ``parameter_space`` is empty, a name does not identify exactly one estimator
        parameter, or ``method`` is neither ``"grid"`` nor ``"random"``.

    Notes
    -----
    Compare candidate parameter settings on held-out folds. Grid search checks every
    configured combination; randomized search samples configured settings. Clone the
    search wrapper separately for each response output. Random search tries up to 20
    configurations per output by default. Increase n_iter through search_options to
    explore more configurations at added fitting cost. This can improve selection,
    but it does not guarantee a better fit or an exhaustive search.
    The zero random seed reproduces configuration choices for the same inputs.
    scikit-learn's own default ``error_score=nan`` records a failed candidate fit as a
    warning and keeps searching. The search then returns a fitted model even when a
    configured setting is invalid. Raising makes an invalid configuration visible.
    Pass ``error_score=numpy.nan`` in ``search_options`` to skip failing settings instead.

    Hyperparameters are estimator settings chosen before fitting, such as penalty
    strengths.
    A pipeline applies processing steps before its estimator. A validation fold is
    withheld from fitting to assess each setting.
    A mapping stores parameter names as keys and candidate values as ordered sequences.
    """

    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    if not parameter_space:
        raise ValueError("parameter_space must contain at least one parameter")
    available = cast(Any, estimator).get_params(deep=True)
    normalized: dict[str, Sequence[object]] = {}
    for name, values in parameter_space.items():
        if name in available:
            resolved_name = name
        else:
            matches = [candidate for candidate in available if candidate.endswith(f"__{name}")]
            if len(matches) != 1:
                raise ValueError(
                    f"search parameter {name!r} does not identify one estimator parameter"
                )
            resolved_name = matches[0]
        normalized[resolved_name] = values
    options = {} if search_options is None else dict(search_options)
    # A failing candidate fit must not become a warning and a "successful" model.
    options.setdefault("error_score", "raise")
    if method == "grid":
        search = GridSearchCV(estimator, normalized, **options)
    elif method == "random":
        options.setdefault("n_iter", 20)
        options.setdefault("random_state", 0)
        search = RandomizedSearchCV(estimator, normalized, **options)
    else:
        raise ValueError("method must be 'grid' or 'random'")
    return SklearnRegressorSurrogate(search)


def _surrogate_with_optional_search(
    estimator: object,
    parameter_space: Mapping[str, Sequence[object]] | None,
    search_method: Literal["grid", "random"],
    search_options: Mapping[str, object] | None,
) -> SklearnRegressorSurrogate:
    """Return a direct estimator adapter or its cross-validated search wrapper.

    Parameters
    ----------
    estimator : object
        Unfitted scikit-learn estimator or pipeline.
    parameter_space : mapping or None
        Search candidates. None disables the search.
    search_method : {"grid", "random"}
        Search strategy used with ``parameter_space``.
    search_options : mapping or None
        Options for the search object.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted adapter around ``estimator`` or around its search wrapper.

    Raises
    ------
    ValueError
        If the search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.
    """

    if parameter_space is None:
        return SklearnRegressorSurrogate(estimator)
    return hyperparameter_search_surrogate(
        estimator,
        parameter_space,
        method=search_method,
        search_options=search_options,
    )


def regression_tree_surrogate(
    *,
    parameter_space: Mapping[str, Sequence[object]] | None = None,
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a scikit-learn decision-tree regression surrogate.

    Parameters
    ----------
    parameter_space : mapping of str to sequence, optional
        Candidate estimator parameters; omit to disable model search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults of :func:`hyperparameter_search_surrogate`, such as ``error_score="raise"``.
    **estimator_options : object
        Options forwarded to ``DecisionTreeRegressor``.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted adapter around a decision-tree template.

    Raises
    ------
    ValueError
        If a supplied search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.

    Notes
    -----
    A regression tree splits the design region into branches and predicts a response
    value in each terminal region.
    A mapping stores parameter names and candidate values. Cross-validation assesses
    settings using groups withheld from fitting.
    """

    from sklearn.tree import DecisionTreeRegressor

    return _surrogate_with_optional_search(
        DecisionTreeRegressor(**estimator_options),
        parameter_space,
        search_method,
        search_options,
    )


def ensemble_tree_surrogate(
    *,
    parameter_space: Mapping[str, Sequence[object]] | None = None,
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a random-forest ensemble regression surrogate.

    Parameters
    ----------
    parameter_space : mapping of str to sequence, optional
        Candidate estimator parameters; omit to disable model search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults of :func:`hyperparameter_search_surrogate`, such as ``error_score="raise"``.
    **estimator_options : object
        Options forwarded to ``RandomForestRegressor``; overrides the default
        ``n_estimators=100`` and ``random_state=0`` when supplied.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted adapter around a random-forest template.

    Raises
    ------
    ValueError
        If a supplied search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.

    Notes
    -----
    A random forest combines predictions from several trees fitted using random
    observation and feature choices.
    A mapping stores parameter names and candidate values. Cross-validation assesses
    settings using groups withheld from fitting.
    More trees require more fitting and prediction work. They can reduce averaging variability,
    but do not guarantee lower error. The zero random seed reproduces choices for the same inputs.
    """

    from sklearn.ensemble import RandomForestRegressor

    options = {"n_estimators": 100, "random_state": 0, **estimator_options}
    return _surrogate_with_optional_search(
        RandomForestRegressor(**options),
        parameter_space,
        search_method,
        search_options,
    )


def kernel_surrogate(
    *,
    parameter_space: Mapping[str, Sequence[object]] | None = None,
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a standardized kernel-ridge regression surrogate.

    Parameters
    ----------
    parameter_space : mapping of str to sequence, optional
        Candidate estimator parameters; omit to disable model search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults of :func:`hyperparameter_search_surrogate`, such as ``error_score="raise"``.
    **estimator_options : object
        Options forwarded to ``KernelRidge``; ``kernel="rbf"`` is the default.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted standardized kernel-ridge adapter.

    Raises
    ------
    ValueError
        If a supplied search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.

    Notes
    -----
    A kernel compares designs as if mapped to transformed input coordinates, called
    a feature space. Ridge regression penalizes squared coefficient size in that space.
    This is L2 regularization, which can stabilize fitting.
    The default radial basis function (RBF) kernel gives higher similarity to nearby
    designs.
    Standardization subtracts training-column means and divides by their standard
    deviations.
    A mapping stores parameter names and candidate values. Cross-validation assesses
    settings using observations withheld from fitting.
    """

    from sklearn.kernel_ridge import KernelRidge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    options = {"kernel": "rbf", **estimator_options}
    return _surrogate_with_optional_search(
        make_pipeline(StandardScaler(), KernelRidge(**options)),
        parameter_space,
        search_method,
        search_options,
    )


def svm_regression_surrogate(
    *,
    parameter_space: Mapping[str, Sequence[object]] | None = None,
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a standardized support-vector regression surrogate.

    Parameters
    ----------
    parameter_space : mapping of str to sequence, optional
        Candidate estimator parameters; omit to disable model search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults of :func:`hyperparameter_search_surrogate`, such as ``error_score="raise"``.
    **estimator_options : object
        Options forwarded to ``SVR``; ``kernel="rbf"`` is the default.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted standardized support-vector adapter.

    Raises
    ------
    ValueError
        If a supplied search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.

    Notes
    -----
    Support-vector regression fits a response while tolerating errors within a
    configured band.
    The default radial basis function (RBF) kernel compares designs by their separation.
    Standardization subtracts training-column means and divides by their standard
    deviations.
    A mapping stores parameter names and candidate values. Cross-validation assesses
    settings using observations withheld from fitting.
    """

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    options = {"kernel": "rbf", **estimator_options}
    return _surrogate_with_optional_search(
        make_pipeline(StandardScaler(), SVR(**options)),
        parameter_space,
        search_method,
        search_options,
    )


def neural_network_surrogate(
    *,
    parameter_space: Mapping[str, Sequence[object]] | None = None,
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a standardized multilayer-perceptron regression surrogate.

    Parameters
    ----------
    parameter_space : mapping of str to sequence, optional
        Candidate estimator parameters; omit to disable model search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults of :func:`hyperparameter_search_surrogate`, such as ``error_score="raise"``.
    **estimator_options : object
        Options forwarded to ``MLPRegressor``. Wrapper defaults are
        ``hidden_layer_sizes=(100,)``, ``max_iter=1000``, and ``random_state=0``.
        Supplied options override these defaults.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted standardized multilayer-perceptron adapter.

    Raises
    ------
    ValueError
        If a supplied search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.

    Notes
    -----
    A multilayer perceptron is a neural network with successive layers of weighted sums
    and activation functions.
    Standardization subtracts training-column means and divides by their standard
    deviations.
    A mapping stores parameter names and candidate values. Cross-validation assesses
    settings using observations withheld from fitting.
    The default network has one hidden layer with 100 units and at most 1000 training iterations.
    Wider layers increase fitted capacity and work; a larger iteration cap permits more
    optimization.
    Neither change guarantees lower validation error. The cap alone does not establish convergence.
    The zero random seed reproduces initial random choices for the same inputs.
    """

    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    options = {"hidden_layer_sizes": (100,), "max_iter": 1_000, "random_state": 0}
    options.update(estimator_options)
    return _surrogate_with_optional_search(
        make_pipeline(StandardScaler(), MLPRegressor(**options)),
        parameter_space,
        search_method,
        search_options,
    )


def stepwise_linear_surrogate(
    *,
    number_features: int | float | Literal["auto"] = "auto",
    direction: Literal["forward", "backward"] = "forward",
    tolerance: float | None = None,
    cross_validation: int = 5,
    **selector_options: object,
) -> SklearnRegressorSurrogate:
    """Create linear regression with sequential feature selection.

    Parameters
    ----------
    number_features : int, float, or {"auto"}, default="auto"
        Number or fraction of features selected by scikit-learn.
    direction : {"forward", "backward"}, default="forward"
        Sequential feature-selection direction.
    tolerance : float, optional
        Score-improvement tolerance used when ``number_features="auto"``.
    cross_validation : int, default=5
        Number of cross-validation folds; must be at least two.
    **selector_options : object
        Additional options forwarded to ``SequentialFeatureSelector``.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted standardized stepwise-linear adapter.

    Raises
    ------
    ValueError
        If ``cross_validation`` is not an integer of at least two.

    Notes
    -----
    Add or remove predictors sequentially according to cross-validation improvement. Fit
    the final linear model using the selected feature columns.

    A feature is an input predictor column. Forward selection adds predictors; backward
    selection removes them.
    A validation fold is withheld from fitting and used to compare selection choices.
    """

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if (
        isinstance(cross_validation, bool)
        or not isinstance(cross_validation, int)
        or cross_validation < 2
    ):
        raise ValueError("cross_validation must be an integer of at least two")
    estimator = _AdaptiveStepwiseRegressor(
        number_features=number_features,
        direction=direction,
        tolerance=tolerance,
        cross_validation=cross_validation,
        selector_options=selector_options,
    )
    return SklearnRegressorSurrogate(make_pipeline(StandardScaler(), estimator))
