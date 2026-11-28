# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Wrap scikit-learn estimators as multi-output surrogate models.

The wrapper clones and fits one estimator per response output.
Factories configure model families, optional input standardization, and parameter search.
By default, the learner factories tune their estimators by randomized search over their
automatic (``"auto"``) hyperparameter sets.
Prediction validates each estimator response before combining output columns.

An estimator is an object with fitting and prediction methods. Cloning creates an
unfitted object with the same settings.
Standardization subtracts each training-column mean and divides by its standard
deviation. The wrapper translates estimator methods into the shared surrogate
interface; this is an adapter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from inspect import signature
from math import ceil, log2
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer

if TYPE_CHECKING:
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.utils import Tags
from designoptpy.surrogate.fitting import (
    FitMetadataPolicy,
    _weighted_standardization,
    observation_weights,
)
from designoptpy.surrogate.model_protocols import (
    MeasureSelection,
    Prediction,
    _measure_selection_indices,
    _real_numeric_array,
    _training_matrices,
    _training_row_record,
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
    The function follows ``best_estimator_`` of a fitted search and ``_final_estimator``
    of a pipeline until neither exists, then reads the ``predict`` signature.
    The adapter reports standard deviations only when this check is True for every
    selected output, so an estimator without uncertainty never receives a made-up
    deviation.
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


class SupportsRandomVariates(Protocol):
    """Describe a distribution that randomized search can sample.

    A SciPy frozen distribution, such as ``scipy.stats.loguniform(1e-3, 1e3)``, has
    this ``rvs`` method. A Python Protocol specifies the required method without
    inheritance; matching it is structural typing.
    """

    def rvs(
        self,
        size: int | None = None,
        random_state: np.random.RandomState | np.random.Generator | int | None = None,
    ) -> object:
        """Draw one value, or ``size`` values, from the distribution.

        Parameters
        ----------
        size : int or None, default=None
            Number of draws. None draws one value.
        random_state : numpy.random.RandomState, Generator, int, or None, default=None
            Random source.

        Returns
        -------
        object
            Drawn value or values.
        """
        ...


type ParameterSpace = Mapping[str, Sequence[object] | SupportsRandomVariates]


class _DeferredRegressor:
    """Provide the scikit-learn regressor interface without an eager scikit-learn import.

    Notes
    -----
    Subclasses list their constructor parameters in ``_parameter_names``.
    scikit-learn's ``clone`` reads them through :meth:`get_params`, and a parameter
    search changes them through :meth:`set_params`. Estimator tags mark the class as a
    regressor that requires a target. The scikit-learn import occurs only when a
    method needs it, so importing this module stays cheap.
    """

    _parameter_names: tuple[str, ...] = ()
    _estimator_type = "regressor"

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters for scikit-learn cloning.

        Parameters
        ----------
        deep : bool, default=True
            Accepted for estimator application programming interface (API)
            compatibility; nested estimators are returned as values.

        Returns
        -------
        dict[str, object]
            Current constructor settings.

        Notes
        -----
        Cloning creates a new unfitted estimator with the same constructor settings.
        """

        del deep
        return {name: getattr(self, name) for name in self._parameter_names}

    def set_params(self, **parameters: object) -> Self:
        """Replace constructor parameters, as a parameter search does for each candidate.

        Parameters
        ----------
        **parameters : object
            New values keyed by constructor parameter name.

        Returns
        -------
        Self
            This estimator.

        Raises
        ------
        ValueError
            If a name is not a constructor parameter.
        """

        for name, value in parameters.items():
            if name not in self._parameter_names:
                raise ValueError(f"invalid parameter {name!r} for {type(self).__name__}")
            setattr(self, name, value)
        return self

    def score(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        sample_weight: FloatArray | None = None,
    ) -> float:
        """Return the coefficient of determination of the predictions.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs.
        measures : ndarray of shape (n_samples,)
            Observed responses.
        sample_weight : ndarray of shape (n_samples,), optional
            Observation weights.

        Returns
        -------
        float
            R-squared, ``1 - SS_res / SS_tot``, as scikit-learn regressors report it. A
            search without an explicit ``scoring`` option maximizes this value.
        """

        from sklearn.metrics import r2_score

        predicted = cast(Any, self).predict(design_samples)
        return float(r2_score(measures, predicted, sample_weight=sample_weight))

    def __sklearn_tags__(self) -> Tags | dict[str, bool]:
        """Expose estimator tags without importing scikit-learn eagerly.

        No call-time inputs.

        Estimator tags describe requirements and supported capabilities for scikit-learn
        checks.
        The scikit-learn import occurs only when this method is called.

        Returns
        -------
        sklearn.utils.Tags or dict[str, bool]
            Regressor capability tags with a required target. Older scikit-learn tag
            interfaces receive the requires_y dictionary. Import scikit-learn only
            when tags are requested.
        """

        from sklearn.base import BaseEstimator

        base_tags = getattr(BaseEstimator, "__sklearn_tags__", None)
        if base_tags is None:  # pragma: no cover - scikit-learn before 1.6
            return {"requires_y": True}
        tags: Tags = base_tags(self)
        from sklearn.utils import RegressorTags

        tags.estimator_type = "regressor"
        tags.regressor_tags = RegressorTags()
        tags.target_tags.required = True
        return tags

    def _more_tags(self) -> dict[str, bool]:
        """Declare the target-array requirement through the scikit-learn tag interface.

        No call-time inputs.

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


def _validate_stepwise_options(
    p_enter: float, p_remove: float, upper: str, screening: str = "refit"
) -> tuple[Literal["linear", "interactions"], Literal["refit", "projection"]]:
    """Check the stepwise thresholds, the largest candidate model, and the screening.

    Parameters
    ----------
    p_enter, p_remove : float
        Entry and removal p-value thresholds.
    upper : str
        Largest candidate model name.
    screening : str, default="refit"
        Candidate screening name.

    Returns
    -------
    tuple of str
        The canonical ``(upper, screening)`` names. The names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    TypeError
        If ``upper`` or ``screening`` is not a string.
    ValueError
        If ``0 < p_enter < p_remove < 1`` fails, ``upper`` is not ``"linear"`` or
        ``"interactions"``, or ``screening`` is not ``"refit"`` or ``"projection"``.
    """

    if not (0.0 < p_enter < p_remove < 1.0):
        raise ValueError("p_enter and p_remove must satisfy 0 < p_enter < p_remove < 1")
    return (
        parse_choice(upper, ("linear", "interactions"), name="upper"),
        parse_choice(screening, ("refit", "projection"), name="screening"),
    )


# One scored stepwise move: p-value, term, and its refitted model (None when screened).
type _ScoredStep = tuple[float, tuple[int, ...], tuple[float, int, FloatArray] | None]


class _StepwiseLinearRegressor(_DeferredRegressor):
    """Select linear terms by partial F-tests (stepwise regression).

    Parameters
    ----------
    p_enter : float, default=0.05
        A candidate term can enter the model when its p-value is below ``p_enter``.
    p_remove : float, default=0.10
        An included term can leave the model when its p-value is above ``p_remove``.
        It must exceed ``p_enter``.
    upper : {"linear", "interactions"}, default="interactions"
        Largest candidate model: every linear term, plus every pairwise product with
        ``"interactions"``.
    screening : {"refit", "projection"}, default="refit"
        How a sweep scores its candidates. ``"refit"`` fits one least-squares model per
        candidate, the nested-fit definition of the test. ``"projection"`` scores the
        candidates from a QR factorization of the current model (see Notes) and refits
        only the chosen move. Tradeoff: the screened p-values differ from the refit
        p-values by rounding, so a near tie can choose another term, and
        ``selected_terms_`` and ``steps_`` can change, mostly on noise-free or degenerate
        data. The refit p-value of the chosen move always decides the step.

    Attributes
    ----------
    selected_terms_ : tuple of tuple of int
        Selected terms in selection order. A term lists zero-based design columns:
        ``(j,)`` is the linear term ``x_j`` and ``(i, j)`` is the product ``x_i * x_j``.
        The intercept is always included and is not listed.
    term_names_ : tuple of str
        Names of the selected terms with one-based column numbers, such as ``"x1"`` and
        ``"x1:x2"`` for the product of the first two columns.
    coefficients_ : ndarray of shape (1 + n_selected_terms,)
        Intercept followed by the coefficients of ``selected_terms_``.
    steps_ : tuple of (str, tuple of int, float)
        Each step: ``"add"`` or ``"remove"``, the term, and its p-value.
    least_squares_fits_ : int
        Singular-value-decomposition (SVD) least-squares fits of the last fit, from
        :func:`numpy.linalg.lstsq`.
    screening_projections_ : int
        Candidates scored by projection in the last fit. 0 with ``screening="refit"``.

    Notes
    -----
    Steps of the stepwise regression (Efroymson's method):

    1. Start from the intercept-only model.
    2. For each candidate term outside the model whose linear terms are all in the
       model, compute the partial F-test p-value of adding it. If the smallest
       p-value is below ``p_enter``, add that term and repeat step 2.
    3. Otherwise, for each included term that no included interaction contains,
       compute the p-value of removing it. If the largest p-value is above
       ``p_remove``, remove that term and return to step 2.
    4. Otherwise stop.

    Theory. The partial F-statistic of the extra terms of a larger nested model is
    ``F = ((SSE_small - SSE_large) / q) / (SSE_large / (n - p_large))``.
    Here SSE is the residual sum of squares. ``q`` counts the extra estimated
    coefficients. ``n`` counts the observations with positive weight. ``p_large`` is
    the rank of the larger design matrix. The p-value is the upper tail of the
    ``F(q, n - p_large)`` distribution. A small p-value means that the extra term
    reduces the residual sum of squares more than noise alone would. A step that leaves
    no residual degree of freedom, or adds no estimable coefficient, is not testable and
    does not run.

    The hierarchy rule says that an interaction enters only after both of its linear
    terms. A linear term leaves only after every interaction that contains it.
    ``p_enter < p_remove`` keeps a term from leaving right after it entered. A step that
    returns to an earlier term set raises ``RuntimeError``, so the loop always ends.

    Both tests are strict: a term enters when ``p < p_enter`` and leaves when
    ``p > p_remove``. Additions consider the candidates in a fixed order: the linear
    terms, then the interactions ``x1:x2, x1:x3, ..., x2:x3, ...``. Removals consider the
    included terms in selection order. The first of equal p-values wins, so the order
    matters only for equal p-values. Three numerical rules complete the method:

    * The residual degrees of freedom count only rows with positive weight, the standard
      weighted-least-squares count. For example, 40 rows of which 10 have zero weight and
      4 coefficients give 26 residual degrees of freedom.
    * A candidate is skipped only when the least-squares rank does not grow.
    * An included term whose removal test is undefined (NaN) stays in the model. Every
      included term raised the rank on entry, so the test is undefined only in
      numerically degenerate cases, such as an exactly zero residual sum of squares.

    Least squares runs on the raw design coordinates. Observation weights scale each row
    by ``sqrt(weight)``, which gives weighted least squares. On noise-free data the
    residual sums of squares reach roundoff level, so the F-statistics are large.
    A step can then add a term whose coefficient is at roundoff level. The predictions
    still stay exact to roundoff.

    Cost. The fit forms each weighted term column once and reuses it in every trial
    design. With ``screening="refit"``, one sweep costs one least-squares fit per
    candidate, about ``O(n * p**2)`` each for ``n`` rows and ``p`` model columns.

    Projection screening. Let ``X`` be the weighted design of the current model, with the
    thin QR factorization ``X = Q R``, the residual ``r``, and the coefficients ``beta``.
    Adding a column ``c`` reduces the residual sum of squares by
    ``(r @ c_perp)**2 / (c_perp @ c_perp)``, where ``c_perp = c - Q (Q' c)`` is the part
    of ``c`` orthogonal to the current columns (the Frisch-Waugh-Lovell theorem).
    Removing column ``j`` raises it by ``beta_j**2 / [(X'X)^-1]_jj``, with
    ``(X'X)^-1 = R^-1 R^-T``; this is the square of the t-statistic numerator. A sweep
    then costs ``O(n * p)`` per candidate. The screening assumes that an added column
    raises the rank by one. A candidate whose orthogonal part is below ``sqrt(eps)``
    times its own norm gets a least-squares refit instead, so the rank decision stays
    with the solver. A rank-deficient current design refits the whole sweep. The chosen
    move of each sweep is refitted by least squares, and its refit p-value decides
    whether the step runs, also when the screened value lies on the other side of the
    threshold.
    """

    _parameter_names = ("p_enter", "p_remove", "upper", "screening")

    def __init__(
        self,
        p_enter: float = 0.05,
        p_remove: float = 0.10,
        upper: Literal["linear", "interactions"] = "interactions",
        screening: Literal["refit", "projection"] = "refit",
    ) -> None:
        """Configure stepwise term selection without fitting an estimator.

        Parameters
        ----------
        p_enter : float, default=0.05
            Term-entry p-value threshold. Fit requires 0 < p_enter < p_remove < 1.
        p_remove : float, default=0.10
            Term-removal p-value threshold.
        upper : {"linear", "interactions"}, default="interactions"
            Largest candidate basis. Interactions adds pairwise products.
        screening : {"refit", "projection"}, default="refit"
            Candidate scoring of each sweep; see the class parameters.

        Returns
        -------
        None
            No return value. The method stores constructor settings unchanged for
            scikit-learn cloning. Numerical validation and term selection occur during
            fit.
        """
        self.p_enter = p_enter
        self.p_remove = p_remove
        self.upper = upper
        self.screening = screening

    @staticmethod
    def _design_matrix(designs: FloatArray, terms: Sequence[tuple[int, ...]]) -> FloatArray:
        """Return the intercept column followed by one column per term.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Design coordinates.
        terms : sequence of tuple of int
            Terms as zero-based column tuples.

        Returns
        -------
        ndarray of shape (n_samples, 1 + n_terms)
            Design matrix of the model.
        """

        columns = [np.ones(designs.shape[0])]
        columns.extend(np.prod(designs[:, list(term)], axis=1) for term in terms)
        return np.column_stack(columns)

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        sample_weight: FloatArray | None = None,
    ) -> Self:
        """Run the stepwise selection and fit the selected model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs.
        measures : ndarray of shape (n_samples,)
            Scalar training target.
        sample_weight : ndarray of shape (n_samples,), optional
            Nonnegative observation weights. None gives equal weights.

        Returns
        -------
        Self
            This fitted scikit-learn-compatible estimator.

        Raises
        ------
        ValueError
            If the thresholds or ``upper`` are invalid, or the arrays do not pair.
        RuntimeError
            If a step returns to an earlier term set.
        """

        from scipy.linalg import solve_triangular
        from scipy.stats import f as f_distribution

        _validate_stepwise_options(self.p_enter, self.p_remove, self.upper, self.screening)
        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures").reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("stepwise training data must pair one target per design row")
        weights = (
            np.ones(x.shape[0])
            if sample_weight is None
            else _real_numeric_array(sample_weight, "sample_weight").reshape(-1)
        )
        root_weights = np.sqrt(weights)
        observations = int(np.count_nonzero(weights > 0.0))
        n_dimensions = x.shape[1]
        candidates: list[tuple[int, ...]] = [(column,) for column in range(n_dimensions)]
        if self.upper == "interactions":
            candidates.extend(
                (first, second)
                for first in range(n_dimensions)
                for second in range(first + 1, n_dimensions)
            )

        # Weighted least squares scales each row by sqrt(weight). The weighted target and
        # each weighted term column are formed once and reused in every trial design.
        weighted_target = y * root_weights
        weighted_columns: dict[tuple[int, ...], FloatArray] = {}
        fit_count = 0
        projection_count = 0

        def weighted_column(term: tuple[int, ...]) -> FloatArray:
            """Return the weighted column of one term, formed at its first use.

            Parameters
            ----------
            term : tuple of int
                Zero-based design columns of the term.

            Returns
            -------
            ndarray of shape (n_samples,)
                ``prod(x[:, term], axis=1) * sqrt(weights)``.
            """
            if term not in weighted_columns:
                weighted_columns[term] = np.prod(x[:, list(term)], axis=1) * root_weights
            return weighted_columns[term]

        def weighted_design(terms: Sequence[tuple[int, ...]]) -> FloatArray:
            """Return the weighted intercept column followed by one column per term.

            Parameters
            ----------
            terms : sequence of tuple of int
                Model terms besides the intercept.

            Returns
            -------
            ndarray of shape (n_samples, 1 + n_terms)
                Weighted design matrix of the model.
            """
            return np.column_stack([root_weights, *(weighted_column(term) for term in terms)])

        def least_squares(terms: Sequence[tuple[int, ...]]) -> tuple[float, int, FloatArray]:
            """Fit the weighted least-squares model of the listed terms.

            Parameters
            ----------
            terms : sequence of tuple of int
                Model terms besides the intercept.

            Returns
            -------
            tuple of (float, int, ndarray)
                Residual sum of squares, design rank, and coefficients.
            """
            nonlocal fit_count
            design = weighted_design(terms)
            coefficients, _, rank, _ = np.linalg.lstsq(design, weighted_target, rcond=None)
            fit_count += 1
            residual = weighted_target - design @ coefficients
            return float(residual @ residual), int(rank), coefficients

        def p_value(
            smaller: tuple[float, int, FloatArray], larger: tuple[float, int, FloatArray]
        ) -> float:
            """Return the partial F-test p-value of the extra terms, or NaN if untestable.

            Parameters
            ----------
            smaller, larger : tuple of (float, int, ndarray)
                Least-squares results of two nested models.

            Returns
            -------
            float
                Upper-tail probability of the F-statistic, or NaN.
            """
            extra = larger[1] - smaller[1]
            residual_df = observations - larger[1]
            if extra <= 0 or residual_df <= 0:
                return float("nan")
            reduction = max(smaller[0] - larger[0], 0.0)
            if larger[0] <= 0.0:
                return 0.0 if reduction > 0.0 else float("nan")
            statistic = (reduction / extra) / (larger[0] / residual_df)
            return float(f_distribution.sf(statistic, extra, residual_df))

        selected: list[tuple[int, ...]] = []
        current = least_squares(selected)
        steps: list[tuple[str, tuple[int, ...], float]] = []
        visited = {frozenset(selected)}
        no_coefficients = np.empty(0)

        def screened_additions(eligible: Sequence[tuple[int, ...]]) -> list[_ScoredStep]:
            """Score additions by the projection of the residual on each new column.

            Parameters
            ----------
            eligible : sequence of tuple of int
                Candidate terms that the hierarchy rule admits.

            Returns
            -------
            list of (float, tuple of int, tuple or None)
                Finite p-value, term, and refitted model (None when screened).
            """
            nonlocal projection_count
            design = weighted_design(selected)
            basis, _ = np.linalg.qr(design)
            residual = weighted_target - design @ current[2]
            scored: list[_ScoredStep] = []
            for term in eligible:
                column = weighted_column(term)
                orthogonal = column - basis @ (basis.T @ column)
                squared_norm = float(orthogonal @ orthogonal)
                trial: tuple[float, int, FloatArray] | None = None
                if squared_norm <= np.finfo(np.float64).eps * float(column @ column):
                    # A nearly dependent column: the solver decides the rank.
                    trial = least_squares([*selected, term])
                    probability = p_value(current, trial)
                else:
                    projection_count += 1
                    reduction = float(residual @ orthogonal) ** 2 / squared_norm
                    screened = (current[0] - reduction, current[1] + 1, no_coefficients)
                    probability = p_value(current, screened)
                if np.isfinite(probability):
                    scored.append((probability, term, trial))
            return scored

        def screened_removals(eligible: Sequence[tuple[int, ...]]) -> list[_ScoredStep]:
            """Score removals by the downdate ``beta_j**2 / [(X'X)^-1]_jj``.

            Parameters
            ----------
            eligible : sequence of tuple of int
                Included terms that the hierarchy rule admits for removal.

            Returns
            -------
            list of (float, tuple of int, None)
                Finite screened p-value and term.
            """
            nonlocal projection_count
            design = weighted_design(selected)
            _, upper_factor = np.linalg.qr(design)
            inverse_factor = solve_triangular(upper_factor, np.eye(design.shape[1]))
            # diag((X'X)^-1) = diag(R^-1 R^-T): the squared row norms of R^-1.
            inverse_diagonal = np.sum(inverse_factor**2, axis=1)
            scored: list[_ScoredStep] = []
            for term in eligible:
                index = 1 + selected.index(term)
                projection_count += 1
                increase = float(current[2][index]) ** 2 / float(inverse_diagonal[index])
                screened = (current[0] + increase, current[1] - 1, no_coefficients)
                probability = p_value(screened, current)
                if np.isfinite(probability):
                    scored.append((probability, term, None))
            return scored

        def record(action: str, term: tuple[int, ...], probability: float) -> None:
            """Record one step and reject a return to an earlier term set.

            Parameters
            ----------
            action : str
                ``"add"`` or ``"remove"``.
            term : tuple of int
                Changed term.
            probability : float
                p-value of the step.

            Returns
            -------
            None
                No return value.

            Raises
            ------
            RuntimeError
                If the new term set occurred before.
            """
            steps.append((action, term, probability))
            state = frozenset(selected)
            if state in visited:
                raise RuntimeError("stepwise selection returned to an earlier term set")
            visited.add(state)

        while True:
            # Projection screening needs a full-rank current design; otherwise it refits.
            screen = self.screening == "projection" and current[1] == 1 + len(selected)
            # Step 2: add the candidate with the smallest p-value below p_enter.
            eligible = [
                term
                for term in candidates
                if term not in selected
                and not (len(term) > 1 and any((column,) not in selected for column in term))
            ]
            additions: list[_ScoredStep] = []
            if screen:
                additions = screened_additions(eligible)
            else:
                for term in eligible:
                    trial = least_squares([*selected, term])
                    probability = p_value(current, trial)
                    if np.isfinite(probability):
                        additions.append((probability, term, trial))
            if additions:
                probability, term, chosen = min(additions, key=lambda entry: entry[0])
                if chosen is None:
                    # A screened move: its refit p-value decides the step.
                    chosen = least_squares([*selected, term])
                    probability = p_value(current, chosen)
                if probability < self.p_enter:
                    selected.append(term)
                    current = chosen
                    record("add", term, probability)
                    continue
            # Step 3: remove the included term with the largest p-value above p_remove.
            removable = [
                term
                for term in selected
                if not (
                    len(term) == 1
                    and any(len(other) > 1 and term[0] in other for other in selected)
                )
            ]
            removals: list[_ScoredStep] = []
            if screen:
                removals = screened_removals(removable)
            else:
                for term in removable:
                    reduced = least_squares([other for other in selected if other != term])
                    probability = p_value(reduced, current)
                    if np.isfinite(probability):
                        removals.append((probability, term, reduced))
            if removals:
                probability, term, chosen = max(removals, key=lambda entry: entry[0])
                if chosen is None:
                    # A screened move: its refit p-value decides the step.
                    chosen = least_squares([other for other in selected if other != term])
                    probability = p_value(chosen, current)
                if probability > self.p_remove:
                    selected.remove(term)
                    current = chosen
                    record("remove", term, probability)
                    continue
            # Step 4: no step applies.
            break
        self.selected_terms_ = tuple(selected)
        self.term_names_ = tuple(":".join(f"x{column + 1}" for column in term) for term in selected)
        self.coefficients_ = current[2]
        self.steps_ = tuple(steps)
        self.least_squares_fits_ = fit_count
        self.screening_projections_ = projection_count
        return self

    def predict(self, design_samples: FloatArray) -> FloatArray:
        """Predict with the selected linear model.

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

        coefficients: FloatArray | None = getattr(self, "coefficients_", None)
        if coefficients is None:
            raise RuntimeError("the stepwise estimator has not been fitted")
        x = _real_numeric_array(design_samples, "design_samples")
        return self._design_matrix(x, self.selected_terms_) @ coefficients


def _interquartile_range(values: FloatArray) -> float:
    """Return the interquartile range from Hazen percentiles.

    Parameters
    ----------
    values : ndarray of shape (n_samples,)
        Finite responses.

    Returns
    -------
    float
        Difference of the 75th and 25th percentiles. The Hazen rule places sorted value
        ``k`` (one-based) at probability ``(k - 0.5) / n``.
    """

    lower, upper = np.percentile(values, [25.0, 75.0], method="hazen")
    return float(upper - lower)


# Random-feature prediction maps query rows to features in blocks of at most 64 MiB.
_RANDOM_FEATURE_BLOCK_BYTES = 64 * 1024**2


class _RandomFeatureKernelRegressor(_DeferredRegressor):
    """Fit a random-feature kernel regression: standardization, random features, linear SVR.

    Parameters
    ----------
    kernel_scale : float, default=1.0
        Positive Gaussian kernel scale ``s``, in units of the standardized designs. The approximated
        kernel is ``exp(-||u - u'||**2 / s**2)`` for standardized designs ``u``, so the scikit-learn
        ``gamma`` is ``1 / s**2``.
    n_components : int or None, default=None
        Number ``D`` of random features. None uses
        ``2**ceil(min(log2(n_dimensions) + 5, 15))``: a power of two that grows with the
        dimension, at least 32 and at most 32768.
    regularization : float or None, default=None
        Positive ridge strength ``lambda`` of the objective in the notes.
        None uses ``1 / n`` for ``n`` training rows with positive weight. The linear
        support-vector regression (SVR) receives ``C = 1 / (lambda * n)``, so the default
        is ``C = 1``.
    epsilon : float or None, default=None
        Nonnegative half-width of the epsilon-insensitive band. None uses
        ``iqr(y) / 13.49`` over the rows with positive weight, about a tenth of the
        response standard deviation. It uses 0.1 when the interquartile range is zero.
    max_iter : int, default=1000
        Iteration limit of :class:`sklearn.svm.LinearSVR`.
    random_state : int, default=0
        Seed of the random features and of the SVR solver.

    Attributes
    ----------
    n_components_, regularization_, epsilon_ : int, float, float
        Effective settings of the last fit.
    center_, scale_ : ndarray of shape (n_dimensions,)
        Weighted standardization of the designs, ``u = (x - center_) / scale_``.
    offset_ : float
        Training-response median subtracted before the SVR fit.
    sampler_, svr_ : object
        Fitted :class:`sklearn.kernel_approximation.RBFSampler` and
        :class:`sklearn.svm.LinearSVR`.

    Notes
    -----
    Steps of :meth:`fit`:

    1. The fit removes the rows with zero weight and normalizes the remaining weights
       ``w`` to sum one. ``n`` is the number of remaining rows.
    2. It standardizes each design column with the weighted mean and the weighted
       unbiased standard deviation (see
       ``designoptpy.surrogate.fitting._weighted_standardization``).
    3. It resolves the defaults ``lambda = 1 / n`` and ``epsilon = iqr(y) / 13.49``.
    4. It maps the standardized designs to ``D`` random Fourier features of the kernel
       ``exp(-||u - u'||**2 / s**2)``.
    5. It fits the epsilon-insensitive linear model to the features.

    Theory. By Bochner's theorem, a shift-invariant kernel is an average of
    ``cos(w @ (u - u'))`` over a frequency distribution. The random Fourier features
    ``z(u) = sqrt(2 / D) * cos(W u + b)``, with Gaussian ``W`` and uniform ``b``,
    therefore give ``z(u) @ z(u') ~ k(u, u')`` (Rahimi and Recht, 2007).
    A linear model on ``z`` is an approximate kernel model. Its cost is about
    ``O(n * D)`` instead of the ``O(n**3)`` of an exact kernel solve. The approximation
    error decreases like ``1 / sqrt(D)``.

    Kernel convention. ``RBFSampler`` multiplies standard normal frequencies by
    ``sqrt(2 * gamma)``, so its features approximate ``exp(-gamma * ||u - u'||**2)``. The
    choice ``gamma = 1 / s**2`` therefore gives the kernel ``exp(-||u - u'||**2 / s**2)``.

    With the weights normalized to sum one, the fit minimizes
    ``lambda / 2 * ||beta||**2 + sum(w * max(0, |y - z @ beta - b| - epsilon))``.
    Dividing by ``lambda`` gives the LinearSVR objective with ``C = 1 / (lambda * n)``
    and the per-row weights ``n * w``, whose mean is one. Equal weights give the
    unweighted fit. A common positive weight factor therefore does not change the fit.
    The epsilon-insensitive loss ignores residuals inside ``+-epsilon``,
    so the fit is a support-vector regression.

    LinearSVR penalizes its intercept like a weight, whereas the objective above does not
    penalize the bias ``b``. The class therefore subtracts the training median of ``y`` before
    the fit and adds it back to the predictions. The penalized intercept then carries
    only the remaining offset. The fixed seed gives equal fits for equal data.
    """

    _parameter_names = (
        "kernel_scale",
        "n_components",
        "regularization",
        "epsilon",
        "max_iter",
        "random_state",
    )

    def __init__(
        self,
        kernel_scale: float = 1.0,
        n_components: int | None = None,
        regularization: float | None = None,
        epsilon: float | None = None,
        max_iter: int = 1000,
        random_state: int = 0,
    ) -> None:
        """Configure the random-feature kernel regressor without fitting it.

        Parameters
        ----------
        kernel_scale : float, default=1.0
            Positive Gaussian-kernel length scale; validated during fit.
        n_components : int or None, default=None
            Positive random-feature count, or the fit's data-dependent default.
        regularization : float or None, default=None
            Positive penalty strength, or 1 / n retained rows during fit.
        epsilon : float or None, default=None
            Nonnegative insensitive-loss width, or response interquartile range / 13.49.
        max_iter : int, default=1000
            Iteration cap forwarded to the linear support-vector regressor.
        random_state : int, default=0
            Seed for random features and the linear solver.

        Returns
        -------
        None
            No return value. The method stores settings unchanged for cloning. Only fit
            creates random features and fitted coefficients.
        """
        self.kernel_scale = kernel_scale
        self.n_components = n_components
        self.regularization = regularization
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        sample_weight: FloatArray | None = None,
    ) -> Self:
        """Standardize, draw the random features, and fit the epsilon-insensitive linear model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite training designs in design units.
        measures : ndarray of shape (n_samples,)
            Scalar training target.
        sample_weight : ndarray of shape (n_samples,), optional
            Nonnegative finite observation weights with a positive entry. None gives
            equal weights. Rows with zero weight do not enter the fit.

        Returns
        -------
        Self
            This fitted estimator.

        Raises
        ------
        ValueError
            If a setting or a weight lies outside its stated domain.
        """

        from sklearn.kernel_approximation import RBFSampler
        from sklearn.svm import LinearSVR

        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures").reshape(-1)
        svr_weights: FloatArray | None = None
        if sample_weight is None:
            probability = np.full(x.shape[0], 1.0 / x.shape[0])
        else:
            weights = _real_numeric_array(sample_weight, "sample_weight").reshape(-1)
            if (
                weights.shape != y.shape
                or np.any(~np.isfinite(weights))
                or np.any(weights < 0)
                or not np.any(weights > 0)
            ):
                raise ValueError("sample_weight must be aligned, finite, nonnegative, and nonzero")
            # Step 1: remove zero-weight rows and normalize the weights to sum one.
            retained = weights > 0
            x, y, weights = x[retained], y[retained], weights[retained]
            probability = weights / np.sum(weights)
            svr_weights = probability * x.shape[0]
        n_samples, n_dimensions = x.shape
        # Step 2: weighted standardization of the design columns.
        center, scale = _weighted_standardization(x, probability)
        standardized = (x - center) / scale
        if not np.isfinite(self.kernel_scale) or self.kernel_scale <= 0:
            raise ValueError("kernel_scale must be positive and finite")
        components = (
            2 ** ceil(min(log2(max(n_dimensions, 1)) + 5, 15))
            if self.n_components is None
            else self.n_components
        )
        regularization = 1.0 / n_samples if self.regularization is None else self.regularization
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be positive and finite")
        if self.epsilon is None:
            spread = _interquartile_range(y)
            epsilon = spread / 13.49 if spread > 0.0 else 0.1
        else:
            epsilon = float(self.epsilon)
        sampler = RBFSampler(
            gamma=1.0 / self.kernel_scale**2,
            n_components=int(components),
            random_state=self.random_state,
        )
        features = sampler.fit_transform(standardized)
        offset = float(np.median(y))
        svr = LinearSVR(
            epsilon=epsilon,
            C=1.0 / (regularization * n_samples),
            loss="epsilon_insensitive",
            dual=True,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        svr.fit(features, y - offset, sample_weight=svr_weights)
        self.n_components_ = int(components)
        self.regularization_ = float(regularization)
        self.epsilon_ = float(epsilon)
        self.center_ = center
        self.scale_ = scale
        self.offset_ = offset
        self.sampler_ = sampler
        self.svr_ = svr
        return self

    def predict(self, design_samples: FloatArray) -> FloatArray:
        """Predict with the fitted random-feature model.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs in design units; the fitted standardization is applied.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted scalar target for each design.

        Raises
        ------
        RuntimeError
            If the estimator has not been fitted.

        Notes
        -----
        The method runs three steps. It standardizes all query rows at once. Then, for each
        block of standardized rows, it maps the block to the random features and applies
        the linear model. The prediction of a row does not depend on the other rows. A
        block holds at most 64 MiB of features (``8 * D`` bytes per row; at least one row),
        so the feature workspace does not grow with the query count. The standardized rows
        and the predictions still grow with the query count. With the default ``D`` of at
        most 32768, a block holds at least 256 rows. A matrix-vector product can round
        differently for another row count, so a prediction can change in its last bits
        with the batch size.
        """

        svr = getattr(self, "svr_", None)
        if svr is None:
            raise RuntimeError("the kernel estimator has not been fitted")
        x = _real_numeric_array(design_samples, "design_samples")
        standardized = (x - self.center_) / self.scale_
        block_rows = max(1, _RANDOM_FEATURE_BLOCK_BYTES // (8 * self.n_components_))
        prediction = np.empty(standardized.shape[0], dtype=np.float64)
        # An empty query still reaches the feature map, which rejects it as before.
        for start in range(0, max(standardized.shape[0], 1), block_rows):
            stop = min(start + block_rows, standardized.shape[0])
            features = self.sampler_.transform(standardized[start:stop])
            prediction[start:stop] = svr.predict(features)
        return prediction + self.offset_


class _IntegerLogUniform:
    """Draw integers whose logarithms are about uniform, for randomized search.

    Parameters
    ----------
    low, high : int
        Inclusive positive integer bounds with ``low <= high``.

    Notes
    -----
    The sampler draws ``v`` log-uniformly from ``[low, high + 1)`` and returns
    ``floor(v)``. Integer ``k`` then has the probability
    ``log((k + 1) / k) / log((high + 1) / low)``.
    """

    def __init__(self, low: int, high: int) -> None:
        """Configure the inclusive integer log-uniform sampling bounds.

        Parameters
        ----------
        low, high : int
            Inclusive positive integer bounds with low <= high.

        Returns
        -------
        None
            No return value. The method stores bounds unchanged. Sampling later draws a
            continuous log-uniform value on [low, high + 1), then floors it to an integer.
        """
        self.low = low
        self.high = high

    def rvs(
        self,
        size: int | None = None,
        random_state: np.random.RandomState | np.random.Generator | int | None = None,
    ) -> int | IntArray:
        """Draw one integer, or ``size`` integers.

        Parameters
        ----------
        size : int or None, default=None
            Number of draws. None draws one integer.
        random_state : numpy.random.RandomState, Generator, int, or None, default=None
            Random source.

        Returns
        -------
        int or ndarray of int
            Integers in ``[low, high]``.
        """

        from scipy.stats import loguniform

        values = loguniform(self.low, self.high + 1).rvs(size=size, random_state=random_state)
        integers = np.minimum(np.floor(values), self.high).astype(np.int64)
        return int(integers) if size is None else integers


class _LayerSizesDistribution:
    """Draw hidden-layer size tuples for the automatic network search.

    Parameters
    ----------
    maximum_layers : int, default=3
        Largest layer count. The search draws 1 to ``maximum_layers`` layers.
    maximum_size : int, default=300
        Largest layer size. The search draws each size from 1 to ``maximum_size``.

    Notes
    -----
    The layer count is uniform on ``1, ..., maximum_layers``. Each layer size is an
    integer log-uniform draw on ``1, ..., maximum_size``.
    """

    def __init__(self, maximum_layers: int = 3, maximum_size: int = 300) -> None:
        """Configure the distribution of hidden-layer count and sizes.

        Parameters
        ----------
        maximum_layers : int, default=3
            Positive upper bound on the uniformly sampled hidden-layer count.
        maximum_size : int, default=300
            Positive upper bound on each log-uniformly sampled layer size.

        Returns
        -------
        None
            No return value. The method stores distribution bounds. It draws no samples
            and changes no random source.
        """
        self.maximum_layers = maximum_layers
        self.maximum_size = maximum_size

    def rvs(
        self,
        size: int | None = None,
        random_state: np.random.RandomState | np.random.Generator | int | None = None,
    ) -> tuple[int, ...]:
        """Draw one tuple of hidden-layer sizes.

        Parameters
        ----------
        size : None, default=None
            Only one draw is supported.
        random_state : numpy.random.RandomState, int, or None, default=None
            Random source.

        Returns
        -------
        tuple of int
            One positive size per hidden layer.

        Raises
        ------
        ValueError
            If ``size`` is not None.
        """

        from sklearn.utils import check_random_state

        if size is not None:
            raise ValueError("hidden-layer sizes support one draw at a time")
        generator = check_random_state(random_state)
        layers = int(generator.randint(1, self.maximum_layers + 1))
        sizes = _IntegerLogUniform(1, self.maximum_size)
        return tuple(int(sizes.rvs(random_state=generator)) for _ in range(layers))


type _LearnerFamily = Literal["tree", "ensemble", "kernel", "network", "svm"]


def _automatic_parameter_space(
    family: _LearnerFamily,
    design_samples: FloatArray,
    measures: FloatArray,
) -> dict[str, Sequence[object] | SupportsRandomVariates]:
    """Return the automatic (``"auto"``) hyperparameter set of a learner family.

    Parameters
    ----------
    family : {"tree", "ensemble", "kernel", "network", "svm"}
        Learner family of the factory.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Training designs of the fit.
    measures : ndarray of shape (n_samples,)
        Training responses of the fit.

    Returns
    -------
    dict
        Distributions keyed by bare scikit-learn parameter names.

    Raises
    ------
    ValueError
        If ``family`` is unknown.

    Notes
    -----
    The ranges are wide defaults. Each spans several orders of magnitude, and the
    regularization and loss ranges scale with the training data. ``n`` is the training
    row count and ``r = iqr(y) / 1.349`` estimates the response standard deviation
    (``r = 1 / 1.349`` when the interquartile range is zero). For normal data, the
    interquartile range is 1.349 standard deviations. Every continuous range is
    log-uniform.

    * tree: ``min_samples_leaf``, integer on ``[1, max(2, floor(n / 2))]``.
    * ensemble: ``n_estimators``, integer on ``[10, 500]``, and ``min_samples_leaf``.
    * kernel: ``kernel_scale`` on ``[1e-3, 1e3]``, ``regularization`` on
      ``[1e-3, 1e3] / n``, and ``epsilon`` on ``[1e-3, 1e2] * r``.
    * network: ``hidden_layer_sizes`` (1 to 3 layers of 1 to 300 units), ``alpha`` on
      ``[1e-5, 1e5]``, and ``activation`` among relu, tanh, logistic, and identity.
    * svm: ``C`` on ``[1e-3, 1e3]``, ``gamma`` on ``[1e-6, 1e6]``, and ``epsilon`` on
      ``[1e-3, 1e2] * r``. The ``gamma`` range equals ``1 / s**2`` for a kernel scale
      ``s`` on ``[1e-3, 1e3]``, the ``kernel_scale`` range of the kernel learner.

    scikit-learn divides the network penalty by the row count,
    ``alpha / (2 n) * ||W||**2``. The ``alpha`` range ``[1e-5, 1e5]`` is therefore the
    per-row penalty range ``[1e-5, 1e5] / n``.

    The kernel learner and the network and SVM pipelines always standardize the designs,
    so standardization is not a search choice.
    """

    from scipy.stats import loguniform

    rows = design_samples.shape[0]
    leaf_limit = max(2, rows // 2)
    spread = _interquartile_range(measures)
    response_scale = (spread if spread > 0.0 else 1.0) / 1.349
    if family == "tree":
        return {"min_samples_leaf": _IntegerLogUniform(1, leaf_limit)}
    if family == "ensemble":
        return {
            "n_estimators": _IntegerLogUniform(10, 500),
            "min_samples_leaf": _IntegerLogUniform(1, leaf_limit),
        }
    if family == "kernel":
        return {
            "kernel_scale": loguniform(1e-3, 1e3),
            "regularization": loguniform(1e-3 / rows, 1e3 / rows),
            "epsilon": loguniform(1e-3 * response_scale, 1e2 * response_scale),
        }
    if family == "network":
        return {
            "hidden_layer_sizes": _LayerSizesDistribution(3, 300),
            "alpha": loguniform(1e-5, 1e5),
            "activation": ["relu", "tanh", "logistic", "identity"],
        }
    if family == "svm":
        return {
            "C": loguniform(1e-3, 1e3),
            "gamma": loguniform(1e-6, 1e6),
            "epsilon": loguniform(1e-3 * response_scale, 1e2 * response_scale),
        }
    raise ValueError(f"unknown learner family {family!r}")


class _AutoSearchRegressor(_DeferredRegressor):
    """Tune an estimator over its automatic hyperparameter set when it is fitted.

    Parameters
    ----------
    estimator : object
        Unfitted scikit-learn regressor or pipeline.
    family : {"tree", "ensemble", "kernel", "network", "svm"}
        Learner family that selects the parameter space.
    search_options : mapping or None, default=None
        Options forwarded to ``RandomizedSearchCV``. They override the defaults
        ``n_iter=50``, ``cv=5``, ``random_state=0``, ``error_score="raise"``, and
        ``scoring="neg_mean_squared_error"``.

    Attributes
    ----------
    search_ : object
        Fitted ``RandomizedSearchCV``.
    best_estimator_, best_params_, best_score_, cv_results_ : object
        The corresponding search results.

    Notes
    -----
    The ranges depend on the training data (row count and response spread), so the
    class builds the space from the rows of each fit. The default score is the
    cross-validated mean squared error.

    Randomized search draws 50 candidates and scores each with 5-fold cross-validation.
    For a fixed budget, random candidates cover the few influential parameters of a
    learner better than a grid does (Bergstra and Bengio, 2012).
    """

    _parameter_names = ("estimator", "family", "search_options")

    def __init__(
        self,
        estimator: object,
        family: _LearnerFamily,
        search_options: Mapping[str, object] | None = None,
    ) -> None:
        """Configure a data-dependent hyperparameter search without running it.

        Parameters
        ----------
        estimator : object
            Unfitted scikit-learn-compatible regressor or pipeline to clone during fit.
        family : {"tree", "ensemble", "kernel", "network", "svm"}
            Family whose automatic parameter ranges depend on the training data.
        search_options : Mapping[str, object] or None, default=None
            Optional RandomizedSearchCV overrides. None selects the documented search
            defaults; the score defaults to negative mean squared error.

        Returns
        -------
        None
            No return value. The method stores constructor settings unchanged for
            cloning. Search and refitting run only when fit receives training data.
        """
        self.estimator = estimator
        self.family = family
        self.search_options = search_options

    def fit(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        **fit_parameters: object,
    ) -> Self:
        """Build the data-dependent space, run the search, and refit the best setting.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Training designs.
        measures : ndarray of shape (n_samples,)
            Scalar training target.
        **fit_parameters : object
            Fit keywords for the estimator, such as routed observation weights.

        Returns
        -------
        Self
            This fitted estimator.

        Raises
        ------
        ValueError
            If the search configuration is invalid or a candidate fit fails.
        """

        x = _real_numeric_array(design_samples, "design_samples")
        y = _real_numeric_array(measures, "measures").reshape(-1)
        options: dict[str, object] = {"scoring": "neg_mean_squared_error"}
        options.update(self.search_options or {})
        search = _search_estimator(
            self.estimator, _automatic_parameter_space(self.family, x, y), "random", options
        )
        search.fit(x, y, **fit_parameters)
        self.search_ = search
        self.best_estimator_ = search.best_estimator_
        self.best_params_ = search.best_params_
        self.best_score_ = search.best_score_
        self.cv_results_ = search.cv_results_
        return self

    def predict(self, design_samples: FloatArray) -> FloatArray:
        """Predict with the refitted best setting.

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

        search = getattr(self, "search_", None)
        if search is None:
            raise RuntimeError("the search estimator has not been fitted")
        return np.asarray(search.predict(design_samples), dtype=np.float64)


@dataclass(slots=True)
class SklearnRegressorSurrogate:
    """Wrap one cloned scikit-learn regressor per output measure.

    Python only: this adapter wraps scikit-learn. DesignOptRs fills this role with its native
    regression learners of ``designopt-surrogate``, for example ``RegressionTreeSurrogate`` and
    ``NeuralNetworkSurrogate``, and has no counterpart.

    Parameters
    ----------
    estimator : scikit-learn regressor
        Unfitted template estimator, pipeline, or search wrapper. Each fit clones it
        once per output.
    search_interval : int or None, default=1
        Number of :meth:`update` calls per hyperparameter search of a search wrapper.
        1 searches again at every update, as :meth:`fit` does. An integer ``k > 1``
        searches at every ``k``-th update. None searches in no update. An update without
        a search refits a clone of each output's ``best_estimator_`` from the last search
        on the combined rows: one estimator fit per output instead of about 251 with the
        default randomized search. The option applies only when every fitted model
        exposes ``best_estimator_``; another estimator is refitted from the template at
        every update. :meth:`fit` always searches. Tradeoff: the reused hyperparameters
        belong to the earlier rows, and the automatic ranges depend on the row count and
        the response spread, so a new search can choose better settings. Predictions and
        the designs that a learning loop selects can then change. The option reaches
        trainers that call :meth:`update`, such as ``train_top_down`` and
        ``train_bayesian_uncertainty``, but not ``train_active``, which fits a new model
        in every round.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training data, one row per sample. None before fitting.
    accepted_rows : ndarray of int64 or None
        Ascending zero-based indices of the input rows that the last fit or update kept,
        because every design and measure value of the row is finite. After :meth:`fit`,
        they index the rows passed to it. After :meth:`update` of a fitted model, they
        index ``[previous design_samples; new rows as passed]``, so the previous rows are
        ``0 .. n_previous - 1``. None before the first successful fit. A failed fit or
        update keeps the previous value.
    discarded_rows : int or None
        Number of input rows of the last fit or update that held a NaN or infinite value.
        The discarded indices are the complement of ``accepted_rows`` in
        ``range(accepted_rows.size + discarded_rows)``. None before the first successful
        fit.
    fitted_models : tuple
        Fitted per-output estimators that predict.
    last_search_models : tuple
        Fitted per-output models of the last fit or searching update.
    search_rows : int
        Accepted training rows of the last fit or searching update. 0 before fitting.

    Raises
    ------
    ValueError
        If ``search_interval`` is not None or a positive integer.
    TypeError
        If ``search_interval`` has a non-integer type.

    Notes
    -----
    The class clones the configured estimator independently for each response column.
    It filters paired observations once and preserves fitting metadata through later
    updates.

    An estimator is an object with fitting and prediction methods. Cloning creates an
    unfitted copy of its settings.
    Metadata is additional fitting data or controls aligned with the observations.
    The wrapper translates estimator methods into the shared surrogate interface;
    this is an adapter.
    """

    estimator: Any
    search_interval: int | None = 1
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    accepted_rows: IntArray | None = field(default=None, init=False)
    discarded_rows: int | None = field(default=None, init=False)
    search_rows: int = field(default=0, init=False)
    _models: list[Any] = field(default_factory=list, init=False, repr=False)
    _searches: list[Any] = field(default_factory=list, init=False, repr=False)
    # Updates since the last search; search_interval reads it.
    _updates_since_search: int = field(default=0, init=False, repr=False)
    _sample_weight: FloatArray | None = field(default=None, init=False, repr=False)
    _fit_metadata: FitMetadataPolicy = field(
        default_factory=FitMetadataPolicy, init=False, repr=False
    )
    _uncertainty_support: tuple[bool, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the search interval.

        No call-time inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If ``search_interval`` is not None or a positive integer.
        TypeError
            If ``search_interval`` has a non-integer type.
        """
        if self.search_interval is not None:
            self.search_interval = validate_integer(
                self.search_interval, "search_interval", minimum=1
            )

    @property
    def fitted_models(self) -> tuple[Any, ...]:
        """Return fitted per-output estimators, including search diagnostics.

        No call-time inputs.

        Returns
        -------
        tuple
            Fitted estimator for each output measure, the one that predicts. Search
            wrappers expose their ``cv_results_`` and ``best_params_`` attributes here.
            After an update without a search (``search_interval``), the entries are the
            refitted best estimators; :attr:`last_search_models` keeps the search.
        """

        return tuple(self._models)

    @property
    def last_search_models(self) -> tuple[Any, ...]:
        """Return the fitted per-output models of the last fit or searching update.

        No call-time inputs.

        Returns
        -------
        tuple
            After a fit and after an update that searched, the entries equal
            :attr:`fitted_models`. After an update without a search, they are the search
            wrappers of the last search. Their ``cv_results_``, ``best_params_``, and
            ``best_score_`` then describe the :attr:`search_rows` earlier rows, not the
            current training rows.
        """

        return tuple(self._searches)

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
        self._fit_rows(design_samples, measures, sample_weight, fit_metadata, None)
        self._searches = list(self._models)
        self.search_rows = cast(FloatArray, self.design_samples).shape[0]
        self._updates_since_search = 0
        return self

    def _fit_rows(
        self,
        design_samples: FloatArray,
        measures: FloatArray,
        sample_weight: FloatArray | None,
        fit_metadata: FitMetadataPolicy | None,
        templates: Sequence[Any] | None,
    ) -> None:
        """Filter the rows and fit one clone per output.

        Parameters
        ----------
        design_samples, measures, sample_weight, fit_metadata
            Training data and options with the rules of :meth:`fit`.
        templates : sequence of estimators or None
            One fitted or unfitted estimator per output whose clone the method fits.
            None clones the configured ``estimator`` for every output.

        Returns
        -------
        None
            No return value. The fitted state is installed only after every output fit
            succeeds.

        Raises
        ------
        ValueError
            As stated in :meth:`fit`.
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
            estimator = clone(self.estimator if templates is None else templates[index])
            models.append(estimator.fit(x, y[:, index], **metadata.keywords(estimator, weights)))
        self._models = models
        self._sample_weight = None if weights is None else weights.copy()
        self._fit_metadata = metadata
        self._uncertainty_support = tuple(_supports_return_std(model) for model in self._models)
        self.design_samples = x.copy()
        self.measures = y.copy()
        self.accepted_rows, self.discarded_rows = _training_row_record(valid)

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

        By default (``search_interval=1``), the update refits the template on the combined
        rows, including its hyperparameter search. With ``search_interval=k``, only every
        ``k``-th update searches; None searches in no update. An update without a search
        refits a clone of each output's ``best_estimator_`` from the last search, when
        every fitted model has one. :attr:`last_search_models` and :attr:`search_rows`
        then keep the last search.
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
        combined_x = np.vstack((self.design_samples, x))
        combined_y = np.vstack((self.measures, y))
        combined_metadata = self._fit_metadata.appended(new_metadata)
        # The search runs at every search_interval-th update. Between searches, each output
        # refits the best configuration of the last search, when its model has one.
        updates = self._updates_since_search + 1
        interval = self.search_interval
        if (interval is None or updates < interval) and all(
            hasattr(model, "best_estimator_") for model in self._searches
        ):
            templates = [model.best_estimator_ for model in self._searches]
            self._fit_rows(combined_x, combined_y, combined_weights, combined_metadata, templates)
            self._updates_since_search = updates
            return self
        return self.fit(
            combined_x,
            combined_y,
            sample_weight=combined_weights,
            fit_metadata=combined_metadata,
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

        The method returns ``predict(design_samples, measure_index=measure_index)``.
        ``predict_measures`` calls this method, so zero selected outputs query no
        estimator.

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


def _search_estimator(
    estimator: object,
    parameter_space: ParameterSpace,
    method: Literal["grid", "random"],
    search_options: Mapping[str, object] | None,
) -> GridSearchCV | RandomizedSearchCV:
    """Build an unfitted cross-validated grid or randomized search object.

    Parameters
    ----------
    estimator : object
        Scikit-learn-compatible estimator or pipeline to tune.
    parameter_space : mapping
        Candidate sequences or distributions keyed by parameter name. Unambiguous bare
        names are resolved through nested pipeline parameters.
    method : {"grid", "random"}
        Exhaustive grid search or randomized search.
    search_options : mapping or None
        Options forwarded to ``GridSearchCV`` or ``RandomizedSearchCV``.

    Returns
    -------
    GridSearchCV or RandomizedSearchCV
        Unfitted search object with the defaults ``error_score="raise"`` and ``cv=5``,
        plus ``n_iter=50`` and ``random_state=0`` for randomized search.

    Raises
    ------
    ValueError
        If ``parameter_space`` is empty, a name does not identify exactly one estimator
        parameter, or ``method`` is neither ``"grid"`` nor ``"random"``.
    """

    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    if not parameter_space:
        raise ValueError("parameter_space must contain at least one parameter")
    available = cast(Any, estimator).get_params(deep=True)
    normalized: dict[str, Sequence[object] | SupportsRandomVariates] = {}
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
    options.setdefault("cv", 5)
    if parse_choice(method, ("grid", "random"), name="method") == "grid":
        return GridSearchCV(estimator, normalized, **options)
    options.setdefault("n_iter", 50)
    options.setdefault("random_state", 0)
    return RandomizedSearchCV(estimator, normalized, **options)


def hyperparameter_search_surrogate(
    estimator: object,
    parameter_space: ParameterSpace,
    *,
    method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    search_interval: int | None = 1,
) -> SklearnRegressorSurrogate:
    """Wrap an estimator in cross-validated grid or randomized model search.

    Python only: this adapter wraps scikit-learn. DesignOptRs fills this role with its native
    hyperparameter search, ``RegressionFactorySurrogate`` of ``designopt-surrogate``, and has no
    counterpart.

    Bare parameter names are accepted when they identify one unique nested
    pipeline parameter, so ``{"C": [...]}`` works for the standardized
    support-vector factory without exposing scikit-learn's generated step name.
    Search diagnostics remain available on each entry of
    :attr:`SklearnRegressorSurrogate.fitted_models` through ``cv_results_`` and
    ``best_params_``.

    Parameters
    ----------
    estimator : object
        Scikit-learn-compatible estimator or pipeline to tune.
    parameter_space : mapping of str to sequence or distribution
        Candidate values keyed by estimator parameter name. A value is a sequence of
        candidates or, for randomized search, a distribution with an ``rvs`` method,
        such as ``scipy.stats.loguniform(1e-3, 1e3)``. Unambiguous bare names are
        resolved through nested pipeline parameters.
    method : {"grid", "random"}, default="random"
        Exhaustive grid search or randomized search strategy.
    search_options : mapping, optional
        Options forwarded to ``GridSearchCV`` or ``RandomizedSearchCV``.
        Both searches supply ``error_score="raise"`` and ``cv=5`` unless overridden.
        Random search also supplies ``n_iter=50`` and ``random_state=0`` unless overridden.
    search_interval : int or None, default=1
        Number of ``update`` calls per search; see
        :attr:`SklearnRegressorSurrogate.search_interval`. None searches in no update and
        refits the last best configuration instead. The default searches at every update.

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
    The search compares candidate parameter settings on held-out folds. Grid search
    checks every configured combination. Randomized search samples configured settings.
    The function clones the search wrapper separately for each response output.

    Random search tries 50 configurations per output with 5 folds by default. Each
    output therefore needs about ``50 * 5 + 1 = 251`` estimator fits. Decrease
    ``n_iter`` through ``search_options`` to reduce the cost at the risk of a worse
    selection. Increase it to explore more configurations. Neither guarantees a better
    fit or an exhaustive search. The zero random seed reproduces configuration choices
    for the same inputs.
    ``search_options={"n_jobs": k}`` reaches the scikit-learn search unchanged, which then
    fits its candidates in ``k`` processes. ``search_interval`` skips the search in
    updates between searches.

    scikit-learn's own default ``error_score=nan`` records a failed candidate fit as a
    warning and keeps searching. The search then returns a fitted model even when a
    configured setting is invalid. Raising makes an invalid configuration visible.
    Pass ``error_score=numpy.nan`` in ``search_options`` to skip failing settings
    instead.

    Hyperparameters are estimator settings chosen before fitting, such as penalty
    strengths.
    A pipeline applies processing steps before its estimator. A validation fold is
    withheld from fitting to assess each setting.
    A mapping stores parameter names as keys and candidate values as values.
    """

    return SklearnRegressorSurrogate(
        _search_estimator(estimator, parameter_space, method, search_options), search_interval
    )


def _surrogate_with_optional_search(
    estimator: object,
    family: _LearnerFamily,
    parameter_space: ParameterSpace | Literal["auto"] | None,
    search_method: Literal["grid", "random"],
    search_options: Mapping[str, object] | None,
    search_interval: int | None,
) -> SklearnRegressorSurrogate:
    """Return a direct estimator adapter or its cross-validated search wrapper.

    Parameters
    ----------
    estimator : object
        Unfitted scikit-learn estimator or pipeline.
    family : {"tree", "ensemble", "kernel", "network", "svm"}
        Learner family that selects the ``"auto"`` space.
    parameter_space : mapping, "auto", or None
        Search candidates. ``"auto"`` uses the automatic set of ``family``;
        see :func:`_automatic_parameter_space`. None disables the search.
    search_method : {"grid", "random"}
        Search strategy used with ``parameter_space``. ``"auto"`` requires
        ``"random"``, because its ranges are continuous distributions.
    search_options : mapping or None
        Options for the search object.
    search_interval : int or None
        Updates per search of the adapter; see
        :attr:`SklearnRegressorSurrogate.search_interval`.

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
        return SklearnRegressorSurrogate(estimator, search_interval)
    search_method = parse_choice(search_method, ("grid", "random"), name="search_method")
    if isinstance(parameter_space, str):
        parse_choice(parameter_space, ("auto",), name="parameter_space")
        if search_method != "random":
            raise ValueError("parameter_space='auto' requires search_method='random'")
        return SklearnRegressorSurrogate(
            _AutoSearchRegressor(estimator, family, search_options), search_interval
        )
    return hyperparameter_search_surrogate(
        estimator,
        parameter_space,
        method=search_method,
        search_options=search_options,
        search_interval=search_interval,
    )


def regression_tree_surrogate(
    *,
    parameter_space: ParameterSpace | Literal["auto"] | None = "auto",
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    search_interval: int | None = 1,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a scikit-learn decision-tree regression surrogate.

    DesignOptRs uses a native algorithm in this role: the weighted squared-error regression tree
    ``RegressionTreeSurrogate`` of ``designopt-surrogate``. Its ``RegressionFactorySurrogate``
    tunes this tree as the ``Tree`` family.

    Parameters
    ----------
    parameter_space : mapping, "auto", or None, default="auto"
        Hyperparameter search space. ``"auto"`` searches ``min_samples_leaf``, integer log-uniform
        on ``[1, max(2, floor(n / 2))]`` for ``n`` training rows. A mapping gives explicit
        candidates or distributions. None fits the estimator once without search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``. ``"auto"``
        requires ``"random"``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults ``n_iter=50``, ``cv=5``, ``random_state=0``, and
        ``error_score="raise"``; ``"auto"`` also sets
        ``scoring="neg_mean_squared_error"``.
    search_interval : int or None, default=1
        Number of ``update`` calls per search; see
        :attr:`SklearnRegressorSurrogate.search_interval`. None searches in no update and
        refits the last best configuration instead. The default searches at every update.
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
    The default search runs 50 randomized configurations, each scored by 5-fold
    cross-validated mean squared error, plus one refit. This is about 251 tree fits per
    output for every fit and update. ``parameter_space=None`` gives one cheaper untuned
    fit.
    """

    from sklearn.tree import DecisionTreeRegressor

    return _surrogate_with_optional_search(
        DecisionTreeRegressor(**cast(dict[str, Any], estimator_options)),
        "tree",
        parameter_space,
        search_method,
        search_options,
        search_interval,
    )


def ensemble_tree_surrogate(
    *,
    parameter_space: ParameterSpace | Literal["auto"] | None = "auto",
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    search_interval: int | None = 1,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a random-forest ensemble regression surrogate.

    DesignOptRs uses a native algorithm in this role: the bootstrap average of weighted
    squared-error trees ``EnsembleTreeSurrogate`` of ``designopt-surrogate``. Its
    ``RegressionFactorySurrogate`` tunes this ensemble as the ``Ensemble`` family.

    Parameters
    ----------
    parameter_space : mapping, "auto", or None, default="auto"
        Hyperparameter search space. ``"auto"`` searches two parameters.
        ``n_estimators`` is integer log-uniform on ``[10, 500]``.
        ``min_samples_leaf`` is integer log-uniform on ``[1, max(2, floor(n / 2))]``.
        A mapping gives explicit candidates or distributions. None fits the estimator
        once without search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``. ``"auto"``
        requires ``"random"``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults ``n_iter=50``, ``cv=5``, ``random_state=0``, and
        ``error_score="raise"``; ``"auto"`` also sets
        ``scoring="neg_mean_squared_error"``.
    search_interval : int or None, default=1
        Number of ``update`` calls per search; see
        :attr:`SklearnRegressorSurrogate.search_interval`. None searches in no update and
        refits the last best configuration instead. The default searches at every update.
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
    More trees require more fitting and prediction work. They can reduce averaging variability,
    but do not guarantee lower error. The zero random seed reproduces choices for the same inputs.
    The default search runs 50 randomized configurations, each scored by 5-fold
    cross-validated mean squared error, plus one refit. This is about 251 forest fits
    per output for every fit and update. ``parameter_space=None`` gives one cheaper
    untuned fit.
    """

    from sklearn.ensemble import RandomForestRegressor

    options: dict[str, Any] = {"n_estimators": 100, "random_state": 0, **estimator_options}
    return _surrogate_with_optional_search(
        RandomForestRegressor(**options),
        "ensemble",
        parameter_space,
        search_method,
        search_options,
        search_interval,
    )


def kernel_surrogate(
    *,
    parameter_space: ParameterSpace | Literal["auto"] | None = "auto",
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    search_interval: int | None = 1,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a standardized random-feature kernel surrogate.

    The learner standardizes the designs, maps them to random Fourier features of a
    Gaussian kernel, and fits a linear epsilon-insensitive support-vector regression
    (SVR).

    DesignOptRs uses a native algorithm in this role: Gaussian random Fourier features with a
    native epsilon-insensitive linear regression, ``RandomFeatureKernelSurrogate`` of
    ``designopt-surrogate``. Its ``RegressionFactorySurrogate`` tunes this learner as the
    ``Kernel`` family.

    Parameters
    ----------
    parameter_space : mapping, "auto", or None, default="auto"
        Hyperparameter search space. ``"auto"`` searches the automatic set:

        - ``kernel_scale`` log-uniform on ``[1e-3, 1e3]``;
        - ``regularization`` log-uniform on ``[1e-3, 1e3] / n``;
        - ``epsilon`` log-uniform on ``[1e-3, 1e2] * iqr(y) / 1.349``.

        A mapping gives explicit candidates or distributions. None fits the estimator
        once without search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``. ``"auto"``
        requires ``"random"``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults ``n_iter=50``, ``cv=5``, ``random_state=0``, and
        ``error_score="raise"``; ``"auto"`` also sets
        ``scoring="neg_mean_squared_error"``.
    search_interval : int or None, default=1
        Number of ``update`` calls per search; see
        :attr:`SklearnRegressorSurrogate.search_interval`. None searches in no update and
        refits the last best configuration instead. The default searches at every update.
    **estimator_options : object
        Options of the kernel learner:

        - ``kernel_scale`` (default 1);
        - ``n_components`` (default ``2**ceil(min(log2(n_dimensions) + 5, 15))``);
        - ``regularization`` (default ``1 / n``);
        - ``epsilon`` (default ``iqr(y) / 13.49``);
        - ``max_iter`` (default 1000);
        - ``random_state`` (default 0).

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted standardized random-feature kernel adapter. Each entry of
        ``fitted_models`` is the fitted learner, or its search wrapper.

    Raises
    ------
    ValueError
        If a supplied search configuration is invalid; see
        :func:`hyperparameter_search_surrogate`.
    TypeError
        If an estimator option is not a kernel-learner option.

    Notes
    -----
    A kernel compares designs as if mapped to transformed input coordinates, called a feature space.
    The Gaussian kernel ``exp(-||u - u'||**2 / kernel_scale**2)`` of the standardized designs ``u``
    gives higher similarity to nearby designs. The scikit-learn ``gamma`` is ``1 /
    kernel_scale**2``. Random Fourier features approximate that feature space with ``n_components``
    explicit columns, so a linear model on them is an approximate kernel model (Rahimi and Recht,
    2007). The fit then costs about ``O(n * n_components)`` instead of the ``O(n**3)`` of an exact
    kernel solve. The approximation error decreases with ``n_components``; the features use a fixed
    seed. The epsilon-insensitive loss ignores residuals inside ``+-epsilon``. Standardization
    subtracts the weighted training-column means and divides by the weighted sample standard
    deviations. Zero-weight rows do not enter the fit, and a common weight factor does not change
    it.

    The default search runs 50 randomized configurations per output, each scored by
    5-fold cross-validated mean squared error, plus one refit. ``parameter_space=None``
    gives one cheaper untuned fit.

    For exact kernel ridge regression, which is more accurate on small data, wrap the
    scikit-learn estimator directly:
    ``SklearnRegressorSurrogate(make_pipeline(StandardScaler(),
    KernelRidge(kernel="rbf", alpha=1e-3, gamma=1.0)))``.
    """

    learner = _RandomFeatureKernelRegressor(**cast(dict[str, Any], estimator_options))
    return _surrogate_with_optional_search(
        learner,
        "kernel",
        parameter_space,
        search_method,
        search_options,
        search_interval,
    )


def svm_regression_surrogate(
    *,
    parameter_space: ParameterSpace | Literal["auto"] | None = "auto",
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    search_interval: int | None = 1,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a standardized support-vector regression surrogate.

    DesignOptRs uses a native algorithm in this role: sequential minimal optimization of the
    epsilon-insensitive dual, ``SupportVectorSurrogate`` of ``designopt-surrogate``. Its
    ``RegressionFactorySurrogate`` tunes this learner as the ``Svm`` family.

    Parameters
    ----------
    parameter_space : mapping, "auto", or None, default="auto"
        Hyperparameter search space. ``"auto"`` searches the automatic set:

        - ``C`` log-uniform on ``[1e-3, 1e3]``;
        - ``gamma`` log-uniform on ``[1e-6, 1e6]`` (``1 / s**2`` for a kernel scale ``s``
          on ``[1e-3, 1e3]``);
        - ``epsilon`` log-uniform on ``[1e-3, 1e2] * iqr(y) / 1.349``.

        A mapping gives explicit candidates or distributions. None fits the estimator
        once without search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``. ``"auto"``
        requires ``"random"``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults ``n_iter=50``, ``cv=5``, ``random_state=0``, and
        ``error_score="raise"``; ``"auto"`` also sets
        ``scoring="neg_mean_squared_error"``.
    search_interval : int or None, default=1
        Number of ``update`` calls per search; see
        :attr:`SklearnRegressorSurrogate.search_interval`. None searches in no update and
        refits the last best configuration instead. The default searches at every update.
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
    The default search runs 50 randomized configurations, each scored by 5-fold
    cross-validated mean squared error, plus one refit. This is about 251 SVR fits per
    output for every fit and update. ``parameter_space=None`` gives one cheaper untuned
    fit.
    """

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    options: dict[str, Any] = {"kernel": "rbf", **estimator_options}
    return _surrogate_with_optional_search(
        make_pipeline(StandardScaler(), SVR(**options)),
        "svm",
        parameter_space,
        search_method,
        search_options,
        search_interval,
    )


def neural_network_surrogate(
    *,
    parameter_space: ParameterSpace | Literal["auto"] | None = "auto",
    search_method: Literal["grid", "random"] = "random",
    search_options: Mapping[str, object] | None = None,
    search_interval: int | None = 1,
    **estimator_options: object,
) -> SklearnRegressorSurrogate:
    """Create a standardized multilayer-perceptron regression surrogate.

    DesignOptRs uses a native algorithm in this role: a network trained by native
    limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates, ``NeuralNetworkSurrogate``
    of ``designopt-surrogate``. Its ``RegressionFactorySurrogate`` tunes this network as the
    ``Network`` family.

    Parameters
    ----------
    parameter_space : mapping, "auto", or None, default="auto"
        Hyperparameter search space. ``"auto"`` searches the automatic set:

        - ``hidden_layer_sizes`` with 1 to 3 layers of 1 to 300 units (integer
          log-uniform sizes);
        - ``alpha`` log-uniform on ``[1e-5, 1e5]``, a per-row penalty on
          ``[1e-5, 1e5] / n``;
        - ``activation`` among ``"relu"``, ``"tanh"``, ``"logistic"``, and
          ``"identity"``.

        A mapping gives explicit candidates or distributions. None fits the estimator
        once without search.
    search_method : {"grid", "random"}, default="random"
        Cross-validation search strategy used with ``parameter_space``. ``"auto"``
        requires ``"random"``.
    search_options : mapping, optional
        Options forwarded to the selected scikit-learn search object. They override the
        defaults ``n_iter=50``, ``cv=5``, ``random_state=0``, and
        ``error_score="raise"``; ``"auto"`` also sets
        ``scoring="neg_mean_squared_error"``.
    search_interval : int or None, default=1
        Number of ``update`` calls per search; see
        :attr:`SklearnRegressorSurrogate.search_interval`. None searches in no update and
        refits the last best configuration instead. The default searches at every update.
    **estimator_options : object
        Options forwarded to ``MLPRegressor``. Wrapper defaults are
        ``hidden_layer_sizes=(10,)``, ``activation="tanh"``, ``alpha=0.0``, ``solver="lbfgs"``,
        ``max_iter=1000``, and ``random_state=0``. Supplied options override these defaults.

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
    The default network has one hidden layer with 10 hyperbolic-tangent units, no L2 penalty, and
    at most 1000 limited-memory BFGS (L-BFGS) iterations. Inputs and outputs are standardized, so
    ``alpha`` acts in standardized output units. An untuned comparison on four smooth responses
    (1 to 8 variables, 20 to 200 rows) favored this base in 10 of 12 cases, often by a factor of
    3 to 10 in holdout error against ReLU units on raw outputs. Smooth units also suit the smooth
    objective that L-BFGS assumes. The scikit-learn defaults of 100 units, ReLU, and the stochastic
    Adam solver are not used.

    Tradeoff: the smaller full-batch fit costs less per candidate and has less capacity, and tuned
    results can move, because the automatic search overrides the width, ``alpha``, and activation
    but keeps this solver and this output standardization.

    Wider layers increase fitted capacity and work; a larger iteration cap permits more
    optimization.
    Neither change guarantees lower validation error. The cap alone does not establish convergence.
    The zero random seed reproduces initial random choices for the same inputs.
    The default search runs 50 randomized configurations, each scored by 5-fold
    cross-validated mean squared error, plus one refit. This is about 251 network fits
    per output for every fit and update. ``parameter_space=None`` gives one cheaper
    untuned fit.
    """

    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    options: dict[str, Any] = {
        "hidden_layer_sizes": (10,),
        "activation": "tanh",
        "alpha": 0.0,
        "solver": "lbfgs",
        "max_iter": 1_000,
        "random_state": 0,
    }
    options.update(estimator_options)
    return _surrogate_with_optional_search(
        TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(**options)),
            transformer=StandardScaler(),
        ),
        "network",
        parameter_space,
        search_method,
        search_options,
        search_interval,
    )


def stepwise_linear_surrogate(
    *,
    p_enter: float = 0.05,
    p_remove: float = 0.10,
    upper: Literal["linear", "interactions"] = "interactions",
    screening: Literal["refit", "projection"] = "refit",
) -> SklearnRegressorSurrogate:
    """Create a stepwise linear regression that selects terms by partial F-tests.

    The selection starts from the constant model and adds or removes one linear or
    pairwise-interaction term per step.

    Parameters
    ----------
    p_enter : float, default=0.05
        A candidate term can enter when its p-value is below ``p_enter``.
    p_remove : float, default=0.10
        An included term can leave when its p-value is above ``p_remove``.
        The thresholds must satisfy ``0 < p_enter < p_remove < 1``.
    upper : {"linear", "interactions"}, default="interactions"
        Largest candidate model: every linear term, plus every pairwise product
        ``x_i * x_j`` with ``"interactions"``.
    screening : {"refit", "projection"}, default="refit"
        ``"refit"`` scores each candidate by its own least-squares fit. ``"projection"``
        scores the candidates of a sweep from a QR factorization of the current model and
        refits only the chosen move, whose refit p-value decides the step. Tradeoff: the
        screened p-values differ by rounding, so a near tie can select another term; see
        :class:`_StepwiseLinearRegressor`.

    Returns
    -------
    SklearnRegressorSurrogate
        Unfitted stepwise-linear adapter. Each entry of ``fitted_models`` reports its
        ``selected_terms_``, ``term_names_``, ``coefficients_``, ``steps_``,
        ``least_squares_fits_``, and ``screening_projections_``.

    Raises
    ------
    ValueError
        If the thresholds, ``upper``, or ``screening`` lie outside their domains.

    Notes
    -----
    Steps:

    1. Start from the intercept.
    2. Add the candidate with the smallest partial F-test p-value while it is below
       ``p_enter``.
    3. Otherwise, remove the included term with the largest p-value while it is above
       ``p_remove``.
    4. Stop when no step applies.

    The hierarchy rule says that an interaction enters only after both of its linear
    terms, and a linear term leaves only after its interactions. Least squares runs on
    the raw design coordinates. See :class:`_StepwiseLinearRegressor` for the F-test.

    A term is one column of the linear model, such as ``x1`` or ``x1:x2``. A partial
    F-test asks whether adding a term reduces the residual sum of squares more than
    noise alone would. Its p-value is the probability of that reduction under noise.
    Each sweep fits one least-squares model per candidate term with ``"refit"``. With
    many candidates, ``"projection"`` replaces these fits by projections.
    """

    upper, screening = _validate_stepwise_options(p_enter, p_remove, upper, screening)
    return SklearnRegressorSurrogate(
        _StepwiseLinearRegressor(
            p_enter=p_enter, p_remove=p_remove, upper=upper, screening=screening
        )
    )
