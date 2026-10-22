"""Fit bounded Gaussian process models and select kernel and mean-basis families.

Return posterior means and latent or response standard deviations.
Covariance fitting uses training observations; prediction processes query rows in blocks.
This module depends on core arrays and shared model interfaces, independently of other model
families.

A Gaussian process models unknown responses using covariance between observed and
queried designs.
Covariance measures how two modeled responses vary together around their means.
A covariance kernel calculates that relationship from their design coordinates.
A mean basis supplies functions whose fitted combination describes the response trend.
Posterior predictions are conditioned on training observations. Latent uncertainty
excludes modeled observation noise.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, fields, replace
from itertools import product
from math import isqrt
from typing import Any, Literal, Self, cast

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from designopt.core.arrays import FloatArray, read_only_array
from designopt.core.validation import validate_integer
from designopt.surrogate.model_protocols import (
    FitFailureKind,
    MeasureSelection,
    Prediction,
    _column_mean_scale,
    _matrix,
    _measure_selection_indices,
    _OptimizerConvergenceError,
    _real_numeric_array,
    _training_matrices,
)
from designopt.surrogate.model_selection import ModelSelectionPolicy

GaussianKernelFunction = Callable[[FloatArray, FloatArray, FloatArray], FloatArray]
GaussianBasisFunction = Callable[[FloatArray], FloatArray]
GaussianKernelName = Literal[
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
]
GaussianBasisName = Literal["zero", "constant", "linear", "quadratic"]

# The documented native names, in the order of GaussianKernelName and GaussianBasisName.
_NATIVE_KERNEL_NAMES: tuple[GaussianKernelName, ...] = (
    "squared_exponential",
    "exponential",
    "matern32",
    "matern52",
    "rational_quadratic",
)
_NATIVE_BASIS_NAMES: tuple[GaussianBasisName, ...] = ("zero", "constant", "linear", "quadratic")

_SCIPY_MINIMIZE_METHODS = frozenset(
    {
        "nelder-mead",
        "powell",
        "cg",
        "bfgs",
        "newton-cg",
        "l-bfgs-b",
        "tnc",
        "cobyla",
        "cobyqa",
        "slsqp",
        "trust-constr",
        "dogleg",
        "trust-ncg",
        "trust-exact",
        "trust-krylov",
    }
)

# Prediction splits query rows into blocks whose pairwise temporaries use about 32 MiB.
# The block size is fixed, so it is not a limit and never refuses a query.
_PREDICTION_BLOCK_BYTES = 32 * 1024**2


class _OptimizerConfigurationError(ValueError):
    """Identify optimizer configuration defects that must never trigger fallback."""


class _GaussianProcessFittingError(RuntimeError):
    """Identify a recognized fitting failure when numerical recovery is disabled."""


def _log_scaled_squared_distances(
    left: FloatArray,
    right: FloatArray,
    length_scale: FloatArray,
    *,
    out: FloatArray,
) -> FloatArray:
    """Write logarithmic scaled squared distances without overflowing coordinates.

    Parameters
    ----------
    left, right : ndarray of shape (n_samples, n_dimensions)
        Finite coordinates paired across the two sample sets.
    length_scale : ndarray of shape (n_dimensions,)
        Positive finite correlation scales.
    out : ndarray of shape (n_left, n_right)
        Owned writable destination. Its previous values are replaced.

    Returns
    -------
    ndarray of shape (n_left, n_right)
        Natural logarithms of scaled squared distances. Coincident rows give
        negative infinity, which represents the logarithm of zero distance.

    Notes
    -----
    Subtract coordinates before dividing by tiny scales. If subtraction itself
    overflows, the finite coordinates have opposite signs. Their absolute
    difference is then their absolute-value sum, evaluated in logarithmic space.
    Add coordinate contributions with log-sum-exp. This computes the logarithm
    of a sum without storing distances outside the floating-point range.
    Reuse the destination and one pairwise coordinate buffer. One Boolean mask
    identifies overflowed differences. Coordinate log buffers have one sample axis.
    """
    out.fill(-np.inf)
    for coordinate, scale in enumerate(length_scale):
        with np.errstate(over="ignore", divide="ignore"):
            differences = np.subtract(left[:, None, coordinate], right[None, :, coordinate])
            overflowed = np.isinf(differences)
            np.abs(differences, out=differences)
            np.log(differences, out=differences)
            if np.any(overflowed):
                np.logaddexp(
                    np.log(np.abs(left[:, coordinate]))[:, None],
                    np.log(np.abs(right[:, coordinate]))[None, :],
                    out=differences,
                    where=overflowed,
                )
        differences -= np.log(scale)
        differences *= 2.0
        np.logaddexp(out, differences, out=out)
        del differences, overflowed
    return out


@dataclass(slots=True)
class GaussianProcessSurrogate:
    """Fit and predict multiple outputs with a NumPy and SciPy Gaussian process.

    The built-in model supports these settings:
    standardization, basis/mean choice, kernel choice, scalar or automatic-relevance
    length scales, noise, hyperparameter optimization, optimizer options, an observable
    fit-failure policy, and optional cross-validated search over discrete kernel and
    basis families.

    Memory and run-time cost. A fit with ``n`` training rows stores dense ``n``-by-``n``
    covariance arrays and their Cholesky factor, about ``8 * n**2`` bytes each, and the
    factorization takes on the order of ``n**3`` operations. Every likelihood
    evaluation of the hyperparameter optimization repeats this factorization.
    The library does not limit ``n``; choose the training size for the available memory.
    Prediction processes query rows in blocks whose pairwise temporaries use about
    32 MiB. The block size depends only on the training-row count and the kernel type.
    Another block size can change predictions in the last digits through linear-algebra
    rounding.

    Response uncertainty is the default. ``noise`` is observation-noise variance
    in the response coordinates used for fitting. Standardization makes these
    coordinates dimensionless; disabling it retains original response units.
    Explicit ``uncertainty_kind="latent"`` omits modeled observation noise.
    :meth:`predict_latent` gives that prediction; acquisitions call it.
    ``maximum_model_selection_fits`` (256) caps the product of kernel families, basis
    families, and scoring folds plus the final fit. Invalid pending configuration is
    rejected before refitting. ``model_selection_policy`` exposes grouped partitions,
    custom splitters, observation/output weights, and a scoped minimized scorer. The
    defaults use deterministic (reproducible for the same inputs) modulo folds and the
    raw, unweighted mean squared error (MSE). The policy's row metadata must match the
    accepted finite observations; configure a new policy when appending rows.

    Parameters
    ----------
    kernel : str or callable, default="squared_exponential"
        Covariance family: ``"squared_exponential"``, ``"exponential"``,
        ``"matern32"``, ``"matern52"``, or ``"rational_quadratic"``.
        The name must match exactly. Another spelling, such as
        ``"ardsquaredexponential"``, raises ``ValueError``.
        A callable receives ``kernel(left, right, length_scale)``.
        The design matrices have shapes ``(n_left, n_dimensions)`` and
        ``(n_right, n_dimensions)``. The positive scale vector has shape
        ``(n_dimensions,)``. Each design matrix stores one design per row.
        Return a finite real covariance matrix of shape ``(n_left, n_right)``.
        Its units are the variance units of the responses used for fitting.
        When standardization is enabled, both design matrices use standardized
        coordinates. Otherwise, they use original design coordinates.
        The covariance must be positive semidefinite on every design set.
        Finite entries, symmetry, and nonnegative diagonals alone do not establish
        this property. See Notes for its meaning. The model copies the returned matrix
        before it adds noise, so a cached or read-only result stays unchanged.
    basis : str or callable, default="constant"
        Mean-basis family. ``"zero"`` supplies no trend terms. ``"constant"``
        supplies an intercept. ``"linear"`` adds each design coordinate.
        ``"quadratic"`` also adds each coordinate's square, without cross products.
        The name must match exactly; other spellings such as ``"pureQuadratic"`` raise
        ``ValueError``.
        A callable receives ``basis(designs)`` in the kernel's design coordinates.
        Return a finite real matrix of shape ``(n_samples, n_basis_terms)``.
        A vector of shape ``(n_samples,)`` supplies one basis term.
        Use the same basis terms and column order during fitting and prediction.
    length_scale : float, sequence of float, or None, default=None
        Positive finite correlation scales in the design coordinates used for fitting.
        A scalar is repeated across coordinates. A vector must match the design width.
        None starts every coordinate at ``max(sqrt(n_dimensions), 1)``.
        Enabled optimization fits each coordinate's scale separately, including
        when their initial values are equal. When primary fitting succeeds, disabled
        optimization keeps these values. Recovery resets them; see ``fit_failure_action``.
    noise : float, default=1e-8
        Nonnegative finite initial observation-noise variance, shared across outputs.
        With standardization, this variance is dimensionless. Without standardization,
        the same numeric variance applies in each output's original squared units.
        Fitting starts at ``max(noise, 1e-12)``. Enabled optimization can change it.
        When primary fitting succeeds, disabled optimization retains that initial value.
        Recovery raises it to at least ``1e-8``; see ``fit_failure_action``.
    uncertainty_kind : {"response", "latent"}, default="response"
        Default prediction uncertainty. Response variance includes fitted observation
        noise. Latent variance describes the underlying modeled function without it.
    standardize : bool, default=True
        Center each design and response column using its accepted training mean.
        Divide by its population standard deviation; constant columns use a unit divisor.
        Kernel and basis callables receive these transformed designs.
        Predictions are converted back to original response units.
        False leaves design and response coordinates unchanged.
    optimize_hyperparameters : bool, str, or sequence of str, default=True
        True, ``"all"``, or ``"auto"`` optimizes length scales and noise.
        False, ``"none"``, or ``"off"`` disables continuous optimization.
        When primary fitting succeeds, disabled settings retain their initial values.
        Numerical recovery can replace them; see ``fit_failure_action``.
        A single name or sequence selects ``"length_scale"`` or ``"noise"``;
        ``"kernelscale"`` and ``"sigma"`` are their respective aliases.
        ``"sigma"`` selects noise variance, not standard deviation.
        Names ignore case, underscores, and hyphens. An empty sequence disables both.
        Other names raise ``ValueError``. This includes ``"basisfunction"`` and
        ``"kernelfunction"``, which are discrete choices: select them with
        ``basis_candidates`` and ``kernel_candidates``.
        One accepted training row disables continuous optimization.
    optimizer_method : str, default="L-BFGS-B"
        Method passed to :func:`scipy.optimize.minimize` for covariance optimization.
    optimizer_options : mapping, optional
        Method-specific options passed through the optimizer's ``options`` argument.
        An empty mapping retains SciPy defaults.
    optimizer_starts : int, default=5
        Positive number of covariance optimizations from different starting length
        scales. The first start uses the initial length scales. Further starts multiply
        them by 10**-0.5, 10**0.5, 10**-1, 10**1, and so on, within
        ``length_scale_bounds``. The fit keeps the converged result with the lowest
        negative log marginal likelihood. One start can stop in a poor local optimum,
        such as a length scale at its lower bound. Further starts exist only when length
        scales are optimized; each adds one optimization run to the fit. Noise-only
        optimization uses one start. Disabled optimization, or one accepted training
        row, runs no optimization.
    length_scale_bounds : tuple of float, default=(exp(-8), exp(8))
        Increasing positive finite bounds for each optimized length scale.
        Fixed scales are not constrained by these optimization bounds.
    noise_bounds : tuple of float, default=(exp(-25), 1)
        Increasing positive finite bounds for optimized noise variance.
        Fixed noise is not constrained by these optimization bounds.
        After a fit, ``hyperparameters_at_bounds`` is true when an optimized length scale
        or the noise ends at one of its bounds. Such a fit deserves a check, because the
        likelihood optimum can lie outside the allowed range.
    rational_quadratic_alpha : float, default=1.0
        Positive finite shape setting for the native rational-quadratic kernel.
        Continuous optimization holds this setting fixed.
    fit_failure_action : {"fallback", "error"}, default="fallback"
        Recover from recognized numerical failure or optimizer nonconvergence with
        one reduced squared-exponential fit, or raise. Invalid options and unrelated
        callback errors propagate. Fallback preserves the fitted mean basis and data.
        It resets every length scale to ``max(sqrt(n_dimensions), 1)`` and sets
        noise variance to ``max(noise, 1e-8)``. These recovery settings apply even
        when continuous optimization is disabled. ``used_fallback``, ``fit_failures``,
        and ``fit_failure_kinds`` report recovery.
    kernel_candidates : sequence of str or None, default=None
        Nonempty kernel families to compare through cross-validation before the final fit.
        None keeps the configured kernel family. Each scoring fit raises on numerical
        failure instead of using the fallback above, so a candidate that cannot be fitted
        scores infinity. If no candidate can be fitted, the search raises RuntimeError.
        The final fit keeps ``fit_failure_action``.
    basis_candidates : sequence of str or None, default=None
        Nonempty mean-basis families to compare through cross-validation.
        None keeps the configured basis family.
    model_selection_folds : int, default=5
        Requested scoring-fold count, an integer of at least 2. The accepted
        training-row count limits the folds that run. With fewer than two folds, use the
        first candidate configuration without scoring.
    model_selection_policy : ModelSelectionPolicy, optional
        Partition, scorer, and weighting settings for discrete family selection.
        Defaults use modulo folds and original-unit, unweighted mean squared error.
    maximum_model_selection_fits : int, default=256
        Positive bound on the planned fits: one scoring fit per candidate family and
        fold, plus the final fit. The check runs before any candidate fit. With fewer
        than two folds no scoring fit is planned, and a bound of 1 suffices.
        ``model_selection_fit_count`` records the scoring fits that actually ran; it can
        be lower, because a failed candidate skips its remaining folds.
    optimizer : callable or None, default=None
        Optional covariance optimizer replacing :func:`scipy.optimize.minimize`.
        Receive ``optimizer(objective, initial, method=..., bounds=..., options=...)``.
        The initial vector and bounds use logarithms of enabled positive settings.
        Return a result with ``success``, finite ``x`` and ``fun``, and failure ``message``.
        None uses SciPy's optimizer.

    Attributes
    ----------
    design_samples, measures : ndarray or None
        Accepted finite training data, one row per sample. None before fitting.
    fitted_length_scale : ndarray of shape (n_dimensions,) or None
        Fitted length scales in the training coordinates.
    fitted_noise : float or None
        Fitted observation-noise variance.
    used_fallback : tuple of bool
        One entry per output. True when the last fit used the reduced recovery fit.
    fit_failures : tuple of str or None
        One entry per output. The recovered failure message, or None.
    fit_failure_kinds : tuple of {"convergence", "numerical", None}
        Machine-readable kind of each ``fit_failures`` entry.
    hyperparameters_at_bounds : bool
        True when an optimized length scale or the noise ended at an optimization bound.
    selected_kernel, selected_basis : str, callable, or None
        Families chosen by the last fit. None before fitting.
    model_selection_scores : tuple of (kernel, basis, float)
        Validation score of each scored candidate. Infinity marks a candidate whose
        scoring fit failed. NaN marks an unscored configuration (fewer than two folds).
        Empty when no candidate search is configured.
    model_selection_fit_count : int
        Scoring fits that ran during the last fit, including failed ones.

    Raises
    ------
    ValueError
        If an option lies outside its stated domain, including a kernel or basis name
        that is not a documented native name.
    TypeError
        If ``optimizer_method`` is not a string, ``optimizer_options`` is not a mapping
        with string keys, or an integer option has a non-integer type.

    Notes
    -----
    Outputs share one covariance family, length-scale vector, and noise variance
    in the response coordinates used for fitting. Continuous length-scale and noise
    optimization minimizes the sum of negative log marginal likelihoods across outputs.
    Discrete kernel and basis choices use the ``model_selection_policy`` cross-validation
    score. Its default is original-unit, unweighted mean squared error.
    Each output has separate trend coefficients, fitted by ordinary least squares
    before covariance optimization. Marginal likelihood integrates over modeled
    function values while holding these trend coefficients fixed.

    Native kernels have unit prior diagonal and no separately fitted amplitude.
    Predictions multiply each output's mean and standard deviation by its fitted
    response scale. They add its mean offset to the predictive mean.
    For variance, that scale is squared.
    With standardization disabled, response scales are one and offsets are zero.
    Custom kernels supply their own prior diagonal through self-covariance.

    Returned deviations describe conditional model uncertainty given the observations,
    fitted trend coefficients, and fitted covariance settings. Prediction holds these
    fitted settings fixed. It adds no variance for estimating trend coefficients,
    selecting kernel or basis families, or estimating continuous covariance settings.
    These deviations therefore do not include uncertainty in those fitted choices.

    Positive semidefiniteness means every weighted combination of modeled responses
    has nonnegative variance. Observation noise can make a valid covariance positive
    definite, so Cholesky factorization can proceed. Noise does not generally repair
    an invalid custom covariance.

    The mean basis models the deterministic trend. Differences from that trend are
    residuals; covariance describes how these modeled differences vary together. Cholesky
    factorization gives posterior mean and variance without explicitly forming a
    covariance inverse.

    A kernel calculates covariance between designs. A mean basis supplies functions
    whose fitted combination describes the response trend.
    Length scales set how rapidly correlation decreases along design coordinates.
    Automatic relevance determination uses a separate scale per coordinate.
    Hyperparameters control the covariance model, such as length scales and noise
    variance.
    A validation fold is a group withheld from fitting; its predictions assess choices
    on observations not used for that fit.
    Modulo folds assign rows cyclically by their indices. A scorer is a function that
    calculates the loss used for selection.
    Cholesky factorization writes a positive-definite covariance matrix as a triangular
    factor times its transpose. Positive definiteness means every nonzero weighted
    combination has positive modeled variance.
    """

    kernel: GaussianKernelName | GaussianKernelFunction = "squared_exponential"
    basis: GaussianBasisName | GaussianBasisFunction = "constant"
    length_scale: float | Sequence[float] | None = None
    noise: float = 1e-8
    uncertainty_kind: Literal["response", "latent"] = "response"
    standardize: bool = True
    optimize_hyperparameters: bool | str | Sequence[str] = True
    optimizer_method: str = "L-BFGS-B"
    optimizer_options: Mapping[str, Any] = field(default_factory=dict)
    optimizer_starts: int = 5
    length_scale_bounds: tuple[float, float] = (np.exp(-8.0), np.exp(8.0))
    noise_bounds: tuple[float, float] = (np.exp(-25.0), 1.0)
    rational_quadratic_alpha: float = 1.0
    fit_failure_action: Literal["fallback", "error"] = "fallback"
    kernel_candidates: Sequence[GaussianKernelName] | None = None
    basis_candidates: Sequence[GaussianBasisName] | None = None
    model_selection_folds: int = 5
    model_selection_policy: ModelSelectionPolicy = field(default_factory=ModelSelectionPolicy)
    model_selection_fit_count: int = field(default=0, init=False)
    maximum_model_selection_fits: int = 256
    design_samples: FloatArray | None = field(default=None, init=False)
    measures: FloatArray | None = field(default=None, init=False)
    used_fallback: tuple[bool, ...] = field(default=(), init=False)
    fit_failures: tuple[str | None, ...] = field(default=(), init=False)
    fit_failure_kinds: tuple[FitFailureKind | None, ...] = field(default=(), init=False)
    hyperparameters_at_bounds: bool = field(default=False, init=False)
    _x_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _x_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _y_mean: FloatArray | None = field(default=None, init=False, repr=False)
    _y_scale: FloatArray | None = field(default=None, init=False, repr=False)
    _basis_coefficients: FloatArray | None = field(default=None, init=False, repr=False)
    _factor: tuple[FloatArray, bool] | None = field(default=None, init=False, repr=False)
    _alpha: FloatArray | None = field(default=None, init=False, repr=False)
    _fitted_length_scale: FloatArray | None = field(default=None, init=False)
    _fitted_noise: float | None = field(default=None, init=False)
    _fitted_kernel: str | GaussianKernelFunction | None = field(
        default=None, init=False, repr=False
    )
    selected_kernel: GaussianKernelName | GaussianKernelFunction | None = field(
        default=None,
        init=False,
    )
    selected_basis: GaussianBasisName | GaussianBasisFunction | None = field(
        default=None,
        init=False,
    )
    model_selection_scores: tuple[tuple[object, object, float], ...] = field(
        default=(),
        init=False,
    )

    _fitted_basis: GaussianBasisName | GaussianBasisFunction | None = field(
        default=None, init=False, repr=False
    )
    _fitted_rational_quadratic_alpha: float = field(default=1.0, init=False, repr=False)

    optimizer: Callable[..., Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.maximum_model_selection_fits = validate_integer(
            self.maximum_model_selection_fits, "maximum_model_selection_fits", minimum=1
        )
        self.optimizer_starts = validate_integer(
            self.optimizer_starts, "optimizer_starts", minimum=1
        )
        if self.uncertainty_kind not in {"response", "latent"}:
            raise ValueError("uncertainty_kind must be response or latent")
        if not np.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be a nonnegative finite scalar")
        if self.fit_failure_action not in {"fallback", "error"}:
            raise ValueError("fit_failure_action must be 'fallback' or 'error'")
        if not isinstance(self.optimizer_method, str):
            raise TypeError("optimizer_method must be a string")
        if self.optimizer_method.casefold() not in _SCIPY_MINIMIZE_METHODS:
            raise ValueError("optimizer_method is not supported by scipy.optimize.minimize")
        if not isinstance(self.optimizer_options, Mapping):
            raise TypeError("optimizer_options must be a mapping")
        if any(not isinstance(name, str) for name in self.optimizer_options):
            raise TypeError("optimizer_options keys must be strings")
        object.__setattr__(self, "optimizer_options", dict(self.optimizer_options))
        self.model_selection_folds = validate_integer(
            self.model_selection_folds, "model_selection_folds", minimum=2
        )
        if self.kernel_candidates is not None and not self.kernel_candidates:
            raise ValueError("kernel_candidates must be nonempty when supplied")
        if self.basis_candidates is not None and not self.basis_candidates:
            raise ValueError("basis_candidates must be nonempty when supplied")
        for name, bounds in (
            ("length_scale_bounds", self.length_scale_bounds),
            ("noise_bounds", self.noise_bounds),
        ):
            if (
                len(bounds) != 2
                or not np.all(np.isfinite(bounds))
                or bounds[0] <= 0
                or bounds[0] >= bounds[1]
            ):
                raise ValueError(f"{name} must contain increasing positive finite values")
        if not np.isfinite(self.rational_quadratic_alpha) or self.rational_quadratic_alpha <= 0:
            raise ValueError("rational_quadratic_alpha must be positive and finite")
        # Accept only the documented names. A single-scale kernel name (such as
        # "squaredexponential") would mean one shared length scale, whereas every native
        # kernel here fits one length scale per coordinate. An alias would change the model.
        if not callable(self.kernel) and (
            not isinstance(self.kernel, str) or self.kernel not in _NATIVE_KERNEL_NAMES
        ):
            raise ValueError(
                "kernel must be a callable or one of: " + ", ".join(_NATIVE_KERNEL_NAMES)
            )
        if not callable(self.basis) and (
            not isinstance(self.basis, str) or self.basis not in _NATIVE_BASIS_NAMES
        ):
            raise ValueError(
                "basis must be a callable or one of: " + ", ".join(_NATIVE_BASIS_NAMES)
            )
        try:
            self._optimization_flags()
        except (TypeError, ValueError) as error:
            raise ValueError(f"optimize_hyperparameters is invalid: {error}") from error

    def __getstate__(self) -> dict[str, object]:
        """Return every configured and fitted field for serialization.

        Serialization converts object state into data that can be saved and restored
        later.
        """

        return {model_field.name: getattr(self, model_field.name) for model_field in fields(self)}

    def __setstate__(self, state: Mapping[str, object]) -> None:
        """Restore serialized state and reapply fitted-array protection.

        Serialization stores object state for later restoration. Restored fitted arrays
        are protected against modification.
        """

        for name, value in state.items():
            object.__setattr__(self, name, value)
        self._freeze_fitted_arrays()

    def _freeze_fitted_arrays(self) -> None:
        """Copy fitted arrays into read-only snapshots."""

        for name in (
            "design_samples",
            "measures",
            "_x_mean",
            "_x_scale",
            "_y_mean",
            "_y_scale",
            "_basis_coefficients",
            "_alpha",
            "_fitted_length_scale",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, read_only_array(value, dtype=np.float64))
        if self._factor is not None:
            object.__setattr__(
                self,
                "_factor",
                (read_only_array(self._factor[0], dtype=np.float64), self._factor[1]),
            )

    def _select_discrete_configuration(self, x: FloatArray, y: FloatArray) -> None:
        """Choose kernel and basis families by their out-of-fold validation score.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_dimensions)
            Accepted finite training designs.
        y : ndarray of shape (n_samples, n_measures)
            Accepted finite training responses.

        Raises
        ------
        ValueError
            If the scoring fits plus the final fit exceed ``maximum_model_selection_fits``,
            or if a candidate configuration or the scoring policy is invalid.
        RuntimeError
            If no candidate configuration can be fitted on every scoring fold.

        Notes
        -----
        A kernel calculates covariance; a mean basis describes the response trend.
        Each out-of-fold prediction comes from a fit that excluded its validation group.
        The default policy uses deterministic (reproducible for the same inputs) modulo
        folds and the mean squared error. The lowest finite score wins; ties keep the
        first candidate in kernel-then-basis order.
        The method sets the selected kernel and basis, the scores, and the count of
        scoring fits on this model. The count includes failed scoring fits, because they
        also did the fitting work.

        The fit budget charges one scoring fit per candidate and fold, plus the final fit.
        With fewer than two folds, for example with one training row, no scoring fit
        runs, so the search needs only the final fit. A candidate that fails on one fold
        skips its remaining folds, so the count can stay below the charged number.

        Every scoring fit uses ``fit_failure_action="error"``. A fallback fit would
        replace the candidate kernel with a squared-exponential kernel, and the search
        would store that kernel's score under the candidate's name. A candidate whose
        scoring fit fails therefore scores infinity. The final fit keeps the configured
        ``fit_failure_action``.
        """

        self.model_selection_fit_count = 0
        if self.kernel_candidates is None and self.basis_candidates is None:
            self.selected_kernel = self.kernel
            self.selected_basis = self.basis
            self.model_selection_scores = ()
            return
        kernel_choices: Sequence[GaussianKernelName | GaussianKernelFunction] = (
            (self.kernel,) if self.kernel_candidates is None else self.kernel_candidates
        )
        basis_choices: Sequence[GaussianBasisName | GaussianBasisFunction] = (
            (self.basis,) if self.basis_candidates is None else self.basis_candidates
        )
        folds = min(self.model_selection_folds, x.shape[0])
        # A policy split always has at least two folds; fewer folds mean no scoring.
        partitions = () if folds < 2 else self.model_selection_policy.splits(x, y, folds)
        if partitions:
            # Validate scoring settings before fitting a candidate model.
            self.model_selection_policy.score(y, y)
        scoring_fits = len(kernel_choices) * len(basis_choices) * len(partitions)
        if scoring_fits + 1 > self.maximum_model_selection_fits:
            raise ValueError("Gaussian-process search exceeds maximum_model_selection_fits")
        # Construct every candidate once: its validation rejects an invalid name before any fit.
        for kernel_name, basis_name in product(kernel_choices, basis_choices):
            replace(
                self,
                kernel=kernel_name,
                basis=basis_name,
                kernel_candidates=None,
                basis_candidates=None,
            )
        if not partitions:
            self.kernel = kernel_choices[0]
            self.basis = basis_choices[0]
            self.selected_kernel = self.kernel
            self.selected_basis = self.basis
            self.model_selection_scores = ((self.kernel, self.basis, np.nan),)
            return
        scores: list[tuple[object, object, float]] = []
        for kernel_name, basis_name in product(kernel_choices, basis_choices):
            predicted = np.empty_like(y)
            try:
                for training, validation in partitions:
                    # Raise on numerical failure: a fallback fit would score another kernel.
                    candidate = replace(
                        self,
                        kernel=kernel_name,
                        basis=basis_name,
                        kernel_candidates=None,
                        basis_candidates=None,
                        fit_failure_action="error",
                    )
                    # Count the fit before it runs: a failed scoring fit also did the work.
                    self.model_selection_fit_count += 1
                    candidate.fit(x[training], y[training])
                    predicted[validation] = candidate.predict(x[validation]).mean
            except (
                FloatingPointError,
                OverflowError,
                np.linalg.LinAlgError,
                _GaussianProcessFittingError,
            ):
                score = np.inf
            else:
                score = self.model_selection_policy.score(y, predicted)
            scores.append((kernel_name, basis_name, score))
        finite = [entry for entry in scores if np.isfinite(entry[2])]
        if not finite:
            raise RuntimeError("no Gaussian-process kernel/basis candidate could be fitted")
        selected_kernel, selected_basis, _ = min(finite, key=lambda entry: entry[2])
        self.kernel = cast(GaussianKernelName | GaussianKernelFunction, selected_kernel)
        self.basis = cast(GaussianBasisName | GaussianBasisFunction, selected_basis)
        self.selected_kernel = self.kernel
        self.selected_basis = self.basis
        self.model_selection_scores = tuple(scores)

    @property
    def fitted_length_scale(self) -> FloatArray | None:
        """Return fitted scalar/automatic relevance determination (ARD) length scales.

        Returns
        -------
        ndarray of shape (n_dimensions,) or None
            A defensive copy of fitted scales, or ``None`` before fitting.

        Notes
        -----
        Automatic relevance determination assigns a separate correlation length to each
        design coordinate.
        Larger scales make covariance decrease more slowly with coordinate differences.
        """

        return None if self._fitted_length_scale is None else self._fitted_length_scale.copy()

    @property
    def fitted_noise(self) -> float | None:
        """Return the fitted diagonal covariance noise.

        Returns
        -------
        float or None
            Nonnegative fitted noise, or ``None`` before fitting.
        """

        return self._fitted_noise

    def _initial_length_scale(self, dimension: int) -> FloatArray:
        """Broadcast and validate the initial length scales of the Gaussian process (GP).

        Parameters
        ----------
        dimension : int
            Number of design columns.

        Returns
        -------
        ndarray of shape (dimension,)
            Positive finite initial scales. Without :attr:`length_scale`, every entry is
            ``max(sqrt(dimension), 1)``.

        Raises
        ------
        ValueError
            If :attr:`length_scale` is not positive and finite, or is a vector of another
            length.

        Notes
        -----
        Automatic relevance determination (ARD) assigns a separate correlation length to
        each design coordinate. Broadcasting repeats a scalar scale across all
        coordinates. For standardized coordinates, the root-mean-square distance between
        two training designs is about ``sqrt(2 * dimension)``, so the default scale has
        the same order as typical design separations.
        """
        if self.length_scale is None:
            return np.full(dimension, max(np.sqrt(dimension), 1.0), dtype=np.float64)
        values = _real_numeric_array(self.length_scale, "length_scale").reshape(-1)
        if values.size == 1:
            values = np.full(dimension, float(values[0]), dtype=np.float64)
        if values.shape != (dimension,) or np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("length_scale must be positive and scalar or match the design width")
        return values

    def _basis_matrix(self, designs: FloatArray, *, fitted: bool = False) -> FloatArray:
        """Build the selected finite Gaussian-process mean-function matrix.

        Parameters
        ----------
        designs : ndarray of shape (n_samples, n_dimensions)
            Designs in training coordinates.
        fitted : bool, default=False
            Use the basis of the last accepted fit instead of :attr:`basis`.

        Returns
        -------
        ndarray of shape (n_samples, n_basis_terms)
            Finite basis matrix: no columns for ``"zero"``, one intercept column for
            ``"constant"``, ``1 + n_dimensions`` columns for ``"linear"``, and
            ``1 + 2 * n_dimensions`` columns for ``"quadratic"``.

        Raises
        ------
        ValueError
            If the basis is not supported, or a basis callable returns a matrix that is
            not finite or has another row count.

        Notes
        -----
        A mean basis supplies functions whose weighted combination describes the
        response trend. The returned matrix has one row per design and one column per
        basis function.
        """
        basis = self._fitted_basis if fitted else self.basis
        if callable(basis):
            matrix = _real_numeric_array(basis(designs), "basis")
            if matrix.ndim == 1:
                matrix = matrix[:, None]
        elif basis == "zero":
            matrix = np.empty((designs.shape[0], 0), dtype=np.float64)
        elif basis == "constant":
            matrix = np.ones((designs.shape[0], 1), dtype=np.float64)
        elif basis == "linear":
            matrix = np.column_stack((np.ones(designs.shape[0]), designs))
        elif basis == "quadratic":
            matrix = np.column_stack((np.ones(designs.shape[0]), designs, designs**2))
        else:
            raise ValueError("basis is not supported")
        if matrix.ndim != 2 or matrix.shape[0] != designs.shape[0] or np.any(~np.isfinite(matrix)):
            raise ValueError("basis callable must return a finite sample-major matrix")
        return matrix

    def _kernel_matrix(
        self,
        left: FloatArray,
        right: FloatArray,
        length_scale: FloatArray,
        kernel: str | GaussianKernelFunction | None = None,
    ) -> FloatArray:
        """Evaluate and validate the Gaussian process (GP) covariance between sample sets.

        Parameters
        ----------
        left : ndarray of shape (n_left, n_dimensions)
            Finite designs in training coordinates.
        right : ndarray of shape (n_right, n_dimensions)
            Finite designs in training coordinates. Pass the same object as ``left`` to
            request a self-covariance check.
        length_scale : ndarray of shape (n_dimensions,)
            Positive finite correlation scales.
        kernel : str or callable, optional
            Kernel of the last accepted fit. None uses :attr:`kernel` with
            :attr:`rational_quadratic_alpha`.

        Returns
        -------
        ndarray of shape (n_left, n_right)
            New finite covariance matrix. Native kernels give values in ``[0, 1]``.

        Raises
        ------
        ValueError
            If the kernel is not supported, the matrix is not finite or has another
            shape, or a self-covariance is not symmetric or has a negative diagonal.

        Notes
        -----
        Each matrix entry pairs one left design with one right design. Covariance measures
        how their modeled responses vary together around their means. A covariance kernel
        calculates this value from the paired design coordinates.
        Length scales control how rapidly correlation decreases with coordinate
        separation.
        Matérn products use their zero-covariance limit when distance decay vanishes.
        Rational-quadratic covariance adds its terms in logarithmic space. This avoids
        rounding a small increment away when the positive shape value is large.
        Stable addition of exponentials in logarithmic space is called log-sum-exp.
        The returned matrix is always a new array, so a caller can change it in place.
        """
        selected = self.kernel if kernel is None else kernel
        alpha = (
            self.rational_quadratic_alpha
            if kernel is None
            else self._fitted_rational_quadratic_alpha
        )
        if callable(selected):
            # Copy the callback's matrix: fitting adds noise to it in place, and the
            # callback can return a cached or read-only array that must stay unchanged.
            matrix = _real_numeric_array(selected(left, right, length_scale), "kernel").copy()
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                scaled_left = left / length_scale
                scaled_right = right / length_scale
                matrix = cdist(scaled_left, scaled_right, metric="sqeuclidean")
            logarithmic_distance = not np.all(np.isfinite(matrix))
            if logarithmic_distance:
                # Subtract coordinates before scaling when scaled operands overflow.
                # Logarithmic distances also preserve rational-quadratic heavy tails.
                _log_scaled_squared_distances(left, right, length_scale, out=matrix)
                if selected != "rational_quadratic":
                    with np.errstate(over="ignore"):
                        np.exp(matrix, out=matrix)
            if selected == "squared_exponential":
                matrix *= -0.5
                np.exp(matrix, out=matrix)
            elif selected == "exponential":
                np.sqrt(matrix, out=matrix)
                matrix *= -1.0
                np.exp(matrix, out=matrix)
            elif selected == "matern32":
                np.sqrt(matrix, out=matrix)
                matrix *= np.sqrt(3.0)
                decay = np.exp(-matrix)
                matrix += 1.0
                # The covariance tends to zero when the exponential underflows.
                matrix[decay == 0.0] = 0.0
                matrix *= decay
            elif selected == "matern52":
                distance = np.sqrt(matrix)
                with np.errstate(over="ignore"):
                    matrix *= 5.0 / 3.0
                distance *= np.sqrt(5.0)
                matrix += distance
                matrix += 1.0
                np.exp(-distance, out=distance)
                matrix[distance == 0.0] = 0.0
                matrix *= distance
            elif selected == "rational_quadratic":
                # log(1 + d_squared / (2 * alpha)) retains small increments.
                # Log-space addition also avoids overflowing the division by alpha.
                if not logarithmic_distance:
                    with np.errstate(divide="ignore"):
                        np.log(matrix, out=matrix)
                matrix -= np.log(2.0) + np.log(alpha)
                np.logaddexp(matrix, 0.0, out=matrix)
                with np.errstate(over="ignore"):
                    matrix *= -alpha
                np.exp(matrix, out=matrix)
            else:
                raise ValueError("kernel is not supported")
        if matrix.shape != (left.shape[0], right.shape[0]) or np.any(~np.isfinite(matrix)):
            raise ValueError("kernel must return a finite left-sample by right-sample matrix")
        if left is right:
            if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
                raise ValueError("kernel self-covariance must be symmetric")
            if np.any(np.diag(matrix) < 0.0):
                raise ValueError("kernel self-covariance diagonal must be nonnegative")
        return matrix

    def _kernel_diagonal(
        self,
        samples: FloatArray,
        length_scale: FloatArray,
        kernel: str | GaussianKernelFunction,
    ) -> FloatArray:
        """Evaluate the configured kernel's validated self-covariance diagonal.

        Parameters
        ----------
        samples : ndarray of shape (n_samples, n_dimensions)
            Designs in training coordinates.
        length_scale : ndarray of shape (n_dimensions,)
            Positive finite correlation scales.
        kernel : str or callable
            Kernel of the last accepted fit.

        Returns
        -------
        ndarray of shape (n_samples,)
            Nonnegative prior variances. Native kernels give 1 for every design.

        Raises
        ------
        ValueError
            If a kernel callable returns an invalid self-covariance block.

        Notes
        -----
        Self-covariance is the covariance of a design with itself, equal to its prior
        response variance. A callable kernel is evaluated on square blocks of at most
        2048 rows, so the temporary block stays near 32 MiB.
        """

        if not callable(kernel):
            return np.ones(samples.shape[0], dtype=np.float64)
        diagonal = np.empty(samples.shape[0], dtype=np.float64)
        # A square block of 2048 rows holds the fixed 32 MiB of float64 values.
        block_rows = isqrt(_PREDICTION_BLOCK_BYTES // np.dtype(np.float64).itemsize)
        for start in range(0, samples.shape[0], block_rows):
            stop = min(start + block_rows, samples.shape[0])
            block = samples[start:stop]
            covariance = self._kernel_matrix(block, block, length_scale, kernel)
            diagonal[start:stop] = np.diag(covariance)
        return diagonal

    def _prediction_chunk_rows(self, training_count: int) -> int:
        """Choose the query rows of one prediction block.

        Parameters
        ----------
        training_count : int
            Number of fitted training observations.

        Returns
        -------
        int
            Positive query-row count. The block's pairwise temporaries use about the
            fixed 32 MiB. At least one row is returned for any training size.

        Notes
        -----
        A posterior prediction uses the fitted training observations.
        Cross-covariance and its Cholesky solution each contain one value per pair.
        Native kernels also retain a Boolean mask for extreme-distance recovery.
        Callable kernels need a square query covariance block for their prior diagonal.
        The block size depends only on the training-row count and the kernel type.
        """

        float_bytes = np.dtype(np.float64).itemsize
        block_elements = _PREDICTION_BLOCK_BYTES // float_bytes
        # Cross-covariance and its Cholesky solution coexist while computing variance.
        # Callable kernels also need a square self-covariance block
        # to obtain the prior diagonal through the public matrix interface.
        pair_bytes = 2 * float_bytes
        if not callable(self._fitted_kernel):
            # Native covariance evaluation can retain a Boolean recovery mask.
            pair_bytes += np.dtype(np.bool_).itemsize
        rows = _PREDICTION_BLOCK_BYTES // max(pair_bytes * training_count, 1)
        if callable(self._fitted_kernel):
            rows = min(
                rows, isqrt(training_count * training_count + block_elements) - training_count
            )
        return max(rows, 1)

    def _optimization_flags(self) -> tuple[bool, bool]:
        """Resolve which Gaussian process (GP) hyperparameters likelihood optimization changes.

        Returns
        -------
        optimize_length : bool
            True when length scales are optimized.
        optimize_noise : bool
            True when the noise variance is optimized.

        Raises
        ------
        ValueError
            If :attr:`optimize_hyperparameters` names a discrete choice
            (``"basisfunction"`` or ``"kernelfunction"``) or an unknown hyperparameter.

        Notes
        -----
        Likelihood evaluates the observation probability density under candidate model
        settings. Density describes probability spread across continuous response values.
        Comparing likelihoods helps select settings that explain the observed responses.
        Length scales set correlation decay, and noise is the modeled observation
        variance.
        """
        if isinstance(self.optimize_hyperparameters, bool):
            return self.optimize_hyperparameters, self.optimize_hyperparameters
        if isinstance(self.optimize_hyperparameters, str):
            normalized = self.optimize_hyperparameters.casefold().replace("_", "").replace("-", "")
            if normalized in {"all", "auto"}:
                return True, True
            if normalized in {"none", "off"}:
                return False, False
            requested: Sequence[str] = (self.optimize_hyperparameters,)
        else:
            requested = self.optimize_hyperparameters
        names = {str(name).casefold().replace("_", "").replace("-", "") for name in requested}
        discrete = names & {"basisfunction", "kernelfunction"}
        if discrete:
            raise ValueError(
                f"{sorted(discrete)} names a discrete choice; continuous optimization "
                "changes only length_scale and noise. Use basis_candidates or "
                "kernel_candidates for discrete selection"
            )
        unknown = names - {"kernelscale", "lengthscale", "sigma", "noise"}
        if unknown:
            raise ValueError(f"unrecognized hyperparameters: {sorted(unknown)}")
        return bool(names & {"kernelscale", "lengthscale"}), bool(names & {"sigma", "noise"})

    def _fit_configuration(
        self,
        xs: FloatArray,
        residual: FloatArray,
        initial_length: FloatArray,
        initial_noise: float,
    ) -> tuple[FloatArray, float, tuple[FloatArray, bool], FloatArray, bool]:
        """Optimize Gaussian process (GP) hyperparameters and factor the final covariance.

        Parameters
        ----------
        xs : ndarray of shape (n_samples, n_dimensions)
            Training designs in training coordinates.
        residual : ndarray of shape (n_samples, n_measures)
            Training responses minus the fitted trend, in training coordinates.
        initial_length : ndarray of shape (n_dimensions,)
            Positive initial length scales.
        initial_noise : float
            Positive initial noise variance.

        Returns
        -------
        fitted_length : ndarray of shape (n_dimensions,)
            Fitted length scales, or ``initial_length`` when they are not optimized.
        fitted_noise : float
            Fitted noise variance, or ``initial_noise`` when it is not optimized.
        factor : tuple of (ndarray, bool)
            Lower Cholesky factor of the covariance plus noise, in SciPy ``cho_factor``
            form.
        alpha : ndarray of shape (n_samples, n_measures)
            Solution of ``(K + noise * I) alpha = residual``.
        at_bounds : bool
            True when an optimized parameter ended within ``1e-8`` (in log space) of an
            optimization bound.

        Raises
        ------
        _OptimizerConfigurationError
            If the optimizer rejects its configuration with TypeError or ValueError.
        _OptimizerConvergenceError
            If no start returns a converged finite result.
        numpy.linalg.LinAlgError
            If the final covariance is not numerically positive definite.

        Notes
        -----
        Hyperparameters are covariance settings such as correlation length scales and
        observation-noise variance. They are optimized as logarithms, so every value stays
        positive. When length scales are optimized, run one optimization from each of
        ``optimizer_starts`` starting points. Noise-only optimization uses one start.
        Keep the converged result with the lowest negative log marginal likelihood.
        A single training row disables optimization. Cholesky factorization writes a
        positive-definite covariance matrix as a triangular factor times its transpose.
        Positive definiteness gives positive modeled variance for every nonzero weighted
        combination.
        """
        optimize_length, optimize_noise = self._optimization_flags()
        optimize_length = optimize_length and xs.shape[0] > 1
        optimize_noise = optimize_noise and xs.shape[0] > 1
        parameter_parts: list[float] = []
        bounds: list[tuple[float, float]] = []
        if optimize_length:
            parameter_parts.extend(np.log(initial_length).tolist())
            bounds.extend([tuple(np.log(self.length_scale_bounds))] * xs.shape[1])
        if optimize_noise:
            parameter_parts.append(float(np.log(initial_noise)))
            bounds.append(tuple(np.log(self.noise_bounds)))

        def unpack(log_parameters: FloatArray) -> tuple[FloatArray, float]:
            """Decode log parameters into length scales and covariance noise.

            Parameters
            ----------
            log_parameters : ndarray
                Optimized log length scales followed by log noise when enabled.

            Returns
            -------
            ndarray, float
                Positive length-scale vector and diagonal covariance noise.

            Notes
            -----
            Log parameters store logarithms of positive settings. Exponentiation
            restores positive length scales and noise.
            """
            cursor = 0
            if optimize_length:
                length = np.exp(log_parameters[: xs.shape[1]])
                cursor = xs.shape[1]
            else:
                length = initial_length
            noise = float(np.exp(log_parameters[cursor])) if optimize_noise else initial_noise
            return _real_numeric_array(length, "length"), noise

        def likelihood(log_parameters: FloatArray) -> float:
            """Evaluate negative log marginal likelihood for Gaussian process (GP) hyperparameters.

            Parameters
            ----------
            log_parameters : ndarray
                Candidate transformed length scales and noise.

            Returns
            -------
            float
                Negative log marginal likelihood, or infinity when covariance
                factorization fails.

            Notes
            -----
            Account for the Gaussian process distribution of unknown function values when
            evaluating the observation density. Integrating over those values is
            marginalization; the resulting density is the marginal likelihood. A density
            describes how probability is distributed across continuous response values.
            Its logarithm is the log marginal likelihood. Minimize its negative to select
            covariance settings.

            With ``m`` outputs, residual matrix ``R``, and ``K + noise * I = L L^T``, the
            value is ``0.5 * trace(R^T (K + noise * I)^-1 R) + m * sum(log(diag(L)))
            + 0.5 * n * m * log(2 * pi)``. This is the sum of the per-output values with
            one shared covariance.
            """
            length, noise = unpack(log_parameters)
            covariance = self._kernel_matrix(xs, xs, length)
            covariance.flat[:: xs.shape[0] + 1] += noise
            try:
                factor = cho_factor(covariance, lower=True, check_finite=False)
                alpha = cho_solve(factor, residual, check_finite=False)
            except (np.linalg.LinAlgError, ValueError):
                return np.inf
            return float(
                0.5 * np.sum(residual * alpha)
                + residual.shape[1] * np.sum(np.log(np.diag(factor[0])))
                + 0.5 * xs.shape[0] * residual.shape[1] * np.log(2 * np.pi)
            )

        at_bounds = False
        if parameter_parts:
            initial_parameters = np.asarray(parameter_parts)
            starts = [initial_parameters]
            if optimize_length:
                # Further starts scale the initial length scales by 10**-0.5, 10**0.5,
                # 10**-1, 10**1, 10**-1.5, and so on. One start can stop in a poor local
                # optimum, for example a length scale at its lower bound.
                log_lower, log_upper = np.log(self.length_scale_bounds)
                for index in range(1, self.optimizer_starts):
                    exponent = (-1.0) ** index * 0.5 * np.ceil(index / 2)
                    start = initial_parameters.copy()
                    start[: xs.shape[1]] = np.clip(
                        start[: xs.shape[1]] + exponent * np.log(10.0), log_lower, log_upper
                    )
                    starts.append(start)
            best: Any = None
            failure_message: str | None = None
            for start in starts:
                try:
                    solution = (self.optimizer or minimize)(
                        likelihood,
                        start,
                        method=self.optimizer_method,
                        bounds=bounds,
                        options=dict(self.optimizer_options),
                    )
                except (TypeError, ValueError) as error:
                    raise _OptimizerConfigurationError("invalid optimizer configuration") from error
                if not solution.success:
                    failure_message = failure_message or (
                        f"Gaussian-process optimizer did not converge: {solution.message}"
                    )
                elif np.any(~np.isfinite(solution.x)) or not np.isfinite(solution.fun):
                    failure_message = failure_message or (
                        "Gaussian-process optimizer returned nonfinite results"
                    )
                elif best is None or float(solution.fun) < float(best.fun):
                    best = solution
            if best is None:
                raise _OptimizerConvergenceError(
                    failure_message or "Gaussian-process optimizer did not converge"
                )
            log_parameters = _real_numeric_array(best.x, "x")
            log_bounds = np.asarray(bounds, dtype=np.float64)
            at_bounds = bool(
                np.any(np.isclose(log_parameters, log_bounds[:, 0], rtol=0.0, atol=1e-8))
                or np.any(np.isclose(log_parameters, log_bounds[:, 1], rtol=0.0, atol=1e-8))
            )
            fitted_length, fitted_noise = unpack(log_parameters)
        else:
            fitted_length, fitted_noise = initial_length, initial_noise
        covariance = self._kernel_matrix(xs, xs, fitted_length)
        covariance.flat[:: xs.shape[0] + 1] += fitted_noise
        factor = cho_factor(covariance, lower=True, check_finite=False)
        alpha = cho_solve(factor, residual, check_finite=False)
        return fitted_length, fitted_noise, factor, alpha, at_bounds

    def fit(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Fit basis, covariance, and optional Gaussian process (GP) hyperparameters.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Sample-major (one row per sample) training designs.
        measures : ndarray of shape (n_samples, n_measures) or (n_samples,)
            Paired output measures.

        Returns
        -------
        Self
            This fitted Gaussian-process model.

        Raises
        ------
        RuntimeError
            If fitting fails and ``fit_failure_action`` is ``"error"``, or if no
            candidate family can be fitted during discrete selection.
        ValueError
            If an option is invalid, no training row is finite, or the discrete search
            exceeds ``maximum_model_selection_fits``.

        Notes
        -----
        Build the selected mean basis after validating the configuration. Fit each
        output's trend coefficients by ordinary least squares, then form its residuals.
        Optimize enabled length scales and noise by minimizing the sum of negative
        log marginal likelihoods across outputs. Discrete kernel and basis selection
        uses the ``model_selection_policy`` cross-validation score, with mean squared
        error as the default. All outputs share covariance settings in the response
        coordinates used for fitting. Factor covariance and retain accepted finite
        observations. Fit on an isolated candidate so failed refitting preserves prior
        predictions. The candidate begins as a shallow copy: its fields initially
        reference the same values. Fitting replaces candidate state before installing it
        on the original mutable model, whose fitted fields can change.
        Recognized numerical failures and completed optimizer nonconvergence
        permit one reduced fit on those same retained rows. Invalid options and
        unrelated callback errors propagate. A failed reduced fit retains both
        failures through Python's exception context.

        The mean basis describes the response trend. The kernel calculates covariance
        between designs.
        Hyperparameters control covariance, such as correlation length scales and
        observation-noise variance.
        Cholesky factorization supports conditional prediction using triangular linear
        solves.
        """
        candidate = copy(self)
        candidate.__post_init__()
        x, y = _training_matrices(design_samples, measures)
        candidate._fit_validated(x, y)
        for model_field in fields(self):
            setattr(self, model_field.name, getattr(candidate, model_field.name))
        return self

    def _fit_validated(self, x: FloatArray, y: FloatArray) -> None:
        """Fit validated matrices on an isolated candidate before atomic commit.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_dimensions)
            Accepted finite training designs.
        y : ndarray of shape (n_samples, n_measures)
            Accepted finite training responses.

        Raises
        ------
        _GaussianProcessFittingError
            If a recognized numerical or convergence failure occurs and
            ``fit_failure_action`` is ``"error"``.
        numpy.linalg.LinAlgError
            If the reduced recovery fit also fails. The first failure stays attached as
            the exception context.

        Notes
        -----
        Select the discrete families, standardize, fit the trend by ordinary least
        squares, and optimize the covariance. On a recognized failure with
        ``fit_failure_action="fallback"``, refit once with a squared-exponential kernel,
        length scales ``max(sqrt(n_dimensions), 1)``, and noise at least ``1e-8``. The
        method then sets ``used_fallback``, ``fit_failures``, and ``fit_failure_kinds``
        for every output, so the recovery is visible in the result.

        Replacement fitted state is installed only after the entire candidate fit
        succeeds. A rejected candidate therefore leaves the earlier fitted model usable.
        """

        self._select_discrete_configuration(x, y)
        self._x_mean, self._x_scale = (
            _column_mean_scale(x)
            if self.standardize
            else (np.zeros(x.shape[1]), np.ones(x.shape[1]))
        )
        self._y_mean, self._y_scale = (
            _column_mean_scale(y)
            if self.standardize
            else (np.zeros(y.shape[1]), np.ones(y.shape[1]))
        )
        xs = (x - self._x_mean) / self._x_scale
        ys = (y - self._y_mean) / self._y_scale
        basis = self._basis_matrix(xs)
        self._basis_coefficients = (
            np.linalg.lstsq(basis, ys, rcond=None)[0]
            if basis.shape[1]
            else np.empty((0, ys.shape[1]), dtype=np.float64)
        )
        residual = ys - basis @ self._basis_coefficients
        initial_length = self._initial_length_scale(x.shape[1])
        initial_noise = max(self.noise, 1e-12)
        try:
            fitted_length, fitted_noise, factor, alpha, at_bounds = self._fit_configuration(
                xs, residual, initial_length, initial_noise
            )
            fitted_kernel: str | GaussianKernelFunction = self.kernel
            failures: tuple[str | None, ...] = (None,) * y.shape[1]
            failure_kinds: tuple[FitFailureKind | None, ...] = (None,) * y.shape[1]
            fallback = (False,) * y.shape[1]
        except _OptimizerConfigurationError:
            raise
        except (
            np.linalg.LinAlgError,
            _OptimizerConvergenceError,
            FloatingPointError,
            OverflowError,
        ) as error:
            if self.fit_failure_action == "error":
                raise _GaussianProcessFittingError("Gaussian-process fitting failed") from error
            fitted_length = np.full(x.shape[1], max(np.sqrt(x.shape[1]), 1.0))
            fitted_noise = max(1e-8, initial_noise)
            fitted_kernel = "squared_exponential"
            covariance = self._kernel_matrix(xs, xs, fitted_length, kernel=fitted_kernel)
            covariance.flat[:: x.shape[0] + 1] += fitted_noise
            factor = cho_factor(covariance, lower=True, check_finite=False)
            alpha = cho_solve(factor, residual, check_finite=False)
            failures = (f"{type(error).__name__}: {error}",) * y.shape[1]
            failure_kind: FitFailureKind = (
                "convergence" if isinstance(error, _OptimizerConvergenceError) else "numerical"
            )
            failure_kinds = (failure_kind,) * y.shape[1]
            fallback = (True,) * y.shape[1]
            at_bounds = False
        self._factor = factor
        self._alpha = alpha
        self._fitted_length_scale = _real_numeric_array(fitted_length, "fitted_length")
        self._fitted_noise = float(fitted_noise)
        self._fitted_kernel = fitted_kernel
        self._fitted_basis = self.basis
        self._fitted_rational_quadratic_alpha = self.rational_quadratic_alpha
        self.fit_failures = failures
        self.fit_failure_kinds = failure_kinds
        self.used_fallback = fallback
        self.hyperparameters_at_bounds = at_bounds
        self.design_samples = x
        self.measures = y
        self._freeze_fitted_arrays()

    def update(self, design_samples: FloatArray, measures: FloatArray) -> Self:
        """Append observations and refit the Gaussian process.

        Parameters
        ----------
        design_samples : ndarray of shape (n_new_samples, n_dimensions)
            New sample-major (one row per sample) designs.
        measures : ndarray of shape (n_new_samples, n_measures) or (n_new_samples,)
            New output observations.

        Returns
        -------
        Self
            This refitted Gaussian-process model.

        Raises
        ------
        ValueError
            If no new row is finite or the new data widths differ from the fitted widths.
        RuntimeError
            If the refit fails as described in :meth:`fit`. The previous fit then stays
            in place.
        """
        x, y = _training_matrices(design_samples, measures)
        if self.design_samples is None or self.measures is None:
            return self.fit(x, y)
        return self.fit(np.vstack((self.design_samples, x)), np.vstack((self.measures, y)))

    def predict(
        self,
        design_samples: FloatArray,
        *,
        uncertainty_kind: Literal["response", "latent"] | None = None,
        measure_index: MeasureSelection = None,
    ) -> Prediction:
        """Predict Gaussian process (GP) posterior means and marginal standard deviations.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Finite query designs matching the fitted input width.
        uncertainty_kind : {"response", "latent"}, optional
            Response uncertainty includes fitted observation noise. The default
            is the model's ``uncertainty_kind`` (response). With standardization,
            noise is a dimensionless variance; otherwise, it uses original squared
            response units. Returned means and deviations use original response units.
        measure_index : int, sequence of int, or Boolean vector, optional
            Zero-based output columns in requested order. None or an empty numeric
            sequence selects all outputs. A Boolean vector selects true entries.
            An all-false mask returns zero columns without covariance calculations.

        Returns
        -------
        Prediction
            Mean and nonnegative standard-deviation matrices of shape
            ``(n_samples, n_selected_measures)``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If ``uncertainty_kind`` is invalid, the queries are not finite or have another
            width, or ``measure_index`` is invalid.
        IndexError
            If ``measure_index`` names an unavailable output.

        Notes
        -----
        Compute cross-covariance to training designs and use the fitted Cholesky factor
        to condition the prior. Process exact query blocks to bound temporary matrices.
        Add modeled observation-noise variance only for response uncertainty.
        Compute one variance in the response coordinates used for fitting across selected outputs.
        Convert its square root using each output's fitted response scale.
        Native kernels start with unit prior variance; custom kernels supply their diagonal.

        Posterior means and variances condition the probability model on training
        observations while holding fitted trend coefficients and covariance settings fixed.
        Trend coefficients were fitted by ordinary least squares before covariance fitting.
        Covariance fitting shares one length-scale vector and noise variance across outputs.
        Returned deviations represent conditional model uncertainty. They exclude variance
        from estimating those settings or selecting the trend and covariance families.
        Marginal standard deviations describe each output separately rather than joint
        correlations.
        Cross-covariance relates query designs to training designs; the Cholesky factor
        enables triangular linear solves.
        """
        kind = self.uncertainty_kind if uncertainty_kind is None else uncertainty_kind
        if kind not in {"response", "latent"}:
            raise ValueError("uncertainty_kind must be response or latent")
        if any(
            item is None
            for item in (
                self.design_samples,
                self._x_mean,
                self._x_scale,
                self._y_mean,
                self._y_scale,
                self._factor,
                self._alpha,
                self._fitted_length_scale,
                self._basis_coefficients,
                self._fitted_kernel,
            )
        ):
            raise RuntimeError("the surrogate has not been fitted")
        assert self.design_samples is not None
        assert self._x_mean is not None and self._x_scale is not None
        assert self._y_mean is not None and self._y_scale is not None
        assert self._factor is not None and self._alpha is not None
        assert self._fitted_length_scale is not None
        assert self._basis_coefficients is not None
        assert self._fitted_kernel is not None
        x = _matrix(design_samples, "design_samples")
        if x.shape[1] != self.design_samples.shape[1]:
            raise ValueError("design dimension does not match the fitted model")
        selected = _measure_selection_indices(measure_index, self._y_mean.size)
        mean = np.empty((x.shape[0], selected.size), dtype=np.float64)
        deviation = np.empty_like(mean)
        if x.shape[0] == 0 or selected.size == 0:
            return Prediction(mean, deviation, kind)
        train = (self.design_samples - self._x_mean) / self._x_scale
        query = (x - self._x_mean) / self._x_scale
        chunk_rows = self._prediction_chunk_rows(train.shape[0])
        for start in range(0, query.shape[0], chunk_rows):
            stop = min(start + chunk_rows, query.shape[0])
            query_block = query[start:stop]
            cross_covariance = self._kernel_matrix(
                query_block,
                train,
                self._fitted_length_scale,
                self._fitted_kernel,
            )
            normalized_mean = (
                self._basis_matrix(query_block, fitted=True) @ self._basis_coefficients[:, selected]
                + cross_covariance @ self._alpha[:, selected]
            )
            solved = cho_solve(self._factor, cross_covariance.T, check_finite=False)
            prior_variance = self._kernel_diagonal(
                query_block,
                self._fitted_length_scale,
                self._fitted_kernel,
            )
            variance = np.maximum(
                prior_variance - np.einsum("ij,ji->i", cross_covariance, solved),
                0.0,
            )
            if kind == "response":
                assert self._fitted_noise is not None
                variance += self._fitted_noise
            mean[start:stop] = normalized_mean * self._y_scale[selected] + self._y_mean[selected]
            deviation[start:stop] = np.sqrt(variance)[:, None] * self._y_scale[None, selected]
            del cross_covariance, solved
        return Prediction(mean, deviation, kind)

    def predict_latent(self, design_samples: FloatArray) -> Prediction:
        """Predict posterior means with latent standard deviations for all outputs.

        Return ``predict(design_samples, uncertainty_kind="latent")``. Latent deviations
        omit the modeled observation noise. Acquisition routes call this method because a
        new evaluation reduces the latent uncertainty but not the observation noise.
        A subclass that overrides ``predict`` without the ``uncertainty_kind`` keyword must
        also override this method.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted input width.

        Returns
        -------
        Prediction
            Mean and latent standard-deviation matrices of shape ``(n_samples, n_measures)``
            with ``uncertainty_kind="latent"``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the queries are not finite or their width differs from the fitted width.
        """
        return self.predict(design_samples, uncertainty_kind="latent")

    def predict_selected(
        self, design_samples: FloatArray, measure_index: MeasureSelection
    ) -> Prediction:
        """Predict only the selected outputs with the model's default uncertainty.

        Return ``predict(design_samples, measure_index=measure_index)``. ``predict_measures``
        calls this method, so zero selected outputs need no covariance calculation.
        A subclass that overrides ``predict`` without the ``measure_index`` keyword must also
        override this method.

        Parameters
        ----------
        design_samples : ndarray of shape (n_samples, n_dimensions)
            Query designs matching the fitted input width.
        measure_index : int, sequence of int, Boolean vector, or None
            Output selection with the rules of :meth:`predict`.

        Returns
        -------
        Prediction
            Mean and standard-deviation matrices of shape ``(n_samples, n_selected_measures)``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the queries or ``measure_index`` are invalid, as in :meth:`predict`.
        IndexError
            If ``measure_index`` names an unavailable output.
        """
        return self.predict(design_samples, measure_index=measure_index)


def gaussian_process_search_surrogate(
    *,
    kernel_candidates: Sequence[GaussianKernelName] = (
        "squared_exponential",
        "exponential",
        "matern32",
        "matern52",
        "rational_quadratic",
    ),
    basis_candidates: Sequence[GaussianBasisName] = (
        "zero",
        "constant",
        "linear",
        "quadratic",
    ),
    model_selection_folds: int = 5,
    **model_options: object,
) -> GaussianProcessSurrogate:
    """Create a built-in Gaussian process (GP) with cross-validated kernel and basis family search.

    Continuous length-scale and noise optimization remains controlled by
    :class:`GaussianProcessSurrogate`; this factory adds the discrete family
    selection by cross-validated search.

    Parameters
    ----------
    kernel_candidates : sequence of str
        Kernel families compared by deterministic (reproducible for the same inputs)
        cross-validation. Every name must be a documented native kernel name.
    basis_candidates : sequence of str
        Mean-basis families compared by deterministic cross-validation.
    model_selection_folds : int, default=5
        Maximum number of folds used to score each discrete configuration.
    **model_options : object
        Remaining options forwarded to :class:`GaussianProcessSurrogate`.
        Its Parameters section defines callback shapes, coordinate units, noise units,
        and continuous optimization settings.

    Returns
    -------
    GaussianProcessSurrogate
        Unfitted built-in surrogate configured to select its kernel and basis.

    Raises
    ------
    ValueError
        If a candidate sequence is empty or an option is invalid. An invalid candidate
        name raises at the first fit.

    See Also
    --------
    GaussianProcessSurrogate : Constructor and conditional-uncertainty contracts.

    Notes
    -----
    Score each kernel and basis configuration with held-out observations. Fit the
    selected configuration to all accepted data while preserving the continuous
    optimizer settings.

    A kernel calculates covariance between designs. A mean basis supplies functions
    whose combination describes the response trend.
    A validation fold is withheld from fitting, then used to assess each kernel and
    basis choice.
    Hyperparameters are covariance settings such as length scales and noise variance.
    """

    return GaussianProcessSurrogate(
        kernel_candidates=kernel_candidates,
        basis_candidates=basis_candidates,
        model_selection_folds=model_selection_folds,
        **cast(dict[str, Any], model_options),
    )


__all__ = [
    "GaussianBasisFunction",
    "GaussianBasisName",
    "GaussianKernelFunction",
    "GaussianKernelName",
    "GaussianProcessSurrogate",
    "gaussian_process_search_surrogate",
]
