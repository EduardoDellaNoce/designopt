# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select samples by distance, estimate label boundaries, and search along bounded rays.

The functions use fixed metric parameters from one reference population, so block size does
not change distance comparisons. A metric is either a SciPy distance name or a caller-defined
distance function (:class:`DistanceFunction`, also called a custom metric). Nearest
opposite-class samples approximate boundaries. A predicate is a function returning true or
false for region membership. Line searches find two steps with different membership states,
then narrow the interval between them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Final, Protocol, overload

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    IntArray,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry.box import Box

RegionCriterion = Callable[[FloatArray], object]

# The distance names of scipy.spatial.distance.cdist: each metric name with its aliases, as
# SciPy spells them. kulczynski1 and sokalmichener exist only in the older SciPy releases that
# DesignOptPy supports; a newer SciPy rejects them itself.
_SCIPY_METRIC_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "braycurtis": (),
    "canberra": (),
    "chebyshev": ("chebychev", "cheby", "cheb", "ch"),
    "cityblock": ("cblock", "cb", "c"),
    "correlation": ("co",),
    "cosine": ("cos",),
    "dice": (),
    "euclidean": ("euclid", "eu", "e"),
    "hamming": ("matching", "hamm", "ha", "h"),
    "jaccard": ("jacc", "ja", "j"),
    "jensenshannon": ("js",),
    "kulczynski1": (),
    "mahalanobis": ("mahal", "mah"),
    "minkowski": ("pnorm", "mi", "m"),
    "rogerstanimoto": (),
    "russellrao": (),
    "seuclidean": ("se", "s"),
    "sokalmichener": (),
    "sokalsneath": (),
    "sqeuclidean": ("sqeuclid", "sqe"),
    "yule": (),
}
# Every SciPy distance name mapped to the metric name that it selects: the metric names, their
# aliases, and the "test_" form of each metric name, which selects the SciPy reference
# implementation written in Python. The metric name decides the preparation of V and VI.
_SCIPY_METRIC_OF_NAME: Final[dict[str, str]] = {
    **{name: name for name in _SCIPY_METRIC_ALIASES},
    **{alias: name for name, aliases in _SCIPY_METRIC_ALIASES.items() for alias in aliases},
    **{f"test_{name}": name for name in _SCIPY_METRIC_ALIASES},
}
_SCIPY_METRIC_NAMES: Final[tuple[str, ...]] = tuple(_SCIPY_METRIC_OF_NAME)


def _scipy_metric_name(metric: str) -> str:
    """Return the SciPy spelling of a distance name under the choice-name rule.

    Parameters
    ----------
    metric : str
        User-supplied SciPy distance name, an alias, or a ``test_`` name, in any ASCII letter
        case and with ``-`` or ``_`` in the ``test_`` prefix.

    Returns
    -------
    str
        The matched name as SciPy spells it, for example ``"euclidean"`` for ``"Euclidean"``
        and ``"test_euclidean"`` for ``"TEST-EUCLIDEAN"``. The misspelling ``"chebychev"``
        becomes ``"chebyshev"``.

    Raises
    ------
    ValueError
        If ``metric`` names no SciPy distance. The message lists the valid names.

    Notes
    -----
    The choice-name rule of :mod:`designoptpy.core.choices` lowers only ASCII letters and
    reads ``_`` as ``-``. The names go to SciPy in its own spelling, so SciPy selects the same
    metric, with the same results, as for the name typed in that spelling. An alias stays an
    alias in the returned name: SciPy maps it to its metric for the distance computation.
    :func:`prepare_distance_metric` looks up the metric of the name in
    ``_SCIPY_METRIC_OF_NAME`` to prepare its parameters.
    """
    name = parse_choice(metric, _SCIPY_METRIC_NAMES, name="metric")
    return "chebyshev" if name == "chebychev" else name


class DistanceMetricError(ValueError):
    """Report a distance that is undefined or cannot be represented in floating-point storage.

    The operation cannot rank points from NaN or infinite implementation distances. Select a
    defined metric/domain, disable origin-changing normalization for an origin-sensitive metric,
    or rescale coordinates before retrying.
    """


class DistanceFunction(Protocol):
    """Define a callable interface that returns the distances between two blocks of point rows.

    A distance function, also called a custom metric, replaces a SciPy distance name in
    :func:`closest_points_with_different_labels`, :func:`boundary_samples`,
    :func:`select_max_distance`, :func:`sort_min_distance`, and
    :func:`prepare_distance_metric`. A callable is a function or object that Python can call
    with parentheses. Objects satisfy this interface without inheriting from a common class.
    This capability-based interface uses structural typing, expressed through a Python protocol.

    Contract:

    - The inputs are two float64 matrices ``(n_first, d)`` and ``(n_second, d)`` in the
      coordinates of the operation, after any normalization of the selector. They are
      read-only views; the function must not modify them.
    - The function returns ``(n_first, n_second)`` finite nonnegative distances. Entry
      ``(i, j)`` is the distance from row ``i`` of ``first`` to row ``j`` of ``second``.
    - Each entry must depend only on its own two rows. The selectors pass blocks of rows, and
      the block size is not part of the contract. A row-independent function therefore gives
      the same selections for every block size.

    Bind extra settings of a distance function with a closure or ``functools.partial``. The
    selectors check every returned distance: a wrong shape raises ``ValueError``, and NaN,
    infinity, or a negative entry raises :class:`DistanceMetricError`.
    """

    def __call__(self, first: FloatArray, second: FloatArray, /) -> ArrayLike:
        """Return the distance from every row of ``first`` to every row of ``second``.

        Parameters
        ----------
        first : numpy.ndarray
            Read-only float64 matrix of shape ``(n_first, d)``, one point per row.
        second : numpy.ndarray
            Read-only float64 matrix of shape ``(n_second, d)``, one point per row.

        Returns
        -------
        array_like
            Real finite nonnegative distances of shape ``(n_first, n_second)``.
        """
        ...


def closest_points_with_different_labels(
    samples: ArrayLike,
    labels: ArrayLike,
    *,
    metric: str | DistanceFunction = "euclidean",
    distance_options: Mapping[str, object] | None = None,
    maximum_pairwise_distances: int | None = 1_000_000,
) -> BoolArray:
    """Select samples that are nearest to at least one sample with the opposite label.

    Fixed metric parameters keep nearest-neighbor comparisons consistent across processing
    blocks.

    Parameters
    ----------
    samples : array_like
        Finite points stored with one sample per row.
    labels : array_like of bool
        One binary class label per row.
    metric : str or DistanceFunction, default="euclidean"
        Distance metric understood by :func:`scipy.spatial.distance.cdist`, or a
        :class:`DistanceFunction`. The function receives blocks of the negative and positive
        rows in the given coordinates; each entry must depend only on its own two rows.
    distance_options : mapping, optional
        Additional metric-specific keyword arguments. Only ``"seuclidean"``, its aliases, and
        its ``test_`` form use the variance ``V``. Only ``"mahalanobis"``, its aliases, and its
        ``test_`` form use the inverse covariance ``VI``. Other metrics ignore them, as
        described for :func:`prepare_distance_metric`. A distance function accepts only ``V``
        and ``VI``, which it ignores.
    maximum_pairwise_distances : int | None, default=1000000
        Positive maximum count of distance values stored in one block. ``None`` stores the
        complete matrix of opposite-class distances in one block.

    Returns
    -------
    numpy.ndarray
        Boolean selection mask. For every point in each class, its nearest point in the
        opposite class is marked. A single-class input returns an all-false mask.

    Raises
    ------
    ValueError
        If samples are not finite or labels are not one Boolean per row. Also if
        ``maximum_pairwise_distances`` is not a positive integer or None. Also if the metric
        settings are invalid, singular, or ill-conditioned, as for
        :func:`prepare_distance_metric`. Also if a distance function returns another shape
        than its block.
    TypeError
        If ``distance_options`` is not a mapping or None.
    DistanceMetricError
        If a distance is undefined, negative, or not representable.

    Notes
    -----
    The block size changes memory use, not the result. Each block uses the same fixed metric
    parameters, and running minima keep the nearest point found so far. A tie keeps the
    point with the lower index. A distance function receives the same blocks as a named
    metric, so it must be row-independent.
    """

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    positive_indices = np.flatnonzero(label_array)
    negative_indices = np.flatnonzero(~label_array)
    selected = np.zeros(points.shape[0], dtype=np.bool_)
    if maximum_pairwise_distances is not None and (
        isinstance(maximum_pairwise_distances, bool)
        or not isinstance(maximum_pairwise_distances, int)
        or maximum_pairwise_distances <= 0
    ):
        raise ValueError("maximum_pairwise_distances must be a positive integer or None")
    if positive_indices.size == 0 or negative_indices.size == 0:
        return selected
    negative = points[negative_indices]
    positive = points[positive_indices]
    metric, fixed_options = prepare_distance_metric(
        np.vstack((negative, positive)), metric, distance_options
    )
    maximum = (
        negative.shape[0] * positive.shape[0]
        if maximum_pairwise_distances is None
        else maximum_pairwise_distances
    )
    negative_block_size = min(negative.shape[0], maximum)
    positive_block_size = min(positive.shape[0], max(1, maximum // negative_block_size))
    nearest_positive = np.zeros(negative.shape[0], dtype=np.int64)
    nearest_positive_distance = np.full(negative.shape[0], np.inf)
    nearest_negative = np.zeros(positive.shape[0], dtype=np.int64)
    nearest_negative_distance = np.full(positive.shape[0], np.inf)
    for negative_start in range(0, negative.shape[0], negative_block_size):
        negative_stop = min(negative_start + negative_block_size, negative.shape[0])
        for positive_start in range(0, positive.shape[0], positive_block_size):
            positive_stop = min(positive_start + positive_block_size, positive.shape[0])
            distances = _distances(
                negative[negative_start:negative_stop],
                positive[positive_start:positive_stop],
                metric,
                fixed_options,
            )
            local_positive = np.argmin(distances, axis=1)
            local_positive_distance = distances[np.arange(distances.shape[0]), local_positive]
            negative_rows = np.arange(negative_start, negative_stop)
            improve_negative = local_positive_distance < nearest_positive_distance[negative_rows]
            nearest_positive_distance[negative_rows[improve_negative]] = local_positive_distance[
                improve_negative
            ]
            nearest_positive[negative_rows[improve_negative]] = (
                positive_start + local_positive[improve_negative]
            )
            local_negative = np.argmin(distances, axis=0)
            local_negative_distance = distances[local_negative, np.arange(distances.shape[1])]
            positive_rows = np.arange(positive_start, positive_stop)
            improve_positive = local_negative_distance < nearest_negative_distance[positive_rows]
            nearest_negative_distance[positive_rows[improve_positive]] = local_negative_distance[
                improve_positive
            ]
            nearest_negative[positive_rows[improve_positive]] = (
                negative_start + local_negative[improve_positive]
            )
    selected[positive_indices[nearest_positive]] = True
    selected[negative_indices[nearest_negative]] = True
    return selected


def boundary_samples(
    samples: ArrayLike,
    labels: ArrayLike,
    metrics: Sequence[str | DistanceFunction] = (
        "euclidean",
        "seuclidean",
        "cityblock",
        "chebyshev",
        "mahalanobis",
    ),
    *,
    distance_options: Mapping[str, object] | None = None,
    maximum_pairwise_distances: int | None = 1_000_000,
) -> BoolArray:
    """Estimate a class boundary by selecting nearest opposite-class samples under several metrics.

    The function returns the union of those selections, so the estimate includes different
    geometric notions of proximity.

    Parameters
    ----------
    samples : array_like
        Finite points stored with one sample per row.
    labels : array_like of bool
        One class label per row.
    metrics : sequence of str or DistanceFunction
        Distance metrics combined into the estimate: SciPy distance names, distance functions
        (:class:`DistanceFunction`), or both.
    distance_options : mapping, optional
        One shared list of metric keyword arguments. The variance vector ``V`` goes only to
        ``"seuclidean"``, and the inverse covariance ``VI`` goes only to ``"mahalanobis"``,
        each also under its aliases and its ``test_`` form.
        Every other key goes to every named metric, so a list with a distance function accepts
        only ``V`` and ``VI``. ``None`` estimates ``V`` and ``VI`` from the pooled samples.
    maximum_pairwise_distances : int | None, default=1000000
        Positive maximum count of distance values stored in one metric block. ``None``
        stores each complete distance matrix in one block.

    Returns
    -------
    numpy.ndarray
        Boolean mask equal to the union of the :func:`closest_points_with_different_labels`
        selections for ``metrics``. The defaults combine Euclidean, standardized Euclidean,
        city-block, Chebyshev, and Mahalanobis distance.

    Raises
    ------
    ValueError
        If an input or a metric setting is invalid, as for
        :func:`closest_points_with_different_labels`. Singular pooled statistics raise; select
        a metric list without ``"seuclidean"`` or ``"mahalanobis"`` (in any spelling), or
        supply ``V`` or ``VI``.
    TypeError
        If ``distance_options`` is not a mapping or None.
    DistanceMetricError
        If a distance is undefined, negative, or not representable.

    Notes
    -----
    Each statistic belongs to one metric. :func:`prepare_distance_metric` forwards it only to
    that metric, so one explicit option list stays valid with the default list of several
    metrics. A distance function adds its own selection to the union, as a named metric does.
    It receives the row blocks of :func:`closest_points_with_different_labels`, so each entry
    must depend only on its own two rows.
    """

    points = as_samples(samples)
    label_array = _labels(labels, points.shape[0])
    if distance_options is not None and not isinstance(distance_options, Mapping):
        raise TypeError("distance_options must be a mapping or None")
    result = np.zeros(points.shape[0], dtype=np.bool_)
    for metric in metrics:
        result |= closest_points_with_different_labels(
            points,
            label_array,
            metric=metric,
            distance_options=distance_options,
            maximum_pairwise_distances=maximum_pairwise_distances,
        )
    return result


def _distances(
    first: FloatArray,
    second: FloatArray,
    metric: str | DistanceFunction,
    options: Mapping[str, object] | None = None,
) -> FloatArray:
    """Calculate finite distances using validated, fixed metric parameters.

    Parameters
    ----------
    first, second : numpy.ndarray
        Coordinate matrices with one sample per row with matching widths.
    metric : str or DistanceFunction
        Effective SciPy metric selected for the operation, in the SciPy spelling that
        :func:`prepare_distance_metric` returns, or a distance function.
    options : mapping or None
        Operation-fixed keyword parameters from :func:`prepare_distance_metric`. A distance
        function receives none.

    Returns
    -------
    numpy.ndarray
        Finite nonnegative matrix with one row per first point and one column per second
        point. Legitimate zero distances are retained.

    Raises
    ------
    ValueError
        If a distance function returns complex values or a shape other than
        ``(n_first, n_second)``.
    DistanceMetricError
        If the implementation yields NaN, infinity, or a negative distance.

    Notes
    -----
    A distance function receives read-only views of the two blocks, so it cannot change the
    coordinates of the operation by accident.
    """
    if not isinstance(metric, str):
        first_view = first.view()
        first_view.setflags(write=False)
        second_view = second.view()
        second_view.setflags(write=False)
        result = as_float_array(metric(first_view, second_view), name="distance function result")
        if result.shape != (first.shape[0], second.shape[0]):
            raise ValueError("distance function must return an array of shape (n_first, n_second)")
        if np.any(~np.isfinite(result)) or np.any(result < 0.0):
            raise DistanceMetricError(
                "distance function produced undefined or unrepresentable distances"
            )
        return result
    # SciPy loads on the first distance, so importing this module stays light.
    from scipy.spatial.distance import cdist

    supplied = dict(options or {})
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        distances = np.asarray(
            cdist(first, second, metric=metric, **supplied),
            dtype=np.float64,
        )
    if np.any(~np.isfinite(distances)) or np.any(distances < 0.0):
        raise DistanceMetricError(
            f"distance metric {metric!r} produced undefined or "
            "unrepresentable distances; check the metric domain and coordinate scaling"
        )
    return distances


@overload
def prepare_distance_metric(
    samples: ArrayLike,
    metric: str,
    distance_options: Mapping[str, object] | None = None,
) -> tuple[str, dict[str, object]]:
    """Prepare the parameters of a named metric for this typed result form.

    Parameters
    ----------
    samples : array_like
        Finite coordinates of every row of the operation.
    metric : str
        SciPy distance metric name.
    distance_options : mapping, optional
        Authoritative metric options.

    Returns
    -------
    tuple[str, dict[str, object]]
        The effective metric name and its fixed options. The implementation documents both.
    """
    ...


@overload
def prepare_distance_metric(
    samples: ArrayLike,
    metric: DistanceFunction,
    distance_options: Mapping[str, object] | None = None,
) -> tuple[DistanceFunction, dict[str, object]]:
    """Prepare a distance function for this typed result form.

    Parameters
    ----------
    samples : array_like
        Finite coordinates of every row of the operation.
    metric : DistanceFunction
        Caller-defined distance function.
    distance_options : mapping, optional
        ``None`` or a mapping with only ``V`` and ``VI``, which the function ignores.

    Returns
    -------
    tuple[DistanceFunction, dict[str, object]]
        The same distance function and an empty option dictionary.
    """
    ...


def prepare_distance_metric(
    samples: ArrayLike,
    metric: str | DistanceFunction,
    distance_options: Mapping[str, object] | None = None,
) -> tuple[str | DistanceFunction, dict[str, object]]:
    """Prepare distance parameters from one pooled reference population.

    The function estimates variances or covariance once, so later blocks use the same metric.
    Singular, nonfinite, or ill-conditioned statistics raise ``ValueError``. The function never
    replaces the metric.

    Variance measures squared spread along one coordinate. Covariance also measures how
    coordinates vary together. Standardized Euclidean distance divides squared coordinate
    differences by variances. Mahalanobis distance uses inverse covariance to account for that
    joint variation. A positive-definite matrix gives a positive quadratic form for every
    nonzero difference. A singular covariance has a zero direction and no ordinary inverse.

    Parameters
    ----------
    samples : array_like
        Finite coordinates with one sample per row of all rows participating in the
        operation. Apply any coordinate normalization before preparing this metric, then use
        the same coordinates and returned parameters for every distance block or traversal
        step.
    metric : str or DistanceFunction
        SciPy distance metric name, or a :class:`DistanceFunction`. A name matches a SciPy
        name, alias, or ``test_`` form under the choice-name rule: ASCII letter case does not
        count, and ``_`` equals ``-``. An alias and a ``test_`` form get the same preparation
        and checks as their metric name, so ``"se"``, ``"s"``, and ``"test_seuclidean"``
        prepare like ``"seuclidean"``, and ``"mahal"``, ``"mah"``, and
        ``"test_mahalanobis"`` prepare like ``"mahalanobis"``.
    distance_options : mapping, optional
        Authoritative metric options. Standardized Euclidean accepts a finite positive
        variance vector V; Mahalanobis accepts a finite, symmetric, positive-definite,
        well-conditioned inverse covariance VI. Only ``"seuclidean"``, its aliases, and its
        ``test_`` form use ``V``. Only ``"mahalanobis"``, its aliases, and its ``test_`` form
        use ``VI``. Other metrics ignore them without validation. A distance function accepts
        only ``V`` and ``VI``, which it ignores like every other metric that does not use them.

    Returns
    -------
    metric : str or DistanceFunction
        Effective metric: the SciPy distance name, alias, or ``test_`` name that ``metric``
        names under the choice-name rule of :mod:`designoptpy.core.choices`, in the SciPy
        spelling. For example, ``"SEuclidean"`` gives ``"seuclidean"`` and ``"SE"`` gives
        ``"se"``. The misspelling ``"chebychev"`` becomes ``"chebyshev"``. A distance
        function is returned unchanged.
    options : dict
        Fixed options suitable for scipy.spatial.distance.cdist. They contain ``V`` only for
        ``"seuclidean"`` and ``VI`` only for ``"mahalanobis"``, each also under its aliases and
        its ``test_`` form. A distance function gets an empty dictionary.

    Raises
    ------
    ValueError
        If ``metric`` is neither nonempty text nor callable, names no SciPy distance (the
        message lists the valid names), or the samples are not finite.
        Also if a distance function comes with an option other than ``V`` and ``VI``; bind
        its settings with a closure instead. Also if a supplied
        ``V`` has the wrong shape or a variance that is not positive and finite. Also if a
        supplied ``VI`` has the wrong shape or fails the matrix test in the Notes. Also if a
        pooled variance is not positive and finite, or a pooled covariance fails the matrix
        test. The message names the metric and suggests an explicit metric such as
        ``"euclidean"``.
    TypeError
        If ``distance_options`` is not a mapping or None.

    Notes
    -----
    User-supplied ``V`` and ``VI`` values remain authoritative. Otherwise the standardized
    variance or covariance inverse is derived exactly once from all reference and query rows
    participating in a selection operation. The variance and covariance use the unbiased
    ``n - 1`` divisor. Fewer than two rows give a zero estimate, which counts as singular.

    A covariance or a supplied ``VI`` passes the matrix test when all of these hold:

    - It is finite.
    - It is symmetric within ``100 * spacing(max|matrix|)``.
    - It has a Cholesky factorization, which exists exactly for a symmetric positive-definite
      matrix.
    - Its reciprocal 1-norm condition number ``1 / cond(matrix, 1)`` is above ``100 * eps``,
      where ``eps`` is the machine epsilon.

    A nonsingular matrix can still be ill-conditioned. With a reciprocal condition near
    ``1e-14``, its inverse has a large relative error, so Mahalanobis distances along the weak
    direction are dominated by rounding. The test rejects such a metric instead of returning a
    weakly founded ranking. A matrix and its inverse have the same condition number, so the
    test applies equally to a covariance and to ``VI``.

    Each statistic belongs to one metric, so the function forwards ``V`` and ``VI`` only to
    their own metric. One shared option mapping then stays valid for a list of metrics, as in
    :func:`boundary_samples`. SciPy would otherwise reject ``V`` or ``VI`` as an unexpected
    keyword of another metric.

    Without a prepared ``V`` or ``VI``, SciPy would estimate the statistic from the two blocks
    of each call. That estimate would change with the block and would skip the checks above.
    So the function decides the preparation by the metric that a name selects, not by its
    spelling. An alias or a ``test_`` form keeps its spelling in the result, because SciPy
    accepts ``V`` and ``VI`` under every spelling of their metric.
    """

    if not (isinstance(metric, str) and metric) and not callable(metric):
        raise ValueError("metric must be a nonempty SciPy distance name or a distance function")
    if distance_options is not None and not isinstance(distance_options, Mapping):
        raise TypeError("distance_options must be a mapping or None")
    reference_population = as_samples(samples)
    if not isinstance(metric, str):
        # V and VI belong to their own named metrics, which a distance function is not.
        if set(distance_options or {}) - {"V", "VI"}:
            raise ValueError(
                "distance_options other than V and VI apply only to named metrics; bind the "
                "settings of a distance function with a closure"
            )
        return metric, {}
    normalized_metric = _scipy_metric_name(metric)
    # An alias or a test_ form selects the same metric as its metric name, so it gets the same
    # statistics and checks. SciPy accepts V and VI under every spelling of their metric.
    metric_name = _SCIPY_METRIC_OF_NAME[normalized_metric]
    supplied = dict(distance_options or {})
    # Each statistic belongs to one metric. Other metrics ignore it.
    if metric_name != "seuclidean":
        supplied.pop("V", None)
    if metric_name != "mahalanobis":
        supplied.pop("VI", None)
    dimension = reference_population.shape[1]
    if metric_name == "seuclidean":
        with np.errstate(over="ignore", invalid="ignore"):
            variance = (
                as_float_array(supplied["V"], name="distance_options V")
                if "V" in supplied
                else np.var(reference_population, axis=0, ddof=1)
                if reference_population.shape[0] > 1
                else np.zeros(dimension)
            )
        if variance.shape != (dimension,):
            raise ValueError("distance_options V must have one variance per dimension")
        if np.any(~np.isfinite(variance)) or np.any(variance <= 0.0):
            if "V" in supplied:
                raise ValueError("distance_options V must contain positive finite variances")
            raise ValueError(
                f"metric {normalized_metric!r} has a singular pooled variance; choose an "
                "explicit metric such as 'euclidean'"
            )
        supplied["V"] = variance
    elif metric_name == "mahalanobis":
        if "VI" in supplied:
            inverse = as_float_array(supplied["VI"], name="distance_options VI")
            if inverse.shape != (dimension, dimension):
                raise ValueError("distance_options VI must be a dimension-sized matrix")
            failure = _positive_definite_failure(inverse)
            if failure:
                raise ValueError(f"distance_options VI is {failure}")
            supplied["VI"] = inverse
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                covariance = (
                    np.atleast_2d(np.cov(reference_population, rowvar=False))
                    if reference_population.shape[0] > 1
                    else np.zeros((dimension, dimension))
                )
            failure = _positive_definite_failure(covariance)
            if failure:
                raise ValueError(
                    f"metric {normalized_metric!r} has a singular pooled covariance "
                    f"({failure}); choose an explicit metric such as 'euclidean'"
                )
            supplied["VI"] = np.linalg.inv(covariance)
    return normalized_metric, supplied


def _positive_definite_failure(matrix: FloatArray) -> str:
    """Return why a square matrix is not a usable covariance, or an empty string.

    Parameters
    ----------
    matrix : numpy.ndarray
        Square matrix to test, a covariance or an inverse covariance.

    Returns
    -------
    str
        Empty when the matrix passes all of these tests. It is finite, symmetric within
        ``100 * spacing(max|matrix|)``, and positive definite (a Cholesky factorization
        exists). Its reciprocal 1-norm condition number is above ``100 * eps``. Otherwise
        the string is a short reason for the error message.

    Notes
    -----
    The function computes the reciprocal 1-norm condition number as ``1 / cond(matrix, 1)``.
    A matrix without rows has nothing to test.
    """
    if matrix.shape[0] == 0:
        return ""
    if not np.all(np.isfinite(matrix)):
        return "not finite"
    symmetry_tolerance = 100.0 * np.spacing(np.max(np.abs(matrix)))
    if np.any(np.abs(matrix - matrix.T) > symmetry_tolerance):
        return "not symmetric"
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return "not positive definite"
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        reciprocal_condition = 1.0 / np.linalg.cond(matrix, 1)
    if not reciprocal_condition > 100.0 * np.finfo(np.float64).eps:
        return "ill-conditioned"
    return ""


def select_max_distance(
    reference: ArrayLike,
    query: ArrayLike,
    n_select: int | None = None,
    *,
    normalize_dimensions: bool = True,
    metric: str | DistanceFunction = "euclidean",
    distance_options: Mapping[str, object] | None = None,
) -> IntArray:
    """Select query rows one at a time, each farthest from the references and earlier choices.

    Each step chooses the query row whose nearest distance to the current reference set is
    largest. The chosen row then joins the reference set. Fixed metric parameters preserve the
    distance scale throughout the selection.

    Normalization subtracts a coordinate offset and multiplies by a scale, an affine
    transformation. The next row is chosen from current distances without planning later
    choices; this is a greedy selection rule. It need not maximize overall separation globally.

    Parameters
    ----------
    reference, query : array_like
        Point matrices with one sample per row with equal column counts. ``reference`` may
        have zero rows.
    n_select : int, optional
        Number of query rows to select; defaults to all rows.
    normalize_dimensions : bool, default=True
        Translate and scale pooled points before measuring distances. This changes
        origin-sensitive metrics such as cosine and can create a zero vector for which
        cosine is undefined; disable normalization when the original origin is meaningful.
    metric, distance_options : optional
        SciPy distance name or :class:`DistanceFunction`, and keyword arguments. When
        standardized Euclidean or Mahalanobis parameters are omitted, the function computes
        them once from the pooled reference rows and all query rows. It holds them fixed
        throughout selection, which chooses the farthest available row at each step. A singular
        pooled estimate raises. Only ``"seuclidean"`` uses ``V`` and only ``"mahalanobis"``
        uses ``VI``, each also under its aliases and its ``test_`` form. A distance function
        receives the coordinates after the optional normalization: blocks of query rows
        against the references, then the query rows against each selected row. Each entry
        must depend only on its own two rows.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct query-row indices starting at zero, in selection order. Each
        chosen row maximizes its minimum distance to references and earlier selections.
        A tie selects the lowest index.

    Raises
    ------
    ValueError
        If the widths differ, ``n_select`` is not an integer in ``[0, n_query]``, a point is
        not finite, or the metric settings are invalid. Also if a distance function returns
        another shape than its block.
    DistanceMetricError
        If an implementation distance is undefined, negative, or unrepresentable.

    Notes
    -----
    With no reference rows, every query row starts at infinite distance, so the first choice
    is query row zero.
    """

    query_points = as_samples(query)
    reference_points = as_samples(reference)
    if reference_points.shape[1] != query_points.shape[1]:
        raise ValueError("reference and query widths must match")
    count = (
        int(query_points.shape[0])
        if n_select is None
        else int(as_integer_array(n_select, name="n_select", ndim=0, minimum=0))
    )
    if count < 0 or count > query_points.shape[0]:
        raise ValueError("n_select must be between zero and the query row count")
    if count == 0:
        return np.empty(0, dtype=np.int64)
    n_reference = int(reference_points.shape[0])
    # The pooled rows also fix the metric parameters that the caller omits.
    pooled = np.vstack((reference_points, query_points))
    if normalize_dimensions:
        # The pooled-point bounding box sets the scale, so it follows the supplied rows; the
        # surrogate top-down maximin acquisition divides by fixed design-space lengths instead.
        pooled = Box(np.min(pooled, axis=0), np.max(pooled, axis=0)).unit_coordinates(pooled)
        reference_points = pooled[:n_reference]
        query_points = pooled[n_reference:]
    metric, fixed_distance_options = prepare_distance_metric(pooled, metric, distance_options)
    if reference_points.shape[0] == 0:
        distance = np.full(query_points.shape[0], np.inf)
    else:
        distance = _nearest_distances(
            query_points, reference_points, metric, fixed_distance_options
        )
    selected = np.empty(count, dtype=np.int64)
    for index in range(count):
        chosen = int(np.argmax(distance))
        selected[index] = chosen
        if index == count - 1:
            break
        new_distance = _nearest_distances(
            query_points, query_points[[chosen]], metric, fixed_distance_options
        )
        np.minimum(distance, new_distance, out=distance)
        # Earlier selections already hold -inf, and the running minimum keeps that value.
        distance[chosen] = -np.inf
    return selected


def sort_min_distance(
    query: ArrayLike,
    n_initial_points: int | None = None,
    *,
    normalize_dimensions: bool = True,
    metric: str | DistanceFunction = "euclidean",
    distance_options: Mapping[str, object] | None = None,
) -> tuple[IntArray, FloatArray]:
    """Order samples along a nearest-neighbor path with the smallest longest segment.

    From each tested starting row, the function builds a path that repeatedly moves to the
    nearest unvisited sample. Each path visits every sample once. The function returns the
    path whose longest segment is shortest.

    Choosing the nearest available row at each step is a greedy rule: it uses the current choice
    without planning future segments. Comparing the tested starts improves this heuristic but
    does not guarantee a globally optimal path.

    Parameters
    ----------
    query : array_like
        Points stored with one sample per row, to be ordered.
    n_initial_points : int, optional
        Number of leading rows to try as starting points. Values are clipped to ``[1,
        n_samples]``; all rows are tried by default.
    normalize_dimensions : bool, default=True
        Translate and scale columns before distance calculation. This changes cosine
        geometry and can create a zero vector; disable it when the original origin is
        meaningful.
    metric, distance_options : optional
        SciPy distance name or :class:`DistanceFunction`, and keyword arguments. A singular
        pooled estimate raises. Only ``"seuclidean"`` uses ``V`` and only ``"mahalanobis"``
        uses ``VI``, each also under its aliases and its ``test_`` form. A distance function
        receives all rows twice, as one ``(n, n)`` call in the coordinates after the optional
        normalization.

    Returns
    -------
    order : numpy.ndarray
        Row indices, starting at zero, of the best path from the tested starts.
    path_distance : numpy.ndarray
        Nonnegative distance from the preceding row; the first entry is zero.

    Raises
    ------
    ValueError
        If ``n_initial_points`` is not an integer, a point is not finite, or the metric
        settings are invalid. Also if a distance function returns another shape than
        ``(n, n)``.
    DistanceMetricError
        If any implementation distance is undefined, negative, or unrepresentable.

    Notes
    -----
    The default tries every input row. Reduce ``n_initial_points`` to bound traversal work at a
    possible cost in path quality. The effective count is clipped to the available rows, which
    are tried in their given order. Equal longest segments keep the earlier start, and equal
    nearest distances choose the lower row index. A start therefore stops as soon as one of
    its segments reaches the longest segment of the best earlier path, because it can no
    longer replace that path. The full pairwise distance matrix is kept in memory, so memory
    grows with the square of the row count.

    Examples
    --------
    Try at most four starts for a complete path through a larger collection:

    >>> order, distances = sort_min_distance([[0], [3], [1], [2]], n_initial_points=4)
    >>> set(order) == {0, 1, 2, 3}
    True
    """

    points = as_samples(query)
    n_sample = points.shape[0]
    if n_sample == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if n_sample == 1:
        return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float64)
    n_initial = (
        n_sample
        if n_initial_points is None
        else min(
            max(int(as_integer_array(n_initial_points, name="n_initial_points", ndim=0)), 1),
            n_sample,
        )
    )
    if normalize_dimensions:
        points = Box(np.min(points, axis=0), np.max(points, axis=0)).unit_coordinates(points)
    metric, fixed_options = prepare_distance_metric(points, metric, distance_options)
    distances = _distances(points, points, metric, fixed_options)
    best_max = np.inf
    best_order = np.empty(0, dtype=np.int64)
    best_path = np.empty(0, dtype=np.float64)
    for start in range(n_initial):
        # 0 for an unvisited row and +inf for a visited row. Adding it to a row of finite
        # nonnegative distances leaves the unvisited distances unchanged, so argmin selects
        # the nearest unvisited row; a tie selects the lower row index.
        blocked = np.zeros(n_sample, dtype=np.float64)
        blocked[start] = np.inf
        order = np.empty(n_sample, dtype=np.int64)
        path = np.empty(n_sample, dtype=np.float64)
        order[0], path[0] = start, 0.0
        current = start
        rejected = False
        for step in range(1, n_sample):
            current = int(np.argmin(distances[current] + blocked))
            order[step] = current
            path[step] = distances[order[step - 1], current]
            blocked[current] = np.inf
            # The comparison below keeps only a strictly smaller longest segment. A segment
            # that reaches the best longest segment therefore rejects this start already.
            if path[step] >= best_max:
                rejected = True
                break
        if not rejected:
            best_max, best_order, best_path = float(np.max(path)), order.copy(), path.copy()
    return best_order, best_path


def region_limit_line_search(
    region_criterion: RegionCriterion | None,
    initial_points: ArrayLike,
    directions: ArrayLike,
    design_space: Box,
    *,
    max_iterations: int = 20,
    first_search: str = "bracketing",
    tolerance: float | None = None,
    initial_state: ArrayLike | None = None,
    batch_first_search: bool = False,
) -> tuple[FloatArray, FloatArray | None]:
    """Search bounded rays for an interval with different membership states at its endpoints.

    The function finds two steps with different membership states, then refines their
    interval. It returns the initial-state endpoint first and the changed-state endpoint
    second.

    The predicate is a callback returning true or false for region membership. It receives all
    candidate rows in one call, called vectorized evaluation.

    Parameters
    ----------
    region_criterion : callable or None
        Vectorized predicate returning one Boolean per sample, optionally as the first
        element of a tuple. ``None`` searches only for the box boundary.
    initial_points, directions : array_like
        Equally shaped matrices. Each row defines ``initial + step * direction``.
    design_space : Box
        Inclusive bounds containing all initial points.
    max_iterations : int, default=20
        Maximum iterations in the initial search and binary refinement (repeated interval
        halving).
    first_search : {"bracketing", "linear", "none"}, default="bracketing"
        Initial probing strategy. ``"bracketing"`` starts at the box-boundary step divided
        by ``2**min(max_iterations, 52)`` and doubles toward that boundary. ``"linear"`` uses
        steps spaced by the box-boundary step divided by ``max_iterations``. ``"none"``
        probes only the box boundary before refinement.
    tolerance : float, optional
        Positive absolute step-width stopping tolerance for bisection.
    initial_state : array_like of bool, shape (n_rays,), optional
        Known criterion states at the initial points. None (the default) evaluates the
        criterion at the initial points. A caller that already evaluated these points
        passes their states and saves one criterion call. The states must be the values
        that the criterion returns for these points; a wrong state gives a wrong bracket.
        It requires a ``region_criterion``.
    batch_first_search : bool, default=False
        Evaluate the complete probe ladder of the first search in one criterion call,
        instead of one call per probe step. The ladder has the same probe steps, built by
        the same recurrence, and the search takes the first state change of each ray, so
        the brackets are the same. Bisection is unchanged. This needs a row-independent
        criterion: the state of a point must not depend on the other rows of the call.
        Tradeoff: a default search makes at most 22 calls instead of 42, but the ladder
        also evaluates the probes after an early state change, which the sequential
        search skips, so it evaluates more rows. If a point of the full ladder is not
        finite, the search falls back to the sequential first search, which evaluates
        only the probes it needs. ``first_search="none"`` has one probe, so the option
        changes nothing there.

    Returns
    -------
    inside_step : numpy.ndarray
        Refined endpoint retaining the initial predicate state.
        If no sampled state change was found, this is the box-boundary step.
    outside_step : numpy.ndarray or None
        Refined endpoint with a changed state. Rows without a sampled change are NaN.
        If ``region_criterion`` is absent, this is ``None``.

    Raises
    ------
    TypeError
        If ``first_search`` is not a string.
    ValueError
        If the point and direction shapes disagree with the design space, or a point or
        direction is not finite. Also if an initial point lies outside the design space.
        Also if ``max_iterations`` is not positive or ``first_search`` names no strategy.
        Also if ``tolerance`` is not positive and finite, or the criterion does not return one
        Boolean per sample. Also if ``initial_state`` is not one Boolean per ray, or it is
        given without a ``region_criterion``. Also if a distance to a box face along a
        nonzero direction component, a box-boundary step, or a ray point
        ``initial + step * direction`` is not finite. Rescale the coordinates or the
        direction in that case.

    Notes
    -----
    Repeatedly halving the detected interval is bisection. It preserves the endpoint states and
    narrows their bracket to the tolerance or iteration limit. The initial state can be true or
    false. Endpoint names refer to agreement with that initial state. Bisection also stops
    when every midpoint equals one of its endpoints in floating-point arithmetic, because no
    further halving can change a bracket.

    The bracketing start uses at most 52 halvings. A step below ``2**-52`` of the
    box-boundary step is not resolvable relative to that step, so more halvings would only
    add criterion calls. The start ``maximum * 2**-k`` uses :func:`numpy.ldexp`, which scales
    by a power of two without forming ``2**max_iterations``, so a large ``max_iterations``
    cannot overflow.

    To interpret the bracket as the nearest boundary, membership must change only once along
    the bounded ray. Multiple crossings or narrow intervals can lie between probes. The search
    can then skip an earlier transition or miss every transition. No sampled state change does
    not prove constant membership along the ray.

    Steps are measured in units of each direction vector, so the point at step ``s`` is
    ``initial + s * direction``. A zero direction has a box-boundary step of zero.

    The criterion receives only points inside the inclusive design space. A step never
    exceeds the box-boundary step, so the exact ray point lies in the box, but rounding of
    ``initial + s * direction`` can place a face point a few units in the last place outside
    it. The search clips each finite ray point to the box bounds before every criterion call:
    in the sequential first search, the batched first search, and the bisection. The clip
    changes only such rounded points. Without it, a criterion that maps rows to other
    coordinates can reject a face point; the hit-and-run sampler, for example, then raised a
    domain error for every region that reaches a box face. The Rust hit-and-run chain uses
    the same rule (free coordinates are clipped to ``[0, 1]``).
    """

    initial = as_samples(initial_points)
    direction = as_samples(directions)
    if direction.shape != initial.shape or initial.shape[1] != design_space.dimension:
        raise ValueError("initial points, directions, and design space dimensions must match")
    # Membership needs no violation score. For an outside point, classify still runs first,
    # so a point whose unit coordinate leaves the float64 range keeps its own error.
    if not np.all(design_space.contains(initial)):
        design_space.classify(initial)
        raise ValueError("initial points must lie inside the design space")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    first_search = parse_choice(first_search, ("bracketing", "linear", "none"), name="first_search")
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0.0):
        raise ValueError("tolerance must be positive and finite")
    known_state = None
    if initial_state is not None:
        if region_criterion is None:
            raise ValueError("initial_state requires a region criterion")
        known_state = np.asarray(initial_state)
        if known_state.dtype != np.bool_ or known_state.shape != (initial.shape[0],):
            raise ValueError("initial_state must be a boolean vector with one entry per ray")
    # Distance from each point to the box face that its direction component approaches.
    with np.errstate(over="ignore", invalid="ignore"):
        relevant = np.where(
            direction > 0.0, design_space.upper - initial, initial - design_space.lower
        )
    if np.any(~np.isfinite(relevant[direction != 0.0])):
        raise ValueError(
            "a distance to a box face is not finite, outside the float64 range; rescale the "
            "coordinates"
        )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        limits = relevant / np.abs(direction)
    limits[direction == 0.0] = np.inf
    maximum = np.min(limits, axis=1)
    maximum[np.all(direction == 0.0, axis=1)] = 0.0
    if np.any(~np.isfinite(maximum)):
        raise ValueError(
            "a box-boundary step is not finite, outside the float64 range; rescale the direction"
        )
    if region_criterion is None:
        return maximum, None

    initial_state = (
        _criterion_state(region_criterion, initial) if known_state is None else known_state
    )
    mode = first_search
    if mode == "bracketing":
        # At most 52 halvings: smaller steps are not resolvable relative to the boundary step.
        first_probe = np.ldexp(maximum, -min(max_iterations, 52))
        increments = None
    elif mode == "linear":
        increments = maximum / max_iterations
        first_probe = increments.copy()
    else:
        increments = None
        first_probe = maximum.copy()
    # Every ray point is clipped to these inclusive bounds before the criterion call.
    box_lower = design_space.lower
    box_upper = design_space.upper
    batched = None
    if batch_first_search and mode != "none":
        batched = _batched_first_search(
            region_criterion,
            initial,
            direction,
            initial_state,
            _probe_ladder(first_probe, maximum, increments, max_iterations),
            box_lower,
            box_upper,
        )
    if batched is not None:
        lower, upper, has_boundary = batched
    else:
        lower = np.zeros(initial.shape[0], dtype=np.float64)
        upper = first_probe
        current = _ray_state(region_criterion, initial, upper, direction, box_lower, box_upper)
        has_boundary = current != initial_state
        active = (~has_boundary) & (upper < maximum)
        for _ in range(max_iterations):
            if not np.any(active):
                break
            lower[active] = upper[active]
            if mode == "bracketing":
                upper[active] = np.minimum(2.0 * upper[active], maximum[active])
            elif mode == "linear" and increments is not None:
                upper[active] = np.minimum(upper[active] + increments[active], maximum[active])
            else:
                upper[active] = maximum[active]
            active_indices = np.flatnonzero(active)
            current[active] = _ray_state(
                region_criterion,
                initial[active],
                upper[active],
                direction[active],
                box_lower,
                box_upper,
            )
            has_boundary[active_indices] = current[active_indices] != initial_state[active_indices]
            active = (~has_boundary) & (upper < maximum)
    lower[~has_boundary] = maximum[~has_boundary]
    upper[~has_boundary] = maximum[~has_boundary]
    outside = np.full(initial.shape[0], np.nan, dtype=np.float64)
    boundary_indices = np.flatnonzero(has_boundary)
    if boundary_indices.size:
        low = lower[has_boundary].copy()
        high = upper[has_boundary].copy()
        origin = initial[has_boundary]
        ray = direction[has_boundary]
        state_zero = initial_state[has_boundary]
        for _ in range(max_iterations):
            if tolerance is not None and np.all(high - low <= tolerance):
                break
            middle = low + (high - low) / 2.0
            # A midpoint equal to an endpoint cannot change any bracket.
            if np.all((middle == low) | (middle == high)):
                break
            state = _ray_state(region_criterion, origin, middle, ray, box_lower, box_upper)
            same = state == state_zero
            low[same] = middle[same]
            high[~same] = middle[~same]
        lower[has_boundary] = low
        outside[has_boundary] = high
    return lower, outside


def _probe_ladder(
    first_probe: FloatArray,
    maximum: FloatArray,
    increments: FloatArray | None,
    max_iterations: int,
) -> FloatArray:
    """Return every first-search probe step of each ray, as the sequential search forms them.

    Parameters
    ----------
    first_probe : numpy.ndarray of shape (n_rays,)
        First probe step of each ray.
    maximum : numpy.ndarray of shape (n_rays,)
        Box-boundary step of each ray.
    increments : numpy.ndarray of shape (n_rays,) or None
        Step increment of the linear search. None doubles each step (bracketing).
    max_iterations : int
        Maximum number of probe steps after the first.

    Returns
    -------
    numpy.ndarray of shape (n_rays, n_probes)
        Probe steps in search order. A ray stops at its box-boundary step; the entries
        after its last probe are NaN.

    Notes
    -----
    The recurrence is the one of the sequential search: ``min(2 * step, maximum)`` for
    bracketing and ``min(step + increment, maximum)`` for the linear search. The probe
    steps are therefore bit-identical to the steps that the sequential search evaluates.
    """
    probes = [first_probe]
    active = first_probe < maximum
    for _ in range(max_iterations):
        if not np.any(active):
            break
        step = np.full(first_probe.shape, np.nan)
        previous = probes[-1]
        if increments is None:
            step[active] = np.minimum(2.0 * previous[active], maximum[active])
        else:
            step[active] = np.minimum(previous[active] + increments[active], maximum[active])
        probes.append(step)
        active &= step < maximum
    return np.column_stack(probes)


def _batched_first_search(
    criterion: RegionCriterion,
    origins: FloatArray,
    directions: FloatArray,
    initial_state: BoolArray,
    ladder: FloatArray,
    box_lower: FloatArray,
    box_upper: FloatArray,
) -> tuple[FloatArray, FloatArray, BoolArray] | None:
    """Evaluate a complete probe ladder in one criterion call and bracket the first change.

    Parameters
    ----------
    criterion : callable
        Row-independent region predicate, as for :func:`_criterion_state`.
    origins, directions : numpy.ndarray of shape (n_rays, n_dimensions)
        Ray origins and directions.
    initial_state : numpy.ndarray of bool, shape (n_rays,)
        Criterion state at each origin.
    ladder : numpy.ndarray of shape (n_rays, n_probes)
        Probe steps from :func:`_probe_ladder`; NaN marks no probe.
    box_lower, box_upper : numpy.ndarray of shape (n_dimensions,)
        Inclusive bounds of the design space.

    Returns
    -------
    tuple or None
        ``(lower, upper, has_boundary)``: for each ray with a state change, the probe step
        before the first change (0 for the first probe) and the step of the first change.
        The entries of rays without a change are not used by the caller. None when a
        ladder point is not finite; the caller then runs the sequential first search.

    Notes
    -----
    The ray points use the expression of :func:`_ray_state`, including the clip to the
    inclusive box bounds after the finiteness check. Each point therefore has the bits of
    the point that the sequential search evaluates at the same step.
    """
    rays, columns = np.nonzero(~np.isnan(ladder))
    steps = ladder[rays, columns]
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.multiply(directions[rays], steps[:, None])
        np.add(points, origins[rays], out=points)
    if not np.all(np.isfinite(points)):
        return None
    np.clip(points, box_lower, box_upper, out=points)
    changed = np.zeros(ladder.shape, dtype=np.bool_)
    changed[rays, columns] = _criterion_state(criterion, points) != initial_state[rays]
    has_boundary = np.any(changed, axis=1)
    first = np.argmax(changed, axis=1)
    index = np.arange(ladder.shape[0])
    upper = ladder[index, first]
    lower = np.where(first > 0, ladder[index, np.maximum(first - 1, 0)], 0.0)
    return lower, upper, has_boundary


def _nearest_distances(
    query: FloatArray,
    reference: FloatArray,
    metric: str | DistanceFunction,
    options: Mapping[str, object] | None,
) -> FloatArray:
    """Calculate nearest distances in bounded blocks using the same fixed metric parameters.

    Parameters
    ----------
    query, reference : numpy.ndarray
        Finite coordinate matrices with equal widths. References must have at least one row.
    metric : str or DistanceFunction
        Effective SciPy distance metric or distance function from
        :func:`prepare_distance_metric`.
    options : mapping or None
        Fixed metric parameters for every block.

    Returns
    -------
    numpy.ndarray
        One minimum distance per query row.

    Raises
    ------
    DistanceMetricError
        If a calculated distance is undefined or unrepresentable.

    Notes
    -----
    Each pairwise block holds at most 1024 reference rows and at most ``1024 * 1024``
    distances, so it uses at most 8 MiB of float64 distances. The query rows of a block fill
    this budget: one reference row allows about one million query rows in one block. Running
    minima retain one value per query and preserve dense tie behavior. Each pair distance
    and its minimum do not depend on the block size.
    """
    reference_block = 1024
    query_block = (1024 * 1024) // min(reference.shape[0], reference_block)
    result = np.full(query.shape[0], np.inf)
    for start in range(0, query.shape[0], query_block):
        stop = min(start + query_block, query.shape[0])
        for reference_start in range(0, reference.shape[0], reference_block):
            distances = _distances(
                query[start:stop],
                reference[reference_start : reference_start + reference_block],
                metric,
                options,
            )
            result[start:stop] = np.minimum(result[start:stop], np.min(distances, axis=1))
    return result


def _labels(value: ArrayLike, size: int) -> BoolArray:
    """Require one Boolean label for each sample.

    Parameters
    ----------
    value : array_like
        Candidate label vector.
    size : int
        Number of samples.

    Returns
    -------
    numpy.ndarray
        Boolean vector with ``size`` entries.

    Raises
    ------
    ValueError
        If the labels do not have a Boolean data type, are not one-dimensional, or have
        another length. Numeric zeros and ones are rejected; convert them to Boolean first.
    """
    labels = np.asarray(value)
    if labels.dtype != np.bool_ or labels.ndim != 1 or labels.size != size:
        raise ValueError("labels must be a boolean vector with one entry per sample")
    return np.asarray(labels, dtype=np.bool_)


def _criterion_state(criterion: RegionCriterion, samples: FloatArray) -> BoolArray:
    """Extract the primary region-predicate output and require Boolean state values.

    Parameters
    ----------
    criterion : callable
        Region predicate called once with all ``samples``. A tuple result stores the
        membership mask first; later entries are ignored.
    samples : numpy.ndarray
        Points to classify, one per row.

    Returns
    -------
    numpy.ndarray
        Flattened Boolean membership vector with one entry per sample.

    Raises
    ------
    ValueError
        If the mask does not have a Boolean data type or has another entry count.

    Notes
    -----
    Requiring a Boolean data type keeps a numeric score, such as a signed distance, from being
    read as a membership state.
    """
    value = criterion(samples)
    if isinstance(value, tuple):
        value = value[0]
    state = np.asarray(value)
    if state.dtype != np.bool_ or state.size != samples.shape[0]:
        raise ValueError("region criterion must return one boolean per sample")
    return np.asarray(state.reshape(-1), dtype=np.bool_)


def _ray_state(
    criterion: RegionCriterion,
    origins: FloatArray,
    steps: FloatArray,
    directions: FloatArray,
    box_lower: FloatArray,
    box_upper: FloatArray,
) -> BoolArray:
    """Evaluate the region predicate at the ray points ``origin + step * direction``.

    Parameters
    ----------
    criterion : callable
        Region predicate, as for :func:`_criterion_state`.
    origins, directions : numpy.ndarray
        Ray origins and directions with one ray per row.
    steps : numpy.ndarray
        One step per ray, at most the box-boundary step of that ray.
    box_lower, box_upper : numpy.ndarray
        Inclusive bounds of the design space, one entry per coordinate.

    Returns
    -------
    numpy.ndarray
        One Boolean membership state per ray.

    Raises
    ------
    ValueError
        If a ray point is not finite, before the predicate is called, or if the predicate
        output is invalid.

    Notes
    -----
    The exact ray point lies inside the finite box, because the step never exceeds the box
    limit. Rounding of ``step * direction`` at a face near the float64 limit can still
    overflow. The finiteness check keeps an infinite coordinate from reaching the predicate.
    Rounding can also place a face point a few units in the last place outside the box. The
    function therefore clips each finite point to the inclusive box bounds before the
    predicate call. The clip changes only such rounded points, so the predicate always
    receives in-box rows. A predicate that maps the rows to other coordinates, such as
    :meth:`Box.interpolate` of the hit-and-run sampler, then does not reject a face point.
    The Rust hit-and-run chain applies the same rule: free coordinates are clipped to
    ``[0, 1]``. The clip runs after the finiteness check, so an overflowed coordinate still
    raises instead of becoming a face value.
    The points are formed in one buffer: the product, then the sum in place. Products and
    sums commute exactly, so the points equal ``origins + steps * directions``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.multiply(directions, steps[:, None])
        np.add(points, origins, out=points)
    if not np.all(np.isfinite(points)):
        raise ValueError(
            "a ray point is not finite, outside the float64 range; rescale the coordinates"
        )
    np.clip(points, box_lower, box_upper, out=points)
    return _criterion_state(criterion, points)
