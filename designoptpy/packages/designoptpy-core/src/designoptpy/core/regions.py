# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Distance-based sample selection, class-boundary estimation, and line searches along rays.

A distance metric is either a SciPy distance name, as accepted by
:func:`scipy.spatial.distance.cdist`, or a distance function (:class:`DistanceFunction`, also
called a custom metric). Names match under the choice-name rule of
:mod:`designoptpy.core.choices`. An alias, such as ``"se"``, or a ``test_`` form (the SciPy
reference implementation in Python) selects the same metric as its name. The standardized
Euclidean metric (``"seuclidean"``) divides each squared coordinate difference by the variance
``V`` of that coordinate. The Mahalanobis metric (``"mahalanobis"``) uses the inverse covariance
``VI``, so it also accounts for coordinates that vary together.

The operations compute distances in blocks of rows, to bound memory. If SciPy estimated ``V``
or ``VI`` itself, the estimate would change from block to block. :func:`prepare_distance_metric`
therefore estimates them once, from all rows of the operation (the pooled reference
population), and every block uses the same fixed values. The block size then changes memory
use only, not the result. A covariance close to singular is rejected: its inverse has a large
relative error, so distances along its weak direction would be dominated by rounding.

``normalize_dimensions`` maps the bounding box of the pooled points to the unit box before the
distances are computed, so that coordinates with large ranges do not dominate. This affine map
moves the origin. It therefore changes origin-sensitive metrics such as ``"cosine"`` and can
create a zero vector, for which the cosine distance is undefined.

For samples with two class labels, the samples nearest to the opposite class approximate the
class boundary (:func:`closest_points_with_different_labels`). :func:`boundary_samples` joins
these selections over several metrics, so the estimate includes different notions of
proximity. :func:`select_max_distance` and :func:`sort_min_distance` make each choice from the
current distances, without planning later choices. This greedy rule is a heuristic: its result
need not be globally optimal.

A region criterion is a function that receives candidate rows in one call and returns one
Boolean membership state per row, optionally as the first element of a tuple.
:func:`region_limit_line_search` finds where this state changes along a ray
``initial + s * direction``, for steps ``s`` from 0 to the box face (the box-boundary step).
Steps are in units of the direction vector. A first search probes increasing steps until the
state differs from the state at the start, which gives a bracket. Bisection then halves the
bracket repeatedly and keeps one endpoint in each state. The bracket is the nearest boundary
only if the state changes once along the ray: a narrow region or several crossings between two
probes can be missed. A search without a state change does not prove that the state is
constant along the ray.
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
        SciPy distance name, alias, or ``test_`` name.

    Returns
    -------
    str
        The matched name as SciPy spells it, for example ``"euclidean"`` for ``"Euclidean"`` and
        ``"test_euclidean"`` for ``"TEST-EUCLIDEAN"``. An alias stays an alias. The misspelling
        ``"chebychev"`` becomes ``"chebyshev"``.

    Raises
    ------
    ValueError
        If ``metric`` names no SciPy distance. The message lists the valid names.
    """
    name = parse_choice(metric, _SCIPY_METRIC_NAMES, name="metric")
    return "chebyshev" if name == "chebychev" else name


class DistanceMetricError(ValueError):
    """A distance is NaN, infinite, or negative, so points cannot be ranked by it.

    Choose a metric that is defined on the data, disable ``normalize_dimensions`` for an
    origin-sensitive metric, or rescale the coordinates.
    """


class DistanceFunction(Protocol):
    """Interface of a custom distance metric between two blocks of point rows.

    A distance function can replace a SciPy distance name in
    :func:`closest_points_with_different_labels`, :func:`boundary_samples`,
    :func:`select_max_distance`, :func:`sort_min_distance`, and :func:`prepare_distance_metric`.
    A class or function satisfies this protocol without inheriting from it. The contract:

    - The inputs are two ``float64`` matrices ``(n_first, d)`` and ``(n_second, d)`` in the
      coordinates of the operation, after any normalization. They are read-only views.
    - The function returns ``(n_first, n_second)`` finite nonnegative distances. Entry ``(i, j)``
      is the distance from row ``i`` of ``first`` to row ``j`` of ``second``.
    - Each entry must depend only on its own two rows. The operations pass blocks of rows of any
      size, so this makes the selections independent of the block size.

    Bind extra settings with a closure or ``functools.partial``. The operations check every
    returned distance: a wrong shape raises ``ValueError``, and NaN, infinity, or a negative entry
    raises :class:`DistanceMetricError`.
    """

    def __call__(self, first: FloatArray, second: FloatArray, /) -> ArrayLike:
        """Return the distance from every row of ``first`` to every row of ``second``.

        Parameters
        ----------
        first : numpy.ndarray
            Read-only ``float64`` matrix of shape ``(n_first, d)``, one point per row.
        second : numpy.ndarray
            Read-only ``float64`` matrix of shape ``(n_second, d)``, one point per row.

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
    """Select each sample that is the nearest opposite-label sample of some sample.

    Parameters
    ----------
    samples : array_like
        Finite points, one per row.
    labels : array_like of bool
        One Boolean label per row.
    metric : str or DistanceFunction, default="euclidean"
        SciPy distance name or distance function (see the module docstring).
    distance_options : mapping or None, default=None
        Keyword arguments of a named metric. ``V`` and ``VI`` go only to their own metrics, as
        in :func:`prepare_distance_metric`. A distance function accepts only ``V`` and ``VI``,
        which it ignores. None estimates ``V`` or ``VI`` from all samples when the metric needs
        them.
    maximum_pairwise_distances : int or None, default=1000000
        Largest number of distances in one block, at least 1. Tradeoff: a smaller block uses
        less memory and more distance calls, with the same result. None computes all distances
        between the two classes in one block.

    Returns
    -------
    numpy.ndarray
        Boolean mask over the rows. For each sample, its nearest sample of the opposite label is
        True. A tie selects the lower row index. Input with one label only gives an all-False
        mask.

    Raises
    ------
    ValueError
        If a sample is not finite, the labels are not one Boolean per row,
        ``maximum_pairwise_distances`` is not None or a positive integer, or the metric settings
        are invalid, as for :func:`prepare_distance_metric`. Also if a distance function returns
        another shape than its block.
    TypeError
        If ``distance_options`` is not a mapping or None.
    DistanceMetricError
        If a distance is undefined, negative, or not representable.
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
    """Estimate a class boundary from the nearest opposite-label samples under several metrics.

    Parameters
    ----------
    samples : array_like
        Finite points, one per row.
    labels : array_like of bool
        One Boolean label per row.
    metrics : sequence of str or DistanceFunction, optional
        Metrics of the union: SciPy distance names, distance functions, or both. The default is
        ``("euclidean", "seuclidean", "cityblock", "chebyshev", "mahalanobis")``.
    distance_options : mapping or None, default=None
        One shared mapping of metric keyword arguments. ``V`` goes only to ``"seuclidean"`` and
        ``VI`` only to ``"mahalanobis"``, in any spelling. Every other key goes to every named
        metric, so a list with a distance function accepts only ``V`` and ``VI``. None estimates
        ``V`` and ``VI`` from all samples.
    maximum_pairwise_distances : int or None, default=1000000
        Largest number of distances in one block of one metric, at least 1. None computes each
        distance matrix in one block.

    Returns
    -------
    numpy.ndarray
        Boolean mask: the union of the :func:`closest_points_with_different_labels` selections
        for ``metrics``.

    Raises
    ------
    ValueError
        If an input or a metric setting is invalid, as for
        :func:`closest_points_with_different_labels`. Singular pooled statistics raise; remove
        ``"seuclidean"`` and ``"mahalanobis"`` from ``metrics``, or supply ``V`` or ``VI``.
    TypeError
        If ``distance_options`` is not a mapping or None.
    DistanceMetricError
        If a distance is undefined, negative, or not representable.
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
    """Return the checked distance matrix of two row blocks.

    Parameters
    ----------
    first, second : numpy.ndarray
        Point matrices of equal width, one point per row.
    metric : str or DistanceFunction
        SciPy name as :func:`prepare_distance_metric` returns it, or a distance function.
    options : mapping or None
        Fixed keyword arguments from :func:`prepare_distance_metric`. A distance function
        receives none.

    Returns
    -------
    numpy.ndarray
        Finite nonnegative matrix of shape ``(n_first, n_second)``. Zero distances stay.

    Raises
    ------
    ValueError
        If a distance function returns complex values or another shape.
    DistanceMetricError
        If a distance is NaN, infinite, or negative.

    Notes
    -----
    A distance function receives read-only views, so it cannot change the coordinates of the
    operation by accident.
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
    """Typed form for a metric name; the implementation below documents the function."""
    ...


@overload
def prepare_distance_metric(
    samples: ArrayLike,
    metric: DistanceFunction,
    distance_options: Mapping[str, object] | None = None,
) -> tuple[DistanceFunction, dict[str, object]]:
    """Typed form for a distance function; the implementation below documents the function."""
    ...


def prepare_distance_metric(
    samples: ArrayLike,
    metric: str | DistanceFunction,
    distance_options: Mapping[str, object] | None = None,
) -> tuple[str | DistanceFunction, dict[str, object]]:
    """Fix the metric parameters of an operation from one pooled reference population.

    The module docstring explains why the parameters are fixed. The function estimates ``V`` or
    ``VI`` once, if the metric needs them and the caller does not supply them. It never replaces
    the metric.

    Parameters
    ----------
    samples : array_like
        Finite coordinates of all rows of the operation, one per row. Normalize them first, if
        the operation normalizes, and use the same coordinates and the returned parameters for
        every block.
    metric : str or DistanceFunction
        SciPy distance name, alias, or ``test_`` form, under the choice-name rule; or a
        :class:`DistanceFunction`. An alias or a ``test_`` form gets the preparation and checks
        of its metric, so ``"se"`` and ``"test_seuclidean"`` prepare like ``"seuclidean"``.
    distance_options : mapping or None, default=None
        Metric keyword arguments. A supplied ``V`` (finite positive variances) or ``VI`` (inverse
        covariance that passes the matrix test in the Notes) is used as given. Only
        ``"seuclidean"`` uses ``V`` and only ``"mahalanobis"`` uses ``VI``, in any spelling; the
        other metrics ignore them without a check. A distance function accepts only ``V`` and
        ``VI``, which it ignores.

    Returns
    -------
    metric : str or DistanceFunction
        The matched SciPy name in its SciPy spelling, for example ``"seuclidean"`` for
        ``"SEuclidean"`` and ``"se"`` for ``"SE"``. The misspelling ``"chebychev"`` becomes
        ``"chebyshev"``. A distance function is returned unchanged.
    options : dict
        Fixed keyword arguments for :func:`scipy.spatial.distance.cdist`, with ``V`` only for
        ``"seuclidean"`` and ``VI`` only for ``"mahalanobis"``. Empty for a distance function.

    Raises
    ------
    ValueError
        If ``metric`` is neither nonempty text nor callable, or names no SciPy distance (the
        message lists the valid names), or a sample is not finite. Also if a distance function
        comes with an option other than ``V`` and ``VI``; bind its settings with a closure
        instead. Also if a supplied ``V`` has the wrong shape or a variance that is not positive
        and finite, or a supplied ``VI`` has the wrong shape or fails the matrix test. Also if
        a pooled variance is not positive and finite, or a pooled covariance fails the matrix
        test; the message names the metric and suggests an explicit metric such as
        ``"euclidean"``.
    TypeError
        If ``distance_options`` is not a mapping or None.

    Notes
    -----
    The pooled variance and covariance use the unbiased ``n - 1`` divisor. Fewer than two rows
    give a zero estimate, which counts as singular.

    A covariance or a supplied ``VI`` passes the matrix test if:

    - it is finite;
    - it is symmetric within ``100 * spacing(max|matrix|)``;
    - it has a Cholesky factorization, which exists exactly for a symmetric positive-definite
      matrix;
    - its reciprocal 1-norm condition number ``1 / cond(matrix, 1)`` is above ``100 * eps``,
      where ``eps`` is the machine epsilon.

    A matrix and its inverse have the same condition number, so the test applies equally to a
    covariance and to ``VI``. ``V`` and ``VI`` go only to their own metric, so one shared option
    mapping stays valid for a list of metrics, as in :func:`boundary_samples`; SciPy would reject
    them as unexpected keywords of another metric.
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
    """Return why a square matrix fails the matrix test of :func:`prepare_distance_metric`, or "".

    An empty matrix passes. A failure gives a short reason for the error message: ``"not
    finite"``, ``"not symmetric"``, ``"not positive definite"``, or ``"ill-conditioned"``.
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
    """Select query rows one at a time, each farthest from the references and the earlier choices.

    Each step chooses the query row whose nearest distance to the current reference set is
    largest; the chosen row then joins the reference set. This greedy rule need not maximize the
    overall separation.

    Parameters
    ----------
    reference, query : array_like
        Point matrices of equal width, one point per row. ``reference`` can have zero rows.
    n_select : int or None, default=None
        Number of query rows to select, in ``[0, n_query]``. None selects all rows.
    normalize_dimensions : bool, default=True
        True maps the bounding box of the pooled rows to the unit box first (see the module
        docstring). Use False when the origin of the coordinates is meaningful.
    metric : str or DistanceFunction, default="euclidean"
        SciPy distance name or distance function. A distance function receives blocks of query
        rows against the references, then the query rows against each selected row.
    distance_options : mapping or None, default=None
        Metric keyword arguments, as in :func:`prepare_distance_metric`. None estimates ``V`` or
        ``VI`` once from the pooled reference and query rows, after normalization.

    Returns
    -------
    numpy.ndarray
        ``n_select`` distinct zero-based query-row indices, in selection order. A tie selects the
        lowest index. Without reference rows, the first choice is query row 0.

    Raises
    ------
    ValueError
        If the widths differ, ``n_select`` is not an integer in ``[0, n_query]``, a point is not
        finite, or the metric settings are invalid. Also if a distance function returns another
        shape than its block.
    DistanceMetricError
        If a distance is undefined, negative, or not representable.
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
    """Order samples along a nearest-neighbor path with the shortest longest segment.

    From each tested start row, the function builds a path that always moves to the nearest
    unvisited sample, and returns the path whose longest segment is shortest. This greedy rule
    does not guarantee a globally optimal path.

    Parameters
    ----------
    query : array_like
        Finite points, one per row.
    n_initial_points : int or None, default=None
        Number of leading rows tried as start, clipped to ``[1, n_samples]``. None tries all
        rows. Tradeoff: fewer starts cost less work but can give a worse path.
    normalize_dimensions : bool, default=True
        True maps the bounding box of the rows to the unit box first (see the module
        docstring). Use False when the origin of the coordinates is meaningful.
    metric : str or DistanceFunction, default="euclidean"
        SciPy distance name or distance function. A distance function receives all rows twice,
        in one ``(n, n)`` call.
    distance_options : mapping or None, default=None
        Metric keyword arguments, as in :func:`prepare_distance_metric`.

    Returns
    -------
    order : numpy.ndarray
        Zero-based row indices of the best path.
    path_distance : numpy.ndarray
        Distance of each row from the preceding row of the path; the first entry is zero.

    Raises
    ------
    ValueError
        If ``n_initial_points`` is not an integer, a point is not finite, or the metric settings
        are invalid. Also if a distance function returns another shape than ``(n, n)``.
    DistanceMetricError
        If a distance is undefined, negative, or not representable.

    Notes
    -----
    The starts are tried in row order. Equal longest segments keep the earlier start, and equal
    nearest distances choose the lower row index. A start stops as soon as one of its segments
    reaches the longest segment of the best earlier path, because it can no longer replace that
    path. The full distance matrix is kept in memory, so memory grows with the square of the row
    count.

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
    """Find, along bounded rays, a bracket where the region criterion changes state.

    The module docstring explains the search and its limits.

    Parameters
    ----------
    region_criterion : callable or None
        Region criterion (see the module docstring). None finds only the box-boundary step.
    initial_points, directions : array_like
        Matrices of equal shape, one ray per row: ``initial + step * direction``.
    design_space : Box
        Bounds, included, that contain all initial points.
    max_iterations : int, default=20
        Largest number of probes after the first, and of bisection steps, at least 1.
    first_search : {"bracketing", "linear", "none"}, default="bracketing"
        First search. ``"bracketing"`` starts at the box-boundary step divided by
        ``2**min(max_iterations, 52)`` and doubles the step up to the box-boundary step.
        ``"linear"`` adds the box-boundary step divided by ``max_iterations`` at each probe.
        ``"none"`` probes only the box-boundary step.
    tolerance : float or None, default=None
        Bisection stops when every bracket is at most this wide, positive and finite. None sets
        no tolerance, so bisection runs up to ``max_iterations`` steps.
    initial_state : array_like of bool or None, default=None
        Known criterion states at the initial points, shape ``(n_rays,)``. None evaluates the
        criterion there. Passing known states saves one criterion call, but a wrong state gives
        a wrong bracket. It requires a ``region_criterion``.
    batch_first_search : bool, default=False
        True evaluates all probes of the first search in one criterion call instead of one call
        per probe. The probes and the brackets are the same; bisection does not change. It
        requires a criterion whose state of a point does not depend on the other rows of the
        call. Tradeoff: the default search then makes at most 22 calls instead of 42, but it
        also evaluates the probes after an early state change, so more rows. If a probe point is
        not finite, the search uses the sequential first search. It has no effect with
        ``first_search="none"``.

    Returns
    -------
    inside_step : numpy.ndarray
        Bracket endpoint with the initial state, one step per ray. Without a state change, the
        box-boundary step.
    outside_step : numpy.ndarray or None
        Bracket endpoint with the changed state, NaN for a ray without a state change. None if
        ``region_criterion`` is None.

    Raises
    ------
    TypeError
        If ``first_search`` is not a string.
    ValueError
        If the shapes of the points, directions, and design space disagree, a point or direction
        is not finite, or an initial point lies outside the design space. Also if
        ``max_iterations`` is below 1, ``first_search`` names no strategy, ``tolerance`` is not
        positive and finite, the criterion does not return one Boolean per row, or
        ``initial_state`` is not one Boolean per ray or comes without a ``region_criterion``.
        Also if a distance to a box face, a box-boundary step, or a ray point is not finite;
        rescale the coordinates or the direction then.

    Notes
    -----
    Bisection also stops when every midpoint equals one of its endpoints in floating-point
    arithmetic, because no further halving can change a bracket. The bracketing start uses at
    most 52 halvings: a smaller step cannot be resolved relative to the box-boundary step, so
    more halvings would only add criterion calls. A zero direction has a box-boundary step of 0.

    The exact ray point lies in the box, but rounding of ``initial + s * direction`` can place a
    point on a face a few units in the last place outside it. Every finite ray point is clipped to
    the box before the criterion call, so the criterion receives only in-box rows. A criterion that
    maps rows to other coordinates then does not reject a face point.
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
    """Return all first-search probe steps of each ray, as the sequential search forms them.

    Parameters
    ----------
    first_probe : numpy.ndarray of shape (n_rays,)
        First probe step of each ray.
    maximum : numpy.ndarray of shape (n_rays,)
        Box-boundary step of each ray.
    increments : numpy.ndarray of shape (n_rays,) or None
        Step increment of the linear search. None doubles each step (bracketing).
    max_iterations : int
        Largest number of probe steps after the first.

    Returns
    -------
    numpy.ndarray of shape (n_rays, n_probes)
        Probe steps in search order. A ray stops at its box-boundary step; the entries after its
        last probe are NaN.

    Notes
    -----
    The recurrence equals that of the sequential search, so the probe steps are bit-identical to
    the steps that it evaluates.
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
    """Evaluate a full probe ladder in one criterion call and bracket the first state change.

    Parameters
    ----------
    criterion : callable
        Row-independent region criterion.
    origins, directions : numpy.ndarray of shape (n_rays, n_dimensions)
        Ray origins and directions.
    initial_state : numpy.ndarray of bool, shape (n_rays,)
        Criterion state at each origin.
    ladder : numpy.ndarray of shape (n_rays, n_probes)
        Probe steps from :func:`_probe_ladder`; NaN marks no probe.
    box_lower, box_upper : numpy.ndarray of shape (n_dimensions,)
        Bounds of the design space.

    Returns
    -------
    tuple or None
        ``(lower, upper, has_boundary)``: for each ray with a state change, the probe step before
        the first change (0 for the first probe) and the step of the first change. The entries of
        rays without a change are not used. None if a ladder point is not finite.

    Notes
    -----
    The points use the expression and the clip of :func:`_ray_state`, so each point has the bits
    of the point that the sequential search evaluates at the same step.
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
    """Return the distance from each query row to its nearest reference row, computed in blocks.

    Parameters
    ----------
    query, reference : numpy.ndarray
        Finite point matrices of equal width. ``reference`` has at least one row.
    metric : str or DistanceFunction
        Metric from :func:`prepare_distance_metric`.
    options : mapping or None
        Fixed metric parameters of every block.

    Returns
    -------
    numpy.ndarray
        One minimum distance per query row.

    Raises
    ------
    DistanceMetricError
        If a distance is undefined or not representable.

    Notes
    -----
    A block holds at most 1024 reference rows and ``1024 * 1024`` distances (8 MiB of
    ``float64``). Each distance and each minimum are independent of the block size.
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
    """Return the labels as a Boolean vector with one entry per sample.

    Raises
    ------
    ValueError
        If the labels are not a one-dimensional Boolean array of length ``size``. Numeric zeros
        and ones are rejected; convert them to Boolean first.
    """
    labels = np.asarray(value)
    if labels.dtype != np.bool_ or labels.ndim != 1 or labels.size != size:
        raise ValueError("labels must be a boolean vector with one entry per sample")
    return np.asarray(labels, dtype=np.bool_)


def _criterion_state(criterion: RegionCriterion, samples: FloatArray) -> BoolArray:
    """Call the region criterion once and return its Boolean states as a flat vector.

    Parameters
    ----------
    criterion : callable
        Region criterion. Of a tuple result, only the first entry is used.
    samples : numpy.ndarray
        Points to classify, one per row.

    Returns
    -------
    numpy.ndarray
        One Boolean state per sample.

    Raises
    ------
    ValueError
        If the states do not have a Boolean data type or have another entry count.

    Notes
    -----
    The Boolean data type is required so that a numeric score, such as a signed distance, is not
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
    """Return the region-criterion state at the ray points ``origin + step * direction``.

    Parameters
    ----------
    criterion : callable
        Region criterion.
    origins, directions : numpy.ndarray
        Ray origins and directions, one ray per row.
    steps : numpy.ndarray
        One step per ray, at most its box-boundary step.
    box_lower, box_upper : numpy.ndarray
        Bounds of the design space, one entry per coordinate.

    Returns
    -------
    numpy.ndarray
        One Boolean state per ray.

    Raises
    ------
    ValueError
        If a ray point is not finite (checked before the criterion call), or the criterion
        result is invalid.

    Notes
    -----
    Near the ``float64`` limit, rounding of ``step * direction`` can overflow at a face. The
    finiteness check runs before the clip to the box (see :func:`region_limit_line_search`), so
    an overflowed coordinate raises instead of becoming a face value.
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
