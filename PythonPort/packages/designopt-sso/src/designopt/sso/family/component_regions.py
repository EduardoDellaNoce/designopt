"""Validate region capabilities and normalize component-family inputs.

Family algorithms require bounded membership queries from each region.
Built-in candidate regions and family-only adapters provide these input and result rules.
Numeric validation checks samples, bounds, labels, and constraint residuals before search work.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, as_float_array
from designopt.sso.regions.base import RegionClassification, RegionQuery, _binary_labels


@runtime_checkable
class FamilyRegionQuery(Protocol):
    """Alternative family-only bounds/contains membership query input and result rules.

    Expose finite lower and upper bounds plus row-aligned membership through contains. These
    capabilities support bounded intersection search without requiring region sampling or trimming.

    Built-in Python box, hull, planar, corner and analytical regions implement RegionQuery
    directly. User adapters may instead provide these lower/upper and contains
    queries. This capability requires no sampling or trimming operations.

    Objects qualify by providing these bounds and membership methods. This is structural typing;
    Protocol declares the required interface.
    """

    @property
    def lower_bounds(self) -> FloatArray:
        """Return the candidate region's lower design bounds.

        Returns
        -------
        FloatArray
            Lower bound for every decision variable in optimizer order.
        """
        ...

    @property
    def upper_bounds(self) -> FloatArray:
        """Return the candidate region's upper design bounds.

        Returns
        -------
        FloatArray
            Upper bound for every decision variable in optimizer order.
        """
        ...

    def contains(self, designs: FloatArray) -> NDArray[np.bool_]:
        """Return a row-aligned mask of designs contained in the region.

        Parameters
        ----------
        designs : FloatArray
            Design values with one candidate design per row.

        Returns
        -------
        NDArray[np.bool_]
            Boolean membership mask with one entry per design row.
        """
        ...


@runtime_checkable
class ScoredFamilyRegionQuery(FamilyRegionQuery, Protocol):
    """Family adapter that additionally supplies its own geometric ranking score.

    Add classify to the family membership input and result rules. Its returned score preserves the
    adapter's own
    geometric ranking instead of the fallback bounding-box score.
    """

    def classify(self, samples: object) -> RegionClassification | tuple[object, object]:
        """Return row-aligned membership and score, preserving the adapter's ranking.

        Parameters
        ----------
        samples : object
            Sample-major designs with shape ``(n_samples, n_variables)``.

        Returns
        -------
        RegionClassification or tuple
            One membership value and one real ranking score per sample row.
            Membership is authoritative; a satisfying score cannot override rejection.
        """
        ...


type CandidateRegion = RegionQuery | FamilyRegionQuery
"""Bounded read-only membership capability accepted by family algorithms."""


def common_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray] | None:
    """Return the axis-aligned intersection of region bounds.

    Take the largest lower bound and smallest upper bound in each coordinate. If any interval is
    empty, return None. For nonconvex regions, a nonempty outer intersection box does not prove a
    common design.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Intersection box shared by all selected candidate regions.

    Raises
    ------
    TypeError
        A region lacks the required bounds capability.
    ValueError
        No regions are supplied or their bound vectors are invalid or incompatible.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    bounds = [_region_bounds(region) for region in regions]
    lower = np.max(np.vstack([entry[0] for entry in bounds]), axis=0)
    upper = np.min(np.vstack([entry[1] for entry in bounds]), axis=0)
    if np.any(lower > upper):
        return None
    return lower, upper


def all_inclusive_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray]:
    """Return the smallest axis-aligned box containing every region bound.

    Take the smallest lower bound and largest upper bound in each coordinate. The resulting envelope
    supports sampling across all regions but can contain points outside every region.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Smallest box enclosing all selected candidate regions.

    Raises
    ------
    TypeError
        A region lacks the required bounds capability.
    ValueError
        No regions are supplied or their bound vectors are invalid or incompatible.
    """
    if not regions:
        raise ValueError("at least one candidate region is required")
    return (
        np.min(np.vstack([_region_bounds(region)[0] for region in regions]), axis=0),
        np.max(np.vstack([_region_bounds(region)[1] for region in regions]), axis=0),
    )


def _region_classification(
    region: CandidateRegion,
    designs: FloatArray,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Return a membership mask and score for every design row.

    Use classify when the region provides it. Otherwise use contains and a normalized bounding-box
    score. Force fallback scores nonpositive for inside rows and positive for outside rows. Validate
    that both arrays match the design row count.
    Membership remains authoritative. A rejected membership with a satisfying score receives
    positive infinity so downstream score aggregation cannot hide physical rejection.
    """
    candidate = region
    if isinstance(candidate, (RegionQuery, ScoredFamilyRegionQuery)):
        result = candidate.classify(designs)
        if isinstance(result, RegionClassification):
            inside = _binary_labels(result.is_inside, designs.shape[0])
            score = as_float_array(result.score, name="region score").reshape(-1)
        elif isinstance(result, tuple) and len(result) >= 2:
            inside = _binary_labels(result[0], designs.shape[0])
            score = as_float_array(result[1], name="region score").reshape(-1)
        else:
            raise TypeError("region classify() must return membership and score")
    elif isinstance(candidate, FamilyRegionQuery):
        inside = _binary_labels(candidate.contains(designs), designs.shape[0])
        lower, upper = _region_bounds(region)
        scale = np.maximum(upper - lower, np.finfo(np.float64).eps)
        envelope_score = np.max(
            np.maximum((lower - designs) / scale, (designs - upper) / scale),
            axis=1,
        )
        score = np.where(inside, np.minimum(envelope_score, 0.0), np.maximum(envelope_score, 1.0))
    else:
        raise TypeError("candidate regions must expose contains() or classify()")
    if inside.shape != (designs.shape[0],) or score.shape != inside.shape:
        raise ValueError("candidate region returned invalid classification arrays")
    if np.any(np.isnan(score)):
        raise ValueError("region score must not contain NaN")
    # Membership includes physical validity. A satisfying ranking value cannot override rejection.
    score = np.where(~inside & (score <= 0.0), np.inf, score)
    return inside & ~np.isposinf(score), score


def _candidate_matrix(value: object, dimension: int, name: str) -> FloatArray:
    """Return finite candidate designs with one design per row.

    Convert a one-dimensional design to one row and preserve an empty matrix with the required
    width. Reject mismatched widths or NaN or infinite values so region operations use consistent
    coordinates.
    """
    candidates = as_float_array(value, name=name)
    if candidates.ndim == 2 and candidates.shape[1] != dimension:
        raise ValueError(f"{name} width must match the region dimension")
    if candidates.size == 0:
        return np.empty((0, dimension), dtype=np.float64)
    if candidates.ndim == 1:
        candidates = candidates[None, :]
    if candidates.ndim != 2 or candidates.shape[1] != dimension or np.any(~np.isfinite(candidates)):
        raise ValueError(f"{name} must be a finite sample-major matrix")
    return candidates


def _candidate_vector(value: object, size: int, name: str) -> FloatArray:
    """Return a finite one-dimensional vector with the required length.

    Reject other shapes rather than flattening them. This preserves the expected design-coordinate
    layout at optimizer boundaries.
    """
    vector = as_float_array(value, name=name)
    if vector.ndim != 1 or vector.size != size or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return vector


def _region_existing_samples(region: CandidateRegion, dimension: int) -> FloatArray:
    """Return retained definition samples marked inside the region.

    Validate sample width and the row-aligned membership labels. If the region has no retained
    sample definition, return an empty matrix with the requested width.
    """

    candidate = region
    definition = getattr(candidate, "definition", None)
    if (
        definition is not None
        and hasattr(definition, "samples")
        and hasattr(definition, "is_inside")
    ):
        samples = _candidate_matrix(definition.samples, dimension, "region definition samples")
        inside = _binary_labels(definition.is_inside, samples.shape[0])
        if inside.shape != (samples.shape[0],):
            raise ValueError("region definition labels must match its samples")
        return samples[inside]
    return np.empty((0, dimension), dtype=np.float64)


def _constraint_values(value: object, *, inequality_tolerance: float = 0.0) -> FloatArray:
    """Normalize signed family constraints to residuals that are feasible at or below zero.

    Plain arrays represent inequalities. A two-item tuple represents inequality
    and equality arrays; equality is feasible within absolute tolerance 1e-8.
    Both box and component family workflows use this boundary.
    Negative-infinity inequalities are inactive. Positive infinity rejects a design.
    Infinite equalities reject a design through their absolute residual. NaN remains an error.

    Parameters
    ----------
    value : object
        Real inequality array or an inequality/equality tuple.
    inequality_tolerance : float, default=0.0
        Nonnegative absolute allowance for inequality residuals. Final family
        qualification uses 1e-8. Common-design searches retain the strict default.
        Compare the returned residuals with zero; do not add another tolerance.

    Returns
    -------
    FloatArray
        Flattened inequality residuals followed by tolerance-adjusted absolute
        equality residuals, when supplied.
    """
    if not np.isfinite(inequality_tolerance) or inequality_tolerance < 0.0:
        raise ValueError("inequality_tolerance must be finite and nonnegative")
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("constraint tuple must contain inequality and equality values")
        inequality = as_float_array(value[0], name="constraint inequality").reshape(-1)
        equality = as_float_array(value[1], name="constraint equality").reshape(-1)
        result = np.concatenate((inequality - inequality_tolerance, np.abs(equality) - 1e-8))
    else:
        result = (
            as_float_array(value, name="constraint_function").reshape(-1) - inequality_tolerance
        )
    if np.any(np.isnan(result)):
        raise ValueError("constraint_function must not contain NaN")
    return result


def _region_bounds(region: CandidateRegion) -> tuple[FloatArray, FloatArray]:
    """Return finite ordered lower and upper region bounds.

    Read lower_bounds and upper_bounds from family adapters, or bounds from built-in Python
    region-query
    objects. Require equal vector shapes so every coordinate has one valid interval.
    """
    candidate = region
    if isinstance(candidate, FamilyRegionQuery):
        lower = as_float_array(candidate.lower_bounds, name="region lower_bounds")
        upper = as_float_array(candidate.upper_bounds, name="region upper_bounds")
    elif isinstance(candidate, (RegionQuery, ScoredFamilyRegionQuery)):
        lower = as_float_array(candidate.bounds.lower, name="region lower_bounds")
        upper = as_float_array(candidate.bounds.upper, name="region upper_bounds")
    else:
        raise TypeError("candidate regions must expose bounds or lower/upper_bounds")
    if (
        lower.ndim != 1
        or upper.shape != lower.shape
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower > upper)
    ):
        raise ValueError("candidate-region bounds must be finite ordered vectors")
    return lower, upper


def _validate_regions(regions: Sequence[CandidateRegion]) -> None:
    """Require all supplied regions to use the same coordinate dimension.

    Read and validate each region's bounds before comparing widths. Shared-design searches can
    intersect regions only in one common design space.
    """
    dimension: int | None = None
    for region in regions:
        lower, _ = _region_bounds(region)
        if dimension is None:
            dimension = lower.size
        elif lower.size != dimension:
            raise ValueError("all candidate regions must have the same dimension")
