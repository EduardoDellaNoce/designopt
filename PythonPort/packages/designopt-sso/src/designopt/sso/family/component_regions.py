"""Candidate-region capability and normalization for component families.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray


@runtime_checkable
class CandidateRegion(Protocol):
    """Minimal geometry contract required by product-family algorithms."""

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
            Sample-major design values; rows index candidate designs.

        Returns
        -------
        NDArray[np.bool_]
            Boolean membership mask with one entry per design row.
        """
        ...


def common_bounds(regions: Sequence[CandidateRegion]) -> tuple[FloatArray, FloatArray] | None:
    """Return the axis-aligned intersection of region bounds.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[FloatArray, FloatArray] | None
        Intersection box shared by all selected candidate regions.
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

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Smallest box enclosing all selected candidate regions.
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
    """Return normalized classification data for a candidate region."""
    candidate: Any = region
    if hasattr(candidate, "classify"):
        result = candidate.classify(designs)
        if hasattr(result, "is_inside") and hasattr(result, "score"):
            inside = np.asarray(result.is_inside, dtype=np.bool_).reshape(-1)
            score = np.asarray(result.score, dtype=np.float64).reshape(-1)
        elif isinstance(result, tuple) and len(result) >= 2:
            inside = np.asarray(result[0], dtype=np.bool_).reshape(-1)
            score = np.asarray(result[1], dtype=np.float64).reshape(-1)
        else:
            raise TypeError("region classify() must return membership and score")
    elif hasattr(candidate, "contains"):
        inside = np.asarray(candidate.contains(designs), dtype=np.bool_).reshape(-1)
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
    return inside, score


def _candidate_matrix(value: object, dimension: int, name: str) -> FloatArray:
    """Construct or evaluate internal matrix data."""
    candidates = np.asarray(value, dtype=np.float64)
    if candidates.size == 0:
        return np.empty((0, dimension), dtype=np.float64)
    if candidates.ndim == 1:
        candidates = candidates[None, :]
    if candidates.ndim != 2 or candidates.shape[1] != dimension or np.any(~np.isfinite(candidates)):
        raise ValueError(f"{name} must be a finite sample-major matrix")
    return candidates


def _candidate_vector(value: object, size: int, name: str) -> FloatArray:
    """Construct or evaluate internal vector data."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or vector.size != size or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return vector


def _region_existing_samples(region: CandidateRegion, dimension: int) -> FloatArray:
    """Return retained definition rows labeled as inside."""

    candidate: Any = region
    definition = getattr(candidate, "definition", None)
    if (
        definition is not None
        and hasattr(definition, "samples")
        and hasattr(definition, "is_inside")
    ):
        samples = _candidate_matrix(definition.samples, dimension, "region definition samples")
        inside = np.asarray(definition.is_inside, dtype=np.bool_).reshape(-1)
        if inside.shape != (samples.shape[0],):
            raise ValueError("region definition labels must match its samples")
        return samples[inside]
    return np.empty((0, dimension), dtype=np.float64)


def _constraint_values(value: object) -> FloatArray:
    """Build or evaluate internal optimizer constraints."""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("constraint tuple must contain inequality and equality values")
        inequality = np.asarray(value[0], dtype=np.float64).reshape(-1)
        equality = np.asarray(value[1], dtype=np.float64).reshape(-1)
        result = np.concatenate((inequality, np.abs(equality) - 1e-8))
    else:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(result)):
        raise ValueError("constraint_function must return finite values")
    return result


def _region_bounds(region: CandidateRegion) -> tuple[FloatArray, FloatArray]:
    """Return normalized bounds data for a candidate region."""
    candidate: Any = region
    if hasattr(candidate, "lower_bounds") and hasattr(candidate, "upper_bounds"):
        lower = np.asarray(candidate.lower_bounds, dtype=np.float64)
        upper = np.asarray(candidate.upper_bounds, dtype=np.float64)
    elif hasattr(candidate, "bounds"):
        lower = np.asarray(candidate.bounds.lower, dtype=np.float64)
        upper = np.asarray(candidate.bounds.upper, dtype=np.float64)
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
    """Validate regions and raise on contract violations."""
    dimension: int | None = None
    for region in regions:
        lower, _ = _region_bounds(region)
        if dimension is None:
            dimension = lower.size
        elif lower.size != dimension:
            raise ValueError("all candidate regions must have the same dimension")
