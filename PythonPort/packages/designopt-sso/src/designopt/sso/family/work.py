"""Estimate and limit work during product-family grouping.

Pattern checks and common-design searches have separate counters and limits.
Counters advance at operation boundaries, including cached queries where specified.
Cooperative cancellation stops work before the next operation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GroupingWorkPlan:
    """Store exact pair counts and conservative subset and memory estimates.

    The plan describes possible operation counts and owned memory estimates before search.
    Configured function
    and caller-region allocations remain outside these estimates.

    Attributes
    ----------
    number_variants : int
        Number of supplied product regions.
    pair_searches : int
        Possible distinct pair searches before cached results are considered.
    subset_patterns : int
        Possible nonempty subset patterns, not an allocation request.
    retained_geometry_bytes : int
        Owned byte-valued compatibility matrix bytes. Caller region and solver
        allocations are excluded.
    maximum_sample_rows, maximum_classification_cells : int
        Random grouping proposal rows and row-by-region classification cells.
    peak_work_bytes : int
        Estimated owned random-batch intermediates; configured function allocations excluded.

    Raises
    ------
    ValueError
        A count or byte estimate is Boolean, noninteger, or negative.
    """

    number_variants: int
    pair_searches: int
    subset_patterns: int
    retained_geometry_bytes: int
    maximum_sample_rows: int = 0
    maximum_classification_cells: int = 0
    peak_work_bytes: int = 0

    def __post_init__(self) -> None:
        """Validate nonnegative integer counts and allocation estimates."""
        for name in (
            "number_variants",
            "pair_searches",
            "subset_patterns",
            "retained_geometry_bytes",
            "maximum_sample_rows",
            "maximum_classification_cells",
            "peak_work_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    @classmethod
    def for_variants(cls, count: int) -> GroupingWorkPlan:
        """Estimate pair searches, nonempty subsets, and compatibility-matrix bytes.

        For count variants, there are count*(count-1)//2 distinct pairs and 2**count-1 nonempty
        subsets. Python integer arithmetic avoids overflow in these counts. The subset count
        describes possible work rather than an allocation request.

        Parameters
        ----------
        count : int
            Nonnegative number of product variants.

        Returns
        -------
        GroupingWorkPlan
            Pair and subset counts, plus bytes for one uint8 compatibility matrix.

        Raises
        ------
        ValueError
            The count is Boolean, noninteger, or negative.
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        return cls(count, count * (count - 1) // 2, 2**count - 1, count * count)

    @classmethod
    def for_random(
        cls, count: int, dimension: int, samples: int, attempts: int
    ) -> GroupingWorkPlan:
        """Plan bounded random grouping batches and their owned peak arrays.

        Bound proposal rows by the maximum number of grouping passes and attempts. Count row-region
        classifications separately from rows. Estimate peak temporary-array bytes for one sampling
        batch.

        Parameters
        ----------
        count, dimension, samples, attempts : int
            Nonnegative region, variable, batch-row and per-group attempt counts.

        Returns
        -------
        GroupingWorkPlan
            Worst-case row work, classification cells and peak owned byte estimate.

        Raises
        ------
        ValueError
            A count is Boolean, noninteger, or negative.
        """
        for name, value in (
            ("count", count),
            ("dimension", dimension),
            ("samples", samples),
            ("attempts", attempts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        rows = count * samples * attempts
        cells = count * (count + 1) // 2 * samples * attempts
        peak = samples * (dimension * 8 + count * 32 + 32)
        return cls(count, 0, 0, 0, rows, cells, peak)


class GroupingLimitReachedError(RuntimeError):
    """Cooperative cancellation or an exact grouping operation cap was reached."""


@dataclass(slots=True)
class GroupingWorkState:
    """Run-local operation counters checked before each owned pattern search.

    Pattern checks include cache lookups; common-design searches count actual
    finder invocations only. Cancellation is queried before either operation.
    Limits are optional and retain unrestricted execution by default.

    Attributes
    ----------
    maximum_pattern_checks, maximum_common_design_evaluations : int or None
        Operation caps; None disables the corresponding cap.
    cancellation : callable or None
        Zero-argument predicate checked before either operation.
    pattern_checks, common_design_evaluations : int
        Processed queries and actual finder calls in this execution.
    """

    maximum_pattern_checks: int | None = None
    maximum_common_design_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None
    pattern_checks: int = 0
    common_design_evaluations: int = 0

    def before_pattern(self) -> None:
        """Check cancellation and the pattern-query limit before counting the next query.

        If either boundary stops work, raise GroupingLimitReachedError without incrementing the
        count. Pattern queries include cache lookups.

        Raises
        ------
        GroupingLimitReachedError
            Cancellation is requested or the next query would exceed its cap.
        """
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if (
            self.maximum_pattern_checks is not None
            and self.pattern_checks >= self.maximum_pattern_checks
        ):
            raise GroupingLimitReachedError("pattern-budget-exhausted")
        self.pattern_checks += 1

    def before_search(self) -> None:
        """Check cancellation and the finder-call limit before counting the next search.

        If either boundary stops work, raise GroupingLimitReachedError without incrementing the
        count. Cached results do not consume this finder-call budget.

        Raises
        ------
        GroupingLimitReachedError
            Cancellation is requested or the next finder call would exceed its cap.
        """
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if (
            self.maximum_common_design_evaluations is not None
            and self.common_design_evaluations >= self.maximum_common_design_evaluations
        ):
            raise GroupingLimitReachedError("common-design-budget-exhausted")
        self.common_design_evaluations += 1
