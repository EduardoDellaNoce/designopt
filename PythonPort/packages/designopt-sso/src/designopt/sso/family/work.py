"""Deterministic family grouping work estimates and cooperative hard caps.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GroupingWorkPlan:
    """Exact pair work and conservative nonempty-subset search universe.

    Attributes
    ----------
    number_variants : int
        Number of supplied product regions.
    pair_searches : int
        Possible distinct pair searches before cached results are considered.
    subset_patterns : int
        Possible nonempty subset patterns, not an allocation request.
    retained_geometry_bytes : int
        Owned Boolean compatibility matrix bytes. Caller region and solver
        allocations are excluded.
    maximum_sample_rows, maximum_classification_cells : int
        Random grouping proposal rows and row-by-region classification cells.
    peak_work_bytes : int
        Estimated owned random-batch intermediates; callback allocations excluded.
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
        """Plan a nonnegative variant count with overflow-safe integer arithmetic."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        return cls(count, count * (count - 1) // 2, 2**count - 1, count * count)

    @classmethod
    def for_random(
        cls, count: int, dimension: int, samples: int, attempts: int
    ) -> GroupingWorkPlan:
        """Plan bounded random grouping batches and their owned peak arrays.

        Parameters
        ----------
        count, dimension, samples, attempts : int
            Nonnegative region, variable, batch-row and per-group attempt counts.

        Returns
        -------
        GroupingWorkPlan
            Worst-case row work, classification cells and peak owned byte estimate.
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
    """

    maximum_pattern_checks: int | None = None
    maximum_common_design_evaluations: int | None = None
    cancellation: Callable[[], bool] | None = None
    pattern_checks: int = 0
    common_design_evaluations: int = 0

    def before_pattern(self) -> None:
        """Enforce cancellation and the pattern cap before a cache query."""
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if (
            self.maximum_pattern_checks is not None
            and self.pattern_checks >= self.maximum_pattern_checks
        ):
            raise GroupingLimitReachedError("pattern-budget-exhausted")
        self.pattern_checks += 1

    def before_search(self) -> None:
        """Count only actual finder work and enforce its cap before invocation."""
        if self.cancellation is not None and self.cancellation():
            raise GroupingLimitReachedError("cancelled")
        if (
            self.maximum_common_design_evaluations is not None
            and self.common_design_evaluations >= self.maximum_common_design_evaluations
        ):
            raise GroupingLimitReachedError("common-design-budget-exhausted")
        self.common_design_evaluations += 1
