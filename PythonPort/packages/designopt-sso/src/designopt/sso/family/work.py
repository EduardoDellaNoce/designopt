"""Limit work during product-family grouping.

Pattern checks and common-design searches have separate counters and limits.
Counters advance at operation boundaries, including cached queries where specified.
Cooperative cancellation stops work before the next operation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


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
