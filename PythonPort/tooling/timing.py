"""Measure runner phases and print descriptive timing summaries.

Record stage execution and runner overhead separately. A monotonic clock measures
durations without changes from system clock adjustments. Measurements describe a
run; they do not define pass/fail limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal, TypedDict

TimingCategory = Literal["stage", "overhead"]


class TimingRow(TypedDict):
    """Describe one accumulated runner phase and its share of measured wall time."""

    name: str
    category: TimingCategory
    seconds: float
    status: str
    percentage: float


class TimingSummary(TypedDict):
    """Describe measured wall time, stage time, and remaining runner overhead."""

    total_seconds: float
    stage_seconds: float
    overhead_seconds: float
    measured_overhead_seconds: float
    unmeasured_seconds: float
    entries: list[TimingRow]


class TimingRecorder:
    """Accumulate nonoverlapping stage and overhead durations from one runner.

    Parameters
    ----------
    clock : callable, optional
        Monotonic clock that returns seconds. Supply a controlled clock for tests.

    Notes
    -----
    Repeated names in the same category accumulate. Do not nest measured contexts
    or record a stage duration that a context already measured. This prevents
    counting the same interval twice. A summary ends at its clock sample;
    subsequent report writing and console output lie outside that boundary.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._started = clock()
        self._entries: dict[tuple[str, TimingCategory], tuple[float, str]] = {}

    def elapsed_seconds(self) -> float:
        """Return runner wall time from construction through the current clock sample."""

        return max(0.0, self._clock() - self._started)

    def record(
        self,
        name: str,
        seconds: float,
        *,
        category: TimingCategory = "stage",
        status: str = "passed",
    ) -> None:
        """Accumulate a supplied duration and preserve any failing phase status.

        Caller-supplied stage results can provide durations without executing a
        subprocess. Record only intervals that do not overlap existing entries.
        """

        key = (name, category)
        previous_seconds, previous_status = self._entries.get(key, (0.0, "passed"))
        retained_status = status if previous_status == "passed" else previous_status
        self._entries[key] = (previous_seconds + seconds, retained_status)

    @contextmanager
    def measure(self, name: str, *, category: TimingCategory = "overhead") -> Iterator[None]:
        """Measure one phase, including its time when the phase raises an exception.

        The final clock sample runs during exception propagation. Failed phases
        therefore remain in the summary without replacing the original exception.
        """

        started = self._clock()
        status = "passed"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            self.record(name, self._clock() - started, category=category, status=status)

    def summary(self, total_seconds: float | None = None) -> TimingSummary:
        """Return totals and each phase's percentage of measured runner wall time.

        Stage time is the sum of supplied stage durations. Overhead is wall time
        minus stage time. Measured overhead entries explain part of that remainder.
        Small rounding differences can reduce the unexplained remainder to zero.
        """

        total = self.elapsed_seconds() if total_seconds is None else total_seconds
        rows: list[TimingRow] = [
            {
                "name": name,
                "category": category,
                "seconds": seconds,
                "status": status,
                "percentage": 100.0 * seconds / total if total else 0.0,
            }
            for (name, category), (seconds, status) in self._entries.items()
        ]
        stages = sum(row["seconds"] for row in rows if row["category"] == "stage")
        overhead = sum(row["seconds"] for row in rows if row["category"] == "overhead")
        return {
            "total_seconds": total,
            "stage_seconds": stages,
            "overhead_seconds": max(0.0, total - stages),
            "measured_overhead_seconds": overhead,
            "unmeasured_seconds": max(0.0, total - stages - overhead),
            "entries": rows,
        }


def print_timing_summary(summary: TimingSummary, *, title: str = "Runner timing") -> None:
    """Print descriptive phase durations and their shares of runner wall time.

    The table distinguishes measured overhead from the remaining unassigned
    interval. Percentages use the runner wall total, so they do not imply a timing
    qualification limit.
    """

    print(f"\n{title} (wall time through cleanup; final report output excluded)")
    print(f"  Total: {summary['total_seconds']:.3f}s")
    print(
        f"  Stages: {summary['stage_seconds']:.3f}s; "
        f"runner overhead: {summary['overhead_seconds']:.3f}s"
    )
    print(f"  {'Phase':48} {'Seconds':>10} {'Share':>8}  Result")
    for row in summary["entries"]:
        print(
            f"  {row['name']:48} {row['seconds']:10.3f} "
            f"{row['percentage']:7.1f}%  {row['status']} ({row['category']})"
        )
    print(f"  Other runner overhead: {summary['unmeasured_seconds']:.3f}s")
