"""Compare greedy box trimming in DesignOptRs and DesignOptPy, then time both.

The script runs small fixed fixtures through both `trim_box` functions. It first checks that
both select the same box and report the same work, and only then times one fixture. It needs an
installed native wheel and the DesignOptPy dependencies. It writes the evidence as JSON to
`--output` and restores the module search path.

Usage: python compare_trim.py --output evidence.json --native-profile release
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import numpy as np

from designoptrs import DesignBox, TrimResult, trim_box
from designoptrs.contracts import BoolArray, FloatArray


@dataclass(frozen=True)
class TrimCase:
    """Store one fixed finite sample matrix and its matching greedy search policy."""

    name: str
    samples: FloatArray
    viable: BoolArray
    orders: list[list[int]]
    lower: list[float]
    upper: list[float]
    passes: str = "full"
    maximum_passes: int | None = None


class CaseEvidence(TypedDict):
    """Report geometry and logical work checked through both public interfaces."""

    name: str
    sample_rows: int
    dimensions: int
    viable_rows: int
    order_count: int
    passes: str
    maximum_passes: int | None
    passes_completed: int
    search_complete: bool
    residual_exclusions: int
    measure: float
    lower: list[float]
    upper: list[float]


def cases() -> list[TrimCase]:
    """Return small two-dimensional, fixed-coordinate, and coincident fixtures."""
    rng = np.random.default_rng(20261022)
    points = rng.uniform(-1.0, 1.0, (48, 2))
    score = np.sum(points**2, axis=1) - 0.55
    viable = score <= 0.0
    rejected = np.flatnonzero(~viable)
    ascending = rejected[np.argsort(score[rejected], kind="stable")]
    descending = rejected[np.argsort(-score[rejected], kind="stable")]
    orders = [[int(value) for value in order] for order in (ascending, descending)]
    fixed = np.column_stack((points, np.zeros(points.shape[0])))
    return [
        TrimCase("full_2d", points, viable, orders, [-1.0, -1.0], [1.0, 1.0]),
        TrimCase("capped_2d", points, viable, orders, [-1.0, -1.0], [1.0, 1.0], maximum_passes=3),
        TrimCase("fixed_coordinate", fixed, viable, orders, [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]),
        TrimCase("coincident", np.array([[0.0], [0.0]]), np.array([True, False]), [[1]], [-1.0], [1.0]),
    ]


def native_trim(case: TrimCase) -> TrimResult:
    """Run the native wrapper with the fixture's unchanged full search and pass cap."""
    return trim_box(case.samples, case.viable, case.orders, DesignBox(case.lower, case.upper), options={
        "slack": 0.5, "passes": "full", "maximum_passes": case.maximum_passes,
    })


def qualify(repository_root: Path, output: Path, repeats: int, native_profile: str) -> None:
    """Compare equivalent work, time the full fixture, and write a JSON evidence file."""
    original_path = sys.path.copy()
    sys.path[:0] = [
        str(repository_root / "designoptpy/packages/designoptpy-core/src"),
        str(repository_root / "designoptpy/packages/designoptpy-sso/src"),
    ]
    try:
        from designoptpy.core.geometry import Box
        from designoptpy.sso.box import BoxTrimmingControls, trim_box as python_trim
        from designoptpy.sso.models import TrimmingPasses

        evidence: list[CaseEvidence] = []
        fixtures = cases()
        for case in fixtures:
            native = native_trim(case)
            python = python_trim(
                case.samples, case.viable, np.array(case.orders, dtype=np.int64).T,
                Box(np.array(case.lower), np.array(case.upper)), slack=0.5,
                passes=TrimmingPasses.FULL,
                controls=BoxTrimmingControls(maximum_passes=case.maximum_passes),
            )
            np.testing.assert_allclose(native["candidate_box"].lower, python.candidate_box.lower, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(native["candidate_box"].upper, python.candidate_box.upper, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(native["measure"], python.measure, rtol=1e-14, atol=1e-14)
            assert native["passes_completed"] == python.passes_completed
            assert native["search_complete"] == python.search_complete
            assert native["residual_exclusions"] == python.residual_exclusions
            evidence.append(CaseEvidence(
                name=case.name, sample_rows=case.samples.shape[0], dimensions=case.samples.shape[1],
                viable_rows=int(np.count_nonzero(case.viable)), order_count=len(case.orders),
                passes=case.passes, maximum_passes=case.maximum_passes,
                passes_completed=native["passes_completed"], search_complete=native["search_complete"],
                residual_exclusions=native["residual_exclusions"], measure=native["measure"],
                lower=[float(value) for value in native["candidate_box"].lower],
                upper=[float(value) for value in native["candidate_box"].upper],
            ))

        timed = fixtures[0]
        native_bounds = DesignBox(timed.lower, timed.upper)
        python_bounds = Box(np.array(timed.lower), np.array(timed.upper))
        python_orders = np.array(timed.orders, dtype=np.int64).T
        controls = BoxTrimmingControls()
        native_times: list[float] = []
        python_times: list[float] = []
        for _ in range(repeats):
            start = perf_counter()
            trim_box(timed.samples, timed.viable, timed.orders, native_bounds, options={"passes": "full", "slack": 0.5})
            native_times.append(perf_counter() - start)
            start = perf_counter()
            python_trim(timed.samples, timed.viable, python_orders, python_bounds, passes=TrimmingPasses.FULL, slack=0.5, controls=controls)
            python_times.append(perf_counter() - start)
        result = {
            "python": platform.python_version(), "numpy": np.__version__,
            "native_profile": native_profile, "seed": 20261022, "equivalent_cases": evidence,
            "timing_case": timed.name, "repeats": repeats,
            "native_seconds": native_times, "python_seconds": python_times,
            "native_median_seconds": statistics.median(native_times),
            "python_median_seconds": statistics.median(python_times),
            "limitations": "One small fixed-sample greedy trim case. Full search, slack, orders, and pass caps match. Includes Python/native boundary overhead. Excludes model evaluation, sampling, and SSO workflow timing. No global speed or parity claim.",
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=4) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=4))
    finally:
        sys.path[:] = original_path


def main() -> None:
    """Read repository and output paths, then run the bounded local comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-profile", required=True, choices=("dev", "release"))
    parser.add_argument("--repeats", type=int, default=7)
    arguments = parser.parse_args()
    if arguments.repeats <= 0:
        parser.error("--repeats must be positive")
    qualify(arguments.repository_root, arguments.output, arguments.repeats, arguments.native_profile)


if __name__ == "__main__":
    main()
