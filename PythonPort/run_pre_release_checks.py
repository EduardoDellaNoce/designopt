"""Run the complete DesignOpt Python quality gate on the local machine.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = PYTHON_ROOT / "artifacts" / "pre-release"


@dataclass(frozen=True)
class _StageResult:
    """Serializable outcome of one local pre-release stage."""

    name: str
    command: tuple[str, ...]
    duration_seconds: float
    return_code: int
    error: str | None = None


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the composed local gate."""

    parser = argparse.ArgumentParser(
        description="Run the complete DesignOpt Python pre-release gate locally.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Report and coverage directory (default: PythonPort/artifacts/pre-release).",
    )
    return parser


def _console_script(name: str) -> str:
    """Return the console script installed beside the active Python interpreter."""

    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    return str(candidate) if candidate.is_file() else name


def _run_stage(
    name: str,
    command: tuple[str, ...],
    environment: dict[str, str],
) -> _StageResult:
    """Run one gate stage without a shell and retain its diagnostic status."""

    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=PYTHON_ROOT,
            check=False,
            env=environment,
        )
        return_code = completed.returncode
        error = None
    except OSError as exception:
        return_code = 127
        error = str(exception)
        print(error, file=sys.stderr, flush=True)
    return _StageResult(
        name=name,
        command=command,
        duration_seconds=round(time.perf_counter() - started, 3),
        return_code=return_code,
        error=error,
    )


def _timestamp() -> str:
    """Return a timezone-aware local timestamp suitable for the JSON report."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_report(
    report_file: Path,
    *,
    started_at: str,
    finished_at: str | None,
    passed: bool,
    stages: Sequence[_StageResult],
) -> None:
    """Persist the current environment and stage outcomes as readable JSON."""

    payload = {
        "started_at": started_at,
        "finished_at": finished_at,
        "passed": passed,
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "workspace": str(PYTHON_ROOT),
        },
        "stages": [asdict(stage) for stage in stages],
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _stage_commands(artifact_root: Path) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Build the ordered local checks that replace the hosted CI pipeline."""

    nox_environment_root = artifact_root / ".nox"
    test_command = (
        sys.executable,
        str(PYTHON_ROOT / "run_all_tests.py"),
        "--junit-file",
        str(artifact_root / "test-results.xml"),
        "--coverage",
        "--coverage-html",
        str(artifact_root / "coverage"),
        "--coverage-xml",
        str(artifact_root / "coverage.xml"),
    )
    return (
        ("Locked dependency graph", (_console_script("uv"), "lock", "--check")),
        ("Ruff source checks", (sys.executable, "-m", "ruff", "check", ".")),
        ("Strict type checks", (sys.executable, "-m", "mypy")),
        ("Package dependency contracts", (_console_script("lint-imports"),)),
        ("Strict documentation build", (sys.executable, "-m", "mkdocs", "build", "--strict")),
        (
            "Isolated distribution tests",
            (
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                str(nox_environment_root),
                "-s",
                "isolated",
            ),
        ),
        (
            "Wheel build and import check",
            (
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                str(nox_environment_root),
                "-s",
                "package",
            ),
        ),
        ("Complete tests and branch coverage", test_command),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run every pre-release stage locally and save a machine-readable report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads
        arguments from :data:`sys.argv`.

    Returns
    -------
    int
        Zero after all stages pass. On failure, the first failing stage's
        process status is returned after the partial report is saved.
    """

    options = _parser().parse_args(argv)
    artifact_root = options.artifact_root.resolve()
    report_file = artifact_root / "pre-release-report.json"
    stage_environment = os.environ.copy()
    stage_environment.setdefault("UV_CACHE_DIR", str(artifact_root / ".uv-cache"))
    stage_environment.setdefault("PIP_CACHE_DIR", str(artifact_root / ".pip-cache"))
    stage_environment.setdefault("MPLCONFIGDIR", str(artifact_root / ".mplconfig"))
    started_at = _timestamp()
    stages: list[_StageResult] = []

    print("=== DesignOpt Python local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    for name, command in _stage_commands(artifact_root):
        result = _run_stage(name, command, stage_environment)
        stages.append(result)
        _write_report(
            report_file,
            started_at=started_at,
            finished_at=None,
            passed=False,
            stages=stages,
        )
        if result.return_code != 0:
            finished_at = _timestamp()
            _write_report(
                report_file,
                started_at=started_at,
                finished_at=finished_at,
                passed=False,
                stages=stages,
            )
            print(
                f"\nPre-release checks failed at '{name}'. Report: {report_file}",
                file=sys.stderr,
                flush=True,
            )
            return result.return_code

    finished_at = _timestamp()
    _write_report(
        report_file,
        started_at=started_at,
        finished_at=finished_at,
        passed=True,
        stages=stages,
    )
    print(f"\nPre-release checks passed. Report: {report_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
