"""Run behavior tests once, then check style, types, and current dependencies.

Retain test outcomes and checker logs under the selected artifacts directory.
These checks use current source, so uncommitted changes are included.
The final table separates checker duration from runner setup, reporting, and cleanup.
The retained timing summary ends after cleanup, before final timing output.

Import Linter checks intentional dependency directions. The calculated graph checks
cycles from the imports present in the current source.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from tooling.qualification import (
    StageDefinition,
    StageExecutor,
    StageResult,
    qualification_environment,
    qualification_storage,
    run_stage,
)
from tooling.timing import TimingRecorder, print_timing_summary

PYTHON_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = PYTHON_ROOT / "artifacts" / "local-quality"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local quality checks and their reports."""

    parser = argparse.ArgumentParser(description="Run DesignOpt behavior and static checks.")
    parser.add_argument("artifact_root", nargs="?", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument(
        "--test-paths", nargs="+", default=(), metavar="PATH", help="Select behavior test paths."
    )
    return parser


def quality_commands(
    artifact_root: Path, test_paths: Sequence[str] = ()
) -> tuple[StageDefinition, ...]:
    """Return checks for behavior, source style, typing, and calculated architecture.

    Test selection changes the behavior stage only. Every static check still reads
    the current workspace. Commands run through the same private process environment.
    """

    console = Path(sys.executable).with_name(
        "lint-imports.exe" if sys.platform == "win32" else "lint-imports"
    )
    return (
        StageDefinition(
            "tests",
            "Behavior tests",
            (
                sys.executable,
                str(PYTHON_ROOT / "run_all_tests.py"),
                *test_paths,
                "--fail-on-skips",
                "--junit-file",
                str(artifact_root / "test-results.xml"),
                "--timing-file",
                str(artifact_root / "test-timing.json"),
            ),
            timeout_seconds=3_600,
            declared_outputs=("test-results.xml",),
        ),
        StageDefinition(
            "ruff-check", "Ruff source checks", (sys.executable, "-m", "ruff", "check", ".")
        ),
        StageDefinition(
            "ruff-format",
            "Ruff format check",
            (sys.executable, "-m", "ruff", "format", "--check", "."),
        ),
        StageDefinition("mypy", "Strict type checks", (sys.executable, "-m", "mypy")),
        StageDefinition("import-contracts", "Intentional dependency directions", (str(console),)),
        StageDefinition(
            "architecture",
            "Calculated dependency cycles",
            (sys.executable, "-m", "tooling.architecture"),
        ),
        StageDefinition(
            "repository-policy",
            "Build and documentation policy",
            (sys.executable, "-m", "tooling.repository_policy"),
        ),
    )


def main(argv: Sequence[str] | None = None, *, stage_executor: StageExecutor | None = None) -> int:
    """Run local quality checks and return the first failing process status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments. The positional argument selects the artifact directory.
    stage_executor : StageExecutor or None, optional
        Caller-supplied process executor. None runs real subprocesses.

    Returns
    -------
    int
        Zero when all checks pass. A failing check stops later checks.

    Notes
    -----
    Private execution storage contains temporary files. Retained logs and the JSON
    (JavaScript Object Notation) summary remain in the artifact directory.
    """

    timing = TimingRecorder()
    with timing.measure("Argument and artifact setup"):
        options = _parser().parse_args(argv)
        artifact_root = options.artifact_root.resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
    execute = run_stage if stage_executor is None else stage_executor
    results: list[StageResult] = []
    return_code = 1
    terminal_failure: dict[str, str] | None = None
    try:
        with qualification_storage(timing=timing) as environment_root:
            with timing.measure("Stage environment setup"):
                environment = qualification_environment(
                    artifact_root, environment_root=environment_root
                )
                definitions = quality_commands(artifact_root, options.test_paths)
            for definition in definitions:
                stage_started = time.perf_counter()
                try:
                    result = execute(
                        definition.name,
                        definition.command,
                        environment,
                        timeout_seconds=definition.timeout_seconds,
                        log_file=artifact_root / "logs" / f"{definition.stage_id}.log",
                        declared_outputs=definition.declared_outputs,
                    )
                except BaseException:
                    timing.record(
                        definition.name, time.perf_counter() - stage_started, status="failed"
                    )
                    raise
                timing.record(
                    definition.name,
                    result.duration_seconds,
                    status="timed_out"
                    if result.status == "timed_out"
                    else ("passed" if result.return_code == 0 else "failed"),
                )
                results.append(replace(result, stage_id=definition.stage_id))
                if result.return_code != 0:
                    return_code = result.return_code if result.return_code is not None else 1
                    break
            else:
                return_code = 0
    except BaseException as error:
        terminal_failure = {"type": type(error).__name__, "error": str(error)}
        raise
    finally:
        with timing.measure("Quality report serialization"):
            report = {
                "passed": return_code == 0,
                "stages": [asdict(result) for result in results],
                "timing_report_file": "local-quality-timing.json",
                "test_timing_file": "test-timing.json",
            }
            if terminal_failure is not None:
                report["terminal_failure"] = terminal_failure
            (artifact_root / "local-quality-report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        summary = timing.summary()
        try:
            (artifact_root / "local-quality-timing.json").write_text(
                json.dumps(
                    {
                        **summary,
                        "quality_report_file": "local-quality-report.json",
                        "test_timing_file": "test-timing.json",
                        "measurement_boundary": (
                            "Through private execution-storage cleanup and quality reporting; "
                            "final timing serialization and console output are excluded."
                        ),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            print(f"Timing report could not be saved: {error}", file=sys.stderr, flush=True)
        print_timing_summary(summary, title="Python local quality timing")
        print(f"Test timing details: {artifact_root / 'test-timing.json'}", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
