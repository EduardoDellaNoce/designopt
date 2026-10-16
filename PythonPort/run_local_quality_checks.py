"""Check style, types, build inputs, documentation, and current dependencies.

Run each static checker on the current source, so uncommitted changes are included.
Each checker runs in its own process tree and writes its output to ``logs/<check>.log``
below the artifact folder (default ``artifacts/local-quality``). The first failing check
stops the run. ``local-quality-report.json`` records each outcome and its duration.
These checks do not run the behavior tests; run ``run_all_tests.py`` separately.

Import Linter checks intentional dependency directions. The calculated graph checks
cycles from the imports present in the current source.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import sys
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

PYTHON_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = PYTHON_ROOT / "artifacts" / "local-quality"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local quality checks and their reports."""

    parser = argparse.ArgumentParser(
        description="Run DesignOpt static checks. Run run_all_tests.py separately."
    )
    parser.add_argument("artifact_root", nargs="?", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    return parser


def quality_commands() -> tuple[StageDefinition, ...]:
    """Return static source checks, with inexpensive checks before type analysis.

    Every check reads its configured scope in the current workspace.
    Behavior tests run only through run_all_tests.py or the Nox tests session.
    """

    console = Path(sys.executable).with_name(
        "lint-imports.exe" if sys.platform == "win32" else "lint-imports"
    )
    return (
        StageDefinition(
            "ruff-check", "Ruff source checks", (sys.executable, "-m", "ruff", "check", ".")
        ),
        StageDefinition(
            "ruff-format",
            "Ruff format check",
            (sys.executable, "-m", "ruff", "format", "--check", "."),
        ),
        StageDefinition(
            "repository-policy",
            "Build and documentation policy",
            (sys.executable, "-m", "tooling.repository_policy"),
        ),
        StageDefinition("mypy", "Strict type checks", (sys.executable, "-m", "mypy")),
        StageDefinition("import-contracts", "Intentional dependency directions", (str(console),)),
        StageDefinition(
            "architecture",
            "Calculated dependency cycles",
            (sys.executable, "-m", "tooling.architecture"),
        ),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    stage_executor: StageExecutor | None = None,
) -> int:
    """Run local quality checks and return the first failing process status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments. The positional argument selects the artifact directory.
    stage_executor : StageExecutor or None, optional
        Function that runs one check. None runs the real checkers; tests supply controlled
        outcomes instead.

    Returns
    -------
    int
        Zero when all checks pass. A failing check stops later checks and returns its status.

    Notes
    -----
    Private execution storage holds temporary files and is removed on every exit path.
    The report is written even when a check raises or the run is cancelled; it then records
    the exception under ``terminal_failure`` and does not pass.
    """

    options = _parser().parse_args(argv)
    artifact_root = options.artifact_root.resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    execute = run_stage if stage_executor is None else stage_executor
    results: list[StageResult] = []
    return_code = 1
    terminal_failure: dict[str, str] | None = None
    try:
        with qualification_storage() as environment_root:
            environment = qualification_environment(
                artifact_root, environment_root=environment_root
            )
            for definition in quality_commands():
                result = execute(
                    definition.name,
                    definition.command,
                    environment,
                    timeout_seconds=definition.timeout_seconds,
                    log_file=artifact_root / "logs" / f"{definition.stage_id}.log",
                )
                status = (
                    "timed_out"
                    if result.status == "timed_out"
                    else ("passed" if result.return_code == 0 else "failed")
                )
                results.append(replace(result, stage_id=definition.stage_id, status=status))
                if result.return_code != 0:
                    return_code = result.return_code if result.return_code is not None else 1
                    break
            else:
                return_code = 0
    except BaseException as error:
        terminal_failure = {"type": type(error).__name__, "error": str(error)}
        raise
    finally:
        report: dict[str, object] = {
            "passed": return_code == 0 and terminal_failure is None,
            "stages": [asdict(result) for result in results],
            "scope": "static-quality",
            "behavior_tests_run": False,
            "workspace": str(PYTHON_ROOT),
            "source_selection": "Each checker uses its current workspace configuration.",
            "required_follow_up": "Run run_all_tests.py --fail-on-skips separately before review.",
        }
        if terminal_failure is not None:
            report["terminal_failure"] = terminal_failure
        (artifact_root / "local-quality-report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print("\nScope: static quality checks. Behavior tests were not run.", flush=True)
        print("Before review, also run run_all_tests.py --fail-on-skips.", flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
