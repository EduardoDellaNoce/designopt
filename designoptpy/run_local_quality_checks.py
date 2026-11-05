# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check style, types, build inputs, documentation, and dependency directions.

The runner runs each static checker on the current source, so uncommitted changes are
included.
Each checker runs in its own process tree. Its output appears on the console while it runs
and is also saved in ``logs/<check>.log`` below the artifact folder. The default artifact
folder is a new ``.artifacts/YYYY-MM-DD-HH-MM-SS_local-quality`` folder for each run. The
first failing check stops the run. The runner prints its artifact folder before the checks.
``local-quality-report.json`` records each outcome and
its duration. These checks do not run the behavior tests; run ``run_all_tests.py``
separately.

This runner is the one definition of the static checks; the Nox ``quality`` session calls
it in a locked environment. Import Linter checks the intentional dependency directions
that ``pyproject.toml`` declares. A preceding check confirms that Import Linter reads the
source of this workspace.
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
    dated_artifact_root,
    qualification_environment,
    qualification_storage,
    run_stage,
    stage_status,
)

PYTHON_ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local quality checks and their reports.

    No inputs.

    Returns
    -------
    argparse.ArgumentParser
        Argument parser for the runner's documented options. Construction does not parse
        arguments or start subprocesses.
    """

    parser = argparse.ArgumentParser(
        description="Run DesignOptPy static checks. Run run_all_tests.py separately."
    )
    parser.add_argument(
        "artifact_root",
        nargs="?",
        type=Path,
        help=(
            "Folder for the report and the check logs "
            "(default: a new .artifacts/YYYY-MM-DD-HH-MM-SS_local-quality folder)."
        ),
    )
    return parser


def quality_commands() -> tuple[StageDefinition, ...]:
    """Return static source checks, with inexpensive checks before type analysis.

    No inputs.

    Every check reads its configured scope in the current workspace.
    Behavior tests run only through run_all_tests.py or the Nox tests session.

    Returns
    -------
    tuple[StageDefinition, ...]
        Ordered checker definitions and deadlines. This function constructs commands without
        running them.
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
        StageDefinition(
            "import-sources",
            "Import contracts read this workspace",
            (sys.executable, "-m", "tooling.architecture"),
        ),
        StageDefinition("import-contracts", "Intentional dependency directions", (str(console),)),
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
        Command-line arguments without the executable name. None reads sys.argv[1:].
        The positional argument selects the artifact directory.
    stage_executor : StageExecutor or None, optional
        Function that runs one check. None runs the real checkers; tests supply controlled
        outcomes instead.

    Returns
    -------
    int
        Zero when all checks pass. A check that does not pass stops later checks and returns
        its nonzero process status, otherwise one, for example after a failed process
        cleanup or an incomplete log. Two when the new default run folder already exists.

    Notes
    -----
    Private execution storage holds temporary files and is removed on every exit path.
    The report is written after that removal, even when a check raises or the run is
    cancelled; it then records the exception under ``terminal_failure`` and does not pass.
    """

    options = _parser().parse_args(argv)
    explicit_root = options.artifact_root is not None
    artifact_root = (
        options.artifact_root if explicit_root else dated_artifact_root("local-quality")
    ).resolve()
    try:
        artifact_root.mkdir(parents=True, exist_ok=explicit_root)
    except FileExistsError:
        print(f"Run folder {artifact_root} already exists; start the run again.", file=sys.stderr)
        return 2
    print(f"Artifacts: {artifact_root}", flush=True)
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
                status = stage_status(result)
                results.append(replace(result, stage_id=definition.stage_id, status=status))
                if status != "passed":
                    return_code = result.return_code or 1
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
            "artifact_root": str(artifact_root),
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
