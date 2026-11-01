# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the static quality runner with controlled checker outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import run_local_quality_checks
from tooling.qualification import StageResult

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None


def _report(root: Path) -> dict[str, JsonValue]:
    """Decode the static-quality runner's saved JSON report.

    Parameters
    ----------
    root : Path
        Controlled temporary root used to create or read the fixture files.

    Returns
    -------
    dict[str, JsonValue]
        The decoded report mapping with stage outcomes and any terminal failure.

    Notes
    -----
    The helper reads reported evidence without independently changing the verdict.
    """
    return json.loads((root / "local-quality-report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("return_code", [0, 5])
def test_quality_report_records_the_checker_outcome(tmp_path: Path, return_code: int) -> None:
    """Record checker success or failure as static-quality evidence.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    return_code : int
        Controlled checker exit status, either zero for success or five for failure.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A failed checker stops the run; a successful run records every configured static stage.

    Regression: static checker outcomes claiming behavior tests ran or losing their exit status.
    """

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> StageResult:
        """Return the enclosing test's controlled static-checker status.

        Parameters
        ----------
        name : str
            Stage display name retained in the controlled result.
        command : tuple[str, ...]
            Requested stage command tokens; controlled executors accept them without
            launching a checker.
        environment : dict[str, str]
            Child environment containing the runner's private-storage and artifact bindings.
        timeout_seconds : int
            Positive stage or job deadline in seconds; controlled executors accept it
            without waiting.
        log_file : Path
            Destination of the current stage's evidence log.

        Returns
        -------
        StageResult
            A StageResult with the requested name and command, zero duration, and captured
            return code.

        Notes
        -----
        No external checker runs; the test isolates report aggregation and stopping
        behavior.
        """
        return StageResult(name, command, 0.0, return_code)

    assert run_local_quality_checks.main((str(tmp_path),), stage_executor=execute) == return_code
    report = _report(tmp_path)
    assert report["passed"] is (return_code == 0)
    assert report["scope"] == "static-quality"
    assert report["behavior_tests_run"] is False
    assert report["artifact_root"] == str(tmp_path.resolve())
    # A failing checker stops the run, so the report then holds one stage.
    expected_stages = len(run_local_quality_checks.quality_commands()) if return_code == 0 else 1
    assert len(report["stages"]) == expected_stages


def test_quality_report_records_a_checker_exception(tmp_path: Path) -> None:
    """Record an infrastructure exception before propagating it.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The terminal failure retains the exception type for later diagnosis.

    Regression: a checker exception leaving a passing or missing quality report.
    """

    def execute(
        *_arguments: str | tuple[str, ...] | dict[str, str], **_options: int | Path
    ) -> StageResult:
        """Raise an injected static-checker infrastructure failure.

        Parameters
        ----------
        *_arguments : str | tuple[str, ...] | dict[str, str]
            Ignored positional executor inputs: stage name, command tokens, and child
            environment.
        **_options : int | Path
            Ignored keyword options accepted to preserve the injected callback's public
            calling contract.

        Returns
        -------
        StageResult
            No result is returned; RuntimeError always interrupts the checker.

        Notes
        -----
        Executor arguments are accepted without launching the requested command.
        """
        raise RuntimeError("controlled checker failure")

    with pytest.raises(RuntimeError, match="controlled checker failure"):
        run_local_quality_checks.main((str(tmp_path),), stage_executor=execute)
    report = _report(tmp_path)
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "RuntimeError"
