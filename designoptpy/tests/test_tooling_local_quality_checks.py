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
    """Decode the static-quality runner's saved JSON report."""
    return json.loads((root / "local-quality-report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("return_code", [0, 5])
def test_quality_report_records_the_checker_outcome(tmp_path: Path, return_code: int) -> None:
    """The report records the checker exit status and that no behavior tests ran."""

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        log_file: Path,
    ) -> StageResult:
        """Return the test's controlled checker status without launching a checker."""
        if log_file.stem == "docstring-parameters":
            log_file.parent.mkdir(exist_ok=True)
            log_file.write_text("demo.py:1: warning: stale name\n", encoding="utf-8")
            return StageResult(name, command, 0.0, return_code, log_file=str(log_file))
        return StageResult(name, command, 0.0, return_code)

    assert run_local_quality_checks.main((str(tmp_path),), stage_executor=execute) == return_code
    report = _report(tmp_path)
    assert report["passed"] is (return_code == 0)
    assert report["docstring_parameter_warnings"] == (
        ["demo.py:1: warning: stale name"] if return_code == 0 else None
    )
    assert report["scope"] == "static-quality"
    assert report["behavior_tests_run"] is False
    assert report["artifact_root"] == str(tmp_path.resolve())
    # A failing checker stops the run, so the report then holds one stage.
    expected_stages = len(run_local_quality_checks.quality_commands()) if return_code == 0 else 1
    assert len(report["stages"]) == expected_stages


def test_quality_report_records_a_checker_exception(tmp_path: Path) -> None:
    """A checker exception is recorded as a failed report before it propagates."""

    def execute(
        *_arguments: str | tuple[str, ...] | dict[str, str], **_options: int | Path
    ) -> StageResult:
        """Raise an injected checker infrastructure failure."""
        raise RuntimeError("controlled checker failure")

    with pytest.raises(RuntimeError, match="controlled checker failure"):
        run_local_quality_checks.main((str(tmp_path),), stage_executor=execute)
    report = _report(tmp_path)
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "RuntimeError"
