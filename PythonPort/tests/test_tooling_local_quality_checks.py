"""Check the static quality runner with controlled checker outcomes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import run_local_quality_checks
from tooling.qualification import StageResult


def _report(root: Path) -> dict[str, object]:
    return json.loads((root / "local-quality-report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("return_code", [0, 5])
def test_quality_report_records_the_checker_outcome(tmp_path: Path, return_code: int) -> None:
    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> StageResult:
        return StageResult(name, command, 0.0, return_code)

    assert run_local_quality_checks.main((str(tmp_path),), stage_executor=execute) == return_code
    report = _report(tmp_path)
    assert report["passed"] is (return_code == 0)
    assert report["scope"] == "static-quality"
    assert report["behavior_tests_run"] is False
    # A failing checker stops the run, so the report then holds one stage.
    expected_stages = len(run_local_quality_checks.quality_commands()) if return_code == 0 else 1
    assert len(report["stages"]) == expected_stages


def test_quality_report_records_a_checker_exception(tmp_path: Path) -> None:
    def execute(*_arguments: object, **_options: object) -> StageResult:
        raise RuntimeError("controlled checker failure")

    with pytest.raises(RuntimeError, match="controlled checker failure"):
        run_local_quality_checks.main((str(tmp_path),), stage_executor=execute)
    report = _report(tmp_path)
    assert report["passed"] is False
    assert report["terminal_failure"]["type"] == "RuntimeError"
