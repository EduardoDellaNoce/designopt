"""Regression tests for the locally executed DesignOpt quality gates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import noxfile
import run_all_tests
import run_local_quality_checks
import run_pre_release_checks


def test_wheel_import_smoke_statement_is_valid_python() -> None:
    """The package session emits independently valid imports for all six wheels."""

    statement = noxfile._wheel_import_statement()
    compile(statement, "<wheel-import-check>", "exec")
    assert statement.count("import ") == len(noxfile.WHEEL_IMPORTS)


def test_run_all_tests_translates_artifact_options_to_pytest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The general runner requests strict coverage and caller-selected reports."""

    observed: dict[str, Any] = {}

    def fake_run(
        command: Sequence[str],
        *,
        cwd: Path,
        check: bool,
        env: dict[str, str],
    ) -> SimpleNamespace:
        """Capture the subprocess contract without executing pytest."""

        observed.update(command=tuple(command), cwd=cwd, check=check, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("run_all_tests.subprocess.run", fake_run)
    result = run_all_tests.main(
        (
            "packages/designopt-core/tests",
            "--junit-file",
            str(tmp_path / "junit.xml"),
            "--coverage",
            "--coverage-html",
            str(tmp_path / "html"),
            "--coverage-xml",
            str(tmp_path / "coverage.xml"),
        )
    )

    command = observed["command"]
    assert result == 0
    assert observed["cwd"] == run_all_tests.PYTHON_ROOT
    assert observed["check"] is False
    assert observed["env"]["COVERAGE_FILE"] == str(tmp_path / ".coverage")
    assert "--cov=designopt" in command
    assert "--cov=designopt_xray" in command
    assert "--cov-branch" in command
    assert any(argument.startswith("--basetemp=") for argument in command)
    assert f"--junitxml={tmp_path / 'junit.xml'}" in command
    assert f"--cov-report=html:{tmp_path / 'html'}" in command
    assert f"--cov-report=xml:{tmp_path / 'coverage.xml'}" in command
    assert command[-1] == "packages/designopt-core/tests"


def test_local_quality_checks_propagate_test_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The convenience runner writes JUnit and both coverage formats together."""

    observed: list[tuple[str, ...]] = []

    def fake_run_tests(arguments: Sequence[str]) -> int:
        """Capture delegated test-runner arguments and report success."""

        observed.append(tuple(arguments))
        return 0

    monkeypatch.setattr(run_local_quality_checks, "run_tests", fake_run_tests)
    result = run_local_quality_checks.main((str(tmp_path),))

    assert result == 0
    assert observed == [
        (
            "--junit-file",
            str(tmp_path / "test-results.xml"),
            "--coverage",
            "--coverage-html",
            str(tmp_path / "coverage"),
            "--coverage-xml",
            str(tmp_path / "coverage.xml"),
        )
    ]


def test_pre_release_gate_stops_at_failure_and_saves_a_partial_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed local stage remains diagnosable without running later stages."""

    calls: list[str] = []
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("PIP_CACHE_DIR", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    def fake_stage(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
    ) -> run_pre_release_checks._StageResult:
        """Fail the second stage while retaining the requested command."""

        calls.append(name)
        assert environment["UV_CACHE_DIR"] == str(tmp_path / ".uv-cache")
        return run_pre_release_checks._StageResult(
            name=name,
            command=command,
            duration_seconds=0.01,
            return_code=2 if len(calls) == 2 else 0,
        )

    monkeypatch.setattr(run_pre_release_checks, "_run_stage", fake_stage)
    result = run_pre_release_checks.main(("--artifact-root", str(tmp_path)))

    report = json.loads((tmp_path / "pre-release-report.json").read_text(encoding="utf-8"))
    assert result == 2
    assert len(calls) == 2
    assert report["passed"] is False
    assert report["finished_at"] is not None
    assert [stage["name"] for stage in report["stages"]] == calls
