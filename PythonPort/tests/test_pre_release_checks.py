"""Check the pre-release stage runner, its private storage, its report, and its verdict.

Controlled stage executors replace the external checkers, so these tests examine the stage
order, the report, and the archive verdict without building packages.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from tooling import qualification as checks
from tooling.distributions import discover_distributions, write_checksums
from tooling.workspace import discover_workspace

Executor = Callable[..., checks.StageResult]


def _executor(return_codes: dict[str, int] | None = None, *, archives: bool = True) -> Executor:
    """Return a stage executor that writes a log and returns a controlled status.

    The ``artifacts`` stage also writes one wheel and one source archive per workspace
    distribution and their ``SHA256SUMS``, as the Nox package session does.
    """

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> checks.StageResult:
        stage_id = log_file.stem
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(f"{stage_id} output\n", encoding="utf-8")
        if stage_id == "artifacts" and archives:
            folder = Path(environment["DESIGNOPT_ARTIFACT_DIR"])
            folder.mkdir(parents=True, exist_ok=True)
            versions = {
                project.name: project.version for project in discover_workspace(checks.PYTHON_ROOT)
            }
            files = []
            for distribution in discover_distributions(checks.PYTHON_ROOT):
                stem = f"{distribution.name.replace('-', '_')}-{versions[distribution.name]}"
                for suffix in ("-py3-none-any.whl", ".tar.gz"):
                    path = folder / (stem + suffix)
                    path.write_bytes(f"controlled {path.name}".encode())
                    files.append(path)
            write_checksums(folder, files)
        return checks.StageResult(
            name=name,
            command=command,
            duration_seconds=0.0,
            return_code=(return_codes or {}).get(stage_id, 0),
            log_file=str(log_file),
        )

    return execute


def _report(root: Path) -> dict[str, object]:
    return json.loads((root / "pre-release-report.json").read_text(encoding="utf-8"))


def test_passing_stages_with_verified_archives_pass_the_package_checks(tmp_path: Path) -> None:
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=_executor()) == 0
    report = _report(tmp_path)
    assert report["package_checks_passed"] is True
    assert report["support_qualified"] is False
    assert {item["file"] for item in report["artifacts"]} == {
        path.name for path in (tmp_path / "distributions").iterdir() if path.name != "SHA256SUMS"
    }


def test_changed_archive_bytes_fail_the_package_checks(tmp_path: Path) -> None:
    def execute(*arguments: object, **options: object) -> checks.StageResult:
        result = _executor()(*arguments, **options)
        if Path(str(options["log_file"])).stem == "artifacts":
            next((tmp_path / "distributions").glob("*.whl")).write_bytes(b"changed")
        return result

    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=execute) == 1
    report = _report(tmp_path)
    assert report["package_checks_passed"] is False
    assert "differ" in str(report["artifact_error"])


def test_missing_checksums_fail_the_package_checks(tmp_path: Path) -> None:
    executor = _executor(archives=False)
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=executor) == 1
    assert _report(tmp_path)["package_checks_passed"] is False


def test_failed_stage_stops_the_run_and_keeps_its_log(tmp_path: Path) -> None:
    executor = _executor({"lock": 3})
    assert checks.main(["--artifact-root", str(tmp_path)], stage_executor=executor) == 3
    report = _report(tmp_path)
    stages = {stage["stage_id"]: stage for stage in report["stages"]}
    assert report["package_checks_passed"] is False
    assert report["finished_at"] is not None
    assert stages["metadata"]["status"] == "passed"
    assert stages["lock"]["status"] == "failed"
    assert stages["artifacts"]["status"] == "not_run"
    assert (tmp_path / stages["lock"]["log_file"]).read_text(encoding="utf-8") == "lock output\n"


def test_run_with_every_stage_skipped_is_a_diagnostic_that_cannot_pass(tmp_path: Path) -> None:
    arguments = ["--artifact-root", str(tmp_path)]
    for definition in checks.stage_commands(tmp_path):
        arguments.extend(("--skip-stage", definition.name))
    assert checks.main(arguments, stage_executor=_executor()) == 0
    report = _report(tmp_path)
    assert report["mode"] == checks.DIAGNOSTIC_MODE
    assert report["package_checks_passed"] is False
    assert report["diagnostic_succeeded"] is False
    assert all(stage["status"] == "skipped" for stage in report["stages"])


def test_unknown_stage_name_replaces_an_earlier_passed_report(tmp_path: Path) -> None:
    (tmp_path / "pre-release-report.json").write_text('{"package_checks_passed": true}\n')
    arguments = ["--artifact-root", str(tmp_path), "--skip-stage", "not-a-stage"]
    assert checks.main(arguments, stage_executor=_executor()) == 2
    report = _report(tmp_path)
    assert report["package_checks_passed"] is False
    assert all(stage["status"] == "not_run" for stage in report["stages"])


@pytest.mark.parametrize(
    ("failure", "status"),
    [(KeyboardInterrupt, "cancelled"), (RuntimeError, "infrastructure_failed")],
)
def test_interrupted_stage_is_recorded_before_the_exception_propagates(
    tmp_path: Path, failure: type[BaseException], status: str
) -> None:
    def interrupted(*_arguments: object, **_options: object) -> checks.StageResult:
        raise failure("controlled interruption")

    with pytest.raises(failure):
        checks.main(["--artifact-root", str(tmp_path)], stage_executor=interrupted)
    report = _report(tmp_path)
    assert report["finished_at"] is not None
    assert report["package_checks_passed"] is False
    assert report["stages"][0]["status"] == status


def test_stage_deadline_returns_124_and_keeps_the_log(tmp_path: Path) -> None:
    command = (
        sys.executable,
        "-c",
        "import threading; print('started', flush=True); threading.Event().wait()",
    )
    log_file = tmp_path / "logs" / "blocked.log"
    result = checks.run_stage(
        "Blocked stage", command, dict(os.environ), timeout_seconds=1, log_file=log_file
    )
    assert result.status == "timed_out"
    assert result.return_code == 124
    assert "started" in log_file.read_text(encoding="utf-8")


def test_stages_run_with_private_storage_outside_the_artifact_folder(tmp_path: Path) -> None:
    artifacts = tmp_path / "reports" / "deep" / "candidate"
    scratch = Path(
        os.environ.get("DESIGNOPT_QUALIFICATION_STORAGE_PARENT", tempfile.gettempdir())
    ).resolve()
    observed: dict[str, Path] = {}
    execute_controlled = _executor()

    def execute(
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> checks.StageResult:
        temporary = Path(environment["TEMP"])
        observed["root"] = temporary.parent
        assert temporary.is_dir()
        assert temporary.is_relative_to(scratch)
        assert not temporary.is_relative_to(artifacts)
        assert environment["TMPDIR"] == environment["TMP"] == environment["TEMP"]
        if "--envdir" in command:
            assert Path(command[command.index("--envdir") + 1]) == observed["root"]
        return execute_controlled(
            name, command, environment, timeout_seconds=timeout_seconds, log_file=log_file
        )

    arguments = ["--artifact-root", str(artifacts), "--environment-root", str(scratch)]
    assert checks.main(arguments, stage_executor=execute) == 0
    assert not observed["root"].exists()


def test_package_verdict_requires_every_required_stage_and_a_complete_archive_set() -> None:
    passed = [
        checks.StageResult(
            name=definition.name,
            command=definition.command,
            duration_seconds=0.0,
            return_code=0,
            stage_id=definition.stage_id,
        )
        for definition in checks.stage_commands(Path("controlled"))
    ]
    archives = [
        {"file": name}
        for name in (
            "first-1.0-py3-none-any.whl",
            "first-1.0.tar.gz",
            "second-2.0-py3-none-any.whl",
            "second-2.0.tar.gz",
        )
    ]
    release = checks.RELEASE_QUALIFICATION_MODE
    projects = ("first", "second")
    assert checks.are_package_checks_passed(release, passed, archives, projects=projects)
    assert not checks.are_package_checks_passed(release, passed[:1], archives, projects=projects)
    assert not checks.are_package_checks_passed(release, passed, archives[:-1], projects=projects)
    assert not checks.are_package_checks_passed(
        checks.DIAGNOSTIC_MODE, passed, archives, projects=projects
    )


def test_qualification_environment_removes_ambient_redirectors(tmp_path: Path) -> None:
    redirected = tmp_path / "redirected"
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "PYTHONHOME": str(redirected / "python-home"),
            "PYTHONPATH": str(redirected / "imports"),
            "PYTEST_ADDOPTS": "-k selected",
            "UV_PROJECT": str(redirected / "project"),
            "UV_PROJECT_ENVIRONMENT": str(redirected / "environment"),
            "VIRTUAL_ENV": str(redirected / "venv"),
        },
    )
    assert environment["VIRTUAL_ENV"] == str(Path(sys.prefix).resolve())
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert not checks.UNTRUSTED_STAGE_ENVIRONMENT_KEYS & environment.keys()


def test_execution_storage_is_exclusive_and_preserves_sibling_runs(tmp_path: Path) -> None:
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    sentinel = sibling / "retained.txt"
    sentinel.write_text("previous evidence", encoding="utf-8")
    with checks.qualification_storage(tmp_path, windows=False) as first:
        (first / "temporary.txt").write_text("run one", encoding="utf-8")
        with checks.qualification_storage(tmp_path, windows=False) as second:
            assert first != second
            assert first.is_relative_to(tmp_path)
            assert second.is_relative_to(tmp_path)
        assert not second.exists()
        assert (first / "temporary.txt").read_text(encoding="utf-8") == "run one"
    assert not first.exists()
    assert sentinel.read_text(encoding="utf-8") == "previous evidence"


def test_execution_storage_is_removed_after_cancellation(tmp_path: Path) -> None:
    with (
        pytest.raises(KeyboardInterrupt),
        checks.qualification_storage(tmp_path, windows=False) as root,
    ):
        (root / "partial-build").write_bytes(b"temporary build")
        raise KeyboardInterrupt
    assert not root.exists()
    assert tmp_path.is_dir()


def test_nested_execution_storage_uses_the_bound_short_parent(tmp_path: Path) -> None:
    with checks.qualification_storage(tmp_path, windows=False) as outer:
        environment = checks.qualification_environment(
            tmp_path / "evidence",
            {"DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient")},
            environment_root=outer,
        )
        with checks.qualification_storage(source=environment, windows=False) as root:
            assert root.parent == tmp_path
            assert not root.is_relative_to(outer)
        assert not root.exists()


def test_standalone_child_environment_discards_ambient_storage_binding(tmp_path: Path) -> None:
    environment = checks.qualification_environment(
        tmp_path / "evidence",
        {
            "DESIGNOPT_QUALIFICATION": "1",
            "DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "ambient"),
        },
    )
    assert "DESIGNOPT_QUALIFICATION_STORAGE_PARENT" not in environment


def test_explicit_execution_parent_overrides_an_enclosing_binding(tmp_path: Path) -> None:
    requested = tmp_path / "requested"
    environment = {
        "DESIGNOPT_QUALIFICATION": "1",
        "DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(tmp_path / "enclosing"),
    }
    with checks.qualification_storage(requested, source=environment, windows=False) as root:
        assert root.parent == requested
    assert not root.exists()


def test_unbound_storage_redirector_does_not_control_default_parent(tmp_path: Path) -> None:
    ambient_parent = tmp_path / "ambient"
    environment = {"DESIGNOPT_QUALIFICATION_STORAGE_PARENT": str(ambient_parent)}
    with checks.qualification_storage(source=environment, windows=False) as root:
        assert not root.is_relative_to(ambient_parent)
    assert not root.exists()


def test_windows_execution_storage_rejects_an_excessively_long_parent(tmp_path: Path) -> None:
    parent = tmp_path / ("long-parent-" * 8)
    with (
        pytest.raises(checks.ExecutionPathError, match="environment-root"),
        checks.qualification_storage(parent, windows=True),
    ):
        pytest.fail("An over-budget execution root was accepted")
    assert not tuple(parent.iterdir())


def _metadata_workspace(root: Path) -> Path:
    """Write the required release metadata files of a controlled umbrella workspace."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "designopt"\nversion = "3.0.0"\n', encoding="utf-8"
    )
    for name in checks.REQUIRED_METADATA_FILES:
        text = "# Changelog\n\n## Unreleased\n" if name == "CHANGELOG.md" else f"{name}\n"
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_metadata_check_accepts_independent_distribution_versions(tmp_path: Path) -> None:
    root = _metadata_workspace(tmp_path)
    application = root / "apps" / "designopt-xray"
    application.mkdir(parents=True)
    (application / "pyproject.toml").write_text(
        '[project]\nname = "designopt-xray"\nversion = "8.1.0rc1"\n', encoding="utf-8"
    )
    (application / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n", encoding="utf-8")
    assert checks.release_metadata_errors(root) == []


@pytest.mark.parametrize(
    ("content", "diagnostic"),
    [
        pytest.param(None, "missing", id="missing-root-changelog"),
        pytest.param("# Changelog\n", "heading", id="no-release-heading"),
        pytest.param("# Changelog\n\n## 1.0.0\n", "Unreleased", id="released-heading-first"),
    ],
)
def test_root_changelog_has_one_actionable_metadata_diagnostic(
    tmp_path: Path, content: str | None, diagnostic: str
) -> None:
    root = _metadata_workspace(tmp_path)
    changelog = root / "CHANGELOG.md"
    if content is None:
        changelog.unlink()
    else:
        changelog.write_text(content, encoding="utf-8")
    errors = checks.release_metadata_errors(root)
    assert len(errors) == 1
    assert "CHANGELOG.md" in errors[0]
    assert diagnostic in errors[0]


@pytest.mark.parametrize(("version", "valid"), [("1.0.0", True), ("1.0-rc1", False)])
def test_metadata_check_requires_canonical_versions(
    tmp_path: Path, version: str, valid: bool
) -> None:
    root = _metadata_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "designopt"\nversion = "{version}"\n', encoding="utf-8"
    )
    assert (checks.release_metadata_errors(root) == []) is valid
