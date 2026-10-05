"""Check release ownership, workspace discovery, and numerical correctness requirements.

Use controlled metadata, file mutations, and process outcomes to verify rejection and
cleanup
behavior.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

import noxfile
import prepare_release
import run_performance_checks as performance
from designopt.point.methods.differential_evolution import DifferentialEvolutionOptions
from designopt.point.problem import OptimizationProblem
from designopt.point.results import PopulationOptimizationResult
from tests.release_evidence_support import _qualified_report
from tooling import publication, qualification
from tooling.distributions import discover_distributions
from tooling.process_scope import ProcessScope
from tooling.repository import copy_workspace_source, repository_identity, workspace_source_files
from tooling.workspace import discover_workspace


def _project(root: Path, name: str, *, buildable: bool = True, dependencies: str = "") -> None:
    """Populate controlled project metadata and independently named public imports."""
    root.mkdir(parents=True, exist_ok=True)
    build = '[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n'
    (root / "pyproject.toml").write_text(
        (build if buildable else "")
        + f'[project]\nname="{name}"\nversion="1.0.0"\n'
        + dependencies,
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n\n- Pending change.\n")


@pytest.mark.parametrize("kind", ["report", "artifact", "sbom", "log"])
def test_attestation_cannot_overwrite_verified_inputs(tmp_path: Path, kind: str) -> None:
    """Check that each evidence category keeps its exact verified bytes after a rejected
    output."""
    report, artifacts = _qualified_report(tmp_path)
    destinations = {
        "report": report,
        "artifact": artifacts[0],
        "sbom": tmp_path / "qualification-sbom.cdx.json",
        "log": tmp_path / "logs/lock.log",
    }
    target = destinations[kind]
    before = target.read_bytes()
    release = publication.verify_release(report)
    with pytest.raises(ValueError, match="destination"):
        publication.write_attestation_template(release, target)
    assert target.read_bytes() == before
    publication.verify_release(report)


def test_attestation_emits_complete_fresh_output(tmp_path: Path) -> None:
    """Verify that fresh output is reviewable and a second writer cannot replace it."""
    report, _ = _qualified_report(tmp_path / "bundle")
    release = publication.verify_release(report)
    target = tmp_path / "review/attestation.json"
    publication.write_attestation_template(release, target)
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["qualification"]["report_sha256"] == release.report_sha256
    assert payload["independent_review"]["approved"] is False
    with pytest.raises(ValueError, match="destination"):
        publication.write_attestation_template(release, target)


def test_publisher_rejects_linked_distribution_root_escape(tmp_path: Path) -> None:
    """Verify that a linked directory cannot move verified artifact (a generated file, such as
    an archive or report) scope outside its report."""
    report, _ = _qualified_report(tmp_path / "bundle")
    original = report.parent / "distributions"
    outside = tmp_path / "outside"
    original.rename(outside)
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(original), str(outside)],
            check=True,
            capture_output=True,
        )
    else:
        original.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match=r"escape|contained"):
            publication.verify_release(report)
    finally:
        if os.name == "nt":
            original.rmdir()
        else:
            original.unlink()


@pytest.mark.parametrize("combined", [False, True])
def test_source_identity_scopes_current_bytes_to_python_product(
    tmp_path: Path,
    combined: bool,
) -> None:
    """Verify that source hashes detect product edits and ignore unrelated parent files."""
    workspace = tmp_path / "PythonPort" if combined else tmp_path / "standalone"
    _project(workspace, "example-product")
    initial = repository_identity(workspace)
    (tmp_path / "unrelated-parent.txt").write_text("unrelated product", encoding="utf-8")
    assert repository_identity(workspace) == initial
    source = workspace / "source-change.txt"
    source.write_text("new product input", encoding="utf-8")
    added = repository_identity(workspace)
    assert added["sha256"] != initial["sha256"]
    source.write_text("modified product input", encoding="utf-8")
    assert repository_identity(workspace)["sha256"] != added["sha256"]
    source.unlink()
    assert repository_identity(workspace) == initial


def test_source_identity_ignores_local_outputs_and_detects_renames(tmp_path: Path) -> None:
    """Verify that generated files do not affect identity while source renames do."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "input.txt"
    source.write_text("source bytes", encoding="utf-8")
    initial = repository_identity(workspace)
    for directory in ("artifacts", "RESULTS", ".venv", ".git", "__pycache__"):
        generated = workspace / directory
        generated.mkdir()
        (generated / "output.txt").write_text("local state", encoding="utf-8")
    assert repository_identity(workspace) == initial
    source.rename(workspace / "renamed.txt")
    assert repository_identity(workspace)["sha256"] != initial["sha256"]


def test_source_selection_preserves_authored_hidden_files_and_resources(tmp_path: Path) -> None:
    """Verify that source namespaces and archive resources survive output-name exclusions."""
    workspace = tmp_path / "workspace"
    _project(workspace, "controlled")
    resources = (
        ".gitattributes",
        ".python-version",
        ".config/settings.toml",
        "src/example/build/template.txt",
        "src/example/env/settings.toml",
        "src/example/site/style.css",
        "tests/resources/fixture.tar.gz",
        "tests/resources/example.whl",
        "tests/resources/artifacts/value.txt",
    )
    for relative in resources:
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("authored input", encoding="utf-8")
    selected = {
        path.relative_to(workspace).as_posix() for path in workspace_source_files(workspace)
    }
    assert set(resources).issubset(selected)
    copied = copy_workspace_source(workspace, tmp_path / "candidate")
    assert repository_identity(copied) == repository_identity(workspace)


def test_source_copy_rejects_destination_inside_workspace(tmp_path: Path) -> None:
    """Verify that source copies cannot include their own growing output tree."""
    with pytest.raises(ValueError, match="destination"):
        copy_workspace_source(tmp_path, tmp_path / "candidate")


def test_source_selection_rejects_directory_links(tmp_path: Path) -> None:
    """Verify that linked directories cannot alias or escape selected source."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "source.py").write_text("VALUE = 7\n", encoding="utf-8")
    linked = workspace / "linked"
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked), str(outside)],
            check=True,
            capture_output=True,
        )
    else:
        linked.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match=r"linked|leaves"):
            workspace_source_files(workspace)
    finally:
        if os.name == "nt":
            linked.rmdir()
        else:
            linked.unlink()


def test_workspace_discovery_separates_development_and_public_import_names(tmp_path: Path) -> None:
    """Verify that build eligibility, normalized names and real import roots drive test-group
    choices."""
    _project(tmp_path, "Product_Root")
    component = tmp_path / "packages/strange-folder"
    _project(component, "Other.Component")
    source = component / "src/independent_import"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    _project(tmp_path / "apps/dev-member", "Dev_Member", buildable=False)
    projects = {item.name: item for item in discover_workspace(tmp_path)}
    assert projects["other-component"].import_roots == ("independent_import",)
    assert projects["dev-member"].role == "development"
    assert {item.name for item in discover_distributions(tmp_path)} == {
        "product-root",
        "other-component",
    }


def test_workspace_dependencies_apply_markers_and_normalized_names(tmp_path: Path) -> None:
    """Verify that an inactive peer marker cannot add a local dependency to an install closure."""
    _project(
        tmp_path,
        "Product_Root",
        dependencies=('dependencies=["Other.Component", "Dev_Member; python_version < \'2\'"]\n'),
    )
    _project(tmp_path / "packages/peer", "other-component")
    _project(tmp_path / "apps/inactive", "dev-member")
    assert set(noxfile.workspace_installs("PRODUCT.ROOT", tmp_path)) == {".", "packages/peer"}


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_gate_retains_terminal_nonqualifying_report_after_interruption(
    tmp_path: Path,
    failure: type[BaseException],
) -> None:
    """Verify that cancellation and infrastructure exceptions remain visible without final
    evidence.
    """

    def interrupted(*_arguments: object, **_options: object) -> qualification.StageResult:
        raise failure("controlled interruption")

    with pytest.raises(failure):
        qualification.main(
            [
                "--artifact-root",
                str(tmp_path / "evidence"),
            ],
            stage_executor=interrupted,
        )
    report = json.loads((tmp_path / "evidence/pre-release-report.json").read_text())
    assert report["finished_at"] is not None
    assert report["release_qualified"] is False
    assert report["terminal_failure"]["status"] == (
        "cancelled" if failure is KeyboardInterrupt else "infrastructure_failed"
    )
    assert report["evidence"]["finalized"] is False


def test_release_plan_does_not_overwrite_a_concurrent_edit(tmp_path: Path) -> None:
    """Verify that a candidate collaborator's late edit is retained while the stale plan is
    rejected.
    """
    _project(tmp_path, "designopt")
    (tmp_path / "CITATION.cff").write_text('version: "1.0.0"\n')
    (tmp_path / "uv.lock").write_bytes(b"original lock")
    changes = prepare_release.prepare_changes(
        tmp_path, "designopt", "1.1.0.dev0", date(2026, 10, 2)
    )
    metadata = tmp_path / "pyproject.toml"
    original = metadata.read_bytes()

    def candidate(_changes: object, _root: object, _uv: object) -> bytes:
        metadata.write_bytes(original + b"\n# concurrent edit\n")
        return b"candidate lock"

    with pytest.raises(RuntimeError, match="changed after planning"):
        prepare_release.apply_changes(changes, tmp_path, True, candidate_lock_factory=candidate)
    assert metadata.read_bytes() == original + b"\n# concurrent edit\n"
    assert (tmp_path / "uv.lock").read_bytes() == b"original lock"


@pytest.mark.parametrize("input_kind", ["lock", "peer_metadata"])
def test_release_plan_rejects_changed_candidate_inputs(tmp_path: Path, input_kind: str) -> None:
    """Verify that late changes to every consulted input block replacements and retain the
    edited
    bytes.
    """
    _project(tmp_path, "designopt")
    _project(tmp_path / "packages/peer", "peer-product")
    (tmp_path / "CITATION.cff").write_text('version: "1.0.0"\n')
    (tmp_path / "uv.lock").write_bytes(b"original lock")
    changes = prepare_release.prepare_changes(
        tmp_path, "designopt", "1.1.0.dev0", date(2026, 10, 2)
    )
    selected_metadata = tmp_path / "pyproject.toml"
    selected_before = selected_metadata.read_bytes()
    edited_input = {
        "lock": tmp_path / "uv.lock",
        "peer_metadata": tmp_path / "packages/peer/pyproject.toml",
    }[input_kind]

    def candidate(_changes: object, _root: object, _uv: object) -> bytes:
        edited_input.write_bytes(b"controlled concurrent edit")
        return b"candidate lock"

    with pytest.raises(RuntimeError, match="changed after planning"):
        prepare_release.apply_changes(changes, tmp_path, True, candidate_lock_factory=candidate)
    assert selected_metadata.read_bytes() == selected_before
    assert edited_input.read_bytes() == b"controlled concurrent edit"
    if input_kind != "lock":
        assert (tmp_path / "uv.lock").read_bytes() == b"original lock"


def test_polynomial_oracle_rejects_fractional_exponents() -> None:
    """Verify that count and degree alone do not qualify nonintegral monomials."""
    bad = performance.enumerate_polynomial(1, 1, enumerator=lambda *_: np.array([[0.0], [0.5]]))
    good = performance.enumerate_polynomial(1, 1, enumerator=lambda *_: np.array([[0], [1]]))
    assert bad["correctness"]["passed"] is False
    assert good["correctness"]["passed"] is True


def test_family_oracle_rejects_skipped_fourth_member() -> None:
    """Verify that hand-computed restricted growth string (RGS) progression distinguishes a gap
    after the first three rows.
    """
    assert performance.family_prefix_starts_correctly(
        [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)],
        3,
    )
    assert not performance.family_prefix_starts_correctly(
        [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 2)],
        3,
    )


def test_history_oracle_requires_retained_public_populations() -> None:
    """Verify that a real small optimizer trace passes and the same result stripped of history
    fails.
    """

    def stripped(
        problem: OptimizationProblem, *, options: DifferentialEvolutionOptions
    ) -> PopulationOptimizationResult:
        return replace(performance.differential_evolution(problem, options=options), history=())

    assert performance.point_history(2)["correctness"]["passed"] is True
    assert performance.point_history(2, optimizer=stripped)["correctness"]["passed"] is False


def _alive(process_id: int) -> bool:
    """Return whether the operating system reports that the worker process is alive.

    Query process state directly without using elapsed time as a liveness requirement.
    """
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x00100000, False, process_id)
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(process_id, 0)
        return True
    except ProcessLookupError:
        return False


def test_stage_rejects_and_cleans_a_surviving_descendant(tmp_path: Path) -> None:
    """Verify that a parent that exits successfully cannot leave its worker running beyond the
    stage.
    """
    pid_file = tmp_path / "child.pid"
    child = "import time; time.sleep(30)"
    parent = (
        "import subprocess,sys,pathlib,time; time.sleep(0.2); "
        f"p=subprocess.Popen([sys.executable,'-c',{child!r}]); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))"
    )
    result = qualification.run_stage(
        "owned descendant",
        (sys.executable, "-c", parent),
        dict(os.environ),
        timeout_seconds=5,
        log_file=tmp_path / "worker.log",
    )
    child_id = int(pid_file.read_text())
    try:
        assert result.status == "failed"
        assert result.return_code == 125
        assert not _alive(child_id)
    finally:
        if _alive(child_id):
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(child_id), "/F"], check=False, capture_output=True
                )
            else:
                os.kill(child_id, 9)


def test_process_scope_waits_for_running_members_and_preserves_unowned_processes(
    tmp_path: Path,
) -> None:
    """Verify that termination removes owned processes before returning.

    A pipe reports the child process identifier before its parent blocks.
    This handshake establishes the owned tree without a delay-based readiness check.
    An independent process must remain alive after the owned tree exits.
    """
    blocked = "import threading; threading.Event().wait()"
    parent = (
        "import signal,subprocess,sys,threading; "
        f"p=subprocess.Popen([sys.executable,'-c',{blocked!r}]); "
        "signal.signal(signal.SIGTERM,lambda *_:sys.exit(p.wait())); "
        "print(p.pid,flush=True); threading.Event().wait()"
    )
    scope = ProcessScope(tmp_path)
    independent = subprocess.Popen((sys.executable, "-c", blocked))
    reader, writer = os.pipe()
    try:
        with os.fdopen(reader, "r", encoding="utf-8") as ready_stream:
            with os.fdopen(writer, "w", encoding="utf-8") as log_stream:
                process = scope.start((sys.executable, "-c", parent), dict(os.environ), log_stream)
            try:
                child_id = int(ready_stream.readline())
                assert process.poll() is None
                assert _alive(child_id)
                scope.terminate(process)
                assert not _alive(process.pid)
                assert not _alive(child_id)
                assert independent.poll() is None
            finally:
                scope.terminate(process)
    finally:
        independent.terminate()
        independent.wait(timeout=5)


def test_process_scope_accepts_completed_work_and_repeated_cleanup(tmp_path: Path) -> None:
    """Verify that completed work reports no abandoned members and permits cleanup again.

    The worker exits without descendants. An empty owned job requires no termination wait.
    Repeated cleanup must not inspect or terminate the caller's enclosing job.
    """
    scope = ProcessScope(tmp_path)
    with (tmp_path / "completed.log").open("w", encoding="utf-8") as log_stream:
        process = scope.start((sys.executable, "-c", "pass"), dict(os.environ), log_stream)
        try:
            assert process.wait(timeout=5) == 0
            assert not scope.finish(process)
            scope.terminate(process)
            assert not scope.finish(process)
            assert process.returncode == 0
        finally:
            scope.terminate(process)
