"""Tests for fail-closed verification of publishable artifact bytes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import publish_qualified_artifacts
import run_pre_release_checks
from tooling.distributions import RELEASE_DISTRIBUTIONS


def _record(path: Path, root: Path | None = None) -> dict[str, str | int]:
    """Return one report-compatible hash and size record."""

    return {
        "file": path.name if root is None else path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": path.stat().st_size,
    }


def _qualified_report(
    root: Path,
    *,
    stale_evidence: bool = False,
) -> tuple[Path, tuple[Path, ...]]:
    """Create complete retained evidence for the current qualification policy."""

    distribution_root = root / "distributions"
    log_root = root / "logs"
    distribution_root.mkdir(parents=True)
    log_root.mkdir()
    names = (
        item.name.replace("-", "_") + suffix
        for item in RELEASE_DISTRIBUTIONS
        for suffix in ("-1.0-py3-none-any.whl", "-1.0.tar.gz")
    )
    artifacts: list[Path] = []
    for index, name in enumerate(names):
        path = distribution_root / name
        path.write_bytes(f"artifact-{index}".encode())
        artifacts.append(path)

    started = datetime(2026, 8, 23, tzinfo=UTC)
    finished = started + timedelta(minutes=1)
    stages: list[run_pre_release_checks.StageResult] = []
    for index, definition in enumerate(run_pre_release_checks.stage_commands(root)):
        stage_id = definition.stage_id
        log = log_root / f"{stage_id}.log"
        log.write_text(f"{stage_id} passed\n", encoding="utf-8")
        declared_outputs = (
            f"logs/{stage_id}.log",
            *definition.declared_outputs,
        )
        for declared in declared_outputs:
            if declared.startswith("logs/") or any(character in declared for character in "*?["):
                continue
            output = root / declared
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(f"{stage_id} evidence\n", encoding="utf-8")
        stages.append(
            run_pre_release_checks.StageResult(
                stage_id=stage_id,
                name=stage_id,
                command=("nox", "-s", stage_id),
                duration_seconds=1.0,
                return_code=0,
                status="passed",
                log_file=str(log.resolve()),
                started_at=(started + timedelta(seconds=index)).isoformat(),
                finished_at=(started + timedelta(seconds=index + 1)).isoformat(),
                declared_outputs=declared_outputs,
                environment={"PYTHONUTF8": "1"},
            )
        )

    repository: dict[str, str | bool | None] = {
        "commit": "abc123",
        "dirty": False,
        "root": str(root),
    }
    report_file = root / "pre-release-report.json"
    evidence_baseline = (
        run_pre_release_checks.evidence_snapshot(root, stages) if stale_evidence else {}
    )
    with patch.object(run_pre_release_checks, "_repository_identity", return_value=repository):
        run_pre_release_checks.write_report(
            report_file,
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            mode=run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source={
                **repository,
                "uv_lock_sha256": hashlib.sha256(
                    (run_pre_release_checks.PYTHON_ROOT / "uv.lock").read_bytes()
                ).hexdigest(),
            },
        )
    return report_file, tuple(artifacts)


def _approved_attestation(
    report_file: Path,
    path: Path,
    *,
    target: str = "pypi",
) -> Path:
    """Write a valid two-party attestation for a qualified fixture."""

    release = publish_qualified_artifacts.verify_release(report_file)
    attestation = publish_qualified_artifacts.attestation_template(release)
    attestation["independent_review"] = {
        "reviewer": "release-reviewer@example.test",
        "independent": True,
        "approved": True,
        "reviewed_at": "2026-08-23T00:02:00+00:00",
        "evidence": "ticket:review-42",
    }
    attestation["publication_owner"] = {
        "owner": "publication-owner@example.test",
        "approved": True,
        "approved_at": "2026-08-23T00:03:00+00:00",
        "target": target,
        "evidence": "ticket:publish-43",
    }
    path.write_text(json.dumps(attestation), encoding="utf-8")
    return path


def test_verification_accepts_only_exact_qualified_bytes(tmp_path: Path) -> None:
    """Verification succeeds before tampering and rejects changed archive bytes."""

    report_file, artifacts = _qualified_report(tmp_path)
    assert publish_qualified_artifacts.verified_artifacts(report_file) == artifacts
    assert publish_qualified_artifacts.main(("--report", str(report_file))) == 0

    artifacts[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        publish_qualified_artifacts.verified_artifacts(report_file)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("return_code", 9),
        ("return_code", False),
        ("error", "injected stage failure"),
    ),
)
def test_publisher_rejects_contradictory_passed_stage_outcomes(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    """A passed label cannot override retained process-failure evidence."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["stages"][0][field] = value
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="required stage is not passed"):
        publish_qualified_artifacts.verify_release(report_file)


def test_runner_written_report_crosses_the_publication_boundary(tmp_path: Path) -> None:
    """The runner's real report schema is the publisher's accepted release contract."""

    report_file, artifacts = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert report["mode"] == run_pre_release_checks.RELEASE_QUALIFICATION_MODE
    expected_primary_outputs = {
        output
        for outputs in run_pre_release_checks.REQUIRED_STAGE_PRIMARY_OUTPUTS.values()
        for output in outputs
        if not any(character in output for character in "*?[")
    }
    expected_fresh_files = {
        *(f"distributions/{path.name}" for path in artifacts),
        *(f"logs/{stage_id}.log" for stage_id in run_pre_release_checks.REQUIRED_STAGE_IDS),
        *expected_primary_outputs,
    }
    assert report["evidence"]["qualification_transaction"] == {
        "all_required_outputs_fresh": True,
        "baseline_file_count": 0,
        "fresh_files": sorted(expected_fresh_files),
    }
    assert publish_qualified_artifacts.verified_artifacts(report_file) == artifacts


def test_stale_runner_evidence_cannot_cross_the_publication_boundary(tmp_path: Path) -> None:
    """A real runner report cannot qualify files unchanged from its starting snapshot."""

    report_file, _ = _qualified_report(tmp_path, stale_evidence=True)
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert report["release_qualified"] is False
    assert report["evidence"]["qualification_transaction"]["all_required_outputs_fresh"] is False
    with pytest.raises(ValueError, match="not release-qualified"):
        publish_qualified_artifacts.verified_artifacts(report_file)


def test_publisher_rejects_report_without_freshness_binding(tmp_path: Path) -> None:
    """A self-asserted pass cannot omit the runner's transaction evidence."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"].pop("qualification_transaction")
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="qualification transaction"):
        publish_qualified_artifacts.verify_release(report_file)


def test_publisher_rejects_freshness_claim_not_bound_to_every_hash(tmp_path: Path) -> None:
    """Freshness paths must cover the same artifact and evidence hashes being published."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"]["qualification_transaction"]["fresh_files"].pop()
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="hash-bound release evidence"):
        publish_qualified_artifacts.verify_release(report_file)


@pytest.mark.parametrize(
    "relative",
    [
        "qualification-sbom.cdx.json",
        "qualification-provenance.intoto.json",
        "logs/metadata.log",
    ],
)
def test_verification_rejects_tampered_evidence(tmp_path: Path, relative: str) -> None:
    """SBOM, provenance, and every retained stage log are hash-bound."""

    report_file, _ = _qualified_report(tmp_path)
    (tmp_path / relative).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        publish_qualified_artifacts.verify_release(report_file)


def test_rehashed_sbom_tampering_still_fails_structural_validation(tmp_path: Path) -> None:
    """Updating a report hash cannot hide an SBOM whose lock binding changed."""

    report_file, _ = _qualified_report(tmp_path)
    sbom = tmp_path / "qualification-sbom.cdx.json"
    payload = json.loads(sbom.read_text(encoding="utf-8"))
    payload["metadata"]["properties"][0]["value"] = "0" * 64
    sbom.write_text(json.dumps(payload), encoding="utf-8")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"]["sbom"] = _record(sbom)
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=r"not bound to the qualified uv\.lock"):
        publish_qualified_artifacts.verify_release(report_file)


def test_rehashed_provenance_tampering_still_fails_subject_binding(tmp_path: Path) -> None:
    """A structurally changed provenance subject cannot be blessed by rehashing it."""

    report_file, _ = _qualified_report(tmp_path)
    provenance = tmp_path / "qualification-provenance.intoto.json"
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    payload["subject"][0]["digest"]["sha256"] = "0" * 64
    provenance.write_text(json.dumps(payload), encoding="utf-8")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"]["provenance"] = _record(provenance)
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="subjects do not match"):
        publish_qualified_artifacts.verify_release(report_file)


def test_declared_output_and_safe_environment_contracts_fail_closed(tmp_path: Path) -> None:
    """Stage records cannot add a secret-shaped field or claim missing evidence."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["stages"][0]["environment"]["TOKEN"] = "secret"
    report_file.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe environment"):
        publish_qualified_artifacts.verify_release(report_file)

    report_file, _ = _qualified_report(tmp_path / "second")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["stages"][0]["declared_outputs"] = ["missing-evidence.json"]
    provenance = report_file.parent / "qualification-provenance.intoto.json"
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    payload["predicate"]["buildDefinition"]["externalParameters"]["stages"][0][
        "declaredOutputs"
    ] = ["missing-evidence.json"]
    provenance.write_text(json.dumps(payload), encoding="utf-8")
    report["evidence"]["provenance"] = _record(provenance)
    report_file.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="does not declare the required evidence"):
        publish_qualified_artifacts.verify_release(report_file)


def test_publish_requires_a_structured_attestation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An explicit publish flag alone cannot cross the publication boundary."""

    report_file, _ = _qualified_report(tmp_path)

    def forbidden_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("publication must not start")

    monkeypatch.setattr(publish_qualified_artifacts.subprocess, "run", forbidden_run)
    assert publish_qualified_artifacts.main(("--report", str(report_file), "--publish")) == 2


@pytest.mark.parametrize("selection", [None, "designopt-point"])
def test_publication_uses_only_attested_verified_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    selection: str | None,
) -> None:
    """Two distinct approvals permit only exact retained archives, without rebuild."""

    report_file, artifacts = _qualified_report(tmp_path)
    target = "https://index.test"
    attestation = _approved_attestation(report_file, tmp_path / "approval.json", target=target)
    observed: dict[str, object] = {}

    def fake_run(command: list[str], *, cwd: Path, **_options: object) -> SimpleNamespace:
        """Observe the actual upload target and retained archive selection."""
        observed.update(command=command, cwd=cwd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(publish_qualified_artifacts.subprocess, "run", fake_run)
    result = publish_qualified_artifacts.main(
        (
            "--report",
            str(report_file),
            "--attestation",
            str(attestation),
            "--publish",
            "--publish-url",
            target,
            *(("--distribution", selection) if selection is not None else ()),
        )
    )

    assert result == 0
    command = observed["command"]
    assert command[:2] == ["uv", "publish"]
    assert command[command.index("--publish-url") + 1] == target
    expected = {
        str(path)
        for path in artifacts
        if selection is None or path.name.startswith("designopt_point-")
    }
    uploaded = {value for value in command if value.endswith((".whl", ".tar.gz"))}
    assert uploaded == expected
    assert observed["cwd"] == publish_qualified_artifacts.PYTHON_ROOT


def test_publication_rechecks_bytes_after_attestation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A mutation during approval validation is caught before the uploader starts."""

    report_file, artifacts = _qualified_report(tmp_path)
    attestation = _approved_attestation(report_file, tmp_path / "approval.json")

    def mutate_after_verification(*_args: object, **_kwargs: object) -> None:
        artifacts[0].write_bytes(b"changed after verification")

    def forbidden_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("publication must not start with changed bytes")

    monkeypatch.setattr(
        publish_qualified_artifacts,
        "verify_attestation",
        mutate_after_verification,
    )
    monkeypatch.setattr(publish_qualified_artifacts.subprocess, "run", forbidden_run)
    assert (
        publish_qualified_artifacts.main(
            (
                "--report",
                str(report_file),
                "--attestation",
                str(attestation),
                "--publish",
            )
        )
        == 2
    )


def test_attestation_must_remain_bound_and_independent(tmp_path: Path) -> None:
    """Stale qualification hashes and identical approval identities fail closed."""

    report_file, _ = _qualified_report(tmp_path)
    path = _approved_attestation(report_file, tmp_path / "approval.json")
    release = publish_qualified_artifacts.verify_release(report_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["qualification"]["report_sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="exact qualified release"):
        publish_qualified_artifacts.verify_attestation(path, release, None)

    path = _approved_attestation(report_file, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["publication_owner"]["owner"] = payload["independent_review"]["reviewer"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct identities"):
        publish_qualified_artifacts.verify_attestation(path, release, None)


def test_attestation_approvals_must_follow_qualification(tmp_path: Path) -> None:
    """An approval at the qualification timestamp is not a later human decision."""

    report_file, _ = _qualified_report(tmp_path)
    path = _approved_attestation(report_file, tmp_path / "approval.json")
    release = publish_qualified_artifacts.verify_release(report_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["independent_review"]["reviewed_at"] = release.report["finished_at"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="later than technical qualification"):
        publish_qualified_artifacts.verify_attestation(path, release, None)


def test_template_is_bound_but_cannot_authorize_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Template generation is verify-only and defaults every decision to denied."""

    report_file, artifacts = _qualified_report(tmp_path)
    template = tmp_path / "attestation-template.json"
    assert (
        publish_qualified_artifacts.main(
            (
                "--report",
                str(report_file),
                "--write-attestation-template",
                str(template),
            )
        )
        == 0
    )
    payload = json.loads(template.read_text(encoding="utf-8"))
    assert payload["independent_review"]["approved"] is False
    assert payload["publication_owner"]["approved"] is False
    binding = payload["qualification"]
    assert binding["report_sha256"] == hashlib.sha256(report_file.read_bytes()).hexdigest()
    assert binding["source_commit"] == "abc123"
    assert binding["artifacts"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts
    }
    report = json.loads(report_file.read_text(encoding="utf-8"))
    expected_evidence = {
        entry["file"]: hashlib.sha256((tmp_path / entry["file"]).read_bytes()).hexdigest()
        for entry in report["evidence"]["retained_files"]
    }
    for channel in ("sbom", "provenance"):
        entry = report["evidence"][channel]
        expected_evidence[channel] = hashlib.sha256(
            (tmp_path / entry["file"]).read_bytes()
        ).hexdigest()
    assert binding["evidence"] == expected_evidence

    def forbidden_upload(*_args: object, **_kwargs: object) -> None:
        """An unapproved template cannot dispatch publication."""
        pytest.fail("uploader invoked without approval")

    monkeypatch.setattr(publish_qualified_artifacts.subprocess, "run", forbidden_upload)
    assert (
        publish_qualified_artifacts.main(
            (
                "--report",
                str(report_file),
                "--attestation",
                str(template),
                "--publish",
            )
        )
        == 2
    )


def test_select_component_artifacts_leaves_siblings_out() -> None:
    """Independent publication selects both formats only for the requested project."""
    point = (Path("designopt_point-1.2-py3-none-any.whl"), Path("designopt_point-1.2.tar.gz"))
    archives = (*point, Path("designopt_core-1.0.tar.gz"))
    assert publish_qualified_artifacts.select_artifacts(archives, ("designopt-point",)) == point


@pytest.mark.parametrize("names", [("designopt-core",), ("unknown",)])
def test_selection_rejects_missing_artifact_pairs(names: tuple[str, ...]) -> None:
    """Incomplete or unknown selections cannot silently upload a partial release."""
    with pytest.raises(ValueError):
        publish_qualified_artifacts.select_artifacts((Path("designopt_core-1.0.tar.gz"),), names)
