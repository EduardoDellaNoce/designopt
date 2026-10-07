"""Check verification and publication of the exact retained release bytes.

Mutate controlled evidence and approvals to confirm that invalid inputs prevent
uploading.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.release_evidence_support import _qualified_report, _record
from tooling import publication as publish_qualified_artifacts


def _approved_attestation(
    report_file: Path,
    path: Path,
    *,
    target: str = "pypi",
) -> Path:
    """Write a valid two-party attestation for a qualified release fixture.

    An attestation records approval decisions and release content hashes.
    A fixture supplies controlled evidence for a test; these approval identities are synthetic."""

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
    """Verify that verification succeeds before tampering and rejects changed archive bytes."""

    report_file, artifacts = _qualified_report(tmp_path)
    assert publish_qualified_artifacts.verified_artifacts(report_file) == artifacts
    assert publish_qualified_artifacts.main(("--report", str(report_file))) == 0

    artifacts[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        publish_qualified_artifacts.verified_artifacts(report_file)


def test_retained_candidate_survives_workspace_project_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that changed workspace metadata cannot change retained candidate selection.

    The archive inventory identifies the tested projects. Current project discovery
    applies only when creating a new candidate.
    """

    report_file, artifacts = _qualified_report(
        tmp_path / "retained", projects=("retired-core", "retired-point")
    )
    workspace = tmp_path / "current-workspace"
    workspace.mkdir()
    (workspace / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n'
        '[project]\nname = "replacement-project"\nversion = "3.0"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(publish_qualified_artifacts, "PYTHON_ROOT", workspace)

    assert publish_qualified_artifacts.verified_artifacts(report_file) == artifacts
    assert publish_qualified_artifacts.select_artifacts(artifacts, ()) == artifacts
    selected = publish_qualified_artifacts.select_artifacts(artifacts, ("retired-point",))
    assert {path.name for path in selected} == {
        "retired_point-1.0-py3-none-any.whl",
        "retired_point-1.0.tar.gz",
    }
    assert (
        publish_qualified_artifacts.main(
            ("--report", str(report_file), "--distribution", "retired-point")
        )
        == 0
    )


def test_current_project_cannot_be_selected_from_an_old_candidate(tmp_path: Path) -> None:
    """Verify that a new project name cannot select absent retained artifacts."""

    report_file, artifacts = _qualified_report(tmp_path, projects=("retired-core",))
    with pytest.raises(ValueError, match="qualified wheel and sdist"):
        publish_qualified_artifacts.select_artifacts(artifacts, ("replacement-project",))
    assert (
        publish_qualified_artifacts.main(
            ("--report", str(report_file), "--distribution", "replacement-project")
        )
        == 2
    )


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
    """Verify that a passed label cannot override retained process-failure evidence."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["stages"][0][field] = value
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="required stage is not passed"):
        publish_qualified_artifacts.verify_release(report_file)


def test_runner_written_report_crosses_the_publication_boundary(tmp_path: Path) -> None:
    """Verify that candidate report bytes can be reviewed without selected release support."""

    report_file, artifacts = _qualified_report(tmp_path, release_support=False)
    assert publish_qualified_artifacts.verified_artifacts(report_file) == artifacts


def test_current_source_changes_do_not_invalidate_tested_archives(tmp_path: Path) -> None:
    """Verify that retained candidate evidence remains valid after live source changes.

    Content hashes identify the tested candidate without reading its current source.
    """

    report_file, artifacts = _qualified_report(tmp_path)
    (tmp_path / "source-inputs" / "pyproject.toml").write_text(
        "changed live source\n", encoding="utf-8"
    )
    release = publish_qualified_artifacts.verify_release(report_file)
    assert release.artifacts == artifacts


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("scheme", "git-commit"),
        ("sha256", "not-a-digest"),
        ("sha256", "g" * 64),
        ("file_count", True),
        ("file_count", 0),
        ("file_count", -1),
    ),
)
def test_publisher_rejects_invalid_source_content_identity(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    """Reject unsupported source identity schemes and malformed digest records."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["environment"]["source"][field] = value
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="source content identity"):
        publish_qualified_artifacts.verify_release(report_file)


def test_publisher_rejects_contradictory_candidate_source_identity(tmp_path: Path) -> None:
    """Reject different recorded candidate identities despite an unchanged-source claim."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["environment"]["initial_candidate_source"]["sha256"] = "0" * 64
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="candidate source identities do not match"):
        publish_qualified_artifacts.verify_release(report_file)


def test_stage_order_does_not_change_candidate_verification(tmp_path: Path) -> None:
    """Verify that report ordering does not alter completed checks and retained bytes."""

    report_file, artifacts = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["stages"].reverse()
    provenance = tmp_path / report["evidence"]["provenance"]["file"]
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    payload["predicate"]["buildDefinition"]["externalParameters"]["stages"].reverse()
    provenance.write_text(json.dumps(payload), encoding="utf-8")
    report["evidence"]["provenance"] = _record(provenance)
    report_file.write_text(json.dumps(report), encoding="utf-8")

    assert publish_qualified_artifacts.verified_artifacts(report_file) == artifacts


@pytest.mark.parametrize("change", ["missing", "duplicate"])
def test_candidate_checks_cannot_be_missing_or_repeated(tmp_path: Path, change: str) -> None:
    """Verify that reordered evidence still requires each candidate check once."""

    report_file, _ = _qualified_report(tmp_path, release_support=False)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if change == "missing":
        report["stages"].pop()
    else:
        report["stages"].append(report["stages"][0])
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=r"missing candidate checks|repeats a stage"):
        publish_qualified_artifacts.verify_release(report_file)


def test_support_claim_requires_selected_checks(tmp_path: Path) -> None:
    """Verify that a report flag cannot substitute for completed release support checks."""

    report_file, _ = _qualified_report(tmp_path, release_support=False)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["support_qualified"] = True
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="missing selected release checks"):
        publish_qualified_artifacts.verify_release(report_file)


def test_stale_runner_evidence_cannot_cross_the_publication_boundary(tmp_path: Path) -> None:
    """Check that a real runner report cannot qualify files unchanged from its starting
    snapshot (an independent saved state copy)."""

    report_file, _ = _qualified_report(tmp_path, stale_evidence=True)
    report = json.loads(report_file.read_text(encoding="utf-8"))

    assert report["release_qualified"] is False
    assert report["evidence"]["qualification_transaction"]["all_required_outputs_fresh"] is False
    with pytest.raises(ValueError, match="not release-qualified"):
        publish_qualified_artifacts.verified_artifacts(report_file)


def test_publisher_rejects_report_without_freshness_binding(tmp_path: Path) -> None:
    """Verify that a self-asserted pass cannot omit the runner's transaction evidence."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"].pop("qualification_transaction")
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="qualification transaction"):
        publish_qualified_artifacts.verify_release(report_file)


def test_publisher_rejects_freshness_claim_not_bound_to_every_hash(tmp_path: Path) -> None:
    """Verify that freshness paths must cover the same artifact (a generated file, such as an
    archive or report) and evidence hashes being
    published.
    """

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"]["qualification_transaction"]["fresh_files"].pop()
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="hash-bound release evidence"):
        publish_qualified_artifacts.verify_release(report_file)


@pytest.mark.parametrize(
    "relative",
    [
        "qualification-source-inventory.json",
        "qualification-sbom.cdx.json",
        "qualification-provenance.intoto.json",
        "logs/metadata.log",
    ],
)
def test_verification_rejects_tampered_evidence(tmp_path: Path, relative: str) -> None:
    """Verify that software bill of materials (SBOM), provenance (a record linking source,
    inputs, and generated results), and every retained stage log are linked by recorded
    content hashes."""

    report_file, _ = _qualified_report(tmp_path)
    (tmp_path / relative).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        publish_qualified_artifacts.verify_release(report_file)


def test_rehashed_sbom_tampering_still_fails_structural_validation(tmp_path: Path) -> None:
    """Verify that updating a report hash cannot hide a software bill of materials (SBOM) whose
    link to the dependency-lock contents changed.
    """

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


def test_rehashed_lock_tampering_cannot_change_tested_dependencies(tmp_path: Path) -> None:
    """Verify that a changed retained lock cannot substitute different tested dependencies.

    The candidate lock digest also binds the dependency inventory and provenance.
    """

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    lockfile = tmp_path / "qualification-inputs/uv.lock"
    lockfile.write_text('version = 1\n\n[[package]]\nname = "other"\nversion = "2.0"\n')
    for index, record in enumerate(report["evidence"]["retained_files"]):
        if record["file"] == "qualification-inputs/uv.lock":
            report["evidence"]["retained_files"][index] = _record(lockfile, tmp_path)
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="candidate lock does not match"):
        publish_qualified_artifacts.verify_release(report_file)


def test_rehashed_provenance_tampering_still_fails_subject_binding(tmp_path: Path) -> None:
    """Check that a changed provenance (a record linking source, inputs, and generated results)
    subject still fails after its hash is updated."""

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


@pytest.mark.parametrize("change", ["source_digest", "source_scheme"])
def test_rehashed_provenance_must_match_source_content_identity(
    tmp_path: Path, change: str
) -> None:
    """Reject changed source bindings although the provenance file hash is updated."""

    report_file, _ = _qualified_report(tmp_path)
    provenance = tmp_path / "qualification-provenance.intoto.json"
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    predicate = payload["predicate"]
    if change == "source_digest":
        dependency = next(
            item
            for item in predicate["buildDefinition"]["resolvedDependencies"]
            if item["uri"] == "local-source"
        )
        dependency["digest"]["sha256"] = "0" * 64
    else:
        predicate["runDetails"]["metadata"]["sourceIdentityScheme"] = "unsupported"
    provenance.write_text(json.dumps(payload), encoding="utf-8")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["evidence"]["provenance"] = _record(provenance)
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=r"source digest|run details"):
        publish_qualified_artifacts.verify_release(report_file)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("file", "../escape.py", "source inventory file"),
        ("file", "./module.py", "source inventory file"),
        ("sha256", "g" * 64, "invalid hash or size"),
        ("size", True, "invalid hash or size"),
    ),
)
def test_rehashed_source_inventory_rejects_invalid_file_records(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    """Reject unsafe or malformed source records after their outer digest is updated."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    inventory = tmp_path / report["evidence"]["source_inventory"]["file"]
    payload = json.loads(inventory.read_text(encoding="utf-8"))
    payload[0][field] = value
    inventory.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    report["evidence"]["source_inventory"] = _record(inventory)
    report["environment"]["source"]["sha256"] = _record(inventory)["sha256"]
    report["environment"]["initial_candidate_source"] = report["environment"]["source"].copy()
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        publish_qualified_artifacts.verify_release(report_file)


@pytest.mark.parametrize("change", ["missing_file", "duplicate_path", "unsorted_paths"])
def test_rehashed_source_inventory_retains_a_complete_unique_inventory(
    tmp_path: Path, change: str
) -> None:
    """Reject dropped records, duplicate names, and noncanonical source ordering."""

    report_file, _ = _qualified_report(tmp_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    inventory = tmp_path / report["evidence"]["source_inventory"]["file"]
    payload = json.loads(inventory.read_text(encoding="utf-8"))
    if change == "missing_file":
        payload.pop()
    elif change == "duplicate_path":
        payload[1]["file"] = payload[0]["file"]
    else:
        payload.reverse()
    inventory.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    report["evidence"]["source_inventory"] = _record(inventory)
    report["environment"]["source"]["sha256"] = _record(inventory)["sha256"]
    report["environment"]["initial_candidate_source"] = report["environment"]["source"].copy()
    report_file.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=r"declared file count|sorted and unique"):
        publish_qualified_artifacts.verify_release(report_file)


def test_declared_output_and_safe_environment_contracts_fail_closed(tmp_path: Path) -> None:
    """Verify that stage records cannot add a secret-shaped field or claim missing evidence."""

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
    """Verify that an explicit publish flag alone cannot cross the publication boundary."""

    report_file, _ = _qualified_report(tmp_path)

    def forbidden_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("publication must not start")

    monkeypatch.setattr(publish_qualified_artifacts.subprocess, "run", forbidden_run)
    assert publish_qualified_artifacts.main(("--report", str(report_file), "--publish")) == 2


def test_candidate_without_release_support_cannot_be_published(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that approval cannot replace the selected release support checks."""

    report_file, _ = _qualified_report(tmp_path, release_support=False)
    attestation = _approved_attestation(report_file, tmp_path / "approval.json")

    def forbidden_upload(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("publication requires release support")

    monkeypatch.setattr(publish_qualified_artifacts.subprocess, "run", forbidden_upload)
    assert (
        publish_qualified_artifacts.main(
            ("--report", str(report_file), "--attestation", str(attestation), "--publish")
        )
        == 2
    )


@pytest.mark.parametrize("selection", [None, "designopt-point"])
def test_publication_uses_only_attested_verified_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    selection: str | None,
) -> None:
    """Verify that two approvals permit private copies of selected qualified archive bytes."""

    report_file, artifacts = _qualified_report(tmp_path)
    target = "https://index.test"
    attestation = _approved_attestation(report_file, tmp_path / "approval.json", target=target)
    observed: dict[str, object] = {}

    def fake_run(command: list[str], *, cwd: Path, **_options: object) -> SimpleNamespace:
        """Observe the upload target and bytes while private storage is owned."""
        uploaded_paths = [Path(value) for value in command if value.endswith((".whl", ".tar.gz"))]
        observed.update(
            command=command,
            cwd=cwd,
            uploaded_bytes={path.name: path.read_bytes() for path in uploaded_paths},
        )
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
    assert command[command.index("--publish-url") + 1] == target
    expected = {
        path.name: path.read_bytes()
        for path in artifacts
        if selection is None or path.name.startswith("designopt_point-")
    }
    uploaded = {Path(value) for value in command if value.endswith((".whl", ".tar.gz"))}
    assert observed["uploaded_bytes"] == expected
    assert uploaded.isdisjoint(artifacts)
    assert all(not path.exists() for path in uploaded)
    assert observed["cwd"] == publish_qualified_artifacts.PYTHON_ROOT


def test_publication_rechecks_bytes_after_attestation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that a mutation during approval validation is caught before the uploader starts."""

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
    """Verify that stale qualification hashes and identical approval identities reject
    incomplete or invalid inputs."""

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
    """Verify that an approval at the qualification timestamp is not a later human decision."""

    report_file, _ = _qualified_report(tmp_path)
    path = _approved_attestation(report_file, tmp_path / "approval.json")
    release = publish_qualified_artifacts.verify_release(report_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["independent_review"]["reviewed_at"] = release.report["finished_at"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="later than technical qualification"):
        publish_qualified_artifacts.verify_attestation(path, release, None)


def test_attestation_cannot_approve_a_different_source_identity(tmp_path: Path) -> None:
    """Reject approval that identifies source other than the tested candidate."""

    report_file, _ = _qualified_report(tmp_path)
    path = _approved_attestation(report_file, tmp_path / "approval.json")
    release = publish_qualified_artifacts.verify_release(report_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["qualification"]["source_identity"]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="exact qualified release"):
        publish_qualified_artifacts.verify_attestation(path, release, None)


def test_template_is_bound_but_cannot_authorize_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that template generation is verify-only and defaults every decision to denied."""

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
    assert binding["artifacts"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts
    }
    report = json.loads(report_file.read_text(encoding="utf-8"))
    expected_evidence = {
        entry["file"]: hashlib.sha256((tmp_path / entry["file"]).read_bytes()).hexdigest()
        for entry in report["evidence"]["retained_files"]
    }
    for channel in ("source_inventory", "sbom", "provenance"):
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
    """Verify that independent publication selects both formats only for the requested project."""
    point = (Path("designopt_point-1.2-py3-none-any.whl"), Path("designopt_point-1.2.tar.gz"))
    archives = (*point, Path("designopt_core-1.0.tar.gz"))
    assert publish_qualified_artifacts.select_artifacts(archives, ("designopt-point",)) == point


@pytest.mark.parametrize("names", [("designopt-core",), ("unknown",)])
def test_selection_rejects_missing_artifact_pairs(names: tuple[str, ...]) -> None:
    """Verify that incomplete or unknown selections cannot silently upload a partial release."""
    with pytest.raises(ValueError):
        publish_qualified_artifacts.select_artifacts((Path("designopt_core-1.0.tar.gz"),), names)
