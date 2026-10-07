"""Check release metadata, legal bytes, inventory semantics, and private upload ownership.

Use controlled files and injected upload callbacks. Run no builds, installation cycles,
or network uploads. Parsed metadata and copied bytes are observable release outputs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import noxfile
import prepare_release
from tests.release_evidence_support import _qualified_report, _record
from tests.test_publish_qualified_artifacts import _approved_attestation
from tooling import publication


@pytest.mark.parametrize("quote", ("'", '"'))
@pytest.mark.parametrize("key", ("version", "'version'", '"version"'))
def test_project_version_edit_preserves_other_tables_and_description(quote: str, key: str) -> None:
    """Change the declared version while preserving misleading text and unrelated settings."""

    text = (
        '[tool.before]\nversion = "8.0"\n["project"]\n'
        'description = """\n[tool.false]\nversion = \'9.0\'\n"""\n'
        f"{key} = {quote}1.0{quote} # release version\n"
        'choices = [\n[1, 2],\n[3, 4],\n]\n[tool.after]\nversion = "7.0"\n'
    )
    rendered = prepare_release.replace_project_version(text, "1.1")
    original = tomllib.loads(text)
    expected = {**original, "project": {**original["project"], "version": "1.1"}}
    assert tomllib.loads(rendered) == expected


def test_release_plan_reaches_requested_single_quoted_project_version(tmp_path: Path) -> None:
    """Prepare the requested version without changing unrelated tool metadata."""

    metadata = tmp_path / "pyproject.toml"
    metadata.write_text(
        '[build-system]\nrequires=[]\nbuild-backend="example"\n'
        "[project]\nname='controlled'\nversion='1.0'\n"
        '[tool.other]\nversion="7.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## Unreleased\n\n- Controlled change.\n", encoding="utf-8"
    )
    changes = prepare_release.prepare_changes(tmp_path, "controlled", "1.1.dev0", date(2026, 10, 7))
    output = tomllib.loads(changes[metadata][1])
    assert output["project"]["version"] == "1.1.dev0"
    assert output["tool"]["other"]["version"] == "7.0"


@pytest.mark.parametrize("value", ('"""1.0"""', "'''1.0'''"))
def test_multiline_project_version_is_rejected_before_replacement(value: str) -> None:
    """Reject unsupported string forms instead of editing another version declaration."""

    text = f'[project]\nversion={value}\n[tool.other]\nversion="7.0"\n'
    with pytest.raises(ValueError, match="project version"):
        prepare_release.replace_project_version(text, "1.1")


@pytest.mark.parametrize("value", ("nan", "+nan", "-nan"))
def test_project_version_edit_preserves_unrelated_nan_metadata(value: str) -> None:
    """Accept valid not-a-number metadata while changing only the declared release version."""

    text = (
        '[project]\nversion="1.0"\n[tool.calibration]\n'
        f"missing={value}\nnested=[{{ missing={value}, measured=2.0 }}]\n"
    )
    rendered = prepare_release.replace_project_version(text, "1.1")
    assert tomllib.loads(rendered)["project"]["version"] == "1.1"
    assert rendered.split("[tool.calibration]", 1)[1] == text.split("[tool.calibration]", 1)[1]


@pytest.mark.parametrize(
    "before,after,equivalent",
    [
        ({"nested": [float("nan"), {"value": 2}]}, {"nested": [float("nan"), {"value": 2}]}, True),
        ({"nested": [float("nan"), {"value": 2}]}, {"nested": [float("nan"), {"value": 3}]}, False),
        ({"missing": float("nan")}, {"missing": 0.0}, False),
        ({"value": 1}, {"value": True}, False),
        ([1], [1, 2], False),
        ({"value": 1}, {"other": 1}, False),
    ],
)
def test_toml_equivalence_preserves_types_and_non_nan_values(
    before: object, after: object, equivalent: bool
) -> None:
    """Treat parsed NaNs as equivalent while rejecting real metadata changes."""

    assert prepare_release._toml_values_equal(before, after) is equivalent


def test_candidate_validation_rejects_changed_target_version(tmp_path: Path) -> None:
    """Reject canonical candidate metadata that differs from the prepared target."""

    (tmp_path / "pyproject.toml").write_text(
        '[build-system]\nrequires=[]\nbuild-backend="example"\n'
        '[project]\nname="controlled"\nversion="1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname="controlled"\nversion="1.0"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="target versions"):
        prepare_release._validate_candidate_metadata(tmp_path, {"controlled": "1.1"})


@pytest.mark.parametrize("copied", (b"controlled legal terms", b"different legal terms"))
@pytest.mark.parametrize("declared", (False, True))
def test_wheel_legal_bytes_match_owning_project(
    tmp_path: Path, copied: bytes, declared: bool
) -> None:
    """Check copied legal bytes for default discovery and explicit nested license patterns."""

    legal = "legal/NOTICE.txt" if declared else "LICENSE"
    (tmp_path / "pyproject.toml").write_text(
        ('[project]\nlicense-files=["legal/*.txt"]\n' if declared else ""),
        encoding="utf-8",
    )
    source = tmp_path / "src" / "designopt"
    source.mkdir(parents=True)
    (source / "__init__.py").write_bytes(b"VALUE = 1\n")
    legal_source = tmp_path / legal
    legal_source.parent.mkdir(parents=True, exist_ok=True)
    legal_source.write_bytes(b"controlled legal terms")
    wheel = tmp_path / "designopt-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("designopt/__init__.py", b"VALUE = 1\n")
        for member in ("METADATA", "RECORD", "WHEEL"):
            archive.writestr("designopt-1.0.dist-info/" + member, b"generated metadata")
        archive.writestr("designopt-1.0.dist-info/licenses/" + legal, copied)
    if copied == b"controlled legal terms":
        noxfile.validate_artifact_contents(wheel, tmp_path)
    else:
        with pytest.raises(ValueError, match="Legal source bytes"):
            noxfile.validate_artifact_contents(wheel, tmp_path)


@pytest.mark.parametrize(
    "mutation", ("missing", "foreign", "duplicate", "name", "version", "purl", "type", "malformed")
)
def test_rehashed_sbom_must_describe_retained_candidate_lock(tmp_path: Path, mutation: str) -> None:
    """Reject semantic inventory changes even when their evidence hash is refreshed."""

    report, _ = _qualified_report(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    sbom_file = tmp_path / payload["evidence"]["sbom"]["file"]
    sbom = json.loads(sbom_file.read_text(encoding="utf-8"))
    component = sbom["components"][0]
    if mutation == "missing":
        sbom["components"] = []
    elif mutation == "foreign":
        sbom["components"].append(
            {"type": "library", "name": "foreign", "version": "2.0", "purl": "pkg:pypi/foreign@2.0"}
        )
    elif mutation == "duplicate":
        sbom["components"].append(dict(component))
    elif mutation == "malformed":
        sbom["components"] = ["invalid component"]
    else:
        component[mutation] = "changed"
    sbom_file.write_text(json.dumps(sbom), encoding="utf-8")
    payload["evidence"]["sbom"] = _record(sbom_file)
    report.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SBOM"):
        publication.verify_release(report)


def test_active_qualification_ownership_prevents_release_verification(tmp_path: Path) -> None:
    """Reject otherwise valid release evidence while its owner is still active."""

    report, _ = _qualified_report(tmp_path)
    lock = tmp_path / ".qualification.lock"
    lock.write_text("controlled owner", encoding="utf-8")
    with pytest.raises(ValueError, match="cleanup"):
        publication.verify_release(report)
    lock.unlink()
    assert publication.verify_release(report).report["release_qualified"] is True


@pytest.mark.parametrize("complete", (True, False))
def test_sbom_inventory_checks_every_locked_version_without_requiring_order(
    tmp_path: Path, complete: bool
) -> None:
    """Accept reordered complete inventories and reject a nonempty incomplete inventory."""

    lock = tmp_path / "uv.lock"
    lock.write_text(
        '[[package]]\nname="controlled"\nversion="1.0"\n'
        '[[package]]\nname="controlled"\nversion="2.0"\n',
        encoding="utf-8",
    )
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    sbom = tmp_path / "sbom.json"
    components = [
        {
            "type": "library",
            "name": "controlled",
            "version": "2.0",
            "purl": "pkg:pypi/controlled@2.0",
        }
    ]
    if complete:
        components.append(
            {
                "type": "library",
                "name": "controlled",
                "version": "1.0",
                "purl": "pkg:pypi/controlled@1.0",
            }
        )
    sbom.write_text(
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.5",
                "metadata": {"properties": [{"name": "designopt:uv-lock-sha256", "value": digest}]},
                "components": components,
            }
        ),
        encoding="utf-8",
    )
    if complete:
        publication._verify_sbom(sbom, digest, lock)
    else:
        with pytest.raises(ValueError, match="SBOM components"):
            publication._verify_sbom(sbom, digest, lock)


@pytest.mark.parametrize("upload_outcome", (0, 9, "launch-failure"))
def test_private_upload_inputs_survive_retained_path_mutation_and_cleanup(
    tmp_path: Path, upload_outcome: int | str
) -> None:
    """Keep approved copied bytes until uploader completion, then remove owned storage."""

    report, artifacts = _qualified_report(tmp_path)
    approval = _approved_attestation(report, tmp_path / "approval.json")
    expected = {path.name: path.read_bytes() for path in artifacts}
    uploaded: list[Path] = []

    def upload(command: list[str], **_options: object) -> subprocess.CompletedProcess[Any]:
        """Observe private inputs after a separate writer changes retained originals."""

        uploaded.extend(Path(value) for value in command if value.endswith((".whl", ".tar.gz")))
        for artifact in artifacts:
            artifact.write_bytes(b"changed retained bytes")
        assert {path.name: path.read_bytes() for path in uploaded} == expected
        assert set(uploaded).isdisjoint(artifacts)
        if upload_outcome == "launch-failure":
            raise OSError("controlled uploader failure")
        assert isinstance(upload_outcome, int)
        return subprocess.CompletedProcess(command, upload_outcome)

    result = publication.main(
        ("--report", str(report), "--attestation", str(approval), "--publish"),
        uploader=upload,
    )
    assert result == (127 if upload_outcome == "launch-failure" else upload_outcome)
    assert uploaded and all(not path.exists() for path in uploaded)
