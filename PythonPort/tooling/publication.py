"""Verify retained release evidence and publish its exact qualified archives.

Check file hashes, contained paths, stage outcomes, and release approvals before an upload.
Hashes identify the tested bytes. Private verified copies preserve those bytes while the
uploader runs. The local evidence is unsigned; independent approval supplies authorization.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.utils import canonicalize_name

from tooling.distributions import (
    artifact_identity,
    matching_artifact_pairs,
)
from tooling.paths import contained_path
from tooling.qualification import (
    QUALIFICATION_POLICY_VERSION,
    RELEASE_QUALIFICATION_MODE,
    REQUIRED_STAGE_IDS,
    REQUIRED_STAGE_PRIMARY_OUTPUTS,
    SAFE_STAGE_ENVIRONMENT_KEYS,
    SUPPORT_STAGE_IDS,
)

PYTHON_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PYTHON_ROOT / "artifacts" / "pre-release" / "pre-release-report.json"
ATTESTATION_SCHEMA = "https://designopt.dev/release-attestation/v1"


@dataclass(frozen=True)
class VerifiedRelease:
    """Store the verified report, archive paths, file hashes, and protected evidence inputs.

    A dataclass generates initialization for these fields.
    Its frozen setting prevents field reassignment, but does not freeze referenced mappings.
    Publication checks the retained file hashes again before uploading the archives."""

    report: Mapping[str, Any]
    report_path: Path
    report_sha256: str
    artifacts: tuple[Path, ...]
    artifact_digests: Mapping[str, str]
    evidence_digests: Mapping[str, str]
    protected_inputs: tuple[Path, ...]


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for archive verification and publication."""

    parser = argparse.ArgumentParser(
        description="Verify or publish exact DesignOpt artifacts that passed the package checks."
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--distribution",
        action="append",
        help="Select a distribution from the retained candidate; repeat to select several.",
    )
    parser.add_argument(
        "--attestation",
        type=Path,
        help="Independent-review and publication-owner attestation required to publish.",
    )
    parser.add_argument(
        "--write-attestation-template",
        type=Path,
        help="Write a release-bound attestation template after verification.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Upload supported, approved candidate archives with 'uv publish'; otherwise verify.",
    )
    parser.add_argument(
        "--publish-url",
        help="Optional package-index upload URL forwarded to 'uv publish'.",
    )
    return parser


def _sha256(path: Path) -> str:
    """Return the file digest (a hash calculated from content for integrity comparisons) from
    the 256-bit Secure Hash Algorithm (SHA-256).

    Read bounded blocks so hashing does not load the complete file into memory.
    """

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(value: object, label: str) -> Mapping[str, Any]:
    """Return a dictionary value or raise a validation error with the supplied context label."""

    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _timestamp(value: object, label: str) -> datetime:
    """Return a timezone-aware timestamp parsed under International Organization for
    Standardization (ISO) 8601.

    Reject values without a timezone so release evidence can compare absolute times.
    """

    if not isinstance(value, str):
        raise ValueError(f"{label} must be a timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} is not valid ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed


def _safe_name(value: object, label: str) -> str:
    """Return a nonempty relative path with Portable Operating System Interface (POSIX)
    separators.

    Reject absolute paths, parent-directory traversal, and backslash separators before
    resolving
    retained evidence.
    """

    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"{label} is unsafe")
    return value


def _verify_file_record(
    root: Path,
    raw_record: object,
    *,
    label: str,
    directory: Path | None = None,
) -> tuple[Path, str]:
    """Validate a retained file and return its contained path and content digest (a hash
    calculated from content for integrity comparisons).

    Compare its size and hash with the report record. Reject links that escape the
    owning
    evidence directory.
    """

    record = _object(raw_record, label)
    filename = _safe_name(record.get("file"), f"{label}.file")
    expected_digest = record.get("sha256")
    expected_size = record.get("size")
    if (
        not isinstance(expected_digest, str)
        or len(expected_digest) != 64
        or not isinstance(expected_size, int)
        or isinstance(expected_size, bool)
        or expected_size < 0
    ):
        raise ValueError(f"{label} contains an invalid hash or size")
    base = root if directory is None else directory
    base = contained_path(root, base)
    path = contained_path(root, base / filename, require_file=True)
    contained_path(base, path, require_file=True)
    if path.stat().st_size != expected_size or _sha256(path) != expected_digest:
        raise ValueError(f"retained file does not match its qualification: {filename}")
    return path, expected_digest


def _verify_stages(report: Mapping[str, Any], root: Path) -> list[Mapping[str, Any]]:
    """Validate required stage outcomes and their retained logs.

    Require each candidate check and every selected support check to pass.
    Stage order does not affect qualification. Retained logs and outputs bind each
    outcome to the checked candidate.
    """

    raw_stages = report.get("stages")
    if not isinstance(raw_stages, list):
        raise ValueError("qualified report stages must be a list")
    stages = [_object(stage, "stage") for stage in raw_stages]
    stage_ids = [stage.get("stage_id") for stage in stages]
    if (
        not all(isinstance(stage_id, str) and stage_id for stage_id in stage_ids)
        or len(set(stage_ids)) != len(stage_ids)
        or not set(REQUIRED_STAGE_IDS).issubset(stage_ids)
    ):
        raise ValueError("qualified report is missing candidate checks or repeats a stage")
    if report.get("support_qualified") is True and not set(SUPPORT_STAGE_IDS).issubset(stage_ids):
        raise ValueError("support qualification is missing selected release checks")
    for stage in stages:
        stage_id = stage["stage_id"]
        return_code = stage.get("return_code")
        if (
            stage.get("required") is not True
            or stage.get("status") != "passed"
            or isinstance(return_code, bool)
            or not isinstance(return_code, int)
            or return_code != 0
            or stage.get("error") is not None
        ):
            raise ValueError(f"required stage is not passed: {stage_id}")
        started = _timestamp(stage.get("started_at"), f"stage {stage_id} started_at")
        finished = _timestamp(stage.get("finished_at"), f"stage {stage_id} finished_at")
        if finished < started:
            raise ValueError(f"stage {stage_id} has reversed timestamps")
        outputs = stage.get("declared_outputs")
        if not isinstance(outputs, list) or not all(isinstance(item, str) for item in outputs):
            raise ValueError(f"stage {stage_id} has invalid declared outputs")
        expected_outputs = [
            f"logs/{stage_id}.log",
            *REQUIRED_STAGE_PRIMARY_OUTPUTS.get(stage_id, ()),
        ]
        if not set(expected_outputs).issubset(outputs):
            raise ValueError(f"stage {stage_id} does not declare the required evidence")
        environment = _object(stage.get("environment"), f"stage {stage_id} environment")
        if not set(environment).issubset(SAFE_STAGE_ENVIRONMENT_KEYS) or not all(
            isinstance(value, str) for value in environment.values()
        ):
            raise ValueError(f"stage {stage_id} contains an unsafe environment field")
        log_file = stage.get("log_file")
        if not isinstance(log_file, str):
            raise ValueError(f"stage {stage_id} has no retained log")
        try:
            resolved_log = (root / _safe_name(log_file, f"stage {stage_id} log")).resolve(
                strict=True
            )
            resolved_log.relative_to(root.resolve())
        except (FileNotFoundError, ValueError) as error:
            raise ValueError(f"stage {stage_id} log is missing or outside evidence root") from error
        if resolved_log != (root / "logs" / f"{stage_id}.log").resolve():
            raise ValueError(f"stage {stage_id} log does not use the required retained path")
    return stages


def _verify_sbom(path: Path, expected_lock: str, lock_file: Path) -> None:
    """Validate the retained software bill of materials (SBOM) and its dependency-link to the
    dependency-lock contents.

    Require each locked package name, version, and package URL once. Reject missing,
    foreign, repeated, or malformed components. Read the retained candidate lock,
    because the current workspace may have changed after qualification.

    A software bill of materials lists dependencies and their versions. CycloneDX
    defines the structured format used for that inventory.
    """

    payload = _object(json.loads(path.read_text(encoding="utf-8")), "SBOM")
    if payload.get("bomFormat") != "CycloneDX" or payload.get("specVersion") != "1.5":
        raise ValueError("SBOM is not the expected CycloneDX 1.5 document")
    metadata = _object(payload.get("metadata"), "SBOM metadata")
    properties = metadata.get("properties")
    lock_properties = (
        {(item.get("name"), item.get("value")) for item in properties if isinstance(item, dict)}
        if isinstance(properties, list)
        else set()
    )
    if lock_properties != {("designopt:uv-lock-sha256", expected_lock)}:
        raise ValueError("SBOM is not bound to the qualified uv.lock")
    if not isinstance(payload.get("components"), list) or not payload["components"]:
        raise ValueError("SBOM has no component inventory")
    lock = tomllib.loads(lock_file.read_text(encoding="utf-8"))
    packages = lock.get("package")
    if not isinstance(packages, list) or not packages:
        raise ValueError("SBOM candidate lock has no package inventory")
    expected: set[tuple[str, str, str]] = set()
    for package in packages:
        record = _object(package, "SBOM locked package")
        name, version = record.get("name"), record.get("version")
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            raise ValueError("SBOM locked package has an invalid name or version")
        expected.add((name, version, f"pkg:pypi/{name}@{version}"))
    actual: set[tuple[str, str, str]] = set()
    for component in payload["components"]:
        record = _object(component, "SBOM component")
        name, version, purl = record.get("name"), record.get("version"), record.get("purl")
        if (
            record.get("type") != "library"
            or not isinstance(name, str)
            or not name
            or not isinstance(version, str)
            or not version
            or not isinstance(purl, str)
            or not purl
        ):
            raise ValueError("SBOM component has invalid package identity")
        identity = (name, version, purl)
        if identity in actual:
            raise ValueError("SBOM repeats a package component")
        actual.add(identity)
    if actual != expected:
        raise ValueError("SBOM components do not match the qualified uv.lock")


def _verify_source_inventory(path: Path, source: Mapping[str, Any]) -> None:
    """Validate the retained current-source file inventory against its content identity.

    Require safe relative paths and well-formed per-file hashes and sizes.
    Sorted unique paths make the inventory a consistent description of source files.
    The file digest binds this inventory to the source identity in the report.
    """

    inventory = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(inventory, list) or len(inventory) != source["file_count"]:
        raise ValueError("source inventory does not match its declared file count")
    names: list[str] = []
    for raw_record in inventory:
        record = _object(raw_record, "source inventory record")
        name = _safe_name(record.get("file"), "source inventory file")
        if name == "." or PurePosixPath(name).as_posix() != name or ":" in name:
            raise ValueError("source inventory file is unsafe or not normalized")
        digest = record.get("sha256")
        size = record.get("size")
        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
        ):
            raise ValueError("source inventory record contains an invalid hash or size")
        names.append(name)
    if names != sorted(set(names)):
        raise ValueError("source inventory paths must be sorted and unique")
    canonical = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != source["sha256"]:
        raise ValueError("source inventory does not use its declared identity scheme")


def _verify_provenance(
    path: Path,
    report: Mapping[str, Any],
    stages: Sequence[Mapping[str, Any]],
    artifact_digests: Mapping[str, str],
) -> None:
    """Validate the unsigned in-toto provenance (a record linking source, inputs, and generated
    results) statement against the retained report.

    Compare its source, invocation, report, and artifact (a generated file, such as an
    archive or report) identities with the qualified release.

    An in-toto statement records generated files and the source and command that
    produced them.
    Unsigned means this statement has no cryptographic signature; retained hashes still
    support its stated integrity comparisons.
    """

    payload = _object(json.loads(path.read_text(encoding="utf-8")), "provenance")
    if (
        payload.get("_type") != "https://in-toto.io/Statement/v1"
        or payload.get("predicateType") != "https://slsa.dev/provenance/v1"
    ):
        raise ValueError("provenance is not the expected in-toto/SLSA statement")
    subjects = payload.get("subject")
    if not isinstance(subjects, list):
        raise ValueError("provenance subjects must be a list")
    actual_subjects = {
        item.get("name"): _object(item.get("digest"), "subject digest").get("sha256")
        for item in subjects
        if isinstance(item, dict)
    }
    if actual_subjects != dict(artifact_digests):
        raise ValueError("provenance subjects do not match qualified artifacts")
    predicate = _object(payload.get("predicate"), "provenance predicate")
    definition = _object(predicate.get("buildDefinition"), "provenance buildDefinition")
    if definition.get("buildType") != "https://designopt.dev/local-qualification/v1":
        raise ValueError("provenance build type does not match")
    parameters = _object(definition.get("externalParameters"), "provenance parameters")
    expected_stages = [
        {
            "id": stage["stage_id"],
            "command": stage.get("command"),
            "status": stage.get("status"),
            "startedOn": stage.get("started_at"),
            "finishedOn": stage.get("finished_at"),
            "declaredOutputs": stage.get("declared_outputs"),
        }
        for stage in stages
    ]
    if (
        parameters.get("policyVersion") != QUALIFICATION_POLICY_VERSION
        or parameters.get("stages") != expected_stages
    ):
        raise ValueError("provenance stage or policy binding does not match")
    dependencies = definition.get("resolvedDependencies")
    if not isinstance(dependencies, list):
        raise ValueError("provenance has no resolved dependencies")
    dependency_map = {
        item.get("uri"): _object(item.get("digest"), "dependency digest")
        for item in dependencies
        if isinstance(item, dict)
    }
    environment = _object(report.get("environment"), "environment")
    source = _object(environment.get("source"), "source")
    if dependency_map.get("local-source", {}).get("sha256") != source.get("sha256"):
        raise ValueError("provenance source digest does not match")
    if dependency_map.get("uv.lock", {}).get("sha256") != environment.get("uv_lock_sha256"):
        raise ValueError("provenance lock digest does not match")
    run_details = _object(predicate.get("runDetails"), "provenance runDetails")
    builder = _object(run_details.get("builder"), "provenance builder")
    metadata = _object(run_details.get("metadata"), "provenance run metadata")
    if builder.get("id") != "designopt-local-pre-release" or metadata != {
        "finishedOn": report.get("finished_at"),
        "sourceIdentityScheme": source.get("scheme"),
        "qualificationPolicyVersion": QUALIFICATION_POLICY_VERSION,
    }:
        raise ValueError("provenance run details do not match qualification")


def verify_release(report_file: Path) -> VerifiedRelease:
    """Return verified release inputs after checking all retained qualification evidence.

    Parameters
    ----------
    report_file : pathlib.Path
        Completed qualification report in a retained evidence bundle.

    Returns
    -------
    VerifiedRelease
        Exact candidate archives, content hashes, report, and protected evidence paths.
        Verification changes no retained files and starts no uploader.

    Raises
    ------
    ValueError
        If cleanup remains active, qualification is incomplete, or evidence fails validation.
    OSError
        If retained inputs cannot be read.

    Notes
    -----
    Reject incomplete reports, unsafe paths, mismatched hashes, or archives outside the
    declared
    release requirements.

    Source, archive, and lock digests identify the tested candidate. These content
    hashes do not require version-control metadata or the current workspace.
    """

    report_path = report_file.resolve(strict=True)
    root = report_path.parent
    if (root / ".qualification.lock").exists():
        raise ValueError("qualification cleanup is pending")
    report = _object(json.loads(report_path.read_text(encoding="utf-8")), "report")
    if (
        report.get("qualification_policy_version") != QUALIFICATION_POLICY_VERSION
        or report.get("mode") != RELEASE_QUALIFICATION_MODE
        or report.get("package_checks_passed") is not True
        or report.get("passed") is not True
    ):
        raise ValueError("report did not pass the package checks under the current policy")
    started = _timestamp(report.get("started_at"), "report started_at")
    finished = _timestamp(report.get("finished_at"), "report finished_at")
    if finished < started:
        raise ValueError("report has reversed timestamps")
    environment = _object(report.get("environment"), "environment")
    source = _object(environment.get("source"), "source")
    lock_digest = environment.get("uv_lock_sha256")
    source_digest = source.get("sha256")
    file_count = source.get("file_count")
    if (
        source.get("scheme") != "workspace-files-sha256-v1"
        or not isinstance(source_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", source_digest) is None
        or not isinstance(file_count, int)
        or isinstance(file_count, bool)
        or file_count < 1
    ):
        raise ValueError("qualified report must retain valid source content identity")
    if environment.get("candidate_unchanged") is not True:
        raise ValueError("qualified report must retain unchanged candidate source")
    initial_candidate = _object(
        environment.get("initial_candidate_source"), "initial candidate source"
    )
    if initial_candidate != source:
        raise ValueError("qualified candidate source identities do not match")
    if not isinstance(lock_digest, str) or len(lock_digest) != 64:
        raise ValueError("qualified report has no valid uv.lock digest")
    stages = _verify_stages(report, root)

    distribution_root = contained_path(root, root / "distributions")
    entries = report.get("artifacts")
    if not isinstance(entries, list):
        raise ValueError("qualified report must contain artifact records")
    artifacts: list[Path] = []
    artifact_digests: dict[str, str] = {}
    for index, entry in enumerate(entries):
        path, digest = _verify_file_record(
            root, entry, label=f"artifact {index}", directory=distribution_root
        )
        if path.name in artifact_digests:
            raise ValueError("qualified artifact records contain duplicate names")
        artifact_digests[path.name] = digest
        artifacts.append(path)
    candidate_projects = {artifact_identity(path.name)[0] for path in artifacts}
    if not candidate_projects or not matching_artifact_pairs(
        (path.name for path in artifacts), candidate_projects
    ):
        raise ValueError("qualified report must contain each distribution artifact pair")

    evidence = _object(report.get("evidence"), "evidence")
    transaction = _object(
        evidence.get("qualification_transaction"),
        "qualification transaction",
    )
    if transaction.get("all_required_outputs_fresh") is not True:
        raise ValueError("qualified report is not bound to fresh stage evidence")
    raw_fresh_files = transaction.get("fresh_files")
    if (
        not isinstance(raw_fresh_files, list)
        or not all(isinstance(item, str) for item in raw_fresh_files)
        or len(raw_fresh_files) != len(set(raw_fresh_files))
    ):
        raise ValueError("qualified report has invalid fresh evidence paths")
    if evidence.get("review_attestation") != "required outside this unsigned local statement":
        raise ValueError("report does not preserve the independent-review boundary")
    source_inventory_path, source_inventory_digest = _verify_file_record(
        root, evidence.get("source_inventory"), label="source inventory"
    )
    if source_inventory_digest != source_digest:
        raise ValueError("source inventory does not match its qualification digest")
    _verify_source_inventory(source_inventory_path, source)
    sbom_path, sbom_digest = _verify_file_record(root, evidence.get("sbom"), label="SBOM")
    provenance_path, provenance_digest = _verify_file_record(
        root, evidence.get("provenance"), label="provenance"
    )
    raw_retained = evidence.get("retained_files")
    if not isinstance(raw_retained, list) or not raw_retained:
        raise ValueError("qualified report has no retained evidence inventory")
    retained_digests: dict[str, str] = {}
    for index, entry in enumerate(raw_retained):
        path, digest = _verify_file_record(root, entry, label=f"retained file {index}")
        name = path.relative_to(root.resolve()).as_posix()
        if name in retained_digests:
            raise ValueError("retained evidence contains duplicate paths")
        retained_digests[name] = digest
    if retained_digests.get("qualification-inputs/uv.lock") != lock_digest:
        raise ValueError("retained candidate lock does not match its qualification digest")
    for stage in stages:
        log_name = _safe_name(stage["log_file"], "stage log")
        if log_name not in retained_digests:
            raise ValueError(f"stage log is not hash-bound retained evidence: {stage['stage_id']}")
        for output in stage["declared_outputs"]:
            if output.startswith("distributions/"):
                matches = any(
                    PurePosixPath(f"distributions/{name}").match(output)
                    for name in artifact_digests
                )
            elif any(character in output for character in "*?["):
                matches = any(PurePosixPath(name).match(output) for name in retained_digests)
            else:
                matches = output in retained_digests
            if not matches:
                raise ValueError(f"declared retained output is absent: {output}")
    hash_bound_files = {
        *retained_digests,
        *(f"distributions/{name}" for name in artifact_digests),
    }
    if set(raw_fresh_files) != hash_bound_files:
        raise ValueError("fresh evidence paths do not match the hash-bound release evidence")
    _verify_sbom(sbom_path, lock_digest, root / "qualification-inputs" / "uv.lock")
    _verify_provenance(provenance_path, report, stages, artifact_digests)
    if (root / ".qualification.lock").exists():
        raise ValueError("qualification cleanup is pending")
    return VerifiedRelease(
        report=report,
        report_path=report_path,
        report_sha256=_sha256(report_path),
        artifacts=tuple(artifacts),
        artifact_digests=artifact_digests,
        evidence_digests={
            "source_inventory": source_inventory_digest,
            "sbom": sbom_digest,
            "provenance": provenance_digest,
            **retained_digests,
        },
        protected_inputs=tuple(
            {
                report_path,
                *artifacts,
                source_inventory_path,
                sbom_path,
                provenance_path,
                *(root / name for name in retained_digests),
            }
        ),
    )


def write_attestation_template(release: VerifiedRelease, destination: Path) -> None:
    """Atomically create a fresh template without altering verified release inputs.

    Parameters
    ----------
    release : VerifiedRelease
        Verified report and concrete protected input paths.
    destination : pathlib.Path
        Fresh output path. Reject existing files and paths that overlap protected inputs
        or
        their containing directory hierarchy.

    Raises
    ------
    ValueError
        If output is existing or overlaps protected retained evidence.
    OSError
        If staging or exclusive publication fails.

    Notes
    -----
    Stage the complete document before linking it to the destination. Exclusive link
    creation
    prevents an existing or concurrently created destination from being overwritten.

    An attestation records required approval decisions and exact release content hashes.
    A hard link adds a filesystem name for the same file contents. Creating a fresh link
    prevents replacing an existing destination.
    """
    if destination.is_symlink():
        raise ValueError("attestation template destination must be a fresh file")
    target = destination.resolve()
    if target.exists() or target.is_symlink():
        raise ValueError("attestation template destination already exists")
    if any(target == item or item.is_relative_to(target) for item in release.protected_inputs):
        raise ValueError("attestation template overlaps verified release inputs")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(attestation_template(release), stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link exposes the complete staged document at a fresh destination.
        # If another writer creates the destination first, link creation fails.
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verified_artifacts(report_file: Path) -> tuple[Path, ...]:
    """Return exact qualified archive paths after validating all retained release evidence.

    Parameters
    ----------
    report_file : pathlib.Path
        Completed qualification report with its retained inputs.

    Returns
    -------
    tuple of pathlib.Path
        Verified candidate archives in report order.

    Raises
    ------
    ValueError
        If any qualification evidence is invalid.
    OSError
        If retained inputs cannot be read.

    Notes
    -----
    Reuse complete verification so callers cannot bypass report, path, or hash checks.
    """

    return verify_release(report_file).artifacts


def attestation_template(release: VerifiedRelease) -> dict[str, object]:
    """Return an approval template bound to the verified report and archive bytes.

    Parameters
    ----------
    release : VerifiedRelease
        Verified candidate identities and retained evidence hashes.

    Returns
    -------
    dict
        Review and publication-owner records with approvals denied by default.
        The template identifies exact evidence but does not authorize publication.

    Notes
    -----
    Include content digests so later review applies to this exact release.
    """

    environment = _object(release.report["environment"], "environment")
    source = _object(environment["source"], "source")
    return {
        "schema": ATTESTATION_SCHEMA,
        "qualification": {
            "report_sha256": release.report_sha256,
            "source_identity": {
                "scheme": source["scheme"],
                "sha256": source["sha256"],
                "file_count": source["file_count"],
            },
            "artifacts": dict(sorted(release.artifact_digests.items())),
            "evidence": dict(sorted(release.evidence_digests.items())),
        },
        "independent_review": {
            "reviewer": "REPLACE_WITH_REVIEWER_IDENTITY",
            "independent": False,
            "approved": False,
            "reviewed_at": "REPLACE_WITH_TIMEZONE_AWARE_ISO8601",
            "evidence": "REPLACE_WITH_EXTERNAL_REVIEW_REFERENCE",
        },
        "publication_owner": {
            "owner": "REPLACE_WITH_PUBLICATION_OWNER_IDENTITY",
            "approved": False,
            "approved_at": "REPLACE_WITH_TIMEZONE_AWARE_ISO8601",
            "target": "pypi",
            "evidence": "REPLACE_WITH_EXTERNAL_APPROVAL_REFERENCE",
        },
    }


def verify_attestation(path: Path, release: VerifiedRelease, publish_url: str | None) -> None:
    """Validate recorded review and separate publication-owner approval for this release.

    Parameters
    ----------
    path : pathlib.Path
        Completed approval document.
    release : VerifiedRelease
        Exact candidate identities to which both approvals must apply.
    publish_url : str or None
        Approved destination. None requires the standard Python Package Index target.

    Raises
    ------
    ValueError
        If identities, timestamps, evidence references, target, or content bindings are invalid.
    OSError
        If the approval document cannot be read.

    Notes
    -----
    Validate recorded approval declarations and their bindings to verified release bytes.
    Match both approvals to release digests and reject incomplete or unrelated attestations.
    These checks do not authenticate people or establish independence from the author.
    The release owner must separately authenticate identities, review external evidence,
    and establish reviewer independence. See ``docs/releasing.md`` for that release policy.
    """

    payload = _object(
        json.loads(path.resolve(strict=True).read_text(encoding="utf-8")),
        "attestation",
    )
    if payload.get("schema") != ATTESTATION_SCHEMA:
        raise ValueError("attestation uses an unsupported schema")
    if payload.get("qualification") != attestation_template(release)["qualification"]:
        raise ValueError("attestation is not bound to the exact qualified release")
    review = _object(payload.get("independent_review"), "independent_review")
    owner = _object(payload.get("publication_owner"), "publication_owner")
    reviewer = review.get("reviewer")
    owner_id = owner.get("owner")
    if (
        not isinstance(reviewer, str)
        or not reviewer.strip()
        or reviewer.startswith("REPLACE_")
        or not isinstance(owner_id, str)
        or not owner_id.strip()
        or owner_id.startswith("REPLACE_")
        or reviewer == owner_id
    ):
        raise ValueError("independent reviewer and publication owner must be distinct identities")
    if review.get("independent") is not True or review.get("approved") is not True:
        raise ValueError("independent technical review has not been approved")
    if owner.get("approved") is not True:
        raise ValueError("publication owner has not approved publication")
    reviewed_at = _timestamp(review.get("reviewed_at"), "independent_review.reviewed_at")
    approved_at = _timestamp(owner.get("approved_at"), "publication_owner.approved_at")
    finished = _timestamp(release.report.get("finished_at"), "report finished_at")
    if reviewed_at <= finished or approved_at <= finished:
        raise ValueError("attestation approvals must be later than technical qualification")
    for record, label in ((review, "review"), (owner, "publication approval")):
        evidence_ref = record.get("evidence")
        if (
            not isinstance(evidence_ref, str)
            or not evidence_ref.strip()
            or evidence_ref.startswith("REPLACE_")
        ):
            raise ValueError(f"{label} must cite external evidence")
    if owner.get("target") != (publish_url or "pypi"):
        raise ValueError("publication approval target does not match the requested index")


def select_artifacts(artifacts: Sequence[Path], distributions: Sequence[str]) -> tuple[Path, ...]:
    """Return complete wheel (a built Python installation archive) and source-distribution
    pairs for the selected project names.

    Parameters
    ----------
    artifacts : sequence of pathlib.Path
        Verified candidate archives.
    distributions : sequence of str
        Names to publish. An empty selection uses every verified candidate project.

    Returns
    -------
    tuple of pathlib.Path
        Selected complete pairs in their original archive order.

    Raises
    ------
    ValueError
        If names are invalid or a selected project lacks a matching archive pair.

    Notes
    -----
    If the selection is empty, retain the full release. Reject unknown names or missing
    pairs
    before uploading. Select from verified archives so project selection preserves the
    qualified
    evidence.
    """
    identities = [(path, artifact_identity(path.name)[0]) for path in artifacts]
    requested = {str(canonicalize_name(name, validate=True)) for name in distributions} or {
        name for _path, name in identities
    }
    selected = tuple(path for path, name in identities if name in requested)
    if not requested:
        raise ValueError("Selected distributions require one qualified wheel and sdist each")
    if not matching_artifact_pairs((path.name for path in selected), requested):
        raise ValueError("Selected distributions require one qualified wheel and sdist each")
    return selected


def main(
    argv: Sequence[str] | None = None,
    *,
    uploader: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    storage_factory: Callable[..., AbstractContextManager[str]] | None = None,
    archive_copier: Callable[..., None] | None = None,
) -> int:
    """Verify retained release evidence and optionally publish its exact archives.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments. None reads the current process arguments.
    uploader : callable or None, optional
        Blocking upload executor with the subprocess.run command and keyword interface.
        None starts uv publish. The executor must return after upload inputs are consumed.
    storage_factory : callable or None, optional
        Private-storage allocator with the tempfile.TemporaryDirectory keyword interface.
        Return a context manager yielding a directory path and removing it on exit.
        None uses tempfile.TemporaryDirectory.
    archive_copier : callable or None, optional
        Blocking binary-stream copier with the shutil.copyfileobj interface.
        None uses shutil.copyfileobj. Complete each copy before returning.

    Returns
    -------
    int
        Zero after verification, or the uploader's exit code after publication.
        Invalid evidence, approval, or private-storage failure returns 2.
        Upload launch failures return 127. Storage cleanup can override an upload status.

    Raises
    ------
    BaseException
        If a supplied collaborator or cancellation raises a non-operating-system failure.
        Once allocated, private upload storage still closes before the exception propagates.

    Notes
    -----
    If publication is requested, require selected release support checks, independent
    review, and publication-owner approval bound to the same release bytes.
    Copy approved archives into private storage and verify their copied hashes.
    Keep this storage until the uploader completes. Later changes to retained paths
    cannot change the upload inputs. Recheck and storage failures identify their
    actual stage before returning failure. Only uploader launch failures return 127.
    A supplied uploader receives the same command
    and process options as the default subprocess executor.
    """

    options = _parser().parse_args(argv)
    if options.publish_url and not options.publish:
        print("Artifact verification failed: --publish-url requires --publish", file=sys.stderr)
        return 2
    try:
        release = verify_release(options.report)
        selected = select_artifacts(release.artifacts, options.distribution or ())
        if options.write_attestation_template is not None:
            write_attestation_template(release, options.write_attestation_template)
        if options.publish:
            if release.report.get("support_qualified") is not True:
                raise ValueError("publication requires the selected release support checks")
            if options.attestation is None:
                raise ValueError("--publish requires --attestation")
            verify_attestation(options.attestation, release, options.publish_url)
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as error:
        print(f"Artifact verification failed: {error}", file=sys.stderr)
        return 2
    for artifact in selected:
        print(f"Verified {artifact.name}")
    if options.write_attestation_template is not None:
        print(f"Wrote attestation template to {options.write_attestation_template.resolve()}")
    if not options.publish:
        print("Verification complete; no artifacts were published.")
        return 0
    try:
        for artifact in selected:
            expected = release.artifact_digests[artifact.name]
            if _sha256(artifact) != expected:
                print(
                    f"Publication aborted because verified bytes changed: {artifact}",
                    file=sys.stderr,
                )
                return 2
    except OSError as error:
        print(f"Publication evidence recheck failed: {error}", file=sys.stderr)
        return 2
    storage_operation = "create private upload storage"
    try:
        allocate = tempfile.TemporaryDirectory if storage_factory is None else storage_factory
        copy_archive = shutil.copyfileobj if archive_copier is None else archive_copier
        with allocate(prefix="designopt-publish-") as temporary:
            try:
                copies: list[Path] = []
                for artifact in selected:
                    storage_operation = f"copy approved archive {artifact.name}"
                    copied = Path(temporary) / artifact.name
                    with artifact.open("rb") as source, copied.open("xb") as destination:
                        copy_archive(source, destination, length=1024 * 1024)
                    if _sha256(copied) != release.artifact_digests[artifact.name]:
                        print(
                            f"Publication aborted because copied bytes changed: {artifact}",
                            file=sys.stderr,
                        )
                        return 2
                    copies.append(copied)
                command = ["uv", "publish"]
                if options.publish_url:
                    command.extend(("--publish-url", options.publish_url))
                command.extend(str(artifact) for artifact in copies)
                try:
                    completed = (subprocess.run if uploader is None else uploader)(
                        command, cwd=PYTHON_ROOT, check=False
                    )
                except OSError as error:
                    print(f"Publication launch failed: {error}", file=sys.stderr)
                    return 127
                return completed.returncode
            except OSError as error:
                print(
                    f"Publication storage failed while trying to {storage_operation}: {error}",
                    file=sys.stderr,
                )
                return 2
            finally:
                # The context now owns cleanup, even after an early failure return.
                storage_operation = "remove private upload storage"
    except OSError as error:
        print(
            f"Publication storage failed while trying to {storage_operation}: {error}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
