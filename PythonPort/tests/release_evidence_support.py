"""Create retained release-evidence fixtures for publication tests.

Fixtures are controlled inputs and resources prepared for a test.
Write controlled archive bytes, logs, and primary outputs, then use the real report writer
to bind their hashes. These archive files contain synthetic bytes, not installable packages.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from tooling import publication as publish_qualified_artifacts
from tooling import qualification as run_pre_release_checks
from tooling.repository import repository_identity


def _record(path: Path, root: Path | None = None) -> dict[str, str | int]:
    """Return one report-compatible hash and size record."""

    return {
        "file": path.name if root is None else path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": path.stat().st_size,
    }


def controlled_workspace(
    root: Path, *, projects: Sequence[str] = ("designopt", "designopt-point")
) -> Path:
    """Create temporary source metadata and a dependency lock for coordinator tests.

    Declare the project names, versions, and runtime range explicitly. The coordinator
    can calculate source identity and dependency evidence without reading maintained
    repository inputs. No build backend or dependency resolver runs here.
    """

    root.mkdir(parents=True)
    for index, name in enumerate(projects):
        project_root = root if index == 0 else root / "packages" / name
        project_root.mkdir(parents=True, exist_ok=True)
        (project_root / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n'
            f'[project]\nname = "{name}"\nversion = "1.0"\n'
            'requires-python = ">=3.12,<3.15"\n',
            encoding="utf-8",
        )
    (root / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "controlled-dependency"\nversion = "1.0"\n',
        encoding="utf-8",
    )
    return root


def _qualified_report(
    root: Path,
    *,
    stale_evidence: bool = False,
    release_support: bool = True,
    projects: Sequence[str] = ("designopt", "designopt-point"),
) -> tuple[Path, tuple[Path, ...]]:
    """Create hash-bound candidate evidence using controlled stage and lock inputs.

    Include selected support checks by default so publication tests can review uploads.
    The report writer runs no qualification stages and builds no packages.
    Logs and primary outputs contain synthetic placeholder bytes bound by the report writer.
    These bytes isolate release-record validation from the external checkers' own behavior.
    """

    distribution_root = root / "distributions"
    log_root = root / "logs"
    lock_content = 'version = 1\n\n[[package]]\nname = "controlled-dependency"\nversion = "1.0"\n'
    distribution_root.mkdir(parents=True)
    log_root.mkdir()
    source_root = controlled_workspace(root / "source-inputs", projects=projects)
    names = (
        project.replace("-", "_") + suffix
        for project in projects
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
    for index, definition in enumerate(
        run_pre_release_checks.stage_commands(
            root, release_support=release_support, python_root=source_root
        )
    ):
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
            output.write_text(
                lock_content
                if declared == "qualification-inputs/uv.lock"
                else f"{stage_id} evidence\n",
                encoding="utf-8",
            )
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

    lockfile = source_root / "uv.lock"
    source_identity = repository_identity(source_root)
    report_file = root / "pre-release-report.json"
    evidence_baseline = (
        run_pre_release_checks.evidence_snapshot(root, stages) if stale_evidence else {}
    )
    with (
        patch.object(run_pre_release_checks, "PYTHON_ROOT", source_root),
        patch.object(run_pre_release_checks, "_tool_versions", return_value={}),
    ):
        run_pre_release_checks.write_report(
            report_file,
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            mode=run_pre_release_checks.RELEASE_QUALIFICATION_MODE,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source={
                **source_identity,
                "uv_lock_sha256": hashlib.sha256(lockfile.read_bytes()).hexdigest(),
            },
        )
    return report_file, tuple(artifacts)


def _approved_attestation(
    report_file: Path,
    path: Path,
    *,
    target: str = "pypi",
) -> Path:
    """Write a valid two-party attestation for a qualified release fixture.

    An attestation records approval decisions and release content hashes.
    These approval identities are synthetic controlled inputs, not real authorization.
    The real attestation template binds them to the fixture release bytes.
    """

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
