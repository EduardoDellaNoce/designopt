"""Create retained release-evidence fixtures for publication tests.

Fixtures are controlled inputs and resources prepared for a test.
Write controlled archive bytes, logs, and primary outputs, then use the real report writer
to bind their hashes. These archive files contain synthetic bytes, not installable packages.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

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
