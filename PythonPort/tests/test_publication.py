"""Check archive verification and the publish step with a controlled candidate folder.

The uploader is a recorder, so no test contacts a package index.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import publish_qualified_artifacts as publication
from tooling.distributions import write_checksums
from tooling.qualification import QUALIFICATION_POLICY_VERSION

ARCHIVES = (
    "designopt_core-1.0-py3-none-any.whl",
    "designopt_core-1.0.tar.gz",
    "designopt_point-1.2-py3-none-any.whl",
    "designopt_point-1.2.tar.gz",
)


def _candidate(root: Path, *, passed: bool = True, support: bool = True) -> Path:
    """Write a report, four archives, and their SHA256SUMS; return the report path."""
    folder = root / "distributions"
    folder.mkdir(parents=True)
    for name in ARCHIVES:
        (folder / name).write_bytes(f"controlled {name}".encode())
    write_checksums(folder, (folder / name for name in ARCHIVES))
    report = root / "pre-release-report.json"
    report.write_text(
        json.dumps(
            {
                "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
                "package_checks_passed": passed,
                "support_qualified": support,
            }
        ),
        encoding="utf-8",
    )
    return report


class _Uploader:
    """Record upload commands and return a controlled status."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **_options: object) -> subprocess.CompletedProcess[Any]:
        self.commands.append(command)
        return subprocess.CompletedProcess(command, 0)


def test_verification_lists_the_verified_archives_and_publishes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    uploader = _Uploader()
    report = _candidate(tmp_path)
    assert publication.main(["--report", str(report)], uploader=uploader) == 0
    output = capsys.readouterr().out
    assert all(f"Verified {name}" in output for name in ARCHIVES)
    assert uploader.commands == []


def test_publish_uploads_only_the_selected_distribution(tmp_path: Path) -> None:
    uploader = _Uploader()
    report = _candidate(tmp_path)
    arguments = ["--report", str(report), "--distribution", "designopt-point"]
    arguments += ["--publish", "--publish-url", "https://index.example/upload"]
    assert publication.main(arguments, uploader=uploader) == 0
    (command,) = uploader.commands
    assert command[:4] == ["uv", "publish", "--publish-url", "https://index.example/upload"]
    assert {Path(path).name for path in command[4:]} == {
        "designopt_point-1.2-py3-none-any.whl",
        "designopt_point-1.2.tar.gz",
    }


@pytest.mark.parametrize(
    ("passed", "support", "change_archive"),
    [(False, True, False), (True, False, False), (True, True, True)],
    ids=["package-checks-failed", "support-checks-missing", "archive-bytes-changed"],
)
def test_publish_refuses_a_candidate_that_did_not_pass(
    tmp_path: Path, passed: bool, support: bool, change_archive: bool
) -> None:
    uploader = _Uploader()
    report = _candidate(tmp_path, passed=passed, support=support)
    if change_archive:
        (tmp_path / "distributions" / ARCHIVES[0]).write_bytes(b"changed")
    arguments = ["--report", str(report), "--publish", "--publish-url", "https://x.example"]
    assert publication.main(arguments, uploader=uploader) == 2
    assert uploader.commands == []


def test_publish_requires_an_explicit_destination(tmp_path: Path) -> None:
    uploader = _Uploader()
    report = _candidate(tmp_path)
    assert publication.main(["--report", str(report), "--publish"], uploader=uploader) == 2
    assert uploader.commands == []


def test_selection_keeps_both_archives_of_the_requested_distribution() -> None:
    archives = tuple(Path(name) for name in ARCHIVES)
    assert publication.select_artifacts(archives, ("designopt-point",)) == archives[2:]


@pytest.mark.parametrize(
    ("names", "selection"),
    [
        (("designopt_core-1.0.tar.gz",), ("designopt-core",)),
        (("designopt_core-1.0.tar.gz",), ("unknown",)),
        (("designopt_core-1.0-py3-none-any.whl", "designopt_core-2.0.tar.gz"), ()),
    ],
    ids=["missing-wheel", "unknown-name", "version-mismatch"],
)
def test_selection_rejects_an_incomplete_archive_pair(
    names: tuple[str, ...], selection: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="wheel and sdist"):
        publication.select_artifacts(tuple(Path(name) for name in names), selection)
