"""Check static policy, archive selection, and command-line interfaces.

Use controlled source trees and deliberately invalid outputs to test observable
rejection
behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tooling.distributions import matching_artifact_pairs
from tooling.documentation_policy import check_python_markdown_local_links_and_anchors_resolve
from tooling.publication import select_artifacts
from tooling.repository import copy_workspace_source


def test_documentation_scan_uses_selected_root(tmp_path: Path) -> None:
    """Verify that a broken candidate link is diagnosed without consulting the working source
    tree."""
    (tmp_path / "README.md").write_text("[missing](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_documentation_scan_accepts_a_relative_root(tmp_path: Path) -> None:
    """Diagnose authored links through a relative source path without changing directory.

    The checker resolves the source root before comparing selected paths and document paths.
    """

    (tmp_path / "README.md").write_text("[missing](authored-missing.md)\n", encoding="utf-8")
    relative = Path(os.path.relpath(tmp_path))
    with pytest.raises(ValueError, match="authored-missing"):
        check_python_markdown_local_links_and_anchors_resolve(relative)


@pytest.mark.parametrize(
    "generated",
    ("build", "reports", "RESULTS", "env", "venv", "artifacts", "docs/_build"),
)
def test_documentation_scan_excludes_generated_output(tmp_path: Path, generated: str) -> None:
    """Ignore broken links in generated documents while checking authored documentation.

    Generated output does not belong to the source candidate. Its links cannot fail source checks.
    """

    (tmp_path / "README.md").write_text("# Authored guide\n", encoding="utf-8")
    output = tmp_path / generated / "generated.md"
    output.parent.mkdir(parents=True)
    output.write_text("[missing](generated-only-missing.md)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    (tmp_path / "README.md").write_text("[missing](authored-missing.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="authored-missing"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_documentation_scan_excludes_detected_environment(tmp_path: Path) -> None:
    """Ignore documents inside an environment whose name is not a standard environment name.

    The environment marker identifies generated installation content independently of its name.
    """

    (tmp_path / "README.md").write_text("# Authored guide\n", encoding="utf-8")
    environment = tmp_path / "custom-runtime"
    environment.mkdir()
    (environment / "pyvenv.cfg").write_text("home = controlled\n", encoding="utf-8")
    (environment / "package.md").write_text(
        "[missing](installation-missing.md)\n", encoding="utf-8"
    )
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


@pytest.mark.parametrize("authored", (".guides/guide.md", "src/sample/site/guide.md"))
def test_documentation_scan_preserves_authored_documents_in_candidate(
    tmp_path: Path, authored: str
) -> None:
    """Reject the same authored broken link in the workspace and its private candidate.

    Hidden documentation and owned source namespaces remain source.
    Both checks use one selection policy.
    """

    workspace = tmp_path / "workspace"
    document = workspace / authored
    document.parent.mkdir(parents=True)
    document.write_text("[missing](authored-missing.md)\n", encoding="utf-8")
    candidate = copy_workspace_source(workspace, tmp_path / "candidate")
    for selected in (workspace, candidate):
        with pytest.raises(ValueError, match="authored-missing"):
            check_python_markdown_local_links_and_anchors_resolve(selected)


def test_artifact_pair_mismatch_is_rejected_per_project() -> None:
    """Check that independent project versions are valid, mixed within-project pairs are
    invalid."""
    good = (
        "designopt-1.0-py3-none-any.whl",
        "designopt-1.0.tar.gz",
        "designopt_core-2.0-py3-none-any.whl",
        "designopt_core-2.0.tar.gz",
    )
    assert matching_artifact_pairs(good, ("designopt", "designopt-core"))
    bad = (good[0], "designopt-2.0.tar.gz", *good[2:])
    assert not matching_artifact_pairs(bad, ("designopt", "designopt-core"))
    with pytest.raises(ValueError, match="wheel and sdist"):
        select_artifacts(tuple(Path(name) for name in bad), ("designopt",))


def test_security_default_argv_rejects_unknown_option() -> None:
    """Check that the script entry point reads process arguments and fails unknown options."""
    script = Path(__file__).resolve().parents[1] / "run_security_checks.py"
    result = subprocess.run(
        [sys.executable, str(script), "--invalid-qa-option"],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2


def test_security_default_argv_displays_help() -> None:
    """Display command-line help without running the source security checker."""

    script = Path(__file__).resolve().parents[1] / "run_security_checks.py"
    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert help_result.returncode == 0
