"""Check static policy, archive selection, and command-line interfaces.

Use controlled source trees and deliberately invalid outputs to test observable
rejection
behavior.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tooling.distributions import matching_artifact_pairs
from tooling.documentation_policy import check_python_markdown_local_links_and_anchors_resolve
from tooling.publication import select_artifacts


def test_documentation_scan_uses_selected_root(tmp_path: Path) -> None:
    """Verify that a broken candidate link is diagnosed without consulting the working source
    tree."""
    (tmp_path / "README.md").write_text("[missing](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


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
    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert help_result.returncode == 0
