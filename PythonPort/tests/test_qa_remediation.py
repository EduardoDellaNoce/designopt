"""Check static policy, archive selection, command-line interfaces, and enumeration
correctness.

Use controlled source trees and deliberately invalid outputs to test observable
rejection
behavior.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from run_performance_checks import (
    enumerate_polynomial,
    family_prefix_starts_correctly,
    polynomial_rows_are_distinct,
    stream_family_assignments,
)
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


def test_polynomial_correctness_rejects_duplicate_rows() -> None:
    """Verify that plausible bounded output counts cannot hide repeated monomial (a product of
    variables raised to integer powers) exponents."""
    assert polynomial_rows_are_distinct(np.array([[0, 0], [1, 0], [0, 1]]))
    assert not polynomial_rows_are_distinct(np.zeros((3, 2), dtype=int))


def test_family_prefix_correctness_rejects_repeated_or_skipped_beginning() -> None:
    """Verify that canonical labels also need the hand-computed initial restricted growth
    string
    (RGS) progression.
    """
    assert family_prefix_starts_correctly([(0, 0, 0), (0, 0, 1), (0, 1, 0)], 3)
    assert not family_prefix_starts_correctly([(0, 0, 0)] * 3, 3)
    assert not family_prefix_starts_correctly([(0, 0, 0), (0, 1, 0), (0, 1, 1)], 3)


def test_polynomial_probe_rejects_correct_count_with_duplicate_terms() -> None:
    """Verify that actual qualification evidence fails for a plausible but repeated enumerator."""
    result = enumerate_polynomial(2, 1, enumerator=lambda *_: np.zeros((3, 2), dtype=int))
    assert result["correctness"]["passed"] is False


@pytest.mark.parametrize(
    "rows",
    [
        [(0, 0, 0)] * 3,
        [(0, 0, 0), (0, 1, 0), (0, 1, 1)],
    ],
)
def test_family_probe_rejects_wrong_stream_with_requested_count(
    rows: list[tuple[int, ...]],
) -> None:
    """Verify that a matching count cannot qualify a repeated or incorrectly started restricted
    growth string (RGS) stream.
    """
    result = stream_family_assignments(
        3, 3, enumerator=lambda *_args, **_kwargs: iter(SimpleNamespace(groups=row) for row in rows)
    )
    assert result["correctness"]["passed"] is False


def test_enumeration_probes_accept_small_analytic_outputs() -> None:
    """Verify that the direct probes accept the real three monomials and first three restricted
    growth string (RGS) labels.
    """
    assert enumerate_polynomial(2, 1)["correctness"]["passed"] is True
    assert stream_family_assignments(3, 3)["correctness"]["passed"] is True
