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

from policy.api_documentation import WorkspaceIndex, undocumented_names
from policy.documentation_policy import check_python_markdown_local_links_and_anchors_resolve
from policy.repository_policy import discover_component_owners
from run_performance_checks import (
    enumerate_polynomial,
    family_prefix_starts_correctly,
    polynomial_rows_are_distinct,
    stream_family_assignments,
)
from tooling.distributions import matching_artifact_pairs
from tooling.publication import select_artifacts


def test_local_import_does_not_reexport_unrelated_callable(tmp_path: Path) -> None:
    """Verify that a helper-local import cannot satisfy a public application programming
    interface
    (API)'s authored coverage.
    """
    package = tmp_path / "src" / "controlled"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from .api import solve\n__all__ = ['solve']\n", encoding="utf-8"
    )
    (package / "api.py").write_text(
        "__all__=['solve']\ndef solve(): pass\ndef helper():\n    from .other import solve\n",
        encoding="utf-8",
    )
    (package / "other.py").write_text("def solve(): pass\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "api.md").write_text("::: controlled.other\n", encoding="utf-8")
    assert {"controlled.solve", "controlled.api.solve"} <= set(undocumented_names(tmp_path))


def test_module_definition_replaces_import_alias(tmp_path: Path) -> None:
    """Verify that the final module name assignment owns an imported name overwritten by a
    definition."""
    package = tmp_path / "controlled"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from .other import solve\ndef solve(): pass\n__all__=['solve']\n", encoding="utf-8"
    )
    (package / "other.py").write_text("def solve(): pass\n", encoding="utf-8")
    index = WorkspaceIndex([tmp_path])
    assert "controlled.other.solve" not in index.candidate_qualified_names("controlled", "solve")


def test_conditional_module_import_remains_a_reexport(tmp_path: Path) -> None:
    """Verify that imports executed in module-level try bodies retain their defining origin."""
    package = tmp_path / "controlled"
    package.mkdir()
    (package / "__init__.py").write_text(
        "try:\n    from .other import solve\nexcept ImportError:\n    pass\n__all__=['solve']\n",
        encoding="utf-8",
    )
    (package / "other.py").write_text("def solve(): pass\n", encoding="utf-8")
    index = WorkspaceIndex([tmp_path])
    assert "controlled.other.solve" in index.candidate_qualified_names("controlled", "solve")


def test_documentation_scan_uses_selected_root(tmp_path: Path) -> None:
    """Verify that a broken candidate link is diagnosed without consulting the working source
    tree."""
    (tmp_path / "README.md").write_text("[missing](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_discovered_owner_includes_new_suite_without_manifest(tmp_path: Path) -> None:
    """Verify that a component's new suite automatically acquires its owning distribution (an
    installable Python project with its own metadata and version)."""
    project = tmp_path / "packages" / "controlled"
    tests = project / "tests"
    tests.mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        '[project]\nname="controlled"\nversion="1.0"\n', encoding="utf-8"
    )
    (tests / "test_behavior.py").write_text("def test_fixture(): pass\n", encoding="utf-8")
    assert (
        "packages/controlled/tests/test_behavior.py"
        in discover_component_owners(tmp_path)["controlled"]
    )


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


@pytest.mark.parametrize(
    "binding",
    [
        "if flag:\n    from .other import solve\nelse:\n    from .alternative import solve\n",
        "from .other import solve\nif flag:\n    def solve(): pass\n",
        "from .other import solve\nsolve, other = (None, None)\n",
    ],
)
def test_ambiguous_or_replaced_binding_is_not_an_equivalent_api(
    tmp_path: Path, binding: str
) -> None:
    """Verify that documentation of a distinct possible object cannot satisfy the public
    binding."""
    package = tmp_path / "controlled"
    package.mkdir()
    (package / "__init__.py").write_text(binding + "__all__=['solve']\n", encoding="utf-8")
    for module in ("other", "alternative"):
        (package / f"{module}.py").write_text("def solve(): pass\n", encoding="utf-8")
    index = WorkspaceIndex([tmp_path])
    candidates = index.candidate_qualified_names("controlled", "solve")
    assert "controlled.other.solve" not in candidates
    assert "controlled.alternative.solve" not in candidates


def test_matching_conditional_aliases_share_a_documentable_origin(tmp_path: Path) -> None:
    """Verify that both module branches importing one callable can use its defining application
    programming interface (API) page.
    """
    package = tmp_path / "controlled"
    package.mkdir()
    (package / "__init__.py").write_text(
        "if flag:\n    from .other import solve\nelse:\n    from .other import solve\n"
        "__all__=['solve']\n",
        encoding="utf-8",
    )
    (package / "other.py").write_text("def solve(): pass\n", encoding="utf-8")
    index = WorkspaceIndex([tmp_path])
    assert "controlled.other.solve" in index.candidate_qualified_names("controlled", "solve")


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
