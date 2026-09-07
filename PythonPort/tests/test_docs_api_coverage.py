"""Behavioral checks for repository-policy diagnostics on controlled inputs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import pytest

from policy.api_documentation import WorkspaceIndex


def test_empty_source_inventory_is_rejected(tmp_path: Path) -> None:
    """The checker refuses an empty source tree rather than passing vacuously."""
    with pytest.raises(ValueError, match="zero Python modules"):
        WorkspaceIndex([tmp_path])


def test_reexport_tracks_documented_origin(tmp_path: Path) -> None:
    """An alias can be documented at its defining module."""
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from .model import solve\n__all__ = ['solve']\n", encoding="utf-8"
    )
    (package / "model.py").write_text("def solve(): pass\n", encoding="utf-8")
    index = WorkspaceIndex([tmp_path])
    assert "sample.model.solve" in index.candidate_qualified_names("sample", "solve")
