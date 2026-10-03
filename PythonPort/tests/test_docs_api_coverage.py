"""Check public-interface documentation discovery with controlled Python source trees.

Verify empty-input rejection and the defining origin of exported aliases.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import pytest

from policy.api_documentation import WorkspaceIndex


def test_empty_source_inventory_is_rejected(tmp_path: Path) -> None:
    """Verify that the checker refuses an empty source tree rather than reporting success
    without
    input.
    """
    with pytest.raises(ValueError, match="zero Python modules"):
        WorkspaceIndex([tmp_path])


def test_reexport_tracks_documented_origin(tmp_path: Path) -> None:
    """Verify that an alias can be documented at its defining module."""
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from .model import solve\n__all__ = ['solve']\n", encoding="utf-8"
    )
    (package / "model.py").write_text("def solve(): pass\n", encoding="utf-8")
    index = WorkspaceIndex([tmp_path])
    assert "sample.model.solve" in index.candidate_qualified_names("sample", "solve")
