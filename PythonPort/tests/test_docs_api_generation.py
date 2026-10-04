"""Check generated application programming interface (API) reference pages.

Controlled source trees show how source discovery includes new public modules.
Private modules remain outside the published module reference.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tooling.docs_api import module_reference_pages, public_modules


def test_empty_source_tree_is_rejected(tmp_path: Path) -> None:
    """Verify that missing source input produces an explicit generation failure."""
    with pytest.raises(ValueError, match="no public source modules"):
        module_reference_pages([tmp_path])


def test_public_module_is_generated_without_export_manifest(tmp_path: Path) -> None:
    """Verify that a new public module receives a rendered reference and index link."""
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").write_text("from .model import solve\n", encoding="utf-8")
    (package / "model.py").write_text("def solve(): pass\n", encoding="utf-8")
    pages = module_reference_pages([tmp_path])
    assert "::: sample.model" in pages["api/modules/sample/model.md"]
    assert "sample/model.md" in pages["api/modules/index.md"]


def test_private_source_is_excluded_from_public_reference(tmp_path: Path) -> None:
    """Verify that private modules and directories do not become public reference pages."""
    package = tmp_path / "sample"
    private = package / "_internal"
    private.mkdir(parents=True)
    (package / "visible.py").write_text("def solve(): pass\n", encoding="utf-8")
    (package / "_helper.py").write_text("def helper(): pass\n", encoding="utf-8")
    (private / "worker.py").write_text("def work(): pass\n", encoding="utf-8")
    modules = public_modules([tmp_path])
    assert "sample.visible" in modules
    assert "sample._helper" not in modules
    assert "sample._internal.worker" not in modules
