"""Check Markdown heading anchors and link-target parsing.

Use small authored documents to exercise duplicate headings, explicit anchors, and
spaces in
paths.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tooling.documentation_policy import (
    _anchors,
    check_documented_extras_exist_in_project_metadata,
    check_python_markdown_local_links_and_anchors_resolve,
)


def test_repository_headings_get_github_duplicate_suffixes(tmp_path: Path) -> None:
    """Verify repository heading targets without certifying literal attribute syntax."""
    document = tmp_path / "guide.md"
    document.write_text("# Setup\n# Setup\n# Input {#custom}\n", encoding="utf-8")
    anchors = _anchors(document, python_root=tmp_path)
    assert {"setup", "setup-1", "input-custom"} <= anchors
    assert "custom" not in anchors


def test_documentation_headings_use_rendered_duplicate_ids(tmp_path: Path) -> None:
    """Use MkDocs duplicate IDs without accepting repository-only suffixes."""
    document = tmp_path / "docs" / "guide.md"
    document.parent.mkdir()
    document.write_text("# Setup\n# Setup\n", encoding="utf-8")
    anchors = _anchors(document, python_root=tmp_path)
    assert {"setup", "setup_1"} <= anchors
    assert "setup-1" not in anchors


@pytest.mark.parametrize("enabled", [False, True])
def test_attribute_anchors_require_the_renderer_extension(tmp_path: Path, enabled: bool) -> None:
    """Accept a custom ID only when the configured attribute extension creates it."""
    document = tmp_path / "docs" / "guide.md"
    document.parent.mkdir()
    document.write_text("# Input {#custom}\n", encoding="utf-8")
    if enabled:
        (tmp_path / "mkdocs.yml").write_text(
            "markdown_extensions:\n  - attr_list\n", encoding="utf-8"
        )
    assert ("custom" in _anchors(document, python_root=tmp_path)) is enabled


def test_angle_brackets_preserve_spaces_in_link_target(tmp_path: Path) -> None:
    """Resolve a rendered link whose bracketed path contains spaces and has a title.

    The checker must use the renderer's destination, not the displayed title.
    """
    (tmp_path / "My Guide.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "index.md").write_text('[guide](<My Guide.md> "Title")\n', encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    (tmp_path / "My Guide.md").unlink()
    with pytest.raises(ValueError, match="My Guide"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_missing_local_link_is_diagnosed(tmp_path: Path) -> None:
    """Verify that a selected document reports its unresolved link destination."""
    (tmp_path / "guide.md").write_text("[details](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_document_without_links_is_valid(tmp_path: Path) -> None:
    """Verify that a standalone document needs no unrelated link to pass link validation."""
    (tmp_path / "guide.md").write_text("# Standalone guide\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_undeclared_installation_extra_is_diagnosed(tmp_path: Path) -> None:
    """Verify that installation guidance reports an extra absent from project metadata."""
    (tmp_path / "pyproject.toml").write_text(
        "[project.optional-dependencies]\nio=[]\n", encoding="utf-8"
    )
    (tmp_path / "guide.md").write_text("Install designopt[unknown].\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        check_documented_extras_exist_in_project_metadata(tmp_path)
