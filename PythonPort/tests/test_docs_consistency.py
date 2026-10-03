"""Check Markdown heading anchors and link-target parsing.

Use small authored documents to exercise duplicate headings, explicit anchors, and
spaces in
paths.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from policy.documentation_policy import _anchors, _link_target


def test_repeated_headings_get_distinct_anchors(tmp_path: Path) -> None:
    """Verify that repeated headings and explicit anchors can both be link destinations."""
    document = tmp_path / "guide.md"
    document.write_text("# Setup\n# Setup\n# Input {#custom}\n", encoding="utf-8")
    assert {"setup", "setup-1", "custom"} <= _anchors(document)


def test_angle_brackets_preserve_spaces_in_link_target() -> None:
    """Verify that a quoted title is excluded while a bracketed path retains its spaces."""
    assert _link_target('<My Guide.md> "Title"') == "My Guide.md"
