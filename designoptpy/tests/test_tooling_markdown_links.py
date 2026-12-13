# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Markdown heading anchors, link-target parsing, and the scanned document selection."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tooling.documentation_policy import (
    RAW_CONTENT_PREFIX,
    check_python_markdown_local_links_and_anchors_resolve,
    check_python_readme_images,
)
from tooling.repository import copy_workspace_source


def test_repository_headings_get_github_duplicate_suffixes(tmp_path: Path) -> None:
    """Repeated headings get GitHub numeric suffixes, and ``{#custom}`` stays heading text."""
    headings = "# Setup\n# Setup\n# Input {#custom}\n\n"
    document = tmp_path / "guide.md"
    document.write_text(
        headings + "[a](#setup) [b](#setup-1) [c](#input-custom)\n", encoding="utf-8"
    )
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    document.write_text(headings + "[d](#custom)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="custom"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_heading_anchor_drops_symbols_and_keeps_hyphen_runs_as_github_does(tmp_path: Path) -> None:
    """A heading anchor drops symbols and keeps hyphen runs, as GitHub does."""
    # Lowercase, remove "+", and replace each space with a hyphen: "inputs---outputs--x".
    # The merged form "inputs-outputs-x" is the GitLab anchor and does not resolve on GitHub.
    heading = "# Inputs - outputs + `x`\n\n"
    document = tmp_path / "guide.md"
    document.write_text(heading + "[jump](#inputs---outputs--x)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    document.write_text(heading + "[jump](#inputs-outputs-x)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs-outputs-x"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_angle_brackets_preserve_spaces_in_link_target(tmp_path: Path) -> None:
    """An angle-bracket link target keeps its spaces, and its title is not part of the path."""
    (tmp_path / "My Guide.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "index.md").write_text('[guide](<My Guide.md> "Title")\n', encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    (tmp_path / "My Guide.md").unlink()
    with pytest.raises(ValueError, match="My Guide"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_missing_local_link_is_diagnosed(tmp_path: Path) -> None:
    """A missing local link target fails the check and names the target."""
    (tmp_path / "guide.md").write_text("[details](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_link_outside_the_workspace_root_is_not_checked(tmp_path: Path) -> None:
    """A link that resolves outside the workspace root is not checked."""
    # The pre-release candidate copies only the workspace root, so a sibling link cannot resolve.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "guide.md").write_text(
        "[sibling](../absent-sibling/README.md)\n", encoding="utf-8"
    )
    check_python_markdown_local_links_and_anchors_resolve(workspace)


def test_document_without_links_is_valid(tmp_path: Path) -> None:
    """A document without links passes the link check."""
    (tmp_path / "guide.md").write_text("# Standalone guide\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_documentation_scan_accepts_a_relative_root(tmp_path: Path) -> None:
    """A relative source root scans the same authored documents as an absolute one."""
    (tmp_path / "README.md").write_text("[missing](authored-missing.md)\n", encoding="utf-8")
    relative = Path(os.path.relpath(tmp_path))
    with pytest.raises(ValueError, match="authored-missing"):
        check_python_markdown_local_links_and_anchors_resolve(relative)


@pytest.mark.parametrize(
    "generated", ("build", "reports", "RESULTS", "env", "venv", ".artifacts", "artifacts")
)
def test_documentation_scan_excludes_generated_output(tmp_path: Path, generated: str) -> None:
    """The scan skips links in recognized generated output folders."""
    (tmp_path / "README.md").write_text("# Authored guide\n", encoding="utf-8")
    output = tmp_path / generated / "generated.md"
    output.parent.mkdir(parents=True)
    output.write_text("[missing](generated-only-missing.md)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_documentation_scan_excludes_detected_environment(tmp_path: Path) -> None:
    """The scan skips Markdown in a folder that ``pyvenv.cfg`` marks as a Python environment."""
    (tmp_path / "README.md").write_text("# Authored guide\n", encoding="utf-8")
    environment = tmp_path / "custom-runtime"
    environment.mkdir()
    (environment / "pyvenv.cfg").write_text("home = controlled\n", encoding="utf-8")
    (environment / "package.md").write_text("[missing](installation-missing.md)\n")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


@pytest.mark.parametrize("authored", (".guides/guide.md", "src/sample/site/guide.md"))
def test_documentation_scan_checks_authored_documents_in_the_candidate_copy(
    tmp_path: Path, authored: str
) -> None:
    """The scan checks hidden and source-owned documents in the workspace and the candidate copy."""
    workspace = tmp_path / "workspace"
    document = workspace / authored
    document.parent.mkdir(parents=True)
    document.write_text("[missing](authored-missing.md)\n", encoding="utf-8")
    candidate = copy_workspace_source(workspace, tmp_path / "candidate")
    for selected in (workspace, candidate):
        with pytest.raises(ValueError, match="authored-missing"):
            check_python_markdown_local_links_and_anchors_resolve(selected)


@pytest.mark.parametrize(
    "code",
    [
        "```markdown\n[example](absent.md)\n# Example only\n```\n",
        "~~~~markdown\n[example](absent.md)\n# Example only\n~~~~\n",
        "    [example](absent.md)\n    # Example only\n",
        "`[example](absent.md)`\n",
        "``[example](absent.md) and `literal` ``\n",
    ],
)
def test_literal_markdown_examples_create_no_links(tmp_path: Path, code: str) -> None:
    """Link syntax in fenced, indented, or inline code creates no link."""
    (tmp_path / "guide.md").write_text("# Actual\n\n[jump](#actual)\n\n" + code, encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_fenced_heading_cannot_satisfy_an_authored_anchor_link(tmp_path: Path) -> None:
    """A heading inside a code fence creates no anchor for a link."""
    (tmp_path / "guide.md").write_text(
        "[jump](#example-only)\n\n```markdown\n# Example only\n```\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="example-only"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_inline_code_in_a_heading_contributes_to_its_anchor(tmp_path: Path) -> None:
    """Inline code text in a heading is part of its anchor."""
    (tmp_path / "guide.md").write_text("# Using `x`\n\n[jump](#using-x)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_nested_list_links_are_checked(tmp_path: Path) -> None:
    """A link nested in a list item is checked."""
    (tmp_path / "guide.md").write_text("- Parent\n    - [child](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_readme_images_follow_the_media_rules(tmp_path: Path) -> None:
    """README images are media files, absolute for PyPI READMEs, and each script-made."""
    media = tmp_path / "media"
    media.mkdir()
    (media / "chart.png").write_bytes(b"image")
    (tmp_path / "make_media.py").write_text("NAME = 'chart.png'\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nreadme = "README.md"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text(
        f"![chart]({RAW_CONTENT_PREFIX}media/chart.png)\n", encoding="utf-8"
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "README.md").write_text("![chart](../media/chart.png)\n", encoding="utf-8")
    check_python_readme_images(tmp_path)

    (tmp_path / "README.md").write_text("![chart](media/chart.png)\n", encoding="utf-8")
    (tmp_path / "docs" / "README.md").write_text(
        f"![chart]({RAW_CONTENT_PREFIX}media/chart.png)\n", encoding="utf-8"
    )
    (media / "orphan.gif").write_bytes(b"image")
    with pytest.raises(ValueError) as failure:
        check_python_readme_images(tmp_path)
    lines = str(failure.value).splitlines()
    assert any(line.startswith("README.md: PyPI shows it") for line in lines)
    assert any(line.startswith("docs/README.md:") and "relative path" in line for line in lines)
    assert any(line.startswith("media/orphan.gif: no Python file") for line in lines)
