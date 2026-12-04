# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check Markdown heading anchors, link-target parsing, and the scanned document selection.

The tests use small authored documents to exercise duplicate headings, explicit anchors,
spaces in paths, literal code, and generated output.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tooling.documentation_policy import check_python_markdown_local_links_and_anchors_resolve
from tooling.repository import copy_workspace_source


def test_repository_headings_get_github_duplicate_suffixes(tmp_path: Path) -> None:
    """Verify GitHub heading targets without certifying literal attribute syntax.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    GitHub numbers a repeated heading and keeps ``{#custom}`` as heading text.

    Regression: duplicate GitHub headings resolving to incorrect anchor names.
    """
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
    """Verify GitHub's anchor steps on a heading with a symbol, inline code, and spaced hyphen.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Manual derivation: lowercase "inputs - outputs + x"; remove "+"; replace each space with
    a hyphen, "inputs---outputs--x". GitHub keeps the hyphen runs. The merged form
    "inputs-outputs-x" is the GitLab anchor and does not resolve on GitHub.

    Regression: heading punctuation producing anchors that differ from GitHub.
    """
    heading = "# Inputs - outputs + `x`\n\n"
    document = tmp_path / "guide.md"
    document.write_text(heading + "[jump](#inputs---outputs--x)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    document.write_text(heading + "[jump](#inputs-outputs-x)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs-outputs-x"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_angle_brackets_preserve_spaces_in_link_target(tmp_path: Path) -> None:
    """Resolve a rendered link whose bracketed path contains spaces and has a title.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The checker must use the renderer's destination, not the displayed title.

    Regression: link titles or spaces corrupting the rendered destination.
    """
    (tmp_path / "My Guide.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "index.md").write_text('[guide](<My Guide.md> "Title")\n', encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)
    (tmp_path / "My Guide.md").unlink()
    with pytest.raises(ValueError, match="My Guide"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_missing_local_link_is_diagnosed(tmp_path: Path) -> None:
    """Verify that a selected document reports its unresolved link destination.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The reported token identifies the missing local path.

    Regression: missing authored link destinations passing documentation checks.
    """
    (tmp_path / "guide.md").write_text("[details](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_link_outside_the_workspace_root_is_not_checked(tmp_path: Path) -> None:
    """Skip a local link whose destination resolves outside the checked workspace root.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The pre-release candidate copies only the workspace root. A link to a sibling folder
    passes in the repository but cannot resolve in that copy.

    Regression: links to sibling folders failing only in the pre-release candidate copy.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "guide.md").write_text(
        "[sibling](../absent-sibling/README.md)\n", encoding="utf-8"
    )
    check_python_markdown_local_links_and_anchors_resolve(workspace)


def test_document_without_links_is_valid(tmp_path: Path) -> None:
    """Verify that a standalone document needs no unrelated link to pass link validation.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A document with no destinations has no unresolved link obligation.

    Regression: standalone documents failing a link check despite containing no links.
    """
    (tmp_path / "guide.md").write_text("# Standalone guide\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_documentation_scan_accepts_a_relative_root(tmp_path: Path) -> None:
    """Scan authored links when the source root is relative.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Resolving a root must preserve the same selected document paths.

    Regression: relative roots silently omitting authored documentation.
    """
    (tmp_path / "README.md").write_text("[missing](authored-missing.md)\n", encoding="utf-8")
    relative = Path(os.path.relpath(tmp_path))
    with pytest.raises(ValueError, match="authored-missing"):
        check_python_markdown_local_links_and_anchors_resolve(relative)


@pytest.mark.parametrize(
    "generated", ("build", "reports", "RESULTS", "env", "venv", ".artifacts", "artifacts")
)
def test_documentation_scan_excludes_generated_output(tmp_path: Path, generated: str) -> None:
    """Ignore links in recognized generated output folders.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    generated : str
        Recognized generated-output directory name containing the intentionally broken link.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The only unresolved destination is inside the parameterized output folder.

    Regression: generated reports creating false documentation failures.
    """
    (tmp_path / "README.md").write_text("# Authored guide\n", encoding="utf-8")
    output = tmp_path / generated / "generated.md"
    output.parent.mkdir(parents=True)
    output.write_text("[missing](generated-only-missing.md)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_documentation_scan_excludes_detected_environment(tmp_path: Path) -> None:
    """Ignore Markdown inside a detected Python environment.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A pyvenv.cfg marker identifies an environment even when its folder name is unfamiliar.

    Regression: installed dependency documentation being treated as authored project help.
    """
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
    """Check authored hidden and source documents before and after copying.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    authored : str
        Relative authored-document path in a hidden folder or source-owned site folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Both source and candidate retain the same unresolved authored link.

    Regression: candidate copies or scans omitting authored hidden and source documents.
    """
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
    """Ignore link syntax inside literal code examples.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    code : str
        Literal Markdown source using the selected fenced, indented, or inline code form.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Fenced, indented, and inline code render as text rather than link elements.

    Regression: literal Markdown examples being validated as active links.
    """
    (tmp_path / "guide.md").write_text("# Actual\n\n[jump](#actual)\n\n" + code, encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_fenced_heading_cannot_satisfy_an_authored_anchor_link(tmp_path: Path) -> None:
    """Reject links to headings that appear only inside code fences.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A heading inside a code block creates no document anchor.

    Regression: literal example headings satisfying real anchor references.
    """
    (tmp_path / "guide.md").write_text(
        "[jump](#example-only)\n\n```markdown\n# Example only\n```\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="example-only"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_inline_code_in_a_heading_contributes_to_its_anchor(tmp_path: Path) -> None:
    """Include inline-code text when constructing a heading anchor.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Inline code changes formatting while retaining the heading's rendered words.

    Regression: inline code disappearing from the heading's anchor text.
    """
    (tmp_path / "guide.md").write_text("# Using `x`\n\n[jump](#using-x)\n", encoding="utf-8")
    check_python_markdown_local_links_and_anchors_resolve(tmp_path)


def test_nested_list_links_are_checked(tmp_path: Path) -> None:
    """Validate links nested inside list items.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    List nesting changes structure but does not turn a link into literal code.

    Regression: nested list links escaping documentation validation.
    """
    (tmp_path / "guide.md").write_text("- Parent\n    - [child](absent.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"absent\.md"):
        check_python_markdown_local_links_and_anchors_resolve(tmp_path)
