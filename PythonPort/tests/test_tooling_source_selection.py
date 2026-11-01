# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check workspace source selection and the private candidate copy with controlled trees."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tooling.repository import copy_workspace_source, workspace_source_files


def _selected(root: Path) -> set[str]:
    """Return selected workspace files as relative portable paths.

    Parameters
    ----------
    root : Path
        Controlled temporary root used to create or read the fixture files.

    Returns
    -------
    set[str]
        Selected source paths relative to root, with forward slashes.

    Notes
    -----
    Path normalization makes candidate comparisons independent of the operating-system
    separator.
    """
    return {path.relative_to(root).as_posix() for path in workspace_source_files(root)}


def test_source_selection_excludes_local_outputs(tmp_path: Path) -> None:
    """Exclude generated files from the source candidate.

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
    Only authored input bytes belong in a reproducible candidate.

    Regression: local build outputs entering the package candidate.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "input.txt").write_text("source bytes", encoding="utf-8")
    for directory in (".artifacts", "artifacts", "RESULTS", ".venv", ".git", "__pycache__", ".nox"):
        (workspace / directory).mkdir()
        (workspace / directory / "output.txt").write_text("local state", encoding="utf-8")
    assert _selected(workspace) == {"input.txt"}


def test_source_selection_preserves_authored_hidden_files_and_resources(tmp_path: Path) -> None:
    """Keep authored hidden files and package resources in source copies.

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
    Output-like names remain valid inside source and test resource trees.

    Regression: resource names being mistaken for generated output.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "pyproject.toml").write_text('[project]\nname="controlled"\nversion="1.0"\n')
    resources = {
        ".gitattributes",
        ".python-version",
        ".config/settings.toml",
        "src/example/build/template.txt",
        "src/example/env/settings.toml",
        "src/example/site/style.css",
        "tests/resources/fixture.tar.gz",
        "tests/resources/example.whl",
        "tests/resources/artifacts/value.txt",
        "tests/resources/.artifacts/value.txt",
    }
    for relative in resources:
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("authored input", encoding="utf-8")
    assert resources <= _selected(workspace)
    copied = copy_workspace_source(workspace, tmp_path / "candidate")
    assert _selected(copied) == _selected(workspace)


def test_source_copy_rejects_destination_inside_workspace(tmp_path: Path) -> None:
    """Reject a source copy nested in its own workspace.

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
    A candidate must be outside the tree it copies.

    Regression: recursive source copies including their own destination.
    """
    with pytest.raises(ValueError, match="destination"):
        copy_workspace_source(tmp_path, tmp_path / "candidate")


def test_source_selection_rejects_directory_links(tmp_path: Path) -> None:
    """Reject a linked directory that leaves the workspace.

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
    Directory aliases can escape the root or create traversal cycles.

    Regression: linked directories importing external source into a candidate.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "source.py").write_text("VALUE = 7\n", encoding="utf-8")
    linked = workspace / "linked"
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked), str(outside)],
            check=True,
            capture_output=True,
        )
    else:
        linked.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match=r"linked|leaves"):
            workspace_source_files(workspace)
    finally:
        if os.name == "nt":
            linked.rmdir()
        else:
            linked.unlink()
