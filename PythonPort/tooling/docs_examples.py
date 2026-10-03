"""Build downloadable examples and source snippets from maintained Python files.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.files import File, Files
from mkdocs.structure.pages import Page

from tooling.paths import contained_path
from tooling.workspace import discover_workspace


def _sources(workspace: Path) -> dict[str, Path]:
    """Discover maintained example modules while excluding their behavioral suites."""
    project = next(
        item
        for item in discover_workspace(workspace)
        if item.root == workspace.resolve() / "examples"
    )
    return {
        path.relative_to(project.root).as_posix(): path
        for name in project.import_roots
        for path in (project.root / name.replace(".", "/")).rglob("*.py")
        if "__pycache__" not in path.parts
    }


def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Stage actual example sources as downloads in the generated site."""
    workspace = Path(config.config_file_path or "mkdocs.yml").resolve().parent
    for relative, path in _sources(workspace).items():
        files.append(File.generated(config, f"example-sources/{relative}", abs_src_path=str(path)))
    return files


def on_page_markdown(markdown: str, page: Page, config: MkDocsConfig, files: Files) -> str:
    """Expand a source directive into an actual source snippet and local download."""
    workspace = Path(config.config_file_path or "mkdocs.yml").resolve().parent
    sources = _sources(workspace)

    def replace(match: re.Match[str]) -> str:
        relative = match.group(1).strip()
        if relative not in sources:
            raise ValueError(f"example-source does not name a maintained example: {relative}")
        path = contained_path(workspace / "examples", sources[relative], require_file=True)
        target = f"example-sources/{relative}"
        if files.get_file_from_path(target) is None:
            raise ValueError(f"example-source download was not staged: {relative}")
        link = posixpath.relpath(target, posixpath.dirname(page.file.src_uri))
        source = path.read_text(encoding="utf-8")
        return f"[Download {path.name}]({link})\n\n````python\n{source.rstrip()}\n````\n"

    return re.sub(r"<!--\s*example-source:\s*([^>]+?)\s*-->", replace, markdown)
