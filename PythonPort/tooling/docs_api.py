"""Generate application programming interface (API) pages from public source modules.

MkDocs reads the current source tree during each documentation build.
New public modules and their members need no separate reference inventory.
Authored guides remain separate from generated source references.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files

from tooling.workspace import discover_workspace


def public_modules(source_roots: Sequence[Path]) -> dict[str, Path]:
    """Return public module names and source files from the selected source roots.

    Exclude private modules and private directories. Treat package initializer files
    as package references. Source discovery does not import runtime dependencies.
    A public module has no underscore prefix in its import path.
    """
    modules: dict[str, Path] = {}
    for source_root in source_roots:
        for path in sorted(source_root.rglob("*.py")):
            parts = path.relative_to(source_root).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts or any(part.startswith(("_", ".")) for part in parts):
                continue
            modules[".".join(parts)] = path
    return dict(sorted(modules.items()))


def module_reference_pages(source_roots: Sequence[Path]) -> dict[str, str]:
    """Return generated Markdown pages keyed by their site source paths.

    Each discovered public module receives a mkdocstrings directive.
    The renderer reads members and exported aliases directly from source.
    The generated index links every discovered module without a stored export list.
    """
    modules = public_modules(source_roots)
    if not modules:
        raise ValueError("API generation discovered no public source modules")
    pages: dict[str, str] = {}
    links = []
    for module in modules:
        relative = f"{module.replace('.', '/')}.md"
        pages[f"api/modules/{relative}"] = (
            f"# `{module}`\n\n::: {module}\n"
            "    options:\n"
            "      show_root_heading: true\n"
            "      members_order: source\n"
            "      inherited_members: true\n"
        )
        links.append(f"- [`{module}`]({relative})")
    pages["api/modules/index.md"] = (
        "# Source module reference\n\n"
        "These pages come from the current public source modules.\n"
        "The build reads module members, exported aliases, and docstrings from source.\n\n"
        + "\n".join(links)
        + "\n"
    )
    return pages


def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Add generated public module references to the MkDocs site file collection.

    Discover buildable library and application source roots from workspace metadata.
    Virtual files hold generated content without modifying authored documentation.
    MkDocs then checks links and renders module references during the ordinary build.
    """
    from mkdocs.structure.files import File, InclusionLevel

    workspace = Path(config.config_file_path or "mkdocs.yml").resolve().parent
    source_roots = [
        project.root / "src"
        for project in discover_workspace(workspace)
        if project.buildable and project.import_roots
    ]
    for relative, content in module_reference_pages(source_roots).items():
        inclusion = (
            InclusionLevel.INCLUDED
            if relative == "api/modules/index.md"
            else InclusionLevel.NOT_IN_NAV
        )
        files.append(File.generated(config, relative, content=content, inclusion=inclusion))
    return files
