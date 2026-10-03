"""Check local links, declared options, Python ranges, and text encoding in Python
documentation.

Run these source consistency rules in the local static-policy session.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import html
import re
import tomllib
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tooling.workspace import discover_workspace

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PYTHON_ROOT.parent
_INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\n]+)\)")
_REFERENCE_LINK = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_EXPLICIT_ANCHOR = re.compile(r"\s*\{#([^}]+)\}\s*$")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _python_markdown(python_root: Path = PYTHON_ROOT) -> tuple[Path, ...]:
    """Return authored Markdown files from the Python workspace.

    Exclude hidden, environment, artifact (a generated file, such as an archive or
    report), and generated-site directories before checking
    documentation.
    """

    excluded_parts = {".nox", ".venv", "artifacts", "site"}
    files = tuple(
        path
        for path in python_root.rglob("*.md")
        if excluded_parts.isdisjoint(path.relative_to(python_root).parts)
        and not any(part.startswith(".") for part in path.relative_to(python_root).parts)
    )
    if not files:
        raise AssertionError("documentation scan discovered zero tracked Markdown files")
    return files


def _link_target(raw_target: str) -> str:
    """Return the inline-link target without an optional Markdown title.

    Handle angle-bracket targets before removing trailing title text.
    """

    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        return target[1 : target.index(">")]
    return target.split(maxsplit=1)[0]


def _slug_base(heading: str) -> str:
    """Return the base heading anchor used by GitHub and MkDocs.

    Remove formatting and punctuation, normalize case, and replace whitespace with
    hyphens.

    An anchor identifies a location within a document. A fragment after # in a link
    selects that location.
    """

    value = _EXPLICIT_ANCHOR.sub("", heading)
    value = _MARKDOWN_LINK.sub(r"\1", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = html.unescape(value).strip().casefold()
    value = "".join(
        character
        for character in value
        if not unicodedata.category(character).startswith("P") or character in "-_"
    )
    return re.sub(r"\s+", "-", value)


def _anchors(markdown: Path) -> set[str]:
    """Return explicit and generated anchors for a Markdown document.

    Count repeated heading names to reproduce numbered duplicate anchors.

    An anchor identifies a location within a document. Repeated headings receive
    different anchors so links remain unambiguous.
    """

    text = markdown.read_text(encoding="utf-8")
    anchors: set[str] = set()
    occurrences: defaultdict[str, int] = defaultdict(int)
    for match in _HEADING.finditer(text):
        heading = match.group(1)
        explicit = _EXPLICIT_ANCHOR.search(heading)
        if explicit is not None:
            anchors.add(explicit.group(1))
        base = _slug_base(heading)
        suffix = occurrences[base]
        anchors.add(base if suffix == 0 else f"{base}-{suffix}")
        occurrences[base] += 1
    return anchors


def check_python_markdown_local_links_and_anchors_resolve(python_root: Path = PYTHON_ROOT) -> None:
    """Reject local file links or Markdown fragments that do not resolve.

    Decode link paths and compare fragments with the destination document anchors.
    Exclude
    external links.
    """

    errors: list[str] = []
    checked_links = 0
    for document in _python_markdown(python_root):
        source = document.read_text(encoding="utf-8")
        raw_targets = [*_INLINE_LINK.findall(source), *_REFERENCE_LINK.findall(source)]
        for raw_target in raw_targets:
            target = _link_target(raw_target)
            parsed = urlsplit(target)
            if parsed.scheme.casefold() in {"http", "https", "mailto", "data"} or target.startswith(
                "//"
            ):
                continue
            checked_links += 1
            relative_path = unquote(parsed.path)
            destination = (
                document if not relative_path else (document.parent / relative_path).resolve()
            )
            if not destination.exists():
                errors.append(f"{document.relative_to(python_root).as_posix()}: missing {target!r}")
                continue
            if parsed.fragment and destination.suffix.casefold() == ".md":
                fragment = unquote(parsed.fragment).casefold()
                if fragment not in _anchors(destination):
                    errors.append(
                        f"{document.relative_to(python_root).as_posix()}: "
                        f"missing anchor {parsed.fragment!r} in "
                        f"{destination}"
                    )
    if not checked_links:
        errors.append("documentation scan discovered no links")
    if errors:
        raise ValueError("\n".join(errors))


def check_documented_extras_exist_in_project_metadata(python_root: Path = PYTHON_ROOT) -> None:
    """Reject documented designopt optional extras (named groups of optional dependencies) that
    the umbrella metadata does not declare.

    Compare referenced extras with the project optional-dependency keys.

    An extra is a named group of optional dependencies. The umbrella is the metadata-
    only project that selects DesignOpt components.
    """

    project = tomllib.loads((python_root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(project["project"]["optional-dependencies"])
    documents = [
        python_root / "README.md",
        *sorted((python_root / "docs").glob("*.md")),
        *sorted((python_root / "apps").glob("*/README.md")),
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in documents)
    referenced = set(re.findall(r"designopt\[([a-z][a-z0-9-]*)\]", text))
    if referenced - extras:
        raise ValueError(f"Undeclared documentation extras: {sorted(referenced - extras)}")


def check_python_project_ranges_agree(python_root: Path = PYTHON_ROOT) -> None:
    """Reject differing declared Python version ranges across discovered workspace projects.

    Read requires-python from each project metadata file.
    """

    pyprojects = (project.root / "pyproject.toml" for project in discover_workspace(python_root))
    ranges = {
        tomllib.loads(path.read_text(encoding="utf-8"))["project"]["requires-python"]
        for path in pyprojects
    }
    if len(ranges) != 1:
        raise ValueError(f"Workspace Python ranges disagree: {sorted(ranges)}")


def check_python_docs_are_utf8_without_known_mojibake(python_root: Path = PYTHON_ROOT) -> None:
    """Reject documentation containing known text-encoding corruption markers.

    Read authored Markdown as Unicode Transformation Format, 8-bit (UTF-8), then check
    the known
    invalid sequences.
    """

    documents = _python_markdown(python_root)
    offenders = [
        path.relative_to(python_root).as_posix()
        for path in documents
        if any(
            marker in path.read_text(encoding="utf-8")
            for marker in ("CÃ", "Â©", "â€”", "â€“", "â€™", "�")
        )
    ]
    if offenders:
        raise ValueError(f"Known mojibake found in: {offenders}")
