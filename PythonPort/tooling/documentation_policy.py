"""Check local links, declared options, and text encoding in Python
documentation.

Run these source consistency rules in the local static-policy session.
The documentation is the authored Markdown in the workspace, such as READMEs and changelogs.
Links and heading fragments follow the GitHub rendering of repository Markdown.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import re
import tomllib
import unicodedata
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tooling.repository import workspace_source_files

PYTHON_ROOT = Path(__file__).resolve().parents[1]


def _python_markdown(python_root: Path = PYTHON_ROOT) -> tuple[Path, ...]:
    """Return authored Markdown files from the Python workspace.

    Use the shared workspace source policy to exclude generated outputs and environments.
    Keep authored hidden documents and source namespaces selected by that policy.
    This makes local checks and private candidate checks read the same documentation.
    """

    files = tuple(path for path in workspace_source_files(python_root) if path.suffix == ".md")
    if not files:
        raise ValueError("documentation scan discovered no authored Markdown files")
    return files


def _slug_base(heading: str) -> str:
    """Return a GitHub heading anchor from rendered heading text.

    Remove formatting and punctuation, normalize case, and replace whitespace with
    hyphens.

    An anchor identifies a location within a document. A fragment after # in a link
    selects that location.
    """

    value = heading.strip().casefold()
    value = "".join(
        character
        for character in value
        if not unicodedata.category(character).startswith("P") or character in "-_"
    )
    return re.sub(r"\s+", "-", value)


class _RenderedMarkdown(HTMLParser):
    """Collect rendered links and headings outside literal code.

    Hypertext Markup Language (HTML) tags identify what the Markdown renderer displays.
    Keep inline code text inside a real heading because that text contributes to its anchor.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []
        self.headings: list[str] = []
        self._code_depth = 0
        self._heading_parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Collect destinations and heading starts from active rendered elements."""
        if tag in {"pre", "code"}:
            self._code_depth += 1
        if self._code_depth:
            return
        attributes = dict(attrs)
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._heading_parts = []
        target = (
            attributes.get("href")
            if tag == "a"
            else attributes.get("src")
            if tag == "img"
            else None
        )
        if target:
            self.targets.append(target)

    def handle_endtag(self, tag: str) -> None:
        """Finish real headings and leave literal code contexts."""
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self._heading_parts is not None:
            self.headings.append("".join(self._heading_parts))
            self._heading_parts = None
        if tag in {"pre", "code"}:
            self._code_depth = max(0, self._code_depth - 1)

    def handle_data(self, data: str) -> None:
        """Keep rendered heading text, including text displayed as inline code."""
        if self._heading_parts is not None:
            self._heading_parts.append(data)


def _render_markdown(markdown: Path) -> _RenderedMarkdown:
    """Parse authored Markdown with heading, table, and fenced-code support.

    Missing renderer dependencies fail with an actionable installation instruction.
    """
    try:
        # The renderer has no inline types or required stub distribution.
        import markdown as markdown_renderer  # type: ignore[import-untyped]
    except ImportError as error:
        raise ValueError(
            "documentation-renderer: install the locked dev group with "
            "uv sync --locked --all-packages --group dev"
        ) from error
    rendered = markdown_renderer.Markdown(extensions=["toc", "tables", "fenced_code"]).convert(
        markdown.read_text(encoding="utf-8")
    )
    document = _RenderedMarkdown()
    document.feed(rendered)
    document.close()
    return document


def _anchors(markdown: Path) -> set[str]:
    """Return the GitHub heading anchors of one document, with duplicate suffixes.

    Repeated headings receive different anchors so links remain unambiguous.
    Raw attribute syntax, such as ``{#custom}``, stays literal heading text.
    """

    anchors: set[str] = set()
    occurrences: defaultdict[str, int] = defaultdict(int)
    for heading in _render_markdown(markdown).headings:
        base = _slug_base(heading)
        suffix = occurrences[base]
        anchors.add(base if suffix == 0 else f"{base}-{suffix}")
        occurrences[base] += 1
    return anchors


def check_python_markdown_local_links_and_anchors_resolve(python_root: Path = PYTHON_ROOT) -> None:
    """Reject local file links or Markdown fragments that do not resolve.

    Decode link paths and compare fragments with the destination document anchors.
    Exclude external links.
    """

    python_root = python_root.resolve()
    errors: list[str] = []
    for document in _python_markdown(python_root):
        for target in _render_markdown(document).targets:
            parsed = urlsplit(target)
            if parsed.scheme.casefold() in {"http", "https", "mailto", "data"} or target.startswith(
                "//"
            ):
                continue
            relative_path = unquote(parsed.path)
            destination = (
                document if not relative_path else (document.parent / relative_path).resolve()
            )
            if not destination.exists():
                errors.append(f"{document.relative_to(python_root).as_posix()}: missing {target!r}")
                continue
            if parsed.fragment and destination.suffix.casefold() == ".md":
                fragment = unquote(parsed.fragment)
                if fragment not in _anchors(destination):
                    errors.append(
                        f"{document.relative_to(python_root).as_posix()}: "
                        f"missing anchor {parsed.fragment!r} in "
                        f"{destination}"
                    )
    if errors:
        raise ValueError("\n".join(errors))


def check_documented_extras_exist_in_project_metadata(python_root: Path = PYTHON_ROOT) -> None:
    """Reject documented designopt optional extras (named groups of optional dependencies) that
    the umbrella metadata does not declare.

    Compare referenced extras with the project optional-dependency keys.

    An extra is a named group of optional dependencies. The umbrella is the metadata-
    only project that selects DesignOpt components.
    """

    python_root = python_root.resolve()
    project = tomllib.loads((python_root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(project["project"]["optional-dependencies"])
    documents = _python_markdown(python_root)
    text = "\n".join(path.read_text(encoding="utf-8") for path in documents)
    referenced = set(re.findall(r"designopt\[([a-z][a-z0-9-]*)\]", text))
    if referenced - extras:
        raise ValueError(f"Undeclared documentation extras: {sorted(referenced - extras)}")


def check_python_docs_are_utf8_without_known_mojibake(python_root: Path = PYTHON_ROOT) -> None:
    """Reject documentation containing known text-encoding corruption markers.

    Read authored Markdown as Unicode Transformation Format, 8-bit (UTF-8), then check
    the known
    invalid sequences.
    """

    python_root = python_root.resolve()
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
