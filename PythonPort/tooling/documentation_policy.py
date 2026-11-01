# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check local links, heading fragments, and text encoding in Python documentation.

These source consistency rules run in the local static-policy session.
The documentation is the authored Markdown in the workspace, such as READMEs and changelogs.
Links and heading fragments follow the GitLab rendering of repository Markdown, because the
repository is hosted on GitLab (gitlab.lrz.de).
"""

from __future__ import annotations

import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tooling.repository import workspace_source_files

PYTHON_ROOT = Path(__file__).resolve().parents[1]


def _python_markdown(python_root: Path = PYTHON_ROOT) -> tuple[Path, ...]:
    """Return authored Markdown files from the Python workspace.

    The function uses the shared workspace source policy to exclude generated outputs and
    environments. It keeps authored hidden documents and source namespaces selected by that
    policy. Local checks and private candidate checks therefore read the same documentation.

    Parameters
    ----------
    python_root : Path, optional
        Workspace root to scan. The default is the workspace containing this module.

    Returns
    -------
    tuple[Path, ...]
        Authored Markdown paths selected by the workspace source policy.

    Raises
    ------
    ValueError
        If that policy selects no Markdown files.
    """

    files = tuple(path for path in workspace_source_files(python_root) if path.suffix == ".md")
    if not files:
        raise ValueError("documentation scan discovered no authored Markdown files")
    return files


def _slug_base(heading: str) -> str:
    """Return the GitLab heading anchor of rendered heading text, before duplicate numbering.

    Parameters
    ----------
    heading : str
        Rendered heading text, including the text of inline code.

    Returns
    -------
    str
        Anchor text. ``"Inputs & outputs"`` gives ``"inputs-outputs"``.

    Notes
    -----
    An anchor identifies a location within a document. A fragment after # in a link selects that
    location. GitLab documents these steps ("Heading IDs and links"). It converts the text to
    lowercase and removes every character that is not a word character (letter, digit, or
    underscore), a hyphen, or a space. It replaces each space with a hyphen and merges repeated
    hyphens into one. GitLab also prefixes an anchor of digits only with ``anchor-``, so it cannot
    collide with an issue reference.
    """

    value = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    value = re.sub(r"-+", "-", value.replace(" ", "-"))
    return re.sub(r"\A(\d+)\Z", r"anchor-\1", value)


class _RenderedMarkdown(HTMLParser):
    """Collect rendered links and headings outside literal code.

    Hypertext Markup Language (HTML) tags identify what the Markdown renderer displays.
    The parser keeps inline code text inside a real heading, because that text contributes to
    its anchor.
    """

    def __init__(self) -> None:
        """Initialize empty link and heading collections and the HTML parsing state.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []
        self.headings: list[str] = []
        self._code_depth = 0
        self._heading_parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Collect destinations and heading starts from active rendered elements.

        Parameters
        ----------
        tag : str
            Lowercase HTML tag name supplied by HTMLParser.
        attrs : list[tuple[str, str | None]]
            Attribute name/value pairs. A missing attribute value is None.

        Returns
        -------
        None
            No return value.
        """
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
        """Finish real headings and leave literal code contexts.

        Parameters
        ----------
        tag : str
            Lowercase closing HTML tag name supplied by HTMLParser.

        Returns
        -------
        None
            No return value.
        """
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self._heading_parts is not None:
            self.headings.append("".join(self._heading_parts))
            self._heading_parts = None
        if tag in {"pre", "code"}:
            self._code_depth = max(0, self._code_depth - 1)

    def handle_data(self, data: str) -> None:
        """Keep rendered heading text, including text displayed as inline code.

        Parameters
        ----------
        data : str
            Decoded text supplied by HTMLParser, appended only inside a heading.

        Returns
        -------
        None
            No return value.
        """
        if self._heading_parts is not None:
            self._heading_parts.append(data)


def _render_markdown(markdown: Path) -> _RenderedMarkdown:
    """Parse authored Markdown with heading, table, and fenced-code support.

    Missing renderer dependencies fail with an actionable installation instruction.

    Parameters
    ----------
    markdown : Path
        UTF-8 Markdown file to render and parse.

    Returns
    -------
    _RenderedMarkdown
        Parser containing the rendered link targets and heading texts.

    Raises
    ------
    ValueError
        If the required Markdown renderer is unavailable.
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
    """Return the GitLab heading anchors of one document, with duplicate suffixes.

    GitLab counts each anchor text. The first heading keeps the text; the n-th repeat gets
    the suffix ``-n``, starting at 1. Raw attribute syntax, such as ``{#custom}``, stays
    literal heading text.

    Parameters
    ----------
    markdown : Path
        UTF-8 Markdown file whose rendered headings define the anchors.

    Returns
    -------
    set[str]
        Unique heading anchors, including numbered duplicate-heading suffixes.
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

    Parameters
    ----------
    python_root : Path, optional
        Workspace root whose authored Markdown is checked. The default contains this module.

    Returns
    -------
    None
        No return value.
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


def check_python_docs_are_utf8_without_known_mojibake(python_root: Path = PYTHON_ROOT) -> None:
    """Reject documentation containing known text-encoding corruption markers.

    The function reads authored Markdown as Unicode Transformation Format, 8-bit (UTF-8),
    then checks the known invalid sequences.

    Parameters
    ----------
    python_root : Path, optional
        Workspace root whose authored Markdown is checked. The default contains this module.

    Returns
    -------
    None
        No return value.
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
