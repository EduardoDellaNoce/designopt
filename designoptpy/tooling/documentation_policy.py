# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check local links, heading anchors, README images, and text encoding in the documentation.

The documentation is the authored Markdown in the workspace, such as READMEs and
changelogs, as selected by :func:`tooling.repository.workspace_source_files`. The link
check renders each file to HTML (Hypertext Markup Language) and reads the rendered links
and headings, so a link inside code is not checked.

An anchor names a location in a document, and a link fragment (the part after ``#``)
selects it. The repository is hosted on GitHub, so anchors follow the GitHub rules. GitHub
converts the rendered heading text to lowercase. It removes each character that is not a
word character (letter, digit, or underscore), a hyphen, or a space. It then replaces each
space with a hyphen, without merging repeated hyphens. A repeated anchor gets the suffix
``-1``, then ``-2``, and so on.

A README image lives in the ``media`` folder of the workspace, and a checked-in script makes
it. PyPI (the Python Package Index) shows the README of each distribution, but it cannot
resolve a relative path. A README that a ``pyproject.toml`` file names as its ``readme`` thus
links its images with absolute URLs to the GitHub raw content of the ``main`` branch. Every
other README links them with relative paths, so that the link works in any checkout.
"""

from __future__ import annotations

import re
import tomllib
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tooling.repository import workspace_source_files

PYTHON_ROOT = Path(__file__).resolve().parents[1]
#: Start of the absolute image URL in a README that PyPI shows. A workspace path follows it.
RAW_CONTENT_PREFIX = (
    "https://raw.githubusercontent.com/EduardoDellaNoce/designopt/main/designoptpy/"
)
#: Largest size of a README image in bytes. Git keeps every version of a binary file.
MEDIA_SIZE_LIMIT = 2_000_000
#: File name suffixes of images in the ``media`` folder.
MEDIA_SUFFIXES = frozenset({".gif", ".jpeg", ".jpg", ".png", ".svg", ".webp"})


def _python_markdown(python_root: Path = PYTHON_ROOT) -> tuple[Path, ...]:
    """Return the authored Markdown files of the workspace.

    The shared source selection leaves out generated output and environments, so the local
    checks and the private candidate checks read the same files.

    Parameters
    ----------
    python_root : pathlib.Path, default=PYTHON_ROOT
        Workspace root. The default is the workspace that contains this module.

    Returns
    -------
    tuple of pathlib.Path
        Markdown paths. The tuple can be empty.
    """

    return tuple(path for path in workspace_source_files(python_root) if path.suffix == ".md")


def _slug_base(heading: str) -> str:
    """Return the GitHub anchor of a rendered heading, before any repeat suffix.

    The module docstring gives the rules.

    Parameters
    ----------
    heading : str
        Rendered heading text, including the text of inline code.

    Returns
    -------
    str
        Anchor text.

    Examples
    --------
    >>> _slug_base("Inputs & outputs")
    'inputs--outputs'
    """

    value = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return value.replace(" ", "-")


class _RenderedMarkdown(HTMLParser):
    """Collect the rendered link targets and headings outside code.

    The parser ignores ``pre`` and ``code`` elements, except that it keeps the text of inline
    code inside a heading, because that text is part of the anchor.

    Attributes
    ----------
    targets : list of str
        The ``href`` of each link and the ``src`` of each image, in document order.
    images : list of str
        The ``src`` of each image, in document order.
    headings : list of str
        Text of each heading ``h1`` to ``h6``, in document order.
    """

    def __init__(self) -> None:
        """Start with no target, no heading, and no open code element."""
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []
        self.images: list[str] = []
        self.headings: list[str] = []
        self._code_depth = 0
        self._heading_parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record a link or image target, or start a heading, outside code.

        Parameters
        ----------
        tag : str
            Lowercase tag name.
        attrs : list of tuple of (str, str or None)
            Attribute names and values. The value of an attribute without a value is None.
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
            if tag == "img":
                self.images.append(target)

    def handle_endtag(self, tag: str) -> None:
        """Finish a heading, or leave a code element.

        Parameters
        ----------
        tag : str
            Lowercase tag name.
        """
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and self._heading_parts is not None:
            self.headings.append("".join(self._heading_parts))
            self._heading_parts = None
        if tag in {"pre", "code"}:
            self._code_depth = max(0, self._code_depth - 1)

    def handle_data(self, data: str) -> None:
        """Add text to the open heading, including the text of inline code.

        Parameters
        ----------
        data : str
            Decoded text.
        """
        if self._heading_parts is not None:
            self._heading_parts.append(data)


def _render_markdown(markdown: Path) -> _RenderedMarkdown:
    """Render a Markdown file to HTML and parse its links and headings.

    The renderer uses the ``toc``, ``tables``, and ``fenced_code`` extensions.

    Parameters
    ----------
    markdown : pathlib.Path
        UTF-8 Markdown file.

    Returns
    -------
    _RenderedMarkdown
        Parser that holds the link targets and the heading texts.

    Raises
    ------
    ValueError
        If the ``markdown`` package is not installed. The message gives the command that
        installs it.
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
    """Return every GitHub anchor of one document, with the suffixes of repeated anchors.

    Raw attribute syntax, such as ``{#custom}``, stays literal heading text.

    Parameters
    ----------
    markdown : pathlib.Path
        UTF-8 Markdown file.

    Returns
    -------
    set of str
        Heading anchors.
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
    """Raise an error when a local link or its fragment does not resolve.

    The function percent-decodes each link path and resolves it relative to its document. A
    fragment that points into a Markdown file must match one of its anchors. The function
    skips external links (``http``, ``https``, ``mailto``, ``data``, and links that start
    with ``//``). It also skips links that leave the workspace root, because the private
    candidate copies only this root.

    Parameters
    ----------
    python_root : pathlib.Path, default=PYTHON_ROOT
        Workspace root.

    Raises
    ------
    ValueError
        If a link target does not exist or a fragment names no anchor. The message lists
        each broken link on its own line.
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
            # The pre-release candidate copies only this root, so outside targets cannot resolve.
            if not destination.is_relative_to(python_root):
                continue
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
    """Raise an error when a document holds a known text-encoding corruption marker.

    Mojibake is text decoded with the wrong character encoding. For example, an em dash in
    UTF-8 (Unicode Transformation Format, 8-bit) read as Windows-1252 shows as ``â€”``. The
    function reads each document as UTF-8 and searches for known mojibake sequences and the
    Unicode replacement character.

    Parameters
    ----------
    python_root : pathlib.Path, default=PYTHON_ROOT
        Workspace root.

    Raises
    ------
    ValueError
        If a document holds a marker. The message lists those documents.
    UnicodeDecodeError
        If a document is not valid UTF-8.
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


def _pypi_readmes(python_root: Path) -> set[Path]:
    """Return the README files that a ``pyproject.toml`` file names as its ``readme``.

    Parameters
    ----------
    python_root : pathlib.Path
        Resolved workspace root.

    Returns
    -------
    set of pathlib.Path
        Resolved README paths. PyPI shows these files.
    """
    readmes: set[Path] = set()
    for metadata in workspace_source_files(python_root):
        if metadata.name != "pyproject.toml":
            continue
        project = tomllib.loads(metadata.read_text(encoding="utf-8")).get("project", {})
        readme = project.get("readme")
        name = readme.get("file") if isinstance(readme, dict) else readme
        if isinstance(name, str):
            readmes.add((metadata.parent / name).resolve())
    return readmes


def check_python_readme_images(python_root: Path = PYTHON_ROOT) -> None:
    """Raise an error when a README image breaks the media rules of the module docstring.

    The function checks that each README image resolves to a file in the ``media`` folder,
    with an absolute URL that starts with ``RAW_CONTENT_PREFIX`` in a README that PyPI shows,
    and with a relative path elsewhere. It also checks that each image in ``media`` is at most
    ``MEDIA_SIZE_LIMIT`` bytes and that a Python file of the workspace names it, as the
    script that makes it does.

    Parameters
    ----------
    python_root : pathlib.Path, default=PYTHON_ROOT
        Workspace root.

    Raises
    ------
    ValueError
        If a rule fails. The message lists each failure on its own line.
    """

    python_root = python_root.resolve()
    media = python_root / "media"
    sources = workspace_source_files(python_root)
    pypi_readmes = _pypi_readmes(python_root)
    errors: list[str] = []
    for document in _python_markdown(python_root):
        if document.name != "README.md":
            continue
        name = document.relative_to(python_root).as_posix()
        for image in _render_markdown(document).images:
            if document in pypi_readmes:
                if not image.startswith(RAW_CONTENT_PREFIX):
                    errors.append(
                        f"{name}: PyPI shows it, so {image!r} must start with {RAW_CONTENT_PREFIX}"
                    )
                    continue
                destination = (
                    python_root / unquote(image.removeprefix(RAW_CONTENT_PREFIX))
                ).resolve()
            else:
                parsed = urlsplit(image)
                # A rooted path depends on the checkout location, like an absolute URL.
                if parsed.scheme or image.startswith(("/", "\\")):
                    errors.append(f"{name}: {image!r} must be a relative path")
                    continue
                destination = (document.parent / unquote(parsed.path)).resolve()
            if destination.parent != media or not destination.is_file():
                errors.append(f"{name}: {image!r} is not a file in media/")
    scripts = [path.read_text(encoding="utf-8") for path in sources if path.suffix == ".py"]
    for image_file in sources:
        if image_file.parent != media or image_file.suffix.casefold() not in MEDIA_SUFFIXES:
            continue
        size = image_file.stat().st_size
        if size > MEDIA_SIZE_LIMIT:
            errors.append(f"media/{image_file.name}: {size} bytes, more than {MEDIA_SIZE_LIMIT}")
        if not any(image_file.name in script for script in scripts):
            errors.append(
                f"media/{image_file.name}: no Python file names it, so no script makes it"
            )
    if errors:
        raise ValueError("\n".join(errors))
