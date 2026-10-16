"""Prepare a release of one DesignOpt distribution: set its version and date its notes.

One script serves all seven distributions: the ``designopt`` umbrella, the five libraries,
and the X-Ray application. A distribution is an installable project with its own metadata
and version. For the selected distribution and target version, the script:

1. checks that the version uses canonical Python Enhancement Proposal (PEP) 440 spelling
   and is not older than the current version;
2. runs ``uv version --package NAME VERSION --no-sync``, which writes ``[project].version``
   in the distribution's ``pyproject.toml`` and refreshes ``uv.lock``;
3. moves the ``## Unreleased`` notes of the distribution's ``CHANGELOG.md`` under a dated
   ``## VERSION - DATE`` heading. A development version, such as ``1.4.0.dev0``, leaves the
   notes under ``Unreleased``.

``--dry-run`` prints the version change and the changelog difference and writes nothing.
The script never builds, tags, pushes, or publishes. The files change one after another, so
an interruption can leave a partial update; review the checkout before you retry.
Packaging writes the citation version into its candidate copy (see ``render_citation``).

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import difflib
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from packaging.version import InvalidVersion, Version

from tooling.workspace import discover_workspace

PYTHON_ROOT = Path(__file__).resolve().parent


def canonical_version(value: str) -> str:
    """Return ``value`` when it is a canonical PEP 440 version.

    Raises
    ------
    ValueError
        If the value is invalid or uses another spelling of the version, such as ``1.0-rc1``
        for ``1.0rc1``. The caller's text is never rewritten.
    """

    try:
        canonical = str(Version(value))
    except InvalidVersion as error:
        raise ValueError(f"{value!r} is not a valid PEP 440 version.") from error
    if canonical != value:
        raise ValueError(f"Use the canonical PEP 440 spelling {canonical!r}, not {value!r}.")
    return canonical


def update_changelog(text: str, version: str, release_date: date, allow_empty: bool) -> str:
    """Move ``Unreleased`` notes into a dated section for a non-development version.

    Parameters
    ----------
    text : str
        Complete distribution changelog text.
    version : str
        Canonical target version.
    release_date : datetime.date
        Date written beside a new release heading.
    allow_empty : bool
        Whether an empty ``Unreleased`` section may be released.

    Returns
    -------
    str
        Updated changelog text. A development version, or a release that was already
        prepared and has no new notes, returns the text unchanged.

    Raises
    ------
    ValueError
        If ``Unreleased`` is missing, required notes are empty, or the new release heading would
        be duplicated.
    """

    if Version(version).is_devrelease:
        return text
    release_headings = re.findall(
        rf"(?m)^##\s+{re.escape(version)}(?:\s+-[^\n]*)?[ \t]*$",
        text,
    )
    if len(release_headings) > 1:
        raise ValueError(f"The changelog contains duplicate {version!r} release headings.")
    heading = re.search(r"(?m)^## Unreleased[ \t]*$", text)
    if heading is None:
        raise ValueError("The distribution changelog has no '## Unreleased' heading.")
    next_heading = re.search(r"(?m)^##\s+\S+.*$", text[heading.end() :])
    section_end = heading.end() + next_heading.start() if next_heading is not None else len(text)
    notes = text[heading.end() : section_end].strip()
    if notes and release_headings:
        raise ValueError(
            f"The changelog already contains a {version!r} release heading; "
            "refusing to create a duplicate."
        )
    if not notes and next_heading is not None:
        existing = text[section_end:].splitlines()[0]
        if re.match(rf"^##\s+{re.escape(version)}(?:\s+-|$)", existing):
            return text
    if not notes and not allow_empty:
        raise ValueError("The Unreleased section is empty; add release notes first.")
    release_block = f"\n\n## {version} - {release_date.isoformat()}"
    if notes:
        release_block += f"\n\n{notes}"
    return text[: heading.end()] + release_block + "\n" + text[section_end:].lstrip("\n")


def render_citation(text: str, version: str) -> str:
    """Return citation text with the package version supplied by project metadata.

    Parameters
    ----------
    text : str
        Complete ``CITATION.cff`` text.
    version : str
        Version read from the metadata-only ``designopt`` project.

    Returns
    -------
    str
        Citation metadata with the supplied version. Add an entry when none exists.

    Raises
    ------
    ValueError
        If the version is invalid or the citation contains duplicate version entries.

    Notes
    -----
    Packaging renders this text in its candidate copy, so the authored citation does not
    need a synchronized version.
    """

    canonical = canonical_version(version)
    pattern = r"(?m)^version:[^\n]*$"
    entries = re.findall(pattern, text)
    if len(entries) > 1:
        raise ValueError("Citation metadata contains duplicate version entries.")
    entry = f'version: "{canonical}"'
    return re.sub(pattern, entry, text) if entries else text.rstrip() + "\n" + entry + "\n"


def prepare_release(
    python_root: Path,
    distribution: str,
    version: str,
    release_date: date,
    *,
    dry_run: bool = False,
    allow_empty_changelog: bool = False,
) -> None:
    """Set the version of one workspace distribution and date its changelog notes.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the uv workspace that contains the distribution.
    distribution : str
        Distribution name, such as ``designopt-point``.
    version : str
        Canonical target version. It must not be older than the current version.
    release_date : datetime.date
        Date of a new release heading.
    dry_run : bool, optional
        Print the planned version change and changelog difference without writing.
    allow_empty_changelog : bool, optional
        Permit a release with an empty ``Unreleased`` section.

    Raises
    ------
    ValueError
        If the distribution, the version, or the changelog is invalid. Nothing is written.
    RuntimeError
        If ``uv`` is unavailable or ``uv version`` fails. The changelog is not written.
    """

    projects = {project.name: project for project in discover_workspace(python_root)}
    project = projects.get(distribution)
    if project is None or not project.buildable:
        choices = ", ".join(sorted(name for name, item in projects.items() if item.buildable))
        raise ValueError(f"Unknown distribution {distribution!r}. Choose one of: {choices}.")
    target = canonical_version(version)
    if Version(target) < Version(project.version):
        raise ValueError(
            f"Target version {target!r} is older than current version {project.version!r}; "
            "version downgrades are not allowed."
        )
    changelog = project.root / "CHANGELOG.md"
    old_notes = changelog.read_text(encoding="utf-8")
    new_notes = update_changelog(old_notes, target, release_date, allow_empty_changelog)

    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("Release preparation requires uv on PATH.")
    command = [uv, "version", "--package", distribution, target, "--no-sync"]
    if dry_run:
        command.append("--dry-run")
    if subprocess.run(command, cwd=python_root, check=False).returncode != 0:
        raise RuntimeError(f"uv version failed for {distribution}; the changelog is unchanged.")
    if dry_run:
        relative = changelog.relative_to(python_root).as_posix()
        sys.stdout.writelines(
            difflib.unified_diff(
                old_notes.splitlines(keepends=True),
                new_notes.splitlines(keepends=True),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
            )
        )
        return
    if new_notes != old_notes:
        changelog.write_bytes(new_notes.encode("utf-8"))


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for release preparation."""

    parser = argparse.ArgumentParser(
        description="Prepare one DesignOpt distribution release; never build or upload it.",
    )
    parser.add_argument("distribution", help="Distribution name, e.g. designopt-point")
    parser.add_argument("version", help="Canonical target PEP 440 version")
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date.today(),
        dest="release_date",
        help="Release date in YYYY-MM-DD form (default: today)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the planned changes without writing them"
    )
    parser.add_argument(
        "--allow-empty-changelog",
        action="store_true",
        help="Allow a non-development release with an empty Unreleased section",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare one distribution release and return zero, or two after an error."""

    arguments = _parser().parse_args(argv)
    try:
        prepare_release(
            PYTHON_ROOT,
            arguments.distribution,
            arguments.version,
            arguments.release_date,
            dry_run=arguments.dry_run,
            allow_empty_changelog=arguments.allow_empty_changelog,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 2
    print("No wheel was built, no Git tag was created, and nothing was uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
