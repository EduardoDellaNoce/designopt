"""Prepare one independently versioned DesignOpt distribution for release.

This script edits release metadata and refreshes ``uv.lock``. It deliberately
does not build artifacts, create Git tags, or upload anything to PyPI.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from packaging.version import InvalidVersion, Version

PYTHON_ROOT = Path(__file__).resolve().parent
UMBRELLA_NAME = "designopt"
UMBRELLA_REQUIREMENTS: tuple[str, ...] = (
    "designopt-core",
    "designopt-point",
    "designopt-surrogate",
    "designopt-sso",
    "designopt-truss",
    "designopt-xray",
)


@dataclass(frozen=True)
class Project:
    """Metadata needed to prepare one publishable workspace project."""

    name: str
    version: str
    root: Path


def discover_projects(python_root: Path) -> dict[str, Project]:
    """Discover every publishable library and application distribution.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the DesignOpt Python workspace.

    Returns
    -------
    dict of str to Project
        Projects keyed by their normalized PyPI distribution names.

    Raises
    ------
    ValueError
        If project metadata is unreadable, incomplete, or names are duplicated.
    """

    pyprojects = sorted(python_root.glob("packages/*/pyproject.toml")) + sorted(
        python_root.glob("apps/*/pyproject.toml")
    )
    projects: dict[str, Project] = {}
    for pyproject in pyprojects:
        try:
            metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
            name = metadata["name"]
            version = metadata["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError) as error:
            raise ValueError(f"Could not read project metadata from {pyproject}.") from error
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError(f"Project name and version must be strings in {pyproject}.")
        if name in projects:
            raise ValueError(f"Duplicate distribution name {name!r} in the workspace.")
        projects[name] = Project(name=name, version=version, root=pyproject.parent)
    return projects


def canonical_version(value: str) -> str:
    """Validate and return one canonical PEP 440 version string.

    Parameters
    ----------
    value : str
        Candidate version supplied on the command line or read from metadata.

    Returns
    -------
    str
        The unchanged, canonical PEP 440 spelling.

    Raises
    ------
    ValueError
        If the value is invalid or uses a noncanonical spelling.
    """

    try:
        parsed = Version(value)
    except InvalidVersion as error:
        raise ValueError(f"{value!r} is not a valid PEP 440 version.") from error
    canonical = str(parsed)
    if canonical != value:
        raise ValueError(f"Use the canonical PEP 440 spelling {canonical!r}, not {value!r}.")
    return canonical


def replace_project_version(text: str, version: str) -> str:
    """Replace the version inside the first TOML ``[project]`` table.

    Parameters
    ----------
    text : str
        Complete ``pyproject.toml`` text.
    version : str
        Canonical PEP 440 version to write.

    Returns
    -------
    str
        TOML text with the project version replaced once.

    Raises
    ------
    ValueError
        If a uniquely replaceable project version is not present.
    """

    pattern = re.compile(r'(?ms)^(\[project\]\s*.*?)^version\s*=\s*"[^"]+"')
    replaced, count = pattern.subn(rf'\1version = "{version}"', text, count=1)
    if count != 1:
        raise ValueError("Could not locate a [project] version entry to replace.")
    return replaced


def update_changelog(
    text: str,
    version: str,
    release_date: date,
    allow_empty: bool,
) -> str:
    """Cut ``Unreleased`` notes into a dated section for a non-development version.

    Parameters
    ----------
    text : str
        Complete distribution changelog text.
    version : str
        Canonical target version.
    release_date : datetime.date
        Date written beside a newly cut release heading.
    allow_empty : bool
        Whether an empty ``Unreleased`` section may be released.

    Returns
    -------
    str
        Updated changelog text, or the original text for a development version.

    Raises
    ------
    ValueError
        If the changelog lacks ``Unreleased`` or release notes are empty.
    """

    if Version(version).is_devrelease:
        return text
    heading = re.search(r"(?m)^## Unreleased[ \t]*$", text)
    if heading is None:
        raise ValueError("The distribution changelog has no '## Unreleased' heading.")
    next_heading = re.search(r"(?m)^##\s+\S+.*$", text[heading.end() :])
    section_end = heading.end() + next_heading.start() if next_heading is not None else len(text)
    notes = text[heading.end() : section_end].strip()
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


def update_umbrella_bounds(text: str, projects: dict[str, Project]) -> str:
    """Refresh umbrella lower bounds to the versions currently in the workspace.

    Parameters
    ----------
    text : str
        Complete ``designopt`` umbrella ``pyproject.toml`` text.
    projects : dict of str to Project
        Publishable projects keyed by distribution name.

    Returns
    -------
    str
        Umbrella metadata containing current component lower bounds.

    Raises
    ------
    ValueError
        If a component project or umbrella requirement is missing.
    """

    updated = text
    for name in UMBRELLA_REQUIREMENTS:
        project = projects.get(name)
        if project is None:
            raise ValueError(f"Required umbrella component {name!r} is missing.")
        version = canonical_version(project.version)
        pattern = re.compile(rf'(?m)^(\s*"{re.escape(name)}(?:\[[^]]+\])?>=)[^",]+(.*)$')
        updated, count = pattern.subn(rf"\g<1>{version}\2", updated, count=1)
        if count != 1:
            raise ValueError(f"Could not find the {name!r} umbrella requirement.")
    return updated


def update_citation(text: str, version: str) -> str:
    """Replace the cited whole-family version with the umbrella version.

    Parameters
    ----------
    text : str
        Complete ``CITATION.cff`` text.
    version : str
        New ``designopt`` umbrella version.

    Returns
    -------
    str
        Citation metadata with exactly one version entry replaced.

    Raises
    ------
    ValueError
        If no uniquely replaceable quoted version entry exists.
    """

    updated, count = re.subn(
        r'(?m)^version:\s*"[^"]+"$',
        f'version: "{version}"',
        text,
        count=1,
    )
    if count != 1:
        raise ValueError("Could not locate the quoted CITATION.cff version entry.")
    return updated


def prepare_changes(
    python_root: Path,
    distribution: str,
    version: str,
    release_date: date,
    allow_empty_changelog: bool = False,
) -> dict[Path, tuple[str, str]]:
    """Compute all metadata edits needed for one distribution release.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the DesignOpt Python workspace.
    distribution : str
        Exact PyPI distribution name to prepare.
    version : str
        Canonical target PEP 440 version.
    release_date : datetime.date
        Date used when cutting a non-development changelog section.
    allow_empty_changelog : bool, optional
        Permit a release with no pending changelog entries.

    Returns
    -------
    dict of pathlib.Path to tuple of str
        Changed paths mapped to ``(old_text, new_text)`` pairs.

    Raises
    ------
    ValueError
        If the distribution or its required release metadata is invalid.
    """

    target_version = canonical_version(version)
    projects = discover_projects(python_root)
    project = projects.get(distribution)
    if project is None:
        choices = ", ".join(sorted(projects))
        raise ValueError(f"Unknown distribution {distribution!r}. Choose one of: {choices}.")

    pyproject = project.root / "pyproject.toml"
    changelog = project.root / "CHANGELOG.md"
    if not changelog.is_file():
        raise ValueError(f"Distribution changelog is missing: {changelog}")

    originals = {
        pyproject: pyproject.read_text(encoding="utf-8"),
        changelog: changelog.read_text(encoding="utf-8"),
    }
    updates = {
        pyproject: replace_project_version(originals[pyproject], target_version),
        changelog: update_changelog(
            originals[changelog],
            target_version,
            release_date,
            allow_empty_changelog,
        ),
    }
    if distribution == UMBRELLA_NAME:
        projects[distribution] = Project(distribution, target_version, project.root)
        updates[pyproject] = update_umbrella_bounds(updates[pyproject], projects)
        citation = python_root / "CITATION.cff"
        if not citation.is_file():
            raise ValueError(f"Whole-family citation metadata is missing: {citation}")
        citation_text = citation.read_text(encoding="utf-8")
        originals[citation] = citation_text
        updates[citation] = update_citation(citation_text, target_version)

    return {
        path: (originals[path], new_text)
        for path, new_text in updates.items()
        if originals[path] != new_text
    }


def print_changes(changes: dict[Path, tuple[str, str]], python_root: Path) -> None:
    """Print unified diffs for computed release metadata edits.

    Parameters
    ----------
    changes : dict of pathlib.Path to tuple of str
        Paths mapped to their original and proposed text.
    python_root : pathlib.Path
        Workspace root used to make diff labels concise.
    """

    for path, (old_text, new_text) in changes.items():
        relative = path.relative_to(python_root).as_posix()
        sys.stdout.writelines(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
            )
        )


def apply_changes(changes: dict[Path, tuple[str, str]], python_root: Path, lock: bool) -> None:
    """Write prepared metadata and optionally refresh the workspace lockfile.

    Parameters
    ----------
    changes : dict of pathlib.Path to tuple of str
        Paths mapped to their original and prepared text.
    python_root : pathlib.Path
        Workspace root in which ``uv lock`` is run.
    lock : bool
        Whether to regenerate ``uv.lock`` after writing metadata.

    Raises
    ------
    RuntimeError
        If ``uv lock`` fails; metadata and the previous lockfile are restored.
    """

    lockfile = python_root / "uv.lock"
    old_lock = lockfile.read_bytes() if lockfile.is_file() else None
    for path, (_old_text, new_text) in changes.items():
        path.write_text(new_text, encoding="utf-8")
    if not lock:
        return
    result = subprocess.run(("uv", "lock"), cwd=python_root, check=False)
    if result.returncode == 0:
        return
    for path, (old_text, _new_text) in changes.items():
        path.write_text(old_text, encoding="utf-8")
    if old_lock is None:
        if lockfile.is_file():
            lockfile.unlink()
    else:
        lockfile.write_bytes(old_lock)
    raise RuntimeError("uv lock failed; prepared metadata and uv.lock were restored.")


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser for independent release preparation.

    Returns
    -------
    argparse.ArgumentParser
        Parser describing the release-preparation command.
    """

    argument_parser = argparse.ArgumentParser(
        description="Prepare one DesignOpt distribution; never upload it.",
    )
    argument_parser.add_argument("distribution", help="PyPI name, for example designopt-core")
    argument_parser.add_argument("version", help="Canonical target PEP 440 version")
    argument_parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date.today(),
        dest="release_date",
        help="Release date in YYYY-MM-DD form (default: today)",
    )
    argument_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the proposed diff without changing files or uv.lock",
    )
    argument_parser.add_argument(
        "--skip-lock",
        action="store_true",
        help="Change metadata without running uv lock (useful during iteration)",
    )
    argument_parser.add_argument(
        "--allow-empty-changelog",
        action="store_true",
        help="Allow a non-development release with an empty Unreleased section",
    )
    return argument_parser


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare one distribution and report the changed release files.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments excluding the executable name. ``None`` reads
        the process command line.

    Returns
    -------
    int
        Zero on success and two for invalid metadata or failed lock generation.
    """

    arguments = parser().parse_args(argv)
    try:
        changes = prepare_changes(
            PYTHON_ROOT,
            arguments.distribution,
            arguments.version,
            arguments.release_date,
            arguments.allow_empty_changelog,
        )
        if arguments.dry_run:
            print_changes(changes, PYTHON_ROOT)
            if not changes:
                print("No release metadata changes are needed.")
            return 0
        apply_changes(changes, PYTHON_ROOT, lock=not arguments.skip_lock)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 2
    if changes:
        relative_paths = ", ".join(str(path.relative_to(PYTHON_ROOT)) for path in changes)
        print(f"Prepared {arguments.distribution} {arguments.version}: {relative_paths}")
    else:
        print("No release metadata changes are needed.")
    print("No wheel was built, no Git tag was created, and nothing was uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
