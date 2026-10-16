"""Identify publishable projects and release archives, and record archive checksums.

Project metadata determines release eligibility. Archive names identify each
distribution and its version. A ``SHA256SUMS`` file records the digest of each archive
that the package checks built and tested.

A distribution is an installable project with its own metadata and version.
Its import packages can have different names from the distribution installed by pip.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from packaging.utils import parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

from tooling.workspace import discover_workspace

CHECKSUM_FILE = "SHA256SUMS"


@dataclass(frozen=True)
class Distribution:
    """Store one release project, its Nox session target, and its behavioral test selection.

    A distribution is an installable project with its own metadata and version.
    A Nox session runs named commands in an isolated Python environment.
    A dataclass generates initialization for these fields. Its frozen setting prevents
    field reassignment; the stored sequences are immutable tuples.
    """

    name: str
    project: str
    target: str
    tests: tuple[str, ...]
    import_roots: tuple[str, ...] = ()


def discover_distributions(workspace: Path) -> tuple[Distribution, ...]:
    """Discover buildable projects and their independently owned behavioral suites.

    Parameters
    ----------
    workspace : pathlib.Path
        Root containing the umbrella (the metadata-only project that selects component
        dependencies) and component/application projects.

    Returns
    -------
    tuple of Distribution
        Buildable projects. Development-only workspace members are excluded.

    Notes
    -----
    Workspace metadata determines which projects declare a build system.
    The metadata-only umbrella has no runtime test suite.
    """
    result = []
    for project in discover_workspace(workspace):
        if not project.buildable:
            continue
        relative = project.root.relative_to(workspace.resolve()).as_posix()
        # The metadata-only umbrella has no runtime suite.
        # Workspace sessions qualify release tooling and package composition.
        tests = () if project.role == "umbrella" else project.test_roots
        result.append(
            Distribution(
                project.name,
                relative,
                project.name.removeprefix("designopt-"),
                tests,
                project.import_roots,
            )
        )
    return tuple(result)


RELEASE_DISTRIBUTIONS = discover_distributions(Path(__file__).resolve().parents[1])


def artifact_identity(
    filename: str,
    *,
    projects: Iterable[str] | None = None,
) -> tuple[str, str, Version]:
    """Identify a wheel or source archive, with an optional selected-project restriction.

    Parameters
    ----------
    filename : str
        Archive basename using the wheel or source-distribution convention.
    projects : iterable of str or None, optional
        Allowed normalized project names. None parses any valid archive name.

    Returns
    -------
    tuple
        Normalized project name, archive kind (``wheel`` or ``sdist``), and version parsed under
        Python Enhancement Proposal (PEP) 440.

    Raises
    ------
    ValueError
        If the filename is malformed, unsupported, or belongs to another project.

    Notes
    -----
    Wheel and source-distribution filename parsers enforce archive naming rules. The
    supplied project selection restricts which normalized names are accepted.
    """
    if filename.endswith(".whl"):
        name, version, _, _ = parse_wheel_filename(filename)
        kind = "wheel"
    elif filename.endswith(".tar.gz"):
        name, version = parse_sdist_filename(filename)
        kind = "sdist"
    else:
        raise ValueError(f"Unsupported artifact filename: {filename}")
    if projects is not None and name not in set(projects):
        raise ValueError(f"Unsupported artifact distribution: {name}")
    return str(name), kind, version


def matching_artifact_pairs(filenames: Iterable[str], projects: Iterable[str]) -> bool:
    """Return whether each selected project has one matching pair of release archives.

    Each pair contains one wheel and one source distribution with the same version.
    A wheel is a built Python installation archive. A source distribution contains build sources.
    Different projects can use independent versions.
    Return false for duplicate archive kinds, foreign projects, or version mismatches.
    Group archives by normalized project name so unrelated files cannot complete a pair.
    """
    required_projects = set(projects)
    try:
        identities = [artifact_identity(name, projects=required_projects) for name in filenames]
    except ValueError:
        return False
    required = {(name, kind) for name in required_projects for kind in ("wheel", "sdist")}
    if (
        len(identities) != len(required)
        or {(name, kind) for name, kind, _ in identities} != required
    ):
        return False
    return all(
        len({version for name, _, version in identities if name == project}) == 1
        for project in required_projects
    )


def _sha256(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file's bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_checksums(directory: Path, archives: Iterable[Path]) -> Path:
    """Write the SHA-256 digest of each archive to ``directory/SHA256SUMS``.

    Each line holds 64 hexadecimal digits, two spaces, and the archive file name, sorted by
    name. This is the format of the ``sha256sum`` program, so ``sha256sum -c SHA256SUMS``
    can check the archives without this repository. Lines end with a line feed on every
    platform. SHA-256 (Secure Hash Algorithm, 256-bit) gives a digest that changes when
    any byte of the file changes.
    """
    ordered = sorted(archives, key=lambda path: path.name)
    target = directory / CHECKSUM_FILE
    target.write_bytes("".join(f"{_sha256(path)}  {path.name}\n" for path in ordered).encode())
    return target


def verified_archives(directory: Path) -> dict[str, str]:
    """Return the archive names and digests that ``directory/SHA256SUMS`` lists.

    Read each listed archive from ``directory`` and compare its digest with the record.

    Raises
    ------
    ValueError
        If the list is empty or malformed, names a path instead of a file name, names a
        missing file, or records a digest that differs from the file's bytes.
    OSError
        If the list or an archive cannot be read.

    Notes
    -----
    A match shows that the files are the bytes that the package checks recorded.
    It does not show who produced the files: the checksum file has no signature.
    """
    records: dict[str, str] = {}
    for line in (directory / CHECKSUM_FILE).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if match is None or Path(match[2]).name != match[2] or match[2] in records:
            raise ValueError(f"{CHECKSUM_FILE} has an invalid line: {line!r}")
        records[match[2]] = match[1]
    if not records:
        raise ValueError(f"{CHECKSUM_FILE} lists no archives")
    for name, digest in records.items():
        archive = directory / name
        if not archive.is_file():
            raise ValueError(f"{CHECKSUM_FILE} names a missing archive: {name}")
        if _sha256(archive) != digest:
            raise ValueError(f"Archive bytes differ from {CHECKSUM_FILE}: {name}")
    return records
