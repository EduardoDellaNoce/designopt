"""Prepare release metadata for one independently versioned DesignOpt distribution (an
installable Python project with its own metadata and version).

Compute metadata changes and generate a dependency lock (a file recording selected
dependency versions) in an isolated candidate workspace.
Apply validated bytes with rollback protection. Building, tagging, and uploading use
separate
release steps.

Metadata includes project versions and dependency requirements.
Packaging generates citation versions in its candidate copy.
A transaction applies planned changes together; rollback restores the original bytes if
replacement fails.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from packaging.version import InvalidVersion, Version

from tooling.repository import copy_workspace_source
from tooling.workspace import discover_workspace

PYTHON_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Project:
    """Store the project name, version, and project directory needed for release preparation."""

    name: str
    version: str
    root: Path


@dataclass(frozen=True, slots=True)
class ReleasePlan:
    """Store immutable (cannot be changed) input bytes for one release preparation transaction.

    Parameters
    ----------
    inputs : tuple of pairs
        Every consulted metadata or lock path and its planned bytes. None means the lock
        did not
        exist. Reject intervening input changes before writing.

    Notes
    -----
    A transaction applies planned changes together. The saved inputs detect changes made
    by another writer before replacement.
    A dataclass generates initialization for the recorded inputs. Its frozen setting
    prevents field reassignment; tuples and bytes also prevent mutation of the stored values.
    This makes the plan an immutable snapshot of its consulted inputs.
    """

    inputs: tuple[tuple[Path, bytes | None], ...]

    def validate(self) -> None:
        """Reject any input whose bytes changed after the release plan was made.

        Compare current file bytes with the recorded inputs to prevent overwriting
        concurrent
        changes.
        """
        for path, expected in self.inputs:
            current = path.read_bytes() if path.is_file() else None
            if current != expected:
                raise RuntimeError(f"Release input changed after planning: {path}")


def _release_plan(changes: dict[Path, tuple[str, str]], python_root: Path) -> ReleasePlan:
    """Capture metadata and lock input bytes before generating an isolated candidate.

    Record missing files as None so later validation also detects newly created inputs.
    """
    paths = {
        *changes,
        python_root / "uv.lock",
        *(project.root / "pyproject.toml" for project in discover_workspace(python_root)),
    }
    return ReleasePlan(
        tuple((path, path.read_bytes() if path.is_file() else None) for path in sorted(paths))
    )


def discover_projects(python_root: Path) -> dict[str, Project]:
    """Return publishable umbrella (the metadata-only project that selects component
    dependencies), library, and application projects.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the DesignOpt Python workspace.

    Returns
    -------
    dict of str to Project
        Projects keyed by their normalized Python Package Index (PyPI) distribution (an
        installable Python project with its own metadata and version) names.

    Raises
    ------
    ValueError
        If project metadata is unreadable, incomplete, or names are duplicated.

    Notes
    -----
    Select projects whose workspace metadata declares a build system.
    """

    return {
        project.name: Project(project.name, project.version, project.root)
        for project in discover_workspace(python_root)
        if project.buildable
    }


def canonical_version(value: str) -> str:
    """Return a canonical version under Python Enhancement Proposal (PEP) 440.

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

    Notes
    -----
    Parse the version, then compare its canonical representation with the supplied text.
    Reject
    alternative spellings rather than rewriting the caller input.

    Python Enhancement Proposal 440 defines accepted Python version forms. Canonical
    means its standard normalized spelling.
    """

    try:
        parsed = Version(value)
    except InvalidVersion as error:
        raise ValueError(f"{value!r} is not a valid PEP 440 version.") from error
    canonical = str(parsed)
    if canonical != value:
        raise ValueError(f"Use the canonical PEP 440 spelling {canonical!r}, not {value!r}.")
    return canonical


def _toml_values_equal(before: object, after: object) -> bool:
    """Compare parsed TOML values while treating not-a-number floats as equivalent.

    Require the same types, mapping keys, and list elements. TOML permits nan values.
    Independent parses create distinct not-a-number values, which ordinary equality
    treats as unequal. Compare those values explicitly to preserve valid metadata.
    """

    if type(before) is not type(after):
        return False
    if isinstance(before, float) and isinstance(after, float):
        return (math.isnan(before) and math.isnan(after)) or before == after
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(
            _toml_values_equal(value, after[key]) for key, value in before.items()
        )
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(
            _toml_values_equal(left, right) for left, right in zip(before, after, strict=True)
        )
    return before == after


def replace_project_version(text: str, version: str) -> str:
    """Replace the version inside the first Tom's Obvious Minimal Language (TOML) ``[project]``
    table.

    Parameters
    ----------
    text : str
        Complete ``pyproject.toml`` text.
    version : str
        Canonical Python Enhancement Proposal (PEP) 440 version to write.

    Returns
    -------
    str
        TOML text with the project version replaced once.

    Raises
    ------
    ValueError
        If metadata is invalid, or its project version cannot be replaced safely.

    Notes
    -----
    Preserve surrounding text and all other parsed metadata. Support ordinary quoted
    version strings and an explicit project table. Reject multiline version values.
    Ignore comments and quoted text when locating tables and keys. This lexical
    masking prevents a description or another table from becoming the edit target.
    Parse the result again and require the requested project version.
    """

    target = canonical_version(version)
    metadata = tomllib.loads(text)
    project = metadata.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise ValueError("project version must be a declared string")
    tokens = re.compile(
        r'"""(?:\\[\s\S]|(?!""")[^\\])*"{3,5}'
        r"|'''(?:(?!''')[\s\S])*'{3,5}"
        r'|"(?:\\[^\r\n]|[^"\\\r\n])*"'
        r"|'[^'\r\n]*'|#[^\r\n]*"
    )
    masked = list(text)
    strings = {}
    for token in tokens.finditer(text):
        start, end = token.span()
        strings[start] = token.group()
        # Quoted version keys are keys rather than value or description text.
        line_start = text.rfind("\n", 0, start) + 1
        key = token.group() in {'"version"', "'version'"} and (
            not text[line_start:start].strip() and re.match(r"[ \t]*=", text[end:]) is not None
        )
        for index in range(start, end):
            if masked[index] not in "\r\n":
                masked[index] = " "
        if key:
            masked[start : start + len("version")] = "version"
    visible = "".join(masked)
    table_start = None
    table_end = len(text)
    offset = 0
    depth = 0
    for original, line in zip(
        text.splitlines(keepends=True), visible.splitlines(keepends=True), strict=True
    ):
        header = None
        if depth == 0 and line.lstrip().startswith("["):
            with suppress(tomllib.TOMLDecodeError):
                header = tomllib.loads(original)
        if header is not None:
            if table_start is not None:
                table_end = offset
                break
            if header == {"project": {}}:
                table_start = offset + len(original)
        else:
            depth += line.count("[") + line.count("{") - line.count("]") - line.count("}")
        offset += len(original)
    if table_start is None:
        raise ValueError("project version requires an explicit project table")
    assignments = list(re.finditer(r"(?m)^[ \t]*version[ \t]*=", visible[table_start:table_end]))
    if len(assignments) != 1:
        raise ValueError("project version requires one replaceable assignment")
    value_start = table_start + assignments[0].end()
    whitespace = re.match(r"[ \t]*", text[value_start:])
    assert whitespace is not None
    value_start += whitespace.end()
    value = strings.get(value_start)
    if value is None or value.startswith(('"""', "'''")):
        raise ValueError("project version requires an ordinary quoted string")
    quote = value[0]
    replaced = text[:value_start] + quote + target + quote + text[value_start + len(value) :]
    expected = {**metadata, "project": {**project, "version": target}}
    if not _toml_values_equal(tomllib.loads(replaced), expected):
        raise ValueError("project version replacement altered unrelated metadata")
    return replaced


def update_changelog(
    text: str,
    version: str,
    release_date: date,
    allow_empty: bool,
) -> str:
    """Move ``Unreleased`` notes into a dated section for a non-development version.

    Parameters
    ----------
    text : str
        Complete distribution (an installable Python project with its own metadata and
        version) changelog text.
    version : str
        Canonical target version.
    release_date : datetime.date
        Date written beside a new release heading.
    allow_empty : bool
        Whether an empty ``Unreleased`` section may be released.

    Returns
    -------
    str
        Updated changelog text, or the original text for a development version.

    Raises
    ------
    ValueError
        If ``Unreleased`` is missing, required notes are empty, or the new release heading would
        be duplicated.

    Notes
    -----
    Development versions retain the original changelog. A previously prepared release
    with no
    new notes retains its existing heading.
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
    Packaging renders this text in its candidate copy. Authored citation text does not
    need a synchronized version. Python Enhancement Proposal (PEP) 440 defines the
    accepted package version forms.
    """

    canonical = canonical_version(version)
    pattern = r"(?m)^version:[^\n]*$"
    entries = re.findall(pattern, text)
    if len(entries) > 1:
        raise ValueError("Citation metadata contains duplicate version entries.")
    entry = f'version: "{canonical}"'
    return re.sub(pattern, entry, text) if entries else text.rstrip() + "\n" + entry + "\n"


def prepare_changes(
    python_root: Path,
    distribution: str,
    version: str,
    release_date: date,
    allow_empty_changelog: bool = False,
) -> dict[Path, tuple[str, str]]:
    """Compute all metadata edits needed for one distribution (an installable Python project
    with its own metadata and version) release.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the DesignOpt Python workspace.
    distribution : str
        Exact Python Package Index (PyPI) distribution name to prepare.
    version : str
        Canonical target Python Enhancement Proposal (PEP) 440 version.
    release_date : datetime.date
        Date for the new non-development changelog section.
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

    Notes
    -----
    Update the selected project version and changelog. Packaging generates citation
    version metadata from the selected candidate. Reject downgrades and inconsistent
    equal-version edits.
    """

    target_version = canonical_version(version)
    projects = discover_projects(python_root)
    project = projects.get(distribution)
    if project is None:
        choices = ", ".join(sorted(projects))
        raise ValueError(f"Unknown distribution {distribution!r}. Choose one of: {choices}.")
    current_version = canonical_version(project.version)
    if Version(target_version) < Version(current_version):
        raise ValueError(
            f"Target version {target_version!r} is older than current version "
            f"{current_version!r}; version downgrades are not allowed."
        )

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
    changes = {
        path: (originals[path], new_text)
        for path, new_text in updates.items()
        if originals[path] != new_text
    }
    if target_version == current_version and changes:
        raise ValueError(
            f"Target version {target_version!r} equals the current version but metadata "
            "would still change; use a newer version or restore the prepared release state."
        )
    return changes


def print_changes(changes: dict[Path, tuple[str, str]], python_root: Path) -> None:
    """Print unified diffs for computed release metadata edits.

    Parameters
    ----------
    changes : dict of pathlib.Path to tuple of str
        Paths mapped to their original and proposed text.
    python_root : pathlib.Path
        Workspace root used to make diff labels concise.

    Notes
    -----
    Unified diffs show the proposed metadata edits without writing them.

    A unified diff shows neighboring context, removed lines, and added lines for each
    proposed change.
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


def _release_digest(
    changes: dict[Path, tuple[str, str]],
    python_root: Path,
    candidate_lock: bytes | None,
) -> str:
    """Return deterministic (reproducible for the same inputs) evidence hashes for candidate
    metadata and dependency-lock bytes.

    Sort input paths before hashing so evidence does not depend on mapping insertion
    order.
    """

    digest = hashlib.sha256()
    for path, (_old_text, new_text) in sorted(changes.items(), key=lambda item: str(item[0])):
        relative = path.resolve().relative_to(python_root.resolve()).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(new_text.encode("utf-8"))
        digest.update(b"\0")
    if candidate_lock is not None:
        digest.update(b"uv.lock\0")
        digest.update(candidate_lock)
    return digest.hexdigest()


def _require_executable(name: str) -> str:
    """Return the resolved executable path or reject preparation before writing files."""

    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"Required release tool {name!r} is unavailable on PATH.")
    return executable


def _preflight_writable_targets(
    changes: dict[Path, tuple[str, str]],
    lockfile: Path | None,
) -> None:
    """Check input bytes and same-directory replacement support before release preparation.

    Reject stale or unwritable targets before starting the metadata transaction.
    """

    targets = [*changes, *((lockfile,) if lockfile is not None else ())]
    for path in targets:
        if path in changes:
            expected = changes[path][0]
            try:
                current = path.read_text(encoding="utf-8")
            except OSError as error:
                raise RuntimeError(f"Could not read release target {path}: {error}") from error
            if current != expected:
                raise RuntimeError(f"Release target changed after planning: {path}")
        if path.exists() and not os.access(path, os.W_OK):
            raise RuntimeError(f"Release target is not writable: {path}")
        if not path.parent.is_dir() or not os.access(path.parent, os.W_OK):
            raise RuntimeError(f"Release target directory is not writable: {path.parent}")
        descriptor: int | None = None
        temporary_name: str | None = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.preflight-",
                dir=path.parent,
            )
        except OSError as error:
            raise RuntimeError(
                f"Cannot create a same-directory release replacement for {path}: {error}"
            ) from error
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if temporary_name is not None:
                Path(temporary_name).unlink(missing_ok=True)


def _validate_candidate_metadata(
    candidate_root: Path, expected_versions: Mapping[str, str] | None = None
) -> None:
    """Validate candidate project versions and the generated dependency
    lock (a file recording selected dependency versions).

    Use the same canonical metadata rules that local release qualification applies.
    """

    projects = discover_projects(candidate_root)
    for project in projects.values():
        canonical_version(project.version)
    if expected_versions is not None and {
        name: project.version for name, project in projects.items()
    } != dict(expected_versions):
        raise RuntimeError("Candidate project versions do not match the prepared target versions.")
    lockfile = candidate_root / "uv.lock"
    try:
        lock_data = tomllib.loads(lockfile.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise RuntimeError(f"Candidate uv.lock is missing or invalid: {error}") from error
    if not isinstance(lock_data.get("package"), list) or not lock_data["package"]:
        raise RuntimeError("Candidate uv.lock contains no package records.")


def _candidate_lock_bytes(
    changes: dict[Path, tuple[str, str]],
    python_root: Path,
    uv_executable: str,
    *,
    command_executor: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> bytes:
    """Generate and validate a dependency lock in an isolated candidate workspace.

    Parameters
    ----------
    changes : dict of pathlib.Path to tuple of str
        Live metadata paths mapped to their original and prepared text.
    python_root : pathlib.Path
        Workspace copied before applying the prepared metadata.
    uv_executable : str
        Executable used to generate and check the candidate dependency lock.
    command_executor : callable or None, optional
        Blocking executor with the subprocess.run command and keyword interface.
        None uses subprocess.run. Its working directory is the private candidate workspace.

    Returns
    -------
    bytes
        Validated candidate lock bytes. The private workspace closes before returning.

    Raises
    ------
    RuntimeError
        If a command cannot start or fails, candidate versions change, or the lock is invalid.
    ValueError
        If a metadata path is outside the workspace or candidate project metadata is invalid.
    OSError
        If candidate workspace creation, copying, writing, or cleanup fails.

    Notes
    -----
    A dependency lock records selected dependency versions. Apply proposed metadata to
    a private copy, then generate and check its lock before reading the resulting bytes.
    This isolates lock generation from live release inputs. The supplied executor must
    finish using the candidate files before returning so cleanup can remove them safely.
    """

    with tempfile.TemporaryDirectory(prefix="designopt-prepare-release-") as temporary:
        candidate_root = Path(temporary) / "PythonPort"
        copy_workspace_source(python_root, candidate_root)
        source_root = python_root.resolve()
        for path, (_old_text, new_text) in changes.items():
            relative = path.resolve().relative_to(source_root)
            candidate = candidate_root / relative
            candidate.write_text(new_text, encoding="utf-8")
        expected_versions = {
            name: project.version for name, project in discover_projects(candidate_root).items()
        }
        for command in (
            (uv_executable, "lock"),
            (uv_executable, "lock", "--check"),
        ):
            try:
                completed = (subprocess.run if command_executor is None else command_executor)(
                    command,
                    cwd=candidate_root,
                    check=False,
                    capture_output=True,
                    text=True,
                )
            except OSError as error:
                raise RuntimeError(
                    f"Candidate {' '.join(command[1:])} could not start: {error}"
                ) from error
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout).strip()
                raise RuntimeError(
                    f"Candidate {' '.join(command[1:])} failed" + (f": {detail}" if detail else ".")
                )
        _validate_candidate_metadata(candidate_root, expected_versions)
        return (candidate_root / "uv.lock").read_bytes()


def _atomic_write(path: Path, content: bytes) -> None:
    """Replace one file atomically with the supplied bytes.

    Parameters
    ----------
    path : pathlib.Path
        File to replace.
    content : bytes
        Exact bytes to persist.

    Notes
    -----
    Stage the bytes in the target directory before replacing the target file.

    Atomic replacement exposes either the previous file or the complete replacement,
    without a partially written file.
    """

    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _restore_files(originals: dict[Path, bytes | None]) -> None:
    """Restore a release transaction's exact input bytes.

    Parameters
    ----------
    originals : dict of pathlib.Path to bytes or None
        Original file bytes. ``None`` records that the path did not exist.

    Notes
    -----
    Restore existing files from their saved bytes. Remove paths that were absent before
    the
    transaction.

    Rollback restores the original state after a failed set of changes.
    """

    restore_errors: list[OSError] = []
    for path, content in originals.items():
        try:
            if content is None:
                path.unlink(missing_ok=True)
            else:
                _atomic_write(path, content)
        except OSError as error:
            restore_errors.append(error)
    if restore_errors:
        details = "; ".join(str(error) for error in restore_errors)
        raise RuntimeError(f"Release rollback could not restore every file: {details}")


def apply_changes(
    changes: dict[Path, tuple[str, str]],
    python_root: Path,
    lock: bool,
    *,
    candidate_lock: bytes | None = None,
    uv_executable: str = "uv",
    candidate_lock_factory: Callable[[dict[Path, tuple[str, str]], Path, str], bytes] | None = None,
) -> None:
    """Apply validated metadata and lock bytes as one transaction with rollback protection.

    Parameters
    ----------
    changes : dict of pathlib.Path to tuple of str
        Paths mapped to their original and prepared text.
    python_root : pathlib.Path
        Workspace root whose release metadata is updated.
    lock : bool
        Whether to include a regenerated ``uv.lock`` in the transaction.
    candidate_lock : bytes or None, optional
        Already-generated lock bytes from the isolated candidate workspace. When omitted
        and
        ``lock`` is true, this function generates them before starting the real transaction.
    uv_executable : str, optional
        Executable used only when candidate lock bytes were not supplied.
    candidate_lock_factory : callable or None, optional
        Injected isolated lock generator. None selects the built-in generator. Generate
        candidate
        bytes while holding the preparation ownership lock.

    Raises
    ------
    RuntimeError
        If preflight, candidate validation, replacement, or rollback fails.

    Notes
    -----
    Validate planned inputs and candidate bytes before live replacement. If replacement
    fails,
    restore the exact original bytes, including the original lock state.

    A transaction applies planned changes together. Rollback restores the original bytes
    if replacement fails.
    The ownership lock prevents overlapping preparation writers from changing the same
    release inputs.
    """

    if not lock and candidate_lock is not None:
        raise ValueError("candidate_lock cannot be supplied when lock=False")
    ownership_path = python_root / ".release-preparation.lock"
    try:
        ownership = ownership_path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError("Release preparation is already active for this workspace") from error
    try:
        with ownership:
            ownership.write(str(os.getpid()))
            ownership.flush()
            lockfile = python_root / "uv.lock"
            _preflight_writable_targets(changes, lockfile if lock else None)
            plan = _release_plan(changes, python_root)
            if lock and candidate_lock is None:
                generate = candidate_lock_factory or _candidate_lock_bytes
                candidate_lock = generate(changes, python_root, uv_executable)
            plan.validate()
            original_bytes = dict(plan.inputs)
            original_bytes = {
                path: original_bytes[path] for path in (*changes, *((lockfile,) if lock else ()))
            }
            transaction_started = False
            try:
                for path, (_old_text, new_text) in changes.items():
                    transaction_started = True
                    _atomic_write(path, new_text.encode("utf-8"))
                if lock:
                    transaction_started = True
                    assert candidate_lock is not None
                    _atomic_write(lockfile, candidate_lock)
            except BaseException as error:
                if transaction_started:
                    try:
                        _restore_files(original_bytes)
                    except RuntimeError as rollback_error:
                        raise RuntimeError(
                            f"{error}; additionally, rollback failed: {rollback_error}"
                        ) from error
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    raise
                raise RuntimeError(
                    f"{error}; prepared metadata and uv.lock were restored byte-for-byte."
                ) from error
    finally:
        ownership_path.unlink(missing_ok=True)


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser for independent release preparation.

    Returns
    -------
    argparse.ArgumentParser
        Parser describing the release-preparation command.

    Notes
    -----
    Expose distribution (an installable Python project with its own metadata and
    version) and version selection, preview mode, and dependency-lock controls.
    """

    argument_parser = argparse.ArgumentParser(
        description="Prepare one DesignOpt distribution; never upload it.",
    )
    argument_parser.add_argument(
        "distribution", help="PyPI distribution name, e.g. designopt-point"
    )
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
        help="Skip candidate lock validation during a read-only dry run only",
    )
    argument_parser.add_argument(
        "--allow-empty-changelog",
        action="store_true",
        help="Allow a non-development release with an empty Unreleased section",
    )
    return argument_parser


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare one distribution (an installable Python project with its own metadata and
    version) and report the changed release files.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments excluding the executable name. ``None`` reads the process command
        line.

    Returns
    -------
    int
        Zero on success and two for invalid metadata or failed lock generation.

    Notes
    -----
    Report the dependency-lock phase before its blocking work starts. Keep quiet
    helpers usable without console output. Print proposed metadata diffs for a dry run.
    The candidate
    lock and input snapshot (an independent saved state copy) validate the exact bytes
    that will be written.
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
        if arguments.skip_lock and not arguments.dry_run:
            raise ValueError("--skip-lock is permitted only together with --dry-run")
        lock_enabled = not arguments.skip_lock
        uv_executable = _require_executable("uv") if lock_enabled else "uv"
        lockfile = PYTHON_ROOT / "uv.lock" if lock_enabled else None
        _preflight_writable_targets(changes, lockfile)
        if lock_enabled:
            print("Resolving and validating the isolated candidate dependency lock...", flush=True)
        if arguments.dry_run:
            candidate_lock = (
                _candidate_lock_bytes(changes, PYTHON_ROOT, uv_executable) if lock_enabled else None
            )
            evidence_digest = _release_digest(changes, PYTHON_ROOT, candidate_lock)
            print_changes(changes, PYTHON_ROOT)
            if not changes:
                print("No release metadata changes are needed.")
            print(
                "Dry-run evidence: "
                f"sha256={evidence_digest} metadata_files={len(changes)} "
                f"candidate_lock_validated={str(lock_enabled).lower()}"
            )
            return 0
        apply_changes(
            changes,
            PYTHON_ROOT,
            lock=True,
            uv_executable=uv_executable,
        )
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
