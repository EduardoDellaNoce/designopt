"""Run all required DesignOpt Python qualification stages locally and retain their
evidence.

Qualification requires complete stage outcomes, fresh contained outputs, and the exact
publishable archive set.

Qualification means every required local stage and its retained evidence passed the
declared release requirements.
A stage is one named group of commands and checks.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from packaging.version import InvalidVersion, Version

from tooling.distributions import complete_artifact_set
from tooling.paths import contained_path
from tooling.process_scope import ProcessScope, StageProcessOwner
from tooling.repository import repository_identity

PYTHON_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = (
    PYTHON_ROOT / "artifacts" / ("pre-release-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
)
QUALIFICATION_POLICY_VERSION = "5"
RELEASE_QUALIFICATION_MODE = "release"
DIAGNOSTIC_MODE = "diagnostic"
# Reserve path space for dependency dynamic-link libraries (DLLs).
# A 100-character root, observed 114-character library suffix, and 21-character
# session suffix leave 25 characters below the Windows 260-character limit.
WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS = 100
SAFE_STAGE_ENVIRONMENT_KEYS = frozenset(
    {
        "CI",
        "DESIGNOPT_CLEAN_EXPORT_COMMIT",
        "DESIGNOPT_RELEASE_COVERAGE_XML",
        "DESIGNOPT_QUALIFICATION",
        "DESIGNOPT_QUALIFICATION_STORAGE_PARENT",
        "MPLCONFIGDIR",
        "MPLBACKEND",
        "NO_COLOR",
        "PYTHONHASHSEED",
        "PYTHONUTF8",
        "TEMP",
        "TMP",
        "TMPDIR",
        "UV_OFFLINE",
        "VIRTUAL_ENV",
    }
)
UNTRUSTED_STAGE_ENVIRONMENT_KEYS = frozenset(
    {
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "DESIGNOPT_QUALIFICATION_STORAGE_PARENT",
        "UV_ACTIVE",
        "UV_NO_PROJECT",
        "UV_NO_SYNC",
        "UV_PROJECT",
        "UV_PROJECT_ENVIRONMENT",
        "UV_WORKING_DIRECTORY",
    }
)

type _EvidenceFingerprint = tuple[int, int, int, str]

# Require the release metadata files of each Python distribution.
REQUIRED_METADATA_FILES: tuple[str, ...] = (
    "README.md",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "NOTICE",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "SECURITY.md",
)


@dataclass(frozen=True)
class StageResult:
    """Store one stage outcome, process status, retained log, and declared evidence outputs."""

    name: str
    command: tuple[str, ...]
    duration_seconds: float
    return_code: int | None
    error: str | None = None
    stage_id: str = ""
    required: bool = True
    status: str = "passed"
    log_file: str | None = None
    timeout_seconds: int | None = None
    log_tail: tuple[str, ...] = ()
    started_at: str | None = None
    finished_at: str | None = None
    declared_outputs: tuple[str, ...] = ()
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _StageDefinition:
    """Declare one qualification stage, its command, timeout, and required output paths."""

    stage_id: str
    name: str
    command: tuple[str, ...]
    required: bool = True
    timeout_seconds: int = 1_800
    declared_outputs: tuple[str, ...] = ()


class StageExecutor(Protocol):
    """Define a caller-supplied executor for one declared qualification stage.

    An executor is a caller-supplied function or object that runs a stage.
    A Python Protocol specifies its required call interface without requiring inheritance.
    Compatibility through matching signatures is structural typing.
    The qualification coordinator invokes the supplied executor as a callback.
    """

    def __call__(
        self,
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
        declared_outputs: tuple[str, ...] = (),
    ) -> StageResult:
        """Execute a stage and return its process outcome and retained evidence locations."""
        ...


class ExecutionPathError(ValueError):
    """Report execution paths that exceed the Windows compiled-library path budget."""


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local pre-release qualification."""

    parser = argparse.ArgumentParser(
        description="Run the complete DesignOpt Python pre-release gate locally.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help=(
            "Report and coverage directory "
            "(default: a new timestamped PythonPort/artifacts/pre-release-* directory)."
        ),
    )
    parser.add_argument(
        "--environment-root",
        type=Path,
        help=(
            "Short parent directory for a fresh private execution tree "
            "(default: the system temporary directory). Environments and temporary "
            "build/test files are removed after the gate; reports remain under --artifact-root."
        ),
    )
    parser.add_argument(
        "--test-paths",
        nargs="+",
        default=(),
        metavar="PATH",
        help="Restrict the final test stage to these PythonPort-relative paths.",
    )
    parser.add_argument(
        "--skip-stage",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Skip a stage by its printed name. Repeatable. Any skipped stage makes "
            "the report diagnostic rather than release-qualified."
        ),
    )
    parser.add_argument(
        "--fail-on-skips",
        action="store_true",
        help="Fail the test stage if any collected test is skipped.",
    )
    parser.add_argument(
        "--check-metadata",
        action="store_true",
        help=argparse.SUPPRESS,  # Internal entry point used by the metadata stage.
    )
    parser.add_argument("--check-prerequisites", action="store_true", help=argparse.SUPPRESS)
    return parser


@contextmanager
def qualification_storage(
    parent: Path | None = None,
    *,
    windows: bool | None = None,
    source: Mapping[str, str] | None = None,
) -> Iterator[Path]:
    """Create a private execution directory and remove it on every exit path.

    Parameters
    ----------
    parent : pathlib.Path or None, optional
        Parent for an exclusively allocated child directory. ``None`` uses the system temporary
        directory, or the short parent bound by an enclosing qualification process. Keep
        sibling
        execution directories separate.
    windows : bool or None, optional
        Enforce the Windows compiled-library path budget. ``None`` follows the current platform;
        callers may select the policy independently for tests.
    source : mapping of str to str or None, optional
        Environment containing an enclosing qualification's recorded execution-storage path.
        ``None`` reads
        :data:`os.environ` without changing it.

    Yields
    ------
    pathlib.Path
        Absolute private root for Nox environments and transient files. On Windows it
        reserves
        path space for session names, installed compiled libraries, and nested
        artifact-install
        environments.

    Raises
    ------
    ExecutionPathError
        The allocated Windows root exceeds the compiled-library path budget.

    Notes
    -----
    A temporary-directory context guarantees cleanup after success or failure. A short
    Windows
    root reserves space for installed compiled libraries and nested test environments.

    A context manager runs cleanup when its with block ends, including after exceptions.
    Execution storage is temporary; retained evidence is kept for later verification.

    A Nox session runs named commands in an isolated Python environment.
    """
    ambient = os.environ if source is None else source
    if parent is None and ambient.get("DESIGNOPT_QUALIFICATION") == "1":
        inherited = ambient.get("DESIGNOPT_QUALIFICATION_STORAGE_PARENT")
        if inherited:
            parent = Path(inherited)
    if parent is not None:
        parent = parent.resolve()
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="", dir=parent) as folder:
        root = Path(folder).resolve()
        if (os.name == "nt" if windows is None else windows) and (
            len(str(root)) > WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS
        ):
            raise ExecutionPathError(
                "environment-root: Windows execution paths are too long; choose a shorter "
                "--environment-root parent directory. "
                f"Allocated root has {len(str(root))} characters; "
                f"maximum is {WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS}: {root}"
            )
        yield root


def qualification_prerequisite_errors() -> list[str]:
    """Return filesystem-link prerequisite failures, or an empty list when the checks pass.

    On Windows, check directory junctions and hard links. On Portable Operating System
    Interface
    (POSIX) systems, check directory symbolic links. Use temporary paths and remove them
    after
    inspection. Containment tests require these operating-system links, so missing
    support fails
    qualification.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="designopt-link-prerequisite-") as folder:
            root = Path(folder)
            target = root / "target"
            target.mkdir()
            payload = target / "sentinel"
            payload.write_text("controlled", encoding="utf-8")
            link = root / "link"
            if os.name == "nt":
                subprocess.run(
                    [
                        str(Path(os.environ["SYSTEMROOT"]) / "System32" / "cmd.exe"),
                        "/d",
                        "/c",
                        "mklink",
                        "/J",
                        str(link),
                        str(target),
                    ],
                    check=True,
                    capture_output=True,
                )
                hardlink = root / "hardlink"
                os.link(payload, hardlink)
                if not hardlink.samefile(payload) or hardlink.stat().st_nlink < 2:
                    return ["filesystem-link-prerequisite: hardlink identity was not preserved"]
            else:
                link.symlink_to(target, target_is_directory=True)
            if (link / "sentinel").read_text(encoding="utf-8") != "controlled":
                return ["filesystem-link-prerequisite: directory link did not resolve its payload"]
    except (OSError, subprocess.SubprocessError) as error:
        guidance = (
            "Use a local filesystem that supports directory junctions and hardlinks."
            if os.name == "nt"
            else "Use a filesystem that supports directory symbolic links."
        )
        return [f"filesystem-link-prerequisite: {error}; {guidance}"]
    return []


def release_metadata_errors(python_root: Path) -> list[str]:
    """Return every tracked release-metadata inconsistency, or an empty list.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the PythonPort workspace.

    Returns
    -------
    list of str
        Descriptions of invalid versions, inconsistent distribution-local metadata, or
        missing
        files. Each distribution (an installable Python project with its own metadata and version)
        can use an independent version. ``CITATION.cff`` follows the
        metadata-only ``designopt`` umbrella (the metadata-only project that selects component
        dependencies) version.

    Notes
    -----
    Validate canonical version spelling and each distribution changelog. Compare the
    whole-family citation with the umbrella metadata rather than forcing component
    versions to
    match.
    """

    errors: list[str] = []

    def _toml_project(path: Path) -> tuple[str, str] | None:
        """Return the project name and version from its metadata file.

        If either field cannot be read as text, return None.
        """

        try:
            project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
            name = project["name"]
            version = project["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return None
        if not isinstance(name, str) or not isinstance(version, str):
            return None
        return name, version

    def _validate_version(label: str, version: str) -> None:
        """Append an error when a version is invalid or has noncanonical spelling.

        Use Python Enhancement Proposal (PEP) 440 parsing to determine the canonical
        version.
        """

        try:
            canonical = str(Version(version))
        except InvalidVersion:
            errors.append(f"{label} version {version!r} is not valid PEP 440.")
            return
        if canonical != version:
            errors.append(
                f"{label} version {version!r} is not canonical PEP 440; use {canonical!r}."
            )

    root_pyproject = python_root / "pyproject.toml"
    root_project = _toml_project(root_pyproject)
    if root_project is None:
        return [f"Could not read a [project] name and version from {root_pyproject}."]
    _root_name, root_version = root_project
    _validate_version("root pyproject.toml", root_version)

    package_pyprojects = [
        python_root / "pyproject.toml",
        *sorted(python_root.glob("packages/*/pyproject.toml")),
        *sorted(python_root.glob("apps/*/pyproject.toml")),
    ]
    project_versions: dict[str, str] = {}
    for pyproject in package_pyprojects:
        relative = pyproject.relative_to(python_root)
        project = _toml_project(pyproject)
        if project is None:
            errors.append(f"Could not read a [project] name and version from {relative}.")
            continue
        name, version = project
        if name in project_versions:
            errors.append(f"Publishable distribution name {name!r} is duplicated.")
        project_versions[name] = version
        _validate_version(str(relative), version)

        changelog_file = pyproject.parent / "CHANGELOG.md"
        if not changelog_file.is_file():
            errors.append(
                f"Distribution changelog is missing: {changelog_file.relative_to(python_root)}"
            )
            continue
        changelog_text = changelog_file.read_text(encoding="utf-8")
        changelog_match = re.search(r"(?m)^##\s+(\S+)", changelog_text)
        if changelog_match is None:
            errors.append(f"{changelog_file.relative_to(python_root)} has no '##' heading.")
        elif changelog_match.group(1) != "Unreleased":
            errors.append(
                f"{changelog_file.relative_to(python_root)} must begin with '## Unreleased'."
            )

    citation_file = python_root / "CITATION.cff"
    if citation_file.is_file():
        citation_text = citation_file.read_text(encoding="utf-8")
        citation_match = re.search(r'(?m)^version:\s*"([^"]+)"', citation_text)
        if citation_match is None:
            errors.append(f"{citation_file.name} has no 'version: \"...\"' entry.")
        library_version = project_versions.get("designopt")
        if library_version is None:
            errors.append("The publishable designopt library distribution is missing.")
        elif citation_match is not None and citation_match.group(1) != library_version:
            errors.append(
                f"CITATION.cff version {citation_match.group(1)!r} does not match "
                f"the designopt library version {library_version!r}."
            )

    changelog_file = python_root / "CHANGELOG.md"
    if changelog_file.is_file():
        changelog_text = changelog_file.read_text(encoding="utf-8")
        changelog_match = re.search(r"(?m)^##\s+(\S+)", changelog_text)
        if changelog_match is None:
            errors.append(f"{changelog_file.name} has no '##' heading.")
        elif changelog_match.group(1) != "Unreleased":
            errors.append("The workspace CHANGELOG.md must begin with '## Unreleased'.")

    for name in REQUIRED_METADATA_FILES:
        if not (python_root / name).is_file():
            errors.append(f"Required release metadata file is missing: {name}")

    return errors


def _run_metadata_check(python_root: Path) -> int:
    """Print release-metadata errors and return whether the metadata stage passes."""

    errors = release_metadata_errors(python_root)
    for error in errors:
        print(f"FAIL {error}", file=sys.stderr)
    if errors:
        return 1
    print("Release metadata is consistent.")
    return 0


def _console_script(name: str) -> str:
    """Return the console-script path beside the active Python interpreter.

    Use the platform-specific Scripts or bin directory.
    """

    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    return str(candidate) if candidate.is_file() else name


def locked_environment_command() -> tuple[str, ...]:
    """Return the command that checks the active environment against the dependency lock (a
    file recording selected dependency versions).

    The read-only uv sync --check command rejects stale metadata or an unsynchronized
    environment. Explicit project and active-environment selections prevent inherited uv
    settings from redirecting this check.
    """

    return (
        _console_script("uv"),
        "sync",
        "--project",
        str(PYTHON_ROOT),
        "--locked",
        "--check",
        "--active",
        "--all-packages",
        "--group",
        "dev",
        "--group",
        "docs",
    )


def qualification_environment(
    artifact_root: Path,
    source: Mapping[str, str] | None = None,
    *,
    environment_root: Path | None = None,
) -> dict[str, str]:
    """Return a subprocess (a separate process started by this program) environment bound to
    the active Python environment.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Root receiving private caches and release evidence.
    source : mapping of str to str or None, optional
        Ambient environment to copy. ``None`` uses :data:`os.environ`.
    environment_root : pathlib.Path or None, optional
        Private execution storage for temporary files and plotting caches. Bind its
        parent for
        nested qualification after removing inherited storage redirection. ``None`` retains the
        standalone environment helper's cache defaults without propagating an ambient
        binding.

    Returns
    -------
    dict of str to str
        Subprocess environment whose virtual-environment identity matches :data:`sys.prefix`.
        Remove inherited project and interpreter redirection settings.

    Notes
    -----
    Make a shallow copy of the input mapping, then set private cache paths and qualification
    settings.
    A shallow copy creates a new mapping while retaining references to its values.
    Environment values are strings, so these assignments leave the caller's mapping unchanged.
    A cache retains downloaded or generated files for later reuse.
    """

    environment = dict(os.environ if source is None else source)
    for key in UNTRUSTED_STAGE_ENVIRONMENT_KEYS:
        environment.pop(key, None)
    environment["VIRTUAL_ENV"] = str(Path(sys.prefix).resolve())
    environment["PYTHONNOUSERSITE"] = "1"
    environment["DESIGNOPT_QUALIFICATION"] = "1"
    environment.setdefault("UV_CACHE_DIR", str(Path(tempfile.gettempdir()) / "designopt-uv-cache"))
    environment.setdefault("PIP_CACHE_DIR", str(artifact_root / ".pip-cache"))
    environment.setdefault("MPLCONFIGDIR", str(artifact_root / ".mplconfig"))
    if environment_root is not None:
        temporary = environment_root / "t"
        temporary.mkdir(parents=True, exist_ok=True)
        for key in ("TMPDIR", "TEMP", "TMP"):
            environment[key] = str(temporary)
        environment["MPLCONFIGDIR"] = str(environment_root / "m")
        environment["PIP_CACHE_DIR"] = str(environment_root / "p")
        environment["DESIGNOPT_QUALIFICATION_STORAGE_PARENT"] = str(environment_root.parent)
    environment.setdefault("MPLBACKEND", "Agg")
    environment["DESIGNOPT_ARTIFACT_DIR"] = str(artifact_root / "distributions")
    environment["DESIGNOPT_RELEASE_COVERAGE_XML"] = str(
        artifact_root / "release-tools-coverage.xml"
    )
    return environment


def _safe_stage_environment(environment: dict[str, str]) -> dict[str, str]:
    """Return allowed non-secret environment fields for the evidence report.

    An explicit key selection prevents unrelated environment values from entering
    retained
    evidence.
    """

    return {
        key: environment[key] for key in sorted(SAFE_STAGE_ENVIRONMENT_KEYS) if key in environment
    }


def run_stage(
    name: str,
    command: tuple[str, ...],
    environment: dict[str, str],
    *,
    timeout_seconds: int,
    log_file: Path,
    declared_outputs: tuple[str, ...] = (),
    process_owner: StageProcessOwner | None = None,
) -> StageResult:
    """Run one stage with a timeout and retain its complete log and final lines.

    Own the worker process group so a timeout or cancellation also removes child
    processes.
    """

    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    started_at = _timestamp()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    owner = ProcessScope(PYTHON_ROOT) if process_owner is None else process_owner
    try:
        with log_file.open("w", encoding="utf-8", errors="replace") as log_stream:
            process = owner.start(command, environment, log_stream)
            try:
                return_code = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                owner.terminate(process)
                raise
            except BaseException:
                owner.terminate(process)
                raise
            abandoned = owner.finish(process)
        error = None
        if abandoned:
            return_code = 125
            error = "stage left active descendants after its parent exited"
        status = "passed" if return_code == 0 else "failed"
    except subprocess.TimeoutExpired:
        return_code = 124
        error = f"stage exceeded its {timeout_seconds}-second timeout"
        status = "timed_out"
        print(error, file=sys.stderr, flush=True)
    except OSError as exception:
        return_code = 127
        error = str(exception)
        status = "failed"
        print(error, file=sys.stderr, flush=True)
    log_tail = () if status == "passed" else _read_log_tail(log_file)
    if log_tail:
        print("--- log tail ---", file=sys.stderr, flush=True)
        print("\n".join(log_tail), file=sys.stderr, flush=True)
    finished_at = _timestamp()
    return StageResult(
        name=name,
        command=command,
        duration_seconds=round(time.perf_counter() - started, 3),
        return_code=return_code,
        error=error,
        status=status,
        log_file=str(log_file),
        timeout_seconds=timeout_seconds,
        log_tail=log_tail,
        started_at=started_at,
        finished_at=finished_at,
        declared_outputs=declared_outputs,
        environment=_safe_stage_environment(environment),
    )


def _read_log_tail(log_file: Path, maximum_lines: int = 20) -> tuple[str, ...]:
    """Return the final nonempty lines of the retained stage log.

    Keep the report summary small while preserving the complete log separately.
    """

    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    return tuple(lines[-maximum_lines:])


def _timestamp() -> str:
    """Return a timezone-aware local timestamp for the report.

    Include the local offset so evidence identifies an absolute time.
    """

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    """Return the file digest (a hash calculated from content for integrity comparisons) from
    the 256-bit Secure Hash Algorithm (SHA-256).

    Hash bounded blocks so large evidence files do not require complete in-memory
    copies.
    """

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_json(path: Path, payload: object) -> None:
    """Replace the report after writing the complete JavaScript Object Notation (JSON)
    document.

    Convert the payload into JSON file bytes; this conversion is serialization.
    Flush staged bytes before replacing the destination in the same directory.
    Atomic replacement makes the complete new document visible in one filesystem operation.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = stream.name
            json.dump(payload, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _repository_identity() -> dict[str, str | bool | None]:
    """Return the source commit and scoped dirty (containing uncommitted source changes) state.

    Use the owning Git repository without changing or relying on global safe.directory
    settings.
    """

    return repository_identity(PYTHON_ROOT)


def _tool_versions() -> dict[str, str | None]:
    """Return installed qualification-tool and numerical-dependency versions.

    Record unavailable metadata explicitly so the report preserves the environment
    evidence.
    """

    result: dict[str, str | None] = {}
    for distribution in (
        "hatchling",
        "mypy",
        "nox",
        "numpy",
        "pytest",
        "ruff",
        "scikit-learn",
        "scipy",
        "uv",
    ):
        try:
            result[distribution] = version(distribution)
        except PackageNotFoundError:
            result[distribution] = None
    return result


def _write_sbom(sbom_file: Path) -> None:
    """Write a CycloneDX software bill of materials (SBOM) from the checked uv dependency lock
    (a file recording selected dependency versions).

    Use deterministic (reproducible for the same inputs) dependency records so retained
    evidence identifies the qualified
    dependency set.

    A software bill of materials lists dependency names and versions. CycloneDX defines
    its structured inventory format.
    """

    lock_file = PYTHON_ROOT / "uv.lock"
    lock_data = tomllib.loads(lock_file.read_text(encoding="utf-8"))
    lock_digest = _sha256(lock_file)
    serial = (
        f"{lock_digest[:8]}-{lock_digest[8:12]}-{lock_digest[12:16]}-"
        f"{lock_digest[16:20]}-{lock_digest[20:32]}"
    )
    components: list[dict[str, str]] = []
    for package in lock_data.get("package", []):
        if not isinstance(package, dict):
            continue
        name = package.get("name")
        version = package.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            continue
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:pypi/{name}@{version}",
            }
        )
    payload = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "metadata": {
            "component": {"type": "application", "name": "designopt-workspace"},
            "properties": [
                {"name": "designopt:uv-lock-sha256", "value": lock_digest},
            ],
        },
        "components": sorted(components, key=lambda item: (item["name"], item["version"])),
    }
    sbom_file.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(sbom_file, payload)


def _write_provenance(
    provenance_file: Path,
    *,
    repository: dict[str, str | bool | None],
    stages: Sequence[StageResult],
    artifacts: Sequence[dict[str, str | int]],
    finished_at: str | None,
) -> None:
    """Write a provenance statement linking source, invocation, report, and retained archives.

    Content digests bind the statement to the exact qualified evidence bytes.

    Provenance records which source and command produced the release files. Content
    hashes link that record to the retained bytes.
    """

    payload = {
        "_type": "https://in-toto.io/Statement/v1",
        "predicateType": "https://slsa.dev/provenance/v1",
        "subject": [
            {"name": str(item["file"]), "digest": {"sha256": str(item["sha256"])}}
            for item in artifacts
        ],
        "predicate": {
            "buildDefinition": {
                "buildType": "https://designopt.dev/local-qualification/v1",
                "externalParameters": {
                    "policyVersion": QUALIFICATION_POLICY_VERSION,
                    "stages": [
                        {
                            "id": stage.stage_id,
                            "command": list(stage.command),
                            "status": stage.status,
                            "startedOn": stage.started_at,
                            "finishedOn": stage.finished_at,
                            "declaredOutputs": list(stage.declared_outputs),
                        }
                        for stage in stages
                    ],
                },
                "resolvedDependencies": [
                    {
                        "uri": "git+local",
                        "digest": {"gitCommit": repository.get("commit")},
                    },
                    {
                        "uri": "uv.lock",
                        "digest": {"sha256": _sha256(PYTHON_ROOT / "uv.lock")},
                    },
                ],
            },
            "runDetails": {
                "builder": {"id": "designopt-local-pre-release"},
                "metadata": {
                    "finishedOn": finished_at,
                    "sourceDirty": repository.get("dirty"),
                    "qualificationPolicyVersion": QUALIFICATION_POLICY_VERSION,
                },
            },
        },
    }
    _atomic_json(provenance_file, payload)


def _stage_evidence_declarations(stage: StageResult) -> tuple[str, ...]:
    """Return declared log and output paths for a stage.

    Anchor each log declaration to its retained path before checking containment.
    """
    log = (str(Path(stage.log_file).absolute()),) if stage.log_file is not None else ()
    return (*log, *stage.declared_outputs)


@dataclass(frozen=True)
class _EvidenceSnapshot:
    """Store one contained evidence inventory for freshness checks and final reporting."""

    files: dict[str, _EvidenceFingerprint]
    matches: dict[str, tuple[str, ...] | None]

    def inventory(self, *, artifacts: bool = False) -> list[dict[str, str | int]]:
        """Return retained-file or distribution (an installable Python project with its own
        metadata and version) records from captured evidence.

        Reuse the captured content fingerprints rather than reading each file again.
        Retaining computed values for reuse is caching. Each fingerprint stores the file's
        size, filesystem timestamps, and content hash.
        """
        return [
            {
                "file": name.removeprefix("distributions/") if artifacts else name,
                "sha256": fingerprint[3],
                "size": fingerprint[0],
            }
            for name, fingerprint in sorted(self.files.items())
            if name.startswith("distributions/") == artifacts
        ]

    def fresh_files(
        self, stages: Sequence[StageResult], baseline: Mapping[str, _EvidenceFingerprint]
    ) -> list[str]:
        """Return required files that are new or changed since the initial snapshot (an independent
        saved state copy).

        Compare captured fingerprints so unchanged files cannot satisfy this run
        evidence
        requirements.
        """
        return sorted(
            {
                name
                for stage in stages
                if stage.required
                for declared in _stage_evidence_declarations(stage)
                for name in self.matches.get(declared) or ()
                if self.files[name] != baseline.get(name)
            }
        )

    def is_complete(
        self, stages: Sequence[StageResult], baseline: Mapping[str, _EvidenceFingerprint]
    ) -> bool:
        """Return whether a stage has a contained log and all required fresh outputs.

        Check the declared stage requirements before accepting retained evidence.
        """
        for stage in stages:
            if not stage.required:
                continue
            expected_log = f"logs/{stage.stage_id}.log"
            expected_outputs = (
                expected_log,
                *REQUIRED_STAGE_PRIMARY_OUTPUTS.get(stage.stage_id, ()),
            )
            if (
                stage.log_file is None
                or stage.stage_id not in REQUIRED_STAGE_PRIMARY_OUTPUTS
                or stage.declared_outputs != expected_outputs
            ):
                return False
            declarations = _stage_evidence_declarations(stage)
            log_matches = self.matches.get(declarations[0])
            if not log_matches or log_matches != self.matches.get(expected_log):
                return False
            for declared in declarations:
                names = self.matches.get(declared)
                if not names or any(self.files[name] == baseline.get(name) for name in names):
                    return False
        return True


def _capture_evidence(report_root: Path, stages: Sequence[StageResult]) -> _EvidenceSnapshot:
    """Resolve evidence declarations and capture each contained file fingerprint once.

    A missing declaration has no matches. An escaping or unreadable declaration has
    invalid
    matches. This distinction prevents a required glob from passing when an unsafe
    matching file
    is hidden.

    A fingerprint combines the file's content hash and recorded properties for
    comparison.
    A glob is a path pattern with wildcards that can match several files.
    """
    root = report_root.resolve()
    files: dict[str, _EvidenceFingerprint] = {}
    matches: dict[str, tuple[str, ...] | None] = {}
    declarations = {item for stage in stages for item in _stage_evidence_declarations(stage)}
    for declared in sorted(declarations):
        names: set[str] = set()
        try:
            candidates = (
                tuple(path for path in root.glob(declared) if path.is_file())
                if not Path(declared).is_absolute()
                and any(character in declared for character in "*?[")
                else (root / declared,)
            )
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                path = contained_path(root, candidate, require_file=True)
                name = path.relative_to(root).as_posix()
                if name not in files:
                    metadata = path.stat()
                    files[name] = (
                        metadata.st_size,
                        metadata.st_mtime_ns,
                        metadata.st_ctime_ns,
                        _sha256(path),
                    )
                names.add(name)
            matches[declared] = tuple(sorted(names))
        except (OSError, RuntimeError, ValueError):
            matches[declared] = None
    return _EvidenceSnapshot(files, matches)


def retained_evidence_inventory(
    report_root: Path, stages: Sequence[StageResult]
) -> list[dict[str, str | int]]:
    """Return content hashes and sizes for contained logs and declared primary outputs.

    Capture paths through the shared containment checks before recording their bytes.
    """
    return _capture_evidence(report_root, stages).inventory()


def evidence_snapshot(
    report_root: Path, stages: Sequence[StageResult]
) -> dict[str, _EvidenceFingerprint]:
    """Capture declared evidence fingerprints before qualification starts.

    Later freshness checks compare this baseline (the saved state before the current
    run) with the stage outputs.
    """
    return _capture_evidence(report_root, stages).files


def required_evidence_is_complete(
    report_root: Path,
    stages: Sequence[StageResult],
    evidence_baseline: Mapping[str, _EvidenceFingerprint],
) -> bool:
    """Return whether each required output is contained and fresh for the current run.

    Use the declared stage requirements and initial fingerprints to reject stale
    evidence.
    """
    return _capture_evidence(report_root, stages).is_complete(stages, evidence_baseline)


def write_report(
    report_file: Path,
    *,
    started_at: str,
    finished_at: str | None,
    mode: str,
    stages: Sequence[StageResult],
    evidence_baseline: Mapping[str, _EvidenceFingerprint],
    initial_source: Mapping[str, str | bool | None] | None = None,
    source_drifted: bool = False,
) -> None:
    """Write stage outcomes and retained evidence, then derive qualification from the complete
    declared stage list.

    Accept a release only when required stages and their declared evidence satisfy the
    qualification interface rules.
    """

    if finished_at is None:
        # Progress alone does not qualify the release.
        # At transaction completion, hash archives and finalize the software bill
        # of materials (SBOM) and provenance evidence.
        _atomic_json(
            report_file,
            {
                "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
                "mode": mode,
                "started_at": started_at,
                "finished_at": None,
                "passed": False,
                "release_qualified": False,
                "diagnostic_succeeded": False,
                "environment": {
                    "initial_source": initial_source,
                    "source_unchanged": not source_drifted,
                },
                "stages": [
                    {
                        **asdict(stage),
                        "log_file": f"logs/{stage.stage_id}.log" if stage.log_file else None,
                    }
                    for stage in stages
                ],
                "evidence": {"finalized": False},
            },
        )
        return

    try:
        _finalize_report(
            report_file,
            started_at=started_at,
            finished_at=finished_at,
            mode=mode,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source=initial_source,
            source_drifted=source_drifted,
        )
    except BaseException as exception:
        _write_terminal_failure(report_file, started_at, mode, stages, exception)
        raise


def _write_terminal_failure(
    report_file: Path,
    started_at: str,
    mode: str,
    stages: Sequence[StageResult],
    exception: BaseException,
) -> None:
    """Write terminal failure evidence without requiring dependency inventories.

    This fallback preserves the failure when inventory or software bill of materials
    (SBOM)
    generation cannot complete.
    """
    previous: dict[str, object] = {}
    if report_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            previous = json.loads(report_file.read_text(encoding="utf-8"))
    _atomic_json(
        report_file,
        {
            "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
            "mode": mode,
            "started_at": started_at,
            "finished_at": _timestamp(),
            "passed": False,
            "release_qualified": False,
            "diagnostic_succeeded": False,
            "terminal_failure": {
                "status": "cancelled"
                if isinstance(exception, KeyboardInterrupt)
                else "infrastructure_failed",
                "type": type(exception).__name__,
                "error": str(exception),
            },
            "stages": [asdict(stage) for stage in stages] if stages else previous.get("stages", []),
            "evidence": {"finalized": False},
        },
    )


def _finalize_report(
    report_file: Path,
    *,
    started_at: str,
    finished_at: str,
    mode: str,
    stages: Sequence[StageResult],
    evidence_baseline: Mapping[str, _EvidenceFingerprint],
    initial_source: Mapping[str, str | bool | None] | None,
    source_drifted: bool,
) -> None:
    """Write final qualification evidence after normal stage completion.

    Delay archive hashing and provenance (a record linking source, inputs, and generated
    results) generation until the transaction reaches its final
    state.
    """
    snapshot = _capture_evidence(report_file.parent, stages)
    artifacts = snapshot.inventory(artifacts=True)
    repository = _repository_identity()
    current_lock = _sha256(PYTHON_ROOT / "uv.lock")
    current_source = {**repository, "uv_lock_sha256": current_lock}
    source_unchanged = initial_source is not None and dict(initial_source) == current_source
    sbom_file = report_file.parent / "qualification-sbom.cdx.json"
    provenance_file = report_file.parent / "qualification-provenance.intoto.json"
    _write_sbom(sbom_file)
    retained_evidence = snapshot.inventory()
    fresh_required_files = snapshot.fresh_files(stages, evidence_baseline)
    required_evidence_is_fresh = snapshot.is_complete(stages, evidence_baseline)
    release_qualified = (
        is_release_qualified(mode, stages, artifacts)
        and repository.get("commit") is not None
        and repository.get("dirty") is False
        and required_evidence_is_fresh
        and source_unchanged
        and not source_drifted
        and finished_at is not None
    )
    diagnostic_succeeded = bool(
        stages
        and all(stage.status in {"passed", "skipped"} for stage in stages)
        and any(stage.status == "passed" for stage in stages)
    )
    _write_provenance(
        provenance_file,
        repository=repository,
        stages=stages,
        artifacts=artifacts,
        finished_at=finished_at,
    )

    payload = {
        "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
        "mode": mode,
        "started_at": started_at,
        "finished_at": finished_at,
        "passed": release_qualified,
        "release_qualified": release_qualified,
        "diagnostic_succeeded": diagnostic_succeeded,
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "workspace": str(PYTHON_ROOT),
            "source": repository,
            "uv_lock_sha256": current_lock,
            "initial_source": initial_source,
            "source_unchanged": source_unchanged and not source_drifted,
            "tools": _tool_versions(),
        },
        "stages": [
            {**asdict(stage), "log_file": f"logs/{stage.stage_id}.log" if stage.log_file else None}
            for stage in stages
        ],
        "artifacts": artifacts,
        "evidence": {
            "sbom": {
                "file": sbom_file.name,
                "sha256": _sha256(sbom_file),
                "size": sbom_file.stat().st_size,
            },
            "provenance": {
                "file": provenance_file.name,
                "sha256": _sha256(provenance_file),
                "size": provenance_file.stat().st_size,
            },
            "retained_files": retained_evidence,
            "qualification_transaction": {
                "all_required_outputs_fresh": required_evidence_is_fresh,
                "baseline_file_count": len(evidence_baseline),
                "fresh_files": fresh_required_files,
            },
            "review_attestation": "required outside this unsigned local statement",
        },
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(report_file, payload)


def _nox_command(nox_environment_root: Path, session: str) -> tuple[str, ...]:
    """Return the argument vector for one isolated Nox session.

    Bind the session to this qualification run execution storage.

    A Nox session runs named commands in an isolated Python environment.
    """

    return (
        sys.executable,
        "-m",
        "nox",
        "--envdir",
        str(nox_environment_root),
        "-s",
        session,
    )


def is_release_qualified(
    mode: str,
    stages: Sequence[StageResult],
    artifacts: Sequence[dict[str, str | int]],
) -> bool:
    """Return whether every required stage passed with the exact publishable archive set.

    Check complete outcomes and evidence rather than relying on a single overall success
    flag.
    """

    required_stages = tuple(stage for stage in stages if stage.required)
    if (
        mode != RELEASE_QUALIFICATION_MODE
        or tuple(stage.stage_id for stage in required_stages) != REQUIRED_STAGE_IDS
    ):
        return False
    if any(
        stage.status != "passed" or stage.return_code != 0 or stage.error is not None
        for stage in required_stages
    ):
        return False
    return complete_artifact_set(str(artifact["file"]) for artifact in artifacts)


def stage_commands(
    artifact_root: Path,
    *,
    environment_root: Path | None = None,
    test_paths: Sequence[str] = (),
    fail_on_skips: bool = True,
) -> tuple[_StageDefinition, ...]:
    """Return the ordered stage definitions for local continuous integration (CI)
    qualification.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Directory receiving retained reports and release evidence.
    environment_root : pathlib.Path or None, optional
        Private execution directory containing isolated Nox environments. ``None`` uses
        ``artifact_root / '.nox'`` for stage inspection. During execution, the qualification
        runner supplies a private short directory.
    test_paths : sequence of str, optional
        PythonPort-relative paths restricting the final test stage. An empty sequence
        (the
        default) runs the complete workspace suite.
    fail_on_skips : bool, optional
        Forward ``--fail-on-skips`` to the final test stage.

    Notes
    -----
    Construct stage definitions without running subprocesses or creating files. The
    executed
    stage definitions also determine reporting and publication requirements.

    A Nox session runs named commands in an isolated Python environment.
    """

    nox_environment_root = artifact_root / ".nox" if environment_root is None else environment_root
    test_command = (
        sys.executable,
        str(PYTHON_ROOT / "run_all_tests.py"),
        *test_paths,
        "--junit-file",
        str(artifact_root / "test-results.xml"),
        "--coverage",
        "--coverage-html",
        str(artifact_root / "coverage"),
        "--coverage-xml",
        str(artifact_root / "coverage.xml"),
        *(("--fail-on-skips",) if fail_on_skips else ()),
    )
    return (
        _StageDefinition(
            "metadata",
            "Release metadata consistency",
            (sys.executable, str(PYTHON_ROOT / "run_pre_release_checks.py"), "--check-metadata"),
            timeout_seconds=120,
        ),
        _StageDefinition(
            "lock",
            "Locked qualification environment",
            locked_environment_command(),
            timeout_seconds=120,
        ),
        _StageDefinition(
            "prerequisites",
            "Strict filesystem containment prerequisites",
            (
                sys.executable,
                str(PYTHON_ROOT / "run_pre_release_checks.py"),
                "--check-prerequisites",
            ),
            timeout_seconds=120,
        ),
        _StageDefinition(
            "ruff-check",
            "Ruff source checks",
            (sys.executable, "-m", "ruff", "check", "."),
            timeout_seconds=300,
        ),
        _StageDefinition(
            "ruff-format",
            "Ruff format check",
            (sys.executable, "-m", "ruff", "format", "--check", "."),
            timeout_seconds=300,
        ),
        _StageDefinition(
            "mypy",
            "Strict type checks",
            (sys.executable, "-m", "mypy"),
            timeout_seconds=900,
        ),
        _StageDefinition(
            "import-contracts",
            "Package dependency contracts",
            (_console_script("lint-imports"),),
            timeout_seconds=300,
        ),
        _StageDefinition(
            "repository-policy",
            "Python documentation, metadata, license, and owner policy",
            (
                sys.executable,
                "-m",
                "policy.repository_policy",
            ),
            timeout_seconds=600,
        ),
        _StageDefinition(
            "release-tool-coverage",
            "Release tooling branch coverage",
            _nox_command(nox_environment_root, "release_tools"),
            timeout_seconds=900,
            declared_outputs=("release-tools-coverage.xml",),
        ),
        _StageDefinition(
            "security",
            "Source and dependency security",
            _nox_command(nox_environment_root, "security"),
            timeout_seconds=900,
        ),
        _StageDefinition(
            "docs",
            "Strict documentation build",
            _nox_command(nox_environment_root, "docs"),
            timeout_seconds=900,
        ),
        _StageDefinition(
            "base-install",
            "Base library optional-dependency boundary",
            _nox_command(nox_environment_root, "base_install"),
            timeout_seconds=900,
        ),
        _StageDefinition(
            "isolated-tests",
            "Isolated distribution tests",
            _nox_command(nox_environment_root, "isolated"),
            timeout_seconds=1_800,
        ),
        _StageDefinition(
            "python-matrix",
            "Supported CPython matrix",
            (
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                str(nox_environment_root),
                "-s",
                "matrix-3.12",
                "matrix-3.13",
                "matrix-3.14",
            ),
            timeout_seconds=5_400,
        ),
        _StageDefinition(
            "dependency-range",
            "Minimum and latest compatible dependencies",
            (
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                str(nox_environment_root),
                "-s",
                "dependencies-minimum",
                "dependencies-latest",
            ),
            timeout_seconds=3_600,
        ),
        _StageDefinition(
            "integration",
            "Slow integration behavior",
            (
                sys.executable,
                str(PYTHON_ROOT / "run_all_tests.py"),
                "--markers",
                "slow",
                "--fail-on-skips",
                "--junit-file",
                str(artifact_root / "integration-results.xml"),
            ),
            timeout_seconds=3600,
            declared_outputs=("integration-results.xml",),
        ),
        _StageDefinition(
            "performance-budgets",
            "Algorithmic performance budgets",
            (
                sys.executable,
                str(PYTHON_ROOT / "run_performance_checks.py"),
                "--output-dir",
                str(artifact_root / "performance"),
            ),
            timeout_seconds=300,
            declared_outputs=("performance/performance.html", "performance/performance.json"),
        ),
        _StageDefinition(
            "artifacts",
            "Wheel and sdist installed behavior",
            _nox_command(nox_environment_root, "package"),
            timeout_seconds=1_800,
            declared_outputs=("distributions/*.whl", "distributions/*.tar.gz"),
        ),
        _StageDefinition(
            "tests-coverage",
            "Complete tests and branch coverage",
            test_command,
            timeout_seconds=3_600,
            declared_outputs=("coverage.xml", "test-results.xml"),
        ),
    )


# Executed stage definitions determine reporting and publication requirements.
# Constructing definitions starts no processes and creates no files.
_RELEASE_SPEC = stage_commands(DEFAULT_ARTIFACT_ROOT)
REQUIRED_STAGE_IDS = tuple(stage.stage_id for stage in _RELEASE_SPEC if stage.required)
REQUIRED_STAGE_PRIMARY_OUTPUTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {stage.stage_id: stage.declared_outputs for stage in _RELEASE_SPEC if stage.required}
)


def main(argv: Sequence[str] | None = None, *, stage_executor: StageExecutor | None = None) -> int:
    """Run every pre-release stage locally and save a machine-readable report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads arguments from
        :data:`sys.argv`.

    Returns
    -------
    int
        Zero after all stages pass. On failure, the first failing stage's process status
        is
        returned after the partial report is saved.

    Notes
    -----
    Run the same declared stage sequence used to determine release qualification. Save
    partial
    evidence before returning a failure status.
    """

    options = _parser().parse_args(argv)
    if options.check_metadata:
        return _run_metadata_check(PYTHON_ROOT)
    if options.check_prerequisites:
        errors = qualification_prerequisite_errors()
        for error in errors:
            print(error, file=sys.stderr)
        return int(bool(errors))

    artifact_root = options.artifact_root.resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    lock_file = artifact_root / ".qualification.lock"
    try:
        lock = lock_file.open("x", encoding="utf-8")
    except FileExistsError:
        print(
            f"Artifact root is in use; choose a fresh directory: {artifact_root}", file=sys.stderr
        )
        return 2
    try:
        with lock:
            lock.write(str(os.getpid()))
            lock.flush()
            existing = artifact_root / "pre-release-report.json"
            if existing.is_file():
                previous = json.loads(existing.read_text(encoding="utf-8"))
                if previous.get("finished_at") is not None:
                    print(
                        "Completed evidence is immutable; choose a fresh directory: "
                        f"{artifact_root}",
                        file=sys.stderr,
                    )
                    return 2
            try:
                with qualification_storage(options.environment_root) as environment_root:
                    return _execute_gate(
                        options,
                        environment_root=environment_root,
                        stage_executor=stage_executor,
                    )
            except ExecutionPathError as error:
                _write_terminal_failure(existing, _timestamp(), DIAGNOSTIC_MODE, (), error)
                print(error, file=sys.stderr)
                return 2
            except BaseException as error:
                previous = (
                    json.loads(existing.read_text(encoding="utf-8")) if existing.is_file() else {}
                )
                if previous.get("finished_at") is None:
                    _write_terminal_failure(
                        existing,
                        str(previous.get("started_at") or _timestamp()),
                        str(previous.get("mode") or DIAGNOSTIC_MODE),
                        (),
                        error,
                    )
                raise
    finally:
        lock_file.unlink(missing_ok=True)


def _execute_gate(
    options: argparse.Namespace,
    *,
    environment_root: Path,
    stage_executor: StageExecutor | None = None,
) -> int:
    """Run one qualification transaction with exclusive ownership of its evidence directory.

    Retain stage progress, then finalize evidence or write a terminal failure report
    before
    releasing ownership.
    """

    execute = run_stage if stage_executor is None else stage_executor
    artifact_root = options.artifact_root.resolve()
    report_file = artifact_root / "pre-release-report.json"
    stage_environment = qualification_environment(artifact_root, environment_root=environment_root)
    initial_repository = _repository_identity()
    initial_source = {**initial_repository, "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock")}
    source_drifted = False
    if (
        isinstance(initial_repository.get("commit"), str)
        and initial_repository.get("dirty") is False
    ):
        stage_environment["DESIGNOPT_CLEAN_EXPORT_COMMIT"] = str(initial_repository["commit"])
    started_at = _timestamp()
    skipped_stage_names = set(options.skip_stage)

    print("=== DesignOpt Python local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    all_stages = stage_commands(
        artifact_root,
        environment_root=environment_root,
        test_paths=tuple(options.test_paths),
        fail_on_skips=True,
    )
    mode = (
        DIAGNOSTIC_MODE if skipped_stage_names or options.test_paths else RELEASE_QUALIFICATION_MODE
    )
    stages = [
        StageResult(
            name=stage.name,
            command=stage.command,
            duration_seconds=0.0,
            return_code=None,
            stage_id=stage.stage_id,
            required=stage.required,
            status="not_run",
            timeout_seconds=stage.timeout_seconds,
            declared_outputs=(
                f"logs/{stage.stage_id}.log",
                *stage.declared_outputs,
            ),
            environment=_safe_stage_environment(stage_environment),
        )
        for stage in all_stages
    ]
    evidence_baseline = evidence_snapshot(artifact_root, stages)
    unknown_skips = skipped_stage_names - {stage.name for stage in all_stages}
    if unknown_skips:
        finished_at = _timestamp()
        write_report(
            report_file,
            started_at=started_at,
            finished_at=finished_at,
            mode=DIAGNOSTIC_MODE,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source=initial_source,
            source_drifted=source_drifted,
        )
        print(
            f"Unknown --skip-stage name(s): {', '.join(sorted(unknown_skips))}",
            file=sys.stderr,
        )
        return 2
    for index, definition in enumerate(all_stages):
        current_source = {
            **_repository_identity(),
            "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock"),
        }
        source_drifted = source_drifted or current_source != initial_source
        if definition.name in skipped_stage_names:
            print(f"\n--- {definition.name} (skipped) ---", flush=True)
            skipped_at = _timestamp()
            stages[index] = replace(
                stages[index],
                status="skipped",
                started_at=skipped_at,
                finished_at=skipped_at,
            )
            write_report(
                report_file,
                started_at=started_at,
                finished_at=None,
                mode=mode,
                stages=stages,
                evidence_baseline=evidence_baseline,
                initial_source=initial_source,
                source_drifted=source_drifted,
            )
            continue
        try:
            result = execute(
                definition.name,
                definition.command,
                stage_environment,
                timeout_seconds=definition.timeout_seconds,
                log_file=artifact_root / "logs" / f"{definition.stage_id}.log",
                declared_outputs=stages[index].declared_outputs,
            )
        except BaseException as exception:
            stages[index] = replace(
                stages[index],
                finished_at=_timestamp(),
                error=str(exception),
                status="cancelled"
                if isinstance(exception, KeyboardInterrupt)
                else "infrastructure_failed",
            )
            _write_terminal_failure(report_file, started_at, mode, stages, exception)
            raise
        result = replace(
            result,
            stage_id=definition.stage_id,
            required=definition.required,
            status=(
                "timed_out"
                if result.status == "timed_out"
                else ("passed" if result.return_code == 0 else "failed")
            ),
        )
        stages[index] = result
        current_source = {
            **_repository_identity(),
            "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock"),
        }
        source_drifted = source_drifted or current_source != initial_source
        write_report(
            report_file,
            started_at=started_at,
            finished_at=None,
            mode=mode,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source=initial_source,
            source_drifted=source_drifted,
        )
        if result.return_code != 0:
            finished_at = _timestamp()
            write_report(
                report_file,
                started_at=started_at,
                finished_at=finished_at,
                mode=mode,
                stages=stages,
                evidence_baseline=evidence_baseline,
                initial_source=initial_source,
                source_drifted=source_drifted,
            )
            print(
                f"\nPre-release checks failed at '{definition.name}'. Report: {report_file}",
                file=sys.stderr,
                flush=True,
            )
            return result.return_code if result.return_code is not None else 1

    finished_at = _timestamp()
    write_report(
        report_file,
        started_at=started_at,
        finished_at=finished_at,
        mode=mode,
        stages=stages,
        evidence_baseline=evidence_baseline,
        initial_source=initial_source,
        source_drifted=source_drifted,
    )
    if mode == RELEASE_QUALIFICATION_MODE:
        final_report = json.loads(report_file.read_text(encoding="utf-8"))
        if final_report.get("release_qualified") is not True:
            print(
                "\nPre-release checks completed but clean-source or required artifact "
                f"evidence is missing. Report: {report_file}",
                file=sys.stderr,
                flush=True,
            )
            return 1
        print(f"\nPre-release checks passed. Report: {report_file}", flush=True)
    else:
        print(
            f"\nDiagnostic checks completed; report is not release-qualified: {report_file}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
