"""Run all required DesignOpt Python qualification stages locally and retain their
evidence.

Qualification requires complete stage outcomes, fresh contained outputs, and the exact
publishable archive set.

Qualification means every required local stage and its retained evidence passed the
declared release requirements.
A stage is one named group of commands and checks.
The final timing table separates stage processes from preparation, evidence, and cleanup.
Timing records describe cost and do not change qualification requirements.
The retained timing summary ends after cleanup, before final timing output.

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
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from packaging.version import InvalidVersion, Version

from tooling.distributions import complete_artifact_set, discover_distributions
from tooling.paths import contained_path
from tooling.process_scope import ProcessScope, StageProcessOwner
from tooling.repository import SOURCE_IDENTITY_SCHEME, repository_identity, source_inventory
from tooling.runtimes import declared_python_support, selected_python_versions
from tooling.timing import TimingRecorder, print_timing_summary

PYTHON_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = (
    PYTHON_ROOT / "artifacts" / ("pre-release-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
)
QUALIFICATION_POLICY_VERSION = "6"
RELEASE_QUALIFICATION_MODE = "release"
DIAGNOSTIC_MODE = "diagnostic"
# Reserve path space for dependency dynamic-link libraries (DLLs).
# A 100-character root, observed 114-character library suffix, and 21-character
# session suffix leave 25 characters below the Windows 260-character limit.
WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS = 100
SAFE_STAGE_ENVIRONMENT_KEYS = frozenset(
    {
        "CI",
        "DESIGNOPT_CANDIDATE_WORKSPACE",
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
        "DESIGNOPT_CANDIDATE_WORKSPACE",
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
    """Store one stage outcome, process status, retained log, and declared evidence outputs.

    Parameters
    ----------
    name : str
        Printed stage label.
    command : tuple of str
        Executed command arguments.
    duration_seconds : float
        Descriptive elapsed duration; it does not establish qualification.
    return_code : int or None
        Process exit code. None means no normal process outcome is available.
    error : str or None, optional
        Failure context. None means no error was recorded.
    stage_id : str, optional
        Stage identifier used to bind outputs and publication requirements.
    required : bool, optional
        Whether this stage must pass for qualification.
    status : str, optional
        Outcome label, such as passed, failed, timed_out, skipped, or not_run.
    log_file : str or None, optional
        Complete retained worker log. None means no log is available.
    timeout_seconds : int or None, optional
        Declared worker deadline, or None when no deadline was recorded.
    log_tail : tuple of str, optional
        Final worker log lines retained for diagnosis.
    started_at, finished_at : str or None, optional
        Timezone-aware timestamps. None means the corresponding event was not recorded.
    declared_outputs : tuple of str, optional
        Relative evidence paths or patterns required for this stage.
    environment : dict of str to str, optional
        Safe child environment fields retained as evidence.

    Notes
    -----
    A dataclass stores named outcome fields. Frozen fields prevent reassignment;
    referenced dictionaries remain mutable. Qualification checks process codes, status,
    evidence freshness, and cleanup together rather than trusting one result label.
    """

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
class StageDefinition:
    """Declare one qualification stage, its command, timeout, and required output paths.

    Parameters
    ----------
    stage_id, name : str
        Evidence identifier and printed stage label.
    command : tuple of str
        Executable and arguments used by the stage executor.
    required : bool, optional
        Require a passed outcome for release qualification.
    timeout_seconds : int, optional
        Worker deadline. The default is 1,800 seconds.
    declared_outputs : tuple of str, optional
        Required primary evidence paths or patterns beneath the retained report root.

    Notes
    -----
    The runner and publisher derive their requirements from these definitions.
    This keeps execution and verification policy consistent without a separate manifest.
    """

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
            "Report and tested-package directory "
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
        "--release-support",
        action="store_true",
        help="Also qualify security, documentation, Python runtimes, and dependency ranges.",
    )
    parser.add_argument(
        "--skip-stage",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Skip a stage by its printed name. Repeatable. Any skipped stage makes "
            "the report diagnostic rather than a passed package check."
        ),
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
    timing: TimingRecorder | None = None,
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
    timing : TimingRecorder or None, optional
        Record allocation and cleanup as runner overhead. None disables these measurements.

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
    The context guarantees cleanup after success or failure. A short
    Windows
    root reserves space for installed compiled libraries and nested test environments.

    A context manager runs cleanup when its with block ends, including after exceptions.
    Execution storage is temporary; retained evidence is kept for later verification.
    The final cleanup block removes only the directory allocated by this context.

    A Nox session runs named commands in an isolated Python environment.
    """
    with _timing_measure(timing, "Private execution storage setup"):
        ambient = os.environ if source is None else source
        if parent is None and ambient.get("DESIGNOPT_QUALIFICATION") == "1":
            inherited = ambient.get("DESIGNOPT_QUALIFICATION_STORAGE_PARENT")
            if inherited:
                parent = Path(inherited)
        if parent is not None:
            parent = parent.resolve()
            parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="", dir=parent)
    try:
        with _timing_measure(timing, "Private execution storage setup"):
            root = Path(temporary.name).resolve()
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
    finally:
        with _timing_measure(timing, "Private execution storage cleanup"):
            temporary.cleanup()


def _timing_measure(timing: TimingRecorder | None, name: str) -> AbstractContextManager[None]:
    """Measure one optional overhead phase without nesting another measurement.

    When no recorder is supplied, run the same operations without timing output.
    Nonoverlapping phases make their durations additive in the final summary.
    """

    return nullcontext() if timing is None else timing.measure(name)


def qualification_prerequisite_errors() -> list[str]:
    """Return filesystem-link prerequisite failures, or an empty list when the checks pass.

    Returns
    -------
    list of str
        Actionable link-support errors. An empty list means all platform checks passed.

    Notes
    -----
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
    """Return release-metadata inconsistencies in the selected workspace, or an empty list.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the PythonPort workspace.

    Returns
    -------
    list of str
        Descriptions of invalid versions, inconsistent distribution-local metadata, or
        missing
        files. Each distribution can use an independent version.

    Notes
    -----
    Validate canonical version spelling and each distribution changelog. Candidate
    generation uses the umbrella distribution version for citation metadata.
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
    package_pyprojects = [
        python_root / "pyproject.toml",
        *sorted(python_root.glob("packages/*/pyproject.toml")),
        *sorted(python_root.glob("apps/*/pyproject.toml")),
    ]
    project_versions: dict[str, str] = {}
    for pyproject in package_pyprojects:
        relative = pyproject.relative_to(python_root)
        project = root_project if pyproject == root_pyproject else _toml_project(pyproject)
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

    for name in REQUIRED_METADATA_FILES:
        # Each distribution changelog was checked above, including the root project.
        if name != "CHANGELOG.md" and not (python_root / name).is_file():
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


def locked_environment_command(python_root: Path = PYTHON_ROOT) -> tuple[str, ...]:
    """Return the native uv check for metadata and locked dependency consistency.

    Parameters
    ----------
    python_root : pathlib.Path, optional
        Workspace whose metadata and dependency lock must agree.

    Returns
    -------
    tuple of str
        Command arguments. Constructing them starts no process and changes no files.

    Notes
    -----
    Reject stale dependency metadata before isolated sessions export the checked lock.
    This check reads the selected workspace and does not require clean Git state.
    """

    return (_console_script("uv"), "lock", "--project", str(python_root), "--check")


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

    Parameters
    ----------
    name : str
        Stage label printed before execution.
    command : tuple of str
        Worker executable and arguments.
    environment : dict of str to str
        Child environment. DESIGNOPT_CANDIDATE_WORKSPACE selects the working directory;
        otherwise use the current Python workspace.
    timeout_seconds : int
        Maximum wait for the main worker. This bounds execution, not algorithm speed.
    log_file : pathlib.Path
        Destination for combined worker output. Create its parent when necessary.
    declared_outputs : tuple of str, optional
        Evidence paths carried into the result for later containment and freshness checks.
    process_owner : StageProcessOwner or None, optional
        Caller-supplied process controller. None creates an operating-system process scope.

    Returns
    -------
    StageResult
        Exit status, retained log, descriptive duration, and safe environment fields.
        Timeouts return 124. Surviving descendants return 125 after owned cleanup.
        Operating-system errors during worker processing return 127. Failures include a log tail.

    Raises
    ------
    BaseException
        If cancellation or a process-controller failure prevents a normal outcome.
        Initial log-directory creation can also propagate an operating-system error.

    Notes
    -----
    Own the worker process group so a timeout or cancellation also removes child
    processes.
    """

    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    started_at = _timestamp()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(environment.get("DESIGNOPT_CANDIDATE_WORKSPACE", str(PYTHON_ROOT)))
    owner = ProcessScope(workspace) if process_owner is None else process_owner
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
    """Return the final lines of the retained stage log, including empty lines.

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


def _write_sbom(sbom_file: Path, *, lock_file: Path) -> None:
    """Write a CycloneDX software bill of materials (SBOM) from the checked uv dependency lock
    (a file recording selected dependency versions).

    Use deterministic (reproducible for the same inputs) dependency records so retained
    evidence identifies the qualified
    dependency set.

    A software bill of materials lists dependency names and versions. CycloneDX defines
    its structured inventory format.
    """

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
    repository: dict[str, str | int],
    stages: Sequence[StageResult],
    artifacts: Sequence[dict[str, str | int]],
    finished_at: str | None,
    lock_digest: str,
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
                        "uri": "local-source",
                        "digest": {"sha256": repository.get("sha256")},
                    },
                    {
                        "uri": "uv.lock",
                        "digest": {"sha256": lock_digest},
                    },
                ],
            },
            "runDetails": {
                "builder": {"id": "designopt-local-pre-release"},
                "metadata": {
                    "finishedOn": finished_at,
                    "sourceIdentityScheme": repository.get("scheme"),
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
            if stage.log_file is None or not set(expected_outputs).issubset(stage.declared_outputs):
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

    Parameters
    ----------
    report_root : pathlib.Path
        Owning evidence directory.
    stages : sequence of StageResult
        Stage logs and output declarations to inspect.

    Returns
    -------
    list of dict
        Unique contained file paths, content hashes, and sizes. Invalid or missing
        declarations contribute no records; completeness is checked separately.

    Notes
    -----
    Capture paths through the shared containment checks before recording their bytes.
    """
    return _capture_evidence(report_root, stages).inventory()


def evidence_snapshot(
    report_root: Path, stages: Sequence[StageResult]
) -> dict[str, _EvidenceFingerprint]:
    """Capture declared evidence fingerprints before qualification starts.

    Parameters
    ----------
    report_root : pathlib.Path
        Owning evidence directory.
    stages : sequence of StageResult
        Stage logs and output declarations to inspect.

    Returns
    -------
    dict of str to tuple
        Relative file paths mapped to size, modification time, change time, and hash.
        Missing or unsafe declarations contribute no entries.

    Notes
    -----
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

    Parameters
    ----------
    report_root : pathlib.Path
        Owning evidence directory.
    stages : sequence of StageResult
        Required stages, logs, and output declarations.
    evidence_baseline : mapping
        File fingerprints captured before this run.

    Returns
    -------
    bool
        True only when required logs and every declared matching output exist safely
        and differ from their initial fingerprints.

    Notes
    -----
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
    initial_source: Mapping[str, str | int] | None = None,
    initial_candidate_source: Mapping[str, str | int] | None = None,
    source_drifted: bool = False,
    candidate_drifted: bool = False,
    candidate_root: Path | None = None,
    timing: TimingRecorder | None = None,
    deferred_report: dict[str, Any] | None = None,
) -> None:
    """Write stage outcomes and retained evidence, then derive qualification from the complete
    declared stage list.

    Parameters
    ----------
    report_file : pathlib.Path
        Report destination beneath the owning evidence directory.
    started_at, finished_at : str or None
        Timezone-aware transaction timestamps. A missing finish writes progress only.
    mode : str
        Release or diagnostic mode. Diagnostics cannot qualify a release.
    stages : sequence of StageResult
        Declared stage outcomes and evidence paths.
    evidence_baseline : mapping
        File fingerprints from before execution, used to reject stale evidence.
    initial_source, initial_candidate_source : mapping or None, optional
        Initial workspace and private candidate identities for drift checks.
    source_drifted, candidate_drifted : bool, optional
        Remember changes observed during execution even when final bytes were restored.
    candidate_root : pathlib.Path or None, optional
        Source whose archives were tested. None selects the current workspace.
    timing : TimingRecorder or None, optional
        Record descriptive overhead. None disables those measurements.
    deferred_report : dict or None, optional
        Receive final verdicts while the visible report remains provisional.
        The caller must promote these verdicts only after owned cleanup succeeds.

    Raises
    ------
    BaseException
        If final evidence cannot be produced. Attempt a terminal nonqualifying report
        before preserving the original failure.

    Notes
    -----
    Accept a release only when required stages and their declared evidence satisfy the
    qualification interface rules.
    If timing is supplied, record report cost and reference its separate descriptive summary.
    If deferred_report is supplied, keep final verdicts there and expose only provisional
    evidence. The owning transaction publishes those verdicts after its cleanup succeeds.
    """

    if finished_at is None:
        # Progress alone does not qualify the release.
        # At transaction completion, hash archives and finalize the software bill
        # of materials (SBOM) and provenance evidence.
        with _timing_measure(timing, "Progress report serialization"):
            _atomic_json(
                report_file,
                {
                    "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
                    "mode": mode,
                    "started_at": started_at,
                    "finished_at": None,
                    "passed": False,
                    "package_checks_passed": False,
                    "support_qualified": False,
                    "diagnostic_succeeded": False,
                    "environment": {
                        "initial_source": initial_source,
                        "initial_candidate_source": initial_candidate_source,
                        "source_unchanged": not source_drifted,
                        "candidate_unchanged": not candidate_drifted,
                    },
                    "stages": [
                        {
                            **asdict(stage),
                            "log_file": f"logs/{stage.stage_id}.log" if stage.log_file else None,
                        }
                        for stage in stages
                    ],
                    "evidence": {"finalized": False},
                    **({"timing_report_file": "pre-release-timing.json"} if timing else {}),
                },
            )
        return

    try:
        _record_unrun_stages(timing, stages)
        _finalize_report(
            report_file,
            started_at=started_at,
            finished_at=finished_at,
            mode=mode,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source=initial_source,
            initial_candidate_source=initial_candidate_source,
            source_drifted=source_drifted,
            candidate_drifted=candidate_drifted,
            candidate_root=candidate_root,
            timing=timing,
            deferred_report=deferred_report,
        )
    except BaseException as exception:
        _write_terminal_failure(report_file, started_at, mode, stages, exception, timing=timing)
        raise


def _write_terminal_failure(
    report_file: Path,
    started_at: str,
    mode: str,
    stages: Sequence[StageResult],
    exception: BaseException,
    *,
    timing: TimingRecorder | None = None,
) -> None:
    """Write terminal failure evidence without requiring dependency inventories.

    This fallback preserves the failure when inventory or software bill of materials
    (SBOM)
    generation cannot complete.
    """
    _record_unrun_stages(timing, stages)
    with _timing_measure(timing, "Terminal failure report serialization"):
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
                "package_checks_passed": False,
                "support_qualified": False,
                "diagnostic_succeeded": False,
                "terminal_failure": {
                    "status": "cancelled"
                    if isinstance(exception, KeyboardInterrupt)
                    else "infrastructure_failed",
                    "type": type(exception).__name__,
                    "error": str(exception),
                },
                "stages": [asdict(stage) for stage in stages]
                if stages
                else previous.get("stages", []),
                "evidence": {"finalized": False},
                **({"timing_report_file": "pre-release-timing.json"} if timing else {}),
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
    initial_source: Mapping[str, str | int] | None,
    initial_candidate_source: Mapping[str, str | int] | None,
    source_drifted: bool,
    candidate_drifted: bool,
    candidate_root: Path | None,
    timing: TimingRecorder | None = None,
    deferred_report: dict[str, Any] | None = None,
) -> None:
    """Write final qualification evidence after normal stage completion.

    Delay archive hashing and provenance (a record linking source, inputs, and generated
    results) generation until the transaction reaches its final
    state.
    """
    with _timing_measure(timing, "Retained evidence inventory and hashing"):
        snapshot = _capture_evidence(report_file.parent, stages)
        artifacts = snapshot.inventory(artifacts=True)
    with _timing_measure(timing, "Source identity checks"):
        selected_source = PYTHON_ROOT if candidate_root is None else candidate_root
        inventory = source_inventory(selected_source)
        inventory_bytes = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        source_inventory_file = report_file.parent / "qualification-source-inventory.json"
        source_inventory_file.parent.mkdir(parents=True, exist_ok=True)
        source_inventory_file.write_bytes(inventory_bytes)
        repository: dict[str, str | int] = {
            "scheme": SOURCE_IDENTITY_SCHEME,
            "sha256": hashlib.sha256(inventory_bytes).hexdigest(),
            "file_count": len(inventory),
        }
        candidate_unchanged = not candidate_drifted and (
            initial_candidate_source is None or dict(initial_candidate_source) == repository
        )
        live_repository = repository_identity(PYTHON_ROOT)
    with _timing_measure(timing, "Retained lock and software bill of materials"):
        candidate_lock = report_file.parent / "qualification-inputs" / "uv.lock"
        lock_file = (
            candidate_lock
            if "qualification-inputs/uv.lock" in snapshot.files
            else PYTHON_ROOT / "uv.lock"
        )
        current_lock = _sha256(lock_file)
        current_source = {**live_repository, "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock")}
        source_unchanged = initial_source is not None and dict(initial_source) == current_source
        sbom_file = report_file.parent / "qualification-sbom.cdx.json"
        provenance_file = report_file.parent / "qualification-provenance.intoto.json"
        _write_sbom(sbom_file, lock_file=lock_file)
    with _timing_measure(timing, "Evidence freshness and qualification"):
        retained_evidence = snapshot.inventory()
        fresh_required_files = snapshot.fresh_files(stages, evidence_baseline)
        required_evidence_is_fresh = snapshot.is_complete(stages, evidence_baseline)
        projects = tuple(
            project.name
            for project in discover_distributions(
                PYTHON_ROOT if candidate_root is None else candidate_root
            )
        )
        package_checks_passed = (
            are_package_checks_passed(mode, stages, artifacts, projects=projects)
            and required_evidence_is_fresh
            and finished_at is not None
            and candidate_unchanged
        )
        support_qualified = package_checks_passed and set(SUPPORT_STAGE_IDS).issubset(
            stage.stage_id for stage in stages if stage.status == "passed"
        )
        diagnostic_succeeded = bool(
            stages
            and all(stage.status in {"passed", "skipped"} for stage in stages)
            and any(stage.status == "passed" for stage in stages)
        )
    with _timing_measure(timing, "Provenance generation"):
        _write_provenance(
            provenance_file,
            repository=repository,
            stages=stages,
            artifacts=artifacts,
            finished_at=finished_at,
            lock_digest=current_lock,
        )

    with _timing_measure(timing, "Final qualification report serialization"):
        payload = {
            "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
            "mode": mode,
            "started_at": started_at,
            "finished_at": finished_at,
            "passed": package_checks_passed,
            "package_checks_passed": package_checks_passed,
            "support_qualified": support_qualified,
            "diagnostic_succeeded": diagnostic_succeeded,
            "environment": {
                "python": sys.version,
                "python_executable": sys.executable,
                "platform": platform.platform(),
                "workspace": str(PYTHON_ROOT),
                "source": repository,
                "uv_lock_sha256": current_lock,
                "initial_source": initial_source,
                "current_source": current_source,
                "initial_candidate_source": (
                    repository
                    if initial_candidate_source is None
                    else dict(initial_candidate_source)
                ),
                "candidate_unchanged": candidate_unchanged,
                "source_unchanged": source_unchanged and not source_drifted,
                "tools": _tool_versions(),
            },
            "stages": [
                {
                    **asdict(stage),
                    "log_file": f"logs/{stage.stage_id}.log" if stage.log_file else None,
                }
                for stage in stages
            ],
            "artifacts": artifacts,
            "evidence": {
                "source_inventory": {
                    "file": source_inventory_file.name,
                    "sha256": _sha256(source_inventory_file),
                    "size": source_inventory_file.stat().st_size,
                },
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
            **({"timing_report_file": "pre-release-timing.json"} if timing else {}),
        }
        report_file.parent.mkdir(parents=True, exist_ok=True)
        if deferred_report is not None:
            deferred_report.clear()
            deferred_report.update(payload)
            payload = {
                **payload,
                "passed": False,
                "package_checks_passed": False,
                "support_qualified": False,
                "diagnostic_succeeded": False,
                "completion_pending": True,
            }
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


def are_package_checks_passed(
    mode: str,
    stages: Sequence[StageResult],
    artifacts: Sequence[dict[str, str | int]],
    *,
    projects: Iterable[str] | None = None,
) -> bool:
    """Return whether every required stage passed with the exact publishable archive set.

    Parameters
    ----------
    mode : str
        Qualification mode. Only release mode can qualify.
    stages : sequence of StageResult
        Stage outcomes to validate.
    artifacts : sequence of dict
        Archive records containing their filenames.
    projects : iterable of str or None, optional
        Selected distribution names. None uses current workspace discovery.

    Returns
    -------
    bool
        True when required checks occur once, all required outcomes pass, and each
        selected project has matching wheel and source archives.

    Notes
    -----
    This predicate checks stage fields and archive filenames only. A True result supplies
    part of the final release verdict. It does not verify archive or evidence bytes.
    Stage statuses and archive names cannot establish byte integrity, freshness, or cleanup.
    ``required_evidence_is_complete`` checks fresh, contained evidence for the required stages.
    Report finalization also checks that the candidate source is unchanged.
    ``main`` promotes the provisional verdict only after execution-storage and ownership-lock
    cleanup succeed. These conditions are required for the final release verdict.
    """

    required_stages = tuple(stage for stage in stages if stage.required)
    selected_ids = [stage.stage_id for stage in required_stages]
    if (
        mode != RELEASE_QUALIFICATION_MODE
        or not set(REQUIRED_STAGE_IDS).issubset(selected_ids)
        or len(selected_ids) != len(set(selected_ids))
    ):
        return False
    if any(
        stage.status != "passed" or stage.return_code != 0 or stage.error is not None
        for stage in required_stages
    ):
        return False
    return complete_artifact_set(
        (str(artifact["file"]) for artifact in artifacts), projects=projects
    )


def stage_commands(
    artifact_root: Path,
    *,
    environment_root: Path | None = None,
    release_support: bool = False,
    python_root: Path = PYTHON_ROOT,
) -> tuple[StageDefinition, ...]:
    """Return package-candidate checks and selected release-support checks.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Directory receiving retained logs, archives, and provenance.
    environment_root : pathlib.Path or None, optional
        Private execution directory for isolated Nox environments.
    release_support : bool, optional
        Add security, documentation, runtime matrix, and dependency-range checks.
    python_root : pathlib.Path, optional
        Source workspace for metadata and package commands. Real runs use a private candidate.

    Returns
    -------
    tuple of StageDefinition
        Commands and required evidence for the selected qualification scope.

    Notes
    -----
    Package checks build the current source, install exact archives, and run public
    workflows. Support checks qualify compatibility claims independently of routine
    quality checks. Nox runs commands in isolated Python environments.
    """

    nox_root = artifact_root / ".nox" if environment_root is None else environment_root
    base = (
        StageDefinition(
            "metadata",
            "Release metadata consistency",
            (sys.executable, str(python_root / "run_pre_release_checks.py"), "--check-metadata"),
            timeout_seconds=120,
        ),
        StageDefinition(
            "lock",
            "Dependency lock consistency",
            locked_environment_command(python_root),
            timeout_seconds=120,
        ),
        StageDefinition(
            "prerequisites",
            "Filesystem containment prerequisites",
            (
                sys.executable,
                str(python_root / "run_pre_release_checks.py"),
                "--check-prerequisites",
            ),
            timeout_seconds=120,
        ),
        StageDefinition(
            "publication-policy",
            "Publication source licensing and metadata",
            (sys.executable, "-m", "tooling.repository_policy", "--publication"),
            timeout_seconds=600,
        ),
        StageDefinition(
            "base-install",
            "Base library optional-dependency boundary",
            _nox_command(nox_root, "base_install"),
            timeout_seconds=900,
        ),
        StageDefinition(
            "artifacts",
            "Wheel and sdist installed behavior",
            _nox_command(nox_root, "package"),
            timeout_seconds=1_800,
            declared_outputs=(
                "distributions/*.whl",
                "distributions/*.tar.gz",
                "qualification-inputs/uv.lock",
            ),
        ),
    )
    if not release_support:
        return base
    matrix_sessions = tuple(
        f"matrix-{runtime}"
        for runtime in selected_python_versions(declared_python_support(python_root))
    )
    return (
        *base,
        StageDefinition(
            "security",
            "Source and dependency security",
            _nox_command(nox_root, "security"),
            timeout_seconds=900,
        ),
        StageDefinition(
            "docs",
            "Strict documentation build",
            _nox_command(nox_root, "docs"),
            timeout_seconds=900,
        ),
        StageDefinition(
            "python-matrix",
            "Declared Python runtime support",
            (
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                str(nox_root),
                "-s",
                *matrix_sessions,
            ),
            timeout_seconds=5_400,
        ),
        StageDefinition(
            "dependency-range",
            "Minimum and latest compatible dependencies",
            (
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                str(nox_root),
                "-s",
                "dependencies-minimum",
                "dependencies-latest",
            ),
            timeout_seconds=3_600,
        ),
    )


# Executed stage definitions determine reporting and publication requirements.
# Constructing definitions starts no processes and creates no files.
_RELEASE_SPEC = stage_commands(DEFAULT_ARTIFACT_ROOT)
REQUIRED_STAGE_IDS = tuple(stage.stage_id for stage in _RELEASE_SPEC if stage.required)
SUPPORT_STAGE_IDS = tuple(
    stage.stage_id
    for stage in stage_commands(DEFAULT_ARTIFACT_ROOT, release_support=True)
    if stage.stage_id not in REQUIRED_STAGE_IDS
)
REQUIRED_STAGE_PRIMARY_OUTPUTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        stage.stage_id: stage.declared_outputs
        for stage in stage_commands(DEFAULT_ARTIFACT_ROOT, release_support=True)
    }
)


def main(
    argv: Sequence[str] | None = None,
    *,
    stage_executor: StageExecutor | None = None,
    execution_storage: AbstractContextManager[Path] | None = None,
) -> int:
    """Run every pre-release stage locally and save a machine-readable report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads arguments from
        :data:`sys.argv`.
    stage_executor : StageExecutor or None, optional
        Caller-supplied process executor. None runs real subprocesses.
    execution_storage : context manager of pathlib.Path or None, optional
        Caller-supplied private execution storage. None allocates and removes temporary storage.
        The context owns cleanup. Success becomes available after storage and ownership
        cleanup succeed. Cleanup failure produces terminal failure evidence.

    Returns
    -------
    int
        Zero after release qualification or diagnostic completion. Diagnostic completion
        does not qualify a release, including when every stage was skipped.
        A failed stage returns its process status after retaining the partial report.
        Invalid selections, ownership conflicts, and unsafe execution paths return two.
        Missing required release evidence returns one.

    Raises
    ------
    BaseException
        If cancellation, evidence processing, or owned cleanup fails. Retain terminal
        failure evidence when the artifact directory is writable.

    Notes
    -----
    Run the same declared stage sequence used to determine release qualification. Save
    partial
    evidence before returning a failure status.
    """

    timing = TimingRecorder()
    with timing.measure("Argument parsing"):
        options = _parser().parse_args(argv)
    if options.check_metadata:
        return _run_metadata_check(PYTHON_ROOT)
    if options.check_prerequisites:
        errors = qualification_prerequisite_errors()
        for error in errors:
            print(error, file=sys.stderr)
        return int(bool(errors))

    with timing.measure("Artifact directory setup"):
        artifact_root = options.artifact_root.resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
    lock_file = artifact_root / ".qualification.lock"
    retain_timing = False
    deferred_report: dict[str, Any] = {}
    try:
        try:
            with timing.measure("Artifact ownership lock acquisition"):
                lock = lock_file.open("x", encoding="utf-8")
        except FileExistsError:
            print(
                f"Artifact root is in use; choose a fresh directory: {artifact_root}",
                file=sys.stderr,
            )
            return 2
        try:
            with lock:
                with timing.measure("Existing evidence check"):
                    lock.write(str(os.getpid()))
                    lock.flush()
                    existing = artifact_root / "pre-release-report.json"
                    previous = (
                        json.loads(existing.read_text(encoding="utf-8"))
                        if existing.is_file()
                        else {}
                    )
                if previous.get("finished_at") is not None:
                    print(
                        "Completed evidence is immutable; choose a fresh directory: "
                        f"{artifact_root}",
                        file=sys.stderr,
                    )
                    return 2
                retain_timing = True
                try:
                    storage = (
                        qualification_storage(options.environment_root, timing=timing)
                        if execution_storage is None
                        else execution_storage
                    )
                    with storage as environment_root:
                        result = _execute_gate(
                            options,
                            environment_root=environment_root,
                            stage_executor=stage_executor,
                            timing=timing,
                            deferred_report=deferred_report,
                        )
                except ExecutionPathError as error:
                    _write_terminal_failure(
                        existing, _timestamp(), DIAGNOSTIC_MODE, (), error, timing=timing
                    )
                    print(error, file=sys.stderr)
                    return 2
        finally:
            with timing.measure("Artifact ownership lock cleanup"):
                lock_file.unlink(missing_ok=True)
        if deferred_report:
            _atomic_json(existing, deferred_report)
            if result == 0 and deferred_report.get("package_checks_passed") is True:
                print(f"\nPre-release checks passed. Report: {existing}", flush=True)
        return result
    except BaseException as error:
        if retain_timing:
            with timing.measure("Terminal report state check"):
                previous = (
                    json.loads(existing.read_text(encoding="utf-8")) if existing.is_file() else {}
                )
            _write_terminal_failure(
                existing,
                str(previous.get("started_at") or _timestamp()),
                str(previous.get("mode") or DIAGNOSTIC_MODE),
                (),
                error,
                timing=timing,
            )
        raise
    finally:
        summary = timing.summary()
        if retain_timing:
            try:
                _atomic_json(
                    artifact_root / "pre-release-timing.json",
                    {
                        **summary,
                        "qualification_report_file": "pre-release-report.json",
                        "measurement_boundary": (
                            "Through execution-storage and ownership-lock cleanup; "
                            "final timing serialization and console output are excluded."
                        ),
                    },
                )
            except OSError as error:
                print(f"Timing report could not be saved: {error}", file=sys.stderr, flush=True)
        print_timing_summary(summary, title="Python pre-release timing")


def _record_unrun_stages(timing: TimingRecorder | None, stages: Sequence[StageResult]) -> None:
    """Include pending stages in the final table without counting work that did not run.

    A zero duration identifies an unexecuted stage. Its status distinguishes it from a passed stage.
    """

    if timing is not None:
        for stage in stages:
            if stage.status == "not_run":
                timing.record(stage.name, stage.duration_seconds, status=stage.status)


def _execute_gate(
    options: argparse.Namespace,
    *,
    environment_root: Path,
    stage_executor: StageExecutor | None = None,
    timing: TimingRecorder | None = None,
    deferred_report: dict[str, Any] | None = None,
) -> int:
    """Run one qualification transaction with exclusive ownership of its evidence directory.

    Retain stage progress, then finalize evidence or write a terminal failure report
    before
    releasing ownership.
    """

    execute = run_stage if stage_executor is None else stage_executor
    artifact_root = options.artifact_root.resolve()
    report_file = artifact_root / "pre-release-report.json"
    with _timing_measure(timing, "Stage environment and graph preparation"):
        stage_environment = qualification_environment(
            artifact_root, environment_root=environment_root
        )
        candidate_root = PYTHON_ROOT
        selected_skips = set(options.skip_stage)
        available_names = {
            stage.name
            for stage in stage_commands(artifact_root, release_support=options.release_support)
        }
    with _timing_measure(timing, "Source identity checks"):
        initial_repository = repository_identity(PYTHON_ROOT)
        initial_source = {**initial_repository, "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock")}
    if (
        stage_executor is None
        and not selected_skips - available_names
        and selected_skips != available_names
    ):
        with _timing_measure(timing, "Candidate source copy"):
            from noxfile import snapshot_workspace

            candidate_root = snapshot_workspace(environment_root / "candidate")
            stage_environment["DESIGNOPT_CANDIDATE_WORKSPACE"] = str(candidate_root)
    with _timing_measure(timing, "Source identity checks"):
        initial_candidate_source = repository_identity(candidate_root)
        source_drifted = repository_identity(PYTHON_ROOT) != initial_repository
    candidate_drifted = False
    started_at = _timestamp()
    skipped_stage_names = set(options.skip_stage)

    print("=== DesignOpt Python local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    with _timing_measure(timing, "Stage environment and graph preparation"):
        all_stages = stage_commands(
            artifact_root,
            environment_root=environment_root,
            release_support=options.release_support,
            python_root=candidate_root,
        )
        mode = DIAGNOSTIC_MODE if skipped_stage_names else RELEASE_QUALIFICATION_MODE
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
    with _timing_measure(timing, "Initial evidence snapshot"):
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
            initial_candidate_source=initial_candidate_source,
            source_drifted=source_drifted,
            candidate_drifted=candidate_drifted,
            candidate_root=candidate_root,
            deferred_report=deferred_report,
            timing=timing,
        )
        print(
            f"Unknown --skip-stage name(s): {', '.join(sorted(unknown_skips))}",
            file=sys.stderr,
        )
        return 2
    for index, definition in enumerate(all_stages):
        with _timing_measure(timing, "Source identity checks"):
            current_source = {
                **repository_identity(PYTHON_ROOT),
                "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock"),
            }
            current_candidate_source = repository_identity(candidate_root)
        source_drifted = source_drifted or current_source != initial_source
        candidate_drifted = (
            candidate_drifted or current_candidate_source != initial_candidate_source
        )
        if definition.name in skipped_stage_names:
            print(f"\n--- {definition.name} (skipped) ---", flush=True)
            skipped_at = _timestamp()
            stages[index] = replace(
                stages[index],
                status="skipped",
                started_at=skipped_at,
                finished_at=skipped_at,
            )
            if timing is not None:
                timing.record(definition.name, 0.0, status="skipped")
            write_report(
                report_file,
                started_at=started_at,
                finished_at=None,
                mode=mode,
                stages=stages,
                evidence_baseline=evidence_baseline,
                initial_source=initial_source,
                initial_candidate_source=initial_candidate_source,
                source_drifted=source_drifted,
                candidate_drifted=candidate_drifted,
                candidate_root=candidate_root,
                deferred_report=deferred_report,
                timing=timing,
            )
            continue
        stage_started = time.perf_counter()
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
                duration_seconds=time.perf_counter() - stage_started,
                finished_at=_timestamp(),
                error=str(exception),
                status="cancelled"
                if isinstance(exception, KeyboardInterrupt)
                else "infrastructure_failed",
            )
            if timing is not None:
                timing.record(
                    definition.name,
                    stages[index].duration_seconds,
                    status=stages[index].status,
                )
            _write_terminal_failure(report_file, started_at, mode, stages, exception, timing=timing)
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
        if timing is not None:
            timing.record(definition.name, result.duration_seconds, status=result.status)
        with _timing_measure(timing, "Source identity checks"):
            current_source = {
                **repository_identity(PYTHON_ROOT),
                "uv_lock_sha256": _sha256(PYTHON_ROOT / "uv.lock"),
            }
            current_candidate_source = repository_identity(candidate_root)
        source_drifted = source_drifted or current_source != initial_source
        candidate_drifted = (
            candidate_drifted or current_candidate_source != initial_candidate_source
        )
        write_report(
            report_file,
            started_at=started_at,
            finished_at=None,
            mode=mode,
            stages=stages,
            evidence_baseline=evidence_baseline,
            initial_source=initial_source,
            initial_candidate_source=initial_candidate_source,
            source_drifted=source_drifted,
            candidate_drifted=candidate_drifted,
            candidate_root=candidate_root,
            deferred_report=deferred_report,
            timing=timing,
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
                initial_candidate_source=initial_candidate_source,
                source_drifted=source_drifted,
                candidate_drifted=candidate_drifted,
                candidate_root=candidate_root,
                deferred_report=deferred_report,
                timing=timing,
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
        initial_candidate_source=initial_candidate_source,
        source_drifted=source_drifted,
        candidate_drifted=candidate_drifted,
        candidate_root=candidate_root,
        deferred_report=deferred_report,
        timing=timing,
    )
    if mode == RELEASE_QUALIFICATION_MODE:
        with _timing_measure(timing, "Final qualification report read"):
            final_report = (
                deferred_report
                if deferred_report is not None
                else json.loads(report_file.read_text(encoding="utf-8"))
            )
        if final_report.get("package_checks_passed") is not True:
            print(
                "\nPre-release checks completed but required artifact "
                f"evidence is missing. Report: {report_file}",
                file=sys.stderr,
                flush=True,
            )
            return 1
        print(
            "\nCandidate checks passed; finishing owned cleanup."
            if deferred_report is not None
            else f"\nPre-release checks passed. Report: {report_file}",
            flush=True,
        )
    else:
        print(
            f"\nDiagnostic checks completed; the package checks did not pass: {report_file}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
