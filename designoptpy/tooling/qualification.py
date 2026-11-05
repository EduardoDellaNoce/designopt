# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the DesignOptPy package checks locally and retain their reports.

``run_pre_release_checks.py`` calls ``main``. The run copies the current source into a
private candidate folder. It then runs each stage on that candidate in a fixed order:
release metadata, the dependency lock, filesystem link support, source licenses, the base
installation, the built archives, and the slow end-to-end tests. ``--release-support`` adds
security, the selected Python runtimes, and the dependency-range edges. The first failing
stage stops the run.

Each stage runs one command in its own process tree with a deadline. Its output appears on
the console while the stage runs and is also saved in ``logs/<stage>.log`` below the artifact
folder. After each stage the run rewrites ``pre-release-report.json``. The archive stage
leaves the tested wheels and source archives in ``distributions/``. Each run needs its own
artifact folder: the default is a new ``.artifacts/YYYY-MM-DD-HH-MM-SS_pre-release`` folder,
and a folder that already holds a report is refused.
The runner prints the artifact folder before it starts the stages.

The report field ``package_checks_passed`` is true only under two conditions. Every required stage
passed in release mode. The folder ``distributions/`` holds exactly one wheel and one source archive
of each distribution, with the same version. A skipped stage makes the run a diagnostic run, which
cannot pass. ``support_qualified`` adds the support stages to that condition. The final report is
written only after the private execution folder has been removed, so a cleanup failure cannot leave
a passing report. The checks do not run the ordinary behavior test suite or the static quality
checks; run those separately.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import IO, Protocol

from packaging.version import InvalidVersion, Version

from tooling.distributions import discover_distributions, matching_artifact_pairs
from tooling.process_tree import owned_process
from tooling.runtimes import declared_python_support, selected_python_versions

PYTHON_ROOT = Path(__file__).resolve().parents[1]

# Reports contain JSON scalars, arrays, and nested mappings. Tuples serialize as arrays.
type ReportValue = (
    str | int | float | bool | Sequence[ReportValue] | Mapping[str, ReportValue] | None
)
REPORT_FILE_NAME = "pre-release-report.json"
RELEASE_QUALIFICATION_MODE = "release"
DIAGNOSTIC_MODE = "diagnostic"
# Reserve path space for dependency dynamic-link libraries (DLLs).
# A 100-character root, observed 114-character library suffix, and 21-character
# session suffix leave 25 characters below the Windows 260-character limit.
WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS = 100
# Stage output is copied in pieces of at most this many bytes as soon as they arrive.
OUTPUT_CHUNK_BYTES = 65_536
# After a stage ends, wait at most this long for the output copy to reach the end of output.
# A copy that does not reach it leaves an incomplete log and an infrastructure failure.
OUTPUT_DRAIN_SECONDS = 10.0
UNTRUSTED_STAGE_ENVIRONMENT_KEYS = frozenset(
    {
        "PYTHONHOME",
        "DESIGNOPTPY_CANDIDATE_WORKSPACE",
        "PYTHONPATH",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT",
        "UV_ACTIVE",
        "UV_NO_PROJECT",
        "UV_NO_SYNC",
        "UV_PROJECT",
        "UV_PROJECT_ENVIRONMENT",
        "UV_WORKING_DIRECTORY",
    }
)

# Release metadata files that the workspace root must hold before a candidate is built.
REQUIRED_METADATA_FILES: tuple[str, ...] = (
    "README.md",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "NOTICE",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
)


@dataclass(frozen=True)
class StageResult:
    """Store one stage outcome, its process status, and its retained log.

    Parameters
    ----------
    name : str
        Printed stage label.
    command : tuple of str
        Executed command arguments.
    duration_seconds : float
        Elapsed time of the stage. It describes cost and does not affect the verdict.
    return_code : int or None
        Process exit status. 124 means the deadline expired, and 127 means the command
        could not start. None means no process outcome exists, for example after a failed
        process cleanup.
    error : str or None, optional
        Failure context. None means no error was recorded.
    stage_id : str, optional
        Stage identifier used in log names and in the verdict.
    required : bool, optional
        Whether this stage must pass for the package checks to pass.
    status : str, optional
        ``passed``, ``failed``, ``timed_out``, ``skipped``, ``not_run``, ``cancelled``, or
        ``infrastructure_failed``. An infrastructure failure means that the stage tooling
        failed. Examples are a process cleanup that could not confirm that every process
        of the stage exited, and a stage log that could not keep the complete output. It
        says nothing about the checked source.
    log_file : str or None, optional
        Complete stage log. None means no log is available.
    timeout_seconds : int or None, optional
        Deadline of the stage, or None when no deadline was recorded.
    log_tail : tuple of str, optional
        Final log lines of a failed stage.
    started_at, finished_at : str or None, optional
        Timestamps with a time zone. None means the event did not occur.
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


@dataclass(frozen=True)
class StageDefinition:
    """Declare one stage: identifier, printed name, command, requirement, and deadline.

    The default deadline is 1,800 seconds. The deadline bounds an operation; it does not
    measure scientific performance.
    """

    stage_id: str
    name: str
    command: tuple[str, ...]
    required: bool = True
    timeout_seconds: int = 1_800


class StageExecutor(Protocol):
    """Define a function that runs one stage and returns its result.

    Tests supply an executor to control stage outcomes without running external checkers.
    """

    def __call__(
        self,
        name: str,
        command: tuple[str, ...],
        environment: dict[str, str],
        *,
        timeout_seconds: int,
        log_file: Path,
    ) -> StageResult:
        """Execute a stage and return its process outcome and log location.

        Parameters
        ----------
        name : str
            Printed stage name retained in the returned result.
        command : tuple[str, ...]
            Executable followed by its argument tokens.
        environment : dict[str, str]
            Complete environment for the stage subprocess.
        timeout_seconds : int
            Positive operational deadline in seconds.
        log_file : Path
            Destination for the stage's complete combined process output.

        Returns
        -------
        StageResult
            Stage outcome, process status, elapsed seconds, and retained log evidence.
            Implementations must distinguish timeout and infrastructure failure from a passed
            check.
        """
        ...


@dataclass(frozen=True)
class GateRun:
    """Store the outcome of the pre-release stages until the final report is written.

    The final report is written after the private execution folder has been removed, so
    this record keeps everything that the report needs from that folder.

    Parameters
    ----------
    started_at : str
        Start time of the run, with its time-zone offset.
    mode : str
        ``release`` or ``diagnostic``. A diagnostic run skipped at least one stage.
    stages : tuple of StageResult
        Stage outcomes in run order. Stages after a failure keep the status ``not_run``.
    projects : tuple of str
        Distribution names of the candidate. They are read before the private candidate
        copy is removed, because the archive verdict needs them.
    stop : tuple of int and str, or None
        Exit status and message of a run that stopped early. The cause is an unknown stage
        name or a stage that did not pass. None means that every selected stage passed; the final
        report then decides the exit status.
    interruption : BaseException or None, optional
        Exception that interrupted a stage, such as cancellation (``KeyboardInterrupt``) or
        a failure of the stage executor. The caller raises it again after the final report.
        None means that no stage was interrupted.
    """

    started_at: str
    mode: str
    stages: tuple[StageResult, ...]
    projects: tuple[str, ...]
    stop: tuple[int, str] | None
    interruption: BaseException | None = None


@dataclass
class _OutputCopy:
    """Record the outcome of the stage-output copy that a reader thread makes.

    ``reached_end`` becomes true when the copy read the end of output. ``error`` holds the
    first failure that left the stage log incomplete, or None.
    """

    reached_end: bool = False
    error: str | None = None


class ExecutionPathError(ValueError):
    """Report execution paths that exceed the Windows compiled-library path budget."""


def dated_artifact_root(lane: str, python_root: Path = PYTHON_ROOT) -> Path:
    """Return the path of a new run folder ``.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>``.

    Parameters
    ----------
    lane : str
        Short name of the check lane, such as ``tests``, ``local-quality``, or
        ``pre-release``.
    python_root : pathlib.Path, optional
        Workspace whose ignored ``.artifacts`` folder receives the run folder.

    Returns
    -------
    pathlib.Path
        Folder path with the local start time to the second. The folder is not created.

    Notes
    -----
    The runners create this folder with ``exist_ok=False``, so each run keeps its own
    reports and logs and never mixes them with an earlier run. Two runs of one lane that
    start within the same second collide; the second one stops with an error.
    """
    return python_root / ".artifacts" / f"{datetime.now():%Y-%m-%d-%H-%M-%S}_{lane}"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local pre-release qualification.

    No inputs.

    Returns
    -------
    argparse.ArgumentParser
        Parser for package checks, optional support stages, and private execution/report
        paths.
        Construction does not parse arguments or start checks.
    """

    parser = argparse.ArgumentParser(
        description="Run the DesignOptPy package checks locally.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help=(
            "Report and tested-package directory. It must not hold a pre-release-report.json "
            "(default: a new designoptpy/.artifacts/YYYY-MM-DD-HH-MM-SS_pre-release directory)."
        ),
    )
    parser.add_argument(
        "--environment-root",
        type=Path,
        help=(
            "Short parent directory for a fresh private execution tree "
            "(default: the system temporary directory). Environments and temporary "
            "build/test files are removed after the run; reports remain under --artifact-root."
        ),
    )
    parser.add_argument(
        "--release-support",
        action="store_true",
        help="Also check security, Python runtimes, and dependency ranges.",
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
) -> Iterator[Path]:
    """Create a private execution directory and remove it on every exit path.

    Parameters
    ----------
    parent : pathlib.Path or None, optional
        Parent of a new child directory. ``None`` uses the system temporary directory, or
        the short parent bound by an enclosing qualification process.
    windows : bool or None, optional
        Enforce the Windows compiled-library path budget. ``None`` follows the current
        platform; tests select the policy explicitly.
    source : mapping of str to str or None, optional
        Environment that can hold an enclosing qualification's storage parent.
        ``None`` reads :data:`os.environ` without changing it.

    Yields
    ------
    pathlib.Path
        Absolute private root for Nox environments and temporary files.

    Raises
    ------
    ExecutionPathError
        The allocated Windows root exceeds the compiled-library path budget.

    Notes
    -----
    A context manager runs cleanup when its ``with`` block ends, including after exceptions.
    The cleanup removes only the directory allocated by this context. On Windows, a short
    root leaves path space for installed compiled libraries and nested test environments.
    """
    ambient = os.environ if source is None else source
    if parent is None and ambient.get("DESIGNOPTPY_QUALIFICATION") == "1":
        inherited = ambient.get("DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT")
        if inherited:
            parent = Path(inherited)
    if parent is not None:
        parent = parent.resolve()
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="", dir=parent) as temporary:
        root = Path(temporary).resolve()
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

    No inputs.

    On Windows, the function checks directory junctions and hard links. On Portable Operating
    System Interface (POSIX) systems, it checks directory symbolic links. It uses temporary
    paths and removes them after inspection. Containment tests require these operating-system
    links, so missing support fails qualification.

    Returns
    -------
    list[str]
        Filesystem-link prerequisite diagnostics, or an empty list when the controlled probe
        succeeds.
        The probe uses and removes temporary files; it does not qualify source behavior.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="designoptpy-link-prerequisite-") as folder:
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
        Root of the DesignOptPy workspace.

    Returns
    -------
    list of str
        Descriptions of invalid versions, inconsistent distribution-local metadata, or
        missing files. Each distribution can use an independent version.

    Notes
    -----
    Validate canonical version spelling and each distribution changelog. Candidate
    generation uses the umbrella distribution version for citation metadata.
    """

    errors: list[str] = []

    def _toml_project(path: Path) -> tuple[str, str] | None:
        """Return the project name and version from its metadata file, or None.

        Parameters
        ----------
        path : Path
            Project TOML metadata file to read without executing project code.

        Returns
        -------
        tuple[str, str] | None
            Project name and version strings, or None when the file cannot provide both strings.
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

        Python Enhancement Proposal (PEP) 440 parsing determines the canonical version.

        Parameters
        ----------
        label : str
            Project or metadata-path label included in an error.
        version : str
            Declared version text to parse and compare with its canonical PEP 440 spelling.

        Returns
        -------
        None
            No return value.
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
    """Print release-metadata errors and return whether the metadata stage passes.

    Parameters
    ----------
    python_root : Path
        Workspace whose project versions, changelogs, and required metadata files are
        checked.

    Returns
    -------
    int
        Zero when metadata is consistent; one after printing each discovered metadata error.
    """

    errors = release_metadata_errors(python_root)
    for error in errors:
        print(f"FAIL {error}", file=sys.stderr)
    if errors:
        return 1
    print("Release metadata is consistent.")
    return 0


def _console_script(name: str) -> str:
    """Return the console-script path beside the active Python interpreter, or the bare name.

    Parameters
    ----------
    name : str
        Console-script basename without a Windows executable suffix.

    Returns
    -------
    str
        Sibling executable path when present beside the interpreter; otherwise the
        unqualified command name.
    """

    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    return str(candidate) if candidate.is_file() else name


def locked_environment_command(python_root: Path = PYTHON_ROOT) -> tuple[str, ...]:
    """Return the uv command that checks that metadata and ``uv.lock`` agree.

    The check rejects stale dependency metadata before isolated sessions export the lock.
    It reads the selected workspace and needs no version-control metadata.

    Parameters
    ----------
    python_root : Path, optional
        Workspace containing uv.lock and project metadata. The default contains this module.

    Returns
    -------
    tuple[str, ...]
        uv lock --check command tokens for the selected project. No command runs here.
    """

    return (_console_script("uv"), "lock", "--project", str(python_root), "--check")


def qualification_environment(
    artifact_root: Path,
    source: Mapping[str, str] | None = None,
    *,
    environment_root: Path | None = None,
) -> dict[str, str]:
    """Return a child-process environment bound to the active Python environment.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Root receiving private caches and retained reports.
    source : mapping of str to str or None, optional
        Ambient environment to copy. ``None`` uses :data:`os.environ`.
    environment_root : pathlib.Path or None, optional
        Private execution storage for temporary files and plotting caches. Its parent is
        recorded so a nested qualification allocates storage beside it. ``None`` keeps the
        cache defaults and does not propagate an ambient storage parent.

    Returns
    -------
    dict of str to str
        Environment whose virtual-environment identity matches :data:`sys.prefix`.
        Inherited project, interpreter, and test-selection redirection settings are removed,
        so ambient settings cannot change what a strict check runs.
    """

    environment = dict(os.environ if source is None else source)
    for key in UNTRUSTED_STAGE_ENVIRONMENT_KEYS:
        environment.pop(key, None)
    environment["VIRTUAL_ENV"] = str(Path(sys.prefix).resolve())
    environment["PYTHONNOUSERSITE"] = "1"
    environment["DESIGNOPTPY_QUALIFICATION"] = "1"
    environment.setdefault(
        "UV_CACHE_DIR", str(Path(tempfile.gettempdir()) / "designoptpy-uv-cache")
    )
    environment.setdefault("PIP_CACHE_DIR", str(artifact_root / ".pip-cache"))
    environment.setdefault("MPLCONFIGDIR", str(artifact_root / ".mplconfig"))
    if environment_root is not None:
        temporary = environment_root / "t"
        temporary.mkdir(parents=True, exist_ok=True)
        for key in ("TMPDIR", "TEMP", "TMP"):
            environment[key] = str(temporary)
        environment["MPLCONFIGDIR"] = str(environment_root / "m")
        environment["PIP_CACHE_DIR"] = str(environment_root / "p")
        environment["DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT"] = str(environment_root.parent)
    environment["DESIGNOPTPY_ARTIFACT_DIR"] = str(artifact_root / "distributions")
    return environment


def run_stage(
    name: str,
    command: tuple[str, ...],
    environment: dict[str, str],
    *,
    timeout_seconds: int,
    log_file: Path,
) -> StageResult:
    """Run one stage command with a deadline and retain its complete log.

    Parameters
    ----------
    name : str
        Stage label printed before and after execution.
    command : tuple of str
        Executable and arguments.
    environment : dict of str to str
        Child environment. ``DESIGNOPTPY_CANDIDATE_WORKSPACE`` selects the working directory;
        otherwise the command runs in the current Python workspace.
    timeout_seconds : int
        Deadline of the command. It bounds the operation, not algorithm speed.
    log_file : pathlib.Path
        Destination of the combined command output. Its parent folder is created.

    Returns
    -------
    StageResult
        Exit status, log, duration, and, after a failure, the final log lines.
        A timeout returns status 124 (``timed_out``), and a command that cannot start
        returns 127 (``failed``). A failed process cleanup returns ``infrastructure_failed``
        with no exit status. An incomplete log also returns ``infrastructure_failed``, with
        the exit status of the command kept.

    Notes
    -----
    The command runs in its own process tree (see ``tooling.process_tree``). The tree is
    killed after the command exits, after the deadline, and after cancellation, so no
    process of the stage outlives it. Cancellation propagates after the cleanup.

    The combined output goes through a pipe. A reader thread copies each piece to the
    console and to ``log_file`` as it arrives; this double copy is called a tee. Thus
    progress appears while the stage runs, and the log still holds the complete output.
    The log is the evidence of the stage. A log write can fail. The copy can also miss the end
    of output within ``OUTPUT_DRAIN_SECONDS`` after the stage. In both cases the stage is an
    infrastructure failure, even with exit status 0. A failed console write does not
    affect the result, because the copy into the log continues.

    ``TimeoutError`` from the cleanup is a subclass of ``OSError``. It is handled first,
    because it means that the tooling could not confirm the end of every stage process,
    not that the command could not start.
    """

    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    started_at = _timestamp()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(environment.get("DESIGNOPTPY_CANDIDATE_WORKSPACE", str(PYTHON_ROOT)))
    return_code: int | None
    error = None
    copy = _OutputCopy()
    copy_error: str | None = None
    with log_file.open("wb") as log_stream:
        output: IO[bytes] | None = None
        copier: threading.Thread | None = None
        try:
            with owned_process(
                command, cwd=workspace, env=environment, stdout=subprocess.PIPE
            ) as process:
                output = process.stdout
                copier = threading.Thread(
                    target=_copy_output, args=(output, log_stream, copy), daemon=True
                )
                copier.start()
                return_code = process.wait(timeout=timeout_seconds)
            status = "passed" if return_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            return_code, status = 124, "timed_out"
            error = f"stage exceeded its {timeout_seconds}-second timeout"
        except TimeoutError as exception:
            return_code, status = None, "infrastructure_failed"
            error = f"process cleanup failed: {exception}"
        except OSError as exception:
            return_code, status, error = 127, "failed", str(exception)
        finally:
            if copier is not None:
                copier.join(timeout=OUTPUT_DRAIN_SECONDS)
                if copier.is_alive():
                    copy_error = (
                        f"stage output did not end within {OUTPUT_DRAIN_SECONDS:g} s after the "
                        "stage; the log can be incomplete"
                    )
                elif copy.error is not None or not copy.reached_end:
                    copy_error = copy.error or "stage output copy stopped before the end"
            # A reader that is still blocked holds the pipe; closing it then could block too.
            if output is not None and (copier is None or not copier.is_alive()):
                output.close()
    if copy_error is not None:
        status = "infrastructure_failed"
        error = copy_error if error is None else f"{error}; {copy_error}"
    duration = round(time.perf_counter() - started, 3)
    log_tail = () if status == "passed" else _read_log_tail(log_file)
    if error is not None:
        print(error, file=sys.stderr, flush=True)
    print(f"{name}: {status} after {duration:.1f} s", flush=True)
    return StageResult(
        name=name,
        command=command,
        duration_seconds=duration,
        return_code=return_code,
        error=error,
        status=status,
        log_file=str(log_file),
        timeout_seconds=timeout_seconds,
        log_tail=log_tail,
        started_at=started_at,
        finished_at=_timestamp(),
    )


def _copy_output(source: IO[bytes], log_stream: IO[bytes], copy: _OutputCopy) -> None:
    """Copy stage output to the stage log and to the console until the output ends.

    Parameters
    ----------
    source : binary file object
        Read end of the pipe that receives the combined stage output.
    log_stream : binary file object
        Open stage log. Each piece is written unchanged and flushed, so the log can be read
        while the stage runs.
    copy : _OutputCopy
        Receives the outcome: whether the copy reached the end of output, and the first
        failure that left the log incomplete.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``os.read`` returns the bytes that are available, up to ``OUTPUT_CHUNK_BYTES``, so
    progress without a line end, such as pytest dots, appears at once. The bytes reach the
    console unchanged, without decoding. End of output arrives when every process of the
    stage has closed the pipe.

    The two destinations fail independently. A failed log write is recorded in ``copy``,
    and the copy continues to the console. A failed console write, for example after the
    console closed, stops only the console copy. In both cases the reader keeps reading
    the pipe until the end of output. A pipe holds a limited number of bytes, and a stage
    that writes to a full pipe waits until they are read; continued reading prevents that
    wait. A failed read of the pipe is recorded and ends the copy.
    """
    console = getattr(sys.stdout, "buffer", None)
    log_open = console_open = True
    try:
        while chunk := os.read(source.fileno(), OUTPUT_CHUNK_BYTES):
            if log_open:
                try:
                    log_stream.write(chunk)
                    log_stream.flush()
                except (OSError, ValueError) as error:
                    log_open = False
                    copy.error = f"stage log write failed: {error}"
            if console_open:
                try:
                    if console is not None:
                        console.write(chunk)
                        console.flush()
                    else:
                        sys.stdout.write(chunk.decode(errors="replace"))
                        sys.stdout.flush()
                except (OSError, ValueError):
                    console_open = False
    except (OSError, ValueError) as error:
        copy.error = copy.error or f"stage output read failed: {error}"
        return
    copy.reached_end = True


def _read_log_tail(log_file: Path, maximum_lines: int = 20) -> tuple[str, ...]:
    """Return the final lines of a stage log; the complete log stays in its file.

    Parameters
    ----------
    log_file : Path
        UTF-8 log to read. Invalid bytes use replacement characters.
    maximum_lines : int, optional
        Positive number of final lines to retain; the default is 20.

    Returns
    -------
    tuple[str, ...]
        Last requested lines without line terminators, or an empty tuple when the file
        cannot be read.
    """

    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    return tuple(lines[-maximum_lines:])


def _timestamp() -> str:
    """Return the local time with its time-zone offset, so the record is absolute.

    No inputs.

    Returns
    -------
    str
        Current local timestamp with a time-zone offset and whole-second precision.
    """

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _tool_versions() -> dict[str, str | None]:
    """Return installed qualification-tool and numerical-dependency versions.

    No inputs.

    None records that a distribution is not installed.

    Returns
    -------
    dict[str, str | None]
        Installed versions of the named qualification tools. A missing distribution maps to
        None.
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
        # Optional extra designoptpy-point[symbolic]; None when it is not installed.
        "sympy",
        "uv",
    ):
        try:
            result[distribution] = version(distribution)
        except PackageNotFoundError:
            result[distribution] = None
    return result


def _nox_command(nox_environment_root: Path, *sessions: str) -> tuple[str, ...]:
    """Return the command that runs Nox sessions in this run's private environment folder.

    A Nox session runs named commands in an isolated Python environment.

    Parameters
    ----------
    nox_environment_root : Path
        Folder where Nox creates its isolated environments.
    *sessions : str
        Nox session names to select, in command order.

    Returns
    -------
    tuple[str, ...]
        Current-interpreter Nox invocation with the private environment directory and
        selected sessions.
    """

    return (sys.executable, "-m", "nox", "--envdir", str(nox_environment_root), "-s", *sessions)


def stage_status(result: StageResult) -> str:
    """Return the verdict status of a finished stage from its process outcome.

    Parameters
    ----------
    result : StageResult
        Outcome returned by a stage executor.

    Returns
    -------
    str
        ``timed_out`` or ``infrastructure_failed`` when the executor reported one of them;
        otherwise ``passed`` for exit status zero and ``failed`` for any other status.

    Notes
    -----
    A deadline and a cleanup failure keep their own status, so the report does not turn
    them into an ordinary failure or a pass. Controlled executors in tests return only an
    exit status, so the remaining statuses are derived from it.
    """
    if result.status in {"timed_out", "infrastructure_failed"}:
        return result.status
    return "passed" if result.return_code == 0 else "failed"


def retained_archive_names(distribution_root: Path) -> list[str]:
    """Return the names of the files that the archive stage left in ``distribution_root``.

    Parameters
    ----------
    distribution_root : pathlib.Path
        The ``distributions`` folder of the artifact folder.

    Returns
    -------
    list of str
        File names in sorted order, or an empty list when the folder does not exist. Every
        file is listed, so an unexpected file makes the archive set incomplete.
    """
    if not distribution_root.is_dir():
        return []
    return sorted(path.name for path in distribution_root.iterdir() if path.is_file())


def are_package_checks_passed(
    mode: str,
    stages: Sequence[StageResult],
    archives: Sequence[str],
    *,
    projects: Iterable[str],
) -> bool:
    """Return whether every required stage passed and the archives form a complete set.

    Parameters
    ----------
    mode : str
        Run mode. Only release mode can pass.
    stages : sequence of StageResult
        Stage outcomes.
    archives : sequence of str
        File names in the ``distributions`` folder of the run.
    projects : iterable of str
        Distribution names of the candidate.

    Returns
    -------
    bool
        True when each required stage occurs once and passed with status zero. The result also
        requires that each project has one wheel and one source archive of the same version.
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
    return matching_artifact_pairs(archives, projects)


def stage_commands(
    artifact_root: Path,
    *,
    environment_root: Path | None = None,
    release_support: bool = False,
    python_root: Path = PYTHON_ROOT,
) -> tuple[StageDefinition, ...]:
    """Return the package-candidate stages and, if selected, the release-support stages.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Directory receiving logs and tested archives.
    environment_root : pathlib.Path or None, optional
        Private execution directory for isolated Nox environments.
    release_support : bool, optional
        Add security, runtime matrix, and dependency-range stages.
    python_root : pathlib.Path, optional
        Source workspace for metadata and package commands. Real runs use a private candidate.

    Returns
    -------
    tuple[StageDefinition, ...]
        Ordered required package stages, followed by support stages when release_support is
        True.
        The definitions describe commands and deadlines; they do not execute them.

    Notes
    -----
    Package stages build the candidate source, install the exact archives, and run a short
    smoke test of public functions. The slow stage runs the tests marked ``slow``, such as
    fresh-process imports and complete example scripts, which the ordinary behavior suite
    deselects. Support stages install the built wheels and run the component behavior tests
    on each declared Python runtime and at the dependency-range edges.
    """

    nox_root = artifact_root / ".nox" if environment_root is None else environment_root
    pre_release = str(python_root / "run_pre_release_checks.py")
    base = (
        StageDefinition(
            "metadata",
            "Release metadata consistency",
            (sys.executable, pre_release, "--check-metadata"),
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
            (sys.executable, pre_release, "--check-prerequisites"),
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
        ),
        StageDefinition(
            "slow-tests",
            "Slow end-to-end behavior tests",
            _nox_command(nox_root, "slow"),
            timeout_seconds=3_600,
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
            "python-matrix",
            "Declared Python runtime support",
            _nox_command(nox_root, *matrix_sessions),
            timeout_seconds=5_400,
        ),
        StageDefinition(
            "dependency-range",
            "Minimum and latest compatible dependencies",
            _nox_command(nox_root, "dependencies-minimum", "dependencies-latest"),
            timeout_seconds=3_600,
        ),
    )


# Stage definitions determine the verdict. Constructing them starts no process, and the
# folder argument only names where Nox environments would go.
REQUIRED_STAGE_IDS = tuple(
    stage.stage_id for stage in stage_commands(PYTHON_ROOT / ".artifacts") if stage.required
)
SUPPORT_STAGE_IDS = tuple(
    stage.stage_id
    for stage in stage_commands(PYTHON_ROOT / ".artifacts", release_support=True)
    if stage.stage_id not in REQUIRED_STAGE_IDS
)


def write_report(
    report_file: Path,
    *,
    started_at: str,
    finished_at: str | None,
    mode: str,
    stages: Sequence[StageResult],
    projects: Sequence[str],
    terminal_failure: Mapping[str, str] | None = None,
) -> dict[str, ReportValue]:
    """Write the run report and return its content.

    Parameters
    ----------
    report_file : pathlib.Path
        Report destination in the artifact folder. The archives are read from its
        ``distributions`` folder.
    started_at, finished_at : str or None
        Timestamps of the run. ``None`` for ``finished_at`` writes a progress report,
        which cannot pass.
    mode : str
        Release or diagnostic mode. A diagnostic run cannot pass.
    stages : sequence of StageResult
        Stage outcomes in run order.
    projects : sequence of str
        Distribution names of the candidate. They define the complete archive set.
    terminal_failure : mapping of str to str or None, optional
        Exception type and message of a failure after the stages ended. An example is a
        failed removal of the private execution folder. A report with a terminal failure cannot
        pass. None means that no such failure occurred.

    Returns
    -------
    dict[str, ReportValue]
        The written report. ``passed`` and ``package_checks_passed`` hold the package
        verdict, ``support_qualified`` adds the support stages, and ``archives`` lists the
        files found in ``distributions``. ReportValue permits JSON scalars, arrays, and
        nested mappings; tuples serialize as JSON arrays.
    """

    archives = (
        retained_archive_names(report_file.parent / "distributions")
        if finished_at is not None
        else []
    )
    completed = finished_at is not None and terminal_failure is None
    package_checks_passed = completed and are_package_checks_passed(
        mode, stages, archives, projects=projects
    )
    support_qualified = package_checks_passed and set(SUPPORT_STAGE_IDS).issubset(
        stage.stage_id for stage in stages if stage.status == "passed"
    )
    payload: dict[str, ReportValue] = {
        "mode": mode,
        "started_at": started_at,
        "finished_at": finished_at,
        "passed": package_checks_passed,
        "package_checks_passed": package_checks_passed,
        "support_qualified": support_qualified,
        "diagnostic_succeeded": completed
        and any(stage.status == "passed" for stage in stages)
        and all(stage.status in {"passed", "skipped"} for stage in stages),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "tools": _tool_versions(),
        },
        "stages": [
            {**asdict(stage), "log_file": f"logs/{stage.stage_id}.log" if stage.log_file else None}
            for stage in stages
        ],
        "archives": archives,
    }
    if terminal_failure is not None:
        payload["terminal_failure"] = dict(terminal_failure)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(
    argv: Sequence[str] | None = None,
    *,
    stage_executor: StageExecutor | None = None,
) -> int:
    """Run the pre-release stages locally and save a machine-readable report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads :data:`sys.argv`.
    stage_executor : StageExecutor or None, optional
        Function that runs one stage. None runs the real commands; tests supply controlled
        outcomes instead of running external checkers.

    Returns
    -------
    int
        Zero when the package checks pass, or when a diagnostic run completes; a diagnostic
        run never passes the package checks. A stage that did not pass returns its nonzero
        process status, otherwise one, for example after a failed process cleanup or an
        incomplete log. Unknown stage names, an artifact folder that already holds a
        report, and an over-long Windows execution path return two. Missing or incomplete
        archive evidence returns one.

    Raises
    ------
    BaseException
        Cancellation or a failure of the stage executor propagates after the private
        execution folder is removed and the final report records the interrupted stage.
        A failure while that folder is removed propagates after the report records it under
        ``terminal_failure``. When a stage was also interrupted, the report keeps both
        errors, and the cleanup exception names the stage exception as its cause.

    Notes
    -----
    The stages run inside a private execution folder (see ``qualification_storage``). The
    final report and the final message come only after that folder has been removed, on
    every exit path. A passing report therefore always describes a run whose cleanup also
    succeeded.
    """

    options = _parser().parse_args(argv)
    if options.check_metadata:
        return _run_metadata_check(PYTHON_ROOT)
    if options.check_prerequisites:
        errors = qualification_prerequisite_errors()
        for error in errors:
            print(error, file=sys.stderr)
        return int(bool(errors))

    explicit_root = options.artifact_root is not None
    artifact_root = (
        options.artifact_root if explicit_root else dated_artifact_root("pre-release")
    ).resolve()
    report_file = artifact_root / REPORT_FILE_NAME
    if report_file.exists():
        print(
            f"{report_file} already exists. Use a new --artifact-root for each candidate, "
            "so an earlier report cannot describe this run.",
            file=sys.stderr,
        )
        return 2
    try:
        artifact_root.mkdir(parents=True, exist_ok=explicit_root)
    except FileExistsError:
        print(f"Run folder {artifact_root} already exists; start the run again.", file=sys.stderr)
        return 2
    print(f"Artifacts: {artifact_root}", flush=True)
    run: GateRun | None = None
    try:
        with qualification_storage(options.environment_root) as environment_root:
            run = _execute_gate(options, artifact_root, environment_root, stage_executor)
    except ExecutionPathError as error:
        print(error, file=sys.stderr)
        return 2
    except BaseException as error:
        if run is not None:
            # The stages ended, but the private execution folder could not be removed.
            write_report(
                report_file,
                started_at=run.started_at,
                finished_at=_timestamp(),
                mode=run.mode,
                stages=run.stages,
                projects=run.projects,
                terminal_failure={"type": type(error).__name__, "error": str(error)},
            )
            if run.interruption is not None:
                # Keep the stage exception in the traceback of the cleanup failure.
                raise error from run.interruption
        raise
    return _finish_run(run, report_file)


def _finish_run(run: GateRun, report_file: Path) -> int:
    """Write the final report after storage removal, print the outcome, and return a status.

    Parameters
    ----------
    run : GateRun
        Stage outcomes and candidate distribution names of the completed run.
    report_file : pathlib.Path
        Destination of the final report.

    Returns
    -------
    int
        The early-stop status when the run stopped. Otherwise zero for a passed package
        check or a completed diagnostic run, and one when the archive set is incomplete.

    Raises
    ------
    BaseException
        The exception that interrupted a stage (``run.interruption``), after the final
        report records it.
    """
    final = write_report(
        report_file,
        started_at=run.started_at,
        finished_at=_timestamp(),
        mode=run.mode,
        stages=run.stages,
        projects=run.projects,
    )
    if run.interruption is not None:
        raise run.interruption
    if run.stop is not None:
        status, message = run.stop
        print(f"\n{message} Report: {report_file}", file=sys.stderr, flush=True)
        return status
    if run.mode != RELEASE_QUALIFICATION_MODE:
        print(f"\nDiagnostic run completed; the package checks did not pass: {report_file}")
        return 0
    if not final["package_checks_passed"]:
        print(
            "\nEvery stage passed, but distributions/ does not hold exactly one wheel and one "
            f"sdist of each distribution. Report: {report_file}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    print(f"\nPre-release checks passed. Report: {report_file}", flush=True)
    return 0


def _execute_gate(
    options: argparse.Namespace,
    artifact_root: Path,
    environment_root: Path,
    stage_executor: StageExecutor | None,
) -> GateRun:
    """Run the selected stages in order and return the outcome for the final report.

    The function copies the source into a private candidate first, so that every stage checks the
    same bytes even when the working tree changes during the run. It rewrites the progress report
    after each stage. It reads the candidate distribution names before the caller removes the
    private folder that holds the candidate. An exception from a stage, including cancellation, is
    recorded in the returned ``interruption`` instead of raised. Thus the caller removes the private
    folder normally, writes the final report, and then raises the exception again.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed release_support and skip_stage options from _parser.
    artifact_root : Path
        Existing destination for progress reports, stage logs, and retained archives.
    environment_root : Path
        Private execution directory owned and later removed by the caller.
    stage_executor : StageExecutor | None
        Injected stage runner, or None to run real checks against a private source snapshot.

    Returns
    -------
    GateRun
        Run record retaining stage outcomes, candidate names, early-stop status, and any
        stage interruption.
        The caller removes private storage before writing the final report or raising the
        interruption.
    """

    execute = run_stage if stage_executor is None else stage_executor
    report_file = artifact_root / REPORT_FILE_NAME
    environment = qualification_environment(artifact_root, environment_root=environment_root)
    names = {
        stage.name
        for stage in stage_commands(artifact_root, release_support=options.release_support)
    }
    skipped = set(options.skip_stage)
    unknown = skipped - names
    candidate_root = PYTHON_ROOT
    if stage_executor is None and not unknown and skipped != names:
        from noxfile import snapshot_workspace

        candidate_root = snapshot_workspace(environment_root / "candidate")
        environment["DESIGNOPTPY_CANDIDATE_WORKSPACE"] = str(candidate_root)
    projects = tuple(project.name for project in discover_distributions(candidate_root))
    definitions = stage_commands(
        artifact_root,
        environment_root=environment_root,
        release_support=options.release_support,
        python_root=candidate_root,
    )
    mode = DIAGNOSTIC_MODE if skipped else RELEASE_QUALIFICATION_MODE
    stages = [
        StageResult(
            name=definition.name,
            command=definition.command,
            duration_seconds=0.0,
            return_code=None,
            stage_id=definition.stage_id,
            required=definition.required,
            status="not_run",
            timeout_seconds=definition.timeout_seconds,
        )
        for definition in definitions
    ]
    started_at = _timestamp()

    def outcome(stop: tuple[int, str] | None, interruption: BaseException | None = None) -> GateRun:
        """Return the current stage outcomes as the record for the final report.

        Parameters
        ----------
        stop : tuple[int, str] | None
            Early-stop exit status and message, or None when no early-stop status applies.
        interruption : BaseException | None, optional
            Stage exception to retain for later re-raising, or None when no stage was
            interrupted.

        Returns
        -------
        GateRun
            Snapshot of the enclosing run's current stage results and candidate distribution
            names.
        """
        return GateRun(started_at, mode, tuple(stages), projects, stop, interruption)

    def report(*, finished: bool) -> None:
        """Write the report with the current stage outcomes.

        Parameters
        ----------
        finished : bool
            True writes a completion timestamp; False writes an unfinished progress report.

        Returns
        -------
        None
            No return value.
        """
        write_report(
            report_file,
            started_at=started_at,
            finished_at=_timestamp() if finished else None,
            mode=mode,
            stages=stages,
            projects=projects,
        )

    print("=== DesignOptPy local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    if unknown:
        return outcome((2, f"Unknown --skip-stage name(s): {', '.join(sorted(unknown))}."))
    for index, definition in enumerate(definitions):
        if definition.name in skipped:
            print(f"\n--- {definition.name} (skipped) ---", flush=True)
            now = _timestamp()
            stages[index] = replace(
                stages[index], status="skipped", started_at=now, finished_at=now
            )
            report(finished=False)
            continue
        stage_started = time.perf_counter()
        try:
            result = execute(
                definition.name,
                definition.command,
                environment,
                timeout_seconds=definition.timeout_seconds,
                log_file=artifact_root / "logs" / f"{definition.stage_id}.log",
            )
        except BaseException as exception:
            stages[index] = replace(
                stages[index],
                duration_seconds=round(time.perf_counter() - stage_started, 3),
                finished_at=_timestamp(),
                error=f"{type(exception).__name__}: {exception}",
                status="cancelled"
                if isinstance(exception, KeyboardInterrupt)
                else "infrastructure_failed",
            )
            # Progress report: it keeps the interrupted stage if the folder removal stalls.
            report(finished=False)
            return outcome(None, exception)
        stages[index] = replace(
            result,
            stage_id=definition.stage_id,
            required=definition.required,
            status=stage_status(result),
        )
        if stages[index].status != "passed":
            message = f"Pre-release checks failed at '{definition.name}'."
            return outcome((result.return_code or 1, message))
        report(finished=False)
    return outcome(None)


if __name__ == "__main__":
    raise SystemExit(main())
