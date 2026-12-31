# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the DesignOptPy package checks locally and retain their reports.

``run_pre_release_checks.py`` calls :func:`main`. The run first copies the current source
into a private candidate folder, so that every stage checks the same bytes even when the
working tree changes during the run. The runner prints the stage plan before it starts.
``--release-support`` adds security before installation and checks each Python runtime and
dependency boundary in a separate Nox session. Each session has an isolated Python
environment. The first failure stops the run. ``--rerun-failed`` checks only the failed stage
on a fresh snapshot. No result or archive carries over to another run.

Each stage runs one command in its own process tree (see :mod:`tooling.process_tree`).
A stage has no time limit: it runs until its command ends or the run is cancelled. A reader
thread copies the stage output to the console and to the stage log as it arrives; this
double copy is called a tee. Thus progress appears while the stage runs, and the log still
holds the complete output. The log is the evidence of
the stage, so a log that misses output makes the stage fail.

The artifact folder of a run holds the report ``pre-release-report.json``, one log per
stage in ``logs/``, and the tested wheels and source archives in ``distributions/``. Each
run needs its own artifact folder, so that an earlier report cannot describe this run. The
run rewrites the report after each stage, so an interrupted run still leaves a record. A
run that skips a stage is a diagnostic run: it shows which stages pass, but it cannot pass
the package checks. The final report is written only after the private execution folder
has been removed, so a cleanup failure cannot leave a passing report.

The checks do not run the ordinary behavior test suite or the static quality checks. Run
those separately.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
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

from tooling.distributions import (
    discover_distributions,
    matching_artifact_pairs,
    verify_candidate_archives,
)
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
# After a stage ends and its process tree is killed, wait at most this long for the output copy
# to reach the end of output. A process that escaped the tree can hold the pipe open forever,
# so an unbounded wait could hang a finished run. A copy that does not reach the end leaves an
# incomplete log and an infrastructure failure.
OUTPUT_DRAIN_SECONDS = 10.0
# Options of the last failed run, which ``--rerun-failed`` reads. A later failed run replaces it,
# and a run whose stages all pass or are skipped deletes it.
LAST_FAILED_RUN_FILE = PYTHON_ROOT / ".artifacts" / "last-failed-pre-release.json"
UNTRUSTED_STAGE_ENVIRONMENT_KEYS = frozenset(
    {
        "PYTHONHOME",
        "DESIGNOPTPY_CANDIDATE_WORKSPACE",
        "DESIGNOPTPY_WHEEL_REUSE_MARKER",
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

# License files that the workspace root must hold before a candidate is built.
# The dual license and its NOTICE must ship with every distribution.
REQUIRED_METADATA_FILES: tuple[str, ...] = (
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "NOTICE",
)


@dataclass(frozen=True)
class StageResult:
    """Store the outcome of one stage, its process status, and its log.

    This record holds the meaning of each stage status.

    Parameters
    ----------
    name : str
        Printed stage name.
    command : tuple of str
        Executed command arguments.
    duration_seconds : float
        Elapsed time of the stage. It describes cost and does not affect the verdict.
    return_code : int or None
        Process exit status. 127 means that the command could not start. None means that no
        process outcome exists, for example after a failed process cleanup or for a stage that
        did not run.
    error : str or None, default=None
        Failure context. None means that no error was recorded.
    stage_id : str, default=""
        Stage identifier, used in log names and in the verdict.
    required : bool, default=True
        Whether this stage must pass for the package checks to pass.
    status : str or None, default=None
        None derives the status at construction: ``passed`` for exit status 0 without an
        error, ``failed`` otherwise. The stored status is one of these values:

        - ``passed``: the command exited with status 0, and the log is complete.
        - ``failed``: the command exited with another status, or it could not start.
        - ``skipped``: the diagnostic selection omitted the stage.
        - ``not_run``: the run stopped before the stage started.
        - ``cancelled``: ``KeyboardInterrupt`` interrupted the stage.
        - ``infrastructure_failed``: the stage tooling failed. Examples are a process cleanup
          that could not confirm that every process of the stage exited, a stage log that
          misses output, and an exception of the stage executor. This status says nothing
          about the checked source.
    log_file : str or None, default=None
        Complete stage log. None means that no log is available.
    log_tail : tuple of str, default=()
        Final log lines of a stage that did not pass.
    started_at, finished_at : str or None, default=None
        Timestamps with a time-zone offset. None means that the event did not occur.
    reused_wheels : bool, default=False
        True when the stage reused wheels from this snapshot. The stage still ran.
    """

    name: str
    command: tuple[str, ...]
    duration_seconds: float
    return_code: int | None
    error: str | None = None
    stage_id: str = ""
    required: bool = True
    status: str | None = None
    log_file: str | None = None
    log_tail: tuple[str, ...] = ()
    started_at: str | None = None
    finished_at: str | None = None
    reused_wheels: bool = False

    def __post_init__(self) -> None:
        """Derive an omitted status from the exit status and the error."""
        if self.status is None:
            derived = "passed" if self.return_code == 0 and self.error is None else "failed"
            object.__setattr__(self, "status", derived)


@dataclass(frozen=True)
class StageDefinition:
    """Declare one stage: identifier, printed name, command, and requirement.

    Parameters
    ----------
    stage_id : str
        Stage identifier.
    name : str
        Printed stage name, also used by ``--skip-stage``.
    command : tuple of str
        Command arguments.
    required : bool, default=True
        Whether this stage must pass for the package checks to pass.
    """

    stage_id: str
    name: str
    command: tuple[str, ...]
    required: bool = True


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
        log_file: Path,
    ) -> StageResult:
        """Run a stage and return its outcome and log location.

        Parameters
        ----------
        name : str
            Printed stage name, kept in the result.
        command : tuple of str
            Executable and arguments.
        environment : dict of str to str
            Complete environment of the stage process.
        log_file : pathlib.Path
            Destination of the complete combined process output.

        Returns
        -------
        StageResult
            Outcome of the stage. An implementation must report an infrastructure failure with its
            own status, not as a passed check.
        """
        ...


@dataclass(frozen=True)
class GateRun:
    """Store the outcome of the pre-release stages until the final report is written.

    The final report is written after the private execution folder has been removed, so this
    record keeps everything that the report needs from that folder.

    Parameters
    ----------
    started_at : str
        Start time of the run, with its time-zone offset.
    mode : str
        ``"release"`` or ``"diagnostic"`` (a run that skipped at least one stage).
    release_support : bool
        Whether the plan requires the support stages.
    stages : tuple of StageResult
        Stage outcomes in run order.
    projects : tuple of str
        Distribution names of the candidate. They are read before the candidate is removed,
        because the archive verdict needs them.
    stop : tuple of (int, str) or None
        Exit status and message of a run that stopped early, because of an unknown stage
        name or a stage that did not pass. None means that no stage stopped the run; the
        final report then decides the exit status.
    interruption : BaseException or None, default=None
        Exception that interrupted a stage, such as ``KeyboardInterrupt`` or a failure of the
        stage executor. The caller raises it again after the final report. None means that
        no stage was interrupted.
    """

    started_at: str
    mode: str
    release_support: bool
    stages: tuple[StageResult, ...]
    projects: tuple[str, ...]
    stop: tuple[int, str] | None
    interruption: BaseException | None = None


@dataclass
class _OutputCopy:
    """Record the outcome of the stage-output copy that a reader thread makes.

    Attributes
    ----------
    reached_end : bool, default=False
        True when the copy read the end of the output.
    error : str or None, default=None
        First failure that left the stage log incomplete. None means no failure.
    """

    reached_end: bool = False
    error: str | None = None


class ExecutionPathError(ValueError):
    """Report an execution folder path too long for compiled libraries on Windows."""


def dated_artifact_root(lane: str, python_root: Path = PYTHON_ROOT) -> Path:
    """Return the path of a new run folder ``.artifacts/YYYY-MM-DD-HH-MM-SS_<lane>``.

    Parameters
    ----------
    lane : str
        Short name of the check lane, such as ``"tests"``, ``"local-quality"``, or
        ``"pre-release"``.
    python_root : pathlib.Path, default=PYTHON_ROOT
        Workspace whose ignored ``.artifacts`` folder receives the run folder. The default
        is the workspace that contains ``tooling``.

    Returns
    -------
    pathlib.Path
        Folder path with the local start time, to the second. The folder is not created.

    Notes
    -----
    The runners create this folder with ``exist_ok=False``, so that each run keeps its own
    reports and logs. Two runs of one lane that start within the same second get the same
    path, and the second one stops with an error.
    """
    return python_root / ".artifacts" / f"{datetime.now():%Y-%m-%d-%H-%M-%S}_{lane}"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser of the pre-release checks."""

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
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--skip-stage",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Skip a stage by its printed name. Repeatable. Any skipped stage makes "
            "the report diagnostic rather than a passed package check."
        ),
    )
    selection.add_argument(
        "--rerun-failed",
        action="store_true",
        help=(
            "Run only the failed stage on a fresh snapshot. This diagnostic uses the "
            "--release-support and --environment-root settings of the failed run."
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
    """Create a private execution folder and remove it when the ``with`` block exits.

    The removal also runs after an exception and removes only the folder that this context
    created. On Windows, a short folder path leaves room below the 260-character path limit
    for installed compiled libraries and nested test environments.

    Parameters
    ----------
    parent : pathlib.Path or None, default=None
        Parent of the new folder. None uses the parent that an enclosing qualification
        process recorded (``DESIGNOPTPY_QUALIFICATION_STORAGE_PARENT`` when
        ``DESIGNOPTPY_QUALIFICATION`` is ``"1"``), or else the system temporary folder.
    windows : bool or None, default=None
        Whether to enforce the Windows path limit. None follows the current platform.
    source : mapping of str to str or None, default=None
        Environment that can hold the parent of an enclosing qualification. None reads
        :data:`os.environ` without changing it.

    Yields
    ------
    pathlib.Path
        Absolute private folder for Nox environments and temporary files.

    Raises
    ------
    ExecutionPathError
        If the Windows path limit applies and the folder path is longer than
        ``WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS``.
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
    """Return the filesystem-link support failures, or an empty list when the links work.

    The containment tests need operating-system links, so missing support fails the
    qualification. On Windows, the function checks directory junctions and hard links. On
    Portable Operating System Interface (POSIX) systems, it checks directory symbolic links.
    It creates the links in a temporary folder and removes that folder.

    Returns
    -------
    list of str
        One diagnostic with guidance, or an empty list.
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
    """Return the release-metadata errors of a workspace, or an empty list.

    The function reads the ``pyproject.toml`` files of the root, ``packages/*``, and
    ``apps/*``. Each distribution can use its own version.

    Parameters
    ----------
    python_root : pathlib.Path
        Workspace root.

    Returns
    -------
    list of str
        One message per unreadable project name or version, duplicated distribution name,
        version that is not valid or not canonical under Python Enhancement Proposal (PEP)
        440, and missing root license file (``REQUIRED_METADATA_FILES``). An unreadable root
        project gives only its own message.
    """

    errors: list[str] = []

    def _toml_project(path: Path) -> tuple[str, str] | None:
        """Return the project name and version of a metadata file, or None if one is unreadable."""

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
        """Append an error when ``version`` is not valid or not canonical PEP 440 spelling."""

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

    for name in REQUIRED_METADATA_FILES:
        if not (python_root / name).is_file():
            errors.append(f"Required release metadata file is missing: {name}")

    return errors


def _run_metadata_check(python_root: Path) -> int:
    """Print the release-metadata errors and return 0 when there is none, otherwise 1."""

    errors = release_metadata_errors(python_root)
    for error in errors:
        print(f"FAIL {error}", file=sys.stderr)
    if errors:
        return 1
    print("Release metadata is consistent.")
    return 0


def _console_script(name: str) -> str:
    """Return the console script ``name`` beside the active interpreter, or the bare name."""

    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    return str(candidate) if candidate.is_file() else name


def locked_environment_command(python_root: Path = PYTHON_ROOT) -> tuple[str, ...]:
    """Return the uv command that checks that the project metadata and ``uv.lock`` agree.

    The check rejects stale dependency metadata before the isolated sessions export the lock.
    It needs no version-control metadata.

    Parameters
    ----------
    python_root : pathlib.Path, default=PYTHON_ROOT
        Workspace that holds ``uv.lock``.

    Returns
    -------
    tuple of str
        Command arguments. No command runs here.
    """

    return (_console_script("uv"), "lock", "--project", str(python_root), "--check")


def qualification_environment(
    artifact_root: Path,
    source: Mapping[str, str] | None = None,
    *,
    environment_root: Path | None = None,
) -> dict[str, str]:
    """Return a child-process environment bound to the active Python environment.

    The function removes the inherited settings in ``UNTRUSTED_STAGE_ENVIRONMENT_KEYS``, which
    could redirect the project, the interpreter, or the test selection. Thus ambient settings
    cannot change what a strict check runs.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Artifact folder of the run. The stages put the tested archives in its
        ``distributions`` folder. Without ``environment_root``, it also holds the default
        pip and Matplotlib caches.
    source : mapping of str to str or None, default=None
        Environment to copy. None copies :data:`os.environ`.
    environment_root : pathlib.Path or None, default=None
        Private execution folder for temporary files and caches. Its parent is recorded, so
        that a nested qualification creates its storage beside it. None keeps the default
        temporary folder and caches, and records no parent.

    Returns
    -------
    dict of str to str
        New environment whose virtual environment is :data:`sys.prefix`.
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
    log_file: Path,
) -> StageResult:
    """Run one stage command until it ends and keep its complete log.

    The command runs in its own process tree, which is killed after the command exits and
    after cancellation. Cancellation propagates after that cleanup. The
    output reaches the console and ``log_file`` through a tee (see the module docstring). A
    failed console write does not affect the result.

    Parameters
    ----------
    name : str
        Stage name, printed before and after the run.
    command : tuple of str
        Executable and arguments.
    environment : dict of str to str
        Child environment. ``DESIGNOPTPY_CANDIDATE_WORKSPACE`` selects the working folder;
        without it, the command runs in the current workspace.
    log_file : pathlib.Path
        Destination of the combined output. Its parent folder is created.

    Returns
    -------
    StageResult
        Outcome with status ``passed``, ``failed``, or ``infrastructure_failed`` (see
        :class:`StageResult`). A log that misses output gives ``infrastructure_failed`` with
        the exit status kept. The output counts as missed when
        a log write fails or the copy does not reach the end of the output within
        ``OUTPUT_DRAIN_SECONDS`` after the stage.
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
                return_code = process.wait()
            status = "passed" if return_code == 0 else "failed"
        # TimeoutError is a subclass of OSError, so it is handled first. It comes from the
        # process cleanup: the tooling could not confirm that every stage process ended.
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
        log_tail=log_tail,
        started_at=started_at,
        finished_at=_timestamp(),
    )


def _copy_output(source: IO[bytes], log_stream: IO[bytes], copy: _OutputCopy) -> None:
    """Copy stage output to the stage log and to the console until the output ends.

    The two destinations fail independently. A failed log write is recorded in ``copy``, and
    the copy to the console continues. A failed console write stops only the console copy. In
    both cases, the reader keeps reading until the end of the output. A pipe holds a limited
    number of bytes, and a stage that writes to a full pipe waits; continued reading prevents
    that wait. The end of the output arrives when every process of the stage has closed the
    pipe.

    Parameters
    ----------
    source : binary file object
        Read end of the pipe that receives the combined stage output.
    log_stream : binary file object
        Open stage log. Each piece is written unchanged and flushed, so the log can be read
        while the stage runs.
    copy : _OutputCopy
        Receives the outcome. A failed read of the pipe is recorded and ends the copy.

    Notes
    -----
    ``os.read`` returns the bytes that are available, up to ``OUTPUT_CHUNK_BYTES``, so
    progress without a line end, such as pytest dots, appears at once.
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
    """Return the final lines of a stage log, or an empty tuple if the file cannot be read.

    Parameters
    ----------
    log_file : pathlib.Path
        UTF-8 log. Invalid bytes become replacement characters.
    maximum_lines : int, default=20
        Positive number of final lines to return.

    Returns
    -------
    tuple of str
        Lines without line terminators.
    """

    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    return tuple(lines[-maximum_lines:])


def _timestamp() -> str:
    """Return the local time to the second, with its time-zone offset, so that it is absolute."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _tool_versions() -> dict[str, str | None]:
    """Return the installed version of each named tool and dependency; None if not installed."""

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


def _nox_command(nox_environment_root: Path, session: str) -> tuple[str, ...]:
    """Return the command that runs one Nox session in a private environment.

    Parameters
    ----------
    nox_environment_root : pathlib.Path
        Folder in which Nox creates its isolated environments.
    session : str
        Nox session name.

    Returns
    -------
    tuple of str
        Command arguments for the current interpreter.
    """

    return (sys.executable, "-m", "nox", "--envdir", str(nox_environment_root), "-s", session)


def stage_status(result: StageResult) -> str:
    """Return the verdict status of a finished stage from its executor result.

    Parameters
    ----------
    result : StageResult
        Result of a stage executor.

    Returns
    -------
    str
        ``infrastructure_failed`` when the executor reported it; otherwise ``passed`` for exit
        status 0 and ``failed`` for any other status.

    Notes
    -----
    A cleanup failure keeps its own status, so that the report does not turn it into an
    ordinary failure or a pass. Controlled executors in tests return only an exit status, so
    the other statuses come from that status.
    """
    if result.status == "infrastructure_failed":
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
        Sorted file names, or an empty list when the folder does not exist. Every file is
        listed, so an unexpected file makes the archive set incomplete.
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
    release_support: bool = False,
) -> bool:
    """Return whether every required stage passed and the archives form a complete set.

    Parameters
    ----------
    mode : str
        Run mode. Only ``"release"`` can pass.
    stages : sequence of StageResult
        Stage outcomes.
    archives : sequence of str
        File names in the ``distributions`` folder of the run.
    projects : iterable of str
        Distribution names of the candidate.
    release_support : bool, default=False
        Require all support stages in addition to the package stages.

    Returns
    -------
    bool
        True only when every planned stage identifier occurs once among the
        required stages, every required stage passed with exit status 0 and no error, and the
        archives are exactly one wheel and one source archive of the same version per project
        (see
        :func:`tooling.distributions.matching_artifact_pairs`).
    """

    required_stages = tuple(stage for stage in stages if stage.required)
    selected_ids = [stage.stage_id for stage in required_stages]
    required_ids = REQUIRED_STAGE_IDS + (SUPPORT_STAGE_IDS if release_support else ())
    if (
        mode != RELEASE_QUALIFICATION_MODE
        or set(required_ids) != set(selected_ids)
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
    """Return the package stages and, if selected, the release-support stages.

    The package stages build the candidate, install the exact archives, and run a short smoke
    test of public functions. The slow stage runs the tests marked ``slow``, such as
    fresh-process imports and complete example scripts, which the ordinary behavior suite
    deselects. The support stages install the built wheels and run the component behavior
    tests on each selected Python runtime (see :mod:`tooling.runtimes`) and at the edges of
    the dependency ranges.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Folder that receives the logs and the tested archives.
    environment_root : pathlib.Path or None, default=None
        Private execution folder for the Nox environments. None uses
        ``artifact_root / ".nox"``.
    release_support : bool, default=False
        Whether to add the security, runtime, and dependency-range stages.
    python_root : pathlib.Path, default=PYTHON_ROOT
        Source workspace for the metadata and package commands. Real runs pass the private
        candidate.

    Returns
    -------
    tuple of StageDefinition
        Stages in run order. Building them runs no command.
    """

    nox_root = artifact_root / ".nox" if environment_root is None else environment_root
    pre_release = str(python_root / "run_pre_release_checks.py")
    prerequisites: tuple[StageDefinition, ...] = (
        StageDefinition(
            "metadata",
            "Release metadata consistency",
            (sys.executable, pre_release, "--check-metadata"),
        ),
        StageDefinition(
            "lock",
            "Dependency lock consistency",
            locked_environment_command(python_root),
        ),
        StageDefinition(
            "prerequisites",
            "Filesystem containment prerequisites",
            (sys.executable, pre_release, "--check-prerequisites"),
        ),
        StageDefinition(
            "publication-policy",
            "Publication source licensing and metadata",
            (sys.executable, "-m", "tooling.repository_policy", "--publication"),
        ),
    )
    if release_support:
        prerequisites += (
            StageDefinition(
                "security",
                "Source and dependency security",
                _nox_command(nox_root, "security"),
            ),
        )
    packages = (
        StageDefinition(
            "base-install",
            "Base library optional-dependency boundary",
            _nox_command(nox_root, "base_install"),
        ),
        StageDefinition(
            "artifacts",
            "Wheel and sdist installed behavior",
            _nox_command(nox_root, "package"),
        ),
    )
    environments: list[StageDefinition] = []
    if release_support:
        for boundary in ("minimum", "latest"):
            session = f"dependencies-{boundary}"
            environments.append(
                StageDefinition(
                    session,
                    f"{boundary.capitalize()} compatible dependencies",
                    _nox_command(nox_root, session),
                )
            )
        for runtime in selected_python_versions(declared_python_support(python_root)):
            session = f"matrix-{runtime}"
            environments.append(
                StageDefinition(
                    session, f"Python {runtime} support", _nox_command(nox_root, session)
                )
            )
    slow = StageDefinition(
        "slow-tests", "Slow end-to-end behavior tests", _nox_command(nox_root, "slow")
    )
    return (*prerequisites, *packages, *environments, slow)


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
    release_support: bool = False,
    terminal_failure: Mapping[str, str] | None = None,
) -> dict[str, ReportValue]:
    """Write the run report and return its content.

    Parameters
    ----------
    report_file : pathlib.Path
        Report destination in the artifact folder. The archives are read from its
        ``distributions`` folder.
    started_at, finished_at : str or None
        Timestamps of the run. A ``finished_at`` of None writes a progress report, which
        cannot pass.
    mode : str
        ``"release"`` or ``"diagnostic"``. A diagnostic run cannot pass.
    stages : sequence of StageResult
        Stage outcomes in run order.
    projects : sequence of str
        Distribution names of the candidate. They define the complete archive set.
    release_support : bool, default=False
        Whether the plan requires the support stages.
    terminal_failure : mapping of str to str or None, default=None
        Exception type and message of a failure after the stages ended, such as a failed
        removal of the private execution folder. A report with a terminal failure cannot
        pass. None means that no such failure occurred.

    Returns
    -------
    dict of str to ReportValue
        The written report. ``passed`` and ``package_checks_passed`` hold the package verdict
        (see :func:`are_package_checks_passed`). ``support_qualified`` also requires a
        release-support plan. ``diagnostic_succeeded`` is true for a finished run
        without a terminal failure in which at least one stage passed and every stage passed
        or was skipped. ``archives`` lists the files in ``distributions``; it is empty in a
        progress report. ``environment`` records the Python version, the platform, and the
        tool versions.
    """

    archives = (
        retained_archive_names(report_file.parent / "distributions")
        if finished_at is not None
        else []
    )
    completed = finished_at is not None and terminal_failure is None
    package_checks_passed = completed and are_package_checks_passed(
        mode, stages, archives, projects=projects, release_support=release_support
    )
    payload: dict[str, ReportValue] = {
        "mode": mode,
        "release_support": release_support,
        "started_at": started_at,
        "finished_at": finished_at,
        "passed": package_checks_passed,
        "package_checks_passed": package_checks_passed,
        "support_qualified": package_checks_passed and release_support,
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

    The function prints the artifact folder before the first stage.

    Parameters
    ----------
    argv : sequence of str or None, default=None
        Command-line arguments without the executable name. None reads :data:`sys.argv`.
    stage_executor : StageExecutor or None, default=None
        Function that runs one stage. None runs the real commands on a private candidate.

    Returns
    -------
    int
        0 when the package checks pass, or when a diagnostic run completes (it never passes
        the package checks). A stage that did not pass gives its nonzero exit status, or 1
        when that status is missing or 0, for example after a failed process cleanup or an
        incomplete log. Missing or incomplete archives give 1. An unknown stage name, an
        artifact folder that already holds a report, an existing default artifact folder,
        and an over-long Windows execution path give 2.

    Raises
    ------
    BaseException
        Cancellation or a failure of the stage executor propagates after the private
        execution folder is removed and the final report records the interrupted stage. A
        failure of that removal propagates after the report records it under
        ``terminal_failure``. If a stage was also interrupted, the report keeps both errors,
        and the stage exception is the cause of the cleanup exception.
    """

    options = _parser().parse_args(argv)
    if options.check_metadata:
        return _run_metadata_check(PYTHON_ROOT)
    if options.check_prerequisites:
        errors = qualification_prerequisite_errors()
        for error in errors:
            print(error, file=sys.stderr)
        return int(bool(errors))
    if options.rerun_failed:
        _apply_failed_run(options)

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
                release_support=run.release_support,
                terminal_failure={"type": type(error).__name__, "error": str(error)},
            )
            if run.interruption is not None:
                # Keep the stage exception in the traceback of the cleanup failure.
                raise error from run.interruption
        raise
    return _finish_run(run, report_file)


def _finish_run(run: GateRun, report_file: Path) -> int:
    """Write the final report after the storage removal, print the outcome, and return a status.

    Parameters
    ----------
    run : GateRun
        Outcome of the run.
    report_file : pathlib.Path
        Destination of the final report.

    Returns
    -------
    int
        The early-stop status of a stopped run. Otherwise 0 for passed package checks or a
        completed diagnostic run, and 1 when the archive set is incomplete.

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
        release_support=run.release_support,
    )
    failed = [
        stage.stage_id
        for stage in run.stages
        if stage.status in {"failed", "cancelled", "infrastructure_failed"}
    ]
    omitted = [stage.stage_id for stage in run.stages if stage.status in {"skipped", "not_run"}]
    reused = [stage.stage_id for stage in run.stages if stage.reused_wheels]
    print(f"Failed stages: {', '.join(failed) or 'none'}")
    print(f"Omitted stages: {', '.join(omitted) or 'none'}")
    print(f"Stages that reused candidate wheels: {', '.join(reused) or 'none'}", flush=True)
    if run.interruption is not None:
        raise run.interruption
    if run.stop is not None:
        status, message = run.stop
        print(f"\n{message}\nReport: {report_file}", file=sys.stderr, flush=True)
        return status
    # No stage failed, so an earlier failure record no longer describes the work to repeat.
    LAST_FAILED_RUN_FILE.unlink(missing_ok=True)
    if run.mode != RELEASE_QUALIFICATION_MODE:
        print(f"\nDiagnostic run completed; the package checks did not pass: {report_file}")
        return 0
    if not final["package_checks_passed"]:
        print(
            "\nThe required stages or the wheel and source archive pairs are incomplete. "
            f"Report: {report_file}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    print(f"\nPre-release checks passed. Report: {report_file}", flush=True)
    return 0


def record_failed_run(options: argparse.Namespace, failed_stage: str) -> None:
    """Keep the failed stage selection for a diagnostic retry.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options of the run that failed.
    failed_stage : str
        Identifier of the failed stage.
    """
    root = options.environment_root
    record = {
        "release_support": bool(options.release_support),
        "environment_root": None if root is None else str(root),
        "failed_stage": failed_stage,
    }
    LAST_FAILED_RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_FAILED_RUN_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _apply_failed_run(options: argparse.Namespace) -> None:
    """Apply the record of :func:`record_failed_run` to the options of a ``--rerun-failed`` run.

    An explicit ``--environment-root`` of this run wins.

    Raises
    ------
    SystemExit
        If the record is missing.
    """
    try:
        record = json.loads(LAST_FAILED_RUN_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _parser().error(f"no failed run is recorded in {LAST_FAILED_RUN_FILE}")
    options.release_support = options.release_support or bool(record["release_support"])
    if options.environment_root is None and record["environment_root"] is not None:
        options.environment_root = Path(record["environment_root"])
    options.failed_stage = record.get("failed_stage")


def _execute_gate(
    options: argparse.Namespace,
    artifact_root: Path,
    environment_root: Path,
    stage_executor: StageExecutor | None,
) -> GateRun:
    """Run the selected stages in order and return the outcome for the final report.

    A real run (no ``stage_executor``) first copies the source into a private candidate,
    unless a skip name is unknown or every stage is skipped. The function rewrites the
    progress report after each stage. An exception of a stage, including cancellation, is
    returned in ``interruption`` instead of raised, so that the caller can remove the private
    folder and write the final report before it raises the exception again.

    Parameters
    ----------
    options : argparse.Namespace
        Parsed options for release support, skipped stages and diagnostic retries.
    artifact_root : pathlib.Path
        Existing artifact folder for the reports, the stage logs, and the archives.
    environment_root : pathlib.Path
        Private execution folder. The caller owns it and removes it.
    stage_executor : StageExecutor or None
        Function that runs one stage. None runs :func:`run_stage` on the private candidate.

    Returns
    -------
    GateRun
        Stage outcomes, candidate distribution names, early-stop status, and interruption.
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
    if options.rerun_failed:
        if options.failed_stage not in {stage.stage_id for stage in definitions}:
            _parser().error("the failed stage is unavailable in this plan. Run a fresh check.")
        skipped = {stage.name for stage in definitions if stage.stage_id != options.failed_stage}
    mode = DIAGNOSTIC_MODE if skipped or options.rerun_failed else RELEASE_QUALIFICATION_MODE
    stages = [
        StageResult(
            name=definition.name,
            command=definition.command,
            duration_seconds=0.0,
            return_code=None,
            stage_id=definition.stage_id,
            required=definition.required,
            status="skipped" if definition.name in skipped else "not_run",
        )
        for definition in definitions
    ]
    started_at = _timestamp()

    def outcome(stop: tuple[int, str] | None, interruption: BaseException | None = None) -> GateRun:
        """Return the current stage outcomes as the record for the final report."""
        return GateRun(
            started_at, mode, options.release_support, tuple(stages), projects, stop, interruption
        )

    def report_progress() -> None:
        """Record the plan and all available stage outcomes before the next stage."""
        write_report(
            report_file,
            started_at=started_at,
            finished_at=None,
            mode=mode,
            stages=stages,
            projects=projects,
            release_support=options.release_support,
        )

    print("=== DesignOptPy local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    if unknown:
        return outcome((2, f"Unknown --skip-stage name(s): {', '.join(sorted(unknown))}."))
    print(f"Planned stages ({mode}):")
    for stage in stages:
        action = "omit" if stage.status == "skipped" else "run"
        print(f"  {action} {stage.stage_id} - {stage.name}", flush=True)
    report_progress()
    archive_stage: int | None = None
    for index, definition in enumerate(definitions):
        if definition.name in skipped:
            continue
        marker = environment_root / f"{definition.stage_id}.reused"
        stage_environment = environment.copy()
        if definition.stage_id.startswith(("dependencies-", "matrix-")):
            stage_environment["DESIGNOPTPY_WHEEL_REUSE_MARKER"] = str(marker)
            if archive_stage is None:
                # A diagnostic without a package build must create its own wheels.
                stage_environment.pop("DESIGNOPTPY_ARTIFACT_DIR")
        stage_started = time.perf_counter()
        try:
            result = execute(
                definition.name,
                definition.command,
                stage_environment,
                log_file=artifact_root / "logs" / f"{definition.stage_id}.log",
            )
        except BaseException as exception:
            stages[index] = replace(
                stages[index],
                duration_seconds=round(time.perf_counter() - stage_started, 3),
                finished_at=_timestamp(),
                error=f"{type(exception).__name__}: {exception}",
                reused_wheels=marker.is_file(),
                status="cancelled"
                if isinstance(exception, KeyboardInterrupt)
                else "infrastructure_failed",
            )
            # Progress report: it keeps the interrupted stage if the folder removal stalls.
            report_progress()
            return outcome(None, exception)
        stages[index] = replace(
            result,
            stage_id=definition.stage_id,
            required=definition.required,
            status=stage_status(result),
            reused_wheels=marker.is_file(),
        )
        if stages[index].status != "passed":
            record_failed_run(options, definition.stage_id)
            message = (
                f"Pre-release checks failed at '{definition.name}'.\n"
                "Run only this stage again on a fresh snapshot (a diagnostic run):\n"
                "uv run python run_pre_release_checks.py --rerun-failed"
            )
            return outcome((result.return_code or 1, message))
        if definition.stage_id == "artifacts":
            archive_stage = index
        report_progress()
    if stage_executor is None and archive_stage is not None:
        try:
            verify_candidate_archives(candidate_root, artifact_root / "distributions")
        except (OSError, ValueError) as error:
            stage = stages[archive_stage]
            stages[archive_stage] = replace(stage, status="failed", error=str(error))
            record_failed_run(options, stage.stage_id)
            return outcome((1, f"Candidate archive verification failed: {error}"))
    return outcome(None)


if __name__ == "__main__":
    raise SystemExit(main())
