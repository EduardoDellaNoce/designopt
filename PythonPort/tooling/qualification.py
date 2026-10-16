"""Run the DesignOpt Python package checks locally and retain their reports.

``run_pre_release_checks.py`` calls ``main``. The run copies the current source into a
private candidate folder, then runs each stage on that candidate in a fixed order:
release metadata, the dependency lock, filesystem link support, source licenses, the base
installation, and the built archives. ``--release-support`` adds security, the selected
Python runtimes, and the dependency-range edges. The first failing stage stops the run.

Each stage runs one command in its own process tree with a deadline. Its complete output
goes to ``logs/<stage>.log`` below the artifact folder. After each stage the run rewrites
``pre-release-report.json``. The archive stage leaves the tested wheels and source archives
in ``distributions/`` with their digests in ``distributions/SHA256SUMS``.

The report field ``package_checks_passed`` is true only when every required stage passed in
release mode and ``SHA256SUMS`` names one matching wheel and source archive for each
distribution, with digests that match the files. A skipped stage makes the run a diagnostic
run, which cannot pass. ``support_qualified`` adds the support stages to that condition.
The checks do not run the behavior test suite or the static quality checks; run those
separately.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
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
import time
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Protocol

from packaging.version import InvalidVersion, Version

from tooling.distributions import (
    discover_distributions,
    matching_artifact_pairs,
    verified_archives,
)
from tooling.process_tree import owned_process
from tooling.runtimes import declared_python_support, selected_python_versions

PYTHON_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = (
    PYTHON_ROOT / "artifacts" / ("pre-release-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
)
QUALIFICATION_POLICY_VERSION = "7"
RELEASE_QUALIFICATION_MODE = "release"
DIAGNOSTIC_MODE = "diagnostic"
# Reserve path space for dependency dynamic-link libraries (DLLs).
# A 100-character root, observed 114-character library suffix, and 21-character
# session suffix leave 25 characters below the Windows 260-character limit.
WINDOWS_EXECUTION_ROOT_MAX_CHARACTERS = 100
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
        could not start. None means no process outcome exists.
    error : str or None, optional
        Failure context. None means no error was recorded.
    stage_id : str, optional
        Stage identifier used in log names and in the verdict.
    required : bool, optional
        Whether this stage must pass for the package checks to pass.
    status : str, optional
        ``passed``, ``failed``, ``timed_out``, ``skipped``, ``not_run``, ``cancelled``, or
        ``infrastructure_failed``.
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
        """Execute a stage and return its process outcome and log location."""
        ...


class ExecutionPathError(ValueError):
    """Report execution paths that exceed the Windows compiled-library path budget."""


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local pre-release qualification."""

    parser = argparse.ArgumentParser(
        description="Run the DesignOpt Python package checks locally.",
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
    if parent is None and ambient.get("DESIGNOPT_QUALIFICATION") == "1":
        inherited = ambient.get("DESIGNOPT_QUALIFICATION_STORAGE_PARENT")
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

    On Windows, check directory junctions and hard links. On Portable Operating System
    Interface (POSIX) systems, check directory symbolic links. Use temporary paths and remove
    them after inspection. Containment tests require these operating-system links, so missing
    support fails qualification.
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
        missing files. Each distribution can use an independent version.

    Notes
    -----
    Validate canonical version spelling and each distribution changelog. Candidate
    generation uses the umbrella distribution version for citation metadata.
    """

    errors: list[str] = []

    def _toml_project(path: Path) -> tuple[str, str] | None:
        """Return the project name and version from its metadata file, or None."""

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
    """Return the console-script path beside the active Python interpreter, or the bare name."""

    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    return str(candidate) if candidate.is_file() else name


def locked_environment_command(python_root: Path = PYTHON_ROOT) -> tuple[str, ...]:
    """Return the uv command that checks that metadata and ``uv.lock`` agree.

    The check rejects stale dependency metadata before isolated sessions export the lock.
    It reads the selected workspace and needs no version-control metadata.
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
        Child environment. ``DESIGNOPT_CANDIDATE_WORKSPACE`` selects the working directory;
        otherwise the command runs in the current Python workspace.
    timeout_seconds : int
        Deadline of the command. It bounds the operation, not algorithm speed.
    log_file : pathlib.Path
        Destination of the combined command output. Its parent folder is created.

    Returns
    -------
    StageResult
        Exit status, log, duration, and, after a failure, the final log lines.
        A timeout returns status 124, and a command that cannot start returns 127.

    Notes
    -----
    The command runs in its own process tree (see ``tooling.process_tree``). The tree is
    killed after the command exits, after the deadline, and after cancellation, so no
    process of the stage outlives it. Cancellation propagates after the cleanup.
    """

    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    started_at = _timestamp()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(environment.get("DESIGNOPT_CANDIDATE_WORKSPACE", str(PYTHON_ROOT)))
    error = None
    try:
        with (
            log_file.open("w", encoding="utf-8", errors="replace") as log_stream,
            owned_process(command, cwd=workspace, env=environment, stdout=log_stream) as process,
        ):
            return_code = process.wait(timeout=timeout_seconds)
        status = "passed" if return_code == 0 else "failed"
    except subprocess.TimeoutExpired:
        return_code, status = 124, "timed_out"
        error = f"stage exceeded its {timeout_seconds}-second timeout"
    except OSError as exception:
        return_code, status, error = 127, "failed", str(exception)
    duration = round(time.perf_counter() - started, 3)
    log_tail = () if status == "passed" else _read_log_tail(log_file)
    if error is not None:
        print(error, file=sys.stderr, flush=True)
    if log_tail:
        print("--- log tail ---", file=sys.stderr, flush=True)
        print("\n".join(log_tail), file=sys.stderr, flush=True)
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


def _read_log_tail(log_file: Path, maximum_lines: int = 20) -> tuple[str, ...]:
    """Return the final lines of a stage log; the complete log stays in its file."""

    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    return tuple(lines[-maximum_lines:])


def _timestamp() -> str:
    """Return the local time with its time-zone offset, so the record is absolute."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _tool_versions() -> dict[str, str | None]:
    """Return installed qualification-tool and numerical-dependency versions.

    None records that a distribution is not installed.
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


def _nox_command(nox_environment_root: Path, *sessions: str) -> tuple[str, ...]:
    """Return the command that runs Nox sessions in this run's private environment folder.

    A Nox session runs named commands in an isolated Python environment.
    """

    return (sys.executable, "-m", "nox", "--envdir", str(nox_environment_root), "-s", *sessions)


def are_package_checks_passed(
    mode: str,
    stages: Sequence[StageResult],
    artifacts: Sequence[Mapping[str, str]],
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
    artifacts : sequence of mapping
        Archive records with a ``file`` name, read from a verified ``SHA256SUMS``.
    projects : iterable of str
        Distribution names of the candidate.

    Returns
    -------
    bool
        True when each required stage occurs once and passed with status zero, and each
        project has one wheel and one source archive of the same version.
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
    return matching_artifact_pairs((artifact["file"] for artifact in artifacts), projects)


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

    Notes
    -----
    Package stages build the candidate source, install the exact archives, and run a short
    smoke test of public functions. Support stages install the built wheels and run the
    component behavior tests on each declared Python runtime and at the dependency-range
    edges.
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


# Stage definitions determine the verdict. Constructing them starts no process.
REQUIRED_STAGE_IDS = tuple(
    stage.stage_id for stage in stage_commands(DEFAULT_ARTIFACT_ROOT) if stage.required
)
SUPPORT_STAGE_IDS = tuple(
    stage.stage_id
    for stage in stage_commands(DEFAULT_ARTIFACT_ROOT, release_support=True)
    if stage.stage_id not in REQUIRED_STAGE_IDS
)


def write_report(
    report_file: Path,
    *,
    started_at: str,
    finished_at: str | None,
    mode: str,
    stages: Sequence[StageResult],
    candidate_root: Path,
) -> dict[str, Any]:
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
    candidate_root : pathlib.Path
        Source whose archives were tested. Its distributions define the complete set.

    Notes
    -----
    The ``artifacts`` list comes from ``distributions/SHA256SUMS`` after each digest is
    compared with its file. If that comparison fails, the list is empty and
    ``artifact_error`` names the reason, so the package checks cannot pass.
    """

    artifacts: list[dict[str, str]] = []
    artifact_error = None
    if finished_at is not None:
        try:
            records = verified_archives(report_file.parent / "distributions")
            artifacts = [{"file": name, "sha256": digest} for name, digest in records.items()]
        except (OSError, ValueError) as error:
            artifact_error = str(error)
    projects = tuple(project.name for project in discover_distributions(candidate_root))
    package_checks_passed = finished_at is not None and are_package_checks_passed(
        mode, stages, artifacts, projects=projects
    )
    support_qualified = package_checks_passed and set(SUPPORT_STAGE_IDS).issubset(
        stage.stage_id for stage in stages if stage.status == "passed"
    )
    payload: dict[str, Any] = {
        "qualification_policy_version": QUALIFICATION_POLICY_VERSION,
        "mode": mode,
        "started_at": started_at,
        "finished_at": finished_at,
        "passed": package_checks_passed,
        "package_checks_passed": package_checks_passed,
        "support_qualified": support_qualified,
        "diagnostic_succeeded": finished_at is not None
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
        "artifacts": artifacts,
    }
    if artifact_error is not None:
        payload["artifact_error"] = artifact_error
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
        run never passes the package checks. A failed stage returns its process status.
        Unknown stage names and an over-long Windows execution path return two. Missing or
        incomplete archive evidence returns one.

    Raises
    ------
    BaseException
        Cancellation or an infrastructure failure propagates after the report records the
        interrupted stage.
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
    try:
        with qualification_storage(options.environment_root) as environment_root:
            return _execute_gate(options, artifact_root, environment_root, stage_executor)
    except ExecutionPathError as error:
        print(error, file=sys.stderr)
        return 2


def _execute_gate(
    options: argparse.Namespace,
    artifact_root: Path,
    environment_root: Path,
    stage_executor: StageExecutor | None,
) -> int:
    """Run the selected stages in order, rewrite the report after each, and return a status.

    Copy the source into a private candidate first, so that every stage checks the same bytes
    even when the working tree changes during the run.
    """

    execute = run_stage if stage_executor is None else stage_executor
    report_file = artifact_root / "pre-release-report.json"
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
        environment["DESIGNOPT_CANDIDATE_WORKSPACE"] = str(candidate_root)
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

    def report(*, finished: bool) -> dict[str, Any]:
        """Write the report with the current stage outcomes."""
        return write_report(
            report_file,
            started_at=started_at,
            finished_at=_timestamp() if finished else None,
            mode=mode,
            stages=stages,
            candidate_root=candidate_root,
        )

    print("=== DesignOpt Python local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    if unknown:
        report(finished=True)
        print(f"Unknown --skip-stage name(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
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
            report(finished=True)
            raise
        stages[index] = replace(
            result,
            stage_id=definition.stage_id,
            required=definition.required,
            status="timed_out"
            if result.status == "timed_out"
            else ("passed" if result.return_code == 0 else "failed"),
        )
        if result.return_code != 0:
            report(finished=True)
            print(
                f"\nPre-release checks failed at '{definition.name}'. Report: {report_file}",
                file=sys.stderr,
                flush=True,
            )
            return result.return_code if result.return_code is not None else 1
        report(finished=False)

    final = report(finished=True)
    if mode != RELEASE_QUALIFICATION_MODE:
        print(f"\nDiagnostic run completed; the package checks did not pass: {report_file}")
        return 0
    if not final["package_checks_passed"]:
        print(
            "\nEvery stage passed, but SHA256SUMS does not verify a complete archive set "
            f"({final.get('artifact_error', 'incomplete set')}). Report: {report_file}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    print(f"\nPre-release checks passed. Report: {report_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
