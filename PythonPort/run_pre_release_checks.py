"""Run the complete DesignOpt Python quality gate on the local machine.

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
import time
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from packaging.version import InvalidVersion, Version

PYTHON_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = PYTHON_ROOT / "artifacts" / "pre-release"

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
class _StageResult:
    """Serializable outcome of one local pre-release stage."""

    name: str
    command: tuple[str, ...]
    duration_seconds: float
    return_code: int
    error: str | None = None


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the composed local gate."""

    parser = argparse.ArgumentParser(
        description="Run the complete DesignOpt Python pre-release gate locally.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Report and coverage directory (default: PythonPort/artifacts/pre-release).",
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
        help="Skip a stage by its printed name. Repeatable.",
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
    return parser


def _release_metadata_errors(python_root: Path) -> list[str]:
    """Return every tracked release-metadata inconsistency, or an empty list.

    Parameters
    ----------
    python_root : pathlib.Path
        Root of the PythonPort workspace.

    Returns
    -------
    list of str
        Human-readable descriptions of invalid versions, inconsistent
        distribution-local metadata, or missing files. Distribution versions
        are intentionally independent. ``CITATION.cff`` follows only the
        metadata-only ``designopt`` umbrella version.
    """

    errors: list[str] = []

    def _toml_project(path: Path) -> tuple[str, str] | None:
        """Return the project name and version, or ``None`` if either is unreadable."""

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
        """Append an error when one metadata version is invalid or noncanonical."""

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

    package_pyprojects = sorted(python_root.glob("packages/*/pyproject.toml")) + sorted(
        python_root.glob("apps/*/pyproject.toml")
    )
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
        umbrella_version = project_versions.get("designopt")
        if umbrella_version is None:
            errors.append("The publishable designopt umbrella distribution is missing.")
        elif citation_match is not None and citation_match.group(1) != umbrella_version:
            errors.append(
                f"CITATION.cff version {citation_match.group(1)!r} does not match "
                f"the designopt umbrella version {umbrella_version!r}."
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
    """Print and return the pass/fail outcome of the release-metadata stage."""

    errors = _release_metadata_errors(python_root)
    for error in errors:
        print(f"FAIL {error}", file=sys.stderr)
    if errors:
        return 1
    print("Release metadata is consistent.")
    return 0


def _console_script(name: str) -> str:
    """Return the console script installed beside the active Python interpreter."""

    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"{name}{suffix}")
    return str(candidate) if candidate.is_file() else name


def _run_stage(
    name: str,
    command: tuple[str, ...],
    environment: dict[str, str],
) -> _StageResult:
    """Run one gate stage without a shell and retain its diagnostic status."""

    print(f"\n--- {name} ---", flush=True)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=PYTHON_ROOT,
            check=False,
            env=environment,
        )
        return_code = completed.returncode
        error = None
    except OSError as exception:
        return_code = 127
        error = str(exception)
        print(error, file=sys.stderr, flush=True)
    return _StageResult(
        name=name,
        command=command,
        duration_seconds=round(time.perf_counter() - started, 3),
        return_code=return_code,
        error=error,
    )


def _timestamp() -> str:
    """Return a timezone-aware local timestamp suitable for the JSON report."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_report(
    report_file: Path,
    *,
    started_at: str,
    finished_at: str | None,
    passed: bool,
    stages: Sequence[_StageResult],
) -> None:
    """Persist the current environment and stage outcomes as readable JSON."""

    payload = {
        "started_at": started_at,
        "finished_at": finished_at,
        "passed": passed,
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "workspace": str(PYTHON_ROOT),
        },
        "stages": [asdict(stage) for stage in stages],
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _nox_command(nox_environment_root: Path, session: str) -> tuple[str, ...]:
    """Return the argv invoking one isolated Nox session under this gate."""

    return (
        sys.executable,
        "-m",
        "nox",
        "--envdir",
        str(nox_environment_root),
        "-s",
        session,
    )


def _stage_commands(
    artifact_root: Path,
    *,
    test_paths: Sequence[str] = (),
    fail_on_skips: bool = False,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Build the ordered local checks that replace the hosted CI pipeline.

    Parameters
    ----------
    artifact_root : pathlib.Path
        Directory receiving reports and isolated Nox environments.
    test_paths : sequence of str, optional
        PythonPort-relative paths restricting the final test stage. An empty
        sequence (the default) runs the complete workspace suite.
    fail_on_skips : bool, optional
        Forward ``--fail-on-skips`` to the final test stage.
    """

    nox_environment_root = artifact_root / ".nox"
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
        (
            "Release metadata consistency",
            (sys.executable, str(PYTHON_ROOT / "run_pre_release_checks.py"), "--check-metadata"),
        ),
        ("Locked dependency graph", (_console_script("uv"), "lock", "--check")),
        ("Ruff source checks", (sys.executable, "-m", "ruff", "check", ".")),
        ("Ruff format check", (sys.executable, "-m", "ruff", "format", "--check", ".")),
        ("Strict type checks", (sys.executable, "-m", "mypy")),
        ("Package dependency contracts", (_console_script("lint-imports"),)),
        ("Strict documentation build", _nox_command(nox_environment_root, "docs")),
        ("Isolated distribution tests", _nox_command(nox_environment_root, "isolated")),
        ("Wheel build and import check", _nox_command(nox_environment_root, "package")),
        ("Complete tests and branch coverage", test_command),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run every pre-release stage locally and save a machine-readable report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the executable name. ``None`` reads
        arguments from :data:`sys.argv`.

    Returns
    -------
    int
        Zero after all stages pass. On failure, the first failing stage's
        process status is returned after the partial report is saved.
    """

    options = _parser().parse_args(argv)
    if options.check_metadata:
        return _run_metadata_check(PYTHON_ROOT)

    artifact_root = options.artifact_root.resolve()
    report_file = artifact_root / "pre-release-report.json"
    stage_environment = os.environ.copy()
    stage_environment.setdefault("UV_CACHE_DIR", str(artifact_root / ".uv-cache"))
    stage_environment.setdefault("PIP_CACHE_DIR", str(artifact_root / ".pip-cache"))
    stage_environment.setdefault("MPLCONFIGDIR", str(artifact_root / ".mplconfig"))
    started_at = _timestamp()
    stages: list[_StageResult] = []
    skipped_stage_names = set(options.skip_stage)

    print("=== DesignOpt Python local pre-release checks ===", flush=True)
    print(f"Workspace: {PYTHON_ROOT}", flush=True)
    print(f"Started: {started_at}", flush=True)
    all_stages = _stage_commands(
        artifact_root,
        test_paths=tuple(options.test_paths),
        fail_on_skips=options.fail_on_skips,
    )
    unknown_skips = skipped_stage_names - {name for name, _ in all_stages}
    if unknown_skips:
        print(
            f"Unknown --skip-stage name(s): {', '.join(sorted(unknown_skips))}",
            file=sys.stderr,
        )
        return 2
    for name, command in all_stages:
        if name in skipped_stage_names:
            print(f"\n--- {name} (skipped) ---", flush=True)
            continue
        result = _run_stage(name, command, stage_environment)
        stages.append(result)
        _write_report(
            report_file,
            started_at=started_at,
            finished_at=None,
            passed=False,
            stages=stages,
        )
        if result.return_code != 0:
            finished_at = _timestamp()
            _write_report(
                report_file,
                started_at=started_at,
                finished_at=finished_at,
                passed=False,
                stages=stages,
            )
            print(
                f"\nPre-release checks failed at '{name}'. Report: {report_file}",
                file=sys.stderr,
                flush=True,
            )
            return result.return_code

    finished_at = _timestamp()
    _write_report(
        report_file,
        started_at=started_at,
        finished_at=finished_at,
        passed=True,
        stages=stages,
    )
    print(f"\nPre-release checks passed. Report: {report_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
