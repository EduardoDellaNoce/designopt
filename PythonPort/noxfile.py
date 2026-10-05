"""Run repeatable local quality sessions for the DesignOpt Python workspace.

Use the checked lock for repeatable package checks. Resolve declared requirements
separately for runtime and dependency-range checks.

Nox runs named command sessions in separate Python environments.
A dependency lock records selected versions; uv reads it to install reproducible
dependency sets.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import tomllib
import uuid
import zipfile
from collections.abc import Sequence
from glob import glob
from pathlib import Path
from typing import IO

import nox

from tooling.distributions import RELEASE_DISTRIBUTIONS, artifact_identity
from tooling.repository import discover_repository
from tooling.runtimes import compatible_projects, declared_python_support, selected_python_versions
from tooling.workspace import discover_workspace

nox.options.default_venv_backend = "uv"
nox.options.sessions = ["quality"]
PYTHON_ROOT = Path(__file__).resolve().parent


def workspace_installs(distribution: str, workspace: Path = PYTHON_ROOT) -> tuple[str, ...]:
    """Return a project and its indirect local dependency requirements, including selected
    optional extras.

    Traverse workspace metadata so local dependencies are installed in the same
    environment.

    Indirect dependencies are dependencies required by other selected projects.
    Optional extras are named groups of optional dependencies selected with the project.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    distribution = str(canonicalize_name(distribution))
    projects = {item.name: item for item in discover_workspace(workspace) if item.buildable}
    selected: dict[str, set[str]] = {}

    def visit(name: str, extras: set[str]) -> None:
        if name in selected and extras <= selected[name]:
            return
        selected.setdefault(name, set()).update(extras)
        project = projects[name]
        requirements = list(project.dependencies)
        for extra in extras:
            requirements.extend(project.extras.get(extra, ()))
        for raw in requirements:
            requirement = Requirement(raw)
            required_name = str(canonicalize_name(requirement.name))
            active = requirement.marker is None or any(
                requirement.marker.evaluate({"extra": extra}) for extra in (extras or {""})
            )
            if active and required_name in projects:
                visit(
                    required_name, {str(canonicalize_name(extra)) for extra in requirement.extras}
                )

    extras = projects[distribution].extras
    visit(distribution, {"all"} if "all" in extras else set())
    return tuple(
        projects[name].root.relative_to(workspace.resolve()).as_posix()
        + ("[" + ",".join(sorted(extras)) + "]" if extras else "")
        for name, extras in selected.items()
    )


PACKAGE_INSTALLS = {item.target: workspace_installs(item.name) for item in RELEASE_DISTRIBUTIONS}
TEST_PATHS = {item.target: item.tests for item in RELEASE_DISTRIBUTIONS}
WORKSPACE_INSTALLS = workspace_installs("designopt")
PUBLISHABLE_DISTRIBUTIONS = tuple(item.name for item in RELEASE_DISTRIBUTIONS)
PYTHON_SUPPORT = declared_python_support(PYTHON_ROOT)
MATRIX_PYTHON_VERSIONS = selected_python_versions(PYTHON_SUPPORT)
UMBRELLA_PYTHON_VERSIONS = selected_python_versions({"designopt": PYTHON_SUPPORT["designopt"]})


def matrix_test_roots(
    distribution_names: Sequence[str], workspace: Path = PYTHON_ROOT
) -> tuple[str, ...]:
    """Return product behavior test roots for selected distributions.

    Parameters
    ----------
    distribution_names : sequence of str
        Distribution names eligible for the selected Python runtime.
    workspace : pathlib.Path, optional
        Workspace containing distribution metadata and source directories.

    Returns
    -------
    tuple of str
        Existing implementation tests and eligible umbrella integration tests.

    Notes
    -----
    Source imports identify implementation ownership. The metadata-only umbrella and
    development projects contain repository tooling tests. Local quality checks those
    tests with development dependencies instead of repeating them on every runtime.
    The umbrella's tests/integration directory contains cross-component behavior tests.
    Include it only when the umbrella accepts the selected runtime.
    """
    selected = set(distribution_names)
    roots: list[str] = []
    for project in discover_workspace(workspace):
        if project.name not in selected or not project.buildable:
            continue
        if project.role == "umbrella":
            integration = project.root / "tests" / "integration"
            if integration.is_dir():
                roots.append(integration.relative_to(workspace.resolve()).as_posix())
        elif project.import_roots:
            roots.extend(project.test_roots)
    return tuple(roots)


SDIST_METADATA_ALLOWLISTS = {
    item.name: frozenset({".gitignore", "PKG-INFO"}) for item in RELEASE_DISTRIBUTIONS
}

ARTIFACT_BEHAVIOR_STATEMENT = """\
import numpy as np
from designopt.core import measure_to_deficit
from designopt.core.plotting import colormap_viridis
from designopt.point import nondominated_mask
from designopt.sso.family import iter_assignment_schemes
from designopt.surrogate import regression_metrics
from designopt.truss import truss_strain

deficit, factor = measure_to_deficit(
    [[-1.0, 3.0], [2.0, 1.0]],
    [0.0, 0.0],
    [1.0, 2.0],
    [1.0, 2.0],
    weight_lower_limit=[2.0, 3.0],
    weight_upper_limit=[4.0, 5.0],
)
np.testing.assert_allclose(factor, [1.0, 2.0])
np.testing.assert_allclose(deficit, [[2.0, 2.5], [4.0, -0.1]])

np.testing.assert_array_equal(
    nondominated_mask([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]]),
    [True, True, False],
)

metrics = regression_metrics([[1.0], [2.0], [3.0]], [[1.0], [2.0], [3.0]])
np.testing.assert_allclose(metrics.mae, [0.0])
np.testing.assert_allclose(metrics.r_squared, [1.0])

schemes = {
    scheme.groups
    for scheme in iter_assignment_schemes(3, order="rgs", maximum_schemes=5)
}
assert schemes == {
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 0),
    (0, 1, 1),
    (0, 1, 2),
}

strain = truss_strain(
    [[0.0, 0.0], [1.0, 0.0]],
    [[0.0, 0.0], [0.1, 0.0]],
    [[0, 1]],
)
np.testing.assert_allclose(strain, [0.1])

colors = colormap_viridis("viridis", 3)
assert colors.shape == (3, 3)
assert np.all(np.isfinite(colors))
assert np.all((0.0 <= colors) & (colors <= 1.0))

import designopt.xray
"""


def _configure_headless_environment(session: nox.Session) -> Path:
    """Set plotting and temporary-directory settings before test processes start.

    Use private writable paths so tests run without a display or shared cache state.
    """

    environment_root = Path(session.create_tmp())
    environment_root.mkdir(parents=True, exist_ok=True)
    session.env["MPLBACKEND"] = "Agg"
    session.env["MPLCONFIGDIR"] = str(environment_root / "matplotlib")
    session.env["TMPDIR"] = str(environment_root)
    session.env["TEMP"] = str(environment_root)
    session.env["TMP"] = str(environment_root)
    return environment_root


def _export_locked(
    session: nox.Session,
    selection: Sequence[str],
    label: str = "locked-requirements",
) -> Path:
    """Export an exact selected dependency set from the checked lock file (a record of selected
    dependency versions).

    Use uv project, extra, and group selections to keep environment contents explicit.

    uv is the workspace dependency-management tool. Extras select optional project
    dependencies; groups select development dependencies.
    """

    requirements = Path(session.create_tmp()) / f"{label}.txt"
    session.run(
        "uv",
        "export",
        "--locked",
        *selection,
        "--no-emit-workspace",
        "--no-annotate",
        "--output-file",
        str(requirements),
        external=True,
        silent=True,
    )
    return requirements


def _sync_locked(
    session: nox.Session,
    packages: Sequence[str],
    selection: Sequence[str] = ("--all-extras", "--all-groups"),
    additional_selections: Sequence[Sequence[str]] = (),
) -> Path:
    """Install a checked lock subset and selected editable workspace projects.

    Parameters
    ----------
    session : nox.Session
        Active isolated environment in which to install dependencies.
    packages : sequence of str
        Workspace-relative distributions installed without resolving dependencies.
    selection : sequence of str, optional
        ``uv export`` arguments choosing packages, extras (named groups of optional dependencies),
        and dependency groups.
    additional_selections : sequence of sequences of str, optional
        Extra locked subsets installed alongside the main selection, such as test tools
        kept
        separate from a distribution (an installable Python project with its own
        metadata and version)'s runtime requirements.

    Notes
    -----
    Install locked dependency exports first, then install selected local projects
    without
    resolving dependencies again.

    A Nox session runs commands in an isolated Python environment.
    Editable installation imports directly from the working source tree instead of
    copying its packages.
    """

    requirements = _export_locked(session, selection)
    session.install("-r", str(requirements))
    for index, additional in enumerate(additional_selections, start=1):
        additional_requirements = _export_locked(
            session,
            additional,
            f"locked-requirements-{index}",
        )
        session.install("-r", str(additional_requirements))
    for package in packages:
        session.install("--no-deps", "-e", package)
    return requirements


def _pytest_arguments(session: nox.Session, label: str) -> tuple[str, ...]:
    """Return private temporary-directory and cache arguments for one pytest run.

    Keep each run test files separate from other qualification sessions.
    """

    root = Path(session.create_tmp()) / f"pytest-{label}"
    return f"--basetemp={root}", "-o", f"cache_dir={root / 'cache'}"


def _artifact_distribution(path: Path) -> str:
    """Return the normalized distribution (an installable Python project with its own metadata
    and version) name encoded in an archive filename.

    Parse wheel (a built Python installation archive) or source-distribution naming
    rules rather than guessing from filename prefixes.
    """

    return artifact_identity(path.name, projects=PUBLISHABLE_DISTRIBUTIONS)[0]


def _artifact_members(path: Path) -> tuple[str, ...]:
    """Return normalized safe archive member names.

    For a source distribution (an archive of source files used for building) (an
    installable Python project with its own metadata and version), remove its generated
    top-level directory before comparing members
    with source paths.
    """

    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            infos = [member for member in archive.infolist() if not member.is_dir()]
            names = [member.filename for member in infos]
            if len(names) != len(set(names)):
                raise ValueError(f"{path.name} contains duplicate ZIP member names")
            if any(
                Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name
                for name in names
            ):
                raise ValueError(f"{path.name} contains an unsafe ZIP member path")
            if any((member.external_attr >> 16) & 0o170000 == 0o120000 for member in infos):
                raise ValueError(f"{path.name} contains a symbolic-link member")
            return tuple(sorted(names))
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if any(not (member.isfile() or member.isdir()) for member in members):
            raise ValueError(f"{path.name} contains a non-file archive member")
        names = [member.name for member in members if member.isfile()]
    if len(names) != len(set(names)):
        raise ValueError(f"{path.name} contains duplicate TAR member names")
    if any(Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name for name in names):
        raise ValueError(f"{path.name} contains an unsafe TAR member path")
    roots = {name.split("/", maxsplit=1)[0] for name in names}
    if len(roots) != 1:
        raise ValueError(f"{path.name} must contain exactly one generated root directory")
    return tuple(sorted(name.split("/", maxsplit=1)[1] for name in names if "/" in name))


def _included_source_file(path: Path) -> bool:
    """Return whether a source file is permitted in a publishable archive.

    Apply the authored-source inclusion policy before deriving expected archive members.
    """

    return not any(
        part in {"__pycache__", ".mpl-cache"} or part.startswith(".") for part in path.parts
    ) and not path.name.endswith((".pyc", ".pyo"))


def _expected_tree_members(root: Path, relative_tree: str) -> set[str]:
    """Return permitted files recursively within a declared source-distribution tree.

    Apply source inclusion rules to each file so generated or local files do not enter
    the
    expected archive.
    """

    tree = root / relative_tree
    if not tree.is_dir():
        raise ValueError(f"Declared artifact source tree is missing: {tree}")
    return {
        path.relative_to(root).as_posix()
        for path in tree.rglob("*")
        if path.is_file() and _included_source_file(path.relative_to(root))
    }


def _project_source_root(workspace_root: Path, distribution: str) -> Path:
    """Return the source project that owns a publishable distribution (an installable Python
    project with its own metadata and version).

    Use the declared release-project inventory to locate its authored source directory.
    """

    for item in RELEASE_DISTRIBUTIONS:
        if item.name == distribution:
            return workspace_root / item.project
    raise ValueError(f"Unsupported artifact distribution: {distribution}")


def expected_sdist_members(workspace_root: Path, distribution: str) -> set[str]:
    """Return the expected source-distribution members derived from candidate source.

    Traverse declared included source trees and apply the authored-file policy
    recursively.
    """

    project_root = _project_source_root(workspace_root, distribution)
    expected = set(SDIST_METADATA_ALLOWLISTS[distribution])
    metadata = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    for entry in metadata["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]:
        relative = entry.lstrip("/")
        if (project_root / relative).is_dir():
            expected.update(_expected_tree_members(project_root, relative))
        else:
            expected.add(relative)
    return expected


def expected_wheel_package_members(workspace_root: Path, distribution: str) -> set[str]:
    """Return the expected import-package members for a wheel (a built Python installation
    archive) from candidate source.

    Derive members from its source packages so archive validation respects distribution
    (an installable Python project with its own metadata and version)
    boundaries.
    """

    project_root = _project_source_root(workspace_root, distribution)
    metadata = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    if (
        metadata.get("tool", {})
        .get("hatch", {})
        .get("build", {})
        .get("targets", {})
        .get("wheel", {})
        .get("bypass-selection")
    ):
        return set()
    source_members = _expected_tree_members(project_root, "src/designopt")
    return {name.removeprefix("src/") for name in source_members}


def expected_wheel_dist_info_members(workspace_root: Path, distribution: str) -> set[str]:
    """Return wheel metadata members derived from the owning project's declarations.

    Parameters
    ----------
    workspace_root : pathlib.Path
        Candidate workspace containing each project's source and build metadata.
    distribution : str
        Normalized name of the installable project that owns the wheel.

    Returns
    -------
    set of str
        Required members relative to the wheel's ``.dist-info`` metadata directory.
        Include entry-point metadata when commands or plugins are declared.
        Resolve license patterns to files and preserve their project-relative paths.

    Raises
    ------
    ValueError
        If a declared license pattern has no matching file.

    Notes
    -----
    A wheel is a built Python installation archive. Its required metadata files are
    METADATA, RECORD, and WHEEL. Commands and plugins use entry_points.txt.
    Hatch, the workspace build backend, places license files under licenses/.
    If license-files is absent, use Hatch's default license patterns.
    Project declarations determine optional members without a separate file inventory.
    """
    project_root = _project_source_root(workspace_root, distribution)
    metadata = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata.get("project", {})
    expected = {"METADATA", "RECORD", "WHEEL"}
    if (
        project.get("scripts")
        or project.get("gui-scripts")
        or any(project.get("entry-points", {}).values())
    ):
        expected.add("entry_points.txt")
    patterns = project.get("license-files", ("LICEN[CS]E*", "COPYING*", "NOTICE*", "AUTHORS*"))
    for pattern in patterns:
        matches = [
            project_root / relative
            for relative in glob(pattern, root_dir=project_root)
            if (project_root / relative).is_file()
        ]
        if not matches and "license-files" in project:
            raise ValueError(f"No license file matches declared pattern: {pattern}")
        expected.update(f"licenses/{path.relative_to(project_root).as_posix()}" for path in matches)
    return expected


def _stream_digest(stream: IO[bytes]) -> bytes:
    """Return a content hash for a binary archive or source stream.

    Read bounded blocks to limit working memory for large files.
    """
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.digest()


def validate_artifact_contents(path: Path, workspace_root: Path = PYTHON_ROOT) -> None:
    """Reject archive content that violates the recursive member or package-boundary policy.

    Compare retained archives with the expected candidate source files and their content
    digests.
    """

    distribution = _artifact_distribution(path)
    members = _artifact_members(path)
    generated = [
        name
        for name in members
        if "__pycache__" in name or "/.mpl-cache/" in f"/{name}" or name.endswith((".pyc", ".pyo"))
    ]
    if generated:
        raise ValueError(f"{path.name} contains generated files: {generated}")

    if path.name.endswith(".tar.gz"):
        actual = set(members)
        expected = expected_sdist_members(workspace_root, distribution)
        if actual != expected:
            raise ValueError(
                f"{path.name} sdist members differ from recursive policy; "
                f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
            )
        project_root = _project_source_root(workspace_root, distribution)
        with tarfile.open(path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                relative = member.name.split("/", 1)[1]
                if relative == "PKG-INFO" or (
                    relative == ".gitignore" and not (project_root / relative).is_file()
                ):
                    # Hatch generates PKG-INFO and can add the version control system (VCS)
                    # root ignore policy to nested-project source distributions.
                    # These files are generated archive metadata rather than
                    # unchanged authored source.
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unreadable source member: {relative}")
                with stream, (project_root / relative).open("rb") as source:
                    if _stream_digest(stream) != _stream_digest(source):
                        raise ValueError(f"Source bytes differ: {relative}")
        return

    roots = {name.split("/", maxsplit=1)[0] for name in members}
    dist_info = {root for root in roots if root.endswith(".dist-info")}
    expected_package = expected_wheel_package_members(workspace_root, distribution)
    package_roots = {name.split("/", 1)[0] for name in expected_package}
    if roots != package_roots | dist_info or len(dist_info) != 1:
        raise ValueError(f"{path.name} wheel roots differ from package policy: {sorted(roots)}")
    dist_info_root = next(iter(dist_info))
    actual_package = {name for name in members if not name.startswith(f"{dist_info_root}/")}
    expected_package = expected_wheel_package_members(workspace_root, distribution)
    if actual_package != expected_package:
        raise ValueError(
            f"{path.name} wheel package members differ from recursive policy; "
            f"missing={sorted(expected_package - actual_package)}, "
            f"unexpected={sorted(actual_package - expected_package)}"
        )
    actual_dist_info = {
        name.removeprefix(f"{dist_info_root}/")
        for name in members
        if name.startswith(f"{dist_info_root}/")
    }
    expected_dist_info = expected_wheel_dist_info_members(workspace_root, distribution)
    if actual_dist_info != expected_dist_info:
        raise ValueError(
            f"{path.name} dist-info members differ from policy; "
            f"missing={sorted(expected_dist_info - actual_dist_info)}, "
            f"unexpected={sorted(actual_dist_info - expected_dist_info)}"
        )
    project_root = _project_source_root(workspace_root, distribution)
    with zipfile.ZipFile(path) as archive:
        for package_member in actual_package:
            with (
                archive.open(package_member) as stream,
                (project_root / "src" / package_member).open("rb") as source,
            ):
                if _stream_digest(stream) != _stream_digest(source):
                    raise ValueError(f"Source bytes differ: {package_member}")


def snapshot_workspace(destination: Path, workspace: Path = PYTHON_ROOT) -> Path:
    """Copy current nonignored workspace files into a private package candidate.

    Git selects tracked and added source files. Read current working bytes, including
    uncommitted changes. Exclude deleted files and reject links outside the workspace.
    Build and validate this snapshot so all archives describe the same source candidate.
    """

    context = discover_repository(workspace)
    workspace = context.workspace
    completed = subprocess.run(
        (
            "git",
            "-c",
            f"safe.directory={context.root.as_posix()}",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            ".",
        ),
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    destination.mkdir(parents=True, exist_ok=False)
    for raw in set(completed.stdout.split(b"\0")) - {b""}:
        relative = Path(os.fsdecode(raw))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe candidate source path: {relative}")
        source = workspace / relative
        if not source.is_file():
            continue
        if not source.resolve().is_relative_to(workspace):
            raise ValueError(f"Candidate source leaves the workspace: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    citation = destination / "CITATION.cff"
    if citation.is_file():
        from prepare_release import render_citation

        project = tomllib.loads((destination / "pyproject.toml").read_text(encoding="utf-8"))
        citation.write_text(
            render_citation(citation.read_text(encoding="utf-8"), project["project"]["version"]),
            encoding="utf-8",
        )
    return destination


@nox.session
def quality(session: nox.Session) -> None:
    """Run behavior tests once and all routine static checks in a locked environment.

    The shared local runner retains reports and reads current source.
    """

    _configure_headless_environment(session)
    _sync_locked(session, WORKSPACE_INSTALLS)
    session.run("python", "run_local_quality_checks.py", *session.posargs)


@nox.session
def tests(session: nox.Session) -> None:
    """Run all selected workspace behavior tests in an isolated environment.

    Pytest discovers tests from the current source. Uncommitted changes are included.
    A Nox session runs commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(session, WORKSPACE_INSTALLS)
    session.run(
        "python",
        "run_all_tests.py",
        "--fail-on-skips",
    )


@nox.session
def base_install(session: nox.Session) -> None:
    """Check numerical behavior and optional-feature errors with a base installation.

    Exclude optional dependencies so the checks exercise the declared minimum
    installation
    interface rules.
    """
    _configure_headless_environment(session)
    requirements = _export_locked(session, ("--package", "designopt-core", "--no-dev"))
    session.install("-r", str(requirements))
    session.install("--no-deps", "packages/designopt-core")
    session.chdir(session.create_tmp())
    session.run(
        "python",
        "-c",
        """
import importlib.util
import numpy as np
from designopt.core import measure_to_deficit
from designopt.core.io import read_workbook_model_data
from designopt.core.plotting import colormap_cmocean
for dependency in ('openpyxl', 'defusedxml', 'cmocean'):
    if importlib.util.find_spec(dependency) is not None:
        raise RuntimeError('base-install lane unexpectedly contains ' + dependency)
deficit, _ = measure_to_deficit([[0.5]], [0.0], [1.0])
assert np.all(deficit <= 0)
callbacks = ((lambda: read_workbook_model_data('unused.xlsx', has_header=True),
              'designopt-core[io]'),
             (lambda: colormap_cmocean('thermal'), 'designopt-core[colors]'))
for callback, token in callbacks:
    try:
        callback()
    except ImportError as error:
        assert token in str(error)
    else:
        raise RuntimeError('missing optional dependency was not reported')
""",
    )


@nox.session
@nox.parametrize("target", tuple(PACKAGE_INSTALLS))
def isolated(session: nox.Session, target: str) -> None:
    """Test one distribution (an installable Python project with its own metadata and version)
    with only its declared dependency layer installed.

    Parameters
    ----------
    session : nox.Session
        Nox-managed isolated environment.
    target : str
        Distribution selected by the Nox parameterization.

    Notes
    -----
    These sessions verify that each publishable distribution is independently
    installable using
    only its declared runtime dependencies.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    distribution = next(item.name for item in RELEASE_DISTRIBUTIONS if item.target == target)
    selection: tuple[str, ...] = ("--package", distribution, "--no-dev")
    selection += ("--all-extras",)
    _sync_locked(
        session,
        PACKAGE_INSTALLS[target],
        selection,
        (("--only-group", "dev"),),
    )
    if not TEST_PATHS[target]:
        session.run(
            "python",
            "-c",
            (f"from importlib.metadata import version; print(version({distribution!r}))"),
        )
        return
    session.run(
        "pytest",
        "-q",
        *_pytest_arguments(session, target),
        *TEST_PATHS[target],
    )


@nox.session(python=list(MATRIX_PYTHON_VERSIONS))
def matrix(session: nox.Session) -> None:
    """Run eligible distributions on selected declared Python runtimes.

    Each project's requires-python controls eligibility independently. Install its
    declared dependencies and run its behavior tests in the selected runtime.
    Test implementation libraries, applications, and eligible umbrella integration.
    Local quality checks repository tooling once with its development dependencies.
    Resolve dependencies for this runtime rather than imposing the umbrella lock's range.
    Dependency incompatibilities fail installation instead of forcing equal ranges.
    Nox runs commands in isolated Python environments.
    """

    _configure_headless_environment(session)
    names = compatible_projects(PYTHON_SUPPORT, str(session.python))
    if not names:
        session.error(f"No distribution declares support for Python {session.python}.")
    test_roots = matrix_test_roots(names)
    if not test_roots:
        session.error(
            f"No implementation behavior tests are available for Python {session.python}."
        )
    installs = tuple(dict.fromkeys(path for name in names for path in workspace_installs(name)))
    session.install("pytest>=9.0.3,<10", "packaging>=24,<27")
    session.install(
        "--prerelease",
        "allow",
        *(argument for path in installs for argument in ("-e", path)),
    )
    session.run(
        "pytest",
        "-q",
        "--fail-on-skips",
        *_pytest_arguments(session, f"matrix-{session.python}"),
        *test_roots,
    )


def _dependency_range(session: nox.Session, resolution: str) -> None:
    """Install one compatible dependency-range endpoint and run representative behavior.

    Resolve either the minimum direct requirements or the newest compatible requirements
    for the
    selected environment.
    """

    _configure_headless_environment(session)
    session.install("pytest>=9.0.3,<10", "pytest-cov>=5,<7", "packaging>=24,<27")
    session.run(
        "uv",
        "pip",
        "install",
        "--resolution",
        resolution,
        *WORKSPACE_INSTALLS,
        external=True,
    )
    session.run(
        "pytest",
        "-q",
        *_pytest_arguments(session, f"dependencies-{resolution}"),
        "packages/designopt-core/tests",
        "packages/designopt-point/tests",
        "packages/designopt-truss/tests",
        "packages/designopt-surrogate/tests/test_surrogate_family_behavior.py",
        "packages/designopt-surrogate/tests/test_surrogate_performance_limits.py",
        "packages/designopt-sso/tests/test_solution_spaces.py",
        "apps/designopt-xray/tests",
    )


@nox.session(name="dependencies-minimum", python=UMBRELLA_PYTHON_VERSIONS[0])
def dependencies_minimum(session: nox.Session) -> None:
    """Test declared direct-dependency minimum versions on the oldest supported Python version.

    Parameters
    ----------
    session : nox.Session
        Oldest selected umbrella runtime receiving lowest-direct dependencies.

    Notes
    -----
    Use minimum compatible direct requirements to check the lower dependency bounds.

    A Nox session runs named commands in an isolated Python environment.
    """

    _dependency_range(session, "lowest-direct")


@nox.session(name="dependencies-latest", python=UMBRELLA_PYTHON_VERSIONS[-1])
def dependencies_latest(session: nox.Session) -> None:
    """Test newest compatible dependencies on the newest supported Python version.

    Parameters
    ----------
    session : nox.Session
        Newest selected umbrella runtime receiving highest-compatible dependencies.

    Notes
    -----
    Resolve the newest compatible requirements to check the upper supported environment.

    A Nox session runs named commands in an isolated Python environment.
    """

    _dependency_range(session, "highest")


@nox.session
def examples(session: nox.Session) -> None:
    """Run integration tests across packages from the examples project.

    Parameters
    ----------
    session : nox.Session
        Environment receiving every distribution (an installable Python project with its
        own metadata and version) needed by the examples.

    Notes
    -----
    Install the complete distribution set so examples exercise package composition.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(
        session,
        WORKSPACE_INSTALLS,
        ("--package", "designopt-examples", "--no-dev"),
        (("--only-group", "dev"),),
    )
    session.run(
        "pytest",
        "-q",
        "-o",
        "addopts=--strict-config --strict-markers",
        *_pytest_arguments(session, "examples"),
        "examples/tests",
    )


@nox.session
def lint(session: nox.Session) -> None:
    """Check source style and declared package dependency directions.

    Parameters
    ----------
    session : nox.Session
        Environment in which Ruff and Import Linter are installed and run.

    Notes
    -----
    Ruff checks source rules. Import Linter checks the architecture dependency interface
    rules.

    Linting checks source rules without running the program. Import Linter checks
    declared directions between package imports.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(session, WORKSPACE_INSTALLS)
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")
    session.run("lint-imports")
    session.run("python", "-m", "tooling.architecture")
    session.run("python", "-m", "tooling.repository_policy")


@nox.session
def types(session: nox.Session) -> None:
    """Run strict mypy checking against all importable distributions.

    Parameters
    ----------
    session : nox.Session
        Environment containing the workspace distributions and mypy.

    Notes
    -----
    Strict type checking checks the public adapter protocols and distribution (an
    installable Python project with its own metadata and version) annotations.

    mypy checks declared value types without running the program. A protocol specifies
    required methods and attributes.
    Checking compatibility by these declared interfaces is structural typing;
    implementations need not inherit from one shared class.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(session, WORKSPACE_INSTALLS)
    session.run("mypy")


@nox.session
def security(session: nox.Session) -> None:
    """Run source-policy, static-analysis, and dependency-advisory security checks.

    Parameters
    ----------
    session : nox.Session
        Locked environment containing the production distributions and security tools.

    Notes
    -----
    Combine repository-specific checks, Bandit analysis, and dependency advisory
    inspection.

    Static analysis inspects source without executing it. Bandit checks potentially
    unsafe Python operations.
    Dependency advisories identify reported vulnerabilities in installed dependency
    versions.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    locked_requirements = _sync_locked(session, WORKSPACE_INSTALLS)
    session.run("python", "run_security_checks.py")
    session.run(
        "bandit",
        "-q",
        "-s",
        "B101,B404,B603",
        "-r",
        *(
            str(PYTHON_ROOT / item.project / "src")
            for item in RELEASE_DISTRIBUTIONS
            if item.project != "."
        ),
        "prepare_release.py",
        "publish_qualified_artifacts.py",
        "run_all_tests.py",
        "run_local_quality_checks.py",
        "run_performance_checks.py",
        "run_pre_release_checks.py",
        "run_security_checks.py",
        "tooling",
    )
    session.run(
        "pip-audit",
        "--strict",
        "--disable-pip",
        "--require-hashes",
        "--progress-spinner=off",
        "-r",
        str(locked_requirements),
    )


@nox.session
def docs(session: nox.Session) -> None:
    """Build the complete DesignOpt documentation site and treat warnings as failures.

    Parameters
    ----------
    session : nox.Session
        Environment containing all importable packages, Material for MkDocs, and the
        Python
        mkdocstrings handler.

    Notes
    -----
    Install all documented packages so mkdocstrings resolves maintained public
    interfaces during
    the build.

    MkDocs builds a documentation website from Markdown files. mkdocstrings generates
    reference text from Python objects and docstrings.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(
        session,
        WORKSPACE_INSTALLS,
        ("--all-extras", "--no-default-groups", "--group", "docs"),
    )
    session.run("python", "-m", "mkdocs", "build", "--strict")


@nox.session
def package(session: nox.Session) -> None:
    """Build wheels and source distributions, retain them, and test each exact installed
    archive
    set.

    Parameters
    ----------
    session : nox.Session
        Build environment that controls two clean archive-installation environments.

    Notes
    -----
    Supplying each complete artifact (a generated file, such as an archive or report)
    set to one installation command ensures that
    inter-distribution requirements resolve to the exact archives just built. The
    release runner
    retains those same tested bytes.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    bound_candidate = os.environ.get("DESIGNOPT_CANDIDATE_WORKSPACE")
    build_root = (
        Path(bound_candidate)
        if bound_candidate
        else snapshot_workspace(Path(session.create_tmp()) / "candidate")
    )
    session.chdir(build_root)
    locked_requirements = _export_locked(
        session,
        ("--package", "designopt", "--no-dev"),
    )
    build_requirements = _export_locked(
        session,
        ("--only-group", "build"),
        "locked-build-requirements",
    )
    session.install("-r", str(build_requirements))
    distribution_root = Path(session.create_tmp()) / "dist"
    session.run(
        "uv",
        "build",
        "--all-packages",
        "--wheel",
        "--sdist",
        "--no-build-isolation",
        "--out-dir",
        str(distribution_root),
        external=True,
    )
    artifact_sets = {
        "wheel": tuple(sorted(distribution_root.glob("*.whl"))),
        "sdist": tuple(sorted(distribution_root.glob("*.tar.gz"))),
    }
    for kind, artifacts in artifact_sets.items():
        if len(artifacts) != len(PUBLISHABLE_DISTRIBUTIONS):
            session.error(
                f"Expected {len(PUBLISHABLE_DISTRIBUTIONS)} {kind} artifacts but found "
                f"{len(artifacts)} in {distribution_root}."
            )
        for artifact in artifacts:
            try:
                validate_artifact_contents(artifact, build_root)
            except ValueError as error:
                session.error(str(error))
        _test_artifact_set(
            session,
            kind,
            artifacts,
            locked_requirements,
            build_requirements,
        )

    retained_root = os.environ.get("DESIGNOPT_ARTIFACT_DIR")
    _test_component_wheels(session, artifact_sets["wheel"])
    if retained_root is not None:
        inputs = Path(retained_root).parent / "qualification-inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build_root / "uv.lock", inputs / "uv.lock")
        retained = Path(retained_root)
        retained.mkdir(parents=True, exist_ok=True)
        for artifacts in artifact_sets.values():
            for artifact in artifacts:
                destination = retained / artifact.name
                temporary = retained / f".{artifact.name}.{uuid.uuid4().hex}.tmp"
                try:
                    shutil.copy2(artifact, temporary)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)


def _test_component_wheels(session: nox.Session, wheels: Sequence[Path]) -> None:
    """Check each component wheel (a built Python installation archive) in a separate
    environment without the umbrella (the metadata-only project that selects component
    dependencies) distribution (an installable Python project with its own metadata and
    version).

    Install only its locked runtime dependencies and newly built sibling wheels. Public
    imports
    must work with this dependency set. Run this installation check in the package
    qualification
    session.
    """
    for index, wheel in enumerate(wheels):
        name = _artifact_distribution(wheel)
        if name == "designopt":
            continue
        runtime = _export_locked(session, ("--package", name, "--no-dev"), name)
        environment = (Path(session.create_tmp()) / f"i{index}").resolve()
        session.run(
            "uv",
            "venv",
            str(environment),
            "--python",
            str(_venv_python(Path(session.virtualenv.location))),
            external=True,
        )
        python = _venv_python(environment)
        session.run(
            "uv", "pip", "install", "--python", str(python), "-r", str(runtime), external=True
        )
        session.run(
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-index",
            "--find-links",
            str(wheel.parent.resolve()),
            "--prerelease",
            "allow",
            str(wheel.resolve()),
            external=True,
        )
        session.run(
            str(python),
            "-c",
            "import importlib, importlib.metadata; "
            f"[importlib.import_module(module) for module in "
            f"{next(item.import_roots for item in RELEASE_DISTRIBUTIONS if item.name == name)!r}]; "
            "assert 'designopt' not in "
            "{d.metadata['Name'] for d in importlib.metadata.distributions()}",
            external=True,
        )


def _venv_python(venv_root: Path) -> Path:
    """Return the Python interpreter path within a virtual environment (an isolated Python
    installation and dependency set).

    Use the platform-specific Scripts or bin directory.
    """

    if os.name == "nt":
        return venv_root / "Scripts" / "python.exe"
    return venv_root / "bin" / "python"


def _venv_script(venv_root: Path, name: str) -> Path:
    """Return an installed console-script path within a virtual environment (an isolated Python
    installation and dependency set).

    Use the platform-specific executable suffix and script directory.

    A console script is a command installed by a Python distribution to call its
    configured entry function.
    """

    suffix = ".exe" if os.name == "nt" else ""
    directory = "Scripts" if os.name == "nt" else "bin"
    return venv_root / directory / f"{name}{suffix}"


def _test_artifact_set(
    session: nox.Session,
    kind: str,
    artifacts: Sequence[Path],
    locked_requirements: Path,
    build_requirements: Path,
) -> None:
    """Install one exact wheel (a built Python installation archive) or source-distribution
    archive set and test its behavior.

    Check library imports and command-line interfaces using the installed artifacts
    (generated files, such as archives or reports) rather than
    editable (imported directly from the working source tree) source.
    """

    environment = (Path(session.create_tmp()) / f"i-{kind}").resolve()
    source_python = _venv_python(Path(session.virtualenv.location))
    session.run(
        "uv",
        "venv",
        str(environment),
        "--python",
        str(source_python),
        external=True,
    )
    python = _venv_python(environment)
    session.run(
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "-r",
        str(locked_requirements),
        external=True,
    )
    if kind == "sdist":
        session.run(
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "-r",
            str(build_requirements),
            external=True,
        )
    session.run(
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "--no-index",
        "--find-links",
        str(artifacts[0].parent.resolve()),
        "--prerelease",
        "allow",
        *(("--no-build-isolation", "--no-binary", ":all:") if kind == "sdist" else ()),
        str(
            next(
                path for path in artifacts if _artifact_distribution(path) == "designopt"
            ).resolve()
        ),
        external=True,
    )
    session.run(str(python), "-c", ARTIFACT_BEHAVIOR_STATEMENT, external=True)
    session.run(str(_venv_script(environment, "designopt-xray")), "--help", external=True)
    if kind == "sdist":
        test_requirements = _export_locked(session, ("--only-group", "dev"), "sdist-test-tools")
        session.run(
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "-r",
            str(test_requirements),
            external=True,
        )
        extraction = Path(session.create_tmp()) / "sdist-tests"
        for archive_path in artifacts:
            if _artifact_distribution(archive_path) == "designopt":
                continue
            with tarfile.open(archive_path) as archive:
                archive.extractall(extraction, filter="data")
        for project in sorted(extraction.iterdir()):
            with session.chdir(project):
                session.run(
                    str(python),
                    "-m",
                    "pytest",
                    "tests",
                    "--collect-only",
                    "-q",
                    "-o",
                    "addopts=",
                    "-o",
                    "pythonpath=",
                    external=True,
                )
