# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run repeatable local quality sessions for the DesignOptPy workspace.

The sessions use the checked lock for repeatable package checks. The runtime-matrix and
dependency-range sessions install wheels built from the current source and resolve the declared
requirements for their own runtime, so they test the packaged files.

Nox runs named command sessions in separate Python environments.
A dependency lock records selected versions; uv reads it to install reproducible
dependency sets. The static checks and the behavior tests are defined once, in
``run_local_quality_checks.py`` and ``run_all_tests.py``; the ``quality``, ``tests``, and
``slow`` sessions only provide their locked environments.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tarfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

# The nox console script does not put this file's folder on the import path, so the
# workspace tooling package would not import. Add the folder once when it is missing;
# ``python -m nox`` and pytest already list it.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import nox
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tooling.distributions import RELEASE_DISTRIBUTIONS, artifact_identity
from tooling.repository import copy_workspace_source
from tooling.runtimes import compatible_projects, declared_python_support, selected_python_versions
from tooling.workspace import discover_workspace

nox.options.default_venv_backend = "uv"
nox.options.sessions = ["quality"]
# A session whose Python interpreter is missing fails instead of being skipped. A skipped
# session counts as a success in Nox, so a missing runtime could otherwise look tested.
nox.options.error_on_missing_interpreters = True
PYTHON_ROOT = Path(__file__).resolve().parent


TEST_PATHS = {item.target: item.tests for item in RELEASE_DISTRIBUTIONS}
PUBLISHABLE_DISTRIBUTIONS = tuple(item.name for item in RELEASE_DISTRIBUTIONS)
PYTHON_SUPPORT = declared_python_support(PYTHON_ROOT)
MATRIX_PYTHON_VERSIONS = selected_python_versions(PYTHON_SUPPORT)
UMBRELLA_PYTHON_VERSIONS = selected_python_versions({"designoptpy": PYTHON_SUPPORT["designoptpy"]})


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
    development projects contain repository tooling tests. The behavior suite checks those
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


ARTIFACT_BEHAVIOR_STATEMENT = """\
import numpy as np
from designoptpy.core import measure_to_deficit
from designoptpy.core.plotting import colormap_viridis
from designoptpy.point import nondominated_mask
from designoptpy.sso.family import iter_assignment_schemes
from designoptpy.surrogate import regression_metrics
from designoptpy.truss import truss_strain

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

schemes = {scheme.groups for scheme in iter_assignment_schemes(3, order="restricted-growth")}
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

import designoptpy.xray
"""


def _configure_headless_environment(session: nox.Session) -> Path:
    """Set plotting and temporary-directory settings before session commands start.

    The function uses private writable paths, so commands run without a display or shared
    cache state.
    The root ``conftest.py`` already selects the Agg backend for pytest. ``MPLBACKEND=Agg``
    is still set here, because sessions also run Python commands outside pytest, such as
    the installed-archive smoke test and ``designoptpy-xray --help``.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.

    Returns
    -------
    Path
        Private temporary directory assigned to TEMP, TMP, TMPDIR, and the plotting cache
        settings.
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
    """Export an exact selected dependency set from ``uv.lock`` to a requirements file.

    ``selection`` holds ``uv export`` arguments that choose a package, extras (named groups
    of optional dependencies), and dependency groups. Unless ``selection`` contains
    ``--no-emit-workspace``, the file also lists every workspace project that the selection
    needs as an editable path, so uv computes the local dependency closure.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.
    selection : Sequence[str]
        uv export tokens selecting the locked workspace packages, extras, and dependency
        groups.
    label : str, optional
        Requirements-file stem within the session's temporary directory. The default is
        locked-requirements.

    Returns
    -------
    Path
        Path of the exported locked requirements file. Nox raises if uv export fails.
    """

    requirements = Path(session.create_tmp()) / f"{label}.txt"
    session.run(
        "uv",
        "export",
        "--locked",
        *selection,
        "--no-annotate",
        "--output-file",
        str(requirements),
        external=True,
        silent=True,
    )
    return requirements


def _sync_locked(
    session: nox.Session,
    selection: Sequence[str] = ("--all-extras", "--all-groups"),
    additional_selections: Sequence[Sequence[str]] = (),
) -> None:
    """Install a locked dependency selection and its workspace projects in editable mode.

    Parameters
    ----------
    session : nox.Session
        Active isolated environment in which to install dependencies.
    selection : sequence of str, optional
        ``uv export`` arguments. The default selects the umbrella with every extra and
        dependency group, which needs every workspace distribution.
    additional_selections : sequence of sequences of str, optional
        Further locked selections installed after the main one, such as test tools kept
        separate from a distribution's runtime requirements.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Editable installation imports directly from the working source tree instead of
    copying its packages. A Nox session runs commands in an isolated Python environment.
    """

    for index, current in enumerate((selection, *additional_selections)):
        session.install("-r", str(_export_locked(session, current, f"locked-{index}")))


def _built_wheels(session: nox.Session) -> Path:
    """Build a wheel of every workspace distribution and return their folder.

    A wheel is a built installation archive. Sessions that install these wheels test the
    packaged files, so a module or data file missing from a wheel fails their tests.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.

    Returns
    -------
    Path
        Session-private folder containing the built workspace wheels. A build failure stops
        the Nox session.
    """

    wheels = Path(session.create_tmp()) / "wheels"
    session.run("uv", "build", "--all-packages", "--wheel", "--out-dir", str(wheels), external=True)
    return wheels


def _wheel_requirements(wheels: Path, names: Sequence[str]) -> tuple[str, ...]:
    """Return a direct reference to the built wheel of each named distribution.

    The function selects the ``all`` extra where a distribution declares one. A direct file
    reference installs exactly the built wheel, so a package index cannot supply another
    distribution with the same name. The named distributions must include their workspace
    dependencies.

    Parameters
    ----------
    wheels : Path
        Folder containing one built wheel per requested distribution.
    names : Sequence[str]
        Known normalized workspace distribution names, in desired installation order.

    Returns
    -------
    tuple[str, ...]
        Direct file requirements selecting each wheel, with [all] when that extra is
        declared.
        A missing project or wheel raises KeyError.
    """

    extras = {project.name: project.extras for project in discover_workspace(PYTHON_ROOT)}
    files = {artifact_identity(path.name)[0]: path for path in wheels.glob("*.whl")}
    return tuple(
        f"{name}{'[all]' if 'all' in extras[name] else ''} @ {files[name].resolve().as_uri()}"
        for name in names
    )


def _third_party_requirements() -> tuple[str, ...]:
    """Return every third-party requirement that a distribution declares, extras included.

    No inputs.

    uv applies a ``lowest-direct`` resolution only to requirements given to the installer.
    The requirements of an installed wheel count as indirect. Passing these declarations
    directly makes the minimum session test each declared lower bound.

    Returns
    -------
    tuple[str, ...]
        Sorted distinct runtime and optional requirement strings, excluding dependencies on
        local workspace distributions.
    """

    projects = [project for project in discover_workspace(PYTHON_ROOT) if project.buildable]
    local = {project.name for project in projects}
    return tuple(
        sorted(
            {
                requirement
                for project in projects
                for requirement in (
                    *project.dependencies,
                    *(item for values in project.extras.values() for item in values),
                )
                if canonicalize_name(Requirement(requirement).name) not in local
            }
        )
    )


def _pytest_arguments(session: nox.Session, label: str) -> tuple[str, ...]:
    """Return private temporary-directory and cache arguments for one pytest run.

    Each run keeps its test files separate from other qualification sessions.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.
    label : str
        Run label appended to its private pytest temporary-folder name.

    Returns
    -------
    tuple[str, ...]
        --basetemp and cache_dir argument tokens for one pytest invocation.
    """

    root = Path(session.create_tmp()) / f"pytest-{label}"
    return f"--basetemp={root}", "-o", f"cache_dir={root / 'cache'}"


def _artifact_distribution(path: Path) -> str:
    """Return the archive's normalized project name and reject unsupported projects.

    A distribution is an installable project with independent metadata and a version.
    Parse its wheel or source-distribution filename instead of guessing from a prefix.
    A wheel contains a built installation. A source distribution contains build sources.

    Parameters
    ----------
    path : Path
        Wheel or .tar.gz source-archive path whose basename identifies a publishable
        distribution.

    Returns
    -------
    str
        Normalized workspace distribution name. Invalid or foreign archive names raise
        ValueError.
    """

    return artifact_identity(path.name, projects=PUBLISHABLE_DISTRIBUTIONS)[0]


def render_citation(text: str, version: str) -> str:
    """Return citation text with the package version supplied by project metadata.

    Parameters
    ----------
    text : str
        Complete ``CITATION.cff`` text. CFF, the Citation File Format, is a plain-text
        format for software citation metadata.
    version : str
        Version read from the metadata-only ``designoptpy`` project. The metadata stage
        checks its canonical spelling.

    Returns
    -------
    str
        Citation metadata whose ``version:`` entry holds the supplied version. An entry is
        added when none exists.

    Raises
    ------
    ValueError
        If the citation contains more than one version entry, so the intended entry is
        ambiguous.

    Notes
    -----
    Packaging renders this text in its candidate copy, so the authored citation does not
    need a synchronized version.
    """

    pattern = r"(?m)^version:[^\n]*$"
    entries = re.findall(pattern, text)
    if len(entries) > 1:
        raise ValueError("Citation metadata contains duplicate version entries.")
    entry = f'version: "{version}"'
    return re.sub(pattern, entry, text) if entries else text.rstrip() + "\n" + entry + "\n"


def snapshot_workspace(destination: Path, workspace: Path = PYTHON_ROOT) -> Path:
    """Copy current source files into a private package candidate without Git.

    The function discovers current files with the shared workspace source policy. It excludes
    generated output and local state. It includes modified and added files and omits deleted
    files. It rejects source paths that leave the workspace and linked source directories.
    It writes the umbrella version into the candidate ``CITATION.cff`` (see
    ``render_citation``). Builds and validation use this snapshot, so archives describe the
    same source candidate.

    Parameters
    ----------
    destination : Path
        Fresh candidate directory outside workspace. Existing destinations are rejected.
    workspace : Path, optional
        Authored workspace to copy; the default is the directory containing this Nox
        configuration.

    Returns
    -------
    Path
        Destination path after copying source and rendering candidate citation metadata.
    """
    copy_workspace_source(workspace, destination)
    citation = destination / "CITATION.cff"
    if citation.is_file():
        project = tomllib.loads((destination / "pyproject.toml").read_text(encoding="utf-8"))
        citation.write_text(
            render_citation(citation.read_text(encoding="utf-8"), project["project"]["version"]),
            encoding="utf-8",
        )
    return destination


@nox.session
def quality(session: nox.Session) -> None:
    """Run the static checks of ``run_local_quality_checks.py`` in a locked environment.

    Parameters
    ----------
    session : nox.Session
        Environment receiving every workspace distribution and the development tools.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The runner defines the checks: Ruff, the repository policy, strict mypy, the import
    source check, and Import Linter. It keeps its report in a new dated artifact folder.
    Quality does not execute tests; run the ``tests`` session separately before review.
    """

    _configure_headless_environment(session)
    _sync_locked(session)
    session.run("python", "run_local_quality_checks.py", *session.posargs)


@nox.session
def tests(session: nox.Session) -> None:
    """Run all selected workspace behavior tests in an isolated environment.

    Pytest discovers tests from the current source. Uncommitted changes are included.
    A Nox session runs commands in an isolated Python environment.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.

    Returns
    -------
    None
        No return value.
    """

    _configure_headless_environment(session)
    _sync_locked(session)
    session.run(
        "python",
        "run_all_tests.py",
        *session.posargs,
        "--fail-on-skips",
    )


@nox.session
def slow(session: nox.Session) -> None:
    """Run the tests marked ``slow`` in every test path, which the ordinary suite deselects.

    Parameters
    ----------
    session : nox.Session
        Locked environment with every workspace distribution and the test tools.
        ``session.posargs`` can narrow the selection to test paths.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Slow tests start fresh Python processes, for example to check the first import of each
    public package or to run a complete example script. The pytest configuration deselects
    them by default (``-m 'not slow'``). This session selects only them through
    ``run_all_tests.py --markers slow`` in strict mode, where a skip fails the run. The
    pre-release checks run this session as the ``slow-tests`` stage.
    """

    _configure_headless_environment(session)
    _sync_locked(session)
    session.run(
        "python",
        "run_all_tests.py",
        "--markers",
        "slow",
        "--fail-on-skips",
        *session.posargs,
    )


@nox.session
def base_install(session: nox.Session) -> None:
    """Check numerical behavior and optional-feature errors with a base installation.

    Exclude optional dependencies so the checks exercise the declared minimum
    installation
    interface rules.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.

    Returns
    -------
    None
        No return value.
    """
    _configure_headless_environment(session)
    requirements = _export_locked(
        session, ("--package", "designoptpy-core", "--no-dev", "--no-emit-workspace")
    )
    session.install("-r", str(requirements))
    session.install("--no-deps", "packages/designoptpy-core")
    session.chdir(session.create_tmp())
    session.run(
        "python",
        "-c",
        """
import importlib.util
import numpy as np
from designoptpy.core import measure_to_deficit
from designoptpy.core.io import read_workbook_model_data
from designoptpy.core.plotting import colormap_cmocean
for dependency in ('openpyxl', 'defusedxml', 'python_calamine', 'cmocean'):
    if importlib.util.find_spec(dependency) is not None:
        raise RuntimeError('base-install lane unexpectedly contains ' + dependency)
deficit, _ = measure_to_deficit([[0.5]], [0.0], [1.0])
assert np.all(deficit <= 0)
callbacks = ((lambda: read_workbook_model_data('unused.xlsx', has_header=True),
              'designoptpy-core[io]'),
             (lambda: read_workbook_model_data('unused.ods', has_header=True),
              'designoptpy-core[io]'),
             (lambda: colormap_cmocean('thermal'), 'designoptpy-core[colors]'))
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
@nox.parametrize("target", tuple(TEST_PATHS))
def isolated(session: nox.Session, target: str) -> None:
    """Test one distribution (an installable Python project with its own metadata and version)
    with only its declared dependency layer installed.

    Parameters
    ----------
    session : nox.Session
        Nox-managed isolated environment.
    target : str
        Distribution selected by the Nox parameterization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    These sessions verify that each publishable distribution is independently
    installable using only its declared runtime dependencies. ``uv export`` selects the
    distribution, the workspace distributions that it requires, and their locked
    third-party dependencies. The only addition is the ``test`` dependency group, which
    holds pytest alone. Thus an undeclared import of a development tool, such as
    ``packaging``, fails here instead of being satisfied by the development environment.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    distribution = next(item.name for item in RELEASE_DISTRIBUTIONS if item.target == target)
    _sync_locked(
        session,
        ("--package", distribution, "--no-dev", "--all-extras"),
        (("--only-group", "test"),),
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
    """Run eligible distributions from their built wheels on selected declared Python runtimes.

    Each project's requires-python controls eligibility independently. The session builds the
    wheels, installs the eligible ones with their declared dependencies, and runs the behavior
    tests of the implementation libraries, the application, and eligible umbrella
    integration.
    The tests import the installed wheels, so a file missing from a wheel fails them.
    The behavior suite checks repository tooling with its development dependencies.
    The session resolves dependencies for this runtime rather than imposing the umbrella
    lock's range.
    Dependency incompatibilities fail installation instead of forcing equal ranges.
    Nox runs commands in isolated Python environments.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.

    Returns
    -------
    None
        No return value.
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
    wheels = _built_wheels(session)
    session.install("pytest>=9.0.3,<10")
    session.install(*_wheel_requirements(wheels, names))
    session.run(
        "pytest",
        "-q",
        "--fail-on-skips",
        *_pytest_arguments(session, f"matrix-{session.python}"),
        *test_roots,
    )


def _dependency_range(session: nox.Session, resolution: str) -> None:
    """Install the built wheels at one dependency-range edge and run their behavior tests.

    The function resolves either the minimum direct requirements (``lowest-direct``) or the
    newest compatible requirements (``highest``) for the selected environment. The declared
    third-party requirements are passed directly, so the minimum resolution applies to them.
    The test roots are calculated from the workspace metadata, as in the ``matrix``
    session, so a new or removed test file needs no change here.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.
    resolution : str
        uv dependency policy: lowest-direct for declared minimums, or highest for newest
        compatible versions.

    Returns
    -------
    None
        No return value.
    """

    _configure_headless_environment(session)
    wheels = _built_wheels(session)
    session.install("pytest>=9.0.3,<10")
    session.install(
        "--resolution",
        resolution,
        *_wheel_requirements(wheels, PUBLISHABLE_DISTRIBUTIONS),
        *_third_party_requirements(),
    )
    session.run(
        "pytest",
        "-q",
        *_pytest_arguments(session, f"dependencies-{resolution}"),
        *matrix_test_roots(PUBLISHABLE_DISTRIBUTIONS),
    )


@nox.session(name="dependencies-minimum", python=UMBRELLA_PYTHON_VERSIONS[0])
def dependencies_minimum(session: nox.Session) -> None:
    """Test declared direct-dependency minimum versions on the oldest supported Python version.

    Parameters
    ----------
    session : nox.Session
        Oldest selected umbrella runtime receiving lowest-direct dependencies.

    Returns
    -------
    None
        No return value.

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

    Returns
    -------
    None
        No return value.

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

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The session installs the complete distribution set, so examples exercise package
    composition. It adds only the ``test`` dependency group (pytest), so an example cannot
    rely on a development tool that its project does not declare.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(
        session,
        ("--package", "designoptpy-examples", "--no-dev"),
        (("--only-group", "test"),),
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
def security(session: nox.Session) -> None:
    """Run the security checks: Bandit, the credential-name check, and pip-audit.

    Parameters
    ----------
    session : nox.Session
        Locked environment containing the production distributions and security tools.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    ``run_security_checks.py`` is the single security entry point; its help names the rules
    and the reviewed Bandit exclusions. Static analysis inspects source without executing
    it. Dependency advisories identify reported vulnerabilities in locked dependency
    versions.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    _sync_locked(session)
    session.run("python", "run_security_checks.py")


@nox.session
def package(session: nox.Session) -> None:
    """Build wheels and source distributions, test each exact installed set, and retain them.

    Parameters
    ----------
    session : nox.Session
        Build environment that controls the clean archive-installation environments.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Supplying each complete archive set to one installation command ensures that
    inter-distribution requirements resolve to the exact archives just built. Each
    component wheel is also installed alone with its locked runtime dependencies.
    When ``DESIGNOPTPY_ARTIFACT_DIR`` is set, the session copies the tested archives there
    and copies the tested ``uv.lock`` to ``qualification-inputs``.

    A Nox session runs named commands in an isolated Python environment.
    """

    _configure_headless_environment(session)
    bound_candidate = os.environ.get("DESIGNOPTPY_CANDIDATE_WORKSPACE")
    build_root = (
        Path(bound_candidate)
        if bound_candidate
        else snapshot_workspace(Path(session.create_tmp()) / "candidate")
    )
    session.chdir(build_root)
    locked_requirements = _export_locked(
        session, ("--package", "designoptpy", "--no-dev", "--no-emit-workspace")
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
        _test_artifact_set(
            session,
            kind,
            artifacts,
            locked_requirements,
            build_requirements,
        )

    retained_root = os.environ.get("DESIGNOPTPY_ARTIFACT_DIR")
    _test_component_wheels(session, artifact_sets["wheel"])
    if retained_root is not None:
        inputs = Path(retained_root).parent / "qualification-inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build_root / "uv.lock", inputs / "uv.lock")
        retained = Path(retained_root)
        retained.mkdir(parents=True, exist_ok=True)
        for artifact in (*artifact_sets["wheel"], *artifact_sets["sdist"]):
            shutil.copy2(artifact, retained / artifact.name)


def _test_component_wheels(session: nox.Session, wheels: Sequence[Path]) -> None:
    """Check each component wheel independently with its required runtime dependencies.

    A wheel contains a built Python installation.
    A component is an independently installable project.
    The umbrella selects component dependencies and provides no implementation package.
    Install only locked runtime dependencies and newly built sibling wheels.
    This tests independent installation because the umbrella cannot supply missing dependencies.
    These installation checks run in the separate package qualification session.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.
    wheels : Sequence[Path]
        Built archive paths. Each non-umbrella wheel is imported in its own clean
        environment.

    Returns
    -------
    None
        No return value.
    """
    for index, wheel in enumerate(wheels):
        name = _artifact_distribution(wheel)
        if name == "designoptpy":
            continue
        runtime = _export_locked(
            session, ("--package", name, "--no-dev", "--no-emit-workspace"), name
        )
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
            "assert 'designoptpy' not in "
            "{d.metadata['Name'] for d in importlib.metadata.distributions()}",
            external=True,
        )


def _venv_python(venv_root: Path) -> Path:
    """Return the Python interpreter path within a virtual environment (an isolated Python
    installation and dependency set).

    The path lies in the platform-specific Scripts or bin directory.

    Parameters
    ----------
    venv_root : Path
        Virtual-environment root, using the current operating system's bin or Scripts
        layout.

    Returns
    -------
    Path
        Expected interpreter path. Existence and executability are not checked.
    """

    if os.name == "nt":
        return venv_root / "Scripts" / "python.exe"
    return venv_root / "bin" / "python"


def _venv_script(venv_root: Path, name: str) -> Path:
    """Return an installed console-script path within a virtual environment (an isolated Python
    installation and dependency set).

    The path uses the platform-specific executable suffix and script directory.

    A console script is a command installed by a Python distribution to call its
    configured entry function.

    Parameters
    ----------
    venv_root : Path
        Virtual-environment root, using the current operating system's bin or Scripts
        layout.
    name : str
        Console-script basename without the Windows .exe suffix.

    Returns
    -------
    Path
        Expected console-script path. Existence and executability are not checked.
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
    """Install one exact release-archive set and check its public behavior.

    A wheel contains a built Python installation. A source distribution contains build sources.
    The function checks library imports and command-line interfaces from the installed
    archives. Private environments prevent the working source tree from hiding missing package
    contents. The function also checks that source-distribution tests can be collected after
    isolated installation.

    Parameters
    ----------
    session : nox.Session
        Active Nox session providing its isolated interpreter, environment, temporary paths,
        and command runner.
    kind : str
        Archive selection: wheel or sdist. Source archives additionally install locked build
        tools.
    artifacts : Sequence[Path]
        Nonempty complete archive set, including the umbrella archive, located in one
        directory.
    locked_requirements : Path
        Exported locked third-party runtime requirements file.
    build_requirements : Path
        Exported locked build requirements file, used for source-archive installation.

    Returns
    -------
    None
        No return value.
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
                path for path in artifacts if _artifact_distribution(path) == "designoptpy"
            ).resolve()
        ),
        external=True,
    )
    session.run(str(python), "-c", ARTIFACT_BEHAVIOR_STATEMENT, external=True)
    session.run(str(_venv_script(environment, "designoptpy-xray")), "--help", external=True)
    if kind == "sdist":
        test_requirements = _export_locked(session, ("--only-group", "test"), "sdist-test-tools")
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
            if _artifact_distribution(archive_path) == "designoptpy":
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
