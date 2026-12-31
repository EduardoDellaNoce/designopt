# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define the Nox sessions that check the DesignOptPy workspace in isolated environments.

Nox runs named sessions. A session runs its commands in its own virtual environment: an
isolated Python installation with its own installed packages. Run one session from the
``designoptpy`` folder with ``uv run nox -s <session>``. ``uv run nox --list`` lists the
sessions.

The sessions install the workspace in one of two ways:

- Locked sessions install the exact versions that ``uv.lock``, the dependency lock, records.
  Their results are repeatable. ``quality``, ``tests``, ``slow``, ``base_install``,
  ``isolated``, ``examples``, and ``security`` are locked sessions.
- Archive sessions build archives from the current source and install them. A wheel is a
  built installation archive. A source distribution (sdist) holds the build sources. The tests
  then import the installed files, so a module or data file missing from an archive fails
  them. ``matrix``, ``dependencies-minimum``, ``dependencies-latest``, and ``package`` are
  archive sessions. During release checks they share the candidate's pure Python wheels.
  Except ``package``, they resolve the declared requirements for their own Python runtime
  instead of using the lock.

The module ``tooling.workspace`` defines the terms distribution, umbrella, and component. The
umbrella is the ``designoptpy`` distribution.

The static checks and the behavior tests are defined once, in ``run_local_quality_checks.py``
and ``run_all_tests.py``. The ``quality``, ``tests``, and ``slow`` sessions only supply their
locked environments.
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
from packaging.tags import Tag
from packaging.utils import canonicalize_name, parse_wheel_filename

from run_all_tests import worker_arguments
from tooling.distributions import (
    RELEASE_DISTRIBUTIONS,
    artifact_identity,
    matching_artifact_pairs,
    record_candidate_archives,
    verify_candidate_archives,
)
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
    """Return the behavior test folders of the selected distributions.

    Each component with an import package gives its ``tests`` folder. The umbrella gives only
    ``tests/integration``, its cross-component tests, when that folder exists. Its other tests
    check repository tooling. The ``tests`` session runs them with the development
    dependencies, so the runtime sessions do not repeat them.

    Parameters
    ----------
    distribution_names : sequence of str
        Normalized names of the distributions that support the selected Python runtime.
    workspace : pathlib.Path, default=PYTHON_ROOT
        Workspace folder that holds the distribution metadata.

    Returns
    -------
    tuple of str
        Existing test folders relative to ``workspace``, in workspace discovery order.
        Distributions that are not buildable give no folder.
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
    """Give the session private temporary and plotting-cache folders and the Agg backend.

    The root ``conftest.py`` selects the noninteractive Agg plotting backend only for pytest.
    The sessions also run Python outside pytest, such as the installed-archive check and
    ``designoptpy-xray --help``, so the session sets ``MPLBACKEND=Agg`` too.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.

    Returns
    -------
    pathlib.Path
        Private temporary folder of the session. ``TEMP``, ``TMP``, and ``TMPDIR`` point to it,
        and ``MPLCONFIGDIR`` points to its ``matplotlib`` subfolder.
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
    """Export one locked dependency selection from ``uv.lock`` to a requirements file.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    selection : sequence of str
        ``uv export`` arguments that choose a package, extras (named groups of optional
        dependencies), and dependency groups. Without ``--no-emit-workspace``, the file also
        lists each workspace project that the selection needs, as an editable path.
    label : str, default="locked-requirements"
        File stem in the session temporary folder.

    Returns
    -------
    pathlib.Path
        Path of the requirements file. A failed export stops the session.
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
    """Install locked dependency selections, with the workspace projects in editable mode.

    An editable installation imports from the working source tree instead of a copy, so the
    session checks the current source, uncommitted changes included.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    selection : sequence of str, default=("--all-extras", "--all-groups")
        ``uv export`` arguments of the main selection. The default selects the umbrella with
        every extra and dependency group, which needs every workspace distribution.
    additional_selections : sequence of sequence of str, default=()
        Further selections, installed after the main one. An example is the test tools, kept
        apart from the runtime requirements of a distribution.
    """

    for index, current in enumerate((selection, *additional_selections)):
        session.install("-r", str(_export_locked(session, current, f"locked-{index}")))


def _built_wheels(session: nox.Session) -> Path:
    """Reuse the candidate's universal Python 3 wheels or build wheels for this session.

    A diagnostic run can omit the package stage. Its first runtime session then builds
    wheels in the private execution folder. Standalone sessions always build their own.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.

    Returns
    -------
    pathlib.Path
        Folder that holds the wheels. A failed build stops the session.
    """

    wheels = Path(session.create_tmp()) / "wheels"
    marker = os.environ.get("DESIGNOPTPY_WHEEL_REUSE_MARKER")
    candidate = os.environ.get("DESIGNOPTPY_CANDIDATE_WORKSPACE")
    if marker and candidate and Path(candidate).resolve() == PYTHON_ROOT:
        retained = os.environ.get("DESIGNOPTPY_ARTIFACT_DIR")
        shared = Path(retained) if retained else PYTHON_ROOT.parent / "diagnostic-wheels"
        if not retained and not shared.exists():
            session.run(
                "uv", "build", "--all-packages", "--wheel", "--out-dir", str(shared), external=True
            )
            record_candidate_archives(PYTHON_ROOT, shared.iterdir())
            return shared

        verify_candidate_archives(PYTHON_ROOT, shared)
        universal = Tag("py3", "none", "any")
        if all(universal in parse_wheel_filename(p.name)[3] for p in shared.glob("*.whl")):
            session.log(f"Reused candidate wheels: {shared}")
            Path(marker).touch()
            return shared

    session.run("uv", "build", "--all-packages", "--wheel", "--out-dir", str(wheels), external=True)
    return wheels


def _wheel_requirements(wheels: Path, names: Sequence[str]) -> tuple[str, ...]:
    """Return a direct file reference to the built wheel of each named distribution.

    A direct reference installs exactly that wheel, so a package index cannot supply another
    distribution with the same name. Name the workspace dependencies of each distribution too.
    Otherwise the installer looks for them in a package index.

    Parameters
    ----------
    wheels : pathlib.Path
        Folder with one built wheel per distribution.
    names : sequence of str
        Normalized workspace distribution names, in installation order.

    Returns
    -------
    tuple of str
        One requirement per name, such as ``name[all] @ file:///...``. The ``all`` extra is
        selected where the distribution declares it.

    Raises
    ------
    KeyError
        If a name is not a workspace project or has no wheel in ``wheels``.
    """

    extras = {project.name: project.extras for project in discover_workspace(PYTHON_ROOT)}
    files = {artifact_identity(path.name)[0]: path for path in wheels.glob("*.whl")}
    return tuple(
        f"{name}{'[all]' if 'all' in extras[name] else ''} @ {files[name].resolve().as_uri()}"
        for name in names
    )


def _third_party_requirements() -> tuple[str, ...]:
    """Return every third-party requirement that a distribution declares, extras included.

    uv applies the ``lowest-direct`` resolution only to the requirements given to the
    installer. The requirements of an installed wheel are indirect. Passing these declarations
    directly makes the ``dependencies-minimum`` session test each declared lower bound.

    Returns
    -------
    tuple of str
        Sorted distinct requirement strings of the buildable projects, without the
        requirements on workspace distributions.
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
    """Return the pytest arguments that give one run its own temporary and cache folders.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    label : str
        Run label. The folder name is ``pytest-<label>``.

    Returns
    -------
    tuple of str
        The ``--basetemp`` and ``cache_dir`` argument tokens.
    """

    root = Path(session.create_tmp()) / f"pytest-{label}"
    return f"--basetemp={root}", "-o", f"cache_dir={root / 'cache'}"


def _artifact_distribution(path: Path) -> str:
    """Return the normalized distribution name of a release archive.

    The packaging rules parse the name from the wheel or source-distribution file name, so a
    name prefix that another distribution shares cannot cause a wrong match.

    Parameters
    ----------
    path : pathlib.Path
        Wheel or ``.tar.gz`` source-distribution path.

    Returns
    -------
    str
        Normalized name of a publishable distribution.

    Raises
    ------
    ValueError
        If the file name is not a valid archive name or names a distribution that is not
        publishable.
    """

    return artifact_identity(path.name, projects=PUBLISHABLE_DISTRIBUTIONS)[0]


def render_citation(text: str, version: str) -> str:
    """Return citation text whose ``version:`` entry holds the given version.

    CFF, the Citation File Format, is a plain-text format for software citation metadata. The
    package candidate receives the rendered text, so the authored ``CITATION.cff`` does not
    need a version that is kept in step with the project.

    Parameters
    ----------
    text : str
        Complete ``CITATION.cff`` text.
    version : str
        Version of the metadata-only ``designoptpy`` project.

    Returns
    -------
    str
        Text with the ``version:`` entry replaced, or with one entry appended when none exists.

    Raises
    ------
    ValueError
        If the text has more than one ``version:`` entry, so the entry to replace is ambiguous.

    Examples
    --------
    >>> print(render_citation("title: DesignOptPy", "0.1.0"))
    title: DesignOptPy
    version: "0.1.0"
    <BLANKLINE>
    """

    pattern = r"(?m)^version:[^\n]*$"
    entries = re.findall(pattern, text)
    if len(entries) > 1:
        raise ValueError("Citation metadata contains duplicate version entries.")
    entry = f'version: "{version}"'
    return re.sub(pattern, entry, text) if entries else text.rstrip() + "\n" + entry + "\n"


def snapshot_workspace(destination: Path, workspace: Path = PYTHON_ROOT) -> Path:
    """Copy the current workspace source into a new package candidate folder, without Git.

    The shared workspace source policy (``tooling.repository``) selects the files. It includes
    modified and added files and omits deleted files, generated output, and local state. The
    candidate ``CITATION.cff`` receives the umbrella version (see :func:`render_citation`).
    Builds and validation use this one snapshot, so all archives describe the same source.

    Parameters
    ----------
    destination : pathlib.Path
        New candidate folder outside the workspace.
    workspace : pathlib.Path, default=PYTHON_ROOT
        Workspace to copy. The default is the folder of this file.

    Returns
    -------
    pathlib.Path
        ``destination``, after the copy.

    Raises
    ------
    FileExistsError
        If ``destination`` already exists.
    ValueError
        If ``destination`` is inside the workspace, a source path leaves the workspace, or a
        source folder is a link.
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

    The environment holds every workspace distribution and the development tools. The session
    arguments go to the runner. The session runs no behavior tests; run the ``tests`` session
    for them.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    """

    _configure_headless_environment(session)
    _sync_locked(session)
    session.run("python", "run_local_quality_checks.py", *session.posargs)


@nox.session(name="tests")
def behavior_tests(session: nox.Session) -> None:
    """Run the behavior tests of ``run_all_tests.py`` in strict mode in a locked environment.

    The function name stays outside the pytest ``test*`` pattern, so doctest collection of this file
    does not run it as a test.

    Strict mode (``--fail-on-skips``) is defined in ``run_all_tests.py``. The session arguments
    go to the runner, for example to select test paths.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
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
    """Run only the tests marked ``slow``, in strict mode, in a locked environment.

    Slow tests start new Python processes, for example to check the first import of each
    public package or to run a complete example script. The pytest configuration deselects them
    by default (``-m 'not slow'``).

    Parameters
    ----------
    session : nox.Session
        Active Nox session. ``session.posargs`` can narrow the selection to test paths.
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
    """Check ``designoptpy-core`` installed without its optional dependencies.

    The session installs ``designoptpy-core`` alone, with only its locked required
    dependencies. It checks that no optional dependency is present, that a numerical function
    works, and that each optional feature raises ImportError with the name of the extra to
    install.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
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
    """Test one publishable distribution with only its declared dependencies installed.

    ``uv export`` selects the distribution with all its extras, the workspace distributions
    that it requires, and their locked third-party dependencies. The only addition is the
    ``test`` dependency group, which holds pytest alone. Thus an undeclared import of a
    development tool, such as ``packaging``, fails here instead of being satisfied by the
    development environment. A distribution without behavior tests, such as the umbrella, only
    prints its installed version.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    target : str
        Session target of the distribution, from the Nox parameterization.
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
    """Test the built wheels on each selected Python runtime that the projects declare.

    The ``requires-python`` field of each project decides independently whether the project
    joins the run on a runtime (see ``tooling.runtimes``). The session installs the eligible
    wheels and resolves their declared dependencies for this runtime. A dependency conflict
    fails the installation. The session then runs their behavior tests (see
    :func:`matrix_test_roots`) in strict mode. It fails when no distribution supports the
    runtime or no behavior tests apply.

    Parameters
    ----------
    session : nox.Session
        Active Nox session. ``session.python`` is the runtime under test.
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
    session.install("pytest>=9.0.3,<10", "pytest-xdist>=3.9,<4")
    session.install(*_wheel_requirements(wheels, names))
    session.run(
        "pytest",
        "-q",
        "--fail-on-skips",
        *worker_arguments(),
        *_pytest_arguments(session, f"matrix-{session.python}"),
        *test_roots,
    )


def _dependency_range(session: nox.Session, resolution: str) -> None:
    """Install the built wheels at one edge of the dependency ranges and run their tests.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    resolution : {"lowest-direct", "highest"}
        uv resolution policy. ``"lowest-direct"`` installs the declared minimum of each direct
        requirement. ``"highest"`` installs the newest compatible versions.
    """

    _configure_headless_environment(session)
    wheels = _built_wheels(session)
    session.install("pytest>=9.0.3,<10", "pytest-xdist>=3.9,<4")
    session.install(
        "--resolution",
        resolution,
        *_wheel_requirements(wheels, PUBLISHABLE_DISTRIBUTIONS),
        *_third_party_requirements(),
    )
    session.run(
        "pytest",
        "-q",
        *worker_arguments(),
        *_pytest_arguments(session, f"dependencies-{resolution}"),
        *matrix_test_roots(PUBLISHABLE_DISTRIBUTIONS),
    )


@nox.session(name="dependencies-minimum", python=UMBRELLA_PYTHON_VERSIONS[0])
def dependencies_minimum(session: nox.Session) -> None:
    """Test the declared minimum versions of the direct dependencies on the oldest Python.

    Parameters
    ----------
    session : nox.Session
        Active Nox session on the oldest selected runtime that the umbrella supports.
    """

    _dependency_range(session, "lowest-direct")


@nox.session(name="dependencies-latest", python=UMBRELLA_PYTHON_VERSIONS[-1])
def dependencies_latest(session: nox.Session) -> None:
    """Test the newest compatible dependencies on the newest Python.

    Parameters
    ----------
    session : nox.Session
        Active Nox session on the newest selected runtime that the umbrella supports.
    """

    _dependency_range(session, "highest")


@nox.session
def examples(session: nox.Session) -> None:
    """Run the example tests with every distribution that the examples use installed.

    The session installs ``designoptpy-examples`` with its locked dependencies and only the
    ``test`` dependency group (pytest). Thus an example cannot rely on a development tool that
    its project does not declare.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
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
    """Run the security checks of ``run_security_checks.py`` in a locked environment.

    The module docstring of ``run_security_checks.py`` names the checks, their rules, and the
    reviewed Bandit exclusions.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    """

    _configure_headless_environment(session)
    _sync_locked(session)
    session.run("python", "run_security_checks.py")


@nox.session
def package(session: nox.Session) -> None:
    """Build all wheels and source distributions, test each installed archive set, and keep them.

    The session builds from a source snapshot (see :func:`snapshot_workspace`), or from the
    folder in ``DESIGNOPTPY_CANDIDATE_WORKSPACE`` when that variable is set. It installs each
    complete archive set, first the wheels and then the source distributions, in one command,
    so the requirements between distributions resolve to the archives just built. It then
    installs each component wheel alone with its locked runtime dependencies. When
    ``DESIGNOPTPY_ARTIFACT_DIR`` is set, the session copies the tested archives to that folder
    and the tested ``uv.lock`` to a sibling ``qualification-inputs`` folder. The session fails
    unless each publishable distribution has one wheel and one source archive of the same
    version.

    Parameters
    ----------
    session : nox.Session
        Active Nox session that builds the archives and creates the clean installation
        environments.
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
    archives = (*artifact_sets["wheel"], *artifact_sets["sdist"])
    if not matching_artifact_pairs((path.name for path in archives), PUBLISHABLE_DISTRIBUTIONS):
        session.error(f"Expected one matching wheel and sdist per project in {distribution_root}.")
    if bound_candidate:
        record_candidate_archives(build_root, archives)
    for kind, artifacts in artifact_sets.items():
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
        for artifact in archives:
            shutil.copy2(artifact, retained / artifact.name)


def _test_component_wheels(session: nox.Session, wheels: Sequence[Path]) -> None:
    """Install each component wheel alone in a new environment and import its packages.

    Each environment receives only the locked runtime dependencies of the component and the
    sibling wheels just built. The umbrella is not installed, so it cannot supply a dependency
    that the component does not declare. The check also asserts that the umbrella is absent.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    wheels : sequence of pathlib.Path
        Built wheels in one folder. The umbrella wheel is skipped.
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
    """Return the interpreter path of a virtual environment on this platform, without a check."""

    if os.name == "nt":
        return venv_root / "Scripts" / "python.exe"
    return venv_root / "bin" / "python"


def _venv_script(venv_root: Path, name: str) -> Path:
    """Return the path of an installed command in a virtual environment, without a check."""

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
    """Install one complete release-archive set in a new environment and check its behavior.

    The new environment keeps the working source tree off the import path, so the source tree
    cannot hide a file that is missing from an archive. The check runs library calls and the
    ``designoptpy-xray --help`` command. For source distributions, it also extracts each
    component archive and checks that pytest can collect its tests.

    Parameters
    ----------
    session : nox.Session
        Active Nox session.
    kind : {"wheel", "sdist"}
        Archive kind. Source distributions also need the locked build tools.
    artifacts : sequence of pathlib.Path
        Complete archive set of one kind, umbrella included, in one folder.
    locked_requirements : pathlib.Path
        Requirements file with the locked third-party runtime requirements.
    build_requirements : pathlib.Path
        Requirements file with the locked build tools.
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
