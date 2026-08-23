"""Repeatable quality sessions for the DesignOpt workspace."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import nox

nox.options.default_venv_backend = "uv"

PACKAGE_INSTALLS: dict[str, tuple[str, ...]] = {
    "meta": (
        "packages/designopt-core[all]",
        "packages/designopt-point",
        "packages/designopt-surrogate",
        "packages/designopt-sso[io]",
        "packages/designopt-truss[plot]",
        "apps/designopt-xray",
        "packages/designopt",
    ),
    "core": ("packages/designopt-core[all]",),
    "point": ("packages/designopt-core", "packages/designopt-point"),
    "surrogate": ("packages/designopt-core", "packages/designopt-surrogate"),
    "sso": (
        "packages/designopt-core",
        "packages/designopt-sso[io]",
    ),
    "truss": ("packages/designopt-core", "packages/designopt-truss[plot]"),
    "xray": (
        "packages/designopt-core",
        "packages/designopt-sso[io]",
        "apps/designopt-xray",
    ),
}

TEST_PATHS = {
    "meta": "packages/designopt/tests",
    "core": "packages/designopt-core/tests",
    "point": "packages/designopt-point/tests",
    "surrogate": "packages/designopt-surrogate/tests",
    "sso": "packages/designopt-sso/tests",
    "truss": "packages/designopt-truss/tests",
    "xray": "apps/designopt-xray/tests",
}

WORKSPACE_INSTALLS = (
    "packages/designopt-core[all]",
    "packages/designopt-point",
    "packages/designopt-surrogate",
    "packages/designopt-sso[io]",
    "packages/designopt-truss[plot]",
    "apps/designopt-xray",
    "packages/designopt",
)

PUBLISHABLE_DISTRIBUTIONS = (
    "designopt",
    "designopt-core",
    "designopt-point",
    "designopt-surrogate",
    "designopt-sso",
    "designopt-truss",
    "designopt-xray",
)

WHEEL_IMPORTS = (
    "designopt.core",
    "designopt.point",
    "designopt.surrogate",
    "designopt.sso",
    "designopt.truss",
    "designopt.xray",
)


def _install_editable(session: nox.Session, packages: Sequence[str]) -> None:
    """Install local distributions into a Nox environment in editable mode.

    Parameters
    ----------
    session : nox.Session
        Active isolated environment receiving the installations.
    packages : sequence of str
        Workspace-relative distribution paths, optionally with dependency
        extras such as ``"packages/designopt-core[all]"``.
    """

    for package in packages:
        session.install("-e", package)


def _wheel_import_statement() -> str:
    """Return a Python smoke statement importing every built distribution."""

    return "; ".join(f"import {module}" for module in WHEEL_IMPORTS)


@nox.session
def tests(session: nox.Session) -> None:
    """Run the complete workspace regression suite with coverage dependencies.

    Parameters
    ----------
    session : nox.Session
        Nox-managed environment into which all workspace distributions and test
        tools are installed.

    Notes
    -----
    Pytest discovers package, application, example, and policy tests according
    to the root ``pyproject.toml`` configuration. Branch coverage is measured
    and enforced against the thresholds in ``[tool.coverage.report]`` so this
    session, not only ``run_pre_release_checks.py``, catches a coverage
    regression.
    """

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("pytest>=8,<9", "pytest-cov>=5,<7")
    session.run(
        "pytest",
        "-q",
        "--basetemp=.nox/pytest-workspace",
        "--cov=designopt",
        "--cov-branch",
        "--cov-report=term-missing",
    )


@nox.session
@nox.parametrize("target", tuple(PACKAGE_INSTALLS))
def isolated(session: nox.Session, target: str) -> None:
    """Test one distribution with only its allowed dependency layer installed.

    Parameters
    ----------
    session : nox.Session
        Nox-managed isolated environment.
    target : {"meta", "core", "point", "surrogate", "sso", "truss", "xray"}
        Distribution selected by the Nox parameterization.

    Notes
    -----
    These sessions catch undeclared or upward dependencies that a fully
    populated workspace environment could otherwise hide.
    """

    _install_editable(session, PACKAGE_INSTALLS[target])
    session.install("pytest>=8,<9")
    session.run(
        "pytest",
        "-q",
        f"--basetemp=.nox/pytest-{target}",
        TEST_PATHS[target],
    )


@nox.session
def examples(session: nox.Session) -> None:
    """Run cross-package integration tests from the examples member.

    Parameters
    ----------
    session : nox.Session
        Environment receiving every distribution needed by the examples.
    """

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("pytest>=8,<9")
    session.run("pytest", "-q", "--basetemp=.nox/pytest-examples", "examples/tests")


@nox.session
def lint(session: nox.Session) -> None:
    """Check style and enforce the declared package dependency directions.

    Parameters
    ----------
    session : nox.Session
        Environment in which Ruff and Import Linter are installed and run.
    """

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("ruff>=0.6,<1", "import-linter>=2.1,<3")
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")
    session.run("lint-imports")


@nox.session
def types(session: nox.Session) -> None:
    """Run strict mypy checking against all importable distributions.

    Parameters
    ----------
    session : nox.Session
        Environment containing the workspace distributions and mypy.
    """

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("mypy>=1.11,<2")
    session.run("mypy")


@nox.session
def docs(session: nox.Session) -> None:
    """Build the whole-family MkDocs site with warnings treated as failures.

    Parameters
    ----------
    session : nox.Session
        Environment containing all importable packages, Material for MkDocs,
        and the Python mkdocstrings handler.
    """

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("mkdocs-material>=9.5,<10", "mkdocstrings[python]>=0.27,<1")
    session.run("mkdocs", "build", "--strict")


@nox.session
def package(session: nox.Session) -> None:
    """Build every wheel, install the wheel set, and import each distribution.

    Parameters
    ----------
    session : nox.Session
        Clean environment used to install and import the newly built wheels.

    Notes
    -----
    Wheels are built into Nox's temporary session directory rather than the
    source tree. Supplying every wheel to one installation command ensures
    that inter-distribution requirements resolve to the artifacts just built.
    """

    distribution_root = Path(session.create_tmp()) / "dist"
    session.run(
        "uv",
        "build",
        "--all-packages",
        "--wheel",
        "--out-dir",
        str(distribution_root),
        external=True,
    )
    wheels = tuple(sorted(distribution_root.glob("*.whl")))
    if len(wheels) != len(PUBLISHABLE_DISTRIBUTIONS):
        session.error(
            f"Expected {len(PUBLISHABLE_DISTRIBUTIONS)} wheels but found {len(wheels)} "
            f"in {distribution_root}."
        )
    session.install(*(str(wheel.resolve()) for wheel in wheels))
    session.run("python", "-c", _wheel_import_statement())
