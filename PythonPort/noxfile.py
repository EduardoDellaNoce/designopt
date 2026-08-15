"""Repeatable quality sessions for the DesignOpt workspace."""

from __future__ import annotations

from collections.abc import Sequence

import nox

PACKAGE_INSTALLS: dict[str, tuple[str, ...]] = {
    "core": ("packages/designopt-core[all]",),
    "point": ("packages/designopt-core", "packages/designopt-point"),
    "surrogate": ("packages/designopt-core", "packages/designopt-surrogate"),
    "sso": (
        "packages/designopt-core",
        "packages/designopt-point",
        "packages/designopt-sso[io]",
    ),
    "truss": ("packages/designopt-core", "packages/designopt-truss[plot]"),
    "xray": (
        "packages/designopt-core",
        "packages/designopt-point",
        "packages/designopt-sso[io]",
        "apps/designopt-xray",
    ),
}

TEST_PATHS = {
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
)


def _install_editable(session: nox.Session, packages: Sequence[str]) -> None:
    """Install local distributions through their public package metadata."""

    for package in packages:
        session.install("-e", package)


@nox.session
def tests(session: nox.Session) -> None:
    """Run the complete workspace regression suite."""

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("pytest>=8,<9", "pytest-cov>=5,<7", "hypothesis>=6.100,<7")
    session.run("pytest", "-q", "--basetemp=.nox/pytest-workspace")


@nox.session
@nox.parametrize("target", tuple(PACKAGE_INSTALLS))
def isolated(session: nox.Session, target: str) -> None:
    """Test one distribution with only its declared dependency layer."""

    _install_editable(session, PACKAGE_INSTALLS[target])
    session.install("pytest>=8,<9", "hypothesis>=6.100,<7")
    session.run(
        "pytest",
        "-q",
        f"--basetemp=.nox/pytest-{target}",
        TEST_PATHS[target],
    )


@nox.session
def examples(session: nox.Session) -> None:
    """Run cross-package integration tests from the examples member."""

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("pytest>=8,<9", "hypothesis>=6.100,<7")
    session.run("pytest", "-q", "--basetemp=.nox/pytest-examples", "examples/tests")


@nox.session
def lint(session: nox.Session) -> None:
    """Check formatting, imports, and static lint rules."""

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("ruff>=0.6,<1", "import-linter>=2.1,<3")
    session.run("ruff", "check", ".")
    session.run("lint-imports")


@nox.session
def types(session: nox.Session) -> None:
    """Run static type checking against all library distributions."""

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("mypy>=1.11,<2")
    session.run("mypy")


@nox.session
def docs(session: nox.Session) -> None:
    """Build the whole-family documentation with strict link checking."""

    _install_editable(session, WORKSPACE_INSTALLS)
    session.install("mkdocs-material>=9.5,<10", "mkdocstrings[python]>=0.27,<1")
    session.run("mkdocs", "build", "--strict")
