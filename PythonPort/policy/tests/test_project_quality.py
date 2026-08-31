"""Release metadata and source-license contracts for Python distributions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.repository_policy

PYTHON_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = PYTHON_ROOT / "apps" / "designopt-xray"


def _library_source_files() -> tuple[Path, ...]:
    """Return every source file shipped by a library or application distribution."""

    roots = (PYTHON_ROOT / "src", APP_ROOT / "src")
    return tuple(path for root in roots for path in sorted(root.rglob("*.py")))


def test_library_and_application_have_independent_release_metadata() -> None:
    """The library and application retain distinct, buildable package contracts."""

    with (PYTHON_ROOT / "pyproject.toml").open("rb") as stream:
        library = tomllib.load(stream)
    with (APP_ROOT / "pyproject.toml").open("rb") as stream:
        application = tomllib.load(stream)

    assert library["project"]["name"] == "designopt"
    assert application["project"]["name"] == "designopt-xray"
    assert library["project"]["license"] == "MIT OR Apache-2.0"
    assert application["project"]["license"] == "MIT OR Apache-2.0"
    assert application["project"]["requires-python"] == library["project"]["requires-python"]
    assert any(
        dependency.startswith("designopt[io]")
        for dependency in application["project"]["dependencies"]
    )
    assert library["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/designopt"]
    assert application["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/designopt"
    ]


def test_source_files_carry_the_spdx_identifier() -> None:
    """Every shipped Python source declares the distribution's license."""

    missing = [
        path.relative_to(PYTHON_ROOT).as_posix()
        for path in _library_source_files()
        if "SPDX-License-Identifier: MIT OR Apache-2.0" not in path.read_text(encoding="utf-8")
    ]
    assert not missing, f"Python sources without the license identifier: {missing}"


def test_examples_are_a_separate_distribution() -> None:
    """Tutorials and integration examples retain their own package metadata and license files."""

    examples_root = PYTHON_ROOT / "examples"
    with (examples_root / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert project["name"] == "designopt-examples"
    assert project["license"] == "MIT OR Apache-2.0"
    assert (examples_root / "LICENSE-MIT").is_file()
    assert (examples_root / "LICENSE-APACHE").is_file()
