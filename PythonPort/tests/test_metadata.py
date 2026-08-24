"""Behavioral checks for the consolidated DesignOpt library distribution.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_library_contains_every_internal_module_and_runtime_dependency() -> None:
    """The one library wheel owns all modules and their shared dependency set."""

    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    expected_modules = {"core", "point", "surrogate", "sso", "truss"}
    source_root = project_root / "src" / "designopt"
    assert {
        path.name
        for path in source_root.iterdir()
        if path.is_dir() and (path / "__init__.py").is_file()
    } == expected_modules

    expected_dependencies = {
        "matplotlib",
        "numpy",
        "scikit-learn",
        "scipy",
    }
    assert {
        requirement.split(">=", maxsplit=1)[0]
        for requirement in metadata["project"]["dependencies"]
    } == expected_dependencies
    assert "scipy>=1.11.4,<2" in metadata["project"]["dependencies"]
    assert set(metadata["project"]["optional-dependencies"]) == {"all", "colors", "io"}
    assert "defusedxml>=0.7.1,<1" in metadata["project"]["optional-dependencies"]["io"]
    assert "defusedxml>=0.7.1,<1" in metadata["project"]["optional-dependencies"]["all"]
    assert metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/designopt"]
    assert metadata["tool"]["hatch"]["build"]["targets"]["sdist"]["include"] == [
        "/src/designopt",
        "/tests",
        "/README.md",
        "/LICENSE-MIT", "/LICENSE-APACHE",
        "/NOTICE",
        "/CHANGELOG.md",
        "/CITATION.cff",
        "/CONTRIBUTING.md",
        "/SECURITY.md",
        "/pyproject.toml",
    ]
    assert metadata["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"] == [
        "**/.mpl-cache",
        "**/__pycache__",
        "**/*.pyc",
    ]
    assert "pytest>=9.0.3,<10" in metadata["dependency-groups"]["dev"]
    assert metadata["dependency-groups"]["build"] == ["hatchling>=1.27,<2"]
    assert "pytest>=9.0.3,<10" in metadata["dependency-groups"]["dev"]
