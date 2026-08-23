"""Behavioral checks for the metadata-only DesignOpt umbrella distribution.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_umbrella_is_metadata_only_and_installs_every_distribution() -> None:
    """The umbrella owns no namespace files and declares every component dependency."""

    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    dependencies = metadata["project"]["dependencies"]
    expected = {
        "designopt-core",
        "designopt-point",
        "designopt-surrogate",
        "designopt-sso",
        "designopt-truss",
        "designopt-xray",
    }
    assert {
        requirement.split("[", maxsplit=1)[0].split(">=", maxsplit=1)[0]
        for requirement in dependencies
    } == expected
    assert metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["bypass-selection"]
    assert not (project_root / "src").exists()
