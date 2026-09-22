"""Fresh-process import contracts for public core façades.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

_CORE_FACADES = (
    "designopt.core",
    "designopt.core.arrays",
    "designopt.core.geometry",
    "designopt.core.io",
    "designopt.core.metrics",
    "designopt.core.plotting",
    "designopt.core.regions",
    "designopt.core.sampling",
)


def _run_fresh(code: str) -> None:
    """Run one isolated interpreter and surface its complete import failure."""

    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("module_name", _CORE_FACADES)
def test_each_public_core_facade_imports_first(module_name: str) -> None:
    """Every public core façade imports and resolves its exports in a clean process."""

    _run_fresh(
        "import importlib; "
        f"module = importlib.import_module({module_name!r}); "
        "[getattr(module, name) for name in getattr(module, '__all__', ())]"
    )


@pytest.mark.parametrize(
    ("first", "second"),
    (
        ("designopt.core.regions", "designopt.core.geometry"),
        ("designopt.core.geometry", "designopt.core.regions"),
    ),
)
def test_geometry_and_regions_preserve_identity_in_either_import_order(
    first: str,
    second: str,
) -> None:
    """Lazy façade exports retain their defining-module identity in either order."""

    _run_fresh(
        "import importlib; "
        f"importlib.import_module({first!r}); "
        f"importlib.import_module({second!r}); "
        "geometry = importlib.import_module('designopt.core.geometry'); "
        "regions = importlib.import_module('designopt.core.regions'); "
        "assert geometry.DesignSpaceGridData is regions.DesignSpaceGridData; "
        "assert geometry.boundary_samples is regions.boundary_samples; "
        "assert geometry.region_limit_line_search is regions.region_limit_line_search"
    )
