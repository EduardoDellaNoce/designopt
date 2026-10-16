"""Check public core imports in fresh Python processes.

Each isolated process starts without earlier package imports, which exposes dependencies on
import order.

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
    "designopt.core.grid",
    "designopt.core.io",
    "designopt.core.metrics",
    "designopt.core.plotting",
    "designopt.core.regions",
    "designopt.core.sampling",
)


def _run_fresh(code: str) -> None:
    """Run an isolated Python interpreter and report complete import-failure output."""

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
    """Every public core module imports and exposes its public names in a fresh Python process."""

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
def test_geometry_and_regions_behave_consistently_in_either_import_order(
    first: str,
    second: str,
) -> None:
    """Both import orders give grid and region operations that accept geometry boxes."""

    _run_fresh(
        "import importlib; import numpy as np; "
        f"importlib.import_module({first!r}); "
        f"importlib.import_module({second!r}); "
        "from designopt.core.geometry import Box; "
        "from designopt.core.grid import compute_design_space_grid_value; "
        "from designopt.core.regions import boundary_samples, region_limit_line_search; "
        "box = Box([0.0], [1.0]); "
        "grid, data = compute_design_space_grid_value("
        "lambda rows: 2 * rows[:, 0], box, number_points=1); "
        "np.testing.assert_allclose(grid, [[0.5, 1.0]], rtol=1e-12); "
        "np.testing.assert_allclose(data.function_values, [[1.0]], rtol=1e-12); "
        "points = [[0.0], [0.5], [1.0]]; labels = [True, False, False]; "
        "criterion = lambda rows: rows[:, 0] <= 0.6; "
        "np.testing.assert_array_equal(boundary_samples(points, labels), [True, True, False]); "
        "inside, outside = region_limit_line_search("
        "criterion, [[0.2]], [[1.0]], box, max_iterations=30, tolerance=1e-9); "
        "assert outside is not None; "
        "assert inside[0] <= 0.4 <= outside[0]; "
        "assert outside[0] - inside[0] <= 1e-8"
    )
