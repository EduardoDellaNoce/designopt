# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check public core imports in fresh Python processes.

A fresh process has no earlier imports that could hide an import-order dependency.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

_CORE_FACADES = (
    "designoptpy.core",
    "designoptpy.core.arrays",
    "designoptpy.core.geometry",
    "designoptpy.core.grid",
    "designoptpy.core.io",
    "designoptpy.core.metrics",
    "designoptpy.core.plotting",
    "designoptpy.core.regions",
    "designoptpy.core.sampling",
)


def _run_fresh(code: str) -> None:
    """Run trusted Python code in a fresh interpreter and assert a zero exit code."""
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
    """Each public core facade imports first and exposes its declared names."""
    _run_fresh(
        "import importlib; "
        f"module = importlib.import_module({module_name!r}); "
        "[getattr(module, name) for name in getattr(module, '__all__', ())]"
    )


@pytest.mark.parametrize(
    ("first", "second"),
    (
        ("designoptpy.core.regions", "designoptpy.core.geometry"),
        ("designoptpy.core.geometry", "designoptpy.core.regions"),
    ),
)
def test_geometry_and_regions_behave_consistently_in_either_import_order(
    first: str,
    second: str,
) -> None:
    """Geometry and region operations give the same results in either import order."""
    _run_fresh(
        "import importlib; import numpy as np; "
        f"importlib.import_module({first!r}); "
        f"importlib.import_module({second!r}); "
        "from designoptpy.core.geometry import Box; "
        "from designoptpy.core.grid import compute_design_space_grid_value; "
        "from designoptpy.core.regions import boundary_samples, region_limit_line_search; "
        "box = Box([0.0], [1.0]); "
        "grid, data = compute_design_space_grid_value("
        "lambda rows: 2 * rows[:, 0], box, number_points=1); "
        # The grid midpoint of [0, 1] is 0.5, where 2x is 1.
        "np.testing.assert_allclose(grid, [[0.5, 1.0]], rtol=1e-12); "
        "np.testing.assert_allclose(data.function_values, [[1.0]], rtol=1e-12); "
        "points = [[0.0], [0.5], [1.0]]; labels = [True, False, False]; "
        "criterion = lambda rows: rows[:, 0] <= 0.6; "
        "np.testing.assert_array_equal(boundary_samples(points, labels), [True, True, False]); "
        # The boundary x = 0.6 lies at the step 0.4 from the start 0.2.
        "inside, outside = region_limit_line_search("
        "criterion, [[0.2]], [[1.0]], box, max_iterations=30, tolerance=1e-9); "
        "assert outside is not None; "
        "assert inside[0] <= 0.4 <= outside[0]; "
        "assert outside[0] - inside[0] <= 1e-8"
    )


def test_color_and_level_set_names_import_without_loading_matplotlib() -> None:
    """NumPy-only plotting names import and run without loading Matplotlib."""
    _run_fresh(
        "import sys; "
        "from designoptpy.core.plotting import convert_hexcode_to_rgb, marching_tetrahedra; "
        "from designoptpy.core.plotting.colors import convert_base10hexcode_to_rgb; "
        # The headless X-Ray engine uses these names for its workbook colors.
        "convert_hexcode_to_rgb('#336699'); convert_base10hexcode_to_rgb(255); "
        "assert 'matplotlib' not in sys.modules, 'a NumPy-only plotting name loaded matplotlib'"
    )


def test_core_root_geometry_and_regions_import_without_loading_scipy() -> None:
    """Importing the core root, its geometry, and its region search does not load SciPy."""
    _run_fresh(
        "import sys; import designoptpy.core; import designoptpy.core.regions; "
        # SciPy interpolation and optimization take most of the import time.
        "from designoptpy.core.geometry import Box; Box([0.0], [1.0]).classify([[0.5]]); "
        "loaded = sorted(name for name in sys.modules if name.split('.')[0] == 'scipy'); "
        "assert not loaded, loaded"
    )
