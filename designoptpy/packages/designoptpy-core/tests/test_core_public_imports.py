# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check public core imports in fresh Python processes.

Each isolated process starts without earlier package imports, which exposes dependencies on
import order.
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
    """Run Python code in a fresh interpreter and assert successful completion.

    Parameters
    ----------
    code : str
        Trusted Python source for the isolated import and behavior probe.

    Returns
    -------
    None
        No value. A nonzero exit raises AssertionError with captured standard output and standard
        error.

    Notes
    -----
    A new interpreter has no earlier imports that could mask circular initialization. The process
    has a sixty-second timeout.
    """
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
    """Check each public core facade imports first.

    Parameters
    ----------
    module_name : str
        Public core facade imported first in an isolated interpreter.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A fresh interpreter avoids cached package initialization, so import-order dependencies remain
    observable.

    Regression: Public facades must import and expose declared exports without an earlier import.
    """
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
    """Check geometry and regions behave consistently in either import order.

    Parameters
    ----------
    first : str
        First module imported in the isolated import-order case.
    second : str
        Second module imported in the isolated import-order case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The grid midpoint of [0, 1] is 0.5, where 2x is 1.

    The boundary x = 0.6 lies at the step 0.4 from the start 0.2.

    Regression: Geometry and region operations must work in either initial import order.
    """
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


def test_color_and_level_set_names_import_without_loading_matplotlib() -> None:
    """Check that color conversion and level-set names leave Matplotlib unloaded.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The plotting package loads a submodule only on the first access of one of its names.
    Hexadecimal color conversion and marching tetrahedra need NumPy only, so a fresh process
    that imports and calls them must not import Matplotlib. The headless X-Ray engine relies
    on this for its workbook colors.

    Regression: Importing a NumPy-only plotting name must not load Matplotlib.
    """
    _run_fresh(
        "import sys; "
        "from designoptpy.core.plotting import convert_hexcode_to_rgb, marching_tetrahedra; "
        "from designoptpy.core.plotting.colors import convert_base10hexcode_to_rgb; "
        "convert_hexcode_to_rgb('#336699'); convert_base10hexcode_to_rgb(255); "
        "assert 'matplotlib' not in sys.modules, 'a NumPy-only plotting name loaded matplotlib'"
    )


def test_core_root_geometry_and_regions_import_without_loading_scipy() -> None:
    """Check that the core root, its geometry, and its region search leave SciPy unloaded.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The functions that need SciPy import it on their first call. A fresh process that imports
    these modules and classifies a point against a box uses NumPy only, so it must not import
    SciPy, whose interpolation and optimization packages take most of the import time.

    Regression: Importing designoptpy.core or Box must not load SciPy.
    """
    _run_fresh(
        "import sys; import designoptpy.core; import designoptpy.core.regions; "
        "from designoptpy.core.geometry import Box; Box([0.0], [1.0]).classify([[0.5]]); "
        "loaded = sorted(name for name in sys.modules if name.split('.')[0] == 'scipy'); "
        "assert not loaded, loaded"
    )
