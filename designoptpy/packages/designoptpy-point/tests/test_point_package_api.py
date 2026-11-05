# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the designoptpy.point package root imports first in a fresh Python process.

A fresh process starts without earlier package imports. It exposes import cycles and missing
dependencies that the import order of one test session can hide.
The root imports every listed name directly, which is an eager import. Plots live in the
designoptpy.point.plotting subpackage.
Importing the root therefore must not load Matplotlib.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_point_root_imports_every_listed_name_without_loading_matplotlib() -> None:
    """A fresh import binds every name in __all__ and leaves Matplotlib unloaded.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A separate interpreter has no earlier test imports to conceal an import cycle.
    Public eager exports must bind while plotting stays an optional, unloaded
    subpackage.

    Regression: Prevent unbound public exports or eager Matplotlib imports in a fresh process.
    """
    code = (
        "import sys; import designoptpy.point as package; "
        "missing = [name for name in package.__all__ if not hasattr(package, name)]; "
        "assert not missing, missing; "
        "assert 'matplotlib' not in sys.modules, 'importing designoptpy.point loaded matplotlib'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
