# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the designoptpy.surrogate package root imports first in a fresh Python process.

A fresh process starts without earlier package imports. It exposes import cycles and missing
dependencies that the import order of one test session can hide.
The root imports every listed name directly, which is an eager import. Plots live in the
designoptpy.surrogate plotting modules.
Importing the root therefore must not load Matplotlib.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_surrogate_root_imports_every_listed_name_without_loading_matplotlib() -> None:
    """A fresh import binds every name in __all__ and leaves Matplotlib unloaded.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Regression: Prevent public surrogate exports from becoming unbound or importing Matplotlib
    eagerly.
    """
    code = (
        "import sys; import designoptpy.surrogate as package; "
        "missing = [name for name in package.__all__ if not hasattr(package, name)]; "
        "assert not missing, missing; "
        "assert 'matplotlib' not in sys.modules, "
        "'importing designoptpy.surrogate loaded matplotlib'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
