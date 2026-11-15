# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the designoptpy.sso package root imports first in a fresh Python process.

A fresh process starts without earlier package imports. It exposes import cycles and missing
dependencies that the import order of one test session can hide.
The root imports every listed name directly, which is an eager import. Plots live in
designoptpy.sso.plotting and designoptpy.sso.batch_plotting, and X-Ray lives in
designoptpy.sso.xray.
Importing the root therefore must not load Matplotlib.
The functions that need SciPy import it on their first call, so importing the root must not
load SciPy either.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_sso_root_imports_every_listed_name_without_loading_matplotlib_or_scipy() -> None:
    """A fresh import binds every name in __all__ and leaves Matplotlib and SciPy unloaded.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A new interpreter removes cached imports that can hide package initialization failures.
    SciPy optimization and spatial code take most of the import time of the root, and only
    some functions use them.

    Regression: Import-order dependencies, missing root exports, and eager Matplotlib or
    SciPy loading.
    """
    code = (
        "import sys; import designoptpy.sso as package; "
        "missing = [name for name in package.__all__ if not hasattr(package, name)]; "
        "assert not missing, missing; "
        "assert 'matplotlib' not in sys.modules, 'importing designoptpy.sso loaded matplotlib'; "
        "loaded = sorted(name for name in sys.modules if name.split('.')[0] == 'scipy'); "
        "assert not loaded, loaded"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
