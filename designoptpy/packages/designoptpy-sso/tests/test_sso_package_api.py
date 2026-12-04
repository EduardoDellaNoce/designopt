# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test that the designoptpy.sso package root imports in a fresh Python process
without loading Matplotlib or SciPy.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_sso_root_imports_every_listed_name_without_loading_matplotlib_or_scipy() -> None:
    """A fresh import binds every name in __all__ and leaves Matplotlib and SciPy unloaded."""
    # A new interpreter has no cached imports that can hide initialization failures.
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
