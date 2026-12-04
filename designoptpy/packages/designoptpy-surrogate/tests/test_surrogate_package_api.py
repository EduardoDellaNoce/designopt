# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test that the designoptpy.surrogate root imports in a fresh process without Matplotlib.

A fresh process exposes import cycles that one test session can hide.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_surrogate_root_imports_every_listed_name_without_loading_matplotlib() -> None:
    """A fresh import binds every name in __all__ and does not load Matplotlib."""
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
