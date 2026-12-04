# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that a fresh import of the designoptpy.point root binds every export without Matplotlib."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow


def test_point_root_imports_every_listed_name_without_loading_matplotlib() -> None:
    """A fresh import binds every name in __all__ and leaves Matplotlib unloaded."""
    code = (
        "import sys; import designoptpy.point as package; "
        "missing = [name for name in package.__all__ if not hasattr(package, name)]; "
        "assert not missing, missing; "
        "assert 'matplotlib' not in sys.modules, 'importing designoptpy.point loaded matplotlib'"
    )
    # A separate interpreter has no earlier test imports to hide an import cycle.
    completed = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
