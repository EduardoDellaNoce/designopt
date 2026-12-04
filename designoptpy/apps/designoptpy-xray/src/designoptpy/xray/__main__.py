# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run :func:`designoptpy.xray.gui.main` for ``python -m designoptpy.xray``.

The return value of ``main`` becomes the process exit status.
"""

from designoptpy.xray.gui import main

if __name__ == "__main__":
    raise SystemExit(main())
