# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Start the X-Ray command-line application with ``python -m designoptpy.xray``.

Delegate argument parsing and window management to gui.main.
"""

from designoptpy.xray.gui import main

raise SystemExit(main())
