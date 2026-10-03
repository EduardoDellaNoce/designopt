"""Expose the local pre-release qualification command-line interface (CLI).

Delegate to tooling.qualification so Python callers and command-line runs use the same
caller-supplied
execution controls.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys

from tooling import qualification as _implementation
from tooling.qualification import *  # noqa: F403

if __name__ == "__main__":
    raise SystemExit(_implementation.main())

# Python callers share the implementation module and its injected execution controls.
# The command-line interface (CLI) continues to use the same entry point.
sys.modules[__name__] = _implementation
