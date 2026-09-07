"""Compatibility CLI for :mod:`tooling.qualification`.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys

from tooling import qualification as _implementation
from tooling.qualification import *  # noqa: F403

if __name__ == "__main__":
    raise SystemExit(_implementation.main())

# Existing Python callers share the implementation module, including injected
# execution boundaries. CLI entry points remain stable after extraction.
sys.modules[__name__] = _implementation
