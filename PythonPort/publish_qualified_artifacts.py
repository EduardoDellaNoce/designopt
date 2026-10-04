"""Expose the archive verification and publication command-line interface (CLI).

Delegate archive verification and publication to tooling.publication.
Python callers import that implementation directly.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from tooling.publication import main

if __name__ == "__main__":
    raise SystemExit(main())
