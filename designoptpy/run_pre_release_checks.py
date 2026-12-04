# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the local package checks and, with ``--release-support``, the release-support checks.

Run it from the ``designoptpy`` folder: ``uv run python run_pre_release_checks.py``.
``--help`` lists the options. The module docstring of ``tooling.qualification`` describes
the stages, the artifact folder, and the report.
"""

from __future__ import annotations

from tooling.qualification import main

if __name__ == "__main__":
    raise SystemExit(main())
