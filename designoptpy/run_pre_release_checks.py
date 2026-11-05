# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the local package checks and, with ``--release-support``, the release-support checks.

Delegate command-line arguments to ``tooling.qualification``, which the static quality
runner also uses. The run keeps each stage log, the tested archives in ``distributions/``,
and ``pre-release-report.json`` in its artifact folder. The default folder is a new
``.artifacts/YYYY-MM-DD-HH-MM-SS_pre-release``; a folder that already holds a report is
refused.
"""

from __future__ import annotations

from tooling.qualification import main

if __name__ == "__main__":
    raise SystemExit(main())
