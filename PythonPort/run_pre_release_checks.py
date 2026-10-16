"""Run the local package checks and, with ``--release-support``, the release-support checks.

Delegate command-line arguments to ``tooling.qualification``, which the static quality
runner also uses. The run retains each stage log, the tested archives, and their digests in
``distributions/SHA256SUMS`` below the artifact folder.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from tooling.qualification import main

if __name__ == "__main__":
    raise SystemExit(main())
