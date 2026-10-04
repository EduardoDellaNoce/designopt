"""Run local package-candidate and selected release-support checks.

Delegate command-line arguments to the shared qualification implementation.
The implementation records tested archive hashes and candidate dependency provenance.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from tooling.qualification import main

if __name__ == "__main__":
    raise SystemExit(main())
