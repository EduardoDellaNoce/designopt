"""Load the shared policy that rejects skipped tests during DesignOpt qualification.

The pytest plugin applies the same completeness rule to each workspace test suite.

A pytest plugin adds test-run behavior through named functions called by pytest.
Qualification means the required local checks completed successfully; skipped tests
leave that evidence incomplete.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

pytest_plugins = ("tooling.pytest_policy",)
