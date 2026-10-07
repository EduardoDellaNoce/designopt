"""Load the shared policy that requires complete test execution during DesignOpt qualification.

The pytest plugin applies the same completeness rule to each workspace test suite.

A pytest plugin adds test-run behavior through named functions called by pytest.
Qualification means the required local checks completed successfully; skipped tests
leave that evidence incomplete.
Call-phase outcomes establish that selected test bodies ran instead of only being collected.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

pytest_plugins = ("tooling.pytest_policy",)
