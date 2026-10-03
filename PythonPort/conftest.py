"""Load the shared policy that rejects skipped tests during DesignOpt qualification.

The pytest plugin applies the same completeness rule to each workspace test suite.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

pytest_plugins = ("tooling.pytest_policy",)
