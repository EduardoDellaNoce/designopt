"""Check that license diagnostics identify the controlled source that violates policy.

Use controlled source and route records so the tests examine checker behavior
independently of
the live repository.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from policy.repository_policy import source_license_errors


def test_license_diagnostic_names_the_offending_source(tmp_path: Path) -> None:
    """Verify that license diagnostics distinguish compliant and undeclared controlled sources."""
    (tmp_path / "valid.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("VALUE = 1\n", encoding="utf-8")
    errors = source_license_errors(tmp_path, "MIT")
    assert {Path(error.path).name for error in errors} == {"invalid.py"}
