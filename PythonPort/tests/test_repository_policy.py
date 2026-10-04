"""Check publication license diagnostics with controlled Python sources.

A declared license header identifies compliant source. Missing headers produce diagnostics.
These tests exercise the checker without inspecting the working repository.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from tooling.repository_policy import source_license_errors


def test_license_diagnostic_names_the_offending_source(tmp_path: Path) -> None:
    """Verify that licensing diagnostics distinguish compliant and undeclared sources."""
    (tmp_path / "valid.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("VALUE = 1\n", encoding="utf-8")
    errors = source_license_errors(tmp_path, "MIT")
    assert any(error.rule == "source-license" and Path(error.path) == invalid for error in errors)
    assert all(Path(error.path).name != "valid.py" for error in errors)
