# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check build-input and source-license diagnostics with controlled project sources."""

from __future__ import annotations

from pathlib import Path

from tooling.repository_policy import metadata_errors, source_license_errors


def test_missing_declared_build_input_is_diagnosed(tmp_path: Path) -> None:
    """A declared build input that does not exist gives a build-input diagnostic."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nlicense="MIT"\n[tool.hatch.build.targets.wheel]\npackages=["missing"]\n',
        encoding="utf-8",
    )
    assert any(error.rule == "build-input" for error in metadata_errors(tmp_path))


def test_license_diagnostic_names_the_offending_source(tmp_path: Path) -> None:
    """The license diagnostic names a source without a license header and not a compliant one."""
    (tmp_path / "valid.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("VALUE = 1\n", encoding="utf-8")
    errors = source_license_errors(tmp_path, "MIT")
    assert any(error.rule == "source-license" and Path(error.path) == invalid for error in errors)
    assert all(Path(error.path).name != "valid.py" for error in errors)
