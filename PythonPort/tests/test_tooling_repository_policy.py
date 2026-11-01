# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check build-input and license diagnostics with controlled project sources.

A declared build input must exist. A missing input produces a build-input diagnostic.
A declared license header identifies compliant source. Missing headers produce diagnostics.
These tests exercise the checkers without inspecting the working repository.
"""

from __future__ import annotations

from pathlib import Path

from tooling.repository_policy import metadata_errors, source_license_errors


def test_missing_declared_build_input_is_diagnosed(tmp_path: Path) -> None:
    """Verify that a missing build input is reported without prescribing a package inventory.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Build metadata cannot produce its declared package when that input is absent.

    Regression: missing declared build inputs passing metadata checks.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nlicense="MIT"\n[tool.hatch.build.targets.wheel]\npackages=["missing"]\n',
        encoding="utf-8",
    )
    assert any(error.rule == "build-input" for error in metadata_errors(tmp_path))


def test_license_diagnostic_names_the_offending_source(tmp_path: Path) -> None:
    """Verify that licensing diagnostics distinguish compliant and undeclared sources.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controlled pair differs only in its declared source license.

    Regression: license checks blaming compliant source or omitting the offending path.
    """
    (tmp_path / "valid.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("VALUE = 1\n", encoding="utf-8")
    errors = source_license_errors(tmp_path, "MIT")
    assert any(error.rule == "source-license" and Path(error.path) == invalid for error in errors)
    assert all(Path(error.path).name != "valid.py" for error in errors)
