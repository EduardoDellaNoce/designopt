"""Check build-input diagnostics using controlled project metadata.

A declared missing input must produce a specific policy diagnostic.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from tooling.repository_policy import metadata_errors


def test_missing_declared_build_input_is_diagnosed(tmp_path: Path) -> None:
    """Verify that a missing build input is reported without prescribing a package inventory."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nlicense="MIT"\n[tool.hatch.build.targets.wheel]\npackages=["missing"]\n',
        encoding="utf-8",
    )
    assert any(error.rule == "build-input" for error in metadata_errors(tmp_path))
