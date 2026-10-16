"""Check build-input, license, and lazy export diagnostics with controlled project sources.

A declared build input must exist. A missing input produces a build-input diagnostic.
A declared license header identifies compliant source. Missing headers produce diagnostics.
A lazily loaded package lists each export under TYPE_CHECKING, in _EXPORT_MODULES, and in __all__.
Disagreeing listings produce diagnostics.
These tests exercise the checkers without inspecting the working repository.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

from tooling.repository_policy import lazy_export_errors, metadata_errors, source_license_errors

_AGREEING_LAZY_PACKAGE = """
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pkg.alpha import first
    from pkg.beta import second

_EXPORT_MODULES: dict[str, str] = {"first": "pkg.alpha", "second": "pkg.beta"}

__all__ = ["first", "second"]
"""

_DISAGREEING_LAZY_PACKAGE = """
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pkg.alpha import first, moved, typed_only

_EXPORT_MODULES = {"first": "pkg.alpha", "moved": "pkg.beta", "mapped_only": "pkg.beta"}

__all__ = ["first", "listed_only", "moved"]
"""


def _write_package(source_root: Path, source: str) -> Path:
    """Write one package initializer below a source root and return its path."""
    initializer = source_root / "pkg" / "__init__.py"
    initializer.parent.mkdir(parents=True)
    initializer.write_text(source, encoding="utf-8")
    return initializer


def test_missing_declared_build_input_is_diagnosed(tmp_path: Path) -> None:
    """Verify that a missing build input is reported without prescribing a package inventory."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nlicense="MIT"\n[tool.hatch.build.targets.wheel]\npackages=["missing"]\n',
        encoding="utf-8",
    )
    assert any(error.rule == "build-input" for error in metadata_errors(tmp_path))


def test_license_diagnostic_names_the_offending_source(tmp_path: Path) -> None:
    """Verify that licensing diagnostics distinguish compliant and undeclared sources."""
    (tmp_path / "valid.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("VALUE = 1\n", encoding="utf-8")
    errors = source_license_errors(tmp_path, "MIT")
    assert any(error.rule == "source-license" and Path(error.path) == invalid for error in errors)
    assert all(Path(error.path).name != "valid.py" for error in errors)


def test_agreeing_lazy_export_listings_produce_no_diagnostic(tmp_path: Path) -> None:
    """Verify that equal names and owners in all three listings pass."""
    _write_package(tmp_path, _AGREEING_LAZY_PACKAGE)
    assert lazy_export_errors(tmp_path) == []


def test_lazy_export_diagnostic_names_the_package_and_mismatched_names(tmp_path: Path) -> None:
    """Verify that one diagnostic names the package and every disagreeing export."""
    initializer = _write_package(tmp_path, _DISAGREEING_LAZY_PACKAGE)
    errors = lazy_export_errors(tmp_path)
    assert len(errors) == 1
    assert errors[0].rule == "lazy-exports"
    assert Path(errors[0].path) == initializer
    assert errors[0].message.startswith("pkg:")
    for name in ("typed_only", "mapped_only", "listed_only", "moved"):
        assert name in errors[0].message
    assert "first" not in errors[0].message
