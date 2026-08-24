"""Architecture tests for Box X-Ray application service boundaries.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
from designopt.xray._services import _filename_component, _import_evaluator


def test_non_widget_services_do_not_import_matplotlib() -> None:
    """Command and filename policies remain usable without GUI dependencies."""
    source_path = Path(__import__("designopt.xray._services", fromlist=["x"]).__file__ or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imports.update(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
    assert not any(name == "matplotlib" or name.startswith("matplotlib.") for name in imports)


def test_filename_component_neutralizes_platform_metacharacters() -> None:
    """Axis export names are safe and have a deterministic empty fallback."""
    assert _filename_component(' force<>:"/\\|?* ') == "force_________"
    assert _filename_component("...") == "variable"


def test_evaluator_import_service_validates_references_and_protocol() -> None:
    """The command service resolves callable and object-style evaluators."""
    module = ModuleType("xray_architecture_evaluator")
    module.function = lambda samples: samples  # type: ignore[attr-defined]
    module.invalid = object()  # type: ignore[attr-defined]
    with patch.dict("sys.modules", {module.__name__: module}):
        assert _import_evaluator(f"{module.__name__}:function") is module.function
        with pytest.raises(ValueError, match="neither callable"):
            _import_evaluator(f"{module.__name__}:invalid")
    with pytest.raises(ValueError, match="MODULE:ATTRIBUTE"):
        _import_evaluator("not-a-reference")
