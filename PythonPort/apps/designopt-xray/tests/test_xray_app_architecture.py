"""Check export filename filtering and evaluator import validation.

Use literal names and a caller-supplied module to verify service results without creating widgets.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from types import ModuleType
from unittest.mock import patch

import pytest

from designopt.xray._services import _filename_component, _import_evaluator


def test_filename_component_neutralizes_platform_metacharacters() -> None:
    """Axis export names are safe and have a repeatable empty fallback."""
    assert _filename_component(' force<>:"/\\|?* ') == "force_________"
    assert _filename_component("...") == "variable"


def test_evaluator_import_service_validates_references_and_protocol() -> None:
    """The command service resolves functions and objects with evaluate or response methods."""
    module = ModuleType("xray_architecture_evaluator")
    module.function = lambda samples: samples  # type: ignore[attr-defined]
    module.invalid = object()  # type: ignore[attr-defined]
    with patch.dict("sys.modules", {module.__name__: module}):
        assert _import_evaluator(f"{module.__name__}:function") is module.function
        with pytest.raises(ValueError, match="neither callable"):
            _import_evaluator(f"{module.__name__}:invalid")
    with pytest.raises(ValueError, match="MODULE:ATTRIBUTE"):
        _import_evaluator("not-a-reference")
