"""Architecture and compatibility tests for the Box X-Ray subsystem.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import pickle
from importlib import import_module
from pathlib import Path

import designopt.sso as sso
import designopt.sso.xray as facade


def _local_imports(module_name: str) -> set[str]:
    """Return relative capability modules imported by one X-Ray module."""
    module = import_module(module_name)
    module_path = Path(module.__file__ or "")
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    return {
        node.module or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level > 0
    }


def test_xray_facade_preserves_public_symbol_identity() -> None:
    """The package and compatibility façade expose the capability classes unchanged."""
    expected = {
        "DesignParameter",
        "DesignVariable",
        "QuantityOfInterest",
        "XRayDomain",
        "XRayEvaluationCancelledError",
        "XRayOptimizationWorkPlan",
        "XRayResourceLimits",
        "XRaySession",
        "XRayWorkPlan",
        "parse_xray_workbook",
    }
    assert set(facade.__all__) == expected
    for name in expected:
        public_object = getattr(facade, name)
        assert getattr(sso, name) is public_object
        assert public_object.__module__ == "designopt.sso.xray"


def test_xray_records_retain_facade_pickle_references() -> None:
    """The decomposition preserves serialized references to the public module."""
    variable = facade.DesignVariable("x", -1.0, 1.0, -0.25, 0.25)
    restored = pickle.loads(pickle.dumps(variable))
    assert restored == variable
    assert type(restored) is facade.DesignVariable
    plan = facade.XRayWorkPlan(((0, 1),), 2, 2, 2, 1, 128, 2, 256)
    assert pickle.loads(pickle.dumps(plan)) == plan
    optimization_plan = facade.XRayOptimizationWorkPlan(1, 2, 30, 10, 4_096)
    assert pickle.loads(pickle.dumps(optimization_plan)) == optimization_plan


def test_xray_capabilities_follow_one_way_dependency_boundaries() -> None:
    """Types, domain, runtime, and workbook capabilities do not import upward."""
    type_imports = _local_imports("designopt.sso._xray_types")
    domain_imports = _local_imports("designopt.sso._xray_domain")
    export_imports = _local_imports("designopt.sso._xray_export")
    runtime_imports = _local_imports("designopt.sso._xray_runtime")

    assert not type_imports & {
        "_xray_domain",
        "_xray_export",
        "_xray_runtime",
        "_xray_workbook",
    }
    assert not domain_imports & {"_xray_export", "_xray_runtime", "_xray_workbook"}
    assert "_xray_runtime" not in export_imports
    assert "_xray_workbook" not in runtime_imports


def test_xray_facade_remains_small_and_workbook_compatibility_hooks_resolve() -> None:
    """The façade contains no implementation and retains tested workbook hooks."""
    source_path = Path(facade.__file__ or "")
    assert len(source_path.read_text(encoding="utf-8").splitlines()) < 60
    workbook = import_module("designopt.sso._xray_workbook")
    assert facade._worksheet_rows is workbook._worksheet_rows
    assert facade._theme_colors is workbook._theme_colors
