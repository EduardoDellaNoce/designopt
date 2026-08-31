"""Architecture and compatibility tests for the Box X-Ray subsystem.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle

import designopt.sso as sso
import designopt.sso.xray as facade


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
    assert expected <= set(facade.__all__)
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
