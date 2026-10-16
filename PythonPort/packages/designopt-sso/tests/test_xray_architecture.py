"""Test saving and restoring records through the public Box X-Ray interface.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle

import designopt.sso.xray as facade


def test_xray_records_survive_pickle_round_trip() -> None:
    """Restored records equal the originals and are the classes that the public module exports.

    Python pickle saves object data with references to their defining modules. This conversion to
    saved data is serialization.
    """
    variable = facade.DesignVariable("x", -1.0, 1.0, -0.25, 0.25)
    restored = pickle.loads(pickle.dumps(variable))
    assert restored == variable
    assert type(restored) is facade.DesignVariable
    plan = facade.XRayWorkPlan(((0, 1),), 2, 2, 2, 1, 128, 2, 256)
    assert pickle.loads(pickle.dumps(plan)) == plan
    optimization_plan = facade.XRayOptimizationWorkPlan(1, 2, 30, 10, 4_096)
    assert pickle.loads(pickle.dumps(optimization_plan)) == optimization_plan
