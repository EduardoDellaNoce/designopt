"""Test the public component solution space optimization (SSO) interface.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np

import designopt.sso.component as facade
from designopt.sso import BoundingBoxRegion
from designopt.sso._component_convergence import _component_converged
from designopt.sso.models import Box, ComponentSsoOptions, OptimizationPhase


def test_component_trim_result_survives_pickle_round_trip() -> None:
    """A restored trim result is the public class and keeps its regions and counts."""
    region = BoundingBoxRegion(Box([0], [1]), Box([0.2], [0.8]))
    result = facade.ComponentTrimResult(
        (region,),
        np.array([0.6]),
        (None,),
        passes_completed=1,
        search_complete=False,
        residual_exclusions=2,
    )
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is facade.ComponentTrimResult
    np.testing.assert_allclose(restored.component_measure, [0.6], atol=1e-12)
    np.testing.assert_array_equal(
        restored.regions[0].classify([[0.1], [0.5], [0.9]]).is_inside, [False, True, False]
    )
    assert restored.cuts == (None,)
    assert restored.passes_completed == 1
    assert restored.search_complete is False
    assert restored.residual_exclusions == 2


def test_component_module_exports_have_readable_source() -> None:
    """Source inspection finds the class definition of a re-exported public record."""
    assert "class ComponentTrimResult" in inspect.getsource(facade.ComponentTrimResult)


def test_component_convergence_policy_separates_phase_rules() -> None:
    """Exploration uses box movement while consolidation uses purity."""
    prior = Box(np.array([0.0, 0.0]), np.array([2.0, 4.0]))
    near = Box(np.array([0.01, 0.02]), np.array([2.01, 4.02]))
    options = ComponentSsoOptions(
        fixed_exploration_iterations=False,
        fixed_consolidation_iterations=False,
        exploration_geometry_tolerance=0.01,
    )
    assert _component_converged(
        phase=OptimizationPhase.EXPLORATION,
        performed_trim=True,
        prior_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), prior),),
        current_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), near),),
        purity=1.0,
        purity_satisfied=False,
        options=options,
    )
    far = Box([0.2, 0.4], [2.2, 4.4])
    assert not _component_converged(
        phase=OptimizationPhase.EXPLORATION,
        performed_trim=True,
        prior_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), prior),),
        current_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), far),),
        purity=1.0,
        purity_satisfied=True,
        options=options,
    )
    assert not _component_converged(
        phase=OptimizationPhase.CONSOLIDATION,
        performed_trim=False,
        prior_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), prior),),
        current_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), prior),),
        purity=0.5,
        purity_satisfied=False,
        options=options,
    )
    assert _component_converged(
        phase=OptimizationPhase.CONSOLIDATION,
        performed_trim=False,
        prior_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), prior),),
        current_regions=(BoundingBoxRegion(Box([-1, -1], [3, 5]), prior),),
        purity=1.0,
        purity_satisfied=True,
        options=options,
    )
