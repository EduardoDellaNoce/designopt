"""Architecture and compatibility tests for component-wise SSO.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import pickle
from importlib import import_module
from pathlib import Path

import numpy as np

import designopt.sso as sso
import designopt.sso.component as facade
from designopt.sso._component_convergence import _component_converged
from designopt.sso.models import Box, ComponentSsoOptions, OptimizationPhase


def _local_imports(module_name: str) -> set[str]:
    """Return relative capability modules imported by one component module."""
    module = import_module(module_name)
    module_path = Path(module.__file__ or "")
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    return {
        node.module or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level > 0
    }


def test_component_facade_preserves_public_symbols_and_pickle_references() -> None:
    """The package and façade expose unchanged callable and record objects."""
    package_names = {
        "ComponentTrimResult",
        "CutDiagnostics",
        "balanced_component_choice",
        "candidate_cut_method",
        "component_trimming_component_choice",
        "component_trimming_cost",
        "component_trimming_leanness",
        "component_trimming_optimal_choice",
        "corner_removal_candidates",
        "optimize_components",
        "planar_cut_candidates",
        "planar_trimming_candidates",
        "postprocess_components",
        "preserve_viable_cut_cost",
        "sample_component_shapes",
        "trim_components",
    }
    for name in package_names:
        public_object = getattr(facade, name)
        assert getattr(sso, name) is public_object
        assert public_object.__module__ == "designopt.sso.component"

    result = facade.ComponentTrimResult((), np.empty(0), ())
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is facade.ComponentTrimResult
    np.testing.assert_array_equal(restored.component_measure, result.component_measure)


def test_component_capabilities_follow_one_way_dependencies() -> None:
    """Regions and convergence are foundations beneath trimming and orchestration."""
    region_imports = _local_imports("designopt.sso._component_regions")
    convergence_imports = _local_imports("designopt.sso._component_convergence")
    trimming_imports = _local_imports("designopt.sso._component_trimming")
    orchestration_imports = _local_imports("designopt.sso._component_orchestration")

    upper = {
        "_component_convergence",
        "_component_orchestration",
        "_component_trimming",
    }
    assert not region_imports & upper
    assert not convergence_imports & {
        "_component_orchestration",
        "_component_regions",
        "_component_trimming",
    }
    assert "_component_orchestration" not in trimming_imports
    assert {
        "_component_convergence",
        "_component_regions",
        "_component_trimming",
    } <= orchestration_imports


def test_component_facade_is_thin_and_retains_private_convergence_hook() -> None:
    """The façade owns compatibility but no algorithm implementation."""
    source_path = Path(facade.__file__ or "")
    assert len(source_path.read_text(encoding="utf-8").splitlines()) < 100
    convergence = import_module("designopt.sso._component_convergence")
    assert facade._sampling_box_change is convergence._sampling_box_change


def test_component_convergence_policy_separates_phase_rules() -> None:
    """Exploration uses box movement while consolidation uses purity."""
    prior = Box(np.array([0.0, 0.0]), np.array([2.0, 4.0]))
    near = Box(np.array([0.01, 0.02]), np.array([2.01, 4.02]))
    options = ComponentSsoOptions(
        fixed_exploration_iterations=False,
        fixed_consolidation_iterations=False,
        exploration_measure_tolerance=0.01,
    )
    assert _component_converged(
        phase=OptimizationPhase.EXPLORATION,
        performed_trim=True,
        prior_sampling_box=prior,
        current_sampling_box=near,
        purity_satisfied=False,
        options=options,
    )
    assert _component_converged(
        phase=OptimizationPhase.CONSOLIDATION,
        performed_trim=False,
        prior_sampling_box=prior,
        current_sampling_box=prior,
        purity_satisfied=True,
        options=options,
    )
