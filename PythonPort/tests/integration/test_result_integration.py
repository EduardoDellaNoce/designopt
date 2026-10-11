"""Check immutable (cannot be changed) array ownership across optimization, surrogate, and
truss results.

Mutate caller inputs after construction to verify that snapshots retain their original values.
Snapshot copying must break shared storage to prevent later input changes from changing results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from designopt.core import DesignEvaluation
from designopt.core.geometry import Box
from designopt.sso.models import DesignLabels
from designopt.surrogate import ActiveLearningResult, LinearSurrogate
from designopt.truss import TrussResult


def test_solution_space_value_objects_copy_and_freeze_arrays() -> None:
    """Verify that core geometry, evaluations, and labels are stable immutable (cannot be
    changed) snapshots."""

    source = np.array([0.0, 1.0])
    box = Box(source, source + 1.0)
    evaluation = DesignEvaluation(source[:, None], np.empty((2, 0)))
    labels = DesignLabels(
        source,
        np.array([True, False]),
        np.array([True, True]),
        np.array([True, False]),
        np.array([False, True]),
    )
    source[:] = 8.0

    np.testing.assert_allclose(box.lower, [0.0, 1.0], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        evaluation.performance_deficit[:, 0], [0.0, 1.0], rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(labels.score, [0.0, 1.0], rtol=1e-14, atol=1e-14)
    for array in (
        box.lower,
        box.upper,
        evaluation.performance_deficit,
        evaluation.physical_feasibility_deficit,
        labels.score,
        labels.is_good_performance,
    ):
        assert not array.flags.writeable


def test_cross_package_results_do_not_alias_caller_arrays() -> None:
    """Verify that surrogate and truss result records enforce the same public array interface
    rules."""

    source = np.array([[1.0, 2.0]])
    active = ActiveLearningResult(LinearSurrogate(), source, source, ())
    truss = TrussResult(source, source, source, source[0], source[0])
    source[:] = 9.0

    np.testing.assert_allclose(active.design_samples, [[1.0, 2.0]], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(truss.displacements, [[1.0, 2.0]], rtol=1e-14, atol=1e-14)
    for array in (
        active.design_samples,
        active.measures,
        truss.displacements,
        truss.reactions,
        truss.axial_forces,
        truss.strain,
        truss.stress,
    ):
        assert not array.flags.writeable
