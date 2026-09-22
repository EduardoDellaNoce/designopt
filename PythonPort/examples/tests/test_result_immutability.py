"""Behavioral tests for immutable optimization result array payloads.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.core import DesignEvaluation
from designopt.core.geometry import Box
from designopt.point.results import IterationRecord, LineSearchIteration
from designopt.sso.models import DesignLabels
from designopt.surrogate import ActiveLearningResult, LinearSurrogate
from designopt.truss import TrussResult


def test_iteration_record_copies_and_freezes_array_payloads() -> None:
    """A frozen record must not retain a writable alias to caller-owned data."""

    source = np.array([1.0, 2.0])
    record = IterationRecord(iteration=1, point=source, objective_value=3.0)

    source[0] = 99.0
    np.testing.assert_array_equal(record.point, [1.0, 2.0])
    assert not record.point.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.point[0] = 4.0


def test_line_search_trace_point_is_read_only() -> None:
    """Nested line-search traces expose stable snapshots rather than live arrays."""

    record = LineSearchIteration(
        iteration=1,
        search_type="sectioning",
        step_size=0.5,
        point=np.array([0.5]),
        objective=0.25,
        working_interval=(0.0, 1.0),
    )

    assert not record.point.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.point[:] = 0.0


def test_solution_space_value_objects_copy_and_freeze_arrays() -> None:
    """Core geometry, evaluations, and labels are stable immutable snapshots."""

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

    np.testing.assert_array_equal(box.lower, [0.0, 1.0])
    np.testing.assert_array_equal(evaluation.performance_deficit[:, 0], [0.0, 1.0])
    np.testing.assert_array_equal(labels.score, [0.0, 1.0])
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
    """Surrogate and truss result records enforce the same public array contract."""

    source = np.array([[1.0, 2.0]])
    active = ActiveLearningResult(LinearSurrogate(), source, source, ())
    truss = TrussResult(source, source, source, source[0], source[0])
    source[:] = 9.0

    np.testing.assert_array_equal(active.design_samples, [[1.0, 2.0]])
    np.testing.assert_array_equal(truss.displacements, [[1.0, 2.0]])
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
