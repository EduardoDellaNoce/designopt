"""Behavioral tests for immutable optimization result array payloads.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point.results import IterationRecord, LineSearchIteration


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
