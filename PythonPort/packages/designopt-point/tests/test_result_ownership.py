"""Check independent copies and read-only storage in optimization records.

Modify caller arrays after record construction to detect shared writable storage.
Attempt writes through returned arrays to verify that retained numerical evidence remains stable.
These protected array copies are immutable snapshots.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.point.results import IterationRecord, LineSearchIteration


def test_iteration_record_copies_and_freezes_array_payloads() -> None:
    """The record copies caller data and exposes read-only arrays."""

    source = np.array([1.0, 2.0])
    record = IterationRecord(iteration=1, point=source, objective_value=3.0)

    source[0] = 99.0
    np.testing.assert_allclose(record.point, [1.0, 2.0], rtol=0.0, atol=1e-12)
    assert not record.point.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.point[0] = 4.0


def test_line_search_trace_point_is_read_only() -> None:
    """Nested line-search traces expose read-only copies of recorded points."""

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
