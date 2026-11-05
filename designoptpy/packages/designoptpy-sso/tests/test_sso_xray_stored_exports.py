# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect complete stored observations and their row identities in X-Ray archives."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal

from designoptpy.core.geometry import Box
from designoptpy.sso.xray import XRayDomain, XRaySampleData, XRaySession


def test_stored_archive_preserves_unplotted_rows_and_trim_evidence(tmp_path: Path) -> None:
    """Keep full input rows and trim facts without fabricating model evaluations.

    Parameters
    ----------
    tmp_path : Path
        Isolated directory for the archive. Pytest removes its test-owned files.

    Returns
    -------
    None
        Assertions protect pickle-free source arrays, panel row identity, and stored-only
        optimization records, including observations outside every current panel.
    """
    data = XRaySampleData(
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.2, 0.2, 0.2]]),
        np.array([[0.0], [2.0], [0.1]]),
        variable_names=("x", "y", "z"),
        quantity_names=("response",),
    )
    domain = XRayDomain.from_sample_data(
        data,
        quantity_upper=1.0,
        design_space=Box(np.zeros(3), np.ones(3)),
        solution_box=Box(np.full(3, 0.1), np.full(3, 0.3)),
        desired_pairs=((0, 1),),
    )
    session = XRaySession(domain)
    session.evaluate_projections()
    path = session.export_npz(tmp_path / "observations.npz")
    with np.load(path, allow_pickle=False) as archive:
        assert_array_equal(archive["stored_design_samples"], data.design_samples)
        assert_array_equal(archive["stored_performance_measures"], data.performance_measures)
        assert archive["stored_physical_measures"].shape == (3, 0)
        assert_array_equal(archive["projection_0_source_row_indices"], [2])
        record = json.loads(str(archive["session_record_json"]))
        assert record["source_mode"] == "stored"
        assert record["projection_work_plan"]["evaluation_count"] == 0

    session.optimize()
    session.evaluate_projections()
    path = session.export_npz(tmp_path / "trimmed.npz")
    with np.load(path, allow_pickle=False) as archive:
        completion = json.loads(str(archive["optimization_completion_json"]))
        assert completion["number_other_rows"] == 0
        assert "optimization_initial_rng_state_json" not in archive
        assert "optimization_number_iterations" not in archive
