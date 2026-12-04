# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the stored crash example evaluates its model once and keeps its source rows.

No test opens the X-Ray window or writes into the repository tree.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.sso.xray import parse_xray_workbook
from examples.application_examples import xray_stored_data as example


def test_stored_crash_session_filters_rows_and_never_repeats_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Projections, requirement edits, and box trimming reuse the one stored model batch."""
    model = example.car_crash_5d
    model_calls: list[int] = []

    def counted_model(designs: ArrayLike, initial_vehicle_speed: float) -> FloatArray:
        """Record the batch size and return the responses of the wrapped crash model."""
        model_calls.append(len(np.asarray(designs)))
        return model(designs, initial_vehicle_speed)

    monkeypatch.setattr(example, "car_crash_5d", counted_model)
    result = example.run(number_rows=2_000, rng=5, results_folder=None, show_figures=False)
    assert model_calls == [2_000]
    assert result.domain.evaluator is None
    assert result.domain.sample_data is not None
    np.testing.assert_array_equal(
        result.domain.sample_data.design_samples, result.sample_data.design_samples
    )
    assert result.saved_directory is None
    data = result.sample_data
    np.testing.assert_array_equal(
        data.performance_measures,
        model(data.design_samples, float(result.domain.parameters[0].value)),
    )
    assert len(result.session.projections) == 10
    counts: list[int] = []
    for projection in result.session.projections:
        other = [index for index in range(5) if index not in projection.dimensions]
        box = result.domain.solution_box
        selected = np.all(
            (data.design_samples[:, other] >= box.lower[other])
            & (data.design_samples[:, other] <= box.upper[other]),
            axis=1,
        )
        np.testing.assert_array_equal(projection.samples, data.design_samples[selected])
        counts.append(len(projection.samples))
    assert len(set(counts)) > 1
    result.domain.set_quantities_of_interest(
        tuple(
            replace(quantity, upper=640.0) if quantity.name == "a_max" else quantity
            for quantity in result.domain.quantities_of_interest
        )
    )
    result.session.evaluate_projections(rng=13)
    result.session.optimize(rng=17)
    result.session.evaluate_projections(rng=19)
    assert model_calls == [2_000]
    assert result.session.optimization is not None


def test_recorded_stored_crash_run_keeps_all_source_rows(tmp_path: Path) -> None:
    """The run folder keeps the complete source campaign beside the projection exports."""
    result = example.run(number_rows=200, results_folder=tmp_path, show_figures=False)
    (run_folder,) = (tmp_path / "xray_stored_data").iterdir()
    with np.load(run_folder / "stored_samples.npz") as archive:
        np.testing.assert_array_equal(archive["design_samples"], result.sample_data.design_samples)
        np.testing.assert_array_equal(
            archive["performance_measures"], result.sample_data.performance_measures
        )
        assert tuple(archive["variable_names"]) == result.sample_data.variable_names
        assert tuple(archive["quantity_names"]) == result.sample_data.quantity_names
    assert (run_folder / example.WORKBOOK.name).is_file()
    assert "Stored 200 rows from one model run." in (run_folder / "Console Output.txt").read_text(
        encoding="utf-8"
    )
    assert result.saved_directory is not None
    assert result.saved_directory.parent == run_folder
    assert (result.saved_directory / "data.npz").is_file()


def test_monitor_option_replaces_the_workbook_monitor() -> None:
    """A requested monitor replaces the workbook monitor in the returned domain."""
    workbook_domain, _ = parse_xray_workbook(example.WORKBOOK)
    assert workbook_domain.monitor == 2
    result = example.run(number_rows=200, rng=1, monitor=1, results_folder=None, show_figures=False)
    assert result.domain.monitor == 1


def test_kept_window_stays_open_after_a_recorded_run(tmp_path: Path) -> None:
    """A kept, unshown window outlives the call, and the run folder still holds its export."""
    result = example.run(
        number_rows=200, results_folder=tmp_path, show_figures=False, keep_figures=True
    )
    try:
        assert result.controller is not None
        assert not result.controller.window.isVisible()
        (run_folder,) = (tmp_path / "xray_stored_data").iterdir()
        assert result.saved_directory is not None
        assert result.saved_directory.parent == run_folder
        assert (result.saved_directory / "projections.png").is_file()
    finally:
        if result.controller is not None:
            result.controller.close()
