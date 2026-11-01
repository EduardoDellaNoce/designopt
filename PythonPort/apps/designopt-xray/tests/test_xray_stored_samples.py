# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check stored-data controls, panel counts, selection labels, and trimming outcomes.

The small three-variable table makes one panel empty and gives the other panels different
row counts. Tests use the noninteractive canvas and close every controller.
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySampleData
from designopt.xray import XRayRenderPolicy, create_xray_gui


def _stored_domain() -> XRayDomain:
    """Return three stored rows and a box that excludes one panel's context coordinates.

    The function takes no inputs. It returns an XRayDomain with finite designs, one raw
    performance measure, and no physical feasibility measure. Positive infinity marks the
    last row as rejected.
    """
    return XRayDomain(
        variables=(
            DesignVariable("x", 0, 1, 0.4, 0.6),
            DesignVariable("y", 0, 1, 0.4, 0.6),
            DesignVariable("z", 0, 1, 0.4, 0.6),
        ),
        quantities_of_interest=(QuantityOfInterest("q", upper=1),),
        sample_data=XRaySampleData(
            np.array([[0.1, 0.5, 0.5], [0.2, 0.8, 0.5], [0.3, 0.9, 0.9]]),
            np.array([[0.2], [2.0], [np.inf]]),
            variable_names=("x", "y", "z"),
            quantity_names=("q",),
        ),
    )


def test_stored_controls_and_empty_panels_show_actual_row_counts() -> None:
    """Stored panels state their row counts and expose no sample-count editor.

    The test takes no inputs and returns None. This regression prevents equal-count
    assumptions from hiding an empty projection. It also protects 12-point axis labels
    from the first draw.
    """
    controller = create_xray_gui(
        _stored_domain(), show=False, render_policy=XRayRenderPolicy(render_dpi=40)
    )
    try:
        assert controller.last_error is None
        assert controller.ready
        assert {pair: axes.get_title() for pair, axes in controller.axes.items()} == {
            (0, 1): "2 points",
            (0, 2): "1 point",
            (1, 2): "0 points",
        }
        assert "Data points: 3" in [artist.get_text() for artist in controller.figure.texts]
        for axes in controller.axes.values():
            assert axes.xaxis.label.get_fontsize() == pytest.approx(12)
            assert axes.yaxis.label.get_fontsize() == pytest.approx(12)
        controller.open_editor("Output")
        assert tuple(controller.editors) == ("Output:0:directory",)
        retained = controller.runtime.projection_result
        controller.sliders[1].set_val((0.0, 1.0))
        assert controller.active_job is None
        assert controller.runtime.projection_result is retained
        assert not controller.ready
        controller.refresh()
        assert controller.axes[(0, 2)].get_title() == "3 points"
    finally:
        controller.close()


def test_stored_selection_and_legend_name_the_response_source() -> None:
    """Stored rows use stored-response text and a rejected-row legend.

    The test takes no inputs and returns None. The regression prevents a stored
    measurement from being described as a model call or a rejected row from appearing
    physically feasible.
    """
    domain = _stored_domain()
    domain.set_solution_box(domain.design_space)
    controller = create_xray_gui(domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40))
    try:
        assert controller.select_nearest((0, 1), 0.3, 0.9) is not None
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "Stored response: rejected" in displayed
        assert "Physical feasibility: unavailable" in displayed
        assert "Model response:" not in displayed
        legend = controller.axes[(0, 1)].get_legend()
        assert legend is not None
        labels = [artist.get_text() for artist in legend.get_texts()]
        assert "rejected row" in labels
        assert "model rejected" not in labels
    finally:
        controller.close()


def test_stored_optimization_reports_evidence_limits() -> None:
    """Stored optimization states that no new design was evaluated.

    The test takes no inputs and returns None. This regression prevents a completed
    trimming action from implying model validation between stored rows.
    """
    domain = _stored_domain()
    controller = create_xray_gui(domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40))
    try:
        controller.optimize()
        assert controller.last_error is None
        assert controller.ready
        displayed = " ".join(artist.get_text() for artist in controller.figure.texts)
        assert "No new design was evaluated" in displayed
        assert "a region without rows is untested" in displayed
    finally:
        controller.close()


def test_window_source_change_rejects_edits_until_a_new_controller_opens() -> None:
    """A changed source cannot move settings in the old window; a new window resets results.

    The test takes no inputs and returns None. This regression protects source-specific
    controls and permits reuse of an idle runtime for the other source mode.
    """
    domain = _stored_domain()
    controller = create_xray_gui(domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40))

    def measures(samples: np.ndarray) -> np.ndarray:
        """Return one finite raw measure per design row to replace the stored source."""
        return np.zeros((len(samples), 1))

    replacement = None
    try:
        runtime = controller.runtime
        previous_result = runtime.projection_result
        domain.configure(sample_data=None, evaluator=measures, number_samples_per_plot=3)
        before = domain.solution_box.as_array().copy()
        with pytest.raises(ValueError, match="window keeps its source mode"):
            controller.set_solution_box(0, 0.2, 0.8)
        np.testing.assert_array_equal(domain.solution_box.as_array(), before)
        assert runtime.projection_result is previous_result
        replacement = create_xray_gui(
            domain, runtime, show=False, render_policy=XRayRenderPolicy(render_dpi=40)
        )
        assert replacement.ready
        assert replacement.last_error is None
        assert runtime.source_mode == "model"
        assert runtime.projection_result is not previous_result
        assert not any(
            artist.get_text().startswith("Data points:") for artist in replacement.figure.texts
        )
    finally:
        if replacement is not None:
            replacement.close()
        controller.close()
