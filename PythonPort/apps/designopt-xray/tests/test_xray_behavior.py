"""Check X-Ray interaction inputs, text wrapping, and result handling.

Verify text wrapping, controls, bound dragging, selection copies, exports, and command-line startup.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Rectangle
from numpy.testing import assert_allclose
from PIL import Image

from designopt.sso import (
    DesignEvaluation,
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySession,
)
from designopt.xray import XRayRenderPolicy, create_xray_gui
from designopt.xray.gui import main, wrap_text_to_limit


class _DeficitEvaluator:
    """Supply a controlled normalized radial deficit without physical constraints.

    The squared radius minus 0.5 is accepted at or below zero. Its boundary is radius sqrt(0.5).
    These are already-normalized deficits. The domain therefore omits raw-measure limit conversion.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return one radial deficit per design and an empty physical-feasibility channel.

        Each sample row contributes the sum of its squared coordinates minus 0.5.
        The zero-column physical array declares no separate physical requirements.
        """
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two nested intervals with different units and display metadata.

    The outer intervals define projection distance scaling. Inner intervals provide editable
    solution bounds. The first unit and second display-name override exercise record metadata.
    """
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _write_mock_reader_xlsx(path: Path) -> None:
    """Write minimal XLSX ZIP metadata for the separate styled-cell reader doubles.

    Declare the five worksheet names, relationships, and empty worksheet content for preflight.
    The workbook double supplies row values, cell fills, and theme data during styled-cell reads.
    These separate inputs isolate archive admission from styled-value interpretation.
    """
    titles = (
        "Design Variables",
        "Constant Parameters",
        "Quantities of Interest",
        "Desired Plots",
        "Other Options",
    )
    sheets = "".join(
        f'<sheet name="{title}" sheetId="{index}" r:id="rId{index}"/>'
        for index, title in enumerate(titles, 1)
    )
    relationships = "".join(
        f'<Relationship Id="rId{index}" Target="/xl/worksheets/sheet{index}.xml"/>'
        for index in range(1, 6)
    )
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + sheets
            + "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + relationships
            + "</Relationships>",
        )
        for index in range(1, 6):
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml", "<worksheet><sheetData/></worksheet>"
            )


def test_wrap_text_to_limit_preserves_word_boundaries() -> None:
    """Text wraps at spaces, preserves long words, and validates the width."""

    assert wrap_text_to_limit("alpha beta gamma", 10) == "alpha beta\ngamma"
    assert wrap_text_to_limit("short text", 20) == "short text"
    assert wrap_text_to_limit("", 5) == ""
    assert wrap_text_to_limit("encyclopedia x", 5) == "encyclopedia\nx"
    for invalid in (0, -1, 1.5, np.inf, np.nan, "five", True):
        with pytest.raises(ValueError):
            wrap_text_to_limit("text", invalid)  # type: ignore[arg-type]


class _Cell:
    """Provide the reader protocol for a value and mutable Excel fill metadata.

    Start with no fill. A workbook fixture can set a color source to exercise style resolution.
    """

    def __init__(self, value: object) -> None:
        """Store the supplied value and an initially absent foreground fill color."""
        self.value = value
        color = SimpleNamespace(type=None, rgb=None, indexed=None, theme=None, tint=0.0)
        self.fill = SimpleNamespace(fill_type=None, fgColor=color)


class _Sheet:
    """Expose literal worksheet rows through the styled-cell reader protocol.

    Cells retain fill metadata, so the parser can read values and colors from the same row.
    """

    def __init__(self, values: list[list[object]]) -> None:
        """Wrap the supplied header and data rows in styled-cell doubles."""
        self._rows = tuple(tuple(_Cell(value) for value in row) for row in values)

    def iter_rows(self, **options: object) -> tuple[tuple[_Cell, ...], ...]:
        """Return the controlled rows; this small fixture needs no reader option filtering."""
        return self._rows


class _Workbook:
    """Provide five configured sheets, a theme-colored quantity, and explicit close state.

    This double supplies styled cells and theme data after the ZIP fixture passes preflight.
    Comma-decimal text, blank bounds, and a theme fill exercise workbook value interpretation.
    It implements the reader protocol without opening Excel or a graphical window.
    """

    def __init__(self) -> None:
        """Build literal records and a five-color theme whose accent colors the quantity."""
        self._sheets = {
            "Design Variables": _Sheet(
                [
                    [
                        "Variable Name",
                        "Display Name",
                        "Description",
                        "Unit",
                        "Design Space Lower Bound",
                        "Design Space Upper Bound",
                        "Solution Box Lower Bound",
                        "Solution Box Upper Bound",
                    ],
                    ["x", "", "test", "m", "0", "10", "", "8"],
                    ["y", "Y", "", "", "-1", "1", "-0,5", "0,5"],
                ]
            ),
            "Constant Parameters": _Sheet(
                [
                    ["Variable Name", "Display Name", "Description", "Unit", "Value"],
                    ["p", "P", "constant", "s", "2,5"],
                ]
            ),
            "Quantities of Interest": _Sheet(
                [
                    [
                        "Variable Name",
                        "Display Name",
                        "Description",
                        "Unit",
                        "Critical Lower Value",
                        "Critical Upper Value",
                        "Text when violated",
                        "Color of points where violated",
                    ],
                    ["q", "Q", "response", "N", "", "1", "too high", None],
                ]
            ),
            "Desired Plots": _Sheet(
                [
                    ["Design Variable x-axis", "Design Variable y-axis"],
                    ["x", "y"],
                ]
            ),
            "Other Options": _Sheet(
                [
                    ["Description", "Value"],
                    ["Number Of Samples Per Plot", "11"],
                    ["Monitor", "2"],
                ]
            ),
        }
        self.sheetnames = list(self._sheets)
        self.closed = False
        color_cell = self._sheets["Quantities of Interest"]._rows[1][7]
        color_cell.fill.fill_type = "solid"
        color_cell.fill.fgColor.type = "theme"
        color_cell.fill.fgColor.theme = 4
        self.loaded_theme = b"""
        <a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
          <a:themeElements><a:clrScheme name="fixture">
            <a:dk1><a:srgbClr val="000000"/></a:dk1>
            <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
            <a:dk2><a:srgbClr val="111111"/></a:dk2>
            <a:lt2><a:srgbClr val="EEEEEE"/></a:lt2>
            <a:accent1><a:srgbClr val="336699"/></a:accent1>
          </a:clrScheme></a:themeElements>
        </a:theme>
        """

    def __getitem__(self, name: str) -> _Sheet:
        """Return the configured styled-cell sheet for the exact worksheet name."""
        return self._sheets[name]

    def close(self) -> None:
        """Record reader closure so tests can observe resource ownership."""
        self.closed = True


def test_controller_widgets_attach_to_its_owned_figure(tmp_path: Path) -> None:
    """Bounds controls belong to the controller figure and show the current solution box."""
    controller = _editing_controller(tmp_path)
    try:
        assert (0, 1) in controller.axes
        for slider, variable in zip(controller.sliders, controller.domain.variables, strict=True):
            assert slider.ax.figure is controller.figure
            assert_allclose(slider.val, [variable.box_lower, variable.box_upper], atol=1e-12)
        assert controller.view.draggable_vertical_lines[0]
    finally:
        controller.close()


def test_slider_edit_requires_refresh_before_sample_selection(tmp_path: Path) -> None:
    """Changing bounds makes old samples historical until refresh evaluates the edited domain."""
    controller = _editing_controller(tmp_path)
    try:
        controller.sliders[0].set_val((3, 7))
        assert_allclose(controller.domain.get_design_box(0), [[3], [7]], atol=1e-12)
        assert controller.select_nearest((0, 1), 0, 0) is None
        controller.refresh()
        selected = controller.select_nearest((0, 1), 0, 0)
        assert selected is not None
        assert controller.runtime.selected_values is not None
        assert_allclose(selected, controller.runtime.selected_values, atol=1e-12)
    finally:
        controller.close()


def test_controller_exports_current_projection_evidence(tmp_path: Path) -> None:
    """Image, table, and archive exports retain the current projection samples and deficits."""
    controller = _editing_controller(tmp_path)
    runtime = controller.runtime
    try:
        controller.set_qoi_active(0, False)
        folder = controller.save(tmp_path)
        assert (folder / "projections.png").is_file()
        assert (folder / "data.npz").is_file()
        assert (folder / "results.csv").is_file()
        assert (folder / "plot_axis_x-x_y-y.png").is_file()
        with np.load(folder / "data.npz") as archive:
            for index, projection in enumerate(runtime.projections):
                assert_allclose(
                    archive[f"projection_{index}_samples"], projection.samples, atol=1e-12
                )
                assert_allclose(
                    archive[f"projection_{index}_performance_deficit"],
                    runtime.evaluation_data[index].performance_deficit,
                    atol=1e-12,
                )
    finally:
        controller.close()


def test_boundary_patches_honor_domain_patch_configuration(tmp_path: Path) -> None:
    """patch_relative_width/patch_alpha/patch_options drive the rendered patches."""

    domain = XRayDomain(
        _DeficitEvaluator(),
        _variables(),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=8,
        patch_relative_width=0.2,
        patch_alpha=0.4,
        patch_options={"EdgeColor": "red", "FaceColor": "yellow"},
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(3),
    )
    try:
        axes = next(iter(controller.axes.values()))
        pair = next(iter(controller.axes))
        patch_artists = [item for item in axes.patches if isinstance(item, Rectangle)]
        assert patch_artists
        for patch_artist in patch_artists:
            assert patch_artist.get_alpha() == pytest.approx(0.4)
            assert_allclose(patch_artist.get_edgecolor()[:3], [1.0, 0.0, 0.0], atol=1e-12)
            assert_allclose(patch_artist.get_facecolor()[:3], [1.0, 1.0, 0.0], atol=1e-12)
        expected_width = 0.4 * (domain.variables[pair[0]].upper - domain.variables[pair[0]].lower)
        expected_height = 0.4 * (domain.variables[pair[1]].upper - domain.variables[pair[1]].lower)
        assert any(item.get_width() == pytest.approx(expected_width) for item in patch_artists)
        assert any(item.get_height() == pytest.approx(expected_height) for item in patch_artists)

        lower = domain.variables[pair[0]].box_lower
        # A press just inside the wide (20%) patch, well beyond the old
        # hard-coded 1.5% tolerance, must still start a drag.
        span = domain.variables[pair[0]].upper - domain.variables[pair[0]].lower
        canvas = controller.figure.canvas
        press_x, press_y = axes.transData.transform((lower + 0.1 * span, 0.0))
        move_x, move_y = axes.transData.transform((lower + 0.2 * span, 0.0))
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, press_x, press_y, button=1),
        )
        canvas.callbacks.process(
            "motion_notify_event",
            MouseEvent("motion_notify_event", canvas, move_x, move_y, button=1),
        )
        canvas.callbacks.process(
            "button_release_event",
            MouseEvent("button_release_event", canvas, move_x, move_y, button=1),
        )
        assert domain.variables[pair[0]].box_lower == pytest.approx(lower + 0.2 * span)
    finally:
        controller.close()


def test_save_sanitizes_and_disambiguates_axis_image_names(tmp_path: Path) -> None:
    """Variable names cannot create paths or overwrite another axis export.

    Keep all six projection pairs. Export at 72 dots per inch (DPI), because filename safety
    does not depend on image resolution.
    """

    variables = (
        DesignVariable("a", 0, 1, 0.2, 0.8),
        DesignVariable("gain/input", 0, 1, 0.2, 0.8),
        DesignVariable("gain\\input", 0, 1, 0.2, 0.8),
        DesignVariable("gain_input_x-0_y-2", 0, 1, 0.2, 0.8),
    )
    domain = XRayDomain(
        _DeficitEvaluator(),
        variables,
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=8,
        desired_pairs=((0, 3), (0, 1), (0, 2), (1, 2), (1, 3), (2, 3)),
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(4),
        render_policy=XRayRenderPolicy(export_dpi=72),
    )
    try:
        folder = controller.save(tmp_path)
        filenames = {path.name for path in folder.glob("plot_axis_x-*_y-*.png")}
        assert len(filenames) == len(controller.axes)
        assert len({name.casefold() for name in filenames}) == len(controller.axes)
        assert all((folder / name).resolve().is_relative_to(folder.resolve()) for name in filenames)
        for name in filenames:
            with Image.open(folder / name) as image:
                assert image.width > 0 and image.height > 0
                pixels = np.asarray(image.convert("RGB")).reshape(-1, 3)
                assert np.any(np.ptp(pixels, axis=0) > 0)
    finally:
        controller.close()


def _editing_controller(tmp_path: Path) -> object:
    """Create a controller with editable bounds, requirements, and parameters."""
    domain = XRayDomain(
        _DeficitEvaluator(),
        _variables(),
        (QuantityOfInterest("q", lower=-1.0, upper=0.5),),
        (DesignParameter("p", 1.0),),
        number_samples_per_plot=12,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    return create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(4),
    )


def test_controller_setters_preserve_valid_state_after_rejected_edits(tmp_path: Path) -> None:
    """Programmatic setters preserve valid domain state after rejected edits."""
    controller = _editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        controller.set_solution_box(0, 3.0, 7.0)
        assert_allclose(domain.get_design_box(0), [[3.0], [7.0]])
        controller.set_design_space(0, -1.0, 11.0)
        assert_allclose(domain.get_design_space(0), [[-1.0], [11.0]])
        with pytest.raises(ValueError, match="solution box"):
            controller.set_design_space(0, 4.0, 6.0)
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, -2.0, 2.0)
        assert_allclose(domain.get_quantities_of_interest_limits(0), [[-1.0], [0.5]])
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, 3.0, 2.0)
        controller.set_parameter(0, 5.0)
        assert_allclose(domain.get_design_parameters(), [5.0])
        controller.set_qoi_active(0, False)
        assert not domain.get_quantities_of_interest_active_status()[0]
        controller.set_qoi_active(0, True)
        assert controller.refresh(evaluate=False) == runtime.projections
    finally:
        controller.close()


def test_controller_selection_callback_cannot_mutate_retained_selection(tmp_path: Path) -> None:
    """A configured function receives a writable copy independent of retained selection data."""
    controller = _editing_controller(tmp_path)
    runtime = controller.runtime
    selected_values: list[np.ndarray] = []
    try:
        controller.selection_callbacks.append(selected_values.append)
        selected = controller.select_nearest((0, 1), 0.0, 0.0)
        assert selected is not None
        assert len(selected_values) == 1
        retained = runtime.selected_values.copy()
        selected_values[0][:] = np.nan
        assert_allclose(runtime.selected_values, retained)
        assert_allclose(selected, retained)

    finally:
        controller.close()


def test_controller_drag_events_update_only_the_selected_box_bound(tmp_path: Path) -> None:
    """A press/motion/release gesture changes the chosen lower endpoint."""
    controller = _editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        axes = next(iter(controller.axes.values()))
        pair = next(iter(controller.axes))
        canvas = controller.figure.canvas
        far_x, far_y = axes.transData.transform((0.0, 0.0))
        canvas.callbacks.process(
            "button_press_event", MouseEvent("button_press_event", canvas, far_x, far_y, button=1)
        )
        assert runtime.selected_values is not None
        lower = domain.variables[pair[0]].box_lower
        press_x, press_y = axes.transData.transform((lower, 0.0))
        move_x, move_y = axes.transData.transform((lower + 0.25, 0.0))
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, press_x, press_y, button=1),
        )
        canvas.callbacks.process(
            "motion_notify_event",
            MouseEvent("motion_notify_event", canvas, move_x, move_y, button=1),
        )
        canvas.callbacks.process(
            "button_release_event",
            MouseEvent("button_release_event", canvas, move_x, move_y, button=1),
        )
        assert domain.variables[pair[0]].box_lower == pytest.approx(lower + 0.25)
    finally:
        controller.close()


def test_controller_save_failure_is_recoverable(tmp_path: Path) -> None:
    """A failed export reports its exception and leaves controls usable."""
    controller = _editing_controller(tmp_path)
    blocked_directory = tmp_path / "blocked"
    blocked_directory.write_bytes(b"existing output parent")
    prior_entries = set(tmp_path.iterdir())
    prior_bytes = blocked_directory.read_bytes()
    try:
        assert controller.save_safely(blocked_directory) is None
        assert isinstance(controller.last_error, OSError)
        assert set(tmp_path.iterdir()) == prior_entries
        assert blocked_directory.read_bytes() == prior_bytes
        controller.set_solution_box(0, 3.0, 7.0)
        assert_allclose(controller.domain.get_design_box(0), [[3.0], [7.0]])
    finally:
        controller.close()


def test_rebuilt_controls_use_updated_design_space_and_qoi_state(tmp_path: Path) -> None:
    """Rebuilt controls accept expanded bounds and update the active requirement."""

    domain = XRayDomain(
        _DeficitEvaluator(),
        _variables(),
        (QuantityOfInterest("q", lower=-1.0, upper=0.5),),
        number_samples_per_plot=8,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(4),
    )
    try:
        first = domain.variables[0]
        controller.set_design_space(0, first.lower - 0.5, first.upper + 0.5)
        slider = controller.sliders[0]
        assert slider.valmin == pytest.approx(first.lower - 0.5)
        assert slider.valmax == pytest.approx(first.upper + 0.5)
        slider.set_val((first.box_lower, first.upper + 0.25))
        assert domain.variables[0].box_upper == pytest.approx(first.upper + 0.25)
        assert controller.qoi_checkboxes is not None
        controller.qoi_checkboxes.set_active(0)
        assert not domain.quantities_of_interest[0].active
        controller.figure.canvas.draw()
    finally:
        controller.close()


def test_controller_requires_a_domain() -> None:
    """Reject an input that cannot provide X-Ray domain configuration."""
    with pytest.raises(TypeError, match="XRayDomain"):
        create_xray_gui(object(), show=False)  # type: ignore[arg-type]


def test_controller_requires_at_least_one_design_variable() -> None:
    """Reject an empty variable set because no solution bounds can be displayed."""
    empty = XRayDomain(_DeficitEvaluator())
    with pytest.raises(ValueError, match="design variable"):
        create_xray_gui(empty, show=False)


def test_single_variable_controller_has_no_projection_pairs() -> None:
    """A single variable has no two-variable projection and therefore no selectable sample."""
    domain = XRayDomain(
        _DeficitEvaluator(),
        (DesignVariable("x", 0.0, 1.0, 0.25, 0.75),),
    )
    controller = create_xray_gui(domain, show=False)
    try:
        assert controller.axes == {}
        assert controller.select_nearest((0, 1), 0.0, 0.0) is None
    finally:
        controller.close()


class _SwitchableEvaluator(_DeficitEvaluator):
    """Provide valid initial data or one controlled model failure without patching methods."""

    def __init__(self, *, fail: bool = False) -> None:
        """Select initial availability and retain the exception returned to the controller."""
        self.fail = fail
        self.error = RuntimeError("model unavailable")

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Raise the controlled exception when unavailable; otherwise return radial deficits."""
        if self.fail:
            raise self.error
        return super().evaluate(samples)


def test_controller_retains_initial_evaluator_failure() -> None:
    """A failed initial evaluation returns a usable controller with the original error."""
    evaluator = _SwitchableEvaluator(fail=True)
    controller = create_xray_gui(XRayDomain(evaluator, _variables()), show=False)
    try:
        assert controller.last_error is evaluator.error
        assert controller.runtime.projections == ()
    finally:
        controller.close()


def test_controller_retains_refresh_failure() -> None:
    """A fresh evaluation failure returns no projections and retains its supplied exception."""
    evaluator = _SwitchableEvaluator()
    domain = XRayDomain(evaluator, _variables(), number_samples_per_plot=8)
    controller = create_xray_gui(domain, show=False)
    try:
        evaluator.fail = True
        assert controller.refresh() == ()
        assert controller.last_error is evaluator.error
    finally:
        controller.close()


def test_controller_retains_optimization_failure() -> None:
    """A model failure prevents optimization commitment and remains available to the caller."""
    evaluator = _SwitchableEvaluator()
    domain = XRayDomain(evaluator, _variables(), number_samples_per_plot=8)
    controller = create_xray_gui(domain, show=False)
    try:
        evaluator.fail = True
        controller.optimize()
        assert controller.last_error is evaluator.error
        assert controller.runtime.optimization is None
    finally:
        controller.close()


def test_command_line_entry_point_binds_workbook_evaluator_and_seed(tmp_path: Path) -> None:
    """The console script binds its workbook and reproduces projections with the same seed.

    Compare public session samples across runs. The test does not require a particular sequence
    of random-generator draws or specific sampled coordinates.
    """

    workbook = _Workbook()
    openpyxl_module = ModuleType("openpyxl")
    openpyxl_module.load_workbook = lambda *_args, **_kwargs: workbook  # type: ignore[attr-defined]
    model_module = ModuleType("xray_command_line_model")
    model_module.model = _DeficitEvaluator()  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_mock_reader_xlsx(filename)
    captured: dict[str, object] = {}

    def _record(
        domain: XRayDomain,
        session: XRaySession | None = None,
        *,
        show: bool = True,
        block: bool | None = None,
        rng: np.random.Generator | None = None,
        synchronous_initial: bool | None = None,
    ) -> object:
        """Evaluate projections synchronously and record a controller without a window.

        Use the console's bound domain, session, and generator to compute real projection samples.
        Return show/close methods that record lifecycle actions. This isolates startup inputs and
        reproducible sampling from graphical display and background job scheduling.
        """
        captured.update(domain=domain, session=session, rng=rng)
        assert session is not None
        assert rng is not None
        projections = session.evaluate_projections(rng=rng)
        captured["projection_samples"] = projections[0].samples.copy()

        class Controller:
            """Capture console creation and closure without opening a window."""

            def show(self, *, block: bool | None = None) -> None:
                """Record the console's request to show its constructed controller."""
                captured["shown"] = True

            def close(self, *, wait: bool | None = None) -> None:
                """Record the console's final release of its controller."""
                captured["closed"] = True

        return Controller()

    modules = {
        "openpyxl": openpyxl_module,
        "xray_command_line_model": model_module,
    }
    with patch.dict(sys.modules, modules), patch("designopt.xray.gui.create_xray_gui", _record):
        arguments = [str(filename), "--evaluator", "xray_command_line_model:model", "--seed", "7"]
        status = main(arguments)
        first_samples = np.asarray(captured["projection_samples"]).copy()
        assert main(arguments) == 0
        assert_allclose(captured["projection_samples"], first_samples, atol=1e-12, rtol=1e-12)
        assert main([*arguments[:-1], "8"]) == 0
        assert not np.allclose(
            captured["projection_samples"], first_samples, atol=1e-12, rtol=1e-12
        )

    assert status == 0
    assert isinstance(captured["domain"], XRayDomain)
    assert captured["domain"].evaluator is model_module.model  # type: ignore[union-attr]
    assert isinstance(captured["session"], XRaySession)
    assert captured["shown"] and captured["closed"]
    assert isinstance(captured["rng"], np.random.Generator)

    with pytest.raises(ValueError, match="MODULE:ATTRIBUTE"):
        main([str(filename), "--evaluator", "xray_command_line_model"])
    with patch.dict(sys.modules, modules), pytest.raises(ValueError):
        main([str(filename), "--evaluator", "xray_command_line_model:missing"])
