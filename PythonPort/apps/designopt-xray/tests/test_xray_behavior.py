"""Regression tests for Box X-Ray behavior.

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
    XRayResourceLimits,
    XRaySession,
    parse_xray_workbook,
)
from designopt.sso.xray import _theme_colors, _worksheet_rows
from designopt.xray import create_xray_gui
from designopt.xray.gui import main, wrap_text_to_limit


class _DeficitEvaluator:
    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def _variables() -> tuple[DesignVariable, ...]:
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _write_mock_reader_xlsx(path: Path) -> None:
    """Write a structurally zipped placeholder consumed by a mocked reader."""
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")


def test_wrap_text_to_limit_breaks_at_spaces_and_keeps_long_words() -> None:
    """Text wraps at spaces, preserves long words, and validates the width."""

    assert wrap_text_to_limit("alpha beta gamma", 10) == "alpha beta\ngamma"
    assert wrap_text_to_limit("short text", 20) == "short text"
    assert wrap_text_to_limit("", 5) == ""
    assert wrap_text_to_limit("encyclopedia x", 5) == "encyclopedia\nx"
    for invalid in (0, -1, 1.5, np.inf, np.nan, "five", True):
        with pytest.raises(ValueError):
            wrap_text_to_limit("text", invalid)  # type: ignore[arg-type]


def _mutable_domain() -> XRayDomain:
    """Build independent variables, requirements and parameters for mutation tests."""
    return XRayDomain(
        lambda samples, *parameters: np.zeros((len(samples), 2)),
        _variables(),
        (
            QuantityOfInterest("q1", -1, 1, violation_text="q1 bad"),
            QuantityOfInterest("q2", -2, 2, violation_color=(0, 0, 1)),
        ),
        (DesignParameter("p", 3, description="constant", unit="s"),),
    )


def test_domain_bounds_updates_are_atomic_and_preserve_variable_metadata() -> None:
    """Bound setters retain their selected coordinate and reject an invalid box atomically."""
    domain = _mutable_domain()
    assert domain.get_plot_desired_pairs() == ((0, 1),)
    assert domain.get_design_variable_display_names() == ("x", "Y")
    assert_allclose(domain.get_design_box(), [[2, -0.5], [8, 0.5]])

    domain.update_design_box_lower_bounds([3, -0.25])
    domain.update_design_box_upper_bounds(0.75, 1)
    domain.update_design_space_lower_bounds(-2, 1)
    domain.update_design_space_upper_bounds(2, 1)
    assert_allclose(domain.get_design_box(), [[3, -0.25], [8, 0.75]])
    assert_allclose(domain.get_design_space(), [[0, -2], [10, 2]])
    before = domain.get_design_box().copy()
    with pytest.raises(ValueError):
        domain.update_design_box_lower_bounds([9, 2])
    assert_allclose(domain.get_design_box(), before)


def test_domain_requirement_updates_preserve_limits_activation_and_colors() -> None:
    """Requirement setters select one quantity and disable only its effective bounds."""
    domain = _mutable_domain()
    domain.update_quantities_of_interest_lower_limits(-4, 1)
    domain.update_quantities_of_interest_upper_limits(6, 1)
    domain.update_quantities_of_interest_active_status(False, 1)
    domain.update_quantities_of_interest_color_when_violated((0.1, 0.2, 0.3), 1)
    assert_allclose(domain.get_quantities_of_interest_limits(1), [[-4], [6]])
    np.testing.assert_array_equal(domain.get_quantities_of_interest_active_status(), [True, False])
    assert_allclose(domain.get_quantities_of_interest_colors_when_violated(1), [[0.1, 0.2, 0.3]])
    assert np.isneginf(domain.active_qoi_limits[0, 1])
    assert np.isposinf(domain.active_qoi_limits[1, 1])


def test_domain_parameter_updates_preserve_parameter_metadata() -> None:
    """A parameter value changes without losing its name or authored description."""
    domain = _mutable_domain()
    assert domain.get_design_parameters_names() == ("p",)
    assert domain.get_design_parameters_comment() == ("constant",)
    domain.update_design_parameters(4, 0)
    assert_allclose(domain.get_design_parameters(), [4])


def test_domain_option_aliases_normalize_configuration() -> None:
    """CamelCase names and name/value lists reach the corresponding options."""
    domain = _mutable_domain()
    domain.update_points_per_figure(25)
    domain.configure(
        {
            "PlotOptionsGood": [["MarkerSize", 12], ["Alpha", 0.5]],
            "SamplingOptions": ["Candidate Fraction", 0.25],
            "OptimizationOptions": [["MaximumIterations", 3]],
        }
    )
    assert domain.number_samples_per_plot == 25
    assert domain.plot_options_good == {"s": 12, "alpha": 0.5}
    assert domain.sampling_options == {"candidate_fraction": 0.25}
    assert domain.optimization_options == {"MaximumIterations": 3}


def test_raw_function_mapping_receives_parameters_and_active_qoi_limits() -> None:
    calls: list[np.ndarray] = []

    def mapping(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        calls.append(parameters.copy())
        return (samples[:, 0] + parameters[0])[:, None]

    domain = XRayDomain(
        mapping,
        _variables(),
        (QuantityOfInterest("response", upper=4),),
        (DesignParameter("offset", 2),),
    )
    evaluation = domain.effective_evaluator().evaluate(np.array([[1.0, 0.0], [3.0, 0.0]]))
    assert_allclose(evaluation.performance_deficit[:, 0], [-0.25, 0.25])
    assert_allclose(calls[0], [2])

    domain.update_quantities_of_interest_active_status(False)
    disabled = domain.effective_evaluator().evaluate(np.array([[100.0, 0.0]]))
    assert disabled.performance_deficit[0, 0] <= 0


def test_session_honors_sampling_method_options_and_resets_runtime() -> None:
    calls: list[tuple[int, float]] = []

    def midpoint_sampler(
        box: object,
        count: int,
        _rng: np.random.Generator,
        *,
        fraction: float,
    ) -> np.ndarray:
        bounds = box
        calls.append((count, fraction))
        return np.repeat(
            (bounds.lower + fraction * bounds.lengths).reshape(1, -1),
            count,
            axis=0,
        )

    domain = XRayDomain(
        _DeficitEvaluator(),
        _variables(),
        sampling_method=midpoint_sampler,
        sampling_options={"fraction": 0.25},
        number_samples_per_plot=12,
    )
    session = XRaySession(domain, save_directory=Path("preferred"))
    projections = session.evaluate_projections(rng=np.random.default_rng(1))
    assert projections[0].samples.shape == (12, 2)
    assert sum(count for count, _ in calls) == 12
    assert all(fraction == 0.25 for _, fraction in calls)
    assert_allclose(projections[0].samples, np.tile([2.5, -0.5], (12, 1)))
    session.selected_values = np.ones(2)
    session.controls["stale"] = object()
    session.reset_for_new_domain()
    assert session.save_directory == Path("preferred")
    assert session.projections == ()
    assert session.selected_values is None
    assert session.controls == {}


class _Cell:
    def __init__(self, value: object) -> None:
        self.value = value
        color = SimpleNamespace(type=None, rgb=None, indexed=None, theme=None, tint=0.0)
        self.fill = SimpleNamespace(fill_type=None, fgColor=color)


class _Sheet:
    def __init__(self, values: list[list[object]]) -> None:
        self._rows = tuple(tuple(_Cell(value) for value in row) for row in values)

    def iter_rows(self) -> tuple[tuple[_Cell, ...], ...]:
        return self._rows


class _Workbook:
    def __init__(self) -> None:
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
        return self._sheets[name]

    def close(self) -> None:
        self.closed = True


def test_excel_parser_reads_the_workbook_schema_and_reuses_objects(tmp_path: Path) -> None:
    workbook = _Workbook()
    module = ModuleType("openpyxl")
    module.load_workbook = lambda *_args, **_kwargs: workbook  # type: ignore[attr-defined]
    filename = tmp_path / "box.xlsx"
    _write_mock_reader_xlsx(filename)
    existing = XRayDomain(_DeficitEvaluator())
    runtime = XRaySession(existing, save_directory=tmp_path)
    runtime.projections = cast_projection_sentinel = (object(),)

    with patch.dict(sys.modules, {"openpyxl": module}):
        domain, parsed_runtime = parse_xray_workbook(
            filename.with_suffix(""),
            existing,
            runtime,
        )

    assert domain is existing
    assert parsed_runtime is runtime
    assert workbook.closed
    assert_allclose(domain.get_design_box(), [[2.5, -0.5], [8, 0.5]])
    assert domain.get_design_variable_display_names() == ("x", "Y")
    assert_allclose(domain.get_design_parameters(), [2.5])
    assert_allclose(domain.get_quantities_of_interest_limits(), [[-np.inf], [1]])
    assert_allclose(domain.get_quantities_of_interest_colors_when_violated(), [[0.2, 0.4, 0.6]])
    assert domain.number_samples_per_plot == 11
    assert domain.monitor == 2
    assert parsed_runtime.projections == ()
    assert parsed_runtime.save_directory == tmp_path
    assert cast_projection_sentinel != parsed_runtime.projections


def test_excel_parser_validates_all_mutable_targets_before_io(tmp_path: Path) -> None:
    """An invalid runtime target preserves public domain configuration and revision."""
    domain = XRayDomain(_DeficitEvaluator(), _variables())
    before = (domain.variables, domain.quantities_of_interest, domain.parameters, domain.revision)
    box = domain.get_design_box().copy()
    space = domain.get_design_space().copy()
    with pytest.raises(TypeError, match="gui_runtime_state"):
        parse_xray_workbook(tmp_path / "missing.xlsx", domain, object())  # type: ignore[arg-type]
    assert (
        domain.variables,
        domain.quantities_of_interest,
        domain.parameters,
        domain.revision,
    ) == before
    assert_allclose(domain.get_design_box(), box)
    assert_allclose(domain.get_design_space(), space)


def test_xray_workbook_resource_limits_precede_reader_allocation(tmp_path: Path) -> None:
    """Workbook bytes, declared worksheet shape, and theme XML are bounded."""

    filename = tmp_path / "oversized.xlsx"
    filename.write_bytes(b"more than four bytes")
    limits = XRayResourceLimits(maximum_workbook_bytes=4)
    domain = XRayDomain(_DeficitEvaluator(), resource_limits=limits)
    with pytest.raises(ValueError):
        parse_xray_workbook(filename, domain)

    sheet = SimpleNamespace(max_row=11, max_column=2, iter_rows=lambda: iter(()))
    row_limits = XRayResourceLimits(maximum_worksheet_rows=10)
    with pytest.raises(ValueError):
        _worksheet_rows(sheet, limits=row_limits)

    with pytest.raises(ValueError):
        _theme_colors(b"<theme/>" * 4, maximum_bytes=8)
    assert _theme_colors(b"<!DOCTYPE theme [<!ENTITY x 'x'>]><theme>&x;</theme>") == ()

    declared_theme = tmp_path / "declared-theme-large.xlsx"
    with ZipFile(declared_theme, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/theme/theme1.xml", "123456789")
    theme_domain = XRayDomain(
        _DeficitEvaluator(),
        resource_limits=XRayResourceLimits(maximum_theme_bytes=8),
    )
    with pytest.raises(ValueError):
        parse_xray_workbook(declared_theme, theme_domain)

    declared_sheets = tmp_path / "declared-sheet-count-large.xlsx"
    with ZipFile(declared_sheets, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
            <sheets><sheet name="a"/><sheet name="b"/><sheet name="c"/></sheets>
            </workbook>""",
        )
        archive.writestr("xl/worksheets/sheet1.xml", "<worksheet/>")
    sheet_domain = XRayDomain(
        _DeficitEvaluator(),
        resource_limits=XRayResourceLimits(maximum_sheets=2),
    )
    with pytest.raises(ValueError):
        parse_xray_workbook(declared_sheets, sheet_domain)

    declared = tmp_path / "declared-large.xlsx"
    with ZipFile(declared, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet><dimension ref="A1:B11"/><sheetData/></worksheet>',
        )
    limited_domain = XRayDomain(
        _DeficitEvaluator(),
        resource_limits=XRayResourceLimits(maximum_worksheet_rows=10),
    )
    with pytest.raises(ValueError):
        parse_xray_workbook(declared, limited_domain)

    malformed = tmp_path / "malformed.xlsx"
    malformed.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        parse_xray_workbook(malformed)


def test_matplotlib_controller_is_complete_under_headless_backend(tmp_path: Path) -> None:
    domain = XRayDomain(
        _DeficitEvaluator(),
        _variables(),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=20,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(
        domain,
        runtime,
        show=False,
        rng=np.random.default_rng(2),
    )
    try:
        assert (0, 1) in controller.axes
        assert len(controller.sliders) >= len(domain.variables)
        assert all(controller.sliders[index].ax.figure is controller.figure for index in (0, 1))
        assert runtime.figure is controller.figure
        assert runtime.draggable_vertical_lines[0]
        controller.sliders[0].set_val((3, 7))
        assert_allclose(domain.get_design_box(0), [[3], [7]])
        selected = controller.select_nearest((0, 1), 0, 0)
        assert selected is not None
        assert runtime.selected_values is not None
        controller.set_qoi_active(0, False)
        folder = controller.save(tmp_path)
        assert (folder / "projections.png").is_file()
        assert (folder / "data.npz").is_file()
        assert (folder / "results.csv").is_file()
        assert (folder / "plot_axis_x-x_y-y.png").is_file()
        with np.load(folder / "data.npz") as archive:
            for index, projection in enumerate(runtime.projections):
                assert_allclose(archive[f"projection_{index}_samples"], projection.samples)
                assert_allclose(
                    archive[f"projection_{index}_performance_deficit"],
                    runtime.evaluation_data[index].performance_deficit,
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
            assert patch_artist.get_alpha() == 0.4
            assert patch_artist.get_edgecolor()[:3] == (1.0, 0.0, 0.0)
            assert patch_artist.get_facecolor()[:3] == (1.0, 1.0, 0.0)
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
    """Variable names cannot create paths or overwrite another axis export."""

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
    """Build an owner-managed controller with editable bounds, requirements and parameters."""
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
    """Portable setters preserve valid domain state after rejected edits."""
    controller = _editing_controller(tmp_path)
    domain, runtime = controller.domain, controller.runtime
    try:
        controller.set_solution_box(0, 3.0, 7.0)
        assert_allclose(domain.get_design_box(0), [[3.0], [7.0]])
        controller.set_design_space(0, -1.0, 11.0)
        assert_allclose(domain.get_design_space(0), [[-1.0], [11.0]])
        with pytest.raises(ValueError):
            controller.set_design_space(0, 4.0, 6.0)
        with pytest.raises(ValueError, match="normalized-deficit"):
            controller.set_qoi_limits(0, -2.0, 2.0)
        assert_allclose(domain.get_quantities_of_interest_limits(0), [[-1.0], [0.5]])
        with pytest.raises(ValueError):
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
    """A callback receives a writable copy independent of retained selection data."""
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
    try:
        with patch.object(type(controller), "save", side_effect=RuntimeError("cannot save")):
            assert controller.save_safely(tmp_path) is None
        assert isinstance(controller.last_error, RuntimeError)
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


def test_controller_handles_empty_projections_and_evaluator_failures() -> None:
    """Headless construction keeps figures usable when projections are unavailable."""

    with pytest.raises(TypeError, match="XRayDomain"):
        create_xray_gui(object(), show=False)  # type: ignore[arg-type]
    empty = XRayDomain(_DeficitEvaluator())
    with pytest.raises(ValueError):
        create_xray_gui(empty, show=False)

    one_variable = XRayDomain(
        _DeficitEvaluator(),
        (DesignVariable("x", 0.0, 1.0, 0.25, 0.75),),
    )
    one_controller = create_xray_gui(one_variable, show=False)
    try:
        assert one_controller.axes == {}
        assert one_controller.select_nearest((0, 1), 0.0, 0.0) is None
    finally:
        one_controller.close()

    class FailingEvaluator:
        def evaluate(self, _samples: np.ndarray) -> DesignEvaluation:
            raise RuntimeError("model unavailable")

    failing = XRayDomain(FailingEvaluator(), _variables())
    controller = create_xray_gui(failing, show=False)
    try:
        assert isinstance(controller.last_error, RuntimeError)
        assert controller.refresh() == ()
        controller.optimize()
        assert controller.last_error is not None
    finally:
        controller.close()


def test_command_line_entry_point_binds_workbook_evaluator_and_seed(tmp_path: Path) -> None:
    """The console script parses a workbook, imports its evaluator, and seeds the run."""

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
        captured.update(domain=domain, session=session, rng=rng)

        class Controller:
            """Capture observable console lifecycle without opening a window."""

            def show(self, *, block: bool | None = None) -> None:
                captured["shown"] = True

            def close(self, *, wait: bool | None = None) -> None:
                captured["closed"] = True

        return Controller()

    modules = {
        "openpyxl": openpyxl_module,
        "xray_command_line_model": model_module,
    }
    with patch.dict(sys.modules, modules), patch("designopt.xray.gui.create_xray_gui", _record):
        status = main(
            [
                str(filename),
                "--evaluator",
                "xray_command_line_model:model",
                "--seed",
                "7",
            ]
        )

    assert status == 0
    assert isinstance(captured["domain"], XRayDomain)
    assert captured["domain"].evaluator is model_module.model  # type: ignore[union-attr]
    assert isinstance(captured["session"], XRaySession)
    assert captured["shown"] and captured["closed"]
    assert isinstance(captured["rng"], np.random.Generator)
    assert_allclose(captured["rng"].random(4), np.random.default_rng(7).random(4))

    with pytest.raises(ValueError, match="MODULE:ATTRIBUTE"):
        main([str(filename), "--evaluator", "xray_command_line_model"])
    with patch.dict(sys.modules, modules), pytest.raises(ValueError):
        main([str(filename), "--evaluator", "xray_command_line_model:missing"])


@pytest.mark.parametrize("optional", [None, "", "[]"])
def test_blank_optional_workbook_options_restore_defaults(tmp_path: Path, optional: object) -> None:
    """Absent optional monitor/sample cells restore defaults before option validation."""
    workbook = _Workbook()
    workbook._sheets["Other Options"] = _Sheet(
        [
            ["Description", "Value"],
            ["Monitor", optional],
            ["Number Of Samples Per Plot", optional],
        ]
    )
    workbook._sheets["Quantities of Interest"]._rows[1][4].value = "NaN"
    workbook._sheets["Quantities of Interest"]._rows[1][5].value = "Infinity"
    module = ModuleType("openpyxl")
    module.load_workbook = lambda *_args, **_kwargs: workbook
    filename = tmp_path / "defaults.xlsx"
    _write_mock_reader_xlsx(filename)
    with patch.dict(sys.modules, {"openpyxl": module}):
        domain, _ = parse_xray_workbook(filename)
    assert domain.monitor == 1
    assert domain.number_samples_per_plot is None
    assert np.isneginf(domain.quantities_of_interest[0].lower)
    assert np.isposinf(domain.quantities_of_interest[0].upper)
