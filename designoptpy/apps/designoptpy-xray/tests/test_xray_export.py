# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray exports: saved evidence, portable file names, staging, and failure recovery."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from PIL import Image
from xray_domains import (
    RadialDeficits,
    constant_measure_domain,
    displayed_text,
    editing_controller,
    finish_field_edit,
    metadata_variables,
    wait_for_entry,
)

from designoptpy.core import DesignEvaluation
from designoptpy.sso import BoxSsoOptions
from designoptpy.sso.xray import DesignVariable, QuantityOfInterest, XRayDomain, XRaySession
from designoptpy.xray import XRayController, XRayRenderPolicy, create_xray_gui, gui
from designoptpy.xray._export import _staged_export
from designoptpy.xray._jobs import XRayJobKind


class _SwitchableDeficits(RadialDeficits):
    """Return radial deficits until the test sets ``fail``; then raise a model error."""

    def __init__(self) -> None:
        """Start with a working model."""
        self.fail = False

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Raise a model error when fail is set; else return radial deficits."""
        if self.fail:
            raise RuntimeError("model unavailable")
        return super().evaluate(samples)


def _finish(controller: XRayController) -> None:
    """Wait for each active job and apply its result on the controller thread."""
    # An optimization can chain one projection job, so allow more than one wait.
    for _ in range(3):
        handle = controller.active_job
        if handle is None:
            return
        assert controller.job_service.wait(handle)
        controller.poll_jobs()
    assert controller.active_job is None


def test_controller_exports_current_projection_evidence(tmp_path: Path) -> None:
    """A save writes all files, and the archive holds the current samples and deficits."""
    controller = editing_controller(tmp_path)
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
                    projection.performance_deficit,
                    atol=1e-12,
                )
    finally:
        controller.close()


def test_projection_key_lists_the_good_class_with_zero_marks() -> None:
    """An export key names the good class with the count 0 when every sample is bad."""
    domain = constant_measure_domain()
    # The constant measure 0.25 violates the upper limit 0.1 at every sample.
    domain.set_quantities_of_interest((QuantityOfInterest("q", upper=0.1),))
    controller = create_xray_gui(domain, show=False)
    try:
        _, labels = controller._projection_key_entries((0, 1))
        assert labels[0] == "Good design (0)"
        assert any(label.endswith("(2)") for label in labels[1:])
        # The empty class collection still draws its key symbol.
        assert controller._projection_key((0, 1), 100.0, "white").shape[0] > 0
        # A configured label keeps the entry.
        controller.domain.configure(plot_options_valid={"label": "acceptable design"})
        controller.refresh(evaluate=False)
        _, labels = controller._projection_key_entries((0, 1))
        assert labels[0] == "Acceptable design (0)"
    finally:
        controller.close()


def test_dense_projection_key_lists_the_class_shares_inside_the_box() -> None:
    """A dense single-projection key ends with the share of each class inside the box."""

    class LeftHalf:
        """Accept designs whose first coordinate lies at or below one half."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit ``x - 0.5`` and no physical feasibility columns."""
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    domain = XRayDomain(
        LeftHalf(),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=0.0),),
        number_samples_per_plot=2000,
    )
    controller = create_xray_gui(domain, show=False, rng=3)
    try:
        samples = controller.runtime.projections[0].samples
        inside = np.all((samples >= 0.25) & (samples <= 0.75), axis=1)
        good = np.count_nonzero(inside & (samples[:, 0] <= 0.5))
        total = np.count_nonzero(inside)
        _, labels = controller._projection_key_entries((0, 1))
        heading = labels.index(f"Inside the solid box: {total:,} samples")
        shares = [label.replace("\n", " ") for label in labels[heading + 1 :]]
        texts = gui._class_share_texts({"good": good, "xray-requirement-1": total - good}, total)
        assert shares[0] == f"Good: {texts['good']}"
        assert shares[1].endswith(f": {texts['xray-requirement-1']}")
        assert "the legend lists the share of each class" in controller._sampling_note((0, 1))
    finally:
        controller.close()


def test_box_performance_shares_round_together_to_100_percent() -> None:
    """Performance shares add up to exactly 100 %, zero only when empty, within one shown unit."""
    for counts in (
        {"good": 2980, **{f"r{i}": 1 for i in range(20)}},
        {"good": 0, "r1": 2998, "r2": 1, "r3": 1},
        {f"r{i}": 1 for i in range(101)},
        {"good": 10**18 - 2, "r1": 1, "r2": 1},
    ):
        total = sum(counts.values())
        texts = {
            key: text.removesuffix(" %")
            for key, text in gui._class_share_texts(counts, total).items()
        }
        decimals = {len(text.partition(".")[2]) for text in texts.values()}
        assert len(decimals) == 1
        unit = Fraction(1, 10 ** decimals.pop())
        shares = {key: Fraction(text) for key, text in texts.items()}
        assert sum(shares.values()) == 100
        assert all(
            (shares[key] > 0) == (counts[key] > 0)
            and abs(shares[key] - Fraction(100 * counts[key], total)) < unit
            for key in counts
        )
    texts = gui._class_share_texts(
        {"good": 336, "xray-requirement-1": 329, "xray-requirement-2": 337, "infeasible": 1}, 1002
    )
    assert texts == {
        "good": "33 %",
        "xray-requirement-1": "33 %",
        "xray-requirement-2": "34 %",
        "infeasible": "0.1 %",
    }


def test_dense_box_shares_count_a_sample_with_two_marks_once() -> None:
    """A bad and physically infeasible sample counts once in the samples inside the box."""

    class UpperRight:
        """Violate the requirement right of x = 0.5 and physical feasibility above y = 0.5."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficits ``x - 0.5`` and ``y - 0.5``."""
            return DesignEvaluation(samples[:, :1] - 0.5, samples[:, 1:2] - 0.5)

    domain = XRayDomain(
        UpperRight(),
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=0.0),),
        number_samples_per_plot=2000,
    )
    controller = create_xray_gui(domain, show=False, rng=3)
    try:
        samples = controller.runtime.projections[0].samples
        inside = np.all((samples >= 0.25) & (samples <= 0.75), axis=1)
        infeasible = np.count_nonzero(inside & (samples[:, 1] > 0.5))
        total = np.count_nonzero(inside)
        _, labels = controller._projection_key_entries((0, 1))
        heading = labels.index(f"Inside the solid box: {total:,} samples")
        shares = [label.replace("\n", " ") for label in labels[heading + 1 :]]
        assert f"Physically infeasible: {gui._share_text(infeasible, total)}" in shares
    finally:
        controller.close()


def test_dense_combined_export_tables_performance_shares_and_infeasible_share_apart() -> None:
    """The share table gives good and bad shares that add up to 100 %, and the infeasible share."""

    class LeftLower:
        """Violate the requirement right of x = 0.5 and physical feasibility above y = 0.5."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficits ``x - 0.5`` and ``y - 0.5``."""
            return DesignEvaluation(samples[:, :1] - 0.5, samples[:, 1:2] - 0.5)

    variables = tuple(DesignVariable(name, 0, 1, 0.25, 0.75) for name in ("x", "y", "z"))
    domain = XRayDomain(
        LeftLower(), variables, (QuantityOfInterest("q", upper=0.0),), number_samples_per_plot=1000
    )
    controller = create_xray_gui(domain, show=False, rng=3)
    try:
        samples = controller._panel((0, 1)).samples
        inside = np.all((samples[:, :2] >= 0.25) & (samples[:, :2] <= 0.75), axis=1)
        total = np.count_nonzero(inside)
        good = np.count_nonzero(inside & (samples[:, 0] <= 0.5))
        infeasible = np.count_nonzero(inside & (samples[:, 1] > 0.5))
        with controller._export_layout():
            table = controller._share_table_axes
            assert table is not None
            texts = [text.get_text() for text in table.texts]
            row = texts.index("x, y")
            shares = gui._class_share_texts(
                {"good": good, "xray-requirement-1": total - good, "infeasible": infeasible}, total
            )
            # Good, the violated requirement, and then the physically infeasible column.
            assert texts[row + 1 : row + 5] == [
                f"{total:,}",
                *(shares[key].removesuffix(" %") for key in shares),
            ]
            assert "the table lists the share of each class" in controller._sampling_note()
            # The full box stroke lies above the marks, as in a dense single image.
            box = [line for line in controller.axes[(0, 1)].lines if line.get_linewidth() > 1.0]
            assert box and all(line.get_zorder() > 2.0 - 1e-9 for line in box)
        assert controller._share_table_axes is None
    finally:
        controller.close()


def test_square_export_panels_fill_the_height_without_wider_row_gaps() -> None:
    """An export of width-limited square panels adds no height between its rows."""

    class FirstCoordinate:
        """Set one performance requirement on the first coordinate."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the deficit ``x1 - 0.5`` and no physical feasibility columns."""
            return DesignEvaluation(samples[:, :1] - 0.5, np.empty((len(samples), 0)))

    variables = tuple(DesignVariable(f"x{i + 1}", 0, 1, 0.25, 0.75) for i in range(4))
    domain = XRayDomain(
        FirstCoordinate(),
        variables,
        (QuantityOfInterest("q", upper=0.0),),
        number_samples_per_plot=100,
    )
    controller = create_xray_gui(domain, show=False, rng=0)
    try:
        with controller._export_layout():
            height = controller.figure.get_figheight()
            boxes = [axis.get_position() for axis in controller.axes.values()]
            bottoms = sorted({round(box.y0 * height, 9) for box in boxes})
            side = boxes[0].height * height
            gaps = np.diff(bottoms) - side
        assert len(gaps) >= 2
        assert_allclose(gaps, gui._MARGIN_BOTTOM + gui._MARGIN_TOP, rtol=0.0, atol=1e-6)
    finally:
        controller.close()


def test_saved_figure_and_archive_always_show_the_same_projection_rows(tmp_path: Path) -> None:
    """After failed refresh or save, the figure and the archive keep the same rows."""
    model = _SwitchableDeficits()
    controller = create_xray_gui(
        XRayDomain(model, metadata_variables(), number_samples_per_plot=8),
        show=False,
        render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20),
    )
    try:
        # The second evaluation fails, so the figure keeps the eight rows of the first.
        model.fail = True
        controller.refresh()
        assert isinstance(controller.last_error, RuntimeError)
        axes = controller.axes[(0, 1)]
        drawn_rows = sum(len(collection.get_offsets()) for collection in axes.collections)
        folder = controller.save(tmp_path)
        with np.load(folder / "data.npz") as archive:
            assert archive["projection_0_samples"].shape[0] == drawn_rows == 8
        blocked = tmp_path / "blocked"
        blocked.write_bytes(b"not a folder")
        assert controller.save_safely(blocked) is None
        assert controller.last_error is not None
        assert controller.select_nearest((0, 1), 5.0, 0.0) is not None
    finally:
        controller.close()


def test_default_export_resolution_keeps_the_shorter_side_in_range(tmp_path: Path) -> None:
    """Without an export resolution, the combined export has a shorter side of 600-1000 pixels."""
    controller = editing_controller(tmp_path)
    try:
        folder = controller.save(tmp_path / "export")
        with Image.open(folder / "projections.png") as image:
            assert 600 <= min(image.size) <= 1000
    finally:
        controller.close()


def test_save_accepts_a_figure_width_just_below_a_whole_pixel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save succeeds when the export width lies a rounding error below a whole pixel."""
    # One projection and a full legend tile: 2 * 4.02 inches at 200 DPI give 1607.9999999999998
    # pixels. Matplotlib rounds a size within 1e-8 pixel below an integer up to 1608.
    monkeypatch.setattr(gui, "_ALONE_TILE", 4.02)
    monkeypatch.setattr(gui, "_ROW_LEGEND_SHARE", 1.0)
    monkeypatch.setattr(gui, "_EXPORT_WIDTH", 2 * 4.02)
    controller = editing_controller(tmp_path)
    controller.render_policy = XRayRenderPolicy(export_dpi=200.0)
    try:
        folder = controller.save(tmp_path / "export")
        with Image.open(folder / "projections.png") as image:
            assert image.width == 1608
    finally:
        controller.close()


@pytest.mark.parametrize("failure", ["artist option", "math text", "pair edit"])
def test_figure_that_cannot_show_the_retained_projections_blocks_saving(
    tmp_path: Path, failure: str
) -> None:
    """A figure that cannot show the retained projections clears ready and blocks saving."""
    variables = (*metadata_variables(), DesignVariable("z", 0, 1, 0.2, 0.8))
    controller = create_xray_gui(
        XRayDomain(RadialDeficits(), variables, desired_pairs=((0, 1),), number_samples_per_plot=8),
        show=False,
        render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20),
    )
    try:
        assert controller.ready
        if failure == "artist option":
            # Fails while the projection artists are made.
            controller.domain.configure(plot_options_valid={"invalid_artist_option": 1})
        elif failure == "math text":
            # Invalid math text fails only while the canvas draws.
            # A class without samples has no legend entry, so both classes receive the label.
            label = r"$\unknowncommand$"
            controller.domain.configure(
                plot_options_valid={"label": label}, plot_options_bad={"label": label}
            )
        else:
            # The figure keeps the axes of the earlier pair.
            controller.domain.set_plot_desired_pairs(((1, 2),))
        controller.refresh(evaluate=failure == "pair edit")
        assert controller.last_error is not None
        assert not controller.ready
        with pytest.raises(ValueError, match="does not show"):
            controller.save(tmp_path / "unwritten")
        assert not (tmp_path / "unwritten").exists()
    finally:
        controller.close()


def test_gui_discard_recovers_combined_save_and_preserves_manual_geometry(tmp_path: Path) -> None:
    """Discarding a stale optimization allows a save that keeps the manual box."""
    domain = constant_measure_domain()
    domain.configure(optimization_options=BoxSsoOptions(maximum_iterations=1, number_samples=2))
    controller = create_xray_gui(domain, show=False)
    try:
        controller.window.buttons["optimize"].click()
        _finish(controller)
        assert controller.runtime.optimization is not None
        finish_field_edit(controller.window.box_fields[0][0], "0.3")
        finish_field_edit(controller.window.box_fields[0][1], "0.7")
        assert not controller.ready
        controller.window.buttons["update"].click()
        _finish(controller)
        assert controller.ready
        assert controller.save_safely(tmp_path) is None
        assert isinstance(controller.last_error, ValueError)
        samples = controller.runtime.projections[0].samples.copy()
        controller.discard_optimization()
        assert controller.ready
        folder = controller.save_safely(tmp_path)
        assert folder is not None
        with np.load(folder / "data.npz", allow_pickle=False) as archive:
            assert "optimization_candidate_box" not in archive
            np.testing.assert_allclose(archive["solution_box"][:, 0], [0.3, 0.7], atol=1e-12)
            np.testing.assert_allclose(archive["projection_0_samples"], samples, atol=1e-12)
    finally:
        controller.close()


def test_save_sanitizes_and_disambiguates_axis_image_names(tmp_path: Path) -> None:
    """Variable names cannot create paths or overwrite another axis image."""

    variables = (
        DesignVariable("a", 0, 1, 0.2, 0.8),
        DesignVariable("gain/input", 0, 1, 0.2, 0.8),
        DesignVariable("gain\\input", 0, 1, 0.2, 0.8),
        DesignVariable("gain_input_x-0_y-2", 0, 1, 0.2, 0.8),
    )
    domain = XRayDomain(
        RadialDeficits(),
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
        # File name safety does not depend on resolution, and small images save quickly.
        render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20),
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


def test_save_names_axis_images_with_portable_filename_components(tmp_path: Path) -> None:
    """Reserved path characters become underscores, and an empty name becomes variable."""
    domain = XRayDomain(
        RadialDeficits(),
        (
            DesignVariable(' force<>:"/\\|?* ', 0, 1, 0.2, 0.8),
            DesignVariable("...", 0, 1, 0.2, 0.8),
        ),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )
    controller = create_xray_gui(
        domain, show=False, render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=40)
    )
    try:
        folder = controller.save(tmp_path)
        # The outer spaces are stripped and the nine reserved characters become underscores.
        # Stripping the periods of "..." leaves nothing, so that name becomes "variable".
        assert {path.name for path in folder.glob("plot_axis_*.png")} == {
            "plot_axis_x-force" + "_" * 9 + "_y-variable.png"
        }
    finally:
        controller.close()


def test_controller_save_failure_is_recoverable(tmp_path: Path) -> None:
    """A failed save reports its error, changes no file, and leaves controls usable."""
    controller = editing_controller(tmp_path)
    blocked_directory = tmp_path / "blocked"
    # A regular file blocks the requested output parent.
    blocked_directory.write_bytes(b"existing output parent")
    prior_entries = set(tmp_path.iterdir())
    prior_bytes = blocked_directory.read_bytes()
    try:
        assert controller.save_safely(blocked_directory) is None
        assert isinstance(controller.last_error, OSError)
        assert set(tmp_path.iterdir()) == prior_entries
        assert blocked_directory.read_bytes() == prior_bytes
        controller.set_solution_box(0, 3.0, 7.0)
        assert_allclose(controller.domain.solution_box.as_array()[:, 0], [3.0, 7.0])
    finally:
        controller.close()


def test_save_button_writes_unchanged_evidence_in_the_background(tmp_path: Path) -> None:
    """The Save button writes the evidence of the click on the worker after later edits."""
    controller = editing_controller(tmp_path / "button")
    try:
        controller.window.buttons["save"].click()
        handle = controller.active_job
        assert handle is not None and handle.kind is XRayJobKind.EXPORT
        assert not controller.window.buttons["update"].isEnabled()
        # The worker writes from a session copy, so this edit does not reach the save.
        controller.domain.configure(number_samples_per_plot=13)
        _finish(controller)
        assert controller.last_error is None
        (folder,) = (tmp_path / "button").iterdir()
        assert f"Saved to {folder}" in displayed_text(controller)
        assert controller.window.buttons["update"].isEnabled()
        controller.domain.configure(number_samples_per_plot=12)
        reference = controller.save(tmp_path / "direct")
        names = sorted(path.name for path in folder.iterdir())
        assert names == sorted(path.name for path in reference.iterdir())
        for name in names:
            if name != "data.npz":
                assert (folder / name).read_bytes() == (reference / name).read_bytes()
        with np.load(folder / "data.npz") as archive, np.load(reference / "data.npz") as direct:
            assert sorted(archive.files) == sorted(direct.files)
            for key in archive.files:
                # Only the session record differs, because it records the domain revision.
                if key != "session_record_json":
                    np.testing.assert_array_equal(archive[key], direct[key])
    finally:
        controller.close()


class _DeclaredCoefficient(RadialDeficits):
    """Scale radial deficits by a declared coefficient, without ``clone_configuration``."""

    def __init__(self) -> None:
        """Start with the coefficient 1.0."""
        self.coefficient = 1.0

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the coefficient as the only model input."""
        return {"coefficient": self.coefficient}, type(self) is _DeclaredCoefficient

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the radial deficits times the coefficient."""
        radial = super().evaluate(samples)
        return DesignEvaluation(
            self.coefficient * radial.performance_deficit, radial.physical_feasibility_deficit
        )


def test_save_button_keeps_the_evidence_of_the_click_after_a_declared_model_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declared model edit during a background save does not reject the save."""
    started, released = threading.Event(), threading.Event()
    write_files = gui._write_export_files

    def held_write(
        staging: Path,
        export: gui._PreparedExport,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Wait until the test releases the write, then write the files."""
        started.set()
        assert released.wait()
        write_files(staging, export, progress)

    monkeypatch.setattr(gui, "_write_export_files", held_write)
    model = _DeclaredCoefficient()
    domain = XRayDomain(
        model,
        metadata_variables(),
        (QuantityOfInterest("q", lower=-1.0, upper=0.5),),
        number_samples_per_plot=12,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    controller = create_xray_gui(domain, runtime, show=False, rng=np.random.default_rng(4))
    try:
        controller.window.buttons["save"].click()
        wait_for_entry(started, controller.job_service, controller.active_job)
        # Without clone_configuration, the session copy of the save shares this model.
        model.coefficient = 2.0
        released.set()
        _finish(controller)
        assert controller.last_error is None
        (folder,) = tmp_path.iterdir()
        assert f"Saved to {folder}" in displayed_text(controller)
        with np.load(folder / "data.npz") as archive:
            record = json.loads(str(archive["session_record_json"]))
        assert record["projection_status"] == "current"
        assert not runtime.is_current()
    finally:
        released.set()
        controller.close()


def test_save_button_write_failure_reaches_last_error(tmp_path: Path) -> None:
    """A failed background save reports its error, publishes nothing, and unlocks controls."""
    blocked = tmp_path / "blocked"
    # A regular file blocks the save directory, so the worker cannot create the staged folder.
    blocked.write_bytes(b"not a folder")
    controller = editing_controller(blocked)
    try:
        controller.window.buttons["save"].click()
        assert controller.active_job is not None
        _finish(controller)
        assert isinstance(controller.last_error, OSError)
        assert "Saved to" not in displayed_text(controller)
        assert blocked.read_bytes() == b"not a folder"
        assert list(tmp_path.iterdir()) == [blocked]
        assert controller.window.buttons["update"].isEnabled()
    finally:
        controller.close()


def test_staged_export_commits_complete_files_and_rejects_existing_destination(
    tmp_path: Path,
) -> None:
    """Staging publishes only complete output and never overwrites an existing folder."""
    destination = tmp_path / "result"
    with _staged_export(destination) as staging:
        (staging / "data.bin").write_bytes(b"sample")
        assert not destination.exists()
    assert (destination / "data.bin").read_bytes() == b"sample"
    assert not staging.exists()
    with pytest.raises(FileExistsError), _staged_export(destination):
        raise AssertionError("existing export was writable")
    assert (destination / "data.bin").read_bytes() == b"sample"


def test_staged_export_removes_incomplete_files_on_failure(tmp_path: Path) -> None:
    """A writer failure removes the staging folder and keeps neighboring files."""
    sentinel = tmp_path / "keep.bin"
    sentinel.write_bytes(b"keep")
    destination = tmp_path / "result"
    with (
        pytest.raises(RuntimeError),
        _staged_export(destination) as staging,
    ):
        (staging / "data.bin").write_bytes(b"sample")
        raise RuntimeError("controlled_writer_failure")
    assert not staging.exists()
    assert not destination.exists()
    assert sentinel.read_bytes() == b"keep"
