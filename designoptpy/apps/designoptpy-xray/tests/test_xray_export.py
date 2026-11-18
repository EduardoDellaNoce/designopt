# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check X-Ray exports: saved evidence, portable file names, staging, and failure recovery.

A save writes a combined figure, one image per projection, a results table, and a numeric
archive into a new timestamped folder. Archived numbers must equal the current session
evidence. Variable names become portable file-name parts. Staged output is committed only when
complete, and a failed save keeps the controller usable. The Save button writes the same files
on the background worker.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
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
        """Start with a working model.

        No inputs.

        Returns
        -------
        None
            No value is returned. The instance starts with fail=False.

        Notes
        -----
        The test changes only availability, leaving the earlier valid projection evidence
        unchanged.
        """
        self.fail = False

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Raise the controlled failure when requested; otherwise return radial deficits.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            The radial DesignEvaluation when fail is False.

        Raises
        ------
        RuntimeError
            If fail is True.

        Notes
        -----
        The switch isolates failed refresh behavior from changes to the domain
        configuration.
        """
        if self.fail:
            raise RuntimeError("model unavailable")
        return super().evaluate(samples)


def _finish(controller: XRayController) -> None:
    """Wait for controlled worker jobs that have not timed out and apply each result on the
    controller thread.

    Parameters
    ----------
    controller : XRayController
        Live controller owned by the enclosing test; its owner thread performs the requested
        interaction.

    Returns
    -------
    None
        No value is returned. The controller has no active job after successful completion.

    Notes
    -----
    Each wait is bounded at five seconds; the controlled optimization may chain one
    projection replacement.
    """
    for _ in range(3):
        handle = controller.active_job
        if handle is None:
            return
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
    assert controller.active_job is None


def test_controller_exports_current_projection_evidence(tmp_path: Path) -> None:
    """Image, table, and archive exports retain the current projection samples and deficits.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The numeric archive must preserve the same rows as the current session.

    Regression: exports losing files or changing retained sample and deficit rows.
    """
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


def test_saved_figure_and_archive_always_show_the_same_projection_rows(tmp_path: Path) -> None:
    """A failed evaluation keeps eight rows drawn and archived; a failed save keeps them
    usable.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The model fails at the second evaluation. The figure keeps the eight retained rows, and
    the archive stores the same eight rows. A failed save changes no evidence, so selection
    still works.

    Regression: failed refresh or save separating displayed rows from exported numeric evidence.
    """
    model = _SwitchableDeficits()
    controller = create_xray_gui(
        XRayDomain(model, metadata_variables(), number_samples_per_plot=8),
        show=False,
        render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20),
    )
    try:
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


def test_save_accepts_a_figure_width_just_below_a_whole_pixel(tmp_path: Path) -> None:
    """A save succeeds when the export width lies a rounding error below a whole pixel.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The export puts the legend beside the one projection, so it is two tiles of 3.01 inches
    wide. At 300 dots per inch, 6.02 inches give 1805.9999999999998 pixels in floating point.
    Matplotlib renders 1806 pixels, because it rounds up a size within 1e-8 pixel below an
    integer. The pixel check of the save must use the same rule.

    Regression: a save that raised "the export render does not have the expected pixel size"
    for window sizes whose export size lies just below a whole pixel.
    """
    controller = editing_controller(tmp_path)
    try:
        controller.figure.set_size_inches(3.01, 3.0, forward=False)
        controller.refresh(evaluate=False)
        folder = controller.save(tmp_path / "export")
        with Image.open(folder / "projections.png") as image:
            assert image.width == 1806
    finally:
        controller.close()


@pytest.mark.parametrize("failure", ["artist option", "math text", "pair edit"])
def test_figure_that_cannot_show_the_retained_projections_blocks_saving(
    tmp_path: Path, failure: str
) -> None:
    """A redraw that cannot show the retained projections makes ``ready`` False and blocks
    saving.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    failure : str
        Controlled failure case selected by this parameterized test.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    An invalid artist option fails while the projection artists are made. Invalid math text
    in a legend label fails only while the canvas draws. A desired-pair edit leaves the
    figure with axes for the earlier pair. Each failure is stored in ``last_error``, and
    ``save`` raises before it writes anything.

    Regression: exports pairing retained numbers with an invalid or mismatched projection figure.
    """
    variables = (*metadata_variables(), DesignVariable("z", 0, 1, 0.2, 0.8))
    controller = create_xray_gui(
        XRayDomain(RadialDeficits(), variables, desired_pairs=((0, 1),), number_samples_per_plot=8),
        show=False,
        render_policy=XRayRenderPolicy(render_dpi=40, export_dpi=20),
    )
    try:
        assert controller.ready
        if failure == "artist option":
            controller.domain.configure(plot_options_valid={"invalid_artist_option": 1})
        elif failure == "math text":
            # A class without samples has no legend entry, so both classes receive the label.
            label = r"$\unknowncommand$"
            controller.domain.configure(
                plot_options_valid={"label": label}, plot_options_bad={"label": label}
            )
        else:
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
    """Optimize, edit, refresh and discard allow a current archive through graphical user
    interface (GUI) actions.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The saved geometry must remain [0.3,0.7] while obsolete optimization fields disappear.

    Regression: discarding stale optimization losing manual bounds or current projection evidence.
    """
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
    """Variable names cannot create paths or overwrite another axis export.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The test keeps all six projection pairs. It draws at 40 and exports at 20 dots per inch
    (DPI). Filename safety does not depend on image resolution, and small images save quickly.

    Regression: axis names escaping the export folder or overwriting other images.
    """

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
    """Invalid path characters become underscores; a name with no usable character is
    "variable".

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The first name holds "force", nine reserved path characters, and outer spaces. Stripping
    the spaces leaves "force" and nine underscores. Stripping the periods of "..." leaves
    nothing.

    Regression: reserved characters or empty names producing nonportable axis exports.
    """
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
        assert {path.name for path in folder.glob("plot_axis_*.png")} == {
            "plot_axis_x-force" + "_" * 9 + "_y-variable.png"
        }
    finally:
        controller.close()


def test_controller_save_failure_is_recoverable(tmp_path: Path) -> None:
    """A failed export reports its exception and leaves controls usable.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A regular file blocks the requested output parent. Failed export must preserve its bytes
    and leave valid domain setters usable.

    Regression: failed saves damaging existing files or disabling later domain edits.
    """
    controller = editing_controller(tmp_path)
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
        assert_allclose(controller.domain.solution_box.as_array()[:, 0], [3.0, 7.0])
    finally:
        controller.close()


def test_save_button_writes_unchanged_evidence_in_the_background(tmp_path: Path) -> None:
    """The Save button locks the controls and writes the evidence of the click on the worker.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The click renders the images and submits an export job. The test then edits the live
    domain, so the retained projections become stale. The worker writes from a copy of the
    session, so the save still succeeds with the evidence of the click. A synchronous save
    after the edit is undone writes the same images, the same table, and the same archive
    arrays. Only the session record differs, because it records the domain revision.

    Regression: a background save that writes edited or stale evidence, or loses its status.
    """
    controller = editing_controller(tmp_path / "button")
    try:
        controller.window.buttons["save"].click()
        handle = controller.active_job
        assert handle is not None and handle.kind is XRayJobKind.EXPORT
        assert not controller.window.buttons["update"].isEnabled()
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
                if key != "session_record_json":
                    np.testing.assert_array_equal(archive[key], direct[key])
    finally:
        controller.close()


class _DeclaredCoefficient(RadialDeficits):
    """Scale the radial deficits by a declared coefficient, without ``clone_configuration``.

    A domain snapshot therefore shares this model object, and an edit of ``coefficient`` is a
    declared input change.
    """

    def __init__(self) -> None:
        """Start with the coefficient 1.0.

        No inputs.

        Returns
        -------
        None
            No value is returned.
        """
        self.coefficient = 1.0

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the coefficient as the only model input.

        No inputs.

        Returns
        -------
        tuple[Mapping[str, float], bool]
            The coefficient, and a completeness flag that is True only for this exact class.
        """
        return {"coefficient": self.coefficient}, type(self) is _DeclaredCoefficient

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return the radial deficits times the coefficient.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row.

        Returns
        -------
        DesignEvaluation
            One performance column and zero physical feasibility columns.
        """
        radial = super().evaluate(samples)
        return DesignEvaluation(
            self.coefficient * radial.performance_deficit, radial.physical_feasibility_deficit
        )


def test_save_button_keeps_the_evidence_of_the_click_after_a_declared_model_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declared model input edit during a background write does not reject the save.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    monkeypatch : pytest.MonkeyPatch
        Fixture that holds the file writer until the test releases it, and restores it.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The model has no ``clone_configuration``, so the session copy of the save shares it. The
    writer waits on the worker until the test has changed the declared coefficient from 1 to 2.
    The save needs no model evaluation, so the published files hold the evidence of the click,
    and the saved session record states that this evidence was current.

    Regression: a background save that captures the shared model configuration again on the
    worker, so that an edit after the click rejects the save as stale and publishes nothing.
    """
    started, released = threading.Event(), threading.Event()
    write_files = gui._write_export_files

    def held_write(
        staging: Path,
        export: gui._PreparedExport,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Wait until the test releases the write, then write the files."""
        started.set()
        assert released.wait(5)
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
        assert started.wait(5)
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
    """A background save that cannot write reports its error and publishes no folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A regular file blocks the save directory, so the worker cannot create the staged folder.
    The error must reach ``last_error`` and the status, and the controls must unlock.

    Regression: a failed background save that reports success or keeps the controls locked.
    """
    blocked = tmp_path / "blocked"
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
    """Successful writers commit their bytes and cannot overwrite a prior complete folder.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The destination appears only after a successful writer exits its staging context.

    Regression: export staging exposing partial output or overwriting a completed destination.
    """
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
    """A writer failure removes staging without disturbing neighboring files.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The writer owns only its temporary staging directory. Failure removes that directory
    while preserving neighboring files.

    Regression: failed export writers leaving partial files or deleting neighboring evidence.
    """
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
