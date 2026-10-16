"""Check X-Ray exports: saved evidence, portable file names, staging, and failure recovery.

A save writes a combined figure, one image per projection, a results table, and a numeric
archive into a new timestamped folder. Archived numbers must equal the current session
evidence. Variable names become portable file-name parts. Staged output is committed only when
complete, and a failed save keeps the controller usable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent
from numpy.testing import assert_allclose
from PIL import Image
from xray_domains import (
    RadialDeficits,
    constant_measure_domain,
    editing_controller,
)

from designopt.sso import (
    BoxSsoOptions,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySession,
)
from designopt.xray import XRayController, XRayRenderPolicy, create_xray_gui
from designopt.xray._export import _staged_export


def _finish(controller: XRayController) -> None:
    """Wait for controlled worker jobs that have not timed out and apply each result on the
    controller thread.
    """
    for _ in range(3):
        handle = controller.active_job
        if handle is None:
            return
        assert controller.job_service.wait(handle, 5)
        controller.poll_jobs()
    assert controller.active_job is None


def test_controller_exports_current_projection_evidence(tmp_path: Path) -> None:
    """Image, table, and archive exports retain the current projection samples and deficits."""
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
                    runtime.evaluation_data[index].performance_deficit,
                    atol=1e-12,
                )
    finally:
        controller.close()


def test_gui_discard_recovers_combined_save_and_preserves_manual_geometry(tmp_path: Path) -> None:
    """Optimize, edit, refresh and discard allow a current archive through graphical user interface
    (GUI) actions.
    """
    domain = constant_measure_domain()
    domain.configure(optimization_options=BoxSsoOptions(maximum_iterations=1, number_samples=2))
    controller = create_xray_gui(domain, show=False)
    try:
        controller.figure.canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", controller.figure.canvas, "o")
        )
        _finish(controller)
        assert controller.runtime.optimization is not None
        controller.open_editor("Design")
        controller.editors["Design:0:box_lower"].set_val("0.3")
        controller.editors["Design:0:box_upper"].set_val("0.7")
        canvas = controller.editor_figure.canvas
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, "ctrl+enter")
        )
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


def test_save_names_axis_images_with_portable_filename_components(tmp_path: Path) -> None:
    """Invalid path characters become underscores; a name with no usable character is "variable".

    The first name holds "force", nine reserved path characters, and outer spaces. Stripping the
    spaces leaves "force" and nine underscores. Stripping the periods of "..." leaves nothing.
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
    """A failed export reports its exception and leaves controls usable."""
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
        assert_allclose(controller.domain.get_design_box(0), [[3.0], [7.0]])
    finally:
        controller.close()


def test_staged_export_commits_complete_files_and_rejects_existing_destination(
    tmp_path: Path,
) -> None:
    """Successful writers commit their bytes and cannot overwrite a prior complete folder."""
    destination = tmp_path / "result"
    with _staged_export(destination, maximum_bytes=10) as staging:
        (staging / "data.bin").write_bytes(b"sample")
        assert not destination.exists()
    assert (destination / "data.bin").read_bytes() == b"sample"
    assert not staging.exists()
    with pytest.raises(FileExistsError), _staged_export(destination, maximum_bytes=10):
        raise AssertionError("existing export was writable")
    assert (destination / "data.bin").read_bytes() == b"sample"


@pytest.mark.parametrize("failure", ["writer", "byte_limit"])
def test_staged_export_removes_incomplete_files_on_failure(tmp_path: Path, failure: str) -> None:
    """Writer failure and excessive output remove staging without disturbing neighboring files."""
    sentinel = tmp_path / "keep.bin"
    sentinel.write_bytes(b"keep")
    destination = tmp_path / "result"
    with (
        pytest.raises((RuntimeError, ValueError)),
        _staged_export(destination, maximum_bytes=2) as staging,
    ):
        (staging / "data.bin").write_bytes(b"sample")
        if failure == "writer":
            raise RuntimeError("controlled_writer_failure")
    assert not staging.exists()
    assert not destination.exists()
    assert sentinel.read_bytes() == b"keep"
