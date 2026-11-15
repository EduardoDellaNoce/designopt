# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check animation frames, slider state, exported media, and plot option records.

The controller draws the selected frame and keeps the slider and artists in agreement.
Saved Graphics Interchange Format (GIF) metadata gives the encoded frame duration.
Export writes a temporary file first, so a failed export cannot replace a completed file.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import PillowWriter
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from numpy.testing import assert_allclose
from PIL import Image

import designoptpy.point.plotting.animation as animation_module
from designoptpy.point.plotting import (
    AnimationOptions,
    PlotOptions,
    SliderOptions,
    plot_create_gif_video_slider,
)


@pytest.mark.parametrize(("fps", "duration_ms"), [(5.0, 200), (2.5, 400)])
def test_requested_fps_controls_gif_frame_duration(
    tmp_path: Path, fps: float, duration_ms: int
) -> None:
    """Read the saved media metadata rather than the controller configuration.

    Regression: GIF export must encode the requested frame rate and restore the selected frame.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's media files; pytest owns its cleanup.
    fps : float
        Positive requested animation frame rate in frames per second. Cases: ``5.0``,
        ``2.5``.
    duration_ms : int
        Expected encoded frame duration in milliseconds, equal to 1000 divided by fps.
        Cases: ``200``, ``400``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The encoded frame duration is the reciprocal of the requested frame rate, expressed in
    milliseconds.
    """
    figure, axes = plt.subplots()
    (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    axes.set_ylim(-2.0, 2.0)
    try:

        def update(frame: int) -> tuple[Artist, ...]:
            """Draw visibly different controlled frames.

            Parameters
            ----------
            frame : int
                Zero-based frame index selected from the three controlled frames.

            Returns
            -------
            tuple[Artist, ...]
                Updated line artist tuple consumed by the animation controller.

            Notes
            -----
            Indices zero through two set the first ordinate to -1, zero, and one, producing distinct
            encoded images.
            """
            line.set_ydata([float(frame - 1), 0.0])
            return (line,)

        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(
                frames_per_second=fps, slider=SliderOptions(enabled=False)
            ),
        )
        controller.set_frame(1)
        output = controller.save(tmp_path / "timed.gif", writer=PillowWriter(fps=17))
        with Image.open(output) as media:
            assert media.n_frames == 3
            for frame in range(media.n_frames):
                media.seek(frame)
                assert media.info["duration"] == duration_ms
        assert controller.current_frame == 1
    finally:
        plt.close(figure)


def test_failed_animation_preserves_existing_destination(tmp_path: Path) -> None:
    """A real update failure cannot publish a partial animation.

    Regression: Failed animation export must not overwrite a completed destination or change the
    selected frame.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's media files; pytest owns its cleanup.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Export first writes a temporary file. It replaces the destination only after every frame
    completes.
    """
    figure, axes = plt.subplots()
    (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    should_fail = False
    try:

        def update(frame: int) -> tuple[Artist, ...]:
            """Raise a drawing error after the first saved frame.

            Parameters
            ----------
            frame : int
                Zero-based frame index selected from the three controlled frames.

            Returns
            -------
            tuple[Artist, ...]
                Updated line artist tuple consumed by the animation controller.

            Notes
            -----
            The captured failure switch raises at frame one during export, after an earlier frame
            was already drawn.
            """
            if should_fail and frame == 1:
                raise RuntimeError("fixture_frame_failure")
            line.set_ydata([float(frame), 0.0])
            return (line,)

        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(slider=SliderOptions(enabled=False)),
        )
        controller.set_frame(0)
        output = tmp_path / "preserved.gif"
        output.write_bytes(b"previous-completed-animation")
        should_fail = True
        with pytest.raises(RuntimeError, match="fixture_frame_failure"):
            controller.save(output)
        assert output.read_bytes() == b"previous-completed-animation"
        assert controller.current_frame == 0
    finally:
        plt.close(figure)


def test_animation_drawing_and_saving_preserve_selected_frame(tmp_path: Path) -> None:
    """Draw and Graphics Interchange Format (GIF) export keep the public controller, slider and
    artist in sync.

    Regression: Drawing and export must not desynchronize the controller, slider, and plotted frame.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's media files; pytest owns its cleanup.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The public frame number, slider value, and artist coordinates represent one selected
    animation state.
    """
    figure, axis = plt.subplots()
    line = axis.plot([], [])[0]
    axis.set_xlim(0.0, 2.0)
    axis.set_ylim(0.0, 2.0)

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the requested frame as an observable coordinate.

        Parameters
        ----------
        frame : int
            Zero-based frame index selected from the three controlled frames.

        Returns
        -------
        tuple[Artist, ...]
            Updated line artist tuple consumed by the animation controller.

        Notes
        -----
        Each index zero through two becomes both plotted coordinates; artist data directly
        identifies the current controller state.
        """
        line.set_data([frame], [frame])
        return (line,)

    controller = plot_create_gif_video_slider(
        figure, 3, update, animation_options=AnimationOptions(frames_per_second=2.0)
    )
    figure.canvas.draw()
    assert controller.current_frame == 2
    np.testing.assert_allclose(line.get_xdata(), [2.0], atol=1e-12)
    controller.set_frame(0)
    controller.save(tmp_path / "frames.gif")
    assert controller.current_frame == 0
    assert controller.slider is not None
    assert controller.slider.val == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(line.get_xdata(), [0.0], atol=1e-12)


def test_animation_controller_scrubs_and_exports_individual_frames() -> None:
    """The animation controller synchronizes frames and writes frame snapshots.

    Regression: Scrubbing must draw the requested data and export distinct valid still frames.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each snapshot is a Portable Network Graphics (PNG) file.

    Frame k contains coordinates zero through k; different selected data must produce
    different saved image pixels.
    """

    figure, axis = plt.subplots()
    (line,) = axis.plot([], [])

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw coordinates zero through the requested frame index.

        Parameters
        ----------
        frame : int
            Zero-based frame index selected from the three controlled frames.

        Returns
        -------
        tuple[Artist, ...]
            Updated line artist tuple consumed by the animation controller.

        Notes
        -----
        Different frame indices change the retained line data and therefore the exported image.
        """
        line.set_data(np.arange(frame + 1), np.arange(frame + 1))
        return (line,)

    with TemporaryDirectory() as folder:
        controller = plot_create_gif_video_slider(
            figure, 3, update, animation_options=AnimationOptions(individual_frames_path=folder)
        )
        controller.set_frame(2)
        assert controller.current_frame == 2
        assert_allclose(line.get_xdata(), [0.0, 1.0, 2.0], atol=1e-12)
        assert_allclose(line.get_ydata(), [0.0, 1.0, 2.0], atol=1e-12)
        controller.set_frame(0)
        assert_allclose(line.get_xdata(), [0.0], atol=1e-12)
        assert_allclose(line.get_ydata(), [0.0], atol=1e-12)
        paths = sorted(Path(folder).glob("frame_*.png"))
        assert len(paths) == 3
        pixels = []
        for path in paths:
            with Image.open(path) as image:
                image.load()
                assert image.width > 1
                assert image.height > 1
                pixels.append(np.array(image))
        assert not np.array_equal(pixels[0], pixels[-1])
        controller.figure.canvas.draw()


def test_common_animator_controls_frames_slider_geometry_and_exports() -> None:
    """Selected frames export and the slider initializes at the final frame.

    Regression: Common animation controls must retain slider geometry, selected filenames, and
    export frames.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Selected frame indices determine which stills are saved; the slider starts at the final
    frame by default.
    """

    figure = Figure()
    axis = figure.subplots()
    (line,) = axis.plot([], [])

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the integer coordinates through the requested frame and their squares.

        Parameters
        ----------
        frame : int
            Zero-based frame index selected from the three controlled frames.

        Returns
        -------
        tuple[Artist, ...]
            Updated line artist tuple consumed by the animation controller.

        Notes
        -----
        The controlled parabola gives distinct frame images for selected still-frame export.
        """
        line.set_data(np.arange(frame + 1), np.arange(frame + 1) ** 2)
        return (line,)

    with TemporaryDirectory() as folder:
        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(
                slider=SliderOptions(left=0.2, bottom=0.02, width=0.6, height=0.05),
                individual_frames_path=folder,
                selected_frames=(0, 2),
                frame_filename="iteration_{frame:02d}.png",
                frame_save_options={"facecolor": "white"},
                dpi=72,
            ),
            figure_size_inches=(6.0, 4.0),
        )
        assert controller.current_frame == 2
        assert controller.export_frames == (0, 2)
        assert controller.slider is not None
        np.testing.assert_allclose(
            controller.slider.ax.get_position().bounds, [0.2, 0.02, 0.6, 0.05]
        )
        assert controller.slider.val == pytest.approx(2.0, abs=1e-12)
        assert sorted(path.name for path in Path(folder).glob("*.png")) == [
            "iteration_00.png",
            "iteration_02.png",
        ]
        np.testing.assert_allclose(figure.get_size_inches(), [6.0, 4.0])
        assert "<script" in controller.animation.to_jshtml()


def test_pause_between_frames_paces_only_interactive_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frame pause applies to slider changes and explicit steps, not to playback or exports.

    Regression: Timer playback, still-image export, and animation export must not wait
    ``1 / frames_per_second`` seconds per frame when ``pause_between_frames`` is true, and
    interactive steps must keep that wait.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's media files; pytest owns its cleanup.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture that replaces the wait function of the animation module and restores it
        after the test.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A recorder replaces the wait, so the test counts the requested waits and does not measure
    elapsed time. At 4 frames per second, each interactive pause requests 0.25 s.
    The noninteractive Agg canvas has a timer that never fires by itself. The test calls the
    timer callbacks of the animation, which is what a running timer does at each tick.
    """
    waits: list[float] = []
    monkeypatch.setattr(animation_module, "sleep", waits.append)
    figure, axis = plt.subplots()
    (line,) = axis.plot([], [])

    def update(frame: int) -> tuple[Artist, ...]:
        """Draw the requested frame as an observable coordinate.

        Parameters
        ----------
        frame : int
            Zero-based frame index selected from the three controlled frames.

        Returns
        -------
        tuple[Artist, ...]
            Updated line artist tuple consumed by the animation controller.
        """
        line.set_data([frame], [frame])
        return (line,)

    frames_folder = tmp_path / "frames"
    controller = plot_create_gif_video_slider(
        figure,
        3,
        update,
        animation_options=AnimationOptions(
            frames_per_second=4.0,
            pause_between_frames=True,
            individual_frames_path=frames_folder,
        ),
    )
    assert len(list(frames_folder.glob("frame_*.png"))) == 3
    assert waits == []
    assert controller.animation.event_source is not None
    for expected_frame in range(3):
        for callback, arguments, keywords in controller.animation.event_source.callbacks:
            callback(*arguments, **keywords)
        assert controller.current_frame == expected_frame
    assert waits == []
    controller.save(tmp_path / "frames.gif")
    assert waits == []
    controller.set_frame(1)
    assert waits == [pytest.approx(0.25)]
    assert controller.slider is not None
    controller.slider.set_val(0)
    assert controller.current_frame == 0
    assert waits == [pytest.approx(0.25), pytest.approx(0.25)]


def test_native_frame_dpi_override_has_one_effective_value(tmp_path: Path) -> None:
    """Matplotlib still-frame dots per inch (DPI) overrides the typed default without duplicate
    keywords.

    Regression: Native still-frame DPI overrides must not create duplicate keywords or wrong image
    dimensions.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's media files; pytest owns its cleanup.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A two-by-one-inch figure at 72 dots per inch produces a 144-by-72-pixel image.
    """
    figure, axis = plt.subplots(figsize=(2, 1))
    (line,) = axis.plot([0, 1], [0, 1])
    plot_create_gif_video_slider(
        figure,
        1,
        lambda frame: [line],
        animation_options=AnimationOptions(
            individual_frames_path=tmp_path, dpi=100, frame_save_options={"dpi": 72}
        ),
    )
    with Image.open(tmp_path / "frame_0000.png") as saved:
        assert saved.size == (144, 72)
        np.testing.assert_allclose(saved.info["dpi"], [72.0, 72.0], atol=0.05)


def test_plot_options_own_nested_configuration_and_survive_pickle() -> None:
    """External mapping mutations cannot modify frozen render configuration.

    Regression: Plot option snapshots must not share mutable nested configuration with callers.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Frozen nested containers preserve rendering settings through caller mutation and pickle
    restoration.
    """
    mapping = {"dashes": [1, 2], "array": np.array([3.0])}
    options = PlotOptions(line_options=mapping)
    mapping["dashes"][0] = 5
    mapping["array"][0] = 6
    restored = pickle.loads(pickle.dumps(options))
    assert restored.line_options["dashes"] == (1, 2)
    np.testing.assert_allclose(restored.line_options["array"], [3.0], atol=1e-12)
    assert options == restored


@pytest.mark.parametrize(
    ("factory", "keywords", "error", "token"),
    [
        (SliderOptions, {"left": 0.8, "width": 0.4}, ValueError, "fit"),
        (SliderOptions, {"initial_frame": "middle"}, TypeError, "initial_frame"),
        (AnimationOptions, {"frame_filename": "frame.png"}, ValueError, "replacement"),
        (PlotOptions, {"show_grid": "sometimes"}, ValueError, "show_grid"),
    ],
)
def test_plot_option_records_reject_invalid_policies(
    factory: Callable[..., SliderOptions | AnimationOptions | PlotOptions],
    keywords: dict[str, str | float],
    error: type[Exception],
    token: str,
) -> None:
    """Slider geometry, frame selection, frame names, and grid policies have explicit domains.

    Regression: Invalid slider geometry, filename templates, and grid policies must fail validation.

    Parameters
    ----------
    factory : Callable[..., SliderOptions | AnimationOptions | PlotOptions]
        Options-record constructor exercised by this case.
    keywords : dict[str, str | float]
        Intentionally invalid constructor keyword values supplied by the parametrization.
    error : type[Exception]
        Expected exception class for the invalid options record.
    token : str
        Expected diagnostic substring or regular expression identifying the invalid control.
        Cases: ``'fit'``, ``'initial_frame'``, ``'replacement'``, ``'show_grid'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A slider rectangle must fit its figure; frame filenames need a frame replacement field;
    grid policies use a finite supported set.
    """
    with pytest.raises(error, match=token):
        factory(**keywords)
