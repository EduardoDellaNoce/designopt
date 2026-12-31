# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check animation frames, slider state, exported Graphics Interchange Format (GIF)
media, and plot option records.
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
from matplotlib.backend_bases import MouseButton, MouseEvent, TimerBase
from matplotlib.figure import Figure
from matplotlib.widgets import Button
from numpy.testing import assert_allclose
from PIL import Image

import designoptpy.point.plotting.animation as animation_module
from designoptpy.point.plotting import (
    AnimationOptions,
    PlotOptions,
    SliderOptions,
    plot_create_gif_video_slider,
    plot_session,
)


# Each encoded frame lasts 1000 / fps milliseconds.
@pytest.mark.parametrize(("fps", "duration_ms"), [(5.0, 200), (2.5, 400)])
def test_requested_fps_controls_gif_frame_duration(
    tmp_path: Path, fps: float, duration_ms: int
) -> None:
    """GIF export encodes the requested frame rate and restores the selected frame."""
    figure, axes = plt.subplots()
    (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    axes.set_ylim(-2.0, 2.0)
    try:

        def update(frame: int) -> tuple[Artist, ...]:
            """Set the first ordinate to frame - 1, so each frame encodes a distinct image."""
            line.set_ydata([float(frame - 1), 0.0])
            return (line,)

        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(
                frames_per_second=fps, slider=SliderOptions(enabled=False), dpi=40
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
    """A failed animation export keeps the completed destination file and the selected frame."""
    figure, axes = plt.subplots()
    (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    should_fail = False
    try:

        def update(frame: int) -> tuple[Artist, ...]:
            """Raise at frame 1 once the failure switch is on, after frame 0 was drawn."""
            if should_fail and frame == 1:
                raise RuntimeError("fixture_frame_failure")
            line.set_ydata([float(frame), 0.0])
            return (line,)

        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(slider=SliderOptions(enabled=False), dpi=40),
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
    """Drawing and GIF export keep the controller frame, slider value, and artist in sync."""
    figure, axis = plt.subplots()
    line = axis.plot([], [])[0]
    axis.set_xlim(0.0, 2.0)
    axis.set_ylim(0.0, 2.0)

    def update(frame: int) -> tuple[Artist, ...]:
        """Plot the point (frame, frame), so the artist data shows the drawn frame."""
        line.set_data([frame], [frame])
        return (line,)

    controller = plot_create_gif_video_slider(
        figure, 3, update, animation_options=AnimationOptions(frames_per_second=2.0, dpi=40)
    )
    figure.canvas.draw()
    assert controller.current_frame == 0
    np.testing.assert_allclose(line.get_xdata(), [0.0], atol=1e-12)
    controller.set_frame(2)
    controller.save(tmp_path / "frames.gif")
    assert controller.current_frame == 2
    assert controller.slider is not None
    assert controller.slider.val == pytest.approx(2.0, abs=1e-12)
    np.testing.assert_allclose(line.get_xdata(), [2.0], atol=1e-12)


def test_animation_controller_scrubs_and_exports_individual_frames() -> None:
    """Scrubbing draws the requested frame, and still export writes distinct image files."""

    figure, axis = plt.subplots()
    (line,) = axis.plot([], [])

    def update(frame: int) -> tuple[Artist, ...]:
        """Plot the points 0 through frame, so each frame gives a distinct image."""
        line.set_data(np.arange(frame + 1), np.arange(frame + 1))
        return (line,)

    with TemporaryDirectory() as folder:
        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(individual_frames_path=folder, dpi=40),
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
        # Frame k plots points 0 through k, so the first and last stills differ.
        assert not np.array_equal(pixels[0], pixels[-1])


def test_common_animator_controls_frames_slider_geometry_and_exports() -> None:
    """Animation options set the slider geometry, the start frame, and the exported stills."""

    figure = Figure()
    axis = figure.subplots()
    (line,) = axis.plot([], [])

    def update(frame: int) -> tuple[Artist, ...]:
        """Plot the parabola through frame, so each frame gives a distinct image."""
        line.set_data(np.arange(frame + 1), np.arange(frame + 1) ** 2)
        return (line,)

    with TemporaryDirectory() as folder:
        controller = plot_create_gif_video_slider(
            figure,
            3,
            update,
            animation_options=AnimationOptions(
                slider=SliderOptions(
                    left=0.2, bottom=0.08, width=0.6, height=0.05, initial_frame=-1
                ),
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
        assert controller.previous_button is not None
        assert controller.previous_button.ax.get_position().x0 == pytest.approx(0.2)
        track = controller.slider.ax.get_position()
        assert 0.2 < track.x0 < track.x1 < 0.8
        assert track.y0 == pytest.approx(0.08)
        assert track.height == pytest.approx(0.05)
        assert controller.slider.val == pytest.approx(2.0, abs=1e-12)
        assert sorted(path.name for path in Path(folder).glob("*.png")) == [
            "iteration_00.png",
            "iteration_02.png",
        ]
        np.testing.assert_allclose(figure.get_size_inches(), [6.0, 4.0])
        assert "<script" in controller.animation.to_jshtml()


def _click(button: Button) -> None:
    """Click the center of a Matplotlib button."""
    canvas = button.ax.figure.canvas
    x, y = button.ax.transAxes.transform((0.5, 0.5))
    for name in ("motion_notify_event", "button_press_event", "button_release_event"):
        canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=MouseButton.LEFT))


def test_frame_controls_pause_step_and_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first draw and later redraws keep playback paused until the user presses Play."""
    figure, _ = plt.subplots(layout="constrained")
    timer = TimerBase()
    running = False

    def start() -> None:
        nonlocal running
        running = True

    def stop() -> None:
        nonlocal running
        running = False

    def tick() -> None:
        assert running
        for callback, arguments, keywords in timer.callbacks:
            callback(*arguments, **keywords)

    monkeypatch.setattr(timer, "start", start)
    monkeypatch.setattr(timer, "stop", stop)
    monkeypatch.setattr(figure.canvas, "new_timer", lambda **kwargs: timer)
    with plot_create_gif_video_slider(figure, 4, lambda frame: ()) as player:
        previous, play, following = player.previous_button, player.play_button, player.next_button
        assert previous is not None and play is not None and following is not None
        assert player.slider is not None
        figure.canvas.draw()
        assert not running and player.current_frame == 0
        _click(previous)
        assert player.current_frame == 0
        _click(play)
        tick()
        _click(play)
        assert not running and player.current_frame == 1
        _click(following)
        assert not running and player.current_frame == 2
        _click(play)
        _click(previous)
        assert not running and player.current_frame == 1
        _click(play)
        player.slider.set_val(2)
        assert not running and player.current_frame == 2
        _click(play)
        tick()
        assert not running and player.current_frame == 3 and player.slider.val == 3
        _click(following)
        assert player.current_frame == 3
        _click(play)
        assert player.current_frame == 0
        tick()
        assert player.current_frame == 1


def test_pause_between_frames_paces_only_interactive_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frame pause applies to slider changes and explicit steps, not to playback or export."""
    waits: list[float] = []
    # A recorder replaces the wait, so the test counts requested waits instead of timing.
    monkeypatch.setattr(animation_module, "sleep", waits.append)
    figure, axis = plt.subplots()
    (line,) = axis.plot([], [])

    def update(frame: int) -> tuple[Artist, ...]:
        """Plot the point (frame, frame) for the requested frame."""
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
            dpi=40,
        ),
    )
    assert len(list(frames_folder.glob("frame_*.png"))) == 3
    assert waits == []
    assert controller.animation.event_source is not None
    # The Agg canvas timer never fires by itself. Calling its callbacks is one timer
    # tick, as a running timer does.
    assert controller.play_button is not None
    _click(controller.play_button)
    for expected_frame in (1, 2):
        for callback, arguments, keywords in controller.animation.event_source.callbacks:
            callback(*arguments, **keywords)
        assert controller.current_frame == expected_frame
    assert waits == []
    controller.save(tmp_path / "frames.gif")
    assert waits == []
    controller.set_frame(1)
    # At 4 frames per second, each interactive pause requests 0.25 s.
    assert waits == [pytest.approx(0.25)]
    assert controller.slider is not None
    controller.slider.set_val(0)
    assert controller.current_frame == 0
    assert waits == [pytest.approx(0.25), pytest.approx(0.25)]


def test_default_frame_resolution_keeps_the_shorter_side_in_range(tmp_path: Path) -> None:
    """Without a DPI, a saved frame has a shorter side of 600 to 1000 pixels."""
    figure, axis = plt.subplots(figsize=(3.4, 2.1))
    (line,) = axis.plot([0, 1], [0, 1])
    plot_create_gif_video_slider(
        figure,
        1,
        lambda frame: [line],
        animation_options=AnimationOptions(individual_frames_path=tmp_path),
    )
    plt.close(figure)
    with Image.open(tmp_path / "frame_0000.png") as saved:
        assert 600 <= min(saved.size) <= 1000


def test_native_frame_dpi_override_has_one_effective_value(tmp_path: Path) -> None:
    """A native still-frame dots per inch (DPI) save option overrides the typed DPI once."""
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
        # A 2-by-1-inch figure at 72 DPI gives a 144-by-72-pixel image.
        assert saved.size == (144, 72)
        np.testing.assert_allclose(saved.info["dpi"], [72.0, 72.0], atol=0.05)


def test_plot_options_own_nested_configuration_and_survive_pickle() -> None:
    """Plot options keep frozen nested settings through caller mutation and pickle."""
    mapping = {"dashes": [1, 2], "array": np.array([3.0])}
    options = PlotOptions(line_options=mapping)
    mapping["dashes"][0] = 5
    mapping["array"][0] = 6
    restored = pickle.loads(pickle.dumps(options))
    assert restored.line_options["dashes"] == [1, 2]
    np.testing.assert_allclose(restored.line_options["array"], [3.0], atol=1e-12)
    assert options == restored


@pytest.mark.parametrize(
    ("factory", "keywords", "error", "token"),
    [
        # A slider from 0.8 to 1.2 ends outside the figure.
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
    """Invalid slider geometry, initial frame, frame filename, and grid policy raise errors."""
    with pytest.raises(error, match=token):
        factory(**keywords)


def test_save_only_session_leaves_existing_windows_open(tmp_path: Path) -> None:
    """Export figures without window numbers and leave existing windows open."""
    existing = plt.figure()
    try:
        before = set(plt.get_fignums())
        with plot_session(tmp_path, show=False) as record:
            record("standalone", Figure())
            record("managed", plt.figure())
            assert set(plt.get_fignums()) == before
        assert (tmp_path / "standalone.png").is_file()
        assert (tmp_path / "managed.png").is_file()
        assert set(plt.get_fignums()) == before
    finally:
        plt.close(existing)
