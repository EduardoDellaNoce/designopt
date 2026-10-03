"""Check saved animation timing and destination-file protection.

Read Graphics Interchange Format (GIF) metadata to verify the requested playback rate.
A controlled frame-update failure checks that temporary exports cannot replace a completed
destination.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.animation import PillowWriter
from PIL import Image

from designopt.point.plotting.animation import plot_create_gif_video_slider


@pytest.mark.parametrize(("fps", "duration_ms"), [(5.0, 200), (2.5, 400)])
def test_requested_fps_controls_gif_frame_duration(
    tmp_path: Path, fps: float, duration_ms: int
) -> None:
    """Read the saved media metadata rather than the controller configuration.

    The encoded frame duration is the reciprocal of the requested frame rate, expressed in
    milliseconds.
    """
    figure, axes = plt.subplots()
    (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    axes.set_ylim(-2.0, 2.0)
    try:

        def update(frame: int) -> tuple:
            """Draw visibly different controlled frames."""
            line.set_ydata([float(frame - 1), 0.0])
            return (line,)

        controller = plot_create_gif_video_slider(
            figure, 3, update, interactive_slider=False, frames_per_second=fps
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

    Export first writes a temporary file. It replaces the destination only after every frame
    completes.
    """
    figure, axes = plt.subplots()
    (line,) = axes.plot([0.0, 1.0], [0.0, 1.0])
    should_fail = False
    try:

        def update(frame: int) -> tuple:
            """Raise a drawing error after the first saved frame."""
            if should_fail and frame == 1:
                raise RuntimeError("fixture_frame_failure")
            line.set_ydata([float(frame), 0.0])
            return (line,)

        controller = plot_create_gif_video_slider(figure, 3, update, interactive_slider=False)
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
