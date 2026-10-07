"""Create frame sliders and export optimization animations or individual images.

One callback updates the artists for each frame. The controller synchronizes playback and slider
selection.
Exports use Matplotlib writers and restore the selected frame after saving.

An artist is a drawable Matplotlib object, such as a line or marker collection.
A writer converts animation frames into an output file.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import AbstractMovieWriter, FuncAnimation
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.widgets import Slider

from designopt.point.problem import _as_real_scalar

from .base import (
    AnimationController,
    AnimationOptions,
    SliderOptions,
    _close_new_figures_on_error,
    _PlotWork,
    _preflight_plot,
)


@_close_new_figures_on_error
def plot_create_gif_video_slider(
    figure: Figure,
    frame_count: int,
    update_plot_function: Callable[[int], Sequence[Artist]],
    *,
    frames_per_second: float | None = None,
    interactive_slider: bool | None = None,
    save_path: str | Path | None = None,
    save_individual_frames: str | Path | None = None,
    dpi: int | None = None,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    selected_frames: Sequence[int] | None = None,
    frame_filename: str | None = None,
    frame_save_options: Mapping[str, object] | None = None,
    writer: str | AbstractMovieWriter | None = None,
    writer_options: Mapping[str, object] | None = None,
    pause_between_frames: bool | None = None,
    figure_size_inches: tuple[float, float] | None = None,
) -> AnimationController:
    """Create an animation and configure its slider and exports.

    Artists are drawable Matplotlib objects, such as lines and markers.
    The controller invokes a supplied function to update each frame; this function is a callback.
    It returns an ordered collection, such as a list or tuple, of drawable objects.
    A writer encodes frames into an animation file.
    Option mappings pair names with values, as dictionaries do.

    Parameters
    ----------
    figure : Figure
        Matplotlib figure containing the rendered artists.
    frame_count : int
        Positive number of zero-based (first index is 0) frames accepted by the update callback.
    update_plot_function : Callable[[int], Sequence[Artist]]
        Callback that updates and returns artists for one frame index.
    frames_per_second : float | None
        Positive output animation frame rate.
    interactive_slider : bool | None
        Override enabling or suppressing the interactive frame slider.
    save_path : str | Path | None
        Destination path for an exported animation.
    save_individual_frames : str | Path | None
        Override for the directory receiving selected still frames.
    dpi : int | None
        Output resolution in dots per inch.
    animation_options : AnimationOptions | None
        Frame rate, export, dots-per-inch resolution, writer, and pause settings.
    slider_options : SliderOptions | None
        Typed slider visibility, placement, label and initial frame.
    selected_frames : Sequence[int] | None
        Override selecting zero-based frames for still-image export.
    frame_filename : str | None
        Filename format used for exported still frames.
    frame_save_options : Mapping[str, object] | None
        Dictionary-like named options forwarded to :meth:`Figure.savefig` for stills.
    writer : str | AbstractMovieWriter | None
        Matplotlib animation writer name or writer instance.
    writer_options : Mapping[str, object] | None
        Dictionary-like additional options passed to the animation writer.
    pause_between_frames : bool | None
        Optional delay between interactively displayed frames.
    figure_size_inches : tuple[float, float] | None
        Positive ``(width, height)`` override applied before animation creation.

    Returns
    -------
    AnimationController
        Controller containing the ``FuncAnimation``, optional slider, synchronized
        frame callback, export policy, and current frame.

    Notes
    -----
    The update callback supplies the artists for each zero-based frame index.
    Playback and slider changes call the same controller method.
    Explicit keyword values override the corresponding option-record fields.
    The slider starts at the last frame unless its initial-frame option selects another frame.
    A single-frame animation has no slider widget.
    Resource limits are checked before updates and exports.
    Individual image export restores the initial frame. Animation export restores the current frame.
    """

    if isinstance(frame_count, bool) or not isinstance(frame_count, (int, np.integer)):
        raise TypeError("frame_count must be an integer.")
    if frame_count < 1:
        raise ValueError("frame_count must be positive.")
    configuration = animation_options or AnimationOptions()
    if frames_per_second is not None:
        configuration = replace(configuration, frames_per_second=frames_per_second)
    if save_path is not None:
        configuration = replace(configuration, save_path=save_path)
    if save_individual_frames is not None:
        configuration = replace(configuration, individual_frames_path=save_individual_frames)
    if dpi is not None:
        configuration = replace(configuration, dpi=dpi)
    if selected_frames is not None:
        configuration = replace(configuration, selected_frames=tuple(selected_frames))
    if frame_filename is not None:
        configuration = replace(configuration, frame_filename=frame_filename)
    if frame_save_options is not None:
        configuration = replace(configuration, frame_save_options=frame_save_options)
    if writer is not None:
        configuration = replace(configuration, writer=writer)
    if writer_options is not None:
        configuration = replace(configuration, writer_options=writer_options)
    if pause_between_frames is not None:
        configuration = replace(configuration, pause_between_frames=pause_between_frames)

    slider_configuration = slider_options or configuration.slider
    if interactive_slider is not None:
        slider_configuration = replace(slider_configuration, enabled=interactive_slider)
    export_frames = (
        tuple(range(frame_count))
        if configuration.selected_frames is None
        else tuple(int(frame) for frame in configuration.selected_frames)
    )
    if not export_frames:
        raise ValueError("selected_frames must not be empty.")
    if len(set(export_frames)) != len(export_frames):
        raise ValueError("selected_frames must not contain duplicates.")
    if any(frame < 0 or frame >= frame_count for frame in export_frames):
        raise IndexError("selected_frames contains a frame outside the animation range.")
    if figure_size_inches is not None:
        size = np.asarray(figure_size_inches, dtype=np.float64).reshape(-1)
        if size.size != 2 or np.any(~np.isfinite(size)) or np.any(size <= 0.0):
            raise ValueError("figure_size_inches must contain two finite positive values.")
        figure.set_size_inches((float(size[0]), float(size[1])))

    policy = configuration.resource_policy
    _preflight_plot(_PlotWork(samples=int(frame_count)), policy, operation="animation frames")
    if configuration.individual_frames_path is not None or configuration.save_path is not None:
        size = figure.get_size_inches()
        effective_dpi = float(configuration.dpi) if configuration.save_path is not None else 0.0
        if configuration.individual_frames_path is not None:
            native_dpi = (configuration.frame_save_options or {}).get("dpi", configuration.dpi)
            if native_dpi is None:
                native_dpi = plt.rcParams["savefig.dpi"]
            if isinstance(native_dpi, str) and native_dpi == "figure":
                native_dpi = figure.dpi
            frame_dpi = _as_real_scalar(native_dpi, name="frame_save_options dpi")
            if not np.isfinite(frame_dpi) or frame_dpi <= 0.0:
                raise ValueError("frame_save_options dpi must be finite and positive or 'figure'")
            effective_dpi = max(effective_dpi, frame_dpi)
        pixels = int(np.ceil(size[0] * effective_dpi)) * int(np.ceil(size[1] * effective_dpi))
        _preflight_plot(
            _PlotWork(memory_bytes=pixels * int(frame_count) * 4),
            policy,
            operation="animation frame bytes",
        )

    interval = 1000.0 / configuration.frames_per_second
    slider: Slider | None = None
    if slider_configuration.enabled and frame_count > 1:
        figure.subplots_adjust(
            bottom=max(
                figure.subplotpars.bottom,
                slider_configuration.bottom + slider_configuration.height + 0.04,
            )
        )
        slider_axis = figure.add_axes(
            (
                slider_configuration.left,
                slider_configuration.bottom,
                slider_configuration.width,
                slider_configuration.height,
            )
        )
        initial_frame = _initial_animation_frame(slider_configuration.initial_frame, frame_count)
        slider = Slider(
            slider_axis,
            slider_configuration.label,
            0,
            frame_count - 1,
            valinit=initial_frame,
            valstep=1,
        )
    animation = FuncAnimation(
        figure,
        lambda frame: controller.set_frame(int(frame)),
        init_func=lambda: controller.set_frame(controller.current_frame),
        frames=range(frame_count),
        interval=interval,
        blit=False,
    )
    pause_seconds = (
        1.0 / configuration.frames_per_second if configuration.pause_between_frames else 0.0
    )
    controller = AnimationController(
        figure=figure,
        animation=animation,
        frame_count=frame_count,
        update=update_plot_function,
        slider=slider,
        export_frames=export_frames,
        pause_seconds=pause_seconds,
        configuration=configuration,
    )
    if slider is not None:
        slider.on_changed(lambda value: controller.set_frame(round(value)))
    initial_frame = _initial_animation_frame(slider_configuration.initial_frame, frame_count)
    controller.set_frame(initial_frame)
    if configuration.individual_frames_path is not None:
        folder = Path(configuration.individual_frames_path)
        folder.mkdir(parents=True, exist_ok=True)
        for frame in export_frames:
            controller.set_frame(frame)
            filename = configuration.frame_filename.format(frame=frame)
            figure.savefig(
                folder / filename,
                **cast(
                    dict[str, Any],
                    {"dpi": configuration.dpi, **dict(configuration.frame_save_options or {})},
                ),
            )
        controller.set_frame(initial_frame)
    if configuration.save_path is not None:
        controller.save(
            configuration.save_path,
            frames_per_second=configuration.frames_per_second,
            dpi=configuration.dpi,
            writer=configuration.writer,
            writer_options=configuration.writer_options,
        )
    return controller


def _initial_animation_frame(
    initial_frame: Literal["first", "last"] | int,
    frame_count: int,
) -> int:
    """Resolve and validate the first frame shown by an animation.

    The strings select the first or last index. Negative integer indices count backward from the
    frame count.
    An index outside the available frame range raises ``IndexError``.
    """
    if initial_frame == "first":
        return 0
    if initial_frame == "last":
        return frame_count - 1
    resolved = int(initial_frame)
    if resolved < 0:
        resolved += frame_count
    if resolved < 0 or resolved >= frame_count:
        raise IndexError("slider initial_frame is outside the animation range.")
    return resolved
