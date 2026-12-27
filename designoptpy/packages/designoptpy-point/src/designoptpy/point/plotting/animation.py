# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Animate recorded optimization frames with a slider, and export images or an animation file.

A plot builds its figure once and supplies one update callback. The callback draws a selected
frame and returns the changed Matplotlib artists (see :mod:`designoptpy.point.plotting.base`).
:func:`plot_create_gif_video_slider` wraps the callback in an :class:`AnimationController`, which
uses it for timer playback, slider changes, and exports. A writer is the Matplotlib object that
encodes frames into an animation file.

Every frame updates the artists, but only an interactive step requests a redraw of the canvas.
Playback and exports skip the request, because Matplotlib or ``savefig`` renders the frame next.
On a noninteractive canvas, such as Agg, a request renders the whole figure at once, so an export
with requests would render each frame twice.

A constrained layout is computed once, for the initial frame, and then frozen: the layout engine
of the figure becomes ``"none"``. The panels then keep one rectangle in every frame, while tick
labels and titles change. A later window resize does not lay the panels out again.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Any, Self, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import AbstractMovieWriter, FuncAnimation, writers
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.text import Text
from matplotlib.widgets import Slider

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.io.outputs import rename_staged, staged_output_files
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import NEUTRAL_COLOR, PHASE_COLOR, raster_dpi, text_size
from designoptpy.point.problem import _as_real_scalar

from .base import PlotResult, _close_new_figures_on_error, _savefig_keywords, _sync_legend_entries

FADED_NOTE = "faded legend entries: not drawn in this frame"
"""Note below the slider while a frame has faded legend entries."""

FADED_NOTE_GID = "animation-faded-note"
"""Identifier of the faded-entry note in the slider axes."""


@dataclass(frozen=True, slots=True)
class SliderOptions:
    """Geometry and initial frame of the frame slider.

    The geometry uses fractions of the figure width and height, so the slider placement does not
    depend on the image resolution.

    Attributes
    ----------
    enabled : bool, default=True
        True adds a slider when the animation has more than one frame.
    left : float, default=0.1
        Left edge of the slider rectangle, as a fraction of the figure width, in [0, 1].
    bottom : float, default=0.07
        Bottom edge of the slider rectangle, as a fraction of the figure height, in [0, 1].
    width : float, default=0.8
        Width of the slider rectangle, as a fraction of the figure width, positive. The rectangle
        lies inside the figure.
    height : float, default=0.04
        Height of the slider rectangle, as a fraction of the figure height, positive. The
        rectangle lies inside the figure.
    label : str, default="frame"
        Text left of the slider. The text right of the slider counts the shown frame from one, as
        ``"18 / 36"``, so it matches a title that names the eighteenth iteration or trial.
    initial_frame : int, default=-1
        Zero-based index of the frame shown first. A negative index counts from the end, so -1
        is the last frame.

    Raises
    ------
    TypeError
        ``enabled`` is not a Boolean, ``label`` is not text, or ``initial_frame`` is not an
        integer.
    ValueError
        The rectangle breaks its rules.
    """

    enabled: bool = True
    left: float = 0.1
    bottom: float = 0.07
    width: float = 0.8
    height: float = 0.04
    label: str = "frame"
    initial_frame: int = -1

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean.")
        for name in ("left", "bottom", "width", "height"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"slider {name} must be finite and lie in [0, 1].")
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("slider width and height must be positive.")
        if self.left + self.width > 1.0 or self.bottom + self.height > 1.0:
            raise ValueError("slider geometry must fit inside the figure.")
        if not isinstance(self.label, str):
            raise TypeError("slider label must be text.")
        if not isinstance(self.initial_frame, (int, np.integer)) or isinstance(
            self.initial_frame, (bool, np.bool_)
        ):
            raise TypeError("initial_frame must be an integer.")


@dataclass(frozen=True, slots=True, eq=False)
class AnimationOptions(ImmutableArrayRecord):
    """Playback, slider, frame-export, and animation-export options.

    Ordinary option containers are copied into read-only storage. A writer instance stays shared,
    because Matplotlib changes its state during an export.

    Attributes
    ----------
    frames_per_second : float, default=5.0
        Playback rate, finite and positive. It is also the default rate of
        :meth:`AnimationController.save`.
    slider : SliderOptions, default=SliderOptions()
        Frame slider.
    save_path : str | Path | None, default=None
        Destination of a Graphics Interchange Format (GIF) or video file of all frames. None
        saves no animation file.
    individual_frames_path : str | Path | None, default=None
        Folder for one image per selected frame. None exports no images. Existing images with the
        same names are replaced as one set: a failed export keeps every previous image.
    selected_frames : tuple[int, ...] | None, default=None
        Zero-based indices of the frames to export as images, distinct and inside the animation.
        None selects every frame. The animation file always holds every frame.
    frame_filename : str, default="frame_{frame:04d}.png"
        File name template of the images, with a ``{frame...}`` replacement field.
    frame_save_options : Mapping[str, object] | None, default=None
        Options for ``Figure.savefig`` of the images. A ``"dpi"`` entry replaces ``dpi``; it must
        be ``"figure"`` or finite and positive. Matplotlib objects inside stay shared.
    writer : str | AbstractMovieWriter | None, default=None
        Matplotlib writer name or instance. None uses Pillow for a ``.gif`` path and the
        Matplotlib default writer otherwise.
    writer_options : Mapping[str, object] | None, default=None
        Options for constructing the writer. They need a writer name, or no writer and a
        ``.gif`` path, which selects Pillow; otherwise the export raises ``ValueError``.
    dpi : int | None, default=None
        Output resolution in dots per inch, a positive integer, used exactly. None uses
        :func:`~designoptpy.core.plotting.style.raster_dpi` of the figure size, so the shorter
        side of each image has 600 to 1000 pixels.
    pause_between_frames : bool, default=False
        True makes :meth:`AnimationController.set_frame` wait ``1 / frames_per_second`` seconds
        after its redraw request. This paces interactive steps: slider changes and explicit
        ``set_frame`` calls. Timer playback and exports never pause, because the timer interval
        already paces playback.

    Raises
    ------
    TypeError
        ``dpi`` or an entry of ``selected_frames`` is not an integer, ``pause_between_frames`` is
        not a Boolean, or an options field is not a mapping.
    ValueError
        ``frames_per_second`` is not finite and positive, ``dpi`` is below one, or
        ``frame_filename`` has no ``{frame...}`` field.
    """

    frames_per_second: float = 5.0
    slider: SliderOptions = SliderOptions()
    save_path: str | Path | None = None
    individual_frames_path: str | Path | None = None
    selected_frames: tuple[int, ...] | None = None
    frame_filename: str = "frame_{frame:04d}.png"
    frame_save_options: Mapping[str, object] | None = None
    writer: str | AbstractMovieWriter | None = field(default=None, metadata={"immutable": "opaque"})
    writer_options: Mapping[str, object] | None = None
    dpi: int | None = None
    pause_between_frames: bool = False

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class docstring states the rules."""
        rate = float(self.frames_per_second)
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("frames_per_second must be finite and positive.")
        if self.dpi is not None:
            if isinstance(self.dpi, bool) or not isinstance(self.dpi, (int, np.integer)):
                raise TypeError("dpi must be an integer or None.")
            if self.dpi < 1:
                raise ValueError("dpi must be positive.")
        if not isinstance(self.pause_between_frames, bool):
            raise TypeError("pause_between_frames must be a boolean.")
        if "{frame" not in self.frame_filename:
            raise ValueError("frame_filename must contain a '{frame...}' replacement field.")
        for name in ("frame_save_options", "writer_options"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping when supplied.")
        if self.selected_frames is not None:
            for frame in self.selected_frames:
                if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
                    raise TypeError("selected_frames must contain integers.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(slots=True)
class AnimationController:
    """Matplotlib animation with an optional frame slider and exports.

    The figure keeps its controller alive. Moving the slider pauses playback.
    Closing the controller stops the timer and closes the figure. A ``with`` block
    closes it on exit, also after an error.

    Attributes
    ----------
    figure : Figure
        Figure that holds the animated axes.
    animation : FuncAnimation
        Matplotlib animation that drives playback.
    frame_count : int
        Number of frames.
    update : Callable[[int], Sequence[Artist]]
        Callback that draws a zero-based frame and returns the changed artists.
    slider : Slider | None
        Slider synchronized with the shown frame, or None.
    current_frame : int
        Zero-based index of the shown frame.
    export_frames : tuple[int, ...]
        Zero-based indices of the frames exported as images.
    pause_seconds : float
        Wait of :meth:`set_frame` after its redraw request, in seconds.
    configuration : AnimationOptions
        Options whose rate, resolution, and writer :meth:`save` uses by default.
    footer_y : float | None
        Height in figure fractions at which every frame draws the footer label
        (``Figure.supxlabel``) above the slider, or None to leave the label where its figure
        puts it.
    """

    figure: Figure
    animation: FuncAnimation
    frame_count: int
    update: Callable[[int], Sequence[Artist]]
    slider: Slider | None = None
    current_frame: int = 0
    export_frames: tuple[int, ...] = ()
    pause_seconds: float = 0.0
    configuration: AnimationOptions = field(default_factory=AnimationOptions)
    footer_y: float | None = None

    def resolution(self) -> int:
        """Return the export resolution in dots per inch.

        It is the configured ``dpi``, else
        :func:`~designoptpy.core.plotting.style.raster_dpi` of the current figure size.
        """
        if self.configuration.dpi is not None:
            return int(self.configuration.dpi)
        width, height = self.figure.get_size_inches()
        return raster_dpi(float(width), float(height))

    def close(self) -> None:
        """Stop playback and close the figure of this controller."""
        if self.animation.event_source is not None:
            cast(Callable[[], None], self.animation.event_source.stop)()
        plt.close(self.figure)

    def __enter__(self) -> Self:
        """Return this controller; the ``with`` block closes it on exit."""
        return self

    def __exit__(self, *_exception: object) -> None:
        """Close this controller, also after an error; the exception propagates."""
        self.close()

    def _show_frame(self, frame: int) -> tuple[Artist, ...]:
        """Show one frame without a redraw request, and synchronize the slider.

        The update callback draws the frame. Legend entries of artists without data in this frame,
        for example the final design before the last frame, are faded in place. The note
        :data:`FADED_NOTE` below the slider explains them while there are any. The slider moves
        without calling its callback and without its own redraw request, and the text right of it
        shows the one-based frame number.

        Parameters
        ----------
        frame : int
            Zero-based frame index in ``[0, frame_count)``.

        Returns
        -------
        tuple[Artist, ...]
            Artists that the update callback returned.

        Raises
        ------
        TypeError
            ``frame`` is not an integer.
        IndexError
            ``frame`` is outside ``[0, frame_count)``.
        """

        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError("frame must be an integer.")
        if not 0 <= frame < self.frame_count:
            raise IndexError("frame is outside the animation range.")
        self.current_frame = int(frame)
        artists = tuple(self.update(self.current_frame))
        footer = _footer_label(self.figure)
        if self.footer_y is not None and footer is not None:
            # A frame that writes its footer again puts the label back at the figure bottom.
            footer.set_y(self.footer_y)
        # Legend entries of features that this frame does not show are faded, in place; a note
        # below the slider explains the faded entries while there are any.
        faded = _sync_legend_entries(self.figure, keep_slots=True)
        if self.slider is not None:
            for text in self.slider.ax.texts:
                if text.get_gid() == FADED_NOTE_GID:
                    text.set_text(FADED_NOTE if faded else "")
        if self.slider is not None and round(self.slider.val) != self.current_frame:
            previous_events = self.slider.eventson
            previous_drawing = self.slider.drawon
            self.slider.eventson = False
            self.slider.drawon = False
            try:
                self.slider.set_val(self.current_frame)
            finally:
                self.slider.eventson = previous_events
                self.slider.drawon = previous_drawing
        if self.slider is not None:
            # One-based, as the titles count iterations and trials.
            self.slider.valtext.set_text(f"{self.current_frame + 1} / {self.frame_count}")
        return artists

    def set_frame(self, frame: int) -> tuple[Artist, ...]:
        """Show one frame, request one redraw, and apply the interactive pause.

        The slider callback and explicit calls use this method.

        Parameters
        ----------
        frame : int
            Zero-based frame index in ``[0, frame_count)``. Negative indices are not accepted.

        Returns
        -------
        tuple[Artist, ...]
            Artists that the update callback returned.

        Raises
        ------
        TypeError
            ``frame`` is not an integer.
        IndexError
            ``frame`` is outside ``[0, frame_count)``.
        """

        artists = self._show_frame(frame)
        self.figure.canvas.draw_idle()
        if self.pause_seconds > 0.0:
            sleep(self.pause_seconds)
        return artists

    def save(
        self,
        path: str | Path,
        *,
        frames_per_second: float | None = None,
        dpi: int | None = None,
        writer: str | AbstractMovieWriter | None = None,
        writer_options: Mapping[str, object] | None = None,
    ) -> Path:
        """Export all frames as an animation file through a Matplotlib writer.

        The export writes a temporary file in the target folder, which it creates when needed, and
        then replaces the destination. A failed export therefore keeps the previous file. Afterward
        the controller shows the frame that was shown before, with one redraw request. The export
        applies no interactive pause.

        Parameters
        ----------
        path : str | Path
            Destination. With no writer, a ``.gif`` suffix selects Pillow.
        frames_per_second : float | None
            Frame rate of the file, finite and positive. None uses the configured rate.
        dpi : int | None
            Resolution in dots per inch, a positive integer. None uses :meth:`resolution`.
        writer : str | AbstractMovieWriter | None
            Writer name or instance. None uses the configured writer. The method sets the ``fps`` of
            a writer instance to the frame rate.
        writer_options : Mapping[str, object] | None
            Options for constructing a named writer. None uses the configured options.

        Returns
        -------
        Path
            Destination of the animation file.

        Raises
        ------
        ValueError
            The frame rate or ``dpi`` is invalid, or ``writer_options`` comes without a writer
            name (no writer with a ``.gif`` path selects Pillow by name).
        """

        frames_per_second = (
            self.configuration.frames_per_second
            if frames_per_second is None
            else cast(Any, frames_per_second)
        )
        dpi = self.resolution() if dpi is None else dpi
        writer = self.configuration.writer if writer is None else writer
        writer_options = (
            self.configuration.writer_options if writer_options is None else writer_options
        )
        target = Path(path)
        if frames_per_second <= 0.0 or not np.isfinite(frames_per_second):
            raise ValueError("frames_per_second must be finite and positive.")
        if isinstance(dpi, bool) or not isinstance(dpi, (int, np.integer)) or dpi < 1:
            raise ValueError("dpi must be a positive integer.")
        target.parent.mkdir(parents=True, exist_ok=True)
        effective_writer: str | AbstractMovieWriter | None = writer
        if effective_writer is None and target.suffix.casefold() == ".gif":
            effective_writer = "pillow"
        if writer_options:
            if not isinstance(effective_writer, str):
                raise ValueError("writer_options require a writer name, not a writer instance.")
            writer_class = writers[effective_writer]
            effective_writer = writer_class(
                fps=cast(Any, frames_per_second),
                **cast(dict[str, Any], dict(writer_options)),
            )
        selected_frame = self.current_frame
        if isinstance(effective_writer, AbstractMovieWriter):
            effective_writer.fps = cast(Any, frames_per_second)
        with NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.stem}-", suffix=target.suffix, delete=False
        ) as temporary_file:
            staged = Path(temporary_file.name)
        try:
            self.animation.save(
                staged,
                writer=effective_writer,
                fps=(
                    None
                    if isinstance(effective_writer, AbstractMovieWriter)
                    else cast(Any, frames_per_second)
                ),
                dpi=int(dpi),
            )
            rename_staged(staged, target)
        finally:
            staged.unlink(missing_ok=True)
            self._show_frame(selected_frame)
            self.figure.canvas.draw_idle()
        return target


@_close_new_figures_on_error
def _footer_label(figure: Figure) -> Text | None:
    """Return the footer label (``Figure.supxlabel``) of a figure, or None when it has none.

    Matplotlib has no public accessor for the label artist; ``get_supxlabel`` returns its text.
    """
    return cast("Text | None", getattr(figure, "_supxlabel", None))


def plot_create_gif_video_slider(
    figure: Figure,
    frame_count: int,
    update_plot_function: Callable[[int], Sequence[Artist]],
    *,
    animation_options: AnimationOptions | None = None,
    figure_size_inches: tuple[float, float] | None = None,
) -> AnimationController:
    """Create an animation of a figure with a frame slider, and run the configured exports.

    The slider sits below the panels. With a constrained layout, as in the figures of this
    package, the bottom of the layout rectangle rises above the slider; a caller rectangle keeps
    its sides and top. Without one, the subplot bottom moves up. A single-frame animation has no
    slider. After the exports, the figure shows the initial frame.

    Parameters
    ----------
    figure : Figure
        Figure that holds the artists.
    frame_count : int
        Number of frames, positive.
    update_plot_function : Callable[[int], Sequence[Artist]]
        Callback that draws a zero-based frame and returns the changed artists.
    animation_options : AnimationOptions | None
        Rate, slider, export, writer, resolution, and pause options. None uses the defaults.
    figure_size_inches : tuple[float, float] | None
        Finite positive ``(width, height)`` applied before the animation is created, or None.

    Returns
    -------
    AnimationController
        Controller of the animation, its slider, and its exports.

    Raises
    ------
    TypeError
        ``frame_count`` is not an integer.
    ValueError
        ``frame_count`` is not positive, ``selected_frames`` is empty or repeats a frame,
        ``figure_size_inches`` or the image ``dpi`` is not finite and positive, or a caller
        layout rectangle leaves less than 5 % of the figure height above the slider.
    IndexError
        A selected frame or the initial frame of the slider is outside the animation.
    """

    if isinstance(frame_count, bool) or not isinstance(frame_count, (int, np.integer)):
        raise TypeError("frame_count must be an integer.")
    if frame_count < 1:
        raise ValueError("frame_count must be positive.")
    configuration = animation_options or AnimationOptions()
    slider_configuration = configuration.slider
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
    if configuration.individual_frames_path is not None:
        native_dpi = (configuration.frame_save_options or {}).get("dpi", configuration.dpi)
        if native_dpi is not None and not (isinstance(native_dpi, str) and native_dpi == "figure"):
            frame_dpi = _as_real_scalar(native_dpi, name="frame_save_options dpi")
            if not np.isfinite(frame_dpi) or frame_dpi <= 0.0:
                raise ValueError("frame_save_options dpi must be finite and positive or 'figure'")
    # Negative initial frames count back from the end, as in Python indexing.
    initial_frame = int(slider_configuration.initial_frame)
    if initial_frame < 0:
        initial_frame += frame_count
    if not 0 <= initial_frame < frame_count:
        raise IndexError("slider initial_frame is outside the animation range.")

    slider: Slider | None = None
    if slider_configuration.enabled and frame_count > 1:
        reserved = slider_configuration.bottom + slider_configuration.height + 0.04
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            # The constrained layout places the panels inside its rectangle; the slider sits
            # below that rectangle, outside the managed panels.
            # Keep a caller rectangle; only raise its bottom above the slider.
            left, bottom, width, height = engine.get().get("rect") or (0.0, 0.0, 1.0, 1.0)
            top = bottom + height
            bottom = max(bottom, reserved)
            if top - bottom < 0.05:
                raise ValueError(
                    "The constrained-layout rectangle leaves no panel space above the slider; "
                    "raise its top or disable the slider."
                )
            engine.set(rect=(left, bottom, width, top - bottom))
        else:
            figure.subplots_adjust(bottom=max(figure.subplotpars.bottom, reserved))
        slider_axis = figure.add_axes(
            (
                slider_configuration.left,
                slider_configuration.bottom,
                slider_configuration.width,
                slider_configuration.height,
            )
        )
        slider = Slider(
            slider_axis,
            slider_configuration.label,
            0,
            frame_count - 1,
            valinit=initial_frame,
            valstep=1,
            color=PHASE_COLOR,
            track_color="#EEEEEE",
            initcolor="none",
            valfmt="%d",
        )
        # The label keeps a gap to the knob, which reaches past the track at the first frame;
        # the value text keeps the same gap on the right.
        slider.label.set_position((-0.03, 0.5))
        slider.valtext.set_position((1.03, 0.5))
        # Empty until a frame has faded legend entries; see AnimationController._show_frame. It
        # sits below the track, apart from the axis labels of the panels above.
        slider.ax.text(
            1.0,
            -0.5,
            "",
            transform=slider.ax.transAxes,
            horizontalalignment="right",
            verticalalignment="top",
            fontsize=text_size("note"),
            color=NEUTRAL_COLOR,
            gid=FADED_NOTE_GID,
        )
    # Playback and animation export: FuncAnimation requests the redraw after each frame itself.
    animation = FuncAnimation(
        figure,
        lambda frame: controller._show_frame(int(frame)),
        init_func=lambda: controller._show_frame(controller.current_frame),
        frames=range(frame_count),
        interval=1000.0 / configuration.frames_per_second,
        blit=False,
    )
    controller = AnimationController(
        figure=figure,
        animation=animation,
        frame_count=frame_count,
        update=update_plot_function,
        slider=slider,
        export_frames=export_frames,
        pause_seconds=(
            1.0 / configuration.frames_per_second if configuration.pause_between_frames else 0.0
        ),
        configuration=configuration,
    )
    if slider is not None:

        def select_frame(value: float) -> None:
            """Stop playback so the timer cannot undo the selected frame."""
            if animation.event_source is not None:
                animation.pause()
            controller.set_frame(round(value))

        slider.on_changed(select_frame)

    # Matplotlib keeps weak references to widget methods. Keep the controller alive
    # while the window is open, even if the caller only keeps the figure.
    def stop_playback(_event: object) -> None:
        """Stop the timer when the figure closes."""
        if controller.animation.event_source is not None:
            controller.animation.pause()

    figure.canvas.mpl_connect("close_event", stop_playback)
    # Request one draw of the initial frame, without the interactive pause. On a noninteractive
    # canvas this draw also starts the Matplotlib animation.
    controller._show_frame(initial_frame)
    if isinstance(figure.get_layout_engine(), ConstrainedLayoutEngine):
        # Frames that a reader flips through keep one plot rectangle: the layout of the initial
        # frame is computed once and then frozen, so changing tick labels and titles do not
        # move the panels from frame to frame.
        figure.draw_without_rendering()
        footer = _footer_label(figure)
        if slider is not None and footer is not None:
            # The constrained layout reserves the room of the footer label at the bottom of its
            # rectangle, which starts above the slider, but it draws the label at the bottom of
            # the figure, over the slider. The label moves up into its room.
            layout = cast(ConstrainedLayoutEngine, figure.get_layout_engine())
            controller.footer_y = footer.get_position()[1] + layout.get()["rect"][1]
        figure.set_layout_engine("none")
        # Annotations placed in data coordinates (names beside rings) are placed again in the
        # final panel geometry.
        controller._show_frame(initial_frame)
    figure.canvas.draw_idle()
    if configuration.individual_frames_path is not None:
        folder = Path(configuration.individual_frames_path)
        # Selected frames are distinct (checked above), so each frame has one destination.
        destinations = tuple(
            folder / configuration.frame_filename.format(frame=frame) for frame in export_frames
        )
        # Stage every frame first, so a failed export replaces no previous frame file.
        with staged_output_files(destinations) as staged_frames:
            for frame, staged in zip(export_frames, staged_frames, strict=True):
                # savefig renders the updated artists, so no redraw request is needed.
                controller._show_frame(frame)
                figure.savefig(
                    staged,
                    **{
                        "dpi": controller.resolution(),
                        **_savefig_keywords(configuration.frame_save_options),
                    },
                )
        controller._show_frame(initial_frame)
        figure.canvas.draw_idle()
    if configuration.save_path is not None:
        controller.save(configuration.save_path)
    return controller


@contextmanager
def plot_session(
    folder: Path | None = None, *, show: bool = True, keep: bool = False, save_gifs: bool = True
) -> Iterator[Callable[[str, PlotResult | AnimationController | Figure], None]]:
    """Collect figures for one run and display them together.

    Create the plots inside the block. The recorder saves each displayed frame
    immediately. On exit, the session closes new figures unless you keep them.
    An error always closes the new figures. Existing windows stay open.

    Parameters
    ----------
    folder : Path or None
        Output directory. None disables file output.
    show : bool
        Show the figures on exit. Wait for the windows to close unless keep is true.
    keep : bool
        Leave the new figures open for interactive inspection.
    save_gifs : bool
        Save a replay for each animation alongside its still image.

    Yields
    ------
    callable
        Call record(name, plot) with a filename stem and a new plot or figure.

    Raises
    ------
    OSError
        An output file cannot be written.
    """

    def record(name: str, plot: PlotResult | AnimationController | Figure) -> None:
        figure = plot if isinstance(plot, Figure) else plot.figure
        if folder is not None:
            save_figure(figure, folder / f"{name}.png")
            if save_gifs and isinstance(plot, AnimationController):
                plot.save(folder / f"{name}.gif", dpi=100)
        if not show and not keep and getattr(figure, "number", None) not in existing:
            plt.close(figure)

    existing = set(plt.get_fignums())
    try:
        with plt.ioff():
            yield record
        if show:
            plt.show(block=not keep)
    except BaseException:
        keep = False
        raise
    finally:
        if not keep:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)
