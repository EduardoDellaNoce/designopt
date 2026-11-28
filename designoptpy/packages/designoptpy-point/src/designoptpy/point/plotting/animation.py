# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Animate recorded optimization frames with a slider and export images or an animation file.

A plot builds its figure once and supplies one update callback that redraws a selected frame.
``plot_create_gif_video_slider`` wraps that callback in an ``AnimationController``.
The controller uses the same callback for playback, slider changes, and exports.
``AnimationOptions`` and its nested ``SliderOptions`` hold every animation and export setting.

An artist is a drawable Matplotlib object, such as a line or marker collection.
A callback is a function that the controller calls for each frame.
A writer converts animation frames into an output file.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
from matplotlib.widgets import Slider

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.io.outputs import rename_staged, staged_output_files
from designoptpy.core.plotting.style import NEUTRAL_COLOR, PHASE_COLOR
from designoptpy.point.problem import _as_real_scalar

from .base import _close_new_figures_on_error, _savefig_keywords, _sync_legend_entries

FADED_NOTE = "faded legend entries: not drawn in this frame"
"""Note above the slider while a frame has faded legend entries."""

FADED_NOTE_GID = "animation-faded-note"
"""Identifier of the faded-entry note in the slider axes."""


@dataclass(frozen=True, slots=True)
class SliderOptions:
    """Geometry and initial-state policy for an iteration slider.

    Attributes
    ----------
    enabled : bool
        Whether a slider widget is added to the animation figure.
    left : float
        Slider left edge, in figure-relative coordinates (0 to 1).
    bottom : float
        Slider bottom edge, in figure-relative coordinates (0 to 1).
    width : float
        Slider width, in figure-relative coordinates (0 to 1).
    height : float
        Slider height, in figure-relative coordinates (0 to 1).
    label : str
        Text label displayed next to the slider. Default ``"frame"``: the slider selects a
        recorded frame, and the figure title names its iteration or trial.
    initial_frame : int
        Zero-based (first index is 0) index of the frame shown when the animation is created.
        Negative indices count from the end. Default -1 shows the last frame.

    Notes
    -----
    Slider geometry uses fractions of figure width and height.
    Validation requires positive dimensions and a rectangle contained in the figure.
    Integer initial frames use zero-based indexing; negative indices count from the end.
    """

    enabled: bool = True
    left: float = 0.1
    bottom: float = 0.04
    width: float = 0.8
    height: float = 0.04
    label: str = "frame"
    initial_frame: int = -1

    def __post_init__(self) -> None:
        """Validate the slider rectangle, label, and initial-frame representation.

        The method requires a positive rectangle inside the figure and an integer frame index.
        Figure-relative coordinates keep slider placement independent of image resolution.

        No explicit inputs. The initialized fields are documented on :class:`SliderOptions`.

        Returns
        -------
        None
            The method validates and initializes this SliderOptions instance in place. It returns no
            value.
        """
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
    """Animation, frame-export, writer, slider, and pacing policy.

    The record configures playback, slider selection, individual images, and optional animation
    export. It validates rates and export settings before updates, then protects copied option
    containers.

    A writer is the object that converts frames into an animation file.
    Option mappings pair setting names with values, as dictionaries do.

    Attributes
    ----------
    frames_per_second : float
        Playback rate used both for the interactive animation and, unless
        overridden, for :meth:`AnimationController.save`. Finite and positive.
    slider : SliderOptions
        Geometry and initial-state policy for the iteration slider.
    save_path : str | Path | None
        Destination for a Graphics Interchange Format (GIF) or video animation.
        Do not save when the value is ``None``.
    individual_frames_path : str | Path | None
        Destination folder for individually exported frame images; frames
        are not exported when ``None``. Existing frame files with the same names are replaced
        as one set: a failed export keeps every previous frame file.
    selected_frames : tuple[int, ...] | None
        Zero-based (first index is 0) frame indices to export individually, or ``None`` to
        export every frame.
    frame_filename : str
        Filename template for individually exported frames; must contain a
        ``{frame...}`` replacement field.
    frame_save_options : Mapping[str, object] | None
        Dictionary-like named options forwarded to ``Figure.savefig`` for individual images.
        A supplied ``dpi`` replaces the configured resolution.
        Ordinary containers are copied. Supplied Matplotlib objects remain shared.
    writer : str | AbstractMovieWriter | None
        Matplotlib animation writer name or writer instance; defaults to
        ``"pillow"`` for GIF output when unset.
    writer_options : Mapping[str, object] | None
        Dictionary-like additional options passed to the animation writer.
    dpi : int
        Positive integer output resolution in dots per inch. Default 100.
    pause_between_frames : bool
        Whether :meth:`AnimationController.set_frame` waits ``1 / frames_per_second`` seconds
        after its redraw request. This pause paces interactive stepping: slider changes and
        explicit ``set_frame`` calls. Timer playback, still-image export, and animation export
        never pause; the timer interval already paces playback. Default False.

    Notes
    -----
    The frame rate determines the playback interval as its reciprocal.
    Selected indices control individual images. The combined animation includes all frames.
    Ordinary option containers are copied into read-only storage.
    Writer objects remain shared because Matplotlib uses writer state that changes during export.
    Such changeable state is mutable; copied read-only option containers are immutable.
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
    dpi: int = 100
    pause_between_frames: bool = False

    def __post_init__(self) -> None:
        """Validate playback and export controls, then protect copied option mappings.

        The method requires a positive finite rate and integer image resolution before
        rendering. It keeps writer objects shared because export advances their Matplotlib state.

        No explicit inputs. The initialized fields are documented on :class:`AnimationOptions`.

        Returns
        -------
        None
            The method validates and initializes this AnimationOptions instance in place. It returns
            no value.
        """
        rate = float(self.frames_per_second)
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("frames_per_second must be finite and positive.")
        if isinstance(self.dpi, bool) or not isinstance(self.dpi, (int, np.integer)):
            raise TypeError("dpi must be an integer.")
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
    """Reusable Matplotlib animation, optional slider, and export controller.

    An artist is a drawable Matplotlib object.
    The controller manages its associated figure; closing it also closes that figure.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing the rendered axes.
    animation : FuncAnimation
        Underlying Matplotlib animation driving frame playback.
    frame_count : int
        Total number of animation frames.
    update : Callable[[int], Sequence[Artist]]
        Callback that redraws the figure for a given zero-based (first index is 0) frame index
        and returns the updated artists.
    slider : Slider | None
        Interactive slider synchronized with the current frame, when enabled.
    current_frame : int
        Zero-based index of the frame currently displayed.
    export_frames : tuple[int, ...]
        Zero-based frame indices selected for individual export.
    pause_seconds : float
        Delay that ``set_frame`` applies after its redraw request. Playback and exports do not
        apply it.
    configuration : AnimationOptions
        Frame rate, resolution, and writer settings that ``save`` uses by default.

    Notes
    -----
    The controller uses one update callback for playback, explicit frame selection, and slider
    changes. Slider events are temporarily disabled during synchronization to prevent recursive
    updates. Closing the controller stops its timer and closes its figure.

    Two methods show a frame. ``_show_frame`` only updates the artists and the slider.
    Playback and exports use it, because Matplotlib or ``savefig`` renders the frame next.
    :meth:`set_frame` adds one redraw request and the interactive pause, for slider changes and
    explicit calls. On a noninteractive canvas, such as Agg, a redraw request renders the whole
    figure at once. An export that also requested a redraw would render each frame twice.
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

    def close(self) -> None:
        """Stop playback and close the figure managed by this controller.

        The method stops the animation event source, when present, then closes the associated
        figure.

        No explicit inputs. It reads ``animation``, ``figure`` from this AnimationController
        instance.

        Returns
        -------
        None
            The method stops the animation event source, when present, and closes the associated
            figure.
        """
        if self.animation.event_source is not None:
            cast(Callable[[], None], self.animation.event_source.stop)()
        plt.close(self.figure)

    def __enter__(self) -> Self:
        """Return this controller for figure cleanup when a managed block exits.

        The returned controller supports a ``with`` block that closes the figure on exit.

        No explicit inputs. The method uses this AnimationController instance.

        Returns
        -------
        Self
            This controller. The managed block closes its figure on exit.
        """
        return self

    def __exit__(self, *_exception: object) -> None:
        """Release animation and figure resources on context exit.

        The method calls ``close`` even when the managed block raises an exception.

        Python calls this method when a with block ends.
        Cleanup also runs when the block exits with an error.

        Parameters
        ----------
        _exception : object
            Exception type, instance, and traceback supplied by the context manager protocol. The
            method ignores these values.

        Returns
        -------
        None
            The method closes the animation and its figure. It returns no suppression flag, so an
            active exception propagates.
        """
        self.close()

    def _show_frame(self, frame: int) -> tuple[Artist, ...]:
        """Update the artists to one frame and synchronize the slider, without a redraw request.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Artists returned by the frame-update callback after synchronization.

        Raises
        ------
        TypeError
            ``frame`` is not an integer.
        IndexError
            ``frame`` is outside the animation range.

        Notes
        -----
        The method validates the requested index before calling the update callback. After
        the update, legend entries of artists without data in this frame (for example the final
        design before the last frame) are faded, in place.
        A note above the slider (:data:`FADED_NOTE`) explains faded entries while there are any.
        It synchronizes the slider without triggering its callback again and without the redraw
        request of the slider. The caller decides about the redraw: playback and exports render
        the frame next, and :meth:`set_frame` requests one redraw.
        """

        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError("frame must be an integer.")
        if not 0 <= frame < self.frame_count:
            raise IndexError("frame is outside the animation range.")
        self.current_frame = int(frame)
        artists = tuple(self.update(self.current_frame))
        # Legend entries of features that this frame does not show are faded, in place; a note
        # above the slider explains the faded entries while there are any.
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
        return artists

    def set_frame(self, frame: int) -> tuple[Artist, ...]:
        """Update the figure to one zero-based (first index is 0) frame and synchronize the slider.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Artists returned by the frame-update callback after synchronization.

        Raises
        ------
        TypeError
            ``frame`` is not an integer.
        IndexError
            ``frame`` is outside the animation range.

        Notes
        -----
        The method is the interactive step: the slider callback and explicit calls use it.
        It updates the artists and the slider, requests one canvas redraw, and then applies the
        configured interactive pause (``pause_seconds``). Timer playback and exports update the
        artists without this redraw request and without the pause.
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
        """Export an animation through an available Matplotlib writer.

        A writer encodes image frames into the selected file format.
        Writer options are a dictionary-like collection of setting names and values.

        Parameters
        ----------
        path : str | Path
            Output filename; its suffix selects GIF or video writer behavior.
        frames_per_second : float | None
            Positive output animation frame rate, or None for the configured rate.
        dpi : int | None
            Positive integer output resolution in dots per inch, or None for the configured
            resolution.
        writer : str | AbstractMovieWriter | None
            Matplotlib animation writer name or writer instance, or None for the configured
            writer.
        writer_options : Mapping[str, object] | None
            Dictionary-like additional options passed to the animation writer.

        Returns
        -------
        Path
            Destination path of the saved animation file.

        Notes
        -----
        The method uses the configured writer, frame rate, and resolution unless explicit values
        override them. For Graphics Interchange Format (GIF) files, an unspecified writer defaults
        to Pillow. The method writes to a temporary file in the target directory, then replaces the
        destination after successful export. It always removes the temporary file and restores the
        selected frame with one redraw request. The export applies no interactive pause.
        """

        frames_per_second = (
            self.configuration.frames_per_second
            if frames_per_second is None
            else cast(Any, frames_per_second)
        )
        dpi = self.configuration.dpi if dpi is None else dpi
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
def plot_create_gif_video_slider(
    figure: Figure,
    frame_count: int,
    update_plot_function: Callable[[int], Sequence[Artist]],
    *,
    animation_options: AnimationOptions | None = None,
    figure_size_inches: tuple[float, float] | None = None,
) -> AnimationController:
    """Create an animation and configure its slider and exports.

    Artists are drawable Matplotlib objects, such as lines and markers.
    The controller invokes a supplied function to update each frame; this function is a callback.
    It returns an ordered collection, such as a list or tuple, of drawable objects.
    A writer encodes frames into an animation file.

    Parameters
    ----------
    figure : Figure
        Matplotlib figure containing the rendered artists.
    frame_count : int
        Positive number of zero-based (first index is 0) frames accepted by the update callback.
    update_plot_function : Callable[[int], Sequence[Artist]]
        Callback that updates and returns artists for one frame index.
    animation_options : AnimationOptions | None
        Frame rate, slider, still-image and animation export, writer, resolution, and pause
        settings. ``None`` uses the ``AnimationOptions`` defaults.
    figure_size_inches : tuple[float, float] | None
        Positive ``(width, height)`` override applied before animation creation.

    Returns
    -------
    AnimationController
        Controller containing the ``FuncAnimation``, optional slider, synchronized
        frame callback, export policy, and current frame.

    Raises
    ------
    ValueError
        If ``frame_count`` is not positive, ``selected_frames`` is empty or repeats a frame,
        ``figure_size_inches`` or the frame dpi is not finite and positive, or a caller
        constrained-layout rectangle leaves less than 5 percent of the figure height above the
        slider.

    Notes
    -----
    The slider sits below the panels: with a constrained layout (the figures of this package),
    the layout rectangle leaves the slider room; otherwise the subplot bottom moves up. A
    caller layout rectangle keeps its sides and top; only its bottom rises above the slider.
    A constrained layout is computed once, for the initial frame, and then frozen (the layout
    engine becomes ``"none"``), so the panels keep one rectangle in every frame. A later window
    resize therefore does not lay the panels out again.
    The slider track is light grey; its number is hidden because the title of each view
    names the iteration or trial of the shown frame.
    The update callback supplies the artists for each zero-based frame index.
    Playback and slider changes call the same controller method.
    The slider starts at the last frame unless its initial-frame option selects another frame.
    A single-frame animation has no slider widget.
    Individual image export restores the initial frame. Animation export restores the current frame.
    Timer playback and exports update the artists without the interactive pause and without an
    extra redraw request, because Matplotlib or ``savefig`` renders each frame next.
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
        # The slider position selects a frame; the figure title names its iteration or trial,
        # so a second, zero-based number beside the slider would contradict it.
        slider.valtext.set_visible(False)
        # The label keeps a gap to the knob, which reaches past the track at the first frame.
        slider.label.set_position((-0.03, 0.5))
        # Empty until a frame has faded legend entries; see AnimationController._show_frame.
        slider.ax.text(
            1.0,
            1.6,
            "",
            transform=slider.ax.transAxes,
            horizontalalignment="right",
            verticalalignment="bottom",
            fontsize=0.8 * plt.rcParams["font.size"],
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
        slider.on_changed(lambda value: controller.set_frame(round(value)))
    # Request one draw of the initial frame, without the interactive pause. On a noninteractive
    # canvas this draw also starts the Matplotlib animation.
    controller._show_frame(initial_frame)
    if isinstance(figure.get_layout_engine(), ConstrainedLayoutEngine):
        # Frames that a reader flips through keep one plot rectangle: the layout of the initial
        # frame is computed once and then frozen, so changing tick labels and titles do not
        # move the panels from frame to frame.
        figure.draw_without_rendering()
        figure.set_layout_engine("none")
        # Annotations placed in data coordinates (names beside rings) are placed again in the
        # final panel geometry.
        controller._show_frame(initial_frame)
    figure.canvas.draw_idle()
    if configuration.individual_frames_path is not None:
        folder = Path(configuration.individual_frames_path)
        # A repeated selected frame names the same image, so write each frame once.
        image_frames = tuple(dict.fromkeys(export_frames))
        destinations = tuple(
            folder / configuration.frame_filename.format(frame=frame) for frame in image_frames
        )
        # Stage every frame first, so a failed export replaces no previous frame file.
        with staged_output_files(destinations) as staged_frames:
            for frame, staged in zip(image_frames, staged_frames, strict=True):
                # savefig renders the updated artists, so no redraw request is needed.
                controller._show_frame(frame)
                figure.savefig(
                    staged,
                    **{
                        "dpi": configuration.dpi,
                        **_savefig_keywords(configuration.frame_save_options),
                    },
                )
        controller._show_frame(initial_frame)
        figure.canvas.draw_idle()
    if configuration.save_path is not None:
        controller.save(configuration.save_path)
    return controller
