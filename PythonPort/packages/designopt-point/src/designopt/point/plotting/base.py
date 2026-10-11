"""Configure optimization figures and share their drawing and export helpers.

Option records control styles, resource limits, sliders, and file output.
The drawing helpers convert recorded optimization data into Matplotlib artists.
They derive finite display limits without changing optimization bounds.

A Matplotlib artist is a drawable object, such as a line, marker collection, or text label.
Axes define a plot's coordinate system inside a figure.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Any, Literal, Self, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import AbstractMovieWriter, FuncAnimation, writers
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.container import StemContainer
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.core.arrays import ImmutableArrayRecord
from designopt.core.resources import ResourceBudgetPolicy
from designopt.point.differentiation import finite_difference_gradient
from designopt.point.problem import _as_real_array, _as_real_scalar, normalize_constraint_matrix
from designopt.point.results import (
    GradientIteration,
    OptimizationResult,
    PopulationIteration,
    PopulationOptimizationResult,
)

type HistoryRenderer = Literal[
    "line",
    "plot",
    "stairs",
    "stem",
    "semilogx",
    "semilogy",
    "loglog",
]


type PopulationStage = Literal[
    "auto",
    "none",
    "differential_evolution",
    "genetic_algorithm",
    "particle_swarm",
]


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
        Text label displayed next to the slider.
    initial_frame : Literal['first', 'last'] | int
        Frame shown when the animation is created: the first frame, the
        last frame, or an explicit zero-based (first index is 0) frame index.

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
    label: str = "Iteration"
    initial_frame: Literal["first", "last"] | int = "last"

    def __post_init__(self) -> None:
        """Validate the slider rectangle, label, and initial-frame representation.

        Require a positive rectangle inside the figure and an integer or named frame selector.
        Figure-relative coordinates keep slider placement independent of image resolution.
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
        if not isinstance(self.initial_frame, (str, int, np.integer)) or isinstance(
            self.initial_frame, (bool, np.bool_)
        ):
            raise TypeError("initial_frame must be 'first', 'last', or an integer.")
        if isinstance(self.initial_frame, str) and self.initial_frame not in {"first", "last"}:
            raise ValueError("string initial_frame must be 'first' or 'last'.")


@dataclass(frozen=True, slots=True, eq=False)
class AnimationOptions(ImmutableArrayRecord):
    """Animation, frame-export, writer, slider, and pacing policy.

    Configure playback, slider selection, individual images, and optional animation export.
    Validate rates and export settings before updates, then protect copied option containers.

    A writer is the object that converts frames into an animation file.
    A frame buffer stores rendered image pixels in memory.
    Option mappings pair setting names with values, as dictionaries do.

    Attributes
    ----------
    frames_per_second : float
        Playback rate used both for the interactive animation and, unless
        overridden, for :meth:`AnimationController.save`.
    slider : SliderOptions
        Geometry and initial-state policy for the iteration slider.
    save_path : str | Path | None
        Destination for a Graphics Interchange Format (GIF) or video animation.
        Do not save when the value is ``None``.
    individual_frames_path : str | Path | None
        Destination folder for individually exported frame images; frames
        are not exported when ``None``.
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
        Output resolution in dots per inch.
    pause_between_frames : bool
        Whether playback pauses for ``frames_per_second``-derived intervals
        between frames when stepping interactively.
    resource_policy : ResourceBudgetPolicy
        Frame count and allocated frame-buffer memory limits, checked before updates/export.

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
    resource_policy: ResourceBudgetPolicy = field(default_factory=ResourceBudgetPolicy)

    def __post_init__(self) -> None:
        """Validate playback and export controls, then protect copied option mappings.

        Require a positive finite rate and integer image resolution before rendering.
        Keep writer objects shared because export advances their Matplotlib state.
        """
        if not isinstance(self.resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy")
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


@dataclass(frozen=True, slots=True, eq=False)
class ProgressStyleOptions(ImmutableArrayRecord):
    """Algorithm-specific Matplotlib artist option mappings.

    Use function arguments to control plot behavior.
    These mappings contain Matplotlib keyword options for artist styles.

    A mapping is a dictionary-like collection of option names and values.
    An artist is a drawable Matplotlib object, such as a line, marker collection, or text label.

    Attributes
    ----------
    contour : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective contour lines
        drawn on the design-space axes.
    surface : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective surface in
        three-dimensional plots.
    surface_scatter : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for scattered sample points
        overlaid on the objective surface.
    current_population : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the population at the current
        iteration.
    next_population : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the population produced for the next
        iteration.
    final_population : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the population at the final iteration.
    optimum_candidate : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the best candidate found so far.
    path : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the line connecting successive
        iterates.
    objective_line : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective-value history line.
    direction_arrow : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the arrow depicting the step
        direction at each iteration.
    initial_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the marker at the optimization's
        starting point.
    intermediate_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for markers at intermediate iterates.
    final_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the marker at the final iterate.
    gradient_arrow : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the arrow depicting the
        objective gradient at a point.
    search_direction_arrow : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the arrow depicting the local
        search direction used by the
        line search.
    violation_history : Mapping[str, object] | None
        Dictionary-like setting names and values. Style for the aggregate constraint-violation
        history.
    inequality_constraint : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the inequality-constraint boundary
        contours.
    equality_constraint : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the equality-constraint boundary
        contours.
    line_search_curve : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective-versus-step
        curve drawn for a line search.
    bracketing_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for points evaluated during the
        line search's bracketing phase.
    sectioning_point : Mapping[str, object] | None
        Dictionary-like settings for sectioning trials and other saved line-search phases.
    backtracking_point : Mapping[str, object] | None
        Dictionary-like settings for sufficient-decrease backtracking trials, including Armijo
        records.
        If omitted, use sectioning_point overrides while keeping the distinct backtracking category.
    accepted_point : Mapping[str, object] | None
        Dictionary-like settings for the selected design-update step, including a zero no-motion
        fallback.
        The plot distinguishes criterion satisfaction from the selected fallback.
    stage_scatter : Mapping[str, object] | None
        Dictionary-like setting names and values. Shared marker options for every
        algorithm-stage scatter, applied before
        the stage-specific defaults.
    stage_line : Mapping[str, object] | None
        Dictionary-like setting names and values. Shared options for the stage connector lines.
    donor_vector : Mapping[str, object] | None
        Dictionary-like setting names and values. Differential-evolution donor vectors.
    selected_donor : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members drawn as mutation donors.
    trial_vector : Mapping[str, object] | None
        Dictionary-like setting names and values. Differential-evolution trial vectors;
        falls back to :attr:`donor_vector` when omitted.
    population_not_in_trial : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members excluded during recombination.
    donor_not_in_trial : Mapping[str, object] | None
        Dictionary-like setting names and values. Donor vectors excluded during recombination.
    population_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members replaced by a trial vector.
    trial_vector_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Rejected trial vectors.
    selection_parents : Mapping[str, object] | None
        Dictionary-like setting names and values. Selected genetic-algorithm parents.
    crossover_offspring : Mapping[str, object] | None
        Dictionary-like setting names and values. Crossover offspring.
    mutation_population_not_contributing : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members replaced before mutation.
    mutation_population_mutated : Mapping[str, object] | None
        Dictionary-like setting names and values. Mutated population.
    selection_population_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members discarded by survivor selection.
    selection_mutated_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Mutated candidates discarded by survivor selection.
    individual_best_position : Mapping[str, object] | None
        Dictionary-like setting names and values. Particle-swarm personal-best positions.
    global_best_position : Mapping[str, object] | None
        Dictionary-like setting names and values. Particle-swarm global-best position.
    velocities : Mapping[str, object] | None
        Dictionary-like setting names and values. Particle-swarm velocity arrows.

    Notes
    -----
    Each mapping passes Matplotlib keyword options to its corresponding artist.
    Behavioral choices use separate function arguments.
    Ordinary containers are copied into read-only storage; supplied Matplotlib objects remain
    shared.
    """

    contour: Mapping[str, object] | None = None
    surface: Mapping[str, object] | None = None
    surface_scatter: Mapping[str, object] | None = None
    current_population: Mapping[str, object] | None = None
    next_population: Mapping[str, object] | None = None
    final_population: Mapping[str, object] | None = None
    optimum_candidate: Mapping[str, object] | None = None
    path: Mapping[str, object] | None = None
    objective_line: Mapping[str, object] | None = None
    direction_arrow: Mapping[str, object] | None = None
    initial_point: Mapping[str, object] | None = None
    intermediate_point: Mapping[str, object] | None = None
    final_point: Mapping[str, object] | None = None
    gradient_arrow: Mapping[str, object] | None = None
    search_direction_arrow: Mapping[str, object] | None = None
    violation_history: Mapping[str, object] | None = None
    inequality_constraint: Mapping[str, object] | None = None
    equality_constraint: Mapping[str, object] | None = None
    line_search_curve: Mapping[str, object] | None = None
    bracketing_point: Mapping[str, object] | None = None
    sectioning_point: Mapping[str, object] | None = None
    accepted_point: Mapping[str, object] | None = None
    stage_scatter: Mapping[str, object] | None = None
    stage_line: Mapping[str, object] | None = None
    donor_vector: Mapping[str, object] | None = None
    selected_donor: Mapping[str, object] | None = None
    trial_vector: Mapping[str, object] | None = None
    population_not_in_trial: Mapping[str, object] | None = None
    donor_not_in_trial: Mapping[str, object] | None = None
    population_not_maintained: Mapping[str, object] | None = None
    trial_vector_not_maintained: Mapping[str, object] | None = None
    selection_parents: Mapping[str, object] | None = None
    crossover_offspring: Mapping[str, object] | None = None
    mutation_population_not_contributing: Mapping[str, object] | None = None
    mutation_population_mutated: Mapping[str, object] | None = None
    selection_population_not_maintained: Mapping[str, object] | None = None
    selection_mutated_not_maintained: Mapping[str, object] | None = None
    individual_best_position: Mapping[str, object] | None = None
    global_best_position: Mapping[str, object] | None = None
    velocities: Mapping[str, object] | None = None
    backtracking_point: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        """Require style mappings and retain independent read-only option containers.

        Validate each optional mapping before drawing uses its Matplotlib keywords.
        Copy ordinary containers while preserving supplied Matplotlib objects and their state.
        """
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{field_name} must be a mapping when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class PlotResult:
    """A created Matplotlib figure and its axes.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing the rendered axes.
    axes : tuple[Axes, ...]
        Axes populated by the plotting routine.

    Notes
    -----
    The record groups the figure with its data axes.
    Matplotlib objects can still be modified so callers can adjust or close the returned plot.
    """

    figure: Figure
    axes: tuple[Axes, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PlotOptions(ImmutableArrayRecord):
    """Reusable high-level figure styling and export policy.

    Separate Matplotlib keyword mappings control figures, lines, axes, legends, and saving.
    A suffix-less ``save_path`` is treated as a folder and receives the plotting
    function's descriptive default filename.

    Each mapping pairs Matplotlib option names with values, as a dictionary does.
    Artists are drawable objects, such as lines and text labels.
    These settings change only the returned figure and axes.

    Attributes
    ----------
    save_path : str | Path | None
        Destination for the saved figure; a suffix-less path is treated as a
        folder receiving the plotting function's default filename. Not
        saved when ``None``.
    close_after_saving : bool
        Whether the figure is closed immediately after being saved.
    figure_options : Mapping[str, Any] | None
        Dictionary-like named options applied to the ``Figure`` via ``Figure.set``.
    save_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to ``Figure.savefig``.
    line_options : Mapping[str, Any] | None
        Dictionary-like named options applied to every line artist on each axes.
    axes_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each ``Axes`` via ``Axes.set``.
    legend_options : Mapping[str, Any] | None
        Dictionary-like named options used to rebuild each axes' legend, when one exists.
    title_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each axes' title text.
    xlabel_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each axes' x-axis label text.
    ylabel_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each axes' y-axis label text.
    zlabel_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each three-dimensional axes' z-axis label text.
    show_grid : bool | str
        Whether the axes grid is shown; ``"minor"`` additionally enables
        minor gridlines.
    axis_font_size : float
        Font size, in points, applied to axis tick labels and axis labels.
    title_font_size : float
        Font size, in points, applied to the axes title.
    resource_policy : ResourceBudgetPolicy
        Sample, objective/constraint query, pair, panel, and estimated-memory limits.
        Check selected work before callbacks and drawing. maximum_figures limits data panels.

    Notes
    -----
    Options apply to the returned figure and its axes.
    A save path without a suffix receives the plot function's default filename.
    Resource estimates use figure dimensions and output resolution before rendering or saving
    buffers.
    Renderers count their selected rows and query groups explicitly.
    Objective and constraint grids each consume query rows, including constraint-only backgrounds.
    Memory estimates include known arrays and buffers, not every hidden Matplotlib allocation.
    """

    save_path: str | Path | None = None
    close_after_saving: bool = False
    figure_options: Mapping[str, Any] | None = None
    save_options: Mapping[str, Any] | None = None
    line_options: Mapping[str, Any] | None = None
    axes_options: Mapping[str, Any] | None = None
    legend_options: Mapping[str, Any] | None = None
    title_options: Mapping[str, Any] | None = None
    xlabel_options: Mapping[str, Any] | None = None
    ylabel_options: Mapping[str, Any] | None = None
    zlabel_options: Mapping[str, Any] | None = None
    show_grid: bool | str = True
    axis_font_size: float = 12.0
    title_font_size: float = 14.0
    resource_policy: ResourceBudgetPolicy = field(default_factory=ResourceBudgetPolicy)

    def __post_init__(self) -> None:
        """Validate local styling, output controls, and the supplied resource policy.

        Require option mappings, supported grid modes, and positive finite font sizes.
        Protect copied containers so later caller edits do not alter this plotting policy.
        """
        if not isinstance(self.resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy")
        if not isinstance(self.close_after_saving, bool):
            raise TypeError("close_after_saving must be a boolean.")
        if not isinstance(self.show_grid, (bool, str)):
            raise TypeError("show_grid must be a boolean or 'minor'.")
        if isinstance(self.show_grid, str) and self.show_grid.casefold() not in {
            "on",
            "off",
            "minor",
        }:
            raise ValueError("string show_grid must be 'on', 'off', or 'minor'.")
        for name in (
            "figure_options",
            "save_options",
            "line_options",
            "axes_options",
            "legend_options",
            "title_options",
            "xlabel_options",
            "ylabel_options",
            "zlabel_options",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping when supplied.")
        for name in ("axis_font_size", "title_font_size"):
            value = float(getattr(self, name))
            if value <= 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive.")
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
        Delay applied after each frame update when stepping interactively.

    Notes
    -----
    The controller uses one update callback for playback, explicit frame selection, and slider
    changes.
    Slider events are temporarily disabled during synchronization to prevent recursive updates.
    Closing the controller stops its timer and closes its figure.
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

        Stop the animation event source, when present, then close the associated figure.
        """
        if self.animation.event_source is not None:
            cast(Callable[[], None], self.animation.event_source.stop)()
        plt.close(self.figure)

    def __enter__(self) -> Self:
        """Return this controller for figure cleanup when a managed block exits.

        The returned controller supports a ``with`` block that closes the figure on exit.
        """
        return self

    def __exit__(self, *_exception: object) -> None:
        """Release animation and figure resources on context exit.

        Call ``close`` even when the managed block raises an exception.

        Python calls this method when a with block ends.
        Cleanup also runs when the block exits with an error.
        """
        self.close()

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

        Notes
        -----
        Validate the requested index before calling the update callback.
        Synchronize the slider without triggering its callback again.
        Request a canvas redraw and apply the configured interactive pause.
        """

        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError("frame must be an integer.")
        if not 0 <= frame < self.frame_count:
            raise IndexError("frame is outside the animation range.")
        self.current_frame = int(frame)
        artists = tuple(self.update(self.current_frame))
        if self.slider is not None and round(self.slider.val) != self.current_frame:
            previous_events = self.slider.eventson
            self.slider.eventson = False
            try:
                self.slider.set_val(self.current_frame)
            finally:
                self.slider.eventson = previous_events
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
        frames_per_second : float
            Positive output animation frame rate.
        dpi : int
            Output resolution in dots per inch.
        writer : str | AbstractMovieWriter | None
            Matplotlib animation writer name or writer instance.
        writer_options : Mapping[str, object] | None
            Dictionary-like additional options passed to the animation writer.

        Returns
        -------
        Path
            Destination path of the saved animation file.

        Notes
        -----
        Use the configured writer, frame rate, and resolution unless explicit values override them.
        For Graphics Interchange Format (GIF) files, an unspecified writer defaults to Pillow.
        Write to a temporary file in the target directory, then replace the destination after
        successful export.
        Always remove the temporary file and restore the selected frame.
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
        size = self.figure.get_size_inches()
        pixels = int(np.ceil(size[0] * dpi)) * int(np.ceil(size[1] * dpi))
        self.configuration.resource_policy.estimate_allocation(
            pixels, self.frame_count, item_size=4, operation="animation frame bytes"
        )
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
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
            self.set_frame(selected_frame)
        return target


@dataclass(frozen=True, slots=True)
class _PlotWork:
    """Describe requested plot work before callbacks, arrays, and artists are created.

    Each renderer counts its selected output and keeps layout decisions visible.
    This immutable record carries estimates to one shared resource-policy check.

    Parameters
    ----------
    samples : int
        Rendered or queried sample rows, as defined by the renderer.
    evaluations : int
        Total objective and constraint query rows for the requested display.
    pairs, panels : int
        Selected coordinate pairs and allocated data panels.
        Panel limits use ResourceBudgetPolicy.maximum_figures, as existing dashboards do.
    memory_bytes : int
        Estimated simultaneous owned arrays and rendering buffers, in bytes.
        Estimates omit hidden Matplotlib allocations and arbitrary callback memory.

    Notes
    -----
    Choose optional views before describing their work. Omitted views consume no budget.
    A preflight check rejects oversized work before it starts.
    It does not simplify scientific output.
    """

    samples: int = 0
    evaluations: int = 0
    pairs: int = 0
    panels: int = 0
    memory_bytes: int = 0


def _preflight_plot(work: _PlotWork, policy: ResourceBudgetPolicy, *, operation: str) -> None:
    """Enforce the shared limits for one renderer's planned work.

    Parameters
    ----------
    work : _PlotWork
        Nonnegative selected row, query, pair, panel, and byte estimates.
    policy : ResourceBudgetPolicy
        Explicit limits supplied by the caller; no global settings are changed.
    operation : str
        Operation name included in resource diagnostics.

    Raises
    ------
    ValueError
        An estimate is not a nonnegative integer.
    OverflowError
        A selected estimate exceeds its corresponding policy limit.

    Notes
    -----
    Map the same estimates to the same policy fields across renderers.
    Renderer-specific counts remain beside the drawing decisions that determine them.
    """
    for amount, limit in (
        (work.samples, "maximum_samples"),
        (work.evaluations, "maximum_evaluations"),
        (work.pairs, "maximum_pairs"),
        (work.panels, "maximum_figures"),
        (work.memory_bytes, "maximum_memory_estimate_bytes"),
    ):
        policy.require_at_most(amount, limit, operation)


def _contour_sample_count(resolution: int) -> int:
    """Validate a square contour resolution and return its query row count.

    Parameters
    ----------
    resolution : int
        Number of grid positions per coordinate, at least two.

    Returns
    -------
    int
        resolution squared, calculated before grid allocation.

    Raises
    ------
    TypeError
        contour_resolution is not an integer.
    ValueError
        contour_resolution is smaller than two.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)):
        raise TypeError("contour_resolution must be an integer.")
    if resolution < 2:
        raise ValueError("contour_resolution must be at least two.")
    return int(resolution) ** 2


def _close_new_figures_on_error[**P, T](function: Callable[P, T]) -> Callable[P, T]:
    """Release only figures allocated by a failed plotting operation.

    Compare figure identifiers before and after the wrapped operation.
    If the operation raises, close the figures it created and re-raise the exception.
    """

    @wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> T:
        """Run a plotting call with cleanup of new figures if drawing fails."""
        previous = set(plt.get_fignums())
        try:
            return function(*args, **kwargs)
        except BaseException:
            for number in set(plt.get_fignums()) - previous:
                plt.close(number)
            raise

    return guarded


def _artist_options(
    defaults: Mapping[str, object],
    overrides: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge artist-specific keyword options with unchanged defaults.

    Copy the defaults, then replace matching keys with caller overrides.
    The original mappings are not modified.
    """
    options = dict(defaults)
    if overrides is not None:
        options.update(overrides)
    return cast(dict[str, Any], options)


def _plot_contour(
    axis: Axes,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    values: np.ndarray,
    **options: object,
) -> QuadContourSet:
    """Draw contour lines while retaining their caller-supplied artist identifier.

    Parameters
    ----------
    axis : Axes
        Axes receiving the contour collection.
    x_grid, y_grid, values : numpy.ndarray
        Coordinate grids and the corresponding scalar values.
    **options : object
        Matplotlib contour options, including an optional ``gid``. The
        identifier is applied to the returned collection because Matplotlib
        3.8 does not consume it as a contour keyword.

    Returns
    -------
    QuadContourSet
        Contour collection with its geometry, styles, and identifier retained.

    Notes
    -----
    Remove ``gid`` before calling Matplotlib, then set that identifier on the returned contour
    collection.
    """
    identifier = cast(str | None, options.pop("gid", None))
    contour = axis.contour(x_grid, y_grid, values, **cast(dict[str, Any], options))
    contour.set_gid(identifier)
    return contour


def _variable_names(dimension: int, names: Sequence[str] | None) -> tuple[str, ...]:
    """Resolve user labels or generate one-based (first index is 1) design-variable names.

    Use the supplied labels or generate ``x_1``, ``x_2``, and later names.
    Require one text label for each design coordinate.
    """
    resolved = (
        tuple(names) if names is not None else tuple(f"x_{index + 1}" for index in range(dimension))
    )
    if len(resolved) != dimension or any(not isinstance(name, str) for name in resolved):
        raise ValueError("variable names must contain one text label per problem dimension.")
    return resolved


def _history_renderer(renderer: str) -> HistoryRenderer:
    """Validate and normalize a history-drawing routine name.

    Normalize the drawing routine name with case-insensitive matching.
    Reject names outside the supported line, step, stem, and logarithmic drawing routines.

    A renderer is the drawing routine used for a data series.
    Line, step, and stem routines connect or mark samples differently; logarithmic routines
    change axis scales.
    """
    normalized = renderer.casefold()
    supported = {"line", "plot", "stairs", "stem", "semilogx", "semilogy", "loglog"}
    if normalized not in supported:
        raise ValueError(f"line_type must be one of {sorted(supported)}.")
    return cast(HistoryRenderer, normalized)


def _plot_history(
    axis: Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    line_type: HistoryRenderer = "line",
    options: Mapping[str, object] | None = None,
) -> tuple[Artist, ...]:
    """Render each configured history on its matching axes.

    Treat each value column as a separate history with one row per x coordinate.
    Dispatch to the selected Matplotlib line, step, stem, or logarithmic plotting function.
    """
    x = np.asarray(x_values, dtype=np.float64).reshape(-1)
    y = np.asarray(y_values, dtype=np.float64)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.ndim != 2 or y.shape[0] != x.size:
        raise ValueError("history values must have one row per x value.")
    keyword_options = _artist_options({}, options)
    artists: list[Artist] = []
    for column in range(y.shape[1]):
        values = y[:, column]
        if line_type in {"line", "plot"}:
            created = axis.plot(x, values, **keyword_options)
        elif line_type == "stairs":
            created = axis.step(x, values, where="post", **keyword_options)
        elif line_type == "semilogx":
            created = axis.semilogx(x, values, **keyword_options)
        elif line_type == "semilogy":
            created = axis.semilogy(x, values, **keyword_options)
        elif line_type == "loglog":
            created = axis.loglog(x, values, **keyword_options)
        else:
            stem = axis.stem(x, values)
            _style_stem(stem, keyword_options)
            artists.extend((stem.markerline, stem.stemlines, stem.baseline))
            continue
        artists.extend(created)
    return tuple(artists)


def _style_stem(container: StemContainer, options: Mapping[str, object]) -> None:
    """Apply consistent colors and markers to a Matplotlib stem container.

    Apply marker selection to the marker artist.
    Apply the remaining line options to markers and vertical stems.

    A stem plot draws each sample as a marker connected vertically to a baseline.
    Its container groups those drawable parts.
    """
    line_options = dict(options)
    marker = line_options.pop("marker", None)
    if marker is not None:
        container.markerline.set_marker(cast(Any, marker))
    for artist in (container.markerline, container.stemlines):
        artist.set(**line_options)


def _plot_objective(result: OptimizationResult) -> Callable[[np.ndarray], object]:
    """Select the saved optimization merit callback or the configured objective.

    If a merit callback was retained, return that callback.
    Otherwise return the problem objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    The result's ``evaluation_options`` records this policy.
    Later landscape evaluations can call user callbacks again without changing completed solver
    counts.
    Recorded scalar histories follow the method's evaluation policy at their full designs.
    """
    return result.merit_function if result.merit_function is not None else result.problem.objective


def _objective_grid(
    result: OptimizationResult,
    first: int,
    second: int,
    *,
    resolution: int,
    use_design_space_limits: bool,
    evaluate_objective: bool = True,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a scalar objective on a two-dimensional Cartesian grid.

    Vary the two selected coordinates and hold all others at the initial design.
    Clip grid coordinates to the actual bounds, even when display limits include padding.
    Require one finite scalar per grid point. If evaluation is disabled, return a zero-valued grid.
    Prefer the saved merit callback; otherwise evaluate the problem objective.
    Merit values combine objectives into one scalar and apply the saved constraint penalty policy.
    These later callback evaluations do not alter completed solver counts.

    The grid is a fixed coordinate slice. A projected path instead represents full recorded designs.
    When omitted coordinates change, a path point's recorded scalar can differ from its background
    value.
    The result's ``evaluation_options`` documents the saved scalarization and penalty policy.
    """
    policy = resource_policy or ResourceBudgetPolicy()
    count = _contour_sample_count(resolution)
    _preflight_plot(
        _PlotWork(
            samples=count,
            evaluations=count if evaluate_objective else 0,
            memory_bytes=count * (result.problem.bounds.dimension + 3) * 8 * 2,
        ),
        policy,
        operation="objective contour grid",
    )
    x_limits = _design_limits(result, first, use_design_space_limits=use_design_space_limits)
    y_limits = _design_limits(result, second, use_design_space_limits=use_design_space_limits)
    x_values = np.clip(
        np.linspace(*x_limits, int(resolution)),
        result.problem.bounds.lower[first],
        result.problem.bounds.upper[first],
    )
    y_values = np.clip(
        np.linspace(*y_limits, int(resolution)),
        result.problem.bounds.lower[second],
        result.problem.bounds.upper[second],
    )
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    grid = np.repeat(result.initial_point.reshape(1, -1), x_grid.size, axis=0)
    grid[:, first] = x_grid.reshape(-1)
    grid[:, second] = y_grid.reshape(-1)
    values = (
        _as_real_array(_plot_objective(result)(grid), name="objective").reshape(-1)
        if evaluate_objective
        else np.zeros(grid.shape[0])
    )
    if values.size != grid.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("objective must return one finite scalar per contour point.")
    return x_grid, y_grid, values.reshape(x_grid.shape)


def _set_design_axis_limits(
    axis: Axes, result: OptimizationResult, first: int, second: int
) -> None:
    """Set padded finite limits for the selected design coordinate.

    Resolve each selected coordinate through ``_design_limits`` and apply the results to x and y
    axes.
    """
    axis.set_xlim(*_design_limits(result, first))
    axis.set_ylim(*_design_limits(result, second))


def _design_limits(
    result: OptimizationResult,
    coordinate: int,
    *,
    use_design_space_limits: bool = True,
) -> tuple[float, float]:
    """Return finite display limits from problem bounds and recorded designs.

    If a bound is infinite, replace that display limit with the corresponding history extreme and
    five percent padding.
    Constant data use a finite fallback span. Fixed finite bounds also receive display padding.
    Grid callers clip sample points to the actual domain.
    If ``use_design_space_limits`` is false, use the history range with the constant-data fallback.
    These limits affect the figure only.
    """
    history = result.point_history[:, coordinate]
    history_lower, history_upper = float(np.min(history)), float(np.max(history))
    if not use_design_space_limits:
        return _finite_limits(history_lower, history_upper)
    lower = float(result.problem.bounds.lower[coordinate])
    upper = float(result.problem.bounds.upper[coordinate])
    if np.isfinite(lower) and np.isfinite(upper):
        return _finite_limits(lower, upper)
    if history_lower == history_upper:
        fallback_lower, fallback_upper = _finite_limits(history_lower, history_upper)
    else:
        padding = 0.05 * (history_upper - history_lower)
        fallback_lower, fallback_upper = history_lower - padding, history_upper + padding
    return (
        lower if np.isfinite(lower) else fallback_lower,
        upper if np.isfinite(upper) else fallback_upper,
    )


def _set_grid(axis: Axes, show_grid: bool | str) -> None:
    """Toggle and style an axes grid from the supplied plotting options.

    Boolean values directly enable or disable the grid.
    Text values support ``on``, ``off``, and ``minor``. The last also enables minor ticks and both
    grid scales.
    """
    if isinstance(show_grid, bool):
        axis.grid(show_grid)
        return
    normalized = show_grid.casefold()
    if normalized not in {"on", "off", "minor"}:
        raise ValueError("show_grid must be a boolean, 'on', 'off', or 'minor'.")
    if normalized == "minor":
        axis.minorticks_on()
        axis.grid(True, which="both")
    else:
        axis.grid(normalized == "on")


def _gradient_iterations(result: OptimizationResult) -> tuple[GradientIteration, ...]:
    """Return retained gradient iteration records in history order.

    Filter the retained history by ``GradientIteration`` type and preserve record order.
    """
    return tuple(item for item in result.history if isinstance(item, GradientIteration))


def _population_iterations(result: PopulationOptimizationResult) -> tuple[PopulationIteration, ...]:
    """Return retained population iteration records in history order.

    Filter the retained history by ``PopulationIteration`` type and preserve record order.
    """
    return tuple(item for item in result.history if isinstance(item, PopulationIteration))


def _population_start(
    result: PopulationOptimizationResult, frames: Sequence[PopulationIteration], frame: int
) -> np.ndarray:
    """Resolve an actual pre-step population, rejecting unavailable sparse transitions.

    Prefer the record's starting population.
    Otherwise use the initial population for iteration one or the preceding consecutive generation.
    Reject sparse transitions when their starting population cannot be reconstructed.
    """
    record = frames[frame]
    if record.starting_population is not None:
        return record.starting_population
    if record.iteration == 1:
        return result.initial_population
    if frame > 0 and frames[frame - 1].iteration + 1 == record.iteration:
        return frames[frame - 1].population
    raise ValueError("starting_population is required to plot a sparse population transition.")


def _constraint_grids(
    result: OptimizationResult,
    points: np.ndarray,
    constraints: Callable[[np.ndarray], object] | None,
    *,
    resource_policy: ResourceBudgetPolicy | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate inequality and equality constraints on a contour grid.

    Use an explicit callback or the problem's constraint evaluator.
    Normalize inequalities and equalities into separate matrices with one row per sample.
    Represent an absent constraint kind with zero columns.
    Check queried rows before the callback.
    Caller preflight counts combined objective and constraint work.
    """
    if constraints is not None or result.problem.constraints is not None:
        _preflight_plot(
            _PlotWork(samples=points.shape[0], evaluations=points.shape[0]),
            resource_policy or ResourceBudgetPolicy(),
            operation="constraint contour queries",
        )
    if constraints is None:
        if result.problem.constraints is None:
            return np.empty((points.shape[0], 0)), np.empty((points.shape[0], 0))
        values = result.problem.constraints.evaluate(points)
        return values.inequality, values.equality
    raw = constraints(points)
    if isinstance(raw, tuple):
        if len(raw) != 2:
            raise ValueError(
                "constraints must return inequalities or an (inequality, equality) pair."
            )
        inequality_raw, equality_raw = raw
    else:
        inequality_raw, equality_raw = raw, np.empty((points.shape[0], 0))
    inequality = normalize_constraint_matrix(
        inequality_raw, points.shape[0], name="inequality constraints"
    )
    equality = normalize_constraint_matrix(
        equality_raw, points.shape[0], name="equality constraints"
    )
    return inequality, equality


def _objective_gradient(result: OptimizationResult, point: np.ndarray) -> np.ndarray:
    """Evaluate a bounds-aware finite-difference objective gradient.

    Prefer the saved merit callback; otherwise apply finite differences to the problem objective.
    A merit value combines objectives into one scalar and applies the saved constraint penalty
    policy.
    The result's ``evaluation_options`` records that policy.
    Pass the problem bounds so derivative probes remain within the domain.
    These later callback evaluations do not alter completed solver counts.
    """
    return finite_difference_gradient(
        lambda value: float(
            np.asarray(_plot_objective(result)(value.reshape(1, -1))).reshape(-1)[0]
        ),
        point,
        bounds=result.problem.bounds,
    )


def _plot_spatial_line(
    axis: Axes,
    points: np.ndarray,
    options: Mapping[str, object],
) -> Line2D:
    """Create a two- or three-dimensional line for spatial optimization data.

    Use two coordinate columns for ordinary axes or three columns for spatial axes.
    """
    if points.shape[1] == 2:
        return axis.plot(points[:, 0], points[:, 1], **cast(dict[str, Any], dict(options)))[0]
    assert isinstance(axis, Axes3D)
    return cast(
        Line2D,
        axis.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            **cast(dict[str, Any], dict(options)),
        )[0],
    )


def _set_spatial_line(line: Line2D, points: np.ndarray) -> None:
    """Update a two- or three-dimensional line with sample coordinates.

    Replace x and y data. If points have three columns, also replace the z data.
    """
    line.set_data(points[:, 0], points[:, 1])
    if points.shape[1] == 3:
        cast(Any, line).set_3d_properties(points[:, 2])


def _spatial_quiver(
    axis: Axes,
    start: np.ndarray,
    delta: np.ndarray,
    options: Mapping[str, object],
) -> Artist:
    """Draw a two- or three-dimensional vector field at sampled points.

    Use coordinate-unit scaling in two dimensions and unnormalized vectors in three dimensions.
    The vector components therefore retain the requested plotted lengths.

    A quiver plot draws vector arrows at sample coordinates.
    Keeping coordinate-unit scaling makes arrow lengths represent the supplied components.
    """
    keyword_options = cast(dict[str, Any], dict(options))
    if start.size == 2:
        return axis.quiver(
            start[0],
            start[1],
            delta[0],
            delta[1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            **keyword_options,
        )
    assert isinstance(axis, Axes3D)
    return cast(
        Artist,
        axis.quiver(
            start[0],
            start[1],
            start[2],
            delta[0],
            delta[1],
            delta[2],
            normalize=False,
            **keyword_options,
        ),
    )


def _label_spatial_axis(axis: Axes, names: tuple[str, ...]) -> None:
    """Label spatial axes with resolved design-variable names.

    Assign x and y labels. If three names are supplied, also label the z axis.
    """
    axis.set_xlabel(names[0])
    axis.set_ylabel(names[1])
    if len(names) == 3:
        assert isinstance(axis, Axes3D)
        axis.set_zlabel(names[2])


def _set_spatial_limits(axis: Axes, result: OptimizationResult) -> None:
    """Set padded limits for each visible spatial coordinate.

    Resolve x and y display limits from the problem and history.
    For three-variable results, also resolve the z limits.
    """
    axis.set_xlim(*_design_limits(result, 0))
    axis.set_ylim(*_design_limits(result, 1))
    if result.problem.bounds.dimension == 3:
        assert isinstance(axis, Axes3D)
        axis.set_zlim(*_design_limits(result, 2))


def _finalize_plot(
    result: PlotResult, options: PlotOptions | None, default_filename: str
) -> PlotResult:
    """Apply local Matplotlib options and optionally save and close a figure.

    Apply styles to this figure, its data axes, and existing line artists.
    Estimate figure buffer memory before saving.
    If a save path is supplied, create its directory and export the figure.
    Close the figure only when saving occurred and the close option is enabled.
    """

    if options is None:
        return result
    if options.figure_options is not None:
        result.figure.set(**dict(options.figure_options))
    width, height = result.figure.get_size_inches()
    requested_dpi = (options.save_options or {}).get("dpi")
    if requested_dpi is None:
        requested_dpi = plt.rcParams["savefig.dpi"]
    effective_dpi = (
        result.figure.dpi
        if isinstance(requested_dpi, str) and requested_dpi == "figure"
        else requested_dpi
    )
    dpi = _as_real_scalar(effective_dpi, name="dpi")
    if not np.isfinite(dpi) or dpi <= 0.0:
        raise ValueError("dpi must be finite and positive")
    _preflight_plot(
        _PlotWork(memory_bytes=int(np.ceil(width * dpi)) * int(np.ceil(height * dpi)) * 4 * 2),
        options.resource_policy,
        operation="static figure buffers",
    )
    grid_mode = options.show_grid.casefold() if isinstance(options.show_grid, str) else None
    for axis in result.axes:
        if options.axes_options is not None:
            axis.set(**dict(options.axes_options))
        for line in axis.lines:
            if options.line_options is not None:
                line.set(**dict(options.line_options))
        axis.tick_params(labelsize=options.axis_font_size)
        axis.xaxis.label.set_fontsize(options.axis_font_size)
        axis.yaxis.label.set_fontsize(options.axis_font_size)
        axis.title.set_fontsize(options.title_font_size)
        if options.title_options is not None:
            axis.title.set(**dict(options.title_options))
        if options.xlabel_options is not None:
            axis.xaxis.label.set(**dict(options.xlabel_options))
        if options.ylabel_options is not None:
            axis.yaxis.label.set(**dict(options.ylabel_options))
        if isinstance(axis, Axes3D) and options.zlabel_options is not None:
            axis.zaxis.label.set(**dict(options.zlabel_options))
        if grid_mode == "minor":
            axis.minorticks_on()
            axis.grid(True, which="both")
        else:
            axis.grid(
                options.show_grid if isinstance(options.show_grid, bool) else grid_mode == "on"
            )
        legend = axis.get_legend()
        if legend is not None and options.legend_options is not None:
            legend.remove()
            axis.legend(**dict(options.legend_options))
    result.figure.tight_layout()
    if options.save_path is not None:
        target = Path(options.save_path)
        if target.suffix == "":
            target = target / default_filename
        target.parent.mkdir(parents=True, exist_ok=True)
        result.figure.savefig(
            target, **({} if options.save_options is None else options.save_options)
        )
        if options.close_after_saving:
            plt.close(result.figure)
    return result


def _plot_contour_and_path(result: OptimizationResult, axis: Axes, names: tuple[str, ...]) -> None:
    """Draw a scalar contour field and overlay the optimization path.

    Evaluate a 100-by-100 objective grid, then overlay the recorded path.
    If constraints exist, draw their zero residual contours on the same axes.
    """
    x_grid, y_grid, values = _objective_grid(
        result, 0, 1, resolution=100, use_design_space_limits=True
    )
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    axis.contour(x_grid, y_grid, values, levels=12)
    path = result.point_history
    axis.plot(path[:, 0], path[:, 1], marker="o")
    if result.problem.constraints is not None:
        residuals = result.problem.constraints.evaluate(points)
        for index in range(residuals.inequality.shape[1]):
            axis.contour(
                x_grid,
                y_grid,
                residuals.inequality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                colors="tab:red",
            )
        for index in range(residuals.equality.shape[1]):
            axis.contour(
                x_grid,
                y_grid,
                residuals.equality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                colors="tab:blue",
            )
    axis.set_xlabel(names[0])
    axis.set_ylabel(names[1])
    axis.grid(True)


def _finite_limits(lower: float, upper: float) -> tuple[float, float]:
    """Return finite padded limits, using a fallback span for constant data.

    Keep unequal limits unchanged.
    For equal limits, add a half-width of five percent of ``max(1, abs(lower))``.
    """
    if lower != upper:
        return lower, upper
    half_width = 0.05 * max(1.0, abs(lower))
    return lower - half_width, upper + half_width
