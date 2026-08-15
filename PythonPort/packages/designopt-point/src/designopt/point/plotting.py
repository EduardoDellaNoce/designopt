"""Generic and algorithm-specific Matplotlib visualization of optimization traces.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from time import sleep
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from designopt.point.bayesian import GaussianProcess
from designopt.point.results import (
    BayesianOptimizationResult,
    ConstrainedIteration,
    GradientIteration,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    PopulationIteration,
    PopulationOptimizationResult,
)
from matplotlib.animation import AbstractMovieWriter, FuncAnimation, writers
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.container import StemContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d.axes3d import Axes3D

type HistoryRenderer = Literal[
    "line",
    "plot",
    "stairs",
    "stem",
    "semilogx",
    "semilogy",
    "loglog",
]


@dataclass(frozen=True, slots=True)
class SliderOptions:
    """Geometry and initial-state policy for an iteration slider.

    Attributes
    ----------
    enabled : bool
        Configured enabled.
    left : float
        Configured left.
    bottom : float
        Configured bottom.
    width : float
        Configured width.
    height : float
        Configured height.
    label : str
        Configured label.
    initial_frame : Literal['first', 'last'] | int
        Configured initial frame.
    """

    enabled: bool = True
    left: float = 0.1
    bottom: float = 0.04
    width: float = 0.8
    height: float = 0.04
    label: str = "Iteration"
    initial_frame: Literal["first", "last"] | int = "last"

    def __post_init__(self) -> None:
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


@dataclass(frozen=True, slots=True)
class AnimationOptions:
    """Animation, frame-export, writer, slider, and pacing policy.

    Attributes
    ----------
    frames_per_second : float
        Configured frames per second.
    slider : SliderOptions
        Configured slider.
    save_path : str | Path | None
        Configured save path.
    individual_frames_path : str | Path | None
        Configured individual frames path.
    selected_frames : tuple[int, ...] | None
        Configured selected frames.
    frame_filename : str
        Configured frame filename.
    frame_save_options : Mapping[str, object] | None
        Configured frame save options.
    writer : str | AbstractMovieWriter | None
        Configured writer.
    writer_options : Mapping[str, object] | None
        Configured writer options.
    dpi : int
        Configured dpi.
    pause_between_frames : bool
        Configured pause between frames.
    """

    frames_per_second: float = 5.0
    slider: SliderOptions = SliderOptions()
    save_path: str | Path | None = None
    individual_frames_path: str | Path | None = None
    selected_frames: tuple[int, ...] | None = None
    frame_filename: str = "frame_{frame:04d}.png"
    frame_save_options: Mapping[str, object] | None = None
    writer: str | AbstractMovieWriter | None = None
    writer_options: Mapping[str, object] | None = None
    dpi: int = 100
    pause_between_frames: bool = False

    def __post_init__(self) -> None:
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


@dataclass(frozen=True, slots=True)
class ProgressStyleOptions:
    """Algorithm-specific Matplotlib artist option mappings.

    Behavioral choices remain typed function parameters.  These mappings
    intentionally cover only artist styling, for which Matplotlib keyword
    dictionaries are the native extension mechanism.

    Attributes
    ----------
    contour : Mapping[str, object] | None
        Configured contour.
    surface : Mapping[str, object] | None
        Configured surface.
    surface_scatter : Mapping[str, object] | None
        Configured surface scatter.
    current_population : Mapping[str, object] | None
        Configured current population.
    next_population : Mapping[str, object] | None
        Configured next population.
    final_population : Mapping[str, object] | None
        Configured final population.
    optimum_candidate : Mapping[str, object] | None
        Configured optimum candidate.
    path : Mapping[str, object] | None
        Configured path.
    objective_line : Mapping[str, object] | None
        Configured objective line.
    direction_arrow : Mapping[str, object] | None
        Configured direction arrow.
    initial_point : Mapping[str, object] | None
        Configured initial point.
    intermediate_point : Mapping[str, object] | None
        Configured intermediate point.
    final_point : Mapping[str, object] | None
        Configured final point.
    gradient_arrow : Mapping[str, object] | None
        Configured gradient arrow.
    search_direction_arrow : Mapping[str, object] | None
        Configured search direction arrow.
    inequality_constraint : Mapping[str, object] | None
        Configured inequality constraint.
    equality_constraint : Mapping[str, object] | None
        Configured equality constraint.
    line_search_curve : Mapping[str, object] | None
        Configured line search curve.
    bracketing_point : Mapping[str, object] | None
        Configured bracketing point.
    sectioning_point : Mapping[str, object] | None
        Configured sectioning point.
    accepted_point : Mapping[str, object] | None
        Configured accepted point.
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
    inequality_constraint: Mapping[str, object] | None = None
    equality_constraint: Mapping[str, object] | None = None
    line_search_curve: Mapping[str, object] | None = None
    bracketing_point: Mapping[str, object] | None = None
    sectioning_point: Mapping[str, object] | None = None
    accepted_point: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{field_name} must be a mapping when supplied.")


@dataclass(frozen=True, slots=True)
class PlotResult:
    """A created Matplotlib figure and its axes.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing the rendered axes.
    axes : tuple[Axes, ...]
        Axes populated by the plotting routine.
    """

    figure: Figure
    axes: tuple[Axes, ...]


@dataclass(frozen=True, slots=True)
class PlotOptions:
    """Reusable high-level figure styling and export policy.

    Matplotlib keyword mappings hold the option bundles and keep figure, line, axes,
    legend, and save choices separate.
    A suffix-less ``save_path`` is treated as a folder and receives the plotting
    function's descriptive default filename.

    Attributes
    ----------
    save_path : str | Path | None
        Configured save path.
    close_after_saving : bool
        Configured close after saving.
    figure_options : Mapping[str, Any] | None
        Configured figure options.
    save_options : Mapping[str, Any] | None
        Configured save options.
    line_options : Mapping[str, Any] | None
        Configured line options.
    axes_options : Mapping[str, Any] | None
        Configured axes options.
    legend_options : Mapping[str, Any] | None
        Configured legend options.
    title_options : Mapping[str, Any] | None
        Configured title options.
    xlabel_options : Mapping[str, Any] | None
        Configured xlabel options.
    ylabel_options : Mapping[str, Any] | None
        Configured ylabel options.
    zlabel_options : Mapping[str, Any] | None
        Configured zlabel options.
    show_grid : bool | str
        Configured show grid.
    axis_font_size : float
        Configured axis font size.
    title_font_size : float
        Configured title font size.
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

    def __post_init__(self) -> None:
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


@dataclass(slots=True)
class AnimationController:
    """Reusable Matplotlib animation, optional slider, and export controller.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing the rendered axes.
    animation : FuncAnimation
        Stored animation.
    frame_count : int
        Stored frame count.
    update : Callable[[int], Sequence[Artist]]
        Stored update.
    slider : Slider | None
        Stored slider.
    current_frame : int
        Stored current frame.
    export_frames : tuple[int, ...]
        Stored export frames.
    pause_seconds : float
        Stored pause seconds.
    """

    figure: Figure
    animation: FuncAnimation
    frame_count: int
    update: Callable[[int], Sequence[Artist]]
    slider: Slider | None = None
    current_frame: int = 0
    export_frames: tuple[int, ...] = ()
    pause_seconds: float = 0.0

    def set_frame(self, frame: int) -> tuple[Artist, ...]:
        """Update the figure to one zero-based frame and synchronize the slider.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Artists returned by the frame-update callback after synchronization.

        """

        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError("frame must be an integer.")
        if not 0 <= frame < self.frame_count:
            raise IndexError("frame is outside the animation range.")
        self.current_frame = int(frame)
        artists = tuple(self.update(self.current_frame))
        if self.slider is not None and round(self.slider.val) != self.current_frame:
            self.slider.set_val(self.current_frame)
        self.figure.canvas.draw_idle()
        if self.pause_seconds > 0.0:
            sleep(self.pause_seconds)
        return artists

    def save(
        self,
        path: str | Path,
        *,
        frames_per_second: float = 5.0,
        dpi: int = 100,
        writer: str | AbstractMovieWriter | None = None,
        writer_options: Mapping[str, object] | None = None,
    ) -> Path:
        """Export GIF or video through an available Matplotlib animation writer.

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
            Additional options passed to the animation writer.

        Returns
        -------
        Path
            Resolved path of the saved animation file.

        """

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
                fps=max(1, round(frames_per_second)),
                **cast(dict[str, Any], dict(writer_options)),
            )
        self.animation.save(
            target,
            writer=effective_writer,
            fps=(
                None
                if isinstance(effective_writer, AbstractMovieWriter)
                else max(1, round(frames_per_second))
            ),
            dpi=int(dpi),
        )
        return target


def _artist_options(
    defaults: Mapping[str, object],
    overrides: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge artist-specific keyword options with immutable defaults."""
    options = dict(defaults)
    if overrides is not None:
        options.update(overrides)
    return cast(dict[str, Any], options)


def _variable_names(dimension: int, names: Sequence[str] | None) -> tuple[str, ...]:
    """Resolve user labels or generate one-based design-variable names."""
    resolved = (
        tuple(names) if names is not None else tuple(f"x_{index + 1}" for index in range(dimension))
    )
    if len(resolved) != dimension or any(not isinstance(name, str) for name in resolved):
        raise ValueError("variable names must contain one text label per problem dimension.")
    return resolved


def _history_renderer(renderer: str) -> HistoryRenderer:
    """Dispatch a recorded result to the renderer for its history type."""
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
    """Render each configured history on its matching axes."""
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
    """Apply consistent colors and markers to a Matplotlib stem container."""
    line_options = dict(options)
    marker = line_options.pop("marker", None)
    if marker is not None:
        container.markerline.set_marker(cast(Any, marker))
    for artist in (container.markerline, container.stemlines):
        artist.set(**line_options)


def _objective_grid(
    result: OptimizationResult,
    first: int,
    second: int,
    *,
    resolution: int,
    use_design_space_limits: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a scalar objective on a two-dimensional Cartesian grid."""
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)):
        raise TypeError("contour_resolution must be an integer.")
    if resolution < 2:
        raise ValueError("contour_resolution must be at least two.")
    if use_design_space_limits:
        x_limits = _finite_limits(
            result.problem.bounds.lower[first], result.problem.bounds.upper[first]
        )
        y_limits = _finite_limits(
            result.problem.bounds.lower[second], result.problem.bounds.upper[second]
        )
    else:
        history = result.point_history
        x_limits = _finite_limits(
            float(np.min(history[:, first])), float(np.max(history[:, first]))
        )
        y_limits = _finite_limits(
            float(np.min(history[:, second])), float(np.max(history[:, second]))
        )
    x_values = np.linspace(*x_limits, int(resolution))
    y_values = np.linspace(*y_limits, int(resolution))
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    grid = np.repeat(result.initial_x.reshape(1, -1), x_grid.size, axis=0)
    grid[:, first] = x_grid.reshape(-1)
    grid[:, second] = y_grid.reshape(-1)
    values = np.asarray(result.problem.objective(grid), dtype=np.float64).reshape(-1)
    if values.size != grid.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("objective must return one finite scalar per contour point.")
    return x_grid, y_grid, values.reshape(x_grid.shape)


def _set_design_axis_limits(
    axis: Axes, result: OptimizationResult, first: int, second: int
) -> None:
    """Set padded finite limits for the selected design coordinate."""
    axis.set_xlim(
        *_finite_limits(result.problem.bounds.lower[first], result.problem.bounds.upper[first])
    )
    axis.set_ylim(
        *_finite_limits(result.problem.bounds.lower[second], result.problem.bounds.upper[second])
    )


def _set_grid(axis: Axes, show_grid: bool | str) -> None:
    """Toggle and style an axes grid from the supplied plotting options."""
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
    """Return iteration indices represented by a gradient history."""
    return tuple(item for item in result.history if isinstance(item, GradientIteration))


def _population_iterations(result: PopulationOptimizationResult) -> tuple[PopulationIteration, ...]:
    """Return iteration indices represented by a population history."""
    return tuple(item for item in result.history if isinstance(item, PopulationIteration))


def _constraint_grids(
    result: OptimizationResult,
    points: np.ndarray,
    constraints: Callable[[np.ndarray], object] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate inequality and equality constraints on a contour grid."""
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
    inequality = _constraint_matrix(inequality_raw, points.shape[0], "inequality constraints")
    equality = _constraint_matrix(equality_raw, points.shape[0], "equality constraints")
    return inequality, equality


def _constraint_matrix(value: object, rows: int, name: str) -> np.ndarray:
    """Concatenate one constraint kind into a sample-by-constraint matrix."""
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return np.empty((rows, 0), dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] != rows or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be finite with one row per grid point.")
    return array


def _objective_gradient(result: OptimizationResult, point: np.ndarray) -> np.ndarray:
    """Obtain the objective gradient from history or finite differences."""
    point_array = np.asarray(point, dtype=np.float64).reshape(-1)
    scale = np.maximum(1.0, np.abs(point_array))
    step = np.cbrt(np.finfo(np.float64).eps) * scale
    plus = np.repeat(point_array.reshape(1, -1), point_array.size, axis=0)
    minus = plus.copy()
    indices = np.arange(point_array.size)
    plus[indices, indices] += step
    minus[indices, indices] -= step
    plus_values = np.asarray(result.problem.objective(plus), dtype=np.float64).reshape(-1)
    minus_values = np.asarray(result.problem.objective(minus), dtype=np.float64).reshape(-1)
    if plus_values.size != point_array.size or minus_values.size != point_array.size:
        raise ValueError("objective must return one scalar per gradient sample.")
    return np.asarray((plus_values - minus_values) / (2.0 * step), dtype=np.float64)


def _plot_spatial_line(
    axis: Axes,
    points: np.ndarray,
    options: Mapping[str, object],
) -> Line2D:
    """Create a two- or three-dimensional line for spatial optimization data."""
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
    """Update a two- or three-dimensional line with sample coordinates."""
    line.set_data(points[:, 0], points[:, 1])
    if points.shape[1] == 3:
        cast(Any, line).set_3d_properties(points[:, 2])


def _spatial_quiver(
    axis: Axes,
    start: np.ndarray,
    delta: np.ndarray,
    options: Mapping[str, object],
) -> Artist:
    """Draw a two- or three-dimensional vector field at sampled points."""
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
    """Label spatial axes with resolved design-variable names."""
    axis.set_xlabel(names[0])
    axis.set_ylabel(names[1])
    if len(names) == 3:
        assert isinstance(axis, Axes3D)
        axis.set_zlabel(names[2])


def _set_spatial_limits(axis: Axes, result: OptimizationResult) -> None:
    """Set padded limits for each visible spatial coordinate."""
    axis.set_xlim(*_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0]))
    axis.set_ylim(*_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1]))
    if result.problem.bounds.dimension == 3:
        assert isinstance(axis, Axes3D)
        axis.set_zlim(
            *_finite_limits(result.problem.bounds.lower[2], result.problem.bounds.upper[2])
        )


def plot_results(
    result: OptimizationResult,
    *,
    variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
) -> PlotResult:
    """Plot design-variable and objective histories for any optimizer result.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing ``point_history`` and ``objective_history``;
        its problem supplies bounds and the objective for an optional contour.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    show_contour : bool
        Whether to draw the objective contour background.

    Returns
    -------
    PlotResult
        Figure with design-variable and objective-history axes and, for a
        two-variable problem when requested, a contour/path axis.

    """

    dimension = result.problem.bounds.dimension
    names = variable_names or tuple(f"x_{index + 1}" for index in range(dimension))
    if len(names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    panel_count = 3 if dimension == 2 and show_contour else 2
    figure, axes_array = plt.subplots(1, panel_count, figsize=(5.0 * panel_count, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    history = result.point_history
    iterations = np.arange(history.shape[0])
    for index in range(dimension):
        axes[0].plot(iterations, history[:, index], marker="o", label=names[index])
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Design variable")
    axes[0].grid(True)
    axes[0].legend()
    axes[1].plot(iterations, result.objective_history, marker="o")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Objective")
    axes[1].grid(True)
    if panel_count == 3:
        _plot_contour_and_path(result, axes[2], names)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


def plot_population(result: PopulationOptimizationResult) -> PlotResult:
    """Plot initial and final population projections plus best-value convergence.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Population result providing initial/final populations and best-objective history.

    Returns
    -------
    PlotResult
        Figure containing population-projection and best-objective axes.

    """

    dimension = result.problem.bounds.dimension
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array).reshape(-1))
    if dimension == 1:
        axes[0].scatter(
            result.initial_population[:, 0],
            np.zeros(result.initial_population.shape[0]),
            label="initial",
        )
        axes[0].scatter(
            result.final_population[:, 0], np.ones(result.final_population.shape[0]), label="final"
        )
    else:
        axes[0].scatter(
            result.initial_population[:, 0], result.initial_population[:, 1], label="initial"
        )
        axes[0].scatter(result.final_population[:, 0], result.final_population[:, 1], label="final")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(result.objective_history, marker="o")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Best objective")
    axes[1].grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


def animate_population(
    result: PopulationOptimizationResult, *, interval: int = 200
) -> FuncAnimation:
    """Create a pairwise population animation from recorded population iterations.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Population result whose ``PopulationIteration`` records supply animation frames.
    interval : int
        Delay between frames in milliseconds.

    Returns
    -------
    FuncAnimation
        Animation object or controller for selecting, saving, and replaying frames.

    """

    if result.problem.bounds.dimension < 2:
        raise ValueError("population animation requires at least two dimensions.")
    frames = [item for item in result.history if isinstance(item, PopulationIteration)]
    figure, axis = plt.subplots()
    scatter = axis.scatter([], [])
    axis.set_xlim(*_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0]))
    axis.set_ylim(*_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1]))
    axis.grid(True)

    def update(frame: int) -> tuple[PathCollection]:
        """Update the artists for the requested animation frame.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[PathCollection]
            The updated population scatter collection.

        """
        population = frames[frame].population
        scatter.set_offsets(population[:, :2])
        axis.set_title(f"Iteration {frames[frame].iteration}")
        return (scatter,)

    return FuncAnimation(figure, update, frames=len(frames), interval=interval, blit=False)


def plot_gradients(result: OptimizationResult) -> PlotResult:
    """Plot gradient norms and accepted step sizes for a local result.

    Parameters
    ----------
    result : OptimizationResult
        Local result whose history contains ``GradientIteration`` gradient
        vectors and accepted step sizes.

    Returns
    -------
    PlotResult
        Figure with gradient-norm and accepted-step-size axes.

    """

    gradient_steps = [item for item in result.history if isinstance(item, GradientIteration)]
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array).reshape(-1))
    axes[0].plot(
        [item.iteration for item in gradient_steps],
        [np.linalg.norm(item.gradient) for item in gradient_steps],
        marker="o",
    )
    axes[0].set_ylabel("Gradient norm")
    axes[1].plot(
        [item.iteration for item in gradient_steps],
        [item.step_size for item in gradient_steps],
        marker="o",
    )
    axes[1].set_ylabel("Step size")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=axes)


def plot_line_search(result: OptimizationResult, iteration: int = -1) -> PlotResult:
    """Plot all objective samples made by one recorded line search.

    Parameters
    ----------
    result : OptimizationResult
        Local result containing ``GradientIteration`` records with line-search traces.
    iteration : int
        Index into the retained gradient iterations; negative indices follow
        normal Python sequence semantics.

    Returns
    -------
    PlotResult
        Figure with sampled objective values and the accepted-step reference line.

    """

    gradient_steps = [item for item in result.history if isinstance(item, GradientIteration)]
    if not gradient_steps:
        raise ValueError("result has no gradient line-search trace.")
    step = gradient_steps[iteration]
    if step.line_search is None:
        raise ValueError("selected iteration has no line-search trace.")
    figure, axis = plt.subplots()
    axis.plot(
        [item.step_size for item in step.line_search.iterations],
        [
            np.nan if item.objective is None else item.objective
            for item in step.line_search.iterations
        ],
        marker="o",
    )
    axis.axvline(step.line_search.step_size, linestyle="--", color="tab:red")
    axis.set_xlabel("Step size")
    axis.set_ylabel("Objective")
    axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


def plot_bayesian(result: BayesianOptimizationResult) -> PlotResult:
    """Plot a one-dimensional Bayesian surrogate, uncertainty, and samples.

    Parameters
    ----------
    result : BayesianOptimizationResult
        One-dimensional Bayesian result containing a native ``GaussianProcess``
        and its evaluated points/objectives.

    Returns
    -------
    PlotResult
        Figure with posterior mean, 95-percent uncertainty band, and evaluated samples.

    """

    if result.problem.bounds.dimension != 1:
        raise ValueError("Bayesian surrogate plotting currently requires one dimension.")
    model = result.surrogate
    if not isinstance(model, GaussianProcess):
        raise TypeError("result surrogate is not a GaussianProcess.")
    grid = np.linspace(result.problem.bounds.lower[0], result.problem.bounds.upper[0], 400).reshape(
        -1, 1
    )
    prediction = model.predict(grid)
    figure, axis = plt.subplots()
    axis.plot(grid[:, 0], prediction.mean, label="surrogate")
    axis.fill_between(
        grid[:, 0],
        prediction.mean - 1.96 * prediction.standard_deviation,
        prediction.mean + 1.96 * prediction.standard_deviation,
        alpha=0.25,
        label="95% interval",
    )
    axis.scatter(result.evaluated_points[:, 0], result.evaluated_objectives, label="evaluated")
    axis.legend()
    axis.grid(True)
    figure.tight_layout()
    return PlotResult(figure=figure, axes=(axis,))


def plot_point_optimization_results(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
    show_surface: bool = True,
    show_surface_scatter: bool = False,
    show_constraints: bool = True,
    constraints: Callable[[np.ndarray], object] | None = None,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    use_design_space_as_axis_limits: bool = True,
    line_type: HistoryRenderer = "line",
    subplot_structure: Literal["horizontal", "vertical", "separate"] = "horizontal",
    gradient_arrow_scale: float = 0.25,
    make_individual_design_variable_plots: bool = False,
    make_normalized_design_variable_plots: bool = False,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Create a comprehensive native scalar-optimization result dashboard.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing design/objective histories, problem bounds,
        objective callback, and optional nonlinear constraints.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates.
    show_contour : bool
        Whether to draw the objective contour background.
    show_surface : bool
        Add a three-dimensional objective surface for a two-variable problem.
    show_surface_scatter : bool
        Overlay sampled objective-history points on the surface panel.
    show_constraints : bool
        Draw zero-level constraint boundaries on the two-dimensional contour panel.
    constraints : Callable[[np.ndarray], object] | None
        Constraint callbacks or evaluated constraint values.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    subplot_structure : Literal['horizontal', 'vertical', 'separate']
        Arrange panels in a row, in a column, or on separate figures.
    gradient_arrow_scale : float
        Nonnegative multiplier for gradient-history arrows on the contour.
    make_individual_design_variable_plots : bool
        Add value and relative-error panels for every design variable.
    make_normalized_design_variable_plots : bool
        Add combined normalized-value and normalized-error panels.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for paths, points, gradients, populations, and contours.
    plot_options : PlotOptions | None
        Finalization controls for grid visibility, title, size, saving, and closing.

    Returns
    -------
    PlotResult
        Dashboard figure and all generated axes, or the primary figure/axes when
        separate auxiliary figures are requested.

    """

    history = result.point_history
    dimension = history.shape[1]
    names = _variable_names(dimension, design_variable_names)
    renderer = _history_renderer(line_type)
    normalized_structure = subplot_structure.casefold()
    if normalized_structure not in {"horizontal", "vertical", "separate"}:
        raise ValueError("subplot_structure must be 'horizontal', 'vertical', or 'separate'.")
    if not np.isfinite(gradient_arrow_scale) or gradient_arrow_scale < 0.0:
        raise ValueError("gradient_arrow_scale must be finite and nonnegative.")
    styles = style_options or ProgressStyleOptions()
    has_constraints = show_constraints and (
        constraints is not None or result.problem.constraints is not None
    )
    panels: list[tuple[str, int | None]] = [("design_history", None), ("objective_history", None)]
    if make_normalized_design_variable_plots:
        panels.extend((("normalized", None), ("normalized_error", None)))
    if make_individual_design_variable_plots:
        for variable_index in range(dimension):
            panels.extend((("individual", variable_index), ("individual_error", variable_index)))
    if dimension == 2 and (show_contour or has_constraints):
        panels.append(("contour", None))
    if dimension == 2 and show_surface:
        panels.append(("surface", None))

    panel_count = len(panels)
    if normalized_structure == "vertical":
        rows, columns = panel_count, 1
    elif normalized_structure == "separate":
        columns = min(2, panel_count)
        rows = int(np.ceil(panel_count / columns))
    else:
        rows, columns = 1, panel_count
    figure = plt.figure(figsize=(5.0 * columns, 4.0 * rows))
    axes_list: list[Axes] = []
    iterations = np.arange(history.shape[0], dtype=np.float64)
    width = result.problem.bounds.width.copy()
    variable_dimension = width != 0.0
    safe_width = width.copy()
    safe_width[~variable_dimension] = 1.0
    normalized = (history - result.problem.bounds.lower) / safe_width
    normalized[:, ~variable_dimension] = 0.0
    contour_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if dimension == 2 and (show_contour or show_surface or has_constraints):
        contour_data = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
            use_design_space_limits=contour_use_design_space_limits,
        )

    for panel_index, (panel, variable) in enumerate(panels, start=1):
        projection = "3d" if panel == "surface" else None
        axis = figure.add_subplot(rows, columns, panel_index, projection=projection)
        axes_list.append(axis)
        line_options = _artist_options({"marker": "o"}, styles.path)
        if panel == "design_history":
            _plot_history(axis, iterations, history, line_type=renderer, options=line_options)
            for line, name in zip(axis.lines, names, strict=False):
                line.set_label(name)
            axis.set_ylabel("Design variable")
            axis.legend()
        elif panel == "objective_history":
            objective_values = result.objective_history
            _plot_history(
                axis,
                iterations,
                np.column_stack((objective_values, result.fun - objective_values)),
                line_type=renderer,
                options=line_options,
            )
            for line, label in zip(axis.lines, ("Objective", "Final-value error"), strict=False):
                line.set_label(label)
            axis.set_ylabel("Objective")
            axis.legend()
        elif panel == "normalized":
            _plot_history(axis, iterations, normalized, line_type=renderer, options=line_options)
            for line, name in zip(axis.lines, names, strict=False):
                line.set_label(name)
            axis.set_ylim(0.0, 1.0)
            axis.set_ylabel("Normalized design variable")
            axis.legend()
        elif panel == "normalized_error":
            _plot_history(
                axis,
                iterations,
                normalized[-1] - normalized,
                line_type=renderer,
                options=line_options,
            )
            axis.set_ylabel("Normalized design error")
        elif panel in {"individual", "individual_error"}:
            assert variable is not None
            values = history[:, variable]
            if panel == "individual_error":
                values = history[-1, variable] - values
                axis.set_ylabel(f"Error in {names[variable]}")
            else:
                axis.set_ylabel(names[variable])
                if use_design_space_as_axis_limits:
                    axis.set_ylim(
                        *_finite_limits(
                            result.problem.bounds.lower[variable],
                            result.problem.bounds.upper[variable],
                        )
                    )
            _plot_history(axis, iterations, values, line_type=renderer, options=line_options)
        elif panel == "contour":
            assert contour_data is not None
            x_grid, y_grid, objective_grid = contour_data
            if show_contour:
                contour = axis.contour(
                    x_grid,
                    y_grid,
                    objective_grid,
                    levels=contour_levels,
                    **_artist_options({}, styles.contour),
                )
                figure.colorbar(contour, ax=axis, label="Objective")
            if has_constraints:
                grid_points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
                inequality, equality = _constraint_grids(result, grid_points, constraints)
                for index in range(inequality.shape[1]):
                    axis.contour(
                        x_grid,
                        y_grid,
                        inequality[:, index].reshape(x_grid.shape),
                        levels=[0.0],
                        **_artist_options(
                            {"colors": "tab:red", "linewidths": 2.0},
                            styles.inequality_constraint,
                        ),
                    )
                for index in range(equality.shape[1]):
                    axis.contour(
                        x_grid,
                        y_grid,
                        equality[:, index].reshape(x_grid.shape),
                        levels=[0.0],
                        **_artist_options(
                            {"colors": "tab:blue", "linewidths": 2.0},
                            styles.equality_constraint,
                        ),
                    )
            span = result.problem.bounds.width[:2]
            start = result.problem.bounds.lower[:2] + 0.1 * span
            gradient = _objective_gradient(result, start)[:2]
            norm = float(np.linalg.norm(gradient))
            direction = np.zeros(2) if norm == 0.0 else gradient / norm
            delta = gradient_arrow_scale * span * direction
            axis.quiver(
                start[0],
                start[1],
                delta[0],
                delta[1],
                angles="xy",
                scale_units="xy",
                scale=1.0,
                label="Gradient",
                **_artist_options({"color": "black"}, styles.gradient_arrow),
            )
            axis.plot(history[:, 0], history[:, 1], **line_options)
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            if use_design_space_as_axis_limits:
                _set_design_axis_limits(axis, result, 0, 1)
        else:
            assert contour_data is not None and isinstance(axis, Axes3D)
            x_grid, y_grid, objective_grid = contour_data
            axis.plot_surface(
                x_grid,
                y_grid,
                objective_grid,
                **_artist_options({"edgecolor": "none", "cmap": "jet"}, styles.surface),
            )
            if show_surface_scatter:
                axis.scatter(
                    history[:, 0],
                    history[:, 1],
                    result.objective_history,
                    **_artist_options({}, styles.surface_scatter),
                )
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            axis.set_zlabel("Objective")
            if use_design_space_as_axis_limits:
                axis.set_xlim(
                    *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
                )
                axis.set_ylim(
                    *_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1])
                )

        if panel not in {"contour", "surface"}:
            axis.set_xlabel("Iteration")
        _set_grid(axis, True if plot_options is None else plot_options.show_grid)

    axes = tuple(axes_list)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure=figure, axes=axes), plot_options, "optimization_results.png"
    )


def plot_point_optimization_contour_2d(
    objective: Callable[[np.ndarray], object],
    bounds: object,
    *,
    figure: Figure | None = None,
    grid_relative_step_size: float = 0.01,
    contour_levels: int | Sequence[float] = 10,
    design_variable_names: tuple[str, str] | None = None,
    contour_options: Mapping[str, Any] | None = None,
    axis_font_size: float = 14.0,
    show_colorbar: bool = True,
    equal_aspect: bool = True,
    show_grid: bool | str = True,
    use_design_space_as_axis_limits: bool = True,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a bounded two-dimensional scalar objective contour.

    Parameters
    ----------
    objective : Callable[[np.ndarray], object]
        Objective callback evaluated at sample-major points.
    bounds : object
        Two-dimensional :class:`Bounds` defining the evaluation grid.
    figure : Figure | None
        Matplotlib figure containing the rendered artists.
    grid_relative_step_size : float
        Grid spacing as a fraction of each bound width, in ``(0, 1]``.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates.
    contour_options : Mapping[str, Any] | None
        Keyword options forwarded to :meth:`matplotlib.axes.Axes.contour`.
    axis_font_size : float
        Positive font size for the two coordinate labels.
    show_colorbar : bool
        Add an objective-value colorbar to the contour axes.
    equal_aspect : bool
        Display equal physical scaling for both design coordinates.
    show_grid : bool | str
        Whether to display axes grid lines.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    plot_options : PlotOptions | None
        Finalization controls for title, size, saving, grid policy, and closing.

    Returns
    -------
    PlotResult
        Figure and contour axes, reusing ``figure`` when it was supplied.

    """

    from designopt.point.problem import Bounds

    if not isinstance(bounds, Bounds) or bounds.dimension != 2:
        raise ValueError("bounds must be a two-dimensional Bounds instance.")
    if not 0.0 < grid_relative_step_size <= 1.0:
        raise ValueError("grid_relative_step_size must lie in (0, 1].")
    if not np.isfinite(axis_font_size) or axis_font_size <= 0.0:
        raise ValueError("axis_font_size must be finite and positive.")
    count = max(2, int(np.ceil(1.0 / grid_relative_step_size)) + 1)
    x_values = np.linspace(bounds.lower[0], bounds.upper[0], count)
    y_values = np.linspace(bounds.lower[1], bounds.upper[1], count)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    values = np.asarray(objective(points), dtype=np.float64).reshape(-1)
    if values.size != points.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("objective must return one finite scalar per grid point.")
    created = plt.figure() if figure is None else figure
    existing_axes = tuple(axis for axis in created.axes if not isinstance(axis, Axes3D))
    axis = existing_axes[-1] if existing_axes else created.add_subplot(111)
    contour = axis.contour(
        x_grid,
        y_grid,
        values.reshape(x_grid.shape),
        levels=contour_levels,
        **({} if contour_options is None else contour_options),
    )
    names = design_variable_names or ("x_1", "x_2")
    if len(names) != 2:
        raise ValueError("design_variable_names must contain two labels.")
    axis.set_xlabel(names[0], fontsize=axis_font_size)
    axis.set_ylabel(names[1], fontsize=axis_font_size)
    if use_design_space_as_axis_limits:
        axis.set_xlim(*_finite_limits(bounds.lower[0], bounds.upper[0]))
        axis.set_ylim(*_finite_limits(bounds.lower[1], bounds.upper[1]))
    if equal_aspect:
        axis.set_aspect("equal", adjustable="box")
    _set_grid(axis, show_grid)
    if show_colorbar:
        created.colorbar(contour, ax=axis, label="Objective")
    created.tight_layout()
    return _finalize_plot(PlotResult(created, (axis,)), plot_options, "objective_contour.png")


def plot_objective_value_progress_2d(
    result: OptimizationResult,
    *,
    algorithm: str | None = None,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    include_legend: bool = True,
    include_arrow: bool = True,
    arrow_scale: float = 0.01,
    line_type: HistoryRenderer = "line",
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    variable_names: tuple[str, str] | None = None,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot a two-dimensional optimization path over its objective contour.

    Parameters
    ----------
    result : OptimizationResult
        Two-variable scalar result providing accepted-point and objective histories.
    algorithm : str | None
        Optimization algorithm or callable selected for execution.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    include_legend : bool
        Whether to add a legend for labeled artists.
    include_arrow : bool
        Whether to draw a direction arrow on the trajectory.
    arrow_scale : float
        Multiplicative scale applied to plotted gradient arrows.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    variable_names : tuple[str, str] | None
        Optional labels for design variables.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for contours, paths, points, populations, arrows,
        and the objective-history line; defaults use native style settings.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, repeat, initial-frame, save, and pause controls used when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static finalization controls for grid, title, figure size, saving, and closing.

    Returns
    -------
    PlotResult | AnimationController
        Static contour/path/objective-history figure, or a controller that
        reveals the accepted trajectory one iteration per frame.

    """

    if result.problem.bounds.dimension != 2:
        raise ValueError("plot_objective_value_progress_2d requires two variables.")
    return plot_objective_value_progress_nd(
        result,
        algorithm=algorithm,
        show_contour=show_contour,
        contour_levels=contour_levels,
        contour_resolution=contour_resolution,
        contour_use_design_space_limits=contour_use_design_space_limits,
        include_legend=include_legend,
        include_arrow=include_arrow,
        arrow_scale=arrow_scale,
        line_type=line_type,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        show_grid=show_grid,
        variable_names=variable_names,
        style_options=style_options,
        animate=animate,
        animation_options=animation_options,
        slider_options=slider_options,
        plot_options=plot_options,
        default_filename="objective_progress_2d.png",
    )


def plot_objective_value_progress_nd(
    result: OptimizationResult,
    *,
    algorithm: str | None = None,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    include_legend: bool = True,
    include_arrow: bool = True,
    arrow_scale: float = 0.01,
    line_type: HistoryRenderer = "line",
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    variable_names: tuple[str, ...] | None = None,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
    default_filename: str = "objective_progress.png",
) -> PlotResult | AnimationController:
    """Plot every pairwise design projection and scalar objective history.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing ``point_history``, ``objective_history``,
        problem bounds, and an objective callback for optional contours.
    algorithm : str | None
        Optimization algorithm or callable selected for execution.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    include_legend : bool
        Whether to add a legend for labeled artists.
    include_arrow : bool
        Whether to draw a direction arrow on the trajectory.
    arrow_scale : float
        Multiplicative scale applied to plotted gradient arrows.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    style_options : ProgressStyleOptions | None
        Per-artist contour, path, point, population, arrow, and objective-line overrides.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, repeat, initial-frame, save, and pause controls when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.
    default_filename : str
        Filename used when ``plot_options.save`` requests output without an explicit path.

    Returns
    -------
    PlotResult | AnimationController
        Static pairwise projections plus objective history, or a controller
        revealing path, population, arrows, and history through time.

    """

    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    renderer = _history_renderer(line_type)
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    styles = style_options or ProgressStyleOptions()
    pairs = tuple(combinations(range(dimension), 2))
    panel_count = len(pairs) + 1
    figure, axes_array = plt.subplots(
        1,
        panel_count,
        figsize=(5.0 * panel_count, 4.0),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    path = result.point_history
    objective_history = result.objective_history
    path_scatters: list[PathCollection] = []
    path_lines: list[Line2D] = []
    population_scatters: list[PathCollection | None] = []
    arrow_artists: list[Artist | None] = []
    for axis, (first, second) in zip(axes, pairs, strict=False):
        if show_contour:
            x_grid, y_grid, values = _objective_grid(
                result,
                first,
                second,
                resolution=contour_resolution,
                use_design_space_limits=contour_use_design_space_limits,
            )
            axis.contour(
                x_grid,
                y_grid,
                values,
                levels=contour_levels,
                **_artist_options({}, styles.contour),
            )
        if isinstance(result, PopulationOptimizationResult):
            population_scatter = axis.scatter(
                result.final_population[:, first],
                result.final_population[:, second],
                label="final population",
                **_artist_options({"alpha": 0.3}, styles.final_population),
            )
        else:
            population_scatter = None
        population_scatters.append(population_scatter)
        path_scatter = axis.scatter(
            path[:, first],
            path[:, second],
            c=objective_history,
            label="best points",
            **_artist_options({}, styles.optimum_candidate),
        )
        path_line = axis.plot(
            path[:, first],
            path[:, second],
            label=algorithm or "optimization",
            **_artist_options({}, styles.path),
        )[0]
        path_scatters.append(path_scatter)
        path_lines.append(path_line)
        arrow_artist: Artist | None = None
        if include_arrow and path.shape[0] > 1:
            delta = path[-1, [first, second]] - path[-2, [first, second]]
            arrow_artist = axis.arrow(
                path[-2, first],
                path[-2, second],
                delta[0],
                delta[1],
                length_includes_head=True,
                head_width=arrow_scale
                * max(
                    result.problem.bounds.width[first],
                    result.problem.bounds.width[second],
                ),
                **_artist_options({"color": "tab:red"}, styles.direction_arrow),
            )
        arrow_artists.append(arrow_artist)
        axis.set_xlabel(names[first])
        axis.set_ylabel(names[second])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, first, second)
        _set_grid(axis, show_grid)
        if include_legend:
            axis.legend()
    objective_axis = axes[-1]
    objective_artists = _plot_history(
        objective_axis,
        np.arange(objective_history.size, dtype=np.float64),
        objective_history,
        line_type=renderer,
        options=_artist_options(
            {"marker": "o", "label": algorithm or "objective"}, styles.objective_line
        ),
    )
    objective_line = next(
        (artist for artist in objective_artists if isinstance(artist, Line2D)), None
    )
    objective_axis.set_xlabel("Iteration")
    objective_axis.set_ylabel("Objective")
    _set_grid(objective_axis, show_grid)
    if include_legend:
        objective_axis.legend()
    figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, axes), plot_options, default_filename)

    population_result = result if isinstance(result, PopulationOptimizationResult) else None
    population_frames = _population_iterations(population_result) if population_result else ()

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the artists for the requested animation frame.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Path, population, objective-history, and arrow artists modified for this frame.

        """
        stop = frame + 1
        updated: list[Artist] = []
        for index, ((first, second), scatter, line, population_scatter) in enumerate(
            zip(pairs, path_scatters, path_lines, population_scatters, strict=True)
        ):
            scatter.set_offsets(path[:stop, [first, second]])
            scatter.set_array(objective_history[:stop])
            line.set_data(path[:stop, first], path[:stop, second])
            updated.extend((scatter, line))
            if population_scatter is not None:
                assert population_result is not None
                population = (
                    population_result.initial_population
                    if frame == 0 or not population_frames
                    else population_frames[min(frame - 1, len(population_frames) - 1)].population
                )
                population_scatter.set_offsets(population[:, [first, second]])
                updated.append(population_scatter)
            existing_arrow = arrow_artists[index]
            if existing_arrow is not None:
                existing_arrow.remove()
                arrow_artists[index] = None
            if include_arrow and stop > 1:
                delta = path[stop - 1, [first, second]] - path[stop - 2, [first, second]]
                new_arrow = axes[index].arrow(
                    path[stop - 2, first],
                    path[stop - 2, second],
                    delta[0],
                    delta[1],
                    length_includes_head=True,
                    head_width=arrow_scale
                    * max(result.problem.bounds.width[first], result.problem.bounds.width[second]),
                    **_artist_options({"color": "tab:red"}, styles.direction_arrow),
                )
                arrow_artists[index] = new_arrow
                updated.append(new_arrow)
        if objective_line is not None:
            objective_line.set_data(np.arange(stop), objective_history[:stop])
            updated.append(objective_line)
        figure.suptitle(f"{algorithm or 'Optimization'} - Iteration {frame}")
        return tuple(updated)

    return plot_create_gif_video_slider(
        figure,
        objective_history.size,
        update,
        animation_options=animation_options,
        slider_options=slider_options,
    )


def plot_constraint_optimization_progress(
    result: OptimizationResult,
    *,
    optimization_method: str | None = None,
    design_variable_names: tuple[str, str] | None = None,
    show_contour: bool = True,
    show_constraint_boundaries: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    use_design_space_as_axis_limits: bool = True,
    arrow_scale: float = 0.01,
    include_legend: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot constrained spatial progress and objective/violation histories.

    Parameters
    ----------
    result : OptimizationResult
        Constrained result whose history contains ``ConstrainedIteration``
        residual matrices alongside accepted design/objective history.
    optimization_method : str | None
        Solver method name forwarded to the backend.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates.
    show_contour : bool
        Whether to draw the objective contour background.
    show_constraint_boundaries : bool
        Draw zero contours for every nonlinear inequality and equality residual.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    arrow_scale : float
        Multiplicative scale applied to plotted gradient arrows.
    include_legend : bool
        Whether to add a legend for labeled artists.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for contour, path, point, and constraint artists.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, repeat, initial-frame, export, and pause controls when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static spatial and objective/violation history axes, or a controller
        revealing the accepted constrained path by iteration.

    """

    constraints = [
        item.constraints for item in result.history if isinstance(item, ConstrainedIteration)
    ]
    if not constraints:
        raise ValueError("result has no constrained-iteration trace.")
    if result.problem.bounds.dimension != 2:
        if animate:
            raise ValueError("animated constrained progress requires exactly two variables.")
        return _constraint_history_plot(result, constraints, optimization_method, plot_options)
    if not np.isfinite(arrow_scale) or arrow_scale < 0.0:
        raise ValueError("arrow_scale must be finite and nonnegative.")
    names = _variable_names(2, design_variable_names)
    styles = style_options or ProgressStyleOptions()
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    spatial_axis, history_axis = axes
    x_grid, y_grid, objective_grid = _objective_grid(
        result,
        0,
        1,
        resolution=contour_resolution,
        use_design_space_limits=contour_use_design_space_limits,
    )
    if show_contour:
        spatial_axis.contour(
            x_grid,
            y_grid,
            objective_grid,
            levels=contour_levels,
            **_artist_options({}, styles.contour),
        )
    if show_constraint_boundaries and result.problem.constraints is not None:
        points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
        inequality, equality = _constraint_grids(result, points, None)
        for index in range(inequality.shape[1]):
            spatial_axis.contour(
                x_grid,
                y_grid,
                inequality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                **_artist_options(
                    {"colors": "tab:red", "linewidths": 2.0},
                    styles.inequality_constraint,
                ),
            )
        for index in range(equality.shape[1]):
            spatial_axis.contour(
                x_grid,
                y_grid,
                equality[:, index].reshape(x_grid.shape),
                levels=[0.0],
                **_artist_options(
                    {"colors": "tab:blue", "linewidths": 2.0},
                    styles.equality_constraint,
                ),
            )
    path = result.point_history
    initial = spatial_axis.scatter(
        path[0, 0],
        path[0, 1],
        label="Initial point",
        **_artist_options({"marker": "o", "s": 100.0, "color": "tab:green"}, styles.initial_point),
    )
    intermediate = spatial_axis.scatter(
        path[1:-1, 0],
        path[1:-1, 1],
        label="Intermediate points",
        **_artist_options({"marker": "o", "s": 80.0, "color": "black"}, styles.intermediate_point),
    )
    final = spatial_axis.scatter(
        path[-1, 0],
        path[-1, 1],
        label="Final point",
        **_artist_options(
            {"marker": "o", "s": 100.0, "color": "yellow", "edgecolor": "black"},
            styles.final_point,
        ),
    )
    path_line = spatial_axis.plot(
        path[:, 0],
        path[:, 1],
        label="Path",
        **_artist_options({"color": "black", "linestyle": "--", "linewidth": 2.0}, styles.path),
    )[0]
    span = result.problem.bounds.width[:2]
    start = result.problem.bounds.lower[:2] + 0.1 * span
    reference = path[min(1, path.shape[0] - 1)] - result.problem.bounds.lower[:2]
    reference_norm = float(np.linalg.norm(reference))
    direction = np.zeros(2) if reference_norm == 0.0 else reference / reference_norm
    spatial_axis.quiver(
        start[0],
        start[1],
        *(arrow_scale * span * direction),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        label="Global gradient",
        **_artist_options({"color": "black"}, styles.direction_arrow),
    )
    spatial_axis.set_xlabel(names[0])
    spatial_axis.set_ylabel(names[1])
    if use_design_space_as_axis_limits:
        _set_design_axis_limits(spatial_axis, result, 0, 1)
    _set_grid(spatial_axis, True)
    if include_legend:
        spatial_axis.legend()

    objective_values = result.objective_history
    objective_line = history_axis.plot(
        np.arange(objective_values.size),
        objective_values,
        label="Objective",
        **_artist_options({"marker": "o"}, styles.objective_line),
    )[0]
    violation_values = np.asarray([float(item.violation()[0]) for item in constraints])
    violation_line = history_axis.plot(
        np.arange(1, violation_values.size + 1),
        violation_values,
        label="Constraint violation",
        **_artist_options({"marker": "s", "color": "tab:red"}, styles.inequality_constraint),
    )[0]
    history_axis.set_xlabel("Iteration")
    history_axis.set_ylabel("Value")
    _set_grid(history_axis, True)
    if include_legend:
        history_axis.legend()
    figure.suptitle(optimization_method or "Constrained optimization")
    figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the artists for the requested animation frame.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Initial, intermediate, final, path, objective, and violation artists.

        """
        stop = frame + 1
        path_line.set_data(path[:stop, 0], path[:stop, 1])
        intermediate.set_offsets(path[1 : max(1, stop - 1), :2])
        final.set_offsets(
            path[stop - 1 : stop, :2] if frame == path.shape[0] - 1 else np.empty((0, 2))
        )
        objective_line.set_data(np.arange(stop), objective_values[:stop])
        violation_stop = min(frame, violation_values.size)
        violation_line.set_data(np.arange(1, violation_stop + 1), violation_values[:violation_stop])
        figure.suptitle(f"{optimization_method or 'Constrained optimization'} - Iteration {frame}")
        return initial, intermediate, final, path_line, objective_line, violation_line

    return plot_create_gif_video_slider(
        figure,
        path.shape[0],
        update,
        animation_options=animation_options,
        slider_options=slider_options,
    )


def _constraint_history_plot(
    result: OptimizationResult,
    constraints: Sequence[object],
    optimization_method: str | None,
    plot_options: PlotOptions | None,
) -> PlotResult:
    """Plot one constraint history and its feasibility reference line."""
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    axes[0].plot(result.objective_history[1 : len(constraints) + 1], marker="o")
    axes[0].set_ylabel("Objective")
    violation = [float(cast(Any, item).violation()[0]) for item in constraints]
    axes[1].plot(violation, marker="o")
    axes[1].set_ylabel("Aggregate constraint violation")
    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(True)
    figure.suptitle(optimization_method or "Constrained optimization")
    figure.tight_layout()
    return _finalize_plot(PlotResult(figure, axes), plot_options, "constraint_progress.png")


def plot_point_multiobjective_optimization_results(
    result: MultiobjectiveOptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    objective_value_names: tuple[str, ...] | None = None,
    show_population: bool = True,
    line_type: HistoryRenderer = "line",
    use_design_space_as_axis_limits: bool = False,
    show_grid: bool | str = True,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a Pareto archive in objective space and its first design projection.

    Parameters
    ----------
    result : MultiobjectiveOptimizationResult
        Result providing Pareto designs/objectives and final population data.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates.
    objective_value_names : tuple[str, ...] | None
        Optional labels for objective-space axes; generated one-based labels are default.
    show_population : bool
        Overlay the final population objectives behind the Pareto archive.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for final-population, Pareto-front, and design-space artists.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with objective-space Pareto front and first design-space projection.

    """

    objective_count = result.pareto_objectives.shape[1]
    if objective_count < 2:
        raise ValueError("multiobjective plotting requires at least two objectives.")
    renderer = _history_renderer(line_type)
    styles = style_options or ProgressStyleOptions()
    figure, axes_array = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    if show_population:
        axes[0].scatter(
            result.final_population_objectives[:, 0],
            result.final_population_objectives[:, 1],
            label="population",
            **_artist_options({"alpha": 0.35}, styles.final_population),
        )
    order = np.argsort(result.pareto_objectives[:, 0], kind="stable")
    front = result.pareto_objectives[order]
    _plot_history(
        axes[0],
        front[:, 0],
        front[:, 1],
        line_type=renderer,
        options=_artist_options({"marker": "o", "label": "Pareto front"}, styles.objective_line),
    )
    objective_names = objective_value_names or tuple(
        f"f_{index + 1}" for index in range(objective_count)
    )
    if len(objective_names) != objective_count:
        raise ValueError("objective_value_names must match the objective count.")
    axes[0].set_xlabel(objective_names[0])
    axes[0].set_ylabel(objective_names[1])
    axes[0].legend()
    dimension = result.problem.bounds.dimension
    design_names = design_variable_names or tuple(f"x_{index + 1}" for index in range(dimension))
    if len(design_names) != dimension:
        raise ValueError("design_variable_names must match the design dimension.")
    if dimension == 1:
        axes[1].scatter(
            result.pareto_designs[:, 0],
            result.pareto_objectives[:, 0],
            **_artist_options({}, styles.optimum_candidate),
        )
        axes[1].set_ylabel(objective_names[0])
        if use_design_space_as_axis_limits:
            axes[1].set_xlim(
                *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
            )
    else:
        axes[1].scatter(
            result.pareto_designs[:, 0],
            result.pareto_designs[:, 1],
            **_artist_options({}, styles.optimum_candidate),
        )
        axes[1].set_ylabel(design_names[1])
        if use_design_space_as_axis_limits:
            axes[1].set_xlim(
                *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
            )
            axes[1].set_ylim(
                *_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1])
            )
    axes[1].set_xlabel(design_names[0])
    for axis in axes:
        _set_grid(axis, show_grid)
    figure.tight_layout()
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "multiobjective_results.png",
    )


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
    """Create an animation with slider, selected-frame, and export policies.

    The final frame is displayed initially. ``animation_options`` is the preferred typed
    interface; legacy keyword arguments remain supported and override fields from that object.

    Parameters
    ----------
    figure : Figure
        Matplotlib figure containing the rendered artists.
    frame_count : int
        Positive number of zero-based frames accepted by the update callback.
    update_plot_function : Callable[[int], Sequence[Artist]]
        Callback that updates and returns artists for one frame index.
    frames_per_second : float | None
        Positive output animation frame rate.
    interactive_slider : bool | None
        Legacy override enabling or suppressing the interactive frame slider.
    save_path : str | Path | None
        Destination path for an exported animation.
    save_individual_frames : str | Path | None
        Legacy override for the directory receiving selected still frames.
    dpi : int | None
        Output resolution in dots per inch.
    animation_options : AnimationOptions | None
        Typed frame-rate, repeat, initial-frame, export, DPI, writer, and pause policy.
    slider_options : SliderOptions | None
        Typed slider visibility, placement, label, value format, and initial frame.
    selected_frames : Sequence[int] | None
        Legacy override selecting zero-based frames for still-image export.
    frame_filename : str | None
        Legacy filename format used for exported still frames.
    frame_save_options : Mapping[str, object] | None
        Legacy keyword options forwarded to :meth:`Figure.savefig` for stills.
    writer : str | AbstractMovieWriter | None
        Matplotlib animation writer name or writer instance.
    writer_options : Mapping[str, object] | None
        Additional options passed to the animation writer.
    pause_between_frames : bool | None
        Optional delay between interactively displayed frames.
    figure_size_inches : tuple[float, float] | None
        Legacy positive ``(width, height)`` override applied before animation creation.

    Returns
    -------
    AnimationController
        Controller containing the ``FuncAnimation``, optional slider, synchronized
        frame callback, export policy, and current frame.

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
        lambda frame: tuple(update_plot_function(int(frame))),
        frames=export_frames,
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
                dpi=configuration.dpi,
                **cast(dict[str, Any], dict(configuration.frame_save_options or {})),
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
    """Resolve and validate the first frame shown by an animation."""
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


def plot_population_progress(
    result: PopulationOptimizationResult,
    *,
    animate: bool = False,
    frames_per_second: float | None = None,
    save_path: str | Path | None = None,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    show_contour: bool = True,
    contour_resolution: int = 100,
    include_legend: bool = True,
    variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    show_grid: bool | str = True,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate current/next populations in every ordered projection.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with initial population and ``PopulationIteration`` generation records.
    animate : bool
        Whether to return an animated rather than static rendering.
    frames_per_second : float | None
        Positive output animation frame rate.
    save_path : str | Path | None
        Destination path for an exported animation.
    animation_options : AnimationOptions | None
        Frame rate, repeat, initial-frame, export, and pause controls; explicit
        ``frames_per_second`` and ``save_path`` override corresponding fields.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    include_legend : bool
        Whether to add a legend for labeled artists.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for contours and current/next-population scatters.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static final current/next population projections, or a generation
        controller updating every ordered pair of design variables.

    """

    if result.problem.bounds.dimension < 2:
        if animate:
            raise ValueError("animated population progress requires at least two variables.")
        return _finalize_plot(plot_population(result), plot_options, "population_progress.png")
    frames = _population_iterations(result)
    if not frames:
        raise ValueError("result has no population history.")
    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    styles = style_options or ProgressStyleOptions()
    pairs = tuple(
        (row, column) for row in range(dimension) for column in range(dimension) if row != column
    )
    figure, axes_array = plt.subplots(
        dimension,
        dimension - 1,
        figsize=(4.5 * max(1, dimension - 1), 4.0 * dimension),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    current_artists: list[PathCollection] = []
    next_artists: list[PathCollection] = []
    for axis, (row, column) in zip(axes, pairs, strict=True):
        if show_contour and dimension == 2:
            x_grid, y_grid, objective_grid = _objective_grid(
                result,
                column,
                row,
                resolution=contour_resolution,
                use_design_space_limits=True,
            )
            axis.contour(
                x_grid,
                y_grid,
                objective_grid,
                **_artist_options({}, styles.contour),
            )
        current_artists.append(
            axis.scatter(
                [],
                [],
                label="Current population",
                **_artist_options(
                    {"marker": ".", "color": "tab:blue", "s": 100.0}, styles.current_population
                ),
            )
        )
        next_artists.append(
            axis.scatter(
                [],
                [],
                label="Next population",
                **_artist_options(
                    {"marker": "*", "color": "tab:green", "s": 100.0}, styles.next_population
                ),
            )
        )
        axis.set_xlabel(names[column])
        axis.set_ylabel(names[row])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, column, row)
        _set_grid(axis, show_grid)
        if include_legend:
            axis.legend()

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the artists for the requested animation frame.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Current- and next-population scatter artists for every projection.

        """
        current = result.initial_population if frame == 0 else frames[frame - 1].population
        following = frames[frame].population
        updated: list[Artist] = []
        for axis, current_artist, next_artist, (row, column) in zip(
            axes, current_artists, next_artists, pairs, strict=True
        ):
            current_artist.set_offsets(current[:, [column, row]])
            next_artist.set_offsets(following[:, [column, row]])
            axis.set_title(f"Iteration {frames[frame].iteration}")
            updated.extend((current_artist, next_artist))
        figure.suptitle(
            f"Iteration {frames[frame].iteration}, Population Size {following.shape[0]}"
        )
        return tuple(updated)

    if animate:
        return plot_create_gif_video_slider(
            figure,
            len(frames),
            update,
            frames_per_second=frames_per_second,
            save_path=save_path,
            animation_options=animation_options,
            slider_options=slider_options,
        )
    update(len(frames) - 1)
    return _finalize_plot(PlotResult(figure, axes), plot_options, "population_progress.png")


def plot_point_gradient_progress(
    result: OptimizationResult,
    *,
    optimization_method: str = "Conjugate gradient",
    design_variable_names: tuple[str, ...] | None = None,
    arrow_scale: float = 0.01,
    show_contour: bool = True,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    use_design_space_as_axis_limits: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot gradient/search vectors and the complete accepted spatial path.

    Parameters
    ----------
    result : OptimizationResult
        Two- or three-variable local result containing ``GradientIteration``
        gradients, search directions, and accepted points.
    optimization_method : str
        Solver method name forwarded to the backend.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates.
    arrow_scale : float
        Multiplicative scale applied to plotted gradient arrows.
    show_contour : bool
        Whether to draw the objective contour background.
    contour_levels : int | Sequence[float]
        Number or locations of contour levels to draw.
    contour_resolution : int
        Number of grid samples per plotted design dimension.
    contour_use_design_space_limits : bool
        Evaluate contours over problem bounds instead of history limits.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    style_options : ProgressStyleOptions | None
        Overrides for contours, paths, points, gradient arrows, and search arrows.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, repeat, initial-frame, export, and pause controls when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static iteration/detail and accepted-path axes, or a controller stepping
        through gradient and search-direction vectors.

    """

    gradient_steps = _gradient_iterations(result)
    if not gradient_steps:
        raise ValueError("result has no gradient iterations.")
    dimension = result.problem.bounds.dimension
    if dimension not in (2, 3):
        raise ValueError("gradient progress requires two or three variables.")
    if not np.isfinite(arrow_scale):
        raise ValueError("arrow_scale must be finite.")
    names = _variable_names(dimension, design_variable_names)
    styles = style_options or ProgressStyleOptions()
    figure = plt.figure(figsize=(11.0, 5.0))
    iteration_axis = figure.add_subplot(121, projection="3d" if dimension == 3 else None)
    progress_axis = figure.add_subplot(122, projection="3d" if dimension == 3 else None)
    axes = (iteration_axis, progress_axis)
    if show_contour and dimension == 2:
        x_grid, y_grid, objective_grid = _objective_grid(
            result,
            0,
            1,
            resolution=contour_resolution,
            use_design_space_limits=contour_use_design_space_limits,
        )
        for axis in axes:
            axis.contour(
                x_grid,
                y_grid,
                objective_grid,
                levels=contour_levels,
                **_artist_options({}, styles.contour),
            )
    for axis in axes:
        _label_spatial_axis(axis, names)
        if use_design_space_as_axis_limits:
            _set_spatial_limits(axis, result)
        _set_grid(axis, True)

    empty = np.empty((0, dimension), dtype=np.float64)
    previous_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "0.5",
                "markeredgecolor": "0.5",
                "linestyle": "none",
                "label": "Previous point",
            },
            styles.intermediate_point,
        ),
    )
    current_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "linestyle": "none",
                "label": "Current point",
            },
            styles.optimum_candidate,
        ),
    )
    final_point = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "yellow",
                "markeredgecolor": "black",
                "linestyle": "none",
                "label": "Final point",
            },
            styles.final_point,
        ),
    )
    step_line = _plot_spatial_line(
        iteration_axis,
        empty,
        _artist_options(
            {"color": "black", "linestyle": "--", "linewidth": 2.0, "label": "Step"},
            styles.path,
        ),
    )
    accepted_path = _plot_spatial_line(
        progress_axis,
        empty,
        _artist_options(
            {"color": "black", "linestyle": "--", "linewidth": 2.0, "label": "Path"},
            styles.path,
        ),
    )
    accepted_points = _plot_spatial_line(
        progress_axis,
        empty,
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "black",
                "markeredgecolor": "black",
                "linestyle": "none",
                "label": "Accepted points",
            },
            styles.intermediate_point,
        ),
    )
    path = result.point_history
    initial_point = _plot_spatial_line(
        progress_axis,
        path[:1],
        _artist_options(
            {
                "marker": "o",
                "markersize": 10.0,
                "markerfacecolor": "tab:green",
                "markeredgecolor": "tab:green",
                "linestyle": "none",
                "label": "Initial point",
            },
            styles.initial_point,
        ),
    )
    iteration_axis.legend()
    progress_axis.legend()
    vector_artists: list[Artist] = []

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the artists for the requested animation frame.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Point, step, and newly drawn gradient/search-direction artists.

        """
        for artist in vector_artists:
            artist.remove()
        vector_artists.clear()
        step = gradient_steps[frame]
        previous = path[frame]
        current = np.asarray(step.best_x, dtype=np.float64).reshape(-1)
        _set_spatial_line(previous_point, previous.reshape(1, -1))
        _set_spatial_line(current_point, current.reshape(1, -1))
        _set_spatial_line(
            final_point,
            current.reshape(1, -1) if frame == len(gradient_steps) - 1 else empty,
        )
        _set_spatial_line(step_line, np.vstack((previous, current)))
        gradient_arrow = _spatial_quiver(
            iteration_axis,
            previous,
            arrow_scale * np.asarray(step.gradient, dtype=np.float64),
            _artist_options(
                {"color": "tab:red", "linewidth": 1.5, "label": "Gradient"},
                styles.gradient_arrow,
            ),
        )
        search_arrow = _spatial_quiver(
            iteration_axis,
            previous,
            arrow_scale * np.asarray(step.search_direction, dtype=np.float64),
            _artist_options(
                {"color": "navy", "linewidth": 1.5, "label": "Search direction"},
                styles.search_direction_arrow,
            ),
        )
        vector_artists.extend((gradient_arrow, search_arrow))
        revealed = path[: frame + 2]
        _set_spatial_line(accepted_path, revealed)
        _set_spatial_line(accepted_points, revealed[1:])
        iteration_axis.set_title(
            f"{optimization_method} optimization process - k = {step.iteration}"
        )
        progress_axis.set_title(
            f"{optimization_method} optimization progress - k = {step.iteration}"
        )
        return (
            previous_point,
            current_point,
            final_point,
            step_line,
            accepted_path,
            accepted_points,
            initial_point,
            *vector_artists,
        )

    if animate:
        return plot_create_gif_video_slider(
            figure,
            len(gradient_steps),
            update,
            animation_options=animation_options,
            slider_options=slider_options,
        )
    update(len(gradient_steps) - 1)
    figure.tight_layout()
    return _finalize_plot(PlotResult(figure, axes), plot_options, "gradient_progress.png")


def plot_point_line_search_progress(
    result: OptimizationResult,
    iteration: int = -1,
    *,
    plot_objective_value_along_line: bool = True,
    objective_value_along_line_discretization: int = 100,
    pause_between_frames: bool = True,
    style_options: ProgressStyleOptions | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
    slider_options: SliderOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult | AnimationController:
    """Plot or animate one complete line-search evaluation trace.

    Parameters
    ----------
    result : OptimizationResult
        Local result whose ``GradientIteration`` history contains line-search evaluations.
    iteration : int
        Zero-based algorithm iteration index.
    plot_objective_value_along_line : bool
        Draw a discretized objective curve along the selected search direction.
    objective_value_along_line_discretization : int
        Number of curve samples; must be at least two.
    pause_between_frames : bool
        Optional delay between interactively displayed frames.
    style_options : ProgressStyleOptions | None
        Overrides for objective curve, evaluation categories, and accepted point.
    animate : bool
        Whether to return an animated rather than static rendering.
    animation_options : AnimationOptions | None
        Frame rate, repeat, initial-frame, export, and pause controls when animated.
    slider_options : SliderOptions | None
        Interactive slider visibility, placement, labeling, and initial frame.
    plot_options : PlotOptions | None
        Static grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult | AnimationController
        Static trace for the selected line search, or a controller revealing one
        evaluation and its category per frame.

    """

    gradient_steps = _gradient_iterations(result)
    if not gradient_steps:
        raise ValueError("result has no gradient line-search trace.")
    try:
        step = gradient_steps[iteration]
    except IndexError as error:
        raise IndexError("iteration is outside the gradient history.") from error
    selected_index = iteration if iteration >= 0 else len(gradient_steps) + iteration
    if step.line_search is None or not step.line_search.iterations:
        raise ValueError("selected iteration has no line-search trace.")
    if (
        isinstance(objective_value_along_line_discretization, bool)
        or not isinstance(objective_value_along_line_discretization, (int, np.integer))
        or objective_value_along_line_discretization < 2
    ):
        raise ValueError("objective_value_along_line_discretization must be an integer >= 2.")
    styles = style_options or ProgressStyleOptions()
    trace = step.line_search.iterations
    step_sizes = np.asarray([item.step_size for item in trace], dtype=np.float64)
    objectives = np.asarray(
        [np.nan if item.objective is None else item.objective for item in trace],
        dtype=np.float64,
    )
    figure, axis = plt.subplots()
    maximum_step = max(float(np.max(step_sizes)), float(step.line_search.step_size), 0.0)
    if plot_objective_value_along_line:
        current_design = (
            result.initial_x if selected_index == 0 else gradient_steps[selected_index - 1].best_x
        )
        line_steps = np.linspace(0.0, maximum_step, objective_value_along_line_discretization)
        line_designs = current_design + line_steps[:, None] * step.search_direction
        line_objectives = np.asarray(
            result.problem.objective(line_designs), dtype=np.float64
        ).reshape(-1)
        if line_objectives.size != line_steps.size or np.any(~np.isfinite(line_objectives)):
            raise ValueError("objective must return one finite scalar per line sample.")
        axis.plot(
            line_steps,
            line_objectives,
            **_artist_options(
                {"color": "tab:blue", "linewidth": 2.0, "label": "Objective along line"},
                styles.line_search_curve,
            ),
        )
    bracketing = np.asarray(
        [item.search_type.casefold().startswith("bracket") for item in trace], dtype=bool
    )
    sectioning = ~bracketing
    if sectioning.size:
        sectioning[-1] = False
    bracketing[-1] = False
    accepted = np.zeros(len(trace), dtype=bool)
    accepted[-1] = True
    bracketing_artist = axis.scatter(
        step_sizes[bracketing],
        objectives[bracketing],
        label="Bracketing",
        **_artist_options(
            {"marker": "o", "s": 36.0, "color": "0.5", "edgecolor": "black"},
            styles.bracketing_point,
        ),
    )
    sectioning_artist = axis.scatter(
        step_sizes[sectioning],
        objectives[sectioning],
        label="Sectioning",
        **_artist_options(
            {"marker": "o", "s": 36.0, "color": "tab:red", "edgecolor": "black"},
            styles.sectioning_point,
        ),
    )
    accepted_artist = axis.scatter(
        step_sizes[accepted],
        objectives[accepted],
        label="Accepted",
        **_artist_options(
            {"marker": "o", "s": 100.0, "color": "yellow", "edgecolor": "black"},
            styles.accepted_point,
        ),
    )
    evaluation_lines = [
        axis.axvline(value, color="black", linestyle="--", linewidth=0.8) for value in step_sizes
    ]
    accepted_line = axis.axvline(
        step.line_search.step_size,
        color="tab:red",
        linestyle="--",
        linewidth=2.0,
        label="Accepted step",
    )
    axis.set_xlim(*_finite_limits(0.0, maximum_step))
    axis.set_xlabel("Step size")
    axis.set_ylabel("Objective")
    axis.set_title(f"Iteration {step.iteration} ({trace[-1].search_type})")
    axis.grid(True)
    axis.legend()
    figure.tight_layout()
    if not animate:
        return _finalize_plot(PlotResult(figure, (axis,)), plot_options, "line_search_progress.png")

    for artist in (bracketing_artist, sectioning_artist, accepted_artist, *evaluation_lines):
        artist.set_visible(False)
    accepted_line.set_visible(False)

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the artists for the requested animation frame.

        Parameters
        ----------
        frame : int
            Zero-based animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Evaluation-category scatters, accepted-step line, and evaluation markers.

        """
        visible = np.arange(len(trace)) <= frame
        bracketing_artist.set_offsets(
            np.column_stack((step_sizes[bracketing & visible], objectives[bracketing & visible]))
        )
        sectioning_artist.set_offsets(
            np.column_stack((step_sizes[sectioning & visible], objectives[sectioning & visible]))
        )
        accepted_artist.set_offsets(
            np.column_stack((step_sizes[accepted & visible], objectives[accepted & visible]))
        )
        for index, line in enumerate(evaluation_lines):
            line.set_visible(index <= frame)
        accepted_line.set_visible(frame == len(trace) - 1)
        axis.set_title(f"Iteration {step.iteration} ({trace[frame].search_type})")
        return (
            bracketing_artist,
            sectioning_artist,
            accepted_artist,
            accepted_line,
            *evaluation_lines,
        )

    configuration = animation_options or AnimationOptions()
    configuration = replace(configuration, pause_between_frames=pause_between_frames)
    return plot_create_gif_video_slider(
        figure,
        len(trace),
        update,
        animation_options=configuration,
        slider_options=slider_options,
    )


def _finalize_plot(
    result: PlotResult, options: PlotOptions | None, default_filename: str
) -> PlotResult:
    """Apply local Matplotlib options and optionally save and close a figure."""

    if options is None:
        return result
    if options.figure_options is not None:
        result.figure.set(**dict(options.figure_options))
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
    """Draw a scalar contour field and overlay the optimization path."""
    lower = result.problem.bounds.lower
    upper = result.problem.bounds.upper
    x_values = np.linspace(*_finite_limits(lower[0], upper[0]), 100)
    y_values = np.linspace(*_finite_limits(lower[1], upper[1]), 100)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    values = np.asarray(result.problem.objective(points), dtype=np.float64)
    if values.size == points.shape[0]:
        axis.contour(x_grid, y_grid, values.reshape(x_grid.shape), levels=12)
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
    """Return finite padded limits, using a fallback span for constant data."""
    if lower != upper:
        return lower, upper
    half_width = 0.05 * max(1.0, abs(lower))
    return lower - half_width, upper + half_width
