# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Sample benchmark functions, report output statistics, and plot one- or two-variable examples.

The module computes means, medians, standard deviations, minima, maxima, and the percentage of
samples that satisfy every output limit.
One-dimensional plots show function curves. Two-dimensional plots show surfaces and sample
classifications.
The module works on selected ``BENCHMARK_REGISTRY`` entries.
It computes the statistics and draws the one- and two-dimensional plots. It draws no
comparison of benchmarks with three or more variables or with more than one output.

A call of :func:`run`, and also direct execution, prints the statistics table of
:data:`DEFAULT_BENCHMARK_KEYS` and draws a surface and a classification projection for each of
these four two-variable benchmarks. It records the console output and saves the eight figures as
Portable Network Graphics (PNG) files in a new ``RESULTS/visualize_benchmark_functions/
<timestamp>`` folder below the current folder. Then it shows the figures and waits until their
windows close. ``results_folder=None``, or the script option ``--no-save``, writes no file.
``show_figures=False``, or ``--no-show``, shows no window. ``keep_figures=True`` keeps the figures
open after the call for interactive inspection.

The plot helpers return unmanaged figures, which open no window. :func:`run` adds each figure to
the pyplot figure list, so that ``pyplot.show()`` can display it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array, as_samples
from designoptpy.core.io import RunArchive
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Four two-variable benchmarks from the stored benchmark list.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = (
    "Booth",
    "Branin",
    "McCormick",
    "Ackley-2",
)

#: Regular one-dimensional sample count.
DEFAULT_N_SAMPLES_1D = 100

#: Levels per axis in the regular two-dimensional grid. The default grid has 100 x 100 =
#: 10000 samples.
DEFAULT_N_LEVELS_2D = 100

#: Random higher-dimensional sample count. This value limits the example work; a larger
#: count, such as one million, gives more precise statistics.
DEFAULT_N_SAMPLES_HIGH_D = 20_000


@dataclass(frozen=True, slots=True, eq=False)
class OutputStatistics(ImmutableArrayRecord):
    """Summary statistics for one benchmark output column.

    Attributes
    ----------
    mean, median, std, minimum, maximum : float
        Descriptive statistics of the sampled output values.
    """

    mean: float
    median: float
    std: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True, eq=False)
class BenchmarkStatistics(ImmutableArrayRecord):
    """Sampled outputs and summary statistics for one benchmark.

    Attributes
    ----------
    benchmark_key : str
        Key in the stored benchmark list, for example ``"Booth"``.
    display_name : str
        Human-readable benchmark name.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Every evaluated design, with one sample per row.
    output_values : ndarray of shape (n_samples, n_outputs)
        Benchmark outputs at ``design_samples``.
    is_within_desired_limits : ndarray of shape (n_samples,)
        Whether every output of a sample satisfies its desired limits.
    per_output : tuple of OutputStatistics
        One entry per output column.
    percentage_good : float
        Percentage of the samples within every desired output limit.
    """

    benchmark_key: str
    display_name: str
    design_samples: np.ndarray
    output_values: np.ndarray
    is_within_desired_limits: np.ndarray
    per_output: tuple[OutputStatistics, ...]
    percentage_good: float

    def __post_init__(self) -> None:
        """Check sample dimensions against the benchmark before copying its arrays into the result.

        No explicit inputs.

        The method reads benchmark_key, design_samples, output_values,
        is_within_desired_limits, and per_output from the new record. The benchmark registry
        determines the required matrix widths.

        It requires one label per sample and one statistics record per output.
        Independent read-only arrays prevent later source-array edits from changing the
        retained results.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the dimensions, the Boolean labels, or the statistics width are inconsistent.
        KeyError
            If benchmark_key is unavailable.
        """
        entry = BENCHMARK_REGISTRY[self.benchmark_key]
        samples = as_samples(self.design_samples, name="design_samples")
        outputs = as_samples(self.output_values, name="output_values")
        labels = np.asarray(self.is_within_desired_limits)
        if samples.shape[1] != len(entry.design_space_lower_bound):
            raise ValueError("design_samples dimensionality must match benchmark_key")
        if outputs.shape != (len(samples), len(entry.desired_output_lower_limit)):
            raise ValueError("output_values shape must match benchmark_key and design_samples")
        if labels.dtype != np.bool_ or labels.shape != (len(samples),):
            raise ValueError("is_within_desired_limits must contain one Boolean per sample")
        if len(self.per_output) != outputs.shape[1]:
            raise ValueError("per_output must describe each output column")
        object.__setattr__(self, "design_samples", samples)
        object.__setattr__(self, "output_values", outputs)
        object.__setattr__(self, "is_within_desired_limits", labels)
        ImmutableArrayRecord.__post_init__(self)


def _plot_entry(statistics: BenchmarkStatistics, dimensions: int) -> BenchmarkDefinition:
    """Resolve the benchmark record and validate the dimensions required by the plot.

    The function requires the requested design width and one output column before creating a
    figure.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Sampled designs and outputs for one benchmark.
    dimensions : int
        Required number of design variables for this plot.

    Returns
    -------
    BenchmarkDefinition
        Matching benchmark bounds, response limits, and display name.

    Raises
    ------
    ValueError
        If the sampled designs have the wrong width or the output has more than one column.
    KeyError
        If the benchmark key is unavailable.

    Notes
    -----
    A curve or surface associates design coordinates with one response. Preflight validation
    prevents interpreting a different design or response width as that geometry.
    """
    entry = BENCHMARK_REGISTRY[statistics.benchmark_key]
    if statistics.design_samples.shape[1] != dimensions or statistics.output_values.shape[1] != 1:
        raise ValueError("statistics dimensionality does not match this plot")
    return entry


def _grid_levels(lower: float, upper: float, count: int) -> FloatArray:
    """Return ``count`` evenly spaced levels on the closed interval ``[lower, upper]``.

    Parameters
    ----------
    lower, upper : float
        Finite interval bounds with ``lower <= upper``.
    count : int
        Number of levels. Two or more levels include both bounds. One level is the
        interval midpoint ``(lower + upper) / 2``.

    Returns
    -------
    ndarray of shape (count,)
        The levels in increasing order.

    Notes
    -----
    ``numpy.linspace`` with one level returns only the lower bound. The midpoint does not
    favor either bound.
    """
    if count == 1:
        return np.array([0.5 * (lower + upper)])
    return np.linspace(lower, upper, count)


def _benchmark_designs(
    entry: BenchmarkDefinition,
    *,
    n_samples_1d: int,
    n_levels_2d: int,
    n_samples_high_d: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the designs that represent one benchmark domain.

    One variable gives a regular grid of ``n_samples_1d`` points. Two variables give the
    Cartesian grid of ``n_levels_2d`` levels per axis, ``n_levels_2d ** 2`` rows in total.
    More variables give ``n_samples_high_d`` uniform random rows.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Benchmark bounds that define the coordinate domain.
    n_samples_1d, n_levels_2d, n_samples_high_d : int
        Grid sizes for one and two variables and the random sample count for more variables.
    rng : numpy.random.Generator
        Generator used only for designs with three or more variables.

    Returns
    -------
    ndarray of shape (n_samples, n_dimensions)
        Designs inside the benchmark bounds, one per row. In two dimensions the first
        coordinate changes slowest, so ``design_samples[:, 0].reshape(n, n)`` is constant
        along each row.

    Notes
    -----
    Two or more grid levels are evenly spaced and include both bounds. A grid of one level
    is the interval midpoint. A full grid grows exponentially with the number of variables,
    so three or more variables use uniform random sampling instead.
    """
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    dimensions = lower.shape[0]
    if dimensions == 1:
        return _grid_levels(lower[0], upper[0], n_samples_1d)[:, np.newaxis]
    if dimensions == 2:
        first, second = np.meshgrid(
            _grid_levels(lower[0], upper[0], n_levels_2d),
            _grid_levels(lower[1], upper[1], n_levels_2d),
            indexing="ij",
        )
        return np.column_stack((first.ravel(), second.ravel()))
    return rng.uniform(lower, upper, size=(n_samples_high_d, dimensions))


def compute_benchmark_statistics(
    key: str,
    *,
    n_samples_1d: int = DEFAULT_N_SAMPLES_1D,
    n_levels_2d: int = DEFAULT_N_LEVELS_2D,
    n_samples_high_d: int = DEFAULT_N_SAMPLES_HIGH_D,
    rng: np.random.Generator | int | None = None,
) -> BenchmarkStatistics:
    """Return sampled benchmark outputs, descriptive statistics, and accepted-sample labels.

    The function evaluates a complete regular grid in one or two dimensions and uniform random
    designs in higher dimensions, in one call of the benchmark function.
    A sample is accepted only when every output satisfies its inclusive limits.

    Parameters
    ----------
    key : str
        Key into :data:`designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    n_samples_1d : int, default=DEFAULT_N_SAMPLES_1D
        Regular-grid sample count for one-dimensional benchmarks. Two or more samples include
        both bounds. One sample is the domain midpoint.
    n_levels_2d : int, default=DEFAULT_N_LEVELS_2D
        Regular-grid levels per axis for two-dimensional benchmarks. The grid has
        ``n_levels_2d ** 2`` rows. Two or more levels include both bounds of each axis, and
        one level is the domain midpoint. Surface plots need at least two levels per axis.
    n_samples_high_d : int, default=DEFAULT_N_SAMPLES_HIGH_D
        Random sample count for benchmarks with three or more dimensions.
    rng : numpy.random.Generator | int | None
        Generator used for higher-dimensional random sampling: a Generator, an integer seed,
        or None for a fresh generator. ``numpy.random.default_rng`` converts it.

    Returns
    -------
    BenchmarkStatistics
        Every sampled design, its outputs and labels, and the per-output statistics.

    Raises
    ------
    KeyError
        If ``key`` is not a registered benchmark.
    ValueError
        If the benchmark returns the wrong output shape or a value that is not finite.

    Notes
    -----
    The standard deviation is the population standard deviation: it divides the squared
    deviations by the full sample count. The NumPy option ``ddof=0`` selects that divisor.
    The accepted percentage describes these samples only. A reported minimum is a sampled
    minimum, not a certificate of the continuous minimum. The default sizes evaluate at most
    20,000 rows, so all designs and outputs fit in memory together.
    """
    entry = BENCHMARK_REGISTRY[key]
    designs = _benchmark_designs(
        entry,
        n_samples_1d=n_samples_1d,
        n_levels_2d=n_levels_2d,
        n_samples_high_d=n_samples_high_d,
        rng=np.random.default_rng(rng),
    )
    output_count = len(entry.desired_output_lower_limit)
    outputs = as_float_array(entry.function(designs), name="benchmark output")
    if outputs.ndim == 1:
        outputs = outputs[:, None]
    if outputs.shape != (len(designs), output_count):
        raise ValueError("benchmark output must have one declared output row per design")
    if not np.all(np.isfinite(outputs)):
        raise ValueError("benchmark output must contain finite values in every evaluated row")

    is_within = np.all(
        (outputs >= entry.desired_output_lower_limit)
        & (outputs <= entry.desired_output_upper_limit),
        axis=1,
    )
    per_output = tuple(
        OutputStatistics(
            mean=float(np.mean(column)),
            median=float(np.median(column)),
            std=float(np.std(column, ddof=0)),
            minimum=float(np.min(column)),
            maximum=float(np.max(column)),
        )
        for column in outputs.T
    )
    return BenchmarkStatistics(
        benchmark_key=key,
        display_name=entry.display_name,
        design_samples=designs,
        output_values=outputs,
        is_within_desired_limits=is_within,
        per_output=per_output,
        percentage_good=100.0 * float(np.mean(is_within)),
    )


def print_benchmark_statistics_table(
    keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    *,
    rng: np.random.Generator | int | None = 13,
) -> tuple[BenchmarkStatistics, ...]:
    """Print a per-benchmark statistics table.

    Parameters
    ----------
    keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list to summarize, in table order.
    rng : numpy.random.Generator | int | None, default=13
        Generator used for higher-dimensional random sampling: a Generator, an integer seed,
        or None for a fresh generator. ``numpy.random.default_rng`` converts it once, and
        every benchmark of the table draws from that one generator.

    Returns
    -------
    tuple of BenchmarkStatistics
        One entry per requested benchmark, in the given order.
    """

    generator = np.random.default_rng(rng)
    results = tuple(compute_benchmark_statistics(key, rng=generator) for key in keys)
    name_width = max((len(result.display_name) for result in results), default=8)
    name_width = max(name_width, len("Function"))
    header = (
        f"{'Function':<{name_width}} {'Mean':>10} {'Median':>10} {'Std':>10} "
        f"{'Min':>10} {'Max':>10} {'Good(%)':>10}"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for result in results:
        entry = BENCHMARK_REGISTRY[result.benchmark_key]
        for index, stats in enumerate(result.per_output):
            label = (
                result.display_name
                if len(result.per_output) == 1
                else f"{result.display_name} [{entry.output_names[index]}]"
            )
            print(
                f"{label:<{name_width}} {stats.mean:>10.3g} {stats.median:>10.3g} "
                f"{stats.std:>10.3g} {stats.minimum:>10.3g} {stats.maximum:>10.3g} "
                f"{result.percentage_good:>9.2f}"
            )
    print("=" * len(header))
    return results


def plot_benchmark_1d(statistics: BenchmarkStatistics, *, figure: Figure | None = None) -> Figure:
    """Plot a one-dimensional benchmark's function curve with desired limits.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark whose
        design space has exactly one dimension and one output.

    figure : matplotlib.figure.Figure, optional
        Add the plot to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged figure without opening a window.
        Supply ``pyplot.figure()`` to use an interactive Matplotlib window.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with the function curve and any finite desired
        output limits drawn as horizontal reference lines.

    Raises
    ------
    ValueError
        If statistics do not contain one design variable and one response column.

    Notes
    -----
    The caller owns the returned figure. Each call adds a new axes and retains existing content.
    Use a fresh supplied figure when plots should occupy separate windows.
    With an unmanaged figure, call ``figure.clear()`` after use to release rendering data.
    With a pyplot figure, call ``pyplot.close(figure)`` after use to release its window too.

    The curve joins sampled responses. It does not add exact evaluations between samples.
    Horizontal reference lines show finite requirement limits in the same response coordinates.
    """

    entry = _plot_entry(statistics, 1)
    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.5, 5.0)) if figure is None else figure
    axes = figure.add_subplot(1, 1, 1)
    axes.plot(statistics.design_samples[:, 0], statistics.output_values[:, 0], "b-", linewidth=1.5)
    lower_limit = float(entry.desired_output_lower_limit[0])
    upper_limit = float(entry.desired_output_upper_limit[0])
    if np.isfinite(lower_limit):
        axes.axhline(
            lower_limit, color="m", linestyle="--", linewidth=1.5, label="Desired lower limit"
        )
    if np.isfinite(upper_limit):
        axes.axhline(
            upper_limit, color="c", linestyle="--", linewidth=1.5, label="Desired upper limit"
        )
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_xlabel("x")
    output_name, output_unit = entry.output_names[0], entry.output_units[0]
    axes.set_ylabel(
        output_name if output_unit == "dimensionless" else f"{output_name} [{output_unit}]"
    )
    axes.set_title(statistics.display_name)
    axes.grid(True, alpha=0.25)
    if np.isfinite(lower_limit) or np.isfinite(upper_limit):
        axes.legend(loc="best")
    return figure


def plot_benchmark_2d_surface(
    statistics: BenchmarkStatistics, *, figure: Figure | None = None
) -> Figure:
    """Plot a two-dimensional benchmark's surface with desired-limit planes.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics`. The benchmark design space must have
        exactly two dimensions, sampled on its regular grid with at least two levels per axis.

    figure : matplotlib.figure.Figure, optional
        Add the plot to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged figure without opening a window.
        Supply ``pyplot.figure()`` to use an interactive Matplotlib window.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with a new three-dimensional surface axes.
        Translucent planes show any finite desired output limits.

    Raises
    ------
    ValueError
        If statistics lack a complete structured two-variable grid with at least two distinct
        levels per axis, or have more than one response column.

    Notes
    -----
    The caller owns the returned figure. Each call adds a new axes and retains existing content.
    Use a fresh supplied figure when plots should occupy separate windows.
    With an unmanaged figure, call ``figure.clear()`` after use to release rendering data.
    With a pyplot figure, call ``pyplot.close(figure)`` after use to release its window too.

    The surface connects sampled response heights over grid cells. Requirement planes show the
    response levels that separate accepted and rejected values.
    """

    entry = _plot_entry(statistics, 2)
    n_levels = round(float(np.sqrt(statistics.design_samples.shape[0])))
    if n_levels < 2 or n_levels**2 != len(statistics.design_samples):
        raise ValueError("surface requires a structured grid of at least two levels per axis")
    x1_grid = statistics.design_samples[:, 0].reshape(n_levels, n_levels)
    x2_grid = statistics.design_samples[:, 1].reshape(n_levels, n_levels)
    output_grid = statistics.output_values[:, 0].reshape(n_levels, n_levels)

    if not np.all(x1_grid == x1_grid[:, :1]) or not np.all(x2_grid == x2_grid[:1, :]):
        raise ValueError("surface requires a structured grid")
    if len(np.unique(x1_grid)) != n_levels or len(np.unique(x2_grid)) != n_levels:
        raise ValueError("surface requires distinct levels per axis")
    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.5, 5.5)) if figure is None else figure
    axes = figure.add_subplot(1, 1, 1, projection="3d")
    axes.plot_surface(x1_grid, x2_grid, output_grid, cmap="viridis", edgecolor="none")
    # A limit plane is flat, so its four corners define it: one polygon instead of one per
    # grid cell. Its extent is the extent of the sampled grid.
    plane_x1, plane_x2 = np.meshgrid(
        [x1_grid.min(), x1_grid.max()], [x2_grid.min(), x2_grid.max()], indexing="ij"
    )
    for limit, color in (
        (float(entry.desired_output_lower_limit[0]), "m"),
        (float(entry.desired_output_upper_limit[0]), "c"),
    ):
        if np.isfinite(limit):
            axes.plot_surface(plane_x1, plane_x2, np.full((2, 2), limit), color=color, alpha=0.25)
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_ylim(entry.design_space_lower_bound[1], entry.design_space_upper_bound[1])
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    output_name, output_unit = entry.output_names[0], entry.output_units[0]
    axes.set_zlabel(
        output_name if output_unit == "dimensionless" else f"{output_name} [{output_unit}]"
    )
    axes.set_title(statistics.display_name)
    axes.view_init(30, 45)
    return figure


def plot_benchmark_2d_projection(
    statistics: BenchmarkStatistics,
    *,
    figure: Figure | None = None,
    max_points: int = 2000,
    rng: np.random.Generator | int | None = None,
) -> Figure:
    """Plot a two-dimensional classification scatter of good/bad designs.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a two-dimensional benchmark.
    max_points : int, default=2000
        Maximum number of points shown; a random subset is drawn when the
        sample count exceeds this limit.
    rng : numpy.random.Generator | int | None
        Generator used to draw the point subset: a Generator, an integer seed, or None for a
        fresh generator. ``numpy.random.default_rng`` converts it.

    figure : matplotlib.figure.Figure, optional
        Add the plot to this caller-owned figure without clearing existing content.
        Omitted creates an unmanaged figure without opening a window.
        Supply ``pyplot.figure()`` to use an interactive Matplotlib window.

    Returns
    -------
    matplotlib.figure.Figure
        The supplied or newly created figure with a new scatter axes.
        It classifies samples as within or outside the desired output limits.

    Raises
    ------
    ValueError
        If statistics do not contain two design variables and one response column.

    Notes
    -----
    The caller owns the returned figure. Each call adds a new axes and retains existing content.
    Use a fresh supplied figure when plots should occupy separate windows.
    With an unmanaged figure, call ``figure.clear()`` after use to release rendering data.
    With a pyplot figure, call ``pyplot.close(figure)`` after use to release its window too.

    Each displayed coordinate retains its evaluated acceptable or rejected label. Random
    subsampling bounds displayed data without changing the response statistics. A scatter plot
    shows sampled evidence and cannot certify unsampled parts of the domain.
    """

    entry = _plot_entry(statistics, 2)
    n_samples = statistics.design_samples.shape[0]
    if n_samples > max_points:
        generator = np.random.default_rng(rng)
        indices = generator.choice(n_samples, size=max_points, replace=False)
    else:
        indices = np.arange(n_samples)
    samples = statistics.design_samples[indices]
    within = statistics.is_within_desired_limits[indices]

    # Matplotlib loads only when a figure is drawn, so the statistics functions and the
    # table of the script run without its import time.
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.0, 5.5)) if figure is None else figure
    axes = figure.add_subplot(1, 1, 1)
    axes.scatter(
        samples[within, 0], samples[within, 1], s=15, c="tab:green", label="Within desired limits"
    )
    axes.scatter(
        samples[~within, 0], samples[~within, 1], s=15, c="tab:red", label="Outside desired limits"
    )
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_ylim(entry.design_space_lower_bound[1], entry.design_space_upper_bound[1])
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.set_title(f"{statistics.display_name} - Design Classification")
    axes.grid(True, alpha=0.25)
    axes.legend(loc="best")
    return figure


def plot_benchmark(
    key: str,
    *,
    statistics: BenchmarkStatistics | None = None,
    rng: np.random.Generator | int | None = None,
) -> tuple[Figure, ...]:
    """Return plots supported by the benchmark's design and output dimensions.

    With one design variable and one output, the function returns a function curve.
    With two design variables and one output, it returns a surface and a classification
    scatter plot.
    For more variables or outputs, it returns an empty tuple; statistics remain available.
    It requires a supplied statistics record to match key before creating figures.

    Parameters
    ----------
    key : str
        Key in the stored benchmark list to plot.
    statistics : BenchmarkStatistics, optional
        Precomputed statistics with the same benchmark key; computed with
        default settings when omitted. A mismatch fails before figure creation.
    rng : numpy.random.Generator | int | None
        Generator used for statistics computation and point subsampling: a Generator, an
        integer seed, or None for a fresh generator. ``numpy.random.default_rng`` converts it
        once, so the two steps draw from one generator in sequence.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        Zero, one, or two figures depending on the design and output dimensions.

    Raises
    ------
    ValueError
        If ``statistics`` belongs to another benchmark, or a two-variable surface lacks two
        grid levels per axis.

    Notes
    -----
    Returned figures are unmanaged and open no windows. Clear them after saving or embedding
    them in a graphical application. For an interactive window, pass ``pyplot.figure()`` to
    a concrete plot helper such as :func:`plot_benchmark_1d`.
    """

    entry = BENCHMARK_REGISTRY[key]
    dimensions = entry.design_space_lower_bound.shape[0]
    generator = np.random.default_rng(rng)
    resolved_statistics = (
        compute_benchmark_statistics(key, rng=generator) if statistics is None else statistics
    )
    if resolved_statistics.benchmark_key != key:
        raise ValueError("statistics benchmark_key must match key")
    if dimensions == 1 and resolved_statistics.output_values.shape[1] == 1:
        return (plot_benchmark_1d(resolved_statistics),)
    if dimensions == 2 and resolved_statistics.output_values.shape[1] == 1:
        return (
            plot_benchmark_2d_surface(resolved_statistics),
            plot_benchmark_2d_projection(resolved_statistics, rng=generator),
        )
    return ()


def run(
    *,
    keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    rng: np.random.Generator | int | None = 13,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[BenchmarkStatistics, ...]:
    """Print the statistics table of the benchmarks and draw, save, and show their plots.

    The function prints the table of :func:`print_benchmark_statistics_table`. Then it draws
    the figures of :func:`plot_benchmark` for each benchmark: a curve for one variable, and a
    surface and a classification projection for two variables. Benchmarks with more variables
    or outputs give no figure.

    Parameters
    ----------
    keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Keys in the stored benchmark list, in table and figure order.
    rng : numpy.random.Generator | int | None, default=13
        Generator for the higher-dimensional random sampling and for the subset of points in
        each projection: a Generator, an integer seed, or None for a fresh generator.
        ``numpy.random.default_rng`` converts it once. The table draws from it first, so the
        figures do not change the table values.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/visualize_benchmark_functions/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and one Portable
        Network Graphics (PNG) file per figure: ``<key>_curve.png``, ``<key>_surface.png``,
        and ``<key>_projection.png``. None writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting, so the caller can interact with them. Without
        ``show_figures``, nothing is displayed until the caller calls ``pyplot.show()``.
        With ``results_folder=None`` and both options False, the call draws no figure.

    Returns
    -------
    tuple of BenchmarkStatistics
        One entry per requested benchmark, in the given order.

    Raises
    ------
    KeyError
        If a key is not a registered benchmark. This check runs before the run folder is
        created, so an unknown key writes no file.
    ValueError
        If a benchmark returns an invalid output.

    Notes
    -----
    The plot helpers return unmanaged figures. ``pyplot.figure(figure)`` adds each one to the
    pyplot figure list, which gives it a window controller, so that ``pyplot.show()`` can
    display it. The figures are shown only after the run folder closes. While the run folder is
    open, it copies the console output of the whole process, so a waiting window must not hold
    it open. An error while the figures are drawn or saved closes them.
    """
    # Matplotlib loads only when run() is called, so the statistics functions and the plot
    # helpers can be imported without its import time.
    import matplotlib.pyplot as plt

    # Look every benchmark up first, so an unknown key raises before the run folder exists.
    for key in keys:
        BENCHMARK_REGISTRY[key]
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("visualize_benchmark_functions", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        results = print_benchmark_statistics_table(keys, rng=generator)
        # Without a run folder and without a request to show or keep them, the figures are
        # not drawn.
        if archive is not None or show_figures or keep_figures:
            # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
            # a pyplot figure when pyplot registers it: before the show step, and also with
            # show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    for statistics in results:
                        views = plot_benchmark(
                            statistics.benchmark_key, statistics=statistics, rng=generator
                        )
                        # plot_benchmark returns a curve for one variable, a surface and a
                        # projection for two variables, and no figure otherwise.
                        names = {0: (), 1: ("curve",), 2: ("surface", "projection")}[len(views)]
                        for name, view in zip(names, views, strict=True):
                            figure = plt.figure(view)
                            figures.append(figure)
                            if archive is not None:
                                assert archive.path is not None
                                figure.savefig(
                                    archive.path / f"{statistics.benchmark_key}_{name}.png",
                                    dpi=150,
                                )
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
    if show_figures:
        # A blocking show returns when the user closes the windows.
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in figures:
            plt.close(figure)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Print benchmark statistics, record the run below RESULTS in the current folder, "
            "and show the benchmark surfaces and classification projections."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
