"""Visualize the benchmark suite used by the benchmarking examples.

For a selection of benchmarks from
:data:`designopt.point.benchmarks.BENCHMARK_REGISTRY`, this module computes
per-output summary statistics (mean, median, std, min, max, and the
percentage of samples within the desired output limits) and draws the
1D function-curve and 2D surface/projection-classification plots.

The module keeps the statistics table and the 1D/2D plotting core. It writes no figure
files and draws no 3D projection plots or multi-output comparison figures. By default it
runs a selection of benchmarks, not the entire registry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)

from designopt.core.arrays import ImmutableArrayRecord, as_float_array, as_samples
from designopt.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition

#: A short, fast-plotting selection covering 1D, 2D, and higher-dimensional
#: benchmarks from the stored benchmark registry.
DEFAULT_BENCHMARK_KEYS: tuple[str, ...] = (
    "Booth",
    "Branin",
    "McCormick",
    "Ackley-2",
)

#: Structured 1D sample count.
DEFAULT_N_SAMPLES_1D = 100

#: Per-axis structured 2D grid resolution. The default grid has 100 x 100 = 10000 points.
DEFAULT_N_LEVELS_2D = 100

#: Random higher-dimensional sample count (a small count that keeps the example fast).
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
        Registry key, e.g. ``"Booth"``.
    display_name : str
        Human-readable benchmark name.
    design_samples : ndarray of shape (n_samples, n_dimensions)
        Sample-major design points the benchmark was evaluated at.
    output_values : ndarray of shape (n_samples, n_outputs)
        Benchmark outputs at ``design_samples``.
    is_within_desired_limits : ndarray of shape (n_samples,)
        Whether every output of a sample satisfies its desired limits.
    per_output : tuple of OutputStatistics
        One entry per output column.
    percentage_good : float
        Percentage of samples within every desired output limit.
    """

    benchmark_key: str
    display_name: str
    design_samples: np.ndarray
    output_values: np.ndarray
    is_within_desired_limits: np.ndarray
    per_output: tuple[OutputStatistics, ...]
    percentage_good: float

    def __post_init__(self) -> None:
        """Validate one benchmark identity before retaining owning array snapshots."""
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


def _positive_count(value: int, name: str) -> None:
    """Reject zero, fractional, Boolean and noninteger benchmark work counts."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")


def _plot_entry(statistics: BenchmarkStatistics, dimensions: int) -> BenchmarkDefinition:
    """Resolve the record's single identity and require the plot's input dimensions."""
    entry = BENCHMARK_REGISTRY[statistics.benchmark_key]
    if statistics.design_samples.shape[1] != dimensions or statistics.output_values.shape[1] != 1:
        raise ValueError("statistics dimensionality does not match this plot")
    return entry


def _sample_design_space(
    entry: BenchmarkDefinition,
    *,
    n_samples_1d: int,
    n_levels_2d: int,
    n_samples_high_d: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample the design space, structured for 1D/2D and random beyond.

    Use dimensionality-dependent sampling: a full-factorial grid
    for one and two dimensions (so surface/line plots have a regular grid to
    reshape), and independent uniform random sampling otherwise.
    """

    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    dimensions = lower.shape[0]
    if dimensions == 1:
        return (
            ((lower + upper) / 2.0)[None, :]
            if n_samples_1d == 1
            else np.linspace(lower[0], upper[0], n_samples_1d)[:, None]
        )
    if dimensions == 2:
        x1 = (
            np.array([(lower[0] + upper[0]) / 2.0])
            if n_levels_2d == 1
            else np.linspace(lower[0], upper[0], n_levels_2d)
        )
        x2 = (
            np.array([(lower[1] + upper[1]) / 2.0])
            if n_levels_2d == 1
            else np.linspace(lower[1], upper[1], n_levels_2d)
        )
        grid1, grid2 = np.meshgrid(x1, x2, indexing="ij")
        return np.column_stack((grid1.ravel(), grid2.ravel()))
    return rng.uniform(lower, upper, size=(n_samples_high_d, dimensions))


def compute_benchmark_statistics(
    key: str,
    *,
    n_samples_1d: int = DEFAULT_N_SAMPLES_1D,
    n_levels_2d: int = DEFAULT_N_LEVELS_2D,
    n_samples_high_d: int = DEFAULT_N_SAMPLES_HIGH_D,
    rng: np.random.Generator | None = None,
) -> BenchmarkStatistics:
    """Sample one registry benchmark and compute its summary statistics.

    Parameters
    ----------
    key : str
        Key into :data:`designopt.point.benchmarks.BENCHMARK_REGISTRY`.
    n_samples_1d : int, default=DEFAULT_N_SAMPLES_1D
        Positive structured sample count used for one-dimensional benchmarks.
        One sample is the domain midpoint.
    n_levels_2d : int, default=DEFAULT_N_LEVELS_2D
        Positive per-axis structured grid resolution for two-dimensional
        benchmarks. One level uses the domain midpoint; surface plotting
        separately requires at least two distinct levels per axis.
    n_samples_high_d : int, default=DEFAULT_N_SAMPLES_HIGH_D
        Positive random sample count used for benchmarks with three or more
        dimensions.
    rng : numpy.random.Generator, optional
        Generator used for higher-dimensional random sampling; a fresh
        default generator is created when omitted.

    Returns
    -------
    BenchmarkStatistics
        Sampled design points, outputs, and per-output statistics.

    Raises
    ------
    ValueError
        Any configured count is zero, negative, fractional, Boolean or nonfinite.
    """

    for name, value in (
        ("n_samples_1d", n_samples_1d),
        ("n_levels_2d", n_levels_2d),
        ("n_samples_high_d", n_samples_high_d),
    ):
        _positive_count(value, name)
    entry = BENCHMARK_REGISTRY[key]
    generator = np.random.default_rng() if rng is None else rng
    design_samples = _sample_design_space(
        entry,
        n_samples_1d=n_samples_1d,
        n_levels_2d=n_levels_2d,
        n_samples_high_d=n_samples_high_d,
        rng=generator,
    )
    output_values = as_float_array(entry.function(design_samples), name="benchmark output")
    if output_values.ndim == 1:
        output_values = output_values[:, None]

    lower_limit = entry.desired_output_lower_limit
    upper_limit = entry.desired_output_upper_limit
    is_within = np.all(
        (output_values >= lower_limit) & (output_values <= upper_limit),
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
        for column in output_values.T
    )
    return BenchmarkStatistics(
        benchmark_key=key,
        display_name=entry.display_name,
        design_samples=design_samples,
        output_values=output_values,
        is_within_desired_limits=is_within,
        per_output=per_output,
        percentage_good=100.0 * float(np.mean(is_within)),
    )


def print_benchmark_statistics_table(
    keys: Sequence[str] = DEFAULT_BENCHMARK_KEYS,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[BenchmarkStatistics, ...]:
    """Print a per-benchmark statistics table.

    Parameters
    ----------
    keys : sequence of str, default=DEFAULT_BENCHMARK_KEYS
        Registry keys to summarize, in table order.
    rng : numpy.random.Generator, optional
        Generator used for higher-dimensional random sampling.

    Returns
    -------
    tuple of BenchmarkStatistics
        One entry per requested benchmark, in the given order.
    """

    generator = np.random.default_rng(13) if rng is None else rng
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
        for index, stats in enumerate(result.per_output):
            label = (
                result.display_name
                if len(result.per_output) == 1
                else f"{result.display_name} [{index + 1}]"
            )
            print(
                f"{label:<{name_width}} {stats.mean:>10.3g} {stats.median:>10.3g} "
                f"{stats.std:>10.3g} {stats.minimum:>10.3g} {stats.maximum:>10.3g} "
                f"{result.percentage_good:>9.2f}"
            )
    print("=" * len(header))
    return results


def plot_benchmark_1d(statistics: BenchmarkStatistics) -> Figure:
    """Plot a one-dimensional benchmark's function curve with desired limits.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark whose
        design space has exactly one dimension and one output.

    Returns
    -------
    matplotlib.figure.Figure
        A single-axes figure with the function curve and any finite desired
        output limits drawn as horizontal reference lines.
    """

    entry = _plot_entry(statistics, 1)
    figure = Figure(figsize=(6.5, 5.0))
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
    axes.set_ylabel("f(x)")
    axes.set_title(statistics.display_name)
    axes.grid(True, alpha=0.25)
    if np.isfinite(lower_limit) or np.isfinite(upper_limit):
        axes.legend(loc="best")
    return figure


def plot_benchmark_2d_surface(statistics: BenchmarkStatistics) -> Figure:
    """Plot a two-dimensional benchmark's surface with desired-limit planes.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a benchmark whose
        design space has exactly two dimensions, sampled on a structured
        grid with at least two distinct levels per axis (as produced by
        :func:`compute_benchmark_statistics`).

    Returns
    -------
    matplotlib.figure.Figure
        A single 3D-axes figure with the function surface and any finite
        desired output limits drawn as translucent planes.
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
    figure = Figure(figsize=(6.5, 5.5))
    axes = figure.add_subplot(1, 1, 1, projection="3d")
    axes.plot_surface(x1_grid, x2_grid, output_grid, cmap="viridis", edgecolor="none")
    lower_limit = float(entry.desired_output_lower_limit[0])
    upper_limit = float(entry.desired_output_upper_limit[0])
    if np.isfinite(lower_limit):
        axes.plot_surface(
            x1_grid, x2_grid, np.full_like(output_grid, lower_limit), color="m", alpha=0.25
        )
    if np.isfinite(upper_limit):
        axes.plot_surface(
            x1_grid, x2_grid, np.full_like(output_grid, upper_limit), color="c", alpha=0.25
        )
    axes.set_xlim(entry.design_space_lower_bound[0], entry.design_space_upper_bound[0])
    axes.set_ylim(entry.design_space_lower_bound[1], entry.design_space_upper_bound[1])
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.set_zlabel("$f(x_1, x_2)$")
    axes.set_title(statistics.display_name)
    axes.view_init(30, 45)
    return figure


def plot_benchmark_2d_projection(
    statistics: BenchmarkStatistics,
    *,
    max_points: int = 2000,
    rng: np.random.Generator | None = None,
) -> Figure:
    """Plot a two-dimensional classification scatter of good/bad designs.

    Parameters
    ----------
    statistics : BenchmarkStatistics
        Result of :func:`compute_benchmark_statistics` for a two-dimensional
        benchmark.
    max_points : int, default=2000
        Maximum number of points shown; a random subset is drawn when the
        sample count exceeds this limit.
        ``maxProjectionPoints``.
    rng : numpy.random.Generator, optional
        Generator used to draw the point subset.

    Returns
    -------
    matplotlib.figure.Figure
        A single-axes scatter plot classifying samples as within or outside
        the desired output limits.
    """

    entry = _plot_entry(statistics, 2)
    _positive_count(max_points, "max_points")
    n_samples = statistics.design_samples.shape[0]
    if n_samples > max_points:
        generator = np.random.default_rng() if rng is None else rng
        indices = generator.choice(n_samples, size=max_points, replace=False)
    else:
        indices = np.arange(n_samples)
    samples = statistics.design_samples[indices]
    within = statistics.is_within_desired_limits[indices]

    figure = Figure(figsize=(6.0, 5.5))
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
    rng: np.random.Generator | None = None,
) -> tuple[Figure, ...]:
    """Plot one registry benchmark, dispatching on its dimensionality.

    One-dimensional benchmarks with a single output get a function-curve
    figure; two-dimensional benchmarks get a surface figure and a
    classification-projection figure. Benchmarks with three or more
    dimensions, or more than one output, have no plot; only the statistics table applies.

    Parameters
    ----------
    key : str
        Registry key to plot.
    statistics : BenchmarkStatistics, optional
        Precomputed statistics with the same benchmark key; computed with
        default settings when omitted. A mismatch fails before figure creation.
    rng : numpy.random.Generator, optional
        Generator used for statistics computation and point subsampling.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        Zero, one, or two figures depending on the benchmark's dimensionality.
    """

    entry = BENCHMARK_REGISTRY[key]
    dimensions = entry.design_space_lower_bound.shape[0]
    resolved_statistics = (
        compute_benchmark_statistics(key, rng=rng) if statistics is None else statistics
    )
    if resolved_statistics.benchmark_key != key:
        raise ValueError("statistics benchmark_key must match key")
    if dimensions == 1 and resolved_statistics.output_values.shape[1] == 1:
        return (plot_benchmark_1d(resolved_statistics),)
    if dimensions == 2 and resolved_statistics.output_values.shape[1] == 1:
        return (
            plot_benchmark_2d_surface(resolved_statistics),
            plot_benchmark_2d_projection(resolved_statistics, rng=rng),
        )
    return ()


if __name__ == "__main__":
    print_benchmark_statistics_table()
