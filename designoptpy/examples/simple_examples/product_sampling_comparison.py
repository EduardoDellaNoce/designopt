# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare the individual and the all-feasible sampler of a product of component regions.

Run from designoptpy with ``python examples/simple_examples/product_sampling_comparison.py``.

Problem. A component solution space is a Cartesian product of component regions: a full design
is inside when each component region holds the coordinates of its component. This lesson
samples such a product with the two samplers of the library and counts their work. Three
analytic component regions (:class:`~designoptpy.sso.AnalyticalRegion`) split four full-design
variables with the layout ``[[0, 1], [2], [3]]``:

- component 0: the disk of radius 0.3 at ``(0.5, 0.5)`` in ``[0, 1]^2``, with the score
  ``|x - c|^2 - 0.3^2``. Proposals come from the box ``[0.2, 0.8]^2``, which also bounds the
  region, so a proposal is accepted with the probability ``pi * 0.09 / 0.36 = pi/4``;
- component 1: the interval ``[0, 0.4]`` in ``[0, 1]``, with the score ``x - 0.4``; acceptance
  0.4;
- component 2: the interval ``[0.5, 1]`` in ``[0, 1]``, with the score ``0.5 - x``; acceptance
  0.5.

Steps. From one random stream, the lesson draws ``number_samples`` full designs with
:func:`~designoptpy.sso.sample_individual_feasible` and then with
:func:`~designoptpy.sso.sample_all_feasible`. No padding rows are kept. It reports the proposal
and membership-test counts of each sampler beside their expectations.

Theory. Both samplers use rejection sampling: they draw uniform proposals in a box and keep
those inside the region. Kept uniform proposals are uniform samples of the region. Both
samplers therefore return uniform samples of the same product region.

- The all-feasible sampler, or joint sampler, proposes complete designs and keeps one only if
  every component accepts it. Its acceptance probability is the product
  ``p1 p2 p3 = pi/4 * 0.4 * 0.5 = 0.157``, so it needs about ``N / (p1 p2 p3)`` proposals
  (1273 for ``N = 200``), and every component tests every proposal (3820 tests).
- The individual sampler fills each component separately. Component ``i`` needs about
  ``N / p_i`` proposals and tests only itself: ``200 (4/pi + 2.5 + 2) = 1155`` tests in total.
  The product of independent uniform component samples is a uniform sample of the product.
- With many components, the product of the acceptance probabilities decays quickly. This is why
  component solution space optimization (SSO) uses the individual sampler by default. The joint
  sampler stays the simplest correct sampler. Use it, with its own generator, to draw an
  independent validation sample of a returned component solution space.
- "Feasible" in both sampler names means inside every component region. The samplers evaluate
  no requirement.

A sampler counts every proposal of a batch, also the proposals after the last needed
acceptance, so a measured count can differ from its expectation.
:func:`~designoptpy.sso.sample_individual_feasible` draws batches of ``number_samples``
component proposals, so its count exceeds the expectation (1600 against about 1155 with the
default seed). :func:`~designoptpy.sso.sample_all_feasible` sizes each batch by the missing
designs, so its count varies around the expectation (1164 against about 1273).

What a run prints, saves, and shows. A call of :func:`run`, and also direct execution, prints
the regions, the measured counts of each sampler, and the expected counts. It records the
console output and saves the Portable Network Graphics (PNG) figure
``product_sampling_comparison.png`` in a new ``RESULTS/product_sampling_comparison/<timestamp>``
folder below the current folder. The figure shows both samples of component 0 over the disk and
both samples of components 1 and 2 over their product box. Then it shows the figure and waits
until its window closes. ``results_folder=None``, or the script option ``--no-save``, writes no
file. ``show_figures=False``, or ``--no-show``, opens no window.

Interactive path. Import the module and call :func:`compare_product_samplers` without a figure:

>>> from examples.simple_examples.product_sampling_comparison import compare_product_samplers
>>> comparison = compare_product_samplers(number_samples=1000)  # doctest: +SKIP

Change ``number_samples`` and the seed, and compare the measured counts with the expected
counts. Build regions with a smaller acceptance and watch the joint count grow with the product
of the acceptance probabilities.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    AnalyticalRegion,
    ComponentLayout,
    SamplingControls,
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.figure import Figure

#: Probability that one uniform proposal of each component region is accepted.
ACCEPTANCE_PROBABILITIES: Final[tuple[float, float, float]] = (math.pi / 4.0, 0.4, 0.5)

#: Center and radius of the disk of component 0.
_DISK_CENTER: Final = (0.5, 0.5)
_DISK_RADIUS: Final = 0.3


def disk_score(samples: FloatArray, center: FloatArray, radius: float) -> FloatArray:
    """Return the disk score ``|x - c|^2 - r^2`` of each sample.

    Parameters
    ----------
    samples : FloatArray
        Points of shape ``(n, 2)``.
    center : FloatArray
        Disk center of shape ``(2,)``.
    radius : float
        Positive disk radius.

    Returns
    -------
    FloatArray
        Scores of shape ``(n,)``. A score at or below zero marks a point inside the disk.
    """
    return np.sum((samples - center) ** 2, axis=1) - radius**2


def lower_interval_score(samples: FloatArray) -> FloatArray:
    """Return the score ``x - 0.4`` of the interval ``[0, 0.4]`` of component 1.

    Parameters
    ----------
    samples : FloatArray
        Points of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Scores of shape ``(n,)``. A score at or below zero marks a point at or below 0.4.
    """
    return samples[:, 0] - 0.4


def upper_interval_score(samples: FloatArray) -> FloatArray:
    """Return the score ``0.5 - x`` of the interval ``[0.5, 1]`` of component 2.

    Parameters
    ----------
    samples : FloatArray
        Points of shape ``(n, 1)``.

    Returns
    -------
    FloatArray
        Scores of shape ``(n,)``. A score at or below zero marks a point at or above 0.5.
    """
    return 0.5 - samples[:, 0]


def component_regions() -> tuple[tuple[AnalyticalRegion, ...], ComponentLayout]:
    """Return the three analytic component regions and their layout.

    Returns
    -------
    tuple of (tuple of AnalyticalRegion, ComponentLayout)
        The disk region of component 0, proposed and bounded in ``[0.2, 0.8]^2``; the interval
        regions of components 1 and 2, whose scores alone decide membership
        (``consider_sampling_box=False``); and the layout ``[[0, 1], [2], [3]]`` of four
        full-design variables.

    Notes
    -----
    The score functions are named module functions, not lambdas, so the regions print and
    pickle cleanly.
    """
    unit_line = Box(np.zeros(1), np.ones(1))
    regions = (
        AnalyticalRegion(
            Box(np.zeros(2), np.ones(2)),
            disk_score,
            (np.array(_DISK_CENTER), _DISK_RADIUS),
            sampling_bounds=Box(np.full(2, 0.2), np.full(2, 0.8)),
        ),
        AnalyticalRegion(unit_line, lower_interval_score, consider_sampling_box=False),
        AnalyticalRegion(unit_line, upper_interval_score, consider_sampling_box=False),
    )
    layout = ComponentLayout((np.array([0, 1]), np.array([2]), np.array([3])), dimension=4)
    return regions, layout


@dataclass(frozen=True, slots=True, eq=False)
class ProductSamplingComparison(ImmutableArrayRecord):
    """Store both samples of the product region and the work of each sampler.

    Attributes
    ----------
    regions : tuple of AnalyticalRegion
        The three component regions (borrowed library records).
    layout : ComponentLayout
        Layout ``[[0, 1], [2], [3]]`` of the four full-design variables.
    acceptance_probabilities : FloatArray
        Analytic acceptance probability of one proposal of each component:
        ``(pi/4, 0.4, 0.5)``.
    individual : SamplingResult
        Result of :func:`~designoptpy.sso.sample_individual_feasible`.
    all_feasible : SamplingResult
        Result of :func:`~designoptpy.sso.sample_all_feasible`.
    individual_proposals : int
        Component rows that the individual sampler proposed, ``individual.attempted_count``.
    all_feasible_proposals : int
        Complete designs that the joint sampler proposed, ``all_feasible.attempted_count // 3``.
    individual_membership_tests : int
        Component membership tests of the individual sampler, equal to its proposals: each
        component row is tested by its own component only.
    all_feasible_membership_tests : int
        Component membership tests of the joint sampler, ``all_feasible.attempted_count``:
        each of the three components tests every complete design.
    """

    regions: tuple[AnalyticalRegion, ...]
    layout: ComponentLayout
    acceptance_probabilities: FloatArray
    individual: SamplingResult
    all_feasible: SamplingResult
    individual_proposals: int
    all_feasible_proposals: int
    individual_membership_tests: int
    all_feasible_membership_tests: int


def compare_product_samplers(
    *, number_samples: int = 200, rng: np.random.Generator | int | None = 4
) -> ProductSamplingComparison:
    """Sample the product region with the individual and the all-feasible sampler.

    The function prints the component regions and the requested count. It then draws
    ``number_samples`` complete designs with :func:`~designoptpy.sso.sample_individual_feasible`
    and then with :func:`~designoptpy.sso.sample_all_feasible`, from one generator, and prints
    one line with the counts, batches, and seconds of each sampler when it finishes. Neither
    sampler keeps padding rows (``SamplingControls(maximum_padding=0)``), so the individual
    count holds component proposals only. The function draws no figure and writes no file.

    Parameters
    ----------
    number_samples : int, default=200
        Complete designs of each sample, at least 4.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the shared stream, converted once with ``numpy.random.default_rng``. The
        joint sampler continues the stream after the individual sampler. A supplied Generator
        advances. NumPy's global random state stays unchanged.

    Returns
    -------
    ProductSamplingComparison
        Regions, layout, analytic acceptance probabilities, both sampling results, and the
        proposal and membership-test counts.

    Raises
    ------
    TypeError
        If ``number_samples`` is not an integer.
    ValueError
        If ``number_samples`` is below 4.

    Notes
    -----
    Each sampler counts one unit of ``attempted_count`` for each component membership test.
    The check runs before the first draw, so a supplied generator does not advance on invalid
    input.
    """
    count = validate_integer(number_samples, "number_samples", minimum=4)
    generator = np.random.default_rng(rng)
    regions, layout = component_regions()
    probabilities = ACCEPTANCE_PROBABILITIES
    print(
        "Component regions: disk of radius 0.3 at (0.5, 0.5) proposed in [0.2, 0.8]^2 "
        f"(acceptance pi/4 = {probabilities[0]:.3f}); interval [0, 0.4] in [0, 1] "
        f"(acceptance {probabilities[1]:g}); interval [0.5, 1] in [0, 1] "
        f"(acceptance {probabilities[2]:g})",
        flush=True,
    )
    print(f"Requested complete designs: {count}", flush=True)
    controls = SamplingControls(maximum_padding=0)
    start = time.perf_counter()
    individual = sample_individual_feasible(regions, layout, count, generator, controls=controls)
    print(
        f"sample_individual_feasible: {individual.attempted_count} component proposals, "
        f"{individual.attempted_count} membership tests, {individual.batches} batches, "
        f"{time.perf_counter() - start:.2f} s",
        flush=True,
    )
    start = time.perf_counter()
    all_feasible = sample_all_feasible(regions, layout, count, generator, controls=controls)
    components = len(regions)
    print(
        f"sample_all_feasible: {all_feasible.attempted_count // components} complete-design "
        f"proposals, {all_feasible.attempted_count} membership tests, {all_feasible.batches} "
        f"batches, {time.perf_counter() - start:.2f} s",
        flush=True,
    )
    return ProductSamplingComparison(
        regions=regions,
        layout=layout,
        acceptance_probabilities=np.array(probabilities),
        individual=individual,
        all_feasible=all_feasible,
        individual_proposals=individual.attempted_count,
        all_feasible_proposals=all_feasible.attempted_count // components,
        individual_membership_tests=individual.attempted_count,
        all_feasible_membership_tests=all_feasible.attempted_count,
    )


def _print_expectations(comparison: ProductSamplingComparison) -> None:
    """Print the expected counts of both samplers and the joint acceptance probability.

    Parameters
    ----------
    comparison : ProductSamplingComparison
        Result of :func:`compare_product_samplers`.

    Returns
    -------
    None
        No return value. The function prints to standard output with ``flush=True``.

    Notes
    -----
    Component ``i`` needs about ``N / p_i`` proposals to accept ``N`` of them, so the
    individual sampler needs about ``N * sum(1 / p_i)``. The joint sampler needs about
    ``N / prod(p_i)`` complete designs, and each one costs one test per component.
    """
    count = comparison.individual.samples.shape[0]
    probabilities = comparison.acceptance_probabilities
    components = probabilities.size
    individual = count * float(np.sum(1.0 / probabilities))
    joint_probability = float(np.prod(probabilities))
    joint = count / joint_probability
    print(
        "Expected proposals until the last needed acceptance: sample_individual_feasible "
        f"about {individual:.0f} component proposals; sample_all_feasible about {joint:.0f} "
        f"complete designs ({components * joint:.0f} membership tests)",
        flush=True,
    )
    print(
        "A sampler counts every proposal of a batch, also the proposals after the last needed "
        "acceptance, so a measured count can differ from the expectation.",
        flush=True,
    )
    factors = " x ".join(f"{value:.3g}" for value in probabilities)
    print(f"Joint acceptance probability {joint_probability:.3g} = {factors}", flush=True)


def draw_comparison(comparison: ProductSamplingComparison) -> Figure:
    """Draw both samples over component 0 and over the product of components 1 and 2.

    The left panel draws the disk boundary of component 0 and both samples on ``x1`` and
    ``x2``. The right panel draws the box ``[0, 0.4] x [0.5, 1]`` of components 1 and 2 as a
    dashed outline and both samples on ``x3`` and ``x4``. The individual sample uses blue dots,
    the joint sample purple open circles. Samples are neither good nor bad designs, so they use
    item colors. One legend above the panels names each item once.

    Parameters
    ----------
    comparison : ProductSamplingComparison
        Result of :func:`compare_product_samplers`.

    Returns
    -------
    Figure
        Pyplot figure with two panels. Pyplot keeps the figure until
        ``matplotlib.pyplot.close(figure)``.

    Notes
    -----
    The function draws inside ``matplotlib.pyplot.rc_context(figure_style())``. Both panels
    have equal axis scales on ``[0, 1]^2``, so the disk looks round. The disk is the exact
    circle, not a grid classification. A figure that fails to draw is closed before the error
    propagates.
    """
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import ITEM_COLORS, NEUTRAL_COLOR, figure_style

    individual = comparison.individual.samples
    joint = comparison.all_feasible.samples
    # The text font (cmr10) draws "_" as another glyph; math text draws the underscore.
    individual_label = r"sample$\_$individual$\_$feasible"
    joint_label = r"sample$\_$all$\_$feasible"
    with plt.rc_context(figure_style()):
        figure = plt.figure(figsize=(9.0, 4.6))
        try:
            disk_axes, product_axes = figure.subplots(1, 2)
            angles = np.linspace(0.0, 2.0 * np.pi, 200)
            disk_axes.plot(
                _DISK_CENTER[0] + _DISK_RADIUS * np.cos(angles),
                _DISK_CENTER[1] + _DISK_RADIUS * np.sin(angles),
                color=NEUTRAL_COLOR,
                label="disk boundary",
            )
            product_axes.plot(
                [0.0, 0.4, 0.4, 0.0, 0.0],
                [0.5, 0.5, 1.0, 1.0, 0.5],
                color=NEUTRAL_COLOR,
                linestyle="--",
                label="product of components 1 and 2",
            )
            for axes, columns in ((disk_axes, [0, 1]), (product_axes, [2, 3])):
                axes.scatter(
                    individual[:, columns[0]],
                    individual[:, columns[1]],
                    marker=".",
                    color=ITEM_COLORS[0],
                    label=individual_label,
                )
                axes.scatter(
                    joint[:, columns[0]],
                    joint[:, columns[1]],
                    marker="o",
                    s=12,
                    facecolors="none",
                    edgecolors=ITEM_COLORS[3],
                    label=joint_label,
                )
                axes.set_aspect("equal")
                axes.set_xlim(0.0, 1.0)
                axes.set_ylim(0.0, 1.0)
                axes.set_xlabel(f"$x_{{{columns[0] + 1}}}$")
                axes.set_ylabel(f"$x_{{{columns[1] + 1}}}$")
            disk_axes.set_title("Component 0: disk", fontsize="medium")
            product_axes.set_title(
                "Components 1 and 2: membership tests "
                f"{comparison.individual_membership_tests} vs "
                f"{comparison.all_feasible_membership_tests}",
                fontsize="medium",
            )
            handles: dict[str, Artist] = {}
            for axes in (disk_axes, product_axes):
                for handle, label in zip(*axes.get_legend_handles_labels(), strict=True):
                    handles.setdefault(label, handle)
            figure.legend(
                list(handles.values()), list(handles), loc="outside upper center", ncols=2
            )
        except BaseException:
            plt.close(figure)
            raise
    return figure


def run(
    *,
    number_samples: int = 200,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> ProductSamplingComparison:
    """Compare the two product samplers, print their counts, and draw one figure.

    The function calls :func:`compare_product_samplers`, prints the expected counts and the
    joint acceptance probability, and draws the figure of :func:`draw_comparison`.

    Parameters
    ----------
    number_samples : int, default=200
        Complete designs of each sample, at least 4.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the shared stream (see :func:`compare_product_samplers`). A supplied
        Generator advances. NumPy's global random state stays unchanged.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/product_sampling_comparison/<timestamp>`` run
        folder. A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and the Portable
        Network Graphics (PNG) file ``product_sampling_comparison.png``. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then it closes the figure.
    keep_figures : bool, default=False
        Keep the figure open as a pyplot figure after the call. With ``show_figures``, the
        window opens without waiting. Without ``show_figures``, nothing is displayed until the
        caller calls ``matplotlib.pyplot.show()``. With ``results_folder=None`` and both
        options False, the call draws no figure.

    Returns
    -------
    ProductSamplingComparison
        Result of :func:`compare_product_samplers`.

    Raises
    ------
    TypeError
        If ``number_samples`` is not an integer, or ``rng`` has a type that
        ``numpy.random.default_rng`` rejects.
    ValueError
        If ``number_samples`` is below 4, or ``numpy.random.default_rng`` rejects the value of
        ``rng``.

    Notes
    -----
    Every input check runs before the run folder is created. The default run prints, for
    example (DesignOptPy, seed 4; the seconds vary)::

        sample_individual_feasible: 1600 component proposals, 1600 membership tests, 8 batches, 0.01 s
        sample_all_feasible: 1164 complete-design proposals, 3492 membership tests, 39 batches, 0.01 s

    The figure is shown only after the run folder closes, because the open run folder copies
    the console output of the whole process. A figure that fails to draw or save is closed
    before the error propagates.
    """  # noqa: E501
    validate_integer(number_samples, "number_samples", minimum=4)
    generator = np.random.default_rng(rng)
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("product_sampling_comparison", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        comparison = compare_product_samplers(number_samples=number_samples, rng=generator)
        _print_expectations(comparison)
        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure

            # Interactive mode (plt.ion(), for example in IPython with a window backend)
            # displays a pyplot figure when it is created: before the show step, and also
            # with show_figures=False. plt.ioff() turns it off here and restores it on exit.
            with plt.ioff():
                try:
                    figure = draw_comparison(comparison)
                    figures.append(figure)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "product_sampling_comparison.png")
                except BaseException:
                    for figure in figures:
                        plt.close(figure)
                    raise
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare the individual and the all-feasible sampler of a product of component "
            "regions, record the run below RESULTS in the current folder, and show one figure."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
