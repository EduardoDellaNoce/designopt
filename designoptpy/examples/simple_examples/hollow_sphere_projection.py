# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Show the pairwise projections of a hollow sphere around a fixed design box.

The design variables are ``x_1``, ``x_2``, and ``x_3``. A design is good when its distance from
the origin lies between an inner and an outer radius, both included. The study states the two
limits as two separate requirements: requirement 1 keeps a design inside the outer radius, and
requirement 2 keeps it outside the inner radius. A bad design therefore violates one of the two,
and the figure marks which sphere it crosses. The problem has no physical feasibility
requirement, so a good design is also a valid design.

For each pair of variables, a selective projection samples the two variables across their full
design-space ranges and the third variable inside the design box. The three panels show
``(x_1, x_2)``, ``(x_1, x_3)``, and ``(x_2, x_3)``.

A call of :func:`run`, and also direct execution, prints the run folder, the number of
evaluated designs, one line of counts per pair, and the elapsed time. It records a new
``RESULTS/hollow_sphere_projection/<timestamp>`` folder below the current folder with
``Console Output.txt``, the figure ``SelectiveDesignSpaceProjection.png``, and ``Results.json``,
the settings with the counts of each pair, and then shows the figure. ``results_folder=None``,
or the script option ``--no-save``, writes no file; ``--no-show`` opens no window. The default
run is short. Interactive path::

    import numpy as np

    from designoptpy.core.geometry import Box
    from examples.simple_examples.hollow_sphere_projection import run

    projection = run(number_samples=200, results_folder=None)    # fast first run, no file
    projection.projections[0].samples.shape
    run(design_box=Box(np.full(3, -2.0), np.full(3, 2.0)))      # reaches the inner sphere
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
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import MappingEvaluator

if TYPE_CHECKING:
    # Matplotlib loads only when a run draws the figure (see run).
    from matplotlib.figure import Figure

    from designoptpy.sso import ProjectionEvaluation

if TYPE_CHECKING or __package__:
    from .geometric_models import distance_to_centers
else:
    from geometric_models import distance_to_centers

#: Zero-based coordinate pairs of the three panels: (x_1, x_2), (x_1, x_3), (x_2, x_3).
PROJECTION_PAIRS: Final[tuple[tuple[int, int], ...]] = ((0, 1), (0, 2), (1, 2))

#: Largest ``number_samples``: the projection functions cap the three pairs at 2,000,000
#: evaluations in all.
_MAXIMUM_SAMPLES_PER_PAIR: Final[int] = 666_666


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HollowSphereProjection(ImmutableArrayRecord):
    """Store the boxes and the evaluated projections of one run.

    Attributes
    ----------
    design_space : Box
        Three-dimensional design space; each panel spans two of its intervals.
    design_box : Box
        Box inside ``design_space`` that bounds the third variable of each panel.
    projections : tuple[ProjectionEvaluation, ...]
        One evaluated projection per pair, in ``PROJECTION_PAIRS`` order. Each holds the
        sampled full designs (``samples``), ``is_good``, and ``requirement_violated`` (1 outside
        the outer radius, 2 inside the inner radius, 0 for a good design).
    elapsed_seconds : float
        Wall-clock time of the run after the input checks, including the figure, measured
        with ``time.perf_counter``.
    """

    design_space: Box
    design_box: Box
    projections: tuple[ProjectionEvaluation, ...]
    elapsed_seconds: float


def shell_distances(designs: FloatArray) -> FloatArray:
    """Return the distance from the origin twice, one column per sphere requirement.

    Parameters
    ----------
    designs : FloatArray
        Finite real design matrix of shape ``(n_samples, 3)``, one design per row.

    Returns
    -------
    FloatArray
        ``(n_samples, 2)`` matrix with the Euclidean distance ``||x||`` in both columns.

    Notes
    -----
    Two equal columns let the evaluator give each sphere its own requirement: an upper limit
    on column 1 (the outer radius) and a lower limit on column 2 (the inner radius). The
    projection figure then gives each violation its own category.
    """
    distance = distance_to_centers(designs)
    return np.hstack([distance, distance])


def _radius(value: float, name: str, *, allow_zero: bool) -> float:
    """Return a radius as a finite float that is positive, or nonnegative with ``allow_zero``.

    Parameters
    ----------
    value : float
        Candidate radius.
    name : str
        Argument name for the error text.
    allow_zero : bool
        Accept zero.

    Returns
    -------
    float
        The radius.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    ValueError
        If ``value`` is not finite, negative, or zero without ``allow_zero``.
    """
    message = f"{name} must be a {'nonnegative' if allow_zero else 'positive'} finite number"
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(message)
    radius = float(value)
    if not math.isfinite(radius) or radius < 0.0 or (radius == 0.0 and not allow_zero):
        raise ValueError(message)
    return radius


def run(
    *,
    inner_radius: float = 3.0,
    outer_radius: float = 5.0,
    design_space: Box | None = None,
    design_box: Box | None = None,
    number_samples: int = 3_000,
    plot_intervals: bool = True,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> HollowSphereProjection:
    """Evaluate and plot the three pairwise projections of a hollow sphere around a design box.

    The function checks every input, then opens the run folder. It evaluates ``number_samples``
    designs for each pair of ``PROJECTION_PAIRS``. When the call saves, shows, or keeps the
    figure, it draws the projections in one figure with three panels; otherwise it evaluates
    the same projections without graphics. It prints the total number of designs, the counts of
    each pair, and the elapsed time.

    Parameters
    ----------
    inner_radius : float, default=3.0
        Nonnegative finite inner radius. Zero gives a solid ball that includes its center,
        the origin.
    outer_radius : float, default=5.0
        Positive finite outer radius. No check relates the two radii: with ``inner_radius >
        outer_radius`` every design is bad.
    design_space : Box or None, default=None
        Three-dimensional design space. ``None`` uses ``[-6, 6]`` for every coordinate.
    design_box : Box or None, default=None
        Three-dimensional box inside ``design_space`` that bounds the third variable of each
        panel. ``None`` uses ``[-4, -3, -2]`` to ``[2, 3, 4]``.
    number_samples : int, default=3000
        Positive number of designs per pair, at most 666,666 (the projection functions cap the
        three pairs at 2,000,000 evaluations).
    plot_intervals : bool, default=True
        Mark the intervals of the design box on the panel axes.
    rng : numpy.random.Generator, int, or None, default=4
        Source of the sampling generator: a Generator, an integer seed, or None for fresh
        operating-system entropy. A supplied generator advances. NumPy's global random state
        stays unchanged. With or without the figure, the same ``rng`` gives the same designs.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/hollow_sphere_projection/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder holds ``Console Output.txt``,
        ``SelectiveDesignSpaceProjection.png``, and ``Results.json``, the settings with the
        counts of each pair. None writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    HollowSphereProjection
        The boxes and the three evaluated projections.

    Raises
    ------
    ValueError
        If a radius is outside its domain, a box does not have three coordinates,
        ``design_box`` does not lie inside ``design_space``, or ``number_samples`` is not a
        positive integer of at most 666,666. Every check runs before the run folder is created.
    TypeError
        If a radius, ``number_samples``, a box, ``plot_intervals``, ``show_figures``, or
        ``keep_figures`` has the wrong type.

    Notes
    -----
    Two distance requirements. The evaluator measures the distance ``d(x) = ||x||`` twice and
    limits column 1 by ``d(x) <= outer_radius`` and column 2 by ``d(x) >= inner_radius``. With
    ``inner_radius <= outer_radius``, a design inside the inner ball cannot also lie outside
    the outer sphere, so each bad design violates exactly one requirement. The figure marks a
    design outside the outer radius with a red cross and a design inside the inner radius with
    a dark-red open triangle; both are bad designs.

    Selective projection. For the pair ``(i, j)``, the variables ``i`` and ``j`` vary across
    their full design-space ranges and the third variable varies inside the design box. The
    colors therefore show where good designs exist for the box values of the third variable.
    The intervals mark the projection of the design box. Each panel of the default design space
    spans 12 by 12 units, so 3000 samples give about 21 points per unit area and draw the ring
    edges clearly; 1000 samples give about 7 and leave the edges ragged.

    Limits. The projections come from finite samples. A good point shows one sampled good
    design; it does not prove that every design with the same two coordinates is good. A
    category without a sample has no legend entry. Tip: a design box of ``[-2, 2]`` in every
    coordinate reaches the inner sphere and shows more designs inside the inner radius.
    """
    # Input checks: an invalid input raises before the run folder exists.
    inner_radius = _radius(inner_radius, "inner_radius", allow_zero=True)
    outer_radius = _radius(outer_radius, "outer_radius", allow_zero=False)
    if design_space is None:
        design_space = Box(np.full(3, -6.0), np.full(3, 6.0))
    if design_box is None:
        design_box = Box(np.array([-4.0, -3.0, -2.0]), np.array([2.0, 3.0, 4.0]))
    for name, value in (("design_space", design_space), ("design_box", design_box)):
        if not isinstance(value, Box):
            raise TypeError(f"{name} must be a Box or None")
        if value.dimension != 3:
            raise ValueError(f"{name} must have three coordinates")
    if np.any(design_box.lower < design_space.lower) or np.any(
        design_box.upper > design_space.upper
    ):
        raise ValueError("design_box must lie inside design_space")
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    if number_samples > _MAXIMUM_SAMPLES_PER_PAIR:
        raise ValueError(f"number_samples must be at most {_MAXIMUM_SAMPLES_PER_PAIR}")
    for name, flag in (
        ("plot_intervals", plot_intervals),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool")
    generator = np.random.default_rng(rng)

    started = time.perf_counter()
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("hollow_sphere_projection", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)

        # Step 1: two requirements, one per sphere. Requirement 1 is the outer limit and
        # requirement 2 the inner limit; an infinite limit leaves its side free.
        evaluator = MappingEvaluator(
            shell_distances,
            performance_lower=np.array([-np.inf, inner_radius]),
            performance_upper=np.array([outer_radius, np.inf]),
        )

        # Step 2: the projections, with the figure when it is saved, shown, or kept. Both
        # branches draw the same designs for the same generator. This module imports pyplot,
        # so it loads here and not at script import.
        if archive is not None or show_figures or keep_figures:
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.style import BAD_COLOR, darker_color, figure_style
            from designoptpy.sso.plotting import plot_selective_projection

            # Interactive mode (plt.ion()) would display the figure when it is created.
            # plt.ioff() turns it off here and restores it on exit. figure_style() gives the
            # figure the font, sizes, and layout of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                # The library closes the figure that it created if drawing or saving fails.
                plotted = plot_selective_projection(
                    evaluator,
                    design_box,
                    design_space,
                    desired_pairs=PROJECTION_PAIRS,
                    number_samples=number_samples,
                    rng=generator,
                    plot_grid=(1, 3),
                    axes_labels=("$x_1$", "$x_2$", "$x_3$"),
                    projection_options={
                        "plot_intervals": plot_intervals,
                        "requirement_labels": (
                            "outside the outer radius",
                            "inside the inner radius",
                        ),
                        "requirement_colors": (BAD_COLOR, darker_color(BAD_COLOR)),
                    },
                    save_folder=None if archive is None else archive.path,
                )
            figures.append(plotted.figure)
            projections = plotted.projections
        else:
            from designoptpy.sso.plotting import evaluate_selective_projection

            projections = evaluate_selective_projection(
                evaluator,
                design_box,
                design_space,
                desired_pairs=PROJECTION_PAIRS,
                number_samples=number_samples,
                rng=generator,
            )

        # Step 3: the counts of each pair. A bad design names its violated requirement.
        total = sum(projection.samples.shape[0] for projection in projections)
        print(f"Projection evaluated: {total} designs.", flush=True)
        for projection in projections:
            first, second = projection.dimensions
            violated = np.asarray(projection.requirement_violated)
            print(
                f"  x_{first + 1}-x_{second + 1}: "
                f"{int(np.count_nonzero(projection.is_good))} good designs, "
                f"{int(np.count_nonzero(violated == 1))} outside the outer radius, "
                f"{int(np.count_nonzero(violated == 2))} inside the inner radius.",
                flush=True,
            )
        elapsed_seconds = time.perf_counter() - started
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            # The results file is the last file of the run: the settings and the printed counts
            # of each pair. The returned record keeps the designs.
            pairs: list[RunResultsValue] = []
            for projection in projections:
                first, second = projection.dimensions
                violated = np.asarray(projection.requirement_violated)
                pairs.append(
                    {
                        "dimensions": [int(first), int(second)],
                        "samples": int(projection.samples.shape[0]),
                        "good": int(np.count_nonzero(projection.is_good)),
                        "outside_outer_radius": int(np.count_nonzero(violated == 1)),
                        "inside_inner_radius": int(np.count_nonzero(violated == 2)),
                    }
                )
            write_run_results(
                archive.path,
                run_name="hollow_sphere_projection",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "inner_radius": inner_radius,
                    "outer_radius": outer_radius,
                    "design_space": {
                        "lower": design_space.lower.tolist(),
                        "upper": design_space.upper.tolist(),
                    },
                    "design_box": {
                        "lower": design_box.lower.tolist(),
                        "upper": design_box.upper.tolist(),
                    },
                    "number_samples": number_samples,
                    "plot_intervals": plot_intervals,
                    "seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                },
                results={"pairs": pairs},
            )
    if figures:
        import matplotlib.pyplot as plt

        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return HollowSphereProjection(
        design_space=design_space,
        design_box=design_box,
        projections=tuple(projections),
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the pairwise projections of a hollow sphere, record the run below RESULTS "
            "in the current folder, and show the figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers. Display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
