# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Score Latin hypercube designs of the two-variable car crash and find the best sampled one.

Problem. A vehicle with two energy-absorbing structures hits a rigid wall. The design
variables are the constant compression forces ``F1`` and ``F2`` of the two structures, in
newtons. :func:`engineering_applications.car_crash_2d` returns the remaining energy
``E_rem`` [J], the peak acceleration ``a_max`` [m/s^2], and the deformation order
``F1 - F2`` [N]. A good design meets every performance requirement: ``E_rem <= 0``,
``0 <= a_max <= 313.92 m/s^2``, and ``F1 - F2 <= 0``. The model has no physical feasibility
requirement, so every good design is valid.

Steps of :func:`run`:

1. A mapping evaluator divides each signed margin by its normalization factor. For an upper
   limit, the deficit is ``(response - upper)/factor``; for a lower limit it is
   ``(lower - response)/factor``. The default factors are ``[5.3e5 J, 313.92 m/s^2, 1.7e6 N]``.
2. ``number_samples`` designs fill the force box as a Latin hypercube. A Latin hypercube
   divides each coordinate range into ``number_samples`` equal intervals and places one
   coordinate value in each interval.
3. One evaluator call returns the normalized deficits and the raw responses of all designs.
4. :func:`designoptpy.core.deficit_to_label_score` labels and scores each design. A good
   design scores the negative geometric mean of its normalized margins, so a larger margin
   gives a smaller score. A bad design scores the Euclidean norm of its positive deficits.
   Every good design scores at most zero, and every bad design scores above zero.
5. The best sampled design is the row with the smallest score (the first row on ties).

Theory. The factors make the unlike response units comparable. They are illustrative choices,
not uncertainty estimates; the acceleration factor equals the acceleration limit. The best
sampled design has the largest normalized margins of the sample. Studies of solution spaces
call such a design the most robust design. A common factor for all three scales keeps the
score order. A change of one scale can change the order of the bad designs, whose Euclidean
norm adds the scaled violations. It cannot change the order of the good designs: the geometric
mean of the margins changes by the same positive factor for every good design.

Analytic reference. For ``d1 = d2``, the smallest score of a good design lies at
``F1* = E/(2 d1) = 405600 N`` and ``F2* = (2 M + F1*)/3 = 553760 N``, with the kinetic energy
``E = m v0^2/2`` and the permitted force ``M = m a_limit``. A good design with ``F1 <= F2``
maximizes ``ln(d1 F1 + d2 F2 - E) + ln(M - F2) + ln(F2 - F1)``. The ``F1`` condition gives
``F1 = E/(2 d1)``, and the ``F2`` condition gives ``2 (M - F2) = F2 - F1``. The factors scale
the product of the margins but not its maximizer. With the default factors, the best score is
``-0.0951854``. About ``4.939e10 / 8.1e11 = 6.1`` percent of the force box is good.

Limits. The smallest observed score identifies the best sampled margins. It is not robustness
to an uncertainty model, and it is not a global optimum.

Output. A run prints the number of scored and good designs and the best sampled design, then
the elapsed time. A default run records a new ``RESULTS/crash_score_landscape/<timestamp>``
run folder below the current folder with ``Console Output.txt``, the three-dimensional
figure ``performance_score.png`` (the border of good designs at height zero, the score cloud,
and the best sampled score), and last ``Results.json``: the settings after defaults and the
summary of the best sampled design in one strict JSON file, whose path the run prints. Then it
shows the figure and waits until the user closes the window.
``run(results_folder=None, show_figures=False)`` writes no file and draws no figure. The script
accepts ``--no-save`` and ``--no-show``.

Interactive learning path: ``result = run(results_folder=None, show_figures=False)``, then
inspect ``result.designs[result.best_index]`` and ``result.scores[result.is_good]``.
``run(number_samples=1_000)`` shows how a smaller sample moves the best sampled design away
from the analytic optimum ``(405600, 553760) N``.
"""

from __future__ import annotations

import argparse
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import CallableMapping, deficit_to_label_score
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, as_vector
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.sampling import latin_hypercube_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso import MappingEvaluationMetadata, MappingEvaluator, MeasureDeficitOptions

if TYPE_CHECKING or __package__:
    from .engineering_applications import CrashGoodGeometry, car_crash_2d, car_crash_good_geometry
else:
    from engineering_applications import CrashGoodGeometry, car_crash_2d, car_crash_good_geometry

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True, eq=False)
class CrashScoreLandscapeResult(ImmutableArrayRecord):
    """Store the scored Latin hypercube designs of the crash and the best sampled design.

    Attributes
    ----------
    geometry : CrashGoodGeometry
        Analytic polygon of good designs and the largest good box, in newtons.
    designs : FloatArray, shape (n, 2)
        Latin hypercube designs ``[F1, F2]``, in newtons.
    performance_measures : FloatArray, shape (n, 3)
        Raw responses: remaining energy [J], peak acceleration [m/s^2], and order [N].
    performance_deficit : FloatArray, shape (n, 3)
        Normalized deficits. A deficit at most zero meets its requirement.
    physical_feasibility_deficit : FloatArray, shape (n, 0)
        Empty: the model has no physical feasibility requirement.
    normalization_factors : FloatArray, shape (3,)
        Factors that the evaluator applied.
    is_good : BoolArray, shape (n,)
        True for a design that meets every performance requirement.
    scores : FloatArray, shape (n,)
        Requirement score of each design: at most zero exactly for the good rows.
    best_index : int
        Zero-based row of the smallest score (the first row on ties).
    elapsed_seconds : float
        Time from the start of :func:`run` to the end of the scoring, in seconds, measured
        with ``time.perf_counter``. It excludes the figure.
    """

    geometry: CrashGoodGeometry
    designs: FloatArray
    performance_measures: FloatArray
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    normalization_factors: FloatArray
    is_good: BoolArray
    scores: FloatArray
    best_index: int
    elapsed_seconds: float


def _finite_vector(value: ArrayLike, size: int, name: str) -> FloatArray:
    """Return a finite real vector of a given length, or raise an error that names the keyword.

    Parameters
    ----------
    value : array_like
        Candidate vector.
    size : int
        Required number of entries.
    name : str
        Keyword name for the error message.

    Returns
    -------
    FloatArray, shape (size,)
        The entries as a new float64 vector.

    Raises
    ------
    ValueError
        If the value is not a real vector with ``size`` finite entries.
    """
    vector = as_vector(value, name=name)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with {size} entries")
    return np.array(vector, dtype=np.float64)


def _flag(value: object, name: str) -> bool:
    """Return a Boolean keyword, or raise ``TypeError`` that names it.

    Parameters
    ----------
    value : object
        Candidate truth value.
    name : str
        Keyword name for the error message.

    Returns
    -------
    bool
        The value itself.

    Raises
    ------
    TypeError
        If the value is not a Python Boolean.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def run(
    *,
    system_parameters: ArrayLike = (2000.0, 0.3, 0.3, 15.6),
    design_space_lower: ArrayLike = (1e5, 1e5),
    design_space_upper: ArrayLike = (1e6, 1e6),
    maximum_acceleration: float = 32.0 * 9.81,
    normalization_factors: ArrayLike = (5.3e5, 313.92, 1.7e6),
    number_samples: int = 100_000,
    rng: np.random.Generator | int | None = 4,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CrashScoreLandscapeResult:
    """Score Latin hypercube crash designs and report the best sampled design.

    The function evaluates all designs in one batch, labels and scores them, and prints the
    good share and the best sampled design. The module docstring states the problem, the
    steps, the analytic reference, and the theory.

    Parameters
    ----------
    system_parameters : array_like of shape (4,), default=(2000.0, 0.3, 0.3, 15.6)
        ``[m, d1, d2, v0]`` in kilograms, metres, metres, and metres per second. Mass and both
        strokes must be positive and the speed nonnegative, all finite.
    design_space_lower, design_space_upper : array_like of shape (2,)
        Bounds of the force box ``[F1, F2]``, in newtons; the defaults are ``(1e5, 1e5)``
        and ``(1e6, 1e6)``. Finite, with ``0 <= lower < upper`` in both coordinates, because
        the model rejects negative forces.
    maximum_acceleration : float, default=32*9.81
        Positive finite peak-acceleration limit, in metres per second squared. It must
        permit a force that absorbs the kinetic energy, or the good region is empty.
    normalization_factors : array_like of shape (3,), default=(5.3e5, 313.92, 1.7e6)
        Positive finite divisors of the energy [J], acceleration [m/s^2], and order [N]
        margins.
    number_samples : int, default=100000
        Positive number of Latin hypercube designs. The default run evaluates about one
        million array values and takes about one second.
    rng : numpy.random.Generator | int | None, default=4
        Random generator of the Latin hypercube, converted once by
        ``numpy.random.default_rng``. An integer seed gives a reproducible run, a Generator
        advances, and None draws fresh operating-system entropy.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/crash_score_landscape/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder holds
        ``Console Output.txt``, ``performance_score.png``, and last ``Results.json`` with the
        settings and the summary of the best sampled design (not the per-row arrays). None
        writes no file.
    show_figures : bool, default=True
        Show the figure after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the window, and then closes the figure.
    keep_figures : bool, default=False
        Leave the figure open in pyplot after the call returns. With ``show_figures``, the
        window opens and the call returns without waiting.

    Returns
    -------
    CrashScoreLandscapeResult
        The geometry, the designs, their raw responses, deficits, labels, and scores, the
        applied factors, the best row, and the elapsed time.

    Raises
    ------
    TypeError
        If ``number_samples`` is not an integer, or a figure option is not a Boolean.
    ValueError
        If a keyword is outside its domain, for example a nonpositive factor, a negative
        lower force bound, or an acceleration limit that leaves no good design. The checks run
        before the run folder is created, so an invalid call writes no file.

    Notes
    -----
    With ``results_folder=None`` and both figure options false, no figure is drawn. A figure
    that fails to draw or save is closed before the error propagates.
    """
    started = time.perf_counter()
    # Check every input before the run folder exists, so an invalid call creates no folder.
    # The analytic geometry also checks the parameters and the limit.
    geometry = car_crash_good_geometry(system_parameters, maximum_acceleration)
    parameters = np.array(as_vector(system_parameters, name="system_parameters"), dtype=float)
    lower = _finite_vector(design_space_lower, 2, "design_space_lower")
    upper = _finite_vector(design_space_upper, 2, "design_space_upper")
    if np.any(lower < 0.0) or np.any(lower >= upper):
        raise ValueError(
            "design_space_lower and design_space_upper must satisfy 0 <= lower < upper"
        )
    factors = _finite_vector(normalization_factors, 3, "normalization_factors")
    if np.any(factors <= 0.0):
        raise ValueError("normalization_factors must be a positive finite vector with 3 entries")
    number_samples = validate_integer(number_samples, "number_samples", minimum=1)
    show_figures = _flag(show_figures, "show_figures")
    keep_figures = _flag(keep_figures, "keep_figures")
    generator = np.random.default_rng(rng)

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("crash_score_landscape", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        # Step 1: the evaluator divides each signed margin by its normalization factor.
        evaluator = MappingEvaluator(
            CallableMapping(car_crash_2d, parameters=parameters, parameter_mode="single"),
            performance_lower=np.array([-np.inf, 0.0, -np.inf]),
            performance_upper=np.array([0.0, float(maximum_acceleration), 0.0]),
            performance_deficit_options=MeasureDeficitOptions(normalization_factor=factors),
        )
        # Step 2: one coordinate value in each of the number_samples intervals of each force.
        designs = latin_hypercube_sample(Box(lower, upper), number_samples, rng=generator)
        # Step 3: one batch gives the deficits and, in the metadata, the raw responses.
        evaluation = evaluator.evaluate(designs)
        assert isinstance(evaluation.metadata, MappingEvaluationMetadata)
        performance_measures = evaluation.metadata.performance_measure
        applied_factors = evaluation.metadata.performance_normalization_factor
        # Step 4: labels and scores; good rows score at most zero, bad rows above zero.
        is_good, scores = deficit_to_label_score(evaluation.performance_deficit)
        # Step 5: the best sampled design (argmin returns the first row on ties).
        best_index = int(np.argmin(scores))
        best = designs[best_index]
        good_count = int(np.count_nonzero(is_good))
        print(
            f"Scored {number_samples} designs: {good_count} good "
            f"({100 * good_count / number_samples:.1f}%). Smallest score "
            f"{scores[best_index]:.4g} at F1 = {best[0]:.4g} N, F2 = {best[1]:.4g} N.",
            flush=True,
        )
        elapsed_seconds = time.perf_counter() - started
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)

        # The figure is drawn only when it is saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.collections import PathCollection

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import (
                GOOD_COLOR,
                figure_size,
                figure_style,
                item_color,
            )

            with plt.ioff(), plt.rc_context(figure_style()):
                figure = plt.figure(figsize=figure_size("square"))
                figures.append(figure)
                try:
                    axes = figure.add_subplot(projection="3d")
                    # At most five ticks per axis keep the tick labels of the square view apart.
                    axes.locator_params(nbins=4)
                    # Matplotlib leaves the labels of 3-D axes out of the layout; a smaller box
                    # keeps them inside the square figure.
                    axes.set_box_aspect(None, zoom=0.85)
                    polygon = geometry.polygon
                    # Green marks only the border of good designs, here at height zero.
                    axes.plot(
                        polygon[:, 0],
                        polygon[:, 1],
                        np.zeros(len(polygon)),
                        color=GOOD_COLOR,
                        label="border of good designs",
                    )
                    # Rasterizing the cloud keeps the file small; the other layers stay vectors.
                    axes.scatter(
                        designs[:, 0],
                        designs[:, 1],
                        scores,
                        s=0.3,
                        linewidths=0,
                        color=item_color(0),
                        rasterized=True,
                        label="performance score",
                    )
                    axes.plot(
                        [best[0], best[0]],
                        [best[1], best[1]],
                        [0.0, float(scores[best_index])],
                        color=item_color(3),
                        marker="o",
                        markersize=6,
                        label="best sampled score",
                    )
                    axes.view_init(elev=30, azim=-37.5)
                    axes.set_xlabel("$F_{1}$ [N]")
                    axes.set_ylabel("$F_{2}$ [N]")
                    axes.set_zlabel("performance score")
                    # Inside the 3D axes, a legend covers tick labels in some views; above the
                    # axes it covers nothing.
                    legend = figure.legend(loc="outside upper center", ncols=2, frameon=False)
                    # The cloud points are tiny; a larger legend key keeps the entry readable.
                    cloud_key = legend.legend_handles[1]
                    if isinstance(cloud_key, PathCollection):
                        cloud_key.set_sizes([20.0])
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "performance_score.png")
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise

        # The results file is the last result file of a saved run. The per-row arrays stay in
        # the returned record; the file holds the summary of the best sampled design.
        if archive is not None and archive.path is not None:
            results_path = write_run_results(
                archive.path,
                run_name="crash_score_landscape",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "system_parameters": parameters.tolist(),
                    "design_space_lower": lower.tolist(),
                    "design_space_upper": upper.tolist(),
                    "maximum_acceleration": float(maximum_acceleration),
                    "normalization_factors": factors.tolist(),
                    "number_samples": number_samples,
                    # A Generator or fresh entropy has no seed to record.
                    "seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                },
                results={
                    "reference_polygon": geometry.polygon.tolist(),
                    "applied_normalization_factors": applied_factors.tolist(),
                    "number_designs": int(designs.shape[0]),
                    "good_count": good_count,
                    "best_index": best_index,
                    "best_design": best.tolist(),
                    "best_score": float(scores[best_index]),
                    "best_performance_measures": performance_measures[best_index].tolist(),
                    "best_performance_deficit": evaluation.performance_deficit[best_index].tolist(),
                },
            )
            print(f"Results: {results_path}", flush=True)
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the window.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return CrashScoreLandscapeResult(
        geometry=geometry,
        designs=designs,
        performance_measures=performance_measures,
        performance_deficit=evaluation.performance_deficit,
        physical_feasibility_deficit=evaluation.physical_feasibility_deficit,
        normalization_factors=applied_factors,
        is_good=is_good,
        scores=scores,
        best_index=best_index,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Score Latin hypercube designs of the two-variable car crash, record the run below "
            "RESULTS in the current folder, and show the score figure."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers; display the INFO records.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
