# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Search a box solution space of the two-variable car crash and compare it with the exact one.

Problem. A vehicle with two energy-absorbing structures hits a rigid wall. The design
variables are the constant compression forces ``F1`` and ``F2`` of the two structures, in
newtons. The system parameters are the mass ``m = 2000 kg``, the critical displacements
(strokes) ``d1 = d2 = 0.3 m``, and the impact speed ``v0 = 15.6 m/s``. The model
:func:`engineering_applications.car_crash_2d` returns three responses per design:

- remaining energy ``E_rem = m*v0**2/2 - (F1*d1 + F2*d2)`` in joules;
- peak acceleration ``a_max = max(F1, F2)/m`` in metres per second squared;
- deformation order ``F1 - F2`` in newtons.

Requirements. A good design meets all performance requirements: ``E_rem <= 0``,
``0 <= a_max <= 32*9.81 = 313.92 m/s^2``, and ``F1 - F2 <= 0``. The model has no physical
feasibility requirement, so every good design is also valid.

Steps of :func:`run`:

1. The analytic reference :func:`engineering_applications.car_crash_good_geometry` gives the
   closed polygon of good designs and the largest axis-aligned good box. With the defaults,
   that box is ``F1 in [294480, 516720] N`` and ``F2 in [516720, 627840] N``, with the area
   ``2.47e10 N^2``.
2. A mapping evaluator turns the three responses into normalized requirement deficits.
3. The start design ``[405000, 405000] N`` is evaluated once. It is the tip of the good
   triangle rounded down, so it keeps a remaining energy of 360 J and is a bad design.
4. Box Solution Space Optimization (SSO) grows the box from the zero-volume box at the start.
   An exploration phase grows and trims the box; a consolidation phase only trims it. Each
   phase runs ``iterations_per_phase`` iterations of ``samples_per_iteration`` designs, with
   a fixed growth rate.
5. The exact good share of the box comes from
   :func:`engineering_applications.good_area_fraction`, without sampling.
6. An independent sampled purity checks the box with new uniform designs.

Theory.

- Each structure absorbs the work ``F*d``. The peak acceleration uses the larger force.
- The largest good box touches all three limits. Its bounds are ``[l, u; u, M]`` with the
  permitted force ``M = m*a_limit`` and ``l = max(0, (E - d2*u)/d1)``, and its area has a
  closed-form maximum.
- SSO samples the candidate box, grows it in exploration, and trims it so that it excludes
  the bad samples. Consolidation only trims. No box of good designs is larger than the
  largest good box. A computed box above 100 percent of that area therefore must hold bad
  designs.
- The exact share intersects the box with the convex polygon of good designs. A box that
  passes the largest good box at its lower right corner crosses the order line ``F1 = F2``;
  the corner triangle beyond that line holds the bad designs.

Limits. The box comes from finite samples. It does not prove that every design inside it is
good. Fewer iterations or samples reduce work and can reduce the size and the purity of the
box. The exact share is available only because this model has a known polygon of good
designs. For a general model, the purity is estimated from new samples.

Output. A run prints the analytic box, the start design, the box with its area ratio and
exact good share, the termination reason with the evaluated designs, the independent purity,
and the elapsed time. A default run records a new ``RESULTS/crash_box_solution_space/<timestamp>``
run folder below the current folder with ``Console Output.txt``, the figure
``solution_box.png`` (the polygon, the box, the largest good box, and the start), the SSO
convergence views in the subfolder ``metrics``, and last ``Results.json``: the settings after
defaults and the numerical outcomes in one strict JSON file, whose path the run prints. Then it
shows the figures and waits until the user closes the windows.
``run(results_folder=None, show_figures=False)`` writes no file and
draws no figure. The script accepts ``--no-save`` and ``--no-show``.

Interactive learning path: call ``result = run(results_folder=None, show_figures=False)`` and
inspect ``result.solution_space.iterations``. ``run(iterations_per_phase=0)`` returns the
zero-volume start box, whose share is unavailable. The default run (seed 5) gives 102.2
percent of the largest good box and an exact good share of 99.92 percent: the box crosses the
order line ``F1 = F2`` at its lower right corner. ``run(rng=6)`` gives 104.3 percent and 99.81
percent, so the seed changes how far the box passes the largest good box.
"""

from __future__ import annotations

import argparse
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import CallableMapping
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_vector
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso import (
    BoxOptimizationResult,
    BoxSsoOptions,
    MappingEvaluationMetadata,
    MappingEvaluator,
    SolutionSpacePurityEstimate,
    estimate_solution_space_purity,
    optimize_box,
)

if TYPE_CHECKING or __package__:
    from .engineering_applications import (
        CrashGoodGeometry,
        car_crash_2d,
        car_crash_good_geometry,
        good_area_fraction,
    )
else:
    from engineering_applications import (
        CrashGoodGeometry,
        car_crash_2d,
        car_crash_good_geometry,
        good_area_fraction,
    )

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True, eq=False)
class CrashBoxResult(ImmutableArrayRecord):
    """Store the analytic reference, the box search, and the checks of one crash box study.

    Attributes
    ----------
    geometry : CrashGoodGeometry
        Analytic polygon of good designs and the largest good box, in newtons.
    initial_design : FloatArray, shape (2,)
        Start design ``[F1, F2]`` of the search, in newtons.
    initial_design_is_good : bool
        Whether the start design meets every performance requirement.
    solution_space : BoxOptimizationResult
        Box SSO result: the candidate box, the termination reasons, the iteration history,
        and the run records.
    area_ratio : float
        Box area divided by the area of the largest good box, at least zero. A value above
        one proves that the box holds bad designs.
    good_area_fraction : float or None
        Exact share of the box area that holds good designs, in ``[0, 1]``. ``None`` means
        unavailable: the box has no area.
    validation : SolutionSpacePurityEstimate or None
        Independent sampled purity of the box with ``validation_samples`` new uniform
        designs. ``None`` when the box has no area, because no design can be drawn from it
        with a positive probability density.
    elapsed_seconds : float
        Time from the start of :func:`run` to the end of the computations, in seconds,
        measured with ``time.perf_counter``. It excludes the figures.
    """

    geometry: CrashGoodGeometry
    initial_design: FloatArray
    initial_design_is_good: bool
    solution_space: BoxOptimizationResult
    area_ratio: float
    good_area_fraction: float | None
    validation: SolutionSpacePurityEstimate | None
    elapsed_seconds: float


def _force_vector(value: ArrayLike, name: str) -> FloatArray:
    """Return a finite two-force vector, or raise an error that names the keyword.

    Parameters
    ----------
    value : array_like
        Candidate vector ``[F1, F2]`` in newtons.
    name : str
        Keyword name for the error message.

    Returns
    -------
    FloatArray, shape (2,)
        The forces as a new float64 vector.

    Raises
    ------
    ValueError
        If the value is not a real vector with two finite entries.
    """
    vector = as_vector(value, name=name)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with two forces [F1, F2]")
    return np.array(vector, dtype=np.float64)


def _nonnegative_real(value: object, name: str) -> float:
    """Return a finite nonnegative real number, or raise an error that names the keyword.

    Parameters
    ----------
    value : object
        Candidate real number.
    name : str
        Keyword name for the error message.

    Returns
    -------
    float
        The value as a built-in float.

    Raises
    ------
    TypeError
        If the value is a Boolean or not a real number.
    ValueError
        If the value is negative or not finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number of at least 0")
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite real number of at least 0")
    return number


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
    initial_design: ArrayLike = (4.05e5, 4.05e5),
    maximum_acceleration: float = 32.0 * 9.81,
    iterations_per_phase: int = 20,
    samples_per_iteration: int = 100,
    growth_rate: float = 0.2,
    validation_samples: int = 2_000,
    rng: np.random.Generator | int | None = 5,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CrashBoxResult:
    """Search a crash box solution space and compare it with the analytic reference.

    The function computes the analytic region of good designs, runs box Solution Space
    Optimization (SSO) from the start design, and checks the returned box twice: with its
    exact good share and with new uniform samples. It prints each result as it occurs. The
    module docstring states the problem, the steps, and the theory.

    Parameters
    ----------
    system_parameters : array_like of shape (4,), default=(2000.0, 0.3, 0.3, 15.6)
        ``[m, d1, d2, v0]`` in kilograms, metres, metres, and metres per second. Mass and both
        strokes must be positive and the speed nonnegative, all finite.
    design_space_lower, design_space_upper : array_like of shape (2,)
        Bounds of the force design space ``[F1, F2]``, in newtons; the defaults are
        ``(1e5, 1e5)`` and ``(1e6, 1e6)``. Finite, with ``0 <= lower < upper`` in both
        coordinates, because the model rejects negative forces.
    initial_design : array_like of shape (2,), default=(4.05e5, 4.05e5)
        Start design ``[F1, F2]`` in newtons, inside the closed design space. The search
        starts at the zero-volume box at this design. The default is a bad design.
    maximum_acceleration : float, default=32*9.81
        Positive finite peak-acceleration limit, in metres per second squared. It must
        permit a force that absorbs the kinetic energy, or the good region is empty.
    iterations_per_phase : int, default=20
        Nonnegative number of iterations of each SSO phase, exploration and consolidation.
        Zero returns the start box.
    samples_per_iteration : int, default=100
        Positive number of sampled designs of each SSO iteration. A default run evaluates
        ``2 * 20 * 100 = 4000`` designs in the search.
    growth_rate : float, default=0.2
        Finite nonnegative fixed growth rate of the exploration phase. The adaptive growth of
        the library is off, so the rate stays fixed.
    validation_samples : int, default=2000
        Positive number of new uniform designs of the independent purity check.
    rng : numpy.random.Generator | int | None, default=5
        Random generator of the search and of the independent check, converted once by
        ``numpy.random.default_rng``. An integer seed gives a reproducible run, a Generator
        advances, and None draws fresh operating-system entropy.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/crash_box_solution_space/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder holds
        ``Console Output.txt``, ``solution_box.png``, and the convergence views in
        ``metrics``, as Portable Network Graphics (PNG) files, and last ``Results.json`` with
        the settings and the numerical outcomes (no figure and no sampled design). None writes
        no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call
        waits until the user closes the windows, and then closes the figures.
    keep_figures : bool, default=False
        Leave the figures open in pyplot after the call returns. With ``show_figures``, the
        windows open and the call returns without waiting.

    Returns
    -------
    CrashBoxResult
        The analytic geometry, the start design and its label, the SSO result, the area
        ratio, the exact good share, the independent purity estimate, and the elapsed time.

    Raises
    ------
    TypeError
        If a count is not an integer (a Boolean or a float such as ``3.0`` is not a count),
        ``growth_rate`` is not a real number, or a figure option is not a Boolean.
    ValueError
        If a keyword is outside its domain, for example a start outside the design space, a
        negative lower force bound, or an acceleration limit that leaves no good design. The
        checks run before the run folder is created, so an invalid call writes no file.
    RuntimeError
        If the SSO result holds no operation summary (a library defect).

    Notes
    -----
    A box above 100 percent of the largest good box must hold bad designs, because no larger
    box of good designs exists. The exact share proves it for this model only, because only
    this model has a known polygon of good designs. With ``results_folder=None`` and both
    figure options false, no figure is drawn. A figure that fails to draw or save is closed
    before the error propagates.
    """
    started = time.perf_counter()
    # Check every input before the run folder exists, so an invalid call creates no folder.
    # Step 1 (analytic reference): the geometry also checks the parameters and the limit.
    geometry = car_crash_good_geometry(system_parameters, maximum_acceleration)
    parameters = np.array(as_vector(system_parameters, name="system_parameters"), dtype=float)
    lower = _force_vector(design_space_lower, "design_space_lower")
    upper = _force_vector(design_space_upper, "design_space_upper")
    if np.any(lower < 0.0) or np.any(lower >= upper):
        raise ValueError(
            "design_space_lower and design_space_upper must satisfy 0 <= lower < upper"
        )
    start = _force_vector(initial_design, "initial_design")
    if np.any(start < lower) or np.any(start > upper):
        raise ValueError("initial_design must lie inside the closed design space")
    iterations_per_phase = validate_integer(iterations_per_phase, "iterations_per_phase", minimum=0)
    samples_per_iteration = validate_integer(
        samples_per_iteration, "samples_per_iteration", minimum=1
    )
    growth_rate = _nonnegative_real(growth_rate, "growth_rate")
    validation_samples = validate_integer(validation_samples, "validation_samples", minimum=1)
    show_figures = _flag(show_figures, "show_figures")
    keep_figures = _flag(keep_figures, "keep_figures")
    generator = np.random.default_rng(rng)
    # The two save flags feed the IntervalBounds convergence view.
    options = BoxSsoOptions(
        number_samples=samples_per_iteration,
        maximum_exploration_iterations=iterations_per_phase,
        maximum_consolidation_iterations=iterations_per_phase,
        growth_rate=growth_rate,
        adaptive_growth=False,
        save_candidate_box_before_trim=True,
        save_candidate_box_after_trim=True,
    )
    design_space = Box(lower, upper)
    reference_box = geometry.box
    reference_area = float(np.prod(reference_box[1] - reference_box[0]))

    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("crash_box_solution_space", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            f"Analytic largest good box: F1 in [{reference_box[0, 0]:.6g}, "
            f"{reference_box[1, 0]:.6g}] N, F2 in [{reference_box[0, 1]:.6g}, "
            f"{reference_box[1, 1]:.6g}] N; area {reference_area:.3g} N^2.",
            flush=True,
        )

        # Step 2: the mapping evaluator divides each signed margin by a factor from the limits
        # (limit-based normalization: [1, 313.92, 1] for the defaults).
        mapping = CallableMapping(car_crash_2d, parameters=parameters, parameter_mode="single")
        evaluator = MappingEvaluator(
            mapping,
            performance_lower=np.array([-np.inf, 0.0, -np.inf]),
            performance_upper=np.array([0.0, float(maximum_acceleration), 0.0]),
        )

        # Step 3: evaluate the start once; a deficit at most zero meets its requirement.
        start_evaluation = evaluator.evaluate(start[None, :])
        initial_design_is_good = bool(np.all(start_evaluation.performance_deficit <= 0.0))
        # The evaluation metadata keeps the raw responses of the mapping.
        assert isinstance(start_evaluation.metadata, MappingEvaluationMetadata)
        energy, acceleration, order = start_evaluation.metadata.performance_measure[0]
        print(
            f"Start design [{start[0]:.6g}, {start[1]:.6g}] N: remaining energy {energy:.6g} J, "
            f"peak acceleration {acceleration:.6g} m/s^2, order {order:.6g} N; "
            f"{'good' if initial_design_is_good else 'bad'} design.",
            flush=True,
        )

        # Step 4: box SSO from the zero-volume box at the start.
        result = optimize_box(
            evaluator, Box(start, start), design_space, options=options, rng=generator
        )
        box = result.candidate_box
        summary = result.operation_summary
        if summary is None:
            raise RuntimeError("the box search returned no operation summary")

        # Step 5: area ratio and exact good share (None for a box without area).
        area_ratio = float(np.prod(box.upper - box.lower)) / reference_area
        share = good_area_fraction(geometry, box)

        # Step 6: independent sampled purity with new uniform designs of the box.
        validation = (
            None
            if share is None
            else estimate_solution_space_purity(
                evaluator, box, box, validation_samples, rng=generator
            )
        )

        share_text = (
            "unavailable, because the box has no area" if share is None else f"{100 * share:.2f}%"
        )
        print(
            f"Box solution space: F1 in [{box.lower[0]:.4g}, {box.upper[0]:.4g}] N, "
            f"F2 in [{box.lower[1]:.4g}, {box.upper[1]:.4g}] N. "
            f"Area: {100 * area_ratio:.1f}% of the largest analytic good box. "
            f"Good share of the box area: {share_text}.",
            flush=True,
        )
        print(
            f"Termination: {result.termination_reason.value} after {len(result.iterations)} "
            f"iterations and {summary.total_evaluations} evaluated designs.",
            flush=True,
        )
        if validation is None or validation.empirical_purity is None:
            print("Independent sampled purity: unavailable, because the box has no area.")
        else:
            interval = validation.purity_interval
            assert interval is not None
            print(
                f"Independent sampled purity: {validation.accepted_count} of "
                f"{validation.in_region_count} new uniform designs are good "
                f"({validation.empirical_purity:.4f}, 95 percent Wilson interval "
                f"[{interval[0]:.4f}, {interval[1]:.4f}]).",
                flush=True,
            )
        elapsed_seconds = time.perf_counter() - started
        print(f"Elapsed time: {elapsed_seconds:.1f} s.", flush=True)

        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt

            from designoptpy.core.plotting.figures import save_figure
            from designoptpy.core.plotting.style import (
                BAD_COLOR,
                GOOD_COLOR,
                figure_size,
                figure_style,
                item_color,
            )
            from designoptpy.sso.plotting import plot_box, plot_box_metrics

            with plt.ioff(), plt.rc_context(figure_style()):
                figure = plt.figure(figsize=figure_size("square"))
                figures.append(figure)
                try:
                    axes = figure.subplots()
                    # Green marks only the border of good designs.
                    axes.plot(
                        geometry.polygon[:, 0],
                        geometry.polygon[:, 1],
                        color=GOOD_COLOR,
                        label="border of good designs",
                    )
                    plot_box(axes, box, color=item_color(0), label="box solution space")
                    corners = np.array(
                        [
                            reference_box[0],
                            [reference_box[1, 0], reference_box[0, 1]],
                            reference_box[1],
                            [reference_box[0, 0], reference_box[1, 1]],
                            reference_box[0],
                        ]
                    )
                    axes.plot(
                        corners[:, 0],
                        corners[:, 1],
                        linestyle="--",
                        marker="o",
                        color=item_color(3),
                        label="largest analytic good box",
                    )
                    # The marker shape repeats the color cue: a cross for a bad start.
                    axes.plot(
                        start[0],
                        start[1],
                        linestyle="none",
                        marker="o" if initial_design_is_good else "x",
                        markersize=9,
                        markeredgewidth=2.0,
                        color=GOOD_COLOR if initial_design_is_good else BAD_COLOR,
                        label=(
                            "initial design (good design)"
                            if initial_design_is_good
                            else "initial design (bad design)"
                        ),
                    )
                    axes.minorticks_on()
                    axes.grid(which="minor", alpha=0.15)
                    axes.set_aspect("equal")
                    axes.set_xlabel("$F_{1}$ [N]")
                    axes.set_ylabel("$F_{2}$ [N]")
                    figure.legend(loc="outside upper center", ncols=2, frameon=False)
                    if archive is not None:
                        assert archive.path is not None
                        save_figure(figure, archive.path / "solution_box.png")
                    # The measure view draws the analytic optimum as a reference line. A final
                    # measure above it shows that the box holds bad designs. Growth adaptation
                    # is off, so the growth view draws no target.
                    figures.extend(
                        plot_box_metrics(
                            result,
                            reference_measure=reference_area,
                            reference_label="largest analytic good box",
                            save_folder=(
                                None
                                if archive is None or archive.path is None
                                else archive.path / "metrics"
                            ),
                        )
                    )
                except BaseException:
                    # A figure that fails to draw or save does not stay open.
                    for created in figures:
                        plt.close(created)
                    raise

        # The results file is the last result file of a saved run. It holds numbers and text
        # only; the returned record keeps the SSO result and the validation designs.
        if archive is not None and archive.path is not None:
            results_path = write_run_results(
                archive.path,
                run_name="crash_box_solution_space",
                elapsed_seconds=elapsed_seconds,
                settings={
                    "system_parameters": parameters.tolist(),
                    "design_space_lower": lower.tolist(),
                    "design_space_upper": upper.tolist(),
                    "initial_design": start.tolist(),
                    "maximum_acceleration": float(maximum_acceleration),
                    "iterations_per_phase": iterations_per_phase,
                    "samples_per_iteration": samples_per_iteration,
                    "growth_rate": growth_rate,
                    "validation_samples": validation_samples,
                    # A Generator or fresh entropy has no seed to record.
                    "seed": (
                        int(rng)
                        if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                        else None
                    ),
                },
                results={
                    "reference_polygon": geometry.polygon.tolist(),
                    "reference_box": {
                        "lower": reference_box[0].tolist(),
                        "upper": reference_box[1].tolist(),
                    },
                    "initial_design_is_good": initial_design_is_good,
                    "solution_box": {"lower": box.lower.tolist(), "upper": box.upper.tolist()},
                    "area_ratio": area_ratio,
                    "good_area_fraction": share,
                    "termination_reason": result.termination_reason.value,
                    "termination_reasons": [reason.value for reason in result.termination_reasons],
                    "iterations": len(result.iterations),
                    "evaluated_rows": sum(
                        int(iteration.number_evaluated_samples) for iteration in result.iterations
                    ),
                    "validation": (
                        None
                        if validation is None
                        else {
                            "draw_count": validation.draw_count,
                            "accepted_count": validation.accepted_count,
                            "empirical_purity": validation.empirical_purity,
                            "purity_interval": (
                                None
                                if validation.purity_interval is None
                                else list(validation.purity_interval)
                            ),
                        }
                    ),
                },
            )
            print(f"Results: {results_path}", flush=True)
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return CrashBoxResult(
        geometry=geometry,
        initial_design=start,
        initial_design_is_good=initial_design_is_good,
        solution_space=result,
        area_ratio=area_ratio,
        good_area_fraction=share,
        validation=validation,
        elapsed_seconds=elapsed_seconds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Search a box solution space of the two-variable car crash, record it below "
            "RESULTS in the current folder, and show its figures."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder and no figure file"
    )
    parser.add_argument("--no-show", action="store_true", help="open no figure windows")
    arguments = parser.parse_args()
    # The library writes progress records but adds no log handlers.
    # Display the INFO records, one per SSO iteration, while the search runs.
    logging.basicConfig(level=logging.INFO)
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
