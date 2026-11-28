# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Optimize the node positions of a truss for displacement, for mass, and for both together.

The coordinates of the movable nodes of a truss are the design variables. A movable node is a
node whose position a design chooses; the supported nodes and the loaded node stay fixed.
:func:`run` solves three separate problems with a point optimizer and compares the optimal
geometries:

1. Displacement: minimize the tip displacement in the load direction, from the initial truss.
2. Mass: minimize the mass, from the initial truss, in the mass design space.
3. Combined: minimize the performance score of the displacement and mass margins, from the
   displacement design of problem 1.

The requirement limits of the combined problem are the responses of the initial truss: a good
design is neither more flexible nor heavier than the initial truss. The score of a good design
is the negative geometric mean of its two margins, so the best combined design improves both
responses together.

After each problem, the run prints its optimum with one status line. It draws the initial truss,
its deformation, and each optimal truss beside the initial truss, with and without the
deformations; these are the summary figures. A spatial truss also gets a rotating view of each
figure.

The default topology ``16-coordinate-planar`` with the default sequential quadratic programming
(SQP) solver runs each problem to its solver default of 100 iterations, a medium run (see
``examples/README.md``, "Relative run times"). A fast first run with the small settings of
:data:`FAST_FIRST_RUN` stops each problem after 5 iterations::

    from examples.application_examples.truss_movable_node_optimization import (
        FAST_FIRST_RUN,
        run,
    )

    lesson = run(**FAST_FIRST_RUN)
    lesson.combined.objective

By default, :func:`run` records the lesson in a new
``RESULTS/truss_movable_node_optimization/<timestamp>`` folder below the current folder: the
console output, ``Summary.csv``, ``Results.json`` with the settings and the values of every
problem, and the figures in PNG (and, for a spatial truss, a rotating GIF of each figure). After
the run folder closes, the function shows the figures and waits until the user closes their
windows. ``results_folder=None`` writes no file, ``show_figures=False`` opens no window, and
``keep_figures=True`` keeps the figures open after the call. Direct execution runs the default
lesson. ``python truss_movable_node_optimization.py --fast-first-run`` runs the small lesson,
and ``--no-save`` and ``--no-show`` turn off the run folder and the windows. Importing the
module runs no optimization.

Supported numeric domain: the catalogue entries of
:func:`designoptpy.truss.movable_node_truss_study`, in millimetres, newtons, megapascals, and
kilograms.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from designoptpy.core import coerce_mapping_result
from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.point import (
    EvaluationBudget,
    MappedOptimizationResult,
    describe_solver,
    optimize_performance_score,
    optimize_quantities_of_interest,
)
from designoptpy.sso import MappingEvaluator
from designoptpy.truss import (
    MOVABLE_NODE_TRUSS_STUDY_NAMES,
    MovableNodeTrussStudy,
    MovableNodeTrussStudyName,
    movable_node_truss_study,
)

if TYPE_CHECKING or __package__:
    from .truss_movable_node_figures import (
        STUDY_LABELS,
        MovableNodeStudyKind,
        draw_movable_node_figure,
        movable_node_displacements,
        movable_node_layout,
        movable_node_mapping,
        movable_node_requirement_limits,
        save_movable_node_figure,
    )
else:
    from truss_movable_node_figures import (
        STUDY_LABELS,
        MovableNodeStudyKind,
        draw_movable_node_figure,
        movable_node_displacements,
        movable_node_layout,
        movable_node_mapping,
        movable_node_requirement_limits,
        save_movable_node_figure,
    )

type FloatArray = NDArray[np.float64]

#: Problems of the lesson, in run order.
PROBLEMS: Final[tuple[MovableNodeStudyKind, ...]] = (
    "displacement",
    "mass",
    "displacement-and-mass",
)


class MovableNodeOptimizationSettings(TypedDict, total=False):
    """Name the lesson keywords of :func:`run`.

    Each key is a keyword of :func:`run`, with the same meaning. A typed dictionary declares the
    value type of each key, so ``**settings`` passes type-checked keywords. The lesson record
    :class:`MovableNodeOptimization` stores every key after the defaults are applied. The output
    keywords ``results_folder``, ``show_figures``, and ``keep_figures`` are not keys; the record
    holds their effect in ``run_folder`` and ``figures``.
    """

    topology: MovableNodeTrussStudyName
    solver: str
    max_iterations: int | None
    max_evaluations: int | None
    seed: int
    rotating_views: bool
    rotation_video: bool


#: Small settings of a fast first run: at most 5 solver iterations per problem. The other
#: settings keep their defaults. The problems then stop at their iteration limit, so the
#: designs are not yet optimal.
FAST_FIRST_RUN: Final[MovableNodeOptimizationSettings] = {"max_iterations": 5}


@dataclass(frozen=True, slots=True, eq=False)
class MovableNodeOptimization(ImmutableArrayRecord):
    """Store the complete movable-node optimization lesson.

    Attributes
    ----------
    settings : MovableNodeOptimizationSettings
        Every lesson keyword of :func:`run` after the defaults.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall-clock time of the lesson, in seconds. It ends before the figure windows open.
    study : MovableNodeTrussStudy
        Catalogue entry: the truss, its materials, units, start, and design spaces.
    performance_names : tuple of str
        Names of the response columns: displacement, mass, and the stress of each bar.
    initial_performance : FloatArray
        Responses of the initial truss: displacement (mm), mass (kg), and the stress of each
        bar (MPa).
    displacement, mass, combined : MappedOptimizationResult
        Result of each problem: the design, the objective (the score for ``combined``), the
        solver evidence (status, success, iterations), and the model row count. An objective is
        NaN when the evaluation budget denied the first batch, and ``+inf`` when the model
        rejected the selected design.
    combined_start_design : FloatArray
        Start of the combined problem; it equals ``displacement.design``.
    combined_performance : FloatArray
        Responses of the combined design, with ``+inf`` for a rejected geometry.
    figures : tuple of matplotlib.figure.Figure
        Figures kept open after the lesson; empty when ``keep_figures`` is False. They are
        pyplot figures: pyplot keeps them registered until ``matplotlib.pyplot.close(figure)``,
        and ``matplotlib.pyplot.show()`` displays them.
    """

    settings: MovableNodeOptimizationSettings = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    study: MovableNodeTrussStudy
    performance_names: tuple[str, ...]
    initial_performance: FloatArray
    displacement: MappedOptimizationResult
    mass: MappedOptimizationResult
    combined: MappedOptimizationResult
    combined_start_design: FloatArray
    combined_performance: FloatArray
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


def run(
    *,
    topology: MovableNodeTrussStudyName = "16-coordinate-planar",
    solver: str = "sqp",
    max_iterations: int | None = None,
    max_evaluations: int | None = None,
    seed: int = 4,
    rotating_views: bool = True,
    rotation_video: bool = False,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> MovableNodeOptimization:
    """Solve the displacement, mass, and combined problems of a movable-node truss.

    The function evaluates the initial truss, minimizes the displacement and the mass from the
    initial truss, and then minimizes the combined performance score from the displacement
    design. After each problem, it prints the optimum and a status line. Then it draws the
    figures: the initial truss, its deformation, and each optimal truss beside the initial truss
    without and with both deformations. With a run folder, it saves the figures and
    ``Summary.csv``. After the run folder closes, it shows the figures (``show_figures``) and
    then keeps them open (``keep_figures``) or closes them. When no file, no window, and no
    returned record uses a figure, the function draws none.

    Parameters
    ----------
    topology : str, default="16-coordinate-planar"
        Catalogue entry of :func:`designoptpy.truss.movable_node_truss_study`, one of
        ``MOVABLE_NODE_TRUSS_STUDY_NAMES``.
    solver : str, default="sqp"
        Point solver of :func:`designoptpy.point.solve`, by name. ``"sqp"`` is sequential
        quadratic programming, a gradient method with finite differences.
        ``"genetic-algorithm"`` is a stochastic population method. The same solver and options
        serve all three problems.
    max_iterations : int or None, default=None
        Iteration limit of each problem, passed to the options record of the solver. ``None``
        keeps the solver default (100 for SQP). The solver checks the domain.
    max_evaluations : int or None, default=None
        Nonnegative largest number of model rows of each problem
        (:class:`designoptpy.point.EvaluationBudget`). ``None`` sets no budget.
    seed : int, default=4
        Seed of a stochastic solver, in ``[0, 2**32)``: the ``rng`` field of its options. SQP
        draws nothing.
    rotating_views : bool, default=True
        With a run folder and a spatial truss, also save one camera turn of each figure as a
        GIF animation.
    rotation_video : bool, default=False
        With a rotating view, also save it as a video; this needs the external program FFmpeg.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new timestamped ``truss_movable_node_optimization`` run folder. A relative
        path is relative to the current folder. The run folder records the console output, the
        figures, ``Summary.csv`` with one row per problem, and last ``Results.json`` with the
        settings and the values of every problem (no figures). ``None`` writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes. Without ``keep_figures``, the call waits
        until the user closes the windows and then closes the figures.
    keep_figures : bool, default=False
        Keep the figures open after the call and return them in
        :attr:`MovableNodeOptimization.figures`.

    Returns
    -------
    MovableNodeOptimization
        The settings, the run folder, the run time, the catalogue entry, the initial responses,
        the three results, and the kept figures.

    Raises
    ------
    ValueError
        If ``topology`` or ``solver`` is unknown, ``max_iterations`` is given for a solver
        without an iteration limit (``"max_iterations needs a solver with an iteration
        limit"``), a count or the seed is outside its domain. The check runs before the run
        folder opens, so an invalid call writes no file.
    TypeError
        If a Boolean keyword is not a Boolean, or ``solver`` is not text.

    Notes
    -----
    Score. With the limits ``[0, y0]`` of a response ``y``, the relative deficit is
    ``max(-y / y0, y / y0 - 1)``: ``y / y0 - 1`` while ``y >= y0 / 2``. A margin is a negative
    deficit taken with a positive sign; a margin of 0.1 means a response 10 percent below the
    initial one. A good design (both deficits at most zero) gets the score
    ``-sqrt(margin_d * margin_m)``, the negative geometric mean of its margins. A bad design
    gets the Euclidean norm of its positive deficits, and a rejected design ``+inf``. The stress
    columns have no limits, so they are neutral. This is the default scoring of
    :func:`designoptpy.point.optimize_performance_score`.

    Why the combined problem starts at the displacement design. At the initial truss both
    margins are zero, so the score is 0. Near it, the score falls only along directions that
    lower displacement and mass together, and rises in proportion to the step along any other
    direction. The score has no gradient there; such a point is called a kink. A gradient
    method with finite differences can step out of the improving directions, shorten its step
    below its tolerance, and stop at the initial truss with score 0, although the initial truss
    is not a local minimum. The displacement design has a positive displacement margin; near it
    only the mass limit can be violated, the score equals the smooth mass deficit, and it keeps
    falling into the good region. The limits stay at the initial responses, so a good combined
    design is never more flexible or heavier than the initial truss.

    Limits. Each result is a local optimum; a termination status does not certify a global
    optimum. Stresses are diagnostics without limits. Check that the combined score is
    negative: if the displacement solve does not leave the initial truss, the combined solve
    starts at the kink and can stop there with score 0; the run then prints a note. Minimum-mass
    designs approach ill-conditioned geometries with short or nearly parallel bars; the truss
    model then warns ("truss conditioning"). The warning is a truthful model signal and is not
    filtered.

    Output. The figures are summary figures: they are saved, shown, and kept as the examples
    README describes. A design whose truss analysis rejects the geometry is drawn without
    deformation, with a printed note.
    """

    started = time.perf_counter()
    settings, options, budget = _checked_settings(
        topology=topology,
        solver=solver,
        max_iterations=max_iterations,
        max_evaluations=max_evaluations,
        seed=seed,
        rotating_views=rotating_views,
        rotation_video=rotation_video,
        show_figures=show_figures,
        keep_figures=keep_figures,
    )
    study = movable_node_truss_study(topology)
    # Every movable node must have a complete coordinate row; the layout checks it.
    movable_node_layout(study)
    mapping = movable_node_mapping(study)
    units = study.units
    figures: list[tuple[Figure, str]] = []
    try:
        with (
            plt.ioff(),
            (
                nullcontext()
                if results_folder is None
                else RunArchive(
                    folder_name="truss_movable_node_optimization",
                    results_folder=Path(results_folder),
                )
            ) as archive,
        ):
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)

            # Step 1: the responses of the initial truss.
            initial = study.initial_design
            response = coerce_mapping_result(mapping.response(initial[None, :]), 1)
            initial_performance = cast(FloatArray, response.performance)[0]
            names = tuple(str(name) for name in cast(tuple[str, ...], response.metadata))

            # Step 2: minimize the displacement over the displacement design space.
            space = study.displacement_design_space
            displacement = optimize_quantities_of_interest(
                mapping,
                initial,
                space.lower,
                space.upper,
                _displacement_column,
                solver=solver,
                options=options,
                evaluation_budget=budget,
            )
            print(
                f"Minimum displacement: {displacement.objective:.6g} {units.length} "
                f"(initial {initial_performance[0]:.6g} {units.length}).",
                flush=True,
            )
            _print_status(displacement)

            # Step 3: minimize the mass over the mass design space.
            mass_space = study.mass_design_space
            mass = optimize_quantities_of_interest(
                mapping,
                initial,
                mass_space.lower,
                mass_space.upper,
                _mass_column,
                solver=solver,
                options=options,
                evaluation_budget=budget,
            )
            print(
                f"Minimum mass: {mass.objective:.6g} {units.mass} "
                f"(initial {initial_performance[1]:.6g} {units.mass}).",
                flush=True,
            )
            _print_status(mass)

            # Step 4: minimize the combined score from the displacement design, which avoids
            # the kink of the score at the initial truss.
            lower, upper = movable_node_requirement_limits(
                initial_performance, "displacement-and-mass"
            )
            evaluator = MappingEvaluator(mapping, performance_lower=lower, performance_upper=upper)
            combined = optimize_performance_score(
                evaluator,
                displacement.design,
                space.lower,
                space.upper,
                solver=solver,
                options=options,
                evaluation_budget=budget,
            )
            designs = np.vstack([displacement.design, mass.design, combined.design])
            performance = cast(
                FloatArray, coerce_mapping_result(mapping.response(designs), 3).performance
            )
            print(
                f"Best combined score: {combined.objective:.6g} (displacement "
                f"{performance[2, 0]:.6g} {units.length}, mass {performance[2, 1]:.6g} "
                f"{units.mass}).",
                flush=True,
            )
            _print_status(combined)
            if not combined.objective < 0.0:
                print(
                    "  The combined design did not leave the initial truss: its score is not "
                    "negative.",
                    flush=True,
                )

            # Step 5: draw the trusses when a file, a window, or the record uses them.
            results = (displacement, mass, combined)
            if run_folder is not None or show_figures or keep_figures:
                _draw_figures(study, results, figures)
                if run_folder is not None:
                    for figure, stem in figures:
                        save_movable_node_figure(
                            figure,
                            run_folder / stem,
                            study,
                            rotating_views=rotating_views,
                            rotation_video=rotation_video,
                        )

            # Step 6: collect and save the results.
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                _write_summary_table(run_folder / "Summary.csv", results, performance)
                write_run_results(
                    run_folder,
                    run_name="truss_movable_node_optimization",
                    elapsed_seconds=elapsed,
                    settings=_results_settings(settings),
                    results=_results_record(names, initial_performance, results, performance),
                )
    except BaseException:
        # A failed call returns no figure, so the figures that it created do not stay open.
        for figure, _ in figures:
            plt.close(figure)
        raise

    # Show the figures after the run folder closes. While it is open, the run folder captures
    # the console output of the whole process.
    kept = [figure for figure, _ in figures]
    if show_figures and kept:
        plt.show(block=not keep_figures)
    if not keep_figures:
        for figure in kept:
            plt.close(figure)
    return MovableNodeOptimization(
        settings=settings,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        study=study,
        performance_names=names,
        initial_performance=initial_performance,
        displacement=displacement,
        mass=mass,
        combined=combined,
        combined_start_design=displacement.design,
        combined_performance=performance[2],
        figures=tuple(kept) if keep_figures else (),
    )


def _checked_settings(
    *,
    topology: MovableNodeTrussStudyName,
    solver: str,
    max_iterations: int | None,
    max_evaluations: int | None,
    seed: int,
    rotating_views: bool,
    rotation_video: bool,
    show_figures: bool,
    keep_figures: bool,
) -> tuple[MovableNodeOptimizationSettings, object | None, EvaluationBudget | None]:
    """Check the keywords of :func:`run` and build the solver options and the budget.

    Parameters
    ----------
    topology, solver, max_iterations, max_evaluations, seed, rotating_views, rotation_video,
    show_figures, keep_figures
        Keywords of :func:`run`, with the domains that its documentation states.

    Returns
    -------
    settings : MovableNodeOptimizationSettings
        Every lesson keyword.
    options : object or None
        Options record of the solver, or ``None`` when the solver defaults apply. The record is
        built when ``max_iterations`` is given or the record is random (it has an ``rng``
        field); a random record gets ``rng=seed``.
    budget : EvaluationBudget or None
        Row cap of each problem, or ``None`` without ``max_evaluations``.

    Raises
    ------
    ValueError
        If a value is outside its domain, the solver is unknown, or ``max_iterations`` is given
        for a solver without an iteration limit.
    TypeError
        If a Boolean keyword is not a Boolean, or ``solver`` is not text.

    Notes
    -----
    :func:`designoptpy.point.describe_solver` finds the options record of a solver name
    without running the solver. The options record checks its own fields, so an iteration
    limit outside the solver domain raises here, before the run folder opens.
    """
    if topology not in MOVABLE_NODE_TRUSS_STUDY_NAMES:
        raise ValueError(
            f"topology must be one of {', '.join(MOVABLE_NODE_TRUSS_STUDY_NAMES)}, not {topology!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if max_iterations is not None and (
        isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer))
    ):
        raise ValueError("max_iterations must be None or an integer")
    for name, flag in (
        ("rotating_views", rotating_views),
        ("rotation_video", rotation_video),
        ("show_figures", show_figures),
        ("keep_figures", keep_figures),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean")
    budget = None if max_evaluations is None else EvaluationBudget(total=max_evaluations)

    # The options record of the solver, found by name without running the solver.
    options_type = describe_solver(solver).load()[1]
    fields = (
        {item.name for item in dataclasses.fields(options_type)}
        if options_type is not None and dataclasses.is_dataclass(options_type)
        else set()
    )
    random = "rng" in fields
    if max_iterations is not None and "max_iterations" not in fields:
        raise ValueError("max_iterations needs a solver with an iteration limit")
    options: object | None = None
    if options_type is not None and (max_iterations is not None or random):
        values: dict[str, int] = {}
        if max_iterations is not None:
            values["max_iterations"] = int(max_iterations)
        if random:
            values["rng"] = int(seed)
        options = options_type(**values)
    return (
        {
            "topology": topology,
            "solver": solver,
            "max_iterations": None if max_iterations is None else int(max_iterations),
            "max_evaluations": None if budget is None else budget.total,
            "seed": int(seed),
            "rotating_views": rotating_views,
            "rotation_video": rotation_video,
        },
        options,
        budget,
    )


def _displacement_column(performance: FloatArray, physical_feasibility: FloatArray) -> FloatArray:
    """Return the displacement column of a response batch as the objective.

    Parameters
    ----------
    performance : FloatArray
        Performance rows of the truss model, shape ``(n_samples, n_performance)``.
    physical_feasibility : FloatArray
        Physical feasibility rows; not used, because the displacement is the whole objective.

    Returns
    -------
    FloatArray
        Displacement of each row, shape ``(n_samples,)``.
    """
    del physical_feasibility
    return performance[:, 0]


def _mass_column(performance: FloatArray, physical_feasibility: FloatArray) -> FloatArray:
    """Return the mass column of a response batch as the objective.

    Parameters
    ----------
    performance : FloatArray
        Performance rows of the truss model, shape ``(n_samples, n_performance)``.
    physical_feasibility : FloatArray
        Physical feasibility rows; not used, because the mass is the whole objective.

    Returns
    -------
    FloatArray
        Mass of each row, shape ``(n_samples,)``.
    """
    del physical_feasibility
    return performance[:, 1]


def _print_status(result: MappedOptimizationResult) -> None:
    """Print the status line of one problem.

    Parameters
    ----------
    result : MappedOptimizationResult
        Result of one problem.

    Returns
    -------
    None
        No return value. The line holds the qualified status, the success flag, and the number
        of model rows.
    """
    optimization = result.optimization
    print(
        f"  status {optimization.status.value}, success {optimization.success}, "
        f"{result.number_of_evaluations} model evaluations.",
        flush=True,
    )


def _draw_figures(
    study: MovableNodeTrussStudy,
    results: tuple[MappedOptimizationResult, ...],
    figures: list[tuple[Figure, str]],
) -> None:
    """Draw the initial truss, its deformation, and each optimal truss beside it.

    Parameters
    ----------
    study : MovableNodeTrussStudy
        Catalogue entry of the lesson.
    results : tuple of MappedOptimizationResult
        Displacement, mass, and combined results, in this order.
    figures : list of tuple
        List that receives each new ``(figure, stem)`` pair as soon as the figure exists, so
        the caller can close it after a failure.

    Returns
    -------
    None
        No return value. The figures are, in this order: ``InitialTruss``,
        ``InitialTrussDeformation``, ``InitialOptimizedTruss<Label>`` for each problem, and
        ``InitialOptimized<Label>TrussDeformation`` for each problem, with the labels
        ``Displacement``, ``Mass``, and ``DisplacementAndMass``.
    """
    initial = study.initial_design
    initial_motion = movable_node_displacements(study, initial, "The initial truss")
    figures.append((draw_movable_node_figure(study, initial_design=initial), "InitialTruss"))
    figures.append(
        (
            draw_movable_node_figure(
                study, initial_design=initial, initial_displacements=initial_motion
            ),
            "InitialTrussDeformation",
        )
    )
    for kind, result in zip(PROBLEMS, results, strict=True):
        figures.append(
            (
                draw_movable_node_figure(
                    study, initial_design=initial, optimized_design=result.design
                ),
                f"InitialOptimizedTruss{STUDY_LABELS[kind]}",
            )
        )
    for kind, result in zip(PROBLEMS, results, strict=True):
        what = "The combined design" if kind == "displacement-and-mass" else f"The {kind} design"
        figures.append(
            (
                draw_movable_node_figure(
                    study,
                    initial_design=initial,
                    initial_displacements=initial_motion,
                    optimized_design=result.design,
                    optimized_displacements=movable_node_displacements(study, result.design, what),
                ),
                f"InitialOptimized{STUDY_LABELS[kind]}TrussDeformation",
            )
        )


def _write_summary_table(
    path: Path, results: tuple[MappedOptimizationResult, ...], performance: FloatArray
) -> None:
    """Write one comma-separated row per problem.

    Parameters
    ----------
    path : pathlib.Path
        New file in an existing folder.
    results : tuple of MappedOptimizationResult
        Displacement, mass, and combined results, in this order.
    performance : FloatArray
        Model responses of the three designs, one row per result.

    Returns
    -------
    None
        No return value. The columns are the problem, the objective, the displacement and the
        mass of the design, the status, the success flag (``true`` or ``false``), the model row
        count, and one column ``x<i>`` per design coordinate. An unavailable objective (NaN
        after a denied first batch) is an empty field; a rejected design has the objective
        ``inf``. Floats use the shortest round-trip text.
    """
    coordinates = len(results[0].design)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "problem",
                "objective",
                "displacement",
                "mass",
                "status",
                "success",
                "evaluations",
                *(f"x{index}" for index in range(coordinates)),
            ]
        )
        for kind, result, row in zip(PROBLEMS, results, performance, strict=True):
            objective = float(result.objective)
            writer.writerow(
                [
                    kind,
                    "" if math.isnan(objective) else repr(objective),
                    repr(float(row[0])),
                    repr(float(row[1])),
                    result.optimization.status.value,
                    "true" if result.optimization.success else "false",
                    result.number_of_evaluations,
                    *(repr(float(value)) for value in result.design),
                ]
            )


def _results_settings(settings: MovableNodeOptimizationSettings) -> dict[str, RunResultsValue]:
    """Return the ``settings`` object of ``Results.json``: the lesson settings after the defaults.

    Parameters
    ----------
    settings : MovableNodeOptimizationSettings
        Checked settings of :func:`run`, with every key present.

    Returns
    -------
    dict[str, RunResultsValue]
        ``topology``, ``solver``, ``max_iterations`` and ``max_evaluations`` (counts, or
        ``None`` without a limit), ``seed``, and ``rotating_views``. ``rotation_video`` is not
        written, because it only adds a video file to a saved run.
    """
    return {
        "topology": settings["topology"],
        "solver": settings["solver"],
        "max_iterations": settings["max_iterations"],
        "max_evaluations": settings["max_evaluations"],
        "seed": settings["seed"],
        "rotating_views": settings["rotating_views"],
    }


def _results_record(
    names: tuple[str, ...],
    initial_performance: FloatArray,
    results: tuple[MappedOptimizationResult, ...],
    performance: FloatArray,
) -> dict[str, RunResultsValue]:
    """Return the ``results`` object of ``Results.json``: one object per problem.

    Parameters
    ----------
    names : tuple of str
        Names of the response columns.
    initial_performance : FloatArray
        Responses of the initial truss, shape ``(n_performance,)``.
    results : tuple of MappedOptimizationResult
        Displacement, mass, and combined results, in this order.
    performance : FloatArray
        Model responses of the three designs, one row per result.

    Returns
    -------
    dict[str, RunResultsValue]
        ``performance_names``, ``initial_performance``, ``combined_start_design`` (the
        displacement design), and ``problems``, one object per ``Summary.csv`` row in the order
        displacement, mass, displacement and mass. Each object holds the row values under the
        column names ``problem``, ``objective``, ``displacement``, ``mass``, ``status``,
        ``success`` (a Boolean), and ``evaluations``, and ``design`` (a list of floats) in
        place of the ``x`` columns.

    Notes
    -----
    An objective that is NaN after a denied first batch means "unavailable" and is ``None``,
    as ``Summary.csv`` writes an empty field. A rejected design keeps its ``+inf`` responses,
    which the writer writes as the nonfinite tag.
    """
    problems: list[RunResultsValue] = []
    for kind, result, row in zip(PROBLEMS, results, performance, strict=True):
        objective = float(result.objective)
        problems.append(
            {
                "problem": kind,
                "objective": None if math.isnan(objective) else objective,
                "displacement": float(row[0]),
                "mass": float(row[1]),
                "status": result.optimization.status.value,
                "success": bool(result.optimization.success),
                "evaluations": result.number_of_evaluations,
                "design": [float(value) for value in result.design],
            }
        )
    return {
        "performance_names": list[RunResultsValue](names),
        "initial_performance": initial_performance.tolist(),
        "combined_start_design": [float(value) for value in results[0].design],
        "problems": problems,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run the movable-node optimization lesson, record it below RESULTS in the current "
            "folder, and show its figures at the end."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the small settings of FAST_FIRST_RUN instead of the full lesson",
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    parser.add_argument("--no-show", action="store_true", help="open no figure window")
    arguments = parser.parse_args()
    settings: MovableNodeOptimizationSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The libraries add no log handlers. Display their INFO records while the lesson runs.
    logging.basicConfig(level=logging.INFO)
    run(
        **settings,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
