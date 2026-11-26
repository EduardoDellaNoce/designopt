# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare three start-reuse policies of the compensation search on analytical benchmarks.

Terms. The variables of a design split into two groups. The A-space holds the early-decision
variables, which a compensation search keeps fixed. The B-space holds the late-decision
(compensation) variables, which the search changes. A design is good when it meets all
performance requirements, and physically feasible when it meets all physical feasibility
requirements. A valid design is both good and physically feasible. The benchmarks of
:data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY` have no physical feasibility
requirements, so here every design is physically feasible and a valid design is a good design.
A valid design found for a fixed A-space design is a witness: it proves that the B-space can
compensate that A-space design. A witnessed false negative is an A-space design for which a
policy search failed although the independent check found a witness.

What a call does. :func:`run_compensation_sweep` compares the policies Old, ModeA, and ModeB
(:data:`POLICY_NAMES`). For each selected benchmark it runs:

1. One preparation. It solves from Latin hypercube starts in the whole design space and keeps
   the valid results, the prepared designs. Every policy of every run receives them.
2. For each run: it draws Latin hypercube A-space designs, searches the B-space of each one for
   a witness (the independent check), and lets the three policies search the same A-space
   designs.

For each run and policy, the study counts the valid designs and the failed searches, the model
evaluations of both groups, and the witnessed false negatives. After the runs of a benchmark, it
prints one summary table (:func:`print_compensation_summary`) and draws one figure
(:func:`plot_policy_evaluations`) with the model evaluations of each policy per run.

By default, a call records the study in a new
``RESULTS/benchmarking_solution_compensation_spaces_run_compensation_sweep/<timestamp>`` folder
below the current folder: ``Console Output.txt``, a copy of the console output, the figure of
each benchmark as ``<key>-ModelEvaluations.png`` and ``<key>-ModelEvaluations.pdf``, and
``Results.json``, the settings and every finished run with its counts and costs. The call
replaces ``Results.json`` after each finished run, so a later failure keeps the finished runs,
and writes the complete file last. After the run folder closes, the call shows the figures and
waits until the user closes their windows.
``results_folder=None`` writes no file, ``show_figures=False`` opens no window (each saved
figure then closes at once), and ``keep_figures=True`` keeps the figures open after the call.
The call returns a :class:`CompensationStudy` record with every count, cost, stream identity,
and evaluator metadata for inspection.

Theory.

1. Preparation. A solve minimizes a score of the deficits with the point solver (default: SLSQP,
   Sequential Least Squares Programming). The preparation uses the default score of
   :class:`~designoptpy.sso.CompensationScoring`: the negative weighted geometric mean of the
   margins for a good design, and the weighted Euclidean norm of the violations for a bad
   design. It checks each solver result again with the model and keeps only a valid one. It
   stops before the next start once it holds the target number of prepared designs (default:
   one per design variable).
2. Compensation search. :class:`~designoptpy.sso.CompensationEvaluator` visits the A-space
   designs of a batch along a short path through the A-space (the A-space visit path). For each
   one it collects B-space starts: stored nearby designs, the additional starts, and the B-space
   center, in this order. It evaluates the starts and stops at the first valid one. Otherwise it
   refines the best-ranked starts with the solver, up to a cap, and stops at the first valid
   refinement. It returns the best examined design: valid first, then physically feasible, then
   lower score.
3. Policies and stopping rules. Old reuses no earlier result. Its starts are the B-space values
   of the prepared designs, the same for every A-space design, and the B-space center. It
   ranks with the worst-case score, the largest deficit. A worst-case score below zero means
   that every deficit is negative, so each Old solve stops at the first evaluated, physically
   feasible design with a score below :data:`OLD_OBJECTIVE_LIMIT` (0), a valid design. ModeA
   stores the prepared designs and the valid results of earlier A-space designs of the same run,
   and reuses the one stored design nearest in the A-space. ModeB reuses every stored design,
   also the results of failed searches, and refines at most three starts. The preparation and
   Old use the SLSQP tolerance :data:`DEFAULT_TOLERANCE` (1e-6, the SciPy default). ModeA and
   ModeB use the looser :data:`REUSE_TOLERANCE` (1e-3). This tolerance is the absolute change
   of the score at which SLSQP stops (``ftol``), so its effect depends on the score scale of
   each benchmark. Part of the cost difference between the policies therefore comes from these
   stopping rules, not from the start reuse. Every solve also has an iteration limit and an
   evaluation limit (:class:`LimitedSolve`).
4. Independent check. :func:`search_compensation_witnesses` draws uniform B-space values for
   each A-space design, in batches of :data:`WITNESS_BATCH_SIZE` rows, up to a budget, and stops
   at the first batch with a valid row. It uses no policy and no solver, so it can expose a
   policy search that missed a valid design: a witnessed false negative.
5. Counts. Every count is a number of model rows (evaluated designs), not of model calls. A
   search reuses the stored evaluation of an identical B-space design without a new row. The
   preparation, the policy searches, and the witness search have separate counts. The policy
   cells of the summary table hold only the policy rows.
6. Stream identities. Every random draw comes from a stream with its own identity: the seed, the
   benchmark key, the run, and the purpose (``"preparation"`` or ``"witness-samples"``; see
   :func:`benchmark_streams.rng_stream_identity`). The order and the choice of the other selected
   benchmarks therefore do not change the results of a benchmark. An executor does not change
   them either.

Limits. A failed policy search and a witness search without a witness prove nothing: both are
bounded searches. The evidence is one-sided: a witness proves that a valid design exists, and a
miss is inconclusive. ``N`` uniform B-space samples miss a good region that fills the fraction
``p`` of the B-space with the probability ``(1 - p)**N``. For ``p = 1/N`` this is about
``exp(-1)``, about 0.37. A small good region therefore needs a large witness budget. A Latin
hypercube divides each coordinate range into equal strata and samples each stratum once. This
spreads the A-space designs across each coordinate range while randomizing their combinations.

A call without options, ``run_compensation_sweep()``, runs the full study: the 23 benchmarks of
:data:`DEFAULT_BENCHMARK_KEYS`, 10 runs of 100 A-space designs each, and a witness budget of
1,000,000 rows per A-space design. This run is very long and was not timed as a whole. On one
development computer, one run of each benchmark took 575 s; the preparation time plus 10 times
the run time, summed over the benchmarks, estimates the full study at about 5,200 s (1.5 h).
``run_compensation_sweep(**FAST_FIRST_RUN)`` runs the reduced settings of
:data:`FAST_FIRST_RUN`; as a direct script run, it took about 13 s on that computer. A bounded
call without files, whose result the reader can inspect::

    from examples.simple_examples.benchmarking_solution_compensation_spaces import (
        FAST_FIRST_RUN,
        run_compensation_sweep,
    )

    run_compensation_sweep(**FAST_FIRST_RUN)

    study = run_compensation_sweep(
        benchmark_keys=("Booth", "Branin"), n_runs=3, n_points_per_run=50,
        n_witness_samples=100_000, results_folder=None, show_figures=False,
    )
    study.benchmarks[0].policy_totals("ModeB")
    study.benchmarks[0].runs[0].policies[2].evaluation_metadata.termination

Direct execution runs the full study and prints a progress line before each stage.
``python benchmarking_solution_compensation_spaces.py --fast-first-run`` runs the reduced
study, ``--no-save`` writes no file, and ``--no-show`` opens no window. Importing the module runs
no search and does not import Matplotlib.
"""

from __future__ import annotations

import argparse
import functools
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future
from contextlib import nullcontext, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation, DesignEvaluator, coerce_evaluation
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.geometry import Box
from designoptpy.core.io import RunArchive, RunResultsValue, write_run_results
from designoptpy.core.sampling import latin_hypercube_sample, random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.point.benchmarks import BENCHMARK_REGISTRY, BenchmarkDefinition
from designoptpy.sso import (
    CompensationEvaluationMetadata,
    CompensationEvaluator,
    CompensationOptimizationStep,
    CompensationScoring,
    MappingEvaluator,
    scipy_compensation_optimizer,
)

if TYPE_CHECKING or __package__:
    from .benchmark_streams import RngStreamIdentity, rng_stream_identity
else:
    from benchmark_streams import RngStreamIdentity, rng_stream_identity

if TYPE_CHECKING:
    from matplotlib.figure import Figure

type PolicyName = Literal["Old", "ModeA", "ModeB"]
type SolveStopReason = Literal["solver", "evaluation-limit", "objective-limit"]

#: Start-reuse policies, in the order of every record, table, and figure legend.
POLICY_NAMES: Final[tuple[PolicyName, ...]] = ("Old", "ModeA", "ModeB")
#: Latin hypercube preparation starts per design variable when n_preparation_starts is None.
PREPARATION_STARTS_PER_VARIABLE: Final[int] = 10
#: Solver tolerance of the preparation and of Old: the SciPy SLSQP default ``ftol``.
DEFAULT_TOLERANCE: Final[float] = 1e-6
#: Looser solver tolerance of ModeA and ModeB.
REUSE_TOLERANCE: Final[float] = 1e-3
#: Old ends a solve at the first physically feasible design whose worst-case score is below
#: this value.
OLD_OBJECTIVE_LIMIT: Final[float] = 0.0
#: B-space rows of one witness-search batch.
WITNESS_BATCH_SIZE: Final[int] = 10_000

#: The 23 benchmarks of the study, in study order. Each has an A-space and a B-space variable.
DEFAULT_BENCHMARK_KEYS: Final[tuple[str, ...]] = (
    "Ackley-10-RegularLimits",
    "Ackley-2",
    "Booth",
    "Bohachevsky3",
    "Branin",
    "Bukin6",
    "Colville",
    "ColvilleDixonPrice",
    "DixonPrice-10",
    "DropWave",
    "Eggholder",
    "GoldsteinPrice",
    "GoldsteinPriceThreeHumpCamel",
    "Hartman3",
    "HolderTable",
    "Levy13",
    "Matyas",
    "McCormick",
    "StyblinskiTang-2",
    "ThreeHumpCamel",
    "Trid-2",
    "TridZakharov",
    "Zakharov-2",
)

# Figure panels: axes identifier, title, and the policy cost that the panel shows.
_PANELS: Final[tuple[tuple[str, str], ...]] = (
    ("valid", "Searches that found a valid design"),
    ("failed", "Failed searches"),
)
# Saved figure size in centimeters: two stacked panels with the 12-point text of figure_style.
_FIGURE_SIZE_CM: Final[tuple[float, float]] = (16.0, 12.0)
_FIGURE_FORMATS: Final[tuple[str, ...]] = ("png", "pdf")
# Widest line of a summary table, in characters.
_SUMMARY_LINE_WIDTH: Final[int] = 160
# Parent folder name of the run folders of this study.
_RUN_NAME: Final[str] = "benchmarking_solution_compensation_spaces_run_compensation_sweep"


class StudySolver(Protocol):
    """Run one bounded minimization of a compensation score (one solve of the study).

    A study solver receives an evaluation function of the searched variables, a start, and
    finite bounds. In a preparation solve, the variables are a whole design; in a policy solve,
    they are the B-space variables of one fixed A-space design. The solver minimizes
    ``scoring.score`` of the returned evaluations and returns its result. It interprets
    ``max_iterations`` and ``tolerance`` in its own terms. It must let an exception of
    ``evaluate`` propagate, because :class:`LimitedSolve` ends a solve with one. Pass any
    callable with this signature as the ``solver`` of :func:`run_compensation_sweep`; for a
    process pool executor, it must be picklable, for example a module-level function.
    """

    def __call__(
        self,
        evaluate: Callable[[FloatArray], DesignEvaluation],
        initial_design: FloatArray,
        lower_bound: FloatArray,
        upper_bound: FloatArray,
        /,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
        max_iterations: int,
        tolerance: float,
    ) -> CompensationOptimizationStep:
        """Minimize the score of one bounded problem from one start.

        Parameters
        ----------
        evaluate : callable
            Evaluates one vector of the searched variables, shape ``(n,)``, and returns a
            one-row :class:`~designoptpy.core.DesignEvaluation`.
        initial_design : FloatArray, shape (n,)
            Start inside the bounds.
        lower_bound, upper_bound : FloatArray, shape (n,)
            Finite bounds with ``lower_bound <= upper_bound``.
        scoring : CompensationScoring
            Score that the solver minimizes.
        noisy_repeats : bool
            True when repeated evaluations of one point can differ, so a solver must not reuse
            them.
        max_iterations : int
            Positive iteration limit of the solve.
        tolerance : float
            Finite positive stopping tolerance of the solve.

        Returns
        -------
        CompensationOptimizationStep
            Returned design inside the bounds, its evaluation, its score, and optional raw
            solver output.
        """
        ...


def slsqp_solver(
    evaluate: Callable[[FloatArray], DesignEvaluation],
    initial_design: FloatArray,
    lower_bound: FloatArray,
    upper_bound: FloatArray,
    /,
    *,
    scoring: CompensationScoring,
    noisy_repeats: bool,
    max_iterations: int,
    tolerance: float,
) -> CompensationOptimizationStep:
    """Minimize the score with SciPy SLSQP, the default solver of the study.

    The function calls :func:`~designoptpy.sso.scipy_compensation_optimizer` with
    ``method="SLSQP"`` and ``minimize_options={"maxiter": max_iterations, "ftol": tolerance}``.

    Parameters
    ----------
    evaluate : callable
        Evaluates one vector of the searched variables and returns a one-row evaluation.
    initial_design : FloatArray, shape (n,)
        Start inside the bounds.
    lower_bound, upper_bound : FloatArray, shape (n,)
        Finite bounds with ``lower_bound <= upper_bound``.
    scoring : CompensationScoring
        Score that SLSQP minimizes.
    noisy_repeats : bool
        True disables the reuse of evaluations of identical points within the solve.
    max_iterations : int
        Positive SLSQP iteration limit (``maxiter``).
    tolerance : float
        Finite positive SLSQP stop on the absolute change of the score (``ftol``).

    Returns
    -------
    CompensationOptimizationStep
        The returned SLSQP design, its evaluation and score, and the raw
        ``scipy.optimize.OptimizeResult`` as ``optimizer_output``.

    Notes
    -----
    SLSQP (Sequential Least Squares Programming) solves a sequence of local quadratic models of
    the score with linearized constraints. ``maxiter`` caps its iterations, and ``ftol`` stops it
    when the score changes by less than this absolute amount. The physical feasibility deficits
    become SLSQP inequality constraints, as :func:`~designoptpy.sso.scipy_compensation_optimizer`
    documents. SLSQP has no evaluation limit and no objective limit; :class:`LimitedSolve` adds
    both around any study solver.
    """
    return scipy_compensation_optimizer(
        evaluate,
        initial_design,
        lower_bound,
        upper_bound,
        method="SLSQP",
        minimize_options={"maxiter": max_iterations, "ftol": tolerance},
        scoring=scoring,
        noisy_repeats=noisy_repeats,
    )


# The class is a stop signal, not an error, so its name has no "Error" suffix.
class _SolveStopped(Exception):  # noqa: N818
    """End one limited solve from inside its evaluation guard.

    Parameters
    ----------
    reason : {"evaluation-limit", "objective-limit"}
        The stop reason that :class:`LimitedSolve` reports.
    """

    def __init__(self, reason: SolveStopReason) -> None:
        """Store the stop reason.

        Parameters
        ----------
        reason : {"evaluation-limit", "objective-limit"}
            The stop reason that :class:`LimitedSolve` reports.

        Returns
        -------
        None
            No return value.
        """
        super().__init__(reason)
        self.reason: SolveStopReason = reason


def _is_physically_feasible(evaluation: DesignEvaluation) -> bool:
    """Return whether a one-row evaluation is usable and meets every physical requirement.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Evaluation of one design.

    Returns
    -------
    bool
        True when no deficit is ``+inf`` (no model rejection) and every physical feasibility
        deficit is at or below zero.
    """
    return bool(
        not np.any(evaluation.model_rejected)
        and np.all(evaluation.physical_feasibility_deficit <= 0)
    )


def _is_valid(evaluation: DesignEvaluation) -> bool:
    """Return whether a one-row evaluation is a valid design: good and physically feasible.

    Parameters
    ----------
    evaluation : DesignEvaluation
        Evaluation of one design.

    Returns
    -------
    bool
        True when the design is physically feasible and every performance deficit is at or
        below zero. ``-inf`` satisfies a requirement; ``+inf`` rejects the design.
    """
    return _is_physically_feasible(evaluation) and bool(np.all(evaluation.performance_deficit <= 0))


@dataclass(frozen=True, slots=True, eq=False)
class LimitedSolveOutput(ImmutableArrayRecord):
    """Store why one limited solve ended and how many evaluations it requested.

    Attributes
    ----------
    stop_reason : {"solver", "evaluation-limit", "objective-limit"}
        ``"solver"``: the solver returned by itself. ``"evaluation-limit"``: the solver
        requested one evaluation more than ``max_evaluations``. ``"objective-limit"``: an
        evaluated, physically feasible design had a score below ``objective_limit``.
    number_of_evaluations : int
        Nonnegative number of evaluations that the solve requested and received, at most
        ``max_evaluations``. A request beyond the limit is not counted, because it evaluates
        nothing.
    solver_output : object or None, default=None
        The ``optimizer_output`` of the solver step when the solver returned by itself (for
        SLSQP, the ``scipy.optimize.OptimizeResult``). ``None`` when the limited solve ended the
        solve, or when the solver returned none.
    """

    stop_reason: SolveStopReason
    number_of_evaluations: int
    solver_output: object | None = field(default=None, metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True, kw_only=True)
class LimitedSolve:
    """Run a study solver with an evaluation limit and an objective limit.

    :class:`LimitedSolve` is the optimizer that the study gives to every
    :class:`~designoptpy.sso.CompensationEvaluator` and that the preparation calls directly.
    It has the call form that ``CompensationEvaluator`` uses with empty ``optimizer_options``.

    A call wraps the evaluation function in a guard and runs ``solver`` with it. The guard
    counts the evaluation requests of the solve and keeps the best evaluated step under the
    ranking of ``CompensationEvaluator``: valid first, then physically feasible, then lower
    ``scoring.score``. Earlier steps win ties. The guard ends the solve in two cases:

    - When the count already equals ``max_evaluations``, a further request ends the solve with
      the stop reason ``"evaluation-limit"`` and evaluates nothing. Reaching the limit does not
      end a solve; only a request beyond it does.
    - When an evaluated design is physically feasible and its score is below
      ``objective_limit``, the solve ends with the stop reason ``"objective-limit"``.

    Attributes
    ----------
    solver : StudySolver, default=slsqp_solver
        Point solver of each solve.
    max_iterations : int, default=1000
        Positive iteration limit, passed to ``solver``.
    max_evaluations : int, default=3000
        Positive limit on the evaluation requests of one solve.
    tolerance : float, default=DEFAULT_TOLERANCE
        Finite positive stopping tolerance, passed to ``solver``.
    objective_limit : float, default=-inf
        Score below which an evaluated, physically feasible design ends the solve. ``-inf``
        never ends a solve. Not NaN.

    Notes
    -----
    The count is the number of evaluation requests of the solve, the solver's own view. The
    costs that the study reports come from the evaluator (``number_of_evaluations`` of the
    evaluator metadata), which reuses a stored evaluation of an identical B-space design
    without a model row. With the worst-case score, a score below zero means that every
    performance deficit is negative, so the objective limit 0 ends a solve at a valid design.
    Returning the best evaluated step at the evaluation limit is safe:
    ``CompensationEvaluator`` evaluates every returned design again and ranks it with the
    starts. The guard checks every evaluated design, also the finite-difference probes of
    SLSQP, so it can stop a solve one iterate earlier than a test of the iterates only.

    The guard ends a solve by raising a private exception. The call catches only that
    exception; every other exception of the solver or the model propagates. The guard also
    records its stop reason: when a solver catches the exception and returns anyway, the call
    still returns the best evaluated step with the recorded reason. The output therefore never
    reports ``"solver"`` for a solve that the guard ended. After a stop, every further request
    raises the exception again and evaluates nothing.
    """

    solver: StudySolver = slsqp_solver
    max_iterations: int = 1000
    max_evaluations: int = 3000
    tolerance: float = DEFAULT_TOLERANCE
    objective_limit: float = -math.inf

    def __post_init__(self) -> None:
        """Validate the limits before any solve.

        No explicit inputs. The method reads the fields of this record.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``solver`` is not callable, a limit is not an integer (a Boolean or a float is
            not one), or ``tolerance`` or ``objective_limit`` is not a real number.
        ValueError
            If a limit is below 1, ``tolerance`` is not finite and positive, or
            ``objective_limit`` is NaN.
        """
        if not callable(self.solver):
            raise TypeError("solver must be callable.")
        validate_integer(self.max_iterations, "max_iterations", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=1)
        for name, value in (
            ("tolerance", self.tolerance),
            ("objective_limit", self.objective_limit),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.number)
            ):
                raise TypeError(f"{name} must be a real number.")
        if not (math.isfinite(self.tolerance) and self.tolerance > 0):
            raise ValueError("tolerance must be a finite positive number.")
        if math.isnan(self.objective_limit):
            raise ValueError("objective_limit must not be NaN.")

    def __call__(
        self,
        evaluate_b_space: Callable[[FloatArray], DesignEvaluation],
        initial_design: FloatArray,
        lower_bound: FloatArray,
        upper_bound: FloatArray,
        *,
        scoring: CompensationScoring,
        noisy_repeats: bool,
    ) -> CompensationOptimizationStep:
        """Run one solve under the evaluation limit and the objective limit.

        Parameters
        ----------
        evaluate_b_space : callable
            Evaluates one vector of the searched variables, shape ``(n,)``, and returns a
            one-row evaluation. In a policy solve, the vector holds the B-space variables.
        initial_design : FloatArray, shape (n,)
            Start inside the bounds.
        lower_bound, upper_bound : FloatArray, shape (n,)
            Finite bounds with ``lower_bound <= upper_bound``.
        scoring : CompensationScoring
            Score that the solver minimizes and that ranks the evaluated steps.
        noisy_repeats : bool
            Passed to the solver.

        Returns
        -------
        CompensationOptimizationStep
            When the solver returned by itself: its step unchanged, with
            ``optimizer_output=LimitedSolveOutput("solver", count, step.optimizer_output)``.
            When the guard ended the solve: the best evaluated step, with
            ``optimizer_output=LimitedSolveOutput(reason, count, None)``.

        Raises
        ------
        TypeError
            If the solver returns by itself without a ``CompensationOptimizationStep``.
        Exception
            Every exception of the solver or of ``evaluate_b_space`` other than the private
            stop of the guard.
        """
        count = 0
        best: CompensationOptimizationStep | None = None
        best_rank: tuple[bool, bool, float] | None = None
        stop_reason: SolveStopReason | None = None

        def guard(design: FloatArray) -> DesignEvaluation:
            """Evaluate one requested design, keep the best step, and end the solve at a limit.

            Parameters
            ----------
            design : FloatArray, shape (n,)
                Design that the solver requests.

            Returns
            -------
            DesignEvaluation
                One-row evaluation of ``design``.

            Raises
            ------
            _SolveStopped
                When the solve has already stopped, when the request is beyond
                ``max_evaluations``, or when the evaluated design meets the objective limit.
            """
            nonlocal count, best, best_rank, stop_reason
            if stop_reason is not None:
                raise _SolveStopped(stop_reason)
            if count >= self.max_evaluations:
                stop_reason = "evaluation-limit"
                raise _SolveStopped(stop_reason)
            point = np.array(design, dtype=float, copy=True)
            evaluation = evaluate_b_space(point)
            count += 1
            score = scoring.score(evaluation)
            feasible = _is_physically_feasible(evaluation)
            rank = (not _is_valid(evaluation), not feasible, score)
            # A strict comparison keeps the earlier of two equally ranked steps.
            if best_rank is None or rank < best_rank:
                best = CompensationOptimizationStep(point, evaluation, score)
                best_rank = rank
            if feasible and score < self.objective_limit:
                stop_reason = "objective-limit"
                raise _SolveStopped(stop_reason)
            return evaluation

        step: CompensationOptimizationStep | None = None
        # Catch only the stop of the guard; every other exception propagates.
        with suppress(_SolveStopped):
            step = self.solver(
                guard,
                initial_design,
                lower_bound,
                upper_bound,
                scoring=scoring,
                noisy_repeats=noisy_repeats,
                max_iterations=self.max_iterations,
                tolerance=self.tolerance,
            )
        if stop_reason is None:
            # Only the guard raises _SolveStopped, and it records its reason first. So the
            # solver returned by itself.
            if not isinstance(step, CompensationOptimizationStep):
                raise TypeError("solver must return a CompensationOptimizationStep.")
            return CompensationOptimizationStep(
                step.design,
                step.evaluation,
                step.score,
                LimitedSolveOutput("solver", count, step.optimizer_output),
            )
        if best is None:
            # Unreachable: the guard stops a solve only after an evaluation, because
            # max_evaluations >= 1.
            raise RuntimeError("the limited solve stopped without an evaluated design.")
        return CompensationOptimizationStep(
            best.design, best.evaluation, best.score, LimitedSolveOutput(stop_reason, count)
        )


@dataclass(frozen=True, slots=True, eq=False)
class PreparationResult(ImmutableArrayRecord):
    """Store the preparation of one benchmark: its starts, solves, and prepared designs.

    Attributes
    ----------
    stream : RngStreamIdentity
        Identity of the stream that drew the starts: the benchmark key, run 1, the purpose
        ``"preparation"``, and the resolved seed.
    starts : FloatArray, shape (n_starts, n_variables)
        Latin hypercube starts in the whole design space, in solve order.
    target : int or None
        Positive number of prepared designs after which the preparation stops. ``None`` means
        ``"all"``: every start is solved.
    n_solved : int
        Number of starts solved before the stop, in ``[0, n_starts]``.
    prepared_designs : FloatArray, shape (n_prepared, n_variables)
        Valid solver results, in start order. Their B-space columns are the starts of Old, and
        the rows are the initial stored designs of ModeA and ModeB.
    solves : tuple of LimitedSolveOutput or None
        One entry per start: the output of its solve, or ``None`` for an unsolved start.
    number_of_evaluations : int
        Model rows of the preparation: the rows of every solve plus one recheck row per solve.
    elapsed_seconds : float
        Nonnegative time of the preparation in the process that ran it, in seconds.
    """

    stream: RngStreamIdentity
    starts: FloatArray
    target: int | None
    n_solved: int
    prepared_designs: FloatArray
    solves: tuple[LimitedSolveOutput | None, ...]
    number_of_evaluations: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True, eq=False)
class CompensationWitness(ImmutableArrayRecord):
    """Store one witness of the independent check: a valid design and its deficits.

    Attributes
    ----------
    design : FloatArray, shape (n_variables,)
        Full valid design: the fixed A-space values and the drawn B-space values.
    performance_deficit : FloatArray, shape (n_performance,)
        Performance deficits of the design, each at or below zero.
    physical_feasibility_deficit : FloatArray, shape (n_physical,)
        Physical feasibility deficits of the design, each at or below zero; shape ``(0,)``
        without physical feasibility requirements.
    """

    design: FloatArray
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class WitnessSearchResult(ImmutableArrayRecord):
    """Store the independent check of a batch of A-space designs.

    Attributes
    ----------
    witness_found : BoolArray, shape (n,)
        True for each A-space design with a witness.
    number_of_evaluations : IntArray, shape (n,)
        Nonnegative model rows of each A-space design, also of designs without a witness.
    witnesses : tuple of CompensationWitness or None
        One entry per A-space design: its witness, or ``None`` without a witness.
    """

    witness_found: BoolArray
    number_of_evaluations: IntArray
    witnesses: tuple[CompensationWitness | None, ...]

    @property
    def witness_count(self) -> int:
        """Return the number of A-space designs with a witness.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative count, at most the number of A-space designs.
        """
        return int(np.count_nonzero(self.witness_found))

    @property
    def total_evaluations(self) -> int:
        """Return the model rows of the whole check.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative sum of ``number_of_evaluations``.
        """
        return int(np.sum(self.number_of_evaluations))


def search_compensation_witnesses(
    evaluator: DesignEvaluator,
    a_space_mask: ArrayLike,
    b_space_lower: ArrayLike,
    b_space_upper: ArrayLike,
    a_space_samples: ArrayLike,
    n_samples: int,
    *,
    rng: np.random.Generator | int | None,
    batch_size: int = WITNESS_BATCH_SIZE,
) -> WitnessSearchResult:
    """Search the B-space of each A-space design with uniform samples for a valid design.

    For each A-space design, in row order, the function draws uniform B-space values in batches
    of at most ``batch_size`` rows until it finds a valid row or has drawn ``n_samples`` rows.
    It assembles each full design from the fixed A-space values of the row and the drawn
    B-space values, and evaluates each batch with one call of ``evaluator``. The first valid row
    of the first batch that holds one is the witness of the A-space design. It uses no solver and
    no earlier result, so it is an independent check of a compensation search.

    Parameters
    ----------
    evaluator : DesignEvaluator
        Full-design evaluator. It receives ``(k, n_variables)`` matrices and returns ``k``
        deficit rows (see :func:`~designoptpy.core.coerce_evaluation`).
    a_space_mask : array_like of bool, shape (n_variables,)
        True for each A-space variable and False for each B-space variable, with at least one
        of each.
    b_space_lower, b_space_upper : array_like, shape (n_b,)
        Finite, ordered, inclusive bounds of the B-space variables, in variable order.
    a_space_samples : array_like, shape (n, n_a)
        Finite A-space designs, one per row. Zero rows give empty results.
    n_samples : int
        Nonnegative budget of B-space rows per A-space design. Zero evaluates nothing.
    rng : numpy.random.Generator, int, or None
        Source of the uniform draws, converted once by ``numpy.random.default_rng``. A Generator
        is used directly and advances.
    batch_size : int, default=WITNESS_BATCH_SIZE
        Positive largest number of rows of one batch.

    Returns
    -------
    WitnessSearchResult
        The witness flags, the model rows of each A-space design (whole batches, also without a
        witness), and the witnesses.

    Raises
    ------
    TypeError
        If ``a_space_mask`` is not a one-dimensional Boolean vector, or a count is not an
        integer.
    ValueError
        If the mask has no A-space or no B-space variable; the bounds or the samples have the
        wrong shape or are not finite; the bounds are not ordered; a count is negative or
        ``batch_size`` is zero; or the evaluator returns deficits of the wrong shape or with
        NaN.

    Notes
    -----
    A row is valid when every performance and physical feasibility deficit is at or below zero.
    ``-inf`` (an inactive requirement) does not prevent a witness; ``+inf`` (a model rejection)
    does. A NaN deficit is malformed data: :class:`~designoptpy.core.DesignEvaluation` raises
    ``ValueError``, and the search propagates it, as the compensation searches do.

    The evidence is one-sided. A witness proves that the B-space can compensate the A-space
    design. A miss is inconclusive: ``N`` uniform samples miss a good region that fills the
    fraction ``p`` of the B-space with the probability ``(1 - p)**N``, about ``exp(-1)`` for
    ``p = 1/N``. The evaluation count includes the rows of designs without a witness, so it is
    the full cost of the check. ``batch_size`` limits the memory of one batch. It also changes
    the random sequence, because the function draws whole batches, so the study keeps it at
    :data:`WITNESS_BATCH_SIZE`.
    """
    mask = np.asarray(a_space_mask)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise TypeError("a_space_mask must be a one-dimensional Boolean vector.")
    if not np.any(mask) or np.all(mask):
        raise ValueError("a_space_mask needs at least one A-space and one B-space variable.")
    n_b = int(np.count_nonzero(~mask))
    lower = np.asarray(b_space_lower, dtype=float)
    upper = np.asarray(b_space_upper, dtype=float)
    if (
        lower.shape != (n_b,)
        or upper.shape != (n_b,)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower > upper)
    ):
        raise ValueError(
            "b_space_lower and b_space_upper must be finite, ordered, and hold one bound per "
            "B-space variable."
        )
    samples = np.asarray(a_space_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != mask.size - n_b or not np.all(np.isfinite(samples)):
        raise ValueError(
            "a_space_samples must be a finite matrix with one column per A-space variable."
        )
    budget = validate_integer(n_samples, "n_samples", minimum=0)
    batch_rows = validate_integer(batch_size, "batch_size", minimum=1)
    generator = np.random.default_rng(rng)
    b_space_box = Box(lower, upper)

    n_rows = samples.shape[0]
    witness_found = np.zeros(n_rows, dtype=bool)
    number_of_evaluations = np.zeros(n_rows, dtype=np.int64)
    witnesses: list[CompensationWitness | None] = [None] * n_rows
    for row in range(n_rows):
        remaining = budget
        while remaining > 0 and not witness_found[row]:
            k = min(remaining, batch_rows)
            designs = np.empty((k, mask.size))
            designs[:, mask] = samples[row]
            designs[:, ~mask] = random_sample(b_space_box, k, rng=generator)
            evaluation = coerce_evaluation(evaluator.evaluate(designs), k)
            number_of_evaluations[row] += k
            remaining -= k
            valid = np.all(evaluation.performance_deficit <= 0, axis=1) & np.all(
                evaluation.physical_feasibility_deficit <= 0, axis=1
            )
            if np.any(valid):
                first = int(np.argmax(valid))
                witness_found[row] = True
                witnesses[row] = CompensationWitness(
                    designs[first],
                    evaluation.performance_deficit[first],
                    evaluation.physical_feasibility_deficit[first],
                )
    return WitnessSearchResult(witness_found, number_of_evaluations, tuple(witnesses))


@dataclass(frozen=True, slots=True, eq=False)
class PolicyRunResult(ImmutableArrayRecord):
    """Store the outcome and the cost of one policy on the A-space designs of one run.

    Attributes
    ----------
    policy : str
        Policy name, for example ``"ModeB"``.
    performance_deficit : FloatArray, shape (n, n_performance)
        Performance deficits of the selected design of each A-space design.
    physical_feasibility_deficit : FloatArray, shape (n, n_physical)
        Physical feasibility deficits of the selected designs.
    valid : BoolArray, shape (n,)
        True where the search found a valid design: every deficit of both groups at or below
        zero. False marks a failed search.
    number_of_evaluations : IntArray, shape (n,)
        Nonnegative model rows of the search of each A-space design.
    false_negative_samples : IntArray, shape (n_false_negative,)
        Zero-based rows with a witness of the independent check but a failed search: the
        witnessed false negatives, in increasing order.
    evaluation_metadata : CompensationEvaluationMetadata
        Evaluator metadata of the run: terminations, attempted and skipped starts and
        refinements, and the row counts.
    """

    policy: str
    performance_deficit: FloatArray
    physical_feasibility_deficit: FloatArray
    valid: BoolArray
    number_of_evaluations: IntArray
    false_negative_samples: IntArray
    evaluation_metadata: CompensationEvaluationMetadata = field(metadata={"immutable": "opaque"})

    @property
    def valid_count(self) -> int:
        """Return the number of searches that found a valid design.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative count.
        """
        return int(np.count_nonzero(self.valid))

    @property
    def valid_evaluations(self) -> int:
        """Return the model rows of the searches that found a valid design.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative sum.
        """
        return int(np.sum(self.number_of_evaluations[self.valid]))

    @property
    def failed_search_count(self) -> int:
        """Return the number of failed searches.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative count.
        """
        return int(np.count_nonzero(~self.valid))

    @property
    def failed_search_evaluations(self) -> int:
        """Return the model rows of the failed searches.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative sum.
        """
        return int(np.sum(self.number_of_evaluations[~self.valid]))

    @property
    def false_negative_count(self) -> int:
        """Return the number of witnessed false negatives.

        No explicit inputs.

        Returns
        -------
        int
            Nonnegative count, at most ``failed_search_count``.
        """
        return int(self.false_negative_samples.size)


def summarize_policy_run(
    policy: str, evaluation: DesignEvaluation, witness_found: ArrayLike
) -> PolicyRunResult:
    """Classify the searches of one policy run and attach the witnessed false negatives.

    The function evaluates no model. It labels each A-space design valid when every
    performance and physical feasibility deficit of the returned design is at or below zero,
    and failed otherwise. A witnessed false negative is a row with a witness but a failed
    search.

    Parameters
    ----------
    policy : str
        Nonempty policy name.
    evaluation : DesignEvaluation
        Result of :meth:`~designoptpy.sso.CompensationEvaluator.evaluate`: one deficit row per
        A-space design and :class:`~designoptpy.sso.CompensationEvaluationMetadata`.
    witness_found : array_like of bool, shape (n,)
        Witness flags of the independent check, one per A-space design.

    Returns
    -------
    PolicyRunResult
        The deficits, the valid flags, the row counts of the evaluator metadata, the zero-based
        witnessed false negatives, and the metadata.

    Raises
    ------
    TypeError
        If ``policy`` is not a ``str``, ``evaluation`` is not a ``DesignEvaluation``, or its
        metadata is not ``CompensationEvaluationMetadata``.
    ValueError
        If ``policy`` is empty, ``witness_found`` is not one Boolean per row, or
        ``number_of_evaluations`` of the metadata is not one nonnegative integer per row.

    Notes
    -----
    A failed search is inconclusive: it is a bounded search miss, not a proof that no valid
    design exists. A witnessed false negative needs positive independent evidence, the witness.
    The costs come from the evaluator metadata, because the solver records do not describe
    every model row: the starts, the reused evaluations, and the final checks also count. NaN
    cannot reach this function, because ``DesignEvaluation`` rejects it.
    """
    if not isinstance(policy, str):
        raise TypeError("policy must be a str.")
    if not policy:
        raise ValueError("policy must not be empty.")
    if not isinstance(evaluation, DesignEvaluation):
        raise TypeError("evaluation must be a DesignEvaluation.")
    metadata = evaluation.metadata
    if not isinstance(metadata, CompensationEvaluationMetadata):
        raise TypeError("evaluation metadata must be CompensationEvaluationMetadata.")
    n_rows = evaluation.performance_deficit.shape[0]
    witness = np.asarray(witness_found)
    if witness.dtype != np.bool_ or witness.shape != (n_rows,):
        raise ValueError("witness_found must hold one Boolean entry per evaluated A-space design.")
    counts = np.asarray(metadata.number_of_evaluations)
    if (
        counts.shape != (n_rows,)
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts < 0)
    ):
        raise ValueError(
            "number_of_evaluations must hold one nonnegative count per evaluated A-space design."
        )
    valid = np.all(evaluation.performance_deficit <= 0, axis=1) & np.all(
        evaluation.physical_feasibility_deficit <= 0, axis=1
    )
    return PolicyRunResult(
        policy=policy,
        performance_deficit=evaluation.performance_deficit,
        physical_feasibility_deficit=evaluation.physical_feasibility_deficit,
        valid=valid,
        number_of_evaluations=counts.astype(np.int64),
        false_negative_samples=np.flatnonzero(witness & ~valid).astype(np.int64),
        evaluation_metadata=metadata,
    )


@dataclass(frozen=True, slots=True, eq=False)
class PolicyTotals(ImmutableArrayRecord):
    """Store the per-run counts and costs of one policy on one benchmark.

    Attributes
    ----------
    policy : str
        Policy name.
    valid_count : IntArray, shape (n_runs,)
        Searches that found a valid design, one entry per finished run.
    valid_evaluations : IntArray, shape (n_runs,)
        Model rows of those searches.
    failed_search_count : IntArray, shape (n_runs,)
        Failed searches.
    failed_search_evaluations : IntArray, shape (n_runs,)
        Model rows of the failed searches.
    false_negative_count : IntArray, shape (n_runs,)
        Witnessed false negatives.
    """

    policy: str
    valid_count: IntArray
    valid_evaluations: IntArray
    failed_search_count: IntArray
    failed_search_evaluations: IntArray
    false_negative_count: IntArray


@dataclass(frozen=True, slots=True, eq=False)
class CompensationRunResult(ImmutableArrayRecord):
    """Store one run of one benchmark: its A-space designs, the check, and the policies.

    Attributes
    ----------
    run : int
        One-based run number.
    stream : RngStreamIdentity
        Identity of the stream of the run (purpose ``"witness-samples"``). It drew the A-space
        designs and then the witness-search samples.
    a_space_samples : FloatArray, shape (n_points_per_run, n_a)
        Latin hypercube A-space designs that every policy evaluated.
    witness_search : WitnessSearchResult
        Independent check of the A-space designs.
    policies : tuple of PolicyRunResult
        One result per entry of :data:`POLICY_NAMES`, in that order.
    elapsed_seconds : float
        Nonnegative time of the run in the process that ran it, in seconds.
    """

    run: int
    stream: RngStreamIdentity
    a_space_samples: FloatArray
    witness_search: WitnessSearchResult
    policies: tuple[PolicyRunResult, ...]
    elapsed_seconds: float


@dataclass(frozen=True, slots=True, eq=False)
class CompensationBenchmarkResult(ImmutableArrayRecord):
    """Store the preparation and the runs of one benchmark.

    Attributes
    ----------
    benchmark_key : str
        Key in :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`, for example
        ``"Booth"``.
    display_name : str
        Readable benchmark name.
    a_space_mask : BoolArray, shape (n_variables,)
        True for each A-space variable.
    design_space_lower, design_space_upper : FloatArray, shape (n_variables,)
        Finite design-space bounds.
    performance_lower, performance_upper : FloatArray, shape (n_performance,)
        Requirement limits of the outputs; ``-inf`` and ``+inf`` mark an absent limit.
    preparation : PreparationResult
        The one preparation of the benchmark.
    runs : tuple of CompensationRunResult
        The finished runs, in run order.
    elapsed_seconds : float
        Work time: the preparation time plus the run times, in seconds. With an executor, the
        units can overlap, so this sum can exceed the wall time.
    """

    benchmark_key: str
    display_name: str
    a_space_mask: BoolArray
    design_space_lower: FloatArray
    design_space_upper: FloatArray
    performance_lower: FloatArray
    performance_upper: FloatArray
    preparation: PreparationResult
    runs: tuple[CompensationRunResult, ...]
    elapsed_seconds: float

    def policy_totals(self, policy: str) -> PolicyTotals:
        """Return the per-run counts and costs of one policy.

        Parameters
        ----------
        policy : str
            One of :data:`POLICY_NAMES`.

        Returns
        -------
        PolicyTotals
            One entry per finished run, in run order. Empty arrays without a finished run.

        Raises
        ------
        ValueError
            If ``policy`` is not one of :data:`POLICY_NAMES`.
        """
        if policy not in POLICY_NAMES:
            raise ValueError(f"policy must be one of {', '.join(POLICY_NAMES)}.")
        results = [
            next(item for item in run.policies if item.policy == policy) for run in self.runs
        ]
        return PolicyTotals(
            policy=policy,
            valid_count=np.array([item.valid_count for item in results], dtype=np.int64),
            valid_evaluations=np.array(
                [item.valid_evaluations for item in results], dtype=np.int64
            ),
            failed_search_count=np.array(
                [item.failed_search_count for item in results], dtype=np.int64
            ),
            failed_search_evaluations=np.array(
                [item.failed_search_evaluations for item in results], dtype=np.int64
            ),
            false_negative_count=np.array(
                [item.false_negative_count for item in results], dtype=np.int64
            ),
        )


class CompensationSweepSettings(TypedDict, total=False):
    """Name the study keywords of :func:`run_compensation_sweep`.

    Each key is a keyword of :func:`run_compensation_sweep`, with the same meaning and type. A
    typed dictionary declares the value type of each key, so ``**settings`` passes type-checked
    keywords. :class:`CompensationStudy` stores every key after the defaults are applied. The
    output keywords ``progress``, ``executor``, ``results_folder``, ``show_figures``, and
    ``keep_figures`` are not keys.
    """

    benchmark_keys: Sequence[str] | None
    n_runs: int
    n_points_per_run: int
    seed: int
    n_preparation_starts: int | None
    n_prepared_designs: int | Literal["all"] | None
    max_iterations: int
    max_evaluations: int
    maximum_optimizations: int | None
    mode_b_maximum_optimizations: int | None
    mode_b_maximum_closest_evaluated: int | None
    n_witness_samples: int
    solver: StudySolver


#: Reduced settings of a fast first run: six inexpensive two-variable benchmarks, two runs of
#: 20 A-space designs each, and a witness budget of 10,000 rows per A-space design. The other
#: settings keep their defaults. Fewer A-space designs give less precise counts, and the smaller
#: witness budget finds fewer witnesses, so it can hide witnessed false negatives.
FAST_FIRST_RUN: Final[CompensationSweepSettings] = {
    "benchmark_keys": (
        "Booth",
        "Branin",
        "McCormick",
        "ThreeHumpCamel",
        "StyblinskiTang-2",
        "Trid-2",
    ),
    "n_runs": 2,
    "n_points_per_run": 20,
    "n_witness_samples": 10_000,
}


@dataclass(frozen=True, slots=True, eq=False)
class CompensationStudy(ImmutableArrayRecord):
    """Store a complete compensation study.

    Attributes
    ----------
    settings : CompensationSweepSettings
        Every study keyword of :func:`run_compensation_sweep` after the defaults.
        ``benchmark_keys`` is a tuple, or ``None`` for every registry key.
    run_folder : pathlib.Path or None
        Folder of the written files, or ``None`` when ``results_folder`` was ``None``.
    elapsed_seconds : float
        Wall time of the call up to the ``Elapsed time`` line, in seconds. It ends before the
        figure windows open.
    benchmarks : tuple of CompensationBenchmarkResult
        One result per benchmark that ran, in run order.
    skipped_benchmark_keys : tuple of str
        Selected keys without an A-space or without a B-space variable, in selection order.
    figures : tuple of matplotlib.figure.Figure
        The figure of each benchmark, kept open after the call; empty unless ``keep_figures``.
        They are pyplot figures: pyplot keeps them registered until
        ``matplotlib.pyplot.close(figure)``.
    """

    settings: CompensationSweepSettings = field(metadata={"immutable": "opaque"})
    run_folder: Path | None
    elapsed_seconds: float
    benchmarks: tuple[CompensationBenchmarkResult, ...]
    skipped_benchmark_keys: tuple[str, ...]
    figures: tuple[Figure, ...] = field(metadata={"immutable": "opaque"})


@dataclass(frozen=True, slots=True)
class _StudySettings:
    """Hold the checked keywords of one study call that every unit of work needs.

    The record has only plain values and the solver, so an executor can pass it to another
    process. The fields are the keywords of :func:`run_compensation_sweep` with the same
    names, without the benchmark selection and the output keywords.
    """

    n_runs: int
    n_points_per_run: int
    seed: int
    n_preparation_starts: int | None
    n_prepared_designs: int | Literal["all"] | None
    max_iterations: int
    max_evaluations: int
    maximum_optimizations: int | None
    mode_b_maximum_optimizations: int | None
    mode_b_maximum_closest_evaluated: int | None
    n_witness_samples: int
    solver: StudySolver


def _base_evaluator(entry: BenchmarkDefinition) -> MappingEvaluator:
    """Return the full-design evaluator of a benchmark: its function and requirement limits.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Registry entry.

    Returns
    -------
    MappingEvaluator
        Evaluator whose performance deficits measure the distance of each output to its limits.
    """
    return MappingEvaluator(
        entry.function,
        performance_lower=entry.desired_output_lower_limit,
        performance_upper=entry.desired_output_upper_limit,
    )


def _preparation_start_count(settings: _StudySettings, n_variables: int) -> int:
    """Return the number of preparation starts of a benchmark.

    Parameters
    ----------
    settings : _StudySettings
        Checked study settings.
    n_variables : int
        Number of design variables of the benchmark.

    Returns
    -------
    int
        ``settings.n_preparation_starts``, or ``PREPARATION_STARTS_PER_VARIABLE * n_variables``
        when it is ``None``.
    """
    if settings.n_preparation_starts is None:
        return PREPARATION_STARTS_PER_VARIABLE * n_variables
    return settings.n_preparation_starts


def _prepare_benchmark(key: str, settings: _StudySettings) -> PreparationResult:
    """Solve from Latin hypercube starts in the whole design space and keep the valid results.

    Parameters
    ----------
    key : str
        Key in :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    settings : _StudySettings
        Checked study settings.

    Returns
    -------
    PreparationResult
        Starts, solves, prepared designs, model rows, and time of the preparation.

    Raises
    ------
    ValueError
        If the solver returns a nonfinite design or one outside the design-space bounds.

    Notes
    -----
    The function is module level and takes plain values, so an executor can run it in another
    process. Each start is solved in order with the default score and the preparation
    tolerance. The loop stops before the next start once ``target`` designs are prepared.
    Each solver result is evaluated again with the model (one more row), and only a valid
    result becomes a prepared design.
    """
    started = time.perf_counter()
    entry = BENCHMARK_REGISTRY[key]
    base = _base_evaluator(entry)
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    n_variables = lower.size
    generator, stream = rng_stream_identity(settings.seed, key, 1, "preparation")
    n_starts = _preparation_start_count(settings, n_variables)
    if settings.n_prepared_designs is None:
        target: int | None = n_variables
    elif settings.n_prepared_designs == "all":
        target = None
    else:
        target = settings.n_prepared_designs
    starts = (
        latin_hypercube_sample(Box(lower, upper), n_starts, rng=generator)
        if n_starts > 0
        else np.empty((0, n_variables))
    )
    solve = LimitedSolve(
        solver=settings.solver,
        max_iterations=settings.max_iterations,
        max_evaluations=settings.max_evaluations,
        tolerance=DEFAULT_TOLERANCE,
    )

    def evaluate_design(design: FloatArray) -> DesignEvaluation:
        """Evaluate one whole design with the model: one row per call.

        Parameters
        ----------
        design : FloatArray, shape (n_variables,)
            Design inside the design-space bounds.

        Returns
        -------
        DesignEvaluation
            One-row evaluation.
        """
        return coerce_evaluation(base.evaluate(design[None, :]), 1)

    prepared: list[FloatArray] = []
    solves: list[LimitedSolveOutput | None] = [None] * n_starts
    n_solved = 0
    number_of_evaluations = 0
    for index in range(n_starts):
        if target is not None and len(prepared) >= target:
            break
        step = solve(
            evaluate_design,
            starts[index],
            lower,
            upper,
            scoring=CompensationScoring(),
            noisy_repeats=False,
        )
        output = step.optimizer_output
        assert isinstance(output, LimitedSolveOutput)  # LimitedSolve always sets it.
        solves[index] = output
        n_solved += 1
        design = np.asarray(step.design, dtype=float)
        if (
            design.shape != (n_variables,)
            or not np.all(np.isfinite(design))
            or np.any(design < lower)
            or np.any(design > upper)
        ):
            raise ValueError(
                "the preparation solver returned a design outside the design-space bounds."
            )
        # The recheck adds one model row, so a prepared design never rests on solver data.
        recheck = evaluate_design(design)
        number_of_evaluations += output.number_of_evaluations + 1
        if _is_valid(recheck):
            prepared.append(design)
    return PreparationResult(
        stream=stream,
        starts=starts,
        target=target,
        n_solved=n_solved,
        prepared_designs=np.array(prepared).reshape(len(prepared), n_variables),
        solves=tuple(solves),
        number_of_evaluations=number_of_evaluations,
        elapsed_seconds=time.perf_counter() - started,
    )


def _policy_evaluators(
    entry: BenchmarkDefinition, prepared_designs: FloatArray, settings: _StudySettings
) -> dict[PolicyName, CompensationEvaluator]:
    """Build new compensation evaluators of the three policies for one run.

    Parameters
    ----------
    entry : BenchmarkDefinition
        Registry entry of the benchmark.
    prepared_designs : FloatArray, shape (n_prepared, n_variables)
        Prepared designs of the benchmark; zero rows are allowed.
    settings : _StudySettings
        Checked study settings.

    Returns
    -------
    dict of str to CompensationEvaluator
        ``"Old"``, ``"ModeA"``, and ``"ModeB"``, in the order of :data:`POLICY_NAMES`.

    Notes
    -----
    Every evaluator shares the base evaluator, the A-space mask, and the design-space bounds.
    ``append_new_closest`` stays False, so no stored design passes from one call to the next,
    and the study builds new evaluators for each run anyway. Within one call, ModeA and ModeB
    add the selected design of each A-space design to their store. Every other evaluator field
    keeps its default: the A-space visit path starts at the first row, a valid start skips the
    refinement, and the B-space center is the last start. ``maximum_optimizations`` sets the
    refinement cap of Old and ModeA; the two ``mode_b_*`` settings change only ModeB.
    """
    base = _base_evaluator(entry)
    mask = np.asarray(entry.compensation_is_a_space, dtype=bool)
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    stored = prepared_designs if prepared_designs.shape[0] else None
    return {
        "Old": CompensationEvaluator(
            base_evaluator=base,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            optimizer=LimitedSolve(
                solver=settings.solver,
                max_iterations=settings.max_iterations,
                max_evaluations=settings.max_evaluations,
                tolerance=DEFAULT_TOLERANCE,
                objective_limit=OLD_OBJECTIVE_LIMIT,
            ),
            use_closest_evaluated=False,
            additional_initial_designs=None if stored is None else stored[:, ~mask],
            maximum_optimizations=settings.maximum_optimizations,
            scoring=CompensationScoring(score_good="worst-case", score_bad="worst-case"),
        ),
        "ModeA": CompensationEvaluator(
            base_evaluator=base,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            optimizer=LimitedSolve(
                solver=settings.solver,
                max_iterations=settings.max_iterations,
                max_evaluations=settings.max_evaluations,
                tolerance=REUSE_TOLERANCE,
            ),
            maximum_closest_evaluated=1,
            precomputed_optimal_sample=stored,
            maximum_optimizations=settings.maximum_optimizations,
        ),
        "ModeB": CompensationEvaluator(
            base_evaluator=base,
            a_space_mask=mask,
            design_space_lower=lower,
            design_space_upper=upper,
            optimizer=LimitedSolve(
                solver=settings.solver,
                max_iterations=settings.max_iterations,
                max_evaluations=settings.max_evaluations,
                tolerance=REUSE_TOLERANCE,
            ),
            maximum_closest_evaluated=settings.mode_b_maximum_closest_evaluated,
            precomputed_optimal_sample=stored,
            include_invalid_in_closest=True,
            maximum_optimizations=settings.mode_b_maximum_optimizations,
        ),
    }


def _run_repetition(
    key: str,
    run: int,
    prepared_designs: FloatArray,
    settings: _StudySettings,
    stage_started: Callable[[str], None] | None = None,
) -> CompensationRunResult:
    """Run the independent check and the three policies on the A-space designs of one run.

    Parameters
    ----------
    key : str
        Key in :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    run : int
        One-based run number.
    prepared_designs : FloatArray, shape (n_prepared, n_variables)
        Prepared designs of the benchmark.
    settings : _StudySettings
        Checked study settings.
    stage_started : callable, optional
        Called with ``"witness-search"`` and then with each policy name, immediately before
        the work of that stage.

    Returns
    -------
    CompensationRunResult
        The A-space designs, the check, one result per policy, and the time of the run.

    Notes
    -----
    The function is module level and takes plain values, so an executor can run it in another
    process. The stream of the run draws the A-space designs first and then the witness-search
    samples. Every policy evaluates the same A-space designs, so the policies form a paired
    comparison.
    """
    started = time.perf_counter()
    entry = BENCHMARK_REGISTRY[key]
    mask = np.asarray(entry.compensation_is_a_space, dtype=bool)
    lower = entry.design_space_lower_bound
    upper = entry.design_space_upper_bound
    evaluators = _policy_evaluators(entry, prepared_designs, settings)
    generator, stream = rng_stream_identity(settings.seed, key, run, "witness-samples")
    if stage_started is not None:
        stage_started("witness-search")
    a_samples = latin_hypercube_sample(
        Box(lower[mask], upper[mask]), settings.n_points_per_run, rng=generator
    )
    witness = search_compensation_witnesses(
        _base_evaluator(entry),
        mask,
        lower[~mask],
        upper[~mask],
        a_samples,
        settings.n_witness_samples,
        rng=generator,
    )
    policies: list[PolicyRunResult] = []
    for policy in POLICY_NAMES:
        if stage_started is not None:
            stage_started(policy)
        evaluation = evaluators[policy].evaluate(a_samples)
        policies.append(summarize_policy_run(policy, evaluation, witness.witness_found))
    return CompensationRunResult(
        run=run,
        stream=stream,
        a_space_samples=a_samples,
        witness_search=witness,
        policies=tuple(policies),
        elapsed_seconds=time.perf_counter() - started,
    )


def _report_stage(
    progress: Callable[[str, str, int], None], key: str, run: int, stage: str
) -> None:
    """Forward the start of one stage of a run to the study progress callback.

    Parameters
    ----------
    progress : callable
        Study callback, called as ``progress(key, stage, run)``.
    key : str
        Benchmark key.
    run : int
        One-based run number.
    stage : str
        ``"witness-search"`` or a policy name.

    Returns
    -------
    None
        No return value.
    """
    progress(key, stage, run)


def _benchmark_result(
    key: str, preparation: PreparationResult, runs: Sequence[CompensationRunResult]
) -> CompensationBenchmarkResult:
    """Collect the preparation and the runs of one benchmark into its result record.

    Parameters
    ----------
    key : str
        Key in :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY`.
    preparation : PreparationResult
        Preparation of the benchmark.
    runs : sequence of CompensationRunResult
        Finished runs, in run order.

    Returns
    -------
    CompensationBenchmarkResult
        The record, with the work time of the preparation and the runs.
    """
    entry = BENCHMARK_REGISTRY[key]
    return CompensationBenchmarkResult(
        benchmark_key=key,
        display_name=entry.display_name,
        a_space_mask=np.asarray(entry.compensation_is_a_space, dtype=bool),
        design_space_lower=entry.design_space_lower_bound,
        design_space_upper=entry.design_space_upper_bound,
        performance_lower=entry.desired_output_lower_limit,
        performance_upper=entry.desired_output_upper_limit,
        preparation=preparation,
        runs=tuple(runs),
        elapsed_seconds=preparation.elapsed_seconds + sum(run.elapsed_seconds for run in runs),
    )


def _study_document(
    settings: CompensationSweepSettings,
    selected: Sequence[str],
    skipped: Sequence[str],
    finished: Sequence[CompensationBenchmarkResult],
    in_progress: CompensationBenchmarkResult | None,
    *,
    complete: bool,
) -> tuple[dict[str, RunResultsValue], dict[str, RunResultsValue]]:
    """Return the ``settings`` and ``results`` mappings of the study document ``Results.json``.

    The function copies values from the records and computes no new result. The mappings hold
    only lists, numbers, Booleans, text, and ``None``, so
    :func:`~designoptpy.core.io.write_run_results` accepts them.

    Parameters
    ----------
    settings : CompensationSweepSettings
        Every study keyword after the defaults, as :class:`CompensationStudy` stores it.
    selected : sequence of str
        Keys of the benchmarks that run, in run order.
    skipped : sequence of str
        Selected keys without an A-space or without a B-space variable, in selection order.
    finished : sequence of CompensationBenchmarkResult
        Records of the benchmarks whose summary is printed, in run order.
    in_progress : CompensationBenchmarkResult or None
        Record of the benchmark that is running, with its finished runs so far, or ``None``.
        A record without a finished run is left out of the document.
    complete : bool
        True for the final document of a finished study, False for a checkpoint.

    Returns
    -------
    settings : dict[str, RunResultsValue]
        The study keywords. ``benchmark_keys`` is a list, or ``None`` for every registry key.
        ``n_preparation_starts`` and ``n_prepared_designs`` are ``None`` for their default rule.
        A refinement cap or a stored-design count of ``None`` (unlimited) is ``math.inf``.
        ``witness_batch_size``, the solver name, and the ``stopping_rules`` (tolerance and
        objective limit) of the preparation and of each policy complete the record.
    results : dict[str, RunResultsValue]
        ``complete``, ``policy_names``, ``benchmark_keys`` (the selected keys),
        ``skipped_benchmark_keys``, and ``benchmarks``: one entry per benchmark with at least
        one finished run, in run order. An entry holds the benchmark data, the preparation, the
        per-run ``policy_totals``, and every finished run with its stream, its A-space designs,
        its witness search, and the outcome of each policy.

    Notes
    -----
    Each ``policy_totals`` list has ``n_runs`` entries. An unfinished run is ``None``, which the
    writer marks as unavailable, so an interrupted study never reads as zero valid designs. A
    stream is the plain form of :class:`~benchmark_streams.RngStreamIdentity`: ``benchmark_key``,
    ``run``, ``purpose``, and ``seed``. The document holds no solver output, evaluator object,
    figure, path, or function; the returned records keep them.
    """
    n_runs = settings["n_runs"]
    benchmark_keys = settings["benchmark_keys"]
    maximum_optimizations = settings["maximum_optimizations"]
    mode_b_maximum_optimizations = settings["mode_b_maximum_optimizations"]
    mode_b_maximum_closest_evaluated = settings["mode_b_maximum_closest_evaluated"]
    solver = settings["solver"]
    document_settings: dict[str, RunResultsValue] = {
        "benchmark_keys": None if benchmark_keys is None else list(benchmark_keys),
        "n_runs": n_runs,
        "n_points_per_run": settings["n_points_per_run"],
        "seed": settings["seed"],
        "max_iterations": settings["max_iterations"],
        "max_evaluations": settings["max_evaluations"],
        "n_witness_samples": settings["n_witness_samples"],
        "n_preparation_starts": settings["n_preparation_starts"],
        "n_prepared_designs": settings["n_prepared_designs"],
        # None means unlimited here, so the file writes it as infinity, not as unavailable.
        "maximum_optimizations": (
            math.inf if maximum_optimizations is None else maximum_optimizations
        ),
        "mode_b_maximum_optimizations": (
            math.inf if mode_b_maximum_optimizations is None else mode_b_maximum_optimizations
        ),
        "mode_b_maximum_closest_evaluated": (
            math.inf
            if mode_b_maximum_closest_evaluated is None
            else mode_b_maximum_closest_evaluated
        ),
        "witness_batch_size": WITNESS_BATCH_SIZE,
        "solver": str(getattr(solver, "__qualname__", type(solver).__qualname__)),
        "stopping_rules": {
            "preparation": {"tolerance": DEFAULT_TOLERANCE, "objective_limit": -math.inf},
            "Old": {"tolerance": DEFAULT_TOLERANCE, "objective_limit": OLD_OBJECTIVE_LIMIT},
            "ModeA": {"tolerance": REUSE_TOLERANCE, "objective_limit": -math.inf},
            "ModeB": {"tolerance": REUSE_TOLERANCE, "objective_limit": -math.inf},
        },
    }

    records = [*finished, *(() if in_progress is None else (in_progress,))]
    benchmarks: list[RunResultsValue] = []
    for record in records:
        if not record.runs:
            continue
        preparation = record.preparation
        # An unfinished run has no count; None keeps it apart from a count of zero.
        padding: list[RunResultsValue] = [None] * (n_runs - len(record.runs))
        policy_totals: dict[str, RunResultsValue] = {}
        for policy in POLICY_NAMES:
            totals = record.policy_totals(policy)
            policy_totals[policy] = {
                "valid_count": [*totals.valid_count.tolist(), *padding],
                "valid_evaluations": [*totals.valid_evaluations.tolist(), *padding],
                "failed_search_count": [*totals.failed_search_count.tolist(), *padding],
                "failed_search_evaluations": [
                    *totals.failed_search_evaluations.tolist(),
                    *padding,
                ],
                "false_negative_count": [*totals.false_negative_count.tolist(), *padding],
            }
        runs: list[RunResultsValue] = []
        for run in record.runs:
            witnesses = run.witness_search.witnesses
            runs.append(
                {
                    "run": run.run,
                    "elapsed_seconds": run.elapsed_seconds,
                    "stream": asdict(run.stream),
                    "a_space_samples": run.a_space_samples.tolist(),
                    "witness_search": {
                        "witness_found": run.witness_search.witness_found.tolist(),
                        "number_of_evaluations": (
                            run.witness_search.number_of_evaluations.tolist()
                        ),
                        "witness_designs": [
                            None if witness is None else witness.design.tolist()
                            for witness in witnesses
                        ],
                        "witness_performance_deficits": [
                            None if witness is None else witness.performance_deficit.tolist()
                            for witness in witnesses
                        ],
                        "witness_physical_feasibility_deficits": [
                            None
                            if witness is None
                            else witness.physical_feasibility_deficit.tolist()
                            for witness in witnesses
                        ],
                    },
                    "policies": {
                        item.policy: {
                            "valid": item.valid.tolist(),
                            "number_of_evaluations": item.number_of_evaluations.tolist(),
                            "false_negative_samples": item.false_negative_samples.tolist(),
                            "termination": list(item.evaluation_metadata.termination),
                            "attempted_refinements": (
                                item.evaluation_metadata.attempted_refinements.tolist()
                            ),
                            "performance_deficit": item.performance_deficit.tolist(),
                            "physical_feasibility_deficit": (
                                item.physical_feasibility_deficit.tolist()
                            ),
                        }
                        for item in run.policies
                    },
                }
            )
        benchmarks.append(
            {
                "benchmark_key": record.benchmark_key,
                "display_name": record.display_name,
                "a_space_mask": record.a_space_mask.tolist(),
                "design_space": {
                    "lower": record.design_space_lower.tolist(),
                    "upper": record.design_space_upper.tolist(),
                },
                "performance_limits": {
                    "lower": record.performance_lower.tolist(),
                    "upper": record.performance_upper.tolist(),
                },
                "n_runs": n_runs,
                "completed_runs": len(record.runs),
                "elapsed_seconds": record.elapsed_seconds,
                "preparation": {
                    "stream": asdict(preparation.stream),
                    "n_starts": int(preparation.starts.shape[0]),
                    "target": "all" if preparation.target is None else preparation.target,
                    "n_solved": preparation.n_solved,
                    "number_of_evaluations": preparation.number_of_evaluations,
                    "elapsed_seconds": preparation.elapsed_seconds,
                    "starts": preparation.starts.tolist(),
                    "prepared_designs": preparation.prepared_designs.tolist(),
                    "solves": [
                        None
                        if solve is None
                        else {
                            "stop_reason": solve.stop_reason,
                            "number_of_evaluations": solve.number_of_evaluations,
                        }
                        for solve in preparation.solves
                    ],
                },
                "policy_totals": policy_totals,
                "runs": runs,
            }
        )
    document_results: dict[str, RunResultsValue] = {
        "complete": complete,
        "policy_names": list(POLICY_NAMES),
        "benchmark_keys": list(selected),
        "skipped_benchmark_keys": list(skipped),
        "benchmarks": benchmarks,
    }
    return document_settings, document_results


def run_compensation_sweep(
    *,
    benchmark_keys: Sequence[str] | None = DEFAULT_BENCHMARK_KEYS,
    n_runs: int = 10,
    n_points_per_run: int = 100,
    seed: int = 13,
    n_preparation_starts: int | None = None,
    n_prepared_designs: int | Literal["all"] | None = None,
    max_iterations: int = 1000,
    max_evaluations: int = 3000,
    maximum_optimizations: int | None = None,
    mode_b_maximum_optimizations: int | None = 3,
    mode_b_maximum_closest_evaluated: int | None = None,
    n_witness_samples: int = 1_000_000,
    solver: StudySolver = slsqp_solver,
    progress: Callable[[str, str, int], None] | None = None,
    executor: Executor | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> CompensationStudy:
    """Compare the policies Old, ModeA, and ModeB on each selected benchmark.

    For each selected benchmark, the function runs one preparation, then ``n_runs`` runs. Each
    run draws ``n_points_per_run`` Latin hypercube A-space designs, runs the independent check,
    and evaluates the same designs with the three policies. After the runs of a benchmark, the
    function prints its summary table and draws its figure. At the end it prints
    ``Elapsed time: <t> s.``. The module docstring explains the policies, the stopping rules,
    and the counts.

    The defaults run the full study, which is very long.
    ``run_compensation_sweep(**FAST_FIRST_RUN)`` runs the reduced study of
    :data:`FAST_FIRST_RUN`.

    Parameters
    ----------
    benchmark_keys : sequence of str or None, default=DEFAULT_BENCHMARK_KEYS
        Keys of :data:`~designoptpy.point.benchmarks.BENCHMARK_REGISTRY` in run order;
        nonempty, without a repeated key. ``None`` selects every registry key in sorted order.
        A key without an A-space or a B-space variable is skipped with a printed line.
    n_runs : int, default=10
        Positive number of runs per benchmark.
    n_points_per_run : int, default=100
        Positive number of Latin hypercube A-space designs per run.
    seed : int, default=13
        Base of every stream identity, an integer in ``[0, 2**32)``.
    n_preparation_starts : int or None, default=None
        Nonnegative number of Latin hypercube preparation starts. ``None`` uses
        ``PREPARATION_STARTS_PER_VARIABLE`` (10) per design variable. Zero prepares no design.
    n_prepared_designs : int, "all", or None, default=None
        Positive number of prepared designs after which the preparation stops. ``None`` uses one
        per design variable. ``"all"`` solves every start.
    max_iterations : int, default=1000
        Positive iteration limit of each solve (SLSQP ``maxiter``).
    max_evaluations : int, default=3000
        Positive limit on the evaluation requests of each solve.
    maximum_optimizations : int or None, default=None
        Nonnegative refinement cap of Old and ModeA per A-space design. Zero evaluates the
        starts only. ``None`` refines every start until a valid design appears.
    mode_b_maximum_optimizations : int or None, default=3
        Nonnegative refinement cap of ModeB per A-space design. ``None`` refines every start.
    mode_b_maximum_closest_evaluated : int or None, default=None
        Nonnegative number of stored designs that ModeB reuses as starts. ``None`` reuses every
        stored design.
    n_witness_samples : int, default=1_000_000
        Nonnegative witness-search budget of B-space rows per A-space design. Zero turns the
        independent check off, so no witnessed false negative can appear.
    solver : StudySolver, default=slsqp_solver
        Point solver of every solve of the preparation and of the policies.
    progress : callable, optional
        Called as ``progress(benchmark_key, stage, count)`` immediately before the work of each
        stage: ``"preparation"`` with ``count`` = the number of preparation starts, then for
        each run ``"witness-search"``, ``"Old"``, ``"ModeA"``, and ``"ModeB"`` with ``count`` =
        the one-based run number. The callback runs synchronously; its exception stops the
        study and propagates. With an ``executor``, it runs in this process after the result
        of a unit arrives, in the same sequence as without one. Omitted reports no progress.
    executor : concurrent.futures.Executor, optional
        Runs each preparation and each run as an independent task. ``None`` (default) runs them
        one after another in this process. The searches are many small Python-level calls that
        hold the interpreter lock, so a :class:`~concurrent.futures.ProcessPoolExecutor` is the
        useful choice; a supplied ``solver`` must then be picklable. The total work does not
        fall. The workers must not print, because a recorded run keeps only the console of
        this process.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new run folder ``<results_folder>/<run name>/<timestamp>``, where the run
        name is ``benchmarking_solution_compensation_spaces_run_compensation_sweep``. A
        relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, the figure of each benchmark as
        ``<key>-ModelEvaluations.png`` and ``.pdf``, and ``Results.json``, the settings and
        every finished run, replaced after each finished run and complete at the end.
        ``None`` writes no file.
    show_figures : bool, default=True
        Show the figures after the run folder closes and wait until the user closes their
        windows (without ``keep_figures``). The default study shows 23 figures, one per
        benchmark. With ``False`` and without ``keep_figures``, each saved figure closes at
        once.
    keep_figures : bool, default=False
        Keep the figures open after the call and return them. With ``show_figures``, the
        windows open without waiting.

    Returns
    -------
    CompensationStudy
        The settings after the defaults, the run folder, the wall time, one result per
        benchmark that ran, the skipped keys, and the kept figures.

    Raises
    ------
    TypeError
        If a count, a limit, or ``seed`` is not an integer (a Boolean or a float is not one),
        ``benchmark_keys`` is one ``str``, ``solver`` is not callable, or ``show_figures`` or
        ``keep_figures`` is not a Boolean.
    ValueError
        If a count, a limit, or ``seed`` is outside its domain, ``n_prepared_designs`` is
        another text than ``"all"``, or ``benchmark_keys`` is empty or repeats a key.
    KeyError
        If a selected key is not in the registry.

    Notes
    -----
    Every input check, also the key lookup, runs before the run folder exists and before any
    model work, so an invalid request writes no file.

    With a run folder, the call replaces ``Results.json`` after each finished run (the
    checkpoint) with ``results.complete`` false; an unfinished run has ``None`` (unavailable) in
    the ``policy_totals`` lists. After the ``Elapsed time`` line, it writes the complete file
    with ``results.complete`` true. Tradeoff: each checkpoint rewrites the whole document, so the
    write work grows with the square of the finished runs. It buys one file that is always
    complete up to the last finished run.

    A failed call returns no figure. When the work, a save, or the show step fails, the call
    closes every figure that it created and re-raises the exception.

    With windows or ``keep_figures``, the figure of each benchmark stays open until the show
    step, so the default study holds 23 figures at once. Matplotlib warns ("More than 20
    figures have been opened") when it creates a pyplot figure while
    ``figure.max_open_warning`` figures (20 by default) are open, because figures that are
    never closed waste memory. The study keeps its figures open on purpose. It therefore draws
    each figure with this limit set to the number of figures that were open before the call
    plus one per benchmark that runs. Unless other code opens figures during the call, the
    open figures stay below this limit, so the warning does not report the study figures.
    After each draw, the setting of the caller applies again.

    The results do not depend on the executor or on the other selected benchmarks: every
    stream comes from its identity, and every unit builds its own evaluators.

    Tradeoff: smaller refinement caps, fewer reused stored designs, a smaller witness budget,
    and lower solver limits reduce the work. They can also change the counts and the costs, and
    a smaller witness budget can hide witnessed false negatives.
    """
    started = time.perf_counter()
    n_runs = validate_integer(n_runs, "n_runs", minimum=1)
    n_points_per_run = validate_integer(n_points_per_run, "n_points_per_run", minimum=1)
    max_iterations = validate_integer(max_iterations, "max_iterations", minimum=1)
    max_evaluations = validate_integer(max_evaluations, "max_evaluations", minimum=1)
    seed = validate_integer(seed, "seed", minimum=0)
    if seed >= 2**32:
        raise ValueError("seed must be below 2**32.")
    if n_preparation_starts is not None:
        n_preparation_starts = validate_integer(
            n_preparation_starts, "n_preparation_starts", minimum=0
        )
    if maximum_optimizations is not None:
        maximum_optimizations = validate_integer(
            maximum_optimizations, "maximum_optimizations", minimum=0
        )
    if mode_b_maximum_optimizations is not None:
        mode_b_maximum_optimizations = validate_integer(
            mode_b_maximum_optimizations, "mode_b_maximum_optimizations", minimum=0
        )
    if mode_b_maximum_closest_evaluated is not None:
        mode_b_maximum_closest_evaluated = validate_integer(
            mode_b_maximum_closest_evaluated, "mode_b_maximum_closest_evaluated", minimum=0
        )
    n_witness_samples = validate_integer(n_witness_samples, "n_witness_samples", minimum=0)
    if isinstance(n_prepared_designs, str):
        if n_prepared_designs != "all":
            raise ValueError('n_prepared_designs must be a positive integer, "all", or None.')
    elif n_prepared_designs is not None:
        n_prepared_designs = validate_integer(n_prepared_designs, "n_prepared_designs", minimum=1)
    if not callable(solver):
        raise TypeError("solver must be callable.")
    if isinstance(benchmark_keys, str):
        raise TypeError("benchmark_keys must be a sequence of keys, not one key.")
    if benchmark_keys is None:
        keys = tuple(sorted(BENCHMARK_REGISTRY))
    else:
        keys = tuple(benchmark_keys)
        if not keys:
            raise ValueError(
                "benchmark_keys must name at least one benchmark; None selects every benchmark."
            )
        if len(set(keys)) != len(keys):
            raise ValueError("benchmark_keys must not repeat a key.")
    for name, flag in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a Boolean.")
    # Look every benchmark up first, so an unknown key raises before the run folder exists and
    # before any work starts. A benchmark without an A-space or a B-space variable has nothing
    # to compensate, so it is skipped.
    selected: list[str] = []
    skipped: list[str] = []
    for key in keys:
        mask = np.asarray(BENCHMARK_REGISTRY[key].compensation_is_a_space, dtype=bool)
        (selected if np.any(mask) and not np.all(mask) else skipped).append(key)

    study_settings = _StudySettings(
        n_runs=n_runs,
        n_points_per_run=n_points_per_run,
        seed=seed,
        n_preparation_starts=n_preparation_starts,
        n_prepared_designs=n_prepared_designs,
        max_iterations=max_iterations,
        max_evaluations=max_evaluations,
        maximum_optimizations=maximum_optimizations,
        mode_b_maximum_optimizations=mode_b_maximum_optimizations,
        mode_b_maximum_closest_evaluated=mode_b_maximum_closest_evaluated,
        n_witness_samples=n_witness_samples,
        solver=solver,
    )
    settings: CompensationSweepSettings = {
        "benchmark_keys": None if benchmark_keys is None else keys,
        "n_runs": n_runs,
        "n_points_per_run": n_points_per_run,
        "seed": seed,
        "n_preparation_starts": n_preparation_starts,
        "n_prepared_designs": n_prepared_designs,
        "max_iterations": max_iterations,
        "max_evaluations": max_evaluations,
        "maximum_optimizations": maximum_optimizations,
        "mode_b_maximum_optimizations": mode_b_maximum_optimizations,
        "mode_b_maximum_closest_evaluated": mode_b_maximum_closest_evaluated,
        "n_witness_samples": n_witness_samples,
        "solver": solver,
    }
    # Matplotlib loads only in the calling process, so the executor workers stay light.
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.figures import save_print_figure

    # A figure is used only when a file, a window, or the returned record holds it.
    figures_used = results_folder is not None or show_figures or keep_figures
    # Matplotlib warns when it creates a pyplot figure while figure.max_open_warning figures
    # are open. The study keeps one figure per benchmark open on purpose, so its draws use a
    # limit that stays above the open figures and the study figures (see the Notes).
    max_open_figures = len(plt.get_fignums()) + len(selected)
    figures: list[Figure] = []
    benchmarks: list[CompensationBenchmarkResult] = []
    try:
        # Interactive mode (plt.ion()) would display each figure when it is created, also with
        # show_figures=False. plt.ioff() turns it off for the call and restores it on exit.
        with (
            plt.ioff(),
            (
                nullcontext()
                if results_folder is None
                else RunArchive(_RUN_NAME, results_folder=Path(results_folder))
            ) as archive,
        ):
            run_folder = None if archive is None else archive.path
            if run_folder is not None:
                print(f"Run folder: {run_folder}", flush=True)
            for key in skipped:
                print(f"Skipped {key}: it has no A-space or no B-space variable.", flush=True)

            def finish_benchmark(
                key: str, preparation: PreparationResult, runs: Sequence[CompensationRunResult]
            ) -> None:
                """Print the summary of one benchmark, then draw and save its figure.

                Parameters
                ----------
                key : str
                    Benchmark key.
                preparation : PreparationResult
                    Preparation of the benchmark.
                runs : sequence of CompensationRunResult
                    Finished runs, in run order.

                Returns
                -------
                None
                    The result is appended to the benchmark list. A figure that is shown
                    or kept is appended to the figure list of the call; a figure that is
                    only saved is closed at once.
                """
                result = _benchmark_result(key, preparation, runs)
                benchmarks.append(result)
                print_compensation_summary((result,))
                if figures_used:
                    with plt.rc_context({"figure.max_open_warning": max_open_figures}):
                        figure = plot_policy_evaluations(result)
                    # The list holds the figure while it is saved, so a failed save closes it.
                    figures.append(figure)
                    if run_folder is not None:
                        save_print_figure(
                            figure,
                            run_folder / f"{key}-ModelEvaluations",
                            size=_FIGURE_SIZE_CM,
                            print_format=_FIGURE_FORMATS,
                        )
                    if not (show_figures or keep_figures):
                        # A figure that is only saved is closed at once, so a long study
                        # without windows holds at most one figure.
                        figures.pop()
                        plt.close(figure)

            def write_checkpoint(
                key: str, preparation: PreparationResult, runs: Sequence[CompensationRunResult]
            ) -> None:
                """Replace ``Results.json`` with the study so far, after one finished run.

                Parameters
                ----------
                key : str
                    Key of the benchmark that is running.
                preparation : PreparationResult
                    Preparation of that benchmark.
                runs : sequence of CompensationRunResult
                    Its finished runs, in run order.

                Returns
                -------
                None
                    Without a run folder, the function writes nothing.
                """
                if run_folder is None:
                    return
                document_settings, document_results = _study_document(
                    settings,
                    selected,
                    skipped,
                    benchmarks,
                    _benchmark_result(key, preparation, runs),
                    complete=False,
                )
                write_run_results(
                    run_folder,
                    run_name=_RUN_NAME,
                    elapsed_seconds=time.perf_counter() - started,
                    settings=document_settings,
                    results=document_results,
                )

            n_starts = {
                key: _preparation_start_count(
                    study_settings, BENCHMARK_REGISTRY[key].design_space_lower_bound.size
                )
                for key in selected
            }
            if executor is None:
                for key in selected:
                    if progress is not None:
                        progress(key, "preparation", n_starts[key])
                    preparation = _prepare_benchmark(key, study_settings)
                    runs: list[CompensationRunResult] = []
                    for run in range(1, n_runs + 1):
                        stage_started = (
                            None
                            if progress is None
                            else functools.partial(_report_stage, progress, key, run)
                        )
                        runs.append(
                            _run_repetition(
                                key,
                                run,
                                preparation.prepared_designs,
                                study_settings,
                                stage_started,
                            )
                        )
                        write_checkpoint(key, preparation, runs)
                    finish_benchmark(key, preparation, runs)
            else:
                # Submit every preparation first. When a preparation arrives, in benchmark
                # order, submit the runs of its benchmark. Report and collect in the serial
                # order afterwards, so the console and the progress sequence do not depend on
                # the executor.
                submitted: list[Future[PreparationResult] | Future[CompensationRunResult]] = []
                try:
                    preparation_futures = [
                        executor.submit(_prepare_benchmark, key, study_settings) for key in selected
                    ]
                    submitted.extend(preparation_futures)
                    pending: list[
                        tuple[str, PreparationResult, list[Future[CompensationRunResult]]]
                    ] = []
                    for key, preparation_future in zip(selected, preparation_futures, strict=True):
                        preparation = preparation_future.result()
                        run_futures = [
                            executor.submit(
                                _run_repetition,
                                key,
                                run,
                                preparation.prepared_designs,
                                study_settings,
                            )
                            for run in range(1, n_runs + 1)
                        ]
                        submitted.extend(run_futures)
                        pending.append((key, preparation, run_futures))
                    for key, preparation, run_futures in pending:
                        if progress is not None:
                            progress(key, "preparation", n_starts[key])
                        runs = []
                        for run, run_future in enumerate(run_futures, start=1):
                            runs.append(run_future.result())
                            if progress is not None:
                                for stage in ("witness-search", *POLICY_NAMES):
                                    progress(key, stage, run)
                            write_checkpoint(key, preparation, runs)
                        finish_benchmark(key, preparation, runs)
                except BaseException:
                    # Stop the tasks that did not start; the executor belongs to the caller.
                    for future in submitted:
                        future.cancel()
                    raise
            elapsed = time.perf_counter() - started
            print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
            if run_folder is not None:
                # The complete document replaces the last checkpoint as the last file.
                document_settings, document_results = _study_document(
                    settings, selected, skipped, benchmarks, None, complete=True
                )
                write_run_results(
                    run_folder,
                    run_name=_RUN_NAME,
                    elapsed_seconds=elapsed,
                    settings=document_settings,
                    results=document_results,
                )
        # Show the figures after the run folder closes. While it is open, the run folder
        # captures the console output of the whole process.
        if show_figures and figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
    except BaseException:
        # A failed call returns no figure, so the figures that it created do not stay open.
        # This also holds for a failed show.
        for figure in figures:
            plt.close(figure)
        raise

    if not keep_figures:
        for figure in figures:
            plt.close(figure)
    return CompensationStudy(
        settings=settings,
        run_folder=run_folder,
        elapsed_seconds=elapsed,
        benchmarks=tuple(benchmarks),
        skipped_benchmark_keys=tuple(skipped),
        figures=tuple(figures) if keep_figures else (),
    )


def print_compensation_summary(results: Sequence[CompensationBenchmarkResult]) -> None:
    """Print the summary block of each benchmark: costs, the policy table, and statistics.

    The function prints from the records only; it evaluates nothing. Each block holds:

    - the display name and key, the preparation line, and the independent-check line;
    - a legend and the sentence that a failed search is inconclusive;
    - the policy table in chunks of run columns. Each cell is
      ``valid|failedSearch counts : validRows|failedRows`` and ends with ``*`` when the run has
      a witnessed false negative of that policy;
    - the mean and the sample standard deviation over the runs of the valid-search and the
      failed-search rows of each policy;
    - the witnessed false negatives (zero-based sample rows), or a line that none was observed;
    - the run time (the work time of the benchmark).

    Parameters
    ----------
    results : sequence of CompensationBenchmarkResult
        Benchmark results, for example ``study.benchmarks``.

    Returns
    -------
    None
        No return value. The function prints with ``flush=True``.

    Notes
    -----
    The preparation and the witness-search costs have their own lines, so the policy cells hold
    only the policy rows. A table line holds at most 160 characters, so long studies print
    several chunks of runs. The sample standard deviation (``ddof=1``) of one run is undefined
    and prints as ``n/a``.
    """
    for result in results:
        preparation = result.preparation
        n_designs = sum(run.a_space_samples.shape[0] for run in result.runs)
        witnesses = sum(run.witness_search.witness_count for run in result.runs)
        witness_rows = sum(run.witness_search.total_evaluations for run in result.runs)
        lines = [
            "",
            f"{result.display_name} ({result.benchmark_key})",
            f"Preparation: {preparation.prepared_designs.shape[0]} valid designs from "
            f"{preparation.n_solved} of {preparation.starts.shape[0]} starts "
            f"({preparation.number_of_evaluations} evaluations).",
            f"Independent check: {witnesses} of {n_designs} A-space designs have a witness "
            f"({witness_rows} evaluations).",
            "Legend: each cell = valid|failedSearch counts : validRows|failedRows; "
            "* = witnessed false negative.",
            "A failed search is inconclusive; a negative independent check does not prove that "
            "no valid design exists.",
        ]
        totals = [result.policy_totals(name) for name in POLICY_NAMES]
        run_labels = [f"Run {run.run}" for run in result.runs]
        cells = [
            [
                f"{policy.valid_count}|{policy.failed_search_count} : "
                f"{policy.valid_evaluations}|{policy.failed_search_evaluations}"
                + ("*" if policy.false_negative_count > 0 else "")
                for policy in (
                    next(item for item in run.policies if item.policy == name)
                    for run in result.runs
                )
            ]
            for name in POLICY_NAMES
        ]
        label_width = max([*(len(name) for name in POLICY_NAMES), len("Policy")])
        # A list keeps max() valid for a result without runs: it then holds only the 6.
        cell_width = max(
            [
                *(len(label) for label in run_labels),
                *(len(cell) for row in cells for cell in row),
                6,
            ]
        )
        runs_per_chunk = max(1, (_SUMMARY_LINE_WIDTH - label_width - 1 + 3) // (cell_width + 3))
        for first in range(0, len(run_labels), runs_per_chunk):
            chunk = range(first, min(first + runs_per_chunk, len(run_labels)))
            dashes = "-" * (label_width + len(chunk) * (cell_width + 3) + 1)
            lines.extend(("", f"Runs {chunk[0] + 1}-{chunk[-1] + 1}", dashes))
            lines.append(
                f"{'Policy':<{label_width}}"
                + "".join(f" | {run_labels[index]:<{cell_width}}" for index in chunk)
            )
            lines.append(dashes)
            for name, row in zip(POLICY_NAMES, cells, strict=True):
                lines.append(
                    f"{name:<{label_width}}"
                    + "".join(f" | {row[index]:<{cell_width}}" for index in chunk)
                )
        lines.extend(("", "Evaluation statistics (evaluated design rows per run):"))
        for policy_totals in totals:
            statistics = []
            for values in (
                policy_totals.valid_evaluations,
                policy_totals.failed_search_evaluations,
            ):
                mean = f"{np.mean(values):.1f}" if values.size else "n/a"
                spread = f"{np.std(values, ddof=1):.1f}" if values.size > 1 else "n/a"
                statistics.append(f"{mean} +/- {spread}")
            lines.append(
                f"  {policy_totals.policy:<8s} valid designs {statistics[0]} | "
                f"failed searches {statistics[1]}"
            )
        false_negatives = [
            f"  - {item.policy} / Run {run.run}: {item.false_negative_count} witnessed false "
            f"negatives at sample rows [{', '.join(map(str, item.false_negative_samples))}]"
            for name in POLICY_NAMES
            for run in result.runs
            for item in run.policies
            if item.policy == name and item.false_negative_count > 0
        ]
        if false_negatives:
            lines.append("Witnessed false negatives (zero-based sample rows):")
            lines.extend(false_negatives)
        else:
            lines.append("No witnessed false negatives were observed.")
        lines.append(f"Run time: {result.elapsed_seconds:.1f} s.")
        print("\n".join(lines), flush=True)


def plot_policy_evaluations(result: CompensationBenchmarkResult) -> Figure:
    """Draw the model evaluations of each policy per run in two stacked panels.

    The top panel (axes ``gid`` ``"valid"``, title ``Searches that found a valid design``)
    shows the ``valid_evaluations`` of each run. The bottom panel (``gid`` ``"failed"``, title
    ``Failed searches``) shows the ``failed_search_evaluations``. Each panel has one line per
    policy over the run numbers, with the ``gid`` ``"<panel>-<policy>"``, for example
    ``"valid-ModeB"``. The figure title is the display name of the benchmark.

    Parameters
    ----------
    result : CompensationBenchmarkResult
        Benchmark result with at least one finished run.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. It is a pyplot figure: pyplot keeps it registered until
        ``matplotlib.pyplot.close(figure)``.

    Raises
    ------
    ValueError
        If the result has no finished run.

    Notes
    -----
    The policies have no good or bad meaning, so they use the item colors (blue, cyan, and
    yellow). The line styles of the item colors (solid, dashed, and dash-dotted) are the second
    cue, so the lines stay apart in grayscale print, and the marker shapes (cross, circle, and
    diamond) are the third. The light cyan and yellow markers have a darker outline. The y label
    says "Model evaluations", because the values count model rows. When drawing fails, the
    function closes the figure and raises the error again.
    """
    if not result.runs:
        raise ValueError("the benchmark result has no finished run to plot.")
    import matplotlib.pyplot as plt

    from designoptpy.core.plotting.style import (
        ITEM_LINESTYLES,
        darker_color,
        figure_style,
        is_light_color,
        item_color,
    )

    n_runs = len(result.runs)
    runs = np.arange(1, n_runs + 1)
    totals = [result.policy_totals(name) for name in POLICY_NAMES]
    values = {
        "valid": [policy.valid_evaluations for policy in totals],
        "failed": [policy.failed_search_evaluations for policy in totals],
    }
    figure: Figure | None = None
    try:
        with plt.rc_context(figure_style()):
            figure, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
            for panel, (gid, title) in zip(axes, _PANELS, strict=True):
                panel.set_gid(gid)
                for index, (name, policy_values) in enumerate(
                    zip(POLICY_NAMES, values[gid], strict=True)
                ):
                    color = item_color(index)
                    panel.plot(
                        runs,
                        policy_values,
                        linestyle=ITEM_LINESTYLES[index],
                        linewidth=1.5,
                        marker=("x", "o", "D")[index],
                        markersize=7,
                        color=color,
                        markeredgecolor=darker_color(color, 0.6)
                        if is_light_color(color)
                        else color,
                        label=name,
                        gid=f"{gid}-{name}",
                    )
                panel.grid(True)
                panel.set_xlim(0.5, n_runs + 0.5)
                panel.set_xticks(range(1, n_runs + 1))
                panel.set_ylabel("Model evaluations")
                panel.set_title(title)
                panel.legend(loc="best")
            axes[-1].set_xlabel("Run number")
            figure.suptitle(result.display_name)
    except BaseException:
        if figure is not None:
            plt.close(figure)
        raise
    return figure


if __name__ == "__main__":

    def print_compensation_progress(key: str, stage: str, count: int) -> None:
        """Print the benchmark, the stage, and its count before the work of that stage.

        Parameters
        ----------
        key : str
            Selected benchmark key.
        stage : str
            ``"preparation"``, ``"witness-search"``, or a policy name.
        count : int
            Number of preparation starts, or the one-based run number.

        Returns
        -------
        None
            No return value.
        """
        print(f"Starting {key}: {stage}, count {count}", flush=True)

    parser = argparse.ArgumentParser(
        description=(
            "Run the compensation study and record it below RESULTS in the current folder."
        )
    )
    parser.add_argument(
        "--fast-first-run",
        action="store_true",
        help="run the reduced settings of FAST_FIRST_RUN instead of the full study",
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    settings: CompensationSweepSettings = FAST_FIRST_RUN if arguments.fast_first_run else {}
    # The study prints its summaries; a recorded run keeps them in the console log.
    run_compensation_sweep(
        **settings,
        progress=print_compensation_progress,
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
