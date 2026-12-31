# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Solve the feedback equations of coupled disciplines at fixed designs.

A multidisciplinary analysis seeks a fixed point: the outputs passed around each
feedback loop must equal the responses calculated from those same inputs. A sweep
updates each discipline in the loop once. Block Gauss-Seidel immediately passes an
update to the next discipline. Block Jacobi gives every discipline the same starting
values. Relaxation blends each new response with the previous value. Adaptive
relaxation uses Aitken's estimate from two consecutive update vectors.

Newton solves the linearized equations for the feedback variables. Broyden
updates an approximate Jacobian from successive residual differences.
Anderson acceleration fits a combination of recent fixed-point updates.
These three methods use simultaneous inputs. See :mod:`designoptpy.mdo.iteration`
for the update formulas and their failure modes.

A small update can result from strong damping alone. The stopping test therefore
checks every equation at the same candidate, including equations that used earlier
values in a sequential sweep. For deterministic, independent design rows, a checked
response can supply the next update when its inputs are unchanged.

No iteration guarantees convergence. A failed iteration does not exclude a
solution. The initial values can select a branch when several equilibria exist.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_output_group,
)
from designoptpy.core.validation import validate_integer
from designoptpy.mdo.iteration import _Iteration, _jacobians
from designoptpy.mdo.problem import Discipline, Group, Output, Problem, initial_values
from designoptpy.mdo.states import _LocalEquations


@dataclass(frozen=True, slots=True)
class AnalysisOptions:
    """Choose a feedback iteration and its stopping test.

    Attributes
    ----------
    method : {"gauss-seidel", "jacobi", "newton", "broyden", "anderson"}
        Gauss-Seidel uses declaration order. The other methods freeze inputs
        within each feedback group before computing a simultaneous response.
    tolerance : float
        Maximum absolute equation residual divided by its declared output scale.
        Finite and nonnegative. Zero requires exact agreement.
    max_sweeps : int
        Positive sweep limit per feedback group and design row.
    relaxation : float
        Step fraction in (0, 1]. For adaptive relaxation this is the initial weight.
    adaptive_relaxation : bool
        Apply vector Aitken relaxation to each complete Gauss-Seidel or Jacobi
        sweep. New weight estimates are clipped to [1e-4, 1].
    differentiation : {"finite-difference", "analytical"}
        Newton uses forward probes or declared discipline Jacobians. The
        analytical option needs a Jacobian for each discipline in a cycle.
    difference_step : float
        Positive finite Newton probe size relative to feedback magnitude
        or declared output scale, whichever is larger.
    anderson_depth : int
        Positive maximum number of update differences in the least-squares fit.
    workers : int
        Positive thread limit. One runs serially. Larger values require
        thread-safe callbacks and can reduce elapsed time for expensive models.
        Independent explicit responses can run together. Sequential updates,
        local equation solves and surrogate substitutions stay serial.

    Raises
    ------
    TypeError, ValueError
        A control has the wrong type or lies outside its domain.
    """

    method: Literal["gauss-seidel", "jacobi", "newton", "broyden", "anderson"] = "gauss-seidel"
    tolerance: float = 1e-10
    max_sweeps: int = 100
    relaxation: float = 1.0
    adaptive_relaxation: bool = False
    differentiation: Literal["finite-difference", "analytical"] = "finite-difference"
    difference_step: float = 1e-6
    anderson_depth: int = 5
    workers: int = 1

    def __post_init__(self) -> None:
        """Check the update method and numeric controls before evaluating a model."""
        methods = ("gauss-seidel", "jacobi", "newton", "broyden", "anderson")
        if not isinstance(self.method, str) or self.method not in methods:
            raise ValueError(f"Unknown feedback method. Choose from {methods}.")
        if not isinstance(self.adaptive_relaxation, bool):
            raise TypeError("adaptive_relaxation must be a boolean.")
        if self.adaptive_relaxation and self.method not in ("gauss-seidel", "jacobi"):
            raise ValueError("Adaptive relaxation requires Gauss-Seidel or Jacobi.")
        if not isinstance(self.differentiation, str) or self.differentiation not in (
            "finite-difference",
            "analytical",
        ):
            raise ValueError("Choose finite-difference or analytical differentiation.")
        if self.differentiation == "analytical" and self.method != "newton":
            raise ValueError("Only Newton uses analytical feedback Jacobians.")
        for field in ("anderson_depth", "workers"):
            object.__setattr__(
                self, field, validate_integer(getattr(self, field), field, minimum=1)
            )
        object.__setattr__(
            self, "max_sweeps", validate_integer(self.max_sweeps, "max_sweeps", minimum=1)
        )
        for name, value in (
            ("tolerance", self.tolerance),
            ("relaxation", self.relaxation),
            ("difference_step", self.difference_step),
        ):
            if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{name} must be a real scalar.")
            object.__setattr__(self, name, float(value))
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative.")
        if not 0 < self.relaxation <= 1:
            raise ValueError("relaxation must be in (0, 1].")
        if not np.isfinite(self.difference_step) or self.difference_step <= 0:
            raise ValueError("difference_step must be finite and positive.")


@dataclass(frozen=True, slots=True)
class HistoryOptions:
    """Select records for inspection without changing numerical decisions or counts.

    Attributes
    ----------
    history_stride : int
        Keep the first, the last and every such record. Positive.
    history_limit : int or None
        Keep at most this many recent selected records per history. Zero omits all.
    retain_sweeps : bool
        Keep feedback records in each analysis.
    retain_evaluations : bool
        Keep evaluation records during optimization.

    Raises
    ------
    TypeError, ValueError
        A setting has the wrong type or an invalid count.
    """

    history_stride: int = 1
    history_limit: int | None = None
    retain_sweeps: bool = True
    retain_evaluations: bool = True

    def __post_init__(self) -> None:
        """Check the history controls."""
        object.__setattr__(
            self,
            "history_stride",
            validate_integer(self.history_stride, "history_stride", minimum=1),
        )
        if self.history_limit is not None:
            object.__setattr__(
                self,
                "history_limit",
                validate_integer(self.history_limit, "history_limit", minimum=0),
            )
        if not isinstance(self.retain_sweeps, bool) or not isinstance(
            self.retain_evaluations, bool
        ):
            raise TypeError("retain_sweeps and retain_evaluations must be booleans.")


@dataclass(frozen=True, slots=True, eq=False)
class Sweep(ImmutableArrayRecord):
    """One checked sweep, with columns in the group's feedback order.

    Attributes
    ----------
    group : int
        Zero-based position in the problem's groups.
    number : int
        One-based sweep number within this group.
    rows : IntArray
        Original zero-based design indices of the active rows.
    incoming, outgoing : FloatArray
        Feedback values before and after the sweep, shape (active rows, feedback width).
    residuals : FloatArray
        Outgoing values minus responses evaluated at that candidate, in original units.
    scaled_error : FloatArray
        Largest absolute scaled residual per active row. Infinity indicates overflow.
    """

    group: int
    number: int
    rows: IntArray
    incoming: FloatArray
    outgoing: FloatArray
    residuals: FloatArray
    scaled_error: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class AnalysisResult(ImmutableArrayRecord):
    """Describe the final candidate and the work of one analysis batch.

    Attributes
    ----------
    problem : Problem
        Model and layout of the analysis.
    values : FloatArray
        Design and output columns in declaration order. A failed row keeps the last
        attempted candidate. Outputs of skipped downstream groups are NaN.
    converged : BoolArray
        True per row if all feedback equations meet tolerance. This tests neither
        design constraints nor bounds.
    history : tuple of Sweep
        Retained sweeps in execution order.
    calls, rows : Mapping[str, int]
        Actual calls and evaluated rows by discipline, including equation checks.
        This includes Newton probes and Jacobian calls. A residual-only model
        counts each local equation evaluation and any supplied Jacobian calls.
    elapsed_seconds : float
        Elapsed wall time of this analysis in seconds.
    options : AnalysisOptions
        Feedback settings used in this run.
    scaled_error : FloatArray
        Worst final scaled feedback error per row across attempted groups. Zero without
        feedback. Infinity marks an unavailable error and cannot pass the test.
    local_error : FloatArray
        Largest absolute scaled residual of the final local equation solves per row.
        Zero without local solves. Local solvers use their own stopping tolerances.
    sweeps : IntArray
        Total completed sweeps per row across all feedback groups.
    history_options : HistoryOptions
        Retention controls for this analysis.
    initial_couplings : FloatArray
        Initial feedback vector, in group order and then feedback column order.
    """

    problem: Problem
    values: FloatArray
    converged: BoolArray
    history: tuple[Sweep, ...]
    calls: Mapping[str, int]
    rows: Mapping[str, int]
    elapsed_seconds: float
    options: AnalysisOptions
    scaled_error: FloatArray
    local_error: FloatArray
    sweeps: IntArray
    history_options: HistoryOptions
    initial_couplings: FloatArray

    @property
    def outputs(self) -> Mapping[Output, FloatArray]:
        """Output matrices by declaration, with one row per supplied design."""
        matrices = {}
        for output in self.problem.outputs:
            start = self.problem.columns(output)[0]
            matrices[output] = self.values[:, start : start + output.width]
        return MappingProxyType(matrices)


def evaluate_discipline(problem: Problem, discipline: Discipline, values: FloatArray) -> FloatArray:
    """Evaluate one discipline from a combined design and response matrix.

    Parameters
    ----------
    problem : Problem
        Model that defines the column layout.
    discipline : Discipline
        Producer to evaluate.
    values : FloatArray
        Combined rows. Only declared input columns are read.

    Returns
    -------
    FloatArray
        Local output rows in declaration order.

    Raises
    ------
    ValueError
        The callback output is nonfinite, complex or does not fit the declared shape.
    """
    width = len(problem.output_columns(discipline))
    if not len(values):
        return np.empty((0, width))
    inputs = values[:, problem.input_columns(discipline)]
    output = as_output_group(
        discipline.function(inputs), len(values), name=discipline.name, finite=True
    )
    if output.shape[1] != width:
        raise ValueError(f"{discipline.name} returned {output.shape[1]} columns, expected {width}.")
    return output


def analyze(
    problem: Problem,
    designs: ArrayLike,
    *,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    options: AnalysisOptions | None = None,
    history_options: HistoryOptions | None = None,
) -> AnalysisResult:
    """Evaluate fixed designs and solve only the groups that contain feedback.

    Parameters
    ----------
    problem : Problem
        Model with deterministic disciplines and independent design rows.
    designs : array_like
        Finite design vector or matrix with one design per row in declaration order.
    initial_couplings : Mapping[Output, array_like] or None
        Initial feedback values, shared across design rows. Required for cyclic groups.
    options : AnalysisOptions or None
        Feedback method and stopping controls. None uses the defaults.
    history_options : HistoryOptions or None
        Retention controls. None keeps all sweeps.

    Returns
    -------
    AnalysisResult
        Row-wise outcomes, including the last candidate when a sweep limit is reached.

    Raises
    ------
    TypeError, ValueError
        The model, settings, design rows, initial values or callback outputs are invalid.
    LocalSolveError
        A residual-only discipline could not solve its equations at a supplied input.
    """
    return _analyze(
        problem,
        designs,
        initial_couplings=initial_couplings,
        options=options,
        history_options=history_options,
    )


def _relax(old: FloatArray, new: FloatArray, weight: float) -> FloatArray:
    """Keep an exact fixed point unchanged even when the weights round separately."""
    if weight == 1:
        return new.copy()
    # Subtracting large values of opposite sign can overflow. In that case the
    # weighted sum is safe, since the two terms have opposite signs.
    with np.errstate(over="ignore"):
        return np.where(
            np.signbit(old) == np.signbit(new),
            old + weight * (new - old),
            (1 - weight) * old + weight * new,
        )


def _discrepancies(
    candidate: FloatArray, response: FloatArray, scales: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Keep raw differences and recover scaled differences after subtraction overflow."""
    with np.errstate(over="ignore", under="ignore"):
        raw = candidate - response
        scaled = raw / scales
        # Opposite signs can overflow before division even when the ratio is small.
        rows, columns = np.nonzero(np.isinf(raw))
        if rows.size:
            divisor = scales[columns]
            scaled[rows, columns] = (
                candidate[rows, columns] / divisor - response[rows, columns] / divisor
            )
    # Exact agreement requires identical values, even at an extreme scale.
    tiny = (scaled == 0) & (raw != 0)
    scaled[tiny] = np.copysign(np.finfo(float).smallest_subnormal, raw[tiny])
    return raw, scaled


def _batches(problem: Problem) -> Iterator[tuple[int, Group]]:
    """Collect adjacent independent feed-forward models without reordering callbacks."""
    groups = problem.groups
    i = 0
    while i < len(groups):
        start, group = i, groups[i]
        i += 1
        if not group.cyclic:
            ready = list(group.disciplines)
            produced = set(problem.output_columns(ready[0]))
            while i < len(groups) and not groups[i].cyclic:
                d = groups[i].disciplines[0]
                if not produced.isdisjoint(problem.input_columns(d)):
                    break
                ready.append(d)
                produced.update(problem.output_columns(d))
                i += 1
            group = Group(tuple(ready), ())
        yield start, group


def _check_newton(problem: Problem, options: AnalysisOptions) -> None:
    """Validate analytical derivative declarations before evaluating the first model."""
    if options.differentiation == "analytical":
        for group in problem.groups:
            for d in group.disciplines:
                if group.cyclic and d.jacobian is None:
                    raise ValueError(f"{d.name} needs a declared jacobian for analytical Newton.")


type _Simultaneous = Callable[[tuple[Discipline, ...], FloatArray, FloatArray], None]


def _finite_jacobians(
    group: Group,
    feedback: tuple[int, ...],
    scales: FloatArray,
    values: FloatArray,
    response: FloatArray,
    step: float,
    simultaneous: _Simultaneous,
) -> FloatArray:
    """Difference one feedback column at a time across unresolved rows."""
    n = len(feedback)
    matrices = np.tile(np.eye(n), (len(values), 1, 1))
    for j, column in enumerate(feedback):
        trial = values.copy()
        y = values[:, column]
        with np.errstate(over="ignore", under="ignore"):
            trial[:, column] += step * np.maximum(np.abs(y), scales[j])
            delta = trial[:, column] - y
        if not np.all(np.isfinite(trial[:, column]) & (delta > 0)):
            raise ValueError("Newton probe cannot resolve a finite change. Adjust difference_step.")
        tested = trial.copy()
        simultaneous(group.disciplines, trial, tested)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            change = tested[:, feedback] - response
            matrices[:, :, j] -= (change / delta[:, None]) * (scales[j] / scales)
            # A unit response slope cancels the diagonal of I - F_y. Do not
            # divide by a residual change smaller than the response roundoff.
            rounding = np.finfo(float).eps * np.maximum(
                np.abs(tested[:, column]), np.abs(response[:, j])
            )
            matrices[np.abs(delta - change[:, j]) <= rounding, j, j] = 0.0
    return matrices


def _update(
    problem: Problem,
    group: Group,
    options: AnalysisOptions,
    feedback: tuple[int, ...],
    scales: FloatArray,
    active: IntArray,
    current: FloatArray,
    checked: FloatArray,
    memory: dict[int, _Iteration],
    simultaneous: _Simultaneous,
    charge: Callable[[Discipline, int], None],
) -> FloatArray:
    """Propose feedback values. The caller checks every equation at the proposal."""
    y = current[:, feedback]
    response = checked[:, feedback]
    proposal = _relax(y, response, options.relaxation)
    if options.method == "jacobi" and not options.adaptive_relaxation:
        return proposal

    _, residual = _discrepancies(y, response, scales)
    finite = np.isfinite(residual).all(axis=1)
    unresolved = np.flatnonzero(finite & (residual != 0).any(axis=1))
    if not len(unresolved):
        return proposal
    if options.method == "newton":
        if options.differentiation == "analytical":
            matrices = _jacobians(
                problem, group.disciplines, feedback, scales, current, unresolved, charge
            )
        else:
            matrices = _finite_jacobians(
                group,
                feedback,
                scales,
                current[unresolved],
                response[unresolved],
                options.difference_step,
                simultaneous,
            )

    for k, i in enumerate(unresolved):
        row = int(active[i])
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                if options.adaptive_relaxation:
                    weight = memory[row].aitken(residual[i])
                    proposal[i] = _relax(y[i], response[i], weight)
                    continue
                direction: FloatArray | None
                if options.method == "newton":
                    if not np.isfinite(matrices[k]).all():
                        continue
                    direction = -options.relaxation * np.linalg.solve(matrices[k], residual[i])
                else:
                    depth = options.anderson_depth if options.method == "anderson" else 0
                    direction = memory[row].direction(y[i], scales, residual[i], depth=depth)
                    if direction is None:
                        # The first update is ordinary relaxation, already in proposal.
                        continue
                trial = y[i] + scales * direction
            if np.isfinite(trial).all():
                proposal[i] = trial
        except (FloatingPointError, np.linalg.LinAlgError):
            # Discard stale secants after using the relaxed fixed-point fallback.
            if row in memory:
                memory[row] = _Iteration(options.relaxation)
    return proposal


def _simultaneous(
    problem: Problem,
    disciplines: tuple[Discipline, ...],
    source: FloatArray,
    target: FloatArray,
    *,
    pool: ThreadPoolExecutor | None,
    call: Callable[[Discipline, FloatArray], FloatArray],
    charge: Callable[[Discipline, int], None],
) -> None:
    """Reserve work in declaration order. Local solves need serial access to the budget."""
    if (
        pool is None
        or len(disciplines) < 2
        or any(isinstance(d.function, _LocalEquations) for d in disciplines)
    ):
        for d in disciplines:
            target[:, problem.output_columns(d)] = call(d, source)
        return
    futures = []
    try:
        for d in disciplines:
            charge(d, len(source))
            futures.append(pool.submit(evaluate_discipline, problem, d, source))
    finally:
        # A later budget stop must not hide an error in an earlier callback.
        for d, future in zip(disciplines[: len(futures)], futures, strict=True):
            target[:, problem.output_columns(d)] = future.result()


def _analyze(
    problem: Problem,
    designs: ArrayLike,
    *,
    initial_couplings: Mapping[Output, ArrayLike] | None = None,
    options: AnalysisOptions | None = None,
    history_options: HistoryOptions | None = None,
    evaluate: Callable[[Problem, Discipline, FloatArray], FloatArray] | None = None,
    reserve: Callable[[Discipline, int], None] | None = None,
    parallel_reserve: Callable[[Discipline, int], None] | None = None,
) -> AnalysisResult:
    """Run the same analysis under a standalone or optimizer-supplied evaluation budget."""
    started = perf_counter()
    options = AnalysisOptions() if options is None else options
    history_options = HistoryOptions() if history_options is None else history_options
    if not isinstance(problem, Problem):
        raise TypeError("problem must be a Problem.")
    if not isinstance(options, AnalysisOptions) or not isinstance(history_options, HistoryOptions):
        raise TypeError("Expected AnalysisOptions and HistoryOptions.")
    if evaluate is None:
        for d in problem.disciplines:
            d._require_response()
    if (
        options.differentiation == "analytical"
        and evaluate is not None
        and parallel_reserve is None
    ):
        raise ValueError("A substituted response needs finite-difference Newton derivatives.")
    _check_newton(problem, options)
    x = as_float_array(designs, name="designs")
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != problem.design_width or not np.isfinite(x).all():
        raise ValueError(f"designs must have {problem.design_width} finite columns.")
    required = tuple(c for group in problem.groups for c in group.feedback)
    seed = initial_values(problem, initial_couplings, required)
    values = np.full((len(x), len(seed)), np.nan)
    values[:, : problem.design_width] = x
    converged = np.ones(len(x), dtype=bool)
    sweeps = np.zeros(len(x), dtype=np.int64)
    worst = np.zeros(len(x))
    local_error = np.zeros(len(x))
    last_local: dict[Discipline, FloatArray] = {}
    calls = {d.name: 0 for d in problem.disciplines}
    rows = calls.copy()
    history: deque[Sweep] = deque(maxlen=history_options.history_limit)

    def charge(discipline: Discipline, count: int) -> None:
        """Reserve work on the calling thread, including analytical Jacobian rows."""
        if reserve is not None:
            reserve(discipline, count)
        elif parallel_reserve is not None:
            parallel_reserve(discipline, count)
        calls[discipline.name] += 1
        rows[discipline.name] += count

    def call(discipline: Discipline, batch: FloatArray) -> FloatArray:
        if evaluate is not None:
            # The custom callback charges its own work, including any local solve.
            calls[discipline.name] += 1
            rows[discipline.name] += len(batch)
            return evaluate(problem, discipline, batch)
        if isinstance(discipline.function, _LocalEquations):
            # A check at the new feedback replaces the error at the preceding
            # iterate or derivative probe. Only the last solve verifies this row.
            last_local[discipline] = np.zeros(len(batch))
            return discipline.function(
                batch[:, problem.input_columns(discipline)],
                reserve=lambda n: charge(discipline, n),
                local_error=last_local[discipline],
            )
        charge(discipline, len(batch))
        return evaluate_discipline(problem, discipline, batch)

    def simultaneous(
        disciplines: tuple[Discipline, ...], source: FloatArray, target: FloatArray
    ) -> None:
        _simultaneous(problem, disciplines, source, target, pool=pool, call=call, charge=charge)

    parallel = options.workers > 1 and (evaluate is None or parallel_reserve is not None)
    with ThreadPoolExecutor(options.workers) if parallel else nullcontext() as pool:
        groups = _batches(problem) if parallel else enumerate(problem.groups)
        for group_index, group in groups:
            last_local.clear()
            active = np.flatnonzero(converged)
            if not active.size:
                break
            current = values[active]
            if not group.cyclic:
                batch = current.copy()
                simultaneous(group.disciplines, current, batch)
                values[active] = batch
                for errors in last_local.values():
                    local_error[active] = np.maximum(local_error[active], errors)
                continue

            feedback = tuple(problem.columns(c)[0] for c in group.feedback)
            scales = np.array(
                [c.source.scale[c.index] for c in group.feedback if isinstance(c.source, Output)]
            )
            current[:, feedback] = seed[list(feedback)]
            checked = current.copy()

            # An update that reads only new values also checks the final candidate.
            # An update that reads only old values can reuse the previous check.
            updated: set[int] = set()
            reuse: set[Discipline] = set()
            recheck: list[Discipline] = []
            for discipline in group.disciplines:
                reads = set(problem.input_columns(discipline)).intersection(feedback)
                if reads.isdisjoint(updated):
                    reuse.add(discipline)
                if not reads.issubset(updated):
                    recheck.append(discipline)
                if options.method == "gauss-seidel":
                    updated.update(problem.output_columns(discipline))

            if options.adaptive_relaxation:
                recheck = list(group.disciplines)
            memory = (
                {int(i): _Iteration(options.relaxation) for i in active}
                if (options.adaptive_relaxation or options.method in ("anderson", "broyden"))
                else {}
            )
            for number in range(1, options.max_sweeps + 1):
                candidate = current.copy()
                if options.method == "gauss-seidel":
                    for discipline in group.disciplines:
                        columns = problem.output_columns(discipline)
                        if number == 1 or discipline not in reuse:
                            checked[:, columns] = call(discipline, candidate)
                        candidate[:, columns] = checked[:, columns]
                        if options.relaxation < 1 and not options.adaptive_relaxation:
                            local = tuple(i for i in columns if i in feedback)
                            candidate[:, local] = _relax(
                                current[:, local], checked[:, local], options.relaxation
                            )
                elif number == 1:
                    simultaneous(group.disciplines, current, checked)

                if options.method != "gauss-seidel" or options.adaptive_relaxation:
                    candidate[:, feedback] = _update(
                        problem,
                        group,
                        options,
                        feedback,
                        scales,
                        active,
                        current,
                        checked,
                        memory,
                        simultaneous,
                        charge,
                    )

                simultaneous(tuple(recheck), candidate, checked)
                outgoing = candidate[:, feedback]
                residuals, scaled = _discrepancies(outgoing, checked[:, feedback], scales)
                error = np.max(np.abs(scaled), axis=1)
                done = error <= options.tolerance
                final = number == options.max_sweeps or done.all()
                if (
                    history_options.retain_sweeps
                    and history_options.history_limit != 0
                    and (number == 1 or final or number % history_options.history_stride == 0)
                ):
                    history.append(
                        Sweep(
                            group_index,
                            number,
                            active,
                            current[:, feedback],
                            outgoing,
                            residuals,
                            error,
                        )
                    )

                # Return the candidate that passed the check, with all other outputs
                # evaluated there. A failed row cannot supply a downstream input.
                sweeps[active] += 1
                finished = np.ones_like(done) if final else done
                indices = active[finished]
                values[indices] = checked[finished]
                values[np.ix_(indices, feedback)] = outgoing[finished]
                worst[indices] = np.maximum(worst[indices], error[finished])
                for errors in last_local.values():
                    local_error[indices] = np.maximum(local_error[indices], errors[finished])
                converged[indices] = done[finished]
                if final:
                    break
                active = active[~done]
                current = candidate[~done]
                checked = checked[~done]

    return AnalysisResult(
        problem,
        values,
        converged,
        tuple(history),
        calls,
        rows,
        perf_counter() - started,
        options,
        worst,
        local_error,
        sweeps,
        history_options,
        seed[[problem.columns(c)[0] for c in required]],
    )
