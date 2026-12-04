# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Accounting boundary of the point solvers: row counts, the evaluation budget, and final checks.

Every point solver runs inside :func:`account_evaluations`, the accounting boundary that
:mod:`designoptpy.point.results` defines. The boundary wraps the objective and the nonlinear
constraint callbacks, so it counts every row that reaches them, also the rows of nested solvers,
feasibility searches, derivatives, and result selection. Linear constraints use coefficient
arithmetic and cost no row. The boundary reserves a whole batch before the call: a batch that would
exceed the total of ``problem.evaluation_budget`` raises
:class:`~designoptpy.point.results.EvaluationBudgetExceededError` and is not called.

Final check
-----------
After the solver returns a scalar result, the boundary decides ``feasible`` for the returned
design. It reads one observation of the constraints of that design, its constraint witness, so
that the verdict and the reported objective describe the same observation. A feasible design
must also lie inside the bounds and the integer domain. The boundary takes the first available
source in this order:

1. A Bayesian or sampling result names its returned observation with
   ``selected_observation_index``; that constraint row decides, with or without a budget. A
   sampling verdict also requires a finite objective. A Bayesian fresh final observation that
   the budget denied leaves the verdict unavailable.
2. Under a finite budget (a numeric ``total``), when a two-phase workflow returns a refinement
   phase that solved a tightened problem (keyword ``refinement_backoff``), the verdict of that
   phase. Its own boundary judged the design with one counted query of the original
   constraints, so a second query would only spend budget.
3. Under a finite budget, the record of the result: a one-row ``final_constraints``.
4. Under a finite budget, the verified observations of the design from all batches, when they
   all agree on one verdict. A verified observation is an objective batch with one output row
   per design whose constraint rows were also observed, finite or not: a non-finite objective
   value says nothing about the constraint rows. This rule matches the design by coordinates
   only, so it cannot tell which observation the solver accepted. Conflicting verdicts come
   only from a noisy or stateful callback; the rule then certifies nothing. Agreeing verdicts
   are correct, but the reported objective can come from another observation of the design.
5. Otherwise, a fresh counted constraint query at the design, when the problem has constraints
   and the design lies inside the domain. For a noisy or stateful callback the query can
   disagree with earlier observations. It costs one row per nonlinear callback, and each
   callback reserves its own row, so the budget can deny the equality callback after the
   inequality callback spent its row.

Without a finite budget (no budget, or ``total=None``), only rules 1 and 5 apply, so an
unlimited budget counts the same rows as no budget. Under a finite budget, rule 4 depends on the
observations that exist, so a non-finite objective batch can add or remove the final query;
the objective rows do not change. A workflow that solved a tightened problem (keyword
``constraint_backoff``) skips rules 1, 3, and 4, because those records describe the tightened
problem.

The verdict sets ``feasible`` and ``success`` together. A converged result at an infeasible
design gets INFEASIBLE in ``status`` and ``solver_status``, because the verdict describes the
solver run; budget and stop statuses stay. A NaN objective marks a run without an evaluated
design, for example after a denied initial batch: no query runs and ``feasible`` is None. When
the budget denies the final query, the result keeps its design with ``feasible=None``,
``success=False``, and status MAX_EVALUATIONS, and ``solver_status`` keeps the nominal
termination.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from time import perf_counter
from typing import Concatenate, cast

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.problem import (
    ConstraintValues,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
    as_points,
    normalize_constraint_matrix,
)
from designoptpy.point.results import (
    BayesianOptimizationResult,
    EvaluationBudgetExceededError,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
    SamplingResult,
    SequentialOptimizationResult,
)


def account_evaluations[**P, R: OptimizationResult | MultiobjectiveOptimizationResult](
    solver: Callable[Concatenate[OptimizationProblem, P], R],
) -> Callable[Concatenate[OptimizationProblem, P], R]:
    """Wrap a point solver so that every call is counted, budgeted, and checked.

    A function that wraps another function this way is a decorator. The wrapper projects the
    initial design into its bound and integer domain, runs the solver with counted callbacks,
    and then makes the final check of the module docstring. Nested solvers keep their own
    counters; the outer call also counts their rows.

    Parameters
    ----------
    solver : Callable
        Point solver called as ``solver(problem, *args, **kwargs)``. It returns an
        ``OptimizationResult`` or a ``MultiobjectiveOptimizationResult``.

    Returns
    -------
    Callable
        Solver with the same parameters. Its result holds the counted rows and batches in
        ``counts`` and ``elapsed_seconds`` of the whole call, final check included. When the
        solver returned the counted problem, ``problem`` is the caller's problem again, so a
        later call of the result's callbacks is neither counted nor budgeted. A scalar result
        also holds ``feasible``, ``success``, and a possibly changed status from the final
        check; ``constraint_violation`` from the same evidence (None when the verdict is
        unavailable); and ``evaluation_options``: the ``evaluation`` field of the ``options``
        keyword, or the default policy, unless a nested solver already saved one. A Bayesian
        ``useful_completion`` also requires feasibility.
        The wrapper reads these keywords of the call and passes them on:

        - ``return_constraint_tolerance`` (float | None): one tolerance ``t`` that replaces
          the source tolerances in every rule. A residual column passes when ``c <= t`` and
          ``|h| <= t``; bounds and integer coordinates stay exact. None (default) keeps the
          source tolerances.
        - ``constraint_backoff`` (float): a positive value marks a tightened problem; one
          counted query of the original constraints decides.
        - ``refinement_backoff`` (float): a positive value marks a tightened refinement phase
          (rule 2).
    """

    @wraps(solver)
    def counted(problem: OptimizationProblem, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run the solver with counted callbacks and return the qualified result.

        Raises
        ------
        EvaluationBudgetExceededError
            A batch of the solver run would exceed ``problem.evaluation_budget``. A denied
            final check does not raise.
        """
        rows = {"objective": 0, "constraints": 0}
        batches = {"objective": 0, "constraints": 0}
        incumbent: tuple[FloatArray, float] | None = None
        # One (design rows, feasibility flags, raw nonlinear excess) entry per objective batch
        # with matched constraint rows. The final check compares the flags of every entry row at
        # the returned design; the raw excess (tolerance zero) of those rows gives the reported
        # constraint violation. The finite budget bounds the stored rows, so the memory is about
        # 8 * total * n_variables bytes, the size of a full evaluated-design history.
        verified_evidence: list[tuple[FloatArray, BoolArray, FloatArray]] = []
        last_objective: tuple[FloatArray, object] | None = None
        last_constraints: dict[str, tuple[FloatArray, object]] = {}
        # Evidence slots of the nonlinear callbacks. Every slot must hold the rows of the last
        # objective batch before that batch becomes verified evidence.
        source = problem.constraints
        callback_kinds: tuple[str, ...]
        if source is None:
            callback_kinds = ()
        elif source.combined is not None:
            callback_kinds = ("combined",)
        else:
            callback_kinds = tuple(
                name for name in ("inequality", "equality") if getattr(source, name) is not None
            )
        nonlinear_tolerance = 0.0 if source is None else source.tolerance

        def capture_incumbent() -> None:
            """Record the last objective batch as verified evidence once its rows are matched.

            When every nonlinear callback has observed the same rows as the last objective
            batch, the function stores the feasibility flags and raw excess of those rows, and
            updates the incumbent from the feasible rows with a finite scalar objective. It
            calls no callback. A NaN cannot be ranked and an infinite value is not a useful
            best design, so the finiteness filter applies only to the incumbent.
            """
            nonlocal incumbent
            if last_objective is None:
                return
            points, raw = last_objective
            # Match the nonlinear constraint rows first. The evaluator calls the objective before
            # the constraints, so after an objective call the match usually fails, and the
            # capture then ends before any feasibility arithmetic.
            observed = [last_constraints.get(callback_kind) for callback_kind in callback_kinds]
            if any(
                evidence is None or not np.array_equal(points, evidence[0]) for evidence in observed
            ):
                return
            matched = cast(list[tuple[FloatArray, object]], observed)
            try:
                values = as_float_array(raw, name="objective")
                count = points.shape[0]
                # Accept the shapes that ObjectiveEvaluator accepts: a matrix with one row per
                # design, one scalar per design, or the objective vector of a single design.
                one_row_per_design = (values.ndim == 2 and values.shape[0] == count) or (
                    values.ndim < 2 and (values.size == count or count == 1)
                )
                # A non-finite value still leaves a valid observation of the constraint rows, so
                # it does not stop evidence capture here.
                if not one_row_per_design or values.size == 0:
                    return
                values = values.reshape(count, -1)
                feasible = problem.domain_contains(points)
                if problem.linear_constraints is not None:
                    # Linear rows need no callback evidence; coefficient arithmetic checks them.
                    feasible &= problem.linear_constraints.evaluate(points).feasible()
                # Largest positive inequality or absolute equality residual of each row.
                raw_excess = np.zeros(count)
                for callback_kind, evidence in zip(callback_kinds, matched, strict=True):
                    residuals: tuple[tuple[str, object], ...]
                    if callback_kind == "combined":
                        inequality, equality = cast(tuple[object, object], evidence[1])
                        residuals = (("inequality", inequality), ("equality", equality))
                    else:
                        residuals = ((callback_kind, evidence[1]),)
                    for name, output in residuals:
                        residual = normalize_constraint_matrix(output, len(points), name=name)
                        magnitude = np.abs(residual) if name == "equality" else residual
                        feasible &= np.all(magnitude <= nonlinear_tolerance, axis=1)
                        raw_excess = np.maximum(
                            raw_excess, np.max(np.maximum(magnitude, 0.0), axis=1, initial=0.0)
                        )
                verified_evidence.append((points.copy(), feasible.copy(), raw_excess))
                # The incumbent ranks raw objective values, so it needs one scalar per row. The
                # boundary does not scalarize, so a vector objective gives no incumbent.
                if values.shape[1] != 1:
                    return
                scalars = values[:, 0]
                # Only a feasible row with a finite value can become the incumbent.
                indices = np.flatnonzero(feasible & np.isfinite(scalars))
                if indices.size:
                    best = int(indices[np.argmin(scalars[indices])])
                    if incumbent is None or scalars[best] < incumbent[1]:
                        incumbent = points[best].copy(), float(scalars[best])
            except (TypeError, ValueError):
                # Leave callback validation errors to the consuming evaluator.
                # Evidence capture must not replace those errors.
                return

        def wrap[T](
            callback: Callable[..., T], kind: str, callback_kind: str = "objective"
        ) -> Callable[..., T]:
            """Return ``callback`` with row admission, counting, and evidence capture.

            Parameters
            ----------
            callback : Callable
                User objective or nonlinear constraint callback.
            kind : str
                Counter: ``"objective"`` or ``"constraints"``. Both share the row limit.
            callback_kind : str
                Evidence slot: ``"objective"``, ``"combined"``, ``"inequality"``, or
                ``"equality"``.

            Returns
            -------
            Callable
                Counted callback with the same input and output.
            """

            @wraps(callback)
            def evaluate(points: object) -> T:
                """Reserve the batch, call the callback, and keep its rows as evidence.

                Under a finite budget the function keeps the latest rows and output of this
                callback, so a budget stop can report the incumbent and the final check can
                reuse the observed constraint rows.

                Raises
                ------
                EvaluationBudgetExceededError
                    The batch would exceed the row limit. It is neither called nor counted.
                """
                nonlocal last_objective
                validated = as_points(points)
                sample_count = validated.shape[0]
                budget = problem.evaluation_budget
                limit = None if budget is None else budget.total
                used = rows["objective"] + rows["constraints"]
                if limit is not None and used + sample_count > limit:
                    raise EvaluationBudgetExceededError(
                        kind, sample_count, rows, batches, incumbent
                    )
                rows[kind] += sample_count
                batches[kind] += 1
                output = callback(points)
                # Only a finite budget uses this evidence, and only a finite budget bounds it.
                if limit is not None:
                    evidence = (validated.copy(), output)
                    if kind == "objective":
                        last_objective = evidence
                    else:
                        last_constraints[callback_kind] = evidence
                    capture_incumbent()
                return output

            return evaluate

        def constraints(source: NonlinearConstraints | None) -> NonlinearConstraints | None:
            """Return a copy of ``source`` whose nonlinear callbacks are counted, or None."""
            if source is None:
                return None
            combined = (
                None
                if source.combined is None
                else wrap(source.combined, "constraints", "combined")
            )
            return replace(
                source,
                inequality=None
                if source.inequality is None
                else wrap(source.inequality, "constraints", "inequality"),
                equality=None
                if source.equality is None
                else wrap(source.equality, "constraints", "equality"),
                combined=combined,
            )

        instrumented = replace(
            problem,
            initial_design=problem.project(problem.initial_design),
            objective=wrap(problem.objective, "objective"),
            constraints=constraints(problem.constraints),
        )
        started = perf_counter()
        result = solver(instrumented, *args, **kwargs)
        returned_problem = problem if result.problem is instrumented else result.problem
        if isinstance(result, OptimizationResult):
            # A workflow can pass one returned-design tolerance for every residual column; None
            # keeps the tolerance of each constraint source.
            tolerance = cast(float | None, kwargs.get("return_constraint_tolerance"))
            # A workflow that solved a tightened problem (a constraint back-off) returns records
            # of that problem, so only a query of the original constraints can decide.
            original_query = cast(float, kwargs.get("constraint_backoff", 0.0)) > 0.0
            # A two-phase workflow whose refinement phase solved a tightened problem passes
            # refinement_backoff. The boundary of that phase judged its design with one counted
            # query of these original constraints, with the same tolerance and domain.
            tightened_refinement: OptimizationResult | None = None
            if (
                cast(float, kwargs.get("refinement_backoff", 0.0)) > 0.0
                and isinstance(result, SequentialOptimizationResult)
                and result.returned_phase == "refinement"
                and result.refinement_result.feasible is not None
            ):
                tightened_refinement = result.refinement_result
            feasible = bool(problem.domain_contains(result.point)[0])
            captured_feasibility: bool | None = None
            # Raw residual excess (tolerance zero) of the evidence that decides the verdict; it
            # stays None when no residual evidence of the returned design is read.
            evidence_excess: float | None = None
            # A NaN objective marks a run without an evaluated design: the budget denied the
            # initial batch. No design can be qualified, so no constraint query runs.
            # Bayesian feasibility evidence comes only from a selected observation, so a
            # denied fresh final observation also leaves it unavailable. In both cases the
            # solver already reports MAX_EVALUATIONS.
            evidence_unavailable = bool(np.isnan(result.objective_value))
            # The witness rules apply only under a finite budget, a numeric total. A budget
            # without a total is unlimited and counts the same rows as no budget.
            problem_budget = problem.evaluation_budget
            finite_budget = problem_budget is not None and problem_budget.total is not None
            if isinstance(result, (BayesianOptimizationResult, SamplingResult)):
                # These results identify the observation of the returned design by row, so
                # select its constraint row, with or without a budget. A fresh constraint-only
                # query would cost a row, and for a noisy callback it can describe another
                # observation than the one that supplied the objective.
                if (
                    evidence_unavailable
                    or result.selected_observation_index is None
                    or (
                        isinstance(result, BayesianOptimizationResult)
                        and result.final_reevaluated is False
                    )
                ):
                    evidence_unavailable = True
                elif original_query:
                    # The selected row describes the tightened problem; the query below decides.
                    captured_feasibility = None
                elif isinstance(result, BayesianOptimizationResult):
                    captured_feasibility = bool(
                        result.selected_constraints.feasible(
                            result.constraint_tolerance if tolerance is None else tolerance
                        )[0]
                    )
                    evidence_excess = float(result.selected_constraints.violation(0.0)[0])
                else:
                    # The sampling feasibility rule also requires a finite objective.
                    captured_feasibility = bool(
                        result.selected_constraints.feasible(tolerance)[0]
                    ) and bool(np.isfinite(result.objective_value))
                    evidence_excess = float(result.selected_constraints.violation(0.0)[0])
            elif tightened_refinement is not None and finite_budget and not evidence_unavailable:
                # The original-constraint query of the returned tightened refinement phase is the
                # witness of this design. A second query would describe the same design again
                # and could exhaust a budget that admitted the first one.
                captured_feasibility = tightened_refinement.feasible
                evidence_excess = tightened_refinement.constraint_violation
            elif finite_budget and not evidence_unavailable and not original_query:
                # Rules 3 and 4 of the module docstring: the result's own witness first, then
                # the verified observations when they agree. Rule 4 matches coordinates only, so
                # it serves only results that keep no witness. The incumbent observation is one
                # of these verified observations, so it needs no separate rule.
                recorded = getattr(result, "final_constraints", None)
                if isinstance(recorded, ConstraintValues) and recorded.sample_count == 1:
                    captured_feasibility = bool(recorded.feasible(tolerance)[0])
                    evidence_excess = float(recorded.violation(0.0)[0])
                else:
                    verdicts: set[bool] = set()
                    matching_excess: list[float] = []
                    # With one returned-design tolerance, the stored flags (source tolerances)
                    # do not apply; the raw excess of each row decides, together with the exact
                    # domain check and the linear rows of the returned design.
                    point_passes = tolerance is None or (
                        bool(problem.domain_contains(result.point)[0])
                        and float(_linear_excess(problem, result.point)[0]) <= tolerance
                    )
                    for points, flags, raw_excess in verified_evidence:
                        matching = np.all(points == result.point, axis=1)
                        row_verdicts = (
                            flags[matching]
                            if tolerance is None
                            else point_passes & (raw_excess[matching] <= tolerance)
                        )
                        verdicts.update(bool(flag) for flag in row_verdicts)
                        matching_excess.extend(raw_excess[matching].tolist())
                    if len(verdicts) == 1:
                        # One observation, or several that agree: the verdict does not depend on
                        # which of them the solver accepted. The reported violation is the
                        # largest of their raw excesses.
                        captured_feasibility = verdicts.pop()
                        evidence_excess = max(matching_excess)
            qualification_denied = False
            if captured_feasibility is not None:
                feasible = feasible and captured_feasibility
            elif instrumented.has_constraints and feasible and not evidence_unavailable:
                try:
                    queried = instrumented.evaluate_constraints(result.point)
                except EvaluationBudgetExceededError:
                    # The budget denied the final check, so feasibility is unavailable.
                    qualification_denied = True
                else:
                    feasible = bool(queried.feasible(tolerance)[0])
                    evidence_excess = float(queried.violation(0.0)[0])
            # The constraint violation comes from the evidence of the verdict. Bounds, integer
            # coordinates, and linear rows need no callback, so their raw excess always enters.
            # When the domain check failed, no query ran, so the value can be a lower bound.
            constraint_violation = (
                None
                if evidence_unavailable or qualification_denied
                else max(
                    float(_domain_excess(problem, result.point)[0]),
                    float(_linear_excess(problem, result.point)[0]),
                    0.0 if evidence_excess is None else evidence_excess,
                )
            )
            # Save the evaluation policy of the solver options, or the default policy when the
            # options define none. A result rebuilds its merit from this policy and its problem.
            controls = kwargs.get("options")
            evaluation = getattr(controls, "evaluation", EvaluationOptions())
            evaluation_options = (
                evaluation if result.evaluation_options is None else result.evaluation_options
            )

            # Decide the verdict fields first and apply them with the counts in one replace, so
            # the result arrays are copied once. The decision order stays as written.
            verdict: bool | None = None
            success = False
            status, solver_status, message = result.status, result.solver_status, result.message
            if evidence_unavailable:
                # Feasibility stays unavailable and success False. The solver set the budget
                # status; a Bayesian solver also kept its loop status.
                pass
            elif qualification_denied:
                # A denied required query is a budget stop: the design stays, its feasibility is
                # unavailable, and solver_status keeps the nominal termination of the solver.
                status = OptimizationStatus.MAX_EVALUATIONS
                message += " The evaluation budget denied the final feasibility check."
            else:
                # This decorator owns the final feasibility verdict for every point method.
                # INFEASIBLE replaces only a converged status; budget and stop statuses stay.
                verdict, success = feasible, result.success and feasible
                if result.converged and not feasible:
                    status = solver_status = OptimizationStatus.INFEASIBLE
                    message = "The final design violates constraints."
            if isinstance(result, BayesianOptimizationResult):
                # A Bayesian result adds useful-completion evidence; it requires feasibility too.
                result = replace(
                    result, useful_completion=bool(result.useful_completion) and verdict is True
                )
            # The final check above was the last counted work of this invocation.
            return replace(
                result,
                feasible=verdict,
                constraint_violation=constraint_violation,
                success=success,
                status=status,
                solver_status=solver_status,
                message=message,
                evaluation_options=evaluation_options,
                problem=returned_problem,
                counts=replace(
                    result.counts,
                    objective=rows["objective"],
                    constraints=rows["constraints"],
                    objective_batches=batches["objective"],
                    constraint_batches=batches["constraints"],
                ),
                elapsed_seconds=perf_counter() - started,
            )
        return replace(
            result,
            problem=returned_problem,
            counts=replace(
                result.counts,
                objective=rows["objective"],
                constraints=rows["constraints"],
                objective_batches=batches["objective"],
                constraint_batches=batches["constraints"],
            ),
            elapsed_seconds=perf_counter() - started,
        )

    return cast(Callable[Concatenate[OptimizationProblem, P], R], counted)


def _domain_excess(problem: OptimizationProblem, points: object) -> FloatArray:
    """Return the largest raw bound and integer excess of each design row.

    The bound excess is ``max(lower - x, x - upper, 0)``; an infinite bound gives zero. An integer
    coordinate adds ``|x - rint(x)|``. A row inside the domain gives exactly zero, in agreement
    with :meth:`OptimizationProblem.domain_contains`.

    Returns
    -------
    FloatArray
        Excess of each row, at least 0, shape (n_samples,), in design units.
    """
    samples = as_points(points, dimension=problem.bounds.dimension)
    lower, upper = problem.bounds.lower, problem.bounds.upper
    excess = np.maximum(np.maximum(lower - samples, samples - upper), 0.0)
    largest = np.max(excess, axis=1, initial=0.0)
    if problem.has_integer_variables:
        indices = np.asarray(problem.integer_variables, dtype=np.int64)
        fraction = np.abs(samples[:, indices] - np.rint(samples[:, indices]))
        largest = np.maximum(largest, np.max(fraction, axis=1, initial=0.0))
    return np.asarray(largest, dtype=np.float64)


def _linear_excess(problem: OptimizationProblem, points: object) -> FloatArray:
    """Return the largest raw linear-constraint excess of each row; zeros without linear rows."""
    samples = as_points(points, dimension=problem.bounds.dimension)
    if problem.linear_constraints is None:
        return np.zeros(samples.shape[0])
    return problem.linear_constraints.evaluate(samples).violation(0.0)


def with_row_cap(problem: OptimizationProblem, row_cap: int) -> OptimizationProblem:
    """Return a copy of ``problem`` whose budget also enforces a solver's own row cap.

    A solver with a ``max_evaluations`` option caps the objective and nonlinear constraint rows,
    final check included. The boundary enforces caps only through ``problem.evaluation_budget``,
    so the copy holds the smaller cap. Under this finite budget the final check reuses the
    ``final_constraints`` of the solver without a new row.

    Parameters
    ----------
    problem : OptimizationProblem
        Caller's problem, with or without a budget.
    row_cap : int
        Positive row cap of the solver.

    Returns
    -------
    OptimizationProblem
        Copy with ``evaluation_budget.total = min(row_cap, problem budget)``; an unlimited
        problem budget gives ``row_cap``.
    """
    budget = problem.evaluation_budget
    total = row_cap if budget is None or budget.total is None else min(row_cap, budget.total)
    return replace(problem, evaluation_budget=EvaluationBudget(total=total))
