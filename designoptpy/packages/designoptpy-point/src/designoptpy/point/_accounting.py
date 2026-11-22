# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Count objective and constraint callback rows and batches for each solver call.

The module includes nested solver work and enforces the optional total callback row limit.
A rejected batch raises ``EvaluationBudgetExceededError`` from ``designoptpy.point.results``.
A rejected final feasibility check gives a ``MAX_EVALUATIONS`` result instead.
The module counts user callback work at its call boundary; coefficient arithmetic does not
invoke a user model. A callback is a supplied callable that the solver invokes. A callable is a
function or object that supports function-call syntax.

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Count actual callback batches and rows across one complete solver invocation.

    The function returns a wrapped solver with separate objective and constraint counters. A
    function that wraps another function this way is a decorator.
    The wrapper counts rows before each callback invocation and rejects a batch whose rows, added
    to the rows of both callback kinds so far, exceed the configured total row limit.

    The callback wrappers preserve values and calling conventions. Nested
    solvers keep independent counters; the outer invocation includes their
    user-model work, feasibility searches, derivatives, and result selection.
    Linear coefficient arithmetic does not invoke a user model and is excluded.

    The wrapper projects the initial design into its bound and integer domain before invoking the
    solver. Then it qualifies a scalar result against its domain and configured residual
    acceptance rules. The observation whose constraint rows qualify the returned design is its
    constraint witness. The reported objective and the feasibility verdict should come from that
    one observation. The witness rules are:

    - A Bayesian or sampling result identifies the observation of its returned design by
      ``selected_observation_index``. Its constraint row qualifies the design, with or without a
      budget, so the final check spends no constraint row. A sampling verdict also requires the
      finite objective of the documented sampling feasibility rule.
    - Under a finite evaluation budget (a ``problem.evaluation_budget`` with a numeric
      ``total``), other results take the witness in this order: (1) the result's own record of
      the returned design, ``final_constraints`` of a constrained, pattern-search, Nelder-Mead,
      or covariance matrix adaptation evolution strategy (CMA-ES) result; (2) the verified
      observations of the returned design from all batches, for example for a population member
      found in an earlier generation, when they all agree on one feasibility verdict.

      An objective batch whose constraint rows were also observed is verified evidence,
      whatever the number of objective columns and whether or not its values are finite. A
      non-finite value (NaN or an infinity) says nothing about the constraint rows of its
      design, so it does not remove that observation from the feasibility evidence. The
      incumbent observation (the best feasible design seen) is one of these verified
      observations. It also requires one raw scalar objective per row, because the boundary does
      not scalarize, and only a row with a finite value can become the incumbent. The finiteness
      filter therefore applies only to incumbent selection.

      Rule (2) is a fallback for methods that keep no witness, for example differential
      evolution, the genetic algorithm, particle swarm, and the gradient methods. It matches
      the returned point by coordinate equality alone, so it does not know which observation
      the solver accepted. Equal coordinates with conflicting verdicts occur only for a noisy
      or stateful callback. Then no observation can be chosen safely, so rule (2) certifies
      nothing and the final qualification query runs. When the verdicts agree, every verified
      observation of the design gives the same verdict, but the reported objective can still
      come from another observation of the same design. Only verified observations take part:
      an objective batch without matched constraint rows, or with an output that is not one
      row per design, is not verified evidence. Rule (1) has no such limit, because the solver
      keeps the witness of the accepted observation itself.

      Effect on budgeted row counts: a non-finite batch can add or remove the final
      qualification query, one query at the returned design. A completed query costs one
      constraint row per nonlinear callback: one row for a ``combined`` callback, and two rows
      for separate ``inequality`` and ``equality`` callbacks. When the batch holds the only
      observation of the returned design, rule (2) certifies the design and no query runs.
      When its verdict at the returned design conflicts with another observation, rule (2)
      certifies nothing, and the query runs or ends in the budget stop below. Each callback
      reserves its own row, so the budget can deny the equality callback after the inequality
      callback has spent its row. Objective rows and runs without a budget do not change.
    - Without a finite budget (no budget, or ``EvaluationBudget(total=None)``, which is
      unlimited), or without such an observation, final residual qualification makes another
      counted constraint call: a fresh query can differ for a noisy or stateful callback. An
      unlimited budget therefore counts the same rows as no budget.
      A finite budget that denies this query gives the budget-stop result described below.

    A workflow can pass the keyword ``return_constraint_tolerance`` to the wrapped function. The
    wrapper reads it, like ``options``, and passes it on. A float value ``t`` replaces the source
    tolerances in every route above: each residual column of the returned design passes when
    ``c <= t`` and ``|h| <= t``, and the bounds and integer coordinates stay exact. A verified
    observation is then judged from its raw residual excess, which the wrapper keeps next to its
    flags. None, the default, keeps the source tolerances.

    A workflow that solved a tightened problem passes the keyword ``constraint_backoff`` with a
    positive value. The wrapper then ignores the selected row, ``final_constraints``, and the
    verified observations, because the records of the result describe the tightened problem, and
    one counted query of the original constraints decides ``feasible``. A denied query gives
    MAX_EVALUATIONS with ``feasible=None``, as above.

    A two-phase workflow whose refinement phase solved a tightened problem passes the keyword
    ``refinement_backoff`` with a positive value instead. The accounting boundary of that phase
    has already judged the refinement design with one counted query of these original
    constraints, with the same tolerance and domain. When the workflow returns the refinement
    design, under a finite budget, that verdict and its raw violation (held by
    ``refinement_result``) are the witness of the returned design. They come before rules (1)
    and (2), so the tightened phase costs one query and a budget that admitted it is not
    exhausted by a second query of the same design.

    The wrapper also reports ``constraint_violation``: the largest raw excess (tolerance zero) of
    the returned design over its bound, integer, linear, and nonlinear requirements, from the same
    evidence as the verdict, and None when the verdict is unavailable.

    A NaN objective value marks a run without an evaluated design, for example after a denied
    initial batch; then no constraint query runs and ``feasible`` is None.
    Qualification updates feasible and success together; converged infeasible results receive
    INFEASIBLE status. This verdict also sets ``solver_status``, because it describes the solver
    run. A converged status never comes from best-feasible selection, so the two statuses agree.
    Result subclasses also keep useful_completion consistent with verified feasibility.
    When the evaluation budget denies the final constraint check, the result keeps its design,
    with ``feasible=None`` (unavailable), ``success=False``, and status ``MAX_EVALUATIONS``;
    ``solver_status`` keeps the nominal termination of the solver.

    The wrapper saves the effective scalarization and constraint-merit policy in
    ``evaluation_options``: the ``evaluation`` field of the solver options, or the default policy
    when the options have none. A result keeps a policy that a nested solver already saved.
    ``OptimizationResult.merit_function`` rebuilds the merit from this policy for later landscape
    plots. Those later plot callbacks occur after the invocation and do not increase its completed
    counts.

    The wrapper measures the wall-clock time of the whole invocation with ``time.perf_counter``,
    from the solver call to the end of the final feasibility check, and saves it in
    ``elapsed_seconds``. A nested solver has its own boundary, so its result keeps its own time.

    The wrapper returns the caller's problem in ``problem`` when the solver returned the counted
    problem, so a later call of the result's callbacks is not counted and cannot exceed the
    budget. The sub-results that a ``solve`` workflow retains get the caller's callbacks when the
    workflow returns; see ``workflow_wrappers._with_caller_callbacks``.

    Parameters
    ----------
    solver : Callable
        Point solver called as ``solver(problem, *args, **kwargs)``. It returns a scalar
        ``OptimizationResult`` or a ``MultiobjectiveOptimizationResult``.

    Returns
    -------
    Callable
        Solver with the same parameters. Its result reports the counted rows and batches,
        the final feasibility verdict, the saved evaluation policy, and the elapsed time.
    """

    @wraps(solver)
    def counted(problem: OptimizationProblem, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run the solver and return its result with actual callback work counts.

        The wrapper keeps counters and matched objective and constraint evidence local to this
        invocation. Nested solvers call these wrapped callbacks, so their model work also reaches
        this boundary.

        Parameters
        ----------
        problem : OptimizationProblem
            Caller's problem. The solver receives a copy with counted callbacks and a projected
            initial design.
        *args : P.args
            Remaining positional solver arguments, passed unchanged.
        **kwargs : P.kwargs
            Remaining keyword arguments, passed unchanged. The ``options`` keyword supplies the
            saved evaluation policy when it has an ``evaluation`` field.

        Returns
        -------
        R
            Solver result with nonnegative row and batch counts and ``elapsed_seconds`` >= 0.
            Its ``problem`` is the caller's problem when the solver returned the counted copy. A
            scalar result also carries the final feasibility verdict and the saved evaluation
            policy.

        Raises
        ------
        EvaluationBudgetExceededError
            A callback batch of the solver run would exceed the total row limit in
            ``problem.evaluation_budget``. A denied final feasibility check does not raise.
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
            """Reuse matched callback evidence without spending final-check rows.

            The function matches the last objective design rows with recorded constraint design
            rows. It appends the feasibility flags of a matched batch to the retained evidence,
            whatever the number of objective columns and whether or not its values are finite.
            The final check certifies a design from this evidence only when all of its rows at
            that design agree. Then the function selects the lowest feasible objective among the
            rows with a finite value when the objective gives one raw scalar per row, without
            making another callback request. The finiteness filter applies only to this incumbent
            selection: a NaN cannot be ranked, and an infinite value is not a useful best design.

            The function has no explicit inputs. It reads objective and constraint evidence
            retained by the enclosing accounting boundary.

            Returns
            -------
            None
                The function updates matched feasibility evidence and, when possible, the best
                finite feasible scalar-objective design. It does not request model rows.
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
            """Wrap one callback with row admission, accounting, and optional evidence capture.

            The wrapper keeps the output unchanged. It shares this invocation's counters and latest
            observations. Separate constraint callbacks must match objective rows before they
            certify feasibility.

            Parameters
            ----------
            callback : Callable
                User objective or nonlinear constraint callback that takes design rows.
            kind : str
                Counter: ``"objective"`` or ``"constraints"``. Both counters share the total
                row limit.
            callback_kind : str
                Evidence slot of a constraint callback: ``"combined"``, ``"inequality"``, or
                ``"equality"``. Objective callbacks use the default ``"objective"``.

            Returns
            -------
            Callable
                Counted callback with the same input and output.
            """

            @wraps(callback)
            def evaluate(points: object) -> T:
                """Reserve the complete batch, invoke the callback, and retain budget evidence.

                The function rejects a batch before invocation when its rows exceed the remaining
                total limit, the limit minus the rows of both callback kinds so far.
                It records work at the callback boundary, so rejected batches spend no model rows.
                With a finite evaluation budget (a numeric ``total``), it keeps the latest design
                rows and output of this callback kind. A budget stop can then report the best
                feasible design seen so far (the incumbent), and the final check can reuse the
                observed constraint rows of the returned design.

                Parameters
                ----------
                points : object
                    One design vector or design rows, shape (n_samples, n_variables).

                Returns
                -------
                T
                    Callback output, unchanged.

                Raises
                ------
                EvaluationBudgetExceededError
                    The rows of this batch would exceed the total row limit. The batch is not
                    invoked and not counted.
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
            """Instrument the nonlinear residual callbacks of one constraint source.

            The function rebuilds separate or combined callbacks with this invocation's accounting
            wrappers. The linear constraints of the problem stay unchanged: their matrix operations
            need no user callback and therefore add no callback rows.

            Parameters
            ----------
            source : NonlinearConstraints | None
                Nonlinear constraint source of the problem, or None when the problem has none.

            Returns
            -------
            NonlinearConstraints | None
                Copy of ``source`` whose callbacks count into the ``constraints`` callback kind, or
                None.
            """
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
                # Under a finite budget, take the constraint witness of the returned design in
                # this order: (1) the result's own record of that design (final_constraints of
                # a constrained, pattern-search, Nelder-Mead, or CMA-ES result), the witness of
                # the accepted observation; (2) the verified observations of that design from
                # all batches, when they all agree on one verdict. Rule (2) matches coordinates
                # only, so it serves only results that keep no witness of their own. It cannot
                # tell which equal-coordinate observation the solver accepted. Conflicting
                # verdicts come from a noisy or stateful callback, so rule (2) then certifies
                # nothing and the final query below runs. The incumbent observation is one of
                # these verified observations, so it needs no separate rule.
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

    The bound excess of a coordinate is ``max(lower - x, x - upper, 0)``; an infinite bound gives
    zero. A declared integer coordinate adds ``|x - rint(x)|``. A row inside the domain gives
    exactly zero, so the value agrees with :meth:`OptimizationProblem.domain_contains`.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose bounds and integer coordinates define the domain.
    points : object
        Finite design rows, shape (n_samples, n_variables), or one design vector.

    Returns
    -------
    FloatArray
        Nonnegative largest excess of each row, shape (n_samples,), in design units.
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
    """Return the largest raw linear-constraint excess of each design row.

    Coefficient arithmetic evaluates the linear rows, so the function costs no callback row.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem whose ``linear_constraints`` are evaluated.
    points : object
        Finite design rows, shape (n_samples, n_variables), or one design vector.

    Returns
    -------
    FloatArray
        Largest positive inequality residual or absolute equality residual of each row,
        tolerance zero, shape (n_samples,); zeros without linear constraints.
    """
    samples = as_points(points, dimension=problem.bounds.dimension)
    if problem.linear_constraints is None:
        return np.zeros(samples.shape[0])
    return problem.linear_constraints.evaluate(samples).violation(0.0)


def with_row_cap(problem: OptimizationProblem, row_cap: int) -> OptimizationProblem:
    """Return a copy of ``problem`` whose evaluation budget also enforces a solver row cap.

    Nelder-Mead and covariance matrix adaptation evolution strategy (CMA-ES) own a
    ``max_evaluations`` option: one total cap on the objective and nonlinear constraint callback
    rows, including the final feasibility check. The accounting boundary enforces a cap only
    through ``problem.evaluation_budget``, so the copy holds the smaller of the two caps. The
    solver returns the constraint witness of its accepted design in ``final_constraints``, and
    under this finite budget the final check reuses it without a new callback row. A final
    check without a witness that does not fit the cap ends the run with ``MAX_EVALUATIONS`` and
    ``feasible=None``, and ``solver_status`` keeps the nominal termination.

    Parameters
    ----------
    problem : OptimizationProblem
        Caller's problem, with or without an evaluation budget.
    row_cap : int
        Positive solver cap on the total callback rows.

    Returns
    -------
    OptimizationProblem
        Copy with ``evaluation_budget.total = min(row_cap, problem budget)``; an unlimited
        problem budget (None, or a total of None) gives ``row_cap``.
    """
    budget = problem.evaluation_budget
    total = row_cap if budget is None or budget.total is None else min(row_cap, budget.total)
    return replace(problem, evaluation_budget=EvaluationBudget(total=total))
