"""Count objective and constraint callback rows and batches for each solver call.

Include nested solver work and enforce the optional total callback row limit.
A rejected batch raises ``EvaluationBudgetExceededError`` from ``designopt.point.results``.
A rejected final feasibility check gives a ``MAX_EVALUATIONS`` result instead.
Count user callback work at its call boundary; coefficient arithmetic does not invoke a user
model. A callback is a supplied callable that the solver invokes. A callable is a function or
object that supports function-call syntax.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from time import perf_counter
from typing import Concatenate, cast

import numpy as np

from designopt.core.arrays import BoolArray, FloatArray, as_float_array
from designopt.point.evaluation import EvaluationOptions
from designopt.point.problem import (
    NonlinearConstraints,
    OptimizationProblem,
    as_points,
    normalize_constraint_matrix,
)
from designopt.point.results import (
    BayesianOptimizationResult,
    EvaluationBudgetExceededError,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
    OptimizationStatus,
)


def account_evaluations[**P, R: OptimizationResult | MultiobjectiveOptimizationResult](
    solver: Callable[Concatenate[OptimizationProblem, P], R],
) -> Callable[Concatenate[OptimizationProblem, P], R]:
    """Count actual callback batches and rows across one complete solver invocation.

    Return a wrapped solver with separate objective and constraint counters. A function that wraps
    another function this way is a decorator.
    Count rows before each callback invocation and reject a batch whose rows, added to the rows
    of both callback kinds so far, exceed the configured total row limit.

    The callback wrappers preserve values and calling conventions. Nested
    solvers keep independent counters; the outer invocation includes their
    user-model work, feasibility searches, derivatives, and result selection.
    Linear coefficient arithmetic does not invoke a user model and is excluded.

    Project the initial design into its bound and integer domain before invoking the solver.
    Then qualify a scalar result against its domain and configured residual acceptance rules.
    Reuse retained observation evidence when available, especially for noisy Bayesian observations.
    Under a finite evaluation budget, every objective batch whose constraint rows were also
    observed is retained evidence. The newest such observation of the returned design is its
    constraint witness, so the final check needs no new callback row, for
    example for a population incumbent found in an earlier generation. Without a budget, or
    without such an observation, final residual qualification makes another counted constraint
    call: a fresh query can differ for a noisy or stateful callback. A NaN objective value marks
    a run without an evaluated design, for example after a denied initial batch; then no
    constraint query runs and ``feasible`` is None.
    Qualification updates feasible and success together; converged infeasible results receive
    INFEASIBLE status. This verdict also sets ``solver_status``, because it describes the solver
    run. A converged status never comes from best-feasible selection, so the two statuses agree.
    Result subclasses also keep useful_completion consistent with verified feasibility.
    When the evaluation budget denies the final constraint check, the result keeps its design,
    with ``feasible=None`` (unavailable), ``success=False``, and status ``MAX_EVALUATIONS``;
    ``solver_status`` keeps the nominal termination of the solver.

    Save the effective scalarization and constraint-merit policy in ``evaluation_options``:
    the ``evaluation`` field of the solver options, or the default policy when the options have
    none. A result keeps a policy that a nested solver already saved.
    ``OptimizationResult.merit_function`` rebuilds the merit from this policy for later landscape
    plots. Those later plot callbacks occur after the invocation and do not increase its completed
    counts.

    Measure the wall-clock time of the whole invocation with ``time.perf_counter``, from the
    solver call to the end of the final feasibility check, and save it in ``elapsed_seconds``.
    A nested solver has its own boundary, so its result keeps its own time.

    Return the caller's problem in ``problem`` when the solver returned the counted problem, so a
    later call of the result's callbacks is not counted and cannot exceed the budget. The
    sub-results that a ``solve`` workflow retains get the caller's callbacks when the workflow
    returns; see ``workflow_wrappers._with_caller_callbacks``.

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

        Keep counters and matched objective/constraint evidence local to this invocation.
        Nested solvers call these wrapped callbacks, so their model work also reaches this boundary.

        Parameters
        ----------
        problem : OptimizationProblem
            Caller's problem. The solver receives a copy with counted callbacks and a projected
            initial design.
        *args, **kwargs
            Remaining solver arguments, passed unchanged. The ``options`` keyword supplies the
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
        # One (design rows, feasibility flags) entry per objective batch with matched constraint
        # rows. The finite budget bounds the stored rows, so the memory is about
        # 8 * total * n_variables bytes, the size of a full evaluated-design history.
        verified_evidence: list[tuple[FloatArray, BoolArray]] = []
        last_objective: tuple[FloatArray, object] | None = None
        last_constraints: dict[str, tuple[FloatArray, object]] = {}

        def capture_incumbent() -> None:
            """Reuse matched callback evidence without spending final-check rows.

            Match the last objective design rows with recorded constraint design rows. Append the
            feasibility flags of a matched batch to the retained evidence, and select the lowest
            finite feasible scalar objective, without making another callback request.
            """
            nonlocal incumbent
            if last_objective is None:
                return
            points, raw = last_objective
            try:
                values = as_float_array(raw, name="objective")
                if values.size != points.shape[0] or values.ndim > 2:
                    return
                values = values.reshape(-1)
                if not np.all(np.isfinite(values)):
                    return
                feasible = problem.domain_contains(points)
                if problem.linear_constraints is not None:
                    # Linear rows need no callback evidence; coefficient arithmetic checks them.
                    feasible &= problem.linear_constraints.evaluate(points).feasible()
                source = problem.constraints
                if source is not None:
                    channels = (
                        ("combined",)
                        if source.combined is not None
                        else tuple(
                            name
                            for name in ("inequality", "equality")
                            if getattr(source, name) is not None
                        )
                    )
                    for channel in channels:
                        evidence = last_constraints.get(channel)
                        if evidence is None or not np.array_equal(points, evidence[0]):
                            return
                        residuals: tuple[tuple[str, object], ...]
                        if channel == "combined":
                            inequality, equality = cast(tuple[object, object], evidence[1])
                            residuals = (("inequality", inequality), ("equality", equality))
                        else:
                            residuals = ((channel, evidence[1]),)
                        for name, output in residuals:
                            residual = normalize_constraint_matrix(output, len(points), name=name)
                            feasible &= np.all(
                                (np.abs(residual) if name == "equality" else residual)
                                <= source.tolerance,
                                axis=1,
                            )
                verified_evidence.append((points.copy(), feasible.copy()))
                indices = np.flatnonzero(feasible)
                if indices.size:
                    best = int(indices[np.argmin(values[indices])])
                    if incumbent is None or values[best] < incumbent[1]:
                        incumbent = points[best].copy(), float(values[best])
            except (TypeError, ValueError):
                # Leave callback validation errors to the consuming evaluator.
                # Evidence capture must not replace those errors.
                return

        def wrap[T](
            callback: Callable[..., T], kind: str, channel: str = "objective"
        ) -> Callable[..., T]:
            """Wrap one callback with row admission, accounting, and optional evidence capture.

            Keep the output unchanged. Share this invocation's counters and latest observations.
            Separate constraint channels must match objective rows before they certify feasibility.

            Parameters
            ----------
            callback : Callable
                User objective or nonlinear constraint callback that takes design rows.
            kind : str
                Counter: ``"objective"`` or ``"constraints"``. Both counters share the total
                row limit.
            channel : str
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

                Reject a batch before invocation when its rows exceed the remaining total limit,
                the limit minus the rows of both callback kinds so far.
                Record work at the callback boundary so rejected batches spend no model rows.
                With an evaluation budget, keep the latest design rows and output of this channel,
                so a budget stop can report the best feasible design seen so far (the incumbent)
                and the final check can reuse the observed constraint rows of the returned design.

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
                sample_count = as_points(points).shape[0]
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
                if budget is not None:
                    evidence = (as_points(points).copy(), output)
                    if kind == "objective":
                        last_objective = evidence
                    else:
                        last_constraints[channel] = evidence
                    capture_incumbent()
                return output

            return evaluate

        def constraints(source: NonlinearConstraints | None) -> NonlinearConstraints | None:
            """Instrument the nonlinear residual callbacks of one constraint source.

            Rebuild separate or combined callbacks with this invocation's accounting wrappers.
            The linear constraints of the problem stay unchanged: their matrix operations need no
            user callback and therefore add no callback rows.

            Parameters
            ----------
            source : NonlinearConstraints | None
                Nonlinear constraint source of the problem, or None when the problem has none.

            Returns
            -------
            NonlinearConstraints | None
                Copy of ``source`` whose callbacks count into the ``constraints`` channel, or None.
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
        if isinstance(result, OptimizationResult):
            feasible = bool(problem.domain_contains(result.point)[0])
            captured_feasibility: bool | None = None
            # A NaN objective marks a run without an evaluated design: the budget denied the
            # initial batch. No design can be qualified, so no constraint query runs.
            # Bayesian feasibility evidence comes only from a
            # selected observation, so a denied fresh final observation also leaves it
            # unavailable. In both cases the solver already reports MAX_EVALUATIONS.
            evidence_unavailable = bool(np.isnan(result.objective_value))
            if isinstance(result, BayesianOptimizationResult):
                if (
                    evidence_unavailable
                    or result.selected_observation_index is None
                    or result.final_reevaluated is False
                ):
                    evidence_unavailable = True
                else:
                    # Select objective and constraint evidence by observation row.
                    # Fresh constraint-only measurements and coordinate matches can
                    # refer to different noisy observations at the same design.
                    captured_feasibility = bool(
                        result.selected_constraints.feasible(result.constraint_tolerance)[0]
                    )
            elif problem.evaluation_budget is not None and not evidence_unavailable:
                # Under a finite budget, reuse the newest verified observation of the returned
                # design (its constraint witness) from any earlier batch.
                for points, flags in reversed(verified_evidence):
                    matching = np.flatnonzero(np.all(points == result.point, axis=1))
                    if matching.size:
                        captured_feasibility = bool(flags[matching[0]])
                        break
                if incumbent is not None and np.array_equal(incumbent[0], result.point):
                    captured_feasibility = True
            qualification_denied = False
            if captured_feasibility is not None:
                feasible = feasible and captured_feasibility
            elif instrumented.has_constraints and feasible and not evidence_unavailable:
                try:
                    feasible = bool(instrumented.evaluate_constraints(result.point).feasible()[0])
                except EvaluationBudgetExceededError:
                    # The budget denied the final check, so feasibility is unavailable.
                    qualification_denied = True
            # Save the evaluation policy of the solver options, or the default policy when the
            # options define none. A result rebuilds its merit from this policy and its problem.
            controls = kwargs.get("options")
            evaluation = getattr(controls, "evaluation", EvaluationOptions())
            evaluation_options = (
                evaluation if result.evaluation_options is None else result.evaluation_options
            )

            if evidence_unavailable:
                # The solver set the budget status; a Bayesian solver also kept its loop status.
                result = replace(
                    result, feasible=None, success=False, evaluation_options=evaluation_options
                )
            elif qualification_denied:
                # A denied required query is a budget stop: the design stays, its feasibility is
                # unavailable, and solver_status keeps the nominal termination of the solver.
                result = replace(
                    result,
                    feasible=None,
                    success=False,
                    status=OptimizationStatus.MAX_EVALUATIONS,
                    solver_status=result.solver_status,
                    message=result.message
                    + " The evaluation budget denied the final feasibility check.",
                    evaluation_options=evaluation_options,
                )
            else:
                # This decorator owns the final feasibility verdict for every point method.
                # INFEASIBLE replaces only a converged status; budget and stop statuses stay.
                becomes_infeasible = result.converged and not feasible
                result = replace(
                    result,
                    feasible=feasible,
                    success=result.success and feasible,
                    status=OptimizationStatus.INFEASIBLE if becomes_infeasible else result.status,
                    solver_status=OptimizationStatus.INFEASIBLE
                    if becomes_infeasible
                    else result.solver_status,
                    message="The final design violates constraints."
                    if becomes_infeasible
                    else result.message,
                    evaluation_options=evaluation_options,
                )
            if isinstance(result, BayesianOptimizationResult):
                # A Bayesian result adds useful-completion evidence; it requires feasibility too.
                result = replace(
                    result,
                    useful_completion=bool(result.useful_completion) and result.feasible is True,
                )
        return replace(
            result,
            problem=problem if result.problem is instrumented else result.problem,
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
