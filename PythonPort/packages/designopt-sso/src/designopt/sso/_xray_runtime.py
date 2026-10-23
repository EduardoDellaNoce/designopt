"""Compute Box X-Ray projections and optimizations, and retain them in a session.

A session separates computation from acceptance. ``compute_projections`` and
``compute_optimization`` work on a copy of the domain and return a complete result record.
``commit_result`` accepts that record only when the domain inputs did not change in the
meantime. ``evaluate_projections`` and ``optimize`` do both steps. The application uses
the two steps separately, so that a background worker never changes the live session.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from designopt.core import RequirementSpace
from designopt.core.arrays import FloatArray, ImmutableArrayRecord, snapshot_value
from designopt.core.configuration import (
    ConfigurationCapture,
    capture_configuration,
    configuration_status,
)
from designopt.core.geometry import Box

from ._projection import KNOWN_NUMERIC_CHANNELS, _raise_if_cancelled, evaluate_projection_pair
from ._xray_domain import _DEFAULT_SAMPLES_PER_PLOT, XRayDomain, _positive_integer
from ._xray_export import (
    _export_npz,
    _export_results_table,
    _session_record,
    _validate_export_freshness,
)
from ._xray_types import XRayOptimizationWorkPlan, XRayWorkPlan
from .box import optimize_box
from .models import BoxOptimizationResult, BoxSsoOptions, OptimizationPhase, ProjectionEvaluation


@dataclass(frozen=True, slots=True, eq=False)
class XRayProjectionResult(ImmutableArrayRecord):
    """Store complete projection results and the inputs that produced them.

    The recorded inputs, the initial generator state, and the configuration identifiers
    describe how the results arose. This description is provenance.

    Attributes
    ----------
    projections : tuple[ProjectionEvaluation, ...]
        One record per pair, in pair order. Each record holds the samples, labels, scores,
        violated requirement indices, model rejections, the raw normalized deficits, the
        quantity activation mask in ``performance_active``, and the evaluator metadata in
        ``evaluator_output``. The metadata holds the raw measures and the other named
        numeric channels; the ``*_measure`` fields stay None so that the measures are
        stored once.
    work_plan : XRayWorkPlan
        Estimate admitted before sampling, refined with the numeric channel layout of the
        first evaluator batch.
    domain_identity, domain_revision : str, int
        Identity and revision of the producing domain.
    initial_rng_state : Mapping[str, object]
        State of the sampling generator before its first draw.
    evaluation_options : Mapping[str, object]
        Resolved sample count, batch size, requirement space, and marker color criterion
        (``"worst"`` or ``"random"``) of this computation.
    producing_configuration : ConfigurationCapture
        Declared domain and model inputs. Undeclared collaborator state stays unverifiable.
    """

    projections: tuple[ProjectionEvaluation, ...]
    work_plan: XRayWorkPlan
    domain_identity: str
    domain_revision: int
    initial_rng_state: Mapping[str, object]
    evaluation_options: Mapping[str, object]
    producing_configuration: ConfigurationCapture


@dataclass(frozen=True, slots=True, eq=False)
class XRayOptimizationResult(ImmutableArrayRecord):
    """Store a complete optimization and the solution box that it proposes.

    Attributes
    ----------
    optimization : BoxOptimizationResult
        Completed box solution space optimization.
    solution_box : Box
        Proposed solution box; ``commit_result`` installs it in the domain.
    work_plan : XRayOptimizationWorkPlan
        Estimate recorded before the optimizer started.
    domain_identity, domain_revision : str, int
        Identity and revision of the producing domain.
    producing_configuration : ConfigurationCapture
        Declared domain and model inputs that the optimizer used.
    """

    optimization: BoxOptimizationResult
    solution_box: Box
    work_plan: XRayOptimizationWorkPlan
    domain_identity: str
    domain_revision: int
    producing_configuration: ConfigurationCapture


@dataclass(slots=True, eq=False, weakref_slot=True)
class XRaySession:
    """Retain the accepted projection and optimization results of one domain.

    Committing means checking that a result belongs to the current domain inputs and then
    storing the complete result. A rejected result changes nothing, so a background
    computation can never leave a partial update.

    Sessions use identity equality and hashing, because a session is a changeable owner of
    results, not a value. A registry can therefore key a session by a weak reference, a
    reference that does not keep the session alive. The application uses such a registry to
    find the background worker of each session.

    Attributes
    ----------
    domain : XRayDomain
        Validated domain configuration.
    save_directory : Path | None
        Preferred export directory, or ``None``. It survives a domain reset.
    projection_result : XRayProjectionResult | None
        Accepted projection result, or ``None``.
    optimization_result : XRayOptimizationResult | None
        Accepted optimization result, or ``None``.
    optimization_configuration : ConfigurationCapture | None
        Domain inputs captured after the accepted optimization installed its box. The
        optimization stays current while the inputs match this capture.
    selected_values : FloatArray | None
        Design selected from the retained projections, or ``None``.
    selected_quantities : dict[str, object]
        Raw measures and deficits of that selected sample row.

    Notes
    -----
    A new projection result clears the selection, because a selection belongs to one
    retained sample set. ``is_current`` and ``result_configuration_status`` report whether
    retained results still belong to the current inputs.
    """

    domain: XRayDomain
    save_directory: Path | None = None
    projection_result: XRayProjectionResult | None = None
    optimization_result: XRayOptimizationResult | None = None
    optimization_configuration: ConfigurationCapture | None = None
    selected_values: FloatArray | None = None
    selected_quantities: dict[str, object] = field(default_factory=dict)

    @property
    def projections(self) -> tuple[ProjectionEvaluation, ...]:
        """Return the accepted projections in pair order, or an empty tuple."""
        return () if self.projection_result is None else self.projection_result.projections

    @property
    def optimization(self) -> BoxOptimizationResult | None:
        """Return the accepted optimization, or ``None``."""
        return None if self.optimization_result is None else self.optimization_result.optimization

    def bind_domain(self, domain: XRayDomain) -> None:
        """Bind ``domain``; clear the results when it is a different domain.

        A copy of the same domain (equal identity) keeps the results, whose freshness the
        session then checks against the copy.

        Parameters
        ----------
        domain : XRayDomain
            Domain that the session uses for later computations and freshness checks.

        Raises
        ------
        TypeError
            If ``domain`` is not an ``XRayDomain``.
        """
        if not isinstance(domain, XRayDomain):
            raise TypeError("domain must be XRayDomain")
        if domain.identity != self.domain.identity:
            self.reset_for_new_domain(domain)
        else:
            self.domain = domain

    def reset_for_new_domain(self, domain: XRayDomain | None = None) -> None:
        """Clear all results and the selection, keep the save directory, and bind ``domain``.

        Results of an earlier model cannot describe replacement inputs.

        Parameters
        ----------
        domain : XRayDomain | None, optional
            Replacement domain. ``None`` keeps the current domain and clears only the results
            and the selection.
        """
        if domain is not None:
            self.domain = domain
        self.projection_result = None
        self.discard_optimization()
        self.selected_values = None
        self.selected_quantities.clear()

    def discard_optimization(self) -> None:
        """Remove the accepted optimization; keep the solution box and the projections.

        A later combined archive can then include current projections without obsolete
        optimization evidence.
        """
        self.optimization_result = None
        self.optimization_configuration = None

    def evaluate_projections(
        self,
        *,
        number_samples: int | None = None,
        maximum_evaluation_batch_size: int = 10_000,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | int | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[ProjectionEvaluation, ...]:
        """Compute the configured projections, commit them, and return them.

        An error or a cancellation keeps the previous results.

        Parameters
        ----------
        number_samples : int | None
            Samples per pair. ``None`` uses the domain setting and then 3,000.
        maximum_evaluation_batch_size : int, default=10000
            Positive maximum number of rows of one evaluator call.
        requirement_space : RequirementSpace
            Rule that combines performance and physical-feasibility labels.
        rng : numpy.random.Generator | int | None
            Sampling generator, an integer seed for ``numpy.random.default_rng``, or ``None``
            for an unseeded generator.
        cancel_requested : callable, optional
            Zero-argument cancellation function, as in :meth:`compute_projections`.
        progress_callback : callable, optional
            Called as ``progress_callback(completed_pairs, total_pairs)`` after each pair.

        Returns
        -------
        tuple[ProjectionEvaluation, ...]
            The committed projections in pair order.

        Raises
        ------
        XRayEvaluationCancelledError
            If ``cancel_requested`` returns True.
        TypeError
            If a count has a wrong type.
        ValueError
            If a count is not positive, the pairs times the samples per pair exceed
            2,000,000, or the result is stale when it is computed or committed.
        """
        result = self.compute_projections(
            number_samples=number_samples,
            maximum_evaluation_batch_size=maximum_evaluation_batch_size,
            requirement_space=requirement_space,
            rng=rng,
            cancel_requested=cancel_requested,
            progress_callback=progress_callback,
        )
        self.commit_result(result)
        return self.projections

    def compute_projections(
        self,
        *,
        number_samples: int | None = None,
        maximum_evaluation_batch_size: int = 10_000,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | int | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> XRayProjectionResult:
        """Compute the configured projections without changing the session.

        Parameters
        ----------
        number_samples : int | None
            Samples per pair. ``None`` uses the domain setting and then 3,000.
        maximum_evaluation_batch_size : int, default=10000
            Maximum rows of one evaluator call.
        requirement_space : RequirementSpace
            Rule that combines performance and physical-feasibility labels.
        rng : numpy.random.Generator | int | None
            Sampling generator. ``None`` creates an unseeded generator.
            An integer seed creates a new generator through ``numpy.random.default_rng``.
        cancel_requested : callable, optional
            Zero-argument function checked before and after each pair and before each
            batch. True raises :class:`XRayEvaluationCancelledError`.
        progress_callback : callable, optional
            Called as ``progress_callback(completed_pairs, total_pairs)`` after each pair.

        Returns
        -------
        XRayProjectionResult
            Complete projections bound to the producing inputs.

        Raises
        ------
        ValueError
            If the pairs times the samples per pair exceed 2,000,000, before any sample is
            drawn, or if a declared input changes during the computation.

        Notes
        -----
        Each pair samples its two coordinates over the design space and the other
        coordinates inside the solution box, as
        :func:`designopt.sso.plotting.evaluate_selective_projection` does. The
        evaluator is :meth:`XRayDomain.limit_evaluator`, which applies the declared limits of
        every quantity. The evaluator runs in bounded row batches. The first batch fixes the
        numeric channel layout, which refines the diagnostic memory estimate. Each row
        gets a performance label, a physical-feasibility label, a model-rejection flag,
        and the one-based index of the violated requirement that colors it. The domain's
        ``marker_colors_criterion`` selects that index: ``"worst"`` takes the largest
        deficit, and ``"random"`` draws one violated requirement from ``rng``, after the
        samples of the same pair. ``None`` computes with ``"worst"``. The result records the
        criterion that it used in ``evaluation_options``.

        Quantity activation is a labeling decision, not a model result. The records keep the
        raw deficits, so an inactive quantity keeps its finite margin for inspection and
        export. The activation mask decides the labels, the scores, and the violation
        indices. A positive-infinity deficit stays a model rejection in every column, and
        every physical deficit always decides feasibility.

        The computation uses a copy of the domain. A declared input that changes during the
        computation makes the result stale, and this method rejects it.
        """
        domain = self.domain.snapshot()
        producing_configuration = capture_configuration(domain)
        count = domain.number_samples_per_plot if number_samples is None else number_samples
        count = _positive_integer(
            _DEFAULT_SAMPLES_PER_PLOT if count is None else count, "number_samples"
        )
        batch_size = _positive_integer(
            maximum_evaluation_batch_size, "maximum_evaluation_batch_size"
        )
        requirement_space = RequirementSpace.parse(requirement_space)
        marker_colors_criterion = cast(
            Literal["worst", "random"], domain.marker_colors_criterion or "worst"
        )
        base_plan = domain.plan_workload(count)
        generator = np.random.default_rng(rng)
        initial_rng_state = cast(
            Mapping[str, object], snapshot_value(generator.bit_generator.state)
        )
        evaluator = domain.limit_evaluator()
        active = domain._active_mask()
        solution_box = domain.solution_box
        design_space = domain.design_space
        previous_numeric_bytes = _retained_numeric_bytes(self.projections)
        work_plan = base_plan
        channel_schema: dict[str, tuple[int, np.dtype[Any]]] | None = None

        def admit_channels(schema: Mapping[str, tuple[int, np.dtype[Any]]]) -> None:
            """Refine the diagnostic memory estimate from the first numeric channel layout.

            Every later batch must have the same layout. The estimate counts four full
            numeric sets, two returned batches, and the previous result, because batch
            results, combined arrays, record copies, and the old result can coexist. No
            limit checks the estimate.
            """
            nonlocal work_plan, channel_schema
            if channel_schema is not None:
                if schema != channel_schema:
                    raise ValueError("evaluator numeric channel schema must remain consistent")
                return
            channel_schema = dict(schema)
            numeric_per_row = sum(width * dtype.itemsize for width, dtype in schema.values())
            numeric_bytes = numeric_per_row * base_plan.sample_count
            chunk_bytes = numeric_per_row * min(count, batch_size)
            work_plan = replace(
                base_plan,
                memory_estimate_bytes=base_plan.memory_estimate_bytes
                + 4 * numeric_bytes
                + 2 * chunk_bytes
                + previous_numeric_bytes,
                export_byte_estimate=base_plan.export_byte_estimate + 5 * numeric_bytes,
                numeric_channel_layout=tuple(
                    (name, width, dtype.itemsize) for name, (width, dtype) in schema.items()
                ),
                retained_numeric_bytes=numeric_bytes,
                temporary_numeric_bytes=3 * numeric_bytes
                + 2 * chunk_bytes
                + previous_numeric_bytes,
            )

        projections: list[ProjectionEvaluation] = []
        for pair_index, pair in enumerate(domain.desired_pairs):
            _raise_if_cancelled(cancel_requested)
            pair_result = evaluate_projection_pair(
                evaluator,
                solution_box,
                design_space,
                pair,
                count,
                generator,
                batch_size=batch_size,
                sampling_method=domain.sampling_method,
                sampling_options=domain.sampling_options,
                requirement_space=requirement_space,
                performance_active=active if active.size else None,
                marker_colors_criterion=marker_colors_criterion,
                admit_channels=admit_channels,
                cancel_requested=cancel_requested,
            )
            _raise_if_cancelled(cancel_requested)
            evaluation = pair_result.evaluation
            projections.append(
                ProjectionEvaluation(
                    pair,
                    pair_result.samples,
                    pair_result.score,
                    pair_result.is_good,
                    pair_result.is_feasible,
                    pair_result.requirement_violated,
                    design_space,
                    solution_box,
                    performance_deficit=evaluation.performance_deficit,
                    physical_feasibility_deficit=evaluation.physical_feasibility_deficit,
                    evaluator_output=evaluation.metadata,
                    performance_active=pair_result.performance_active,
                    model_rejected=pair_result.model_rejected,
                )
            )
            if progress_callback is not None:
                progress_callback(pair_index + 1, len(domain.desired_pairs))
        if configuration_status(capture_configuration(domain), producing_configuration)[
            "inputs_changed"
        ]:
            raise ValueError("stale XRay result: declared inputs changed during evaluation")
        return XRayProjectionResult(
            tuple(projections),
            work_plan,
            domain.identity,
            domain.revision,
            initial_rng_state,
            cast(
                Mapping[str, object],
                snapshot_value(
                    {
                        "number_samples": count,
                        "maximum_evaluation_batch_size": batch_size,
                        "requirement_space": str(requirement_space),
                        "marker_colors_criterion": marker_colors_criterion,
                    }
                ),
            ),
            producing_configuration,
        )

    def optimize(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> BoxOptimizationResult:
        """Optimize the solution box, commit the proposed box, and return the optimization.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Optimization options. ``None`` uses the domain's ``optimization_options``.
        rng : numpy.random.Generator | int | None
            Generator of the optimizer samples.
            An integer seed creates a new generator through ``numpy.random.default_rng``.

        Returns
        -------
        BoxOptimizationResult
            Candidate box, iteration evidence, effective options, and stopping reason.

        Notes
        -----
        The optimizer grows and trims a box from sampled requirement evidence. Its box is
        neither a best design nor a proof that every design in the box is acceptable.
        """
        result = self.compute_optimization(options=options, rng=rng)
        self.commit_result(result)
        return result.optimization

    def compute_optimization(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> XRayOptimizationResult:
        """Optimize the solution box of a domain copy without changing the session.

        Record the work plan, run :func:`designopt.sso.box.optimize_box` on the active
        requirements of :meth:`XRayDomain.effective_evaluator`, and check that the proposed
        box lies inside the design space. A declared input that changes during the
        optimization rejects the result.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Optimization options. ``None`` uses the domain's ``optimization_options`` and
            then the ``BoxSsoOptions`` defaults.
        rng : numpy.random.Generator | int | None
            Generator of the optimizer samples, an integer seed for
            ``numpy.random.default_rng``, or ``None`` for an unseeded generator.

        Returns
        -------
        XRayOptimizationResult
            Optimization, proposed solution box, work plan, and the producing domain
            identity, revision, and configuration capture.

        Raises
        ------
        TypeError
            If ``options`` is neither ``BoxSsoOptions`` nor ``None``.
        ValueError
            If the proposed box leaves the design space, or a declared input changed during
            the optimization.
        """
        domain = self.domain.snapshot()
        producing_configuration = capture_configuration(domain)
        selected_options = self._selected_optimization_options(options)
        work_plan = self.plan_optimization(selected_options)
        optimization = optimize_box(
            domain.effective_evaluator(),
            domain.solution_box,
            domain.design_space,
            options=selected_options,
            rng=rng,
        )
        domain._solution_variables(optimization.candidate_box)
        if configuration_status(capture_configuration(domain), producing_configuration)[
            "inputs_changed"
        ]:
            raise ValueError("stale XRay result: declared inputs changed during optimization")
        return XRayOptimizationResult(
            optimization,
            optimization.candidate_box,
            work_plan,
            domain.identity,
            domain.revision,
            producing_configuration,
        )

    def commit_result(self, result: XRayProjectionResult | XRayOptimizationResult) -> None:
        """Accept a complete result when it still belongs to the current domain inputs.

        Parameters
        ----------
        result : XRayProjectionResult | XRayOptimizationResult
            Complete result from :meth:`compute_projections` or :meth:`compute_optimization`.

        Raises
        ------
        TypeError
            If ``result`` is not an X-Ray engine result.
        ValueError
            If the domain identity, its revision, or a declared input differs from the
            producing inputs.

        Notes
        -----
        All checks run before the first change. A projection result replaces the retained
        projections and clears the selection. An optimization result installs its box and
        then captures the inputs again; its freshness compares against that capture.
        Call this method on the thread that owns the session; it creates no lock.
        """
        if not isinstance(result, (XRayProjectionResult, XRayOptimizationResult)):
            raise TypeError("result must be an XRay engine result")
        if (result.domain_identity, result.domain_revision) != (
            self.domain.identity,
            self.domain.revision,
        ):
            raise ValueError("stale XRay result: domain identity or revision changed")
        if configuration_status(capture_configuration(self.domain), result.producing_configuration)[
            "inputs_changed"
        ]:
            raise ValueError("stale XRay result: declared model configuration changed")
        if isinstance(result, XRayProjectionResult):
            self.projection_result = result
            self.selected_values = None
            self.selected_quantities.clear()
        else:
            self.domain.set_solution_box(result.solution_box)
            self.optimization_result = result
            self.optimization_configuration = capture_configuration(self.domain)

    def is_current(self, kind: str = "projection") -> bool:
        """Return whether a retained result of ``kind`` belongs to the current inputs.

        Parameters
        ----------
        kind : {"projection", "optimization"}
            Result group to check.

        Returns
        -------
        bool
            False when no result is retained, the domain identity or revision differs, or
            a declared input changed. Undeclared collaborator state cannot make it False.

        Notes
        -----
        A projection result records its producing identity and revision. The capture after
        an accepted optimization holds the identity and the revision after the box change.
        """
        if kind == "projection":
            result = self.projection_result
            if result is None or (result.domain_identity, result.domain_revision) != (
                self.domain.identity,
                self.domain.revision,
            ):
                return False
        elif kind == "optimization":
            if self.optimization_result is None:
                return False
        else:
            raise ValueError("kind must be projection or optimization")
        return not self.result_configuration_status(kind)["inputs_changed"]

    def result_configuration_status(self, kind: str = "projection") -> dict[str, bool | str]:
        """Compare the current inputs with the producing inputs of a retained result.

        Parameters
        ----------
        kind : {"projection", "optimization"}
            Result group to compare.

        Returns
        -------
        dict[str, bool | str]
            Known input changes, matching flags, verification confidence, and whether a
            producing record exists. See
            :func:`designopt.core.configuration.configuration_status`.

        Notes
        -----
        An undeclared model reference stays unverifiable. A declared model coefficient
        edit counts as a change; a counter that the model does not declare does not.
        """
        if kind == "projection":
            producing = (
                None
                if self.projection_result is None
                else self.projection_result.producing_configuration
            )
        elif kind == "optimization":
            producing = self.optimization_configuration
        else:
            raise ValueError("kind must be projection or optimization")
        return configuration_status(capture_configuration(self.domain), producing)

    def plan_optimization(
        self,
        options: BoxSsoOptions | None = None,
    ) -> XRayOptimizationWorkPlan:
        """Estimate the work of one box optimization before it starts.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Explicit options, or ``None`` for the domain options and then the defaults.

        Returns
        -------
        XRayOptimizationWorkPlan
            Evaluator rows, largest batch, and memory estimate of both phases.

        Raises
        ------
        TypeError
            If ``options`` is neither ``BoxSsoOptions`` nor ``None``.
        ValueError
            If the options are invalid, for example inconsistent phase iteration limits.

        Notes
        -----
        A phase schedule shorter than its iteration count repeats its last entry. The
        evaluation caps bound the scheduled rows: exploration rows by the exploration and
        total caps, consolidation rows by the consolidation cap and the rest of the total cap.
        The bound is an upper estimate, because whole-batch admission can leave part of a cap
        unused. The memory estimate counts the sample batch, the labels, the trimming copies,
        and the retained iteration diagnostics. Memory inside the evaluator and retained
        evaluator metadata (``save_evaluation``, ``save_evaluation_output``) are excluded.
        The plan is a diagnostic record: no row or memory limit rejects the optimization,
        and the optimizer's own evaluation caps report the evaluation-limit status. The plan
        reports no enforced hard deadline: an in-process worker cannot stop evaluator code.
        """
        selected = self._selected_optimization_options(options)
        exploration, consolidation = selected.phase_iterations()

        def phase_estimate(phase: OptimizationPhase, iterations: int) -> tuple[int, int]:
            """Return the evaluator rows and the largest batch of one phase."""
            if iterations == 0:
                return 0, 0
            schedule = (
                selected.exploration_samples
                if phase is OptimizationPhase.EXPLORATION
                else selected.consolidation_samples
            )
            effective = selected.number_samples if schedule is None else schedule
            if isinstance(effective, int):
                return effective * iterations, effective
            used = min(iterations, len(effective))
            total = sum(effective[:used])
            if iterations > len(effective):
                total += (iterations - len(effective)) * effective[-1]
            return total, max(effective[:used])

        exploration_rows, exploration_batch = phase_estimate(
            OptimizationPhase.EXPLORATION, exploration
        )
        consolidation_rows, consolidation_batch = phase_estimate(
            OptimizationPhase.CONSOLIDATION, consolidation
        )
        # Evaluation caps never change the iteration limits; they stop a phase whose next
        # whole batch does not fit. Each cap therefore bounds the rows of the schedule.
        if selected.maximum_exploration_evaluations is not None:
            exploration_rows = min(exploration_rows, selected.maximum_exploration_evaluations)
        if selected.maximum_consolidation_evaluations is not None:
            consolidation_rows = min(consolidation_rows, selected.maximum_consolidation_evaluations)
        if selected.maximum_function_evaluations is not None:
            exploration_rows = min(exploration_rows, selected.maximum_function_evaluations)
            consolidation_rows = min(
                consolidation_rows, selected.maximum_function_evaluations - exploration_rows
            )
        evaluations = exploration_rows + consolidation_rows
        largest_batch = max(exploration_batch, consolidation_batch)
        variables = len(self.domain.variables)
        quantities = len(self.domain.quantities_of_interest)
        iterations = exploration + consolidation
        temporary_bytes = largest_batch * (64 * (variables + quantities + 8))
        retained_bytes = iterations * (1_024 + 32 * variables)
        if selected.save_evaluated_samples:
            retained_bytes += evaluations * variables * 8
        if any(
            (
                selected.save_design_score,
                selected.save_is_good_performance,
                selected.save_is_physically_feasible,
                selected.save_is_acceptable,
                selected.save_is_useful,
            )
        ):
            retained_bytes += evaluations * 64
        if selected.save_candidate_box_before_trim or selected.save_candidate_box_after_trim:
            retained_bytes += iterations * variables * 32
        return XRayOptimizationWorkPlan(
            exploration,
            consolidation,
            evaluations,
            largest_batch,
            temporary_bytes + retained_bytes,
            hard_deadline_enforced=False,
        )

    def _selected_optimization_options(self, options: BoxSsoOptions | None) -> BoxSsoOptions:
        """Return explicit options, else the domain options, else the defaults.

        The planner and the optimizer use this one rule, so they see the same options.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Explicit options, or ``None`` to use the domain options.

        Returns
        -------
        BoxSsoOptions
            ``options`` when given. Otherwise the domain ``BoxSsoOptions``, the domain
            mapping translated by :func:`designopt.sso.batch.sso_stochastic_options`, or the
            defaults.

        Raises
        ------
        TypeError
            If ``options`` is neither ``BoxSsoOptions`` nor ``None``.
        """
        if options is not None:
            if not isinstance(options, BoxSsoOptions):
                raise TypeError("options must be BoxSsoOptions or None")
            return options
        configured = self.domain.optimization_options
        if isinstance(configured, BoxSsoOptions):
            return configured
        if isinstance(configured, Mapping):
            from .batch import sso_stochastic_options

            return cast(BoxSsoOptions, sso_stochastic_options("box", configured))
        return BoxSsoOptions()

    def validate_export(self, *, include_optimization: bool = True) -> None:
        """Reject an export of stale results.

        Parameters
        ----------
        include_optimization : bool
            True for a combined archive, which also needs a current optimization. False
            for a projection table.

        Raises
        ------
        ValueError
            If a retained result that the export includes is stale.
        """
        _validate_export_freshness(self, include_optimization=include_optimization)

    def export_npz(self, filename: str | Path) -> Path:
        """Write the bounds, the current results, and the session record to an archive.

        The archive is a compressed NumPy (NPZ) file. Destination and freshness checks run
        before writing. The file is written beside the destination and then renamed, so a
        failure leaves the destination absent.

        Parameters
        ----------
        filename : str | Path
            Destination of the new archive. It must not exist.

        Returns
        -------
        Path
            Path of the written archive.

        Raises
        ------
        FileExistsError
            If the destination exists. An export never replaces earlier evidence.
        TypeError
            If an archive member has an object data type.
        ValueError
            If a retained result is stale.
        """
        return _export_npz(self, filename)

    def export_results_table(self, filename: str | Path) -> Path:
        """Write one comma-separated values (CSV) row per sample of the current projections.

        Columns are the design values, the raw measures, the deficits, and the labels.
        A heading that starts with a spreadsheet formula character gets an apostrophe.
        The table is written to a temporary file and then renamed, so a failure leaves no
        partial table.

        Parameters
        ----------
        filename : str | Path
            Destination of the new table. It must not exist.

        Returns
        -------
        Path
            Path of the written table.

        Raises
        ------
        RuntimeError
            If no projections were evaluated.
        FileExistsError
            If the destination exists. An export never replaces earlier evidence.
        ValueError
            If the projections are stale.
        """
        return _export_results_table(self, filename)

    def session_record(self) -> dict[str, object]:
        """Return a portable record of the inputs, results, and their freshness.

        The record is compatible with strict JavaScript Object Notation (JSON). Tags
        distinguish unavailable values from NaN and infinity. Callable references are
        names only; they cannot reproduce hidden state.

        Returns
        -------
        dict[str, object]
            JSON-compatible record of the domain inputs, the retained results, and their
            freshness status.
        """
        return _session_record(self)


def _retained_numeric_bytes(projections: tuple[ProjectionEvaluation, ...]) -> int:
    """Count the bytes of the retained arrays that coexist with a replacement result.

    Count the samples, scores, labels, requirement indices, model rejections, deficits,
    and the known numeric channels of the evaluator metadata. Each array object counts
    once; views of one buffer can still count more than once, which keeps the count
    conservative. Other metadata and display state are excluded.

    Parameters
    ----------
    projections : tuple[ProjectionEvaluation, ...]
        Retained projections, possibly empty.

    Returns
    -------
    int
        Nonnegative byte count of the distinct retained array objects.
    """
    arrays: list[np.ndarray] = []
    for projection in projections:
        arrays.extend(
            np.asarray(getattr(projection, name))
            for name in ("samples", "score", "is_good", "is_feasible", "requirement_violated")
        )
        for name in ("model_rejected", "performance_deficit", "physical_feasibility_deficit"):
            value = getattr(projection, name)
            if value is not None:
                arrays.append(np.asarray(value))
        metadata = projection.evaluator_output
        for name in KNOWN_NUMERIC_CHANNELS:
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is not None:
                arrays.append(np.asarray(value))
    return sum(array.nbytes for array in {id(array): array for array in arrays}.values())
