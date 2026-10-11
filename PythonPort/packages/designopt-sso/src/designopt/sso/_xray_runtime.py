"""Compute Box X-Ray results and retain session state without a display.

Provide projection sampling, optimization, result commitment, work plans, and export
entry points.

Notes
-----
Compute against copied domain inputs. Bind completed results to an identity and
revision before replacing accepted session evidence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord, as_float_array, snapshot_value
from designopt.core.configuration import (
    ConfigurationCapture,
    capture_configuration,
    configuration_status,
)

from ._xray_domain import XRayDomain, _positive_integer
from ._xray_evaluator import KNOWN_NUMERIC_CHANNELS, evaluate_projection_batches
from ._xray_types import (
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRayWorkPlan,
)
from .box import optimize_box
from .evaluation import label_evaluation
from .models import (
    Box,
    BoxOptimizationResult,
    BoxSsoOptions,
    FloatArray,
    OptimizationPhase,
    ProjectionEvaluation,
    RequirementSpace,
)


@dataclass(frozen=True, slots=True, eq=False)
class XRayProjectionResult(ImmutableArrayRecord):
    """Store projection results and the configuration that produced them.

    Keep projection and evaluation records in pair order, with effective options,
    generator state, and the admitted work plan.

    Inputs, initial generator state, and configuration identifiers record how these results arose.
    Such producing information is provenance.

    Attributes
    ----------
    projections : tuple[ProjectionEvaluation, ...]
        Completed projections in configured pair order.
    evaluation_data : tuple[object, ...]
        Evaluation records aligned with ``projections``.
    work_plan : XRayWorkPlan
        Base estimate admitted before sampling, refined to account for known
        response column layouts before retaining or combining evaluator output arrays.
    domain_identity, domain_revision : str, int
        Identity and revision of the inputs that produced this result. Commitment checks both
        values.
    initial_rng_state : Mapping[str, object]
        Independent saved state of the generator used for projection sampling,
        recorded before its first draw.
    evaluation_options : Mapping[str, object]
        Resolved sample count, chunk size and requirement space used by this
        operation, independently of configured defaults.
    producing_configuration : ConfigurationCapture
        Declared model and domain inputs plus their verification confidence. Hidden
        collaborator state remains unverifiable.

    Notes
    -----
    Read-only numeric records separate computation from session updates. Identity and
    revision checks prevent a later configuration from accepting earlier results.
    """

    projections: tuple[ProjectionEvaluation, ...]
    evaluation_data: tuple[object, ...]
    work_plan: XRayWorkPlan
    domain_identity: str
    domain_revision: int
    initial_rng_state: Mapping[str, object]
    evaluation_options: Mapping[str, object]
    producing_configuration: ConfigurationCapture


@dataclass(frozen=True, slots=True, eq=False)
class XRayOptimizationResult(ImmutableArrayRecord):
    """Store completed optimization and its proposed solution box.

    Include the admitted work plan and originating domain identity and revision.

    Attributes
    ----------
    optimization : BoxOptimizationResult
        Completed box solution space optimization result.
    solution_box : Box
        Candidate box proposed by the completed optimization.
    work_plan : XRayOptimizationWorkPlan
        Validated estimate that preceded optimizer submission.
    domain_identity, domain_revision : str, int
        Identity and revision of the inputs that produced this result. Commitment checks both
        values.
    producing_configuration : ConfigurationCapture
        Captured domain and declared model inputs used by optimization.

    Notes
    -----
    The result remains separate from accepted domain bounds until commitment validates
    which domain produced the result and applies the candidate box.
    """

    optimization: BoxOptimizationResult
    solution_box: Box
    work_plan: XRayOptimizationWorkPlan
    domain_identity: str
    domain_revision: int
    producing_configuration: ConfigurationCapture


@dataclass(slots=True)
class XRaySession:
    """Retain model results, selected values, and the save directory for one domain.

    Evaluate projections or optimize a solution box from accepted domain inputs. Keep
    result records and their producing configuration identifiers.
    Committing means checking the producing configuration and accepting complete results into this
    session.
    It creates no partial result updates, which lets background calculations preserve the previous
    accepted results.

    Attributes
    ----------
    domain : XRayDomain
        Validated Box X-Ray domain configuration.
    projections : tuple[ProjectionEvaluation, ...]
        Projection evaluations keyed or ordered by selected variable pair.
    evaluation_data : tuple[object, ...]
        Ordered evaluation data retained for downstream processing.
    optimization : BoxOptimizationResult | None
        Optional retained box-optimization result.
    save_directory : Path | None
        Directory used for saved session artifacts, or ``None`` when unsaved.
    selected_values : FloatArray | None
        Last design vector selected from retained projections, or None after their replacement.
    selected_quantities : dict[str, object]
        Raw measures and deficits for that same retained sample row. Cleared on replacement.
        If inputs change before replacement, projection freshness also describes this selection.
    last_work_plan : XRayWorkPlan | None
        Validated estimate for the most recently committed projection result.
    last_optimization_work_plan : XRayOptimizationWorkPlan | None
        Validated estimate for the most recently committed optimization.
    projection_rng_state : Mapping[str, object] | None
        Generator state captured before the committed projection operation.
    projection_evaluation_options : Mapping[str, object] | None
        Resolved inputs of the committed projection operation.
    projection_configuration, optimization_configuration : ConfigurationCapture | None
        Captured inputs associated with retained evidence. Optimization configuration
        includes its accepted returned bounds so its own update does not make it stale.
    optimization_input_configuration : ConfigurationCapture | None
        Original inputs passed to optimization, before accepting its returned bounds.

    Notes
    -----
    Computation uses domain snapshots. Commitment checks identity and revision before
    storing results.
    Separating computation from commitment supports background work without partially
    replacing retained evidence.
    The save directory survives a domain reset; model-dependent results and selections do
    not.
    """

    domain: XRayDomain
    projections: tuple[ProjectionEvaluation, ...] = ()
    evaluation_data: tuple[object, ...] = ()
    optimization: BoxOptimizationResult | None = None
    save_directory: Path | None = None
    selected_values: FloatArray | None = None
    selected_quantities: dict[str, object] = field(default_factory=dict)
    last_work_plan: XRayWorkPlan | None = None
    last_optimization_work_plan: XRayOptimizationWorkPlan | None = None
    projection_rng_state: Mapping[str, object] | None = None
    projection_evaluation_options: Mapping[str, object] | None = None

    projection_revision: int | None = None
    optimization_revision: int | None = None
    projection_domain_identity: str | None = None
    optimization_domain_identity: str | None = None
    projection_configuration: ConfigurationCapture | None = None
    optimization_configuration: ConfigurationCapture | None = None
    optimization_input_configuration: ConfigurationCapture | None = None

    def bind_domain(self, domain: XRayDomain) -> None:
        """Bind the requested domain to this session.

        Reject non-domain inputs. If its identity differs, clear old results and selection
        state while retaining the save directory.

        Notes
        -----
        Domain identity distinguishes a replacement model from a copied view of the same
        model. Matching identities keep retained evidence for freshness checks.
        """
        if not isinstance(domain, XRayDomain):
            raise TypeError("domain must be XRayDomain")
        if domain.identity != self.domain.identity:
            self.reset_for_new_domain(domain)
        else:
            self.domain = domain

    def reset_for_new_domain(self, domain: XRayDomain | None = None) -> None:
        """Clear model-dependent state and retain the save directory.

        If a domain is supplied, bind it. Remove projection, optimization, selection, work
        plan, and operation metadata.

        Parameters
        ----------
        domain : XRayDomain | None
            Validated Box X-Ray domain configuration.

        Notes
        -----
        Results from the earlier model cannot be associated with replacement inputs.
        Preserving the save directory keeps the user's output preference.
        """

        if domain is not None:
            self.domain = domain
        self.projections = ()
        self.evaluation_data = ()
        self.optimization = None
        self.projection_revision = None
        self.optimization_revision = None
        self.projection_domain_identity = None
        self.optimization_domain_identity = None
        self.projection_configuration = None
        self.optimization_configuration = None
        self.optimization_input_configuration = None
        self.last_work_plan = None
        self.last_optimization_work_plan = None
        self.projection_rng_state = None
        self.projection_evaluation_options = None
        self.selected_values = None
        self.selected_quantities.clear()

    def discard_optimization(self) -> None:
        """Remove retained optimization results without changing accepted bounds or projections.

        Clear the recorded domain identity for optimization and its work plan. Keep manual edits and
        projection
        revisions.

        Notes
        -----
        A later combined archive can include current projections without also including
        obsolete optimization evidence.
        """
        self.optimization = None
        self.optimization_revision = None
        self.optimization_domain_identity = None
        self.last_optimization_work_plan = None
        self.optimization_configuration = None
        self.optimization_input_configuration = None

    def evaluate_projections(
        self,
        *,
        number_samples: int | None = None,
        maximum_evaluation_batch_size: int = 10_000,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[ProjectionEvaluation, ...]:
        """Evaluate configured variable-pair projections and commit the complete result.

        Use domain sampling settings and the requested count, batch size, requirement space,
        and random generator.

        Parameters
        ----------
        number_samples : int | None
            Positive sample count for each selected variable pair. ``None``
            uses the domain setting and then a 3,000-sample fallback.
        maximum_evaluation_batch_size : int, default=10000
            Maximum rows sent to an evaluator that processes one design per row per call,
            independently
            of the total-work cap in the domain resource policy.
        requirement_space : RequirementSpace
            Policy used to combine performance and feasibility labels.
        rng : np.random.Generator | None
            Random generator whose state is advanced by operations that draw random samples.
        cancel_requested : callable, optional
            Zero-argument configured function checked before and after every projection
            evaluation. Returning true aborts without replacing retained session
            results.
        progress_callback : callable, optional
            Called as ``progress_callback(completed_pairs, total_pairs)`` after
            each completed projection.

        Returns
        -------
        tuple[ProjectionEvaluation, ...]
            Projection evaluations in the selected variable-pair order.

        Notes
        -----
        compute_projections returns a complete result before commit_result replaces retained
        evidence. Errors or cancellation keep previous session results unchanged.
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
        rng: np.random.Generator | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> XRayProjectionResult:
        """Compute complete projection results without replacing session evidence.

        Copy numeric configuration before sampling. Evaluate each selected pair, retain
        aligned channels, and return a configuration-bound result.
        Use the requested count or domain count, then 3,000. Check cancellation around
        projections and batches; report completed pairs through progress_callback.
        A channel is a named array of measures, deficits, normalization factors, or other numeric
        output.
        Its schema specifies columns and element data type. All channels preserve one row per
        sample.

        Notes
        -----
        For each pair, sample its coordinates over the design space and remaining coordinates
        within the solution box.
        Validate numeric channels in bounded row batches. Refine allocation estimates from the
        first response schema before retaining arrays.
        Label performance and physical feasibility with the selected requirement space. Record
        the worst violated requirement as a one-based index.
        The result records the initial random number generator state, effective options,
        identity, and revision.
        commit_result rejects a different or edited domain. Arbitrary configured function
        allocations and
        hidden changeable state remain caller owned.
        """
        domain = self.domain.snapshot()
        producing_configuration = capture_configuration(domain)
        count = domain.number_samples_per_plot if number_samples is None else number_samples
        if count is None:
            count = 3_000
        count = _positive_integer(count, "number_samples")
        batch_size = _positive_integer(
            maximum_evaluation_batch_size, "maximum_evaluation_batch_size"
        )
        requirement_space = RequirementSpace.parse(requirement_space)
        work_plan = domain.plan_workload(count)
        generator = np.random.default_rng() if rng is None else rng
        initial_rng_state = cast(
            Mapping[str, object], snapshot_value(generator.bit_generator.state)
        )
        evaluator = domain.effective_evaluator()
        output: list[ProjectionEvaluation] = []
        evaluations: list[object] = []
        solution_box = domain.solution_box
        design_space = domain.design_space
        total_pairs = len(domain.desired_pairs)
        base_plan = work_plan
        previous_numeric_bytes = _retained_projection_numeric_bytes(
            self.projections, self.evaluation_data
        )
        channel_schema: dict[str, tuple[int, np.dtype[Any]]] | None = None

        def admit_channels(schema: Mapping[str, tuple[int, np.dtype[Any]]]) -> None:
            """Validate storage of numeric output arrays before copying or combining batches.

            Require every later batch column layout to match the first. Refine work_plan using
            widths,
            element sizes, and existing retained arrays.

            Notes
            -----
            Conservative multipliers cover coexisting chunk results, combined arrays, and
            read-only copies. Revalidate the enlarged plan before retention.
            """
            nonlocal work_plan, channel_schema
            if channel_schema is not None:
                if schema != channel_schema:
                    raise ValueError("evaluator numeric channel schema must remain consistent")
                return
            channel_schema = dict(schema)
            numeric_per_row = sum(width * dtype.itemsize for width, dtype in schema.values())
            # Batch results, combined arrays, and read-only deficit copies can coexist.
            # Count four full numeric sets and two returned batches to conservatively
            # bound library-owned copies across all projection pairs.
            numeric_bytes = numeric_per_row * work_plan.sample_count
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
            work_plan.validate(domain.resource_limits)

        for pair_index, pair in enumerate(domain.desired_pairs):
            if cancel_requested is not None and cancel_requested():
                raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")
            lower = solution_box.lower.copy()
            upper = solution_box.upper.copy()
            dimensions = np.asarray(pair)
            lower[dimensions] = design_space.lower[dimensions]
            upper[dimensions] = design_space.upper[dimensions]
            sampling_box = Box(lower, upper)
            samples = self._sample(sampling_box, count, generator, domain=domain)
            evaluation = evaluate_projection_batches(
                evaluator,
                samples,
                batch_size=batch_size,
                admit_channels=admit_channels,
                cancel_requested=cancel_requested,
            )
            if cancel_requested is not None and cancel_requested():
                raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")
            labels = label_evaluation(evaluation, requirement_space)
            model_rejected = evaluation.model_rejected.copy()
            for name in ("performance_prediction_range_valid", "physical_prediction_range_valid"):
                valid = (
                    evaluation.metadata.get(name)
                    if isinstance(evaluation.metadata, Mapping)
                    else getattr(evaluation.metadata, name, None)
                )
                if valid is not None:
                    model_rejected |= ~np.all(np.asarray(valid, dtype=bool), axis=1)
            requirement_violated = np.zeros(count, dtype=np.int64)
            bad = np.flatnonzero(~labels.is_good_performance)
            if bad.size:
                requirement_violated[bad] = (
                    np.argmax(evaluation.performance_deficit[bad], axis=1) + 1
                )
            requirement_violated[model_rejected] = 0
            output.append(
                ProjectionEvaluation(
                    pair,
                    samples,
                    labels.score,
                    labels.is_good_performance,
                    labels.is_physically_feasible,
                    requirement_violated,
                    design_space,
                    solution_box,
                    model_rejected=model_rejected,
                )
            )
            evaluations.append(evaluation)
            if progress_callback is not None:
                progress_callback(pair_index + 1, total_pairs)
        if configuration_status(capture_configuration(domain), producing_configuration)[
            "inputs_changed"
        ]:
            raise ValueError("stale XRay result: declared inputs changed during evaluation")
        return XRayProjectionResult(
            tuple(output),
            tuple(evaluations),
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
                    }
                ),
            ),
            producing_configuration,
        )

    def plan_projection_evaluation(
        self,
        number_samples: int | None = None,
    ) -> XRayWorkPlan:
        """Return a validated projection evaluation plan without sampling.

        Optionally override samples per pair for this request.

        Parameters
        ----------
        number_samples : int | None
            Samples per projection. ``None`` uses domain configuration and
            then the documented fallback.

        Returns
        -------
        XRayWorkPlan
            Work estimate validated before any sample arrays are allocated.

        Notes
        -----
        The domain planner checks all selected pairs and its resource policy before any
        projection arrays are allocated.
        """
        return self.domain.plan_workload(number_samples)

    def optimize(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> BoxOptimizationResult:
        """Run solution space optimization and commit the candidate solution box.

        Use active quantity requirements and the selected options. Return the completed
        optimization result after updating accepted domain bounds.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Box solution space optimization controls. ``None`` reuses the domain's
            configured ``BoxSsoOptions`` or converts its option mapping.
        rng : np.random.Generator | None
            Random generator whose state is advanced by operations that draw random samples.

        Returns
        -------
        BoxOptimizationResult
            Candidate box, retained iteration evidence, effective options, and
            observed stopping reason. Includes optional final measure, initial random
            state, and actual model-work evidence. See :class:`BoxOptimizationResult`.

        Notes
        -----
        The optimizer adjusts a region using sampled requirement evidence. Its candidate box
        is not a best design point or a proof of optimality or full-box feasibility.
        ``compute_optimization`` separates solver work from commitment. The commit validates
        the producing domain identity and revision before replacing bounds.
        """

        result = self.compute_optimization(options=options, rng=rng)
        self.commit_result(result)
        return result.optimization

    def compute_optimization(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> XRayOptimizationResult:
        """Compute an optimization proposal without changing accepted domain bounds.

        Copy the domain, resolve options, validate the work plan, and run the box optimizer.
        Return its result and validated candidate box.

        Notes
        -----
        The proposal carries its producing domain identity and revision. Commitment can reject
        stale work before it changes the accepted session. Its box and iteration evidence
        describe sampled region optimization, rather than a best design point or a feasibility
        proof.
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
        """Apply a complete projection or optimization result to the session.

        Reject unsupported results, changed identities, revisions, declared model inputs,
        and work plans that exceed current limits. Call this method on the session owner's thread.
        Committing means accepting a validated result into the session.
        The caller must coordinate threads; this method does not create locks or other
        thread-coordination tools.

        Notes
        -----
        Projection commitment replaces aligned results and operation metadata. Optimization
        commitment validates and installs candidate bounds before recording the result.
        Replacing projections clears the selected design and its quantities. A selection belongs
        to one retained sample set, even when the replacement uses unchanged inputs.
        All freshness checks run before changes. Background callers separately require the
        controller
        thread; this method does not create thread-coordination tools.
        """
        if not isinstance(result, (XRayProjectionResult, XRayOptimizationResult)):
            raise TypeError("result must be an XRay engine result")
        if (result.domain_identity, result.domain_revision) != (
            self.domain.identity,
            self.domain.revision,
        ):
            raise ValueError("stale XRay result: domain identity or revision changed")
        status = configuration_status(
            capture_configuration(self.domain), result.producing_configuration
        )
        if status["inputs_changed"]:
            raise ValueError("stale XRay result: declared model configuration changed")
        result.work_plan.validate(self.domain.resource_limits)
        if isinstance(result, XRayProjectionResult):
            self.selected_values = None
            self.selected_quantities.clear()
            self.projections = result.projections
            self.evaluation_data = result.evaluation_data
            self.last_work_plan = result.work_plan
            self.projection_revision = self.domain.revision
            self.projection_domain_identity = self.domain.identity
            self.projection_rng_state = result.initial_rng_state
            self.projection_evaluation_options = result.evaluation_options
            self.projection_configuration = result.producing_configuration
        else:
            self.domain.set_solution_box(result.solution_box)
            self.optimization = result.optimization
            self.last_optimization_work_plan = result.work_plan
            self.optimization_revision = self.domain.revision
            self.optimization_domain_identity = self.domain.identity
            self.optimization_input_configuration = result.producing_configuration
            self.optimization_configuration = capture_configuration(self.domain)

    def result_configuration_status(self, kind: str = "projection") -> dict[str, bool | str]:
        """Report captured-input freshness for retained projection or optimization results.

        Parameters
        ----------
        kind : {"projection", "optimization"}
            Result group whose producing configuration should be compared.

        Returns
        -------
        dict[str, bool | str]
            Known input changes, matching descriptions, verification confidence, and
            producing-input availability.

        Notes
        -----
        Opaque model references remain unverifiable. Updating their counters does not
        establish an input change. Explicit model declarations detect coefficient edits.
        """
        if kind not in {"projection", "optimization"}:
            raise ValueError("kind must be projection or optimization")
        producing = (
            self.projection_configuration
            if kind == "projection"
            else self.optimization_configuration
        )
        return configuration_status(capture_configuration(self.domain), producing)

    def plan_optimization(
        self,
        options: BoxSsoOptions | None = None,
    ) -> XRayOptimizationWorkPlan:
        """Validate the box optimization workload before submission.

        Estimate evaluation rows, the largest batch, and retained and temporary memory for
        exploration and consolidation.
        Reject arbitrary evaluation metadata retention or calculated work above the configured
        policy.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Explicit options, or ``None`` to use the domain configuration and
            then the normal :class:`BoxSsoOptions` defaults.

        Returns
        -------
        XRayOptimizationWorkPlan
            Bounded evaluation and memory estimate for exploration and consolidation.

        Raises
        ------
        ValueError
            If arbitrary evaluation metadata retention prevents repeatable
            memory accounting or a calculated limit is exceeded.

        Notes
        -----
        Expand phase sample schedules by repeating their final entry when needed. Sum phase
        evaluations and bound the largest batch.
        Account for selected retained samples, labels, scores, and interval diagnostics.
        Memory allocated inside the evaluator remains outside the library estimate.
        The plan reports no enforced hard deadline because in-process workers cannot terminate
        arbitrary evaluator code.
        """
        selected = self._selected_optimization_options(options)
        if selected.save_evaluation or selected.save_evaluation_output:
            raise ValueError(
                "Box X-Ray cannot preflight arbitrary retained evaluator metadata; "
                "disable save_evaluation and save_evaluation_output"
            )
        exploration, consolidation = selected.phase_iterations()
        limits = self.domain.resource_limits
        if exploration + consolidation > limits.maximum_total_evaluations:
            raise ValueError(
                "Box X-Ray optimization iteration count exceeds the configured "
                "evaluation limit before schedule expansion"
            )

        def _phase_estimate(phase: OptimizationPhase, iterations: int) -> tuple[int, int]:
            """Return evaluator rows and the largest sample batch for one phase.

            Return two zeros when the phase has no iterations.

            Notes
            -----
            Use the phase schedule or the common sample count. Repeat the last schedule entry
            beyond its length and sum admitted iteration counts.
            """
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

        exploration_evaluations, exploration_batch = _phase_estimate(
            OptimizationPhase.EXPLORATION,
            exploration,
        )
        consolidation_evaluations, consolidation_batch = _phase_estimate(
            OptimizationPhase.CONSOLIDATION,
            consolidation,
        )
        evaluations = exploration_evaluations + consolidation_evaluations
        largest_batch = max(exploration_batch, consolidation_batch)
        variables = len(self.domain.variables)
        quantities = len(self.domain.quantities_of_interest)
        # Estimate samples, evaluator result arrays, labels, trimming copies,
        # and retained interval diagnostics. Do not include arrays allocated inside
        # the evaluator, because the library does not own them.
        temporary_bytes = largest_batch * (64 * (variables + quantities + 8))
        iterations = exploration + consolidation
        retained_bytes = iterations * (1_024 + 32 * variables)
        if selected.save_evaluated_samples or selected.save_samples:
            retained_bytes += evaluations * variables * 8
        if selected.save_labels or any(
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
        ).validate(limits)

    def _selected_optimization_options(
        self,
        options: BoxSsoOptions | None,
    ) -> BoxSsoOptions:
        """Resolve explicit, configured, or default box optimization options.

        Explicit options must be BoxSsoOptions. Otherwise, use configured typed options,
        convert a configured mapping, or construct defaults.

        Notes
        -----
        A fixed precedence gives planning and optimization the same effective option values.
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

    def export_npz(self, filename: str | Path) -> Path:
        """Export bounds and retained results to a compressed NumPy archive.

        Return the destination path after successful writing.

        Parameters
        ----------
        filename : str | Path
            Output archive path.

        Returns
        -------
        Path
            Path of the compressed NumPy archive written to disk.

        Notes
        -----
        The export helper checks freshness, output limits, and destination restrictions. It
        stages output before replacing the destination.
        """
        from ._xray_export import _export_npz

        return _export_npz(self, filename)

    def validate_export(self, *, include_optimization: bool = True) -> None:
        """Validate freshness and row limits for a proposed export.

        For projection tables, set include_optimization to False. For combined archives,
        include retained optimization in the checks.

        Parameters
        ----------
        include_optimization : bool
            True for combined session archives; false for projection-only tables.

        Raises
        ------
        ValueError
            If an output array used for export no longer matches its producing inputs or retained
            projection rows exceed policy.

        Notes
        -----
        Compare each consumed result identity and revision with the accepted domain. Count
        retained projection rows without building output data.
        """
        from ._xray_export import _validate_export_rows

        _validate_export_rows(self, "export", include_optimization=include_optimization)

    def session_record(self) -> dict[str, object]:
        """Return a portable configuration and completion record.

        Include producing-input status, built-in Python results, effective options, and unavailable
        output arrays.

        Converting this record into a portable file representation is serialization. Recorded inputs
        and operation details provide provenance, describing how results arose.

        Notes
        -----
        Tagged values distinguish absence from NaN or infinite numbers. Configured function
        references describe
        names but cannot reproduce hidden changeable state.
        """
        from ._xray_export import _session_record

        return _session_record(self)

    def export_results_table(self, filename: str | Path) -> Path:
        """Export evaluated samples and classifications as comma-separated values (CSV).

        Require retained projections and return the destination path after writing.

        Parameters
        ----------
        filename : str | Path
            Output comma-separated values table path.

        Returns
        -------
        Path
            Path of the comma-separated values file written to disk.

        Raises
        ------
        RuntimeError
            If no projections have been evaluated yet.

        Notes
        -----
        The export helper checks freshness and output budgets, protects spreadsheet headings,
        and stages the file before replacement.
        """
        from ._xray_export import _export_results_table

        return _export_results_table(self, filename)

    def _sample(
        self,
        box: Box,
        count: int,
        rng: np.random.Generator,
        *,
        domain: XRayDomain,
    ) -> FloatArray:
        """Return samples inside the requested projection box.

        Use uniform sampling when no sampler is configured. Otherwise, call the sampler with
        the box, count, generator, and sampling options.

        Notes
        -----
        Custom samples must be real, have shape ``(count, box.dimension)``, contain finite values,
        and stay within inclusive box bounds. Reject complex values before floating-point
        conversion, including values with zero imaginary parts.
        """
        sampler = domain.sampling_method
        if sampler is None:
            return rng.uniform(box.lower, box.upper, (count, box.dimension))
        raw = sampler(box, count, rng, **dict(domain.sampling_options))
        samples = as_float_array(raw, name="sampling_method", ndim=2)
        if samples.shape != (count, box.dimension) or np.any(~np.isfinite(samples)):
            raise ValueError("sampling_method must return a finite count-by-dimension array")
        if np.any(samples < box.lower) or np.any(samples > box.upper):
            raise ValueError("sampling_method returned samples outside the projection box")
        return samples


def _retained_projection_numeric_bytes(
    projections: tuple[ProjectionEvaluation, ...], evaluations: tuple[object, ...]
) -> int:
    """Count retained numeric arrays that coexist with a replacement result.

    Include sample coordinates, scores, labels, requirement indices, deficits, and
    supported numeric metadata. Count each array object once.

    Parameters
    ----------
    projections : tuple of ProjectionEvaluation
        Already retained sample, score, label and requirement-index arrays.
    evaluations : tuple of object
        Associated deficit records and supported named numeric metadata.

    Returns
    -------
    int
        Array bytes, counting duplicate array objects once. Implementation-specific configured
        function
        metadata and nonnumeric frontend state remain outside this estimate.

    Notes
    -----
    Object identity avoids counting the same array object twice. Shared storage through
    distinct views may still be counted conservatively.
    Arbitrary configured function metadata and nonnumeric display state remain outside this
    estimate.
    """
    arrays: list[np.ndarray] = []
    for projection in projections:
        arrays.extend(
            np.asarray(getattr(projection, name))
            for name in ("samples", "score", "is_good", "is_feasible", "requirement_violated")
        )
        if projection.model_rejected is not None:
            arrays.append(np.asarray(projection.model_rejected))
    for evaluation in evaluations:
        for name in ("performance_deficit", "physical_feasibility_deficit"):
            value = getattr(evaluation, name, None)
            if value is not None:
                arrays.append(np.asarray(value))
        metadata = getattr(evaluation, "metadata", None)
        for name in KNOWN_NUMERIC_CHANNELS:
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is not None:
                arrays.append(np.asarray(value))
    return sum(array.nbytes for array in {id(array): array for array in arrays}.values())
