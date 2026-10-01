"""Headless Box X-Ray session computation and mutable runtime state.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

import numpy as np

from ._xray_domain import XRayDomain, _positive_integer
from ._xray_evaluator import evaluate_projection_batches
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
    RequirementSpace,
)
from .plotting import ProjectionEvaluation


@dataclass(frozen=True, slots=True)
class XRayProjectionResult:
    """Projection data produced against an isolated session snapshot.

    Attributes
    ----------
    projections : tuple[ProjectionEvaluation, ...]
        Completed projections in configured pair order.
    evaluation_data : tuple[object, ...]
        Evaluation records aligned with ``projections``.
    work_plan : XRayWorkPlan
        Validated estimate that preceded every allocation in this result.
    """

    projections: tuple[ProjectionEvaluation, ...]
    evaluation_data: tuple[object, ...]
    work_plan: XRayWorkPlan
    domain_identity: str
    domain_revision: int


@dataclass(frozen=True, slots=True)
class XRayOptimizationResult:
    """Optimization result and proposed solution box from a snapshot session.

    Attributes
    ----------
    optimization : BoxOptimizationResult
        Completed box-SSO result.
    solution_box : Box
        Candidate box proposed by the completed optimization.
    work_plan : XRayOptimizationWorkPlan
        Validated estimate that preceded optimizer submission.
    """

    optimization: BoxOptimizationResult
    solution_box: Box
    work_plan: XRayOptimizationWorkPlan
    domain_identity: str
    domain_revision: int


@dataclass(slots=True)
class XRaySession:
    """Mutable results, selection state, save state, and GUI handles.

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
        Current design vector selected by the interactive controls.
    figure : object | None
        Matplotlib figure being formatted, saved, or retained.
    plot_axes : tuple[object, ...]
        Projection axes in selected variable-pair order; empty before plot
        construction or after a session reset.
    controls : dict[str, object]
        Structured controls consumed by ``XRaySession``.
    draggable_vertical_lines : dict[int, tuple[object, ...]]
        Vertical guide artists keyed by variable index.
    draggable_horizontal_lines : dict[int, tuple[object, ...]]
        Horizontal guide artists keyed by variable index.
    last_work_plan : XRayWorkPlan | None
        Validated estimate for the most recently committed projection result.
    last_optimization_work_plan : XRayOptimizationWorkPlan | None
        Validated estimate for the most recently committed optimization.
    """

    domain: XRayDomain
    projections: tuple[ProjectionEvaluation, ...] = ()
    evaluation_data: tuple[object, ...] = ()
    optimization: BoxOptimizationResult | None = None
    save_directory: Path | None = None
    selected_values: FloatArray | None = None
    selected_quantities: dict[str, object] = field(default_factory=dict)
    figure: object | None = None
    plot_axes: tuple[object, ...] = ()
    controls: dict[str, object] = field(default_factory=dict)
    draggable_vertical_lines: dict[int, tuple[object, ...]] = field(default_factory=dict)
    draggable_horizontal_lines: dict[int, tuple[object, ...]] = field(default_factory=dict)
    last_work_plan: XRayWorkPlan | None = None
    last_optimization_work_plan: XRayOptimizationWorkPlan | None = None

    projection_revision: int | None = None
    optimization_revision: int | None = None
    projection_domain_identity: str | None = None
    optimization_domain_identity: str | None = None

    def bind_domain(self, domain: XRayDomain) -> None:
        """Bind a domain, clearing old evidence before a different-domain computation."""
        if not isinstance(domain, XRayDomain):
            raise TypeError("domain must be XRayDomain")
        if domain.identity != self.domain.identity:
            self.reset_for_new_domain(domain)
        else:
            self.domain = domain

    def reset_for_new_domain(self, domain: XRayDomain | None = None) -> None:
        """Clear domain-dependent state while retaining the save directory.

        Parameters
        ----------
        domain : XRayDomain | None
            Validated Box X-Ray domain configuration.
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
        self.last_work_plan = None
        self.last_optimization_work_plan = None
        self.selected_values = None
        self.selected_quantities.clear()
        self.figure = None
        self.plot_axes = ()
        self.controls.clear()
        self.draggable_vertical_lines.clear()
        self.draggable_horizontal_lines.clear()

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
        """Evaluate configured two-variable projections using domain sampling options.

        Parameters
        ----------
        number_samples : int | None
            Positive sample count for each selected variable pair. ``None``
            uses the domain setting and then a 3,000-sample fallback.
        maximum_evaluation_batch_size : int, default=10000
            Maximum rows sent to a row-wise evaluator per call, independently
            of the total-work cap in the domain resource policy.
        requirement_space : RequirementSpace
            Policy used to combine performance and feasibility labels.
        rng : np.random.Generator | None
            Random generator whose state is advanced by stochastic operations.
        cancel_requested : callable, optional
            Zero-argument callback checked before and after every projection
            evaluation. Returning true aborts without replacing retained session
            results.
        progress_callback : callable, optional
            Called as ``progress_callback(completed_pairs, total_pairs)`` after
            each completed projection.

        Returns
        -------
        tuple[ProjectionEvaluation, ...]
            Projection evaluations in the selected variable-pair order.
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
        """Compute an atomic projection result without replacing retained state.

        Numeric value configuration is snapshotted before work. Known raw and
        deficit channels are validated in bounded row chunks. Arbitrary callback
        allocations and hidden mutable state remain caller-owned. The completed
        result binds domain identity and revision; ``commit_result`` rejects a
        different or edited domain before replacing any retained evidence.
        """
        domain = self.domain.snapshot()
        count = domain.number_samples_per_plot if number_samples is None else number_samples
        if count is None:
            count = 3_000
        count = _positive_integer(count, "number_samples")
        batch_size = _positive_integer(
            maximum_evaluation_batch_size, "maximum_evaluation_batch_size"
        )
        work_plan = domain.plan_workload(count)
        generator = np.random.default_rng() if rng is None else rng
        evaluator = domain.effective_evaluator()
        output: list[ProjectionEvaluation] = []
        evaluations: list[object] = []
        solution_box = domain.solution_box
        design_space = domain.design_space
        total_pairs = len(domain.desired_pairs)
        deficit_widths: tuple[int, int] | None = None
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
            evaluation = evaluate_projection_batches(evaluator, samples, batch_size=batch_size)
            widths = (
                evaluation.performance_deficit.shape[1],
                evaluation.physical_feasibility_deficit.shape[1],
            )
            if deficit_widths is None:
                deficit_widths = widths
                extra_columns = max(0, sum(widths) - len(domain.quantities_of_interest))
                work_plan = replace(
                    work_plan,
                    memory_estimate_bytes=work_plan.memory_estimate_bytes
                    + extra_columns * (16 * work_plan.sample_count + 64 * total_pairs),
                    export_byte_estimate=work_plan.export_byte_estimate
                    + extra_columns * 40 * work_plan.sample_count,
                )
                work_plan.validate(domain.resource_limits)
            elif widths != deficit_widths:
                raise ValueError("evaluator deficit columns must be consistent across projections")
            if cancel_requested is not None and cancel_requested():
                raise XRayEvaluationCancelledError("Box X-Ray projection evaluation was cancelled")
            labels = label_evaluation(evaluation, requirement_space)
            requirement_violated = np.zeros(count, dtype=np.int64)
            bad = np.flatnonzero(~labels.is_good_performance)
            if bad.size:
                requirement_violated[bad] = (
                    np.argmax(evaluation.performance_deficit[bad], axis=1) + 1
                )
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
                )
            )
            evaluations.append(evaluation)
            if progress_callback is not None:
                progress_callback(pair_index + 1, total_pairs)
        return XRayProjectionResult(
            tuple(output), tuple(evaluations), work_plan, domain.identity, domain.revision
        )

    def plan_projection_evaluation(
        self,
        number_samples: int | None = None,
    ) -> XRayWorkPlan:
        """Return the immutable validated plan for a projection evaluation.

        Parameters
        ----------
        number_samples : int | None
            Samples per projection. ``None`` uses domain configuration and
            then the documented fallback.

        Returns
        -------
        XRayWorkPlan
            Work estimate validated before any sample arrays are allocated.
        """
        return self.domain.plan_workload(number_samples)

    def optimize(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> BoxOptimizationResult:
        """Run box SSO with active QOI limits and update the owned domain.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Box-SSO controls for this run. ``None`` reuses the domain's
            configured ``BoxSsoOptions`` or converts its option mapping.
        rng : np.random.Generator | None
            Random generator whose state is advanced by stochastic operations.

        Returns
        -------
        BoxOptimizationResult
            Optimization result including the best design and retained diagnostics.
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
        """Compute an optimization result without changing the owned domain."""
        domain = self.domain.snapshot()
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
        return XRayOptimizationResult(
            optimization, optimization.candidate_box, work_plan, domain.identity, domain.revision
        )

    def commit_result(self, result: XRayProjectionResult | XRayOptimizationResult) -> None:
        """Commit completed model work on the session owner's thread.

        Background callers check ownership and the originating domain revision
        before applying. Computation errors or cancellation never reach here.
        """
        if not isinstance(result, (XRayProjectionResult, XRayOptimizationResult)):
            raise TypeError("result must be an XRay engine result")
        if (result.domain_identity, result.domain_revision) != (
            self.domain.identity,
            self.domain.revision,
        ):
            raise ValueError("stale XRay result: domain identity or revision changed")
        if isinstance(result, XRayProjectionResult):
            self.projections = result.projections
            self.evaluation_data = result.evaluation_data
            self.last_work_plan = result.work_plan
            self.projection_revision = self.domain.revision
            self.projection_domain_identity = self.domain.identity
        else:
            self.domain.set_solution_box(result.solution_box)
            self.optimization = result.optimization
            self.last_optimization_work_plan = result.work_plan
            self.optimization_revision = self.domain.revision
            self.optimization_domain_identity = self.domain.identity

    def plan_optimization(
        self,
        options: BoxSsoOptions | None = None,
    ) -> XRayOptimizationWorkPlan:
        """Build and validate the optimizer plan before job submission.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Explicit options, or ``None`` to use the domain configuration and
            then the normal :class:`BoxSsoOptions` defaults.

        Returns
        -------
        XRayOptimizationWorkPlan
            Bounded evaluation and memory estimate for both Box-SSO phases.

        Raises
        ------
        ValueError
            If arbitrary evaluation metadata retention prevents deterministic
            memory accounting or a calculated limit is exceeded.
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
            """Return total evaluations and largest batch for one phase."""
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
        # Samples, evaluator arrays, labels, trimming copies, and retained
        # interval diagnostics. Evaluator-internal allocations are outside the
        # library's ownership boundary and are not included.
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
        """Resolve explicit, domain-mapped, and default optimization options."""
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
        """Save bounds, evaluations, and optimization data to an NPZ archive.

        Parameters
        ----------
        filename : str | Path
            Output archive path.

        Returns
        -------
        Path
            Path of the compressed NumPy archive written to disk.
        """
        from ._xray_export import _export_npz

        return _export_npz(self, filename)

    def session_record(self) -> dict[str, object]:
        """Return a serializable configuration and completion record.

        The record describes native engine evidence and unavailable channels.
        It does not claim portable replay of arbitrary callback hidden state.
        """
        from ._xray_export import _session_record

        return _session_record(self)

    def _optimization_arrays(self) -> dict[str, object]:
        """Flatten the retained box-optimization result into archive arrays."""
        from ._xray_export import _optimization_arrays

        return _optimization_arrays(self)

    def export_results_table(self, filename: str | Path) -> Path:
        """Write evaluated design samples and classifications as safe CSV.

        Parameters
        ----------
        filename : str | Path
            Output CSV path.

        Returns
        -------
        Path
            Path of the CSV file written to disk.

        Raises
        ------
        RuntimeError
            If no projections have been evaluated yet.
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
        """Generate or validate internal sampling sample data."""
        sampler = domain.sampling_method
        if sampler is None:
            return rng.uniform(box.lower, box.upper, (count, box.dimension))
        raw = sampler(box, count, rng, **dict(domain.sampling_options))
        samples = np.asarray(raw, dtype=float)
        if samples.shape != (count, box.dimension) or np.any(~np.isfinite(samples)):
            raise ValueError("sampling_method must return a finite count-by-dimension array")
        if np.any(samples < box.lower) or np.any(samples > box.upper):
            raise ValueError("sampling_method returned samples outside the projection box")
        return samples
