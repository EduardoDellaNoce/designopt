# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Box X-Ray computation, and the session that retains its results.

The :mod:`designoptpy.sso.xray` module docstring explains the projections, the labels, the
separation of computation and acceptance, sample reuse, relabeling, and the stored-data mode.

The evaluator of a model projection is ``XRayDomain.limit_evaluator``, called in bounded row
batches. The first batch fixes the numeric array layout: the names, column widths, and data
types of the numeric arrays of the evaluator. Every later batch must have the same layout.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from designoptpy.core import DesignEvaluation, RequirementSpace
from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, snapshot_value
from designoptpy.core.configuration import (
    ConfigurationCapture,
    capture_configuration,
    configuration_status,
)
from designoptpy.core.geometry import Box

from ._projection import (
    ProjectionPairEvaluation,
    SharedEvaluationMetadata,
    _raise_if_cancelled,
    classify_projection_evaluation,
    evaluate_projection_batches,
    evaluate_projection_pair,
    marker_generator,
    projection_box,
    projection_samples,
    row_aligned_metadata,
    select_evaluation_rows,
)
from ._xray_domain import (
    _DEFAULT_SAMPLES_PER_PLOT,
    XRayDomain,
    _normalize_pairs,
    _positive_integer,
    stored_panel_masks,
    transposed_earlier,
)
from ._xray_export import (
    _export_npz,
    _export_results_table,
    _export_results_workbook,
    _metadata_value,
    _session_record,
    _validate_export_freshness,
)
from ._xray_stored import XRayStoredBoxResult, stored_evaluation, trim_stored_box
from ._xray_types import (
    Evaluator,
    QuantityOfInterest,
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRayWorkPlan,
)
from .box import optimize_box
from .evaluation import _deficit_conversion, evaluate
from .models import (
    BoxOptimizationResult,
    BoxSsoOptions,
    OptimizationPhase,
    ProjectionEvaluation,
    ProjectionPanel,
    StoredProjectionEvaluation,
    StoredRowsEvaluation,
    TrimmingPasses,
)


def _box_options_from_mapping(configured: Mapping[str, object], *, stored: bool) -> BoxSsoOptions:
    """Build box optimization options from a name-value mapping with box batch-table names.

    Parameters
    ----------
    configured : Mapping[str, object]
        Option names and values. The names are box batch-table columns: the init fields of
        :class:`BoxSsoOptions` and ``<field>_options``. The values follow the batch-table cell rules
        of :func:`designoptpy.sso.batch._options_from_table`: whole numbers become integers, one-row
        or one-column matrices become vectors, ``[]`` sets None, and ``Inf`` on a work cap means no
        limit.
    stored : bool
        True starts from the stored-data defaults of ``XRayDomain.optimization_options``. A mapping
        value can replace them, for example ``[]`` or ``Inf`` for no pass cap. False starts from the
        ``BoxSsoOptions`` defaults.

    Returns
    -------
    BoxSsoOptions
        Validated options.

    Raises
    ------
    ValueError
        If a name is not a box batch-table column, or a value is invalid.
    TypeError
        If a value has the wrong type for its option.
    """
    from .batch import _build_options, _options_from_table

    defaults: Mapping[str, object] = (
        {"trimming_passes": TrimmingPasses.REDUCED, "maximum_trimming_passes": 200}
        if stored
        else {}
    )
    # The mapping uses the batch-table names and the batch-table cell rules.
    translated = _options_from_table(configured, BoxSsoOptions)
    return _build_options(BoxSsoOptions, defaults, translated)


def _raise_if_optimization_cancelled(cancel_requested: Callable[[], bool] | None) -> None:
    """Raise XRayEvaluationCancelledError when ``cancel_requested`` is given and returns True."""
    if cancel_requested is not None and cancel_requested():
        raise XRayEvaluationCancelledError("Box X-Ray optimization was cancelled")


@dataclass(frozen=True, slots=True)
class _CancellableEvaluator:
    """Evaluator wrapper that checks a cancellation function before each optimization batch.

    The check runs before the wrapped evaluator, so a cancelled optimization stops before its next
    model batch. The domain keeps its own evaluator, so its configuration capture does not change.

    Attributes
    ----------
    evaluator : Evaluator
        Evaluator of the optimization, such as :meth:`XRayDomain.effective_evaluator`.
    cancel_requested : Callable[[], bool]
        Function without arguments. True raises :class:`XRayEvaluationCancelledError`.
    """

    evaluator: Evaluator
    cancel_requested: Callable[[], bool]

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Check the cancellation function, then evaluate one batch with the wrapped evaluator.

        Parameters
        ----------
        samples : numpy.ndarray, shape (n_samples, n_variables)
            Finite design rows, passed unchanged to the wrapped evaluator.

        Returns
        -------
        DesignEvaluation
            Evaluation of the wrapped evaluator, as :func:`designoptpy.sso.evaluation.evaluate`
            returns it.

        Raises
        ------
        XRayEvaluationCancelledError
            If the cancellation function returns True before the batch.
        """
        _raise_if_optimization_cancelled(self.cancel_requested)
        return evaluate(self.evaluator, samples)


def transposed_projection(projection: ProjectionPanel) -> ProjectionPanel:
    """Return a projection with its two axes swapped and the same samples.

    The result is a valid projection of the reversed pair (see :mod:`designoptpy.sso.xray`).

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Projection of the pair ``(a, b)``.

    Returns
    -------
    ProjectionEvaluation or StoredProjectionEvaluation
        Projection of ``(b, a)``, of the same kind, with the same sample rows, labels, scores, and
        measures. Samples that hold only the two shown coordinates swap their columns. A stored
        panel keeps its source row indices and its shared rows, because the row bounds do not depend
        on the order of the pair.
    """
    first, second = projection.dimensions
    if isinstance(projection, StoredProjectionEvaluation):
        return replace(projection, dimensions=(second, first))
    samples = (
        projection.samples[:, ::-1] if projection.samples_are_projected else projection.samples
    )
    return replace(projection, dimensions=(second, first), samples=samples)


@dataclass(frozen=True, slots=True, eq=False)
class XRayReuseSource(ImmutableArrayRecord):
    """Name the earlier model run that drew some copied pairs of a projection result.

    A copied pair (see ``XRayDomain.reuse_unchanged_projections``) keeps the samples, the model
    output, and the labels of the run that drew it.

    Attributes
    ----------
    pairs : tuple[tuple[int, int], ...]
        Pairs of the result whose samples that run drew, in result pair order. A pair that takes the
        transposed samples of such a pair is listed too.
    initial_rng_state : Mapping[str, object]
        State of the generator of that run before its first draw.
    producing_configuration : ConfigurationCapture
        Declared inputs of that run. Its bounds can differ from those of the result; every other
        declared input equals the inputs of the result.
    """

    pairs: tuple[tuple[int, int], ...]
    initial_rng_state: Mapping[str, object]
    producing_configuration: ConfigurationCapture


@dataclass(frozen=True, slots=True, eq=False)
class XRayRelabelRecord(ImmutableArrayRecord):
    """State that a projection result labels the samples of an earlier model run again.

    The samples, the raw measures, and the physical feasibility deficits come from the model run.
    The labels, the scores, the markers, and, for ``"labels_and_limits"``, the performance deficits
    come from the relabel.

    Attributes
    ----------
    scope : {"labels", "labels_and_limits"}
        ``"labels"``: the performance deficits of the model run are labeled again with the current
        activation, requirement space, and marker criterion. ``"labels_and_limits"``: the retained
        raw performance measures are first converted again with the current quantity limits, by this
        relabel or by an earlier relabel of the same chain. A later activation-only relabel keeps
        this scope, because its deficits are not those of the model run.
    initial_rng_state : Mapping[str, object]
        State of the relabel generator before its first draw. Only the ``"random"`` marker criterion
        uses it (see ``XRayDomain.marker_colors_criterion``).
    model_configuration : ConfigurationCapture
        Declared inputs of the model run that drew and evaluated the samples. They differ from the
        producing inputs of the result only in the quantity limits and activation.
    """

    scope: Literal["labels", "labels_and_limits"]
    initial_rng_state: Mapping[str, object]
    model_configuration: ConfigurationCapture


@dataclass(frozen=True, slots=True, eq=False)
class XRayProjectionResult(ImmutableArrayRecord):
    """Complete projection results and the inputs that produced them.

    Attributes
    ----------
    projections : tuple[ProjectionEvaluation | StoredProjectionEvaluation, ...]
        One record per pair, in pair order. Each record holds the samples, labels, scores, violated
        requirement indices, model rejections, raw deficits, the activation mask in
        ``performance_active``, and the evaluator metadata in ``evaluation_metadata``. The metadata
        holds the raw measures and the other named numeric arrays; the ``*_measure`` fields stay
        None, so that the measures are stored once. A model source gives
        :class:`ProjectionEvaluation` records, which own their rows. A stored source gives
        :class:`StoredProjectionEvaluation` records, which hold the indices of their rows into one
        shared :class:`StoredRowsEvaluation`, so that the result stores each observation once.
    work_plan : XRayWorkPlan
        Work admitted before sampling, completed with the numeric array layout and the retained
        numeric bytes. A stored-data plan reports zero evaluator rows and the row count of each
        panel.
    domain_identity, domain_revision : str, int
        Identity and revision of the producing domain.
    initial_rng_state : Mapping[str, object]
        State of the generator before its first draw. The marker stream of the ``"random"`` marker
        criterion derives from it. With ``evaluation_options``, it repeats the computation.
    evaluation_options : Mapping[str, object]
        Resolved options of the computation. A model computation records ``number_samples``,
        ``maximum_evaluation_batch_size``, ``requirement_space``, ``marker_colors_criterion``
        (``"worst"`` or ``"random"``), and ``batch_across_pairs``. A stored-data computation records
        ``source_mode``, ``requirement_space``, and ``marker_colors_criterion``.
    producing_configuration : ConfigurationCapture
        Declared domain and model inputs.
    producing_quantities : tuple[QuantityOfInterest, ...]
        Quantity records of the producing inputs: the limits and the activation of the labels.
    reused : tuple[XRayReuseSource, ...], default=()
        Empty when this computation drew every pair, directly or through its transposed pair.
        Otherwise one entry per earlier model run whose draws the result copies, in the order of
        their first pair. ``initial_rng_state``, the evaluation counts of ``work_plan``, and the
        sampler calls then describe only the pairs that this computation drew.
    relabel : XRayRelabelRecord or None, default=None
        None for a computation that drew or selected its rows. A record for a result of
        :meth:`XRaySession.compute_relabeled_projections`. ``initial_rng_state``, ``work_plan``, and
        the sample count, batch size, and ``batch_across_pairs`` of ``evaluation_options`` then
        describe the model run, not the relabel.
    """

    projections: tuple[ProjectionPanel, ...]
    work_plan: XRayWorkPlan
    domain_identity: str
    domain_revision: int
    initial_rng_state: Mapping[str, object]
    evaluation_options: Mapping[str, object]
    producing_configuration: ConfigurationCapture
    producing_quantities: tuple[QuantityOfInterest, ...]
    reused: tuple[XRayReuseSource, ...] = ()
    relabel: XRayRelabelRecord | None = None


@dataclass(frozen=True, slots=True, eq=False)
class XRayOptimizationResult(ImmutableArrayRecord):
    """Complete optimization and the solution box that it proposes.

    Attributes
    ----------
    optimization : BoxOptimizationResult | XRayStoredBoxResult
        Completed model-based search, or trimming of stored evidence without model work.
    solution_box : Box
        Proposed solution box; :meth:`XRaySession.commit_result` installs it in the domain.
    work_plan : XRayOptimizationWorkPlan
        Scheduled work, recorded before the optimizer started.
    domain_identity, domain_revision : str, int
        Identity and revision of the producing domain.
    producing_configuration : ConfigurationCapture
        Declared domain and model inputs that the optimizer used.
    """

    optimization: BoxOptimizationResult | XRayStoredBoxResult
    solution_box: Box
    work_plan: XRayOptimizationWorkPlan
    domain_identity: str
    domain_revision: int
    producing_configuration: ConfigurationCapture


def _inputs_match_except_bounds(domain: XRayDomain, result: XRayProjectionResult) -> bool:
    """Return whether every declared input except the bounds matches the producing inputs.

    Parameters
    ----------
    domain : XRayDomain
        Domain with the current inputs. It does not change.
    result : XRayProjectionResult
        Result with at least one projection; its first record holds the bounds of its rows.

    Returns
    -------
    bool
        True when a copy of ``domain`` with the design-space and solution-box bounds of ``result``
        has the producing inputs of ``result``. False after any other declared input edit, and after
        a variable is renamed, added, removed, or reordered.
    """
    space, box = result.projections[0].design_space, result.projections[0].solution_box
    variables = domain.variables
    if len(variables) != space.dimension:
        return False
    shown = domain.snapshot()
    shown.set_design_variables(
        [
            replace(
                variable,
                lower=float(space.lower[index]),
                upper=float(space.upper[index]),
                box_lower=float(box.lower[index]),
                box_upper=float(box.upper[index]),
            )
            for index, variable in enumerate(variables)
        ]
    )
    status = configuration_status(capture_configuration(shown), result.producing_configuration)
    return bool(status["inputs_match"])


def _unchanged_projections(
    domain: XRayDomain,
    retained: XRayProjectionResult | None,
    evaluation_options: Mapping[str, object],
) -> dict[tuple[int, int], ProjectionEvaluation]:
    """Return the retained model projections whose sampling box did not change.

    Parameters
    ----------
    domain : XRayDomain
        Snapshot with the current inputs of a model computation.
    retained : XRayProjectionResult or None
        Retained projection result of the session, or None.
    evaluation_options : Mapping[str, object]
        Resolved evaluation options of the computation. A retained run with another value of any of
        them is not copied.

    Returns
    -------
    dict[tuple[int, int], ProjectionEvaluation]
        The retained projection of each pair whose sampling box
        (:func:`designoptpy.sso._projection.projection_box`) equals its current sampling box. Empty
        when no retained model result of this domain exists, when it is relabeled, when an
        evaluation option differs, when no bound changed, or when another declared input changed. A
        relabeled result describes two runs, so it is not copied: a copied pair always names the one
        run that drew and labeled it.
    """
    if (
        retained is None
        or retained.domain_identity != domain.identity
        or retained.work_plan.source_mode != "model"
        or not retained.projections
        or retained.relabel is not None
        or any(
            retained.evaluation_options.get(key) != value
            for key, value in evaluation_options.items()
        )
    ):
        return {}
    space, box = retained.projections[0].design_space, retained.projections[0].solution_box
    design_space, solution_box = domain.design_space, domain.solution_box
    if space == design_space and box == solution_box:
        return {}
    if not _inputs_match_except_bounds(domain, retained):
        return {}
    return {
        item.dimensions: item
        for item in retained.projections
        if isinstance(item, ProjectionEvaluation)
        and not item.samples_are_projected
        and projection_box(item.solution_box, item.design_space, item.dimensions)
        == projection_box(solution_box, design_space, item.dimensions)
    }


def _evaluate_across_pairs(
    evaluator: Evaluator,
    pairs: Sequence[tuple[int, int]],
    number_samples: int,
    rng: np.random.Generator,
    solution_box: Box,
    design_space: Box,
    *,
    marker_rng: np.random.Generator,
    batch_size: int,
    sampling_method: Callable[..., object] | None,
    sampling_options: Mapping[str, object],
    requirement_space: RequirementSpace,
    performance_active: np.ndarray | None,
    marker_colors_criterion: Literal["worst", "random"],
    admit_arrays: Callable[[Mapping[str, tuple[int, np.dtype[Any]]]], None],
    cancel_requested: Callable[[], bool] | None,
) -> dict[tuple[int, int], ProjectionPairEvaluation]:
    """Sample all pairs, evaluate their rows in batches that span pairs, and label each pair.

    The samples are drawn from ``rng`` in pair order, and each pair is labeled by itself, with its
    ``"random"`` markers drawn from ``marker_rng`` in pair order. The samples and the markers are
    therefore those of the loop over pairs. A batch holds rows of several pairs, so the deficits of
    a row must not depend on the other rows of its batch.

    Parameters
    ----------
    evaluator : Evaluator
        Row-independent evaluator, such as :meth:`XRayDomain.limit_evaluator`.
    pairs : Sequence[tuple[int, int]]
        Pairs that need new samples, in pair order.
    number_samples : int
        Positive number of samples per pair.
    rng : numpy.random.Generator
        Generator of the samples. Sampling advances it.
    solution_box, design_space : Box
        Bounds of the projection boxes.
    marker_rng : numpy.random.Generator
        Marker stream of the computation. Only the ``"random"`` marker criterion draws from it.
    batch_size : int
        Positive maximum number of rows of one evaluator call.
    sampling_method : Callable[..., object] | None
        Custom sampler, or None for uniform sampling.
    sampling_options : Mapping[str, object]
        Keyword arguments of the sampler.
    requirement_space : RequirementSpace
        Rule that combines the labels.
    performance_active : numpy.ndarray of bool or None
        Activation mask of the performance columns, or None for all columns.
    marker_colors_criterion : {"worst", "random"}
        Rule of the marker requirement of each bad row.
    admit_arrays : Callable[[Mapping[str, tuple[int, numpy.dtype]]], None]
        Array-layout admission function of the session, called once per batch.
    cancel_requested : Callable[[], bool] | None
        Cancellation function, checked before each batch.

    Returns
    -------
    dict[tuple[int, int], ProjectionPairEvaluation]
        The rows, deficits, and labels of each pair, as :func:`evaluate_projection_pair` gives them.
        The metadata of a pair is a dictionary
        (:func:`designoptpy.sso._projection.select_evaluation_rows`): read-only copies of its rows
        of the known numeric arrays, ``source_row_indices`` (its rows in the combined evaluation),
        and ``source_evaluation_metadata``. The last is one
        :class:`~designoptpy.sso._projection.SharedEvaluationMetadata` record, shared by every pair,
        with a read-only snapshot of the complete evaluator metadata. Empty without pairs.

    Notes
    -----
    The evaluator can change its metadata arrays later. The shared record copies them once, so a
    later change of an evaluator buffer does not change the retained evidence, and the retained
    metadata grows with the evaluated rows, not with the pairs times the rows.
    """
    if not pairs:
        return {}
    drawn = [
        projection_samples(
            solution_box,
            design_space,
            pair,
            number_samples,
            rng,
            sampling_method=sampling_method,
            sampling_options=sampling_options,
        )
        for pair in pairs
    ]
    stacked = np.vstack(drawn)
    evaluation = evaluate_projection_batches(
        evaluator,
        stacked,
        batch_size=batch_size,
        admit_arrays=admit_arrays,
        cancel_requested=cancel_requested,
    )
    # Every pair refers to one snapshot of the combined metadata instead of its own copy.
    shared_metadata = SharedEvaluationMetadata(evaluation.metadata)
    split: dict[tuple[int, int], ProjectionPairEvaluation] = {}
    for index, pair in enumerate(pairs):
        rows = np.arange(index * number_samples, (index + 1) * number_samples)
        # Classify each pair by itself, as the per-pair loop does.
        split[pair] = classify_projection_evaluation(
            drawn[index],
            select_evaluation_rows(evaluation, rows, source_metadata=shared_metadata),
            marker_rng,
            requirement_space=requirement_space,
            performance_active=performance_active,
            marker_colors_criterion=marker_colors_criterion,
        )
    return split


def _reuse_sources(
    retained: XRayProjectionResult, copied: Sequence[tuple[tuple[int, int], tuple[int, int]]]
) -> tuple[XRayReuseSource, ...]:
    """Name the earlier run of each copied pair of a new result.

    Parameters
    ----------
    retained : XRayProjectionResult
        Result from which the new result copies pairs.
    copied : Sequence of (pair, drawn pair)
        Each copied pair of the new result, in pair order, with the pair of ``retained`` whose draw
        it holds: the pair itself, or its transpose for a transposed copy.

    Returns
    -------
    tuple[XRayReuseSource, ...]
        One entry per run, in the order of its first pair. A pair that ``retained`` drew names
        ``retained``. A pair that ``retained`` copied itself keeps the run that drew it, so a chain
        of bound edits still names the run of every copied draw.
    """
    groups: dict[int, tuple[list[tuple[int, int]], XRayReuseSource | XRayProjectionResult]] = {}
    for pair, drawn in copied:
        run: XRayReuseSource | XRayProjectionResult = next(
            (source for source in retained.reused if drawn in source.pairs), retained
        )
        groups.setdefault(id(run), ([], run))[0].append(pair)
    return tuple(
        XRayReuseSource(tuple(pairs), run.initial_rng_state, run.producing_configuration)
        for pairs, run in groups.values()
    )


@dataclass(slots=True, eq=False, weakref_slot=True)
class XRaySession:
    """Retain the accepted projection and optimization results of one domain.

    A commit checks that a result belongs to the current domain inputs and then stores the
    complete result (see :mod:`designoptpy.sso.xray`). A session is bound to the source mode of
    its domain, model or stored data, until :meth:`reset_for_new_domain`. Sessions use identity
    equality and hashing, because a session is a changeable owner of results, not a value; a
    registry can key a session by a weak reference.

    Attributes
    ----------
    domain : XRayDomain
        Validated domain configuration.
    save_directory : Path | None, default=None
        Preferred export directory. It survives a domain reset.
    projection_result : XRayProjectionResult | None, default=None
        Accepted projection result.
    optimization_result : XRayOptimizationResult | None, default=None
        Accepted optimization result.
    optimization_configuration : ConfigurationCapture | None, default=None
        Domain inputs captured after the accepted optimization installed its box. The optimization
        stays current while the inputs match this capture.
    selected_values : FloatArray | None, default=None
        Design selected from the retained projections. A new projection result clears the selection,
        because a selection belongs to one retained sample set.
    selected_quantities : dict[str, object], default={}
        Raw measures and deficits of the selected sample row.
    """

    domain: XRayDomain
    save_directory: Path | None = None
    projection_result: XRayProjectionResult | None = None
    optimization_result: XRayOptimizationResult | None = None
    optimization_configuration: ConfigurationCapture | None = None
    selected_values: FloatArray | None = None
    selected_quantities: dict[str, object] = field(default_factory=dict)
    _stored_source: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Bind this session to the source mode of its initial domain."""
        self._stored_source = self.domain.sample_data is not None

    @property
    def source_mode(self) -> Literal["model", "stored"]:
        """Return the source mode to which this session is bound.

        The mode changes only at :meth:`reset_for_new_domain`, so a caller can detect a source
        change even after the domain object was edited.

        Returns
        -------
        {"model", "stored"}
        """
        return "stored" if self._stored_source else "model"

    @property
    def projections(self) -> tuple[ProjectionPanel, ...]:
        """Return the accepted projections in pair order.

        Returns
        -------
        tuple[ProjectionEvaluation | StoredProjectionEvaluation, ...]
            Empty when no projection result is retained. A stored-data session holds
            :class:`StoredProjectionEvaluation` records.
        """
        return () if self.projection_result is None else self.projection_result.projections

    @property
    def optimization(self) -> BoxOptimizationResult | XRayStoredBoxResult | None:
        """Return the accepted optimization, or None.

        Returns
        -------
        BoxOptimizationResult, XRayStoredBoxResult, or None
            None when no optimization is retained. Presence does not imply convergence; the result
            status states it.
        """
        return None if self.optimization_result is None else self.optimization_result.optimization

    def bind_domain(self, domain: XRayDomain) -> None:
        """Bind ``domain``; clear the results when it is a different domain.

        A copy of the same domain (equal identity) keeps the results, whose freshness the session
        then checks against the copy.

        Parameters
        ----------
        domain : XRayDomain
            Domain for later computations and freshness checks.

        Raises
        ------
        TypeError
            If ``domain`` is not an ``XRayDomain``.
        ValueError
            If a copy of the same domain has another source mode.
        """
        if not isinstance(domain, XRayDomain):
            raise TypeError("domain must be XRayDomain")
        if domain.identity != self.domain.identity:
            self.reset_for_new_domain(domain)
        else:
            self._require_source_mode(domain)
            self.domain = domain

    def reset_for_new_domain(self, domain: XRayDomain | None = None) -> None:
        """Clear all results and the selection, keep the save directory, and bind ``domain``.

        The session takes the source mode of the bound domain.

        Parameters
        ----------
        domain : XRayDomain | None, default=None
            Replacement domain. None keeps the current domain and clears only the results and the
            selection.
        """
        if domain is not None:
            self.domain = domain
        self._stored_source = self.domain.sample_data is not None
        self.projection_result = None
        self.discard_optimization()
        self.selected_values = None
        self.selected_quantities.clear()

    def _require_source_mode(self, domain: XRayDomain) -> None:
        """Raise ValueError when ``domain`` has another source mode than this session."""
        if (domain.sample_data is not None) != self._stored_source:
            raise ValueError("an X-Ray session keeps its source mode; open or reset the session")

    def discard_optimization(self) -> None:
        """Remove the accepted optimization; keep the solution box and the projections.

        A later combined archive can then include current projections without obsolete optimization
        evidence.
        """
        self.optimization_result = None
        self.optimization_configuration = None

    def evaluate_projections(
        self,
        *,
        number_samples: int | None = None,
        maximum_evaluation_batch_size: int | None = None,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | int | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[ProjectionPanel, ...]:
        """Compute the projections, commit them, and return them.

        The keyword arguments are those of :meth:`compute_projections`. An error or a cancellation
        keeps the previous results.

        Returns
        -------
        tuple[ProjectionEvaluation | StoredProjectionEvaluation, ...]
            The committed projections in pair order.

        Raises
        ------
        XRayEvaluationCancelledError, TypeError, ValueError
            As in :meth:`compute_projections`. ``ValueError`` also when the result is stale at the
            commit.
        """
        result = self.compute_projections(
            number_samples=number_samples,
            maximum_evaluation_batch_size=maximum_evaluation_batch_size,
            requirement_space=requirement_space,
            rng=rng,
            cancel_requested=cancel_requested,
            progress_callback=progress_callback,
            pairs=pairs,
        )
        self.commit_result(result)
        return self.projections

    def compute_projections(
        self,
        *,
        number_samples: int | None = None,
        maximum_evaluation_batch_size: int | None = None,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | int | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> XRayProjectionResult:
        """Compute the projections on a domain snapshot without changing the session.

        :mod:`designoptpy.sso.xray` describes the sampling, the labels, and the reuse rules. A
        declared input that changes during the computation makes the result stale, and the method
        rejects it.

        Parameters
        ----------
        number_samples : int | None, default=None
            Samples per pair, at least 1. None uses ``XRayDomain.number_samples_per_plot``. Stored
            sessions require None and use every eligible stored row.
        maximum_evaluation_batch_size : int | None, default=None
            Largest number of rows of one evaluator call, for this call only. None uses
            ``XRayDomain.maximum_evaluation_batch_size``. Stored sessions check the value and run no
            batch.
        requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
            Rule that combines the performance and physical feasibility labels.
        rng : numpy.random.Generator | int | None, default=None
            Sampling generator, an integer seed for ``numpy.random.default_rng``, or None for an
            unseeded generator. The marker stream of the ``"random"`` marker criterion derives from
            its initial state without advancing it.
        cancel_requested : Callable[[], bool] | None, default=None
            Function without arguments, checked before and after each pair and before each evaluator
            batch. True raises :class:`XRayEvaluationCancelledError`.
        progress_callback : Callable[[int, int], None] | None, default=None
            Called as ``progress_callback(completed_pairs, total_pairs)`` after each pair. With
            ``batch_across_pairs``, the evaluated pairs complete after the last batch.
        pairs : Sequence[tuple[int, int]] | None, default=None
            Ordered pairs, validated as ``desired_pairs`` are. None uses ``desired_pairs``. Other
            pairs, such as every ordered pair of a matrix view, leave the configuration unchanged,
            so the result stays current with it.

        Returns
        -------
        XRayProjectionResult
            Complete projections bound to the producing inputs. With
            ``reuse_unchanged_projections``, ``reused`` names the copied pairs and the runs that
            drew them, and ``work_plan.copied_pair_count`` counts them.

        Raises
        ------
        XRayEvaluationCancelledError
            If ``cancel_requested`` returns True.
        TypeError
            If a count has a wrong type.
        ValueError
            If a count is not positive; the pairs times the samples per pair exceed the cap of
            :meth:`XRayWorkPlan.validate`, before any sample is drawn; the numeric array layout
            changes between batches or differs from that of the copied pairs; or a declared input
            changes during the computation.

        Notes
        -----
        With ``reuse_unchanged_projections``, the method reads the retained ``projection_result``.
        It copies a retained pair, with the current bounds, when at least one bound changed since
        that result, every other declared input matches, the evaluation options are equal, and the
        sampling box of the pair did not change. Such a pair calls neither the sampler nor the
        model. Without a bound edit, every pair draws new samples, so a plot update refreshes every
        pair.
        """
        self._require_source_mode(self.domain)
        domain = self.domain.snapshot()
        producing_configuration = capture_configuration(domain)
        if maximum_evaluation_batch_size is None:
            # The snapshot holds a validated positive integer.
            maximum_evaluation_batch_size = domain.maximum_evaluation_batch_size
        if domain.sample_data is not None:
            return self._compute_stored_projections(
                domain,
                producing_configuration,
                number_samples=number_samples,
                maximum_evaluation_batch_size=maximum_evaluation_batch_size,
                requirement_space=requirement_space,
                rng=rng,
                cancel_requested=cancel_requested,
                progress_callback=progress_callback,
                pairs=pairs,
            )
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
        # The total-sample rule rejects an oversized request here, before the first sample.
        base_plan = domain.plan_workload(count, pairs)
        work_pairs = base_plan.pairs
        reuse = domain.reuse_transposed_pair_samples
        evaluation_options: dict[str, object] = {
            "number_samples": count,
            "maximum_evaluation_batch_size": batch_size,
            "requirement_space": str(requirement_space),
            "marker_colors_criterion": marker_colors_criterion,
            # The option decides the evaluator batches, so the result records it.
            "batch_across_pairs": domain.batch_across_pairs,
        }
        retained = self.projection_result
        unchanged = (
            _unchanged_projections(domain, retained, evaluation_options)
            if domain.reuse_unchanged_projections
            else {}
        )
        transposed = transposed_earlier(work_pairs) if reuse else (False,) * len(work_pairs)
        # A pair that takes the samples of its transpose is never copied itself.
        copied = {
            pair
            for pair, is_transposed in zip(work_pairs, transposed, strict=True)
            if pair in unchanged and not is_transposed
        }
        if copied:
            base_plan = replace(
                base_plan,
                evaluation_count=count
                * (len(work_pairs) - base_plan.reused_pair_count - len(copied)),
                copied_pair_count=len(copied),
            )
        generator = np.random.default_rng(rng)
        initial_rng_state = cast(
            Mapping[str, object], snapshot_value(generator.bit_generator.state)
        )
        # The random markers draw from their own stream, so the samples do not depend on the
        # marker criterion or on batch_across_pairs.
        markers = marker_generator(generator)
        evaluator = domain.limit_evaluator()
        active = domain._active_mask()
        solution_box = domain.solution_box
        design_space = domain.design_space
        work_plan = base_plan
        array_schema: dict[str, tuple[int, np.dtype[Any]]] | None = None
        copied_layout: tuple[tuple[str, int, int], ...] | None = None
        if copied and retained is not None:
            # Copied pairs keep the array layout of their run; evaluated pairs must match it.
            copied_layout = retained.work_plan.numeric_array_layout
            per_row = sum(width * itemsize for _, width, itemsize in copied_layout)
            work_plan = replace(
                base_plan,
                numeric_array_layout=copied_layout,
                retained_numeric_bytes=per_row * base_plan.sample_count,
            )

        def admit_arrays(schema: Mapping[str, tuple[int, np.dtype[Any]]]) -> None:
            """Record the first numeric array layout and require it in every later batch.

            The work plan then stores the layout and the retained numeric bytes: the bytes per row
            of the layout times the total sample rows.

            Parameters
            ----------
            schema : Mapping[str, tuple[int, numpy.dtype]]
                Numeric array names mapped to column widths and element data types.

            Raises
            ------
            ValueError
                If a later batch changes the schema, or the first layout differs from the layout of
                the copied pairs.
            """
            nonlocal work_plan, array_schema
            if array_schema is not None:
                if schema != array_schema:
                    raise ValueError("evaluator numeric array schema must remain consistent")
                return
            layout = tuple((name, width, dtype.itemsize) for name, (width, dtype) in schema.items())
            if copied_layout is not None and layout != copied_layout:
                raise ValueError("evaluator numeric array schema must remain consistent")
            array_schema = dict(schema)
            numeric_per_row = sum(width * itemsize for _, width, itemsize in layout)
            work_plan = replace(
                base_plan,
                numeric_array_layout=layout,
                retained_numeric_bytes=numeric_per_row * base_plan.sample_count,
            )

        # With batch_across_pairs, every evaluated pair is sampled, evaluated, and labeled here,
        # before the pair loop; the loop then takes its rows.
        batched = (
            _evaluate_across_pairs(
                evaluator,
                [
                    pair
                    for pair, is_transposed in zip(work_pairs, transposed, strict=True)
                    if not is_transposed and pair not in copied
                ],
                count,
                generator,
                solution_box,
                design_space,
                marker_rng=markers,
                batch_size=batch_size,
                sampling_method=domain.sampling_method,
                sampling_options=domain.sampling_options,
                requirement_space=requirement_space,
                performance_active=active if active.size else None,
                marker_colors_criterion=marker_colors_criterion,
                admit_arrays=admit_arrays,
                cancel_requested=cancel_requested,
            )
            if domain.batch_across_pairs
            else {}
        )
        projections: list[ProjectionPanel] = []
        evaluated: dict[tuple[int, int], ProjectionEvaluation] = {}
        for pair_index, pair in enumerate(work_pairs):
            _raise_if_cancelled(cancel_requested)
            source = evaluated.get((pair[1], pair[0])) if reuse else None
            if source is not None:
                projections.append(transposed_projection(source))
                if progress_callback is not None:
                    progress_callback(pair_index + 1, len(work_pairs))
                continue
            if pair in copied:
                # The sampling box of this pair did not change, so its retained draw is a valid
                # draw for the current inputs. The copy carries the current bounds.
                evaluated[pair] = replace(
                    unchanged[pair], design_space=design_space, solution_box=solution_box
                )
                projections.append(evaluated[pair])
                if progress_callback is not None:
                    progress_callback(pair_index + 1, len(work_pairs))
                continue
            pair_result = (
                batched[pair]
                if pair in batched
                else evaluate_projection_pair(
                    evaluator,
                    solution_box,
                    design_space,
                    pair,
                    count,
                    generator,
                    marker_rng=markers,
                    batch_size=batch_size,
                    sampling_method=domain.sampling_method,
                    sampling_options=domain.sampling_options,
                    requirement_space=requirement_space,
                    performance_active=active if active.size else None,
                    marker_colors_criterion=marker_colors_criterion,
                    admit_arrays=admit_arrays,
                    cancel_requested=cancel_requested,
                )
            )
            _raise_if_cancelled(cancel_requested)
            evaluation = pair_result.evaluation
            evaluated[pair] = ProjectionEvaluation(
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
                evaluation_metadata=evaluation.metadata,
                performance_active=pair_result.performance_active,
                model_rejected=pair_result.model_rejected,
                physical_feasibility_required=evaluation.physical_feasibility_deficit.shape[1] > 0,
            )
            projections.append(evaluated[pair])
            if progress_callback is not None:
                progress_callback(pair_index + 1, len(work_pairs))
        if configuration_status(capture_configuration(domain), producing_configuration)[
            "inputs_changed"
        ]:
            raise ValueError("stale XRay result: declared inputs changed during evaluation")
        # A transposed pair of a copied pair holds the same earlier draw, so it is listed too.
        drawn_by = {
            pair: (pair[1], pair[0]) if is_transposed else pair
            for pair, is_transposed in zip(work_pairs, transposed, strict=True)
        }
        return XRayProjectionResult(
            tuple(projections),
            work_plan,
            domain.identity,
            domain.revision,
            initial_rng_state,
            cast(Mapping[str, object], snapshot_value(evaluation_options)),
            producing_configuration,
            domain.quantities_of_interest,
            ()
            if retained is None or not copied
            else _reuse_sources(
                retained,
                [(pair, drawn_by[pair]) for pair in work_pairs if drawn_by[pair] in copied],
            ),
        )

    def _compute_stored_projections(
        self,
        domain: XRayDomain,
        producing_configuration: ConfigurationCapture,
        *,
        number_samples: int | None,
        maximum_evaluation_batch_size: int,
        requirement_space: RequirementSpace,
        rng: np.random.Generator | int | None,
        cancel_requested: Callable[[], bool] | None,
        progress_callback: Callable[[int, int], None] | None,
        pairs: Sequence[tuple[int, int]] | None = None,
    ) -> XRayProjectionResult:
        """Label the stored rows once and select the rows of each projection.

        The arguments after ``producing_configuration`` are those of :meth:`compute_projections`,
        with these differences: ``number_samples`` must be None, ``maximum_evaluation_batch_size``
        is only validated, and ``rng`` is used only for the marker stream of the ``"random"`` marker
        criterion. A transposed pair selects the same rows.

        Parameters
        ----------
        domain : XRayDomain
            Independent domain snapshot with stored observations.
        producing_configuration : ConfigurationCapture
            Declared inputs before the labeling.

        Returns
        -------
        XRayProjectionResult
            One :class:`StoredProjectionEvaluation` per pair, with the source row indices of the
            panel into one shared :class:`StoredRowsEvaluation`, and zero evaluator work. Panel
            sizes can differ and can be zero.
        """
        plan = domain.plan_workload(number_samples, pairs)
        _positive_integer(maximum_evaluation_batch_size, "maximum_evaluation_batch_size")
        generator = np.random.default_rng(rng)
        initial_rng_state = cast(
            Mapping[str, object], snapshot_value(generator.bit_generator.state)
        )
        _raise_if_cancelled(cancel_requested)
        assert domain.sample_data is not None
        data = domain.sample_data.aligned(
            tuple(item.name for item in domain.variables),
            tuple(item.name for item in domain.quantities_of_interest),
        )
        criterion = cast(Literal["worst", "random"], domain.marker_colors_criterion or "worst")
        evaluation = stored_evaluation(domain)
        source = classify_projection_evaluation(
            data.design_samples,
            evaluation,
            marker_generator(generator),
            requirement_space=RequirementSpace.parse(requirement_space),
            performance_active=domain._active_mask(),
            marker_colors_criterion=criterion,
        )
        # The observations are labeled once. Each panel holds only the indices of its rows.
        rows = StoredRowsEvaluation(
            source.samples,
            source.score,
            source.is_good,
            source.is_feasible,
            source.requirement_violated,
            source.model_rejected,
            evaluation.performance_deficit,
            evaluation.physical_feasibility_deficit,
            row_aligned_metadata(evaluation),
            source.performance_active,
        )
        design_space, solution_box = domain.design_space, domain.solution_box
        masks = stored_panel_masks(data.design_samples, design_space, solution_box, plan.pairs)
        projections: list[ProjectionPanel] = []
        for pair_index, (pair, mask) in enumerate(zip(plan.pairs, masks, strict=True)):
            _raise_if_cancelled(cancel_requested)
            projections.append(
                StoredProjectionEvaluation(
                    pair, np.flatnonzero(mask), rows, design_space, solution_box
                )
            )
            if progress_callback is not None:
                progress_callback(pair_index + 1, len(plan.pairs))
        _raise_if_cancelled(cancel_requested)
        if configuration_status(capture_configuration(domain), producing_configuration)[
            "inputs_changed"
        ]:
            raise ValueError("stale XRay result: declared inputs changed during evaluation")
        # The shared rows hold these arrays once per observation; each panel adds its indices.
        widths = (
            ("performance_deficit", evaluation.performance_deficit.shape[1], 8),
            ("physical_feasibility_deficit", evaluation.physical_feasibility_deficit.shape[1], 8),
            ("performance_measure", data.performance_measures.shape[1], 8),
            ("physical_feasibility_measure", evaluation.physical_feasibility_deficit.shape[1], 8),
            ("performance_normalization_factor", evaluation.performance_deficit.shape[1], 8),
            (
                "physical_feasibility_normalization_factor",
                evaluation.physical_feasibility_deficit.shape[1],
                8,
            ),
        )
        shared_bytes = sum(width * size for _, width, size in widths) * data.number_rows
        plan = replace(
            plan,
            numeric_array_layout=(*widths, ("source_row_indices", 1, 8)),
            retained_numeric_bytes=shared_bytes + 8 * plan.sample_count,
        )
        return XRayProjectionResult(
            tuple(projections),
            plan,
            domain.identity,
            domain.revision,
            initial_rng_state,
            {
                "source_mode": "stored",
                "requirement_space": str(requirement_space),
                "marker_colors_criterion": criterion,
            },
            producing_configuration,
            domain.quantities_of_interest,
        )

    def compute_relabeled_projections(
        self,
        *,
        requirement_space: RequirementSpace = RequirementSpace.OMEGA_2,
        rng: np.random.Generator | int | None = None,
    ) -> XRayProjectionResult:
        """Label the retained model samples again for the current quantity limits and activation.

        The method calls neither the sampler nor the model, and it does not change the session;
        :meth:`commit_result` accepts the result. After an activation edit only, it labels the
        retained performance deficits again. After a quantity-limit edit, it first converts the
        retained raw performance measures with the current limits (see
        :mod:`designoptpy.sso.xray`). The labels, scores, and markers then follow the current
        activation, the requirement space, and the marker criterion of the domain. A relabel keeps
        the earlier samples; a new computation draws new samples.

        Parameters
        ----------
        requirement_space : RequirementSpace, default=RequirementSpace.OMEGA_2
            Rule that combines the performance and physical feasibility labels.
        rng : numpy.random.Generator | int | None, default=None
            Generator, integer seed, or None for an unseeded generator. Only the ``"random"`` marker
            criterion uses it: it draws new markers from the derived marker stream, one value for
            each bad row of each panel, in panel order.

        Returns
        -------
        XRayProjectionResult
            The retained samples with new labels, bound to the current inputs. ``relabel`` names the
            scope, the relabel generator state, and the inputs of the model run. A relabel of a
            relabeled result names the same model run.

        Raises
        ------
        ValueError
            If the session has a stored source or no retained projections of this domain, if the
            retained projections copy pairs of earlier runs, or if a declared input other than the
            quantity limits and activation changed since the model run. Also after a limit edit when
            the evaluator converts its own limits (it has an ``evaluate`` method) or a retained
            projection holds no raw performance measures.
        """
        self._require_source_mode(self.domain)
        domain = self.domain.snapshot()
        if domain.sample_data is not None:
            raise ValueError("stored projections are labeled again at every plot update")
        retained = self.projection_result
        if (
            retained is None
            or not retained.projections
            or retained.domain_identity != domain.identity
        ):
            raise ValueError("a relabel needs retained projections of this domain")
        if retained.reused:
            raise ValueError("projections with copied pairs are not relabeled")
        current = domain.quantities_of_interest
        producing = retained.producing_quantities
        changed = ValueError(
            "inputs other than the quantity limits and activation changed since the model run"
        )
        if len(current) != len(producing):
            raise changed
        # Install the producing limits and activation on a copy, then compare every input.
        shown = domain.snapshot()
        shown.set_quantities_of_interest(
            [
                replace(item, lower=old.lower, upper=old.upper, active=old.active)
                for item, old in zip(current, producing, strict=True)
            ]
        )
        status = configuration_status(
            capture_configuration(shown), retained.producing_configuration
        )
        if not status["inputs_match"]:
            raise changed
        limits_changed = any(
            (item.lower, item.upper) != (old.lower, old.upper)
            for item, old in zip(current, producing, strict=True)
        )
        conversion = None
        if limits_changed:
            if hasattr(domain.evaluator, "evaluate"):
                raise ValueError("a limit edit needs a plot update: the evaluator owns its limits")
            if any(
                _metadata_value(item, "performance_measure") is None
                for item in retained.projections
            ):
                raise ValueError("a limit edit needs the raw performance measures of every pair")
            conversion = _deficit_conversion(
                np.asarray([item.lower for item in current], dtype=float),
                np.asarray([item.upper for item in current], dtype=float),
                domain.performance_deficit_options,
            )
        requirement_space = RequirementSpace.parse(requirement_space)
        criterion = cast(Literal["worst", "random"], domain.marker_colors_criterion or "worst")
        generator = np.random.default_rng(rng)
        relabel_state = cast(Mapping[str, object], snapshot_value(generator.bit_generator.state))
        # The marker stream derives from the recorded relabel state, as in a model run.
        markers = marker_generator(generator)
        active = domain._active_mask()
        projections: list[ProjectionPanel] = []
        for item in retained.projections:
            if not isinstance(item, ProjectionEvaluation) or item.performance_deficit is None:
                raise ValueError("a relabel needs the raw deficits of every model projection")
            performance = item.performance_deficit
            metadata = item.evaluation_metadata
            if conversion is not None:
                measures = np.asarray(_metadata_value(item, "performance_measure"), dtype=float)
                performance, factor = conversion.convert(measures)
                factors = np.broadcast_to(factor, performance.shape)
                # The factor of the new deficits replaces the factor of the model run.
                if isinstance(metadata, Mapping):
                    metadata = {**metadata, "performance_normalization_factor": factors}
                elif is_dataclass(metadata) and not isinstance(metadata, type):
                    metadata = replace(metadata, performance_normalization_factor=factors)
            physical = np.asarray(item.physical_feasibility_deficit)
            labels = classify_projection_evaluation(
                item.samples,
                DesignEvaluation(performance, physical, metadata),
                markers,
                requirement_space=requirement_space,
                performance_active=active if active.size else None,
                marker_colors_criterion=criterion,
            )
            projections.append(
                replace(
                    item,
                    score=labels.score,
                    is_good=labels.is_good,
                    is_feasible=labels.is_feasible,
                    requirement_violated=labels.requirement_violated,
                    performance_deficit=performance,
                    evaluation_metadata=metadata,
                    performance_active=labels.performance_active,
                    model_rejected=labels.model_rejected,
                )
            )
        producing_configuration = capture_configuration(domain)
        return replace(
            retained,
            projections=tuple(projections),
            domain_revision=domain.revision,
            evaluation_options=cast(
                Mapping[str, object],
                snapshot_value(
                    {
                        **retained.evaluation_options,
                        "requirement_space": str(requirement_space),
                        "marker_colors_criterion": criterion,
                    }
                ),
            ),
            producing_configuration=producing_configuration,
            producing_quantities=current,
            relabel=XRayRelabelRecord(
                # Deficits converted by an earlier relabel of the chain stay converted.
                "labels_and_limits"
                if conversion is not None
                or (retained.relabel is not None and retained.relabel.scope == "labels_and_limits")
                else "labels",
                relabel_state,
                retained.producing_configuration
                if retained.relabel is None
                else retained.relabel.model_configuration,
            ),
        )

    def optimize(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> BoxOptimizationResult | XRayStoredBoxResult:
        """Optimize the solution box, commit the proposed box, and return the optimization.

        Parameters
        ----------
        options : BoxSsoOptions | None, default=None
            Optimization options. None uses ``XRayDomain.optimization_options``.
        rng : numpy.random.Generator | int | None, default=None
            Generator of the optimizer samples, an integer seed for ``numpy.random.default_rng``, or
            None for an unseeded generator.

        Returns
        -------
        BoxOptimizationResult or XRayStoredBoxResult
            Model-based candidate and trace, or stored-row candidate with actual row counts and
            trimming diagnostics.

        Raises
        ------
        TypeError, ValueError
            As in :meth:`compute_optimization` and :meth:`commit_result`.
        """
        result = self.compute_optimization(options=options, rng=rng)
        self.commit_result(result)
        return result.optimization

    def compute_optimization(
        self,
        *,
        options: BoxSsoOptions | None = None,
        rng: np.random.Generator | int | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> XRayOptimizationResult:
        """Optimize the solution box of a domain snapshot without changing the session.

        The method records the work plan and runs :func:`designoptpy.sso.box.optimize_box` on
        :meth:`XRayDomain.effective_evaluator`. A stored-data session instead trims the extent of
        the valid observations with no model work. The method then checks that the proposed box lies
        inside the design space.

        Parameters
        ----------
        options : BoxSsoOptions | None, default=None
            Optimization options. None uses ``XRayDomain.optimization_options``.
        rng : numpy.random.Generator | int | None, default=None
            Generator of the optimizer samples, an integer seed for ``numpy.random.default_rng``, or
            None for an unseeded generator.
        cancel_requested : Callable[[], bool] | None, default=None
            Function without arguments, checked before the optimization, before each evaluator batch
            of a model optimization, and after the optimizer returns. True raises
            :class:`XRayEvaluationCancelledError`. A request during the trimming or the final steps
            of one iteration takes effect at the next batch or at the end.

        Returns
        -------
        XRayOptimizationResult
            Optimization, proposed solution box, work plan, and the producing domain identity,
            revision, and configuration capture.

        Raises
        ------
        TypeError
            If ``options`` is neither ``BoxSsoOptions`` nor None.
        ValueError
            If the options are invalid, the proposed box leaves the design space, or a declared
            input changed during the optimization. A stored-data session also raises it when no
            valid observation lies inside the design space.
        XRayEvaluationCancelledError
            If ``cancel_requested`` returns True at one of its checks.
        """
        self._require_source_mode(self.domain)
        domain = self.domain.snapshot()
        producing_configuration = capture_configuration(domain)
        selected_options = self._selected_optimization_options(options)
        work_plan = self.plan_optimization(selected_options)
        _raise_if_optimization_cancelled(cancel_requested)
        optimization: BoxOptimizationResult | XRayStoredBoxResult
        if domain.sample_data is not None:
            optimization = trim_stored_box(domain, selected_options, np.random.default_rng(rng))
        else:
            evaluator = domain.effective_evaluator()
            optimization = optimize_box(
                evaluator
                if cancel_requested is None
                else _CancellableEvaluator(evaluator, cancel_requested),
                domain.solution_box,
                domain.design_space,
                options=selected_options,
                rng=rng,
            )
        _raise_if_optimization_cancelled(cancel_requested)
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

        All checks run before the first change. A projection result replaces the retained
        projections and clears the selection. An optimization result installs its box and then
        captures the inputs again; its freshness compares against that capture. Call this method on
        the thread that owns the session; it uses no lock.

        Parameters
        ----------
        result : XRayProjectionResult | XRayOptimizationResult
            Complete result of :meth:`compute_projections`, :meth:`compute_relabeled_projections`,
            or :meth:`compute_optimization`.

        Raises
        ------
        TypeError
            If ``result`` is not an X-Ray result.
        ValueError
            If the domain identity, its revision, or a declared input differs from the producing
            inputs.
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

    def restore_projection_result(self, result: XRayProjectionResult) -> None:
        """Show an earlier projection result of this domain again, current or not.

        Unlike :meth:`commit_result`, the method accepts a result whose inputs differ from the
        current inputs, because it shows evidence that the session already held. :meth:`is_current`
        then reports whether the result is current. The selection is cleared, as after a commit.

        Parameters
        ----------
        result : XRayProjectionResult
            Result that this domain produced earlier, for example the projections of the normal view
            after a matrix view.

        Raises
        ------
        TypeError
            If ``result`` is not a projection result.
        ValueError
            If ``result`` belongs to another domain.
        """
        if not isinstance(result, XRayProjectionResult):
            raise TypeError("result must be an XRayProjectionResult")
        if result.domain_identity != self.domain.identity:
            raise ValueError("the projection result belongs to another domain")
        self.projection_result = result
        self.selected_values = None
        self.selected_quantities.clear()

    def rearranged_result(
        self, result: XRayProjectionResult, pairs: Sequence[tuple[int, int]]
    ) -> XRayProjectionResult | None:
        """Return the projections of a result for other pairs, without new samples.

        A pair present in ``result`` keeps its projection. With ``reuse_transposed_pair_samples``, a
        missing pair whose transpose is present gets the transposed projection. The work plan counts
        the new pairs and keeps the samples per pair, the array layout, and the source mode.
        ``reused`` keeps the run of each copied pair of the new arrangement, and of each pair that
        takes the transposed samples of such a pair. No model runs, so the arrangement is as current
        as ``result``.

        Parameters
        ----------
        result : XRayProjectionResult
            Result of this domain.
        pairs : Sequence[tuple[int, int]]
            Ordered pairs of the new arrangement, validated as ``desired_pairs`` are. An empty
            sequence gives a result without projections.

        Returns
        -------
        XRayProjectionResult or None
            A result with one projection per pair, in pair order, and the provenance of ``result``.
            None when ``result`` has no projection for a pair: neither the pair itself nor, with
            ``reuse_transposed_pair_samples``, its transpose.
        """
        # An empty request holds no pairs, as in compute_projections.
        normalized = _normalize_pairs(tuple(pairs), self.domain.variables) if pairs else ()
        lookup = {item.dimensions: item for item in result.projections}
        reuse = self.domain.reuse_transposed_pair_samples
        projections: list[ProjectionPanel] = []
        for pair in normalized:
            if pair in lookup:
                projections.append(lookup[pair])
            elif reuse and (pair[1], pair[0]) in lookup:
                projections.append(transposed_projection(lookup[(pair[1], pair[0])]))
            else:
                return None
        # A pair keeps the run of its own draw, or of its transposed source pair.
        sources = tuple(
            replace(source, pairs=kept)
            for source in result.reused
            if (
                kept := tuple(
                    pair
                    for pair in normalized
                    if (pair if pair in lookup else (pair[1], pair[0])) in source.pairs
                )
            )
        )
        plan = result.work_plan
        if plan.source_mode == "stored":
            counts = tuple(
                int(item.source_row_indices.size)
                for item in projections
                if isinstance(item, StoredProjectionEvaluation)
            )
            # The shared rows stay; only the 8-byte source indices of the panels change.
            work_plan = replace(
                plan,
                pairs=normalized,
                sample_count=sum(counts),
                figure_count=len(normalized),
                per_pair_counts=counts,
                retained_numeric_bytes=plan.retained_numeric_bytes
                + 8 * (sum(counts) - plan.sample_count),
            )
        else:
            per_row = plan.retained_numeric_bytes // plan.sample_count if plan.sample_count else 0
            transposed = transposed_earlier(normalized) if reuse else (False,) * len(normalized)
            listed = {pair for source in sources for pair in source.pairs}
            copied = sum(
                pair in listed and not is_transposed
                for pair, is_transposed in zip(normalized, transposed, strict=True)
            )
            sample_count = plan.samples_per_pair * len(normalized)
            work_plan = replace(
                plan,
                pairs=normalized,
                sample_count=sample_count,
                evaluation_count=plan.samples_per_pair
                * (len(normalized) - sum(transposed) - copied),
                figure_count=len(normalized),
                reused_pair_count=sum(transposed),
                copied_pair_count=copied,
                retained_numeric_bytes=per_row * sample_count,
            )
        return replace(result, projections=tuple(projections), work_plan=work_plan, reused=sources)

    def is_current(
        self, kind: str = "projection", *, current: ConfigurationCapture | None = None
    ) -> bool:
        """Return whether a retained result of ``kind`` belongs to the current inputs.

        Parameters
        ----------
        kind : {"projection", "optimization"}, default="projection"
            Result group to check.
        current : ConfigurationCapture or None, default=None
            Capture of the current inputs, as in :meth:`result_configuration_status`. None captures
            the inputs now.

        Returns
        -------
        bool
            False when no result is retained, the domain identity differs, or a declared input value
            changed. Undeclared collaborator state cannot make it False.

        Raises
        ------
        ValueError
            If ``kind`` is not ``"projection"`` or ``"optimization"``.
        """
        if kind == "projection":
            result = self.projection_result
            if result is None or result.domain_identity != self.domain.identity:
                return False
        elif kind == "optimization":
            if self.optimization_result is None:
                return False
        else:
            raise ValueError("kind must be projection or optimization")
        return not self.result_configuration_status(kind, current=current)["inputs_changed"]

    def result_configuration_status(
        self, kind: str = "projection", *, current: ConfigurationCapture | None = None
    ) -> dict[str, bool | str]:
        """Compare the current inputs with the producing inputs of a retained result.

        Parameters
        ----------
        kind : {"projection", "optimization"}, default="projection"
            Result group to compare.
        current : ConfigurationCapture or None, default=None
            Capture of ``self.domain`` from
            :func:`designoptpy.core.configuration.capture_configuration`, taken after the last input
            change. None captures the inputs now. To check several results in one event without an
            input change between the checks, pass one capture to each check, so that the domain is
            captured once. A capture of another domain, or one taken before an edit, gives a wrong
            status.

        Returns
        -------
        dict[str, bool | str]
            Known input changes, matching flags, verification confidence, and whether a producing
            record exists. See :func:`designoptpy.core.configuration.configuration_status`. Without
            a producing record, the status is ``"unavailable_producing_inputs"``, and the method
            captures nothing.

        Raises
        ------
        ValueError
            If ``kind`` is not ``"projection"`` or ``"optimization"``.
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
        if producing is None:
            # configuration_status ignores the current inputs without a producing record.
            return configuration_status(((), False), None)
        if current is None:
            current = capture_configuration(self.domain)
        return configuration_status(current, producing)

    def projection_rows_current(self) -> bool:
        """Return whether each retained projection row still holds its current values.

        Returns
        -------
        bool
            True when a projection result is retained and every declared input except the
            design-space and solution-box bounds matches its producing input. False without a
            retained projection, after any other input edit, and after a variable is renamed, added,
            removed, or reordered.

        Notes
        -----
        A bound decides where a projection draws its samples, or which stored rows a panel shows. A
        bound does not enter the model response, the deficits, or the class of a row. After a bound
        edit, each retained row therefore still holds the values that the current inputs give for
        its design, although the projections as a whole are not current (:meth:`is_current`).
        Inspection of one row needs only this weaker condition.
        """
        result = self.projection_result
        if result is None or not result.projections:
            return False
        return _inputs_match_except_bounds(self.domain, result)

    def plan_optimization(
        self,
        options: BoxSsoOptions | None = None,
    ) -> XRayOptimizationWorkPlan:
        """Count the scheduled work of one box optimization before it starts.

        The plan is a diagnostic record: no row or memory limit rejects the optimization, and the
        evaluation caps of the optimizer decide its evaluation-limit status. The plan states no hard
        deadline, because an in-process worker cannot stop evaluator code.

        Parameters
        ----------
        options : BoxSsoOptions | None, default=None
            Explicit options. None uses ``XRayDomain.optimization_options``.

        Returns
        -------
        XRayOptimizationWorkPlan
            Iteration limits, evaluator rows, and largest batch of both phases. Stored-data trimming
            has no stochastic phases or evaluator batches and reports zero counts.

        Raises
        ------
        TypeError
            If ``options`` is neither ``BoxSsoOptions`` nor None.
        ValueError
            If the options are invalid, for example inconsistent phase iteration limits.

        Notes
        -----
        A phase schedule shorter than its iteration count repeats its last entry. The evaluation
        caps bound the scheduled rows: exploration rows by the exploration and total caps,
        consolidation rows by the consolidation cap and the rest of the total cap. The row count is
        an upper bound, because whole-batch admission can leave part of a cap unused.
        """
        selected = self._selected_optimization_options(options)
        if self.domain.sample_data is not None:
            return XRayOptimizationWorkPlan(0, 0, 0, 0)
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
        return XRayOptimizationWorkPlan(
            exploration,
            consolidation,
            exploration_rows + consolidation_rows,
            max(exploration_batch, consolidation_batch),
        )

    def _selected_optimization_options(self, options: BoxSsoOptions | None) -> BoxSsoOptions:
        """Return explicit options, else the options of ``XRayDomain.optimization_options``.

        The planner and the optimizer use this one rule, so that they see the same options.

        Parameters
        ----------
        options : BoxSsoOptions | None
            Explicit options, or None to use the domain options.

        Returns
        -------
        BoxSsoOptions
            ``options`` when given. Otherwise the domain ``BoxSsoOptions``, the options that
            :func:`_box_options_from_mapping` builds from a domain mapping, or the defaults that
            ``XRayDomain.optimization_options`` states for None.

        Raises
        ------
        TypeError
            If ``options`` is neither ``BoxSsoOptions`` nor None.
        """
        if options is not None:
            if not isinstance(options, BoxSsoOptions):
                raise TypeError("options must be BoxSsoOptions or None")
            return options
        configured = self.domain.optimization_options
        if isinstance(configured, BoxSsoOptions):
            return configured
        if isinstance(configured, Mapping):
            return _box_options_from_mapping(configured, stored=self.domain.sample_data is not None)
        if self.domain.sample_data is not None:
            return BoxSsoOptions(
                trimming_passes=TrimmingPasses.REDUCED, maximum_trimming_passes=200
            )
        return BoxSsoOptions()

    def validate_export(self, *, include_optimization: bool = True) -> None:
        """Reject an export of stale results.

        Parameters
        ----------
        include_optimization : bool, default=True
            True for a combined archive, which also needs a current optimization. False for a
            projection table.

        Raises
        ------
        ValueError
            If a retained result that the export includes is stale.
        """
        _validate_export_freshness(self, include_optimization=include_optimization)

    def export_npz(
        self,
        filename: str | Path,
        *,
        compressed: bool = True,
        current: ConfigurationCapture | None = None,
    ) -> Path:
        """Write the bounds, the current results, and the session record to a NumPy (NPZ) archive.

        The destination and freshness checks run before writing. The file is written beside the
        destination and then renamed, so a failure leaves the destination absent.

        Parameters
        ----------
        filename : str | Path
            Destination of the new archive. It must not exist.
        compressed : bool, default=True
            True compresses every member with deflate. False stores the members without compression:
            the write is faster and the file is larger, with identical array values. ``numpy.load``
            reads both forms. Uniformly sampled coordinates and continuous responses compress
            little: for 200,000 rows of 5 variables and 3 quantities, the file grows from 18.3 MB to
            26.3 MB, and the write takes 0.05 s instead of 1.0 s.
        current : ConfigurationCapture or None, default=None
            Capture of the current inputs, as in :meth:`result_configuration_status`. The freshness
            check and the session record compare it. None captures the inputs now. A writer on
            another thread passes the capture that the owner thread took when it checked the export.
            The writer then reads no evaluator or sampler configuration, which a domain snapshot can
            share with the live domain.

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
        return _export_npz(self, filename, compressed=compressed, current=current)

    def export_results_table(
        self, filename: str | Path, *, current: ConfigurationCapture | None = None
    ) -> Path:
        """Write one comma-separated values (CSV) row per sample of the current projections.

        The columns are the design values, the raw measures, the deficits, and the labels. A heading
        that starts with a spreadsheet formula character gets an apostrophe. The table is written to
        a temporary file and then renamed, so a failure leaves no partial table.

        Parameters
        ----------
        filename : str | Path
            Destination of the new table. It must not exist.
        current : ConfigurationCapture or None, default=None
            Capture of the current inputs for the freshness check, as in :meth:`export_npz`. None
            captures the inputs now.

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
        return _export_results_table(self, filename, current=current)

    def export_results_workbook(
        self, filename: str | Path, *, current: ConfigurationCapture | None = None
    ) -> Path:
        """Write the rows of the current projections as an Excel results workbook (XLSX).

        The sheet ``Results`` holds a header row and one row per projection sample, panel by panel
        in the order of the retained projections. Its columns are ``projection`` (the zero-based
        panel index), ``x_variable`` and ``y_variable`` (the names of the panel axes), and then the
        columns of :meth:`export_results_table`: one per design variable, ``measure_<q>`` per
        quantity when raw measures are retained, ``deficit_<q>`` per quantity (the raw deficit,
        before activation), ``classification`` (``Rejected``, else ``PhysicallyInfeasible``, else
        ``Valid`` for a good row, else ``Bad``), ``is_good_performance``,
        ``is_physically_feasible``, ``is_valid``, and ``model_rejected`` (blank without a rejection
        mask). A heading equal to an earlier one after case folding gets the suffix ``_1``, ``_2``,
        and so on, the three leading columns included. After 1,048,575 data rows, the rows continue
        on ``Results 2``, ``Results 3``, and so on, each with the header row. The last sheet
        ``Columns`` holds ``column``, ``kind`` (``projection``, ``axis``, ``design``, ``measure``,
        ``deficit``, or ``label``), ``source`` (the name before the suffix), ``index`` (the
        zero-based variable or quantity index), and ``unit`` of every ``Results`` column.

        A finite number is a numeric cell, a nonfinite number the text ``inf``, ``-inf``, or
        ``nan``, and an unavailable value a blank cell. A name or unit that starts with a
        spreadsheet formula character, after leading spaces, gets an apostrophe, as in the CSV
        table. Every name and unit is a text cell, also a name such as ``#N/A`` that equals an Excel
        error value. The workbook is written to a temporary file and then renamed, so a failure
        leaves no partial workbook. No row or byte limit rejects the export.

        Parameters
        ----------
        filename : str | Path
            Destination of the new workbook. It must not exist.
        current : ConfigurationCapture or None, default=None
            Capture of the current inputs for the freshness check, as in :meth:`export_npz`. None
            captures the inputs now.

        Returns
        -------
        Path
            Path of the written workbook.

        Raises
        ------
        ImportError
            If OpenPyXL is not installed: ``pip install 'designoptpy-core[io]'``.
        RuntimeError
            If no projections were evaluated.
        FileExistsError
            If the destination exists. An export never replaces earlier evidence.
        ValueError
            If the projections are stale, the table is wider than 16,384 columns (the Excel grid),
            or a name or unit holds a control character other than tab, line feed, or carriage
            return, which an XLSX text cell cannot store, or has more than 32,767 characters after
            the apostrophe rule, the length limit of an XLSX text cell.

        Notes
        -----
        An XLSX numeric cell cannot hold infinity or NaN, so these values are texts that a reader
        can tell from a blank cell. OpenPyXL writes a text that starts with ``=`` as a formula, so
        the apostrophe rule also keeps a name as text. Writing takes about 0.2 ms per row with
        OpenPyXL, about 20 times the CSV table, so prefer :meth:`export_results_table` for very
        large projections.
        """
        return _export_results_workbook(self, filename, current=current)

    def session_record(self, *, current: ConfigurationCapture | None = None) -> dict[str, object]:
        """Return a portable record of the inputs, the results, and their freshness.

        The record is compatible with strict JavaScript Object Notation (JSON). Tags distinguish
        unavailable values from NaN and infinity. Callable references are names only; they cannot
        reproduce hidden state.

        Parameters
        ----------
        current : ConfigurationCapture or None, default=None
            Capture of the current inputs for the freshness entries, as in :meth:`export_npz`. None
            captures the inputs now.

        Returns
        -------
        dict[str, object]
            JSON-compatible record of the domain inputs, the retained results, and their freshness
            status.
        """
        return _session_record(self, current=current)
