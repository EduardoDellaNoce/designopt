# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Generate feasible designs from component candidate regions.

Uniform rejection sampling retains inside proposals and can preserve rejected rows as padding.
Individual sampling assembles accepted local rows into complete designs. Hit-and-run sampling
proposes points along approximate retained chords inside proposal boxes.
Rejection samplers stop at their proposal-batch and proposal-count budgets. A sampler that
reaches a budget before it fills the sample raises :class:`SamplingLimitError` with the
completed work. The proposal unit of every budget and count is one component-region membership
test.
Supported numeric domain: ordinary engineering magnitudes in double precision, with plain
formulas. The :mod:`designoptpy.sso.regions` docstring lists the errors outside it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.regions import region_limit_line_search, select_max_distance
from designoptpy.core.validation import validate_integer

from .base import (
    CandidateRegion,
    SamplingMethod,
    _inside_labels,
    _labels_are_row_independent,
    _strict_logical,
)
from .layout import ComponentLayout


def _validated_sampling_boxes(
    regions: Sequence[CandidateRegion], layout: ComponentLayout
) -> list[Box]:
    """Return the sampling box of each region after checking it against its component width.

    Callers check first that ``regions`` has one entry per layout component. A region is
    immutable, so its sampling box stays the same during one sampling call. A box-region
    sampling box summarizes all retained evidence, so the samplers read it once here instead
    of once per proposal batch.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Component regions in layout order.
    layout : ComponentLayout
        Coordinates of each component.

    Returns
    -------
    list of Box
        Sampling box of each region, in layout order.

    Raises
    ------
    ValueError
        If a region or its sampling box has a dimension other than its component width.
    """
    boxes = []
    for region, indices in zip(regions, layout.indices, strict=True):
        box = region.sampling_box
        if region.bounds.dimension != indices.size or box.dimension != indices.size:
            raise ValueError("region dimension must match component layout")
        boxes.append(box)
    return boxes


def _check_sampling_cancelled(cancellation: Callable[[], bool] | None) -> None:
    """Stop cooperatively before an owned proposal batch or direction step.

    Parameters
    ----------
    cancellation : Callable[[], bool] | None
        Function that returns True to stop, or ``None`` for no cancellation.

    Raises
    ------
    RuntimeError
        If ``cancellation`` returns True.
    """
    if cancellation is not None and cancellation():
        raise RuntimeError("region sampling cancelled")


class SamplingLimitError(RuntimeError):
    """Report a rejection sampler that reached a work budget before it filled the sample.

    A rejection sampler draws proposals and keeps the ones inside the regions. It can use its
    proposal cap or its batch limit before it has accepted ``requested_count`` rows. It then
    raises this error, which keeps the completed work, so a caller can charge that work and
    stop with a work-limit status. Cancellation and invalid inputs raise other errors.

    Parameters
    ----------
    message : str
        Description of the exhausted budget.
    attempted_count : int
        Proposals completed before the stop, in the unit of
        :attr:`SamplingControls.maximum_evaluations`: one component-region membership test.
    batches : int
        Proposal batches completed before the stop.
    accepted_count : int
        Accepted rows when the sampler stopped: complete designs for
        :func:`sample_all_feasible`, local rows of the stopped component for
        :func:`sample_individual_feasible`.
    requested_count : int
        Rows that the caller requested, ``number_samples``.
    limit : str
        Exhausted budget: ``"maximum_evaluations"``, ``"maximum_evaluations_per_component"``,
        or ``"maximum_batches"``.
    component : int or None
        Zero-based component that could not fill its rows in independent sampling; ``None``
        for complete-design sampling.
    """

    def __init__(
        self,
        message: str,
        *,
        attempted_count: int,
        batches: int,
        accepted_count: int,
        requested_count: int,
        limit: str,
        component: int | None = None,
    ) -> None:
        """Keep the message and the completed-work counts listed in the class parameters.

        Parameters
        ----------
        message : str
            Description of the exhausted sampling budget.
        attempted_count : int
            Completed component-region membership tests before stopping.
        batches : int
            Completed proposal batches.
        accepted_count : int
            Accepted complete-design rows, or local rows for the stopped component.
        requested_count : int
            Number of rows requested from the sampler.
        limit : str
            Exhausted control: maximum_evaluations, maximum_evaluations_per_component,
            or maximum_batches.
        component : int or None, default=None
            Zero-based stopped component for independent sampling, or None for
            complete-design sampling.

        Returns
        -------
        None
            The constructor returns no value. It stores the supplied counts and reason
            unchanged. The sampler owns their consistency; constructing this error does not
            run sampling.
        """
        super().__init__(message)
        self.attempted_count = attempted_count
        self.batches = batches
        self.accepted_count = accepted_count
        self.requested_count = requested_count
        self.limit = limit
        self.component = component


@dataclass(frozen=True, slots=True, eq=False)
class SamplingResult(ImmutableArrayRecord):
    """Generated samples, padding-generation diagnostics, and proposal work.

    ``samples`` and ``padding_samples`` both have ``layout.dimension`` columns.
    ``attempted_count`` counts proposals and ``batches`` counts
    proposal batches or completed chains, depending on the sampler.
    Candidate samplers return feasible samples. Shape samplers return boundary-shape rows
    and no padding rows.

    Attributes
    ----------
    samples : FloatArray
        Design values with one sample per row.
    padding_samples : FloatArray
        Rejected or auxiliary padding designs with one sample per row.
    attempted_count : int
        Proposals of the sampler, including rejected rows. The rejection samplers count one
        unit per component-region membership test, the unit of
        :attr:`SamplingControls.maximum_evaluations`. A complete-design proposal of
        :func:`sample_all_feasible` therefore counts once per component. Fresh padding fillers
        of :func:`sample_individual_feasible` count one unit per component row. Hit-and-run
        counts its seed candidates and direction draws.
    batches : int
        Number of proposal batches or completed chains, depending on the sampler.
    """

    samples: FloatArray
    padding_samples: FloatArray
    attempted_count: int
    batches: int


@dataclass(frozen=True, slots=True)
class SamplingControls:
    """Proposal and padding caps that a caller passes to a candidate-region sampler.

    Component solution space optimization (SSO) calls every candidate sampler as
    ``sampler(regions, layout, number_samples, rng, *, controls=SamplingControls(...))``.
    Built-in and custom samplers receive the same object and must honor both caps.
    The built-in samplers accept these caps only through ``controls``.

    Attributes
    ----------
    maximum_evaluations : int or None, default=None
        Hard cap on proposals in one sampler call, in the unit of
        ``SamplingResult.attempted_count``. A proposal is one component-region membership test,
        not a model evaluation. A complete-design proposal therefore costs one unit per
        component. ``None`` sets no cap.
    maximum_padding : int or None, default=None
        Hard cap on returned padding rows. ``None`` returns every padding row that the sampler
        retains. Zero requests no padding.

    Raises
    ------
    TypeError
        If ``maximum_evaluations`` or ``maximum_padding`` is neither an integer nor ``None``.
    ValueError
        If ``maximum_evaluations`` is below one or ``maximum_padding`` is negative.

    Notes
    -----
    Component SSO applies one pre-check to every sampler. It stops with ``work-limit``
    before the sampler call when ``number_samples * n_components`` exceeds
    ``maximum_evaluations``. Both rejection samplers need at least that many membership tests.
    Each accepted complete design passed one test per component. Independent sampling accepts
    ``number_samples`` local rows in every component. The rule does not depend on how the
    sampler is wrapped.
    """

    maximum_evaluations: int | None = None
    maximum_padding: int | None = None

    def __post_init__(self) -> None:
        """Require each cap to be an integer in its documented range or None.

        No call-time inputs.

        The method reads ``maximum_evaluations`` and ``maximum_padding`` from this record.
        A supplied evaluation cap is a positive integer; a supplied padding cap is a
        nonnegative integer. None leaves that cap disabled. The method normalizes valid
        values to integers. Construction neither generates proposals nor consumes these
        budgets.

        Returns
        -------
        None
            No return value.
        """
        for name, minimum in (("maximum_evaluations", 1), ("maximum_padding", 0)):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, validate_integer(value, name, minimum=minimum))


# Shared default of the built-in samplers. The record is frozen, so sharing it is safe.
_DEFAULT_SAMPLING_CONTROLS = SamplingControls()


def _require_sampling_controls(controls: object) -> SamplingControls:
    """Return ``controls`` after checking that it is a ``SamplingControls`` record.

    Parameters
    ----------
    controls : object
        Candidate control record.

    Returns
    -------
    SamplingControls
        The same record.

    Raises
    ------
    TypeError
        If ``controls`` is not a ``SamplingControls`` record.
    """
    if not isinstance(controls, SamplingControls):
        raise TypeError("controls must be SamplingControls")
    return controls


def _sampling_options(
    options: Mapping[str, object] | None,
    name: str,
) -> dict[str, object]:
    """Copy and validate a sampler's scoped keyword options.

    Only the outer dictionary is new; its option values remain shared. This is a shallow copy.

    Parameters
    ----------
    options : mapping or None
        String-keyed method options. ``None`` supplies no options.
    name : str
        Parameter name used in validation errors.

    Returns
    -------
    dict
        Independent outer mapping whose values remain unchanged.
    """

    if options is None:
        return {}
    if not isinstance(options, Mapping) or not all(isinstance(option, str) for option in options):
        raise TypeError(f"{name} must be a string-keyed mapping or None")
    return dict(options)


def _needed_prefix(
    points: FloatArray, inside: BoolArray, need: int
) -> tuple[FloatArray, BoolArray]:
    """Return the proposals of one batch up to the last accepted row that the sample needs.

    A batch that does not fill the sample keeps every row. A batch that fills the sample
    stops at its ``need``-th accepted row. The rows after that row are unused: they are
    neither accepted rows nor padding, although their membership tests were charged.

    Parameters
    ----------
    points : FloatArray
        Proposal rows of one batch, in drawing order.
    inside : BoolArray
        Membership label of each proposal row.
    need : int
        Positive number of accepted rows that the sample still needs.

    Returns
    -------
    tuple[FloatArray, BoolArray]
        The kept proposal rows and their labels.

    Notes
    -----
    The accepted rows and the padding are therefore both a prefix of the proposal stream.
    The padding count of a stream does not depend on how the stream is divided into batches.
    """
    accepted = np.flatnonzero(inside)
    if accepted.size < need:
        return points, inside
    cutoff = int(accepted[need - 1]) + 1
    return points[:cutoff], inside[:cutoff]


def _sample_from_method(
    sampler: SamplingMethod,
    box: Box,
    number_samples: int,
    rng: np.random.Generator,
    options: Mapping[str, object],
) -> FloatArray:
    """Invoke a box sampler and validate its sample matrix.

    Parameters
    ----------
    sampler : SamplingMethod
        Function accepting a box, row count, generator, and scoped keyword options.
    box : Box
        Inclusive proposal bounds.
    number_samples : int
        Required row count.
    rng : numpy.random.Generator
        Generator passed to the sampler.
    options : mapping
        Keyword options forwarded to this sampler only.

    Returns
    -------
    FloatArray
        Finite in-box matrix with shape ``(number_samples, box.dimension)``.

    Raises
    ------
    ValueError
        The sampler returns invalid coordinates, shape, or bounds.

    Notes
    -----
    Proposal validation protects layout assembly before any membership classification.
    The sampler's distribution remains the caller's scientific choice.
    The built-in uniform sampler without options constructs the required shape and bounds
    directly, so it needs no repeated output scan. Custom samplers retain every check.
    """

    if sampler is _sample_uniform and not options:
        return _sample_uniform(box, number_samples, rng)
    points = as_float_array(sampler(box, number_samples, rng, **options), name="sampler samples")
    if points.shape != (number_samples, box.dimension) or not np.all(np.isfinite(points)):
        raise ValueError("sampler must return finite samples with the requested shape")
    if np.any(points < box.lower) or np.any(points > box.upper):
        raise ValueError("sampler samples must lie within the proposal box")
    return points


def _adaptive_batch_rows(need: int, full: int, tested: int, accepted: int) -> int:
    """Return the need-sized rows of a later rejection batch for ``adaptive_batch_size``.

    Parameters
    ----------
    need : int
        Positive number of accepted rows still missing.
    full : int
        Positive size of the first batch, the largest batch of the rule.
    tested : int
        Proposals that this sampler tested so far for the same request.
    accepted : int
        Proposals among ``tested`` that were accepted.

    Returns
    -------
    int
        ``ceil(need * tested / accepted)``, the proposals that fill the need at the observed
        acceptance fraction, clipped to ``[1, full]``. ``full`` when no proposal was accepted
        yet, so a sampler without acceptance evidence keeps its first batch size.

    Notes
    -----
    The expected acceptance of a batch of this size equals the need. A batch therefore fills
    the need in about half of the cases, and the rows after the last needed accepted row stay
    few. A low acceptance fraction gives the full batch, so the rule never makes a batch larger
    than the first one. The integer form avoids rounding of the fraction.
    """
    if accepted == 0:
        return full
    return max(1, min(full, -(-need * tested // accepted)))


def sample_all_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    controls: SamplingControls = _DEFAULT_SAMPLING_CONTROLS,
    maximum_batches: int = 1_000,
    maximum_refill_batch_size: int | None = None,
    sample_design_space: bool = False,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    cancellation: Callable[[], bool] | None = None,
    adaptive_batch_size: bool = False,
) -> SamplingResult:
    """Rejection-sample complete designs feasible in every component region.

    The function draws proposals from component boxes and keeps only designs inside every
    component region. This is rejection sampling.
    With uniform proposals, conditioning on acceptance gives a uniform distribution over the
    retained region.

    Each complete-design proposal is tested against all ``k`` component regions, so it costs
    ``k`` units of the proposal count: ``n`` proposals report ``attempted_count = k * n``.

    A batch holds the designs still needed, at most ``maximum_refill_batch_size`` designs and
    at most the remaining allowance divided by ``k``. The accepted designs and the padding are
    a prefix of the proposal stream, so with the built-in uniform sampler the refill cap
    changes the batch count and the end state of ``rng``, not the returned designs.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component in ``layout``.
    layout : ComponentLayout
        Complete, disjoint zero-based variable partition.
    number_samples : int
        Required number of accepted complete designs.
    rng : numpy.random.Generator
        Generator used for every proposal.
    controls : SamplingControls, default=SamplingControls()
        ``maximum_evaluations`` caps the total count of membership tests, ``k`` per
        complete-design proposal. Refills use only the remaining needed rows, at most
        ``maximum_refill_batch_size`` designs, and the remaining allowance; a remaining
        allowance below ``k`` admits no further proposal.
        ``maximum_padding`` caps the rejected complete designs retained as padding. ``None``
        keeps every rejected row of the proposal stream up to the last needed accepted row.
        Retained padding memory grows with the number of rejected proposals.
    maximum_batches : int, default=1000
        Hard proposal-batch limit.
    maximum_refill_batch_size : int | None, default=None
        Optional positive cap on the complete designs of one batch, independent of the total
        allowance and of ``number_samples``. ``None`` sets no cap. A smaller cap needs more
        batches at low acceptance and draws fewer unused designs at high acceptance.
    sample_design_space : bool, default=False
        Sample full region bounds instead of tighter sampling boxes.
    adaptive_batch_size : bool, default=False
        If false, every batch holds the designs still needed, at most
        ``maximum_refill_batch_size``. If true, the first batch holds
        ``full = min(number_samples, maximum_refill_batch_size)`` designs (``number_samples``
        without a cap), and a later batch holds the designs expected to fill the need at the
        joint acceptance fraction observed so far, at most ``full`` (see
        :func:`_adaptive_batch_rows`). At low joint acceptance this needs fewer batches: in an
        example at 0.8 percent joint acceptance, 115 instead of 694. Tradeoff: more designs
        are drawn after the last needed one, so the generator ends in another state and later
        seeded draws, ``attempted_count``, ``batches``, and the point of a sampling limit
        change.
    sampler : callable, optional
        Proposal sampler returning ``(batch_size, layout.dimension)``.
    sampling_method_options : mapping, optional
        Scoped keyword arguments forwarded only to ``sampler``.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned sampling work.

    Returns
    -------
    SamplingResult
        Accepted and rejected complete designs plus attempt diagnostics.

    Raises
    ------
    TypeError
        ``number_samples`` or ``maximum_batches`` is not an integer, or
        ``maximum_refill_batch_size`` is neither an integer nor None.
    ValueError
        ``number_samples`` is negative, ``maximum_batches`` or ``maximum_refill_batch_size``
        is below one, or the regions do not match a complete layout.
    SamplingLimitError
        ``maximum_evaluations`` or ``maximum_batches`` is reached before ``number_samples`` rows
        are accepted. The error keeps the completed counts. It is a ``RuntimeError``.
    RuntimeError
        ``cancellation`` stops the sampling.
    """

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("all-feasible sampling requires a complete component partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    adaptive_batch_size = _strict_logical(adaptive_batch_size, "adaptive_batch_size")
    maximum_evaluations = _require_sampling_controls(controls).maximum_evaluations
    maximum_padding = controls.maximum_padding
    number_samples, maximum_batches, _ = _validate_sampling_limits(number_samples, maximum_batches)
    if maximum_refill_batch_size is not None:
        maximum_refill_batch_size = validate_integer(
            maximum_refill_batch_size, "maximum_refill_batch_size", minimum=1
        )
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")
    base_sampler = _sample_uniform if sampler is None else sampler
    if not callable(base_sampler):
        raise TypeError("sampler must be callable or None")
    sampler_options = _sampling_options(sampling_method_options, "sampling_method_options")
    sampling_boxes = _validated_sampling_boxes(regions, layout)
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)

    accepted: list[FloatArray] = []
    rejected: list[FloatArray] = []
    rejected_count = 0
    attempted = 0
    batches = 0
    need = number_samples
    lower = np.empty(layout.dimension, dtype=float)
    upper = np.empty(layout.dimension, dtype=float)
    for region, indices, sampling_box in zip(regions, layout.indices, sampling_boxes, strict=True):
        box = region.bounds if sample_design_space else sampling_box
        lower[indices] = box.lower
        upper[indices] = box.upper
    proposal_box = Box(lower, upper)
    # One complete-design proposal is one membership test in each of the k component regions.
    tests_per_proposal = len(regions)
    # The first batch and the largest batch of the adaptive rule.
    full_batch_size = (
        number_samples
        if maximum_refill_batch_size is None
        else min(number_samples, maximum_refill_batch_size)
    )
    limit = "maximum_batches"
    while need > 0 and batches < maximum_batches:
        # Without a cap, full_batch_size is number_samples, so the batch is the need.
        batch_size = min(need, full_batch_size)
        if adaptive_batch_size and batches:
            batch_size = _adaptive_batch_rows(
                need, full_batch_size, attempted // tests_per_proposal, number_samples - need
            )
        if maximum_evaluations is not None:
            batch_size = min(batch_size, (maximum_evaluations - attempted) // tests_per_proposal)
        if batch_size <= 0:
            limit = "maximum_evaluations"
            break
        _check_sampling_cancelled(cancellation)
        points = _sample_from_method(
            base_sampler,
            proposal_box,
            batch_size,
            rng,
            sampler_options,
        )
        inside = np.ones(batch_size, dtype=bool)
        for region, indices in zip(regions, layout.indices, strict=True):
            inside &= _inside_labels(region, points[:, indices])
        kept, kept_inside = _needed_prefix(points, inside, need)
        take = int(np.count_nonzero(kept_inside))
        if take:
            accepted.append(kept[kept_inside])
        padding_rows = kept[~kept_inside]
        if maximum_padding is not None:
            padding_rows = padding_rows[: max(maximum_padding - rejected_count, 0)]
        if padding_rows.size:
            rejected.append(padding_rows)
            rejected_count += padding_rows.shape[0]
        need -= take
        attempted += batch_size * tests_per_proposal
        batches += 1
    if need:
        raise SamplingLimitError(
            "candidate-region sampling limit reached before filling the sample",
            attempted_count=attempted,
            batches=batches,
            accepted_count=number_samples - need,
            requested_count=number_samples,
            limit=limit,
        )
    samples = np.vstack(accepted) if accepted else np.empty((0, layout.dimension), dtype=float)
    padding = np.vstack(rejected) if rejected else np.empty((0, layout.dimension), dtype=float)
    return SamplingResult(samples, padding, attempted, batches)


def sample_individual_feasible(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    controls: SamplingControls = _DEFAULT_SAMPLING_CONTROLS,
    maximum_batches: int = 1_000,
    maximum_evaluations_per_component: int | None = None,
    maximum_refill_batch_size: int | None = None,
    sample_design_space: bool = False,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    cancellation: Callable[[], bool] | None = None,
    require_complete_component_partition: bool = True,
    adaptive_batch_size: bool = False,
) -> SamplingResult:
    """Sample each component independently, then assemble complete design rows.

    Rejection sampling continues until each component has ``number_samples`` accepted rows.
    Rows with matching positions combine into full designs. Rejected local points supply optional
    padding.
    Fresh box proposals fill missing component values in padding rows, within the remaining proposal
    allowances.
    If an incomplete partition is permitted, uncovered columns remain ``NaN``.

    Each component accepts proposals only when they lie inside its region. This is rejection
    sampling, applied separately before assembling complete designs.

    Each batch of a component holds ``number_samples`` proposals, limited by
    ``maximum_refill_batch_size`` and the remaining allowances. The batch size stays constant
    while a component fills, so 1000 batches tolerate an acceptance rate near ``1/1000``. A
    batch of only the rows still needed would exhaust near ``ln(number_samples)/1000``. The
    tradeoff is more membership tests per filled sample at high acceptance, because the rows
    after the last needed accepted row are tested and not used. The accepted rows and the
    padding are both a prefix of the proposal stream.

    Parameters
    ----------
    regions : Sequence[CandidateRegion]
        Candidate regions in component order.
    layout : ComponentLayout
        Zero-based mapping from component to full-design coordinates.
    number_samples : int
        Number of feasible rows required from each component and therefore in
        the assembled full-design sample matrix.
    rng : np.random.Generator
        Random generator used for sampling. Sampling advances its state.
    controls : SamplingControls, default=SamplingControls()
        ``maximum_evaluations`` is a hard operation total that counts local proposals across
        all components and padding completion. Each local proposal is one membership test of
        its component region; each fresh padding filler counts one unit per component row.
        ``maximum_padding`` caps the retained padding rows. ``None`` retains every rejected
        row of each component's proposal stream up to its last needed accepted row. Retained
        padding memory grows with the number of rejected proposals.
    maximum_batches : int
        Maximum proposal batches permitted for each component.
    maximum_evaluations_per_component : int | None
        Additional optional proposal cap for each component, in the same unit.
    maximum_refill_batch_size : int | None
        Optional positive cap on the proposals of one batch. A smaller cap saves membership
        tests at high acceptance and needs more batches at low acceptance. ``None`` sets no
        cap, so one batch holds ``number_samples`` proposals.
    adaptive_batch_size : bool, default=False
        If false, every batch holds the full batch size. If true, the first batch of a
        component keeps that size, and a later batch holds the proposals expected to fill
        the remaining need at the acceptance fraction observed in that component, at most the
        full size (see :func:`_adaptive_batch_rows`). At high acceptance this tests fewer
        proposals that are not used: in an example at 90 percent acceptance, 1134 instead of
        2000. Tradeoff: fewer proposals are drawn, so the generator
        ends in another state and later seeded draws, ``attempted_count``, ``batches``, and the
        work charged to the caps change. More batches can be needed, so ``maximum_batches``
        can stop a request that the default fills.
    sample_design_space : bool
        Sample each outer design box instead of its current proposal box. Region membership still
        determines accepted rows.
    sampler : SamplingMethod | None
        Optional box sampling function. ``None`` selects uniform sampling.
    sampling_method_options : Mapping[str, object] | None
        Keyword options forwarded only to the sampling method.
    require_complete_component_partition : bool
        Require components to cover every design column. If false, uncovered columns remain ``NaN``.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned sampling work.

    Returns
    -------
    SamplingResult
        Complete design rows and assembled padding diagnostics.

    Raises
    ------
    TypeError
        ``number_samples`` or ``maximum_batches`` is not an integer, or
        ``maximum_evaluations_per_component`` or ``maximum_refill_batch_size`` is neither an
        integer nor None.
    ValueError
        ``number_samples`` is negative, ``maximum_batches``,
        ``maximum_evaluations_per_component``, or ``maximum_refill_batch_size`` is below one,
        or the regions do not match the layout.
    SamplingLimitError
        A component reaches ``maximum_evaluations``, ``maximum_evaluations_per_component``, or
        ``maximum_batches`` before it accepts ``number_samples`` rows. The error keeps the
        completed counts of the whole operation and names the component. It is a
        ``RuntimeError``.
    RuntimeError
        ``cancellation`` stops the sampling.
    """

    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    require_complete_component_partition = _strict_logical(
        require_complete_component_partition,
        "require_complete_component_partition",
    )
    covered = np.unique(np.concatenate(layout.indices))
    complete = np.array_equal(covered, np.arange(layout.dimension))
    if require_complete_component_partition and not complete:
        raise ValueError("components must form a complete zero-based partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    adaptive_batch_size = _strict_logical(adaptive_batch_size, "adaptive_batch_size")
    maximum_evaluations = _require_sampling_controls(controls).maximum_evaluations
    maximum_padding = controls.maximum_padding
    number_samples, maximum_batches, maximum_evaluations_per_component = _validate_sampling_limits(
        number_samples, maximum_batches, maximum_evaluations_per_component
    )
    if maximum_refill_batch_size is not None:
        maximum_refill_batch_size = validate_integer(
            maximum_refill_batch_size, "maximum_refill_batch_size", minimum=1
        )
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")
    base_sampler = _sample_uniform if sampler is None else sampler
    if not callable(base_sampler):
        raise TypeError("sampler must be callable or None")
    sampler_options = _sampling_options(sampling_method_options, "sampling_method_options")
    sampling_boxes = _validated_sampling_boxes(regions, layout)
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)

    requested_batch_size = (
        number_samples
        if maximum_refill_batch_size is None
        else min(number_samples, maximum_refill_batch_size)
    )
    samples = np.full((number_samples, layout.dimension), np.nan, dtype=float)
    padding_components: list[FloatArray] = []
    attempted_total = 0
    batches_total = 0
    attempted_components: list[int] = []
    for component, (region, indices) in enumerate(zip(regions, layout.indices, strict=True)):
        accepted: list[FloatArray] = []
        need = number_samples
        attempted = 0
        batches = 0
        rejected: list[FloatArray] = []
        rejected_count = 0
        limit = "maximum_batches"
        while need and batches < maximum_batches:
            batch_size = requested_batch_size
            if adaptive_batch_size and batches:
                batch_size = _adaptive_batch_rows(
                    need, requested_batch_size, attempted, number_samples - need
                )
            if maximum_evaluations is not None:
                batch_size = min(batch_size, maximum_evaluations - attempted_total - attempted)
                if batch_size <= 0:
                    limit = "maximum_evaluations"
                    break
            if maximum_evaluations_per_component is not None:
                batch_size = min(batch_size, maximum_evaluations_per_component - attempted)
                if batch_size <= 0:
                    limit = "maximum_evaluations_per_component"
                    break
            box = region.bounds if sample_design_space else sampling_boxes[component]
            _check_sampling_cancelled(cancellation)
            points = _sample_from_method(
                base_sampler,
                box,
                batch_size,
                rng,
                sampler_options,
            )
            inside = _inside_labels(region, points)
            kept, kept_inside = _needed_prefix(points, inside, need)
            take = int(np.count_nonzero(kept_inside))
            if take:
                accepted.append(kept[kept_inside])
            padding_rows = kept[~kept_inside]
            if maximum_padding is not None:
                padding_rows = padding_rows[: max(maximum_padding - rejected_count, 0)]
            if padding_rows.size:
                rejected.append(padding_rows)
                rejected_count += padding_rows.shape[0]
            need -= take
            attempted += batch_size
            batches += 1
        if need:
            raise SamplingLimitError(
                "candidate-region sampling limit reached before filling the sample",
                attempted_count=attempted_total + attempted,
                batches=batches_total + batches,
                accepted_count=number_samples - need,
                requested_count=number_samples,
                limit=limit,
                component=component,
            )
        samples[:, indices] = np.vstack(accepted)
        component_padding = (
            np.vstack(rejected) if rejected else np.empty((0, indices.size), dtype=float)
        )
        padding_components.append(component_padding)
        attempted_components.append(attempted)
        attempted_total += attempted
        batches_total += batches
    padding_count = max((item.shape[0] for item in padding_components), default=0)
    if maximum_padding is not None:
        padding_count = min(padding_count, maximum_padding)
    # Padding is optional evidence: find the largest retained prefix whose
    # fresh fillers fit the operation and component allowances.
    low, high = 0, padding_count
    while low < high:
        proposed_count = (low + high + 1) // 2
        missing = [max(proposed_count - item.shape[0], 0) for item in padding_components]
        global_ok = (
            maximum_evaluations is None or attempted_total + sum(missing) <= maximum_evaluations
        )
        component_ok = maximum_evaluations_per_component is None or all(
            used + extra <= maximum_evaluations_per_component
            for used, extra in zip(attempted_components, missing, strict=True)
        )
        if global_ok and component_ok:
            low = proposed_count
        else:
            high = proposed_count - 1
    padding_count = low
    padding = np.full((padding_count, layout.dimension), np.nan, dtype=float)
    for component_padding, region, indices, sampling_box in zip(
        padding_components, regions, layout.indices, sampling_boxes, strict=True
    ):
        retained = min(component_padding.shape[0], padding_count)
        if retained:
            padding[:retained, indices] = component_padding[:retained]
        if retained < padding_count:
            box = region.bounds if sample_design_space else sampling_box
            attempted_total += padding_count - retained
            batches_total += 1
            padding[retained:, indices] = _sample_from_method(
                base_sampler,
                box,
                padding_count - retained,
                rng,
                sampler_options,
            )
    return SamplingResult(samples, padding, attempted_total, batches_total)


def _sample_uniform(
    box: Box,
    number_samples: int,
    rng: np.random.Generator,
    **options: object,
) -> FloatArray:
    """Draw uniform box samples and reject unsupported keyword options.

    Parameters
    ----------
    box : Box
        Finite box to sample.
    number_samples : int
        Nonnegative number of rows.
    rng : numpy.random.Generator
        Generator advanced by the draw.
    **options : object
        Must be empty; the uniform sampler has no options.

    Returns
    -------
    FloatArray, shape (number_samples, box.dimension)
        Independent uniform rows in ``[box.lower, box.upper)``.

    Raises
    ------
    ValueError
        If any keyword option is given.
    """
    if options:
        unknown = ", ".join(sorted(options))
        raise ValueError(f"uniform sampler does not accept options: {unknown}")
    return box.interpolate(rng.random((number_samples, box.dimension)))


def _validate_sampling_limits(
    number_samples: int,
    maximum_batches: int,
    maximum_evaluations_per_component: int | None = None,
) -> tuple[int, int, int | None]:
    """Validate the requested row count and the sampler's own batch and component caps.

    ``SamplingControls`` validates the caller's proposal and padding caps when it is built.
    The callers use the returned built-in integers, so a NumPy integer input such as
    ``np.int8(64)`` cannot overflow in the attempt and row arithmetic.

    Parameters
    ----------
    number_samples : int
        Requested accepted rows, zero or more.
    maximum_batches : int
        Positive cap on proposal batches.
    maximum_evaluations_per_component : int or None, optional
        Positive cap on membership tests of one component, or None for no cap.

    Returns
    -------
    tuple[int, int, int | None]
        ``number_samples``, ``maximum_batches``, and ``maximum_evaluations_per_component`` as
        built-in integers. The component cap stays None when no cap is given.

    Raises
    ------
    TypeError
        A count is not an integer, or the component cap is neither an integer nor None.
    ValueError
        ``number_samples`` is negative, or a cap is below one.
    """
    component_cap = (
        None
        if maximum_evaluations_per_component is None
        else validate_integer(
            maximum_evaluations_per_component, "maximum_evaluations_per_component", minimum=1
        )
    )
    return (
        validate_integer(number_samples, "number_samples", minimum=0),
        validate_integer(maximum_batches, "maximum_batches", minimum=1),
        component_cap,
    )


def sample_set_hit_and_run(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    number_samples: int,
    rng: np.random.Generator,
    *,
    controls: SamplingControls = _DEFAULT_SAMPLING_CONTROLS,
    number_candidate_samples: int | None = None,
    steps_per_sample: int = 3,
    maximum_direction_attempts: int = 100,
    cancellation: Callable[[], bool] | None = None,
    boundary_refinement_steps: int = 8,
    sample_design_space: bool = False,
    sampler: SamplingMethod | None = None,
    sampling_method_options: Mapping[str, object] | None = None,
    boundary_locator: Callable[
        [CandidateRegion, FloatArray, FloatArray, Box, int], tuple[float, float]
    ]
    | None = None,
    selection: str = "max_distance",
    selection_strategy: Callable[[FloatArray, FloatArray, int, np.random.Generator], IntArray]
    | None = None,
    selection_distance_options: Sequence[object] | Mapping[str, object] | None = None,
    batch_chains: bool = False,
) -> SamplingResult:
    """Sample component regions with bounded set hit-and-run walks.

    Each component runs separately seeded chains. Known active designs supply
    seeds; if none is available, bounded rejection sampling locates a seed.
    A chain is a sequence of designs. A chord is a bounded line segment along
    a sampled direction. Each proposal draws a uniform position between the
    locator's chord endpoints, then must pass candidate-region membership.

    The default locator starts with box-ray endpoints. If an endpoint is
    outside the region, membership bisection shortens that ray to an approximate
    inside endpoint. This is a retained-chord approximation under a convex,
    single-interval assumption. Nonconvex searches do not enumerate disconnected
    line intervals. Holes can cause rejected proposals, and separated intervals
    can remain unexplored even though every returned point passes membership.

    Each chain requests up to ``steps_per_sample`` transitions. If attempts fail
    to find a valid proposal, end that chain early and return its current point.
    The result can repeat points or return an unchanged seed. Feasibility does
    not establish that every requested transition occurred.
    Default box draws and chord draws use endpoint interpolation. The default
    chord locator requires finite box side lengths, the supported domain of
    ordinary engineering magnitudes. Custom boundary locators keep their
    physical signed-distance contract.

    Under the default rules, the next accepted point depends on the current point and newly sampled
    randomness. This is a Markov-chain walk. Finite walks and candidate selection can produce
    correlated or nonuniform samples; they do not guarantee independent uniform output.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per complete-layout component.
    layout : ComponentLayout
        Complete, disjoint variable partition.
    number_samples : int
        Number of final full designs.
    rng : numpy.random.Generator
        Generator for seeds, directions, chord positions, and selection.
    controls : SamplingControls, default=SamplingControls()
        Caller caps. This sampler returns no padding rows, so it honors every
        ``maximum_padding``. Its walk budgets limit its work, so it rejects a
        ``maximum_evaluations`` cap.
    number_candidate_samples : int, optional
        Candidate chain count per component, at least ``number_samples``. If omitted,
        use ``10 * number_samples`` chains. More chains increase walk work and the
        selection pool; they do not guarantee better coverage.
    steps_per_sample : int, default=3
        Maximum requested transitions per chain. Failed direction/proposal
        attempts end the chain early at its current point, possibly its seed.
    maximum_direction_attempts : int, default=100
        Limit for finding each valid direction/proposal and any initial seed.
    boundary_refinement_steps : int, default=8
        Bisection iterations used when a box-ray endpoint lies outside the
        region. More iterations cost more membership checks and refine the
        detected chord endpoint; they do not find all disconnected intervals.
    sample_design_space : bool, default=False
        If true, initialize and bound chains with each region's outer design
        bounds instead of its potentially tighter sampling box.
    sampler : callable, optional
        Direction sampler. It receives a centered box with lower -1 and upper 1
        on every component coordinate, a count, and the generator. Returned
        directions are normalized before chord construction. It has the same
        interface as the proposal sampler of :func:`sample_individual_feasible`.
        ``None`` draws uniform directions in the centered box.
    sampling_method_options : mapping, optional
        Keyword options forwarded only to the direction sampler.
    boundary_locator : callable, optional
        Returns lower and upper signed chord distances for a region, current
        point, unit direction, bounding box, and refinement-step count.
    selection : {"max_distance", "random"}, default="max_distance"
        Policy for reducing chain endpoints to requested samples. Max-distance
        greedily chooses the largest nearest distance to seeds and earlier
        selections. Random chooses distinct chain indices without that coverage
        preference. Neither guarantees independent uniform finite-walk output.
    selection_strategy : callable, optional
        Custom selector returning ``number_samples`` distinct zero-based integer
        indices into the candidate-chain rows. Real values must be exact integers;
        a value such as ``0.9`` raises ``ValueError`` instead of being truncated.
    selection_distance_options : sequence or mapping, optional
        Name-value controls for maximum-distance selection, including
        normalization, SciPy metric name, and metric keyword arguments.
        Defaults use Euclidean distance after scaling pooled seeds and chain
        endpoints by each coordinate range. Equal fractions of nonzero ranges
        then have equal weight; changing this policy can change selected rows.
    batch_chains : bool, default=False
        If false, the chains of a component advance one after the other, and every
        direction, chord search, and proposal uses its own calls with one row. If true,
        all chains of a component advance together in rounds: one direction call, one chord
        search, and one proposal test serve every chain that still needs its current
        transition (see :func:`_advance_chains_together`). Each chain keeps its transition
        and retry rule, so the sampling distribution is the same, and the work per round is
        paid once instead of once per chain. Tradeoff: the generator is read in another
        order, so the same seed gives other samples. A custom ``sampler`` receives one call
        with one row per pending chain instead of one call per row, which can change a
        sampler with correlated rows. Cancellation is checked once per round. It requires
        the default chord locator, because ``boundary_locator`` takes one point per call.
        ``attempted_count`` still counts drawn directions, and ``batches`` counts chains.
        Only the exact built-in box, hull, corner, and planar regions receive grouped
        membership calls. Every other region, also a subclass, can label a row by the other
        rows of a call, so it receives one row per call, as in the chain-by-chain walk.
    cancellation : callable or None
        Cooperative zero-argument predicate checked before owned sampling work.

    Returns
    -------
    SamplingResult
        Selected feasible full designs, no padding rows, and proposal/chain
        diagnostics. Repeated designs and unchanged seeds can occur.

    Raises
    ------
    RuntimeError
        If no feasible seed can be found.
    TypeError
        If ``number_samples``, ``number_candidate_samples``, or a walk limit is not an integer.
    ValueError
        If limits, layout, strategy options, or caller-supplied configured function outputs are
        invalid, or if ``controls.maximum_evaluations`` is set. The default chord locator also
        raises it when a proposal box side length is outside the floating-point range. Also if
        ``batch_chains`` is true with a ``boundary_locator``.

    Notes
    -----
    The default selection uses
    :func:`designoptpy.core.regions.select_max_distance`. It first compares every
    candidate with the seed set, then updates nearest distances after each
    choice. This greedy rule seeks spread without globally optimizing the final
    set. More chains increase these distance comparisons as well as walk work.
    Random selection removes this explicit coverage objective and its distance
    work, while retaining the same finite-walk limitations.
    Longer walks can explore farther but cost more direction and membership
    work. Their finite length does not establish convergence to a uniform
    distribution. Disconnected or narrow geometry can restrict exploration.
    In a measurement with 200 chains of three steps, ``batch_chains=True`` took 23 ms
    instead of 2.1 s for a planar region with 20 cuts in three coordinates; most of the
    chain-by-chain time is the fixed cost of the many one-row calls.
    """

    number_samples = validate_integer(number_samples, "number_samples", minimum=0)
    if _require_sampling_controls(controls).maximum_evaluations is not None:
        raise ValueError(
            "sample_set_hit_and_run does not support controls.maximum_evaluations; "
            "its walk budgets limit the work"
        )
    # Walk limits: transitions per chain, attempts per transition, and chord bisections.
    steps_per_sample = validate_integer(steps_per_sample, "steps_per_sample", minimum=1)
    maximum_direction_attempts = validate_integer(
        maximum_direction_attempts, "maximum_direction_attempts", minimum=1
    )
    boundary_refinement_steps = validate_integer(
        boundary_refinement_steps, "boundary_refinement_steps", minimum=1
    )
    if len(regions) != len(layout.indices):
        raise ValueError("region and component counts differ")
    if not layout.require_complete:
        raise ValueError("hit-and-run sampling requires a complete component partition")
    sample_design_space = _strict_logical(sample_design_space, "sample_design_space")
    batch_chains = _strict_logical(batch_chains, "batch_chains")
    if batch_chains and boundary_locator is not None:
        raise ValueError("batch_chains requires the default boundary_locator")
    chain_count = (
        10 * number_samples if number_candidate_samples is None else number_candidate_samples
    )
    chain_count = validate_integer(chain_count, "number_candidate_samples", minimum=number_samples)
    criterion = parse_choice(selection, ("max_distance", "random"), name="selection")
    sample_direction = _sample_uniform if sampler is None else sampler
    direction_options = _sampling_options(sampling_method_options, "sampling_method_options")
    locate_boundary = _region_chord if boundary_locator is None else boundary_locator
    if not callable(sample_direction) or not callable(locate_boundary):
        raise TypeError("sampler and boundary_locator must be callable")
    if selection_strategy is not None and not callable(selection_strategy):
        raise TypeError("selection_strategy must be callable or None")
    normalize_selection, selection_metric, distance_options = _selection_distance_config(
        selection_distance_options
    )
    if cancellation is not None and not callable(cancellation):
        raise TypeError("cancellation must be callable or None")
    sampling_boxes = _validated_sampling_boxes(regions, layout)
    if number_samples == 0:
        empty = np.empty((0, layout.dimension), dtype=float)
        return SamplingResult(empty, empty.copy(), 0, 0)
    samples = np.empty((number_samples, layout.dimension), dtype=float)
    attempted = 0
    batches = 0
    for region, indices, sampling_box in zip(regions, layout.indices, sampling_boxes, strict=True):
        box = region.bounds if sample_design_space else sampling_box
        if boundary_locator is None and not np.all(np.isfinite(box.lengths)):
            raise ValueError("hit-and-run box side length is outside the floating-point range")
        definition = region.definition
        active = (
            definition.samples[definition.is_inside]
            if definition is not None
            else np.empty((0, indices.size), dtype=float)
        )
        seeds = (
            active[_inside_labels(region, active)] if active.size else np.empty((0, indices.size))
        )
        if seeds.shape[0] == 0:
            for _ in range(maximum_direction_attempts):
                _check_sampling_cancelled(cancellation)
                count = max(chain_count * 2, 16)
                candidates = box.interpolate(rng.random((count, indices.size)))
                attempted += candidates.shape[0]
                inside = candidates[_inside_labels(region, candidates)]
                if inside.shape[0]:
                    seeds = inside
                    break
            if seeds.shape[0] == 0:
                raise RuntimeError("could not find a feasible hit-and-run seed")
        seed_indices = rng.integers(0, seeds.shape[0], chain_count)
        chains = seeds[seed_indices].copy()
        if batch_chains:
            attempted += _advance_chains_together(
                region,
                chains,
                box,
                rng,
                steps_per_sample=steps_per_sample,
                maximum_direction_attempts=maximum_direction_attempts,
                boundary_refinement_steps=boundary_refinement_steps,
                sample_direction=sample_direction,
                direction_options=direction_options,
                cancellation=cancellation,
            )
            batches += chain_count
        else:
            free_coordinates = box.upper > box.lower
            direction_box = Box(-np.ones(indices.size), np.ones(indices.size))
            for chain_index in range(chain_count):
                current = chains[chain_index]
                for _ in range(steps_per_sample):
                    moved = False
                    for _ in range(maximum_direction_attempts):
                        _check_sampling_cancelled(cancellation)
                        direction_sample = _sample_from_method(
                            sample_direction,
                            direction_box,
                            1,
                            rng,
                            direction_options,
                        )
                        attempted += 1
                        direction = direction_sample[0].copy()
                        direction[~free_coordinates] = 0.0
                        largest = float(np.max(np.abs(direction)))
                        if largest == 0.0:
                            if not np.any(free_coordinates) and np.any(direction_sample != 0.0):
                                moved = True
                                break
                            continue
                        # Division by the largest component keeps tiny and large directions finite.
                        # It also sets the rounding of every walk direction, so it stays.
                        direction /= largest
                        norm = np.linalg.norm(direction)
                        direction /= norm
                        chord_lower, chord_upper = locate_boundary(
                            region,
                            current,
                            direction,
                            box,
                            boundary_refinement_steps,
                        )
                        if (
                            not np.isfinite(chord_lower)
                            or not np.isfinite(chord_upper)
                            or chord_lower > chord_upper
                        ):
                            continue
                        left = np.clip(current + chord_lower * direction, box.lower, box.upper)
                        right = np.clip(current + chord_upper * direction, box.lower, box.upper)
                        # One common fraction keeps the proposal on the chord.
                        fraction = rng.random()
                        chord_box = Box(np.minimum(left, right), np.maximum(left, right))
                        fractions = np.where(left <= right, fraction, 1.0 - fraction)[None, :]
                        proposal = chord_box.interpolate(fractions)[0]
                        if _inside_labels(region, proposal[None, :])[0]:
                            current = proposal
                            moved = True
                            break
                    if not moved:
                        break
                chains[chain_index] = current
                batches += 1
        if selection_strategy is not None:
            selected = _selection_indices(selection_strategy(seeds, chains, number_samples, rng))
        elif criterion == "random":
            selected = rng.choice(chain_count, number_samples, replace=False)
        else:
            selected = select_max_distance(
                seeds,
                chains,
                number_samples,
                normalize_dimensions=normalize_selection,
                metric=selection_metric,
                distance_options=distance_options,
            )
        if (
            selected.shape != (number_samples,)
            or np.any((selected < 0) | (selected >= chain_count))
            or np.unique(selected).size != selected.size
        ):
            raise ValueError("selection_strategy returned invalid candidate indices")
        samples[:, indices] = chains[selected]
    return SamplingResult(samples, np.empty((0, layout.dimension)), attempted, batches)


def _selection_indices(value: object) -> IntArray:
    """Return the candidate-row indices of a custom selection strategy as an integer vector.

    Parameters
    ----------
    value : object
        Strategy output: integer indices, or real values that are exact integers.

    Returns
    -------
    IntArray
        Flattened ``int64`` indices. The caller checks their count, range, and uniqueness.

    Raises
    ------
    ValueError
        The output contains a value that is not an exact integer, such as ``0.9``.

    Notes
    -----
    A cast to an integer type truncates toward zero, so ``[0.9, 1.9]`` would silently select
    rows ``[0, 1]``. Converting without a type and then checking the values keeps such an output
    an error instead of a different selection.
    """
    raw = np.asarray(value).reshape(-1)
    if raw.dtype.kind in "iu":
        return raw.astype(np.int64)
    if raw.dtype.kind != "f" or not np.all(np.isfinite(raw)) or np.any(raw != np.rint(raw)):
        raise ValueError("selection_strategy must return integer candidate indices")
    return raw.astype(np.int64)


def _region_chord(
    region: CandidateRegion,
    current: FloatArray,
    direction: FloatArray,
    box: Box,
    refinement_steps: int,
) -> tuple[float, float]:
    """Return signed physical chord distances around an inside point.

    Parameters
    ----------
    region : CandidateRegion
        Region queried at box endpoints and refinement points.
    current : FloatArray
        Inside physical point with shape ``(box.dimension,)``.
    direction : FloatArray
        Finite nonzero physical direction. Unit length makes distances Euclidean lengths.
    box : Box
        Proposal bounds containing ``current``.
    refinement_steps : int
        Positive bisection depth for an endpoint outside the region.

    Returns
    -------
    tuple of float and float
        Nonpositive lower and nonnegative upper ray parameters. Finite-width box rays give
        finite limits.

    Notes
    -----
    The search first finds each box-ray endpoint. If the endpoint is outside, it bisects
    between the endpoint and the inside seed. It keeps the inside half after each membership
    query. For a nonconvex region, this search does not enumerate every disconnected interval
    on the line. Each sampled proposal is checked again.

    A built-in region labels each row independently of the other rows of a call (see
    :func:`~designoptpy.sso.regions.base._labels_are_row_independent`). For such a region the
    search queries both endpoints in one call and then bisects both sides in lockstep, with one
    call per bisection round. Each side receives the same midpoints and labels as alone, so
    the limits are the same. Every other region receives one row per call, side after side.
    """
    if not np.any(direction) or np.any(~np.isfinite(direction)):
        raise ValueError("direction must be finite and nonzero")
    if np.any(current < box.lower) or np.any(current > box.upper):
        raise ValueError("current must lie within the chord box")
    limits, _ = region_limit_line_search(
        None,
        np.vstack((current, current)),
        np.vstack((-direction, direction)),
        box,
    )
    chord_lower, chord_upper = -float(limits[0]), float(limits[1])

    def inside_limit(limit: float) -> float:
        """Return the signed scalar limit used by a region chord search.

        Parameters
        ----------
        limit : float
            Signed chord distance from the current point along the unit direction.

        Returns
        -------
        float
            Signed scalar distance to the active region boundary.
        """
        endpoint = current + limit * direction
        if _inside_labels(region, endpoint[None, :])[0]:
            return limit
        inside_t = 0.0
        outside_t = limit
        for _ in range(refinement_steps):
            midpoint = inside_t / 2.0 + outside_t / 2.0
            point = current + midpoint * direction
            if _inside_labels(region, point[None, :])[0]:
                inside_t = midpoint
            else:
                outside_t = midpoint
        return inside_t

    if not _labels_are_row_independent(region):
        return inside_limit(chord_lower), inside_limit(chord_upper)
    lower, upper = _region_chords(
        region, current[None, :], direction[None, :], box, refinement_steps
    )
    return float(lower[0]), float(upper[0])


def _region_chords(
    region: CandidateRegion,
    current: FloatArray,
    direction: FloatArray,
    box: Box,
    refinement_steps: int,
) -> tuple[FloatArray, FloatArray]:
    """Return the signed chord limits of many chains with one membership call per round.

    Parameters
    ----------
    region : CandidateRegion
        Region queried at the box-ray endpoints and the refinement points.
    current : FloatArray, shape (n_chains, box.dimension)
        Inside physical points, one per chain, inside ``box``.
    direction : FloatArray, shape (n_chains, box.dimension)
        Finite nonzero unit directions, one per chain.
    box : Box
        Proposal bounds with finite side lengths.
    refinement_steps : int
        Positive bisection depth for an endpoint outside the region.

    Returns
    -------
    tuple of FloatArray and FloatArray, each of shape (n_chains,)
        Nonpositive lower and nonnegative upper ray parameters of each chain.

    Notes
    -----
    This is the search of :func:`_region_chord` for all chains at once. The box-ray limits of
    every chain come from one box-only line search. All ray endpoints are then labeled in one
    call. The sides whose endpoint is outside bisect in lockstep between the chain point and
    the endpoint, with one call per bisection round, and keep the inside half after each
    round. Each side receives the same midpoints as in a search of its own chain alone. The
    region receives the rows of all chains in one call, so the limits equal those of a search
    per chain when the region labels each row on its own.
    """
    count = current.shape[0]
    start = np.vstack((current, current))
    ray = np.vstack((direction, direction))
    limits, _ = region_limit_line_search(None, start, np.vstack((-direction, direction)), box)
    # The first half of the rays goes backward, so its limit is a negative ray parameter.
    limit = np.concatenate((-limits[:count], limits[count:]))
    endpoint_inside = _inside_labels(region, start + limit[:, None] * ray)
    inside_t = np.where(endpoint_inside, limit, 0.0)
    outside_t = limit.copy()
    # Sides whose endpoint is outside; they bisect between the chain point and the endpoint.
    sides = np.flatnonzero(~endpoint_inside)
    for _ in range(refinement_steps if sides.size else 0):
        midpoints = inside_t[sides] / 2.0 + outside_t[sides] / 2.0
        inside = _inside_labels(region, start[sides] + midpoints[:, None] * ray[sides])
        inside_t[sides[inside]] = midpoints[inside]
        outside_t[sides[~inside]] = midpoints[~inside]
    return inside_t[:count], inside_t[count:]


def _chord_points(lower: FloatArray, upper: FloatArray, unit: FloatArray) -> FloatArray:
    """Map unit coordinates to points between per-row bounds by endpoint interpolation.

    Parameters
    ----------
    lower, upper : FloatArray, shape (n_rows, dimension)
        Finite bounds of each row, with ``lower <= upper``.
    unit : FloatArray, shape (n_rows, dimension)
        Unit coordinates in ``[0, 1]``.

    Returns
    -------
    FloatArray, shape (n_rows, dimension)
        Points between the bounds of their rows.

    Notes
    -----
    Each element uses the rule of :meth:`~designoptpy.core.geometry.Box.interpolate`, so a row
    gets the bits of ``Box(lower_row, upper_row).interpolate(unit_row)``. Bounds of the same
    sign use ``lower + u * (upper - lower)``, whose side length cannot overflow. Bounds of
    opposite sign use the convex combination ``(1 - u) * lower + u * upper``. A unit
    coordinate of zero or one gives the bound exactly, and a fixed coordinate gives its value.
    """
    same_sign = ((lower >= 0.0) & (upper >= 0.0)) | ((lower <= 0.0) & (upper <= 0.0))
    # Both forms are evaluated for every element; only the selected form is kept.
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.where(
            same_sign, lower + unit * (upper - lower), (1.0 - unit) * lower + unit * upper
        )
    points = np.where(unit == 0.0, lower, points)
    points = np.where(unit == 1.0, upper, points)
    return np.where(lower == upper, lower, points)


def _advance_chains_together(
    region: CandidateRegion,
    chains: FloatArray,
    box: Box,
    rng: np.random.Generator,
    *,
    steps_per_sample: int,
    maximum_direction_attempts: int,
    boundary_refinement_steps: int,
    sample_direction: SamplingMethod,
    direction_options: Mapping[str, object],
    cancellation: Callable[[], bool] | None,
) -> int:
    """Advance all hit-and-run chains of one component together, in rounds of array updates.

    Parameters
    ----------
    region : CandidateRegion
        Component region of the chains.
    chains : FloatArray, shape (n_chains, box.dimension)
        Inside start points. The array is updated in place with the final chain points.
    box : Box
        Proposal bounds with finite side lengths.
    rng : numpy.random.Generator
        Generator of the directions and the chord positions.
    steps_per_sample, maximum_direction_attempts, boundary_refinement_steps : int
        Walk limits of :func:`sample_set_hit_and_run`.
    sample_direction : SamplingMethod
        Direction sampler. It receives one call per round with one row per pending chain.
    direction_options : mapping
        Keyword options of the direction sampler.
    cancellation : callable or None
        Cooperative zero-argument predicate, checked once per round.

    Returns
    -------
    int
        Number of drawn directions, the attempted count of these chains.

    Raises
    ------
    ValueError
        A chain point lies outside ``box``, or the direction sampler output is invalid.
    RuntimeError
        ``cancellation`` stops the sampling.

    Notes
    -----
    Each chain follows the transition rule of the chain-by-chain walk of
    :func:`sample_set_hit_and_run`. One transition of a chain draws a direction, locates the
    chord through the chain point, draws one uniform position on the chord, and accepts it
    when it is inside the region. A rejected or unusable draw is one failed attempt, and a
    chain whose attempts all fail ends at its current point. Here, one round makes the next
    attempt of every pending chain at once, in four stages: draw the directions, locate the
    chords (:func:`_region_chords`), propose the chord points, and accept the proposals. A
    pending chain is a chain that still needs the current transition. The chains are
    independent and keep their own retry rule, so each chain has the same distribution as
    in the chain-by-chain walk. The generator is read in another order: all directions of a
    round, then all chord positions. So the same seed gives other samples.

    The grouped membership calls of the chord search and the proposal test need a region
    that labels each row independently of the other rows of a call (see
    :func:`~designoptpy.sso.regions.base._labels_are_row_independent`). Every other region,
    also a subclass of a built-in class, receives one row per membership call, chain after
    chain, as in the chain-by-chain walk (:func:`_region_chord`). Its labels then do not
    depend on the other chains, so the chains stay independent. Such a region saves only the
    work of the grouped direction draws.
    """
    free_coordinates = box.upper > box.lower
    direction_box = Box(-np.ones(box.dimension), np.ones(box.dimension))
    # A region other than the exact built-in classes can label a row by the other rows of its
    # call. It gets one row per call, as in the chain-by-chain walk, so the chains stay
    # independent of each other.
    row_independent = _labels_are_row_independent(region)
    attempted = 0
    # A chain runs until one of its transitions fails all its attempts.
    running = np.ones(chains.shape[0], dtype=bool)
    for _ in range(steps_per_sample):
        pending = np.flatnonzero(running)
        for _ in range(maximum_direction_attempts):
            if not pending.size:
                break
            _check_sampling_cancelled(cancellation)
            # Stage 1: draw one direction per pending chain.
            raw = _sample_from_method(
                sample_direction, direction_box, pending.size, rng, direction_options
            )
            attempted += pending.size
            if not np.any(free_coordinates):
                # A point box has no chord; a nonzero draw is a transition to the same point.
                pending = pending[~np.any(raw != 0.0, axis=1)]
                continue
            direction = np.where(free_coordinates, raw, 0.0)
            largest = np.max(np.abs(direction), axis=1)
            # A draw without a free component is a failed attempt of its chain.
            usable = largest > 0.0
            rows = pending[usable]
            # Division by the largest component keeps tiny and large directions finite. It
            # also sets the rounding of every walk direction, as in the chain-by-chain walk.
            direction = direction[usable] / largest[usable, None]
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            current = chains[rows]
            if np.any(current < box.lower) or np.any(current > box.upper):
                raise ValueError("current must lie within the chord box")
            # Stage 2: locate the chord of every usable direction.
            if row_independent:
                chord_lower, chord_upper = _region_chords(
                    region, current, direction, box, boundary_refinement_steps
                )
            else:
                limits = np.array(
                    [
                        _region_chord(region, point, unit, box, boundary_refinement_steps)
                        for point, unit in zip(current, direction, strict=True)
                    ],
                    dtype=float,
                ).reshape(-1, 2)
                chord_lower, chord_upper = limits[:, 0], limits[:, 1]
            # Stage 3: propose one uniform position on each chord.
            left = np.clip(current + chord_lower[:, None] * direction, box.lower, box.upper)
            right = np.clip(current + chord_upper[:, None] * direction, box.lower, box.upper)
            # One common fraction per chain keeps its proposal on its chord.
            fraction = rng.random(rows.size)[:, None]
            proposal = _chord_points(
                np.minimum(left, right),
                np.maximum(left, right),
                np.where(left <= right, fraction, 1.0 - fraction),
            )
            # Stage 4: accept the proposals inside the region.
            if row_independent:
                accepted = _inside_labels(region, proposal)
            else:
                accepted = np.array(
                    [_inside_labels(region, row[None, :])[0] for row in proposal], dtype=bool
                )
            chains[rows[accepted]] = proposal[accepted]
            pending = np.setdiff1d(pending, rows[accepted], assume_unique=True)
        # A chain without this transition after all its attempts ends at its current point.
        running[pending] = False
    return attempted


def _selection_distance_config(
    options: Sequence[object] | Mapping[str, object] | None,
) -> tuple[bool, str, Mapping[str, object] | None]:
    """Parse scoped selection options into normalized SciPy distance controls.

    Parameters
    ----------
    options : sequence, mapping, or None
        Mapping or alternating name-value pairs. ``None`` selects normalized Euclidean distance.

    Returns
    -------
    tuple of bool, str, and mapping or None
        Coordinate-normalization flag, metric name, and remaining metric keyword arguments.

    Notes
    -----
    Case, underscores, and hyphens do not distinguish option names.
    The selector applies these controls when comparing candidate distances to retained seeds.
    """

    if options is None:
        return True, "euclidean", None
    if isinstance(options, Mapping):
        supplied = dict(options)
    elif isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        values = tuple(options)
        if len(values) % 2 or not all(isinstance(name, str) for name in values[::2]):
            raise ValueError("selection_distance_options must contain name-value pairs")
        supplied = {str(name): value for name, value in zip(values[::2], values[1::2], strict=True)}
    else:
        raise TypeError("selection_distance_options must be a mapping or name-value sequence")
    normalized = {
        str(name).casefold().replace("_", "").replace("-", ""): value
        for name, value in supplied.items()
    }
    normalize = normalized.pop("normalizedimensions", True)
    if not isinstance(normalize, bool):
        raise TypeError("NormalizeDimensions must be bool")
    metric = normalized.pop("distance", normalized.pop("metric", "euclidean"))
    if not isinstance(metric, str):
        raise TypeError("distance metric must be text")
    return normalize, metric, normalized or None
