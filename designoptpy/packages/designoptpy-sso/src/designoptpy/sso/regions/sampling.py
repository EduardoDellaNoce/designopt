# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw complete designs from the candidate regions of component solution space optimization.

A complete design is a candidate when every component region accepts its component values.
The candidate set is therefore the product of the component regions.

Rejection sampling draws proposals from a box and keeps the proposals inside the region. With
uniform proposals, the kept rows are uniform over the region, because a uniform distribution
conditioned on a subset is uniform on that subset. The acceptance fraction sets the cost:

- :func:`sample_all_feasible` draws complete designs and keeps a design that every component
  region accepts. Its acceptance is the product of the component acceptances.
- :func:`sample_individual_feasible` fills each component on its own and pairs the accepted
  local rows by position. Independent uniform component rows give uniform complete designs,
  and the cost is the sum of the component costs instead of their product.

Padding rows are complete designs built from rejected proposals and, in independent sampling,
from fresh untested fillers. The accepted rows and the padding of a request are both a prefix
of the proposal stream. The rows after the last needed accepted row are tested but not used.

The unit of every proposal budget and count is one component-region membership test, not a
model evaluation. A rejection sampler that reaches a budget before it fills the sample raises
:class:`SamplingLimitError` with the completed work.

Hit-and-run sampling (:func:`sample_set_hit_and_run`) is a Markov-chain walk: the next point
depends only on the current point and new random draws. Each transition draws a direction,
finds the chord (the segment of the line through the current point that lies in the region),
and proposes a uniform point on the chord. The default chord locator starts at the endpoints
of the box ray and bisects toward the current point when an endpoint is outside. This finds the
whole chord only when the line meets the region in one interval, as for a convex region. For a
nonconvex region, holes cause rejected proposals, and separated intervals can stay
unexplored. Every returned point still passes membership. A finite walk can give correlated
samples and does not guarantee a uniform distribution. A selection step then reduces the chain
endpoints to the requested count. The default greedy maximum-distance selection seeks spread,
but it does not optimize the final set.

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
    """Return the sampling box of each region, in layout order, read once per sampling call.

    A sampling box can scan all evidence, and a region is immutable, so one read serves every
    batch. Callers check first that ``regions`` has one entry per layout component.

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
    """Raise ``RuntimeError`` when ``cancellation`` is given and returns True."""
    if cancellation is not None and cancellation():
        raise RuntimeError("region sampling cancelled")


class SamplingLimitError(RuntimeError):
    """Report a rejection sampler that reached a work budget before it filled the sample.

    The error keeps the completed work, so a caller can charge that work and stop with a
    work-limit status. Cancellation and invalid inputs raise other errors.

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
        """Store the message and the counts unchanged; the class docstring states them."""
        super().__init__(message)
        self.attempted_count = attempted_count
        self.batches = batches
        self.accepted_count = accepted_count
        self.requested_count = requested_count
        self.limit = limit
        self.component = component


@dataclass(frozen=True, slots=True, eq=False)
class SamplingResult(ImmutableArrayRecord):
    """Designs of a sampler call, its padding rows, and its proposal work.

    Attributes
    ----------
    samples : FloatArray, shape (n_samples, layout.dimension)
        Designs, one per row. A candidate sampler returns designs that every component region
        accepts. A shape sampler of component SSO returns boundary-shape rows.
    padding_samples : FloatArray, shape (n_padding, layout.dimension)
        Padding rows (see the module docstring). Hit-and-run and shape samplers return none.
    attempted_count : int
        Proposals, also the rejected ones. A rejection sampler counts one unit per
        component-region membership test, the unit of
        :attr:`SamplingControls.maximum_evaluations`, so a complete-design proposal of
        :func:`sample_all_feasible` counts once per component. A fresh padding filler of
        :func:`sample_individual_feasible` counts one unit per component row. Hit-and-run
        counts its seed candidates and its direction draws.
    batches : int
        Proposal batches of a rejection sampler, or chains of hit-and-run.
    """

    samples: FloatArray
    padding_samples: FloatArray
    attempted_count: int
    batches: int


@dataclass(frozen=True, slots=True)
class SamplingControls:
    """Proposal and padding caps that a caller passes to a candidate sampler.

    Component SSO calls every candidate sampler as
    ``sampler(regions, layout, number_samples, rng, *, controls=SamplingControls(...))``.
    Built-in and custom samplers receive the same object and must honor both caps.

    Attributes
    ----------
    maximum_evaluations : int or None, default=None
        Positive cap on the proposals of one sampler call, in the unit of
        ``SamplingResult.attempted_count``: one component-region membership test. ``None``
        sets no cap.
    maximum_padding : int or None, default=None
        Nonnegative cap on the returned padding rows. ``None`` returns every padding row that
        the sampler keeps. Zero requests no padding.

    Raises
    ------
    TypeError
        If ``maximum_evaluations`` or ``maximum_padding`` is neither an integer nor ``None``.
    ValueError
        If ``maximum_evaluations`` is below one or ``maximum_padding`` is negative.

    Notes
    -----
    Component SSO stops with ``work-limit`` before the sampler call when
    ``number_samples * n_components`` exceeds ``maximum_evaluations``, whatever the sampler.
    Both rejection samplers need at least that many membership tests: each accepted complete
    design passed one test per component, and independent sampling accepts ``number_samples``
    local rows in every component.
    """

    maximum_evaluations: int | None = None
    maximum_padding: int | None = None

    def __post_init__(self) -> None:
        """Validate the caps and store them as built-in integers; the class states the domains."""
        for name, minimum in (("maximum_evaluations", 1), ("maximum_padding", 0)):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, validate_integer(value, name, minimum=minimum))


# Shared default of the built-in samplers. The record is frozen, so sharing it is safe.
_DEFAULT_SAMPLING_CONTROLS = SamplingControls()


def _require_sampling_controls(controls: object) -> SamplingControls:
    """Return ``controls``, or raise ``TypeError`` when it is not a ``SamplingControls``."""
    if not isinstance(controls, SamplingControls):
        raise TypeError("controls must be SamplingControls")
    return controls


def _sampling_options(
    options: Mapping[str, object] | None,
    name: str,
) -> dict[str, object]:
    """Return a shallow copy of string-keyed sampler options; ``None`` gives an empty dict.

    Raises
    ------
    TypeError
        If ``options`` is not a string-keyed mapping or ``None``. ``name`` labels the message.
    """

    if options is None:
        return {}
    if not isinstance(options, Mapping) or not all(isinstance(option, str) for option in options):
        raise TypeError(f"{name} must be a string-keyed mapping or None")
    return dict(options)


def _needed_prefix(
    points: FloatArray, inside: BoolArray, need: int
) -> tuple[FloatArray, BoolArray]:
    """Return the rows and labels of one batch up to its ``need``-th accepted row.

    A batch with fewer accepted rows keeps every row. The rows after the cut are neither
    accepted rows nor padding, although their membership tests are charged. The kept rows
    form a prefix of the proposal stream, so the padding count does not depend on how the
    stream is divided into batches.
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
    """Call a box sampler and return its validated ``(number_samples, box.dimension)`` matrix.

    The built-in uniform sampler without options builds a valid matrix by construction, so it
    skips the output checks.

    Raises
    ------
    ValueError
        The sampler returns rows that are not finite, have another shape, or leave ``box``.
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
    """Return the size of a later batch under ``adaptive_batch_size``.

    The size is ``ceil(need * tested / accepted)``, the proposals expected to fill the
    ``need`` at the acceptance fraction ``accepted / tested`` of the request so far, clipped
    to ``[1, full]``. ``full`` is the size of the first batch. Without an accepted proposal,
    the size is ``full``.

    Notes
    -----
    A batch of this size fills the need in about half of the cases, so few rows follow the
    last needed accepted row. The integer form avoids rounding of the fraction.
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
    """Rejection-sample complete designs that every component region accepts.

    Each complete-design proposal costs ``k`` units of the proposal count, one membership test
    per component region. A batch holds the designs still needed, at most
    ``maximum_refill_batch_size``, and at most the remaining ``maximum_evaluations`` divided by
    ``k``. With the built-in uniform sampler, the refill cap changes the batch count and the
    final state of ``rng``, not the returned designs.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component of ``layout``.
    layout : ComponentLayout
        Complete, disjoint, zero-based partition of the design variables into components.
    number_samples : int
        Nonnegative number of accepted complete designs.
    rng : numpy.random.Generator
        Generator of every proposal. Sampling advances it.
    controls : SamplingControls, default=SamplingControls()
        ``maximum_evaluations`` caps the membership tests; a remaining allowance below ``k``
        admits no further proposal. ``maximum_padding`` caps the rejected designs kept as
        padding. Without that cap, the padding memory grows with the rejected proposals.
    maximum_batches : int, default=1000
        Positive cap on the proposal batches.
    maximum_refill_batch_size : int or None, default=None
        Positive cap on the designs of one batch. ``None`` sets no cap. A smaller cap needs
        more batches at low acceptance and draws fewer unused designs at high acceptance.
    sample_design_space : bool, default=False
        Draw from each region's ``bounds`` instead of its ``sampling_box``.
    sampler : SamplingMethod or None, default=None
        Proposal sampler of the complete-design box. ``None`` draws uniform proposals.
    sampling_method_options : mapping or None, default=None
        Keyword options passed only to ``sampler``.
    cancellation : callable or None, default=None
        Zero-argument predicate, checked before each batch. True stops the sampling.
    adaptive_batch_size : bool, default=False
        False makes every batch hold the designs still needed, at most
        ``maximum_refill_batch_size``. True makes the first batch hold
        ``full = min(number_samples, maximum_refill_batch_size)`` designs and a later batch the
        designs expected to fill the need at the joint acceptance observed so far, at most
        ``full``. At low joint acceptance, this needs fewer batches: in an example at 0.8
        percent joint acceptance, 115 instead of 694. Tradeoff: more designs are drawn after
        the last needed one, so the final state of ``rng``, later seeded draws,
        ``attempted_count``, ``batches``, and the point of a sampling limit change.

    Returns
    -------
    SamplingResult
        Accepted designs, padding rows, and proposal work.

    Raises
    ------
    TypeError
        ``number_samples`` or ``maximum_batches`` is not an integer,
        ``maximum_refill_batch_size`` is neither an integer nor None, a flag is not a Boolean,
        or ``controls``, ``sampler``, ``sampling_method_options``, or ``cancellation`` has the
        wrong type.
    ValueError
        ``number_samples`` is negative, ``maximum_batches`` or ``maximum_refill_batch_size``
        is below one, the regions do not match a complete layout, or ``sampler`` returns
        invalid rows.
    SamplingLimitError
        ``maximum_evaluations`` or ``maximum_batches`` is reached before ``number_samples`` rows
        are accepted. The error is a ``RuntimeError``.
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
    """Rejection-sample each component on its own, then pair the rows into complete designs.

    Row ``i`` of the result joins the ``i``-th accepted row of every component. A padding row
    joins the rejected rows of each component at the same position. Fresh box proposals fill
    the components with fewer rejected rows, as far as the remaining allowances admit.

    Each batch of a component holds ``number_samples`` proposals, limited by
    ``maximum_refill_batch_size`` and the remaining allowances. The batch size stays constant
    while a component fills, so 1000 batches tolerate an acceptance rate near ``1/1000``. A
    batch of only the rows still needed would exhaust near ``ln(number_samples)/1000``. The
    cost is more unused membership tests at high acceptance.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component of ``layout``, in component order.
    layout : ComponentLayout
        Zero-based mapping from component to design coordinates.
    number_samples : int
        Nonnegative number of accepted rows of each component, and of complete designs.
    rng : numpy.random.Generator
        Generator of every proposal. Sampling advances it.
    controls : SamplingControls, default=SamplingControls()
        ``maximum_evaluations`` caps the local proposals of all components and the padding
        fillers together. ``maximum_padding`` caps the padding rows. Without that cap, the
        padding memory grows with the rejected proposals.
    maximum_batches : int, default=1000
        Positive cap on the proposal batches of each component.
    maximum_evaluations_per_component : int or None, default=None
        Positive cap on the proposals of each component, padding fillers included. ``None``
        sets no cap.
    maximum_refill_batch_size : int or None, default=None
        Positive cap on the proposals of one batch. A smaller cap saves membership tests at
        high acceptance and needs more batches at low acceptance. ``None`` sets no cap.
    sample_design_space : bool, default=False
        Draw from each region's ``bounds`` instead of its ``sampling_box``.
    sampler : SamplingMethod or None, default=None
        Proposal sampler of each component box. ``None`` draws uniform proposals.
    sampling_method_options : mapping or None, default=None
        Keyword options passed only to ``sampler``.
    cancellation : callable or None, default=None
        Zero-argument predicate, checked before each batch. True stops the sampling.
    require_complete_component_partition : bool, default=True
        Require the components to cover every design column. With False, the uncovered
        columns are ``NaN``.
    adaptive_batch_size : bool, default=False
        False keeps the full batch size. True keeps it for the first batch of a component and
        sizes a later batch to fill the remaining need at the acceptance observed in that
        component, at most the full size. At high acceptance, this tests fewer unused
        proposals: in an example at 90 percent acceptance, 1134 instead of 2000. Tradeoff: the
        final state of ``rng``, later seeded draws, ``attempted_count``, ``batches``, and the
        work charged to the caps change. More batches can be needed, so ``maximum_batches``
        can stop a request that the default fills.

    Returns
    -------
    SamplingResult
        Complete designs, padding rows, and proposal work.

    Raises
    ------
    TypeError
        ``number_samples`` or ``maximum_batches`` is not an integer,
        ``maximum_evaluations_per_component`` or ``maximum_refill_batch_size`` is neither an
        integer nor None, a flag is not a Boolean, or ``controls``, ``sampler``,
        ``sampling_method_options``, or ``cancellation`` has the wrong type.
    ValueError
        ``number_samples`` is negative, ``maximum_batches``,
        ``maximum_evaluations_per_component``, or ``maximum_refill_batch_size`` is below one,
        the regions do not match the layout, or ``sampler`` returns invalid rows.
    SamplingLimitError
        A component reaches ``maximum_evaluations``, ``maximum_evaluations_per_component``, or
        ``maximum_batches`` before it accepts ``number_samples`` rows. The error holds the
        counts of the whole call and names the component. It is a ``RuntimeError``.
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
    """Return ``number_samples`` independent uniform rows in ``box``; the default sampler.

    Raises
    ------
    ValueError
        If any keyword option is given. The uniform sampler has no options.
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
    """Return the row count and the batch and component caps as built-in integers.

    Built-in integers keep a NumPy input such as ``np.int8(64)`` from overflowing in the
    count arithmetic. A component cap of ``None`` stays ``None``.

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
    """Sample each component region with hit-and-run walks, then select complete designs.

    The module docstring states the walk and its limits. Each component starts
    ``number_candidate_samples`` chains at random seeds. The seeds are the retained inside
    evidence rows that the region still accepts. Without such a row, up to
    ``maximum_direction_attempts`` rejection batches look for a seed. A transition that fails
    all its attempts ends its chain at the current point, so the result can repeat points or
    return an unchanged seed. A selection then reduces the chain endpoints of each component
    to ``number_samples`` rows. Every returned row passes membership.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One region per component of ``layout``.
    layout : ComponentLayout
        Complete, disjoint partition of the design variables into components.
    number_samples : int
        Nonnegative number of complete designs.
    rng : numpy.random.Generator
        Generator of the seeds, directions, chord positions, and selection.
    controls : SamplingControls, default=SamplingControls()
        Caller caps. The sampler returns no padding, so it honors every ``maximum_padding``.
        Its walk limits bound its work, so it rejects a ``maximum_evaluations`` cap.
    number_candidate_samples : int or None, default=None
        Chains per component, at least ``number_samples``. ``None`` uses
        ``10 * number_samples``. More chains increase the walk work and the selection pool;
        they do not guarantee better coverage.
    steps_per_sample : int, default=3
        Positive number of transitions that each chain requests. Longer walks can explore
        farther, at more direction and membership work.
    maximum_direction_attempts : int, default=100
        Positive cap on the attempts of each transition, and on the seed batches.
    cancellation : callable or None, default=None
        Zero-argument predicate, checked before each attempt (once per round with
        ``batch_chains``). True stops the sampling.
    boundary_refinement_steps : int, default=8
        Positive number of bisections of the default chord locator for an endpoint outside the
        region. More steps cost more membership tests and refine the chord endpoint; they do
        not find separated intervals.
    sample_design_space : bool, default=False
        Seed and bound the chains with each region's ``bounds`` instead of its
        ``sampling_box``.
    sampler : SamplingMethod or None, default=None
        Direction sampler. It receives the box ``[-1, 1]`` in every component coordinate, a
        count, and the generator. The directions are normalized before use. ``None`` draws
        uniform directions in that box.
    sampling_method_options : mapping or None, default=None
        Keyword options passed only to ``sampler``.
    boundary_locator : callable or None, default=None
        Function ``(region, point, unit_direction, box, refinement_steps)`` that returns the
        lower and upper signed chord distances. ``None`` uses the default chord locator, which
        requires finite box side lengths.
    selection : {"max_distance", "random"}, default="max_distance"
        ``"max_distance"`` greedily selects the endpoint with the largest nearest distance to
        the seeds and the earlier selections
        (:func:`designoptpy.core.regions.select_max_distance`). ``"random"`` selects distinct
        chains without that distance work or that coverage preference.
    selection_strategy : callable or None, default=None
        Function ``(seeds, endpoints, number_samples, rng)`` that returns ``number_samples``
        distinct zero-based chain indices. It replaces ``selection``. A real index must be an
        exact integer; ``0.9`` raises ``ValueError`` instead of being truncated.
    selection_distance_options : sequence, mapping, or None, default=None
        Name-value controls of ``"max_distance"``: ``NormalizeDimensions`` (bool),
        ``Distance`` or ``Metric`` (a SciPy metric name), and metric keyword arguments. Case,
        underscores, and hyphens in a name are ignored. ``None`` uses the Euclidean distance
        after scaling the seeds and endpoints by each coordinate range, so equal fractions of
        the ranges have equal weight.
    batch_chains : bool, default=False
        False advances the chains of a component one after the other, with one-row calls.
        True advances them together in rounds: one direction call, one chord search, and one
        proposal test serve every chain that still needs its current transition. Each chain
        keeps its transition and retry rule, so the sampling distribution is the same, and the
        fixed cost of a call is paid once per round. In a measurement with 200 chains of three
        steps on a planar region with 20 cuts in three coordinates, it took 23 ms instead of
        2.1 s. Tradeoff: the generator is read in another order, so the same seed gives other
        samples, and a custom ``sampler`` receives one call with one row per pending chain,
        which can change a sampler whose rows are correlated. It
        requires the default chord locator. Only the exact built-in box, hull, corner, and
        planar classes receive grouped membership calls; every other region receives one row
        per call.

    Returns
    -------
    SamplingResult
        Selected designs, no padding rows, the seed candidates and direction draws as
        ``attempted_count``, and the chains as ``batches``.

    Raises
    ------
    RuntimeError
        No seed is found, or ``cancellation`` stops the sampling.
    TypeError
        A count or a walk limit is not an integer, a flag is not a Boolean, or a function
        argument is not callable.
    ValueError
        A limit, the layout, the selection options, or the output of a function argument is
        invalid. Also when ``controls.maximum_evaluations`` is set, when ``batch_chains`` is
        combined with ``boundary_locator``, and when a proposal-box side length is not finite
        for the default chord locator.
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
    """Return the output of a custom selection strategy as flattened ``int64`` indices.

    A plain integer cast would truncate ``[0.9, 1.9]`` to ``[0, 1]`` and silently select other
    rows, so real values must be exact integers. The caller checks the count, the range, and
    the uniqueness.

    Raises
    ------
    ValueError
        The output holds a value that is not an exact integer.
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
    """Return the signed chord limits of the default chord locator around an inside point.

    The module docstring states the search. A region that labels rows independently (see
    :func:`~designoptpy.sso.regions.base._labels_are_row_independent`) is searched on both
    sides together by :func:`_region_chords`, with the same limits. Every other region
    receives one row per call, side after side.

    Parameters
    ----------
    region : CandidateRegion
        Region queried at the box-ray endpoints and the bisection points.
    current : FloatArray, shape (box.dimension,)
        Inside point inside ``box``.
    direction : FloatArray, shape (box.dimension,)
        Finite nonzero direction. A unit direction makes the limits Euclidean lengths.
    box : Box
        Proposal bounds.
    refinement_steps : int
        Positive bisection depth for an endpoint outside the region.

    Returns
    -------
    tuple of float and float
        Nonpositive lower and nonnegative upper ray parameters.

    Raises
    ------
    ValueError
        ``direction`` is zero or not finite, or ``current`` lies outside ``box``.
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
        """Return ``limit`` when its endpoint is inside, else the bisected inside limit."""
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
    """Return the chord limits of :func:`_region_chord` for many chains, one call per round.

    All ray endpoints are labeled in one call. The sides whose endpoint is outside then bisect
    in lockstep, with one membership call per round. Each side receives the same midpoints as
    a search of its own chain alone, so the limits are equal when the region labels each row
    on its own.

    Parameters
    ----------
    region : CandidateRegion
        Region queried at the box-ray endpoints and the bisection points.
    current : FloatArray, shape (n_chains, box.dimension)
        Inside points, one per chain, inside ``box``.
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
    """Return ``Box(lower_row, upper_row).interpolate(unit_row)`` for each row, bit for bit.

    ``lower``, ``upper``, and ``unit`` have shape ``(n_rows, dimension)``, with finite
    ``lower <= upper`` and ``unit`` in ``[0, 1]``.

    Notes
    -----
    Bounds of the same sign use ``lower + u * (upper - lower)``, whose side length cannot
    overflow. Bounds of opposite sign use ``(1 - u) * lower + u * upper``. A unit coordinate
    of zero or one gives the bound exactly, and a fixed coordinate gives its value.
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
    One round makes the next attempt of every pending chain at once, in four stages: draw
    the directions, locate the chords (:func:`_region_chords`), propose the chord points, and
    accept the proposals. A pending chain still needs the current transition. The chains are
    independent and keep their own retry rule, so each chain has the distribution of the
    chain-by-chain walk. The generator is read in another order: all directions of a round,
    then all chord positions.

    A region that does not label rows independently (see
    :func:`~designoptpy.sso.regions.base._labels_are_row_independent`) receives one row per
    membership call, chain after chain, so its labels do not depend on the other chains. Such
    a region saves only the work of the grouped direction draws.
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
    """Return the normalization flag, metric name, and metric keyword arguments of selection.

    ``options`` is a mapping, alternating name-value pairs, or ``None``; the
    ``selection_distance_options`` entry of :func:`sample_set_hit_and_run` states the names.

    Raises
    ------
    TypeError
        ``options`` has another type, ``NormalizeDimensions`` is not a Boolean, or the metric
        is not text.
    ValueError
        A sequence does not hold name-value pairs with text names.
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
