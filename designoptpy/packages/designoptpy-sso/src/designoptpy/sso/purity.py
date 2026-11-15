# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Estimate requirement acceptance in a solution space with independent validation draws.

Solution space optimization (SSO) returns a region that finite samples support. This module
checks a returned region with fresh uniform draws inside the region that the optimizer did not
see. It reports the observed purity, the fraction of in-region draws that are valid designs
(designs that meet every performance and physical feasibility requirement), together with a
95 percent Wilson score interval for the finite-sample uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from designoptpy.core import DesignEvaluator
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box
from designoptpy.core.validation import validate_integer

from .box import sample_box
from .evaluation import evaluate
from .regions import CandidateRegion, ComponentLayout

# The 97.5 percent quantile of the standard normal distribution: a two-sided 95 percent
# interval.
_WILSON_Z = 1.959963984540054


@dataclass(frozen=True, slots=True, eq=False)
class SolutionSpacePurityEstimate(ImmutableArrayRecord):
    """Independent sample evidence of requirement acceptance in one region.

    Attributes
    ----------
    draw_count : int
        Requested number of validation designs, ``sample_count``.
    in_region_count : int
        Number of evaluated designs inside the region. For a box, the uniform draws from the
        sampling box that lie inside the box. For component regions, ``draw_count`` when every
        component region was filled, and 0 when one could not be filled within the batch limit.
    accepted_count : int
        Number of in-region designs that are valid designs (they meet every requirement).
    design_samples : FloatArray, shape (in_region_count, n_variables)
        In-region designs, with one design per row.
    labels : BoolArray, shape (in_region_count,)
        Acceptance of each in-region design: True when every performance and physical
        deficit is at most zero. Positive infinity marks an unavailable response and rejects.
    empirical_purity : float or None
        ``accepted_count / in_region_count`` in ``[0, 1]``, or ``None`` when no design
        entered the region.
    purity_interval : tuple of float or None
        ``(lower, upper)`` 95 percent Wilson score interval of the purity. The interval is
        clipped to ``[0, 1]``. It is ``None`` when no design entered the region.
    proposal_count : int
        Number of membership tests of the sampling: ``draw_count`` for a box, and the sum of
        the component proposals for component regions.
    """

    draw_count: int
    in_region_count: int
    accepted_count: int
    design_samples: FloatArray
    labels: BoolArray
    empirical_purity: float | None
    purity_interval: tuple[float, float] | None
    proposal_count: int


def _wilson_interval(purity: float, count: int) -> tuple[float, float]:
    """Return the 95 percent Wilson score interval of an observed binomial fraction.

    Parameters
    ----------
    purity : float
        Observed fraction in ``[0, 1]``.
    count : int
        Positive number of trials.

    Returns
    -------
    tuple of float
        ``(lower, upper)``, clipped to ``[0, 1]``.

    Notes
    -----
    Let ``z`` be the 97.5 percent standard normal quantile and ``n`` the number of trials.
    The center is ``(p + z**2 / (2 n)) / (1 + z**2 / n)``.
    The half width is ``z * sqrt(p (1 - p) / n + z**2 / (4 n**2)) / (1 + z**2 / n)``.
    This is the Wilson score interval. Unlike the normal approximation, it stays inside
    ``[0, 1]`` and keeps a nonzero width when every trial passes (``p = 1``).
    """
    z_squared = _WILSON_Z**2
    denominator = 1 + z_squared / count
    center = (purity + z_squared / (2 * count)) / denominator
    half_width = (
        _WILSON_Z
        * np.sqrt(purity * (1 - purity) / count + z_squared / (4 * count**2))
        / denominator
    )
    return float(max(0.0, center - half_width)), float(min(1.0, center + half_width))


def estimate_solution_space_purity(
    evaluator: DesignEvaluator | Callable[[FloatArray], object],
    region: Box | Sequence[CandidateRegion],
    sampling_box: Box,
    sample_count: int,
    *,
    component_layout: ComponentLayout | None = None,
    rng: np.random.Generator | int | None = None,
    maximum_batches: int = 1_000,
    adaptive_batch_size: bool = False,
) -> SolutionSpacePurityEstimate | None:
    """Estimate requirement acceptance in a solution space with independent draws.

    For a box region, the function draws ``sample_count`` designs uniformly from
    ``sampling_box`` and keeps the draws inside the box. For component regions, the Cartesian
    product of one candidate region per component, it draws ``sample_count`` designs uniformly
    inside the region: each component is sampled on its own, inside its region. The function
    evaluates the in-region designs once. It returns the counts, the designs, their acceptance
    labels, the observed purity, and a 95 percent Wilson score interval of the purity. Purity
    is the fraction of in-region designs that are valid designs: they meet every performance and
    physical feasibility requirement. Use this function after SSO to check a returned region
    with fresh samples that the optimizer did not see.

    Input domain: ``sampling_box`` is a finite box of the full design space, and
    ``sample_count`` is a nonnegative integer. The output purity and interval bounds lie in
    ``[0, 1]``.

    Parameters
    ----------
    evaluator : DesignEvaluator or callable
        Evaluates a design matrix with one design per row and returns performance and
        physical feasibility deficits, as :func:`designoptpy.sso.optimize_box` requires.
    region : Box or sequence of CandidateRegion
        Region to check: a full-design box, or one candidate region per component, for
        example ``ComponentOptimizationResult.candidate_regions``.
    sampling_box : Box
        Full-design box that the draws come from. Usually the region itself for a box, or
        the final combined sampling box of the component regions.
    sample_count : int
        Number of uniform draws.
    component_layout : ComponentLayout or None, default=None
        Design-variable columns of each component. Required when ``region`` is a sequence of
        candidate regions; it must hold one index group for each region.
    rng : numpy.random.Generator | int | None, default=None
        Random number generator (RNG) of the draws, converted by
        ``numpy.random.default_rng``. A separate generator keeps the validation draws apart
        from the optimizer draws. A Generator is used directly and advances.
    maximum_batches : int, default=1000
        Positive limit on the proposal batches of each component region. Each batch holds
        ``sample_count`` proposals. A box region does not use it. With
        ``adaptive_batch_size``, ``maximum_batches * sample_count`` is the proposal budget of
        each component.
    adaptive_batch_size : bool, default=False
        Whether each component batch after the first is sized from the need: the missing
        designs divided by the acceptance fraction observed so far, plus ten percent, at
        least one and at most ``sample_count`` and the remaining proposal budget. A batch
        after zero acceptances keeps ``sample_count`` proposals. The default draws
        ``sample_count`` proposals in every batch. The draws stay uniform in the region in both
        modes, but the generator consumes a different number of values, so for a given seed
        the designs, the labels, the purity, its interval, and ``proposal_count`` change.
        A box region does not use it.

    Returns
    -------
    SolutionSpacePurityEstimate or None
        Independent sample evidence, or ``None`` when ``sample_count`` is zero.
        ``empirical_purity`` and ``purity_interval`` are ``None`` when no design enters the
        region, or when a component region cannot be filled within ``maximum_batches``;
        then the evaluator is not called.

    Raises
    ------
    ValueError
        If ``sample_count`` is not a nonnegative integer or ``maximum_batches`` is below one.
        If ``region`` is a sequence without a ``component_layout`` with one index group per
        region. If a dimension disagrees. If the evaluator result is not a valid evaluation
        (for example a NaN deficit).
    TypeError
        If ``region`` is neither a ``Box`` nor a sequence of candidate regions,
        ``maximum_batches`` is not an integer, or ``adaptive_batch_size`` is not a bool.

    Notes
    -----
    A design meets its requirements when every performance and physical deficit is
    nonpositive. A deficit of positive infinity marks an unavailable response and rejects the
    design. A deficit of negative infinity is an inactive limit and accepts. The
    :class:`designoptpy.core.DesignEvaluation` contract treats NaN as malformed data, so an
    evaluator result with a NaN deficit raises ``ValueError``, as in the SSO optimizers.
    Counting NaN as a rejection would hide an evaluator defect inside the purity estimate.

    Drawing from a box and keeping only the draws inside the region is rejection sampling. It
    gives uniform draws in the intersection of the sampling box and the region; only this
    covered part supplies evidence. For component regions, the function applies rejection
    sampling to each component separately: it draws batches from the component's own
    ``sampling_box``, intersected with the component columns of ``sampling_box``, and keeps
    the first ``sample_count`` proposals inside the component region. Independent uniform
    draws of each component give a uniform draw of their Cartesian product, so the complete
    designs are uniform in the region (within ``sampling_box``). Columns outside every
    component are drawn uniformly from ``sampling_box``. Every evaluated design therefore lies
    inside the region, and every method gets all its draws. Drawing complete designs from the
    joint box instead keeps only the product of the per-component acceptance fractions, which
    falls quickly with more components and coordinates, so a small region would get few
    evaluated designs. The draws are uniform in the region when each component sampling box
    contains its region, as the component samplers of SSO assume.

    The accepted count of ``n`` in-region designs is binomial with the unknown purity ``p``.
    The Wilson score interval (see :func:`_wilson_interval`) describes the finite-sample
    uncertainty of the observed fraction.

    Limits: a purity estimate from finite draws does not prove that every point of the
    region meets the requirements. Purity is a volume fraction, so a thin bad boundary layer
    gets few draws. The interval assumes independent uniform draws. A small box region inside a
    large sampling box receives few draws, so its interval is wide. A component region whose
    acceptance fraction in its sampling box is below about ``1 / maximum_batches`` cannot be
    filled; the estimate then reports the purity as unavailable instead of a wide interval.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
        raise ValueError("sample_count must be a nonnegative integer")
    maximum_batches = validate_integer(maximum_batches, "maximum_batches", minimum=1)
    if not isinstance(adaptive_batch_size, bool):
        raise TypeError("adaptive_batch_size must be bool")
    if isinstance(region, Box):
        if region.dimension != sampling_box.dimension:
            raise ValueError("region and sampling_box dimensions differ")
        regions: tuple[CandidateRegion, ...] = ()
    elif isinstance(region, Sequence):
        regions = tuple(region)
        if component_layout is None or len(component_layout.indices) != len(regions):
            raise ValueError("component_layout must hold one index group for each candidate region")
        if component_layout.dimension != sampling_box.dimension:
            raise ValueError("component_layout and sampling_box dimensions differ")
    else:
        raise TypeError("region must be a Box or a sequence of CandidateRegion")
    if sample_count == 0:
        return None

    generator = np.random.default_rng(rng)
    if isinstance(region, Box):
        # Rejection sampling: draw from the sampling box and keep the draws inside the region.
        draws = sample_box(sampling_box, sample_count, generator)
        designs = draws[region.contains(draws)]
        proposal_count = sample_count
    else:
        assert component_layout is not None
        filled, proposal_count = _component_region_draws(
            regions,
            component_layout,
            sampling_box,
            sample_count,
            generator,
            maximum_batches,
            adaptive_batch_size,
        )
        designs = np.empty((0, sampling_box.dimension)) if filled is None else filled
    in_region_count = designs.shape[0]

    # Label the in-region draws and estimate the purity with its Wilson interval.
    labels = np.zeros(in_region_count, dtype=bool)
    purity: float | None = None
    interval: tuple[float, float] | None = None
    if in_region_count > 0:
        evaluation = evaluate(evaluator, designs)
        performance = evaluation.performance_deficit
        physical = evaluation.physical_feasibility_deficit
        # The evaluation holds no NaN deficit, so a design is accepted when every deficit is
        # nonpositive; positive infinity rejects and negative infinity accepts.
        labels = np.all(performance <= 0, axis=1) & np.all(physical <= 0, axis=1)
        purity = float(np.count_nonzero(labels) / in_region_count)
        interval = _wilson_interval(purity, in_region_count)
    return SolutionSpacePurityEstimate(
        draw_count=sample_count,
        in_region_count=in_region_count,
        accepted_count=int(np.count_nonzero(labels)),
        design_samples=designs,
        labels=labels,
        empirical_purity=purity,
        purity_interval=interval,
        proposal_count=proposal_count,
    )


def _component_region_draws(
    regions: Sequence[CandidateRegion],
    layout: ComponentLayout,
    sampling_box: Box,
    sample_count: int,
    generator: np.random.Generator,
    maximum_batches: int,
    adaptive_batch_size: bool = False,
) -> tuple[FloatArray | None, int]:
    """Draw complete designs uniformly inside a Cartesian product of component regions.

    Parameters
    ----------
    regions : sequence of CandidateRegion
        One candidate region per component, in layout order.
    layout : ComponentLayout
        Design columns of each component.
    sampling_box : Box
        Full-design box that limits every draw.
    sample_count : int
        Positive number of complete designs.
    generator : numpy.random.Generator
        Generator of the draws. It advances.
    maximum_batches : int
        Positive limit on the proposal batches of each component, ``sample_count`` proposals
        each. With ``adaptive_batch_size``, ``maximum_batches * sample_count`` is the proposal
        budget of each component.
    adaptive_batch_size : bool, default=False
        Whether each batch after the first holds the needed proposals: the missing designs
        divided by the observed acceptance fraction, plus ten percent, between one and
        ``sample_count`` and within the remaining budget.

    Returns
    -------
    designs : FloatArray or None
        Designs of shape ``(sample_count, n_variables)`` inside every component region, or
        None when a component region could not be filled within ``maximum_batches``, or when
        its sampling box does not meet ``sampling_box``.
    proposals : int
        Number of component membership tests made.
    """
    # Columns outside every component are uniform in the sampling box.
    designs = sample_box(sampling_box, sample_count, generator)
    proposals = 0
    for candidate, indices in zip(regions, layout.indices, strict=True):
        columns = np.asarray(indices, dtype=np.intp)
        lower = np.maximum(candidate.sampling_box.lower, sampling_box.lower[columns])
        upper = np.minimum(candidate.sampling_box.upper, sampling_box.upper[columns])
        if np.any(lower > upper):
            return None, proposals
        proposal_box = Box(lower, upper)
        accepted: list[FloatArray] = []
        accepted_count = 0
        component_proposals = 0
        budget = maximum_batches * sample_count
        batch_size = sample_count
        for _ in range(budget if adaptive_batch_size else maximum_batches):
            if adaptive_batch_size and accepted_count:
                # Size the batch from the need: missing designs over the acceptance fraction.
                fraction = accepted_count / component_proposals
                needed = math.ceil(1.1 * (sample_count - accepted_count) / fraction)
                batch_size = min(max(needed, 1), sample_count, budget - component_proposals)
            batch = sample_box(proposal_box, batch_size, generator)
            proposals += batch_size
            component_proposals += batch_size
            inside = batch[candidate.classify(batch).is_inside]
            accepted.append(inside)
            accepted_count += inside.shape[0]
            if accepted_count >= sample_count or component_proposals >= budget:
                break
        if accepted_count < sample_count:
            return None, proposals
        designs[:, columns] = np.vstack(accepted)[:sample_count]
    return designs, proposals
