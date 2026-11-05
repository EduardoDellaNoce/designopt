# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Estimate requirement acceptance in a solution space with independent validation draws.

Solution space optimization (SSO) returns a region that finite samples support. This module
checks a returned region with fresh uniform draws that the optimizer did not see. It reports
the observed purity, the fraction of in-region draws that meet every requirement, together
with a 95 percent Wilson score interval for the finite-sample uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from designoptpy.core import DesignEvaluator
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.geometry import Box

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
        Number of uniform draws from the sampling box.
    in_region_count : int
        Number of draws inside the region. Only these draws are evaluated.
    accepted_count : int
        Number of in-region draws that meet every requirement.
    design_samples : FloatArray, shape (in_region_count, n_variables)
        In-region draws, with one design per row.
    labels : BoolArray, shape (in_region_count,)
        Acceptance of each in-region draw: True when every performance and physical
        deficit is at most zero. Positive infinity marks an unavailable response and rejects.
    empirical_purity : float or None
        ``accepted_count / in_region_count`` in ``[0, 1]``, or ``None`` when no draw
        entered the region.
    purity_interval : tuple of float or None
        ``(lower, upper)`` 95 percent Wilson score interval of the purity. The interval is
        clipped to ``[0, 1]``. It is ``None`` when no draw entered the region.
    """

    draw_count: int
    in_region_count: int
    accepted_count: int
    design_samples: FloatArray
    labels: BoolArray
    empirical_purity: float | None
    purity_interval: tuple[float, float] | None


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
) -> SolutionSpacePurityEstimate | None:
    """Estimate requirement acceptance in a solution space with independent draws.

    The function draws ``sample_count`` designs uniformly from ``sampling_box``. It keeps only
    the draws inside the region: a box, or the Cartesian product of component regions. It
    evaluates the kept draws once. It returns the draw counts, the designs, their acceptance
    labels, the observed purity, and a 95 percent Wilson score interval of the purity. Purity
    is the fraction of in-region draws that meet every requirement. Use this function after
    SSO to check a returned region with fresh samples that the optimizer did not see.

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

    Returns
    -------
    SolutionSpacePurityEstimate or None
        Independent sample evidence, or ``None`` when ``sample_count`` is zero.
        ``empirical_purity`` and ``purity_interval`` are ``None`` when no draw enters the
        region; then the evaluator is not called.

    Raises
    ------
    ValueError
        If ``sample_count`` is not a nonnegative integer. If ``region`` is a sequence without
        a ``component_layout`` with one index group per region. If a dimension disagrees. If
        the evaluator result is not a valid evaluation (for example a NaN deficit).
    TypeError
        If ``region`` is neither a ``Box`` nor a sequence of candidate regions.

    Notes
    -----
    A design meets its requirements when every performance and physical deficit is
    nonpositive. A deficit of positive infinity marks an unavailable response and rejects the
    design. A deficit of negative infinity is an inactive limit and accepts. The
    :class:`designoptpy.core.DesignEvaluation` contract treats NaN as malformed data, so an
    evaluator result with a NaN deficit raises ``ValueError``, as in the SSO optimizers.
    Counting NaN as a rejection would hide an evaluator defect inside the purity estimate.

    Drawing from the box and keeping only the draws inside the region is rejection
    sampling. It gives uniform draws in the intersection of the sampling box and the region;
    only this covered part supplies evidence. The accepted count of ``n`` in-region draws is
    binomial with the unknown purity ``p``. The Wilson score interval (see
    :func:`_wilson_interval`) describes the finite-sample uncertainty of the observed
    fraction.

    Limits: a purity estimate from finite draws does not prove that every point of the
    region meets the requirements. The interval assumes independent uniform draws. A small
    region inside a large sampling box receives few draws, so its interval is wide.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
        raise ValueError("sample_count must be a nonnegative integer")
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

    # Rejection sampling: draw from the sampling box and keep the draws inside the region.
    generator = np.random.default_rng(rng)
    draws = sample_box(sampling_box, sample_count, generator)
    if isinstance(region, Box):
        in_region = region.contains(draws)
    else:
        assert component_layout is not None
        in_region = np.ones(sample_count, dtype=bool)
        for candidate, indices in zip(regions, component_layout.indices, strict=True):
            in_region &= candidate.classify(draws[:, indices]).is_inside
    designs = draws[in_region]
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
    )
