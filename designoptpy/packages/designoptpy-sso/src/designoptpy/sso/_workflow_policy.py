# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Adapt the growth rate and classify the stop of solution space optimization (SSO).

:mod:`designoptpy.sso.models` defines the terms (purity, rollback, exploration, consolidation)
and explains the growth-rate adaptation. Each exploration batch updates the growth rate once.
A rollback reduces the rate. An accepted batch adapts it from the observed purity and the
estimated acceptable fraction of the added volume.

Evaluation caps admit whole batches only: a phase evaluates a scheduled batch only when the
whole batch fits every remaining cap. The caps never change the iteration schedule. A cap can
stop the work with up to one batch minus one row unused, so the row count alone does not show
that a cap stopped the run. The optimizer therefore records each refusal as a separate fact.

A run can meet several stopping facts at once. The classification lists every fact in a fixed
priority, and :func:`_primary_termination` selects the run status from them. The priority
follows these rules:

- A status names the fact that ended the run, so each reason is valid only in the phase that it
  can stop. Only consolidation stops on an invalid sample; exploration rolls such a batch back.
  The exploration cap names the run only when no consolidation phase follows.
- A run without an evaluated row returns its seed without evidence, so "not run" comes first.
- A region without a retained acceptable and useful row has no supporting evidence. A
  completion, convergence, or limit status would overstate it.
- Purity completion and convergence name what the run established, so they come before the
  work and limit reasons.
- A work stop ended the run before its schedule, and an incomplete trim means that a complete
  search could have returned other geometry. Both facts are more specific than a general
  evaluation or iteration limit.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .models import (
    CommonSsoOptions,
    GrowthRateUpdate,
    SsoOperationSummary,
    SsoTerminationReason,
)


def growth_rate_adaptation_linear(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
) -> float:
    """Return the growth-rate factor ``purity / target_purity``.

    The function has the :class:`~designoptpy.sso.models.GrowthAdaptationStrategy` call, so it
    can serve as ``CommonSsoOptions.growth_adaptation``. Purity above the target increases the
    rate, and purity below it decreases the rate.

    Parameters
    ----------
    purity : float
        Observed acceptable fraction, in ``[0, 1]``.
    target_purity : float
        Target acceptable fraction, in ``(0, 1]``.
    dimension : int
        Number of design variables. The strategy call requires it; this policy ignores it.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of the added volume. The strategy call requires it;
        this policy ignores it.

    Returns
    -------
    float
        The factor. The optimizer validates and clips it.

    Notes
    -----
    The response is proportional. It ignores the dimension and the added-volume evidence, so a
    change of rate need not cause a proportional change of purity at the region boundary.
    """

    del dimension, acceptable_fraction_of_increase
    return float(np.divide(purity, target_purity))


def growth_rate_adaptation_volume(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
    *,
    minimum_growth_exponent: float = 1.0,
) -> float:
    """Return the growth-rate factor of the volume-ratio policy.

    ``CommonSsoOptions.growth_adaptation=None`` selects this policy. It sets the exponent
    ``e = d - (d - m) * a`` and returns ``((p * (1 - t)) / (t * (1 - p))) ** (1 / e)``.

    Parameters
    ----------
    purity : float
        Observed acceptable fraction p, in ``(0, 1)``.
    target_purity : float
        Target acceptable fraction t, in ``(0, 1)``.
    dimension : int
        Number of design variables d.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction a of the added volume, in ``[0, 1]``.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint m of the exponent.

    Returns
    -------
    float
        The factor. The function does not check its inputs: outside the domains above, it can
        return NaN or infinity. The optimizer clips p to
        ``[minimum_purity_for_adaptation, maximum_purity_for_adaptation]``, computes a in
        ``[0, 1]``, rejects a nonfinite factor with ``ValueError``, and clips the factor.

    Notes
    -----
    The ratio p / (1 - p) compares the accepted and the rejected volume. Division by the target
    ratio t / (1 - t) estimates the change of rejected volume that reaches the target when the
    accepted volume stays fixed. The e-th root turns this volume change into a change of the
    growth rate, which acts on every side length. The exponent moves from d, when little added
    volume is acceptable, toward m, when most of it is acceptable. This interpolation is a
    heuristic model of the boundary response, not a geometric identity.
    """

    exponent = dimension - (dimension - minimum_growth_exponent) * acceptable_fraction_of_increase
    return float(
        (((1 - target_purity) * purity) / ((1 - purity) * target_purity)) ** (1 / exponent)
    )


def growth_rate_adaptation_volume_conservative(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
    *,
    minimum_growth_exponent: float = 1.0,
) -> float:
    """Return the growth-rate factor from the rejected-fraction ratio only.

    The policy uses the exponent e of :func:`growth_rate_adaptation_volume` and returns
    ``((1 - t) / (1 - p)) ** (1 / e)``. It omits the accepted-fraction ratio p / t of the
    volume policy.

    Parameters
    ----------
    purity : float
        Observed acceptable fraction p, in ``(0, 1)``.
    target_purity : float
        Target acceptable fraction t, in ``(0, 1)``.
    dimension : int
        Number of design variables d.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction a of the added volume, in ``[0, 1]``.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint m of the exponent.

    Returns
    -------
    float
        The factor. The input domains and the optimizer checks and clipping are those of
        :func:`growth_rate_adaptation_volume`.

    Notes
    -----
    For ``0 < t < p < 1`` and ``e > 0``, the policy increases the rate less than the volume
    policy. For ``0 < p < t < 1`` and ``e > 0``, it decreases the rate less. "Conservative"
    describes the growth response above the target; it does not certify feasibility or improve
    every search.
    """

    exponent = dimension - (dimension - minimum_growth_exponent) * acceptable_fraction_of_increase
    return float(((1 - target_purity) / (1 - purity)) ** (1 / exponent))


def _clip_growth_rate(rate: float, options: CommonSsoOptions) -> float:
    """Return ``rate`` clipped to ``[minimum_growth_rate, maximum_growth_rate]`` of ``options``.

    Runs with ``adaptive_growth`` clip the initial rate and every updated rate with this
    function, so every adaptive rate lies inside its bounds.
    """
    return float(np.clip(rate, options.minimum_growth_rate, options.maximum_growth_rate))


def _update_growth_rate(
    rate: float,
    rolled_back: bool,
    purity: float,
    measure_grown: float,
    measure_previous: float,
    dimension: int,
    options: CommonSsoOptions,
) -> tuple[float, GrowthRateUpdate]:
    """Update the exploration growth rate once for one evaluated batch.

    The caller first decides whether the batch rolls back. The update then takes the first
    step that applies:

    1. Without ``adaptive_growth``, keep the rate (``NOT_ADAPTIVE``).
    2. After a rollback, multiply the rate by ``min(0.5, minimum_growth_factor)``, or by 0.5
       when that factor is zero (``REDUCED_AFTER_ROLLBACK``). A rollback means that the batch
       did not support the grown region, so the next batch must not repeat the same step,
       also at purity one.
    3. Keep the rate when purity is one and ``do_not_adapt_on_full_purity`` is True
       (``SKIPPED_FULL_PURITY``), when the size increase is NaN (``SKIPPED_UNAVAILABLE_MEASURE``),
       or when it is not positive (``SKIPPED_NO_MEASURED_INCREASE``).
    4. Otherwise, clip purity to its bounds and compute the acceptable fraction of the added
       volume (see :mod:`designoptpy.sso.models`). Call the adaptation policy, clip its
       factor, and multiply the rate (``ADAPTED``).

    Every changed rate is then clipped with :func:`_clip_growth_rate`.

    Parameters
    ----------
    rate : float
        Finite nonnegative rate that grew the batch, inside its bounds for adaptive growth.
    rolled_back : bool
        True when the batch keeps the previous geometry.
    purity : float
        Acceptable fraction of the batch, in ``[0, 1]``.
    measure_grown : float
        Geometric size of the grown region: the normalized geometric box volume, or the
        product of the component measures. Nonnegative and finite, or NaN when unavailable.
    measure_previous : float
        Geometric size of the accepted region before growth, in the unit of
        ``measure_grown``.
    dimension : int
        Number of design variables.
    options : CommonSsoOptions
        Adaptation switch, purity, factor, and rate bounds, target purity, and policy.

    Returns
    -------
    rate : float
        Rate for the next exploration batch.
    update : GrowthRateUpdate
        Outcome of the update.

    Raises
    ------
    ValueError
        If the adaptation policy returns a value that is not a finite nonnegative real scalar.

    Notes
    -----
    Only a NaN increase marks an unavailable size: a NaN size, or two sizes that both
    overflowed to infinity. An infinite grown size with a finite previous size gives an
    undefined acceptable fraction; the default policies then return NaN, which raises
    ``ValueError``.
    """
    if not options.adaptive_growth:
        return rate, GrowthRateUpdate.NOT_ADAPTIVE
    if rolled_back:
        factor = min(0.5, options.minimum_growth_factor)
        if factor == 0:
            # A zero multiplier would prevent every later multiplicative growth.
            factor = 0.5
        return _clip_growth_rate(rate * factor, options), GrowthRateUpdate.REDUCED_AFTER_ROLLBACK
    if purity >= 1 and options.do_not_adapt_on_full_purity:
        return rate, GrowthRateUpdate.SKIPPED_FULL_PURITY
    increase = measure_grown - measure_previous
    if np.isnan(increase):
        return rate, GrowthRateUpdate.SKIPPED_UNAVAILABLE_MEASURE
    if increase <= 0:
        return rate, GrowthRateUpdate.SKIPPED_NO_MEASURED_INCREASE
    clipped = float(
        np.clip(
            purity, options.minimum_purity_for_adaptation, options.maximum_purity_for_adaptation
        )
    )
    fraction = max(measure_grown * clipped - measure_previous, 0.0) / increase
    policy = (
        growth_rate_adaptation_volume
        if options.growth_adaptation is None
        else options.growth_adaptation
    )
    raw_factor = np.asarray(policy(clipped, options.target_accepted_fraction, dimension, fraction))
    if raw_factor.size != 1 or raw_factor.dtype.kind not in "iuf":
        raise ValueError("growth_adaptation must return a finite nonnegative real scalar")
    factor = float(raw_factor.reshape(-1)[0])
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("growth_adaptation must return a finite nonnegative real scalar")
    factor = float(np.clip(factor, options.minimum_growth_factor, options.maximum_growth_factor))
    return _clip_growth_rate(rate * factor, options), GrowthRateUpdate.ADAPTED


def _validate_trimming_work(result: object, maximum_passes: int | None) -> None:
    """Require valid completed-work evidence from a trimmer that received a pass cap.

    With a cap, the result must report an integer ``passes_completed`` within the cap and a
    Boolean ``search_complete``, so that the run can report an incomplete search truthfully.

    Parameters
    ----------
    result : object
        Trimmer result.
    maximum_passes : int | None
        Positive pass cap, or ``None`` when the trimmer received no cap. ``None`` skips the
        check.

    Raises
    ------
    ValueError
        If a cap was given and the result lacks valid work evidence.
    """
    if maximum_passes is None:
        return
    completed = getattr(result, "passes_completed", None)
    complete = getattr(result, "search_complete", None)
    if (
        isinstance(completed, bool)
        or not isinstance(completed, int)
        or not 0 <= completed <= maximum_passes
        or not isinstance(complete, bool)
    ):
        raise ValueError("capped trimmer must report valid passes_completed and search_complete")


def _classify_termination(
    options: CommonSsoOptions,
    *,
    exploration_evaluations: int,
    consolidation_evaluations: int,
    has_consolidation_phase: bool,
    invalid_sample_stopped_run: bool,
    has_useful_retained_evidence: bool,
    consolidation_purity_satisfied: bool,
    exploration_converged: bool,
    work_stop_reason: SsoTerminationReason | None,
    incomplete_trim_reason: SsoTerminationReason | None,
    total_cap_refused: bool,
    exploration_cap_refused: bool,
    consolidation_cap_refused: bool,
    geometry_incomplete: bool = False,
) -> tuple[SsoTerminationReason, ...]:
    """Classify the stop of one run from its facts, in a fixed priority order.

    The function returns every triggered reason in the priority order that the
    :class:`~designoptpy.sso.models.SsoTerminationReason` docstring lists with the condition of
    each reason; ``work_stop_reason`` precedes ``incomplete_trim_reason``. The module docstring
    gives the rules behind the order. :func:`_primary_termination` selects the run status.

    Parameters
    ----------
    options : CommonSsoOptions
        Run options with the evaluation caps.
    exploration_evaluations, consolidation_evaluations : int
        Nonnegative evaluated sample rows of each phase.
    has_consolidation_phase : bool
        True when the consolidation iteration limit is positive.
    invalid_sample_stopped_run : bool
        True when a consolidation sample without an acceptable and useful row stopped the
        run.
    has_useful_retained_evidence : bool
        True when the returned region, after final leanness, contains an acceptable and
        useful row of the latest accepted evidence.
    consolidation_purity_satisfied : bool
        True when the last evaluated consolidation batch met ``consolidation_purity``.
    exploration_converged : bool
        True when exploration met its convergence criterion.
    work_stop_reason : SsoTerminationReason | None
        ``WORK_LIMIT`` or ``GEOMETRY_UNAVAILABLE`` when a work budget or unavailable
        geometry stopped the run, or when final leanness was unavailable; ``None``
        otherwise.
    incomplete_trim_reason : SsoTerminationReason | None
        ``WORK_LIMIT`` or ``GEOMETRY_UNAVAILABLE`` after an incomplete trimming search, or
        ``None``.
    total_cap_refused, exploration_cap_refused, consolidation_cap_refused : bool
        True when ``maximum_function_evaluations``, ``maximum_exploration_evaluations``, or
        ``maximum_consolidation_evaluations`` refused a scheduled batch.
    geometry_incomplete : bool, default=False
        True when the last attempted exploration convergence comparison was unavailable.
        Box runs have no such comparison and use False.

    Returns
    -------
    tuple[SsoTerminationReason, ...]
        Every triggered reason in priority order, never empty.
    """
    total_evaluations = exploration_evaluations + consolidation_evaluations
    not_run = total_evaluations == 0
    reasons: list[SsoTerminationReason] = []
    if not_run:
        reasons.append(SsoTerminationReason.NOT_RUN)
    if invalid_sample_stopped_run or (not not_run and not has_useful_retained_evidence):
        reasons.append(SsoTerminationReason.NO_VALID_SAMPLE)
    if consolidation_purity_satisfied:
        reasons.append(SsoTerminationReason.CONSOLIDATION_COMPLETE)
    if exploration_converged and not has_consolidation_phase:
        reasons.append(SsoTerminationReason.EXPLORATION_CONVERGED)
    for work_reason in (work_stop_reason, incomplete_trim_reason):
        if work_reason is not None and work_reason not in reasons:
            reasons.append(work_reason)
    total_cap = options.maximum_function_evaluations
    if total_cap is not None and (total_cap_refused or total_evaluations >= total_cap):
        reasons.append(SsoTerminationReason.EVALUATION_LIMIT)
    consolidation_cap = options.maximum_consolidation_evaluations
    if (
        has_consolidation_phase
        and consolidation_cap is not None
        and (consolidation_cap_refused or consolidation_evaluations >= consolidation_cap)
    ):
        reasons.append(SsoTerminationReason.CONSOLIDATION_EVALUATION_LIMIT)
    exploration_cap = options.maximum_exploration_evaluations
    if (
        not has_consolidation_phase
        and exploration_cap is not None
        and (exploration_cap_refused or exploration_evaluations >= exploration_cap)
    ):
        reasons.append(SsoTerminationReason.EXPLORATION_EVALUATION_LIMIT)
    if not reasons:
        reasons.append(SsoTerminationReason.ITERATION_LIMIT)
    if geometry_incomplete:
        reasons.append(SsoTerminationReason.GEOMETRY_INCOMPLETE)
    return tuple(reasons)


def _operation_summary(
    options: CommonSsoOptions,
    *,
    exploration_evaluations: int,
    consolidation_evaluations: int,
    exploration_iterations: int,
    consolidation_iterations: int,
    total_cap_refused: bool,
    exploration_cap_refused: bool,
    consolidation_cap_refused: bool,
    consolidation_purity_satisfied: bool,
    exploration_converged: bool,
    consolidation_converged: bool,
    last_batch_invalid: bool,
    trimming_search_incomplete: bool,
) -> SsoOperationSummary:
    """Build the operation summary of one run from the facts that the optimizer tracked.

    A cap is exhausted when its rows reach it or when it refused a scheduled batch (see the
    module docstring). A cap of ``None`` is never exhausted. An iteration count is exhausted
    when it reaches its effective phase limit. The other facts pass through unchanged.

    Parameters
    ----------
    options : CommonSsoOptions
        Run options with the evaluation caps and the iteration limits; the effective phase
        limits come from :meth:`CommonSsoOptions.phase_iterations`.
    exploration_evaluations, consolidation_evaluations : int
        Nonnegative evaluated design rows of each phase.
    exploration_iterations, consolidation_iterations : int
        Nonnegative evaluated batches of each phase.
    total_cap_refused, exploration_cap_refused, consolidation_cap_refused : bool
        True when ``maximum_function_evaluations``, ``maximum_exploration_evaluations``, or
        ``maximum_consolidation_evaluations`` refused a scheduled batch.
    consolidation_purity_satisfied : bool
        True when the last evaluated consolidation batch met ``consolidation_purity``.
    exploration_converged, consolidation_converged : bool
        True when the convergence criterion of the phase stopped it.
    last_batch_invalid : bool
        True when the latest evaluated batch had no acceptable and useful row.
    trimming_search_incomplete : bool
        True when a trimming search of an iteration stopped at a work limit.

    Returns
    -------
    SsoOperationSummary
        Counts and independent facts of the run (see :class:`SsoOperationSummary`).
    """
    exploration_limit, consolidation_limit = options.phase_iterations()
    total_evaluations = exploration_evaluations + consolidation_evaluations

    def exhausted(cap: int | None, rows: int, refused: bool) -> bool:
        """Return whether an optional row cap was reached or refused a batch."""
        return cap is not None and (refused or rows >= cap)

    return SsoOperationSummary(
        total_evaluations=total_evaluations,
        exploration_evaluations=exploration_evaluations,
        consolidation_evaluations=consolidation_evaluations,
        exploration_iterations=exploration_iterations,
        consolidation_iterations=consolidation_iterations,
        total_budget_exhausted=exhausted(
            options.maximum_function_evaluations, total_evaluations, total_cap_refused
        ),
        exploration_budget_exhausted=exhausted(
            options.maximum_exploration_evaluations,
            exploration_evaluations,
            exploration_cap_refused,
        ),
        consolidation_budget_exhausted=exhausted(
            options.maximum_consolidation_evaluations,
            consolidation_evaluations,
            consolidation_cap_refused,
        ),
        exploration_iterations_exhausted=exploration_iterations >= exploration_limit,
        consolidation_iterations_exhausted=consolidation_iterations >= consolidation_limit,
        purity_satisfied=consolidation_purity_satisfied,
        converged_exploration=exploration_converged,
        converged_consolidation=consolidation_converged,
        last_batch_invalid=last_batch_invalid,
        trimming_search_incomplete=trimming_search_incomplete,
    )


def _primary_termination(reasons: Sequence[SsoTerminationReason]) -> SsoTerminationReason:
    """Return the run status of classified stopping reasons.

    The status is the first reason, with one exception: ``GEOMETRY_INCOMPLETE`` replaces a bare
    ``ITERATION_LIMIT``.

    Parameters
    ----------
    reasons : sequence of SsoTerminationReason
        Nonempty result of :func:`_classify_termination`.

    Returns
    -------
    SsoTerminationReason
        Run status.

    Notes
    -----
    An iteration limit only says that the schedule ended. An unavailable final convergence
    comparison is more specific, because it says why the run could not establish convergence.
    """
    if (
        reasons[0] is SsoTerminationReason.ITERATION_LIMIT
        and SsoTerminationReason.GEOMETRY_INCOMPLETE in reasons
    ):
        return SsoTerminationReason.GEOMETRY_INCOMPLETE
    return reasons[0]
