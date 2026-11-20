# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Adapt growth and apply stopping and trimming limits in solution space optimization (SSO).

Each exploration batch updates the growth rate once. A rollback reduces the rate. An accepted
batch adapts it from the observed sample purity and the estimated acceptable added volume.
Iteration limits come only from the iteration options. Evaluation caps only cap: a phase admits a
scheduled batch only when the whole batch fits every remaining cap. Work diagnostics distinguish
complete and incomplete trimming searches.
The module classifies the stopping facts of a run in a fixed priority, so specific stopping
outcomes take precedence over the general evaluation and iteration limits.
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
    """Return the direct purity-to-target growth multiplier.

    The function has the :class:`~designoptpy.sso.models.GrowthAdaptationStrategy` call, so it
    can serve as ``CommonSsoOptions.growth_adaptation``.

    Parameters
    ----------
    purity : float
        Observed acceptable fraction in ``[0, 1]``.
    target_purity : float
        Desired acceptable fraction in ``(0, 1]``.
    dimension : int
        Number of design variables. This policy ignores it.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of the added volume. This policy ignores it.

    Returns
    -------
    float
        Ratio ``purity / target_purity``. Validation and clipping belong to
        the optimization orchestrator.

    Notes
    -----
    Purity above the target increases the rate; purity below it decreases
    the rate. This is a direct proportional response. It ignores dimension
    and added-volume evidence, so it need not match the boundary's response
    to growth. Sampled purity makes this a heuristic adjustment.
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
    """Compute a growth multiplier from accepted-to-rejected volume ratios.

    Input domain: p in ``(0, 1)``, t in ``(0, 1)``, and a in ``[0, 1]``. The optimizer clips
    purity into ``[minimum_purity_for_adaptation, maximum_purity_for_adaptation]`` and computes
    a in ``[0, 1]`` from geometric volumes, so it never passes an undefined a. This function
    does not check its inputs; outside this domain the formula can return NaN or infinity,
    which the optimizer rejects with ``ValueError``.

    Parameters
    ----------
    purity, target_purity : float
        Observed and desired acceptable fractions, written as p and t below.
    dimension : int
        Number of design variables, written as d.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of added volume, written as a.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint m of the effective dimensional exponent.

    Returns
    -------
    float
        Multiplicative growth-rate adjustment. Validation and clipping belong to the
        orchestrator.

    Notes
    -----
    The policy sets ``e = d - (d - m) * a``. It returns
    ``((p * (1 - t)) / (t * (1 - p))) ** (1 / e)``.
    The ratio p / (1 - p) compares accepted and rejected volume.
    Dividing by the target ratio estimates the needed rejected-volume change
    if accepted volume stays fixed. The e-th root translates modeled volume
    change into a growth-rate change.

    For a in [0, 1], e interpolates between d and m. Little acceptable added
    volume uses the dimensional exponent. Mostly acceptable added volume uses
    an exponent closer to m. This interpolation models boundary response;
    it is a heuristic, not a geometric identity for arbitrary regions.
    The optimizer estimates a from geometric sizes and sampled purity: box runs use the
    normalized geometric volume, and component runs use the product of the component
    measures. Finite samples and these model assumptions do not establish requirements at
    unsampled designs.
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
    """Compute a growth multiplier using only the rejected-fraction ratio.

    Parameters
    ----------
    purity, target_purity : float
        Observed and desired acceptable fractions, written as p and t below.
    dimension : int
        Number of design variables, written as d.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of added volume, written as a.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint m of the effective dimensional exponent.

    Returns
    -------
    float
        Multiplicative growth-rate adjustment. It has the same input domain as
        :func:`growth_rate_adaptation_volume`.

    Notes
    -----
    The policy sets ``e = d - (d - m) * a`` and returns ``((1 - t) / (1 - p)) ** (1 / e)``.
    This expression omits the observed-to-target accepted-fraction ratio p / t.
    For 0 < t < p < 1 and e > 0, it increases the rate less than the volume policy.
    For 0 < p < t < 1 and e > 0, it decreases the rate less.
    The word conservative describes the growth response above the target;
    it does not certify feasibility or improve every search.

    The exponent uses the same heuristic interpolation as the volume policy.
    Geometric sizes and sampled purity estimate the acceptable added volume.
    These assumptions can affect search quality. The optimizer
    clips the resulting factor and rate without changing this policy formula.
    """

    exponent = dimension - (dimension - minimum_growth_exponent) * acceptable_fraction_of_increase
    return float(((1 - target_purity) / (1 - purity)) ** (1 / exponent))


def _clip_growth_rate(rate: float, options: CommonSsoOptions) -> float:
    """Return ``rate`` clipped to ``[minimum_growth_rate, maximum_growth_rate]``.

    Clipping replaces a value outside an interval by its nearest endpoint. Box and component
    runs clip the initial rate with this function when ``adaptive_growth`` is True, and every
    rate update ends with it, so every executed adaptive rate lies inside its bounds.

    Parameters
    ----------
    rate : float
        Finite nonnegative growth rate.
    options : CommonSsoOptions
        Supplies the rate bounds.

    Returns
    -------
    float
        The clipped rate.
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

    The caller first decides whether the batch rolls back. This function then applies the
    rate update in this step order:

    1. Without ``adaptive_growth``, the function keeps the rate (``NOT_ADAPTIVE``).
    2. A rolled-back batch multiplies the rate by ``min(0.5, minimum_growth_factor)``, or by
       0.5 when that factor is zero (``REDUCED_AFTER_ROLLBACK``).
    3. An accepted batch keeps the rate in three cases:

       * purity is one and ``do_not_adapt_on_full_purity`` is True
         (``SKIPPED_FULL_PURITY``);
       * the measured increase is NaN because a measure is unavailable
         (``SKIPPED_UNAVAILABLE_MEASURE``);
       * the grown measure does not exceed the previous measure
         (``SKIPPED_NO_MEASURED_INCREASE``).
    4. Otherwise, the function clips purity to its bounds and computes the acceptable
       fraction of the added volume. It then calls the adaptation policy, clips its factor,
       and multiplies the rate (``ADAPTED``).
    5. The function clips every updated rate to
       ``[minimum_growth_rate, maximum_growth_rate]``.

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
        If the adaptation policy returns a value that is not a finite nonnegative factor.

    Notes
    -----
    A rollback means that the batch did not support the grown region. Reducing the rate
    keeps the next batch from repeating the same rejected growth step, also at purity one.

    Let p be the clipped purity, Vg the grown size, and Vp the previous size. The acceptable
    fraction of the added volume is ``f = max(Vg * p - Vp, 0) / (Vg - Vp)``. The product
    ``p * Vg`` estimates the acceptable part of the grown region. This holds only when Vg is a
    geometric volume and the rows are uniform samples of the region. The estimate treats the
    previous region as acceptable. With
    p in ``[0, 1]`` and ``Vg > Vp >= 0``, f lies in ``[0, 1]`` and does not depend on the unit of
    the sizes. Without a positive increase, f is undefined, so the update is skipped. The sizes
    are finite in ordinary use. Only a NaN increase marks an unavailable size: a
    NaN size, or two sizes that both overflowed to infinity. An overflowed grown size with a
    finite previous size gives an undefined f, and the default policies then return NaN, which
    raises ``ValueError``.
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

    Every trimmer receives the cap through its ``controls`` argument. With a cap, the result
    must report an integer ``passes_completed`` within the cap and a Boolean ``search_complete``.
    These facts let the orchestrator report an incomplete search truthfully.

    Parameters
    ----------
    result : object
        Trimmer result.
    maximum_passes : int | None
        Positive pass cap, or ``None`` when the trimmer received no cap.

    Returns
    -------
    None
        No return value.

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

    The function tests each fact of the finished run and returns every triggered reason in
    this priority order; the first reason is the run status:

    1. ``NOT_RUN``: no row was evaluated.
    2. ``NO_VALID_SAMPLE``: an invalid consolidation sample stopped the run, or the run
       evaluated rows and the returned region keeps no acceptable and useful evaluated row
       (``has_useful_retained_evidence`` is False).
    3. ``CONSOLIDATION_COMPLETE``: the last evaluated consolidation batch met
       ``consolidation_purity``.
    4. ``EXPLORATION_CONVERGED``: exploration converged in a run without a consolidation
       phase.
    5. ``work_stop_reason`` and then ``incomplete_trim_reason``, each ``WORK_LIMIT`` or
       ``GEOMETRY_UNAVAILABLE`` when present.
    6. ``EVALUATION_LIMIT``: the run total reached ``maximum_function_evaluations``, or that
       cap refused a scheduled batch in either phase.
    7. ``CONSOLIDATION_EVALUATION_LIMIT``: in a run with a consolidation phase, the
       consolidation rows reached ``maximum_consolidation_evaluations``, or that cap refused
       a scheduled batch.
    8. ``EXPLORATION_EVALUATION_LIMIT``: in a run without a consolidation phase, the
       exploration rows reached ``maximum_exploration_evaluations``, or that cap refused a
       scheduled batch.
    9. ``ITERATION_LIMIT``: no other reason applies.

    An unavailable final convergence comparison appends ``GEOMETRY_INCOMPLETE`` after the other
    reasons. :func:`_primary_termination` computes the run status from these reasons. An omitted
    comparison, or a comparison requested only as a diagnostic under fixed iterations, does not
    set this reason.

    A primary status names the fact that ended the run, so each reason is valid only in
    the phase that it can stop. The order follows these rules:

    * Only consolidation stops on an invalid sample. Exploration rolls such a batch back and
      continues.
    * The exploration cap ends only exploration. It names the run only when no consolidation
      phase follows.
    * A run without an evaluated row returns its seed without evidence, so ``NOT_RUN`` comes
      first.
    * A region without a retained witness has no supporting evidence. A completion,
      convergence, or limit status would overstate it.
    * Purity completion and convergence name what the run established, so they precede the
      work and limit reasons.
    * A work stop ended the run before its schedule. An incomplete trim means that a complete
      search could have returned other geometry. Both facts are more specific than a general
      evaluation or iteration limit.
    * Whole-batch admission can leave up to one batch minus one row of a cap unused. The row
      count alone therefore does not show that a cap stopped the work. The refusal fact does.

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

    The function adds the phase rows to the run total and compares each total with its cap
    and each batch count with its effective phase limit. A cap is exhausted when its rows
    reach it or when it refused a scheduled batch: whole-batch admission can leave up to one
    batch minus one row of a cap unused, so the row count alone does not show the stop. A cap
    of ``None`` is never exhausted. The other facts pass through unchanged.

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
        """Return whether an optional row cap was reached or refused a batch.

        Parameters
        ----------
        cap : int or None
            Nonnegative row cap, or ``None`` for no cap.
        rows : int
            Evaluated rows that count against the cap.
        refused : bool
            Whether the cap refused a scheduled batch.

        Returns
        -------
        bool
            False without a cap; otherwise ``refused or rows >= cap``.
        """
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
    Every other reason names what ended the run or what the run established, so it stays first.
    """
    if (
        reasons[0] is SsoTerminationReason.ITERATION_LIMIT
        and SsoTerminationReason.GEOMETRY_INCOMPLETE in reasons
    ):
        return SsoTerminationReason.GEOMETRY_INCOMPLETE
    return reasons[0]
