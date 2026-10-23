"""Adapt growth and apply stopping and trimming limits in solution space optimization (SSO).

Each exploration batch updates the growth rate once: a rollback reduces it, and an accepted
batch adapts it from the observed sample purity and the estimated acceptable added volume.
Iteration limits come only from the iteration options. Evaluation caps only cap: a phase admits a
scheduled batch only when the whole batch fits every remaining cap. Work diagnostics distinguish
complete and incomplete trimming searches.
Specific stopping outcomes take precedence over a general evaluation-limit outcome.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from .models import CommonSsoOptions, GrowthRateUpdate, SsoTerminationReason


def growth_rate_adaptation_linear(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
) -> float:
    """Return the direct purity-to-target growth multiplier.

    The function has the :class:`~designopt.sso.models.GrowthAdaptationStrategy` call, so it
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
    The policy sets ``e = d - (d - m) * a`` and returns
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
    Set ``e = d - (d - m) * a`` and return ``((1 - t) / (1 - p)) ** (1 / e)``.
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

    1. Without ``adaptive_growth``, keep the rate (``NOT_ADAPTIVE``).
    2. A rolled-back batch multiplies the rate by ``min(0.5, minimum_growth_factor)``, or by
       0.5 when that factor is zero (``REDUCED_AFTER_ROLLBACK``).
    3. An accepted batch keeps the rate at purity one when ``do_not_adapt_on_full_purity`` is
       True (``SKIPPED_FULL_PURITY``), when the measured increase is NaN because a measure is
       unavailable (``SKIPPED_UNAVAILABLE_MEASURE``), and when the grown measure does not
       exceed the previous measure (``SKIPPED_NO_MEASURED_INCREASE``).
    4. Otherwise, clip purity to its bounds, compute the acceptable fraction of the added
       volume, call the adaptation policy, clip its factor, and multiply the rate
       (``ADAPTED``).
    5. Clip every updated rate to ``[minimum_growth_rate, maximum_growth_rate]``.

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

    With clipped purity p, grown size Vg, and previous size Vp, the acceptable fraction of the
    added volume is ``f = max(Vg * p - Vp, 0) / (Vg - Vp)``. The product ``p * Vg`` estimates
    the acceptable part of the grown region only when Vg is a geometric volume and the rows are
    uniform samples of the region. The estimate treats the previous region as acceptable. With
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


def _reconcile_termination(
    reason: SsoTerminationReason,
    options: CommonSsoOptions,
    exploration_evaluations: int,
    consolidation_evaluations: int,
    has_consolidation_phase: bool,
    *,
    total_cap_refused: bool,
    incomplete_trim_reason: SsoTerminationReason | None,
    has_useful_retained_evidence: bool,
) -> SsoTerminationReason:
    """Classify the final stop without overriding more specific outcomes.

    The rules apply in this priority order:

    1. A run that evaluated at least one batch and whose returned region keeps no
       acceptable and useful evaluated row (``has_useful_retained_evidence`` is False)
       reports ``NO_VALID_SAMPLE``, whatever stopped it. An invalid consolidation sample
       already reports ``NO_VALID_SAMPLE``.
    2. ``incomplete_trim_reason`` is ``WORK_LIMIT`` or ``GEOMETRY_UNAVAILABLE`` when any
       trimming search was incomplete, and ``None`` otherwise. An incomplete trim does not
       stop a run. If the run then stops at its iteration limit or its evaluation limit, the
       incomplete-trim reason replaces that limit.
    3. Otherwise, a run that ended at its iteration limit reports ``EVALUATION_LIMIT`` when an
       evaluation cap is exhausted: the run total reached ``maximum_function_evaluations``,
       or that cap refused a scheduled batch in either phase (``total_cap_refused``); in a
       run with a consolidation phase, the consolidation rows reached
       ``maximum_consolidation_evaluations``; in a run without one, the exploration rows
       reached ``maximum_exploration_evaluations``.

    A phase-cap refusal inside the loops already sets ``EVALUATION_LIMIT``. A later phase
    replaces that reason, so an exploration-cap refusal names the run only without a
    consolidation phase. Convergence and work or geometry stops inside the loop keep their
    reason unless rule 1 applies.

    A region without a retained witness has no supporting evidence, so a convergence or limit
    status would overstate it. In the priority order, ``no-valid-sample`` therefore follows
    only ``not-run``.
    An iteration or evaluation limit states only that the run used its schedule or cap.
    An incomplete-trim reason also states that a trimming search stopped before it
    finished, so a complete search could have changed the returned geometry.
    The specific reason therefore takes precedence over both general limits.
    Logical evaluation caps admit whole scheduled batches, so up to one batch minus one row
    of a cap can stay unused. The row count alone then does not show that the cap stopped
    work; the refusal fact does. The run total covers both phases, so its refusal in either
    phase is a fact of the run. Rule 3 reports an exhausted total, consolidation, or
    exploration cap with the one reason ``EVALUATION_LIMIT``.

    Parameters
    ----------
    reason : SsoTerminationReason
        Reason observed when the iteration loops ended.
    options : CommonSsoOptions
        Run options with the evaluation caps.
    exploration_evaluations, consolidation_evaluations : int
        Nonnegative evaluated sample rows of each phase.
    has_consolidation_phase : bool
        True when the consolidation iteration limit is positive.
    total_cap_refused : bool
        True when ``maximum_function_evaluations`` refused a scheduled batch in either phase.
    incomplete_trim_reason : SsoTerminationReason | None
        ``WORK_LIMIT`` or ``GEOMETRY_UNAVAILABLE`` after an incomplete trimming search, or
        ``None``.
    has_useful_retained_evidence : bool
        True when the returned region, after final leanness, contains an acceptable and
        useful row of the latest accepted evidence.

    Returns
    -------
    SsoTerminationReason
        The reported stopping reason.
    """
    total_evaluations = exploration_evaluations + consolidation_evaluations
    if total_evaluations > 0 and not has_useful_retained_evidence:
        return SsoTerminationReason.NO_VALID_SAMPLE
    if incomplete_trim_reason is not None and reason in (
        SsoTerminationReason.ITERATION_LIMIT,
        SsoTerminationReason.EVALUATION_LIMIT,
    ):
        return incomplete_trim_reason
    if reason is not SsoTerminationReason.ITERATION_LIMIT:
        return reason
    total_cap = options.maximum_function_evaluations
    phase_rows, phase_cap = (
        (consolidation_evaluations, options.maximum_consolidation_evaluations)
        if has_consolidation_phase
        else (exploration_evaluations, options.maximum_exploration_evaluations)
    )
    total_exhausted = total_cap is not None and (
        total_cap_refused or total_evaluations >= total_cap
    )
    phase_exhausted = phase_cap is not None and phase_rows >= phase_cap
    return SsoTerminationReason.EVALUATION_LIMIT if total_exhausted or phase_exhausted else reason
