"""Adapt growth and apply stopping and trimming limits in solution space optimization (SSO).

Growth factors use observed sample purity and estimated acceptable added volume.
Whole scheduled evaluation batches must fit their limits. Work diagnostics distinguish complete and
incomplete trimming searches.
Specific stopping outcomes take precedence over a general evaluation-limit outcome.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from .models import CommonSsoOptions, OptimizationPhase, SsoTerminationReason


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


def _growth_rate_adaptation_fallback(purity: float, target_purity: float) -> float:
    """Choose a dimension-independent factor when added-volume evidence is unavailable.

    At or below target purity, return the desired-to-observed rejected-fraction
    ratio, ``(1 - target_purity) / (1 - purity)``. Above the target, return
    ``purity / target_purity``. These formulas reduce or increase the rate
    without estimating how volume responds to growth.

    Parameters
    ----------
    purity : float
        Clipped observed acceptable fraction in ``[0, 1)``.
    target_purity : float
        Desired acceptable fraction in ``(0, 1]``.

    Returns
    -------
    float
        Nonnegative growth multiplier: at most one at or below the target, above one above
        the target.
    """
    return float(
        np.divide(1 - target_purity, 1 - purity)
        if purity <= target_purity
        else np.divide(purity, target_purity)
    )


def growth_rate_adaptation_volume(
    purity: float,
    target_purity: float,
    dimension: int,
    acceptable_fraction_of_increase: float,
    *,
    minimum_growth_exponent: float = 1.0,
) -> float:
    """Compute a growth multiplier from accepted-to-rejected volume ratios.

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
        Multiplicative growth-rate adjustment. A NaN or infinite a selects a
        dimension-independent fallback: rejected-fraction ratio when p <= t,
        otherwise p / t. Validation and clipping belong to the orchestrator.

    Notes
    -----
    For finite a, the policy sets ``e = d - (d - m) * a`` and returns
    ``((p * (1 - t)) / (t * (1 - p))) ** (1 / e)``.
    The ratio p / (1 - p) compares accepted and rejected volume.
    Dividing by the target ratio estimates the needed rejected-volume change
    if accepted volume stays fixed. The e-th root translates modeled volume
    change into a growth-rate change.

    For a in [0, 1], e interpolates between d and m. Little acceptable added
    volume uses the dimensional exponent. Mostly acceptable added volume uses
    an exponent closer to m. This interpolation models boundary response;
    it is a heuristic, not a geometric identity for arbitrary regions.
    The optimizer estimates a from measured sizes and sampled purity.
    Custom measures act as volume proxies. Finite samples and these model
    assumptions do not establish requirements at unsampled designs.
    """

    if not np.isfinite(acceptable_fraction_of_increase):
        return _growth_rate_adaptation_fallback(purity, target_purity)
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
        Multiplicative growth-rate adjustment. A NaN or infinite a selects the
        same dimension-independent fallback as :func:`growth_rate_adaptation_volume`.

    Notes
    -----
    For finite a, set ``e = d - (d - m) * a`` and return
    ``((1 - t) / (1 - p)) ** (1 / e)``.
    This expression omits the observed-to-target accepted-fraction ratio p / t.
    For 0 < t < p < 1 and e > 0, it increases the rate less than the volume policy.
    For 0 < p < t < 1 and e > 0, it decreases the rate less.
    The word conservative describes the growth response above the target;
    it does not certify feasibility or improve every search.

    The exponent uses the same heuristic interpolation as the volume policy.
    Measured sizes act as volume proxies, and sampled purity estimates their
    acceptance. These assumptions can affect search quality. The optimizer
    clips the resulting factor and rate without changing this policy formula.
    """

    if not np.isfinite(acceptable_fraction_of_increase):
        return _growth_rate_adaptation_fallback(purity, target_purity)
    exponent = dimension - (dimension - minimum_growth_exponent) * acceptable_fraction_of_increase
    return float(((1 - target_purity) / (1 - purity)) ** (1 / exponent))


def _adapt_growth(
    rate: float,
    purity: float,
    measure_grown: float,
    measure_previous: float,
    dimension: int,
    options: CommonSsoOptions,
) -> float:
    """Adapt a rate using prior sampled purity and measured size change.

    If full-purity adaptation is disabled and purity reaches one, return the
    previous rate immediately. Otherwise clip purity to its configured bounds,
    compute the policy factor, clip that factor, then clip the adjusted rate.
    Clipping replaces values outside an interval by its nearest endpoint.

    Let Vg be the measured grown size and Vp the preceding candidate size.
    The estimated acceptable fraction of added volume is
    ``max(Vg * clipped_purity - Vp, 0) / (Vg - Vp)``.
    Zero size increase gives unavailable evidence as NaN. The built-in policy
    then uses its dimension-independent fallback.

    This estimate treats all prior size as acceptable. It subtracts that
    assumed accepted size from the grown size's estimated accepted part.
    Custom measures serve as volume proxies. The assumption and finite sample
    estimate make growth adaptation a heuristic rather than a geometry proof.

    Parameters
    ----------
    rate : float
        Current positive growth rate.
    purity : float
        Acceptable fraction of the last sample, in ``[0, 1]``.
    measure_grown : float
        Nonnegative measure of the grown candidate.
    measure_previous : float
        Nonnegative measure of the candidate before growth.
    dimension : int
        Number of design variables.
    options : CommonSsoOptions
        Purity, factor, and rate bounds, target purity, and the adaptation policy.

    Returns
    -------
    float
        Adapted rate in ``[minimum_growth_rate, maximum_growth_rate]``, or ``rate`` unchanged
        for the full-purity bypass.

    Raises
    ------
    ValueError
        If the adaptation policy returns a factor that is not finite and nonnegative.
    """
    if purity >= 1 and options.do_not_adapt_on_full_purity:
        return rate
    clipped = float(
        np.clip(
            purity, options.minimum_purity_for_adaptation, options.maximum_purity_for_adaptation
        )
    )
    increase = measure_grown - measure_previous
    acceptable_increase = max(measure_grown * clipped - measure_previous, 0.0)
    fraction = acceptable_increase / increase if increase != 0 else np.nan
    if options.growth_adaptation is None:
        factor = growth_rate_adaptation_volume(
            clipped, options.target_accepted_fraction, dimension, fraction
        )
    else:
        factor = options.growth_adaptation(
            clipped, options.target_accepted_fraction, dimension, fraction
        )
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("growth_adaptation must return a finite nonnegative factor")
    factor = float(np.clip(factor, options.minimum_growth_factor, options.maximum_growth_factor))
    return float(np.clip(rate * factor, options.minimum_growth_rate, options.maximum_growth_rate))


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
    total_evaluations: int,
    exploration_iterations: int,
    consolidation_iterations: int,
    *,
    incomplete_trim_reason: SsoTerminationReason | None,
) -> SsoTerminationReason:
    """Classify a stop at a general limit without overriding more specific outcomes.

    ``reason`` is the reason observed when the iteration loops end.
    ``incomplete_trim_reason`` is ``WORK_LIMIT`` or ``GEOMETRY_UNAVAILABLE`` when any
    trimming search was incomplete, and ``None`` otherwise.
    An incomplete trim does not stop a run. If the run then stops at its iteration limit
    or its evaluation limit, the incomplete-trim reason replaces that limit.
    Otherwise, a run that completes its iteration schedule reports ``EVALUATION_LIMIT``
    when the next scheduled batch does not fit the remaining evaluation budget.
    Convergence, invalid samples, and work or geometry stops inside the loop keep their reason.

    An iteration or evaluation limit states only that the run used its schedule or budget.
    An incomplete-trim reason also states that a trimming search stopped before it
    finished, so a complete search could have changed the returned geometry.
    The specific reason therefore takes precedence over both general limits.
    Logical evaluation budgets admit whole scheduled batches.

    Parameters
    ----------
    reason : SsoTerminationReason
        Reason observed when the iteration loops ended.
    options : CommonSsoOptions
        Run options with the evaluation budget and the sample schedules.
    total_evaluations : int
        Nonnegative number of evaluated samples in the run.
    exploration_iterations, consolidation_iterations : int
        Completed iterations of each phase.
    incomplete_trim_reason : SsoTerminationReason | None
        ``WORK_LIMIT`` or ``GEOMETRY_UNAVAILABLE`` after an incomplete trimming search, or
        ``None``.

    Returns
    -------
    SsoTerminationReason
        The reported stopping reason.
    """
    if incomplete_trim_reason is not None and reason in (
        SsoTerminationReason.ITERATION_LIMIT,
        SsoTerminationReason.EVALUATION_LIMIT,
    ):
        return incomplete_trim_reason
    if (
        reason is not SsoTerminationReason.ITERATION_LIMIT
        or options.maximum_function_evaluations is None
    ):
        return reason
    remaining = options.maximum_function_evaluations - total_evaluations
    next_count = min(
        options.sample_count(OptimizationPhase.EXPLORATION, exploration_iterations),
        options.sample_count(OptimizationPhase.CONSOLIDATION, consolidation_iterations),
    )
    return SsoTerminationReason.EVALUATION_LIMIT if remaining < next_count else reason
