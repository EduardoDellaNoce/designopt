"""Adapt growth and apply stopping and trimming limits in solution-space optimization (SSO).

Growth factors use observed sample purity and estimated acceptable added volume.
Whole scheduled evaluation batches must fit their limits. Work diagnostics distinguish complete and
incomplete trimming searches.
Specific stopping outcomes take precedence over a general evaluation-limit outcome.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial

import numpy as np

from .models import CommonSsoOptions, OptimizationPhase, SsoTerminationReason


def growth_rate_adaptation_linear(purity: float, target_purity: float) -> float:
    """Return the direct purity-to-target growth multiplier.

    Parameters
    ----------
    purity : float
        Observed acceptable fraction.
    target_purity : float
        Desired acceptable fraction.

    Returns
    -------
    float
        Ratio ``purity / target_purity``.  Validation and clipping belong to
        the optimization orchestrator.
    """

    return float(np.divide(purity, target_purity))


def _growth_rate_adaptation_fallback(purity: float, target_purity: float) -> float:
    """Return the dimension-independent adaptation used for infinite ratios."""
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
    """Compute a volume-model growth multiplier.

    Parameters
    ----------
    purity, target_purity : float
        Observed and desired acceptable fractions.
    dimension : int
        Number of design variables.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of the volume added by the last growth.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint used to interpolate the effective dimensional exponent.

    Returns
    -------
    float
        Multiplicative growth-rate adjustment.  A NaN or infinite added-volume
        fraction selects the dimension-independent fallback.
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
    """Compute the conservative rejected-volume growth multiplier.

    The conservative expression depends only on rejected volume and
    therefore does not include the observed-to-target purity ratio in its
    numerator, unlike :func:`growth_rate_adaptation_volume`.

    Parameters
    ----------
    purity, target_purity : float
        Observed and desired acceptable fractions.
    dimension : int
        Number of design variables.
    acceptable_fraction_of_increase : float
        Estimated acceptable fraction of the volume added by the last growth.
    minimum_growth_exponent : float, default=1.0
        Lower endpoint used to interpolate the effective dimensional exponent.

    Returns
    -------
    float
        Multiplicative growth-rate adjustment.  A NaN or infinite added-volume
        fraction selects the dimension-independent fallback.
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
    """Adapt and clip a growth rate according to the configured policy.

    Values below a permitted interval are replaced by its lower endpoint; values above it use the
    upper endpoint. This is clipping.
    The method clips purity, the adaptation factor, and the final growth rate to their separate
    configured intervals.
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


def _require_trimmer_budget(trimmer: Callable[..., object], maximum_passes: int | None) -> None:
    """Reject a capped supplied function or object without an explicit pass-budget parameter.

    A custom strategy must declare ``maximum_passes`` and return completed-pass
    and completion evidence. A missing parameter is a configuration error;
    Run this validation before generating or evaluating samples.
    """
    if maximum_passes is None:
        return
    try:
        parameter = inspect.signature(trimmer).parameters.get("maximum_passes")
    except (TypeError, ValueError) as error:
        raise TypeError("capped trimmer must declare maximum_passes") from error
    if parameter is None or parameter.kind not in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        raise TypeError("capped trimmer must declare maximum_passes")


def _trimming_pass_limit(trimmer: Callable[..., object], maximum_passes: int | None) -> int | None:
    """Combine configured built-in pass settings with the outer hard cap by minimum."""
    if maximum_passes is None:
        return None
    current = trimmer
    limit = maximum_passes
    while isinstance(current, partial):
        bound = current.keywords.get("maximum_passes")
        if bound is not None:
            if isinstance(bound, bool) or not isinstance(bound, int) or bound < 1:
                raise ValueError("bound maximum_passes must be a positive integer")
            limit = min(limit, bound)
        current = current.func
    return limit


def _validate_trimming_work(result: object, maximum_passes: int | None) -> None:
    """Require valid completed-work evidence from a budgeted strategy."""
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
) -> SsoTerminationReason:
    """Classify budget exhaustion without overriding more specific outcomes.

    Convergence, invalid samples, and incomplete work keep their observed
    precedence. Logical evaluation budgets admit whole scheduled batches.
    """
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
