"""Check stopping rules for component solution-space optimization (SSO).

Exploration stops only after trimming, sufficient sample purity, and small normalized geometric
change.
Consolidation uses its configured purity threshold. Fixed-iteration settings disable early stopping.
Purity is the fraction of evaluated designs labeled acceptable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

from .models import ComponentSsoOptions, OptimizationPhase
from .regions import CandidateRegion
from .regions.geometry import geometry_change


def _component_converged(
    *,
    phase: OptimizationPhase,
    performed_trim: bool,
    prior_regions: Sequence[CandidateRegion],
    current_regions: Sequence[CandidateRegion],
    purity: float,
    purity_satisfied: bool,
    options: ComponentSsoOptions,
) -> bool:
    """Return whether the active optimization phase has converged.

    Exploration convergence requires successful trimming, configured purity,
    and small normalized bounded-set change. Consolidation convergence uses
    its configured purity threshold. Fixed-iteration modes suppress both
    early-stop policies.
    Purity is the fraction of evaluated designs labeled acceptable.
    Exploration grows candidate regions; consolidation refines them without growth.
    """
    if phase is OptimizationPhase.EXPLORATION:
        return (
            not options.fixed_exploration_iterations
            and performed_trim
            and purity >= options.exploration_purity
            and all(
                geometry_change(prior, current, policy=options.geometry_work)
                <= options.exploration_geometry_tolerance
                for prior, current in zip(prior_regions, current_regions, strict=True)
            )
        )
    return (
        phase is OptimizationPhase.CONSOLIDATION
        and not options.fixed_consolidation_iterations
        and purity_satisfied
    )
