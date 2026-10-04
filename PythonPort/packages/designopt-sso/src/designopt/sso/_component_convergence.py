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

from ._geometry_policy import GeometryEvidence
from .models import ComponentSsoOptions, OptimizationPhase
from .regions import CandidateRegion
from .regions.geometry import geometry_change_evidence


def _component_geometry_evidence(
    prior_regions: Sequence[CandidateRegion],
    current_regions: Sequence[CandidateRegion],
    options: ComponentSsoOptions,
) -> tuple[GeometryEvidence, ...]:
    """Compare each component and preserve explicit unavailable results."""
    return tuple(
        geometry_change_evidence(prior, current, policy=options.geometry_work)
        for prior, current in zip(prior_regions, current_regions, strict=True)
    )


def _component_converged(
    *,
    phase: OptimizationPhase,
    performed_trim: bool,
    prior_regions: Sequence[CandidateRegion],
    current_regions: Sequence[CandidateRegion],
    purity: float,
    purity_satisfied: bool,
    options: ComponentSsoOptions,
    geometry_evidence: Sequence[GeometryEvidence] | None = None,
) -> bool:
    """Return whether the active optimization phase has converged.

    Exploration convergence requires successful trimming, configured purity,
    and small normalized bounded-set change. An unavailable comparison cannot
    certify exploration convergence. Consolidation convergence uses
    its configured purity threshold. Fixed-iteration modes suppress both
    early-stop policies.
    Purity is the fraction of evaluated designs labeled acceptable.
    Exploration grows candidate regions; consolidation refines them without growth.
    """
    if phase is OptimizationPhase.EXPLORATION:
        if (
            options.fixed_exploration_iterations
            or not performed_trim
            or purity < options.exploration_purity
        ):
            return False
        evidence = (
            _component_geometry_evidence(prior_regions, current_regions, options)
            if geometry_evidence is None
            else geometry_evidence
        )
        if len(evidence) != len(prior_regions) or len(evidence) != len(current_regions):
            raise ValueError("geometry_evidence must contain one comparison per component")
        return all(
            item.complete
            and item.change is not None
            and item.change <= options.exploration_geometry_tolerance
            for item in evidence
        )
    return (
        phase is OptimizationPhase.CONSOLIDATION
        and not options.fixed_consolidation_iterations
        and purity_satisfied
    )
