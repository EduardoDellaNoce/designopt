"""Convergence policy for component SSO.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np

from .models import Box, ComponentSsoOptions, FloatArray, OptimizationPhase


def _sampling_box_change(prior: Box, current: Box) -> FloatArray:
    """Return bound movement normalized by origin-independent interval widths."""

    if prior.dimension != current.dimension:
        raise ValueError("sampling boxes must have equal dimensions")
    local_scale = np.maximum(prior.lengths, current.lengths)
    local_scale = np.maximum(local_scale, np.finfo(np.float64).eps)
    return np.abs(current.as_array() - prior.as_array()) / local_scale[None, :]


def _component_converged(
    *,
    phase: OptimizationPhase,
    performed_trim: bool,
    prior_sampling_box: Box,
    current_sampling_box: Box,
    purity_satisfied: bool,
    options: ComponentSsoOptions,
) -> bool:
    """Return whether the active optimization phase has converged.

    Exploration convergence requires a performed trim whose origin-independent
    sampling-box movement is within tolerance. Consolidation convergence uses
    its configured purity threshold. Fixed-iteration modes suppress both
    early-stop policies.
    """
    if phase is OptimizationPhase.EXPLORATION:
        return (
            not options.fixed_exploration_iterations
            and performed_trim
            and bool(
                np.all(
                    _sampling_box_change(prior_sampling_box, current_sampling_box)
                    <= options.exploration_measure_tolerance
                )
            )
        )
    return (
        phase is OptimizationPhase.CONSOLIDATION
        and not options.fixed_consolidation_iterations
        and purity_satisfied
    )
