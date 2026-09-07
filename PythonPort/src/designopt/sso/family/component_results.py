"""Result records shared by component-family grouping strategies.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.sso.family.assignment_models import AssignmentScheme
from designopt.sso.family.search_state import SearchCache, SearchDiagnostics


@dataclass(frozen=True, slots=True)
class CliqueGroupingResult(ImmutableArrayRecord):
    """Deterministic feasible-clique cover and its search evidence.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label for every product variant.
    designs : tuple[FloatArray, ...]
        Sample-major array; rows index designs and columns follow domain order.
    bounds : tuple[tuple[FloatArray, FloatArray], ...]
        Immutable outer design bounds.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    diagnostics : SearchDiagnostics
        Per-cut or per-search diagnostics retained in execution order.
    """

    assignment: AssignmentScheme
    designs: tuple[FloatArray, ...]
    bounds: tuple[tuple[FloatArray, FloatArray], ...]
    cache: SearchCache
    diagnostics: SearchDiagnostics


@dataclass(frozen=True, slots=True)
class CommonalityValidationResult(ImmutableArrayRecord):
    """Feasible and explicitly failed partial commonality patterns.

    Attributes
    ----------
    patterns : NDArray[np.bool_]
        Canonical commonality/group-membership data.
    designs : FloatArray
        Sample-major array; rows index designs and columns follow domain order.
    lower_bounds : FloatArray
        Lower limit, scalar or aligned by variable/requirement.
    upper_bounds : FloatArray
        Upper limit, scalar or aligned by variable/requirement.
    failed_patterns : NDArray[np.bool_]
        Canonical commonality/group-membership data.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    """

    patterns: NDArray[np.bool_]
    designs: FloatArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray
    failed_patterns: NDArray[np.bool_]
    cache: SearchCache
