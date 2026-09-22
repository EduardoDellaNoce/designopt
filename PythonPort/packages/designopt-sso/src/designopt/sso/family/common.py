"""Compatibility facade for product-family assignment capabilities.

Assignment records, bounded enumeration, commonality filtering, and value
vectorization live in narrowly scoped modules. Existing imports from
:mod:`designopt.sso.family.common` remain stable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from itertools import product as product

# Retain the historical module bindings for tests and callers that monkeypatch
# enumeration backends; they are compatibility hooks, not members of __all__.
import numpy as np  # noqa: F401

from designopt.core.arrays import BoolArray as BoolArray
from designopt.core.arrays import FloatArray as FloatArray
from designopt.core.arrays import IntArray as IntArray
from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_PATTERNS,
    DEFAULT_MAXIMUM_SCHEMES,
    OrderMode,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    canonicalize_assignment,
    canonicalize_assignment_with_arrays,
    compute_bell_number,
    increase_binary_cardinality,
    iter_assignment_schemes,
    iter_binary_vectors,
    iter_commonality_patterns,
    restricted_assignment_schemes,
    stirling_numbers,
)
from designopt.sso.family.assignment_enumeration import (
    _commonality_pattern_count_with_limit as _commonality_pattern_count_with_limit,
)
from designopt.sso.family.assignment_enumeration import (
    _enforce_work_limit as _enforce_work_limit,
)
from designopt.sso.family.assignment_enumeration import (
    _normalize_order_mode as _normalize_order_mode,
)
from designopt.sso.family.assignment_enumeration import (
    _restricted_assignment_schemes_single as _restricted_assignment_schemes_single,
)
from designopt.sso.family.assignment_enumeration import (
    _validate_work_limit as _validate_work_limit,
)
from designopt.sso.family.assignment_filtering import assignment_schemes_from_commonality
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    AssignmentVectorization,
    BellNumberResult,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
)
from designopt.sso.family.assignment_models import (
    _is_component_pattern_sequence as _is_component_pattern_sequence,
)
from designopt.sso.family.assignment_models import (
    _pattern_matrix as _pattern_matrix,
)
from designopt.sso.family.assignment_vectorization import (
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
)

__all__: list[str] = [
    "DEFAULT_MAXIMUM_PATTERNS",
    "DEFAULT_MAXIMUM_SCHEMES",
    "AssignmentScheme",
    "AssignmentVectorization",
    "BellNumberResult",
    "BoolArray",
    "ComponentAssignmentSchemes",
    "ComponentAssignmentVectorization",
    "FloatArray",
    "IntArray",
    "OrderMode",
    "all_assignment_schemes",
    "all_binary_vectors",
    "all_commonality_patterns",
    "assignment_schemes_from_commonality",
    "bell_number",
    "canonicalize_assignment",
    "canonicalize_assignment_with_arrays",
    "compute_bell_number",
    "increase_binary_cardinality",
    "iter_assignment_schemes",
    "iter_binary_vectors",
    "iter_commonality_patterns",
    "restricted_assignment_schemes",
    "stirling_numbers",
    "vectors_for_assignment_scheme",
    "vectors_for_assignment_schemes",
]
