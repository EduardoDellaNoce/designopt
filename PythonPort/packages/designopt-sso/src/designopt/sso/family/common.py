"""Expose product-family assignment operations through one public module.

Separate modules store assignments, enumerate bounded results, filter commonality, and pack values.
Their public names remain available from :mod:`designopt.sso.family.common`.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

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
from designopt.sso.family.assignment_filtering import assignment_schemes_from_commonality
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    AssignmentVectorization,
    BellNumberResult,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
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
