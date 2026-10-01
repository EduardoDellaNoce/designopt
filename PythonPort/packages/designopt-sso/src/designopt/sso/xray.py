"""Public engine façade for Box X-Ray configuration, computation and export.

The implementation is partitioned by capability: typed policies, validated
configuration, runtime/session computation, workbook input, and export
serialization. Existing imports from :mod:`designopt.sso.xray` remain stable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from ._xray_domain import XRayDomain
from ._xray_runtime import XRayOptimizationResult, XRayProjectionResult, XRaySession
from ._xray_types import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRayResourceLimits,
    XRayWorkPlan,
)
from ._xray_workbook import (
    _theme_colors as _theme_colors,
)
from ._xray_workbook import (
    _worksheet_rows as _worksheet_rows,
)
from ._xray_workbook import (
    parse_xray_workbook,
)

__all__ = [
    "DesignParameter",
    "DesignVariable",
    "QuantityOfInterest",
    "XRayDomain",
    "XRayEvaluationCancelledError",
    "XRayOptimizationResult",
    "XRayOptimizationWorkPlan",
    "XRayProjectionResult",
    "XRayResourceLimits",
    "XRaySession",
    "XRayWorkPlan",
    "parse_xray_workbook",
]

# Preserve public repr, introspection, and pickle references across the capability split.
for _public_object in (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRayResourceLimits,
    XRaySession,
    XRayWorkPlan,
    parse_xray_workbook,
):
    _public_object.__module__ = __name__
del _public_object
