# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Expose Box X-Ray configuration, computation, and export through one public module.

Separate modules validate configuration, maintain runtime sessions, read workbooks, and convert
retained results into file formats.
This module re-exports their public names. Each object keeps the module name of its owning
implementation module, so ``inspect`` can read its source.
"""

from ._xray_data import XRaySampleData
from ._xray_domain import XRayDomain
from ._xray_runtime import (
    XRayOptimizationResult,
    XRayProjectionResult,
    XRayRelabelRecord,
    XRayReuseSource,
    XRaySession,
)
from ._xray_stored import XRayStoredBoxResult
from ._xray_types import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    SourceWorkbook,
    XRayEvaluationCancelledError,
    XRayOptimizationWorkPlan,
    XRayResourceLimits,
    XRayWorkPlan,
)
from ._xray_workbook import parse_xray_workbook

__all__ = [
    "DesignParameter",
    "DesignVariable",
    "QuantityOfInterest",
    "SourceWorkbook",
    "XRayDomain",
    "XRayEvaluationCancelledError",
    "XRayOptimizationResult",
    "XRayOptimizationWorkPlan",
    "XRayProjectionResult",
    "XRayRelabelRecord",
    "XRayResourceLimits",
    "XRayReuseSource",
    "XRaySampleData",
    "XRaySession",
    "XRayStoredBoxResult",
    "XRayWorkPlan",
    "parse_xray_workbook",
]
