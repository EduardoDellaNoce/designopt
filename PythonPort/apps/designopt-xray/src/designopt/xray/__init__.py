"""Provide the interactive Matplotlib application for DesignOpt X-Ray sessions.

The application builds windows around the reusable solution space evaluation engine.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.xray._rendering import XRayRenderPlan, XRayRenderPolicy
from designopt.xray._view import XRayViewState
from designopt.xray.gui import XRayController, create_xray_gui, main

__all__ = [
    "XRayController",
    "XRayRenderPlan",
    "XRayRenderPolicy",
    "XRayViewState",
    "create_xray_gui",
    "main",
]
