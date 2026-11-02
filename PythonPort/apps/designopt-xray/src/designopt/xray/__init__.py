# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide the interactive Qt and Matplotlib application for DesignOpt X-Ray sessions.

The application builds windows around the reusable solution space evaluation engine.
"""

from designopt.xray._rendering import XRayRenderPlan, XRayRenderPolicy
from designopt.xray.gui import XRayController, create_xray_gui, main

__all__ = [
    "XRayController",
    "XRayRenderPlan",
    "XRayRenderPolicy",
    "create_xray_gui",
    "main",
]
