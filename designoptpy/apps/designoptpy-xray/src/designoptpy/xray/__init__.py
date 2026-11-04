# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide the interactive Qt and Matplotlib application for DesignOptPy X-Ray sessions.

The application builds windows around the reusable solution space evaluation engine.
"""

from designoptpy.xray._rendering import XRayRenderPlan, XRayRenderPolicy
from designoptpy.xray.gui import XRayController, create_xray_gui, main

__all__ = [
    "XRayController",
    "XRayRenderPlan",
    "XRayRenderPolicy",
    "create_xray_gui",
    "main",
]
