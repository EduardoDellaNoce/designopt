# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Box X-Ray: an interactive Qt and Matplotlib window for a solution box.

The window draws the two-variable projections of :mod:`designoptpy.sso.xray`, which holds the
numeric engine and explains the solution box and the projections. The markers show which
requirement fails where. The user can move the box bounds, optimize the box, inspect single
samples, and save the figures with the numeric evidence.

Run ``designoptpy-xray WORKBOOK`` or ``python -m designoptpy.xray WORKBOOK`` to open a
workbook; :func:`main` documents the options. :func:`create_xray_gui` opens the window from
Python.

:class:`XRayRenderPolicy` sets the canvas sizes and resolutions of the window and its exports.
Resolution is measured in dots per inch (DPI). For each canvas, the policy makes an
:class:`XRayRenderPlan`. The plan records the size of the raster buffer: the pixels of one
canvas in memory before display or file export. No panel, raster, or memory limit rejects a
canvas. The raster size is not a measured memory use, because Matplotlib and the window system
allocate further copies. The projection request already applies the one admission rule of X-Ray
work, a limit on the total sample count (see
:meth:`designoptpy.sso.xray.XRayDomain.plan_workload`).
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
