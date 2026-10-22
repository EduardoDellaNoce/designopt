"""Check X-Ray canvas and export size before allocating raster buffers.

A raster buffer stores image pixels in memory before display or file export. Estimate its size
from the physical dimensions and the resolution of each canvas. Apply these limits separately
from the numeric engine limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True, slots=True)
class XRayRenderPolicy:
    """Limit projection panels and estimated raster memory for the application.

    Check the panel count and physical canvas size before drawing or exporting. Resolution is
    measured in dots per inch (DPI). Raster memory stores image pixels. Pixel estimates
    include temporary rendering copies.

    Parameters
    ----------
    maximum_panels : int, default=64
        Positive maximum projection-panel count in one window. Select fewer domain pairs when
        the grid exceeds this bound.
    maximum_raster_bytes : int, default=268_435_456
        Positive limit of the peak raster-buffer estimate (256 MiB). The domain memory limit
        also applies.
    render_dpi : float, default=100.0
        Positive finite resolution of new canvases, in pixels per inch.
    export_dpi : float, default=300.0
        Positive finite resolution of exported Portable Network Graphics (PNG) images, in
        pixels per inch.
    panel_width_inches : float, default=4.2
        Positive finite width of one projection panel in the main window.
    panel_height_inches : float, default=3.6
        Positive finite height of one projection panel in the main window.
    controls_height_inches : float, default=3.2
        Positive finite height of the control area below the projection panels.

    Raises
    ------
    ValueError
        If a panel or byte limit is not a positive integer, or a resolution or dimension is
        not a positive finite number.

    Notes
    -----
    Estimates cover red, green, blue, and alpha (RGBA) pixel buffers and conservative rendering
    copies. Alpha is each pixel's opacity, from transparent to opaque. Internal rendering code,
    desktop windows, and configured-function allocations are excluded.
    """

    maximum_panels: int = 64
    maximum_raster_bytes: int = 256 * 1024 * 1024
    render_dpi: float = 100.0
    export_dpi: float = 300.0
    panel_width_inches: float = 4.2
    panel_height_inches: float = 3.6
    controls_height_inches: float = 3.2

    def __post_init__(self) -> None:
        """Reject invalid physical size, resolution and resource controls."""
        for name in ("maximum_panels", "maximum_raster_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "render_dpi",
            "export_dpi",
            "panel_width_inches",
            "panel_height_inches",
            "controls_height_inches",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite scalar")

    def plan(
        self,
        panels: int,
        width: float,
        height: float,
        *,
        dpi: float,
        memory_limit: int,
        current_raster_bytes: int = 0,
    ) -> XRayRenderPlan:
        """Check canvas dimensions and estimated peak memory before drawing or export.

        A raster buffer stores the image pixels before display or export.

        Parameters
        ----------
        panels : int
            Nonnegative count of projection panels, or one for an editor window.
        width, height : float
            Positive finite physical dimensions in inches.
        dpi : float
            Positive finite current or export resolution, in dots per inch (DPI).
        memory_limit : int
            Positive domain memory limit in bytes, applied together with the policy limit.
        current_raster_bytes : int, default=0
            Nonnegative bytes of an existing canvas that coexists with an export buffer.

        Returns
        -------
        XRayRenderPlan
            Accepted red, green, blue, and alpha (RGBA) buffer size and peak memory estimate.

        Raises
        ------
        ValueError
            If an argument is outside its domain, the panel count exceeds ``maximum_panels``,
            or the peak estimate exceeds ``min(maximum_raster_bytes, memory_limit)``.
        OverflowError
            If ``width * dpi`` or ``height * dpi`` exceeds the floating-point range, so the
            pixel count has no integer value.

        Notes
        -----
        Round each pixel dimension upward and use four bytes per RGBA pixel, so one buffer
        holds ``ceil(width * dpi) * ceil(height * dpi) * 4`` bytes. The peak estimate is three
        such buffers plus ``current_raster_bytes``. The two extra buffers are a conservative
        allowance for temporary rendering copies.
        """
        if isinstance(panels, bool) or not isinstance(panels, int) or panels < 0:
            raise ValueError("panels must be a nonnegative integer")
        if isinstance(memory_limit, bool) or not isinstance(memory_limit, int) or memory_limit < 1:
            raise ValueError("memory_limit must be a positive integer")
        if (
            isinstance(current_raster_bytes, bool)
            or not isinstance(current_raster_bytes, int)
            or current_raster_bytes < 0
        ):
            raise ValueError("current_raster_bytes must be a nonnegative integer")
        if panels > self.maximum_panels:
            raise ValueError("X-Ray renderer panel limit exceeded; select fewer projection pairs")
        if any(not isfinite(value) or value <= 0 for value in (width, height, dpi)):
            raise ValueError("X-Ray renderer dimensions and dpi must be positive finite scalars")
        raster = ceil(width * dpi) * ceil(height * dpi) * 4
        peak = current_raster_bytes + 3 * raster
        if peak > min(self.maximum_raster_bytes, memory_limit):
            raise ValueError("X-Ray renderer raster allocation exceeds the configured memory limit")
        return XRayRenderPlan(panels, width, height, dpi, raster, peak)


@dataclass(frozen=True, slots=True)
class XRayRenderPlan:
    """Record an accepted canvas size and its estimated raster memory.

    Store panel count, dimensions in inches, and resolution in dots per inch (DPI). The raster
    size uses four bytes per red, green, blue, and alpha (RGBA) pixel. The peak estimate also
    includes temporary raster copies.

    Attributes
    ----------
    panels : int
        Number of projection panels or editor panels admitted for this canvas.
    width_inches, height_inches : float
        Positive physical canvas dimensions.
    dpi : float
        Positive resolution in pixels per inch.
    raster_bytes : int
        Estimated bytes for one rounded-up RGBA pixel buffer.
    memory_estimate_bytes : int
        Estimated peak bytes including temporary buffers and an existing canvas, when supplied.

    Notes
    -----
    The policy calculates this estimate before drawing. It bounds controlled pixel buffers, not
    all Matplotlib internals, window-system allocations, or model-function storage.
    """

    panels: int
    width_inches: float
    height_inches: float
    dpi: float
    raster_bytes: int
    memory_estimate_bytes: int

    def __post_init__(self) -> None:
        """Require nonnegative panel counts and consistent positive raster evidence.

        The inputs are the record fields. Return None. Raise ValueError if ``panels`` is not
        a nonnegative integer, a dimension or ``dpi`` is not positive and finite, a byte count
        is not a positive integer, or ``memory_estimate_bytes`` is below ``raster_bytes``.
        """
        if isinstance(self.panels, bool) or not isinstance(self.panels, int) or self.panels < 0:
            raise ValueError("panels must be a nonnegative integer")
        for value in (self.width_inches, self.height_inches, self.dpi):
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError("render plan dimensions and dpi must be positive finite scalars")
        for value in (self.raster_bytes, self.memory_estimate_bytes):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("render plan byte counts must be positive integers")
        if self.memory_estimate_bytes < self.raster_bytes:
            raise ValueError("render plan memory estimate must cover the raster")
