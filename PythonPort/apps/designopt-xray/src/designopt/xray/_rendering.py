# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Set the X-Ray canvas sizes and resolutions, and validate them before drawing or export.

A raster buffer stores image pixels in memory before display or file export. The render plan
records the size of one buffer, computed exactly from the physical dimensions and the
resolution of a canvas. No panel, raster, or memory limit rejects a canvas: Matplotlib errors
and ``MemoryError`` remain.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True, slots=True)
class XRayRenderPolicy:
    """Set the canvas sizes and resolutions of the application windows and exports.

    The policy validates the panel count, the physical canvas size, and the resolution before
    drawing or exporting. Resolution is measured in dots per inch (DPI).

    Parameters
    ----------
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
        If a resolution or dimension is not a positive finite number.

    Notes
    -----
    The policy has no panel, raster, or memory limit, because a pixel estimate is not a
    measured diagnostic. The projection request already applies the
    one admission rule of X-Ray work, at most 2,000,000 total samples. A canvas that does not
    fit in memory raises the Matplotlib error or ``MemoryError``.
    """

    render_dpi: float = 100.0
    export_dpi: float = 300.0
    panel_width_inches: float = 4.2
    panel_height_inches: float = 3.6
    controls_height_inches: float = 3.2

    def __post_init__(self) -> None:
        """Reject a resolution or physical size that is not a positive finite number.

        No explicit inputs.

        The method reads render_dpi, export_dpi, panel_width_inches, panel_height_inches, and
        controls_height_inches from the new record. All must be positive finite scalars.

        Returns
        -------
        None
            No return value.
        """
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
    ) -> XRayRenderPlan:
        """Validate canvas dimensions and resolution, and record the raster size of one buffer.

        A raster buffer stores the image pixels before display or export.

        Parameters
        ----------
        panels : int
            Nonnegative count of projection panels, or one for an editor window.
        width, height : float
            Positive finite physical dimensions in inches.
        dpi : float
            Positive finite current or export resolution, in dots per inch (DPI).

        Returns
        -------
        XRayRenderPlan
            Panel count, size, resolution, and the bytes of one red, green, blue, and alpha
            (RGBA) buffer. Alpha is each pixel's opacity, from transparent to opaque.

        Raises
        ------
        ValueError
            If ``panels`` is not a nonnegative integer, or a dimension or ``dpi`` is not a
            positive finite number.
        OverflowError
            If ``width * dpi`` or ``height * dpi`` exceeds the floating-point range, so the
            pixel count has no integer value.

        Notes
        -----
        The method rounds each pixel dimension upward and uses four bytes per RGBA pixel, so one
        buffer holds ``ceil(width * dpi) * ceil(height * dpi) * 4`` bytes. This count is exact for
        the image buffer of the canvas. Matplotlib can allocate temporary copies beyond it; no limit
        reads the count.
        """
        if isinstance(panels, bool) or not isinstance(panels, int) or panels < 0:
            raise ValueError("panels must be a nonnegative integer")
        if any(not isfinite(value) or value <= 0 for value in (width, height, dpi)):
            raise ValueError("X-Ray renderer dimensions and dpi must be positive finite scalars")
        raster = ceil(width * dpi) * ceil(height * dpi) * 4
        return XRayRenderPlan(panels, width, height, dpi, raster)


@dataclass(frozen=True, slots=True)
class XRayRenderPlan:
    """Record a validated canvas size and the raster size of one pixel buffer.

    The record stores panel count, dimensions in inches, and resolution in dots per inch
    (DPI). The raster size uses four bytes per red, green, blue, and alpha (RGBA) pixel.

    Attributes
    ----------
    panels : int
        Number of projection panels or editor panels of this canvas.
    width_inches, height_inches : float
        Positive physical canvas dimensions.
    dpi : float
        Positive resolution in pixels per inch.
    raster_bytes : int
        Bytes of one RGBA pixel buffer with rounded-up pixel dimensions.

    Notes
    -----
    The plan is a diagnostic record of the canvas. It counts one controlled pixel buffer, not
    Matplotlib internals, window-system allocations, or model-function storage.
    """

    panels: int
    width_inches: float
    height_inches: float
    dpi: float
    raster_bytes: int

    def __post_init__(self) -> None:
        """Require a nonnegative panel count, a positive finite size, and positive bytes.

        The inputs are the record fields, and the method returns None. It raises ValueError
        if ``panels`` is not a nonnegative integer, a dimension or ``dpi`` is not positive and
        finite, or ``raster_bytes`` is not a positive integer.

        Returns
        -------
        None
            No return value.
        """
        if isinstance(self.panels, bool) or not isinstance(self.panels, int) or self.panels < 0:
            raise ValueError("panels must be a nonnegative integer")
        for value in (self.width_inches, self.height_inches, self.dpi):
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError("render plan dimensions and dpi must be positive finite scalars")
        if (
            isinstance(self.raster_bytes, bool)
            or not isinstance(self.raster_bytes, int)
            or self.raster_bytes <= 0
        ):
            raise ValueError("render plan raster_bytes must be a positive integer")
