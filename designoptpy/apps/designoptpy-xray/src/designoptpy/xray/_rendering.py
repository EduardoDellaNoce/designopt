# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Canvas sizes and resolutions of the X-Ray window and its exports.

The :mod:`designoptpy.xray` package docstring defines the raster buffer and explains why no
limit rejects a canvas.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

from designoptpy.core.plotting.style import SHAPE_RATIOS, raster_dpi


def export_shape_size(width: float, height: float) -> tuple[float, float]:
    """Return the smallest size of a figure shape that holds a ``width`` by ``height`` picture.

    The figure shapes are the side ratios of
    :data:`designoptpy.core.plotting.style.SHAPE_RATIOS`: 2:1, golden, sqrt(2), and 1:1, in
    landscape or portrait. An export grows its natural size to the result, so every saved image
    has one of these shapes.

    Parameters
    ----------
    width, height : float
        Natural size, in any unit. Positive and finite.

    Returns
    -------
    tuple of (float, float)
        Width and height, each at least the given one, with the smallest area of all shapes.
    """
    sizes = [
        (max(width, height * ratio), max(height, width / ratio)) for ratio in SHAPE_RATIOS.values()
    ]
    return min(sizes, key=lambda size: size[0] * size[1])


@dataclass(frozen=True, slots=True)
class XRayRenderPolicy:
    """Canvas sizes and resolutions of the application window and its exports.

    A canvas that does not fit in memory raises the Matplotlib error or ``MemoryError``; no option
    limits the canvas size.

    Parameters
    ----------
    render_dpi : float, default=100.0
        Resolution of new canvases, in dots per inch (DPI). Positive and finite.
    export_dpi : float or None, default=None
        Resolution of exported Portable Network Graphics (PNG) images, in DPI. Positive and
        finite; an export uses it exactly. None selects
        :func:`designoptpy.core.plotting.style.raster_dpi` of the combined export
        ``projections.png``, as for the other DesignOptPy figures; see
        :meth:`export_resolution`.
    panel_inches : float, default=3.2
        Width and height of one square projection tile on the canvas of a hidden window, in
        inches. Positive and finite. A shown window sizes its canvas from the available space,
        and its tiles stay square.

    Raises
    ------
    ValueError
        If a resolution or a size is not a positive finite number.
    """

    render_dpi: float = 100.0
    export_dpi: float | None = None
    panel_inches: float = 3.2

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        for name in ("render_dpi", "export_dpi", "panel_inches"):
            value = getattr(self, name)
            if name == "export_dpi" and value is None:
                continue
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite scalar")

    def export_resolution(self, width: float, height: float) -> float:
        """Return the resolution of an export whose combined figure has this size.

        Parameters
        ----------
        width, height : float
            Size of the combined export figure in inches. Positive and finite.

        Returns
        -------
        float
            ``export_dpi``, or the default raster resolution of the size when it is None.

        Raises
        ------
        ValueError
            If ``export_dpi`` is None and a size is not positive and finite.
        """
        if self.export_dpi is None:
            return float(raster_dpi(width, height))
        return self.export_dpi

    def plan(
        self,
        panels: int,
        width: float,
        height: float,
        *,
        dpi: float,
    ) -> XRayRenderPlan:
        """Validate a canvas size and a resolution, and record the size of its raster buffer.

        Parameters
        ----------
        panels : int
            Number of projection panels, at least 0, or 1 for an editor window.
        width, height : float
            Physical canvas size in inches. Positive and finite.
        dpi : float
            Display or export resolution in DPI. Positive and finite.

        Returns
        -------
        XRayRenderPlan
            Validated size, resolution, and raster bytes.

        Raises
        ------
        ValueError
            If ``panels`` is not a nonnegative integer, or a size or ``dpi`` is not a positive
            finite number.
        OverflowError
            If ``width * dpi`` or ``height * dpi`` exceeds the floating-point range.
        """
        if isinstance(panels, bool) or not isinstance(panels, int) or panels < 0:
            raise ValueError("panels must be a nonnegative integer")
        if any(not isfinite(value) or value <= 0 for value in (width, height, dpi)):
            raise ValueError("X-Ray renderer dimensions and dpi must be positive finite scalars")
        raster = ceil(width * dpi) * ceil(height * dpi) * 4
        return XRayRenderPlan(panels, width, height, dpi, raster)


@dataclass(frozen=True, slots=True)
class XRayRenderPlan:
    """Validated canvas size and the size of its raster buffer.

    Attributes
    ----------
    panels : int
        Number of projection panels or editor panels of the canvas, at least 0.
    width_inches, height_inches : float
        Physical canvas size in inches. Positive and finite.
    dpi : float
        Resolution in DPI. Positive and finite.
    raster_bytes : int
        Bytes of one red, green, blue, and alpha (RGBA) buffer, four bytes per pixel:
        ``ceil(width_inches * dpi) * ceil(height_inches * dpi) * 4``. This is the buffer of the
        canvas only, not the further copies of Matplotlib or the window system.

    Raises
    ------
    ValueError
        If ``panels`` is not a nonnegative integer, a size or ``dpi`` is not a positive finite
        number, or ``raster_bytes`` is not a positive integer.
    """

    panels: int
    width_inches: float
    height_inches: float
    dpi: float
    raster_bytes: int

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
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
