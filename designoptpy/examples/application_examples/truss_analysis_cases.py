# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Analyze five planar and spatial trusses and draw their deformation, strain, and stress.

Problem: solve the linear equilibrium of five pin-jointed trusses (two planar, three
spatial) and report their displacements, support reactions, axial forces, strains, and
stresses. The first case is small enough to check by hand.

Assumptions: coordinates are in millimeters (mm) and forces in newtons (N). Every bar of
every case has the cross-section area ``A = 100 mm^2`` and Young's modulus
``E = 210000 N/mm^2`` (MPa). Displacements are then in mm, stresses in MPa, and strains are
dimensionless. A support fixes a node coordinate at zero. The later cases use their
coordinates as written with the same ``A`` and ``E``: they are illustrative calculations,
not qualified designs. In the twelve-bar spatial case, the sixth bar (between the third and
the fifth node) comes from an unverified model sketch; the lesson keeps it. The six-bar
spatial case, a tetrahedron with mixed supports, is adapted from a course example (Purdue
University CE297, Chapter 6, https://engineering.purdue.edu/~aprakas/CE297/CE297-Ch6.pdf).

Output: a call of :func:`run`, and also direct execution, prints for each case the
displacements, reactions, axial forces (tension positive), geometric strain, constitutive
strain, stress, and the equilibrium residual. After the first case, it prints the
hand-statics check beside the computed values. It records this console output in a new
``RESULTS/truss_analysis_cases/<timestamp>`` folder below the current folder and saves one
figure per case, named after the case, for example ``two-bar-planar.png``. Each figure has
three panels: the undeformed and the magnified deformed truss with its supports and loads,
the bars colored by geometric strain, and the bars colored by stress. The twelve-bar panels
use zero-based node numbers to trace each joint across the views. Then the script shows the five
figures and waits until their windows close. ``results_folder=None``, or the script option
``--no-save``, writes no file. ``show_figures=False``, or ``--no-show``, shows no window.
``keep_figures=True`` keeps the figures open after the call for interactive inspection.

Theory: the direct stiffness method assembles one axial stiffness ``E A / L`` per bar into
the equilibrium equations ``K u = f`` of the free node coordinates. The solved displacements
``u`` give the bar extensions, the axial forces, and the support reactions. The geometric
strain ``(|deformed| - |original|) / |original|`` uses the exact deformed bar lengths. The
constitutive strain ``stress / E`` is the linear small-displacement strain. Both are close
for small motion. A bar without axial force can still show a small geometric strain when its
ends move across the bar, as the zero-force bars of the twelve-bar case show. The deformation
figures magnify the displacements by ``deformation_scale`` for inspection; the scale changes
no result.

Hand check of the first case: the horizontal bar is 1000 mm long, and the inclined bar is
2000 mm long with the direction ``[-1/2, sqrt(3)/2]`` toward its support. Vertical
equilibrium of the free node gives ``sqrt(3) T2 / 2 = 1000 N``, so ``T2 = 2000 / sqrt(3) N``;
horizontal equilibrium gives ``T1 = -T2 / 2 = -1000 / sqrt(3) N``. The extension
``T L / (E A)`` of each bar then gives the free-node displacement
``[-1 / (21 sqrt(3)), -1/7] mm`` and the stresses ``[-10 / sqrt(3), 20 / sqrt(3)] MPa``.
"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.io import RunArchive
from designoptpy.truss import TrussModel, TrussResult, analyze_truss, truss_strain

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

CROSS_SECTION_AREA: Final = 100.0
"""Cross-section area of every bar, mm^2."""

YOUNGS_MODULUS: Final = 210_000.0
"""Young's modulus of every bar, N/mm^2 (MPa)."""

_T: Final = True
_F: Final = False

# Name, title, node positions (mm), fixed coordinates (True fixes), node forces (N), and bars
# (zero-based node pairs) of each case, in table order.
_CASE_DATA: Final = (
    (
        "two-bar-planar",
        "Two-bar planar truss",
        [[0.0, 0.0], [0.0, 1000.0 * math.sqrt(3.0)], [1000.0, 0.0]],
        [[_T, _T], [_T, _T], [_F, _F]],
        [[0.0, 0.0], [0.0, 0.0], [0.0, -1000.0]],
        [[0, 2], [1, 2]],
    ),
    (
        "six-bar-planar",
        "Six-bar planar truss",
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 0.5]],
        [[_T, _T], [_T, _T], [_F, _F], [_F, _F], [_F, _F]],
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, -1000.0]],
        [[0, 2], [1, 3], [1, 2], [2, 3], [2, 4], [3, 4]],
    ),
    (
        "three-bar-spatial",
        "Three-bar spatial truss",
        [[0.0, 0.0, 0.0], [0.0, 0.5, 1.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.5]],
        [[_T, _T, _T], [_T, _T, _T], [_T, _T, _T], [_F, _F, _F]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1000.0]],
        [[0, 3], [1, 3], [2, 3]],
    ),
    (
        "twelve-bar-spatial",
        "Twelve-bar spatial truss",
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.5, 0.5],
        ],
        [[_T, _T, _T]] * 3 + [[_F, _F, _F]] * 4,
        [[0.0, 0.0, 0.0]] * 6 + [[0.0, 0.0, -1000.0]],
        # The sixth bar, [2, 4], comes from an unverified model sketch.
        [
            [0, 3],
            [1, 4],
            [2, 5],
            [0, 4],
            [2, 3],
            [2, 4],
            [3, 4],
            [4, 5],
            [3, 5],
            [3, 6],
            [4, 6],
            [5, 6],
        ],
    ),
    (
        "six-bar-spatial",
        "Six-bar spatial truss",
        [[0.0, 4.8, 0.0], [-0.8, 0.0, 2.1], [2.0, 0.0, 0.0], [-0.8, 0.0, -2.1]],
        [[_F, _F, _F], [_T, _T, _T], [_F, _T, _F], [_T, _T, _F]],
        [[0.0, -2184.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
    ),
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrussCase(ImmutableArrayRecord):
    """Model and response of one truss case.

    Attributes
    ----------
    name : str
        Case name: ``"two-bar-planar"``, ``"six-bar-planar"``, ``"three-bar-spatial"``,
        ``"twelve-bar-spatial"``, or ``"six-bar-spatial"``.
    title : str
        Printed and figure title, for example ``"Two-bar planar truss"``.
    model : TrussModel
        Geometry (mm), bar properties (mm^2, MPa), loads (N), and supports.
    result : TrussResult
        Displacements (mm), reactions (N), axial forces (N, tension positive), constitutive
        strain ``stress / E``, and stress (MPa).
    geometric_strain : numpy.ndarray of shape (n_bars,)
        Engineering strain of each bar from the exact deformed length.
    """

    name: str
    title: str
    model: TrussModel
    result: TrussResult
    geometric_strain: FloatArray


def truss_cases() -> tuple[tuple[str, str, TrussModel], ...]:
    """Return the name, the title, and the model of each of the five truss cases.

    Returns
    -------
    tuple of (str, str, TrussModel)
        The cases in the order two-bar planar, six-bar planar, three-bar spatial, twelve-bar
        spatial, and six-bar spatial. Every bar has :data:`CROSS_SECTION_AREA` and
        :data:`YOUNGS_MODULUS`. The supports are a Boolean mask: True fixes a coordinate at
        zero.
    """
    return tuple(
        (
            name,
            title,
            TrussModel(
                node_positions=np.array(positions, dtype=np.float64),
                connectivity=np.array(bars, dtype=np.int64),
                cross_section_areas=np.full(len(bars), CROSS_SECTION_AREA),
                young_moduli=np.full(len(bars), YOUNGS_MODULUS),
                node_forces=np.array(forces, dtype=np.float64),
                prescribed_displacements=np.array(fixed, dtype=np.bool_),
            ),
        )
        for name, title, positions, fixed, forces, bars in _CASE_DATA
    )


def run(
    *,
    deformation_scale: float = 1000.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> tuple[TrussCase, ...]:
    """Solve the five trusses, print their responses, and draw one three-panel figure each.

    Parameters
    ----------
    deformation_scale : float, default=1000.0
        Display magnification of the displacements in the deformation panels; a finite
        nonzero number. It changes no computed result.
    results_folder : str, pathlib.Path, or None, default="RESULTS"
        Parent of a new ``<results_folder>/truss_analysis_cases/<timestamp>`` run folder.
        A relative path starts at the current folder. The run folder receives
        ``Console Output.txt``, a copy of the console output of the call, and one figure per
        case, ``<case name>.png``. None writes no file.
    show_figures : bool, default=True
        Show the five figures after the run folder closes. Without ``keep_figures``, the call
        waits until the user closes the windows, and then it closes the figures.
    keep_figures : bool, default=False
        Keep the figures open as pyplot figures after the call. With ``show_figures``, the
        windows open without waiting. Without ``show_figures``, nothing is displayed until
        the caller calls ``pyplot.show()``. With ``results_folder=None`` and both options
        False, the call draws no figure.

    Returns
    -------
    tuple of TrussCase
        One record per case, in the order of :func:`truss_cases`.

    Raises
    ------
    TypeError
        If ``deformation_scale`` is not a real number (a Boolean is rejected), or
        ``show_figures`` or ``keep_figures`` is not a Boolean.
    ValueError
        If ``deformation_scale`` is zero or not finite. These checks run before the run
        folder is created.

    Notes
    -----
    A figure that fails to draw or save is closed before the error propagates.
    """
    if isinstance(deformation_scale, (bool, np.bool_)) or not isinstance(
        deformation_scale, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            "deformation_scale must be a finite nonzero number; "
            f"received {type(deformation_scale).__name__}"
        )
    deformation_scale = float(deformation_scale)
    if not math.isfinite(deformation_scale) or deformation_scale == 0.0:
        raise ValueError(
            f"deformation_scale must be a finite nonzero number; received {deformation_scale!r}"
        )
    for name, switch in (("show_figures", show_figures), ("keep_figures", keep_figures)):
        if not isinstance(switch, bool):
            raise TypeError(f"{name} must be a Boolean; received {type(switch).__name__}")
    cases: list[TrussCase] = []
    figures: list[Figure] = []
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("truss_analysis_cases", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        print(
            f"Units: mm, N, MPa; every bar has A = {CROSS_SECTION_AREA:g} mm^2 and "
            f"E = {YOUNGS_MODULUS:g} MPa. Tension is positive.",
            flush=True,
        )
        for name, title, model in truss_cases():
            result = analyze_truss(model)
            geometric_strain = truss_strain(
                model.node_positions, result.displacements, model.connectivity
            )
            case = TrussCase(
                name=name,
                title=title,
                model=model,
                result=result,
                geometric_strain=geometric_strain,
            )
            cases.append(case)
            _print_case(case)
            if name == "two-bar-planar":
                _print_hand_check(case)
            if name == "twelve-bar-spatial":
                print(
                    "The sixth bar (nodes 2 and 4, zero-based) comes from an unverified model "
                    "sketch. Bars without axial force still show a small geometric strain, "
                    "because their ends move across the bar; their constitutive strain is zero.",
                    flush=True,
                )
        print(
            f"The deformation panels magnify the displacements {deformation_scale:g} times. "
            "The scale changes no computed result.",
            flush=True,
        )
        # The figures are drawn only when they are saved, shown, or kept.
        if archive is not None or show_figures or keep_figures:
            # Matplotlib loads only when a figure is drawn.
            import matplotlib.pyplot as plt
            from matplotlib.layout_engine import ConstrainedLayoutEngine
            from matplotlib.transforms import blended_transform_factory

            from designoptpy.core.plotting.figures import save_figure, use_exact_decimal_ticks
            from designoptpy.core.plotting.style import figure_style

            # plt.ioff() keeps an interactive session from showing a figure before the show
            # step. figure_style() gives the figures the font and sizes of the library views.
            with plt.ioff(), plt.rc_context(figure_style()):
                try:
                    for case in cases:
                        spatial = case.model.node_positions.shape[1] == 3
                        # The wide six-bar truss needs less height at equal axis scale.
                        planar_height = 5.8 if case.name == "six-bar-planar" else 7.4
                        size = (10.4, 8.9) if spatial else (8.4, planar_height)
                        figure = plt.figure(figsize=size)
                        figures.append(figure)
                        if spatial:
                            # The layout does not count 3-D axis labels; a left band keeps the z
                            # labels of the left column inside the figure.
                            engine = figure.get_layout_engine()
                            if isinstance(engine, ConstrainedLayoutEngine):
                                engine.set(rect=(0.05, 0.04, 0.95, 0.96), hspace=0.11)
                        grid = figure.add_gridspec(2, 2)
                        # Without depth sorting, 3-D panels draw in the order of zorder, as
                        # 2-D panels do. Depth sorting compares whole layers: it put all bars
                        # above the zero-force circles and hid a support triangle.
                        projection = (
                            {"projection": "3d", "computed_zorder": False} if spatial else {}
                        )
                        panels = [
                            figure.add_subplot(grid[row, column], **projection)
                            for row, column in ((0, 0), (0, 1), (1, 0))
                        ]
                        handles, labels = _draw_case(panels, case, deformation_scale)
                        # The labels of one axis share the fewest decimals that write each
                        # tick exactly: "0, 2.5, 5", not "0.0, 2.5, 5.0".
                        use_exact_decimal_ticks(figure)
                        key = figure.add_subplot(grid[1, 1])
                        key.set_axis_off()
                        # One column, so the longest entry fits the cell at the full print
                        # width. The legend holds the keys of all three panels, so it is
                        # centered in the fourth cell of the figure (x = 0.75 of the width).
                        # The key axes align with the panel above them, which a color key
                        # narrows, so their center lies left of the cell center.
                        legend = key.legend(
                            handles,
                            labels,
                            loc="center",
                            labelspacing=0.8,
                            bbox_to_anchor=(0.75, 0.5),
                            bbox_transform=blended_transform_factory(
                                figure.transFigure, key.transAxes
                            ),
                        )
                        legend.set_in_layout(False)
                        figure.suptitle(case.title)
                        if archive is not None:
                            assert archive.path is not None
                            save_figure(figure, archive.path / f"{case.name}.png")
                except BaseException:
                    for created in figures:
                        plt.close(created)
                    raise
    if figures:
        if show_figures:
            # A blocking show returns when the user closes the windows.
            plt.show(block=not keep_figures)
        if not keep_figures:
            for figure in figures:
                plt.close(figure)
    return tuple(cases)


def _print_case(case: TrussCase) -> None:
    """Print the response of one solved case and its equilibrium residual.

    The residual is the largest absolute coordinate of ``sum(reactions) + sum(loads)``.
    """
    result, model = case.result, case.model
    print("=" * 72, flush=True)
    print(f"{case.title} ({case.name})", flush=True)
    with np.printoptions(precision=6, suppress=False, linewidth=96):
        print(f"Displacements (mm), one row per node:\n{result.displacements}", flush=True)
        print(f"Reactions (N), one row per node:\n{result.reactions}", flush=True)
        print(f"Axial forces (N, tension positive): {result.axial_force}", flush=True)
        print(f"Geometric strain (-):               {case.geometric_strain}", flush=True)
        print(f"Constitutive strain stress / E (-): {result.strain}", flush=True)
        print(f"Stress (MPa):                       {result.stress}", flush=True)
    residual = result.reactions.sum(axis=0) + model.node_forces.sum(axis=0)
    print(
        f"Equilibrium: largest |sum(reactions) + sum(loads)| = {np.max(np.abs(residual)):.3g} N",
        flush=True,
    )


def _print_hand_check(case: TrussCase) -> None:
    """Print the hand statics of the solved two-bar planar case beside the computed values.

    The module docstring derives the hand values.
    """
    root3 = math.sqrt(3.0)
    hand_forces = np.array([-1000.0 / root3, 2000.0 / root3])
    hand_displacement = np.array([-1.0 / (21.0 * root3), -1.0 / 7.0])
    hand_stress = np.array([-10.0 / root3, 20.0 / root3])
    print(
        "Hand statics: sqrt(3) T2 / 2 = 1000 N gives T2 = 2000/sqrt(3) N; T1 = -T2/2.",
        flush=True,
    )
    with np.printoptions(precision=9, suppress=False):
        print(
            f"  axial forces (N):       hand {hand_forces}, computed {case.result.axial_force}",
            flush=True,
        )
        print(
            f"  free-node displacement: hand {hand_displacement}, computed "
            f"{case.result.displacements[2]} (mm)",
            flush=True,
        )
        print(
            f"  stresses (MPa):         hand {hand_stress}, computed {case.result.stress}",
            flush=True,
        )


def _draw_case(
    panels: list[Axes], case: TrussCase, deformation_scale: float
) -> tuple[list[Artist], list[str]]:
    """Draw the deformation, geometric-strain, and stress panels of one case.

    Parameters
    ----------
    panels : list of matplotlib.axes.Axes
        Three empty destination axes, two- or three-dimensional to match the case.
    case : TrussCase
        Solved case.
    deformation_scale : float
        Display magnification of the displacements in the first panel.

    Returns
    -------
    handles : list of matplotlib.artist.Artist
        Legend handles of the shared key: the two geometries, the supports, the load, and the
        line styles of tension, compression, and zero force in the response panels.
    labels : list of str
        Legend text of each handle.

    Notes
    -----
    The first panel draws the undeformed truss as the dotted grey reference and the magnified
    deformed truss as the solid result, with the supports and loads. The two response panels
    draw the undeformed truss colored by the response; a signed response uses the signed color
    scale, and compression bars are hollow. Open circles above the bars mark the zero-force bars
    in the stress panel, and the key lists "zero force" only when such a bar exists. The
    geometric strain is shown in units of 10^-6 (microstrain), so its scale needs no separate
    power of ten.
    The panels share their limits, so the three drawings have one scale.
    Three-dimensional panels use an orthographic view.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    from designoptpy.core.plotting.figures import tick_locator
    from designoptpy.core.plotting.style import NEUTRAL_COLOR, SIGNED_COLORMAP
    from designoptpy.truss.plotting import (
        ZERO_MARKER_SIZE,
        ZERO_RESPONSE_TOLERANCE,
        load_legend_key,
        member_line_key,
        plot_truss_deformation,
        plot_truss_element_response,
        plot_truss_supports_and_loads,
    )

    model = case.model
    positions, connectivity = model.node_positions, model.connectivity
    deformation, strain, stress = panels
    show_node_numbers = case.name == "twelve-bar-spatial"
    spatial = positions.shape[1] == 3
    span = np.max(np.ptp(positions, axis=0))
    # A longer shaft keeps the arrow visible even after foreshortening.
    length = (0.34 if spatial else 0.20) * span
    undeformed, deformed = plot_truss_deformation(
        deformation,
        positions,
        connectivity,
        node_displacements=case.result.displacements,
        deformation_scale=deformation_scale,
        maximum_linewidth=2.0,
        show_node_numbers=show_node_numbers,
    )
    # In 3-D, a projected bar can cross a support, so the supports lie above the bars.
    supports, _ = plot_truss_supports_and_loads(
        deformation,
        positions,
        model.prescribed_displacements,
        model.node_forces,
        connectivity=connectivity,
        load_length=length,
        load_options={"arrow_length_ratio": 0.32} if spatial else None,
        support_options={"s": 17**2, "zorder": 2.1} if show_node_numbers else {"zorder": 2.1},
    )
    deformation.set_title("Deformation")
    # The colorbar is at the right of every panel, as in DesignOptRs. A 3-D colorbar is shorter
    # than the panel, so it stays about as long as the drawn truss. It sits above center so
    # the y-axis name at the lower right, which the layout does not count, stays clear of it.
    gap = (
        {"location": "right", "shrink": 0.68, "aspect": 25, "pad": 0.14, "anchor": (0.0, 0.7)}
        if positions.shape[1] == 3
        else {}
    )
    # A thin white rim separates the joints from the hollow bars.
    joints = {"markersize": 5.0, "markeredgewidth": 0.6, "markeredgecolor": "white"}
    # The shared key names the line styles, so the panels draw no sign key of their own.
    plot_truss_element_response(
        strain,
        positions,
        connectivity,
        1e6 * case.geometric_strain,
        plot_options=joints,
        colorbar_options={"label": "geometric strain ($10^{-6}$)", **gap},
        sign_key=False,
        show_node_numbers=show_node_numbers,
    )
    strain.set_title("Geometric strain")
    # Open circles mark the zero-force bars: a small stress is also grey on the signed scale.
    plot_truss_element_response(
        stress,
        positions,
        connectivity,
        case.result.stress,
        plot_options=joints,
        colorbar_options={"label": "stress (MPa)", **gap},
        mark_zero=True,
        sign_key=False,
        show_node_numbers=show_node_numbers,
    )
    stress.set_title("Stress")

    # All panels use the same physical extent. Include both possible ends of the load
    # arrows so that a push and a pull get the same scale.
    forces = model.node_forces
    largest_force = np.max(np.linalg.norm(forces, axis=1))
    arrows = forces * (length / largest_force if largest_force > 0 else 0.0)
    points = np.vstack(
        [
            positions,
            positions + deformation_scale * case.result.displacements,
            positions - arrows,
            positions + arrows,
        ]
    )
    lower, upper = points.min(axis=0), points.max(axis=0)
    if spatial:
        # The pins and rollers need more room at the near edges of the scene box.
        shared = np.column_stack([lower - 0.12 * span, upper + 0.03 * span])
    else:
        margin = 0.12 * np.max(upper - lower)
        shared = np.column_stack([lower - margin, upper + margin])
    for axes in panels:
        axes.set_aspect("equal")
        axes.set_xlabel("x (mm)")
        axes.set_ylabel("y (mm)")
        if isinstance(axes, Axes3D):
            axes.set_zlabel("z (mm)")
            # The z axis at the left edge keeps the right side free for the colorbar.
            axes.zaxis.set_ticks_position("lower")
            axes.zaxis.set_label_position("lower")
            axes.set_proj_type("ortho")
            # At the default azimuth two compressed bars share one projected path. These
            # angles keep nodes clear of unrelated bars in both twelve-bar geometries.
            if show_node_numbers:
                axes.view_init(elev=32.0, azim=-74.0)
            elif case.name == "six-bar-spatial":
                axes.view_init(elev=25.0, azim=-53.0)
            else:
                axes.view_init(elev=30.0, azim=-75.0)
            # The rotated x and y labels move outward, clear of the tick labels. The steep y
            # axis needs more room for its labels.
            axes.xaxis.labelpad = 7
            axes.yaxis.labelpad = 13
            if case.name == "six-bar-spatial":
                axes.zaxis.labelpad = 10
            axes.set_xlim(*shared[0])
            axes.set_ylim(*shared[1])
            axes.set_zlim(*shared[2])
            axes.set_box_aspect(shared[:, 1] - shared[:, 0], zoom=1.08)
            # A short side still needs two tick labels. The physical aspect ratio
            # comes from the limits, independently of the tick interval.
            for axis, limits in zip((axes.xaxis, axes.yaxis, axes.zaxis), shared, strict=True):
                count = 2 if axis is axes.yaxis else 3
                step = float(np.diff(tick_locator(count).tick_values(*limits)[:2])[0])
                axis.set_major_locator(MultipleLocator(step))
        else:
            axes.set_xlim(*shared[0])
            axes.set_ylim(*shared[1])
            # One tick step on both axes of a drawing to scale, so the grid cells are square: the
            # round step of at most six intervals along the longer side.
            longer = shared[np.argmax(shared[:, 1] - shared[:, 0])]
            locator = tick_locator(6)
            step = float(np.diff(locator.tick_values(*longer)[:2])[0])
            axes.xaxis.set_major_locator(MultipleLocator(step))
            axes.yaxis.set_major_locator(MultipleLocator(step))
    # The shared key: the geometries and the analysis inputs of the first panel, then the line
    # styles of the response panels. The sign colors are the two ends of the signed color scale.
    handles: list[Artist] = [undeformed]
    labels = ["undeformed"]
    if deformed is not None:
        handles.append(deformed)
        labels.append(f"deformed, displacement $\\times$ {deformation_scale:g}")
    handles.extend(supports)
    labels.extend(str(support.get_label()) for support in supports)
    if np.any(model.node_forces):
        load = load_legend_key()
        if spatial:
            load.set_arrowstyle("->")
        handles.append(load)
        labels.append("applied load")
    handles.append(member_line_key(SIGNED_COLORMAP(1.0)))
    labels.append("tension")
    handles.append(member_line_key(SIGNED_COLORMAP(0.0), style="hollow"))
    labels.append("compression")
    # The zero-force entry appears only when a bar carries no force, with the circle of the
    # stress panel (ZERO_RESPONSE_TOLERANCE decides, as in that panel).
    stresses = np.abs(case.result.stress)
    if np.any(stresses <= ZERO_RESPONSE_TOLERANCE * np.max(stresses)):
        handles.append(member_line_key(SIGNED_COLORMAP(0.5)))
        labels.append("near-zero strain or stress")
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=ZERO_MARKER_SIZE,
                markerfacecolor="white",
                markeredgecolor=NEUTRAL_COLOR,
            )
        )
        labels.append("zero force (bar midpoint)")
    return handles, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Analyze five planar and spatial trusses, record the run below RESULTS in the "
            "current folder, and show the figures."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no file")
    parser.add_argument("--no-show", action="store_true", help="show no figure window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
