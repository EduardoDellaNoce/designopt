# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate two-link cantilever beams and check them against the closed-form deflection.

Problem. Two links of 300 mm form one cantilever beam, for example the arm of a robot. Link 0
is clamped at the wall; link 1 continues to the free tip. A 50 N force acts downward at the
tip. Both links are aluminium: Young's modulus 70e3 MPa and density 2.7e-9 t/mm^3. The units
are millimetres (mm), newtons (N), megapascals (MPa = N/mm^2), and metric tonnes (t)::

             link 0 (at the wall)        link 1 (at the tip)        |
      |o---------------------------o---------------------------o    v F
      clamp                    interface                     tip

Two models choose the cross-sections of the links:

- :func:`two_link_ibeams`: two I-beams, design columns ``[w0, W0, w1, W1]`` (web thickness
  and flange width of each link);
- :func:`two_link_ibeam_and_tube`: an I-beam at the wall and a tube at the tip, design columns
  ``[w0, W0, r1, R1]`` (inner and outer radius of the tube).

Each model returns the tip displacement (mm, positive downward) and the total mass (t) as
performance, and one physical feasibility deficit per link. A deficit at or below zero means
that the section is physically feasible: the web is not wider than the flange, or the inner
radius is smaller than the outer radius. ``+inf`` marks an impossible section, such as a zero
web thickness, and a skipped row.

Method. Each link is one Euler-Bernoulli beam element: a cubic beam element with a
displacement and a rotation at each end. The two element matrices share the interface
coordinates. The clamp removes the wall coordinates, and one linear solve gives the tip
displacement. Cubic beam elements are exact for loads at the nodes, so the solve equals the
closed-form cantilever deflection ``F*L**3/(3*E) * (7/I0 + 1/I1)``. :func:`run` prints both.

Assumptions. Euler-Bernoulli theory neglects transverse shear deformation and assumes small
elastic bending. The clamp fixes the displacement and the rotation at the wall. The links do
not buckle, and their own weight is not a load.

Output. :func:`run` evaluates five reference designs of each model with the default
``skip_infeasible=True``. It prints the designs, the deficits, the responses, and the
closed-form displacement of each solved row. Then it evaluates the rows with possible sections
with ``skip_infeasible=False`` and prints the rows that the default skips. It prints the
elapsed time last.

By default, :func:`run` records a new ``RESULTS/two_link_beams/<timestamp>`` run folder below
the current folder. It holds ``Console Output.txt`` and ``Results.json``, the settings and the
responses of the run. Direct execution calls :func:`run` with this default. To write no file,
call ``run(results_folder=None)`` or run the script with ``--no-save``. The example draws no
figure. For experiments, call the two model functions with your own design rows.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, as_samples
from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.mapping import MappingResult

#: Length of each link, in millimetres.
LINK_LENGTH: Final[float] = 300.0
#: Young's modulus of both links, in megapascals (N/mm^2); aluminium.
YOUNG_MODULUS: Final[float] = 70e3
#: Density of both links, in metric tonnes per cubic millimetre; aluminium.
DENSITY: Final[float] = 2.7e-9
#: Height ``H`` of the I-beam section, in millimetres.
BEAM_HEIGHT: Final[float] = 40.0
#: Thickness of each I-beam flange, in millimetres.
FLANGE_THICKNESS: Final[float] = 3.0
#: Downward force at the tip, in newtons.
TIP_FORCE: Final[float] = 50.0
#: Names of the two performance columns: tip displacement (mm) and total mass (t).
TWO_LINK_PERFORMANCE_NAMES: Final[tuple[str, ...]] = ("tip_displacement", "mass")

#: Reference designs ``[w0, W0, w1, W1]`` of :func:`two_link_ibeams`, in millimetres: two
#: ordinary rows, two rectangles (web as wide as the flange), a web wider than its flange
#: (physically infeasible), and a zero web thickness (impossible).
REFERENCE_IBEAM_DESIGNS: Final[tuple[tuple[float, float, float, float], ...]] = (
    (2.0, 10.0, 2.0, 10.0),
    (3.0, 20.0, 2.0, 15.0),
    (10.0, 10.0, 5.0, 5.0),
    (12.0, 10.0, 2.0, 10.0),
    (0.0, 10.0, 2.0, 10.0),
)
#: Reference designs ``[w0, W0, r1, R1]`` of :func:`two_link_ibeam_and_tube`, in millimetres:
#: a tube, a solid circle, a tube without wall area (impossible), a web wider than its flange
#: (physically infeasible), and a negative inner radius (impossible).
REFERENCE_IBEAM_AND_TUBE_DESIGNS: Final[tuple[tuple[float, float, float, float], ...]] = (
    (2.0, 10.0, 5.0, 8.0),
    (3.0, 20.0, 0.0, 6.0),
    (2.0, 10.0, 8.0, 8.0),
    (12.0, 10.0, 5.0, 8.0),
    (2.0, 10.0, -1.0, 8.0),
)


def two_link_ibeams(designs: ArrayLike, *, skip_infeasible: bool = True) -> MappingResult:
    """Return the tip displacement and the mass of two-link cantilevers made of two I-beams.

    Each link has the I-beam section below, with the fixed height ``H = 40`` mm and the fixed
    flange thickness ``t = 3`` mm, so the web height is ``h = H - 2*t = 34`` mm::

                  <------- flange width W ------->
                ^ +------------------------------+ ^
                | |            flange            | | flange thickness t
                | +------------------------------+ v
                |   ^           |   |
      height H  |   | web       | w |<- web thickness w
                |   | height h  |   |
                |   v           |   |
                | +------------------------------+
                | |            flange            |
                v +------------------------------+

    Parameters
    ----------
    designs : array_like of shape (n_samples, 4)
        Finite real rows ``[w0, W0, w1, W1]`` in millimetres: web thickness and flange width of
        link 0 (at the wall), then of link 1 (at the tip). An empty ``(0, 4)`` batch is
        allowed.
    skip_infeasible : bool, default=True
        True solves only the rows whose two deficits are at or below zero; the other rows get
        ``+inf`` in both performance columns. False solves every row, also a row with a web
        wider than its flange, and raises when a row has an impossible dimension.

    Returns
    -------
    MappingResult
        ``performance`` of shape (n_samples, 2): tip displacement in millimetres (positive
        downward, along the force) and total mass in tonnes, ``+inf`` for a skipped row.
        ``physical_feasibility`` of shape (n_samples, 2): the deficit ``w - W`` of link 0 and
        of link 1, ``+inf`` when ``w <= 0`` or ``W <= 0``. ``metadata`` is
        :data:`TWO_LINK_PERFORMANCE_NAMES`.

    Raises
    ------
    TypeError
        If ``skip_infeasible`` is not a ``bool``.
    ValueError
        If ``designs`` is not a finite real matrix with four columns, or if
        ``skip_infeasible`` is False and a row has a dimension at or below zero.

    Notes
    -----
    Section of one link: second moment of area ``I = (H**3 * W - h**3 * (W - w)) / 12`` and
    area ``2*W*t + h*w``. A web as wide as the flange (``w == W``) is a solid rectangle with
    deficit 0, which is physically feasible. A wider web is physically infeasible, but the
    formula stays positive, ``I = (W*(H**3 - h**3) + h**3*w) / 12``, so ``skip_infeasible=False``
    can evaluate it. A zero or negative dimension has no stiffness, so such a row is never
    solved.

    The tip displacement comes from the assembled Euler-Bernoulli beam elements (see the
    module docstring) and equals ``F*L**3/(3*E) * (7/I0 + 1/I1)``. The mass is
    ``rho * L * (A0 + A1)``. Supported domain: positive millimetre dimensions of ordinary size;
    the stiffness matrix is symmetric positive definite for positive second moments.
    """
    samples = _design_matrix(designs, skip_infeasible)
    web_0, flange_0, web_1, flange_1 = samples.T
    deficits = np.column_stack((_ibeam_deficit(web_0, flange_0), _ibeam_deficit(web_1, flange_1)))
    solved = _rows_to_solve(deficits, skip_infeasible, "beam dimensions must be positive")
    area_0, inertia_0 = _ibeam_section(web_0[solved], flange_0[solved])
    area_1, inertia_1 = _ibeam_section(web_1[solved], flange_1[solved])
    return _two_link_result(deficits, solved, area_0 + area_1, inertia_0, inertia_1)


def two_link_ibeam_and_tube(designs: ArrayLike, *, skip_infeasible: bool = True) -> MappingResult:
    """Return the tip displacement and the mass of two-link cantilevers: an I-beam, then a tube.

    Link 0 (at the wall) has the I-beam section of :func:`two_link_ibeams`. Link 1 (at the tip)
    is a tube, a circular hollow section with inner radius ``r`` and outer radius ``R``. A
    tube with ``r == 0`` is a solid circle.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 4)
        Finite real rows ``[w0, W0, r1, R1]`` in millimetres: web thickness and flange width of
        the I-beam, then inner and outer radius of the tube. An empty ``(0, 4)`` batch is
        allowed.
    skip_infeasible : bool, default=True
        True solves only the rows whose two deficits are at or below zero; the other rows get
        ``+inf`` in both performance columns. False solves every row, also a row with a web
        wider than its flange, and raises when a row has an impossible section.

    Returns
    -------
    MappingResult
        ``performance`` of shape (n_samples, 2): tip displacement in millimetres (positive
        downward) and total mass in tonnes, ``+inf`` for a skipped row.
        ``physical_feasibility`` of shape (n_samples, 2): the I-beam deficit ``w - W``
        (``+inf`` when ``w <= 0`` or ``W <= 0``) and the tube deficit ``r - R`` (``+inf`` when
        ``r < 0`` or ``R <= r``, a tube without wall area). ``metadata`` is
        :data:`TWO_LINK_PERFORMANCE_NAMES`.

    Raises
    ------
    TypeError
        If ``skip_infeasible`` is not a ``bool``.
    ValueError
        If ``designs`` is not a finite real matrix with four columns, or if
        ``skip_infeasible`` is False and a row has an impossible I-beam dimension or a tube
        without wall area.

    Notes
    -----
    Tube section: second moment of area ``I = pi/4 * (R**4 - r**4)`` and area
    ``pi * (R**2 - r**2)``. The deficit ``r - R`` is negative for every tube with wall area,
    so only an impossible tube gives a positive (``+inf``) tube deficit. The solve, the
    closed-form check, the assumptions, and the domain are those of :func:`two_link_ibeams`.
    """
    samples = _design_matrix(designs, skip_infeasible)
    web_0, flange_0, inner_1, outer_1 = samples.T
    deficits = np.column_stack((_ibeam_deficit(web_0, flange_0), _tube_deficit(inner_1, outer_1)))
    solved = _rows_to_solve(
        deficits, skip_infeasible, "sections must have positive dimensions and circular wall area"
    )
    area_0, inertia_0 = _ibeam_section(web_0[solved], flange_0[solved])
    area_1, inertia_1 = _tube_section(inner_1[solved], outer_1[solved])
    return _two_link_result(deficits, solved, area_0 + area_1, inertia_0, inertia_1)


def _design_matrix(designs: ArrayLike, skip_infeasible: bool) -> FloatArray:
    """Validate the option and the design rows of a two-link model.

    Parameters
    ----------
    designs : array_like
        Candidate design rows.
    skip_infeasible : bool
        Candidate option value.

    Returns
    -------
    FloatArray
        Finite ``float64`` matrix of shape (n_samples, 4).

    Raises
    ------
    TypeError
        If ``skip_infeasible`` is not a ``bool``.
    ValueError
        If ``designs`` is not a finite real matrix with four columns.
    """
    if not isinstance(skip_infeasible, bool):
        raise TypeError("skip_infeasible must be a bool")
    samples = as_samples(designs, name="designs")
    if samples.shape[1] != 4:
        raise ValueError("designs must contain four finite real dimensions per row")
    return samples


def _ibeam_deficit(web: FloatArray, flange: FloatArray) -> FloatArray:
    """Return the physical feasibility deficit of I-beam sections.

    Parameters
    ----------
    web, flange : FloatArray
        Web thickness and flange width in millimetres, shape (n_samples,).

    Returns
    -------
    FloatArray
        ``web - flange`` (at or below zero: the web is not wider than the flange), or ``+inf``
        where a dimension is at or below zero.
    """
    possible = (web > 0.0) & (flange > 0.0)
    return np.where(possible, web - flange, np.inf)


def _tube_deficit(inner: FloatArray, outer: FloatArray) -> FloatArray:
    """Return the physical feasibility deficit of tube sections.

    Parameters
    ----------
    inner, outer : FloatArray
        Inner and outer radius in millimetres, shape (n_samples,).

    Returns
    -------
    FloatArray
        ``inner - outer`` (below zero for a tube with wall area), or ``+inf`` where the inner
        radius is negative or the tube has no wall area (``outer <= inner``).
    """
    possible = (inner >= 0.0) & (outer > inner)
    return np.where(possible, inner - outer, np.inf)


def _rows_to_solve(deficits: FloatArray, skip_infeasible: bool, message: str) -> BoolArray:
    """Select the rows to solve and reject impossible sections without skipping.

    Parameters
    ----------
    deficits : FloatArray
        Physical feasibility deficits of shape (n_samples, 2), ``+inf`` for an impossible
        section.
    skip_infeasible : bool
        Whether to solve only the rows whose deficits are at or below zero.
    message : str
        Error message for an impossible section when ``skip_infeasible`` is False.

    Returns
    -------
    BoolArray
        Rows to solve, shape (n_samples,).

    Raises
    ------
    ValueError
        If ``skip_infeasible`` is False and a row has an impossible section. The check covers
        the whole batch before any solve.
    """
    if skip_infeasible:
        return np.asarray(np.all(deficits <= 0.0, axis=1), dtype=np.bool_)
    if np.any(np.isinf(deficits)):
        raise ValueError(message)
    return np.ones(deficits.shape[0], dtype=np.bool_)


def _ibeam_section(web: FloatArray, flange: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the area and the second moment of area of I-beam sections.

    Parameters
    ----------
    web, flange : FloatArray
        Positive web thickness and flange width in millimetres, shape (n,).

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Area ``2*W*t + h*w`` in mm^2 and second moment of area
        ``(H**3 * W - h**3 * (W - w)) / 12`` in mm^4 about the bending axis, each shape (n,).
    """
    web_height = BEAM_HEIGHT - 2.0 * FLANGE_THICKNESS
    area = 2.0 * flange * FLANGE_THICKNESS + web_height * web
    inertia = (BEAM_HEIGHT**3 * flange - web_height**3 * (flange - web)) / 12.0
    return area, inertia


def _tube_section(inner: FloatArray, outer: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the area and the second moment of area of tube sections.

    Parameters
    ----------
    inner, outer : FloatArray
        Inner radius at or above zero and larger outer radius in millimetres, shape (n,).

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Area ``pi * (R**2 - r**2)`` in mm^2 and second moment of area
        ``pi/4 * (R**4 - r**4)`` in mm^4, each shape (n,).
    """
    area = np.pi * (outer**2 - inner**2)
    inertia = np.pi / 4.0 * (outer**4 - inner**4)
    return area, inertia


def _element_stiffness(inertia: FloatArray) -> FloatArray:
    """Return the Euler-Bernoulli stiffness matrices of beam elements of one link length.

    Parameters
    ----------
    inertia : FloatArray
        Positive second moments of area in mm^4, shape (n,).

    Returns
    -------
    FloatArray
        Element matrices of shape (n, 4, 4) in N/mm, N, and N*mm on the coordinates
        (displacement, rotation) of the two element ends:
        ``E*I/L**3 * [[12, 6L, -12, 6L], [6L, 4L**2, -6L, 2L**2], [-12, -6L, 12, -6L],
        [6L, 2L**2, -6L, 4L**2]]``.

    Notes
    -----
    The matrix follows from cubic (Hermite) shape functions of the deflection, which are the
    exact deflection shapes of a beam element loaded only at its ends.
    """
    length = LINK_LENGTH
    pattern = np.array(
        [
            [12.0, 6.0 * length, -12.0, 6.0 * length],
            [6.0 * length, 4.0 * length**2, -6.0 * length, 2.0 * length**2],
            [-12.0, -6.0 * length, 12.0, -6.0 * length],
            [6.0 * length, 2.0 * length**2, -6.0 * length, 4.0 * length**2],
        ]
    )
    scale = YOUNG_MODULUS * inertia / length**3
    return np.asarray(scale[:, None, None] * pattern, dtype=np.float64)


def _tip_displacement(inertia_0: FloatArray, inertia_1: FloatArray) -> FloatArray:
    """Assemble the two links, clamp the wall end, and solve for the tip displacement.

    Parameters
    ----------
    inertia_0, inertia_1 : FloatArray
        Positive second moments of area of link 0 (at the wall) and link 1 (at the tip) in
        mm^4, shape (n,).

    Returns
    -------
    FloatArray
        Tip displacement in millimetres, positive downward, shape (n,). An empty input gives
        an empty result without a solve.

    Notes
    -----
    The global coordinates are (displacement, rotation) at the clamp (0, 1), at the interface
    (2, 3), and at the tip (4, 5). Link 0 adds its element matrix on coordinates 0 to 3, and
    link 1 on coordinates 2 to 5, so the two links share the interface. The clamp fixes
    coordinates 0 and 1; removing their rows and columns leaves a 4 x 4 system on the free
    coordinates with the load ``[0, 0, -F, 0]``. The systems of all rows are solved in one
    stacked call. The right-hand side is an (n, 4, 1) stack of column vectors, because NumPy
    reads a two-dimensional right-hand side as one matrix, not as a stack of vectors.
    """
    count = inertia_0.shape[0]
    if count == 0:
        return np.empty(0)
    stiffness = np.zeros((count, 6, 6))
    stiffness[:, 0:4, 0:4] += _element_stiffness(inertia_0)
    stiffness[:, 2:6, 2:6] += _element_stiffness(inertia_1)
    free_stiffness = stiffness[:, 2:, 2:]
    load = np.zeros((count, 4, 1))
    load[:, 2, 0] = -TIP_FORCE
    displacement = np.linalg.solve(free_stiffness, load)[..., 0]
    return np.asarray(-displacement[:, 2], dtype=np.float64)


def _two_link_result(
    deficits: FloatArray,
    solved: BoolArray,
    area: FloatArray,
    inertia_0: FloatArray,
    inertia_1: FloatArray,
) -> MappingResult:
    """Solve the selected rows and return the mapping result of a two-link model.

    Parameters
    ----------
    deficits : FloatArray
        Physical feasibility deficits of shape (n_samples, 2).
    solved : BoolArray
        Rows to solve, shape (n_samples,).
    area : FloatArray
        Sum of the two link areas in mm^2 of the solved rows, shape (n_solved,).
    inertia_0, inertia_1 : FloatArray
        Second moments of area in mm^4 of the solved rows, shape (n_solved,).

    Returns
    -------
    MappingResult
        Performance ``[tip displacement, mass]`` with ``+inf`` in the rows that were not
        solved, the deficits, and :data:`TWO_LINK_PERFORMANCE_NAMES` as metadata.
    """
    performance = np.full((deficits.shape[0], 2), np.inf)
    performance[solved, 0] = _tip_displacement(inertia_0, inertia_1)
    performance[solved, 1] = DENSITY * LINK_LENGTH * area
    return MappingResult(
        performance=performance,
        physical_feasibility=deficits,
        metadata=TWO_LINK_PERFORMANCE_NAMES,
    )


def _closed_form_tip_displacement(inertia_0: FloatArray, inertia_1: FloatArray) -> FloatArray:
    """Return the tip displacement of the two-segment cantilever from the unit-load method.

    Parameters
    ----------
    inertia_0, inertia_1 : FloatArray
        Positive second moments of area of link 0 and link 1 in mm^4, shape (n,).

    Returns
    -------
    FloatArray
        ``F*L**3/(3*E) * (7/I0 + 1/I1)`` in millimetres, shape (n,).

    Notes
    -----
    The bending moment at the distance ``x`` from the clamp is ``M(x) = F*(2L - x)``, and a
    unit tip load gives ``m(x) = 2L - x``. The unit-load method integrates ``M*m/(E*I)`` over
    the beam. Over link 0 the integral of ``(2L - x)**2`` is ``7*L**3/3``; over link 1 it is
    ``L**3/3``. Equal sections give the textbook value ``F*(2L)**3/(3*E*I)``.
    """
    factor = TIP_FORCE * LINK_LENGTH**3 / (3.0 * YOUNG_MODULUS)
    return np.asarray(factor * (7.0 / inertia_0 + 1.0 / inertia_1), dtype=np.float64)


def _print_reference_rows(
    title: str,
    column_names: str,
    designs: FloatArray,
    result: MappingResult,
    closed_form: list[float | None],
) -> None:
    """Print the reference rows of one model with their closed-form displacements.

    Parameters
    ----------
    title : str
        Model title for the console.
    column_names : str
        Names of the four design columns, for the console.
    designs : FloatArray
        Reference designs in millimetres, shape (n_samples, 4).
    result : MappingResult
        Model result of ``designs`` with the default option.
    closed_form : list[float | None]
        Closed-form tip displacement of each row in millimetres, ``None`` for a skipped row.

    Returns
    -------
    None
        No return value.
    """
    assert result.performance is not None and result.physical_feasibility is not None
    print(f"{title}, designs {column_names} in mm, skip_infeasible=True:", flush=True)
    print(
        f"{'row':>3}  {'design':<24}{'deficit 0':>10}{'deficit 1':>10}"
        f"{'tip (mm)':>15}{'mass (t)':>12}{'closed form (mm)':>18}",
        flush=True,
    )
    for row, (design, deficit, response, check) in enumerate(
        zip(designs, result.physical_feasibility, result.performance, closed_form, strict=True)
    ):
        design_text = "[" + ", ".join(f"{value:g}" for value in design) + "]"
        check_text = "skipped" if check is None else f"{check:.10f}"
        print(
            f"{row:>3}  {design_text:<24}{deficit[0]:>10g}{deficit[1]:>10g}"
            f"{response[0]:>15.10g}{response[1]:>12.5g}{check_text:>18}",
            flush=True,
        )


def run(*, results_folder: str | Path | None = "RESULTS") -> tuple[MappingResult, MappingResult]:
    """Evaluate the reference designs of both two-link models and check the closed form.

    The function evaluates :data:`REFERENCE_IBEAM_DESIGNS` with :func:`two_link_ibeams` and
    :data:`REFERENCE_IBEAM_AND_TUBE_DESIGNS` with :func:`two_link_ibeam_and_tube`, both with
    the default ``skip_infeasible=True``. For each row it prints the design, the two deficits,
    the tip displacement, the mass, and the closed-form tip displacement of a solved row.
    Then it evaluates the rows with possible sections (finite deficits) with
    ``skip_infeasible=False`` and prints each row whose response changes: a web wider than its
    flange. Last, it prints the elapsed time.

    Parameters
    ----------
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new timestamped ``two_link_beams`` run folder. A relative path is relative
        to the current folder. The console prints the run folder first. The run folder holds
        ``Console Output.txt``, a copy of the console output, and ``Results.json``: the
        structural constants, and for each model the designs, the responses, the deficits,
        the closed-form displacements, and the responses of the rows evaluated with
        ``skip_infeasible=False``. None writes no file.

    Returns
    -------
    tuple[MappingResult, MappingResult]
        Results of the two-I-beam model and of the I-beam-and-tube model for their five
        reference designs, with the default ``skip_infeasible=True``.

    Notes
    -----
    The skip option decides what happens to a design that violates a physical feasibility
    requirement. Skipping (the default) saves the solve for such a design and marks it as
    rejected with ``+inf``, which a solution-space search reads as a bad design.
    ``skip_infeasible=False`` returns the responses of physically infeasible but possible
    sections, such as a web wider than its flange, which is useful to inspect trends beyond
    the boundary. Impossible dimensions (a zero web, a tube without wall area) have no
    stiffness, so they always fail: skipped by default, and a ``ValueError`` for the whole
    call with ``skip_infeasible=False``.

    The assembled solve and the closed form agree to rounding, because cubic beam elements
    are exact for loads at the nodes. A difference beyond rounding would show a wrong
    assembly or a missing clamp.
    """
    started = time.perf_counter()
    with (
        nullcontext()
        if results_folder is None
        else RunArchive("two_link_beams", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}", flush=True)
        records: dict[str, dict[str, object]] = {}
        results: list[MappingResult] = []
        for key, title, column_names, model, link_1_section, reference in (
            (
                "ibeams",
                "Two I-beams",
                "[w0, W0, w1, W1]",
                two_link_ibeams,
                _ibeam_section,
                REFERENCE_IBEAM_DESIGNS,
            ),
            (
                "ibeam_and_tube",
                "I-beam and tube",
                "[w0, W0, r1, R1]",
                two_link_ibeam_and_tube,
                _tube_section,
                REFERENCE_IBEAM_AND_TUBE_DESIGNS,
            ),
        ):
            designs = np.array(reference, dtype=np.float64)
            result = model(designs)
            assert result.performance is not None and result.physical_feasibility is not None

            # Independent check of each solved row with the unit-load method.
            solved = np.isfinite(result.performance[:, 0])
            check = _closed_form_tip_displacement(
                _ibeam_section(designs[solved, 0], designs[solved, 1])[1],
                link_1_section(designs[solved, 2], designs[solved, 3])[1],
            )
            closed_form: list[float | None] = [None] * len(designs)
            for row, value in zip(np.flatnonzero(solved), check, strict=True):
                closed_form[row] = float(value)
            _print_reference_rows(title, column_names, designs, result, closed_form)

            # Possible sections, evaluated without skipping the physically infeasible ones.
            no_skip_rows = np.flatnonzero(np.all(np.isfinite(result.physical_feasibility), axis=1))
            no_skip = model(designs[no_skip_rows], skip_infeasible=False)
            assert no_skip.performance is not None
            for row, response in zip(no_skip_rows, no_skip.performance, strict=True):
                if not solved[row]:
                    print(
                        f"  skip_infeasible=False also solves row {row} (deficits "
                        f"{result.physical_feasibility[row, 0]:g}, "
                        f"{result.physical_feasibility[row, 1]:g}): tip "
                        f"{response[0]:.10g} mm, mass {response[1]:.5g} t",
                        flush=True,
                    )
            records[key] = {
                "designs": designs,
                "performance": result.performance,
                "physical_feasibility": result.physical_feasibility,
                "closed_form_tip_displacement": closed_form,
                "no_skip_rows": [int(row) for row in no_skip_rows],
                "no_skip_performance": no_skip.performance,
            }
            results.append(result)
        elapsed = time.perf_counter() - started
        print(f"Elapsed time: {elapsed:.1f} s.", flush=True)
        if archive is not None and archive.path is not None:
            write_run_results(
                archive.path,
                run_name="two_link_beams",
                elapsed_seconds=elapsed,
                settings={
                    "link_length": LINK_LENGTH,
                    "young_modulus": YOUNG_MODULUS,
                    "density": DENSITY,
                    "beam_height": BEAM_HEIGHT,
                    "flange_thickness": FLANGE_THICKNESS,
                    "tip_force": TIP_FORCE,
                },
                results=records,
            )
    return results[0], results[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the two-link beam models and record the run below RESULTS in the "
            "current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    arguments = parser.parse_args()
    # run() prints its results and records them in the run folder.
    run(results_folder=None if arguments.no_save else "RESULTS")
