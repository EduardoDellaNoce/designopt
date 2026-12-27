# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Truss models with tube bars, material properties, and movable nodes.

Each evaluator maps a batch of design rows to a :class:`~designoptpy.core.mapping.MappingResult`,
so it can serve directly as a mapping. A :class:`TrussApplicationDefinition` holds the geometry,
supports, and loads as data. Each design is solved with the linear direct-stiffness method of
:mod:`designoptpy.truss.analysis`. All inputs use one consistent set of units.

- :func:`evaluate_truss_bar_properties`: radius, thickness, modulus, density, and yield
  strength of each bar.
- :func:`evaluate_truss_bar_properties_fixed_material`: radius, thickness, and modulus of each
  bar, with fixed density and yield strength.
- :func:`evaluate_movable_node_truss`: movable node coordinates, with fixed bar properties.
- :func:`evaluate_truss_bar_properties_movable_nodes`: tube properties and movable node
  coordinates in one row, with optional material relations (:data:`ModulusFunction`) and local
  buckling.

A movable coordinate is a NaN entry of ``TrussApplicationDefinition.node_positions``: a node
coordinate that each design chooses. :func:`movable_node_positions` fills these entries and
defines their column order. The movable-node evaluators and the truss figures use this one
fill rule, so a figure shows the geometry that a model evaluates.

Tube sections. A tube bar has a hollow circular section with outer radius ``r`` and wall
thickness ``t``. Its area is ``A = pi t (2 r - t)``: the outer circle minus the inner circle
of radius ``r - t``. The factored form avoids the subtraction of two nearly equal squared radii
for a thin wall. Its second moment of area about a diameter is
``I = pi (r**4 - (r - t)**4) / 4 = A (r**2 + (r - t)**2) / 4``. The geometry deficit is
``t - r``. A value at or below zero is a physical tube, and ``t == r`` is a solid bar. A wall
thicker than the radius gives a negative inner radius, so the formulas would describe a
fictitious annulus. The deficit is then positive, and the section values are unavailable.

Invalid values. An invalid primitive value is a radius, thickness, modulus, density, or yield
strength that is not positive and finite. Its element gets the geometry deficit ``+inf``. A
finite nonpositive design value is a physically impossible design, not a malformed input. It
rejects only its row, so a design space with a zero bound cannot abort a batch. NaN or
infinity in a design row is a caller error, so it raises instead of hiding in the rejection
signal. A fixed material value is a model parameter, not a design value, so an invalid fixed
value raises for the whole call. A kept design has all its geometry deficits at or below zero.
Only kept designs are solved.

Rejection signal. A design that the model cannot evaluate is rejected: an invalid tube, a
collapsed node, a mechanism, or a failed equilibrium check
(:class:`~designoptpy.truss.analysis.TrussDesignRejectedError`). It has ``+inf`` in every
performance column and in the last physical feasibility column, the structural-rejection
column. An evaluated design has ``-inf`` there. The other designs of the batch keep their
responses. The ``+inf`` performance alone is not a reliable signal: a lower-only performance
limit, such as a minimum displacement, counts ``+inf`` as satisfied. The column is a deficit
(nonpositive satisfies), so ``+inf`` rejects the design for every limit direction. ``-inf`` is
the neutral value of a satisfied deficit: the check has no margin to report, and the value
does not change the worst deficit of the row.

Material scores. A material-feasibility estimator returns one material score per element. The
score is a deficit: a value at or below zero satisfies the material conditions. It depends
only on the materials, so it never gates the solve. A design with a positive score keeps its
structural responses, and only its material column reports the violation. A stored score is
never NaN, because NaN compares false with every limit. :data:`NonfiniteMaterialPolicy`
selects how a nonfinite score is treated.

Performance measures of an evaluated design, with the axial force ``N`` (positive in tension),
the stress ``sigma = N / A``, and the bar length ``L``:

- The load-direction displacement ``dot(F, u) / norm(F)`` over all nodal coordinates: the work
  of the loads divided by their magnitude. It is one distance along the load, also when
  several nodes are loaded. It is zero for zero load, which has no direction.
- The total mass ``sum(density * A * L)``.
- The stress ratio ``|sigma| / yield_strength`` of each bar.
- The Euler buckling ratio ``max(-N, 0) / (pi**2 E I / L**2)`` of each bar. It treats the bar
  as an ideal straight elastic column with pinned ends, separately from the axial equilibrium
  solve, and it does not model post-buckling. Tension has zero demand.
- With a Poisson ratio ``nu``, the local buckling ratio ``max(-sigma, 0) / sigma_local`` of
  each tube wall.

Local buckling. A thin cylindrical shell under axial compression can buckle locally, as short
wrinkles of the wall, before the whole bar bends. Linear shell theory gives the classical
critical stress of a perfect thin cylinder, ``E t / (R sqrt(3 (1 - nu**2)))``, with the
mid-surface radius ``R``. The model uses ``sigma_local = E / sqrt(3 (1 - nu**2)) * (t / r)``,
with the outer radius ``r`` instead of ``R = r - t / 2``. This lowers the critical stress by the
factor ``(r - t / 2) / r``, so the ratio is slightly conservative. Real tubes buckle at a
fraction of the classical stress because of imperfections (knock-down factors, often 0.2 to
0.6). The ratio does not include such a factor, so for imperfect tubes it is optimistic. The
formula assumes a thin wall; for a thick wall or a solid bar it is an extrapolation, and
either computed ratio can govern. ``1 - nu**2`` must be positive, so the Poisson ratio must lie
in (-1, 1). Isotropic materials have values in (-1, 0.5]. The critical stress has the units of
the modulus.

Stacked solve. The fixed-geometry tube evaluators share the geometry, supports, and loads of
all designs; only the bar stiffness ``E A / L`` changes. The stacked solve assembles the free
stiffness matrices of all kept designs as one three-dimensional array, a stack. It runs the
solve steps of :mod:`designoptpy.truss.analysis` ("Verified solve") with one NumPy call per
operation for a chunk of designs. For a small truss, one solve per design spends most of its
time in the fixed cost of Python calls and sparse-matrix objects, not in arithmetic. The stack
pays this cost once per chunk. The rejection rule, the limits, and the conditioning warning of
each design stay the same, and warnings and errors appear in row order. A design that the
stack cannot decide, such as one whose Cholesky factorization fails or whose values leave the
finite range, is solved alone, with the error or rejection of the per-design solve.

Supported domain: ordinary engineering magnitudes in double precision, the same domain as
:mod:`designoptpy.truss.analysis`. The formulas use their plain form. A range failure raises
ValueError that names the quantity: a section area, second moment of area, Euler load, or
local buckling critical stress outside the positive finite range, or a performance value of an
evaluated design that is not finite. Such a value is neither a prediction nor a rejection. For
example, an infinite second moment of area would give a compressed bar zero buckling demand, a
false "safe" signal. The section check covers every valid section, also in a row that another
value rejects.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
)
from designoptpy.core.choices import parse_choice
from designoptpy.core.mapping import MappingResult
from designoptpy.truss.analysis import (
    _CONDITIONING_WARNING,
    ConditionMethod,
    TrussDesignRejectedError,
    TrussGeometry,
    TrussModel,
    _element_values,
    _solve_truss,
    _solve_truss_stack,
    _validate_condition_method,
    _validate_connectivity,
    prepare_truss_geometry,
)

type MaterialFeasibilityEstimator = Callable[[FloatArray, FloatArray], FloatArray]

type NonfiniteMaterialPolicy = Literal["raise", "reject"]
"""How the tube evaluators treat a nonfinite value from a material callback.

``"raise"`` raises ValueError. ``"reject"`` reads NaN and ``+inf`` as a violated material
condition: the score becomes the deficit ``+inf``, so the design is physically infeasible, and
the other designs of the batch continue. ``-inf`` stays a satisfied condition without margin.
The policy applies to the scores of a material-feasibility estimator and to the density and
yield-strength values of a :data:`ModulusFunction`. It never applies to design rows or to
fixed material values; those still raise.
"""

NONFINITE_MATERIAL_POLICIES: tuple[NonfiniteMaterialPolicy, ...] = ("raise", "reject")
"""Accepted values of the ``nonfinite_material_policy`` option, the default first."""

type ModulusFunction = Callable[[FloatArray], FloatArray]
"""Material relation of Young's modulus.

The function maps the ``(n_samples, n_elements)`` modulus matrix of a batch to one property
value per sample and element, for example a density or a yield strength. It must be an
elementwise relation: each row must get the values that it would get alone.
:func:`evaluate_truss_bar_properties_movable_nodes` calls it once per nonempty batch.
"""

_POISSON_RATIO_MESSAGE = "poisson_ratio must be finite with magnitude below one"
"""Error message of a Poisson ratio outside the open interval (-1, 1)."""


@dataclass(frozen=True, slots=True, eq=False)
class TrussApplicationDefinition(ImmutableArrayRecord):
    """Geometry, supports, and loads of a truss, shared by the evaluators of this module.

    The constructor validates the fields and stores read-only copies, also when no design is
    evaluated later.

    Attributes
    ----------
    node_positions : ndarray of shape (n_nodes, n_dimensions)
        Nonempty node coordinates: finite values, or NaN at a movable coordinate (see the module
        docstring).
    prescribed_displacements : ndarray of shape (n_nodes, n_dimensions)
        Supports, as accepted by :class:`~designoptpy.truss.analysis.TrussModel`: a Boolean
        fixed/free mask, or finite prescribed values with NaN at the free coordinates.
    node_forces : ndarray of shape (n_nodes, n_dimensions)
        Finite applied nodal forces, in units consistent with the geometry and the modulus.
    connectivity : ndarray of shape (n_elements, 2)
        Zero-based start and end node indices of each bar. At least one bar; the two nodes of a
        bar differ.

    Raises
    ------
    ValueError
        If a field has an invalid shape or a value outside its domain.
    """

    node_positions: FloatArray
    prescribed_displacements: FloatArray | NDArray[np.bool_]
    node_forces: FloatArray
    connectivity: IntArray

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class docstring has the domains."""
        positions = as_samples(self.node_positions, name="node_positions", finite=False)
        if not positions.size or np.any(np.isinf(positions)):
            raise ValueError("node_positions must be nonempty, finite or movable NaN coordinates")
        forces = as_samples(self.node_forces, name="node_forces")
        raw_supports = np.asarray(self.prescribed_displacements)
        supports = (
            raw_supports
            if raw_supports.dtype == np.bool_
            else as_float_array(self.prescribed_displacements, name="prescribed_displacements")
        )
        if forces.shape != positions.shape or supports.shape != positions.shape:
            raise ValueError("node_forces and prescribed_displacements must match node_positions")
        if np.any(np.isinf(supports)):
            raise ValueError("prescribed_displacements must be finite or free NaN markers")
        connectivity = _validate_connectivity(
            self.connectivity, len(positions), require_distinct_nodes=True
        )
        if not len(connectivity):
            raise ValueError("connectivity must contain at least one element")
        for name, value in (
            ("node_positions", positions),
            ("node_forces", forces),
            ("prescribed_displacements", supports),
            ("connectivity", connectivity),
        ):
            object.__setattr__(self, name, value)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TubeSectionProperties(ImmutableArrayRecord):
    """Area, second moment of area, and geometry deficit of hollow circular sections.

    :func:`tube_section_properties` returns this record. Every array has the shape of the inputs,
    and entry ``k`` describes the section of input entry ``k``. The module docstring gives the
    formulas.

    Attributes
    ----------
    area : ndarray
        Section area, in length squared. NaN (unavailable) where ``geometry_deficit`` is positive.
    moment_of_inertia : ndarray
        Second moment of area about a diameter, in length to the fourth power. NaN (unavailable)
        where ``geometry_deficit`` is positive.
    geometry_deficit : ndarray
        Wall deficit ``t - r``. A value at or below zero is a valid section. ``+inf`` marks an
        invalid primitive dimension: a radius or thickness that is not positive and finite.
    """

    area: FloatArray
    moment_of_inertia: FloatArray
    geometry_deficit: FloatArray


def tube_section_properties(radius: ArrayLike, thickness: ArrayLike) -> TubeSectionProperties:
    """Return the area, second moment of area, and geometry deficit of hollow circular sections.

    The function evaluates each pair of corresponding entries separately, with the formulas of
    the module docstring. The tube evaluators use the same formulas.

    Parameters
    ----------
    radius, thickness : array_like
        Outer radius ``r`` and wall thickness ``t``: real arrays of equal shape, in one length
        unit. Any shape is accepted, including scalars and empty arrays. NaN, infinity, zero, and
        negative values mark an invalid primitive dimension, not an error.

    Returns
    -------
    TubeSectionProperties
        Three arrays with the input shape. A wall equal to the radius (``t == r``) is a solid bar
        and a valid section.

    Raises
    ------
    ValueError
        If an input is complex, or the two shapes differ (the function does not broadcast). Also
        if the area or the second moment of area of a valid section is not positive and finite;
        the message names the quantity.

    Notes
    -----
    The function never returns an infinite or zero property, because an infinite second moment
    of area would give a compressed bar zero buckling demand. For example, ``r = 1e155`` and
    ``t = 1e-155`` give the finite area ``2 * pi`` but an infinite second moment of area, so the
    call raises.

    Examples
    --------
    >>> sections = tube_section_properties(0.03, 0.003)
    >>> float(sections.area), float(sections.moment_of_inertia)
    (0.0005372123437638545, 2.1877972699782974e-07)
    >>> float(sections.geometry_deficit)
    -0.027
    """
    radius_values = as_float_array(radius, name="radius")
    thickness_values = as_float_array(thickness, name="thickness")
    if radius_values.shape != thickness_values.shape:
        raise ValueError("radius and thickness must have the same shape")
    primitive = _is_positive_finite(radius_values) & _is_positive_finite(thickness_values)
    with np.errstate(invalid="ignore"):
        deficit = np.where(primitive, thickness_values - radius_values, np.inf)
    valid = deficit <= 0.0
    # The range checks below are the signal for out-of-range section values.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        area = np.pi * thickness_values * (2.0 * radius_values - thickness_values)
        inertia = area * (radius_values**2 + (radius_values - thickness_values) ** 2) / 4.0
    _require_positive_finite(area[valid], "tube section area")
    _require_positive_finite(inertia[valid], "second moment of area")
    return TubeSectionProperties(
        area=np.where(valid, area, np.nan),
        moment_of_inertia=np.where(valid, inertia, np.nan),
        geometry_deficit=deficit,
    )


def evaluate_truss_bar_properties(
    designs: ArrayLike,
    definition: TrussApplicationDefinition,
    *,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None = None,
    nonfinite_material_policy: NonfiniteMaterialPolicy = "raise",
    condition_method: ConditionMethod = "exact",
    stacked_solve: bool = False,
) -> MappingResult:
    """Evaluate trusses whose rows set the tube and the material of every bar.

    For the local buckling ratio, use :func:`evaluate_truss_bar_properties_movable_nodes` with a
    ``poisson_ratio``; it also accepts a definition without movable coordinates.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5 * n_elements)
        Finite design rows with the consecutive values ``radius, thickness, modulus, density,
        yield_strength`` of each element. Radius and thickness are lengths, modulus and yield
        strength are force per area, and density is mass per volume. A nonpositive value rejects
        only its row. NaN or infinity raises.
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    material_feasibility_estimator : callable or None, default=None
        Called once per design as ``estimator(modulus, density)`` with the element vectors of that
        design. It returns one real material score per element (see the module docstring). Only
        None omits the material columns; a callable whose Boolean value is false still counts.
    material_feasibility_estimator_batch : callable or None, default=None
        Batch form of the estimator. It is called once as ``estimator(modulus, density)`` with the
        ``(n_samples, n_elements)`` matrices of the batch, also for an empty batch, and returns
        scores of the same shape. One call replaces ``n_samples`` calls. Each row must get the
        score that it would get alone; an estimator that normalizes over the batch changes the
        scores. Supply at most one of the two forms.
    nonfinite_material_policy : {"raise", "reject"}, default="raise"
        Treatment of a nonfinite material score (see :data:`NonfiniteMaterialPolicy`). The default
        raises, because a NaN score usually means a broken estimator. Use ``"reject"`` when the
        estimator marks an undefined material with NaN or ``+inf``, for example a lookup outside
        its table.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        Condition-number method of every equilibrium solve, as in
        :func:`~designoptpy.truss.analysis.analyze_truss`. Tradeoff: the estimate saves solves on
        large trusses, but it is a lower bound. It can accept a design near the rank limit that
        the exact method rejects, and it can omit a conditioning warning.
    stacked_solve : bool, default=False
        True solves the equilibrium of all kept designs as one stack of dense systems (see the
        module docstring). False solves one design at a time. A free system too large for the
        dense path of :func:`~designoptpy.truss.analysis.analyze_truss` is solved one design at a
        time either way. The stack is much faster for many designs of a small truss. In one
        measurement, 200 two-bar designs took 323 ms one at a time and 7.6 ms stacked; with 96
        free coordinates the stack was about 2.7 times faster. Tradeoff: the summation order and
        the LAPACK routines differ, so responses change by rounding error amplified by the
        condition number. A well-conditioned design changes in its last digits, and a design with
        the conditioning warning can change in its fourth digit. A design within rounding of a
        rejection or warning limit can change its status. Requires ``condition_method="exact"``.

    Returns
    -------
    MappingResult
        ``performance`` has shape ``(n_samples, 2 + 2 * n_elements)``: the load-direction
        displacement, the total mass, the stress ratio of each element, and the Euler buckling
        ratio of each element (see the module docstring). ``physical_feasibility`` holds one
        geometry deficit per element, then one material score per element when an estimator is
        given, then the structural-rejection column. ``metadata`` is
        ``truss_performance_names(definition, normalized_stress=True)``. A design that is not kept
        or whose equilibrium is rejected is a rejected design (see the module docstring).

    Raises
    ------
    ValueError
        If the design layout is invalid, a design value is NaN or infinite, both estimator forms
        are supplied, or an option name is invalid. Also if an estimator returns an invalid
        result: a wrong shape, complex values, or, under ``"raise"``, a nonfinite score. Also if
        ``stacked_solve`` is True with another condition method than ``"exact"``, and for a range
        failure (see the module docstring).
    TypeError
        If ``stacked_solve`` is not a Boolean.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism. Every
        design shares this geometry, so the whole call fails.
    """
    condition_method = _validate_condition_method(condition_method)
    nonfinite_material_policy = _validate_nonfinite_material_policy(nonfinite_material_policy)
    number_elements = _number_elements(definition)
    samples = _finite_design_blocks(designs, block_count=5 * number_elements)
    if samples.shape[1] != 5 * number_elements:
        raise ValueError("designs must contain five consecutive properties per element")
    radius, thickness, modulus, density, yield_strength = np.moveaxis(
        samples.reshape(-1, number_elements, 5), 2, 0
    )
    return _evaluate_tubes(
        definition,
        radius,
        thickness,
        modulus,
        density,
        yield_strength,
        material_feasibility_estimator,
        material_feasibility_estimator_batch,
        condition_method,
        stacked_solve,
        nonfinite_material_policy=nonfinite_material_policy,
    )


def evaluate_truss_bar_properties_fixed_material(
    designs: ArrayLike,
    definition: TrussApplicationDefinition,
    *,
    density: ArrayLike,
    yield_strength: ArrayLike,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None = None,
    nonfinite_material_policy: NonfiniteMaterialPolicy = "raise",
    condition_method: ConditionMethod = "exact",
    stacked_solve: bool = False,
) -> MappingResult:
    """Evaluate trusses whose rows set radius, thickness, and modulus, with a fixed material.

    For density and yield strength as functions of the modulus, or for the local buckling ratio,
    use :func:`evaluate_truss_bar_properties_movable_nodes` with a definition without movable
    coordinates. Without those options, it gives the same result.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Finite ``radius, thickness, modulus`` triplets, one per element, in length and force per
        area. A nonpositive value rejects only its row. NaN or infinity raises.
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    density, yield_strength : array_like
        Positive finite scalar, ``(n_elements,)`` vector, or ``(n_samples, n_elements)`` matrix,
        in mass per volume and force per area. These are model parameters, so an invalid value
        raises for the whole call. Scalar and vector values are checked also for an empty batch.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable, default=None
        As in :func:`evaluate_truss_bar_properties`.
    nonfinite_material_policy : {"raise", "reject"}, default="raise"
        As in :func:`evaluate_truss_bar_properties`.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        As in :func:`evaluate_truss_bar_properties`.
    stacked_solve : bool, default=False
        As in :func:`evaluate_truss_bar_properties`, with the same rounding tradeoff.

    Returns
    -------
    MappingResult
        The layout of :func:`evaluate_truss_bar_properties`.

    Raises
    ------
    ValueError
        For the errors of :func:`evaluate_truss_bar_properties`, and if ``density`` or
        ``yield_strength`` is invalid.
    TypeError
        If ``stacked_solve`` is not a Boolean.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.
    """
    condition_method = _validate_condition_method(condition_method)
    nonfinite_material_policy = _validate_nonfinite_material_policy(nonfinite_material_policy)
    number_elements = _number_elements(definition)
    radius, thickness, modulus = _tube_triplets(designs, number_elements)
    rows = len(radius)
    return _evaluate_tubes(
        definition,
        radius,
        thickness,
        modulus,
        _element_property(density, rows, number_elements, "density"),
        _element_property(yield_strength, rows, number_elements, "yield_strength"),
        material_feasibility_estimator,
        material_feasibility_estimator_batch,
        condition_method,
        stacked_solve,
        nonfinite_material_policy=nonfinite_material_policy,
    )


def movable_node_positions(
    designs: ArrayLike, definition: TrussApplicationDefinition
) -> FloatArray:
    """Fill the movable node coordinates of a truss definition with the values of each design.

    The base geometry ``definition.node_positions`` holds NaN at every movable coordinate. Each
    design row supplies one finite value per NaN entry, and the function returns one complete
    geometry per design.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_movable_coordinates)
        Finite design rows. ``n_movable_coordinates`` is the number of NaN entries of
        ``definition.node_positions``. Both dimensions can be zero.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates.

    Returns
    -------
    ndarray of shape (n_samples, n_nodes, n_dimensions)
        New array. Row ``i`` is ``definition.node_positions`` with its NaN entries replaced by
        ``designs[i]``. Fixed coordinates are copied unchanged.

    Raises
    ------
    ValueError
        If ``designs`` is not a two-dimensional array of finite real values, or its column count
        differs from the number of movable coordinates.

    Notes
    -----
    The replacements follow the C (row-major) order of the NaN entries: node rows first, then
    coordinate columns within a row. This is also the node-major order of the topology
    catalogues: all movable coordinates of one node come before those of the next node. A node
    can have movable and fixed coordinates at the same time.

    Examples
    --------
    For ``definition.node_positions = [[0, NaN], [NaN, 2], [NaN, NaN]]``, the design row
    ``[1, 3, 4, 5]`` gives ``[[0, 1], [3, 2], [4, 5]]``. The first value fills the second
    coordinate of node 0. The second value fills the first coordinate of node 1. The last two
    values fill the coordinates of node 2 in column order.

    >>> definition = TrussApplicationDefinition(
    ...     [[0.0, np.nan], [np.nan, 2.0], [np.nan, np.nan]],
    ...     [[True, True], [False, False], [False, False]],
    ...     np.zeros((3, 2)),
    ...     [[0, 1], [1, 2]],
    ... )
    >>> movable_node_positions([[1.0, 3.0, 4.0, 5.0]], definition)[0].tolist()
    [[0.0, 1.0], [3.0, 2.0], [4.0, 5.0]]
    """
    base = definition.node_positions
    movable = np.isnan(base)
    samples = as_samples(designs, name="designs")
    if samples.shape[1] != int(np.count_nonzero(movable)):
        raise ValueError("designs must supply one finite value per movable node coordinate")
    positions = np.repeat(base[None, :, :], len(samples), axis=0)
    # A two-dimensional mask selects the NaN entries of each geometry in row-major order.
    positions[:, movable] = samples
    return positions


def evaluate_movable_node_truss(
    designs: ArrayLike,
    definition: TrussApplicationDefinition,
    *,
    cross_section_areas: ArrayLike,
    young_moduli: ArrayLike,
    density: ArrayLike | None = None,
    moments_of_inertia: ArrayLike | None = None,
    condition_method: ConditionMethod = "exact",
) -> MappingResult:
    """Evaluate trusses whose rows set the movable node coordinates, with fixed bar properties.

    Each row gets its own geometry. A collapsed node, a mechanism, or a failed equilibrium check
    therefore rejects only its row (see the module docstring).

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_movable_coordinates)
        Finite design rows, in the column order of :func:`movable_node_positions` and in the
        length unit of the fixed coordinates.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, connectivity, loads, and supports.
    cross_section_areas, young_moduli : array_like
        Positive finite scalar or one value per element, in length squared and force per area.
    density : array_like or None, default=None
        Positive finite scalar or one value per element, in mass per volume. None omits the mass
        column.
    moments_of_inertia : array_like or None, default=None
        Positive finite scalar or one second moment of area per element, in length to the fourth
        power. None omits the Euler buckling columns.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    MappingResult
        ``performance`` holds the load-direction displacement, the total mass (only with
        ``density``), the absolute stress of each element, and the Euler buckling ratio of each
        element (only with ``moments_of_inertia``); see the module docstring. ``metadata`` holds
        the names of the returned columns. ``physical_feasibility`` has one column, the
        structural-rejection column.

    Raises
    ------
    ValueError
        If an input or ``condition_method`` is malformed, or for a range failure of the Euler
        load or of a performance value (see the module docstring).
    """
    condition_method = _validate_condition_method(condition_method)
    # One complete geometry per design row, filled by the shared rule.
    geometries = movable_node_positions(designs, definition)
    number_elements = _number_elements(definition)
    areas = _element_values(cross_section_areas, number_elements, "cross_section_areas")
    moduli = _element_values(young_moduli, number_elements, "young_moduli")
    element_density = (
        None if density is None else _element_values(density, number_elements, "density")
    )
    moments = (
        None
        if moments_of_inertia is None
        else _element_values(moments_of_inertia, number_elements, "moments_of_inertia")
    )
    euler_numerator = None
    if moments is not None:
        with np.errstate(over="ignore", under="ignore"):
            euler_numerator = np.pi**2 * moduli * moments
    # Keep the names of the measures that the supplied properties make available.
    all_names = truss_performance_names(definition)
    available = np.ones(len(all_names), dtype=np.bool_)
    available[1] = element_density is not None
    available[2 + number_elements :] = moments is not None
    names = tuple(name for name, kept in zip(all_names, available, strict=True) if kept)
    performance = np.full((len(geometries), len(names)), np.inf)
    structural_rejection = np.full((len(geometries), 1), -np.inf)
    # The batch shares loads and supports. One model validates them; its placeholder zero
    # coordinates do not matter, because every row supplies its own geometry.
    shared = TrussModel(
        np.nan_to_num(definition.node_positions, nan=0.0),
        definition.connectivity,
        areas,
        moduli,
        definition.node_forces,
        definition.prescribed_displacements,
    )
    fixed_dofs = ~np.isnan(shared.prescribed_displacements.reshape(-1))
    for index, positions in enumerate(geometries):
        try:
            geometry = TrussGeometry(positions, definition.connectivity, fixed_dofs)
            result = _solve_truss(
                geometry,
                areas,
                moduli,
                shared.node_forces,
                np.asarray(shared.prescribed_displacements, dtype=np.float64),
                condition_method,
                warning_stacklevel=2,
            )
        except TrussDesignRejectedError:
            structural_rejection[index] = np.inf
            continue
        lengths = geometry.lengths
        displacement = _load_direction_displacement(result.displacements, definition.node_forces)
        measures = [np.array([displacement])]
        if element_density is not None:
            # The performance check below identifies mass as the out-of-range response.
            with np.errstate(over="ignore"):
                measures.append(np.array([np.sum(element_density * lengths * areas)]))
        measures.append(np.abs(result.stress))
        if euler_numerator is not None:
            # The range check below is the signal for an out-of-range Euler load.
            with np.errstate(over="ignore", under="ignore"):
                euler_load = euler_numerator / lengths**2
            _require_positive_finite(euler_load, "Euler load")
            compression = np.maximum(-result.axial_force, 0.0)
            measures.append(compression / euler_load)
        performance[index] = np.concatenate(measures)
        _require_finite_performance(performance[index], names)
    return MappingResult(performance, structural_rejection, names)


def evaluate_truss_bar_properties_movable_nodes(
    designs: ArrayLike,
    definition: TrussApplicationDefinition,
    *,
    density: ArrayLike | ModulusFunction,
    yield_strength: ArrayLike | ModulusFunction,
    poisson_ratio: ArrayLike | ModulusFunction | None = None,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None = None,
    nonfinite_material_policy: NonfiniteMaterialPolicy = "raise",
    condition_method: ConditionMethod = "exact",
) -> MappingResult:
    """Evaluate trusses whose rows set the tube of every bar and the movable node coordinates.

    Each design row holds the outer radius, the wall thickness, and Young's modulus of every
    element in connectivity order, followed by the movable coordinates. For two bars and one
    movable node in a plane, a row is ``[r0, t0, E0, r1, t1, E1, x, y]``. Density, yield
    strength, and the optional Poisson ratio are fixed values or material relations
    (:data:`ModulusFunction`). Without movable coordinates, with fixed density and yield strength,
    and without a Poisson ratio, the result equals that of
    :func:`evaluate_truss_bar_properties_fixed_material`.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements + n_movable_coordinates)
        Finite design rows. Columns ``3 e``, ``3 e + 1``, and ``3 e + 2`` hold the radius,
        thickness, and modulus of element ``e``. The last columns fill the movable coordinates in
        the order of :func:`movable_node_positions`; there can be none. A nonpositive radius,
        thickness, or modulus rejects only its row. NaN or infinity raises.
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, connectivity, loads, and supports.
    density, yield_strength : array_like or callable
        Mass per volume and yield strength (force per area). A fixed value is a positive finite
        scalar, ``(n_elements,)`` vector, or ``(n_samples, n_elements)`` matrix; an invalid fixed
        value raises, also for an empty batch. A callable is a :data:`ModulusFunction`. A function
        value that is not positive and finite is an invalid primitive value, so its row is
        rejected. For a nonfinite function value, see ``nonfinite_material_policy``.
    poisson_ratio : array_like or callable or None, default=None
        Dimensionless Poisson ratio of the local buckling check. None omits the local buckling
        columns. A fixed value has one of the three shapes above, and every value must be finite
        with magnitude below one; otherwise the call raises, also for an empty batch. A callable
        is a :data:`ModulusFunction`; only its values in kept rows are checked.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable, default=None
        As in :func:`evaluate_truss_bar_properties`, except that an empty batch calls no
        estimator. The estimator receives the modulus matrix and the resolved density matrix.
        With a density function, that matrix can hold nonfinite or nonpositive values: under
        ``"reject"`` in any row, and under ``"raise"`` in the rows that their design values
        reject. Such rows are rejected whatever the estimator returns.
    nonfinite_material_policy : {"raise", "reject"}, default="raise"
        Treatment of a nonfinite material score, as in :func:`evaluate_truss_bar_properties`, and
        of a nonfinite density or yield strength from a function. ``"raise"`` raises ValueError
        for such a function value, unless the design values of its row already reject the row,
        because a nonfinite value in a valid row more often means a broken relation. ``"reject"``
        never raises for it: the ``+inf`` deficit of that element rejects the row. A Poisson
        ratio outside (-1, 1) raises under both policies.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    MappingResult
        ``performance`` has the columns of :func:`evaluate_truss_bar_properties` and the shape
        ``(n_samples, 2 + 2 * n_elements)``. With a Poisson ratio, one local buckling ratio per
        element follows, for the shape ``(n_samples, 2 + 3 * n_elements)``. Each row uses its own
        bar lengths. ``physical_feasibility`` has the columns of
        :func:`evaluate_truss_bar_properties`. ``metadata`` is
        ``truss_performance_names(definition, normalized_stress=True, local_buckling=...)`` with
        ``local_buckling=poisson_ratio is not None``. An empty batch returns arrays of shape
        ``(0, width)``, with the material-score columns when an estimator is given, and calls no
        material function and no estimator.

    Raises
    ------
    ValueError
        If the design layout is invalid, a design value is NaN or infinite, a fixed material
        value is outside its domain, both estimator forms are supplied, or an option name is
        invalid. Also if a material function returns another shape or complex values, or, under
        ``"raise"``, a nonfinite density or yield strength in a row that its design values do not
        reject. Also if a Poisson ratio of a kept row is not finite with magnitude below one, and
        for a range failure (see the module docstring).
    TrussDesignRejectedError
        Without movable coordinates, if the shared geometry has a zero-length element or its
        supports leave a mechanism. With movable coordinates, such a geometry rejects only its
        own row.

    Notes
    -----
    Each material function is called once per nonempty batch, in the order density, yield
    strength, Poisson ratio, with its own copy of the modulus matrix. A function that writes into
    its input therefore cannot change the designs or the input of the next function.

    Examples
    --------
    Two bars meet at a movable node. The material relation interpolates a table of moduli and is
    undefined (NaN) outside the table.

    >>> base = two_bar_definition()
    >>> definition = TrussApplicationDefinition(
    ...     np.array([[0.0, 0.0], [0.0, 1.0], [np.nan, np.nan]]),
    ...     base.prescribed_displacements,
    ...     base.node_forces,
    ...     base.connectivity,
    ... )
    >>> moduli = [45e9, 70e9, 116e9, 200e9]
    >>> def relation(values):
    ...     return lambda modulus: np.interp(modulus, moduli, values, left=np.nan, right=np.nan)
    >>> result = evaluate_truss_bar_properties_movable_nodes(
    ...     [
    ...         [0.03, 0.003, 116e9, 0.03, 0.003, 116e9, 1.0, 0.5],
    ...         [0.03, 0.003, 30e9, 0.03, 0.003, 116e9, 1.0, 0.5],
    ...     ],
    ...     definition,
    ...     density=relation([1740.0, 2700.0, 4500.0, 7850.0]),
    ...     yield_strength=relation([200e6, 110e6, 1200e6, 250e6]),
    ...     poisson_ratio=relation([0.35, 0.33, 0.32, 0.30]),
    ...     nonfinite_material_policy="reject",
    ... )
    >>> result.metadata[-2:]
    ('local_buckling_ratio[0]', 'local_buckling_ratio[1]')
    >>> np.round(result.performance[0], 4).tolist()
    [0.0027, 5.4056, 0.1041, 0.1041, 0.3348, 0.0, 0.0177, 0.0]
    >>> result.physical_feasibility.tolist()
    [[-0.027, -0.027, -inf], [inf, -0.027, inf]]
    """
    # Step 1: options, estimator pair, designs, and fixed material values.
    condition_method = _validate_condition_method(condition_method)
    nonfinite_material_policy = _validate_nonfinite_material_policy(nonfinite_material_policy)
    _validate_estimator_pair(material_feasibility_estimator, material_feasibility_estimator_batch)
    number_elements = _number_elements(definition)
    number_movable = int(np.count_nonzero(np.isnan(definition.node_positions)))
    samples = as_samples(designs, name="designs")
    if samples.shape[1] != 3 * number_elements + number_movable:
        raise ValueError(
            "designs must contain radius, thickness, and modulus per element, then one value "
            "per movable coordinate"
        )
    rows = len(samples)
    # Fixed values are model parameters: check and expand them before any function call.
    fixed_values: dict[str, FloatArray] = {}
    if not callable(density):
        fixed_values["density"] = _element_property(density, rows, number_elements, "density")
    if not callable(yield_strength):
        fixed_values["yield_strength"] = _element_property(
            yield_strength, rows, number_elements, "yield_strength"
        )
    if poisson_ratio is not None and not callable(poisson_ratio):
        fixed_values["poisson_ratio"] = _poisson_ratio_property(
            poisson_ratio, rows, number_elements
        )
    # Step 2: radius, thickness, and modulus matrices, and the movable coordinates.
    radius, thickness, modulus = np.moveaxis(
        samples[:, : 3 * number_elements].reshape(-1, number_elements, 3), 2, 0
    )
    coordinates = samples[:, 3 * number_elements :]
    # Step 3: material values. Under "raise", a nonfinite density or yield strength from a
    # function raises unless the design values of its row already reject the row.
    rejected_by_design = ~np.all(
        _is_positive_finite(radius)
        & _is_positive_finite(thickness)
        & _is_positive_finite(modulus)
        & (thickness <= radius),
        axis=1,
    )
    finite_rows = ~rejected_by_design if nonfinite_material_policy == "raise" else None
    element_density = (
        _modulus_function_values(density, modulus, "density", finite_rows=finite_rows)
        if callable(density)
        else fixed_values["density"]
    )
    element_yield_strength = (
        _modulus_function_values(yield_strength, modulus, "yield_strength", finite_rows=finite_rows)
        if callable(yield_strength)
        else fixed_values["yield_strength"]
    )
    # The tube evaluation checks the Poisson ratios of the kept rows, whatever the policy.
    element_poisson_ratio: FloatArray | None = None
    if callable(poisson_ratio):
        element_poisson_ratio = _modulus_function_values(
            poisson_ratio, modulus, "poisson_ratio", finite_rows=None
        )
    elif poisson_ratio is not None:
        element_poisson_ratio = fixed_values["poisson_ratio"]
    # Step 4 onward: the tube evaluation. Rows without movable coordinates share one geometry,
    # so the fixed-geometry tube evaluation applies unchanged.
    if number_movable == 0:
        return _evaluate_tubes(
            definition,
            radius,
            thickness,
            modulus,
            element_density,
            element_yield_strength,
            material_feasibility_estimator,
            material_feasibility_estimator_batch,
            condition_method,
            False,
            nonfinite_material_policy=nonfinite_material_policy,
            poisson_ratio=element_poisson_ratio,
            score_empty_batch=False,
        )
    return _evaluate_tubes_with_movable_nodes(
        definition,
        radius,
        thickness,
        modulus,
        element_density,
        element_yield_strength,
        coordinates,
        material_feasibility_estimator,
        material_feasibility_estimator_batch,
        condition_method,
        nonfinite_material_policy=nonfinite_material_policy,
        poisson_ratio=element_poisson_ratio,
    )


def truss_performance_names(
    definition: TrussApplicationDefinition,
    *,
    normalized_stress: bool = False,
    local_buckling: bool = False,
) -> tuple[str, ...]:
    """Return the performance column names of the truss evaluators.

    The tube evaluators return exactly this layout with ``normalized_stress=True``, and with
    ``local_buckling=True`` when they receive a Poisson ratio. :func:`evaluate_movable_node_truss`
    uses physical stress names and omits the columns whose properties are absent; its
    ``metadata`` holds the names of the returned columns.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Definition whose connectivity sets the element count.
    normalized_stress : bool, default=False
        True names stress-to-yield ratios (``stress_to_yield_ratio[i]``); False names physical
        stresses (``stress[i]``).
    local_buckling : bool, default=False
        True appends one ``local_buckling_ratio[i]`` name per element.

    Returns
    -------
    tuple[str, ...]
        ``displacement_in_load_direction``, ``mass``, one stress name per element, one
        ``buckling_ratio[i]`` per element, and, with ``local_buckling``, one
        ``local_buckling_ratio[i]`` per element. Element indices ``i`` start at zero.
    """
    elements = range(_number_elements(definition))
    names = ["displacement_in_load_direction", "mass"]
    stress_name = "stress_to_yield_ratio" if normalized_stress else "stress"
    names.extend(f"{stress_name}[{index}]" for index in elements)
    names.extend(f"buckling_ratio[{index}]" for index in elements)
    if local_buckling:
        names.extend(f"local_buckling_ratio[{index}]" for index in elements)
    return tuple(names)


def two_bar_definition(*, load: float = -60_000.0) -> TrussApplicationDefinition:
    """Return the planar two-bar truss with a vertical load at its free node.

    Two bars join the fixed nodes (0, 0) and (0, 1) to the free node (1, 0.5).

    Parameters
    ----------
    load : float, default=-60000.0
        Finite vertical force at the free node; a negative value acts downward.

    Returns
    -------
    TrussApplicationDefinition
        Three nodes and two elements; the first two nodes are fixed.

    Raises
    ------
    ValueError
        If ``load`` is not finite.
    """
    return TrussApplicationDefinition(
        node_positions=np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]]),
        prescribed_displacements=np.array([[True, True], [True, True], [False, False]]),
        node_forces=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, load]]),
        connectivity=np.array([[0, 2], [1, 2]], dtype=np.int64),
    )


def _evaluate_tubes(
    definition: TrussApplicationDefinition,
    radius: FloatArray,
    thickness: FloatArray,
    modulus: FloatArray,
    density: FloatArray,
    yield_strength: FloatArray,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None,
    condition_method: ConditionMethod,
    stacked_solve: bool,
    *,
    nonfinite_material_policy: NonfiniteMaterialPolicy,
    poisson_ratio: FloatArray | None = None,
    score_empty_batch: bool = True,
) -> MappingResult:
    """Evaluate tube designs, given as sample-by-element matrices, on the fixed geometry.

    The function prepares the geometry once, stores the geometry deficits, and solves each kept
    design, or the stack of kept designs. It scores the materials last, for every design, so the
    scores never gate a solve.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Tube and material properties, one row per design. Radius, thickness, and modulus are
        finite. Density and yield strength from a material function can be nonfinite.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable or None
        Per-design and batch estimator forms, as in :func:`evaluate_truss_bar_properties`.
    condition_method : {"exact", "hager-higham-estimate"}
        Validated condition-number method of each equilibrium solve.
    stacked_solve : bool
        Solve the kept designs as one stack. Requires ``condition_method="exact"``.
    nonfinite_material_policy : {"raise", "reject"}
        Validated policy, applied by :func:`_material_scores`.
    poisson_ratio : ndarray of shape (n_samples, n_elements) or None, default=None
        Poisson ratio of every element. None omits the local buckling columns. Only the kept rows
        are used.
    score_empty_batch : bool, default=True
        False calls no estimator for an empty batch. The material columns stay either way.

    Returns
    -------
    MappingResult
        The result of :func:`evaluate_truss_bar_properties`. With ``poisson_ratio``, the
        performance ends with the local buckling ratios.

    Raises
    ------
    TypeError
        If ``stacked_solve`` is not a Boolean.
    ValueError
        If ``stacked_solve`` is True with another condition method than ``"exact"``, both
        estimator forms are given, or an estimator result is invalid. Also if a Poisson ratio of
        a kept design is not finite with magnitude below one, and for a range failure.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.
    """
    names = truss_performance_names(
        definition, normalized_stress=True, local_buckling=poisson_ratio is not None
    )
    number_samples, number_elements = radius.shape
    if not isinstance(stacked_solve, bool):
        raise TypeError("stacked_solve must be True or False")
    if stacked_solve and condition_method != "exact":
        raise ValueError("stacked_solve requires condition_method='exact'")
    has_material = _validate_estimator_pair(
        material_feasibility_estimator, material_feasibility_estimator_batch
    )
    # Step 1: fixed geometry, loads, and supports. Unit areas and moduli only build a model
    # that validates them once; they do not matter.
    unit = np.ones(number_elements)
    shared = _model(definition, unit, unit)
    geometry = prepare_truss_geometry(shared)
    lengths = geometry.lengths
    # Steps 2 and 3: geometry deficits and section formulas, then the kept designs: those with
    # valid values and a physical tube in every element.
    feasibility, sections, valid = _tube_feasibility(
        radius,
        thickness,
        modulus,
        density,
        yield_strength,
        material_columns=number_elements if has_material else 0,
    )
    performance = np.full((number_samples, len(names)), np.inf)
    area, inertia = sections.area[valid], sections.moment_of_inertia[valid]
    critical_stress = (
        None
        if poisson_ratio is None
        else _local_buckling_critical_stress(
            radius[valid], thickness[valid], modulus[valid], poisson_ratio[valid]
        )
    )
    with np.errstate(over="ignore", under="ignore"):
        euler_load = np.pi**2 * modulus[valid] * inertia / lengths**2
    _require_positive_finite(euler_load, "Euler load")
    mass = np.sum(density[valid] * area * lengths, axis=1)
    # Step 4: one equilibrium solve per kept design. Step 3 checked that its areas and moduli
    # are positive and finite, so the solve needs no per-design model. The optional stack
    # solves all kept designs first; the loop then reads each outcome in row order.
    forces = shared.node_forces
    prescribed = np.asarray(shared.prescribed_displacements, dtype=np.float64)
    stack = (
        _solve_truss_stack(geometry, area, modulus[valid], forces, prescribed)
        if stacked_solve
        else None
    )
    for position, index in enumerate(valid.tolist()):
        if stack is None or stack.per_design[position]:
            try:
                result = _solve_truss(
                    geometry,
                    area[position],
                    modulus[index],
                    forces,
                    prescribed,
                    condition_method,
                    warning_stacklevel=2,
                )
            except TrussDesignRejectedError:
                continue
            displacements, axial_force, stress = (
                result.displacements,
                result.axial_force,
                result.stress,
            )
        else:
            if stack.warns[position]:
                warnings.warn(_CONDITIONING_WARNING, RuntimeWarning, stacklevel=1)
            if stack.rejected[position]:
                continue
            displacements, axial_force, stress = (
                stack.displacements[position],
                stack.axial_force[position],
                stack.stress[position],
            )
        feasibility[index, -1] = -np.inf
        measures = [
            [_load_direction_displacement(displacements, definition.node_forces)],
            [mass[position]],
            np.abs(stress) / yield_strength[index],
            np.maximum(-axial_force, 0.0) / euler_load[position],
        ]
        if critical_stress is not None:
            measures.append(np.maximum(-stress, 0.0) / critical_stress[position])
        performance[index] = np.concatenate(measures)
        _require_finite_performance(performance[index], names)
    # Step 5: material scores, from one batch call or from one call per design. An empty
    # batch without scoring keeps its (0, n_elements) material columns.
    if number_samples or score_empty_batch:
        scores = _material_scores(
            modulus,
            density,
            material_feasibility_estimator,
            material_feasibility_estimator_batch,
            nonfinite_material_policy,
        )
        if scores is not None:
            feasibility[:, number_elements:-1] = scores
    return MappingResult(performance, feasibility, names)


def _evaluate_tubes_with_movable_nodes(
    definition: TrussApplicationDefinition,
    radius: FloatArray,
    thickness: FloatArray,
    modulus: FloatArray,
    density: FloatArray,
    yield_strength: FloatArray,
    coordinates: FloatArray,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None,
    condition_method: ConditionMethod,
    *,
    nonfinite_material_policy: NonfiniteMaterialPolicy,
    poisson_ratio: FloatArray | None,
) -> MappingResult:
    """Evaluate tube designs whose rows also set the movable node coordinates.

    The steps follow :func:`_evaluate_tubes`, except that each kept design builds its own
    geometry, so a geometry or equilibrium rejection rejects only that design. The Euler load
    depends on the bar lengths of each design, so its range check follows the solve of that
    design. An empty batch calls no estimator.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, connectivity, loads, and supports.
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Tube and material properties, as in :func:`_evaluate_tubes`.
    coordinates : ndarray of shape (n_samples, n_movable_coordinates)
        Finite movable coordinates of each design, in the order of
        :func:`movable_node_positions`.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable or None
        Estimator forms, as in :func:`_evaluate_tubes`.
    condition_method : {"exact", "hager-higham-estimate"}
        Validated condition-number method of each equilibrium solve.
    nonfinite_material_policy : {"raise", "reject"}
        Validated policy, applied by :func:`_material_scores`.
    poisson_ratio : ndarray of shape (n_samples, n_elements) or None
        Poisson ratio of every element, or None to omit the local buckling columns.

    Returns
    -------
    MappingResult
        The result of :func:`evaluate_truss_bar_properties_movable_nodes`.

    Raises
    ------
    ValueError
        For an invalid estimator result, a Poisson ratio of a kept design that is not finite
        with magnitude below one, or a range failure.
    """
    names = truss_performance_names(
        definition, normalized_stress=True, local_buckling=poisson_ratio is not None
    )
    number_samples, number_elements = radius.shape
    has_material = _validate_estimator_pair(
        material_feasibility_estimator, material_feasibility_estimator_batch
    )
    # Step 1: loads and supports, validated once for the batch. The placeholder coordinates of
    # this model do not matter, because every design supplies its own geometry.
    unit = np.ones(number_elements)
    shared = TrussModel(
        np.nan_to_num(definition.node_positions, nan=0.0),
        definition.connectivity,
        unit,
        unit,
        definition.node_forces,
        definition.prescribed_displacements,
    )
    fixed_dofs = ~np.isnan(shared.prescribed_displacements.reshape(-1))
    prescribed = np.asarray(shared.prescribed_displacements, dtype=np.float64)
    # Steps 2 and 3: geometry deficits, section formulas, and the kept designs.
    feasibility, sections, valid = _tube_feasibility(
        radius,
        thickness,
        modulus,
        density,
        yield_strength,
        material_columns=number_elements if has_material else 0,
    )
    performance = np.full((number_samples, len(names)), np.inf)
    area, inertia = sections.area[valid], sections.moment_of_inertia[valid]
    critical_stress = (
        None
        if poisson_ratio is None
        else _local_buckling_critical_stress(
            radius[valid], thickness[valid], modulus[valid], poisson_ratio[valid]
        )
    )
    # Step 4: one geometry and one equilibrium solve per kept design. The shared fill rule
    # builds the complete node coordinates of the kept designs.
    geometries = movable_node_positions(coordinates[valid], definition)
    for position, index in enumerate(valid.tolist()):
        try:
            geometry = TrussGeometry(geometries[position], definition.connectivity, fixed_dofs)
            result = _solve_truss(
                geometry,
                area[position],
                modulus[index],
                shared.node_forces,
                prescribed,
                condition_method,
                warning_stacklevel=2,
            )
        except TrussDesignRejectedError:
            continue
        lengths = geometry.lengths
        # The range check below is the signal for an out-of-range Euler load.
        with np.errstate(over="ignore", under="ignore"):
            euler_load = np.pi**2 * modulus[index] * inertia[position] / lengths**2
        _require_positive_finite(euler_load, "Euler load")
        feasibility[index, -1] = -np.inf
        measures = [
            [_load_direction_displacement(result.displacements, definition.node_forces)],
            [np.sum(density[index] * area[position] * lengths)],
            np.abs(result.stress) / yield_strength[index],
            np.maximum(-result.axial_force, 0.0) / euler_load,
        ]
        if critical_stress is not None:
            measures.append(np.maximum(-result.stress, 0.0) / critical_stress[position])
        performance[index] = np.concatenate(measures)
        _require_finite_performance(performance[index], names)
    # Step 5: material scores, from one batch call or from one call per design. An empty
    # batch calls no estimator and keeps its (0, n_elements) material columns.
    if number_samples:
        scores = _material_scores(
            modulus,
            density,
            material_feasibility_estimator,
            material_feasibility_estimator_batch,
            nonfinite_material_policy,
        )
        if scores is not None:
            feasibility[:, number_elements:-1] = scores
    return MappingResult(performance, feasibility, names)


def _tube_feasibility(
    radius: FloatArray,
    thickness: FloatArray,
    modulus: FloatArray,
    density: FloatArray,
    yield_strength: FloatArray,
    *,
    material_columns: int,
) -> tuple[FloatArray, TubeSectionProperties, IntArray]:
    """Return the geometry deficits, the section values, and the kept designs.

    Parameters
    ----------
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Tube and material properties of every element in every design.
    material_columns : int
        Number of material-score columns between the geometry deficits and the
        structural-rejection column: ``n_elements`` with an estimator, else zero.

    Returns
    -------
    feasibility : ndarray of shape (n_samples, n_elements + material_columns + 1)
        Physical feasibility matrix. The first ``n_elements`` columns hold the geometry deficits,
        with ``+inf`` for an invalid primitive value. The material columns are unset. The last
        column is ``+inf`` until a solve is accepted.
    sections : TubeSectionProperties
        Section values of :func:`tube_section_properties`.
    kept : ndarray of int64
        Increasing indices of the designs whose geometry deficits are all at or below zero.

    Raises
    ------
    ValueError
        If the area or second moment of area of a valid section is not positive and finite.
    """
    number_samples, number_elements = radius.shape
    sections = tube_section_properties(radius, thickness)
    invalid_material = (
        ~_is_positive_finite(modulus)
        | ~_is_positive_finite(density)
        | ~_is_positive_finite(yield_strength)
    )
    feasibility = np.empty(
        (number_samples, number_elements + material_columns + 1), dtype=np.float64
    )
    feasibility[:, :number_elements] = np.where(invalid_material, np.inf, sections.geometry_deficit)
    feasibility[:, -1] = np.inf
    kept = np.flatnonzero(np.all(feasibility[:, :number_elements] <= 0.0, axis=1))
    return feasibility, sections, kept


def _local_buckling_critical_stress(
    radius: FloatArray, thickness: FloatArray, modulus: FloatArray, poisson_ratio: FloatArray
) -> FloatArray:
    """Check the Poisson ratios and return the local buckling critical stress.

    Parameters
    ----------
    radius, thickness, modulus : ndarray
        Positive finite outer radius, wall thickness, and Young's modulus of the kept elements.
    poisson_ratio : ndarray
        Poisson ratio of the same elements.

    Returns
    -------
    ndarray
        ``sigma_local`` of the module docstring, positive and finite, in the units of the modulus.

    Raises
    ------
    ValueError
        If a Poisson ratio is not finite with magnitude below one, or if a critical stress is not
        positive and finite.
    """
    if not np.all(np.isfinite(poisson_ratio) & (np.abs(poisson_ratio) < 1.0)):
        raise ValueError(_POISSON_RATIO_MESSAGE)
    # The range check below is the signal for an out-of-range critical stress.
    with np.errstate(over="ignore", under="ignore"):
        critical = modulus / np.sqrt(3.0 * (1.0 - poisson_ratio**2)) * (thickness / radius)
    _require_positive_finite(critical, "local buckling critical stress")
    return critical


def _validate_estimator_pair(
    material_feasibility_estimator: MaterialFeasibilityEstimator | None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None,
) -> bool:
    """Raise ValueError when both estimator forms are given; report whether one is given.

    Parameters
    ----------
    material_feasibility_estimator, material_feasibility_estimator_batch : callable or None
        Per-design and batch forms of the material-feasibility estimator.

    Returns
    -------
    bool
        True when one form is given, so the result has material-score columns. Only None omits
        them; a callable whose Boolean value is false still counts.
    """
    if (
        material_feasibility_estimator is not None
        and material_feasibility_estimator_batch is not None
    ):
        raise ValueError(
            "supply material_feasibility_estimator or material_feasibility_estimator_batch, "
            "not both"
        )
    return (
        material_feasibility_estimator is not None
        or material_feasibility_estimator_batch is not None
    )


def _modulus_function_values(
    function: ModulusFunction,
    modulus: FloatArray,
    name: str,
    *,
    finite_rows: NDArray[np.bool_] | None,
) -> FloatArray:
    """Call a material function of Young's modulus once and check its values.

    Parameters
    ----------
    function : ModulusFunction
        Material relation; it receives a copy of ``modulus``.
    modulus : ndarray of shape (n_samples, n_elements)
        Young's modulus of every element in every design.
    name : str
        Property name used in the error messages, such as ``"density"``.
    finite_rows : ndarray of bool of shape (n_samples,) or None
        Rows whose values must be finite. None checks no row.

    Returns
    -------
    ndarray of shape (n_samples, n_elements)
        Real property values. They can be nonfinite or nonpositive outside ``finite_rows``. An
        empty batch gives an empty matrix without a call.

    Raises
    ------
    ValueError
        If the result does not have the modulus shape or is complex, or if a value in
        ``finite_rows`` is not finite.

    Notes
    -----
    The copy keeps a function that writes into its input from changing the designs or the input
    of the next function.
    """
    if not len(modulus):
        return np.empty(modulus.shape)
    returned = np.asarray(function(modulus.copy()))
    if returned.shape != modulus.shape or np.iscomplexobj(returned):
        raise ValueError(f"{name} function must return one value per sample and element")
    values = as_float_array(returned, name=f"{name} function")
    if finite_rows is not None and np.any(~np.isfinite(values[finite_rows])):
        raise ValueError(f"{name} function must return finite values")
    return values


def _material_scores(
    modulus: FloatArray,
    density: FloatArray,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None,
    material_feasibility_estimator_batch: MaterialFeasibilityEstimator | None,
    nonfinite_material_policy: NonfiniteMaterialPolicy,
) -> FloatArray | None:
    """Call the supplied material-feasibility estimator and apply the nonfinite policy.

    Parameters
    ----------
    modulus, density : ndarray of shape (n_samples, n_elements)
        Young's modulus and density of every element in every design.
    material_feasibility_estimator : callable or None
        Called once per design as ``estimator(modulus_row, density_row)``; it returns one real
        score per element.
    material_feasibility_estimator_batch : callable or None
        Called once as ``estimator(modulus, density)``; it returns a real
        ``(n_samples, n_elements)`` score matrix. At most one of the two forms is given.
    nonfinite_material_policy : {"raise", "reject"}
        ``"raise"`` treats a nonfinite score as an invalid result. ``"reject"`` maps NaN to
        ``+inf`` and keeps ``+inf`` and ``-inf``.

    Returns
    -------
    ndarray of shape (n_samples, n_elements) or None
        Material scores, never NaN. Under ``"raise"`` every value is finite. None when no
        estimator is given.

    Raises
    ------
    ValueError
        If a result is complex or has the wrong size, or, under ``"raise"``, if a score is not
        finite. The message names the estimator form.
    """
    number_samples, number_elements = modulus.shape
    requirement = "one finite score" if nonfinite_material_policy == "raise" else "one score"
    if material_feasibility_estimator_batch is not None:
        scores = as_float_array(
            material_feasibility_estimator_batch(modulus, density),
            name="material_feasibility_estimator_batch",
        )
        if scores.shape != (number_samples, number_elements) or (
            nonfinite_material_policy == "raise" and np.any(~np.isfinite(scores))
        ):
            raise ValueError(
                f"material_feasibility_estimator_batch must return {requirement} per sample "
                "and element"
            )
    elif material_feasibility_estimator is not None:
        scores = np.empty((number_samples, number_elements))
        for index in range(number_samples):
            score = as_float_array(
                material_feasibility_estimator(modulus[index], density[index]),
                name="material_feasibility_estimator",
            ).reshape(-1)
            if score.size != number_elements or (
                nonfinite_material_policy == "raise" and np.any(~np.isfinite(score))
            ):
                raise ValueError(
                    f"material_feasibility_estimator must return {requirement} per element"
                )
            scores[index] = score
    else:
        return None
    # Under "raise" every score is finite here, so this mapping changes nothing.
    return np.where(np.isnan(scores), np.inf, scores)


def _validate_nonfinite_material_policy(
    nonfinite_material_policy: str,
) -> NonfiniteMaterialPolicy:
    """Return the canonical policy that ``nonfinite_material_policy`` names.

    Names follow the choice-name rule of :mod:`designoptpy.core.choices`. Raises ValueError for a
    name other than ``"raise"`` or ``"reject"``.
    """
    return parse_choice(
        nonfinite_material_policy, NONFINITE_MATERIAL_POLICIES, name="nonfinite_material_policy"
    )


def _model(
    definition: TrussApplicationDefinition, area: FloatArray, modulus: FloatArray
) -> TrussModel:
    """Return the validated model of a fixed-coordinate definition with these areas and moduli.

    ``area`` and ``modulus`` hold one positive finite value per element. The construction of
    :class:`~designoptpy.truss.analysis.TrussModel` raises ValueError for invalid values.
    """
    return TrussModel(
        definition.node_positions,
        definition.connectivity,
        area,
        modulus,
        definition.node_forces,
        definition.prescribed_displacements,
    )


def _number_elements(definition: TrussApplicationDefinition) -> int:
    """Return the element count: one connectivity row per bar."""
    return int(definition.connectivity.shape[0])


def _load_direction_displacement(displacements: FloatArray, forces: FloatArray) -> float:
    """Return the load-direction displacement of the module docstring.

    Parameters
    ----------
    displacements, forces : ndarray of shape (n_nodes, n_dimensions)
        Solved nodal displacements and applied nodal forces.

    Returns
    -------
    float
        ``dot(force, displacement) / norm(force)`` over all nodal coordinates, in length units.
        Zero when every force is zero.

    Notes
    -----
    The forces are divided by their largest magnitude before the norm. The scaled entries lie in
    ``[-1, 1]``, so their squares cannot overflow, and the largest square is one, so the sum cannot
    underflow to zero.
    """
    force = forces.reshape(-1)
    scale = float(np.max(np.abs(force)))
    if scale == 0.0:
        return 0.0
    direction = force / scale
    direction = direction / np.linalg.norm(direction)
    return float(displacements.reshape(-1) @ direction)


def _is_positive_finite(values: FloatArray) -> NDArray[np.bool_]:
    """Return a Boolean array that is True where a value is finite and above zero."""
    return np.isfinite(values) & (values > 0.0)


def _require_positive_finite(values: FloatArray, name: str) -> None:
    """Raise ValueError, naming the quantity ``name``, unless every value is positive and finite.

    The inputs of these formulas are valid, so such a value is a range failure (see the module
    docstring).
    """
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError(f"{name} is outside the positive finite double range")


def _require_finite_performance(row: FloatArray, names: tuple[str, ...]) -> None:
    """Raise ValueError that names the first performance column of ``row`` that is not finite.

    An evaluated design has passed the geometry and equilibrium checks, so such a value is a range
    failure, not a model rejection.
    """
    invalid = np.flatnonzero(~np.isfinite(row))
    if invalid.size:
        raise ValueError(f"truss performance {names[invalid[0]]} is not finite")


def _tube_triplets(designs: ArrayLike, number_elements: int) -> FloatArray:
    """Split radius, thickness, and modulus design triplets into sample-by-element matrices.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * number_elements)
        Finite ``radius, thickness, modulus`` triplets, one per element. Nonpositive values are
        kept; :func:`_evaluate_tubes` rejects their rows.
    number_elements : int
        Number of truss elements.

    Returns
    -------
    ndarray of shape (3, n_samples, number_elements)
        Radius, thickness, and modulus matrices, in this order along the first axis.

    Raises
    ------
    ValueError
        If ``designs`` is not a two-dimensional array of finite values with three values per
        element.
    """
    samples = _finite_design_blocks(designs, block_count=3 * number_elements)
    if samples.shape[1] != 3 * number_elements:
        raise ValueError("designs must contain radius, thickness, and modulus per element")
    return np.moveaxis(samples.reshape(-1, number_elements, 3), 2, 0)


def _finite_design_blocks(value: ArrayLike, *, block_count: int) -> FloatArray:
    """Validate finite design rows whose length is a multiple of ``block_count``.

    Parameters
    ----------
    value : array_like of shape (n_samples, n_columns)
        Design matrix, one design per row.
    block_count : int
        Positive number that must divide ``n_columns``.

    Returns
    -------
    ndarray of shape (n_samples, n_columns)
        Validated ``float64`` designs. Nonpositive values are kept.

    Raises
    ------
    ValueError
        If ``value`` is not real and two-dimensional, has no columns, has a column count that is
        not a multiple of ``block_count``, or holds NaN or infinity.
    """
    samples = as_samples(value, name="designs")
    if samples.shape[1] == 0 or samples.shape[1] % block_count != 0:
        raise ValueError(f"designs must contain finite blocks divisible by {block_count}")
    return samples


def _element_property(value: ArrayLike, rows: int, columns: int, name: str) -> FloatArray:
    """Check a positive fixed property and repeat it to a ``(rows, columns)`` matrix.

    Parameters
    ----------
    value : float or array_like
        Positive finite scalar, ``(columns,)`` vector, or ``(rows, columns)`` matrix.
    rows, columns : int
        Number of designs and number of elements.
    name : str
        Argument name used in error messages.

    Returns
    -------
    ndarray of shape (rows, columns)
        Property value of each element in each design.

    Raises
    ------
    ValueError
        If a value is not finite or not positive, also when ``rows`` is zero, or the shape is
        none of the three accepted forms.
    """
    array = as_float_array(value, name=name)
    if np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return _expand_element_values(array, rows, columns, name)


def _poisson_ratio_property(value: ArrayLike, rows: int, columns: int) -> FloatArray:
    """Check a fixed Poisson ratio and repeat it to a ``(rows, columns)`` matrix.

    Parameters
    ----------
    value : float or array_like
        Scalar, ``(columns,)`` vector, or ``(rows, columns)`` matrix, with every value finite and
        in the open interval (-1, 1).
    rows, columns : int
        Number of designs and number of elements.

    Returns
    -------
    ndarray of shape (rows, columns)
        Poisson ratio of each element in each design.

    Raises
    ------
    ValueError
        If a value is not finite with magnitude below one, also when ``rows`` is zero, or the
        shape is none of the three accepted forms.
    """
    array = as_float_array(value, name="poisson_ratio")
    if not np.all(np.isfinite(array) & (np.abs(array) < 1.0)):
        raise ValueError(_POISSON_RATIO_MESSAGE)
    return _expand_element_values(array, rows, columns, "poisson_ratio")


def _expand_element_values(array: FloatArray, rows: int, columns: int, name: str) -> FloatArray:
    """Repeat a validated scalar or element vector to a ``(rows, columns)`` matrix.

    ``array`` holds one entry, a ``(columns,)`` vector, or a ``(rows, columns)`` matrix, which is
    returned unchanged. Raises ValueError, naming ``name``, for any other shape.
    """
    if array.size == 1:
        return np.full((rows, columns), float(array.reshape(-1)[0]))
    if array.shape == (columns,):
        return np.repeat(array[None, :], rows, axis=0)
    if array.shape != (rows, columns):
        raise ValueError(f"{name} must be scalar, element-sized, or sample-by-element")
    return array
