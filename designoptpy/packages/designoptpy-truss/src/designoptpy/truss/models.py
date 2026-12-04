# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate truss designs with variable tube dimensions, materials, or node positions.

The evaluators return displacement, mass, stress, buckling, and physical feasibility measures
as a :class:`~designoptpy.core.mapping.MappingResult`, so an evaluator can serve directly as a
mapping. The models take the geometry as data, so no solver script needs duplication. Each
design uses the direct-stiffness solver with its material or geometry values. The tube
evaluators prepare a fixed geometry once per call; each design rebuilds material stiffness.
With movable coordinates, each design prepares its own geometry.
:func:`tube_section_properties` exposes the hollow circular section formulas that the tube
evaluators use: area, second moment of area, and wall deficit.
:func:`movable_node_positions` fills the NaN (movable) coordinates of a base geometry with the
values of each design row. The movable-node evaluators use it, so one fill rule exists.
:func:`evaluate_truss_bar_properties_movable_nodes` takes the tube properties of every bar and
the movable node coordinates in one design row. Its density, yield strength, and Poisson ratio
can be functions of Young's modulus (:data:`ModulusFunction`). With a Poisson ratio, it adds the
local (thin-shell) buckling ratio of each tube wall.

A design that the model cannot evaluate keeps ``+inf`` in every performance column and in its
structural-rejection physical feasibility column. The other designs in the batch keep their
responses. This is a model rejection signal.

Supported input domain: ordinary engineering magnitudes in double precision, the same domain as
:mod:`designoptpy.truss.analysis`. Formulas are written in their plain form. A performance value
that is not finite raises ValueError that names the quantity.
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
    """Store geometry, supports, and loads shared by truss application models.

    Attributes
    ----------
    node_positions : ndarray of shape (n_nodes, n_dimensions)
        Node coordinates. Movable-node models use NaN at optimized coordinates.
    prescribed_displacements : ndarray
        Prescribed values or a Boolean fixed/free mask accepted by
        :class:`~designoptpy.truss.analysis.TrussModel`.
    node_forces : ndarray of shape (n_nodes, n_dimensions)
        Applied nodal forces in units consistent with the geometry and modulus.
    connectivity : ndarray of shape (n_elements, 2)
        Start/end node indices starting at zero for the first node.

    Raises
    ------
    ValueError
        If coordinates, loads, supports, or connectivity have invalid shapes or domains.

    Notes
    -----
    The definition validates source values at construction, including empty evaluation
    workflows. NaN node coordinates remain placeholders for movable-node designs.
    """

    node_positions: FloatArray
    prescribed_displacements: FloatArray | NDArray[np.bool_]
    node_forces: FloatArray
    connectivity: IntArray

    def __post_init__(self) -> None:
        """Validate physical source data even when no designs will be evaluated.

        No call-time inputs.

        The method reads node positions, forces, prescribed displacements, and connectivity.
        Position rows are nonempty and may use NaN for movable coordinates. Force rows
        are finite and match positions. Supports are matching Boolean masks or finite
        values with NaN for free coordinates. Connectivity contains at least one pair
        of distinct valid node indices. Read-only copies preserve source data before
        any candidate design fills the movable coordinates.

        Returns
        -------
        None
            No return value.
        """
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
    """Store the area, second moment of area, and wall deficit of hollow circular sections.

    :func:`tube_section_properties` returns this record. Every array has the shape of the
    radius and thickness inputs, and entry ``k`` of each array describes the section of entry
    ``k`` of the inputs.

    Attributes
    ----------
    area : ndarray
        Section area ``pi * t * (2 * r - t)`` in length squared. NaN (unavailable) where
        ``geometry_deficit`` is positive.
    moment_of_inertia : ndarray
        Second moment of area about a diameter, ``area * (r**2 + (r - t)**2) / 4``, in length
        to the fourth power. NaN (unavailable) where ``geometry_deficit`` is positive.
    geometry_deficit : ndarray
        Wall deficit ``t - r``. A value at or below zero is a valid section. ``+inf`` marks an
        invalid primitive dimension: a radius or thickness that is not positive and finite.
    """

    area: FloatArray
    moment_of_inertia: FloatArray
    geometry_deficit: FloatArray


def tube_section_properties(radius: ArrayLike, thickness: ArrayLike) -> TubeSectionProperties:
    """Return the area, second moment of area, and wall deficit of hollow circular sections.

    A hollow circular section, or tube, has an outer radius ``r`` and a wall thickness ``t``.
    The function evaluates each pair of corresponding entries separately. The tube evaluators
    of this module use the same formulas.

    Parameters
    ----------
    radius, thickness : array_like
        Outer radius and wall thickness: real arrays of equal shape in one length unit. Any
        shape is accepted, including scalars and empty arrays. NaN, infinity, zero, and
        negative values are accepted. They mark an invalid primitive dimension, not an error.

    Returns
    -------
    TubeSectionProperties
        Three arrays with the input shape:

        - ``geometry_deficit`` is ``t - r``, or ``+inf`` where ``r`` or ``t`` is not positive
          and finite. An entry is a valid section when this deficit is at or below zero.
        - ``area`` and ``moment_of_inertia`` hold the section values of the valid entries and
          NaN (unavailable) for every other entry.

        A wall equal to the radius (``t == r``) is a solid circular bar and is a valid section.

    Raises
    ------
    ValueError
        If an input is complex, or if the two shapes differ (the function does not broadcast).
        Also if the area or the second moment of area of a valid section is not positive and
        finite. The message names the quantity.

    Notes
    -----
    The area is the outer circle minus the concentric inner circle of radius ``r - t``:
    ``pi * (r**2 - (r - t)**2) = pi * t * (2 * r - t)``. The factored form avoids the
    cancellation of two nearly equal squared radii for a thin wall. The second moment of area
    is the integral of the squared distance from a bending axis through the section center
    (a diameter). For the tube it is ``pi * (r**4 - (r - t)**4) / 4``, written as
    ``area * (r**2 + (r - t)**2) / 4``. Bending and buckling checks use it.

    A wall thicker than the radius gives a negative inner radius, so the formulas would
    describe a fictitious annulus. The positive deficit reports this condition, and the
    properties are unavailable. NaN, infinity, or a nonpositive value is not a dimension of a
    physical tube, so its deficit is ``+inf`` instead of a number.

    Supported numeric domain: ordinary engineering magnitudes in double precision. The
    formulas use their plain form. A valid section whose area or second moment of area
    overflows or underflows raises ValueError. The function never returns an infinite or zero
    property, because an infinite second moment of area would give a compressed bar zero
    buckling demand. For example, ``r = 1e155`` and ``t = 1e-155`` give the finite area
    ``2 * pi`` but an infinite second moment of area, so the call raises.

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
    """Evaluate variable tube geometry and material properties per truss bar.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5 * n_elements)
        Finite consecutive ``radius, thickness, modulus, density, yield_strength`` values for
        every element. Radius and thickness use length units. Modulus and yield strength use
        force-per-area units. Density uses mass per volume. Keep all units consistent with
        the definition. A nonpositive value is a physically impossible design: only its row
        is rejected. NaN or infinity raises ValueError.
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    material_feasibility_estimator : callable, optional
        Called as ``estimator(modulus, density)`` for each design and must return one real
        score per element. Nonpositive scores satisfy the material conditions. A score must be
        finite, unless ``nonfinite_material_policy="reject"`` (see there). Only ``None`` omits
        this output group; a callable object whose Boolean value is false still counts.
    material_feasibility_estimator_batch : callable, optional
        Batch form of the material estimator: called once as ``estimator(modulus, density)``
        with the ``(n_samples, n_elements)`` matrices of the batch, and must return real
        scores of the same shape, finite unless ``nonfinite_material_policy="reject"``. One
        call replaces ``n_samples`` calls of the per-design form. Each row must get the score
        that it would get alone; an estimator that normalizes over the batch would change the
        scores. Supply at most one of the two forms.
    nonfinite_material_policy : {"raise", "reject"}, default="raise"
        Treatment of a nonfinite material score. ``"raise"`` raises ValueError. ``"reject"``
        stores ``+inf`` for a NaN or ``+inf`` score, so that element's material condition is
        violated and its design is physically infeasible; ``-inf`` stays a satisfied condition.
        Nothing else changes: the score still does not gate the solve, so the design keeps its
        structural responses, and the other designs continue. A wrongly shaped or complex
        result still raises. The default raises because a NaN score usually means a broken
        estimator; raising finds it. Use ``"reject"`` when the estimator marks an undefined
        material with NaN or ``+inf``, for example a lookup outside its table.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        Condition-number method of every equilibrium solve, passed to
        :func:`~designoptpy.truss.analysis.analyze_truss`. The estimate saves solves on large
        trusses. It is a lower bound, so a design near the rank limit can be accepted where the
        exact method rejects it, and a conditioning warning can be omitted.
    stacked_solve : bool, default=False
        Solve the equilibrium of all kept designs together, as one stack of dense systems.
        ``False`` solves one design at a time. The stack applies to a free system that takes
        the dense path of :func:`~designoptpy.truss.analysis.analyze_truss` (at most 100 free
        coordinates, 250 in three dimensions); a larger system is solved one design at a time
        also with ``True``. The stack removes the fixed cost of one solve per design, so it is
        much faster for many designs of a small truss. In one measurement, 200 two-bar designs
        took 323 ms one at a time and 7.6 ms stacked; with 96 free coordinates the stack was
        about 2.7 times faster. Tradeoff: the summation order and the
        LAPACK routines differ. Responses therefore change by rounding error amplified by the
        condition number of the design: a well-conditioned design changes in its last digits,
        a design with the conditioning warning can change in its fourth digit, and a design
        within rounding of a rejection or warning limit can change its status. The option
        requires ``condition_method="exact"``. The Notes describe the mechanism.

    Returns
    -------
    MappingResult
        ``performance`` has shape ``(n_samples, 2 + 2 * n_elements)``: scalar load-direction
        displacement, total mass, absolute stress/yield-strength ratios, and
        compression/buckling ratios. ``physical_feasibility`` starts with one geometry
        deficit per element, optionally appends one material score per element, and ends
        with one structural-rejection column. The geometry deficit is ``thickness - radius``,
        or ``+inf`` when the radius, thickness, modulus, density, or yield strength of that
        element is not positive. ``metadata`` is the tuple of performance column names from
        :func:`truss_performance_names` with ``normalized_stress=True``. A design with a
        positive geometry deficit in any element, or whose equilibrium is rejected
        (:class:`~designoptpy.truss.analysis.TrussDesignRejectedError`), has ``+inf`` in every
        performance column and in the structural-rejection column. An evaluated design has
        ``-inf`` (satisfied) in the structural-rejection column. A positive material score
        does not skip the solve, so its row keeps its structural predictions. The other
        designs keep their responses.

    Raises
    ------
    ValueError
        If the design layout is invalid, a design value is NaN or infinite, both estimator
        forms are supplied, a material estimator returns an invalid result, or
        ``condition_method`` or ``nonfinite_material_policy`` is not a valid name. With the
        default policy, a nonfinite material score is an invalid result. Also if
        ``stacked_solve`` is true with a condition method other than ``"exact"``.
        Also if the tube section area or second moment of area of an element with a valid
        section is not positive and finite. Also if the Euler load of an evaluated design is not
        positive and finite. Also if a performance value of an evaluated design is not finite.
    TypeError
        If ``stacked_solve`` is not a Boolean.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.
        This geometry is shared by every design, so the whole call fails.

    Notes
    -----
    For each design, with outer radius ``r``, wall thickness ``t``, and bar length ``L``:

    - tube area ``A = pi t (2 r - t)``, the difference of outer and inner circle areas;
    - second moment of area ``I = A (r**2 + (r - t)**2) / 4``;
    - mass ``sum(density * A * L)``;
    - Euler load ``P = pi**2 E I / L**2``.

    The function solves linear equilibrium with these areas and moduli. It divides absolute
    stress by yield strength and compression force by the Euler load. Tension has zero
    buckling demand. The Euler estimate treats each element as an ideal straight elastic column
    with pinned ends. It is separate from the axial equilibrium solve and does not model
    post-buckling. This function does not assess local (thin-shell) buckling of the tube wall;
    :func:`evaluate_truss_bar_properties_movable_nodes` with a ``poisson_ratio`` does, also
    for a definition without movable coordinates.
    The factored area formula avoids subtracting nearly equal squared radii for thin walls.

    A wall thicker than the outer radius has no physical tube. Its inner radius ``r - t`` is
    negative, so the formulas above would describe a fictitious annulus, and ``t >= 2 r``
    would even give a nonpositive area. Such an element therefore gets no section values, and
    its design skips the solve. Its positive ``thickness - radius`` deficit and its ``+inf``
    performance report it as infeasible. A wall exactly equal to the radius is a solid bar and
    is evaluated.

    A nonpositive radius, thickness, modulus, density, or yield strength is also a
    physically impossible design, not a malformed input. Its element gets the geometry
    deficit ``+inf``, and its row skips the solve like a wall thicker than its radius. The
    other rows continue, so a design space with a zero bound cannot abort a batch. NaN or
    infinity is not a design value but a caller error, so it raises instead of hiding in
    the rejection signal. A positive material score leaves the structure well defined: the
    row keeps its true structural predictions, and the material column alone reports the
    violation. Placeholder values would mix "the model could not evaluate" with "a
    requirement is violated".

    The section and Euler formulas use their plain form. An element has a valid section when
    its radius and thickness are positive and its wall is no thicker than the radius. If the
    area or second moment of area of such an element leaves the positive double-precision
    range, the function raises ValueError that names the quantity. It does so even when
    another value rejects the design. An evaluated design whose Euler load leaves this range
    raises the same way. An overflowing second moment of area, for example, would otherwise
    give a compressed bar zero buckling demand, a false "safe" signal.

    The structural-rejection column carries every model rejection in physical feasibility.
    The ``+inf`` performance row alone is not a reliable signal. A lower-only performance
    limit, such as a minimum displacement, counts ``+inf`` as satisfied unless the conversion
    rejects positive infinity. A rejected equilibrium solve can have no other positive
    deficit, because its walls and material scores can be valid. The column is a deficit
    (nonpositive satisfies), so ``+inf`` rejects the design for every performance-limit
    direction. Evaluated designs use ``-inf``, the neutral value of a satisfied deficit. The
    check has no margin to report, and the value does not change the worst deficit of the row.

    The designs share geometry, supports, and loads; only the bar stiffness ``E A / L``
    changes. With ``stacked_solve=True``, the function therefore assembles the free stiffness
    matrices of all kept designs as one three-dimensional array, a stack. It runs the four
    solve steps of :func:`~designoptpy.truss.analysis.analyze_truss` on the stack, with one
    NumPy call per operation for a chunk of designs. For a truss with few free coordinates,
    one solve per design spends most of its time in the fixed cost of Python calls and
    sparse-matrix objects, not in arithmetic; the stack pays this cost once per chunk. The
    rejection rule, the limits, and the conditioning warning of each design stay the same.
    Warnings and errors appear in row order, as without the stack. A design that the stack
    cannot decide, such as one whose Cholesky factorization fails or whose values leave the
    finite range, is solved alone. Its error or rejection is then that of the per-design solve.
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
    """Evaluate radius/thickness/modulus designs with fixed density and yield strength.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Finite ``radius, thickness, modulus`` triplets, one per element. Radius and thickness
        use length units. Modulus uses force-per-area units. A nonpositive value rejects only
        its row, as in :func:`evaluate_truss_bar_properties`. NaN or infinity raises.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions. Coordinates must be finite.
    density, yield_strength : array_like
        Positive finite scalar, per-element vector, or sample-by-element matrix. Density uses
        mass per volume; yield strength uses force per area. Scalar and per-element values are
        validated even for an empty design batch.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable, optional
        As in :func:`evaluate_truss_bar_properties`.
    nonfinite_material_policy : {"raise", "reject"}, default="raise"
        As in :func:`evaluate_truss_bar_properties`: ``"reject"`` stores ``+inf`` for a NaN or
        ``+inf`` material score instead of raising.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        As in :func:`evaluate_truss_bar_properties`.
    stacked_solve : bool, default=False
        As in :func:`evaluate_truss_bar_properties`: solve all kept designs as one stack of
        dense systems. Responses change by rounding error amplified by the condition number.

    Returns
    -------
    MappingResult
        The measures, rejection rows, and metadata of :func:`evaluate_truss_bar_properties`
        with these fixed properties.

    Raises
    ------
    ValueError
        If designs, fixed properties, supplied scores, ``condition_method``, or
        ``nonfinite_material_policy`` are invalid.
        Also if ``stacked_solve`` is true with a condition method other than ``"exact"``.
        Also if a section
        quantity or Euler load of an evaluated design is not positive and finite. Also if a
        performance value of an evaluated design is not finite.
    TypeError
        If ``stacked_solve`` is not a Boolean.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.

    Notes
    -----
    Fixed density and yield strength are model parameters, not design values. A nonpositive
    parameter therefore raises for the whole call instead of rejecting rows. For density and
    yield strength as functions of the modulus, or for the local buckling ratio, use
    :func:`evaluate_truss_bar_properties_movable_nodes` with a definition without movable
    coordinates; without those options it gives the same result.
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

    The base geometry ``definition.node_positions`` holds NaN at every movable coordinate, a
    node coordinate that a design chooses. Each design row supplies one finite value per NaN
    entry. The function returns one complete geometry per design. The movable-node evaluators
    and the truss figures use this function, so a figure shows the geometry that a model
    evaluates.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_movable_coordinates)
        Finite design rows. ``n_movable_coordinates`` is the number of NaN entries of
        ``definition.node_positions``; it can be zero. ``n_samples`` can be zero.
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
        If ``designs`` is not a two-dimensional array of finite real values, or its column
        count differs from the number of movable coordinates.

    Notes
    -----
    The replacements follow C (row-major) order of the NaN entries: node rows first, then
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
    """Evaluate displacement, mass, stress, and buckling for movable nodes.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_movable_coordinates)
        One design per row. Each row supplies finite replacements for the NaN coordinates in
        ``definition.node_positions``. The columns follow node rows first, then coordinate
        columns within each row, and skip fixed coordinates. Use the same length unit as the
        fixed coordinates.
    definition : TrussApplicationDefinition
        Base geometry, connectivity, loads, and supports. Use consistent length and force units.
    cross_section_areas, young_moduli : array_like
        Positive finite scalar or one value per element. Areas use length squared. Young's
        modulus uses force per area.
    density, moments_of_inertia : array_like, optional
        Positive finite scalar or per-element values used for mass and Euler buckling. Density
        uses mass per volume; the second moment of area uses length to the fourth power. When
        a value is absent, its output columns are omitted.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    MappingResult
        ``performance`` holds the load-direction displacement and the total mass (only with
        ``density``). It also holds the absolute stress of each element and the nonnegative
        compression/buckling-load ratio of each element (only with ``moments_of_inertia``).
        The first column is ``dot(force, displacement) / norm(force)`` over the complete load
        case and is zero for zero load. Tension has zero buckling demand. ``metadata`` is the
        tuple of the returned performance column names. ``physical_feasibility`` has one
        structural-rejection column: ``-inf`` (satisfied) when geometry and equilibrium are
        accepted, and ``+inf`` (violated) when they are rejected
        (:class:`~designoptpy.truss.analysis.TrussDesignRejectedError`). A rejected row also
        has ``+inf`` in every performance column. The other rows keep their responses.

    Raises
    ------
    ValueError
        If inputs or ``condition_method`` are malformed. Also if the Euler load of an evaluated
        design is not positive and finite. Also if a performance value of an evaluated design
        is not finite.

    Notes
    -----
    The function validates the loads, supports, areas, and moduli once for the batch. For each
    design row, it fills the NaN coordinates with :func:`movable_node_positions`, prepares that
    geometry, and solves equilibrium.
    The Euler load is ``pi**2 * E * I / L**2``. The buckling ratio is
    compression force divided by this load. Its numerator is constant across the batch and is
    computed once. Each row uses the lengths already prepared for its equilibrium solve. The
    load uses its plain formula. A load that overflows or underflows would give a false
    buckling demand, for example zero demand for a compressed bar. It therefore raises
    ValueError that names the Euler load.

    A node that collapses onto another node or a geometry that leaves a mechanism has no
    physical response. The ``+inf`` performance row alone is not a reliable signal. A
    lower-only performance limit, such as a minimum displacement, counts ``+inf`` as
    satisfied unless the conversion rejects positive infinity. The physical feasibility
    column is a deficit (nonpositive satisfies), so ``+inf`` rejects the design for every
    performance-limit direction. Accepted rows use ``-inf``, the neutral value of a satisfied
    deficit. The check has no margin to report, and the value does not change the worst
    deficit of the row. Out-of-range arithmetic raises, so it cannot masquerade as a physical
    rejection.

    Examples
    --------
    For ``definition.node_positions = [[0, NaN], [NaN, 2], [NaN, NaN]]``, the design row
    ``[1, 3, 4, 5]`` gives ``[[0, 1], [3, 2], [4, 5]]``. The first replacement fills
    node 0's second coordinate. The second fills node 1's first coordinate. The last two
    fill node 2's coordinates in column order.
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
    """Evaluate tube bars with variable materials together with movable node coordinates.

    Each design row holds the outer radius, the wall thickness, and Young's modulus of every
    element in connectivity order, followed by the movable node coordinates. For two bars
    and one movable node in a plane, a row is ``[r0, t0, E0, r1, t1, E1, x, y]``. Density,
    yield strength, and the optional Poisson ratio are fixed values or functions of the
    modulus (material relations). With a Poisson ratio, the performance gains one local
    buckling ratio per element.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements + n_movable_coordinates)
        Finite design rows. Columns ``3 e``, ``3 e + 1``, and ``3 e + 2`` hold the radius,
        thickness, and modulus of element ``e``. The last ``n_movable_coordinates`` columns
        fill the NaN coordinates of ``definition.node_positions`` in the order of
        :func:`evaluate_movable_node_truss`: node rows first, then coordinate columns.
        ``n_movable_coordinates`` can be zero. Use the length and force-per-area units of the
        definition. A nonpositive radius, thickness, or modulus is a physically impossible
        design: only its row is rejected. NaN or infinity raises ValueError.
    definition : TrussApplicationDefinition
        Base geometry, connectivity, loads, and supports, with NaN at the movable coordinates.
    density, yield_strength : array_like or callable
        Mass per volume and yield strength (force per area). A fixed value is a positive
        finite scalar, ``(n_elements,)`` vector, or ``(n_samples, n_elements)`` matrix. It is a
        model parameter, so an invalid fixed value raises, also for an empty batch. A
        callable is a :data:`ModulusFunction`. A function value that is not positive and
        finite makes its element an invalid primitive value, so its row is rejected. Under the
        default policy, a nonfinite function value raises instead, unless the design values
        of its row already reject the row (see ``nonfinite_material_policy``).
    poisson_ratio : array_like or callable, optional
        Dimensionless Poisson ratio of the local buckling check. ``None`` (default) omits the
        local buckling columns. A fixed value has one of the three shapes above, and every
        value must be finite with magnitude below one; otherwise the call raises, also for an
        empty batch. A callable is a :data:`ModulusFunction`; only its values in evaluated
        rows are checked.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable, optional
        As in :func:`evaluate_truss_bar_properties`. The estimator receives the modulus matrix
        and the resolved density matrix. With a density function, that matrix can hold
        nonfinite or nonpositive values: under ``"reject"`` in any row, and under ``"raise"``
        in rows that their design values reject. Such rows are rejected whatever the
        estimator returns.
    nonfinite_material_policy : {"raise", "reject"}, default="raise"
        Treatment of a nonfinite material score, as in :func:`evaluate_truss_bar_properties`,
        and of a nonfinite density or yield strength from a function. ``"raise"`` raises
        ValueError for such a function value, unless the design values of its row already
        reject the row. ``"reject"`` never raises for it: the ``+inf`` deficit of that element
        rejects the row. A Poisson ratio outside (-1, 1) raises under both policies.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    MappingResult
        ``performance`` has shape ``(n_samples, 2 + 2 * n_elements)`` without a Poisson ratio
        and ``(n_samples, 2 + 3 * n_elements)`` with one. The columns are the load-direction
        displacement, the total mass, ``|stress| / yield_strength`` per element, the Euler
        buckling ratio per element, and, with a Poisson ratio, the local buckling ratio per
        element. ``physical_feasibility`` holds one geometry deficit per element, then one
        material score per element when an estimator is given, then the structural-rejection
        column. The geometry deficit is ``thickness - radius``, or ``+inf`` where the radius,
        thickness, modulus, density, or yield strength of that element is not positive and
        finite. ``metadata`` is :func:`truss_performance_names` with ``normalized_stress=True``
        and ``local_buckling=poisson_ratio is not None``. A rejected design has ``+inf`` in
        every performance column and in the structural-rejection column; an evaluated design
        has ``-inf`` there. An empty batch returns arrays of shape ``(0, width)``, with the
        material-score columns when an estimator is given, and calls no material function and
        no estimator.

    Raises
    ------
    ValueError
        If the design layout is invalid, a design value is NaN or infinite, a fixed material
        value is outside its domain, both estimator forms are supplied, or an option name is
        invalid. Also if a material function returns another shape or complex values, or,
        under ``"raise"``, a nonfinite density or yield strength in a row that its design
        values do not reject. Also if a Poisson ratio of an evaluated row is not finite with
        magnitude below one. Also for range failures, as in
        :func:`evaluate_truss_bar_properties`: a section area, second moment of area, Euler
        load, or local buckling critical stress outside the positive finite range, or a
        performance value of an evaluated design that is not finite.
    TrussDesignRejectedError
        Without movable coordinates, if the shared geometry has a zero-length element or its
        supports leave a mechanism. With movable coordinates, such a geometry rejects only its
        own row.

    Notes
    -----
    The steps are:

    1. Validate the options, the estimator pair, the designs, and the fixed material values.
    2. Split the rows into the radius, thickness, and modulus matrices and the movable block.
    3. Resolve density, yield strength, and Poisson ratio, in this order: expand the fixed
       values, and call each material function once with the modulus matrix of the batch.
    4. Store the geometry deficits of :func:`tube_section_properties`, with ``+inf`` for every
       element whose radius, thickness, modulus, density, or yield strength is not positive
       and finite.
    5. Evaluate the section properties of every valid section. A range failure raises, also
       in a row that another value rejects.
    6. Keep the rows whose geometry deficits are all at or below zero. The other rows keep
       ``+inf`` and are not solved.
    7. Check the Poisson ratios of the kept rows, then compute their local critical stress.
    8. Solve the equilibrium of each kept row. With movable coordinates, each row fills its
       coordinates and prepares its own geometry, as in :func:`evaluate_movable_node_truss`.
       A collapsed node, a mechanism, or a failed equilibrium check rejects only that row.
       Without movable coordinates, all rows share one prepared geometry, as in
       :func:`evaluate_truss_bar_properties_fixed_material`.
    9. Compute the measures of each evaluated row with its own bar lengths ``L``: the mass
       ``sum(density * A * L)``, the stress ratios, the Euler ratios
       ``max(-N, 0) / (pi**2 E I / L**2)``, and the local buckling ratios.
    10. Score the materials with the estimator, if one is given, under the nonfinite policy.
        An empty batch has no design to score, so no estimator is called.

    Without movable coordinates, with fixed density and yield strength, and without a Poisson
    ratio, the result equals that of :func:`evaluate_truss_bar_properties_fixed_material`.

    Local buckling: a thin cylindrical shell under axial compression can buckle locally, as
    short wrinkles of the wall, before the whole bar bends (Euler buckling). Linear shell
    theory gives the classical critical stress of a perfect thin cylinder,
    ``E t / (R sqrt(3 (1 - nu**2)))``, with the mid-surface radius ``R`` and the Poisson
    ratio ``nu``. The local buckling ratio is ``max(-sigma, 0) / sigma_local`` with
    ``sigma_local = E / sqrt(3 (1 - nu**2)) * (t / r)``. Here ``sigma = N / A`` is the
    tension-positive stress, so tension gives zero demand. The formula uses the outer radius
    ``r`` instead of ``R = r - t / 2``. This lowers the critical stress by the factor
    ``(r - t / 2) / r``, so the ratio is slightly conservative. Real tubes buckle at a
    fraction of the classical stress because of imperfections (knock-down factors, often 0.2
    to 0.6). The ratio does not include such a factor, so for imperfect tubes it is
    optimistic. The formula assumes a thin wall (``t`` much smaller than ``r``); for a thick
    wall or a solid bar it is an extrapolation, and the Euler ratio governs. ``1 - nu**2``
    must be positive, so the Poisson ratio must lie in (-1, 1); isotropic materials have
    values in (-1, 0.5]. The critical stress has the units of the modulus.

    An undefined material value, such as a modulus outside the table of a material relation,
    gives no physical tube, like a nonpositive design value. Its row is therefore rejected,
    so a design space with such a bound cannot abort its batch. The default policy still
    raises when the design values of the row are valid, because a nonfinite value there more
    often means a broken relation. A fixed material value is a model parameter, not a design
    value, so an invalid fixed value raises for the whole call. A material function must be
    elementwise: each row must get the values that it would get alone. A relation that
    normalizes over the batch changes the result.

    Supported domain: ordinary engineering magnitudes in double precision, as for the other
    tube evaluators.

    Examples
    --------
    Two bars meet at a movable node. The material relation interpolates a table of moduli
    and is undefined (NaN) outside the table.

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
    # Step 7 checks the Poisson ratios of the evaluated rows, whatever the policy.
    element_poisson_ratio: FloatArray | None = None
    if callable(poisson_ratio):
        element_poisson_ratio = _modulus_function_values(
            poisson_ratio, modulus, "poisson_ratio", finite_rows=None
        )
    elif poisson_ratio is not None:
        element_poisson_ratio = fixed_values["poisson_ratio"]
    # Steps 4 to 10. Rows without movable coordinates share one geometry, so the fixed-geometry
    # tube evaluation applies unchanged.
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
    """Return names aligned with displacement, mass, stress, and buckling output columns.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Source connectivity that determines the element count.
    normalized_stress : bool, default=False
        Name dimensionless stress-to-yield ratios when True; otherwise name physical stresses.
    local_buckling : bool, default=False
        Append one ``local_buckling_ratio`` name per element when True.

    Returns
    -------
    tuple[str, ...]
        ``displacement_in_load_direction``, ``mass``, one stress name per element, one
        ``buckling_ratio`` name per element, and, with ``local_buckling``, one
        ``local_buckling_ratio`` name per element. Element indices start at zero.

    Notes
    -----
    The tube models return exactly this layout with ``normalized_stress=True``.
    :func:`evaluate_truss_bar_properties_movable_nodes` with a Poisson ratio also returns the
    local buckling columns. The movable-node model uses physical stress names and omits the
    mass and buckling columns whose properties are absent; its result metadata holds the names
    of the returned columns.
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
    """Return the planar two-bar structure with a vertical load at its free node.

    Parameters
    ----------
    load : float, default=-60000
        Finite vertical force applied to the free node; negative acts downward.

    Raises
    ------
    ValueError
        If ``load`` is not finite.

    Returns
    -------
    TrussApplicationDefinition
        Three-node, two-element geometry with the first two nodes fixed.

    Notes
    -----
    Two bars connect fixed nodes at (0,0) and (0,1) to the free node at (1,0.5). The supplied
    vertical load acts at that free node.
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
    """Evaluate tube designs given as sample-by-element property matrices.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Validated tube and material properties, one row per design. Radius, thickness, and
        modulus are finite. Density and yield strength from a material function can be
        nonfinite. A value that is not positive and finite rejects its row.
    material_feasibility_estimator : callable or None
        Called as ``estimator(modulus_row, density_row)``; it must return one real score per
        element. ``None`` omits the material columns.
    material_feasibility_estimator_batch : callable or None
        Called once as ``estimator(modulus, density)`` with the sample-by-element matrices; it
        must return real scores of the same shape. At most one of the two forms is given.
    condition_method : {"exact", "hager-higham-estimate"}
        Condition-number method of each equilibrium solve (see
        :func:`~designoptpy.truss.analysis.analyze_truss`).
    stacked_solve : bool
        Solve the kept designs as one stack of dense systems (see
        :func:`evaluate_truss_bar_properties`). Requires ``condition_method="exact"``.
    nonfinite_material_policy : {"raise", "reject"}
        Validated treatment of a nonfinite material score (see :func:`_material_scores`).
    poisson_ratio : ndarray of shape (n_samples, n_elements), optional
        Poisson ratio of every element. ``None`` omits the local buckling columns. Values in
        rows that are not kept are not used.
    score_empty_batch : bool, default=True
        Call the batch estimator also for an empty batch, as the fixed-geometry tube
        evaluators do. :func:`evaluate_truss_bar_properties_movable_nodes` passes False,
        because it calls no callback for an empty batch. The material-score columns stay in
        the output either way.

    Returns
    -------
    MappingResult
        The record described in :func:`evaluate_truss_bar_properties`, which also documents
        the formulas and the rejection rule. With ``poisson_ratio``, the performance ends
        with the local buckling ratios of
        :func:`evaluate_truss_bar_properties_movable_nodes`.

    Raises
    ------
    TypeError
        If ``stacked_solve`` is not a Boolean.
    ValueError
        If ``stacked_solve`` is true with another condition method than ``"exact"``, or if
        both estimator forms are given. Also if the estimator returns an invalid result. Also
        if the section area or second moment
        of area of an element with a valid section is not positive and finite. Also if a
        Poisson ratio of a kept design is not finite with magnitude below one. Also if the
        Euler load or the local buckling critical stress of a kept design is not positive and
        finite. Also if a performance value of an evaluated design is not finite.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.

    Notes
    -----
    The steps are:

    1. The function prepares the fixed geometry once and validates the loads and supports
       once. The rigidity does not depend on the materials.
    2. It stores the geometry deficits of every design. The deficit is ``thickness - radius``,
       or ``+inf`` for an element whose radius, thickness, modulus, density, or yield
       strength is not positive and finite (an invalid primitive value).
    3. It evaluates the section formulas of :func:`tube_section_properties` in one array
       operation, because they do not need the equilibrium solve.

       - It raises when the area or second moment of area of an element with a valid section
         leaves the positive finite range. A valid section has a positive radius and
         thickness and a wall no thicker than the radius. The check also covers a design that
         another value rejects.
       - It keeps the designs with no invalid primitive value and walls no thicker than their
         radii.
       - With a Poisson ratio, it checks the Poisson ratios of the kept designs and raises
         when one is not finite with magnitude below one.
       - It raises when the Euler load or, with a Poisson ratio, the local buckling critical
         stress of a kept design leaves the positive finite range.
    4. It solves equilibrium for each kept design. A rejected solve keeps the ``+inf`` row.
       Each accepted solve is marked as satisfied (``-inf``) in the structural-rejection
       column. Every other design keeps ``+inf`` there. With ``stacked_solve``, one stacked
       solve of the kept designs comes first. The loop then takes each outcome in row order:
       it emits the conditioning warning of the design, skips a rejected design, and solves a
       design alone when the stack could not decide it.
    5. It calls the material-feasibility estimator for every design, or the batch estimator
       once for the batch, when one is supplied, and applies the nonfinite material policy.
       The estimator depends only on the materials, so it also scores designs with an
       invalid tube. Its scores never gate the solve of step 4. With ``score_empty_batch``
       false, an empty batch calls no estimator.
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
    """Evaluate tube designs whose rows also choose the movable node coordinates.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Base geometry with NaN at the movable coordinates, connectivity, loads, and supports.
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Tube and material properties, as in :func:`_evaluate_tubes`.
    coordinates : ndarray of shape (n_samples, n_movable_coordinates)
        Finite values of the movable coordinates of each design, in the fill order of
        :func:`movable_node_positions`.
    material_feasibility_estimator, material_feasibility_estimator_batch : callable or None
        Estimator forms, as in :func:`_evaluate_tubes`; at most one is given.
    condition_method : {"exact", "hager-higham-estimate"}
        Condition-number method of each equilibrium solve.
    nonfinite_material_policy : {"raise", "reject"}
        Validated treatment of a nonfinite material score (see :func:`_material_scores`).
    poisson_ratio : ndarray of shape (n_samples, n_elements) or None
        Poisson ratio of every element, or ``None`` to omit the local buckling columns.

    Returns
    -------
    MappingResult
        The record described in :func:`evaluate_truss_bar_properties_movable_nodes`.

    Raises
    ------
    ValueError
        For the invalid estimator results and range failures of :func:`_evaluate_tubes`, and
        if a Poisson ratio of a kept design is not finite with magnitude below one.

    Notes
    -----
    The steps follow :func:`_evaluate_tubes`, except that each kept design prepares its own
    geometry. The function validates the loads and supports once, with placeholder zero
    coordinates; every design then fills its own coordinates. A geometry or equilibrium
    rejection (:class:`~designoptpy.truss.analysis.TrussDesignRejectedError`) therefore rejects
    only its design, as in :func:`evaluate_movable_node_truss`. The Euler load depends on the
    bar lengths of each design, so its range check follows the solve of that design. An
    empty batch calls no estimator.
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
    """Return the geometry deficits, the section values, and the designs to evaluate.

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
        Physical feasibility matrix. The first ``n_elements`` columns hold the geometry
        deficits, the material columns are unset, and the last column is ``+inf`` until a
        solve is accepted.
    sections : TubeSectionProperties
        Section values of :func:`tube_section_properties`.
    kept : ndarray of int64
        Increasing indices of the designs whose geometry deficits are all at or below zero.

    Raises
    ------
    ValueError
        If the area or second moment of area of a valid section is not positive and finite.

    Notes
    -----
    :func:`tube_section_properties` gives the deficit ``thickness - radius`` and ``+inf`` for a
    radius or thickness that is not positive and finite. A modulus, density, or yield
    strength that is not positive and finite is an invalid primitive value too, so its
    element also gets ``+inf``. A design is kept when every element has a physical tube and
    valid values. The section range check also covers a design that another value rejects.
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
    """Check the Poisson ratios and return the local (thin-shell) buckling critical stress.

    Parameters
    ----------
    radius, thickness, modulus : ndarray
        Positive finite outer radius, wall thickness, and Young's modulus of the kept elements.
    poisson_ratio : ndarray
        Poisson ratio of the same elements.

    Returns
    -------
    ndarray
        ``modulus / sqrt(3 * (1 - poisson_ratio**2)) * (thickness / radius)`` in the units of
        the modulus, positive and finite.

    Raises
    ------
    ValueError
        If a Poisson ratio is not finite with magnitude below one, or if a critical stress is
        not positive and finite (an overflow or underflow).

    Notes
    -----
    ``1 - nu**2`` must be positive for the square root, so the Poisson ratio must lie in the
    open interval (-1, 1). :func:`evaluate_truss_bar_properties_movable_nodes` explains the
    formula and its limits.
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
        True when one form is given, so the result has material-score columns. Only ``None``
        omits them; a callable object whose Boolean value is false still counts.

    Raises
    ------
    ValueError
        If both forms are given.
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
    function : callable
        Material relation; called with a copy of the modulus matrix.
    modulus : ndarray of shape (n_samples, n_elements)
        Young's modulus of every element in every design.
    name : str
        Property name used in the error messages, such as ``"density"``.
    finite_rows : ndarray of bool of shape (n_samples,) or None
        Rows whose values must be finite. ``None`` checks no row.

    Returns
    -------
    ndarray of shape (n_samples, n_elements)
        Real property values. They can be nonfinite or nonpositive outside ``finite_rows``.
        An empty batch gives an empty matrix without a call.

    Raises
    ------
    ValueError
        If the result does not have the modulus shape or is complex, or if a value in
        ``finite_rows`` is not finite.

    Notes
    -----
    The function receives its own copy, so a function that writes into its input cannot
    change the designs or the input of the next function.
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
        Young's modulus and density of every element in every design, passed to the estimator.
    material_feasibility_estimator : callable or None
        Called once per design as ``estimator(modulus_row, density_row)``; it returns one real
        score per element.
    material_feasibility_estimator_batch : callable or None
        Called once as ``estimator(modulus, density)``; it returns a real
        ``(n_samples, n_elements)`` score matrix. At most one of the two forms is given.
    nonfinite_material_policy : {"raise", "reject"}
        ``"raise"`` rejects a nonfinite score as an invalid result. ``"reject"`` maps NaN to
        ``+inf`` and keeps ``+inf`` and ``-inf``.

    Returns
    -------
    ndarray of shape (n_samples, n_elements) or None
        Material deficits; a value at or below zero satisfies the material condition. Under
        ``"raise"`` every value is finite. Under ``"reject"`` a value can be ``+inf``
        (violated) or ``-inf`` (satisfied without margin), never NaN. ``None`` when no
        estimator is given.

    Raises
    ------
    ValueError
        If a result is complex or has the wrong size, or, under ``"raise"``, if a score is not
        finite. The message names the estimator form.

    Notes
    -----
    A deficit must not be NaN, because NaN compares false with every limit, so neither a
    satisfied nor a violated condition can be read from it. Under ``"reject"``, NaN therefore
    becomes ``+inf``: an undefined material condition counts as violated. The scores depend
    only on the materials, so the caller never uses them to gate the equilibrium solve.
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

    Parameters
    ----------
    nonfinite_material_policy : str
        Requested policy; one of :data:`NONFINITE_MATERIAL_POLICIES`.

    Returns
    -------
    NonfiniteMaterialPolicy
        The canonical policy. Names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    ValueError
        If the value is not ``"raise"`` or ``"reject"``.
    """
    return parse_choice(
        nonfinite_material_policy, NONFINITE_MATERIAL_POLICIES, name="nonfinite_material_policy"
    )


def _model(
    definition: TrussApplicationDefinition, area: FloatArray, modulus: FloatArray
) -> TrussModel:
    """Combine a fixed-coordinate definition with element areas and moduli into a model.

    ``area`` and ``modulus`` hold one positive finite value per element. The function returns
    the validated :class:`~designoptpy.truss.analysis.TrussModel`. Its construction raises
    ValueError for invalid values.

    Returns
    -------
    TrussModel
        Validated model combining definition geometry, supports, and forces with
        the supplied positive finite per-element area and modulus vectors.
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
    """Return the element count: one connectivity row per bar.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Validated truss geometry whose connectivity has one row per bar.

    Returns
    -------
    int
        Number of connectivity rows, equal to the number of truss elements.
    """
    return int(definition.connectivity.shape[0])


def _load_direction_displacement(displacements: FloatArray, forces: FloatArray) -> float:
    """Return the displacement along the complete load vector, or zero when unloaded.

    Parameters
    ----------
    displacements, forces : ndarray of shape (n_nodes, dimension)
        Solved nodal displacements and applied nodal forces.

    Returns
    -------
    float
        ``dot(force, displacement) / norm(force)`` over all nodal coordinates, in length
        units. It is zero when every force is zero.

    Notes
    -----
    Force times displacement is work, so dividing the work by the load magnitude gives one
    distance along the load even when several nodes are loaded. A zero load has no direction,
    so the value is zero instead of a division by zero.

    The calculation has three steps. It divides the forces by their largest magnitude, divides
    this direction by its norm, and projects the displacements onto the unit direction.
    Dividing by the largest component keeps the norm inside the double range. The scaled
    entries lie in ``[-1, 1]``, so their squares cannot overflow. The largest square is one,
    so the sum cannot underflow to zero. The result is the same
    ``dot(force, displacement) / norm(force)``.
    """
    force = forces.reshape(-1)
    scale = float(np.max(np.abs(force)))
    if scale == 0.0:
        return 0.0
    direction = force / scale
    direction = direction / np.linalg.norm(direction)
    return float(displacements.reshape(-1) @ direction)


def _is_positive_finite(values: FloatArray) -> NDArray[np.bool_]:
    """Return which entries are positive and finite.

    Parameters
    ----------
    values : ndarray
        Real values of any shape, such as radii or material properties.

    Returns
    -------
    ndarray of bool
        Array of the input shape: True where the value is finite and above zero. NaN,
        infinity, zero, and negative values give False.
    """
    return np.isfinite(values) & (values > 0.0)


def _require_positive_finite(values: FloatArray, name: str) -> None:
    """Raise ValueError that names a section quantity outside the positive finite range.

    Parameters
    ----------
    values : ndarray
        Computed tube area or second moment of area of the valid sections, or Euler load or
        local buckling critical stress of the evaluated designs.
    name : str
        Quantity name used in the error message.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If any value is NaN, infinite, zero, or negative.

    Notes
    -----
    The inputs are valid, so a nonpositive or nonfinite result means that the plain formula
    overflowed or underflowed. Such a value is not a prediction: an infinite second moment of
    area would give a compressed bar zero buckling demand. It is not a model rejection either.
    Raising keeps this range failure separate from both signals.
    """
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError(f"{name} is outside the positive finite double range")


def _require_finite_performance(row: FloatArray, names: tuple[str, ...]) -> None:
    """Raise ValueError that names the first performance value that is not finite.

    Parameters
    ----------
    row : ndarray of shape (n_measures,)
        Performance measures of one evaluated design.
    names : tuple[str, ...]
        Performance column names aligned with ``row``.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If any value in ``row`` is NaN or infinite. The message names the first such column.

    Notes
    -----
    An evaluated design has passed the geometry and equilibrium checks, so a value that is
    not finite is a numeric range failure, not a model rejection. Raising keeps this failure
    separate from the ``+inf`` rejection signal.
    """
    invalid = np.flatnonzero(~np.isfinite(row))
    if invalid.size:
        raise ValueError(f"truss performance {names[invalid[0]]} is not finite")


def _tube_triplets(designs: ArrayLike, number_elements: int) -> FloatArray:
    """Split radius, thickness, and modulus design triplets into sample-by-element matrices.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * number_elements)
        Finite ``radius, thickness, modulus`` triplets, one triplet per element. Nonpositive
        values are allowed; :func:`_evaluate_tubes` rejects their rows.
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
        If ``value`` is not real and two-dimensional, or has no columns. Also if its column
        count is not a multiple of ``block_count``, or if it holds NaN or infinity.

    Notes
    -----
    NaN or infinity is not a design, so it raises: mapping it to a rejected row would hide a
    caller error and bias a search. A finite nonpositive value is a physically impossible
    design. The tube evaluation rejects only its row.
    """
    samples = as_samples(value, name="designs")
    if samples.shape[1] == 0 or samples.shape[1] % block_count != 0:
        raise ValueError(f"designs must contain finite blocks divisible by {block_count}")
    return samples


def _element_property(value: ArrayLike, rows: int, columns: int, name: str) -> FloatArray:
    """Repeat a positive property to a ``(rows, columns)`` sample-by-element matrix.

    Parameters
    ----------
    value : float or array_like
        Positive finite scalar, per-element vector of shape ``(columns,)``, or complete
        matrix of shape ``(rows, columns)``.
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
        If a value is not finite or not positive, or the shape is none of the three accepted
        forms.

    Notes
    -----
    Scalar and vector values are checked before repetition, so an invalid value fails even
    when ``rows`` is zero.
    """
    array = as_float_array(value, name=name)
    if np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return _expand_element_values(array, rows, columns, name)


def _poisson_ratio_property(value: ArrayLike, rows: int, columns: int) -> FloatArray:
    """Repeat a fixed Poisson ratio to a ``(rows, columns)`` sample-by-element matrix.

    Parameters
    ----------
    value : float or array_like
        Dimensionless scalar, per-element vector of shape ``(columns,)``, or complete matrix of
        shape ``(rows, columns)``, with every value finite and in the open interval (-1, 1).
    rows, columns : int
        Number of designs and number of elements.

    Returns
    -------
    ndarray of shape (rows, columns)
        Poisson ratio of each element in each design.

    Raises
    ------
    ValueError
        If a value is not finite with magnitude below one, or the shape is none of the three
        accepted forms.

    Notes
    -----
    A fixed Poisson ratio is a model parameter, so the check precedes the repetition and
    fails even when ``rows`` is zero.
    """
    array = as_float_array(value, name="poisson_ratio")
    if not np.all(np.isfinite(array) & (np.abs(array) < 1.0)):
        raise ValueError(_POISSON_RATIO_MESSAGE)
    return _expand_element_values(array, rows, columns, "poisson_ratio")


def _expand_element_values(array: FloatArray, rows: int, columns: int, name: str) -> FloatArray:
    """Repeat a validated scalar or element vector to a sample-by-element matrix.

    Parameters
    ----------
    array : ndarray
        Validated property values: one entry, a ``(columns,)`` vector, or a
        ``(rows, columns)`` matrix.
    rows, columns : int
        Number of designs and number of elements.
    name : str
        Argument name used in the error message.

    Returns
    -------
    ndarray of shape (rows, columns)
        Property value of each element in each design.

    Raises
    ------
    ValueError
        If the shape is none of the three accepted forms.
    """
    if array.size == 1:
        return np.full((rows, columns), float(array.reshape(-1)[0]))
    if array.shape == (columns,):
        return np.repeat(array[None, :], rows, axis=0)
    if array.shape != (rows, columns):
        raise ValueError(f"{name} must be scalar, element-sized, or sample-by-element")
    return array
