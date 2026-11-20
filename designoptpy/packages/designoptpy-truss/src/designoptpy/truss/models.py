# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate truss designs with variable tube dimensions, materials, or node positions.

The evaluators return displacement, mass, stress, buckling, and physical feasibility measures
as a :class:`~designoptpy.core.mapping.MappingResult`, so an evaluator can serve directly as a
mapping. The models take the geometry as data, so no solver script needs duplication. Each
design uses the direct-stiffness solver with its material or geometry values. The tube
evaluators prepare the fixed geometry once per call; each design rebuilds material stiffness.
:func:`tube_section_properties` exposes the hollow circular section formulas that the tube
evaluators use: area, second moment of area, and wall deficit.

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
The policy applies to the scores of a material-feasibility estimator. It never applies to
design rows or to fixed material values; those still raise.
"""

NONFINITE_MATERIAL_POLICIES: tuple[NonfiniteMaterialPolicy, ...] = ("raise", "reject")
"""Accepted values of the ``nonfinite_material_policy`` option, the default first."""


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
        much faster for many designs of a small truss. Tradeoff: the summation order and the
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
    post-buckling.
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
    _validate_condition_method(condition_method)
    _validate_nonfinite_material_policy(nonfinite_material_policy)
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
    parameter therefore raises for the whole call instead of rejecting rows.
    """
    _validate_condition_method(condition_method)
    _validate_nonfinite_material_policy(nonfinite_material_policy)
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
    design row, it fills the NaN coordinates, prepares that geometry, and solves equilibrium.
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
    _validate_condition_method(condition_method)
    base = definition.node_positions
    variable_mask = np.isnan(base)
    samples = as_samples(designs, name="designs")
    if samples.shape[1] != int(np.sum(variable_mask)):
        raise ValueError("designs must supply one finite value per movable node coordinate")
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
    performance = np.full((len(samples), len(names)), np.inf)
    structural_rejection = np.full((len(samples), 1), -np.inf)
    # The batch shares loads and supports. One model validates them; its placeholder zero
    # coordinates do not matter, because every row supplies its own geometry.
    shared = TrussModel(
        np.nan_to_num(base, nan=0.0),
        definition.connectivity,
        areas,
        moduli,
        definition.node_forces,
        definition.prescribed_displacements,
    )
    fixed_dofs = ~np.isnan(shared.prescribed_displacements.reshape(-1))
    for index, sample in enumerate(samples):
        positions = base.copy()
        positions[variable_mask] = sample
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


def truss_performance_names(
    definition: TrussApplicationDefinition,
    *,
    normalized_stress: bool = False,
) -> tuple[str, ...]:
    """Return names aligned with displacement, mass, stress, and buckling output columns.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Source connectivity that determines the element count.
    normalized_stress : bool, default=False
        Name dimensionless stress-to-yield ratios when True; otherwise name physical stresses.

    Returns
    -------
    tuple[str, ...]
        ``displacement_in_load_direction``, ``mass``, one stress name per element, and one
        ``buckling_ratio`` name per element, with element indices starting at zero.

    Notes
    -----
    The tube models return exactly this layout with ``normalized_stress=True``. The
    movable-node model uses physical stress names and omits the mass and buckling columns
    whose properties are absent; its result metadata holds the names of the returned columns.
    """
    names = ["displacement_in_load_direction", "mass"]
    stress_name = "stress_to_yield_ratio" if normalized_stress else "stress"
    names.extend(f"{stress_name}[{index}]" for index in range(_number_elements(definition)))
    names.extend(f"buckling_ratio[{index}]" for index in range(_number_elements(definition)))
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
) -> MappingResult:
    """Evaluate tube designs given as sample-by-element property matrices.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Validated finite tube and material properties, one row per design. Nonpositive
        values are allowed; they reject their row.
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

    Returns
    -------
    MappingResult
        The record described in :func:`evaluate_truss_bar_properties`, which also documents
        the formulas and the rejection rule.

    Raises
    ------
    TypeError
        If ``stacked_solve`` is not a Boolean.
    ValueError
        If ``stacked_solve`` is true with another condition method than ``"exact"``, or if
        both estimator forms are given. Also if the estimator returns an invalid result. Also
        if the section area or second moment
        of area of an element with a valid section is not positive and finite. Also if the
        Euler load of a kept design is not positive and finite. Also if a performance value of
        an evaluated design is not finite.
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
       - It raises when the Euler load of a kept design leaves the positive finite range.
    4. It solves equilibrium for each kept design. A rejected solve keeps the ``+inf`` row.
       Each accepted solve is marked as satisfied (``-inf``) in the structural-rejection
       column. Every other design keeps ``+inf`` there. With ``stacked_solve``, one stacked
       solve of the kept designs comes first. The loop then takes each outcome in row order:
       it emits the conditioning warning of the design, skips a rejected design, and solves a
       design alone when the stack could not decide it.
    5. It calls the material-feasibility estimator for every design, or the batch estimator
       once for the batch, when one is supplied, and applies the nonfinite material policy.
       The estimator depends only on the materials, so it also scores designs with an
       invalid tube. Its scores never gate the solve of step 4.
    """
    names = truss_performance_names(definition, normalized_stress=True)
    number_samples, number_elements = radius.shape
    if not isinstance(stacked_solve, bool):
        raise TypeError("stacked_solve must be True or False")
    if stacked_solve and condition_method != "exact":
        raise ValueError("stacked_solve requires condition_method='exact'")
    if (
        material_feasibility_estimator is not None
        and material_feasibility_estimator_batch is not None
    ):
        raise ValueError(
            "supply material_feasibility_estimator or material_feasibility_estimator_batch, "
            "not both"
        )
    has_material = (
        material_feasibility_estimator is not None
        or material_feasibility_estimator_batch is not None
    )
    material_columns = number_elements if has_material else 0
    # Step 1: fixed geometry, loads, and supports. Unit areas and moduli only build a model
    # that validates them once; they do not matter.
    unit = np.ones(number_elements)
    shared = _model(definition, unit, unit)
    geometry = prepare_truss_geometry(shared)
    lengths = geometry.lengths
    # Steps 2 and 3: geometry deficits and section formulas. tube_section_properties gives the
    # deficit thickness - radius, +inf for a nonpositive radius or thickness, and raises when
    # the area or second moment of a valid section leaves the positive finite range. A material
    # value that is not positive and finite is an invalid primitive too and gets +inf. The last
    # column is the structural rejection; it stays +inf until a design's solve is accepted.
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
    # Keep the designs with valid values and a physical tube in every element.
    performance = np.full((number_samples, len(names)), np.inf)
    valid = np.flatnonzero(np.all(feasibility[:, :number_elements] <= 0.0, axis=1))
    area, inertia = sections.area[valid], sections.moment_of_inertia[valid]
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
        performance[index] = np.concatenate(
            (
                [_load_direction_displacement(displacements, definition.node_forces)],
                [mass[position]],
                np.abs(stress) / yield_strength[index],
                np.maximum(-axial_force, 0.0) / euler_load[position],
            )
        )
        _require_finite_performance(performance[index], names)
    # Step 5: material scores, from one batch call or from one call per design.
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


def _validate_nonfinite_material_policy(nonfinite_material_policy: str) -> None:
    """Raise ValueError unless ``nonfinite_material_policy`` names a policy.

    Parameters
    ----------
    nonfinite_material_policy : str
        Requested policy; one of :data:`NONFINITE_MATERIAL_POLICIES`.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If the value is not ``"raise"`` or ``"reject"``.
    """
    if nonfinite_material_policy not in NONFINITE_MATERIAL_POLICIES:
        raise ValueError("nonfinite_material_policy must be 'raise' or 'reject'")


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
        Computed tube area or second moment of area of the valid sections, or Euler load of
        the evaluated designs.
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
    if array.size == 1:
        return np.full((rows, columns), float(array.reshape(-1)[0]))
    if array.shape == (columns,):
        return np.repeat(array[None, :], rows, axis=0)
    if array.shape != (rows, columns):
        raise ValueError(f"{name} must be scalar, element-sized, or sample-by-element")
    return array
