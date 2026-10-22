"""Evaluate truss designs with variable tube dimensions, materials, or node positions.

Return displacement, mass, stress, buckling, and physical-feasibility measures as a
:class:`~designopt.core.mapping.MappingResult`, so an evaluator can serve directly as a
mapping. Supply geometry as data to reusable models instead of duplicating solver scripts. Each
design uses the direct-stiffness solver with its material or geometry values. The tube
evaluators prepare the fixed geometry once per call; each design rebuilds material stiffness.

A design that the model cannot evaluate keeps ``+inf`` in every performance column and in its
structural-rejection physical-feasibility column. The other designs in the batch keep their
responses. This is a model rejection signal.

Supported input domain: ordinary engineering magnitudes in double precision, the same domain as
:mod:`designopt.truss.analysis`. Formulas are written in their plain form. A performance value
that is not finite raises ValueError that names the quantity.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
)
from designopt.core.mapping import MappingResult
from designopt.truss.analysis import (
    TrussDesignRejectedError,
    TrussModel,
    _element_values,
    _validate_connectivity,
    analyze_truss,
    prepare_truss_geometry,
)

type MaterialFeasibilityEstimator = Callable[[FloatArray, FloatArray], FloatArray]


@dataclass(frozen=True, slots=True, eq=False)
class TrussApplicationDefinition(ImmutableArrayRecord):
    """Store geometry, supports, and loads shared by truss application models.

    Attributes
    ----------
    node_positions : ndarray of shape (n_nodes, n_dimensions)
        Node coordinates. Movable-node models use NaN at optimized coordinates.
    prescribed_displacements : ndarray
        Prescribed values or a Boolean fixed/free mask accepted by
        :class:`~designopt.truss.analysis.TrussModel`.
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
    Validate source values at construction, including empty evaluation workflows. NaN node
    coordinates remain placeholders for movable-node designs.
    """

    node_positions: FloatArray
    prescribed_displacements: FloatArray | NDArray[np.bool_]
    node_forces: FloatArray
    connectivity: IntArray

    def __post_init__(self) -> None:
        """Validate physical source data even when no designs will be evaluated."""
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


def evaluate_truss_bar_properties(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
) -> MappingResult:
    """Evaluate variable tube geometry and material properties per truss bar.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5 * n_elements)
        Positive finite consecutive ``radius, thickness, modulus, density, yield_strength``
        values for every element. Radius and thickness use length units. Modulus and yield
        strength use force-per-area units. Density uses mass per volume. Keep all units
        consistent with the definition.
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    material_feasibility_estimator : callable, optional
        Called as ``estimator(modulus, density)`` for each design and must return one finite
        score per element. Nonpositive scores satisfy the material conditions. Only ``None``
        omits this output group; a callable object whose Boolean value is false still counts.

    Returns
    -------
    MappingResult
        ``performance`` has shape ``(n_samples, 2 + 2 * n_elements)``: scalar load-direction
        displacement, total mass, absolute stress/yield-strength ratios, and
        compression/buckling ratios. ``physical_feasibility`` starts with one
        ``thickness - radius`` deficit per element, optionally appends one material score
        per element, and ends with one structural-rejection column. ``metadata`` is the tuple
        of performance column names from :func:`truss_performance_names` with
        ``normalized_stress=True``. A design whose tube has ``thickness > radius`` in any
        element, or whose equilibrium is rejected
        (:class:`~designopt.truss.analysis.TrussDesignRejectedError`), has ``+inf`` in every
        performance column and in the structural-rejection column. An evaluated design has
        ``-inf`` (satisfied) in the structural-rejection column. The other designs keep their
        responses.

    Raises
    ------
    ValueError
        If the design layout is invalid, the material estimator returns an invalid result, or
        a performance value of an evaluated design is not finite.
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

    Solve linear equilibrium with these areas and moduli. Divide absolute stress by yield
    strength. Divide compression force by the Euler load; tension has zero buckling demand.
    The Euler estimate treats each element as an ideal straight elastic column with pinned
    ends. It is separate from the axial equilibrium solve and does not model post-buckling.
    The factored area formula avoids subtracting nearly equal squared radii for thin walls.

    A wall thicker than the outer radius has no physical tube. Its inner radius ``r - t`` is
    negative, so the formulas above would describe a fictitious annulus, and ``t >= 2 r``
    would even give a nonpositive area. Such a design therefore skips the section formulas
    and the solve. Its positive ``thickness - radius`` deficit and its ``+inf`` performance
    report it as infeasible. A wall exactly equal to the radius is a solid bar and is
    evaluated.

    The structural-rejection column carries every model rejection in physical feasibility.
    The ``+inf`` performance row alone is not a reliable signal: a lower-only performance
    limit, such as a minimum displacement, counts ``+inf`` as satisfied unless the conversion
    rejects positive infinity. A rejected equilibrium solve can have no other positive
    deficit, because its walls and material scores can be valid. The column is a deficit
    (nonpositive satisfies), so ``+inf`` rejects the design for every performance-limit
    direction. Evaluated designs use ``-inf``, the neutral value of a satisfied deficit: the
    check has no margin to report, and the value does not change the worst deficit of the row.
    """
    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=5 * number_elements)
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
    )


def evaluate_truss_bar_properties_fixed_material(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    density: object,
    yield_strength: object,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
) -> MappingResult:
    """Evaluate radius/thickness/modulus designs with fixed density and yield strength.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive finite ``radius, thickness, modulus`` triplets, one per element. Radius and
        thickness use length units. Modulus uses force-per-area units.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions. Coordinates must be finite.
    density, yield_strength : array_like
        Positive finite scalar, per-element vector, or sample-by-element matrix. Density uses
        mass per volume; yield strength uses force per area. Scalar and per-element values are
        validated even for an empty design batch.
    material_feasibility_estimator : callable, optional
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    MappingResult
        The measures, rejection rows, and metadata of :func:`evaluate_truss_bar_properties`
        with these fixed properties.

    Raises
    ------
    ValueError
        If designs, fixed properties, or supplied scores are invalid, or a performance value
        of an evaluated design is not finite.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.
    """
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
    )


def evaluate_movable_node_truss(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    cross_section_areas: object,
    young_moduli: object,
    density: object | None = None,
    moments_of_inertia: object | None = None,
) -> MappingResult:
    """Evaluate displacement, mass, stress, and buckling for movable nodes.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_movable_coordinates)
        One design per row. Supply finite replacements for NaN coordinates in
        ``definition.node_positions``. Visit node rows first, then coordinate columns within
        each row. Skip fixed coordinates. Use the same length unit as the fixed coordinates.
    definition : TrussApplicationDefinition
        Base geometry, connectivity, loads, and supports. Use consistent length and force units.
    cross_section_areas, young_moduli : array_like
        Positive finite scalar or one value per element. Areas use length squared. Young's
        modulus uses force per area.
    density, moments_of_inertia : array_like, optional
        Positive finite scalar or per-element values used for mass and Euler buckling. Density
        uses mass per volume; the second moment of area uses length to the fourth power. When
        a value is absent, its output columns are omitted.

    Returns
    -------
    MappingResult
        ``performance`` holds the load-direction displacement, the total mass (only with
        ``density``), the absolute stress of each element, and the nonnegative
        compression/buckling-load ratio of each element (only with ``moments_of_inertia``).
        The first column is ``dot(force, displacement) / norm(force)`` over the complete load
        case and is zero for zero load. Tension has zero buckling demand. ``metadata`` is the
        tuple of the returned performance column names. ``physical_feasibility`` has one
        structural-rejection column: ``-inf`` (satisfied) when geometry and equilibrium are
        accepted, and ``+inf`` (violated) when they are rejected
        (:class:`~designopt.truss.analysis.TrussDesignRejectedError`). A rejected row also
        has ``+inf`` in every performance column. The other rows keep their responses.

    Raises
    ------
    ValueError
        If inputs are malformed or a performance value of an evaluated design is not finite.

    Notes
    -----
    Fill the NaN coordinates from each design row, prepare that geometry, and solve equilibrium.
    The Euler load is ``pi**2 * E * I / L**2``; the buckling ratio is compression force divided
    by this load.

    A node that collapses onto another node or a geometry that leaves a mechanism has no
    physical response. The ``+inf`` performance row alone is not a reliable signal: a
    lower-only performance limit, such as a minimum displacement, counts ``+inf`` as
    satisfied unless the conversion rejects positive infinity. The physical-feasibility
    column is a deficit (nonpositive satisfies), so ``+inf`` rejects the design for every
    performance-limit direction. Accepted rows use ``-inf``, the neutral value of a satisfied
    deficit: the check has no margin to report, and the value does not change the worst
    deficit of the row. Out-of-range arithmetic raises, so it cannot masquerade as a physical
    rejection.

    Examples
    --------
    For ``definition.node_positions = [[0, NaN], [NaN, 2], [NaN, NaN]]``, the design row
    ``[1, 3, 4, 5]`` gives ``[[0, 1], [3, 2], [4, 5]]``. The first replacement fills
    node 0's second coordinate. The second fills node 1's first coordinate. The last two
    fill node 2's coordinates in column order.
    """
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
    # Keep the names of the measures that the supplied properties make available.
    all_names = truss_performance_names(definition)
    available = np.ones(len(all_names), dtype=np.bool_)
    available[1] = element_density is not None
    available[2 + number_elements :] = moments is not None
    names = tuple(name for name, kept in zip(all_names, available, strict=True) if kept)
    performance = np.full((len(samples), len(names)), np.inf)
    structural_rejection = np.full((len(samples), 1), -np.inf)
    for index, sample in enumerate(samples):
        positions = base.copy()
        positions[variable_mask] = sample
        model = TrussModel(
            positions,
            definition.connectivity,
            areas,
            moduli,
            definition.node_forces,
            definition.prescribed_displacements,
        )
        try:
            geometry = prepare_truss_geometry(model)
            result = analyze_truss(model, geometry=geometry)
        except TrussDesignRejectedError:
            structural_rejection[index] = np.inf
            continue
        lengths = geometry.lengths
        displacement = _load_direction_displacement(result.displacements, definition.node_forces)
        measures = [np.array([displacement])]
        if element_density is not None:
            measures.append(np.array([np.sum(element_density * lengths * areas)]))
        measures.append(np.abs(result.stress))
        if moments is not None:
            compression = np.maximum(-result.axial_force, 0.0)
            measures.append(compression * lengths**2 / (np.pi**2 * moduli * moments))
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
    Two bars connect fixed nodes at (0,0) and (0,1) to the free node at (1,0.5). Apply the
    supplied vertical load at that free node.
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
) -> MappingResult:
    """Evaluate tube designs given as sample-by-element property matrices.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports. Coordinates must be finite.
    radius, thickness, modulus, density, yield_strength : ndarray of shape (n_samples, n_elements)
        Validated positive finite tube and material properties, one row per design.
    material_feasibility_estimator : callable or None
        Called as ``estimator(modulus_row, density_row)``; it must return one finite score per
        element. ``None`` omits the material columns.

    Returns
    -------
    MappingResult
        The record described in :func:`evaluate_truss_bar_properties`, which also documents
        the formulas and the rejection rule.

    Raises
    ------
    ValueError
        If the estimator returns an invalid result or a performance value of an evaluated
        design is not finite.
    TrussDesignRejectedError
        If the fixed geometry has a zero-length element or its supports leave a mechanism.

    Notes
    -----
    The steps are:

    1. Prepare the fixed geometry once. Its rigidity does not depend on the materials.
    2. Store the ``thickness - radius`` deficits of every design.
    3. Keep the designs whose walls are no thicker than their radii. Evaluate their section
       formulas in one array operation, because they do not need the equilibrium solve.
    4. Solve equilibrium for each kept design. A rejected solve keeps the ``+inf`` row.
       Mark each accepted solve as satisfied (``-inf``) in the structural-rejection column;
       every other design keeps ``+inf`` there.
    5. Call the material-feasibility estimator for every design, when one is supplied. It
       depends only on the materials, so it also scores designs with an invalid tube.
    """
    names = truss_performance_names(definition, normalized_stress=True)
    number_samples, number_elements = radius.shape
    material_columns = 0 if material_feasibility_estimator is None else number_elements
    # Step 1: fixed geometry. Unit areas and moduli only build a model; they do not matter.
    unit = np.ones(number_elements)
    geometry = prepare_truss_geometry(_model(definition, unit, unit))
    lengths = geometry.lengths
    # Step 2: wall-thickness deficits. Positive values have no physical tube. The last
    # column is the structural rejection; it stays +inf until a design's solve is accepted.
    feasibility = np.empty(
        (number_samples, number_elements + material_columns + 1), dtype=np.float64
    )
    feasibility[:, :number_elements] = thickness - radius
    feasibility[:, -1] = np.inf
    # Step 3: section formulas for the designs with a physical tube in every element.
    performance = np.full((number_samples, len(names)), np.inf)
    valid = np.flatnonzero(np.all(thickness <= radius, axis=1))
    outer, wall = radius[valid], thickness[valid]
    area = np.pi * wall * (2.0 * outer - wall)
    inertia = area * (outer**2 + (outer - wall) ** 2) / 4.0
    euler_load = np.pi**2 * modulus[valid] * inertia / lengths**2
    mass = np.sum(density[valid] * area * lengths, axis=1)
    # Step 4: one equilibrium solve per kept design.
    for position, index in enumerate(valid.tolist()):
        try:
            result = analyze_truss(
                _model(definition, area[position], modulus[index]), geometry=geometry
            )
        except TrussDesignRejectedError:
            continue
        feasibility[index, -1] = -np.inf
        performance[index] = np.concatenate(
            (
                [_load_direction_displacement(result.displacements, definition.node_forces)],
                [mass[position]],
                np.abs(result.stress) / yield_strength[index],
                np.maximum(-result.axial_force, 0.0) / euler_load[position],
            )
        )
        _require_finite_performance(performance[index], names)
    # Step 5: material scores.
    if material_feasibility_estimator is not None:
        for index in range(number_samples):
            score = as_float_array(
                material_feasibility_estimator(modulus[index], density[index]),
                name="material_feasibility_estimator",
            ).reshape(-1)
            if score.size != number_elements or np.any(~np.isfinite(score)):
                raise ValueError(
                    "material_feasibility_estimator must return one finite score per element"
                )
            feasibility[index, number_elements:-1] = score
    return MappingResult(performance, feasibility, names)


def _model(
    definition: TrussApplicationDefinition, area: FloatArray, modulus: FloatArray
) -> TrussModel:
    """Combine a fixed-coordinate definition with element areas and moduli into a model.

    ``area`` and ``modulus`` hold one positive finite value per element. Return the validated
    :class:`~designopt.truss.analysis.TrussModel`; its construction raises ValueError for
    invalid values.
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
    """
    force = forces.reshape(-1)
    magnitude = float(np.linalg.norm(force))
    if magnitude == 0.0:
        return 0.0
    return float(displacements.reshape(-1) @ force) / magnitude


def _require_finite_performance(row: FloatArray, names: tuple[str, ...]) -> None:
    """Raise ValueError that names the first performance value that is not finite.

    Parameters
    ----------
    row : ndarray of shape (n_measures,)
        Performance measures of one evaluated design.
    names : tuple[str, ...]
        Performance column names aligned with ``row``.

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


def _tube_triplets(designs: object, number_elements: int) -> FloatArray:
    """Split radius, thickness, and modulus design triplets into sample-by-element matrices.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * number_elements)
        Positive finite ``radius, thickness, modulus`` triplets, one triplet per element.
    number_elements : int
        Number of truss elements.

    Returns
    -------
    ndarray of shape (3, n_samples, number_elements)
        Radius, thickness, and modulus matrices, in this order along the first axis.

    Raises
    ------
    ValueError
        If ``designs`` is not a two-dimensional array of positive finite values with three
        values per element.
    """
    samples = _positive_samples(designs, block_count=3 * number_elements)
    if samples.shape[1] != 3 * number_elements:
        raise ValueError("designs must contain radius, thickness, and modulus per element")
    return np.moveaxis(samples.reshape(-1, number_elements, 3), 2, 0)


def _positive_samples(value: object, *, block_count: int) -> FloatArray:
    """Validate positive finite design rows whose length is a multiple of ``block_count``.

    Parameters
    ----------
    value : array_like of shape (n_samples, n_columns)
        Design matrix, one design per row.
    block_count : int
        Positive number that must divide ``n_columns``.

    Returns
    -------
    ndarray of shape (n_samples, n_columns)
        Validated ``float64`` designs.

    Raises
    ------
    ValueError
        If ``value`` is not two-dimensional, has no columns, has a column count that is not a
        multiple of ``block_count``, or holds a value that is not finite or not positive.
    """
    samples = as_samples(value, name="designs")
    if samples.shape[1] == 0 or samples.shape[1] % block_count != 0 or np.any(samples <= 0.0):
        raise ValueError(f"designs must contain positive finite blocks divisible by {block_count}")
    return samples


def _element_property(value: object, rows: int, columns: int, name: str) -> FloatArray:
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
