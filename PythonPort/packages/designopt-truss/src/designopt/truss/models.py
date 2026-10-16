"""Evaluate truss designs with variable materials, tube dimensions, or node positions.

Return displacement, mass, stress, buckling, and available physical-feasibility measures. Supply
geometry as data to reusable models instead of duplicating solver scripts. Each design uses the
direct-stiffness solver with its material or geometry values. Fixed geometry can be prepared
once while each design rebuilds material stiffness.

Supported input domain: ordinary engineering magnitudes in double precision, the same domain as
:mod:`designopt.truss.analysis`. Formulas are written in their plain form. A response that is not
finite raises ValueError that names the quantity.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid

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
    TrussGeometry,
    TrussModel,
    _element_values,
    _validate_connectivity,
    analyze_truss,
    prepare_truss_geometry,
)

type MaterialEstimator = Callable[[FloatArray], FloatArray]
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


@dataclass(frozen=True, slots=True, eq=False)
class TrussBarEvaluation(ImmutableArrayRecord):
    """Store performance and physical-feasibility deficits for truss-bar designs.

    Attributes
    ----------
    performance : ndarray
        Displacement, mass, stress-ratio, and buckling-ratio data, with one design per row.
    physical_feasibility : ndarray
        Tube-geometry deficits and optional material feasibility scores. Nonpositive values
        satisfy the corresponding feasibility condition.
    performance_names : tuple[str, ...]
        Names aligned with performance columns; an empty tuple omits metadata.

    Raises
    ------
    ValueError
        If response arrays are not finite, row counts differ, or supplied names do not match
        columns.

    Notes
    -----
    A separate performance or feasibility output group is a channel. A signed feasibility
    difference is a deficit: positive violates its condition and nonpositive satisfies it. These
    deficits are distinct from force-balance residuals in the equilibrium solver.
    """

    performance: FloatArray
    physical_feasibility: FloatArray
    performance_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Retain finite channels in independent copies with one design per row."""
        performance = as_samples(self.performance, name="performance")
        feasibility = as_samples(self.physical_feasibility, name="physical_feasibility")
        if performance.shape[0] != feasibility.shape[0]:
            raise ValueError("physical_feasibility rows must match performance")
        if self.performance_names and len(self.performance_names) != performance.shape[1]:
            raise ValueError("performance_names must describe each performance column")
        object.__setattr__(self, "performance", performance)
        object.__setattr__(self, "physical_feasibility", feasibility)
        ImmutableArrayRecord.__post_init__(self)

    def to_mapping_result(self) -> MappingResult:
        """Return finite measures and column metadata for core evaluators.

        Returns
        -------
        MappingResult
            Performance, physical feasibility, and names accepted by the core evaluation interface.

        Notes
        -----
        Keep physical feasibility separate from performance. Core evaluators apply their own
        performance requirements and combine the resulting deficits with these physical conditions.
        """
        return MappingResult(self.performance, self.physical_feasibility, self.performance_names)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTrussApplication(ImmutableArrayRecord):
    """Retain fixed geometry for reuse across separately evaluated design batches.

    Pass the record as ``prepared=`` to the three tube evaluators.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Geometry, supports, and loads. Coordinates must be finite and fixed.

    Attributes
    ----------
    geometry : TrussGeometry
        Read-only geometry derived from the definition, including its support-specific rigidity
        check.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length or supports leave an unresolved mechanism.
    ValueError
        If coordinates are not finite.

    Notes
    -----
    Geometry assembly maps, lengths, supports, and the material-independent rigidity check are
    prepared once. Every material design still rebuilds its stiffness matrix and factorization.
    """

    definition: TrussApplicationDefinition
    geometry: TrussGeometry = field(init=False)

    def __post_init__(self) -> None:
        """Prepare validated fixed geometry without retaining material state."""
        unit = np.ones(_number_elements(self.definition))
        object.__setattr__(
            self, "geometry", prepare_truss_geometry(_model(self.definition, unit, unit))
        )
        ImmutableArrayRecord.__post_init__(self)


def two_bar_continuous_stiffness(
    designs: object,
    *,
    lengths: tuple[float, float],
    interpolation_points: int,
) -> FloatArray:
    """Evaluate two parallel bars whose modulus and area vary along their lengths.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 4 * n_divisions)
        Four positive blocks: Young's modulus and cross-sectional area for bar one, followed
        by modulus and area for bar two. Control values are equally spaced along each bar.
        One control value per block gives a constant profile.
    lengths : tuple[float, float]
        Positive finite bar lengths.
    interpolation_points : int
        At least two uniformly spaced integration points per bar. More points increase
        quadrature work and can resolve narrow low-rigidity regions better.
        No error bound is returned. Repeat with a finer grid and check stiffness stability.

    Returns
    -------
    ndarray of shape (n_samples,)
        Equivalent axial stiffness of the two parallel bars, in force-per-length units.

    Raises
    ------
    ValueError
        If designs, lengths, or integration count are invalid, or the stiffness is not finite.

    Notes
    -----
    Axial rigidity is the product ``E(x) A(x)`` of modulus and area. Compliance is extension per
    unit axial force: ``c = integral(1 / (E(x) A(x)), x, 0, L)``. Stiffness is ``1 / c``.
    Parallel bars share one extension, so their forces and stiffnesses add.

    The control values are interpolated with one cubic segment per interval. Slopes are chosen
    so that each segment keeps the monotonic shape of its control values and adds no new
    extrema; this is shape-preserving piecewise cubic Hermite interpolation (PCHIP). The
    compliance integral uses the trapezoidal rule on ``interpolation_points`` uniform points.
    """
    samples = _positive_samples(designs, block_count=4)
    modulus_1, area_1, modulus_2, area_2 = np.split(samples, 4, axis=1)
    return _parallel_stiffness(
        (modulus_1, modulus_2),
        (area_1, area_2),
        lengths=lengths,
        interpolation_points=interpolation_points,
    )


def two_bar_continuous_area_stiffness(
    designs: object,
    *,
    lengths: tuple[float, float],
    young_moduli: tuple[float, float],
    interpolation_points: int,
) -> FloatArray:
    """Evaluate two parallel bars with varying area and constant Young's moduli.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2 * n_divisions)
        Positive area blocks for bars one and two, at equally spaced control points.
    lengths, young_moduli : tuple[float, float]
        Positive bar lengths and constant moduli.
    interpolation_points : int
        At least two uniformly spaced integration points per bar. More points increase
        quadrature work and can resolve narrow low-rigidity regions better.
        No error bound is returned. Repeat with a finer grid and check stiffness stability.

    Returns
    -------
    ndarray of shape (n_samples,)
        Equivalent parallel axial stiffness, in force-per-length units.

    Raises
    ------
    ValueError
        If designs, lengths, moduli, or integration count are invalid, or the stiffness is not
        finite.

    Notes
    -----
    This is :func:`two_bar_continuous_stiffness` with a constant modulus profile on each bar.
    """
    samples = _positive_samples(designs, block_count=2)
    area_1, area_2 = np.split(samples, 2, axis=1)
    moduli = _element_values(young_moduli, 2, "young_moduli")
    return _parallel_stiffness(
        (np.full_like(area_1, moduli[0]), np.full_like(area_2, moduli[1])),
        (area_1, area_2),
        lengths=lengths,
        interpolation_points=interpolation_points,
    )


def evaluate_truss_bar_properties(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    prepared: PreparedTrussApplication | None = None,
) -> TrussBarEvaluation:
    """Evaluate variable tube geometry and material properties per truss bar.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5 * n_elements)
        Positive consecutive ``radius, thickness, modulus, density, yield_strength`` values
        for every element. Radius and thickness use length units.
        Modulus and yield strength use force-per-area units.
        Density uses mass per volume. Keep all units consistent with the definition.
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports.
    material_feasibility_estimator : callable, optional
        Called as ``estimator(modulus, density)`` for each design and must return one finite
        score per element. Nonpositive scores satisfy the material conditions. Only ``None``
        omits this output group; a callable object whose Boolean value is false still counts.
    prepared : PreparedTrussApplication, optional
        Reuse fixed-geometry checks across calls. Its definition must match ``definition``.

    Returns
    -------
    TrussBarEvaluation
        Performance columns are scalar load-direction displacement, total mass, absolute
        stress/yield-strength ratios, and compression/buckling ratios. Feasibility starts
        with ``thickness - radius`` and optionally appends material scores.

    Raises
    ------
    ValueError
        If the design layout is invalid, a tube has ``thickness >= 2 * radius``, the material
        estimator returns an invalid result, or a response is not finite.
    TrussDesignRejectedError
        If geometry or equilibrium cannot establish a usable physical response.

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
        _prepared_geometry(definition, prepared),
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
    prepared: PreparedTrussApplication | None = None,
) -> TrussBarEvaluation:
    """Evaluate radius/thickness/modulus designs with fixed density and yield strength.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive ``radius, thickness, modulus`` triplets. Radius and thickness use length units.
        Modulus uses force-per-area units.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions.
    density, yield_strength : array_like
        Positive scalar, per-element vector, or sample-by-element matrix.
        Density uses mass per volume; yield strength uses force per area.
        Scalar and per-element values are validated even for an empty design batch.
    material_feasibility_estimator : callable, optional
        As in :func:`evaluate_truss_bar_properties`.
    prepared : PreparedTrussApplication, optional
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    TrussBarEvaluation
        The responses of :func:`evaluate_truss_bar_properties` with these fixed properties.

    Raises
    ------
    ValueError
        If designs, fixed properties, or supplied scores are invalid, or a response is not
        finite.
    TrussDesignRejectedError
        If geometry or equilibrium cannot establish a usable physical response.
    """
    number_elements = _number_elements(definition)
    radius, thickness, modulus = _tube_triplets(designs, number_elements)
    rows = len(radius)
    return _evaluate_tubes(
        definition,
        _prepared_geometry(definition, prepared),
        radius,
        thickness,
        modulus,
        _element_property(density, rows, number_elements, "density"),
        _element_property(yield_strength, rows, number_elements, "yield_strength"),
        material_feasibility_estimator,
    )


def evaluate_truss_bar_properties_dependent_material(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    density_estimator: MaterialEstimator,
    yield_strength_estimator: MaterialEstimator,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    prepared: PreparedTrussApplication | None = None,
) -> TrussBarEvaluation:
    """Evaluate tube designs whose density and yield strength depend on modulus.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive radius, thickness, and modulus triplets. Radius and thickness use length units.
        Modulus uses force-per-area units.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions.
    density_estimator, yield_strength_estimator : callable
        Functions called once with the full ``(n_samples, n_elements)`` modulus matrix.
        Each returns positive finite scalar, per-element, or sample-by-element properties.
        Density uses mass-per-volume units; yield strength uses force-per-area units.
    material_feasibility_estimator : callable, optional
        As in :func:`evaluate_truss_bar_properties`.
    prepared : PreparedTrussApplication, optional
        As in :func:`evaluate_truss_bar_properties`.

    Returns
    -------
    TrussBarEvaluation
        The responses of :func:`evaluate_truss_bar_properties` with the estimated properties.

    Raises
    ------
    ValueError
        If designs or estimated properties are invalid, or a response is not finite.
    TrussDesignRejectedError
        If geometry or equilibrium cannot establish a usable physical response.

    Notes
    -----
    Each estimator receives the complete modulus matrix in one call (vectorized evaluation).
    """
    number_elements = _number_elements(definition)
    radius, thickness, modulus = _tube_triplets(designs, number_elements)
    rows = len(radius)
    return _evaluate_tubes(
        definition,
        _prepared_geometry(definition, prepared),
        radius,
        thickness,
        modulus,
        _element_property(density_estimator(modulus), rows, number_elements, "density_estimator"),
        _element_property(
            yield_strength_estimator(modulus), rows, number_elements, "yield_strength_estimator"
        ),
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
    available_measures_only: bool = False,
) -> FloatArray:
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
        Positive scalar or one value per element. Areas use length squared. Young's modulus uses
        force per area.
    density, moments_of_inertia : array_like, optional
        Positive scalar or per-element values used for mass and Euler buckling. Density uses mass
        per volume; the second moment of area uses length to the fourth power.
    available_measures_only : bool, default=False
        Omit unavailable mass and buckling columns. Use :func:`truss_performance_names`
        with the same availability flags for column metadata. The default keeps explicit
        ``-inf`` markers for unavailable measures.

    Returns
    -------
    ndarray of shape (n_samples, n_measures)
        Load-direction displacement, total mass, absolute stresses, and nonnegative
        compression/buckling-load ratios. The first column is ``dot(force, displacement) /
        norm(force)`` over the complete load case and is zero for zero load. Tension has zero
        buckling demand. Mass is ``-inf`` when density is absent; every buckling value is
        ``-inf`` when inertia is absent. A row whose geometry or equilibrium is rejected
        (:class:`TrussDesignRejectedError`) is ``+inf``; other rows keep their responses.

    Raises
    ------
    ValueError
        If inputs are malformed or an available response is not finite.

    Notes
    -----
    Fill the NaN coordinates from each design row, prepare that geometry, and solve equilibrium.
    The Euler load is ``pi**2 * E * I / L**2``; the buckling ratio is compression force divided
    by this load. The ``-inf`` markers are neutral for upper-bound requirements. Only known
    structural failures become ``+inf`` rejection rows. Out-of-range arithmetic raises, so it
    cannot masquerade as a physical rejection.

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
    names = truss_performance_names(definition)
    output = np.empty((len(samples), len(names)), dtype=np.float64)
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
            output[index] = np.inf
            continue
        lengths = geometry.lengths
        mass = -np.inf if element_density is None else np.sum(element_density * lengths * areas)
        compression = np.maximum(result.axial_forces[:, 0], 0.0)
        buckling = (
            np.full(number_elements, -np.inf)
            if moments is None
            else compression * lengths**2 / (np.pi**2 * moduli * moments)
        )
        output[index] = np.concatenate(
            (
                [_load_direction_displacement(result.displacements, definition.node_forces)],
                [mass],
                np.abs(result.stress),
                buckling,
            )
        )
        _require_finite_performance(output[index], names)
    if available_measures_only:
        keep = np.ones(len(names), dtype=np.bool_)
        keep[1] = density is not None
        keep[2 + number_elements :] = moments_of_inertia is not None
        return output[:, keep]
    return output


def truss_performance_names(
    definition: TrussApplicationDefinition,
    *,
    include_mass: bool = True,
    include_buckling: bool = True,
    normalized_stress: bool = False,
) -> tuple[str, ...]:
    """Return names aligned with displacement, mass, stress, and buckling output columns.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Source connectivity that determines the element count.
    include_mass, include_buckling : bool, default=True
        Include names for the corresponding available measures.
    normalized_stress : bool, default=False
        Name dimensionless stress-to-yield ratios when True; otherwise name physical stresses.

    Returns
    -------
    tuple[str, ...]
        Column names in application output order, with element indices starting at zero.

    Notes
    -----
    The first scalar displacement column is present even for zero load. Disable mass/buckling
    names when requesting only available movable-truss measures and their corresponding optional
    properties are absent. Tube models normalize stress by yield strength; set
    ``normalized_stress=True`` for their ratio names. Movable models use physical stress names.
    """
    names = ["displacement_in_load_direction"]
    if include_mass:
        names.append("mass")
    stress_name = "stress_to_yield_ratio" if normalized_stress else "stress"
    names.extend(f"{stress_name}[{index}]" for index in range(_number_elements(definition)))
    if include_buckling:
        names.extend(f"buckling_ratio[{index}]" for index in range(_number_elements(definition)))
    return tuple(names)


def two_bar_definition(*, load: float = -60_000.0) -> TrussApplicationDefinition:
    """Return the planar two-bar truss structure.

    Parameters
    ----------
    load : float, default=-60000
        Vertical force applied to the free node; negative acts downward.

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
    geometry: TrussGeometry,
    radius: FloatArray,
    thickness: FloatArray,
    modulus: FloatArray,
    density: FloatArray,
    yield_strength: FloatArray,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None,
) -> TrussBarEvaluation:
    """Evaluate tube designs given as sample-by-element property matrices.

    All property arguments have shape ``(n_samples, n_elements)`` and hold validated positive
    finite values. The formulas are documented in :func:`evaluate_truss_bar_properties`.
    """
    names = truss_performance_names(definition, normalized_stress=True)
    number_samples, number_elements = radius.shape
    material_columns = 0 if material_feasibility_estimator is None else number_elements
    performance = np.empty((number_samples, len(names)), dtype=np.float64)
    feasibility = np.empty((number_samples, number_elements + material_columns), dtype=np.float64)
    lengths = geometry.lengths
    for index in range(number_samples):
        r, t, elastic_modulus = radius[index], thickness[index], modulus[index]
        if np.any(t >= 2.0 * r):
            raise ValueError("tube thickness must be below twice the radius for a positive area")
        area = np.pi * t * (2.0 * r - t)
        inertia = area * (r**2 + (r - t) ** 2) / 4.0
        euler_load = np.pi**2 * elastic_modulus * inertia / lengths**2
        result = analyze_truss(_model(definition, area, elastic_modulus), geometry=geometry)
        performance[index] = np.concatenate(
            (
                [_load_direction_displacement(result.displacements, definition.node_forces)],
                [np.sum(density[index] * area * lengths)],
                np.abs(result.stress) / yield_strength[index],
                np.maximum(result.axial_forces[:, 0], 0.0) / euler_load,
            )
        )
        _require_finite_performance(performance[index], names)
        feasibility[index, :number_elements] = t - r
        if material_feasibility_estimator is not None:
            score = as_float_array(
                material_feasibility_estimator(elastic_modulus, density[index]),
                name="material_feasibility_estimator",
            ).reshape(-1)
            if score.size != number_elements or np.any(~np.isfinite(score)):
                raise ValueError(
                    "material_feasibility_estimator must return one finite score per element"
                )
            feasibility[index, number_elements:] = score
    return TrussBarEvaluation(performance, feasibility, names)


def _parallel_stiffness(
    moduli: tuple[FloatArray, FloatArray],
    areas: tuple[FloatArray, FloatArray],
    *,
    lengths: tuple[float, float],
    interpolation_points: int,
) -> FloatArray:
    """Integrate the compliance of two bars with varying rigidity and add their stiffnesses.

    ``moduli`` and ``areas`` hold one ``(n_samples, n_control_points)`` profile matrix per bar.
    The method is documented in :func:`two_bar_continuous_stiffness`.
    """
    length_values = _element_values(lengths, 2, "lengths")
    if (
        isinstance(interpolation_points, (bool, np.bool_))
        or not isinstance(interpolation_points, (int, np.integer))
        or interpolation_points < 2
    ):
        raise ValueError("interpolation_points must be an integer of at least two")
    fine = np.linspace(0.0, 1.0, interpolation_points)
    stiffness = np.zeros(moduli[0].shape[0], dtype=np.float64)
    for length, modulus, area in zip(length_values, moduli, areas, strict=True):
        for index in range(len(stiffness)):
            rigidity = _positive_profile_values(modulus[index], fine) * _positive_profile_values(
                area[index], fine
            )
            stiffness[index] += 1.0 / (length * trapezoid(1.0 / rigidity, fine))
    if not np.all(np.isfinite(stiffness)):
        raise ValueError("continuous stiffness is not finite")
    return stiffness


def _positive_profile_values(profile: FloatArray, coordinates: FloatArray) -> FloatArray:
    """Evaluate a positive profile without introducing new extrema.

    Parameters
    ----------
    profile : ndarray of shape (n_points,)
        One or more validated finite positive values at equally spaced points from zero to one.
    coordinates : ndarray
        Evaluation coordinates in the closed unit interval.

    Returns
    -------
    ndarray
        Positive interpolated values, retaining every exact control-point value.

    Notes
    -----
    Use one cubic segment per interval, with slopes that avoid new extrema.
    This method is shape-preserving piecewise cubic Hermite interpolation (PCHIP).
    Interior slopes use harmonic means between same-sign secants. A secant is the
    straight-line slope between neighboring values. At a turning point, the slope is zero.
    Endpoints use a one-sided slope estimate, limited to preserve the interval shape.
    Compute each slope relative to its interval's secant. These ratios remain bounded
    even when the unscaled slope exceeds the floating-point range.
    Blend adjacent positive values on their local scale. Restore knots directly so a
    very small endpoint cannot disappear through normalization.
    Match exact control coordinates directly. Nearby coordinates remain inside their cubic
    intervals; no distance tolerance snaps them to control values.
    """
    if profile.size == 1:
        return np.full(coordinates.shape, profile[0])
    differences = np.diff(profile)
    left_ratios = np.ones(differences.shape)
    right_ratios = np.ones(differences.shape)
    if differences.size > 1:
        for current, adjacent, destination in (
            (differences[1:], differences[:-1], left_ratios[1:]),
            (differences[:-1], differences[1:], right_ratios[:-1]),
        ):
            same_direction = (np.sign(current) == np.sign(adjacent)) & (current != 0.0)
            smaller = np.minimum(np.abs(current), np.abs(adjacent))
            larger = np.maximum(np.abs(current), np.abs(adjacent))
            ratio = np.divide(smaller, larger, out=np.zeros_like(smaller), where=larger != 0.0)
            destination[:] = np.where(
                same_direction,
                np.where(np.abs(adjacent) >= np.abs(current), 2.0, 2.0 * ratio) / (1.0 + ratio),
                0.0,
            )
        for current, adjacent, destination, index in (
            (differences[0], differences[1], left_ratios, 0),
            (differences[-1], differences[-2], right_ratios, -1),
        ):
            if current == 0.0:
                destination[index] = 0.0
            else:
                with np.errstate(over="ignore"):
                    ratio = abs(adjacent) / abs(current)
                destination[index] = (
                    max(0.0, (3.0 - ratio) / 2.0)
                    if np.sign(current) == np.sign(adjacent)
                    else min(3.0, (3.0 + ratio) / 2.0)
                )
    control_coordinates = np.linspace(0.0, 1.0, profile.size)
    intervals = np.clip(
        np.searchsorted(control_coordinates, coordinates, side="right") - 1,
        0,
        differences.size - 1,
    )
    interval_width = control_coordinates[intervals + 1] - control_coordinates[intervals]
    fraction = (coordinates - control_coordinates[intervals]) / interval_width
    reverse_fraction = (control_coordinates[intervals + 1] - coordinates) / interval_width
    left = left_ratios[intervals]
    right = right_ratios[intervals]
    end_weight = fraction * (
        left + fraction * (3.0 - 2.0 * left - right + fraction * (-2.0 + left + right))
    )
    start_weight = reverse_fraction * (
        right
        + reverse_fraction * (3.0 - 2.0 * right - left + reverse_fraction * (-2.0 + right + left))
    )
    # Evaluate both weights directly. Subtracting a near-unit weight from one can
    # erase the small contribution next to an extreme control value.
    start_weight = np.clip(start_weight, 0.0, 1.0)
    end_weight = np.clip(end_weight, 0.0, 1.0)
    start, end = profile[intervals], profile[intervals + 1]
    local_scale = np.maximum(start, end)
    with np.errstate(under="ignore"):
        normalized = start_weight * (start / local_scale) + end_weight * (end / local_scale)
        values = np.maximum(np.minimum(start, end), np.minimum(normalized, 1.0) * local_scale)
    knot_indices = np.minimum(
        np.searchsorted(control_coordinates, coordinates, side="left"), profile.size - 1
    )
    at_control_point = coordinates == control_coordinates[knot_indices]
    return np.where(at_control_point, profile[knot_indices], values)


def _model(
    definition: TrussApplicationDefinition, area: FloatArray, modulus: FloatArray
) -> TrussModel:
    """Combine a fixed-coordinate application definition with element areas and moduli."""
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


def _prepared_geometry(
    definition: TrussApplicationDefinition, prepared: PreparedTrussApplication | None
) -> TrussGeometry:
    """Return the prepared geometry for ``definition``, preparing it when none is supplied.

    Raises ValueError when a supplied record was prepared for a different definition.
    """
    if prepared is None:
        return PreparedTrussApplication(definition).geometry
    if prepared.definition != definition:
        raise ValueError("prepared definition must match geometry, supports and loads")
    return prepared.geometry


def _load_direction_displacement(displacements: FloatArray, forces: FloatArray) -> float:
    """Return the displacement along the complete load vector, or zero when unloaded.

    The value is ``dot(force, displacement) / norm(force)`` over all nodes. Force times
    displacement is work, so this gives one distance along the load even when several nodes
    are loaded.
    """
    force = forces.reshape(-1)
    magnitude = float(np.linalg.norm(force))
    if magnitude == 0.0:
        return 0.0
    return float(displacements.reshape(-1) @ force) / magnitude


def _require_finite_performance(row: FloatArray, names: tuple[str, ...]) -> None:
    """Raise ValueError that names the first performance value that is NaN or ``+inf``.

    ``-inf`` passes, because it marks an unavailable movable-node measure.
    """
    invalid = np.flatnonzero(np.isnan(row) | np.isposinf(row))
    if invalid.size:
        raise ValueError(f"truss performance {names[invalid[0]]} is not finite")


def _tube_triplets(designs: object, number_elements: int) -> FloatArray:
    """Split radius, thickness, and modulus design triplets into sample-by-element matrices."""
    samples = _positive_samples(designs, block_count=3 * number_elements)
    if samples.shape[1] != 3 * number_elements:
        raise ValueError("designs must contain radius, thickness, and modulus per element")
    return np.moveaxis(samples.reshape(-1, number_elements, 3), 2, 0)


def _positive_samples(value: object, *, block_count: int) -> FloatArray:
    """Validate positive finite design rows that divide into ``block_count`` equal blocks.

    ``value`` must be two-dimensional, one design per row. Raises ValueError otherwise.
    """
    samples = as_samples(value, name="designs")
    if samples.shape[1] == 0 or samples.shape[1] % block_count != 0 or np.any(samples <= 0.0):
        raise ValueError(f"designs must contain positive finite blocks divisible by {block_count}")
    return samples


def _element_property(value: object, rows: int, columns: int, name: str) -> FloatArray:
    """Repeat a positive property to a ``(rows, columns)`` sample-by-element matrix.

    ``value`` is a positive finite scalar, a per-element vector, or the complete matrix.
    Scalar and vector values are checked before repetition, so an invalid value fails even
    when ``rows`` is zero. Raises ValueError that names ``name``.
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
