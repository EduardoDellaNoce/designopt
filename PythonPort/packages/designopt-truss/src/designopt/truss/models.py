"""Application-level truss designs with variable materials and geometry.

The module consolidates continuous stiffness, variable tube/material
properties, and movable-node models. Each geometry is data supplied to these
reusable typed functions, not a separate solver program.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from designopt.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_integer_array,
    as_samples,
)
from designopt.core.mapping import MappingResult
from designopt.truss.analysis import (
    TrussModel,
    _row_norm,
    _validate_connectivity,
    analyze_truss,
    prepare_truss_geometry,
)

type MaterialEstimator = Callable[[FloatArray], FloatArray]
type MaterialFeasibilityEstimator = Callable[[FloatArray, FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class TrussApplicationDefinition(ImmutableArrayRecord):
    """Geometry, supports, and loads shared by application-level truss models.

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
        Zero-based start/end node indices.
    """

    node_positions: FloatArray
    prescribed_displacements: FloatArray | NDArray[np.bool_]
    node_forces: FloatArray
    connectivity: IntArray


@dataclass(frozen=True, slots=True)
class TrussBarEvaluation(ImmutableArrayRecord):
    """Performance and physical-feasibility measures for truss-bar designs.

    Attributes
    ----------
    performance : ndarray
        Sample-major displacement, mass, stress-ratio, and buckling-ratio data.
    physical_feasibility : ndarray
        Tube-geometry deficits and optional material feasibility scores.
        Nonpositive values satisfy the corresponding feasibility condition.
    """

    performance: FloatArray
    physical_feasibility: FloatArray
    performance_names: tuple[str, ...] = ()

    def to_mapping_result(self) -> MappingResult:
        """Return finite measures and column metadata for core evaluators."""
        return MappingResult(self.performance, self.physical_feasibility, self.performance_names)


def two_bar_continuous_stiffness(
    designs: object,
    *,
    lengths: tuple[float, float],
    interpolation_points: int,
) -> FloatArray:
    """Evaluate two bars whose modulus and area vary along their lengths.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 4 * n_divisions)
        Four positive blocks: Young's modulus and cross-sectional area for bar
        one, followed by modulus and area for bar two.
    lengths : tuple[float, float]
        Positive finite bar lengths.
    interpolation_points : int
        At least two integration points per bar.

    Returns
    -------
    ndarray of shape (n_samples,)
        Equivalent axial stiffness of the two parallel bars. Each bar uses
        ``1 / integral(1 / (E(x) A(x)), x)`` and the two stiffnesses are added.

    Notes
    -----
    Each row contains four equally sized blocks: modulus and area for bar one,
    followed by modulus and area for bar two.
    """

    samples = _positive_samples(designs, block_count=4)
    divisions = samples.shape[1] // 4
    modulus_1 = samples[:, :divisions]
    area_1 = samples[:, divisions : 2 * divisions]
    modulus_2 = samples[:, 2 * divisions : 3 * divisions]
    area_2 = samples[:, 3 * divisions :]
    return _parallel_stiffness(
        modulus_1,
        area_1,
        modulus_2,
        area_2,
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
    """Evaluate two continuous parallel bars with fixed Young's moduli.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2 * n_divisions)
        Positive area blocks for bars one and two.
    lengths, young_moduli : tuple[float, float]
        Positive bar lengths and constant moduli.
    interpolation_points : int
        At least two quadrature-grid points.

    Returns
    -------
    ndarray of shape (n_samples,)
        Equivalent parallel axial stiffness.
    """

    samples = _positive_samples(designs, block_count=2)
    divisions = samples.shape[1] // 2
    area_1 = samples[:, :divisions]
    area_2 = samples[:, divisions:]
    fixed_moduli = _single_element_property(young_moduli, 2, "young_moduli")
    modulus_1 = np.full_like(area_1, fixed_moduli[0])
    modulus_2 = np.full_like(area_2, fixed_moduli[1])
    return _parallel_stiffness(
        modulus_1,
        area_1,
        modulus_2,
        area_2,
        lengths=lengths,
        interpolation_points=interpolation_points,
    )


def evaluate_truss_bar_properties(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
) -> TrussBarEvaluation:
    """Evaluate variable tube geometry and material properties per truss bar.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5 * n_elements)
        Positive consecutive ``radius, thickness, modulus, density,
        yield_strength`` values for every element.
    definition : TrussApplicationDefinition
        Fixed geometry, connectivity, loads, and supports.
    material_feasibility_estimator : callable, optional
        Called as ``estimator(modulus, density)`` for each sample and must
        return one finite score per element.

    Returns
    -------
    TrussBarEvaluation
        Performance columns are scalar load-direction displacement, total mass,
        absolute stress/yield-strength ratios, and compression/buckling
        ratios. Feasibility starts with ``thickness - radius`` and optionally
        appends material scores.

    Raises
    ------
    ValueError
        If the design layout is invalid, tube area/inertia is nonpositive, or
        the material estimator returns an invalid result.
    """

    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=5 * number_elements)
    if samples.shape[1] != 5 * number_elements:
        raise ValueError("designs must contain five consecutive properties per element")
    number_samples = samples.shape[0]
    names = truss_performance_names(definition)
    performance = np.empty((number_samples, len(names)), dtype=np.float64)
    feasibility_columns = number_elements * (2 if material_feasibility_estimator else 1)
    feasibility = np.empty((number_samples, feasibility_columns), dtype=np.float64)
    lengths = _element_lengths(definition)
    geometry = None
    for index, sample in enumerate(samples):
        properties = sample.reshape(number_elements, 5)
        radius, thickness, modulus, density, yield_strength = properties.T
        area = np.pi * (radius**2 - (radius - thickness) ** 2)
        moment = (np.pi / 4.0) * (radius**4 - (radius - thickness) ** 4)
        if np.any(area <= 0.0) or np.any(moment <= 0.0):
            raise ValueError("tube thickness must produce positive area and inertia")
        model = _model(definition, area, modulus)
        if geometry is None:
            geometry = prepare_truss_geometry(model)
        result = analyze_truss(model, geometry=geometry)
        total_mass = float(np.sum(density * area * lengths))
        critical_load = np.pi**2 * modulus * moment / lengths**2
        stress_ratio = np.abs(result.stress) / yield_strength
        buckling_ratio = np.maximum(result.axial_forces[:, 0], 0.0) / critical_load
        tip_displacement = [
            _load_direction_displacement(result.displacements, definition.node_forces)
        ]
        performance[index] = np.concatenate(
            (tip_displacement, [total_mass], stress_ratio, buckling_ratio)
        )
        feasibility[index, :number_elements] = thickness - radius
        if material_feasibility_estimator is not None:
            material_score = as_float_array(
                material_feasibility_estimator(modulus, density),
                name="material_feasibility_estimator",
            ).reshape(-1)
            if material_score.size != number_elements or np.any(~np.isfinite(material_score)):
                raise ValueError(
                    "material_feasibility_estimator must return one finite score per element"
                )
            feasibility[index, number_elements:] = material_score
    return TrussBarEvaluation(performance, feasibility, names)


def evaluate_truss_bar_properties_fixed_material(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    density: object,
    yield_strength: object,
) -> TrussBarEvaluation:
    """Evaluate radius/thickness/modulus designs with fixed material properties.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive ``radius, thickness, modulus`` triplets.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions.
    density, yield_strength : array_like
        Positive scalar, per-element vector, or sample-by-element matrix.

    Returns
    -------
    TrussBarEvaluation
        Measures produced after expanding the fixed properties into the full
        five-property representation.
    """

    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=3 * number_elements)
    if samples.shape[1] != 3 * number_elements:
        raise ValueError("designs must contain radius, thickness, and modulus per element")
    density_matrix = _element_property(density, samples.shape[0], number_elements, "density")
    strength_matrix = _element_property(
        yield_strength, samples.shape[0], number_elements, "yield_strength"
    )
    expanded = np.empty((samples.shape[0], 5 * number_elements), dtype=np.float64)
    for index, sample in enumerate(samples):
        properties = sample.reshape(number_elements, 3)
        expanded[index] = np.column_stack(
            (properties, density_matrix[index], strength_matrix[index])
        ).reshape(-1)
    return evaluate_truss_bar_properties(expanded, definition)


def evaluate_truss_bar_properties_dependent_material(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    density_estimator: MaterialEstimator,
    yield_strength_estimator: MaterialEstimator,
) -> TrussBarEvaluation:
    """Evaluate tube designs whose density and strength depend on modulus.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive radius, thickness, and modulus triplets.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions.
    density_estimator, yield_strength_estimator : callable
        Vectorized functions receiving the ``(n_samples, n_elements)`` modulus
        matrix and returning scalar, element, or sample-by-element properties.

    Returns
    -------
    TrussBarEvaluation
        Truss measures using the estimated material properties.
    """

    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=3 * number_elements)
    modulus = samples.reshape(samples.shape[0], number_elements, 3)[:, :, 2]
    density = as_float_array(density_estimator(modulus), name="density_estimator")
    strength = as_float_array(yield_strength_estimator(modulus), name="yield_strength_estimator")
    return evaluate_truss_bar_properties_fixed_material(
        samples,
        definition,
        density=density,
        yield_strength=strength,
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
        Finite replacements for NaN coordinates in ``definition.node_positions``.
    definition : TrussApplicationDefinition
        Base geometry, connectivity, loads, and supports.
    cross_section_areas, young_moduli : array_like
        Positive scalar or one value per element.
    density, moments_of_inertia : array_like, optional
        Positive scalar or per-element values used for mass and Euler buckling.
    available_measures_only : bool, default=False
        Omit unavailable mass and buckling columns, producing finite measures
        suitable for ``CallableMapping`` and ``SurrogateMapping``. Use
        :func:`truss_performance_names` with the same availability flags for
        column metadata. The default preserves explicit ``-inf`` sentinels.

    Returns
    -------
    ndarray of shape (n_samples, n_measures)
        One work-conjugate load-direction displacement, total mass, absolute
        stresses, and nonnegative compression/buckling-load ratios. The first
        column is ``dot(force, displacement) / norm(force)`` over the complete
        load case and remains zero for zero load. Tension has zero buckling
        demand. Mass is ``-inf`` when
        density is absent; every buckling value is ``-inf`` when inertia is absent.
    """

    base = as_samples(definition.node_positions, name="node_positions", finite=False)
    if base.ndim != 2 or np.any(np.isinf(base)):
        raise ValueError("node_positions must be a matrix using NaN at movable coordinates")
    variable_mask = np.isnan(base)
    samples = as_samples(designs, name="designs")
    if (
        samples.ndim != 2
        or samples.shape[1] != int(np.sum(variable_mask))
        or np.any(~np.isfinite(samples))
    ):
        raise ValueError("designs must supply one finite value per movable node coordinate")
    number_elements = _number_elements(definition)
    areas = _single_element_property(cross_section_areas, number_elements, "cross_section_areas")
    moduli = _single_element_property(young_moduli, number_elements, "young_moduli")
    element_density = (
        None if density is None else _single_element_property(density, number_elements, "density")
    )
    moments = (
        None
        if moments_of_inertia is None
        else _single_element_property(moments_of_inertia, number_elements, "moments_of_inertia")
    )
    output = np.empty(
        (samples.shape[0], 2 + 2 * number_elements),
        dtype=np.float64,
    )
    for index, sample in enumerate(samples):
        positions = base.copy()
        positions[variable_mask] = sample
        current = TrussApplicationDefinition(
            positions,
            definition.prescribed_displacements,
            definition.node_forces,
            definition.connectivity,
        )
        result = analyze_truss(_model(current, areas, moduli))
        lengths = _element_lengths(current)
        total_mass = (
            -np.inf if element_density is None else float(np.sum(element_density * lengths * areas))
        )
        buckling = (
            np.full(number_elements, -np.inf)
            if moments is None
            else np.maximum(result.axial_forces[:, 0], 0.0)
            / (np.pi**2 * moduli * moments / lengths**2)
        )
        output[index] = np.concatenate(
            (
                [_load_direction_displacement(result.displacements, definition.node_forces)],
                [total_mass],
                np.abs(result.stress),
                buckling,
            )
        )
    if available_measures_only:
        keep = np.ones(output.shape[1], dtype=np.bool_)
        keep[1] = density is not None
        keep[2 + number_elements :] = moments_of_inertia is not None
        return output[:, keep]
    return output


def truss_performance_names(
    definition: TrussApplicationDefinition,
    *,
    include_mass: bool = True,
    include_buckling: bool = True,
) -> tuple[str, ...]:
    """Describe ordered application output columns using zero-based indices.

    The first scalar displacement column is present even for zero load.
    Disable mass/buckling names when requesting only available movable-truss
    measures and their corresponding optional properties are absent. Material
    models normalize stress by yield strength; movable models return stress.
    """
    names = ["displacement_in_load_direction"]
    if include_mass:
        names.append("mass")
    names.extend(f"stress[{index}]" for index in range(_number_elements(definition)))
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
    """

    return TrussApplicationDefinition(
        node_positions=np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]]),
        prescribed_displacements=np.array([[True, True], [True, True], [False, False]]),
        node_forces=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, load]]),
        connectivity=np.array([[0, 2], [1, 2]], dtype=np.int64),
    )


def _parallel_stiffness(
    modulus_1: FloatArray,
    area_1: FloatArray,
    modulus_2: FloatArray,
    area_2: FloatArray,
    *,
    lengths: tuple[float, float],
    interpolation_points: int,
) -> FloatArray:
    """Integrate two spatially varying axial compliances and add stiffnesses."""
    if any(not np.isfinite(length) or length <= 0.0 for length in lengths):
        raise ValueError("lengths must be positive and finite")
    if (
        isinstance(interpolation_points, (bool, np.bool_))
        or not isinstance(interpolation_points, (int, np.integer))
        or interpolation_points < 2
    ):
        raise ValueError("interpolation_points must be an integer of at least two")
    result = np.empty(area_1.shape[0], dtype=np.float64)
    for index in range(area_1.shape[0]):
        stiffness = 0.0
        for length, modulus, area in (
            (lengths[0], modulus_1[index], area_1[index]),
            (lengths[1], modulus_2[index], area_2[index]),
        ):
            base = np.linspace(0.0, length, area.size)
            fine = np.linspace(0.0, length, interpolation_points)
            if area.size == 1:
                modulus_fine = np.full(interpolation_points, modulus[0])
                area_fine = np.full(interpolation_points, area[0])
            else:
                modulus_fine = PchipInterpolator(base, modulus)(fine)
                area_fine = PchipInterpolator(base, area)(fine)
            stiffness += 1.0 / trapezoid(1.0 / (modulus_fine * area_fine), fine)
        result[index] = stiffness
    return result


def _model(
    definition: TrussApplicationDefinition,
    area: FloatArray,
    modulus: FloatArray,
) -> TrussModel:
    """Combine an application definition with element areas and moduli."""
    return TrussModel(
        definition.node_positions,
        definition.connectivity,
        area,
        modulus,
        definition.node_forces,
        definition.prescribed_displacements,
    )


def _number_elements(definition: TrussApplicationDefinition) -> int:
    """Validate two-node connectivity and return its element count."""
    connectivity = as_integer_array(definition.connectivity, name="connectivity", ndim=2)
    if connectivity.ndim != 2 or connectivity.shape[1] != 2:
        raise ValueError("definition connectivity must be an n-element-by-2 matrix")
    return int(connectivity.shape[0])


def _element_lengths(definition: TrussApplicationDefinition) -> FloatArray:
    """Return Euclidean length for every connectivity row."""
    positions = as_samples(definition.node_positions, name="node_positions")
    connectivity = _validate_connectivity(
        definition.connectivity, positions.shape[0], require_distinct_nodes=True
    )
    return _row_norm(positions[connectivity[:, 1]] - positions[connectivity[:, 0]])


def _load_direction_displacement(displacements: FloatArray, forces: FloatArray) -> float:
    """Return one work-conjugate scalar for the complete load case, zero if unloaded."""
    loaded = forces != 0.0
    if not np.any(loaded):
        return 0.0
    normalized_force = forces[loaded] / np.max(np.abs(forces[loaded]))
    normalized_force /= np.hypot.reduce(normalized_force)
    return float(np.dot(displacements[loaded], normalized_force))


def _positive_samples(value: object, *, block_count: int) -> FloatArray:
    """Validate positive finite sample rows divisible into equal blocks."""
    samples = as_samples(value, name="designs")
    if (
        samples.ndim != 2
        or samples.shape[1] == 0
        or samples.shape[1] % block_count != 0
        or np.any(~np.isfinite(samples))
        or np.any(samples <= 0.0)
    ):
        raise ValueError(f"designs must contain positive finite blocks divisible by {block_count}")
    return samples


def _single_element_property(value: object, count: int, name: str) -> FloatArray:
    """Expand a positive scalar or validate one positive value per element."""
    array = as_float_array(value, name=name).reshape(-1)
    if array.size == 1:
        array = np.full(count, array[0])
    if array.size != count or np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain one positive value per element")
    return array


def _element_property(value: object, rows: int, columns: int, name: str) -> FloatArray:
    """Broadcast a positive property to a sample-by-element matrix."""
    array = as_float_array(value, name=name)
    if array.size == 1:
        array = np.full((rows, columns), float(array.reshape(-1)[0]))
    elif array.shape == (columns,):
        array = np.repeat(array[None, :], rows, axis=0)
    if array.shape != (rows, columns) or np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must be scalar, element-sized, or sample-by-element")
    return array
