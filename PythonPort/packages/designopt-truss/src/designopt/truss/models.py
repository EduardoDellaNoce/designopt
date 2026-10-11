"""Evaluate truss designs with variable materials, tube dimensions, or node positions.

Return displacement, mass, stress, buckling, and available physical-feasibility measures. Supply
geometry as data to reusable models instead of duplicating solver scripts. Each design uses the
direct-stiffness solver with its material or geometry values. Fixed geometry can be prepared
once while each design rebuilds material stiffness.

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
from designopt.truss._numerics import positive_product_quotient, require_available_values
from designopt.truss.analysis import (
    TrussDesignRejectedError,
    TrussGeometry,
    TrussModel,
    TrussWorkPolicy,
    _element_values,
    _row_norm,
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
    """Store performance and physical-feasibility residuals for truss-bar designs.

    Attributes
    ----------
    performance : ndarray
        Displacement, mass, stress-ratio, and buckling-ratio data, with one design per row.
    physical_feasibility : ndarray
        Tube-geometry deficits and optional material feasibility scores. Nonpositive values
        satisfy the corresponding feasibility condition.
    performance_names : tuple[str, ...]
        Names aligned with performance columns; an empty tuple omits metadata.
    work_policy : TrussWorkPolicy
        Effective resource limits and convenience-evaluation batch size.
    owned_memory_estimate_bytes : int
        Returned-array and expanded-design estimate retained by application evaluators.

    Raises
    ------
    ValueError
        If response arrays are nonfinite, row counts differ, or supplied names do not match columns.

    Notes
    -----
    Store one row per design and keep names aligned with performance columns. Nonpositive
    physical-feasibility residuals satisfy their corresponding conditions.

    A separate performance or feasibility output group is a channel. A signed feasibility
    difference is a deficit: positive violates its condition and nonpositive satisfies it. These
    deficits are distinct from force-balance residuals in the equilibrium solver.
    """

    performance: FloatArray
    physical_feasibility: FloatArray
    performance_names: tuple[str, ...] = ()
    work_policy: TrussWorkPolicy = field(default_factory=TrussWorkPolicy)
    owned_memory_estimate_bytes: int = 0

    def __post_init__(self) -> None:
        """Retain only finite available channels in independent copies with one design per row."""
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

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Geometry, supports, and loads. Coordinates must be finite and fixed.
    work_policy : TrussWorkPolicy
        Resource limits and convenience-design chunk size; defaults apply when omitted.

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
        If coordinates are not finite or derived geometry is unrepresentable.
    TypeError
        If work_policy is not a TrussWorkPolicy.
    OverflowError
        If estimated assembly or rigidity workspace exceeds the resource policy.

    Notes
    -----
    Prepare geometry assembly maps, lengths, supports, and material-independent rigidity once.
    Every material candidate rebuilds its stiffness matrix and factorization.
    The scoped work_policy estimates owned arrays. Additional sparse-factorization storage
    and arrays created by supplied functions remain outside the estimate.
    """

    definition: TrussApplicationDefinition
    work_policy: TrussWorkPolicy = field(default_factory=TrussWorkPolicy)
    geometry: TrussGeometry = field(init=False)

    def __post_init__(self) -> None:
        """Prepare validated fixed geometry without retaining material state."""
        geometry = prepare_truss_geometry(
            _model(
                self.definition,
                np.ones(_number_elements(self.definition)),
                np.ones(_number_elements(self.definition)),
            ),
            work_policy=self.work_policy,
        )
        object.__setattr__(self, "geometry", geometry)
        ImmutableArrayRecord.__post_init__(self)

    def evaluate(
        self,
        designs: object,
        *,
        material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    ) -> TrussBarEvaluation:
        """Evaluate five-property designs with this prepared geometry and policy.

        Parameters
        ----------
        designs : array_like of shape (n_samples, 5 * n_elements)
            Positive finite radius, thickness, modulus, density, and yield strength per element.
        material_feasibility_estimator : callable or None, optional
            Receive one design's modulus and density vectors; return one finite score per element.
            Nonpositive scores satisfy the corresponding material conditions. Only None omits them.

        Returns
        -------
        TrussBarEvaluation
            Load-direction displacement, mass, stress and buckling ratios, and physical feasibility.

        Raises
        ------
        ValueError
            If designs or supplied scores are invalid, or a calculated response is unrepresentable.
        TrussDesignRejectedError
            If the equilibrium solve cannot establish a usable physical response.
        OverflowError
            If the batch allocation estimate exceeds the retained resource policy.

        Notes
        -----
        Forward each design to the five-property evaluator using the prepared context. Geometry
        is reused, but material stiffness is rebuilt for each design.
        """
        return evaluate_truss_bar_properties(
            designs,
            self.definition,
            prepared=self,
            material_feasibility_estimator=material_feasibility_estimator,
        )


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
        Four positive blocks: Young's modulus and cross-sectional area for bar one, followed
        by modulus and area for bar two. Control values are equally spaced along each bar.
    lengths : tuple[float, float]
        Positive finite bar lengths.
    interpolation_points : int
        At least two uniformly spaced integration points per bar. More points increase
        compliance quadrature work and can resolve narrow low-rigidity regions better.
        No error bound is returned. Repeat with a finer grid and check stiffness stability.

    Returns
    -------
    ndarray of shape (n_samples,)
        Equivalent axial stiffness of the two parallel bars. Each bar uses ``1 / integral(1
        / (E(x) A(x)), x)`` and the two stiffnesses are added.

    Raises
    ------
    ValueError
        If designs, lengths, or integration count are invalid, or final stiffness is
        unrepresentable.

    Notes
    -----
    Each row contains four equally sized blocks: modulus and area for bar one, followed by
    modulus and area for bar two.

    Use one cubic segment between neighboring control values, with slopes that preserve local shape.
    This method is shape-preserving piecewise cubic Hermite interpolation (PCHIP).
    The product of modulus and area is axial rigidity. Its reciprocal gives local extension per unit
    force.

    Compliance is extension per unit axial force; stiffness is its reciprocal. Interpolate
    modulus and area profiles with a shape-preserving cubic interpolator on local scales. Integrate
    compliance on a uniform normalized coordinate with the trapezoidal rule. Invert each
    compliance and add the parallel stiffnesses.
    Use consistent length, area, and modulus units. Stiffness has force-per-length units.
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
        Positive area blocks for bars one and two, at equally spaced control points.
    lengths, young_moduli : tuple[float, float]
        Positive bar lengths and constant moduli.
    interpolation_points : int
        At least two uniformly spaced integration points per bar. More points increase
        compliance quadrature work and can resolve narrow low-rigidity regions better.
        No error bound is returned. Repeat with a finer grid and check stiffness stability.

    Returns
    -------
    ndarray of shape (n_samples,)
        Equivalent parallel axial stiffness.

    Raises
    ------
    ValueError
        If designs, lengths, moduli, or integration count are invalid, or stiffness is
        unrepresentable.

    Notes
    -----
    Compliance is extension per unit axial force; axial rigidity is the product of modulus and
    area. Use one cubic segment per interval, with slopes that preserve local shape.
    This method is shape-preserving piecewise cubic Hermite interpolation (PCHIP).
    Use fixed modulus profiles and interpolate area profiles on local scales. Integrate
    reciprocal axial rigidity along each bar, invert compliance, and add the two parallel
    stiffnesses.
    Use consistent length, area, and modulus units. Stiffness has force-per-length units.
    """

    samples = _positive_samples(designs, block_count=2)
    divisions = samples.shape[1] // 2
    area_1 = samples[:, :divisions]
    area_2 = samples[:, divisions:]
    fixed_moduli = _element_values(young_moduli, 2, "young_moduli")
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
    work_policy: TrussWorkPolicy | None = None,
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
        Called as ``estimator(modulus, density)`` for each sample and must return one finite
        score per element. A callable is a function or object that supports calls with
        parentheses.

    work_policy : TrussWorkPolicy | None, optional
        Default owned-array limits and batch_size=256 when omitted. Returned arrays must
        fit; extra sparse-factorization storage and work in supplied functions are outside
        the estimate.
    prepared : PreparedTrussApplication | None, optional
        Reuse fixed-geometry checks across calls. Source definition and any explicit policy
        must match the context.

    Returns
    -------
    TrussBarEvaluation
        Performance columns are scalar load-direction displacement, total mass, absolute
        stress/yield-strength ratios, and compression/buckling ratios. Feasibility starts
        with ``thickness - radius`` and optionally appends material scores.

    Raises
    ------
    ValueError
        If the design layout is invalid, tube area/inertia is nonpositive, or the material
        estimator returns an invalid result. An unrepresentable response also raises this error.
    TrussDesignRejectedError
        If geometry or equilibrium cannot establish a usable physical response.
    OverflowError
        If an estimated batch, assembly, or rigidity allocation exceeds the resource policy.

    Notes
    -----
    The Euler estimate treats each element as an ideal straight elastic column with pinned ends,
    which allow end rotation without bending restraint. Bending stiffness and element length set
    its compression instability load. This buckling estimate is separate from the axial
    equilibrium solve; it does not calculate a post-buckling deformation.

    For each design, compute tube area and Euler buckling load, then solve linear equilibrium.
    Scale absolute stress by yield strength and compression force by buckling load. Euler
    buckling is elastic instability under compression. Tension has zero buckling demand.
    Factored tube formulas avoid subtracting nearly equal radius powers.
    """

    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=5 * number_elements)
    if samples.shape[1] != 5 * number_elements:
        raise ValueError("designs must contain five consecutive properties per element")
    number_samples = samples.shape[0]
    context = _prepared_context(definition, work_policy, prepared)
    names = truss_performance_names(definition, normalized_stress=True)
    estimate = _batch_estimate(
        context.work_policy,
        number_samples,
        len(names),
        number_elements * (2 if material_feasibility_estimator is not None else 1),
        number_elements,
    )
    performance = np.empty((number_samples, len(names)), dtype=np.float64)
    feasibility_columns = number_elements * (2 if material_feasibility_estimator is not None else 1)
    feasibility = np.empty((number_samples, feasibility_columns), dtype=np.float64)
    lengths = context.geometry.lengths
    for index, sample in enumerate(samples):
        properties = sample.reshape(number_elements, 5)
        radius, thickness, modulus, density, yield_strength = properties.T
        fraction = thickness / radius
        if np.any(fraction >= 2.0):
            raise ValueError("tube thickness must produce positive area and inertia")
        area = positive_product_quotient(
            (np.pi, radius, thickness, 2.0 - fraction), name="tube area"
        )
        model = _model(definition, area, modulus)
        result = analyze_truss(model, geometry=context.geometry)
        total_mass = float(np.sum(positive_product_quotient((density, area, lengths), name="mass")))
        critical_load = positive_product_quotient(
            (np.pi**2, modulus, area, radius, radius, 1.0 + (1.0 - fraction) ** 2),
            (4.0, lengths, lengths),
            name="Euler load",
        )
        stress_ratio = positive_product_quotient(
            (np.abs(result.stress),), (yield_strength,), name="stress ratio", allow_zero=True
        )
        buckling_ratio = positive_product_quotient(
            (np.maximum(result.axial_forces[:, 0], 0.0),),
            (critical_load,),
            name="buckling ratio",
            allow_zero=True,
        )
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
    return TrussBarEvaluation(performance, feasibility, names, context.work_policy, estimate)


def evaluate_truss_bar_properties_fixed_material(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    density: object,
    yield_strength: object,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    work_policy: TrussWorkPolicy | None = None,
    prepared: PreparedTrussApplication | None = None,
) -> TrussBarEvaluation:
    """Evaluate radius/thickness/modulus designs with fixed material properties.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive ``radius, thickness, modulus`` triplets. Radius and thickness use length units.
        Modulus uses force-per-area units.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions.
    density, yield_strength : array_like
        Positive scalar, per-element vector, or sample-by-element matrix.
        Density uses mass per volume;
        yield strength uses force per area. Keep all units consistent with the definition.

    work_policy : TrussWorkPolicy | None, optional
        Default owned-array limits and batch_size=256 when omitted. Returned arrays must
        fit; extra sparse-factorization storage and work in supplied functions are outside
        the estimate.
    prepared : PreparedTrussApplication | None, optional
        Reuse fixed-geometry checks across calls. Source definition and any explicit policy
        must match the context.
    material_feasibility_estimator : callable | None, optional
        Forwarded to the full evaluator; None omits the independent material output group.
        Every supplied function or callable object contributes one deficit per element.
        Callable objects support Python calls with parentheses.

    Returns
    -------
    TrussBarEvaluation
        Measures produced after expanding the fixed properties into the full five-property
        representation.

    Raises
    ------
    ValueError
        If designs, fixed properties, or supplied scores are invalid, or responses are
        unrepresentable.
        Supplied scalar and per-element material values are validated even for an empty design
        batch.
    TrussDesignRejectedError
        If geometry or equilibrium cannot establish a usable physical response.
    OverflowError
        If an estimated batch, assembly, or rigidity allocation exceeds the resource policy.

    Notes
    -----
    Repeat fixed density and yield strength to design-by-element matrices. Expand radius,
    thickness, and modulus rows into the full five-property layout in bounded chunks.
    """

    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=3 * number_elements)
    if samples.shape[1] != 3 * number_elements:
        raise ValueError("designs must contain radius, thickness, and modulus per element")
    context = _prepared_context(definition, work_policy, prepared)
    names = truss_performance_names(definition, normalized_stress=True)
    width = number_elements * (2 if material_feasibility_estimator is not None else 1)
    estimate = _batch_estimate(
        context.work_policy, len(samples), len(names), width, number_elements
    )
    density_matrix = _element_property(density, samples.shape[0], number_elements, "density")
    strength_matrix = _element_property(
        yield_strength, samples.shape[0], number_elements, "yield_strength"
    )
    performance = np.empty((len(samples), len(names)))
    feasibility = np.empty((len(samples), width))
    for start in range(0, len(samples), context.work_policy.batch_size):
        end = min(start + context.work_policy.batch_size, len(samples))
        properties = samples[start:end].reshape(-1, number_elements, 3)
        expanded = np.concatenate(
            (properties, density_matrix[start:end, :, None], strength_matrix[start:end, :, None]),
            axis=2,
        ).reshape(-1, 5 * number_elements)
        current = context.evaluate(
            expanded, material_feasibility_estimator=material_feasibility_estimator
        )
        performance[start:end] = current.performance
        feasibility[start:end] = current.physical_feasibility
    return TrussBarEvaluation(performance, feasibility, names, context.work_policy, estimate)


def evaluate_truss_bar_properties_dependent_material(
    designs: object,
    definition: TrussApplicationDefinition,
    *,
    density_estimator: MaterialEstimator,
    yield_strength_estimator: MaterialEstimator,
    material_feasibility_estimator: MaterialFeasibilityEstimator | None = None,
    work_policy: TrussWorkPolicy | None = None,
    prepared: PreparedTrussApplication | None = None,
) -> TrussBarEvaluation:
    """Evaluate tube designs whose density and strength depend on modulus.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3 * n_elements)
        Positive radius, thickness, and modulus triplets. Radius and thickness use length units.
        Modulus uses force-per-area units.
    definition : TrussApplicationDefinition
        Truss geometry and boundary conditions.
    density_estimator, yield_strength_estimator : callable
        Functions called once with the full ``(n_samples, n_elements)`` modulus matrix
        and returning positive finite scalar, element, or sample-by-element properties.
        Density uses mass-per-volume units; yield strength uses force-per-area units.

    work_policy : TrussWorkPolicy | None, optional
        Default owned-array limits and batch_size=256 when omitted. Returned arrays must
        fit; extra sparse-factorization storage and work in supplied functions are outside
        the estimate.
    prepared : PreparedTrussApplication | None, optional
        Reuse fixed-geometry checks across calls. Source definition and any explicit policy
        must match the context.
    material_feasibility_estimator : callable | None, optional
        Forwarded to the full evaluator; None omits the independent material output group.
        Every supplied function or callable object contributes one deficit per element.
        Callable objects support Python calls with parentheses.

    Returns
    -------
    TrussBarEvaluation
        Truss measures using the estimated material properties.

    Raises
    ------
    ValueError
        If designs or estimated properties are invalid, or a calculated response is unrepresentable.
    TrussDesignRejectedError
        If geometry or equilibrium cannot establish a usable physical response.
    OverflowError
        If an estimated batch, assembly, or rigidity allocation exceeds the resource policy.

    Notes
    -----
    The density and strength estimators are callbacks, supplied functions invoked by this
    evaluator. Each receives the complete modulus matrix in one call, called vectorized
    evaluation. Scalar and per-element results are explicitly repeated to the sample-by-element
    shape.

    Evaluate density and strength supplied functions on the modulus matrix. Forward their
    results and every supplied feasibility function through the fixed-material evaluator.
    """

    number_elements = _number_elements(definition)
    samples = _positive_samples(designs, block_count=3 * number_elements)
    context = _prepared_context(definition, work_policy, prepared)
    _batch_estimate(
        context.work_policy,
        len(samples),
        2 + 2 * number_elements,
        number_elements * (2 if material_feasibility_estimator is not None else 1),
        number_elements,
    )
    modulus = samples.reshape(samples.shape[0], number_elements, 3)[:, :, 2]
    density = as_float_array(density_estimator(modulus), name="density_estimator")
    strength = as_float_array(yield_strength_estimator(modulus), name="yield_strength_estimator")
    return evaluate_truss_bar_properties_fixed_material(
        samples,
        definition,
        density=density,
        yield_strength=strength,
        material_feasibility_estimator=material_feasibility_estimator,
        work_policy=work_policy,
        prepared=context,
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
    work_policy: TrussWorkPolicy | None = None,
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
        force per area. These units must agree with coordinates and loads in ``definition``.
    density, moments_of_inertia : array_like, optional
        Positive scalar or per-element values used for mass and Euler buckling. Density uses mass
        per volume; the second moment of area uses length to the fourth power. Use the same
        length unit as the geometry.
    available_measures_only : bool, default=False
        Omit unavailable mass and buckling columns. Use :func:`truss_performance_names`
        with the same availability flags for column metadata. The default preserves explicit
        ``-inf`` markers for unavailable measures.

    work_policy : TrussWorkPolicy | None, optional
        Default owned-array limits and batch_size=256 when omitted. Returned arrays must
        fit; extra sparse-factorization storage and work in supplied functions are outside
        the estimate.

    Returns
    -------
    ndarray of shape (n_samples, n_measures)
        One load-direction displacement, total mass, absolute stresses, and nonnegative
        compression/buckling-load ratios. The first column is ``dot(force, displacement) /
        norm(force)`` over the complete load case and remains zero for zero load. Tension
        has zero buckling demand. Mass is ``-inf`` when density is absent; every buckling
        value is ``-inf`` when inertia is absent. Known geometry or equilibrium failures
        return positive infinity in the affected row. Other rows keep their responses.

    Raises
    ------
    ValueError
        If inputs are malformed or an available response exceeds the numerical range.
    OverflowError
        If an estimated batch, assembly, or rigidity allocation exceeds the resource policy.

    Notes
    -----
    Fill NaN coordinate positions from each design row and prepare that geometry separately.
    Rebuild equilibrium for each design. Optional density and inertia determine whether mass and
    buckling output groups are available.

    The Euler estimate treats each element as an ideal straight elastic column with pinned ends.
    Pinned ends allow rotation without bending restraint. The compression instability load is
    ``pi**2 * E * I / L**2``, where E is Young's modulus, I is the second moment of area,
    and L is element length. Divide compression force by this load to obtain the buckling ratio.
    Tension contributes zero compression demand. This estimate is separate from axial equilibrium
    and does not solve post-buckling deformation.

    The default fixed column layout preserves unavailable properties as neutral upper-bound
    signals. Convert known structural failures to rejection signals only. Arithmetic range and
    resource failures still propagate, so they cannot masquerade as physical rejection.

    Examples
    --------
    For ``definition.node_positions = [[0, NaN], [NaN, 2], [NaN, NaN]]``, the design row
    ``[1, 3, 4, 5]`` gives ``[[0, 1], [3, 2], [4, 5]]``. The first replacement fills
    node 0's second coordinate. The second fills node 1's first coordinate. The last two
    fill node 2's coordinates in column order.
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
    policy = TrussWorkPolicy() if work_policy is None else work_policy
    _batch_estimate(policy, len(samples), 2 + 2 * number_elements, 0, number_elements)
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
        try:
            result = analyze_truss(_model(current, areas, moduli), work_policy=policy)
        except TrussDesignRejectedError:
            output[index] = np.inf
            continue
        lengths = _element_lengths(current)
        total_mass = (
            -np.inf
            if element_density is None
            else float(
                np.sum(positive_product_quotient((element_density, lengths, areas), name="mass"))
            )
        )
        buckling = (
            np.full(number_elements, -np.inf)
            if moments is None
            else positive_product_quotient(
                (np.maximum(result.axial_forces[:, 0], 0.0), lengths, lengths),
                (np.pi**2, moduli, moments),
                name="buckling ratio",
                allow_zero=True,
            )
        )
        output[index] = require_available_values(
            np.concatenate(
                (
                    [_load_direction_displacement(result.displacements, definition.node_forces)],
                    [total_mass],
                    np.abs(result.stress),
                    buckling,
                )
            ),
            name="performance",
            allow_absent=True,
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
    properties are absent. Material models normalize stress by yield strength; set
    normalized_stress=True for their ratio names. Movable models use the default physical stress
    names.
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


def _parallel_stiffness(
    modulus_1: FloatArray,
    area_1: FloatArray,
    modulus_2: FloatArray,
    area_2: FloatArray,
    *,
    lengths: tuple[float, float],
    interpolation_points: int,
) -> FloatArray:
    """Integrate two spatially varying axial compliances and add stiffnesses.

    Parameters
    ----------
    modulus_1, area_1, modulus_2, area_2 : ndarray of shape (n_samples, n_control_points)
        Validated positive finite material profiles at equally spaced points along each bar.
    lengths : tuple[float, float]
        Positive finite lengths for the two bars.
    interpolation_points : int
        At least two uniformly spaced integration points per bar.

    Returns
    -------
    ndarray of shape (n_samples,)
        Positive finite equivalent stiffness of the two parallel bars.

    Raises
    ------
    ValueError
        If lengths or integration count are invalid, or final stiffness is unrepresentable.

    Notes
    -----
    Interpolate positive profiles over a unit spatial coordinate. Local cubic slope ratios
    preserve small endpoints without dividing the whole profile by its maximum.
    Binary mantissas and exponents store reciprocal rigidity during trapezoidal integration.
    Reconstruct only the final parallel stiffness, avoiding intermediate range failures.

    For a bar carrying constant axial force, integrating local extension per unit force gives
    compliance. Its reciprocal is stiffness. Parallel bars share one extension, so their forces
    add and therefore their stiffnesses add.
    """
    length_values = _element_values(lengths, 2, "lengths")
    if (
        isinstance(interpolation_points, (bool, np.bool_))
        or not isinstance(interpolation_points, (int, np.integer))
        or interpolation_points < 2
    ):
        raise ValueError("interpolation_points must be an integer of at least two")
    result = np.empty(area_1.shape[0], dtype=np.float64)
    fine = np.linspace(0.0, 1.0, interpolation_points)
    for index in range(area_1.shape[0]):
        stiffness_mantissas = []
        stiffness_exponents = []
        for length, modulus, area in (
            (length_values[0], modulus_1[index], area_1[index]),
            (length_values[1], modulus_2[index], area_2[index]),
        ):
            modulus_fine = _positive_profile_values(modulus, fine)
            area_fine = _positive_profile_values(area, fine)
            modulus_mantissa, modulus_exponent = np.frexp(modulus_fine)
            area_mantissa, area_exponent = np.frexp(area_fine)
            compliance_mantissa, adjustment = np.frexp(1.0 / (modulus_mantissa * area_mantissa))
            compliance_exponent = adjustment - modulus_exponent - area_exponent
            common_exponent = int(np.max(compliance_exponent))
            with np.errstate(under="ignore"):
                compliance = np.ldexp(compliance_mantissa, compliance_exponent - common_exponent)
            integral_mantissa, integral_exponent = np.frexp(trapezoid(compliance, fine))
            length_mantissa, length_exponent = np.frexp(length)
            stiffness_mantissa, adjustment = np.frexp(1.0 / (length_mantissa * integral_mantissa))
            stiffness_mantissas.append(stiffness_mantissa)
            stiffness_exponents.append(
                int(adjustment - length_exponent - integral_exponent - common_exponent)
            )
        common_exponent = max(stiffness_exponents)
        with np.errstate(over="ignore", under="ignore"):
            result[index] = np.ldexp(
                np.sum(
                    np.ldexp(
                        stiffness_mantissas,
                        np.asarray(stiffness_exponents) - common_exponent,
                    )
                ),
                common_exponent,
            )
        if not np.isfinite(result[index]) or result[index] <= 0.0:
            raise ValueError("continuous stiffness numeric range is not representable")
    return require_available_values(result, name="continuous stiffness")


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
    definition: TrussApplicationDefinition,
    area: FloatArray,
    modulus: FloatArray,
) -> TrussModel:
    """Combine an application definition with element areas and moduli.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Geometry, connectivity, loads, and supports for one physical model.
    area, modulus : ndarray of shape (n_elements,)
        Positive finite areas and Young's moduli in consistent physical units.

    Returns
    -------
    TrussModel
        Validated model with the supplied material properties.

    Raises
    ------
    ValueError
        If movable coordinates remain unfilled or model inputs violate their domains.

    Notes
    -----
    Pass source coordinates, connectivity, loads, and supports unchanged to TrussModel with the
    supplied element properties.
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
    """Return the element count of a validated application definition.

    Notes
    -----
    Each connectivity row defines one bar, so its row count gives the element count.
    """
    return int(definition.connectivity.shape[0])


def _prepared_context(
    definition: TrussApplicationDefinition,
    work_policy: TrussWorkPolicy | None,
    prepared: PreparedTrussApplication | None,
) -> PreparedTrussApplication:
    """Return a prepared fixed-geometry context with its effective work policy.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Fixed geometry, supports, and loads required by the caller.
    work_policy : TrussWorkPolicy or None
        Explicit limits that must match a supplied context; None retains its policy.
    prepared : PreparedTrussApplication or None
        Existing context to reuse, or None to prepare one.

    Returns
    -------
    PreparedTrussApplication
        Matching context with validated geometry and the effective resource policy.

    Raises
    ------
    ValueError
        If source data or explicit policy differ from the context, or new inputs are invalid.
    TrussDesignRejectedError
        If new geometry has numerically zero length or an unresolved supported mechanism.
    TypeError
        If a new context receives an invalid work_policy type.
    OverflowError
        If preparing new geometry exceeds the resource policy.

    Notes
    -----
    Create a context when none is supplied. Otherwise require the same definition and, when
    explicit, the same work policy.
    """
    if prepared is None:
        return PreparedTrussApplication(
            definition, TrussWorkPolicy() if work_policy is None else work_policy
        )
    if prepared.definition != definition:
        raise ValueError("prepared definition must match geometry, supports and loads")
    if work_policy is not None and work_policy != prepared.work_policy:
        raise ValueError("work_policy must match prepared context")
    return prepared


def _batch_estimate(
    policy: TrussWorkPolicy,
    rows: int,
    performance_width: int,
    feasibility_width: int,
    elements: int,
) -> int:
    """Check memory estimates for returned arrays and expanded design chunks.

    Parameters
    ----------
    policy : TrussWorkPolicy
        Sample-count and memory-estimate limits, including the expanded-design chunk size.
    rows : int
        Number of returned sample rows.
    performance_width, feasibility_width : int
        Numbers of returned performance and physical-feasibility columns.
    elements : int
        Number of bars with per-design material properties.

    Returns
    -------
    int
        Estimated bytes for returned arrays and the bounded expanded-design workspace.

    Raises
    ------
    OverflowError
        If sample count or estimated bytes exceed the resource policy.

    Notes
    -----
    Use integer row and column counts to estimate returned arrays and the bounded expanded
    design chunk before allocating them.
    """
    policy.resource_policy.require_at_most(int(rows), "maximum_samples", "truss batch")
    estimate = (
        16 * int(rows) * (int(performance_width) + int(feasibility_width) + 2 * int(elements))
    )
    estimate += (
        16
        * min(int(rows), int(policy.batch_size))
        * (int(performance_width) + int(feasibility_width) + 5 * int(elements))
    )
    policy.resource_policy.require_at_most(estimate, "maximum_memory_estimate_bytes", "truss batch")
    return estimate


def _element_lengths(definition: TrussApplicationDefinition) -> FloatArray:
    """Return Euclidean length for every connectivity row.

    Parameters
    ----------
    definition : TrussApplicationDefinition
        Truss source data with finite coordinates.

    Returns
    -------
    ndarray of shape (n_elements,)
        Bar lengths in the coordinate units.

    Raises
    ------
    ValueError
        If coordinates or connectivity are invalid, or lengths are unrepresentable.

    Notes
    -----
    Subtract the coordinates of each endpoint pair and compute the Euclidean row norm.
    """
    positions = as_samples(definition.node_positions, name="node_positions")
    connectivity = _validate_connectivity(
        definition.connectivity, positions.shape[0], require_distinct_nodes=True
    )
    return _row_norm(positions[connectivity[:, 1]] - positions[connectivity[:, 0]])


def _load_direction_displacement(displacements: FloatArray, forces: FloatArray) -> float:
    """Return one load-direction displacement for the complete load case, zero if unloaded.

    Parameters
    ----------
    displacements, forces : ndarray of matching shape (n_nodes, dimension)
        Validated finite nodal vectors in consistent displacement and force units.

    Returns
    -------
    float
        Displacement projected along the complete load vector, in displacement units.
        Zero when every force component is zero.

    Notes
    -----
    Normalize the complete force vector before taking its dot product with displacement. Return
    zero when no force component is nonzero.
    Force times displacement has work units. Divide the complete force/displacement dot product
    by load magnitude to obtain one distance along that load vector, including multiple loaded
    nodes.
    """
    loaded = forces != 0.0
    if not np.any(loaded):
        return 0.0
    normalized_force = forces[loaded] / np.max(np.abs(forces[loaded]))
    normalized_force /= np.hypot.reduce(normalized_force)
    return float(np.dot(displacements[loaded], normalized_force))


def _positive_samples(value: object, *, block_count: int) -> FloatArray:
    """Validate positive finite sample rows divisible into equal blocks.

    Parameters
    ----------
    value : array_like of shape (n_samples, n_columns)
        Designs with one sample per row. A one-dimensional input represents one sample.
    block_count : int
        Positive number of equally sized property blocks required per row.

    Returns
    -------
    ndarray of shape (n_samples, n_columns)
        Validated real positive finite designs, retaining the caller's property units.

    Raises
    ------
    ValueError
        If values are invalid or columns cannot form the required complete property blocks.

    Notes
    -----
    Require finite positive values and a column count divisible by block_count so each row has
    complete property blocks.
    """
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


def _element_property(value: object, rows: int, columns: int, name: str) -> FloatArray:
    """Repeat a positive property as needed to a sample-by-element matrix.

    Parameters
    ----------
    value : array_like
        Positive finite scalar, per-element vector, or complete sample-by-element matrix.
    rows, columns : int
        Required sample and element counts.
    name : str
        Property name used in diagnostics.

    Returns
    -------
    ndarray of shape (rows, columns)
        Property values for every design and element, retaining their units.

    Raises
    ------
    ValueError
        If values are invalid or cannot provide the required matrix shape.
        Scalar and vector values are checked before expansion, including when rows is zero.

    Notes
    -----
    Repeat scalar or per-element values across design rows. Require the resulting matrix to
    match the requested dimensions and contain finite positive values.

    Adding an axis of length one creates a singleton dimension. The per-element row uses that
    axis before explicit repetition across samples. Repetition allocates the full property
    matrix so every sample has one stored value per element.
    """
    array = as_float_array(value, name=name)
    if np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    if array.size == 1:
        array = np.full((rows, columns), float(array.reshape(-1)[0]))
    elif array.shape == (columns,):
        array = np.repeat(array[None, :], rows, axis=0)
    if array.shape != (rows, columns) or np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must be scalar, element-sized, or sample-by-element")
    return array
