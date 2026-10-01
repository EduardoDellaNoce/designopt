"""Sparse direct-stiffness analysis of pin-jointed trusses.

The solver assembles axial bar stiffness in arbitrary positive spatial
dimension, uses zero-based connectivity, and returns sample-independent nodal
and element responses.  Coordinates, forces, areas, and Young's moduli must
use one consistent engineering unit system.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, onenormest, splu

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
)


@dataclass(frozen=True, slots=True)
class TrussModel(ImmutableArrayRecord):
    """Validated geometry, material, load, and support data for a truss.

    Parameters
    ----------
    node_positions : array-like, shape (n_node, dimension)
        Undeformed Cartesian coordinates.
    connectivity : array-like of int, shape (n_element, 2)
        Zero-based endpoint pairs; a self-connected element is invalid.
    cross_section_areas, young_moduli : float or array-like, shape (n_element,)
        Positive finite bar properties; scalar values broadcast to elements.
    node_forces : array-like, shape (n_node, dimension)
        Applied nodal loads.
    prescribed_displacements : array-like, shape (n_node, dimension)
        Boolean ``True`` fixes a DOF at zero; numeric finite values prescribe a
        displacement and ``NaN`` marks a free degree of freedom.
    """

    node_positions: FloatArray
    connectivity: IntArray
    cross_section_areas: FloatArray
    young_moduli: FloatArray
    node_forces: FloatArray
    prescribed_displacements: FloatArray | BoolArray

    def __post_init__(self) -> None:
        positions = as_samples(self.node_positions, name="node_positions")
        if positions.shape[0] == 0 or positions.shape[1] == 0:
            raise ValueError("node_positions must be nonempty")
        indices = _validate_connectivity(
            self.connectivity,
            positions.shape[0],
            require_distinct_nodes=True,
        )
        n_element = indices.shape[0]
        areas = _element_values(self.cross_section_areas, n_element, "cross_section_areas")
        moduli = _element_values(self.young_moduli, n_element, "young_moduli")
        forces = as_samples(self.node_forces, name="node_forces")
        if forces.shape != positions.shape:
            raise ValueError("node_forces must have the same shape as node_positions")
        prescribed_raw = np.asarray(self.prescribed_displacements)
        if prescribed_raw.shape != positions.shape:
            raise ValueError("prescribed_displacements must have the same shape as node_positions")
        if prescribed_raw.dtype == np.bool_:
            prescribed = np.where(prescribed_raw, 0.0, np.nan)
        else:
            prescribed = as_float_array(prescribed_raw, name="prescribed_displacements")
            if np.any(np.isinf(prescribed)):
                raise ValueError("prescribed_displacements must be finite or NaN for free DOFs")
        object.__setattr__(self, "node_positions", positions)
        object.__setattr__(self, "connectivity", indices)
        object.__setattr__(self, "cross_section_areas", areas)
        object.__setattr__(self, "young_moduli", moduli)
        object.__setattr__(self, "node_forces", forces)
        object.__setattr__(self, "prescribed_displacements", prescribed)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class TrussResult(ImmutableArrayRecord):
    """Equilibrium response of :func:`analyze_truss`.

    Attributes
    ----------
    displacements, reactions : ndarray, shape (n_node, dimension)
        Nodal vectors; reactions are nonzero only at prescribed DOFs.
    axial_forces : ndarray, shape (n_element, 2)
        Local equal-and-opposite element-end forces.
    strain, stress : ndarray, shape (n_element,)
        Infinitesimal axial strain and tensile-positive stress, satisfying
        ``stress = young_moduli * strain``. Geometric extension at the returned
        displacement is available separately from :func:`truss_strain`.
    conditioning_estimate : float
        Estimated one-norm stiffness condition number (one with no free DOFs).
        Estimates above 1e12 emit a conditioning warning; verified rigid
        systems remain supported.
    equilibrium_backward_error : float
        Maximum dimensionless componentwise error in solved equations and
        recovered axial-force equilibrium. Accepted responses are at most 1e-8.
    """

    displacements: FloatArray
    reactions: FloatArray
    axial_forces: FloatArray
    strain: FloatArray
    stress: FloatArray
    conditioning_estimate: float = 1.0
    equilibrium_backward_error: float = 0.0


@dataclass(frozen=True, slots=True)
class TrussGeometry(ImmutableArrayRecord):
    """Reusable validated geometry and sparse assembly coordinates.

    Construct with :func:`prepare_truss_geometry`. Material stiffness and its
    numerical factorization are recomputed for every analysis; geometry reuse
    never reuses a stale stiffness when areas or moduli change.
    """

    node_positions: FloatArray
    connectivity: IntArray
    lengths: FloatArray
    directions: FloatArray
    element_dofs: IntArray
    rows: IntArray
    columns: IntArray


def prepare_truss_geometry(model: TrussModel) -> TrussGeometry:
    """Precompute direction projections and sparse indices for a validated model.

    The returned defensive snapshot can be reused with identical coordinates
    and connectivity across material designs and load cases.
    """
    positions = model.node_positions
    connectivity = model.connectivity
    dimension = positions.shape[1]
    differences = positions[connectivity[:, 1]] - positions[connectivity[:, 0]]
    lengths = _row_norm(differences)
    endpoint_scale = np.maximum(
        np.abs(positions[connectivity[:, 0]]), np.abs(positions[connectivity[:, 1]])
    )
    _, endpoint_exponent = np.frexp(endpoint_scale)
    endpoint_spacing = np.ldexp(
        np.ones_like(endpoint_scale), np.maximum(endpoint_exponent - 53, -1074)
    )
    subtraction_tolerance = endpoint_spacing * (differences != 0.0)
    if np.any(lengths <= _row_norm(subtraction_tolerance)):
        raise ValueError("every truss element must exceed the numerical length tolerance")
    directions = differences / lengths[:, None]
    dofs = (connectivity[:, :, None] * dimension + np.arange(dimension)).reshape(-1, 2 * dimension)
    rows = np.repeat(dofs, 2 * dimension, axis=1).reshape(-1)
    columns = np.tile(dofs, (1, 2 * dimension)).reshape(-1)
    return TrussGeometry(positions, connectivity, lengths, directions, dofs, rows, columns)


def analyze_truss(model: TrussModel, *, geometry: TrussGeometry | None = None) -> TrussResult:
    """Solve a pin-jointed truss with sparse direct stiffness.

    Parameters
    ----------
    model : TrussModel
        Validated coordinates, connectivity, bar data, load, and supports.
    geometry : TrussGeometry, optional
        Precomputed geometry from ``prepare_truss_geometry``. Coordinates and
        connectivity must match the model exactly.

    Returns
    -------
    TrussResult
        Nodal displacements/reactions and per-element local force, strain, and
        tensile-positive stress.

    Raises
    ------
    ValueError
        If an element is numerically zero length, the free stiffness is
        singular, or the equilibrium residual cannot be satisfied.

    Notes
    -----
    The implementation assembles ``K = sum(T.T @ k @ T)``, partitions free
    and prescribed DOFs, then solves the sparse free equilibrium system.
    This is a small-displacement linear model; it does not solve geometric
    nonlinear equilibrium. ``TrussResult.strain`` is the linear constitutive
    strain (previous releases returned geometric extension in that field).
    Material-independent compatibility rank detects mechanisms even with no
    applied load. Geometry unresolved at floating-point precision is rejected
    separately from stiffness sensitivity. Stiffness equations are diagonally
    equilibrated; high conditioning alone does not reject a verified result.
    """

    positions = model.node_positions
    connectivity = model.connectivity
    n_node, dimension = positions.shape
    n_dof = n_node * dimension
    prepared = prepare_truss_geometry(model) if geometry is None else geometry
    if not np.array_equal(prepared.node_positions, positions) or not np.array_equal(
        prepared.connectivity, connectivity
    ):
        raise ValueError("geometry must match model positions and connectivity")
    stiffness_factors = _positive_product_quotient(
        model.young_moduli, model.cross_section_areas, prepared.lengths
    )
    projections = np.concatenate((-prepared.directions, prepared.directions), axis=1)
    values = stiffness_factors[:, None, None] * projections[:, :, None] * projections[:, None, :]
    stiffness = coo_matrix(
        (values.reshape(-1), (prepared.rows, prepared.columns)), shape=(n_dof, n_dof)
    ).tocsr()
    if not np.all(np.isfinite(stiffness.data)):
        raise ValueError("stiffness numeric range is not representable")
    compatibility = coo_matrix(
        (
            projections.reshape(-1),
            (
                np.repeat(np.arange(connectivity.shape[0]), 2 * dimension),
                prepared.element_dofs.reshape(-1),
            ),
        ),
        shape=(connectivity.shape[0], n_dof),
    ).tocsr()
    prescribed = np.asarray(model.prescribed_displacements, dtype=np.float64).reshape(-1)
    fixed = ~np.isnan(prescribed)
    free = ~fixed
    force = model.node_forces.reshape(-1)
    displacement = prescribed.copy()
    condition_estimate = 1.0
    backward_error = 0.0
    if np.any(free):
        free_stiffness = csr_matrix(stiffness[free][:, free])
        _require_rigidity(compatibility[:, free])
        right_hand_side = force[free] - stiffness[free][:, fixed] @ prescribed[fixed]
        diagonal = free_stiffness.diagonal()
        if np.any(diagonal <= 0.0) or np.any(~np.isfinite(right_hand_side)):
            raise ValueError("stiffness numeric range is not representable")
        scale = np.sqrt(diagonal)
        equilibrated = free_stiffness.multiply(1.0 / scale[:, None]).multiply(1.0 / scale)
        try:
            factor = splu(equilibrated.tocsc())
            solved = factor.solve(right_hand_side / scale) / scale
        except RuntimeError as error:
            raise ValueError(
                "free-degree stiffness is singular; check supports and mechanisms"
            ) from error
        if not np.all(np.isfinite(solved)):
            raise ValueError("free-degree stiffness is singular or produced a nonfinite solution")
        backward_error = _backward_error(equilibrated, solved * scale, right_hand_side / scale)
        if backward_error > 1e-8:
            raise ValueError("stiffness solve did not satisfy equilibrium")
        inverse = LinearOperator(
            free_stiffness.shape,
            matvec=lambda value: factor.solve(value.reshape(-1) / scale) / scale,
            rmatvec=lambda value: factor.solve(value.reshape(-1) / scale, trans="T") / scale,
            matmat=lambda value: factor.solve(value / scale[:, None]) / scale[:, None],
        )
        condition_estimate = float(abs(free_stiffness).sum(axis=0).max() * onenormest(inverse))
        if condition_estimate > 1e12:
            warnings.warn(
                "truss conditioning: verified equilibrium has high stiffness sensitivity",
                RuntimeWarning,
                stacklevel=2,
            )
        displacement[free] = solved
    reaction = np.zeros(n_dof, dtype=np.float64)
    reaction[fixed] = stiffness[fixed] @ displacement - force[fixed]
    displacement_matrix = displacement.reshape(n_node, dimension)
    relative_displacement = (
        displacement_matrix[connectivity[:, 1]] - displacement_matrix[connectivity[:, 0]]
    )
    extension = np.einsum("ed,ed->e", prepared.directions, relative_displacement)
    tensile_force = stiffness_factors * extension
    axial = np.column_stack((-tensile_force, tensile_force))
    stress = truss_stress(axial, model.cross_section_areas)
    strain = stress / model.young_moduli
    internal = compatibility.T @ tensile_force
    if np.any(free):
        denominator = abs(compatibility[:, free]).T @ np.abs(tensile_force) + np.abs(force[free])
        response_error = _relative_residual(internal[free] - force[free], denominator)
        backward_error = max(backward_error, response_error)
        if response_error > 1e-8:
            raise ValueError("recovered axial forces did not satisfy equilibrium")
    if any(np.any(~np.isfinite(value)) for value in (reaction, axial, strain, stress)):
        raise ValueError("truss response numeric range is not representable")
    return TrussResult(
        displacement_matrix,
        reaction.reshape(n_node, dimension),
        axial,
        strain,
        stress,
        condition_estimate,
        backward_error,
    )


def truss_strain(
    node_positions: object,
    node_displacements: object,
    connectivity: object,
) -> FloatArray:
    """Compute engineering axial strain from undeformed/deformed bar lengths.

    Parameters
    ----------
    node_positions : array_like of shape (n_nodes, dimension)
        Undeformed Cartesian node coordinates.
    node_displacements : array_like of shape (n_nodes, dimension)
        Displacement vector at every node in the same coordinate system.
    connectivity : array_like of shape (n_elements, 2)
        Zero-based endpoint indices for each bar.

    Returns
    -------
    ndarray of shape (n_elements,)
        Engineering extension strain ``(deformed_length - undeformed_length) /
        undeformed_length``. Positive values denote tension.

    Raises
    ------
    ValueError
        If coordinate/displacement shapes differ, connectivity is not a valid
        integer endpoint matrix, or an undeformed element has zero length.
    """

    positions = as_samples(node_positions, name="node_positions")
    displacements = as_samples(node_displacements, name="node_displacements")
    if displacements.shape != positions.shape:
        raise ValueError("node_displacements must have the same shape as node_positions")
    indices = _validate_connectivity(
        connectivity,
        positions.shape[0],
        require_distinct_nodes=False,
    )
    undeformed_vector = positions[indices[:, 1]] - positions[indices[:, 0]]
    undeformed_length = _row_norm(undeformed_vector)
    if np.any(undeformed_length == 0.0):
        raise ValueError("truss elements must have nonzero undeformed length")
    deformed_vector = (
        undeformed_vector + displacements[indices[:, 1]] - displacements[indices[:, 0]]
    )
    strain = np.asarray(
        (_row_norm(deformed_vector) - undeformed_length) / undeformed_length,
        dtype=np.float64,
    )
    if np.any(~np.isfinite(strain)):
        raise ValueError("geometric strain numeric range is not representable")
    return strain


def _row_norm(value: FloatArray) -> FloatArray:
    """Compute Euclidean row lengths without squaring unscaled coordinates."""
    result = np.hypot.reduce(value, axis=1)
    if np.any(~np.isfinite(result)):
        raise ValueError("geometry numeric range is not representable")
    return np.asarray(result, dtype=np.float64)


def _positive_product_quotient(
    first: FloatArray, second: FloatArray, divisor: FloatArray
) -> FloatArray:
    """Evaluate positive ``first * second / divisor`` using binary exponents."""
    first_mantissa, first_exponent = np.frexp(first)
    second_mantissa, second_exponent = np.frexp(second)
    divisor_mantissa, divisor_exponent = np.frexp(divisor)
    with np.errstate(over="ignore", under="ignore"):
        result = np.ldexp(
            first_mantissa * second_mantissa / divisor_mantissa,
            first_exponent + second_exponent - divisor_exponent,
        )
    if np.any(~np.isfinite(result)) or np.any(result <= 0.0):
        raise ValueError("stiffness numeric range is not representable")
    return np.asarray(result, dtype=np.float64)


def _require_rigidity(compatibility: csr_matrix) -> None:
    """Reject unsupported motion independently of material and load magnitudes."""
    number_free = compatibility.shape[1]
    column_scale = np.sqrt(np.asarray(compatibility.power(2).sum(axis=0)).reshape(-1))
    if compatibility.shape[0] < number_free or np.any(column_scale == 0.0):
        raise ValueError("free-degree stiffness is singular; truss has a mechanism")
    normalized = compatibility.multiply(1.0 / column_scale).tocsr()
    tolerance = np.finfo(float).eps * max(normalized.shape)
    if number_free <= 512 and normalized.shape[0] * number_free <= 262_144:
        _, triangular, _ = qr(normalized.toarray(), mode="economic", pivoting=True)
        if np.any(np.abs(np.diag(triangular)) <= tolerance):
            raise ValueError("free-degree stiffness is singular; truss has an unresolved mechanism")
    else:
        try:
            factor = splu((normalized.T @ normalized).tocsc())
        except RuntimeError as error:
            raise ValueError("free-degree stiffness is singular; truss has a mechanism") from error
        if np.any(np.abs(factor.U.diagonal()) <= tolerance):
            raise ValueError("free-degree stiffness is singular; truss has an unresolved mechanism")


def _relative_residual(residual: FloatArray, denominator: FloatArray) -> float:
    """Return maximum dimensionless componentwise residual, including zero rows."""
    if np.any(~np.isfinite(residual)) or np.any(~np.isfinite(denominator)):
        return np.inf
    ratios = np.zeros_like(residual)
    np.divide(np.abs(residual), denominator, out=ratios, where=denominator != 0.0)
    ratios[(denominator == 0.0) & (residual != 0.0)] = np.inf
    return float(np.max(ratios, initial=0.0))


def _backward_error(matrix: csr_matrix, solution: FloatArray, right_hand_side: FloatArray) -> float:
    """Measure equilibrium relative to its own force scale, without a unit floor."""
    return _relative_residual(
        matrix @ solution - right_hand_side,
        abs(matrix) @ np.abs(solution) + np.abs(right_hand_side),
    )


def truss_stress(element_axial_force: object, cross_section_areas: object) -> FloatArray:
    """Compute tensile-positive stress from local bar-end forces.

    Parameters
    ----------
    element_axial_force : array_like of shape (n_elements, 2)
        Equal-and-opposite local endpoint forces for each bar.
    cross_section_areas : float or array_like of shape (n_elements,)
        Positive finite areas. A scalar is broadcast to every element.

    Returns
    -------
    ndarray of shape (n_elements,)
        Axial stress computed from the first local force with its sign inverted,
        so positive values denote tension.

    Raises
    ------
    ValueError
        If force rows do not have two columns or areas cannot be broadcast to
        one positive finite value per element.
    """

    force = as_samples(element_axial_force, name="element_axial_force")
    if force.shape[1] != 2:
        raise ValueError("element_axial_force must have two columns")
    area = _element_values(cross_section_areas, force.shape[0], "cross_section_areas")
    return np.asarray(-force[:, 0] / area, dtype=np.float64)


def _element_values(value: object, count: int, name: str) -> FloatArray:
    """Broadcast and validate one positive finite material value per element."""
    array = as_float_array(value, name=name).reshape(-1)
    if array.size == 1:
        array = np.full(count, array[0])
    if array.size != count or np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain one positive finite value per element")
    return array


def _validate_connectivity(
    connectivity: object,
    node_count: int,
    *,
    require_distinct_nodes: bool,
) -> IntArray:
    """Return validated finite zero-based node pairs without lossy casting."""

    raw = np.asarray(connectivity)
    if (
        raw.ndim != 2
        or raw.shape[1] != 2
        or not np.issubdtype(raw.dtype, np.number)
        or np.iscomplexobj(raw)
        or not np.all(np.isfinite(raw))
        or not np.all(raw == np.trunc(raw))
    ):
        raise ValueError("connectivity must be an n_element-by-2 finite integer matrix")
    indices = raw.astype(np.int64, copy=False)
    if np.any(indices < 0) or np.any(indices >= node_count):
        raise ValueError("connectivity must use valid zero-based integer node indices")
    if require_distinct_nodes and np.any(indices[:, 0] == indices[:, 1]):
        raise ValueError("an element must connect two distinct nodes")
    return np.asarray(indices, dtype=np.int64)
