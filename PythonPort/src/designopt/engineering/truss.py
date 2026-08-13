"""Sparse direct-stiffness analysis of pin-jointed trusses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from designopt.core._arrays import BoolArray, FloatArray, IntArray, as_samples


@dataclass(frozen=True, slots=True)
class TrussModel:
    """Validated geometry, material, load, and support data for a truss."""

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
            prescribed = np.asarray(prescribed_raw, dtype=np.float64)
            if np.any(np.isinf(prescribed)):
                raise ValueError("prescribed displacements must be finite or NaN for free DOFs")
        object.__setattr__(self, "node_positions", positions.copy())
        object.__setattr__(self, "connectivity", indices.copy())
        object.__setattr__(self, "cross_section_areas", areas)
        object.__setattr__(self, "young_moduli", moduli)
        object.__setattr__(self, "node_forces", forces.copy())
        object.__setattr__(self, "prescribed_displacements", prescribed)


@dataclass(frozen=True, slots=True)
class TrussResult:
    """Displacements, reactions, element forces, strain, and stress."""

    displacements: FloatArray
    reactions: FloatArray
    axial_forces: FloatArray
    strain: FloatArray
    stress: FloatArray


def analyze_truss(model: TrussModel) -> TrussResult:
    """Solve *model* using the sparse direct-stiffness method."""

    positions = model.node_positions
    connectivity = model.connectivity
    n_node, dimension = positions.shape
    n_dof = n_node * dimension
    differences = positions[connectivity[:, 1]] - positions[connectivity[:, 0]]
    lengths = np.linalg.norm(differences, axis=1)
    position_scale = max(1.0, float(np.max(np.abs(positions))))
    tolerance = np.spacing(position_scale) * max(1, dimension)
    if np.any(lengths <= tolerance):
        raise ValueError("every truss element must exceed the numerical length tolerance")
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    element_dofs: list[IntArray] = []
    local_stiffnesses: list[FloatArray] = []
    transformations: list[FloatArray] = []
    for index, nodes in enumerate(connectivity):
        direction = differences[index] / lengths[index]
        local_stiffness = (
            model.young_moduli[index] * model.cross_section_areas[index] / lengths[index]
        ) * np.array([[1.0, -1.0], [-1.0, 1.0]])
        transformation = np.zeros((2, 2 * dimension), dtype=np.float64)
        transformation[0, :dimension] = direction
        transformation[1, dimension:] = direction
        global_element = transformation.T @ local_stiffness @ transformation
        dofs = np.concatenate(
            (
                nodes[0] * dimension + np.arange(dimension),
                nodes[1] * dimension + np.arange(dimension),
            )
        ).astype(np.int64)
        row_grid, column_grid = np.meshgrid(dofs, dofs, indexing="ij")
        rows.extend(row_grid.reshape(-1).tolist())
        columns.extend(column_grid.reshape(-1).tolist())
        values.extend(global_element.reshape(-1).tolist())
        element_dofs.append(dofs)
        local_stiffnesses.append(local_stiffness)
        transformations.append(transformation)
    stiffness = coo_matrix((values, (rows, columns)), shape=(n_dof, n_dof)).tocsr()
    prescribed = np.asarray(model.prescribed_displacements, dtype=np.float64).reshape(-1)
    fixed = ~np.isnan(prescribed)
    free = ~fixed
    force = model.node_forces.reshape(-1)
    displacement = prescribed.copy()
    if np.any(free):
        free_stiffness = csr_matrix(stiffness[free][:, free])
        right_hand_side = force[free] - stiffness[free][:, fixed] @ prescribed[fixed]
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                solved = np.asarray(spsolve(free_stiffness, right_hand_side), dtype=np.float64)
            except (MatrixRankWarning, RuntimeError) as error:
                raise ValueError(
                    "free-degree stiffness is singular; check supports and mechanisms"
                ) from error
        if not np.all(np.isfinite(solved)):
            raise ValueError("free-degree stiffness is singular or produced a nonfinite solution")
        residual = free_stiffness @ solved - right_hand_side
        if np.linalg.norm(residual) > 1e-8 * max(1.0, np.linalg.norm(right_hand_side)):
            raise ValueError("stiffness solve did not satisfy equilibrium")
        displacement[free] = solved
    reaction = np.zeros(n_dof, dtype=np.float64)
    reaction[fixed] = stiffness[fixed] @ displacement - force[fixed]
    axial = np.empty((connectivity.shape[0], 2), dtype=np.float64)
    for index, dofs in enumerate(element_dofs):
        local_displacement = transformations[index] @ displacement[dofs]
        axial[index] = local_stiffnesses[index] @ local_displacement
    displacement_matrix = displacement.reshape(n_node, dimension)
    strain = truss_strain(positions, displacement_matrix, connectivity)
    stress = truss_stress(axial, model.cross_section_areas)
    return TrussResult(
        displacement_matrix, reaction.reshape(n_node, dimension), axial, strain, stress
    )


def truss_strain(
    node_positions: object,
    node_displacements: object,
    connectivity: object,
) -> FloatArray:
    """Compute engineering strain from undeformed and deformed element lengths."""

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
    undeformed_length = np.linalg.norm(undeformed_vector, axis=1)
    if np.any(undeformed_length == 0.0):
        raise ValueError("truss elements must have nonzero undeformed length")
    deformed_vector = (
        undeformed_vector + displacements[indices[:, 1]] - displacements[indices[:, 0]]
    )
    return np.asarray(
        (np.linalg.norm(deformed_vector, axis=1) - undeformed_length) / undeformed_length,
        dtype=np.float64,
    )


def truss_stress(element_axial_force: object, cross_section_areas: object) -> FloatArray:
    """Compute tensile-positive engineering stress from local axial forces."""

    force = as_samples(element_axial_force, name="element_axial_force")
    if force.shape[1] != 2:
        raise ValueError("element_axial_force must have two columns")
    area = _element_values(cross_section_areas, force.shape[0], "cross_section_areas")
    return np.asarray(-force[:, 0] / area, dtype=np.float64)


def _element_values(value: object, count: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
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
    """Return finite zero-based integer node pairs without lossy casting."""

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
