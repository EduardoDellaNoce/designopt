"""Analyze pin-jointed trusses with a sparse direct-stiffness solver.

Return nodal displacements, support reactions, element forces, strain, and stress. Use
connectivity starting at node index zero in any positive spatial dimension. Use consistent
engineering units for coordinates, forces, areas, and Young's moduli. The model assumes small
displacements and linear axial elasticity. The solver assembles bar stiffness, checks supported
rigidity, and solves equilibrium. A truss joins axial bars at joints that allow rotation. Direct
stiffness assembles element force/displacement relations into a whole-structure matrix. Sparse
storage retains nonzero matrix entries instead of the complete dense matrix.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import qr
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, splu

from designopt.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
)
from designopt.core.resources import ResourceBudgetPolicy
from designopt.truss._numerics import positive_product_quotient


class TrussDesignRejectedError(ValueError):
    """Report a known geometry or equilibrium failure for a truss design.

    A zero-length element, a structural mechanism, or an unresolved equilibrium prevents a
    usable model response. Application evaluators can reject that design without aborting other
    rows. Malformed inputs, resource limits, and arithmetic range failures remain separate
    errors and must not be converted into a rejection signal.

    Notes
    -----
    The inherited ValueError constructor accepts positional diagnostic values.
    Its standard args attribute retains those values. Analysis functions supply one message
    identifying the unusable geometry or equilibrium. No custom constructor changes this behavior.
    """


@dataclass(frozen=True, slots=True, eq=False)
class TrussModel(ImmutableArrayRecord):
    """Store validated truss geometry, materials, loads, and supports.

    Parameters
    ----------
    node_positions : array-like, shape (n_node, dimension)
        Undeformed Cartesian coordinates.
    connectivity : array-like of int, shape (n_element, 2)
        Endpoint node indices starting at zero for the first node; a self-connected element
        is invalid.
    cross_section_areas, young_moduli : float or array-like, shape (n_element,)
        Positive finite bar properties; scalar values repeat for every element.
    node_forces : array-like, shape (n_node, dimension)
        Applied nodal loads.
    prescribed_displacements : array-like, shape (n_node, dimension)
        Boolean ``True`` fixes a degree of freedom (DOF) at zero; numeric finite values
        prescribe a displacement and ``NaN`` marks a free degree of freedom.

    Raises
    ------
    ValueError
        If geometry, material values, loads, or support values have invalid shapes or domains.

    Notes
    -----
    Store validated source arrays as read-only records whose stored arrays cannot ordinarily be
    changed. Scalar material values repeat for every bar.

    A degree of freedom is one nodal displacement coordinate. A support prescribes that
    coordinate's value. Young's modulus converts infinitesimal axial strain to stress under the
    linear elastic material law. A pin joint allows rotation, so these elements transfer axial
    forces without bending stiffness. Use consistent length, force, area, and modulus units.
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


@dataclass(frozen=True, slots=True, eq=False)
class TrussResult(ImmutableArrayRecord):
    """Store the equilibrium response returned by :func:`analyze_truss`.

    Attributes
    ----------
    displacements, reactions : ndarray, shape (n_node, dimension)
        Nodal vectors; reactions are nonzero only at prescribed degrees of freedom (DOFs). A
        DOF is one nodal displacement coordinate.
    axial_forces : ndarray, shape (n_element, 2)
        Local equal-and-opposite element-end forces.
    strain, stress : ndarray, shape (n_element,)
        Infinitesimal axial strain and tensile-positive stress, satisfying ``stress =
        young_moduli * strain``. Geometric extension at the returned displacement is
        available separately from :func:`truss_strain`.
    conditioning_estimate : float
        Estimated one-norm stiffness condition number, measuring sensitivity to small input
        changes. Up to 32 free coordinates, all basis vectors determine the inverse one-norm.
        Above 32, fixed probes give a lower bound. A small bound cannot certify low sensitivity.
        It is one when no coordinates are free. Estimates above 1e12 emit a conditioning warning.
        Verified rigid systems remain supported. Equilibrium error is checked separately.
    equilibrium_backward_error : float
        Maximum dimensionless error checked separately for each equation in solved equations
        and recovered axial-force equilibrium. Accepted responses are at most 1e-8.

    Notes
    -----
    The direct-stiffness solution gives linear constitutive strain, the strain related to stress
    by the elastic material law. Geometric length-change strain is a separate measure and can
    differ for large transverse motion.

    The force mismatch in an equilibrium equation is its residual. Dividing its magnitude by the
    equation's force scale gives a componentwise backward-error measure. A high condition number
    describes ill-conditioning, or sensitivity to small input changes; it does not by itself
    show a large equilibrium residual.
    """

    displacements: FloatArray
    reactions: FloatArray
    axial_forces: FloatArray
    strain: FloatArray
    stress: FloatArray
    conditioning_estimate: float = 1.0
    equilibrium_backward_error: float = 0.0


@dataclass(frozen=True, slots=True)
class TrussWorkPolicy:
    """Estimate truss array memory and bound convenience-evaluation batches.

    Parameters
    ----------
    resource_policy : ResourceBudgetPolicy
        Limits for estimates of arrays created by this component and requested evaluation
        rows. Sparse factorization may create additional nonzero entries, called fill. Its
        storage and arrays created by supplied functions are outside these estimates.
    batch_size : int
        Maximum expanded convenience-design rows per chunk; default 256.

    Raises
    ------
    TypeError
        If resource_policy is not a ResourceBudgetPolicy.
    ValueError
        If batch_size is not a positive Python integer, or is Boolean.

    Notes
    -----
    Estimate allocations before this component creates arrays. These estimates do not include
    sparse factorization fill or arrays created by supplied functions.
    """

    resource_policy: ResourceBudgetPolicy = field(default_factory=ResourceBudgetPolicy)
    batch_size: int = 256

    def __post_init__(self) -> None:
        """Validate limits before any derived assembly or output allocation."""
        if not isinstance(self.resource_policy, ResourceBudgetPolicy):
            raise TypeError("resource_policy must be ResourceBudgetPolicy")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")


@dataclass(frozen=True, slots=True, eq=False)
class TrussGeometry(ImmutableArrayRecord):
    """Prepare read-only geometry data once from source coordinates and connectivity.

    Parameters
    ----------
    node_positions, connectivity : array-like
        Finite coordinates and two-node element connectivity starting at index zero for the
        first node.
    fixed_dofs : array-like of bool | None
        Optional support mask flattened by node. When supplied, material-independent
        rigidity is checked at construction and reused only for matching supports.
    work_policy : TrussWorkPolicy
        Allocation and rigidity-check limits retained with the prepared record.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length or supplied supports leave an unresolved mechanism.
    ValueError
        If coordinates, connectivity, or the support mask are invalid, or lengths are
        unrepresentable.
    TypeError
        If work_policy is not a TrussWorkPolicy.
    OverflowError
        If estimated assembly or rigidity workspace exceeds the resource policy.

    Notes
    -----
    Lengths, directions and sparse indices are derived fields, never caller inputs. Rebuild
    material stiffness and its factorization for every solve. If the rigidity check exceeds its
    memory limit, raise a resource error. This error does not establish a structural mechanism.

    Derive assembly data from coordinates and connectivity. Reusing those data avoids repeated
    geometry preparation while preserving support-specific rigidity checks.
    """

    node_positions: FloatArray
    connectivity: IntArray
    fixed_dofs: BoolArray | None = None
    work_policy: TrussWorkPolicy = field(default_factory=TrussWorkPolicy)
    lengths: FloatArray = field(init=False)
    directions: FloatArray = field(init=False)
    element_dofs: IntArray = field(init=False)
    rows: IntArray = field(init=False)
    columns: IntArray = field(init=False)
    owned_memory_estimate_bytes: int = field(init=False)

    def __post_init__(self) -> None:
        """Validate geometry; derive read-only lengths, directions, and assembly indices."""
        positions = as_samples(self.node_positions, name="node_positions")
        if not positions.size:
            raise ValueError("node_positions must be nonempty")
        connectivity = _validate_connectivity(
            self.connectivity, len(positions), require_distinct_nodes=True
        )
        if not isinstance(self.work_policy, TrussWorkPolicy):
            raise TypeError("work_policy must be TrussWorkPolicy")
        dimension = positions.shape[1]
        entries = len(connectivity) * (2 * int(dimension)) ** 2
        estimate = 40 * entries + 32 * len(connectivity) * int(dimension) + 24 * int(positions.size)
        self.work_policy.resource_policy.require_at_most(
            estimate, "maximum_memory_estimate_bytes", "truss assembly"
        )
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
            raise TrussDesignRejectedError(
                "every truss element must exceed the numerical length tolerance"
            )
        directions = differences / lengths[:, None]
        dofs = (connectivity[:, :, None] * dimension + np.arange(dimension)).reshape(
            -1, 2 * dimension
        )
        rows = np.repeat(dofs, 2 * dimension, axis=1).reshape(-1)
        columns = np.tile(dofs, (1, 2 * dimension)).reshape(-1)
        fixed = self.fixed_dofs
        if fixed is not None:
            fixed = np.asarray(fixed)
            if fixed.dtype != np.bool_ or fixed.shape != (positions.size,):
                raise ValueError("fixed_dofs must contain one Boolean per nodal coordinate")
            projections = np.concatenate((-directions, directions), axis=1)
            compatibility = coo_matrix(
                (
                    projections.reshape(-1),
                    (np.repeat(np.arange(len(connectivity)), 2 * dimension), dofs.reshape(-1)),
                ),
                shape=(len(connectivity), positions.size),
            ).tocsr()
            if np.any(~fixed):
                _require_rigidity(compatibility[:, ~fixed], self.work_policy.resource_policy)
        for name, value in (
            ("node_positions", positions),
            ("connectivity", connectivity),
            ("fixed_dofs", fixed),
            ("lengths", lengths),
            ("directions", directions),
            ("element_dofs", dofs),
            ("rows", rows),
            ("columns", columns),
            ("owned_memory_estimate_bytes", estimate),
        ):
            object.__setattr__(self, name, value)
        ImmutableArrayRecord.__post_init__(self)


def prepare_truss_geometry(
    model: TrussModel, *, work_policy: TrussWorkPolicy | None = None
) -> TrussGeometry:
    """Prepare geometry, support groups, and rigidity checks for reuse.

    Parameters
    ----------
    model : TrussModel
        Validated geometry and supports; material values and loads do not affect rigidity.
    work_policy : TrussWorkPolicy | None
        Limits for estimates of arrays created here, using default limits when omitted.

    Returns
    -------
    TrussGeometry
        Read-only geometry data reusable with identical coordinates and connectivity.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length or supports leave an unresolved mechanism.
    ValueError
        If derived geometry is outside the finite numerical range.
    TypeError
        If an explicit work_policy is not a TrussWorkPolicy.
    OverflowError
        If estimated assembly or rigidity workspace exceeds the resource policy.

    Notes
    -----
    Lengths and directions depend on source geometry. Rigidity also depends on supports, but not
    on positive material magnitudes or applied loads.
    """
    return TrussGeometry(
        model.node_positions,
        model.connectivity,
        ~np.isnan(model.prescribed_displacements.reshape(-1)),
        TrussWorkPolicy() if work_policy is None else work_policy,
    )


def analyze_truss(
    model: TrussModel,
    *,
    geometry: TrussGeometry | None = None,
    work_policy: TrussWorkPolicy | None = None,
) -> TrussResult:
    """Solve a pin-jointed truss with sparse direct stiffness.

    Parameters
    ----------
    model : TrussModel
        Validated coordinates, connectivity, bar data, load, and supports.
    geometry : TrussGeometry, optional
        Precomputed geometry from ``prepare_truss_geometry``. Coordinates and connectivity
        must match the model exactly.
    work_policy : TrussWorkPolicy | None, optional
        Limits for estimates of arrays created by this solver. When geometry is supplied, an
        explicit policy must match the policy retained by that prepared geometry.

    Returns
    -------
    TrussResult
        Nodal displacements/reactions and per-element local force, strain, and
        tensile-positive stress.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length, the free stiffness is singular, or the
        equilibrium residual cannot be satisfied.
    ValueError
        If inputs or an available numerical response are outside their accepted domains.
    TypeError
        If an explicit work_policy is not a TrussWorkPolicy during geometry preparation.
    OverflowError
        If estimated assembly or rigidity workspace exceeds the resource policy.

    Notes
    -----
    A degree of freedom (DOF) is one nodal displacement coordinate. Scaling the free equations
    by diagonal stiffness values is equilibration; it reduces disparities before solving. The
    difference between computed internal forces and applied forces is an equilibrium residual. A
    large condition number means sensitivity to small input changes, called ill-conditioning.
    Small residuals can verify equilibrium even when that sensitivity is large.

    The implementation assembles ``K = sum(T.T @ k @ T)``, partitions free and prescribed
    degrees of freedom (DOFs), then solves the sparse free equilibrium system. This is a
    small-displacement linear model; it does not solve geometric nonlinear equilibrium.
    ``TrussResult.strain`` is the linear constitutive strain (strain related to stress through
    the material law) and differs from geometric length-change strain. The compatibility matrix
    maps nodal displacement to bar extension. Its rank detects mechanisms: free motions with no
    first-order bar extension, even with no applied load. Geometry unresolved at floating-point
    precision is rejected separately from stiffness sensitivity. Stiffness equations are scaled
    by their diagonal entries; high conditioning alone does not reject a verified result.
    """

    positions = model.node_positions
    connectivity = model.connectivity
    n_node, dimension = positions.shape
    n_dof = n_node * dimension
    prepared = (
        prepare_truss_geometry(model, work_policy=work_policy) if geometry is None else geometry
    )
    if not np.array_equal(prepared.node_positions, positions) or not np.array_equal(
        prepared.connectivity, connectivity
    ):
        raise ValueError("geometry must match model positions and connectivity")
    if work_policy is not None and work_policy != prepared.work_policy:
        raise ValueError("work_policy must match prepared geometry")
    stiffness_factors = positive_product_quotient(
        (model.young_moduli, model.cross_section_areas), (prepared.lengths,), name="stiffness"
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
        if prepared.fixed_dofs is None or not np.array_equal(prepared.fixed_dofs, fixed):
            _require_rigidity(compatibility[:, free], prepared.work_policy.resource_policy)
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
            raise TrussDesignRejectedError(
                "free-degree stiffness is singular; check supports and mechanisms"
            ) from error
        if not np.all(np.isfinite(solved)):
            raise ValueError("displacement numeric range is not representable")
        backward_error = _backward_error(equilibrated, solved * scale, right_hand_side / scale)
        if backward_error > 1e-8:
            raise TrussDesignRejectedError("stiffness solve did not satisfy equilibrium")
        # Uniform scaling leaves the condition number unchanged. Estimate the inverse
        # of this normalized stiffness, rather than an unrepresentable physical inverse.
        normalization = float(np.max(np.abs(free_stiffness.data)))
        diagnostic_stiffness = free_stiffness.copy()
        diagnostic_stiffness.data /= normalization
        diagnostic_scale = scale / np.sqrt(normalization)
        inverse = LinearOperator(
            free_stiffness.shape,
            matvec=lambda value: (
                factor.solve(value.reshape(-1) / diagnostic_scale) / diagnostic_scale
            ),
            rmatvec=lambda value: (
                factor.solve(value.reshape(-1) / diagnostic_scale, trans="T") / diagnostic_scale
            ),
            matmat=lambda value: (
                factor.solve(value / diagnostic_scale[:, None]) / diagnostic_scale[:, None]
            ),
        )
        condition_estimate = float(
            abs(diagnostic_stiffness).sum(axis=0).max() * _deterministic_inverse_norm(inverse)
        )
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
            raise TrussDesignRejectedError("recovered axial forces did not satisfy equilibrium")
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
        Endpoint indices starting at zero for the first node for each bar.

    Returns
    -------
    ndarray of shape (n_elements,)
        Engineering extension strain ``(deformed_length - undeformed_length) /
        undeformed_length``. Positive values denote tension.

    Raises
    ------
    ValueError
        If coordinate/displacement shapes differ, connectivity is not a valid integer
        endpoint matrix, an undeformed element has zero length, or lengths or strain are
        unrepresentable.

    Notes
    -----
    Length change divided by original length is engineering strain, a dimensionless ratio. This
    geometric measure uses deformed lengths. It can differ from infinitesimal strain, which
    keeps only first-order displacement effects in the linear truss model.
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
    """Compute Euclidean row lengths without squaring unscaled coordinates.

    Parameters
    ----------
    value : ndarray of shape (n_rows, dimension)
        Real coordinate vectors, in consistent length units.

    Returns
    -------
    ndarray of shape (n_rows,)
        Finite vector lengths in the input length units.

    Raises
    ------
    ValueError
        If a calculated length is nonfinite.

    Notes
    -----
    Use repeated hypot operations so finite row lengths do not require squaring large coordinate
    values.
    """
    result = np.hypot.reduce(value, axis=1)
    if np.any(~np.isfinite(result)):
        raise ValueError("geometry numeric range is not representable")
    return np.asarray(result, dtype=np.float64)


def _require_rigidity(compatibility: csr_matrix, policy: ResourceBudgetPolicy) -> None:
    """Reject free motion that gives no bar extension, within the permitted workspace.

    Parameters
    ----------
    compatibility : csr_matrix of shape (n_elements, n_free_coordinates)
        Dimensionless map from free displacement coordinates to first-order axial extensions.
    policy : ResourceBudgetPolicy
        Limits for estimated structural and dense factorization workspace.

    Raises
    ------
    TrussDesignRejectedError
        If free coordinate directions are dependent or unresolved at numerical precision.
    OverflowError
        If estimated workspace exceeds the resource policy.

    Notes
    -----

    Connected components of the sparse structure isolate independent supported subsystems. The
    compatibility matrix maps free displacement coordinates to bar extensions. Pivoted QR
    factors it into an orthogonal matrix and an upper triangular matrix, with reordered columns.
    Each block uses threshold ``eps * max(block.shape)``. Check dense workspace estimates before
    conversion; no normal-equation pivot is interpreted as an equivalent singular value.

    A free displacement pattern with zero bar extension is a mechanism. Full column rank means
    the compatibility columns are independent, so no such nonzero motion exists. Dividing each
    column by its length before factorization is column equilibration. It separates geometric
    dependence from the magnitudes of displacement coordinates.
    """
    number_free = compatibility.shape[1]
    column_scale = np.sqrt(np.asarray(compatibility.power(2).sum(axis=0)).reshape(-1))
    if compatibility.shape[0] < number_free or np.any(column_scale == 0.0):
        raise TrussDesignRejectedError("free-degree stiffness is singular; truss has a mechanism")
    policy.estimate_allocation(
        int(number_free), int(number_free), copies=2, operation="rigidity structural workspace"
    )
    structural = compatibility.copy()
    structural.eliminate_zeros()
    structural.data = np.ones_like(structural.data)
    _, labels = connected_components(structural.T @ structural, directed=False)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        block = compatibility[:, indices]
        block = block[np.asarray(abs(block).sum(axis=1)).reshape(-1) > 0]
        if block.shape[0] < block.shape[1]:
            raise TrussDesignRejectedError(
                "free-degree stiffness is singular; truss has a mechanism"
            )
        policy.estimate_allocation(
            int(block.shape[0]), int(block.shape[1]), copies=4, operation="rigidity QR workspace"
        )
        normalized = block.multiply(1.0 / column_scale[indices])
        _, triangular, _ = qr(normalized.toarray(), mode="economic", pivoting=True)
        tolerance = np.finfo(float).eps * max(normalized.shape)
        if np.any(np.abs(np.diag(triangular)) <= tolerance):
            raise TrussDesignRejectedError(
                "free-degree stiffness is singular; truss has an unresolved mechanism"
            )


def _deterministic_inverse_norm(inverse: LinearOperator) -> float:
    """Estimate an inverse matrix one-norm with fixed sign and basis vectors, without random draws.

    Parameters
    ----------
    inverse : LinearOperator of shape (n_coordinates, n_coordinates)
        Nonempty square inverse action, including its transpose action.

    Returns
    -------
    float
        Largest observed sum of absolute output components per unit input one-norm.
        The estimate can be infinity when the diagnostic action exceeds numerical range.

    Notes
    -----
    The result is a lower bound from evaluated vector norm ratios. Small systems (at most 32
    degrees of freedom (DOFs)) use every basis vector and give the exact inverse norm; larger
    systems use five refinements based on sign vectors and coordinate directions plus an
    alternating probe. This diagnostic does not read or change NumPy's global random number
    generator (RNG) state.

    Fixed probe rules produce the same estimate for the same operator without random draws. This
    makes the estimate deterministic. An operator applies a matrix action without requiring the
    full inverse matrix in storage.
    """
    dimension = int(inverse.shape[0])
    if dimension <= 32:
        return float(np.max(np.sum(np.abs(inverse @ np.eye(dimension)), axis=0)))
    point = np.full(dimension, 1.0 / dimension)
    estimate = 0.0
    previous = -1
    for _ in range(5):
        image = inverse @ point
        estimate = max(estimate, float(np.sum(np.abs(image))))
        dual = inverse.T @ np.where(image >= 0.0, 1.0, -1.0)
        index = int(np.argmax(np.abs(dual)))
        if index == previous:
            break
        previous = index
        point = np.zeros(dimension)
        point[index] = 1.0
    alternating = np.where(np.arange(dimension) % 2, -1.0, 1.0)
    estimate = max(estimate, float(np.sum(np.abs(inverse @ alternating))) / dimension)
    return estimate


def _relative_residual(residual: FloatArray, denominator: FloatArray) -> float:
    """Return maximum dimensionless residual checked separately for each equilibrium equation,
    including zero rows.

    Parameters
    ----------
    residual, denominator : ndarray of matching shape
        Force mismatches and nonnegative force scales for the same equilibrium equations.

    Returns
    -------
    float
        Maximum relative mismatch; zero for empty arrays or zero mismatch and scale.
        Nonfinite inputs or a nonzero mismatch with zero scale give infinity.

    Notes
    -----
    Divide absolute residuals by their component force scales. A zero scale with nonzero
    residual gives infinity; a zero residual and scale gives zero.

    The supplied force mismatch is a residual. Each equation uses its own denominator, so this
    check is componentwise. The maximum scaled mismatch measures the worst relative force
    imbalance instead of allowing large-force equations to hide small-force errors.
    """
    if np.any(~np.isfinite(residual)) or np.any(~np.isfinite(denominator)):
        return np.inf
    ratios = np.zeros_like(residual)
    np.divide(np.abs(residual), denominator, out=ratios, where=denominator != 0.0)
    ratios[(denominator == 0.0) & (residual != 0.0)] = np.inf
    return float(np.max(ratios, initial=0.0))


def _backward_error(matrix: csr_matrix, solution: FloatArray, right_hand_side: FloatArray) -> float:
    """Measure equilibrium relative to its own force scale, without a unit floor.

    Parameters
    ----------
    matrix : csr_matrix of shape (n_equations, n_coordinates)
        Stiffness operator in the equation's physical or scaled units.
    solution : ndarray of shape (n_coordinates,)
        Displacement solution in the matching physical or scaled units.
    right_hand_side : ndarray of shape (n_equations,)
        Applied force terms in the matching equation units.

    Returns
    -------
    float
        Dimensionless maximum relative equilibrium error, including zero-force equations.

    Notes
    -----
    Use abs(matrix) @ abs(solution) + abs(right_hand_side) as the componentwise force scale.
    This preserves behavior when engineering units change.

    Subtracting the right-hand side from the computed matrix-vector product gives the residual.
    Scale each equation by its participating force magnitudes. The resulting componentwise
    backward error measures the relative perturbation needed to satisfy those equations, rather
    than displacement accuracy.
    """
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
        Positive finite areas. A scalar repeats for every element.

    Returns
    -------
    ndarray of shape (n_elements,)
        Axial stress computed from the first local force with its sign inverted, so positive
        values denote tension.

    Raises
    ------
    ValueError
        If force rows do not have two columns or areas cannot provide one positive finite
        value per element, or calculated stress is outside the finite numerical range.

    Notes
    -----
    Axial stress is tensile force divided by cross-sectional area. The first local end force
    opposes positive tension, which explains the sign inversion. Stress has force-per-area units.
    """

    force = as_samples(element_axial_force, name="element_axial_force")
    if force.shape[1] != 2:
        raise ValueError("element_axial_force must have two columns")
    area = _element_values(cross_section_areas, force.shape[0], "cross_section_areas")
    with np.errstate(over="ignore", divide="ignore"):
        stress = -force[:, 0] / area
    if not np.all(np.isfinite(stress)):
        raise ValueError("stress numeric range is not representable")
    return np.asarray(stress, dtype=np.float64)


def _element_values(value: object, count: int, name: str) -> FloatArray:
    """Repeat a scalar or validate one positive finite material value per element.

    Parameters
    ----------
    value : array_like
        Positive scalar or element-sized property values in the caller's physical units.
    count : int
        Required element count.
    name : str
        Property name used in diagnostics.

    Returns
    -------
    ndarray of shape (count,)
        Validated property values, retaining their units.

    Raises
    ------
    ValueError
        If values are not real, finite, positive, or scalar or element-sized.

    Notes
    -----
    Repeat a scalar to the element count, then require exactly one positive finite value per
    element.
    """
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
    """Return validated finite node pairs starting at index zero without integer conversion that
    could discard fractional values.

    Parameters
    ----------
    connectivity : array_like of shape (n_elements, 2)
        Real endpoint indices starting at zero.
    node_count : int
        Number of available nodes.
    require_distinct_nodes : bool
        Reject an element whose endpoints reference the same node when True.

    Returns
    -------
    ndarray of int64, shape (n_elements, 2)
        Validated endpoint pairs.

    Raises
    ------
    ValueError
        If indices are nonfinite, fractional, outside node bounds, or violate endpoint distinctness.

    Notes
    -----
    Check finiteness, integer values, and node-index bounds before integer conversion. Reject
    self-connected elements when require_distinct_nodes is true.
    """

    raw = as_float_array(connectivity, name="connectivity")
    if (
        raw.ndim != 2
        or raw.shape[1] != 2
        or not np.all(np.isfinite(raw))
        or not np.all(raw == np.trunc(raw))
    ):
        raise ValueError("connectivity must be an n_element-by-2 finite integer matrix")
    if np.any(raw < 0) or np.any(raw >= node_count):
        raise ValueError("connectivity must use valid zero-based integer node indices")
    indices = raw.astype(np.int64, copy=False)
    if require_distinct_nodes and np.any(indices[:, 0] == indices[:, 1]):
        raise ValueError("an element must connect two distinct nodes")
    return np.asarray(indices, dtype=np.int64)
