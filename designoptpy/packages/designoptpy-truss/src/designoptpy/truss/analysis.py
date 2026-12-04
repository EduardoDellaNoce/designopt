# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Analyze pin-jointed trusses with the direct-stiffness method.

The solver returns nodal displacements, support reactions, tension-positive axial forces,
strain, and stress. Connectivity starts at node index zero, and any positive spatial
dimension is allowed. Coordinates, forces, areas, and Young's moduli must use consistent
engineering units. The model assumes small displacements and linear axial elasticity. The
solver assembles bar stiffness, checks supported rigidity, and solves equilibrium. A truss
joins axial bars at joints that allow rotation. Direct stiffness assembles element
force/displacement relations into a whole-structure matrix. Sparse storage retains nonzero
matrix entries instead of the complete dense matrix.

Supported input domain: ordinary engineering magnitudes in double precision. Formulas are written
in their plain form. A response that is not finite raises ValueError that names the quantity.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_float_array,
    as_samples,
    as_vector,
)
from designoptpy.core.choices import parse_choice

type ConditionMethod = Literal["exact", "hager-higham-estimate"]
"""Method of the one-norm condition numbers of one analysis.

``"exact"`` forms every inverse column, so it needs one solve per free coordinate.
``"hager-higham-estimate"`` estimates each inverse norm from at most 10 solves with the existing
factor, whatever the number of free coordinates. The estimate is a lower bound, so the rank
rejection at ``1 / eps`` and the conditioning warning at ``1e12`` can accept or not warn where the
exact method rejects or warns. :func:`analyze_truss` describes both methods.
"""

CONDITION_METHODS: tuple[ConditionMethod, ...] = ("exact", "hager-higham-estimate")
"""Accepted values of the ``condition_method`` option, the default first."""

# Limits of the equilibrium solve. The per-design solver and the stacked solver both use them.
_RANK_CONDITION_LIMIT = 1.0 / np.finfo(float).eps
"""Largest accepted scaled condition number; a larger value rejects the design."""
_WARNING_CONDITION_LIMIT = 1e12
"""Condition number of ``K_ff`` above which an accepted solve emits the conditioning warning."""
_BACKWARD_ERROR_LIMIT = 1e-8
"""Largest accepted componentwise backward error of the two equilibrium checks."""
_CONDITIONING_WARNING = "truss conditioning: verified equilibrium has high stiffness sensitivity"
"""Message of the RuntimeWarning for a condition number above the warning limit."""
_STACK_ENTRY_LIMIT = 2**20
"""Largest number of entries of one working array of the stacked solver (8 MiB of floats)."""


class TrussDesignRejectedError(ValueError):
    """Report a known geometry or equilibrium failure for a truss design.

    A zero-length element, a structural mechanism, or an unresolved equilibrium prevents a
    usable model response. Application evaluators can reject that design without aborting other
    rows. Malformed inputs and nonfinite responses remain separate errors and must not be
    converted into a rejection signal.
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
        Boolean ``True`` fixes a degree of freedom (DOF) at zero. Numeric finite values
        prescribe a displacement, and ``NaN`` marks a free degree of freedom.

    Raises
    ------
    ValueError
        If geometry, material values, loads, or support values have invalid shapes or domains.

    Notes
    -----
    A degree of freedom is one nodal displacement coordinate. A support prescribes that
    coordinate's value. Young's modulus converts infinitesimal axial strain to stress under the
    linear elastic material law. A pin joint allows rotation, so these elements transfer axial
    forces without bending stiffness.
    """

    node_positions: FloatArray
    connectivity: IntArray
    cross_section_areas: FloatArray
    young_moduli: FloatArray
    node_forces: FloatArray
    prescribed_displacements: FloatArray | BoolArray

    def __post_init__(self) -> None:
        """Validate the constructor fields and store them as read-only arrays.

        No call-time inputs.

        The inputs are the fields listed in the class Parameters, with the domains stated
        there. Scalar areas and moduli repeat for every element. A Boolean support mask becomes
        ``0.0`` (fixed) and ``NaN`` (free), so the solver reads one numeric form. The method
        returns None. It raises ValueError if a shape or domain is invalid, including an
        infinite prescribed displacement.

        Returns
        -------
        None
            No return value.
        """
        positions = as_samples(self.node_positions, name="node_positions")
        if positions.shape[0] == 0 or positions.shape[1] == 0:
            raise ValueError("node_positions must be nonempty")
        indices = _validate_connectivity(
            self.connectivity, positions.shape[0], require_distinct_nodes=True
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
        Nodal vectors; reactions are nonzero only at prescribed degrees of freedom (DOFs).
    axial_force : ndarray, shape (n_element,)
        Axial force carried by each bar. Positive values are tension and negative values are
        compression. The compressive force of a bar is ``max(-axial_force, 0)``.
    strain, stress : ndarray, shape (n_element,)
        Infinitesimal axial strain and tensile-positive stress, satisfying ``stress =
        young_moduli * strain`` and ``stress = axial_force / cross_section_areas``. Geometric
        extension at the returned displacement is available separately from
        :func:`truss_strain`.
    conditioning_estimate : float
        One-norm stiffness condition number. It measures sensitivity to small input changes.
        With ``condition_method="exact"`` it is exact up to rounding; the name remains
        ``conditioning_estimate`` because arithmetic is finite precision. With
        ``"hager-higham-estimate"`` it is a lower bound of the exact value. It is one when no
        coordinates are free. Values above 1e12 emit a conditioning warning.
    equilibrium_backward_error : float
        Maximum dimensionless error of each free equilibrium equation, for the solved stiffness
        equations and for the recovered axial forces. Accepted responses are at most 1e-8.
    condition_method : {"exact", "hager-higham-estimate"}
        Method that computed ``conditioning_estimate`` and the scaled condition number of the
        rank test (see :data:`ConditionMethod`).

    Notes
    -----
    The force mismatch in an equilibrium equation is its residual. Dividing its magnitude by the
    sum of the magnitudes of the terms that form the equation gives a componentwise backward
    error. This error is the smallest relative change of those terms that makes the equation
    exact. For the
    stiffness equations ``K u = f``, the terms are ``|K| |u|`` and ``|f|``. For the recovered
    forces, the terms are the bar forces before cancellation, ``k |C| |u|`` per bar (see
    :func:`analyze_truss`), and ``|f|``. A high condition number describes ill-conditioning;
    it does not by itself show a large equilibrium residual.
    """

    displacements: FloatArray
    reactions: FloatArray
    axial_force: FloatArray
    strain: FloatArray
    stress: FloatArray
    conditioning_estimate: float = 1.0
    equilibrium_backward_error: float = 0.0
    condition_method: ConditionMethod = "exact"


@dataclass(frozen=True, slots=True, eq=False)
class TrussGeometry(ImmutableArrayRecord):
    """Prepare read-only geometry data once from source coordinates and connectivity.

    Parameters
    ----------
    node_positions, connectivity : array-like
        Finite coordinates and two-node element connectivity starting at index zero.
    fixed_dofs : array-like of bool | None
        Optional support mask flattened by node. When supplied, material-independent
        rigidity is checked at construction and reused only for matching supports.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length or the supports leave a mechanism.
    ValueError
        If coordinates, connectivity, or the support mask are invalid.

    Notes
    -----
    Lengths, directions, sparse assembly indices, and the compatibility matrices are derived
    fields, never caller inputs. The compatibility matrix ``compatibility`` maps nodal
    displacements to first-order bar extensions (see :func:`analyze_truss`).
    ``compatibility_magnitude`` holds its entrywise absolute value, which scales the
    recovered-force equilibrium check. With ``fixed_dofs``, ``free_compatibility_magnitude``
    holds the absolute value of its free columns; it is ``None`` without supports or without
    free coordinates. These three sparse matrices depend only on the geometry and the supports.
    Their data and index arrays are read-only. They are excluded from record comparison, because
    the source fields determine them. A pickled geometry stores only the source fields and
    rebuilds every derived field on load.

    Each solve rebuilds material stiffness and its factorization. Reusing the geometry avoids
    repeated preparation, rigidity checks, and compatibility assembly for designs that share
    coordinates and supports.
    """

    node_positions: FloatArray
    connectivity: IntArray
    fixed_dofs: BoolArray | None = None
    lengths: FloatArray = field(init=False)
    directions: FloatArray = field(init=False)
    element_dofs: IntArray = field(init=False)
    rows: IntArray = field(init=False)
    columns: IntArray = field(init=False)
    compatibility: csr_matrix = field(
        init=False, compare=False, repr=False, metadata={"immutable": "opaque"}
    )
    compatibility_magnitude: csr_matrix = field(
        init=False, compare=False, repr=False, metadata={"immutable": "opaque"}
    )
    free_compatibility_magnitude: csr_matrix | None = field(
        init=False, compare=False, repr=False, metadata={"immutable": "opaque"}
    )

    def __post_init__(self) -> None:
        """Validate geometry; derive read-only lengths, directions, and assembly indices.

        No call-time inputs.

        The method reads node positions, connectivity, and the optional fixed-coordinate
        mask. Positions are a nonempty finite matrix, and connectivity has two distinct valid
        node indices per bar. The method computes finite lengths above the
        coordinate-resolution tolerance, unit directions, stiffness assembly indices, and the
        compatibility matrices. A supplied Boolean mask has one entry per coordinate and
        triggers a free-motion rank check. Read-only geometry can be reused across material
        changes, because these quantities depend on coordinates and supports.

        Returns
        -------
        None
            No return value.
        """
        positions = as_samples(self.node_positions, name="node_positions")
        if not positions.size:
            raise ValueError("node_positions must be nonempty")
        connectivity = _validate_connectivity(
            self.connectivity, len(positions), require_distinct_nodes=True
        )
        dimension = positions.shape[1]
        differences = positions[connectivity[:, 1]] - positions[connectivity[:, 0]]
        lengths = _row_norm(differences)
        if not np.all(np.isfinite(lengths)):
            raise ValueError("element lengths are not finite")
        # A length within one unit in the last place (ulp) of the endpoint coordinates is not
        # resolved by double precision, even when the coordinates differ.
        endpoint_scale = np.maximum(
            np.abs(positions[connectivity[:, 0]]), np.abs(positions[connectivity[:, 1]])
        )
        if np.any(lengths <= _row_norm(np.spacing(endpoint_scale) * (differences != 0.0))):
            raise TrussDesignRejectedError(
                "every truss element must exceed the numerical length tolerance"
            )
        directions = differences / lengths[:, None]
        dofs = (connectivity[:, :, None] * dimension + np.arange(dimension)).reshape(
            -1, 2 * dimension
        )
        compatibility = _compatibility(directions, dofs, positions.size)
        free_magnitude = None
        fixed = self.fixed_dofs
        if fixed is not None:
            fixed = np.asarray(fixed)
            if fixed.dtype != np.bool_ or fixed.shape != (positions.size,):
                raise ValueError("fixed_dofs must contain one Boolean per nodal coordinate")
            if np.any(~fixed):
                _require_rigidity(compatibility[:, ~fixed])
                free_magnitude = _read_only_sparse(abs(compatibility[:, ~fixed]))
        for name, value in (
            ("node_positions", positions),
            ("connectivity", connectivity),
            ("fixed_dofs", fixed),
            ("lengths", lengths),
            ("directions", directions),
            ("element_dofs", dofs),
            ("rows", np.repeat(dofs, 2 * dimension, axis=1).reshape(-1)),
            ("columns", np.tile(dofs, (1, 2 * dimension)).reshape(-1)),
            ("compatibility_magnitude", _read_only_sparse(abs(compatibility))),
            ("compatibility", _read_only_sparse(compatibility)),
            ("free_compatibility_magnitude", free_magnitude),
        ):
            object.__setattr__(self, name, value)
        ImmutableArrayRecord.__post_init__(self)

    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[object, tuple[type[object], tuple[tuple[str, object], ...]]]:
        """Describe how Python pickle saves this geometry: by its source fields only.

        Parameters
        ----------
        protocol : int
            Pickle protocol version. Every version uses the same description.

        Returns
        -------
        tuple
            ``(_rebuild_record, (TrussGeometry, source_fields))`` with the ``(name, value)``
            pairs of ``node_positions``, ``connectivity``, and ``fixed_dofs``. Loading calls the
            constructor, which validates the sources and rebuilds every derived field. The
            sparse derived fields therefore stay read-only and consistent after a load.
        """
        del protocol
        return _rebuild_record, (
            type(self),
            (
                ("node_positions", self.node_positions),
                ("connectivity", self.connectivity),
                ("fixed_dofs", self.fixed_dofs),
            ),
        )


def _rebuild_record(record_type: type[object], values: tuple[tuple[str, object], ...]) -> object:
    """Rebuild a record from its source fields with its constructor (pickle loading).

    Parameters
    ----------
    record_type : type
        Record class to construct, such as :class:`TrussGeometry`.
    values : tuple of (str, object) pairs
        Constructor keyword arguments.

    Returns
    -------
    object
        New record; its constructor validates the values and derives the other fields.
    """
    return record_type(**dict(values))


def prepare_truss_geometry(model: TrussModel) -> TrussGeometry:
    """Prepare geometry, supports, and the rigidity check for reuse.

    Parameters
    ----------
    model : TrussModel
        Validated geometry and supports; material values and loads do not affect rigidity.

    Returns
    -------
    TrussGeometry
        Read-only geometry data reusable with identical coordinates and connectivity.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length or the supports leave a mechanism.
    """
    return TrussGeometry(
        model.node_positions,
        model.connectivity,
        ~np.isnan(model.prescribed_displacements.reshape(-1)),
    )


def analyze_truss(
    model: TrussModel,
    *,
    geometry: TrussGeometry | None = None,
    condition_method: ConditionMethod = "exact",
) -> TrussResult:
    """Solve a pin-jointed truss with direct stiffness and verified equilibrium.

    Parameters
    ----------
    model : TrussModel
        Validated coordinates, connectivity, bar data, load, and supports.
    geometry : TrussGeometry, optional
        Precomputed geometry from :func:`prepare_truss_geometry`. Coordinates and connectivity
        must match the model exactly.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        Method of the two condition numbers. ``"exact"`` solves one unit column per free
        coordinate. ``"hager-higham-estimate"`` needs at most 10 solves per condition number
        and gives lower bounds. This trades accuracy for speed: near the ``1 / eps`` rejection
        limit and the ``1e12`` warning limit, the estimate can accept a design that the exact
        method rejects, or omit a warning. The result records the method. In one measurement
        on braced lattices with prepared geometry, the estimate made one analysis about 9
        times faster at 580 free coordinates and about 23 times faster at 1416. For a few free
        coordinates it is not faster, because the exact method then needs one block solve.

    Returns
    -------
    TrussResult
        Nodal displacements/reactions and per-element tension-positive axial force, strain,
        and tensile-positive stress.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length, the structure is a mechanism, or the
        scaled stiffness is numerically singular or cannot satisfy equilibrium.
    ValueError
        If inputs are invalid, ``condition_method`` is not a method name, or a response is not
        finite.

    Notes
    -----
    Each element contributes ``k = E * A / L`` along its unit direction ``d``. The element
    matrix is ``k * [d, -d]^T [d, -d]`` over the displacement coordinates of its two nodes.
    Summing these matrices assembles the global stiffness ``K``. The solver partitions the
    coordinates into free and prescribed sets and solves ``K_ff u_f = f_f - K_fp u_p`` for
    the free displacements. Reactions follow from ``K_pf u_f + K_pp u_p - f_p``. The axial
    force of a bar from node ``i`` to node ``j`` is ``t = k * d . (u_j - u_i)``; positive
    ``t`` is tension.

    This is a small-displacement linear model. ``TrussResult.strain`` is the constitutive strain
    related to stress by the material law; geometric length-change strain can differ for large
    transverse motion. The compatibility matrix ``C`` maps nodal displacement to bar extension,
    so ``t = k * (C u)`` and the internal nodal forces are ``C^T t``. The rank of ``C`` detects
    mechanisms: free motions with no first-order bar extension.

    The solve has four steps:

    1. The solver scales the free equations by the square roots of their diagonal stiffness
       values. This equilibration reduces disparities between equations.
    2. It factors the scaled matrix and solves. Up to 100 free coordinates (250 in three
       dimensions), it uses dense Cholesky factorization. Larger systems use sparse LU
       (lower-upper) factorization with symmetric ordering and no pivot exchanges. Positive
       pivots certify positive definiteness. Sparse global assembly bounds memory even when
       many prescribed coordinates surround a small free system.
    3. It applies one step of iterative refinement with the same factor. It computes the
       residual ``r = b - A x`` and adds the correction ``A^-1 r``. A single equation can keep
       a relative error well above rounding level after a normwise stable solve. One
       refinement step in working precision improves componentwise backward stability when the
       matrix is not too ill-conditioned (Skeel, 1980). It costs one matrix-vector product and
       one extra solve with the existing factors per design.
    4. It checks two componentwise backward errors against ``1e-8``.

       - The first is the solved stiffness equations, scaled by ``|A| |x| + |b|``.
       - The second is the equilibrium of the recovered axial forces, ``C_f^T t = f_f``. It
         scales each equation by ``|C_f|^T (k * (|C| |u|)) + |f_f|``.
       - These scales are the magnitudes of the terms summed when ``t`` and ``C_f^T t`` are
         formed, so they bound the rounding error.
       - The scale ``|t|`` alone is not sufficient. In a zero-force bar the terms of ``t``
         cancel and ``|t|`` is about zero. The rounding error of a correct solve would then
         look like a large error.

    The condition number of a matrix ``M`` is ``norm(M) * norm(M^-1)`` in the one-norm. The
    one-norm of a matrix is its largest absolute column sum. The solver computes it twice: for
    the equilibrated matrix ``A`` (the rank test) and for ``K_ff`` (the reported diagnostic).
    With the default ``condition_method="exact"``, both storage paths solve blocks of at most
    64 unit columns with the existing factor. The inverse norms are then exact up to rounding,
    and inverse storage stays below ``64 * n_free`` entries. This costs one solve per free
    coordinate, which dominates the analysis of a large truss with prepared geometry. With
    ``"hager-higham-estimate"``, Hager's method with Higham's refinements (the method of LAPACK
    ``xLACN2``) estimates each inverse norm from at most 10 solves. Each candidate value is
    ``norm(M^-1 x) / norm(x)`` for one vector ``x``, so the estimate is a lower bound. It is often
    exact, but it can be low, so a design near a limit can change its status. Neither method
    draws random numbers.

    A scaled condition number above ``1 / eps`` rejects the design: rounding can then decide its
    displacements despite a small residual. Here ``eps`` is the gap between one and the next
    larger double-precision number. Equilibration removes stiffness contrasts caused only by
    coordinate scales, so orthogonal bars with very different moduli can still pass. The result
    reports the condition number before equilibration.
    """
    condition_method = _validate_condition_method(condition_method)
    prepared = prepare_truss_geometry(model) if geometry is None else geometry
    if not np.array_equal(prepared.node_positions, model.node_positions) or not np.array_equal(
        prepared.connectivity, model.connectivity
    ):
        raise ValueError("geometry must match model positions and connectivity")
    # The warning of a high condition number names the line that called this function.
    return _solve_truss(
        prepared,
        model.cross_section_areas,
        model.young_moduli,
        model.node_forces,
        np.asarray(model.prescribed_displacements, dtype=np.float64),
        condition_method,
        warning_stacklevel=3,
    )


def _solve_truss(
    prepared: TrussGeometry,
    areas: FloatArray,
    moduli: FloatArray,
    node_forces: FloatArray,
    prescribed_displacements: FloatArray,
    condition_method: ConditionMethod,
    *,
    warning_stacklevel: int,
) -> TrussResult:
    """Run the four solve steps of :func:`analyze_truss` on validated arrays.

    Parameters
    ----------
    prepared : TrussGeometry
        Geometry of the truss, with ``n_node`` nodes in ``dimension`` coordinates.
    areas, moduli : ndarray of shape (n_element,)
        Positive finite cross-section areas and Young's moduli.
    node_forces : ndarray of shape (n_node, dimension)
        Finite applied nodal loads.
    prescribed_displacements : ndarray of shape (n_node, dimension)
        Finite prescribed displacements, with ``NaN`` at the free coordinates.
    condition_method : {"exact", "hager-higham-estimate"}
        Method of the condition numbers (see :func:`analyze_truss`).
    warning_stacklevel : int
        Stack level of the conditioning warning, counted from this function, so that the
        warning names the line that called the public entry point.

    Returns
    -------
    TrussResult
        The response and diagnostics described in :func:`analyze_truss`.

    Raises
    ------
    TrussDesignRejectedError, ValueError
        As in :func:`analyze_truss`, for the rejections and range failures of the solve.

    Notes
    -----
    This function does not validate its inputs; the caller has done so. :func:`analyze_truss`
    validates one :class:`TrussModel` and its geometry. The application evaluators validate the
    geometry, loads, supports, areas, and moduli of a whole batch once, and then call this
    function for each design. A per-design model would repeat those checks and copies without
    changing any result.
    """
    positions = prepared.node_positions
    connectivity = prepared.connectivity
    n_node, dimension = positions.shape
    n_dof = n_node * dimension
    with np.errstate(over="ignore"):
        element_stiffness = moduli * areas / prepared.lengths
    if not np.all(np.isfinite(element_stiffness) & (element_stiffness > 0.0)):
        raise ValueError("element stiffness E*A/L is outside the floating-point range")
    projections = np.concatenate((-prepared.directions, prepared.directions), axis=1)
    values = element_stiffness[:, None, None] * projections[:, :, None] * projections[:, None, :]
    stiffness = coo_matrix(
        (values.reshape(-1), (prepared.rows, prepared.columns)), shape=(n_dof, n_dof)
    ).tocsr()
    if np.any(~np.isfinite(stiffness.data)):
        raise ValueError("assembled stiffness is outside the floating-point range")
    compatibility = prepared.compatibility
    prescribed = np.asarray(prescribed_displacements, dtype=np.float64).reshape(-1)
    fixed = ~np.isnan(prescribed)
    free = ~fixed
    force = node_forces.reshape(-1)
    displacement = prescribed.copy()
    condition_estimate = 1.0
    backward_error = 0.0
    supports_match = prepared.fixed_dofs is not None and np.array_equal(prepared.fixed_dofs, fixed)
    if np.any(free):
        if not supports_match:
            _require_rigidity(compatibility[:, free])
        free_rows = stiffness[free]
        free_stiffness = csr_matrix(free_rows[:, free])
        right_hand_side = force[free] - free_rows[:, fixed] @ prescribed[fixed]
        # Step 1: equilibrate. The scaled system is A y = b with A = S^-1 K_ff S^-1,
        # y = S u_f, and b = S^-1 (right-hand side), where S holds sqrt(diag(K_ff)).
        scale = np.sqrt(free_stiffness.diagonal())
        if np.any(~np.isfinite(scale) | (scale <= 0.0)) or np.any(~np.isfinite(right_hand_side)):
            raise ValueError("stiffness equation is outside the floating-point range")
        equilibrated = free_stiffness.multiply(1.0 / scale[:, None]).multiply(1.0 / scale)
        with np.errstate(over="ignore", invalid="ignore"):
            equilibrated_force = right_hand_side / scale
            # Step 2: factor once and solve.
            try:
                solve: Callable[[FloatArray], FloatArray]
                if free_stiffness.shape[0] <= _dense_limit(dimension):
                    dense_factor = cho_factor(equilibrated.toarray(), check_finite=False)

                    def solve_dense(value: FloatArray) -> FloatArray:
                        """Solve scaled vector or matrix right-hand sides with the dense factor.

                        ``value`` has one finite entry per free coordinate in each column.
                        The function returns the solution with the same shape, using the
                        stored factor.
                        """
                        return np.asarray(cho_solve(dense_factor, value, check_finite=False))

                    solve = solve_dense

                else:
                    sparse_factor = splu(
                        equilibrated.tocsc(),
                        permc_spec="MMD_AT_PLUS_A",
                        diag_pivot_thresh=0.0,
                        options={"SymmetricMode": True},
                    )
                    pivots = sparse_factor.U.diagonal()
                    if np.any(~np.isfinite(pivots) | (pivots <= 0.0)) or not np.array_equal(
                        sparse_factor.perm_r, sparse_factor.perm_c
                    ):
                        raise TrussDesignRejectedError(
                            "scaled free stiffness is not positive definite in floating point"
                        )

                    def solve_sparse(value: FloatArray) -> FloatArray:
                        """Solve scaled vector or matrix right-hand sides with the sparse factor.

                        ``value`` has one finite entry per free coordinate in each column.
                        The function returns the solution with the same shape, using the
                        stored factor.
                        """
                        return np.asarray(sparse_factor.solve(value))

                    solve = solve_sparse

            except (RuntimeError, np.linalg.LinAlgError) as error:
                raise TrussDesignRejectedError(
                    "free-degree stiffness is singular; check supports and mechanisms"
                ) from error
            scaled_condition, condition_estimate = _condition_numbers(
                free_stiffness, equilibrated, scale, solve, condition_method
            )
            if not scaled_condition <= _RANK_CONDITION_LIMIT:
                raise TrussDesignRejectedError(
                    "scaled free stiffness is numerically singular; rounding decides the response"
                )
            equilibrated_solution = solve(equilibrated_force)
            # Step 3: one iterative-refinement step with the same factor.
            equilibrated_solution = equilibrated_solution + solve(
                equilibrated_force - equilibrated @ equilibrated_solution
            )
            solved = equilibrated_solution / scale
        if not np.all(np.isfinite(solved)):
            raise ValueError("displacement is not finite")
        # Step 4a: componentwise backward error of the solved stiffness equations.
        backward_error = _backward_error(equilibrated, equilibrated_solution, equilibrated_force)
        if backward_error > _BACKWARD_ERROR_LIMIT:
            raise TrussDesignRejectedError("stiffness solve did not satisfy equilibrium")
        if condition_estimate > _WARNING_CONDITION_LIMIT:
            warnings.warn(_CONDITIONING_WARNING, RuntimeWarning, stacklevel=warning_stacklevel)
        displacement[free] = solved
    reaction = np.zeros(n_dof, dtype=np.float64)
    reaction[fixed] = stiffness[fixed] @ displacement - force[fixed]
    displacement_matrix = displacement.reshape(n_node, dimension)
    relative_displacement = (
        displacement_matrix[connectivity[:, 1]] - displacement_matrix[connectivity[:, 0]]
    )
    extension = np.einsum("ed,ed->e", prepared.directions, relative_displacement)
    axial_force = element_stiffness * extension
    stress = truss_stress(axial_force, areas)
    strain = stress / moduli
    if any(np.any(~np.isfinite(value)) for value in (reaction, axial_force, strain)):
        raise ValueError("truss response is not finite")
    if np.any(free):
        # Step 4b: check equilibrium again with the recovered axial forces, not only the solved
        # system. Scale each equation by the magnitudes of the terms summed to form t and C^T t.
        internal = compatibility.T @ axial_force
        # The geometry stores |C| and, for its own supports, |C_f|.
        free_magnitude = prepared.free_compatibility_magnitude
        if not supports_match or free_magnitude is None:
            free_magnitude = abs(compatibility[:, free])
        with np.errstate(over="ignore"):
            recovery_scale = element_stiffness * (
                prepared.compatibility_magnitude @ np.abs(displacement)
            )
            denominator = free_magnitude.T @ recovery_scale + np.abs(force[free])
        if not np.all(np.isfinite(denominator)):
            raise ValueError("recovered equilibrium force scale is not finite")
        response_error = float(_relative_residual(internal[free] - force[free], denominator))
        backward_error = max(backward_error, response_error)
        if response_error > _BACKWARD_ERROR_LIMIT:
            raise TrussDesignRejectedError("recovered axial forces did not satisfy equilibrium")
    return TrussResult(
        displacement_matrix,
        reaction.reshape(n_node, dimension),
        axial_force,
        strain,
        stress,
        condition_estimate,
        backward_error,
        condition_method,
    )


@dataclass(frozen=True, slots=True)
class _StackedSolution:
    """Hold the equilibrium outcome of designs that share geometry, supports, and loads.

    :func:`_solve_truss_stack` returns this record. Every attribute has one entry per design,
    in the order of the input rows.

    Attributes
    ----------
    displacements : ndarray of shape (n_designs, n_node, dimension)
        Nodal displacements of each design.
    axial_force, stress : ndarray of shape (n_designs, n_element)
        Tension-positive axial forces and stresses of each design.
    rejected : ndarray of bool, shape (n_designs,)
        True where a solve step rejects the design, as
        :class:`TrussDesignRejectedError` does in :func:`_solve_truss`.
    warns : ndarray of bool, shape (n_designs,)
        True where :func:`_solve_truss` would emit the conditioning warning. The warning comes
        before the recovered-equilibrium check, so a design can warn and still be rejected.
    per_design : ndarray of bool, shape (n_designs,)
        True where the stack cannot decide the design: its Cholesky factorization failed, or a
        step gave a value outside the finite range. The caller solves these designs with
        :func:`_solve_truss`, which raises, rejects, or accepts each one exactly as it does
        without the stack. The other attributes have no meaning for these designs.
    """

    displacements: FloatArray
    axial_force: FloatArray
    stress: FloatArray
    rejected: BoolArray
    warns: BoolArray
    per_design: BoolArray


def _solve_truss_stack(
    prepared: TrussGeometry,
    areas: FloatArray,
    moduli: FloatArray,
    node_forces: FloatArray,
    prescribed_displacements: FloatArray,
) -> _StackedSolution | None:
    """Run the four solve steps of :func:`analyze_truss` for many designs in one stack.

    Parameters
    ----------
    prepared : TrussGeometry
        Geometry shared by every design, with ``n_node`` nodes in ``dimension`` coordinates.
    areas, moduli : ndarray of shape (n_designs, n_element)
        Positive finite cross-section areas and Young's moduli, one row per design.
    node_forces : ndarray of shape (n_node, dimension)
        Finite applied nodal loads, shared by every design.
    prescribed_displacements : ndarray of shape (n_node, dimension)
        Finite prescribed displacements, with ``NaN`` at the free coordinates.

    Returns
    -------
    _StackedSolution or None
        The outcome of each design. ``None`` when the supports differ from
        ``prepared.fixed_dofs``, when no coordinate is free, or when the free system is larger
        than the dense limit of :func:`analyze_truss` (100 free coordinates, 250 in three
        dimensions). The caller then solves every design with :func:`_solve_truss`.

    Notes
    -----
    The function stores the free systems of all designs as one three-dimensional array, a
    stack. Each NumPy call then treats every design of the stack. This removes the fixed cost
    of the Python calls and sparse-matrix objects of one solve per design, which dominates
    the solve of a small system. The steps are those of :func:`_solve_truss` with the exact
    condition numbers:

    - Assembly forms ``K_ff = C_f^T diag(k) C_f`` from the dense free columns ``C_f`` of the
      compatibility matrix and the bar stiffness ``k = E A / L``. The right-hand side is
      ``f_f - C_f^T diag(k) C_p u_p``.
    - Step 1 equilibrates each matrix with the square roots of its diagonal.
    - Step 2 factors the stack with Cholesky factorization (LAPACK ``potrf`` through NumPy).
      Triangular solves of the unit columns give every inverse column, so the condition
      numbers are exact up to rounding. A scaled condition number above ``1 / eps`` rejects
      the design.
    - Step 3 applies one step of iterative refinement with the same factor.
    - Step 4 checks the two componentwise backward errors against ``1e-8``. Between the two
      checks it marks the conditioning warning above ``1e12``, where the per-design solver
      emits it.

    The mathematics is that of the per-design solver, but the summation order and the LAPACK
    routines differ. Results therefore agree up to rounding error amplified by the condition
    number of each design, and a design within rounding of a limit (``1 / eps``, ``1e12``, or
    ``1e-8``) can change its status. The support reactions are not returned; their finiteness
    check uses the equivalent form ``C_p^T t - f_p``.

    Some designs go to :func:`_solve_truss` instead (``per_design``), so that every error and
    rejection of that solver keeps its type and message:

    - a design whose bar stiffness exceeds ``max_float / (2 n_element)``, because only the full
      sparse assembly tells whether one of its stiffness entries overflows;
    - a design whose stacked step gives a value outside the finite range;
    - a design whose matrix the Cholesky factorization rejects. One such matrix stops the
      stacked call, so the function halves the stack until it isolates the failing matrices.

    Chunks of designs bound the working arrays to about ``_STACK_ENTRY_LIMIT`` entries each.
    No random numbers are drawn.
    """
    n_node, dimension = prepared.node_positions.shape
    prescribed = prescribed_displacements.reshape(-1)
    fixed = ~np.isnan(prescribed)
    free = ~fixed
    n_free = int(np.sum(free))
    if (
        prepared.fixed_dofs is None
        or not np.array_equal(prepared.fixed_dofs, fixed)
        or n_free == 0
        or n_free > _dense_limit(dimension)
    ):
        return None
    n_designs, n_element = areas.shape
    connectivity = prepared.connectivity
    force = node_forces.reshape(-1)
    free_force = force[free]
    free_compatibility = prepared.compatibility[:, free].toarray()
    free_magnitude = np.abs(free_compatibility)
    fixed_compatibility = prepared.compatibility[:, fixed]
    # The prescribed displacements stretch the bars by the same amount in every design.
    prescribed_extension = fixed_compatibility @ prescribed[fixed]
    stiffness_limit = np.finfo(float).max / (2 * n_element)
    identity = np.eye(n_free)
    displacements = np.empty((n_designs, n_node * dimension))
    axial_force = np.empty((n_designs, n_element))
    stress = np.empty((n_designs, n_element))
    rejected = np.zeros(n_designs, dtype=np.bool_)
    warns = np.zeros(n_designs, dtype=np.bool_)
    per_design = np.zeros(n_designs, dtype=np.bool_)

    def solve(lower: FloatArray, value: FloatArray) -> FloatArray:
        """Solve ``L L^T x = value`` for each design with its lower Cholesky factor ``L``.

        ``lower`` has shape ``(n, n_free, n_free)`` and ``value`` has shape
        ``(n, n_free, n_columns)``. The function returns ``x`` with the shape of ``value``,
        from a forward and a backward triangular solve.
        """
        return np.asarray(np.linalg.solve(np.swapaxes(lower, 1, 2), np.linalg.solve(lower, value)))

    chunk = max(1, _STACK_ENTRY_LIMIT // (n_free * max(n_free, n_element)))
    for start in range(0, n_designs, chunk):
        rows = slice(start, min(start + chunk, n_designs))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            element_stiffness = moduli[rows] * areas[rows] / prepared.lengths
            unusual = ~np.all(
                (element_stiffness > 0.0) & (element_stiffness <= stiffness_limit), axis=1
            )
            # Assembly: C_f^T diag(k) for every design, then K_ff and the right-hand side.
            weighted = free_compatibility.T * element_stiffness[:, None, :]
            free_stiffness = weighted @ free_compatibility
            right_hand_side = free_force - weighted @ prescribed_extension
            # Step 1: equilibrate. A = S^-1 K_ff S^-1 and b = S^-1 (right-hand side).
            scale = np.sqrt(np.diagonal(free_stiffness, axis1=1, axis2=2))
            unusual |= ~np.all(np.isfinite(scale) & (scale > 0.0), axis=1)
            unusual |= ~np.all(np.isfinite(right_hand_side), axis=1)
            inverse_scale = 1.0 / scale
            equilibrated = free_stiffness * inverse_scale[:, :, None] * inverse_scale[:, None, :]
            equilibrated_force = right_hand_side / scale
            # Step 2: factor, then form the exact condition numbers from every inverse column.
            # Identity matrices stand in for the designs already sent to the per-design solver.
            equilibrated[unusual] = identity
            lower, failed = _stacked_cholesky(equilibrated)
            unusual |= failed
            # As in _condition_numbers: A^-1 gives the scaled number, and D^-1 A^-1 D^-1 with
            # D = S / sqrt(max(abs(K))) gives the number of K divided by its largest entry.
            inverse = solve(lower, np.broadcast_to(identity, equilibrated.shape))
            normalization = np.max(np.abs(free_stiffness), axis=(1, 2))
            diagnostic_scale = scale / np.sqrt(normalization)[:, None]
            unscaled_inverse = inverse / diagnostic_scale[:, :, None] / diagnostic_scale[:, None, :]
            scaled_condition = _one_norms(equilibrated) * _one_norms(inverse)
            condition = (_one_norms(free_stiffness) / normalization) * _one_norms(unscaled_inverse)
            unusual |= ~np.all(np.isfinite(inverse), axis=(1, 2)) | ~np.isfinite(condition)
            chunk_rejected = ~(scaled_condition <= _RANK_CONDITION_LIMIT)
            solution = solve(lower, equilibrated_force[:, :, None])[:, :, 0]
            # Step 3: one iterative-refinement step with the same factor.
            residual = equilibrated_force - (equilibrated @ solution[:, :, None])[:, :, 0]
            solution = solution + solve(lower, residual[:, :, None])[:, :, 0]
            solved = solution / scale
            unusual |= ~np.all(np.isfinite(solved), axis=1)
            # Step 4a: componentwise backward error of the solved stiffness equations.
            residual = (equilibrated @ solution[:, :, None])[:, :, 0] - equilibrated_force
            term_magnitude = (np.abs(equilibrated) @ np.abs(solution)[:, :, None])[:, :, 0]
            magnitude = term_magnitude + np.abs(equilibrated_force)
            chunk_rejected |= _relative_residual(residual, magnitude) > _BACKWARD_ERROR_LIMIT
            warns[rows] = ~chunk_rejected & (condition > _WARNING_CONDITION_LIMIT)
            # Responses, computed as in the per-design solver.
            displacement = np.tile(prescribed, (len(solved), 1))
            displacement[:, free] = solved
            nodal = displacement.reshape(-1, n_node, dimension)
            relative = nodal[:, connectivity[:, 1]] - nodal[:, connectivity[:, 0]]
            extension = np.einsum("ed,ned->ne", prepared.directions, relative)
            chunk_axial = element_stiffness * extension
            chunk_stress = chunk_axial / areas[rows]
            strain = chunk_stress / moduli[rows]
            reaction = (fixed_compatibility.T @ chunk_axial.T).T - force[fixed]
            for value in (chunk_axial, chunk_stress, strain, reaction):
                unusual |= ~np.all(np.isfinite(value), axis=1)
            # Step 4b: equilibrium of the recovered axial forces, C_f^T t = f_f.
            internal = chunk_axial @ free_compatibility
            recovery_scale = (
                element_stiffness * (prepared.compatibility_magnitude @ np.abs(displacement).T).T
            )
            denominator = recovery_scale @ free_magnitude + np.abs(free_force)
            unusual |= ~np.all(np.isfinite(denominator), axis=1)
            chunk_rejected |= (
                _relative_residual(internal - free_force, denominator) > _BACKWARD_ERROR_LIMIT
            )
        displacements[rows] = displacement
        axial_force[rows] = chunk_axial
        stress[rows] = chunk_stress
        rejected[rows] = chunk_rejected
        per_design[rows] = unusual
    return _StackedSolution(
        displacements.reshape(n_designs, n_node, dimension),
        axial_force,
        stress,
        rejected,
        warns,
        per_design,
    )


def _stacked_cholesky(matrices: FloatArray) -> tuple[FloatArray, BoolArray]:
    """Factor each symmetric matrix of a stack as ``L L^T`` and mark the matrices that fail.

    Parameters
    ----------
    matrices : ndarray of shape (n, m, m)
        Finite symmetric matrices. Only the lower triangle is read.

    Returns
    -------
    lower : ndarray of shape (n, m, m)
        Lower Cholesky factor of each matrix, or the identity for a failed matrix.
    failed : ndarray of bool, shape (n,)
        True where the factorization finds the matrix not positive definite.

    Notes
    -----
    :func:`numpy.linalg.cholesky` raises for the whole stack when one matrix fails. The
    function then factors each half of the stack again. The recursion isolates ``f`` failing
    matrices in about ``2 f log2(n)`` calls, so a stack with few failures stays cheap.
    """
    try:
        return np.linalg.cholesky(matrices), np.zeros(len(matrices), dtype=np.bool_)
    except np.linalg.LinAlgError:
        if len(matrices) == 1:
            return np.eye(matrices.shape[1])[None], np.ones(1, dtype=np.bool_)
    half = len(matrices) // 2
    first, first_failed = _stacked_cholesky(matrices[:half])
    second, second_failed = _stacked_cholesky(matrices[half:])
    return np.concatenate((first, second)), np.concatenate((first_failed, second_failed))


def _one_norms(matrices: FloatArray) -> FloatArray:
    """Return the one-norm of each matrix of a stack: its largest absolute column sum.

    Parameters
    ----------
    matrices : ndarray of shape (n, m, m)
        Stack of real matrices.

    Returns
    -------
    ndarray of shape (n,)
        One-norm of each matrix, in ``[0, inf]``; a value outside the finite range gives
        ``inf`` or NaN.
    """
    return np.asarray(np.abs(matrices).sum(axis=1).max(axis=1), dtype=np.float64)


def _dense_limit(dimension: int) -> int:
    """Return the largest free-coordinate count that uses the dense Cholesky factorization.

    Parameters
    ----------
    dimension : int
        Positive number of coordinates per node.

    Returns
    -------
    int
        250 in three dimensions, otherwise 100. Larger free systems use sparse factorization.
    """
    return 250 if dimension == 3 else 100


def truss_strain(
    node_positions: ArrayLike,
    node_displacements: ArrayLike,
    connectivity: ArrayLike,
) -> FloatArray:
    """Compute engineering axial strain from undeformed and deformed bar lengths.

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
        Engineering strain ``(deformed_length - undeformed_length) / undeformed_length``.
        Positive values denote tension.

    Raises
    ------
    ValueError
        If coordinate and displacement shapes differ, connectivity is invalid, an undeformed
        element has zero length, or the strain is not finite.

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
    indices = _validate_connectivity(connectivity, positions.shape[0], require_distinct_nodes=False)
    undeformed = positions[indices[:, 1]] - positions[indices[:, 0]]
    undeformed_length = _row_norm(undeformed)
    if np.any(undeformed_length == 0.0):
        raise ValueError("truss elements must have nonzero undeformed length")
    deformed = undeformed + displacements[indices[:, 1]] - displacements[indices[:, 0]]
    strain = (_row_norm(deformed) - undeformed_length) / undeformed_length
    if np.any(~np.isfinite(strain)):
        raise ValueError("geometric strain is not finite")
    return np.asarray(strain, dtype=np.float64)


def truss_stress(axial_force: ArrayLike, cross_section_areas: ArrayLike) -> FloatArray:
    """Compute tensile-positive engineering stress from bar axial forces.

    Parameters
    ----------
    axial_force : array_like of shape (n_elements,)
        Finite axial force of each bar, such as :attr:`TrussResult.axial_force`. Positive
        values are tension; negative values are compression.
    cross_section_areas : float or array_like of shape (n_elements,)
        Positive finite undeformed areas. A scalar repeats for every element.

    Returns
    -------
    ndarray of shape (n_elements,)
        Axial stress ``axial_force / cross_section_areas`` in force-per-area units. Positive
        values are tension; negative values are compression.

    Raises
    ------
    ValueError
        If the forces are not a finite vector, areas are invalid, or the stress is not finite.

    Notes
    -----
    Engineering stress divides the force by the undeformed area. It ignores the change of
    area under load, which is consistent with the small-displacement model.
    """
    force = as_vector(axial_force, name="axial_force")
    area = _element_values(cross_section_areas, force.shape[0], "cross_section_areas")
    with np.errstate(over="ignore"):
        stress = force / area
    if not np.all(np.isfinite(stress)):
        raise ValueError("stress is not finite")
    return np.asarray(stress, dtype=np.float64)


def _row_norm(value: FloatArray) -> FloatArray:
    """Return the Euclidean length of each row of a coordinate-difference matrix.

    Parameters
    ----------
    value : ndarray of shape (n_rows, dimension)
        Real coordinate differences, one vector per row.

    Returns
    -------
    ndarray of shape (n_rows,)
        Nonnegative lengths ``sqrt(sum(value**2, axis=1))``. A length beyond the
        floating-point range is ``inf``; the callers reject it.

    Notes
    -----
    ``numpy.hypot`` returns ``sqrt(a**2 + b**2)`` without forming the squares. The reduction
    applies it along each row, so coordinates near the floating-point limits do not overflow
    or underflow before the length is formed.
    """
    return np.asarray(np.hypot.reduce(value, axis=1), dtype=np.float64)


def _compatibility(directions: FloatArray, element_dofs: IntArray, n_dof: int) -> csr_matrix:
    """Return the sparse matrix that maps nodal displacements to first-order bar extensions.

    A degree of freedom (DOF) is one nodal displacement coordinate. The first-order extension
    of a bar is its change of length to first order in the displacements, which is the
    small-displacement approximation.

    Parameters
    ----------
    directions : ndarray of shape (n_elements, dimension)
        Unit direction ``d_e`` of each element, from its start node to its end node.
    element_dofs : ndarray of int, shape (n_elements, 2 * dimension)
        Global DOF indices of each element: the start-node coordinates, then the end-node
        coordinates.
    n_dof : int
        Total number of DOFs, ``n_nodes * dimension``.

    Returns
    -------
    csr_matrix of shape (n_elements, n_dof)
        Compatibility matrix ``C``. Row ``e`` holds ``-d_e`` at the start-node coordinates and
        ``d_e`` at the end-node coordinates, so ``(C u)[e] = d_e . (u_end - u_start)`` is the
        first-order extension of element ``e``.
    """
    projections = np.concatenate((-directions, directions), axis=1)
    return coo_matrix(
        (
            projections.reshape(-1),
            (np.repeat(np.arange(len(directions)), projections.shape[1]), element_dofs.reshape(-1)),
        ),
        shape=(len(directions), n_dof),
    ).tocsr()


def _read_only_sparse(matrix: csr_matrix) -> csr_matrix:
    """Mark the data and index arrays of a sparse matrix read-only and return the matrix.

    Parameters
    ----------
    matrix : csr_matrix
        Matrix that a record stores as derived data.

    Returns
    -------
    csr_matrix
        The same matrix. A write into its stored entries or indices raises ``ValueError``.

    Notes
    -----
    The record copying of :class:`~designoptpy.core.arrays.ImmutableArrayRecord` protects
    NumPy arrays but not SciPy sparse objects. Read-only buffers give the derived sparse fields
    the same protection. Operations that build new matrices, such as slicing, products, and
    ``abs``, still work.
    """
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)
    return matrix


def _require_rigidity(compatibility: csr_matrix) -> None:
    """Reject free motion that gives no bar extension.

    Parameters
    ----------
    compatibility : csr_matrix of shape (n_elements, n_free_coordinates)
        Map from free displacement coordinates to first-order axial extensions.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    TrussDesignRejectedError
        If free coordinate directions are dependent or unresolved at numerical precision.

    Notes
    -----
    A free displacement pattern with zero bar extension is a mechanism. Full column rank means
    no such nonzero motion exists. Connected components of the sparse structure isolate
    independent supported subsystems, and each block is checked on its own. Two free
    coordinates share a block when one bar extension depends on both, directly or through a
    chain of such bars. A connected truss usually forms one large block, but bars with
    axis-aligned directions can split it. Each block's columns are divided by their lengths
    (column equilibration) and factored by QR with column pivoting. QR writes a matrix as an
    orthogonal factor ``Q`` times an upper triangular factor ``R``. Column pivoting moves the
    most independent remaining column forward at each step, so the diagonal of ``R`` reveals
    the numerical rank. A diagonal entry of R at or below ``eps * max(block.shape)`` reveals a
    dependent column. Here ``eps`` is the double-precision machine epsilon, the gap between
    one and the next larger floating-point number (about 2.2e-16).

    Only ``R`` is computed (``mode="r"``). The rank certificate needs no ``Q``, and skipping it
    removes most of the work. The factorization is dense: for a block with ``m`` bars and ``n``
    free coordinates it costs ``O(m n**2)`` operations and ``O(m n)`` memory. This cost
    dominates the analysis of trusses with many hundreds of nodes.
    """
    number_free = compatibility.shape[1]
    column_scale = np.sqrt(np.asarray(compatibility.power(2).sum(axis=0)).reshape(-1))
    if compatibility.shape[0] < number_free or np.any(column_scale == 0.0):
        raise TrussDesignRejectedError("free-degree stiffness is singular; truss has a mechanism")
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
        normalized = block.multiply(1.0 / column_scale[indices])
        triangular, _ = qr(normalized.toarray(), mode="r", pivoting=True)
        if np.any(np.abs(np.diag(triangular)) <= np.finfo(float).eps * max(normalized.shape)):
            raise TrussDesignRejectedError(
                "free-degree stiffness is singular; truss has an unresolved mechanism"
            )


def _condition_numbers(
    free_stiffness: csr_matrix,
    equilibrated: csr_matrix,
    scale: FloatArray,
    solve: Callable[[FloatArray], FloatArray],
    method: ConditionMethod,
) -> tuple[float, float]:
    """Return one-norm condition numbers before and after equilibration.

    Parameters
    ----------
    free_stiffness : csr_matrix of shape (n_free, n_free)
        Positive definite free-coordinate stiffness matrix ``K``.
    equilibrated : csr_matrix of shape (n_free, n_free)
        Equilibrated matrix ``A = S^-1 K S^-1`` that the caller factored.
    scale : ndarray of shape (n_free,)
        Positive diagonal scale ``S = sqrt(diag(K))``.
    solve : callable
        Solve ``A X = B`` for vector or matrix right-hand sides. The caller supplies its
        existing factorization.
    method : {"exact", "hager-higham-estimate"}
        ``"exact"`` solves every unit column. ``"hager-higham-estimate"`` gives lower bounds
        from at most 10 solves per condition number (see :func:`_estimate_one_norm`).

    Returns
    -------
    tuple of float
        One-norm condition numbers of ``A`` and ``K``, in that order. With ``"exact"`` they are
        exact up to rounding; with the estimate they are lower bounds. A value outside the
        finite floating-point range gives infinity.

    Notes
    -----
    The one-norm is the largest absolute column sum. Solving every unit column gives that norm
    for the inverse exactly. Blocks of at most 64 columns bound storage without changing the
    answer. For the unscaled diagnostic, the function divides ``K`` by its largest entry
    magnitude first. Uniform scaling preserves condition number and prevents uniform
    engineering-unit changes from overflowing an inverse that is otherwise well conditioned.
    The inverse is ``D^-1 A^-1 D^-1``, where ``D = S / sqrt(max(abs(K)))``. Both inverses are
    symmetric, as the estimate requires. No random draws occur.
    """
    normalization = float(np.max(np.abs(free_stiffness.data)))
    diagnostic_scale = scale / np.sqrt(normalization)
    scaled_norm = float(abs(equilibrated).sum(axis=0).max())
    matrix_norm = float(abs(free_stiffness).sum(axis=0).max() / normalization)
    dimension = free_stiffness.shape[0]
    if method == "hager-higham-estimate":

        def apply_inverse(vector: FloatArray) -> FloatArray:
            """Apply ``D^-1 A^-1 D^-1`` to one vector: divide, solve, and divide again.

            ``vector`` has one finite entry per free coordinate. The function returns the
            image with the same shape; an out-of-range entry is infinite or NaN.
            """
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                return np.asarray(solve(vector / diagnostic_scale) / diagnostic_scale)

        return (
            scaled_norm * _estimate_one_norm(solve, dimension),
            matrix_norm * _estimate_one_norm(apply_inverse, dimension),
        )
    scaled_inverse_norm = 0.0
    inverse_norm = 0.0
    for first in range(0, dimension, 64):
        columns = np.arange(first, min(first + 64, dimension))
        unit_columns = np.zeros((dimension, len(columns)))
        unit_columns[columns, np.arange(len(columns))] = 1.0
        inverse_columns = solve(unit_columns)
        if np.any(~np.isfinite(inverse_columns)):
            return np.inf, np.inf
        scaled_inverse_norm = max(
            scaled_inverse_norm, float(np.max(np.sum(np.abs(inverse_columns), axis=0)))
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            inverse_columns = (
                inverse_columns / diagnostic_scale[:, None] / diagnostic_scale[columns][None, :]
            )
            inverse_norm = max(inverse_norm, float(np.max(np.sum(np.abs(inverse_columns), axis=0))))
    return scaled_norm * scaled_inverse_norm, matrix_norm * inverse_norm


def _estimate_one_norm(apply: Callable[[FloatArray], FloatArray], dimension: int) -> float:
    """Estimate the one-norm of a symmetric operator ``B`` from a few products ``B x``.

    Parameters
    ----------
    apply : callable
        Return ``B x`` for one vector ``x`` of shape ``(dimension,)``. ``B`` must be symmetric.
    dimension : int
        Positive number of rows and columns of ``B``.

    Returns
    -------
    float
        Lower bound of ``norm_1(B)`` in ``[0, inf]``, up to rounding. A product that is not
        finite gives infinity. The function calls ``apply`` at most 10 times.

    Notes
    -----
    The iteration starts from the uniform vector ``x = (1/n, ..., 1/n)``. In each step it
    computes ``y = B x``, keeps the largest ``norm_1(y)``, and computes the gradient
    ``z = B^T sign(y)``. When no entry of ``z`` exceeds ``z^T x`` in magnitude, the iteration
    stops. Otherwise ``x`` becomes the unit vector of the largest ``|z_j|``. A repeated sign
    vector, an estimate that does not grow, or the limit of five steps also stops it. A last
    product with the alternating vector ``x_i = (-1)^i (1 + i / (n - 1))`` gives the candidate
    ``2 norm_1(B x) / (3 n)``.

    Theory: ``norm_1(B)`` is the largest value of the convex function ``norm_1(B x)`` on the
    unit ball of the one-norm. The vertices of this ball are the signed unit vectors. The
    gradient test is the condition of a local maximum, so the iteration climbs from vertex to
    vertex. This is Hager's method (Hager, 1984). Every candidate equals
    ``norm_1(B x) / norm_1(x)`` for some ``x``, so each is a lower bound. Higham's safeguards
    (the sign test, the step limit, and the alternating vector; Higham, 1988) bound the work
    and catch matrices on which the climb stops early. LAPACK ``xLACN2`` uses the same method.
    The estimate is often exact. It can be low by a large factor only for special matrices.
    ``B`` is symmetric, so ``B^T sign(y)`` needs one product with ``B``.
    """
    x = np.full(dimension, 1.0 / dimension)
    estimate = 0.0
    previous_signs: FloatArray | None = None
    for iteration in range(5):
        image = apply(x)
        if np.any(~np.isfinite(image)):
            return np.inf
        value = float(np.sum(np.abs(image)))
        signs = np.where(image >= 0.0, 1.0, -1.0)
        # A repeated sign vector gives the same gradient again. A value that does not grow
        # means that rounding makes the climb cycle. Both end the iteration.
        stalled = (previous_signs is not None and np.array_equal(signs, previous_signs)) or (
            iteration > 0 and value <= estimate
        )
        estimate = max(estimate, value)
        if stalled or dimension == 1 or iteration == 4:
            break
        gradient = apply(signs)
        if np.any(~np.isfinite(gradient)):
            return np.inf
        column = int(np.argmax(np.abs(gradient)))
        # Hager's test: no vertex of the unit ball increases norm_1(B x) from here.
        if abs(gradient[column]) <= float(gradient @ x):
            break
        x = np.zeros(dimension)
        x[column] = 1.0
        previous_signs = signs
    if dimension > 1:
        index = np.arange(dimension)
        alternating = np.where(index % 2 == 0, 1.0, -1.0) * (1.0 + index / (dimension - 1))
        image = apply(alternating)
        if np.any(~np.isfinite(image)):
            return np.inf
        estimate = max(estimate, 2.0 * float(np.sum(np.abs(image))) / (3 * dimension))
    return estimate


def _validate_condition_method(condition_method: str) -> ConditionMethod:
    """Return the canonical condition method that ``condition_method`` names.

    Parameters
    ----------
    condition_method : str
        Requested method; one of :data:`CONDITION_METHODS`.

    Returns
    -------
    ConditionMethod
        The canonical method. Names follow the choice-name rule of
        :mod:`designoptpy.core.choices`.

    Raises
    ------
    ValueError
        If the value is not ``"exact"`` or ``"hager-higham-estimate"``.
    """
    return parse_choice(condition_method, CONDITION_METHODS, name="condition_method")


def _relative_residual(residual: FloatArray, denominator: FloatArray) -> FloatArray:
    """Return the largest residual divided by its own equation's force scale, per system.

    Parameters
    ----------
    residual : ndarray of shape (..., n_equations)
        Force mismatch of each equilibrium equation. The last axis holds the equations of one
        system; leading axes, if any, hold separate systems, such as the designs of a stack.
    denominator : ndarray of shape (..., n_equations)
        Nonnegative force scale of each equation. The caller passes the sum of the magnitudes
        of the terms that form the equation, which bounds the rounding error of that equation.

    Returns
    -------
    ndarray of shape (...)
        Largest dimensionless ratio ``|residual| / denominator`` of each system, in
        ``[0, inf]``. A one-dimensional input gives a zero-dimensional array. A zero scale
        with a nonzero residual gives infinity; a zero residual and scale gives zero. A value
        that is not finite in either input gives infinity for its system.

    Notes
    -----
    Each equation uses its own scale, so large forces cannot hide small-force errors. With
    the term magnitudes as the scale, the ratio is a componentwise backward error: the
    smallest relative change of those terms that makes the equation exact. A correct
    floating-point evaluation gives a ratio near the unit roundoff, about ``1e-16``.
    """
    finite = np.isfinite(residual) & np.isfinite(denominator)
    ratios = np.full(residual.shape, np.inf)
    np.divide(np.abs(residual), denominator, out=ratios, where=finite & (denominator != 0.0))
    ratios[finite & (denominator == 0.0) & (residual == 0.0)] = 0.0
    return np.asarray(np.max(ratios, axis=-1, initial=0.0), dtype=np.float64)


def _backward_error(matrix: csr_matrix, solution: FloatArray, right_hand_side: FloatArray) -> float:
    """Measure componentwise backward error ``|A x - b| / (|A| |x| + |b|)``.

    Parameters
    ----------
    matrix : csr_matrix of shape (n, n)
        System matrix ``A``.
    solution, right_hand_side : ndarray of shape (n,)
        Computed solution ``x`` and right-hand side ``b``.

    Returns
    -------
    float
        Largest equation ratio in ``[0, inf]`` (see :func:`_relative_residual`).

    Notes
    -----
    The scale of each equation is its own participating force magnitude. The measure
    therefore does not change with engineering units or with diagonal equilibration of the
    equations.
    """
    return float(
        _relative_residual(
            matrix @ solution - right_hand_side,
            abs(matrix) @ np.abs(solution) + np.abs(right_hand_side),
        )
    )


def _element_values(value: ArrayLike, count: int, name: str) -> FloatArray:
    """Repeat a scalar or validate one positive finite property value per element.

    Parameters
    ----------
    value : float or array_like
        Scalar, or one value per element in any shape with ``count`` entries.
    count : int
        Nonnegative number of elements.
    name : str
        Argument name used in the error message.

    Returns
    -------
    ndarray of shape (count,)
        Positive finite values, one per element. A scalar repeats ``count`` times. With
        ``count = 0`` the result is empty and a scalar ``value`` is not checked.

    Raises
    ------
    ValueError
        If the entry count is neither one nor ``count``, or a value is complex, not finite,
        or not positive.
    """
    array = as_float_array(value, name=name).reshape(-1)
    if array.size == 1:
        array = np.full(count, array[0])
    if array.size != count or np.any(~np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must contain one positive finite value per element")
    return array


def _validate_connectivity(
    connectivity: ArrayLike,
    node_count: int,
    *,
    require_distinct_nodes: bool,
) -> IntArray:
    """Return validated integer node pairs that start at index zero.

    Parameters
    ----------
    connectivity : array_like of shape (n_elements, 2)
        Start and end node index of each element. Index zero is the first node.
    node_count : int
        Number of nodes. Valid indices are ``0`` through ``node_count - 1``.
    require_distinct_nodes : bool
        If True, reject an element whose two ends are the same node.

    Returns
    -------
    ndarray of int64, shape (n_elements, 2)
        Validated node indices. ``n_elements`` can be zero.

    Raises
    ------
    ValueError
        If the array is not ``n_elements``-by-2, or holds a value that is not a finite whole
        number. Also if it holds an index outside the node range, or connects a node to
        itself when distinct nodes are required.

    Notes
    -----
    The function checks finiteness, integer values, and node-index bounds before integer
    conversion, so a fractional index is rejected instead of truncated.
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
    indices = raw.astype(np.int64)
    if require_distinct_nodes and np.any(indices[:, 0] == indices[:, 1]):
        raise ValueError("an element must connect two distinct nodes")
    return indices
