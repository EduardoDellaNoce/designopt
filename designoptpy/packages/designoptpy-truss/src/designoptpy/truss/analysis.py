# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Linear static analysis of pin-jointed trusses with the direct-stiffness method.

A truss joins straight bars at pin joints. A pin joint allows rotation, so each bar carries
only an axial force and has no bending stiffness. A degree of freedom (DOF) is one nodal
displacement coordinate. A support prescribes the value of a DOF; the other DOFs are free.
The model assumes small displacements and linear elasticity: Young's modulus ``E`` converts
infinitesimal axial strain to stress. Nodes can have any positive number of coordinates.
Coordinates, forces, areas, and Young's moduli must use one consistent unit system.

Direct-stiffness method
-----------------------
The direct-stiffness method assembles the force-displacement relation of each bar into one
stiffness matrix ``K`` of the whole structure. A bar from node ``i`` to node ``j`` has the
length ``L``, the unit direction ``d``, and the axial stiffness ``k = E A / L``. Its element
matrix is ``k [-d, d]^T [-d, d]`` over the coordinates of its two nodes. Sparse storage keeps
only the nonzero entries of ``K``. With the free DOFs ``f`` and the prescribed DOFs ``p``, the
solver solves ``K_ff u_f = f_f - K_fp u_p`` for the free displacements. The reactions are
``K_pf u_f + K_pp u_p - f_p``. The axial force of the bar is ``t = k d . (u_j - u_i)``;
positive ``t`` is tension.

The compatibility matrix ``C`` maps nodal displacements to first-order bar extensions, so
``t = k (C u)`` and the internal nodal forces are ``C^T t``. A mechanism is a free motion with
no first-order bar extension. No mechanism exists exactly when the free columns ``C_f`` have
full column rank. The solver tests this rank with QR factorization with column pivoting. QR
writes a matrix as an orthogonal factor ``Q`` times an upper triangular factor ``R``. Column
pivoting moves the most independent remaining column forward at each step, so the diagonal of
``R`` reveals the numerical rank.

:attr:`TrussResult.strain` is the constitutive strain ``stress / E`` of this linear model.
:func:`truss_strain` gives the geometric strain from the deformed lengths. The two differ for
large transverse motion.

Verified solve
--------------
The solve has four steps, so that a returned response satisfies equilibrium to a known
accuracy:

1. Equilibration. The solver scales the free equations and unknowns by
   ``S = sqrt(diag(K_ff))``. The scaled matrix ``A = S^-1 K_ff S^-1`` has a unit diagonal.
   This removes the stiffness contrasts that come only from coordinate scales.
2. Factorization. Small systems use dense Cholesky factorization. Larger systems use sparse LU
   (lower-upper) factorization with a symmetric ordering and no pivot exchanges. Positive
   pivots certify that ``A`` is positive definite.
3. Iterative refinement. One step computes the residual ``r = b - A y`` and adds the
   correction ``A^-1 r`` with the same factor. After a normwise stable solve, a single
   equation can keep a relative error well above rounding level. One refinement step in
   working precision improves componentwise backward stability when ``A`` is not too
   ill-conditioned (Skeel, 1980). It costs one matrix-vector product and one solve.
4. Equilibrium checks. The solver checks two componentwise backward errors: of the solved
   equations ``A y = b``, and of the recovered axial forces, ``C_f^T t = f_f``.

The residual of an equation is its force mismatch. The componentwise backward error of the
equation is the magnitude of its residual divided by the sum of the magnitudes of the terms
that form it. This ratio is the smallest relative change of those terms that makes the
equation exact. It does not change with the units or with diagonal equilibration. For
``A y = b`` the terms are ``|A| |y|`` and ``|b|``. For the recovered forces they are
``|C_f|^T (k (|C| |u|))`` and ``|f_f|``, the bar forces before cancellation. The scale ``|t|``
alone is not sufficient: in a zero-force bar the terms of ``t`` cancel, and the rounding
error of a correct solve would look large. Each equation uses its own scale, so large forces
cannot hide the errors of small forces.

Conditioning
------------
The condition number of a matrix ``M`` is ``norm(M) norm(M^-1)`` in the one-norm, the
largest absolute column sum. It measures how much a small input change can change the
solution. The solver computes it twice:

- The scaled condition number of ``A`` decides a second rank test, on ``A`` itself. Near
  ``1 / eps``, rounding can decide the displacements despite a small residual. Here ``eps``
  is the gap between one and the next larger double-precision number. Equilibration removes
  the contrasts of coordinate scales, so orthogonal bars with very different moduli can still
  pass.
- The condition number of ``K_ff`` is the reported diagnostic. A high value describes
  sensitivity. It does not by itself show a large equilibrium residual.

The exact method solves for every column of the inverse. Hager's method with Higham's
refinements (Hager, 1984; Higham, 1988), the method of LAPACK ``xLACN2``, estimates the norm
of the inverse ``B`` from a few products ``B x`` instead. ``norm_1(B)`` is the largest value
of the convex function ``norm_1(B x)`` on the unit ball of the one-norm. The vertices of this
ball are the signed unit vectors. The method climbs from vertex to vertex with a gradient
test. Higham's safeguards bound the work and catch matrices on which the climb stops early.
Every candidate equals ``norm_1(B x) / norm_1(x)`` for some ``x``, so the estimate is a lower
bound. It is often exact. It can be low by a large factor only for special matrices. Neither
method draws random numbers.

Supported input domain: ordinary engineering magnitudes in double precision. The formulas are
written in their plain form. A response that is not finite raises ValueError that names the
quantity.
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

The ``condition_method`` parameter of :func:`analyze_truss` describes both methods and their
tradeoff.
"""

CONDITION_METHODS: tuple[ConditionMethod, ...] = ("exact", "hager-higham-estimate")
"""Accepted values of the ``condition_method`` option, the default first."""

# Limits of the equilibrium solve, shared by the per-design solver and the stacked solver.
_RANK_CONDITION_LIMIT = 1.0 / np.finfo(float).eps
"""Largest accepted scaled condition number; a larger value rejects the design."""
_WARNING_CONDITION_LIMIT = 1e12
"""Condition number of ``K_ff`` above which an accepted solve emits the conditioning warning."""
_BACKWARD_ERROR_LIMIT = 1e-8
"""Largest accepted componentwise backward error of the two equilibrium checks."""
_CONDITIONING_WARNING = "truss conditioning: verified equilibrium has high stiffness sensitivity"
"""Message of the RuntimeWarning for a condition number above the warning limit."""
_UNAVAILABLE_CONDITION_WARNING = (
    "truss conditioning: verified equilibrium, but the stiffness condition number leaves the "
    "float64 range and is unavailable"
)
"""Message of the RuntimeWarning for a condition number that is not finite."""
_STACK_ENTRY_LIMIT = 2**20
"""Largest number of entries of one working array of the stacked solver (8 MiB of floats)."""


class TrussDesignRejectedError(ValueError):
    """Report a truss design that has no usable equilibrium response.

    A zero-length element, a mechanism, or an equilibrium that the verified solve cannot
    resolve raises this error. Application evaluators reject that design and continue with the
    other rows. Malformed inputs and responses that are not finite raise a plain ValueError
    instead, because they are caller errors, not design properties.
    """


@dataclass(frozen=True, slots=True, eq=False)
class TrussModel(ImmutableArrayRecord):
    """Truss geometry, bar properties, loads, and supports, validated as read-only arrays.

    Parameters
    ----------
    node_positions : array-like, shape (n_node, dimension)
        Finite undeformed Cartesian coordinates, with at least one node and one dimension.
    connectivity : array-like of int, shape (n_element, 2)
        Start and end node index of each bar; index zero is the first node. The two ends of
        a bar must differ.
    cross_section_areas, young_moduli : float or array-like, shape (n_element,)
        Positive finite bar properties. A scalar repeats for every element.
    node_forces : array-like, shape (n_node, dimension)
        Finite applied nodal loads.
    prescribed_displacements : array-like, shape (n_node, dimension)
        Supports, one entry per degree of freedom (DOF; see the module docstring). A Boolean
        array fixes each True DOF at zero; the record stores it as ``0.0`` there and ``NaN``
        at the free DOFs. A numeric array prescribes each finite value and marks a free DOF
        with ``NaN``.

    Raises
    ------
    ValueError
        If a shape or domain above is violated, including an infinite prescribed displacement.
    """

    node_positions: FloatArray
    connectivity: IntArray
    cross_section_areas: FloatArray
    young_moduli: FloatArray
    node_forces: FloatArray
    prescribed_displacements: FloatArray | BoolArray

    def __post_init__(self) -> None:
        """Validate the fields and store them in the one numeric form that the solver reads."""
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
    """Equilibrium response and diagnostics of :func:`analyze_truss`.

    Attributes
    ----------
    displacements : ndarray, shape (n_node, dimension)
        Nodal displacements.
    reactions : ndarray, shape (n_node, dimension)
        Support reactions; zero at the free degrees of freedom (DOFs).
    axial_force : ndarray, shape (n_element,)
        Axial force of each bar. Positive values are tension and negative values are
        compression. The compressive force of a bar is ``max(-axial_force, 0)``.
    strain : ndarray, shape (n_element,)
        Infinitesimal axial strain ``stress / young_moduli``. :func:`truss_strain` gives the
        geometric strain (see the module docstring).
    stress : ndarray, shape (n_element,)
        Axial stress ``axial_force / cross_section_areas``; positive values are tension.
    condition_number : float or None, default=1.0
        One-norm condition number of the free stiffness ``K_ff`` (see the module docstring).
        With ``condition_method="exact"`` it is exact up to rounding; with
        ``"hager-higham-estimate"`` it is a lower bound. It is 1.0 when no coordinate is
        free. A value above ``1e12`` emits a RuntimeWarning. None means unavailable: the
        computed value left the finite float64 range. The design is still accepted when the
        separate scaled rank test and the equilibrium checks pass, and a RuntimeWarning
        states that the value is unavailable.
    equilibrium_backward_error : float, default=0.0
        Largest componentwise backward error of the two equilibrium checks (see the module
        docstring). An accepted response has at most ``1e-8``. It is 0.0 when no coordinate
        is free.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        Method that computed ``condition_number`` and the scaled condition number of the
        rank test.
    """

    displacements: FloatArray
    reactions: FloatArray
    axial_force: FloatArray
    strain: FloatArray
    stress: FloatArray
    condition_number: float | None = 1.0
    equilibrium_backward_error: float = 0.0
    condition_method: ConditionMethod = "exact"


@dataclass(frozen=True, slots=True, eq=False)
class TrussGeometry(ImmutableArrayRecord):
    """Geometry data and rigidity check, prepared once for repeated solves.

    Reuse saves the preparation, the rigidity check, and the compatibility assembly for
    designs that share coordinates and supports. Each solve still rebuilds the material
    stiffness and its factorization.

    Parameters
    ----------
    node_positions : array-like, shape (n_node, dimension)
        Finite, nonempty undeformed coordinates.
    connectivity : array-like of int, shape (n_element, 2)
        Start and end node index of each bar, from zero. The two ends of a bar must differ.
    fixed_dofs : array-like of bool, shape (n_node * dimension,), or None, default=None
        Support mask, flattened node by node. A mask runs the rigidity check here, and a
        solve reuses it only when its supports equal the mask. None skips the check here;
        each solve then runs it.

    Attributes
    ----------
    lengths : ndarray, shape (n_element,)
        Bar lengths.
    directions : ndarray, shape (n_element, dimension)
        Unit direction of each bar, from its start node to its end node.
    element_dofs : ndarray of int, shape (n_element, 2 * dimension)
        Global DOF indices of each bar: the start-node coordinates, then the end-node
        coordinates.
    rows, columns : ndarray of int, shape (n_element * (2 * dimension)**2,)
        Sparse assembly indices of the element stiffness entries.
    compatibility : csr_matrix, shape (n_element, n_node * dimension)
        Compatibility matrix ``C`` (see the module docstring).
    compatibility_magnitude : csr_matrix, shape (n_element, n_node * dimension)
        Entrywise absolute value ``|C|``. It scales the recovered-force equilibrium check.
    free_compatibility_magnitude : csr_matrix or None
        ``|C_f|``, the free columns of ``|C|`` for ``fixed_dofs``. None without a mask or
        without free coordinates.

    Raises
    ------
    TrussDesignRejectedError
        If a bar length is not resolved by the double precision of its endpoint coordinates,
        or the supports of ``fixed_dofs`` leave a mechanism.
    ValueError
        If the coordinates, the connectivity, or the mask are invalid, or a length is not
        finite.

    Notes
    -----
    The derived fields are read-only, including the data and index arrays of the sparse
    matrices. The three sparse matrices are excluded from record comparison, because the
    source fields determine them. A pickled geometry stores only the source fields and
    rebuilds the derived fields on load.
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
        """Validate the source fields and derive the read-only fields."""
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
        """Pickle the geometry by its source fields, for every protocol.

        Loading calls the constructor, so the derived fields are rebuilt read-only and
        consistent with the sources.

        Parameters
        ----------
        protocol : int
            Pickle protocol version.

        Returns
        -------
        tuple
            ``(_rebuild_record, (TrussGeometry, source_fields))``, where ``source_fields``
            holds the ``(name, value)`` pairs of ``node_positions``, ``connectivity``, and
            ``fixed_dofs``.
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
    """Rebuild a pickled record by calling its constructor with ``values`` as keywords."""
    return record_type(**dict(values))


def prepare_truss_geometry(model: TrussModel) -> TrussGeometry:
    """Prepare the geometry and the rigidity check of a model for reuse.

    Parameters
    ----------
    model : TrussModel
        Source of the coordinates, the connectivity, and the supports. Its bar properties
        and loads do not affect the result.

    Returns
    -------
    TrussGeometry
        Geometry with ``fixed_dofs`` from the supports of ``model``. Pass it to
        :func:`analyze_truss` for models with the same coordinates and connectivity; the
        rigidity check is reused when the supports also match.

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
    """Solve a pin-jointed truss with the verified direct-stiffness solve.

    The solve runs the four steps of the module docstring. A design that a step rejects
    raises :class:`TrussDesignRejectedError`. An accepted response satisfies both equilibrium
    checks, and the result reports its diagnostics.

    Parameters
    ----------
    model : TrussModel
        Coordinates, connectivity, bar properties, loads, and supports.
    geometry : TrussGeometry or None, default=None
        Prepared geometry from :func:`prepare_truss_geometry`. Its coordinates and
        connectivity must equal those of ``model``. None prepares the geometry in this call.
    condition_method : {"exact", "hager-higham-estimate"}, default="exact"
        Method of the two condition numbers (see the module docstring). ``"exact"`` needs one
        solve per free coordinate. ``"hager-higham-estimate"`` needs at most 10 solves per
        condition number and gives lower bounds. Tradeoff: the estimate is faster on large
        trusses, but near the ``1 / eps`` rejection limit and the ``1e12`` warning limit it
        can accept a design that the exact method rejects, or omit a warning. In one
        measurement on braced lattices with prepared geometry, the estimate made one analysis
        about 9 times faster at 580 free coordinates and about 23 times faster at 1416. With
        few free coordinates it is not faster, because the exact method then needs one block
        solve.

    Returns
    -------
    TrussResult
        Response and diagnostics, with ``condition_method`` recorded.

    Raises
    ------
    TrussDesignRejectedError
        If an element is numerically zero length, the supports leave a mechanism, the
        factorization finds the scaled stiffness not positive definite, the scaled condition
        number exceeds ``1 / eps``, or a backward error exceeds ``1e-8``.
    ValueError
        If ``geometry`` does not match ``model``, ``condition_method`` is not a method name,
        or a stiffness or response value is not finite.

    Notes
    -----
    Up to 100 free coordinates (250 in three dimensions), the solve uses dense Cholesky
    factorization; larger systems use sparse LU factorization. Sparse global assembly bounds
    memory even when many prescribed coordinates surround a small free system. The exact
    condition numbers solve blocks of at most 64 unit columns, so the inverse storage stays
    below ``64 * n_free`` entries. Their cost dominates the analysis of a large truss with
    prepared geometry.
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
    """Run the four solve steps (see the module docstring) on arrays the caller validated.

    The function does not validate its inputs, so a caller that validates a whole batch once
    avoids repeating the checks and copies of a :class:`TrussModel` per design.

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
        Method of the condition numbers.
    warning_stacklevel : int
        Stack level of the conditioning warning, counted from this function, so that the
        warning names the line that called the public entry point.

    Returns
    -------
    TrussResult
        Response and diagnostics.

    Raises
    ------
    TrussDesignRejectedError, ValueError
        As in :func:`analyze_truss`.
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
                        """Solve ``A x = value`` with the dense factor."""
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
                        """Solve ``A x = value`` with the sparse factor."""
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
        if not np.isfinite(condition_estimate):
            warnings.warn(
                _UNAVAILABLE_CONDITION_WARNING, RuntimeWarning, stacklevel=warning_stacklevel
            )
        elif condition_estimate > _WARNING_CONDITION_LIMIT:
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
        float(condition_estimate) if np.isfinite(condition_estimate) else None,
        backward_error,
        condition_method,
    )


@dataclass(frozen=True, slots=True)
class _StackedSolution:
    """Equilibrium outcome of :func:`_solve_truss_stack`, one entry per design in row order.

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
    """Run the four solve steps (see the module docstring) for many designs in one stack.

    The designs share geometry, supports, and loads; only the bar stiffness changes. The
    function stores their free systems as one three-dimensional array, a stack, so that each
    NumPy call treats every design. This removes the fixed cost of the Python calls and
    sparse-matrix objects of one solve per design, which dominates the solve of a small system.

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
        The outcome of each design. None when the supports differ from
        ``prepared.fixed_dofs``, when no coordinate is free, or when the free system is larger
        than the dense limit (:func:`_dense_limit`). The caller then solves every design with
        :func:`_solve_truss`.

    Notes
    -----
    The steps are those of :func:`_solve_truss` with the exact condition numbers:

    - Assembly forms ``K_ff = C_f^T diag(k) C_f`` from the dense free columns ``C_f`` of the
      compatibility matrix. The right-hand side is ``f_f - C_f^T diag(k) C_p u_p``.
    - Step 2 factors the stack with Cholesky factorization (LAPACK ``potrf`` through NumPy).
      Triangular solves of the unit columns give every inverse column.
    - Step 4 marks the conditioning warning between the two backward-error checks, where the
      per-design solver emits it.

    The summation order and the LAPACK routines differ from those of the per-design solver.
    Results therefore agree up to rounding error amplified by the condition number of each
    design, and a design within rounding of a limit (``1 / eps``, ``1e12``, or ``1e-8``) can
    change its status. The support reactions are not returned; their finiteness check uses the
    equivalent form ``C_p^T t - f_p``.

    Some designs go to :func:`_solve_truss` instead (``per_design``), so that every error and
    rejection of that solver keeps its type and message:

    - a design whose bar stiffness exceeds ``max_float / (2 n_element)``, because only the full
      sparse assembly tells whether one of its stiffness entries overflows;
    - a design whose stacked step gives a value outside the finite range;
    - a design whose matrix the Cholesky factorization rejects.

    Chunks of designs bound the working arrays to about ``_STACK_ENTRY_LIMIT`` entries each.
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
        """Solve ``L L^T x = value`` per design; ``value`` has shape (n, n_free, n_columns)."""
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
    """Return the largest free-coordinate count of the dense path (see :func:`analyze_truss`)."""
    return 250 if dimension == 3 else 100


def truss_strain(
    node_positions: ArrayLike,
    node_displacements: ArrayLike,
    connectivity: ArrayLike,
) -> FloatArray:
    """Compute the geometric (engineering) axial strain from the deformed bar lengths.

    This strain keeps the full length change, not only its first-order part, so it can differ
    from :attr:`TrussResult.strain` (see the module docstring).

    Parameters
    ----------
    node_positions : array_like of shape (n_nodes, dimension)
        Finite undeformed Cartesian node coordinates.
    node_displacements : array_like of shape (n_nodes, dimension)
        Finite displacement of every node, in the same coordinate system.
    connectivity : array_like of shape (n_elements, 2)
        Start and end node index of each bar; index zero is the first node.

    Returns
    -------
    ndarray of shape (n_elements,)
        Dimensionless strain ``(deformed_length - undeformed_length) / undeformed_length``.
        Positive values are tension.

    Raises
    ------
    ValueError
        If the coordinate and displacement shapes differ, a value is not finite, the
        connectivity is invalid, an undeformed element has zero length, or the strain is not
        finite.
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
    """Compute the axial stress of each bar from its axial force.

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
    """Return the Euclidean length of each row; a length beyond the float range is ``inf``.

    ``numpy.hypot`` does not form the squares, so coordinates near the floating-point limits
    do not overflow or underflow before the length is formed.
    """
    return np.asarray(np.hypot.reduce(value, axis=1), dtype=np.float64)


def _compatibility(directions: FloatArray, element_dofs: IntArray, n_dof: int) -> csr_matrix:
    """Return the compatibility matrix ``C`` (see the module docstring).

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
        Row ``e`` holds ``-d_e`` at the start-node coordinates and ``d_e`` at the end-node
        coordinates, so ``(C u)[e] = d_e . (u_end - u_start)``.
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

    :class:`~designoptpy.core.arrays.ImmutableArrayRecord` protects NumPy arrays but not
    SciPy sparse objects. A write into the stored entries or indices then raises
    ``ValueError``. Operations that build new matrices, such as slicing, products, and
    ``abs``, still work.
    """
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)
    return matrix


def _require_rigidity(compatibility: csr_matrix) -> None:
    """Reject a mechanism with the rank test of ``C_f`` (see the module docstring).

    Parameters
    ----------
    compatibility : csr_matrix of shape (n_elements, n_free_coordinates)
        Free columns ``C_f`` of the compatibility matrix.

    Raises
    ------
    TrussDesignRejectedError
        If the free columns are dependent or not resolved at double precision.

    Notes
    -----
    Two free coordinates share a block when one bar extension depends on both, directly or
    through a chain of such bars. The function tests each block on its own. A connected truss
    usually forms one large block, but bars with axis-aligned directions can split it. Each
    block's columns are divided by their lengths (column equilibration) before the pivoted QR
    factorization. A diagonal entry of ``R`` at or below ``eps * max(block.shape)`` reveals a
    dependent column.

    Only ``R`` is computed (``mode="r"``), because the rank test needs no ``Q``. The
    factorization is dense: for a block with ``m`` bars and ``n`` free coordinates it costs
    ``O(m n**2)`` operations and ``O(m n)`` memory. This cost dominates the analysis of trusses
    with many hundreds of nodes, which is why :class:`TrussGeometry` lets a caller reuse it.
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
        ``"exact"`` solves every unit column, in blocks of at most 64 columns.
        ``"hager-higham-estimate"`` uses :func:`_estimate_one_norm`.

    Returns
    -------
    tuple of float
        One-norm condition numbers of ``A`` and ``K``, in that order. With ``"exact"`` they are
        exact up to rounding; with the estimate they are lower bounds. A value outside the
        finite floating-point range gives infinity.

    Notes
    -----
    For the unscaled diagnostic, the function divides ``K`` by its largest entry magnitude
    first. Uniform scaling preserves the condition number, and it prevents a uniform change of
    units from overflowing an inverse that is otherwise well conditioned. The inverse is then
    ``D^-1 A^-1 D^-1``, where ``D = S / sqrt(max(abs(K)))``. Both inverses are symmetric, as
    the estimate requires.
    """
    normalization = float(np.max(np.abs(free_stiffness.data)))
    diagnostic_scale = scale / np.sqrt(normalization)
    scaled_norm = float(abs(equilibrated).sum(axis=0).max())
    matrix_norm = float(abs(free_stiffness).sum(axis=0).max() / normalization)
    dimension = free_stiffness.shape[0]
    if method == "hager-higham-estimate":

        def apply_inverse(vector: FloatArray) -> FloatArray:
            """Apply ``D^-1 A^-1 D^-1`` to one vector; an out-of-range entry is inf or NaN."""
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
    """Estimate the one-norm of a symmetric operator ``B`` with Hager's method.

    The module docstring explains the method and why the estimate is a lower bound.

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
    ``z = B^T sign(y)``. ``B`` is symmetric, so this needs one product with ``B``. When no
    entry of ``z`` exceeds ``z^T x`` in magnitude, no vertex improves, and the iteration stops.
    Otherwise ``x`` becomes the unit vector of the largest ``|z_j|``. Higham's safeguards also
    stop it: a repeated sign vector, an estimate that does not grow, or the limit of five
    steps. A last product with the alternating vector ``x_i = (-1)^i (1 + i / (n - 1))`` gives
    the candidate ``2 norm_1(B x) / (3 n)``.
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
    """Return the canonical method name; raise ValueError if it is not in CONDITION_METHODS.

    Names follow the choice-name rule of :mod:`designoptpy.core.choices`.
    """
    return parse_choice(condition_method, CONDITION_METHODS, name="condition_method")


def _relative_residual(residual: FloatArray, denominator: FloatArray) -> FloatArray:
    """Return the largest componentwise backward error of each system.

    The module docstring defines the componentwise backward error.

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
        that is not finite in either input gives infinity for its system. A correct
        floating-point evaluation gives a ratio near the unit roundoff, about ``1e-16``.
    """
    finite = np.isfinite(residual) & np.isfinite(denominator)
    ratios = np.full(residual.shape, np.inf)
    np.divide(np.abs(residual), denominator, out=ratios, where=finite & (denominator != 0.0))
    ratios[finite & (denominator == 0.0) & (residual == 0.0)] = 0.0
    return np.asarray(np.max(ratios, axis=-1, initial=0.0), dtype=np.float64)


def _backward_error(matrix: csr_matrix, solution: FloatArray, right_hand_side: FloatArray) -> float:
    """Return the largest ratio ``|A x - b| / (|A| |x| + |b|)``, in ``[0, inf]``.

    Parameters
    ----------
    matrix : csr_matrix of shape (n, n)
        System matrix ``A``.
    solution, right_hand_side : ndarray of shape (n,)
        Computed solution ``x`` and right-hand side ``b``.

    Returns
    -------
    float
        Largest componentwise backward error (see :func:`_relative_residual`).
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
        itself when distinct nodes are required. The checks run before integer conversion,
        so a fractional index is rejected instead of truncated.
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
