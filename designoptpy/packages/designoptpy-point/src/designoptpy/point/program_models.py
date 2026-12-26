# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validated linear, quadratic, conic, and least-squares models with explicit coefficients.

:class:`LinearProgram` minimizes ``linear @ x + constant``. :class:`QuadraticProgram` minimizes
``x.T @ quadratic @ x + linear @ x + constant``. Both hold design bounds and affine constraint
rows ``A @ x <= b`` and ``E @ x == d`` (:mod:`designoptpy.point.problem` defines affine).
The coefficient solvers and the external solver adapters read these models, so they share one
validation. A linear program can restrict some variables to integer values. Dropping these
restrictions gives its continuous relaxation. Every integer solution remains feasible in the
relaxation, so its minimum is a lower bound on the integer minimum.

The quadratic model has no one-half factor, so its Hessian is ``quadratic + quadratic.T``. The
standard form of :class:`~designoptpy.point.coefficients.ProgramCoefficients` uses
``0.5 * x.T @ Q @ x``. :meth:`QuadraticProgram.from_coefficients` converts between the two forms.

Only the symmetric part ``(Q + Q.T) / 2`` of a matrix changes ``x.T @ Q @ x``. QuadraticProgram
therefore stores the symmetric part, so that every solver evaluates the same model. It requires
that part to be positive semidefinite: the curvature is nonnegative in every direction, so the
program is convex. The test first divides row and column i by ``sqrt(Q_ii)``. This balancing
removes the coordinate units, so the test does not depend on them, and it keeps the curvature
signs. The test then compares the smallest eigenvalue of the balanced matrix with a roundoff
allowance. It is a floating-point qualification, not an exact proof. The solvers still evaluate
the stored matrix in the original design coordinates.

:func:`typed_program_to_problem` exposes either program as an :class:`OptimizationProblem`.
:class:`LinearLeastSquares` keeps the residual matrix directly. This lets a solver fit the
residuals without forming a quadratic matrix that squares the condition number.

:class:`ConicProgram` requires each block of the slack vector ``h - G @ x`` to lie in its cone.
The cones are convex, so any line segment between feasible designs remains feasible.
Equalities have their own rows. A cone containing only zero would have no interior for
an interior-point method to use.

Examples
--------
The smallest t with ``t >= norm([3, 4])`` is 5. The second-order cone holds the three
slack entries ``[t, 3, 4]`` in that order.

>>> import numpy as np
>>> from designoptpy.point.program_models import ConicProgram, SecondOrderCone
>>> program = ConicProgram(
...     np.ones(1), np.empty((0, 1)), np.empty(0),
...     np.array([[-1.], [0.], [0.]]), np.array([0., 3., 4.]), (SecondOrderCone(3),),
... )
>>> (program.h - program.G @ np.array([5.])).tolist()
[5.0, 3.0, 4.0]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.coefficients import (
    ProgramCoefficients,
)
from designoptpy.point.problem import (
    DEFAULT_CONSTRAINT_TOLERANCE,
    Bounds,
    LinearConstraints,
    OptimizationProblem,
    _constraint_matrix,
    _constraint_rhs,
    _integer_indices,
    _normalize_real_fields,
    as_points,
)


def _symmetric_part(matrix: FloatArray) -> FloatArray:
    """Return ``(matrix + matrix.T) / 2`` without overflow and without loss of subnormals.

    Entries up to half the largest float add before they are halved, so a tiny coefficient keeps
    its value. Larger entries are halved first, so the sum cannot overflow. A subnormal value is a
    float below the smallest normal positive magnitude.

    Parameters
    ----------
    matrix : FloatArray
        Finite square matrix, shape (n, n).

    Returns
    -------
    FloatArray
        Finite symmetric matrix, shape (n, n).
    """
    transpose = matrix.T
    half_maximum = 0.5 * np.finfo(np.float64).max
    safe_sum = (np.abs(matrix) <= half_maximum) & (np.abs(transpose) <= half_maximum)
    symmetric = np.empty_like(matrix)
    symmetric[safe_sum] = 0.5 * (matrix[safe_sum] + transpose[safe_sum])
    symmetric[~safe_sum] = 0.5 * matrix[~safe_sum] + 0.5 * transpose[~safe_sum]
    return symmetric


@dataclass(frozen=True, slots=True)
class NonnegativeCone:
    """Require each slack entry in the block to be nonnegative.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    dimension : int
        Positive number of slack entries.

    Raises
    ------
    TypeError
        ``dimension`` is not an integer.
    ValueError
        ``dimension`` is less than one.
    """

    dimension: int

    def __post_init__(self) -> None:
        """Check the block size."""
        size = validate_integer(self.dimension, "dimension", minimum=1)
        object.__setattr__(self, "dimension", size)


@dataclass(frozen=True, slots=True)
class SecondOrderCone:
    """Require the first slack entry to equal or exceed the Euclidean norm of the rest.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    dimension : int
        Number of slack entries, including the first. At least two.

    Raises
    ------
    TypeError
        ``dimension`` is not an integer.
    ValueError
        ``dimension`` is less than two.
    """

    dimension: int

    def __post_init__(self) -> None:
        """Check the block size."""
        size = validate_integer(self.dimension, "dimension", minimum=2)
        object.__setattr__(self, "dimension", size)


@dataclass(frozen=True, slots=True)
class PositiveSemidefiniteCone:
    """Require the symmetric slack matrix to have only nonnegative eigenvalues.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    order : int
        Positive number of rows in the square matrix.
    dimension : int
        Number of packed slack entries, ``order * (order + 1) // 2``.

    Raises
    ------
    TypeError
        ``order`` is not an integer.
    ValueError
        ``order`` is less than one.

    Notes
    -----
    Symmetric vectorization stores the upper triangle in row order and multiplies each
    off-diagonal entry by ``sqrt(2)``. Each such entry occurs twice in the matrix.
    Thus ``pack(X) @ pack(Y)`` equals ``trace(X @ Y)`` up to roundoff.
    The same convention applies to the block of ``h`` and to each column of ``G``.
    """

    order: int

    def __post_init__(self) -> None:
        """Check the matrix order."""
        object.__setattr__(self, "order", validate_integer(self.order, "order", minimum=1))

    @property
    def dimension(self) -> int:
        """Return the number of entries in the upper triangle."""
        return self.order * (self.order + 1) // 2

    def pack(self, matrix: FloatArray) -> FloatArray:
        """Convert a symmetric coefficient matrix to slack coordinates.

        Parameters
        ----------
        matrix : FloatArray
            Finite symmetric matrix, shape (order, order). Negative eigenvalues are allowed.

        Returns
        -------
        FloatArray
            Packed coefficients, shape (dimension,).

        Raises
        ------
        ValueError
            The input has the wrong shape, is complex or asymmetric, or gives nonfinite entries.
        """
        values = as_float_array(matrix, name="matrix", ndim=2)
        if values.shape != (self.order, self.order) or not np.array_equal(values, values.T):
            raise ValueError(f"matrix must be symmetric with shape ({self.order}, {self.order}).")
        rows, columns = np.triu_indices(self.order)
        packed = values[rows, columns]
        with np.errstate(over="ignore"):
            packed[rows != columns] *= np.sqrt(2.0)
        if not np.all(np.isfinite(packed)):
            raise ValueError("matrix must have finite packed entries.")
        return packed

    def unpack(self, vector: FloatArray) -> FloatArray:
        """Recover the symmetric matrix from slack coordinates.

        Parameters
        ----------
        vector : FloatArray
            Finite packed coefficients, shape (dimension,).

        Returns
        -------
        FloatArray
            Symmetric matrix, shape (order, order).

        Raises
        ------
        ValueError
            The input has the wrong shape or contains complex or nonfinite entries.
        """
        values = as_float_array(vector, name="vector", ndim=1).copy()
        if values.size != self.dimension or not np.all(np.isfinite(values)):
            raise ValueError(f"vector must have {self.dimension} finite entries.")
        rows, columns = np.triu_indices(self.order)
        values[rows != columns] /= np.sqrt(2.0)
        matrix = np.empty((self.order, self.order))
        matrix[rows, columns] = matrix[columns, rows] = values
        return matrix


type _Cone = NonnegativeCone | SecondOrderCone | PositiveSemidefiniteCone


@dataclass(frozen=True, slots=True, eq=False)
class ConicProgram(ImmutableArrayRecord):
    """Minimize ``c @ x`` with ``A @ x == b`` and ``h - G @ x`` in a product of cones.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    c : FloatArray
        Finite objective coefficients, shape (n,), with n positive.
    A, b : FloatArray
        Finite equality coefficients, shapes (m, n) and (m,). Use zero rows for no equalities.
    G, h : FloatArray
        Finite cone coefficients, shapes (k, n) and (k,). Use zero rows for no cone constraints.
    cones : tuple[NonnegativeCone | SecondOrderCone | PositiveSemidefiniteCone, ...]
        Consecutive slack blocks in row order. Their dimensions must sum to k.

    Raises
    ------
    TypeError
        ``cones`` is not a tuple or list of supported cone blocks.
    ValueError
        A coefficient is complex or nonfinite, or a shape or block size is inconsistent.
    """

    c: FloatArray
    A: FloatArray
    b: FloatArray
    G: FloatArray
    h: FloatArray
    cones: tuple[_Cone, ...]

    def __post_init__(self) -> None:
        """Validate all coefficient arrays and the partition of the slack rows."""
        for name in ("c", "A", "b", "G", "h"):
            rank = 2 if name in ("A", "G") else 1
            values = as_float_array(getattr(self, name), name=name, ndim=rank)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain only finite values.")
            object.__setattr__(self, name, values)
        if self.c.size == 0:
            raise ValueError("c must have at least one entry.")
        if self.A.shape != (self.b.size, self.c.size):
            raise ValueError("A must have one row per entry of b and one column per entry of c.")
        if self.G.shape != (self.h.size, self.c.size):
            raise ValueError("G must have one row per entry of h and one column per entry of c.")
        if not isinstance(self.cones, tuple | list):
            raise TypeError("cones must be a tuple or list of cone blocks in row order.")
        for cone in self.cones:
            if not isinstance(cone, NonnegativeCone | SecondOrderCone | PositiveSemidefiniteCone):
                raise TypeError(
                    "cones must contain only NonnegativeCone, SecondOrderCone, "
                    "or PositiveSemidefiniteCone blocks."
                )
        if sum(cone.dimension for cone in self.cones) != self.h.size:
            raise ValueError("The dimensions of cones must sum to the number of rows in G.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class LinearLeastSquares(ImmutableArrayRecord):
    """Minimize half the squared Euclidean norm of ``matrix @ x - rhs`` inside a box.

    Attributes
    ----------
    matrix : FloatArray
        Finite coefficient matrix, shape (m, n), with m and n positive.
    rhs : FloatArray
        Finite right-hand side, shape (m,).
    bounds : Bounds
        One interval per column. Equal bounds fix a variable. Outward infinities are allowed.

    Raises
    ------
    TypeError
        ``bounds`` is not a Bounds record.
    ValueError
        A coefficient is complex or nonfinite, or a shape is invalid.
    """

    matrix: FloatArray
    rhs: FloatArray
    bounds: Bounds

    def __post_init__(self) -> None:
        """Check the residual dimensions before freezing the coefficients."""
        if not isinstance(self.bounds, Bounds):
            raise TypeError("bounds must be a Bounds record.")
        matrix = as_float_array(self.matrix, name="matrix", ndim=2)
        rhs = as_float_array(self.rhs, name="rhs", ndim=1)
        if matrix.shape[0] == 0 or matrix.shape[1] != self.bounds.dimension:
            raise ValueError("matrix must have at least one row and one column per bound.")
        if rhs.size != matrix.shape[0]:
            raise ValueError("rhs must have one value per matrix row.")
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
            raise ValueError("matrix and rhs must be finite.")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "rhs", rhs)
        ImmutableArrayRecord.__post_init__(self)

    def objective(self, points: FloatArray) -> FloatArray:
        """Evaluate the least-squares cost for each design row.

        Parameters
        ----------
        points : FloatArray
            Finite designs, shape (n_samples, n), or one design vector.

        Returns
        -------
        FloatArray
            Half the squared residual norms, shape (n_samples,). Arithmetic can overflow.

        Raises
        ------
        ValueError
            A design is nonfinite or has the wrong shape.
        """
        samples = as_points(points, dimension=self.bounds.dimension)
        residuals = samples @ self.matrix.T - self.rhs
        return np.sum((0.5 * residuals) * residuals, axis=1)


def _require_continuous_program(integer_variables: ArrayLike | None, solver_name: str) -> None:
    """Reject integrality before a continuous solver can drop the restrictions.

    Parameters
    ----------
    integer_variables : array_like | None
        Indices of integer variables, empty or None for a continuous model.
    solver_name : str
        Solver name for the error message.

    Raises
    ------
    ValueError
        At least one variable must hold integer values.
    """
    if integer_variables is not None and np.asarray(integer_variables).size:
        raise ValueError(f"{solver_name} does not support integer_variables.")


@dataclass(frozen=True, slots=True, eq=False)
class LinearProgram(ImmutableArrayRecord):
    """Minimize ``linear @ x + constant`` subject to bounds and affine constraints.

    Arrays are stored as read-only copies. An absent constraint family is stored as zero rows.

    Attributes
    ----------
    linear : FloatArray
        Finite objective coefficients, shape (n,), with n = ``bounds.dimension``.
    constant : float
        Finite objective offset.
    bounds : Bounds
        Closed design bounds. Infinite outward limits are allowed.
    inequality_matrix, inequality_rhs : FloatArray | None
        Finite rows A, shape (m, n), and right-hand sides b, shape (m,), of ``A @ x <= b``.
    equality_matrix, equality_rhs : FloatArray | None
        Finite rows E, shape (k, n), and right-hand sides d, shape (k,), of ``E @ x == d``.
    integer_variables : IntArray | None, default=None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Unique zero-based indices of variables restricted to integers, as in
        :class:`OptimizationProblem`. Each selected interval must contain an integer.
        None makes every variable continuous. The stored int64 array is then empty.

    Raises
    ------
    TypeError
        The indices have more than one axis or a noninteger dtype.
    ValueError
        A coefficient is not finite or a shape does not match the model dimensions.
        An integer index is repeated, out of range, or selects an interval without an integer.

    Examples
    --------
    >>> import numpy as np
    >>> from dataclasses import replace
    >>> from designoptpy.point import Bounds, LinearProgram
    >>> bounds = Bounds([0], [1.5])
    >>> model = LinearProgram(np.array([-1.0]), 0.0, bounds, integer_variables=np.array([0]))
    >>> relaxation = replace(model, integer_variables=None)
    >>> relaxation.has_integer_variables
    False
    """

    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None
    integer_variables: IntArray | None = None

    @classmethod
    def from_coefficients(
        cls,
        coefficients: ProgramCoefficients,
        bounds: Bounds,
        *,
        integer_variables: IntArray | None = None,
    ) -> LinearProgram:
        """Build a linear program from standard-form coefficients.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Objective and affine constraints. ``quadratic`` must be None.
        bounds : Bounds
            Design bounds with the dimension of the coefficients.
        integer_variables : IntArray | None, default=None
            Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
            Variable indices as in :class:`LinearProgram`.

        Returns
        -------
        LinearProgram
            The same objective and constraints.

        Raises
        ------
        TypeError
            The integer indices have the wrong type or shape.
        ValueError
            The program violates a :class:`LinearProgram` requirement or contains quadratic terms.
        """
        if coefficients.quadratic is not None:
            raise ValueError("quadratic coefficients require QuadraticProgram.from_coefficients.")
        return cls(
            coefficients.linear,
            coefficients.constant,
            bounds,
            coefficients.inequality,
            coefficients.inequality_bound,
            coefficients.equality,
            coefficients.equality_bound,
            integer_variables=integer_variables,
        )

    def __post_init__(self) -> None:
        """Validate the shapes and finite values; the class docstring states them."""
        _normalize_real_fields(self)
        linear = as_float_array(self.linear, name="linear").reshape(-1)
        if linear.size != self.bounds.dimension:
            raise ValueError("linear objective and bounds have incompatible dimensions.")
        if not np.all(np.isfinite(linear)) or not np.isfinite(self.constant):
            raise ValueError("linear and constant coefficients must be finite.")
        inequality = _constraint_matrix(self.inequality_matrix, linear.size, "inequality_matrix")
        equality = _constraint_matrix(self.equality_matrix, linear.size, "equality_matrix")
        integer_indices = _integer_indices(self.integer_variables, self.bounds)
        object.__setattr__(self, "integer_variables", integer_indices)
        object.__setattr__(self, "linear", linear.copy())
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(
            self,
            "inequality_rhs",
            _constraint_rhs(self.inequality_rhs, inequality.shape[0], "inequality_rhs"),
        )
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(
            self,
            "equality_rhs",
            _constraint_rhs(self.equality_rhs, equality.shape[0], "equality_rhs"),
        )
        ImmutableArrayRecord.__post_init__(self)

    @property
    def has_integer_variables(self) -> bool:
        """Whether at least one variable must hold integer values.

        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        """
        return bool(np.asarray(self.integer_variables).size)

    def require_continuous(self, solver_name: str) -> None:
        """Check that the program can use a continuous solver.

        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

        Parameters
        ----------
        solver_name : str
            Solver name for the error message.

        Raises
        ------
        ValueError
            At least one variable must hold integer values.
        """
        _require_continuous_program(self.integer_variables, solver_name)


@dataclass(frozen=True, slots=True, eq=False)
class QuadraticProgram(ImmutableArrayRecord):
    """A bounded convex quadratic program: minimize ``x.T @ quadratic @ x + linear @ x + constant``.

    The module docstring explains why the model stores the symmetric part and how the convexity
    test works. Arrays are stored as read-only copies. An absent constraint family is stored as
    zero rows.

    Attributes
    ----------
    quadratic : FloatArray
        Finite matrix Q, shape (n, n), with n = ``bounds.dimension``. Its symmetric part must be
        positive semidefinite. The record stores the symmetric part, so the stored matrix can differ
        from the input. A representable subnormal diagonal coefficient is kept.
    linear : FloatArray
        Finite objective coefficients, shape (n,).
    constant : float
        Finite objective offset.
    bounds : Bounds
        Closed design bounds. Infinite outward limits are allowed.
    inequality_matrix, inequality_rhs : FloatArray | None
        Finite rows A, shape (m, n), and right-hand sides b, shape (m,), of ``A @ x <= b``.
    equality_matrix, equality_rhs : FloatArray | None
        Finite rows E, shape (k, n), and right-hand sides d, shape (k,), of ``E @ x == d``.

    Raises
    ------
    ValueError
        A coefficient is not finite, a shape does not match, the symmetric part is not positive
        semidefinite, or a symmetric half-coefficient is not representable in float64.

    Notes
    -----
    The balanced matrix N passes the convexity test when its smallest eigenvalue is at least
    ``-32 * eps * n * ||N||_2``, where eps is the float64 machine epsilon. The allowance grows with
    the spectral norm, because the eigenvalue roundoff grows with it. One symmetric
    eigendecomposition gives both numbers: the spectral norm of a symmetric matrix is its largest
    eigenvalue magnitude.
    """

    quadratic: FloatArray
    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None

    @classmethod
    def from_coefficients(
        cls, coefficients: ProgramCoefficients, bounds: Bounds
    ) -> QuadraticProgram:
        """Build a quadratic program from standard-form coefficients.

        The standard form uses ``0.5 * x.T @ Q @ x``, so the method stores ``quadratic = Q / 2``.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Objective and affine constraints. A ``quadratic`` of None is a zero Hessian.
        bounds : Bounds
            Design bounds with the dimension of the coefficients.

        Returns
        -------
        QuadraticProgram
            The same objective and constraints.

        Raises
        ------
        ValueError
            A nonzero entry of Q becomes zero when halved in float64, so the objective would change.
        """
        quadratic = (
            np.zeros((bounds.dimension, bounds.dimension))
            if coefficients.quadratic is None
            else 0.5 * coefficients.quadratic
        )
        if coefficients.quadratic is not None and np.any(
            (coefficients.quadratic != 0.0) & (quadratic == 0.0)
        ):
            raise ValueError(
                "quadratic half-coefficients are not representable in finite precision."
            )
        return cls(
            quadratic,
            coefficients.linear,
            coefficients.constant,
            bounds,
            coefficients.inequality,
            coefficients.inequality_bound,
            coefficients.equality,
            coefficients.equality_bound,
        )

    def __post_init__(self) -> None:
        """Validate the model and store the symmetric part of ``quadratic``.

        The class docstring states the field domains.
        """
        _normalize_real_fields(self)
        quadratic = as_float_array(self.quadratic, name="quadratic")
        linear = as_float_array(self.linear, name="linear").reshape(-1)
        dimension = self.bounds.dimension
        if not np.all(np.isfinite(quadratic)):
            raise ValueError("quadratic coefficients must be finite.")
        if quadratic.shape != (dimension, dimension) or linear.size != dimension:
            raise ValueError("quadratic objective and bounds have incompatible dimensions.")
        if not np.all(np.isfinite(linear)) or not np.isfinite(self.constant):
            raise ValueError("linear and constant coefficients must be finite.")
        diagonal = np.diag(quadratic)
        if np.any(diagonal < 0.0):
            raise ValueError("quadratic symmetric part must be positive semidefinite.")
        zero = diagonal == 0.0
        # If a diagonal is zero, its raw symmetric row must cancel exactly.
        # A tiny off-diagonal coefficient can lose its half during rounding.
        # Large coordinate values can still make its quadratic contribution significant.
        if np.any(quadratic[zero] != -quadratic.T[zero]):
            raise ValueError("quadratic symmetric part must be positive semidefinite.")
        positive = ~zero
        if np.any(positive):
            coordinate_scale = np.sqrt(diagonal[positive])
            balanced = quadratic[np.ix_(positive, positive)].copy()
            balanced[balanced == -balanced.T] = 0.0
            with np.errstate(over="ignore", divide="ignore"):
                normalized = balanced / coordinate_scale[:, None]
                normalized = normalized / coordinate_scale[None, :]
            if not np.all(np.isfinite(normalized)):
                raise ValueError("quadratic symmetric part must be positive semidefinite.")
            # Balance coordinate units before averaging the coefficient pairs.
            # Scaling makes the tiny coupling representable in dimensionless units.
            normalized = _symmetric_part(normalized)
            correlation_roundoff = 32.0 * np.finfo(np.float64).eps * normalized.shape[0]
            if np.any(np.abs(normalized) > 1.0 + correlation_roundoff):
                raise ValueError("quadratic symmetric part must be positive semidefinite.")
            # One symmetric eigendecomposition gives both numbers of the test: the spectral norm
            # (2-norm) of a symmetric matrix is its largest eigenvalue magnitude.
            eigenvalues = np.linalg.eigvalsh(normalized)
            spectral_norm = max(abs(float(eigenvalues[0])), abs(float(eigenvalues[-1])))
            roundoff = 32.0 * np.finfo(np.float64).eps * normalized.shape[0] * spectral_norm
            if eigenvalues[0] < -roundoff:
                raise ValueError("quadratic symmetric part must be positive semidefinite.")
        symmetric = _symmetric_part(quadratic)
        subnormal = np.abs(symmetric) < np.finfo(np.float64).tiny
        if np.any(2.0 * symmetric[subnormal] != quadratic[subnormal] + quadratic.T[subnormal]):
            raise ValueError(
                "quadratic symmetric coefficients are not representable in finite precision."
            )
        inequality = _constraint_matrix(self.inequality_matrix, dimension, "inequality_matrix")
        equality = _constraint_matrix(self.equality_matrix, dimension, "equality_matrix")
        object.__setattr__(self, "quadratic", symmetric)
        object.__setattr__(self, "linear", linear.copy())
        object.__setattr__(self, "inequality_matrix", inequality)
        object.__setattr__(
            self,
            "inequality_rhs",
            _constraint_rhs(self.inequality_rhs, inequality.shape[0], "inequality_rhs"),
        )
        object.__setattr__(self, "equality_matrix", equality)
        object.__setattr__(
            self,
            "equality_rhs",
            _constraint_rhs(self.equality_rhs, equality.shape[0], "equality_rhs"),
        )
        ImmutableArrayRecord.__post_init__(self)


def _constraints(
    program: LinearProgram | QuadraticProgram,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return the constraint arrays that construction normalized.

    Parameters
    ----------
    program : LinearProgram | QuadraticProgram
        Constructed program with n design variables.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Inequality matrix (m, n), inequality right-hand sides (m,), equality matrix (k, n), and
        equality right-hand sides (k,). These are the stored arrays, not copies.

    Raises
    ------
    RuntimeError
        An array is None, which construction prevents.
    """

    inequality_matrix = program.inequality_matrix
    inequality_rhs = program.inequality_rhs
    equality_matrix = program.equality_matrix
    equality_rhs = program.equality_rhs
    if (
        inequality_matrix is None
        or inequality_rhs is None
        or equality_matrix is None
        or equality_rhs is None
    ):
        raise RuntimeError("program constraint arrays were not normalized.")
    return inequality_matrix, inequality_rhs, equality_matrix, equality_rhs


def typed_program_to_problem(
    program: LinearProgram | QuadraticProgram,
    *,
    initial_design: object | None = None,
    name: str | None = None,
    tolerance: float = DEFAULT_CONSTRAINT_TOLERANCE,
) -> OptimizationProblem:
    """Expose a coefficient program as an :class:`OptimizationProblem` with callbacks.

    The objective callback evaluates the stored coefficients, and the constraints become
    :class:`LinearConstraints`. Generic solvers and plots can then use the program.

    Parameters
    ----------
    program : LinearProgram | QuadraticProgram
        Objective coefficients, affine constraints, and design bounds.
    initial_design : object | None
        One design or several designs, one per row, inside the bounds. They need not satisfy the
        affine constraints. None uses the zero vector clipped to the bounds.
    name : str | None
        Optional problem name.
    tolerance : float
        Finite nonnegative acceptance tolerance of the linear constraints. Default ``1e-6``.

    Returns
    -------
    OptimizationProblem
        Problem with the same objective, bounds, constraints, and integer variables.

    Raises
    ------
    ValueError
        The initial design has another width or lies outside the bounds, or ``tolerance`` is
        invalid.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the program objective at each design row.

        A row x gives ``linear @ x + constant``, plus ``x @ quadratic @ x`` for a quadratic program.
        Designs are not checked against the bounds.

        Parameters
        ----------
        points : FloatArray
            One finite design vector, or finite design rows, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray
            Objective values, shape (n_samples,). The arithmetic can overflow to infinity.

        Raises
        ------
        ValueError
            The rows have another number of columns or hold NaN or infinity.
        """
        samples = as_points(points, dimension=program.bounds.dimension)
        values = samples @ program.linear + program.constant
        if isinstance(program, QuadraticProgram):
            values += np.einsum("ni,ij,nj->n", samples, program.quadratic, samples)
        return values

    inequality, rhs, equality, equality_rhs = _constraints(program)
    initial = (
        program.bounds.clip(np.zeros(program.bounds.dimension))
        if initial_design is None
        else as_points(initial_design, dimension=program.bounds.dimension)
    )
    return OptimizationProblem(
        objective=objective,
        initial_design=initial,
        bounds=program.bounds,
        integer_variables=getattr(program, "integer_variables", None),
        linear_constraints=LinearConstraints(
            program.bounds.dimension,
            inequality,
            rhs,
            equality,
            equality_rhs,
            tolerance,
        ),
        name=name,
    )
