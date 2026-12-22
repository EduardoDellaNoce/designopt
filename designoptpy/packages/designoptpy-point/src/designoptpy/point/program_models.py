# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validated linear, quadratic, and least-squares models with explicit coefficients.

:class:`LinearProgram` minimizes ``linear @ x + constant``. :class:`QuadraticProgram` minimizes
``x.T @ quadratic @ x + linear @ x + constant``. Both hold design bounds and affine constraint
rows ``A @ x <= b`` and ``E @ x == d`` (:mod:`designoptpy.point.problem` defines affine).
The coefficient solvers and the external solver adapters read these models, so they share one
validation.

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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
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


@dataclass(frozen=True, slots=True, eq=False)
class LinearLeastSquares(ImmutableArrayRecord):
    """Minimize half the squared Euclidean norm of ``matrix @ x - rhs`` inside a box.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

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


@dataclass(frozen=True, slots=True, eq=False)
class LinearProgram(ImmutableArrayRecord):
    """A bounded linear program: minimize ``linear @ x + constant``.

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

    Raises
    ------
    ValueError
        A coefficient is not finite, or a shape does not match ``bounds.dimension`` or the row
        count.
    """

    linear: FloatArray
    constant: float
    bounds: Bounds
    inequality_matrix: FloatArray | None = None
    inequality_rhs: FloatArray | None = None
    equality_matrix: FloatArray | None = None
    equality_rhs: FloatArray | None = None

    @classmethod
    def from_coefficients(cls, coefficients: ProgramCoefficients, bounds: Bounds) -> LinearProgram:
        """Build a linear program from standard-form coefficients.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Objective and affine constraints. ``quadratic`` must be None.
        bounds : Bounds
            Design bounds with the dimension of the coefficients.

        Returns
        -------
        LinearProgram
            The same objective and constraints.

        Raises
        ------
        ValueError
            ``coefficients.quadratic`` is not None. Use :meth:`QuadraticProgram.from_coefficients`.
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
        Problem with the same objective, bounds, and constraints.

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
