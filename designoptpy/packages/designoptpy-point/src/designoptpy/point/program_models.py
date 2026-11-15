# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define validated linear and quadratic coefficient models for solvers and external adapters.

LinearProgram represents c.T*x + constant; QuadraticProgram represents
x.T*Q*x + c.T*x + constant, with Hessian Q + Q.T. Constraint rows use
A*x <= b and E*x = d. Python methods and external solver adapters share
these validated models without importing one another.

Here, feasible means that the configured optimization constraints are satisfied.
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
    """Average a finite square matrix and its transpose without erasing subnormals.

    The function returns the average of each coefficient and its transpose counterpart.
    It chooses the addition and halving order to preserve representable tiny coefficients while
    avoiding overflow.

    The function adds before halving when both entries are at most half the largest finite
    float. For larger entries, it halves before adding to avoid sum overflow.
    This retains every representable diagonal coefficient, including the
    smallest positive and negative floats.

    Parameters
    ----------
    matrix : FloatArray
        Finite square matrix, shape (n, n).

    Returns
    -------
    FloatArray
        Finite symmetric matrix ``(matrix + matrix.T) / 2``, shape (n, n).
    """
    transpose = matrix.T
    half_maximum = 0.5 * np.finfo(np.float64).max
    safe_sum = (np.abs(matrix) <= half_maximum) & (np.abs(transpose) <= half_maximum)
    symmetric = np.empty_like(matrix)
    symmetric[safe_sum] = 0.5 * (matrix[safe_sum] + transpose[safe_sum])
    symmetric[~safe_sum] = 0.5 * matrix[~safe_sum] + 0.5 * transpose[~safe_sum]
    return symmetric


@dataclass(frozen=True, slots=True, eq=False)
class LinearProgram(ImmutableArrayRecord):
    """A bounded linear program ``linear @ x + constant``.

    The program stores linear objective coefficients, bounds, and affine (linear terms plus a
    constant) constraint rows. The coefficient model lets solvers evaluate the objective and
    residuals with array arithmetic. Each linear combination of coordinates plus a constant is an
    affine map.

    Attributes
    ----------
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model. Finite.
    bounds : Bounds
        Closed lower/upper variable bounds; outward infinite endpoints are allowed.
    inequality_matrix : FloatArray | None
        Affine inequality rows A in A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand sides b of affine inequalities. Finite values.
    equality_matrix : FloatArray | None
        Affine equality rows Aeq in Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand sides beq of affine equalities. Finite values.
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
        """Build an affine (linear terms plus a constant) program from standard coefficients.

        The method copies affine objective and constraint data from a standard coefficient record.
        It rejects a quadratic objective because this model represents a linear program.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Standard-form objective and affine constraints; quadratic must be absent.
        bounds : Bounds
            Variable bounds with the coefficient model's dimension.

        Returns
        -------
        LinearProgram
            Independent copies of linear coefficients and residual constraints.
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
        """Validate coefficient dimensions and retain independent finite program arrays.

        The method normalizes absent constraint families to zero-row matrices and matching
        right-hand sides. Common dimensions let every solver evaluate the same affine residual
        model.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`LinearProgram`.

        Returns
        -------
        None
            The method validates and initializes this LinearProgram instance in place. It returns
            no value.
        """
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
    """A bounded quadratic program ``x.T @ quadratic @ x + linear @ x + constant``.

    The program stores a convex quadratic objective and affine (linear terms plus a constant)
    constraints. It validates the symmetric coefficient matrix as positive semidefinite after
    balancing its diagonal units. Only the symmetric part affects x.T @ Q @ x, so all solver
    paths use that stored effective model. The supplied raw matrix and its stored symmetric
    coefficients can differ. Convexity checks allow floating-point roundoff in scaled
    eigenvalues; they are numerical qualification. The balanced matrix N passes when its
    smallest eigenvalue is at least ``-32 * eps * n * ||N||_2``. One symmetric eigendecomposition
    gives both numbers, because the spectral norm of a symmetric matrix is its largest
    eigenvalue magnitude. Solvers still evaluate the stored matrix in the original design
    coordinates.

    Positive semidefinite means nonnegative quadratic curvature in every direction.
    Subnormal coefficients are representable floating-point values below the smallest normal
    positive magnitude.

    Attributes
    ----------
    quadratic : FloatArray
        Symmetric coefficients of x.T @ Q @ x; the input symmetric part must be
        positive semidefinite. Antisymmetric terms are removed before storage,
        so objective, derivative, Python and adapter evaluations use one model.
        Validation preserves representable subnormal diagonal coefficients and
        balances diagonal units before checking positive semidefiniteness.
        An unrepresentable symmetric half-coefficient raises ValueError.
    linear : FloatArray
        Linear coefficient vector.
    constant : float
        Constant offset in the coefficient model. Finite.
    bounds : Bounds
        Closed lower/upper variable bounds; outward infinite endpoints are allowed.
    inequality_matrix : FloatArray | None
        Affine inequality rows A in A @ x <= b.
    inequality_rhs : FloatArray | None
        Right-hand sides b of affine inequalities. Finite values.
    equality_matrix : FloatArray | None
        Affine equality rows Aeq in Aeq @ x == beq.
    equality_rhs : FloatArray | None
        Right-hand sides beq of affine equalities. Finite values.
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
        """Convert standard half-quadratic coefficients without a factor-of-two ambiguity.

        The method converts the standard half-quadratic objective to this model by halving its
        quadratic coefficients. It rejects a nonzero coefficient lost during halving, so
        conversion does not silently change the objective.

        Parameters
        ----------
        coefficients : ProgramCoefficients
            Objective uses ``0.5 * x.T @ Q @ x``. Missing Q is a zero Hessian.
        bounds : Bounds
            Variable bounds with the coefficient model's dimension.

        Returns
        -------
        QuadraticProgram
            Equivalent ``x.T @ quadratic @ x`` model with half the input Q.

        Raises
        ------
        ValueError
            A nonzero quadratic coefficient would be lost when halved in
            finite precision.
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
        """Validate convex curvature and retain one representable symmetric objective model.

        The method requires finite matching coefficients. It balances diagonal units before
        checking eigenvalues. Diagonal scaling preserves curvature signs while limiting
        sensitivity to coordinate units. Eigenvalues describe the scaled symmetric matrix's
        curvature along its principal directions. Antisymmetric terms contribute zero to the
        quadratic form. The method rejects lost symmetric coefficients, so storage preserves the
        represented objective.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`QuadraticProgram`.

        Returns
        -------
        None
            The method validates and initializes this QuadraticProgram instance in place. It
            returns no value.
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
    """Return normalized constraint arrays established by the data record constructor.

    The function returns the validated inequality and equality arrays for a coefficient program.
    Construction has already normalized missing groups to their empty array representations.

    Parameters
    ----------
    program : LinearProgram | QuadraticProgram
        Constructed coefficient program with n design variables and normalized constraint families.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        Inequality matrix (m, n), inequality right-hand side (m,), equality matrix (k, n), and
        equality right-hand side (k,). These are the stored arrays; absent families have zero
        rows.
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
    """Expose a coefficient program through the equivalent function-based problem interface.

    The function returns a callable objective and affine (linear terms plus a constant)
    constraint problem equivalent to the coefficient program.
    If the start is omitted, the function clips zero to the bounds. A start need not satisfy
    affine constraints. The adapter preserves coefficient semantics for generic solver and
    plotting interfaces.

    Parameters
    ----------
    program : LinearProgram | QuadraticProgram
        Objective coefficients, affine constraints, and design bounds.
    initial_design : object | None
        One point or population with one design per row within the bounds. If omitted, the
        function clips the zero vector to the bounds. Affine feasibility is not required for a
        start.
    name : str | None
        Optional descriptive problem name.
    tolerance : float
        Finite nonnegative affine acceptance tolerance; default ``1e-6``.

    Returns
    -------
    OptimizationProblem
        Equivalent objective and :class:`LinearConstraints`, suitable for
        replay, feasibility inspection, and generic optimization adapters.

    Raises
    ------
    ValueError
        Initial point shape, bounds, or tolerance is invalid.
    """

    def objective(points: FloatArray) -> FloatArray:
        """Evaluate the coefficient objective once for each sample design row.

        The method evaluates one affine (linear terms plus a constant) or quadratic objective
        value per input design row. It uses the stored coefficients directly, so replay matches
        the validated program model.

        A row x gives ``linear @ x + constant``, plus ``x @ quadratic @ x`` for a quadratic
        program. The quadratic term has no one-half factor, as in :class:`QuadraticProgram`.

        Parameters
        ----------
        points : FloatArray
            One finite design vector or finite design rows, shape (n_samples, n_variables). The
            values are not range-checked against the bounds here.

        Returns
        -------
        FloatArray
            Objective value per row, shape (n_samples,). Finite coefficients and finite designs
            give finite values unless the arithmetic overflows.

        Raises
        ------
        ValueError
            The design rows have another number of columns or contain non-finite values.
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
