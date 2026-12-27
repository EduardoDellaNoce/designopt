//! Linear and convex quadratic programming with numerical certificates.
//!
//! A linear program minimizes `cᵀx + constant`. A quadratic program minimizes
//! `xᵀQx + cᵀx + constant`, where the symmetric part of `Q` is positive semidefinite (convex).
//! Both have inequality rows `Ax <= b`, equality rows `Ex = d`, and variable bounds that can be
//! infinite. All coefficients and right-hand sides are finite. The solvers use dense arithmetic,
//! which suits small and moderate models. Extreme magnitudes can give `NumericalError`.
//! Linear programs use [`simplex`] or [`solve_linear_interior_point`].
//! [`QuadraticProgramMethod`] lists the quadratic solvers, including
//! the [homogeneous interior-point method](quadratic_interior_point) and
//! [alternating direction method of multipliers](admm).
//!
//! A linear program can restrict variables to integer values. Dropping these restrictions
//! gives its continuous relaxation. Every feasible design remains feasible in the relaxation,
//! so the relaxed minimum is a lower bound on the integer minimum.
//!
//! ```rust
//! use designopt_point::programming::{
//!     LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, simplex,
//! };
//! use ndarray::{Array1, Array2, array};
//!
//! // Minimize -3 x0 - 2 x1 subject to x0 + x1 <= 4, x0 <= 2, and x >= 0.
//! let mut program = LinearProgram::new(
//!     array![-3.0, -2.0],
//!     ProgramBounds::new(array![0.0, 0.0], array![f64::INFINITY, f64::INFINITY])?,
//! )?;
//! program.constraints = LinearConstraints::new(
//!     array![[1.0, 1.0], [1.0, 0.0]], array![4.0, 2.0],
//!     Array2::zeros((0, 2)), Array1::zeros(0),
//! )?;
//! let result = simplex(&program, &SimplexOptions::default())?;
//! assert!(result.success);
//! assert!((result.point[0] - 2.0).abs() < 1e-9 && (result.point[1] - 2.0).abs() < 1e-9);
//! program.bounds.upper[0] = 1.0;
//! let warm = SimplexOptions { warm_start: result.basis, ..Default::default() };
//! let child = simplex(&program, &warm)?;
//! assert!(child.success && (child.point[1] - 3.0).abs() < 1e-9);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```
//!
//! # Certificates
//!
//! Suppose a continuous linear program has a finite optimum and its feasible polyhedron has
//! a vertex. Then a vertex attains the optimum. A convex quadratic program is solved where
//! the Karush-Kuhn-Tucker
//! (KKT) conditions hold: feasibility, gradient balance `gradient + Aᵀλ + Eᵀν - lower + upper = 0`,
//! nonnegative inequality and bound multipliers, and complementary slackness (each multiplier times
//! its unused allowance is zero).
//! A floating-point tableau cannot prove these facts by itself. Each status therefore needs a
//! certificate that the solver checks again with the caller coefficients:
//!
//! - `Optimal`: simplex requires feasibility, small KKT residuals and a matching dual bound.
//!   Active set checks the KKT residuals and any available gap. The interior-point
//!   and splitting methods require a [verified convex gap](quadratic_evidence).
//! - `Infeasible`: a separating combination of rows ([`InfeasibilityCertificate`]).
//! - `Unbounded`: an origin that is feasible within rounding, and an improving recession ray
//!   whose row slopes have exact signs.
//!
//! The checks depend on scaling and on the supplied tolerances. An unverified
//! candidate can lead to a numerical stop or iteration limit.
//!
//! # Bounded dual simplex
//!
//! A new bound can invalidate an optimal design while its basis stays dual feasible.
//! The reduced cost in each available direction remains nonnegative. A warm start
//! uses Dantzig's upper-bounding technique. Each nonbasic variable stays at a bound,
//! or at zero if it has no lower bound. A variable at its upper bound can only
//! decrease, which reverses its column and reduced cost in the dual ratio test.
//!
//! A dual pivot selects a basic variable outside its bounds. Dantzig selects the
//! largest violation. Bland selects the lowest basic column index. The entering
//! direction minimizes the cost per unit of repair, preserving dual feasibility.
//! The leaving variable stays at its violated bound. An entering variable that
//! crosses its opposite bound can leave on a later pivot. A blocked row proposes
//! a separating certificate. The same independent checks qualify both starts.
//!
//! # Two-phase simplex
//!
//! On a cold start, [`simplex`] builds a tableau in six steps:
//!
//! 1. Scale each coordinate by its finite positive bound width, and shift it by its scaled lower
//!    bound: `z = x / s - lower / s >= 0`. Equal unit ranges make the Dantzig rule compare the
//!    objective change per full range, not per caller unit.
//! 2. Split only a coordinate with lower bound negative infinity: `x = x_plus - x_minus`. It has
//!    no lower bound to shift by.
//! 3. Write finite upper bounds as rows, after the caller inequalities. A finite lower bound needs
//!    no row.
//! 4. Divide each row by its largest coefficient. The right-hand side is excluded, so a large
//!    bound keeps a small coefficient eligible.
//! 5. Add slack variables. Add artificial variables to the equalities and to the rows with a
//!    negative shifted right-hand side.
//! 6. Phase I minimizes the artificial sum to find a feasible basis. Cleanup removes artificial
//!    basic variables. Phase II minimizes the original objective.
//!
//! A reduced cost is material when it exceeds a relative threshold, or when its largest step can
//! change the objective materially. Ratios within the relative feasibility tolerance of the
//! minimum are ties; [`PivotRule`] selects the entering column and breaks the ties. Phase I skips
//! a column without a blocking row, because the artificial sum cannot decrease without limit;
//! Phase I therefore never proposes a ray. Pivots use plain Gauss-Jordan elimination without
//! refactorization, so rounding can accumulate over many pivots.
//!
//! The materiality test judges each column alone in the scaled tableau. The optimality
//! certificate of the endpoint checks (the weak-duality lower bound and the multiplier residuals,
//! below) can still reject the stop: several immaterial gains can add up past the gap tolerance,
//! and one immaterial gain can leave a caller multiplier with a material wrong sign. When Phase II
//! has no material column and this certificate fails, a certificate pivot enters the column with
//! the largest positive attainable gain (reduced cost times its largest ratio-test step), under
//! both pivot rules, and the phase continues. The phase stops when the certificate passes, when
//! no column has a positive gain, or when the pivot budget runs out after a failed certificate. In
//! each case the endpoint checks decide the status, also when the pivots exposed a material
//! column. A basis whose certificate passes gets no certificate pivot.
//!
//! **Guarded and plain tableaus.** The solve first runs a guarded tableau. It differs from the
//! textbook (plain) tableau in step 3 and in two guards that keep rounding out of the pivot
//! decisions:
//!
//! - Step 3: a finite upper bound that a caller row implies, by an exact check, needs no row.
//! - Pivot tolerance: an entry at or below `1e-11` times the largest magnitude of its column
//!   counts as zero. It cannot block the entering column or become a pivot, and it does not enter
//!   a recession ray. A division by such an entry would fill the tableau with values near
//!   `1 / eps`.
//! - A leaving row whose right-hand side rounding moved below zero leaves at zero. The entering
//!   variable thus never starts at a negative value that a small pivot magnifies.
//!
//! The pivot tolerance can also hide a true small entry. In `min -x` with `x, y >= 0`,
//! `2^-40 x + y <= 1`, and `-x + y <= 0`, the column of `x` is `[2^-40, -1]`, so the tolerance
//! hides its only blocking row. The guarded tableau proposes the ray `x = t`, the caller row
//! refuses it, and the guarded run returns `NumericalError`; the optimum is `x = 2^40`, `y = 0`.
//! Therefore, when the guarded run returns `NumericalError`, the solve runs the plain tableau
//! once, with its own full pivot budget. In the plain tableau every positive entry can block or
//! become a pivot, no right-hand side is reset, and every finite upper bound has a row. The plain
//! result replaces the guarded result only when it is `Optimal`, `Unbounded`, or `Infeasible`,
//! with the same certificates. A program that the plain tableau certifies thus keeps a certified
//! result, unless the guarded run uses up the pivot budget first. Tradeoff: a program that both
//! runs fail costs about two solves.
//!
//! **Endpoint checks.** The endpoint checks decide every status. Multipliers come from a separate
//! least-squares solve with the unmodified rows of the final basis. With tolerance `t`
//! ([`SimplexOptions::feasibility_tolerance`]) and coordinate scale `s`, the row allowance is
//! `t * (abs(b) + abs(A) * (abs(x) + s))` and the bound allowance is
//! `t * (s + abs(bound) + abs(x))`. The scale `s` is the positive finite bound width, or the
//! largest endpoint magnitude when the width overflows; a fixed or unbounded coordinate uses one.
//! Wide bounds therefore loosen the checks, and narrow bounds tighten them. The status rules:
//!
//! - `Optimal` needs a finite weak-duality lower bound that matches the tableau objective within
//!   [`SimplexOptions::optimality_tolerance`]. Without it, the status is `NumericalError`: a
//!   stopped basis does not prove that no improving direction exists.
//! - A guarded `Optimal` also needs each caller row within its own scale
//!   `t * (abs(b) + abs(A) * abs(x))`. A hidden true entry can stop the guarded run at a wrong
//!   basis, and a wide `s` can hide the row violation of its point. This check divides each row
//!   by its largest own term, `abs(b)` or `abs(A[j] * x[j])`, so no coordinate width enters it. A
//!   row whose own terms leave the floating-point range, or whose positive residual rounds to zero
//!   after this division, counts as violated. A failed check gives `NumericalError`, so the plain
//!   run follows. The plain run and the reported `feasible` and `evidence.primal_residual` use
//!   only the width-scaled allowance. Tradeoff: a correct guarded optimum whose row rounding
//!   exceeds the own-scale allowance costs one plain run.
//! - `Infeasible` needs a separating certificate that passes with the caller coefficients and
//!   right-hand sides. An uncertain certificate, such as a combined right-hand side within its
//!   cancellation error, gives `NumericalError`.
//! - `Unbounded` needs an origin that is feasible within rounding and an improving recession
//!   direction on the caller model whose row slopes have exact signs. Tradeoff: a computed
//!   direction rarely has an exact zero slope on a binding row with general real coefficients, so
//!   a truly unbounded problem with such a row can give `NumericalError`.
//!
//! # Active-set method
//!
//! With [`ActiveSetOptions`], [`solve_quadratic_program`] clips the supplied design to the bounds
//! and repairs an infeasible start with the Phase I simplex solver. It then keeps the independent
//! active rows as a working set `W`. A tangent step keeps these rows unchanged. The step goes to
//! the minimum of the quadratic model in the tangent space, or to the first blocking inactive
//! inequality. At a stationary point the solver releases an inequality whose multiplier has a
//! material negative sign ([`ActiveSetOptions::lagrange_tolerance`]).
//!
//! - One orthonormal row basis of the working set per iteration gives the blocking-row test and
//!   the default tangent basis ([`TangentBasis`]).
//! - When a shifted Cholesky factorization certifies clearly positive reduced curvature, it gives
//!   the Newton step. Otherwise, the solver uses symmetric eigenvectors of the reduced Hessian
//!   and resolves each positive curvature independently. It keeps tiny positive curvature when
//!   cancellation does not hide its sign.
//! - A descending direction defines a ray only after an exact floating-point expansion certifies
//!   zero curvature along it. Unresolved curvature gives `NumericalError`, not a false
//!   unbounded certificate. Unboundedness also needs an exactly feasible returned origin.
//! - The working-set multipliers solve `Wᵀλ = -(g + H p)`, where `p` is the tangent step, so they
//!   belong to the corrected point `x + p`. A small tangent step requests the KKT checks, and
//!   acceptance applies this small correction. A failed check of the corrected point gives
//!   `NumericalError`, with the failed certificate as its evidence.
//! - A trial that cannot change the represented point receives the same KKT checks before a
//!   `NoRepresentableProgress` stop. A proposed recession ray cannot use this path to claim
//!   optimality: the full tangent step must also leave the point unchanged, and no material
//!   multiplier may require a release.
//!
//! # Callback programs
//!
//! [`solve_linear_program_callbacks`] and [`solve_quadratic_program_callbacks`] accept an
//! objective callback and an optional constraint callback instead of coefficients. They recover
//! the coefficients from bounded probes ([`coefficients`](crate::coefficients)), optionally check
//! the recovered model on independent sample designs, and solve it. One final constraint callback
//! row then checks the returned design. A violated callback withdraws success and feasibility,
//! and changes an `Optimal` status to `Infeasible`. The certificates concern the recovered model.
//! Sampled validation does not prove that the callback is affine or quadratic.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod admm;
mod dual_simplex;
pub mod quadratic_evidence;
pub mod quadratic_interior_point;

pub use admm::{AdmmIteration, AdmmOptions};
pub use dual_simplex::SimplexBasis;
pub use quadratic_evidence::QuadraticOptimalityCertificate;
pub use quadratic_interior_point::{
    QuadraticInteriorPointIteration, QuadraticInteriorPointOptions,
};

use std::{cmp::Ordering, collections::VecDeque, time::Instant};

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::{DMatrix, DVector, Dyn, QR, SVD, SymmetricEigen};
use ndarray::{Array1, Array2, ArrayView1, Axis};

use crate::OptimizationStatus;
use crate::coefficients::{
    AffineCoefficients, CoefficientEvaluationCounts, CoefficientFunction, CoefficientProbeOptions,
    CoefficientRecovery, CoefficientRecoveryEvidence, CoefficientValidationEvidence, RowOperation,
    VALIDATION_ROWS, extract_affine_coefficients, extract_quadratic_coefficients,
    require_row_budget, validate_affine_coefficients, validate_quadratic_coefficients,
};

/// Inclusive variable bounds of a program. An endpoint can be infinite in the outward direction.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ProgramBounds {
    /// Inclusive lower endpoints. Negative infinity means no lower bound.
    pub lower: Array1<f64>,
    /// Inclusive upper endpoints. Positive infinity means no upper bound.
    pub upper: Array1<f64>,
}

impl ProgramBounds {
    /// Create bounds from lower and upper endpoint vectors.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when the vectors are empty or have different lengths, or when an
    /// endpoint is NaN, `lower = +inf`, `upper = -inf`, or `lower > upper`.
    pub fn new(lower: Array1<f64>, upper: Array1<f64>) -> Result<Self> {
        let bounds = Self { lower, upper };
        bounds.validate()?;
        Ok(bounds)
    }

    /// Copy the finite endpoints of a [`DesignBox`].
    pub fn from_design_box(bounds: &DesignBox) -> Self {
        Self {
            lower: bounds.lower().clone(),
            upper: bounds.upper().clone(),
        }
    }

    /// Copy the endpoints of [`PointBounds`](crate::PointBounds), including infinite endpoints.
    pub fn from_point_bounds(bounds: &crate::PointBounds) -> Self {
        Self {
            lower: bounds.lower().clone(),
            upper: bounds.upper().clone(),
        }
    }

    /// Create bounds `(-inf, +inf)` for `dimension` variables.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when `dimension` is zero.
    pub fn unbounded(dimension: usize) -> Result<Self> {
        Self::new(
            Array1::from_elem(dimension, f64::NEG_INFINITY),
            Array1::from_elem(dimension, f64::INFINITY),
        )
    }

    /// Check the bounds, for example after a direct field change.
    ///
    /// # Errors
    ///
    /// The same as [`ProgramBounds::new`].
    pub fn validate(&self) -> Result<()> {
        if self.lower.is_empty() || self.lower.len() != self.upper.len() {
            return invalid("program bounds must have equal positive dimensions");
        }
        if self.lower.iter().zip(&self.upper).any(|(&l, &u)| {
            l.is_nan() || u.is_nan() || l == f64::INFINITY || u == f64::NEG_INFINITY || l > u
        }) {
            return invalid("program bounds require ordered endpoints and only outward infinities");
        }
        Ok(())
    }
}

/// Finite affine constraints `Ax <= b` and `Ex = d`, one constraint per matrix row.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LinearConstraints {
    /// Matrix A of inequalities `Ax <= b`.
    pub inequality_matrix: Array2<f64>,
    /// Right-hand side b, with one entry per inequality row.
    pub inequality_rhs: Array1<f64>,
    /// Matrix E of equalities `Ex = d`.
    pub equality_matrix: Array2<f64>,
    /// Right-hand side d, with one entry per equality row.
    pub equality_rhs: Array1<f64>,
}

impl LinearConstraints {
    /// Create constraints. The column count of the inequality matrix sets the dimension.
    ///
    /// # Errors
    ///
    /// The same as [`LinearConstraints::validate`] with that dimension.
    pub fn new(
        inequality_matrix: Array2<f64>,
        inequality_rhs: Array1<f64>,
        equality_matrix: Array2<f64>,
        equality_rhs: Array1<f64>,
    ) -> Result<Self> {
        let constraints = Self {
            inequality_matrix,
            inequality_rhs,
            equality_matrix,
            equality_rhs,
        };
        constraints.validate(constraints.inequality_matrix.ncols())?;
        Ok(constraints)
    }

    /// Return zero-row constraints for a model with `dimension` variables.
    pub fn empty(dimension: usize) -> Self {
        Self {
            inequality_matrix: Array2::zeros((0, dimension)),
            inequality_rhs: Array1::zeros(0),
            equality_matrix: Array2::zeros((0, dimension)),
            equality_rhs: Array1::zeros(0),
        }
    }

    /// Check the constraints for a model with `dimension` variables.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when `dimension` is zero, a matrix does not have `dimension`
    /// columns, a right-hand side length differs from its row count, or a value is not finite.
    pub fn validate(&self, dimension: usize) -> Result<()> {
        if dimension == 0
            || self.inequality_matrix.ncols() != dimension
            || self.equality_matrix.ncols() != dimension
            || self.inequality_matrix.nrows() != self.inequality_rhs.len()
            || self.equality_matrix.nrows() != self.equality_rhs.len()
        {
            return invalid(
                "constraint matrices and right-hand sides must match the objective dimension",
            );
        }
        if self
            .inequality_matrix
            .iter()
            .chain(self.equality_matrix.iter())
            .chain(self.inequality_rhs.iter())
            .chain(self.equality_rhs.iter())
            .any(|x| !x.is_finite())
        {
            return invalid("constraint coefficients and right-hand sides must be finite");
        }
        Ok(())
    }
}

/// Linear program: minimize `linearᵀx + constant` subject to the constraints and the bounds.
#[derive(Clone, Debug)]
pub struct LinearProgram {
    /// Finite coefficients of `linearᵀx`.
    pub linear: Array1<f64>,
    /// Finite additive objective constant.
    pub constant: f64,
    /// Variable intervals.
    pub bounds: ProgramBounds,
    /// Caller-supplied inequality and equality rows.
    pub constraints: LinearConstraints,
    /// Distinct zero-based indices of variables restricted to integers.
    /// Each selected interval must contain an integer. The default empty list means all
    /// variables are continuous.
    pub integer_variables: Vec<usize>,
}

impl LinearProgram {
    /// Create a continuous program with zero constant and no constraint rows.
    ///
    /// # Errors
    ///
    /// The same as [`LinearProgram::validate`].
    pub fn new(linear: Array1<f64>, bounds: ProgramBounds) -> Result<Self> {
        let constraints = LinearConstraints::empty(linear.len());
        let program = Self {
            linear,
            constant: 0.0,
            bounds,
            constraints,
            integer_variables: Vec::new(),
        };
        program.validate()?;
        Ok(program)
    }

    /// Check every field.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid bounds ([`ProgramBounds::validate`]), a non-finite
    /// coefficient or constant, a `linear` length that differs from the bounds, or invalid
    /// constraints ([`LinearConstraints::validate`]). An integer index cannot repeat, exceed
    /// the last column index, or select an interval without an integer.
    pub fn validate(&self) -> Result<()> {
        validate_model(&self.linear, self.constant, &self.bounds, &self.constraints)?;
        if !self.has_integer_variables() {
            return Ok(());
        }
        let mut seen = vec![false; self.linear.len()];
        for &index in &self.integer_variables {
            if index >= seen.len() || seen[index] {
                return invalid(
                    "integer_variables must contain distinct in-range zero-based indices",
                );
            }
            seen[index] = true;
            if self.bounds.lower[index].ceil() > self.bounds.upper[index].floor() {
                return invalid("an integer variable has no integer value inside its bounds");
            }
        }
        Ok(())
    }

    /// Whether at least one variable must hold integer values.
    pub fn has_integer_variables(&self) -> bool {
        !self.integer_variables.is_empty()
    }

    /// Check that the program can use a continuous solver.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` naming `solver_name` when the program declares integer variables.
    pub fn require_continuous(&self, solver_name: &str) -> Result<()> {
        if self.has_integer_variables() {
            return invalid(&format!("{solver_name} does not support integer_variables"));
        }
        Ok(())
    }
}

/// Convex quadratic program: minimize `xᵀQx + linearᵀx + constant` subject to the constraints and
/// the bounds.
///
/// The Hessian is `Q + Qᵀ`, so pass half of a symmetric Hessian as `Q`. Only the symmetric part of
/// `Q` affects the objective. It must be positive semidefinite: nonnegative curvature in every
/// design direction.
#[derive(Clone, Debug)]
pub struct QuadraticProgram {
    /// Finite square coefficients `Q`, with one row and column per variable.
    pub quadratic: Array2<f64>,
    /// Finite linear coefficients.
    pub linear: Array1<f64>,
    /// Finite additive objective constant.
    pub constant: f64,
    /// Variable intervals.
    pub bounds: ProgramBounds,
    /// Caller-supplied inequality and equality rows.
    pub constraints: LinearConstraints,
}

impl QuadraticProgram {
    /// Create a program with zero constant and no constraint rows.
    ///
    /// # Errors
    ///
    /// The same as [`QuadraticProgram::validate`].
    pub fn new(quadratic: Array2<f64>, linear: Array1<f64>, bounds: ProgramBounds) -> Result<Self> {
        let constraints = LinearConstraints::empty(linear.len());
        let program = Self {
            quadratic,
            linear,
            constant: 0.0,
            bounds,
            constraints,
        };
        program.validate()?;
        Ok(program)
    }

    /// Check every field and the numerical convexity of `Q`.
    ///
    /// The convexity test scales the symmetric part of `Q` to a unit diagonal and accepts a
    /// smallest eigenvalue down to `-128 * eps * n`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid bounds, affine coefficients, or constraints, as in
    /// [`LinearProgram::validate`]. The same error occurs when `Q` is not a finite `n x n`
    /// matrix, has a negative diagonal entry, has a nonzero symmetric coefficient
    /// that rounds to zero, couples a zero diagonal entry to another variable, or fails the
    /// convexity test (including an overflow of the scaling).
    pub fn validate(&self) -> Result<()> {
        validate_model(&self.linear, self.constant, &self.bounds, &self.constraints)?;
        checked_quadratic(&self.quadratic, self.linear.len())?;
        Ok(())
    }
}

/// Rule that selects the entering column and breaks leaving-row ties in the simplex method.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PivotRule {
    /// Enter the largest material reduced cost. Keep the lowest tied leaving row.
    #[default]
    Dantzig,
    /// Enter the lowest-index material column. Keep the tied row with the lowest-index basic
    /// variable. This rule prevents cycling in exact arithmetic.
    Bland,
}

/// Options of [`simplex`].
///
/// The retention options (`retain_history`, `retain_tableau`, `history_limit`) never change the
/// pivots, the counts, or the result.
#[derive(Clone, Debug)]
pub struct SimplexOptions {
    /// Previous basis for the [bounded dual simplex](self#bounded-dual-simplex).
    /// Bounds and right-hand sides can change. New inequalities can follow the existing ones.
    /// A singular or dual-infeasible starting basis selects a cold start.
    /// A first pivot too small relative to its column also selects a cold start.
    /// The default `None` selects the two-phase method.
    pub warm_start: Option<SimplexBasis>,
    /// Pivot limit, shared by Phase I, artificial-variable cleanup, and Phase II. Zero is valid.
    /// Default: `100`.
    pub max_iterations: usize,
    /// Pivot rule. Default: [`PivotRule::Dantzig`].
    pub pivot_rule: PivotRule,
    /// Positive finite relative tolerance of the caller-coordinate residuals, with the
    /// bound-width scales of the [module docs](self#two-phase-simplex). It also sets the Phase I
    /// artificial-sum limit, the ratio-tie allowance, and the cleanup pivot threshold.
    /// Default: `1e-10`.
    pub feasibility_tolerance: f64,
    /// Positive finite relative tolerance of dual feasibility, stationarity, and the objective
    /// gap. It also sets the threshold of a material reduced cost. Default: `1e-10`.
    pub optimality_tolerance: f64,
    /// Keep a [`ProgramIteration`] record of each completed pivot. False keeps no record,
    /// whatever `history_limit` holds. Default: `true`.
    pub retain_history: bool,
    /// Keep the final constraint tableau and the tableau in each retained record. Default: `true`.
    ///
    /// One tableau holds `(rows + 1) * (columns + 1)` numbers. False sets `tableau: None` in the
    /// records, which keeps their memory small.
    pub retain_tableau: bool,
    /// Largest number of retained records; the newest records are kept, with their absolute
    /// iteration numbers. `Some(0)` keeps no record. Default: `None` (keep every record).
    pub history_limit: Option<usize>,
}

impl Default for SimplexOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            warm_start: None,
            max_iterations: 100,
            pivot_rule: PivotRule::Dantzig,
            feasibility_tolerance: 1e-10,
            optimality_tolerance: 1e-10,
            retain_history: true,
            retain_tableau: true,
            history_limit: None,
        }
    }
}

impl SimplexOptions {
    /// Check the option domains.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an invalid basis or a tolerance that is not finite and positive.
    pub fn validate(&self) -> Result<()> {
        if let Some(basis) = &self.warm_start {
            basis.validate()?;
        }
        positive_controls(&[
            ("feasibility_tolerance", self.feasibility_tolerance),
            ("optimality_tolerance", self.optimality_tolerance),
        ])
    }
}

/// Construction of the orthonormal tangent basis in [`solve_quadratic_program`].
///
/// A tangent basis `Z` spans every direction that keeps the working rows `W` unchanged: `W Z = 0`.
/// The reduced Hessian `Zᵀ H Z` and the projected gradient `Zᵀ g` define each tangent step. Both
/// variants keep the Gram-Schmidt independence test of the working rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TangentBasis {
    /// Project each coordinate axis against the Gram-Schmidt row basis and the accepted tangent columns, twice.
    /// This costs about `4 n³` operations per iteration for `n` coordinates.
    #[default]
    GramSchmidt,
    /// Take the last `n - k` columns of the full orthogonal factor of one Householder QR of `Wᵀ` (`n x k`).
    /// The same factor also gives the working-set multipliers. This costs about `4 n² k` operations per iteration.
    /// Tradeoff: it is another orthonormal basis of the same tangent space, so the reduced Hessian, the steps,
    /// and the multipliers change by rounding. For an active bound row, Gram-Schmidt keeps the other coordinate axes
    /// exactly, but the Householder columns have rounding-level components across the row. A step can then leave the
    /// bound by a rounding-level amount and need one more working-set change. The active-set history, the iteration
    /// count, and in a near-degenerate model the status can therefore differ from the default.
    Householder,
}

/// Options of [`solve_quadratic_program`].
#[derive(Clone, Debug)]
pub struct ActiveSetOptions {
    /// Largest number of attempted tangent steps and working-set releases. Default: `100`.
    pub max_iterations: usize,
    /// Largest number of simplex pivots that repair an infeasible start. Default: `100`.
    pub feasibility_max_iterations: usize,
    /// Positive finite relative tolerance of the caller-coordinate constraints. Default: `1e-10`.
    pub feasibility_tolerance: f64,
    /// Positive finite relative tolerance of the KKT residuals and the duality gap. It does not
    /// decide working-set releases; `lagrange_tolerance` does. Default: `1e-10`.
    pub optimality_tolerance: f64,
    /// Positive finite multiplier-sign tolerance. Default: `1e-10`.
    ///
    /// At a stationary working-set point, an active inequality is released when its negative multiplier
    /// contribution exceeds this value times the gradient-balance terms of a coordinate.
    /// For active row `k` and coordinate `j`, the contribution is `max(0, -lambda_k) |W_kj|`, and the
    /// gradient-balance terms are `s_j = (|H| |x|)_j + |c_j| + (|Wᵀ| |lambda|)_j`. Here `H` is the Hessian,
    /// `c` the linear coefficients, and `W` the working rows after the solver's row normalization.
    /// The solver releases the row with the largest severity `max_j contribution_kj / s_j` above this
    /// tolerance, and keeps every row when no severity exceeds it.
    /// The test compares contributions, not raw multipliers, so it keeps its meaning when the objective
    /// or a row is rescaled. It is independent of `optimality_tolerance`, which sets the KKT residual and
    /// gap checks. A kept row whose negative multiplier fails those checks makes the final certificate fail,
    /// so a larger value can turn an `Optimal` result into `NumericalError` or `NoRepresentableProgress`.
    pub lagrange_tolerance: f64,
    /// Relative rank threshold of working-set row independence, in `(0, 1)`. Default: `1e-12`.
    pub rank_tolerance: f64,
    /// Construction of the tangent basis. Default: [`TangentBasis::GramSchmidt`].
    pub tangent_basis: TangentBasis,
    /// Keep a [`ProgramIteration`] record of each attempted iteration. Default: `true`.
    pub retain_history: bool,
}

impl Default for ActiveSetOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            feasibility_max_iterations: 100,
            feasibility_tolerance: 1e-10,
            optimality_tolerance: 1e-10,
            lagrange_tolerance: 1e-10,
            rank_tolerance: 1e-12,
            tangent_basis: TangentBasis::GramSchmidt,
            retain_history: true,
        }
    }
}

impl ActiveSetOptions {
    /// Check the option domains.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when a tolerance is not finite and positive, or when
    /// `rank_tolerance >= 1`. The message names the first invalid field, for example
    /// `lagrange_tolerance must be finite and positive`.
    pub fn validate(&self) -> Result<()> {
        positive_controls(&[
            ("feasibility_tolerance", self.feasibility_tolerance),
            ("optimality_tolerance", self.optimality_tolerance),
            ("lagrange_tolerance", self.lagrange_tolerance),
            ("rank_tolerance", self.rank_tolerance),
        ])?;
        if self.rank_tolerance >= 1.0 {
            return invalid("rank_tolerance must be less than one");
        }
        Ok(())
    }
}

/// Karush-Kuhn-Tucker (KKT) residuals of the returned point, computed with the caller model.
///
/// The [module docs](self#certificates) define the conditions. Each residual is dimensionless,
/// scaled by the magnitudes of its defining terms.
#[derive(Clone, Debug, serde::Serialize)]
pub struct KktEvidence {
    /// Largest relative equality, inequality, or bound violation. Simplex scales it with the
    /// bound widths; the quadratic solver uses a unit floor in the scale.
    pub primal_residual: f64,
    /// Relative infinity norm of `gradient + Aᵀλ + Eᵀν - lower + upper`.
    pub stationarity_residual: Option<f64>,
    /// Maximum relative negative inequality or bound multiplier.
    pub dual_residual: Option<f64>,
    /// Maximum relative product of inequality multiplier and unused constraint allowance.
    pub complementarity_residual: Option<f64>,
    /// Objective lower bound, in caller units. Simplex uses the weak-duality bound of its final
    /// basis. The quadratic solver uses a convex tangent bound, when finite variable bounds permit
    /// its calculation.
    pub dual_lower_bound: Option<f64>,
    /// Candidate objective minus the lower bound; absent when the bound is unavailable.
    pub duality_gap: Option<f64>,
}

/// One completed program iteration in caller coordinates.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ProgramIteration {
    /// One-based count of completed iterations.
    pub iteration: usize,
    /// Simplex phases I and II use 1 and 2. Active set uses 3, interior point 4,
    /// and the alternating direction method of multipliers (ADMM) 5.
    pub phase: u8,
    /// Current candidate in caller coordinates.
    pub point: Array1<f64>,
    /// Objective at `point`, or `None` when its arithmetic overflowed.
    pub objective_value: Option<f64>,
    /// Indices of the working inequalities. The index order is the caller rows, then the finite
    /// upper bounds, then the finite lower bounds.
    pub active_inequalities: Vec<usize>,
    /// Simplex basis columns, or an empty vector for quadratic iterations.
    /// Cold order is design coordinates, one `x_minus` per free coordinate, slacks, and artificial variables.
    /// Dual pivots use the column order of [`SimplexBasis`].
    pub basis: Vec<usize>,
    /// Upper bound choices as in [`SimplexBasis`] for dual pivots. Otherwise `None`.
    pub at_upper: Option<Vec<bool>>,
    /// Accepted direction multiplier, including zero for a working-set release.
    pub step_size: f64,
    /// Simplex tableau after this pivot, when [`SimplexOptions::retain_tableau`] keeps it.
    ///
    /// Rows are the remaining constraint rows in the order of `basis`, then the reduced-cost row of
    /// the phase, so the row count is `basis.len() + 1`. Columns are the tableau columns (Phase I
    /// includes the artificial columns), then the right-hand side. The values are in the scaled,
    /// shifted, and split coordinates of the [module docs](self#two-phase-simplex), with the
    /// guarded or plain rules of a cold run. Dual pivots use caller coordinates.
    /// `None` for active-set records and when the tableau is
    /// not retained.
    pub tableau: Option<Array2<f64>>,
    /// Homogeneous predictor-corrector diagnostics, only for phase 4.
    pub interior_point: Option<QuadraticInteriorPointIteration>,
    /// Splitting diagnostics, only for phase 5.
    pub admm: Option<AdmmIteration>,
}

/// Separating certificate of an infeasible affine model.
///
/// The multipliers combine the caller rows into `g' x <= R`, which holds for every feasible `x`.
/// The minimum of `g' x` over the box exceeds `R`, which contradicts simultaneous feasibility.
/// The certificate has no bound multipliers, because this minimum already uses the bounds. A bound added to the row cannot raise it.
/// The solver evaluates both results with the caller coefficients and right-hand sides, not with the scaled tableau.
/// A coordinate without a finite bound in the descending direction of `g[j]` needs an exactly zero `g[j]`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct InfeasibilityCertificate {
    /// Nonnegative multipliers for caller inequality rows.
    pub inequality_multipliers: Array1<f64>,
    /// Unrestricted multipliers for caller equality rows.
    pub equality_multipliers: Array1<f64>,
    /// Positive contradiction `min(g' x) - R` over the box in caller units.
    /// It exceeds the cancellation error of `R` and of each coefficient that reaches a bound.
    pub contradiction: f64,
}

/// One Phase I multiplier candidate that the simplex method built and tested as an infeasibility
/// proof.
///
/// The solver lists the candidates in build order: the plain basis dual, then the dual with a small coefficient margin.
/// The multipliers are the ones that the verifier tested: the short-grid form for the plain candidate, the unrounded
/// form for the margin candidate. So `contradiction` and
/// `stationarity_residual` can be recomputed from the listed multipliers alone. The short-grid form divides the
/// unrounded multipliers by one positive scalar (the smallest significant magnitude), rounds each ratio to a multiple
/// of `2^-20`, and sets each entry of magnitude at most `2^-30` of the largest one to zero. It is therefore close to
/// a positive multiple of the unrounded multipliers, but in general not exactly one, and its contradiction is in
/// those rescaled units.
#[derive(Clone, Debug, serde::Serialize)]
pub struct InfeasibilityCandidate {
    /// Separation `rhs' y` of the scaled Phase-I rows for the unrounded dual `y`, in native tableau units.
    /// A proof needs a separation above the optimality tolerance.
    pub separation: f64,
    /// Nonnegative multipliers of the caller inequality rows, in caller units, as tested.
    pub inequality_multipliers: Array1<f64>,
    /// Unrestricted multipliers of the caller equality rows, in caller units, as tested.
    pub equality_multipliers: Array1<f64>,
    /// Verified positive contradiction of these multipliers; `None` when the proof failed or did not run.
    pub contradiction: Option<f64>,
    /// Largest `abs(g[j]) / sum_i(abs(A[i, j]) * abs(y[i]))` over the coordinates without a finite bound in the
    /// descending direction of the rounded combined coefficient `g[j]`. Such a coordinate must cancel exactly for a
    /// proof. Zero means that no such coordinate exists; a positive value shows how far the multipliers were from
    /// cancelling there. `None` when the verifier did not compute it: the separation test failed, a right-hand-side
    /// product was unsafe, or a combined value was not finite. The residual does not change the verdict.
    pub stationarity_residual: Option<f64>,
}

/// Candidate and status evidence from [`simplex`], [`solve_linear_interior_point`],
/// or [`solve_quadratic_program`].
///
/// The multipliers satisfy `gradient + Aᵀλ + Eᵀν - lower + upper = 0`, in caller units. A
/// representable multiplier is finite. A multiplier beyond the floating-point range is infinite;
/// its KKT residuals are then unavailable, and the status is `NumericalError`. After a plain
/// simplex run ([module docs](self#two-phase-simplex)), every field describes that run, except
/// `n_iterations`, `message`, and `elapsed_seconds`, which cover both runs.
#[derive(Clone, Debug)]
pub struct ProgramResult {
    /// Reusable caller-coordinate basis of a simplex optimum, independent of history retention.
    pub basis: Option<SimplexBasis>,
    /// Constraint tableau in caller units, when a basis is available and the solve is finite.
    /// Let `M` be the supplied inequality and equality rows with an identity matrix appended.
    /// The rows solve `M[:, basis.columns] * tableau = [M, rhs]`. The last column still
    /// includes contributions from nonbasic variables at nonzero bounds.
    /// [`SimplexOptions::retain_tableau`] controls retention.
    pub tableau: Option<Array2<f64>>,
    /// Finite candidate in caller coordinates. See `feasible` for the primal check.
    pub point: Array1<f64>,
    /// Simplex: the tableau origin, which is the lower bound, or zero clipped to the upper bound
    /// of a free coordinate. A warm start reports its initial basic design clipped to the bounds.
    /// Other methods clip the start. Active set also repairs it if needed.
    pub initial_point: Array1<f64>,
    /// Active set: the simplex solve that repaired an infeasible start, in scaled displacement
    /// coordinates. Its certificates apply to `preparation_program`. `None` when no repair ran.
    pub preparation_result: Option<Box<ProgramResult>>,
    /// The scaled displacement model of `preparation_result`, to check its certificates.
    pub preparation_program: Option<Box<LinearProgram>>,
    /// Objective at `point`, or `None` when its arithmetic overflowed.
    pub objective_value: Option<f64>,
    /// Termination reason. History retention does not change it.
    pub status: OptimizationStatus,
    /// True for a verified optimum or ADMM convergence. ADMM residual tolerances
    /// can be looser than the primal check, so inspect `feasible` separately.
    pub success: bool,
    /// Feasibility of `point` in the caller model. `None` when simplex stopped during Phase I.
    pub feasible: Option<bool>,
    /// Human-readable numerical evidence and limitations.
    pub message: String,
    /// Completed iterations, including any removed from history.
    pub n_iterations: usize,
    /// Attempted predictor-corrector pairs or ADMM splitting steps and polishing solves.
    /// Simplex and active set count their iterations separately and report zero here.
    pub subproblems: usize,
    /// Infinity norm of the primal residual in caller units, when available.
    pub primal_residual: Option<f64>,
    /// Infinity norm of the stationarity residual in caller units, when available.
    pub dual_residual: Option<f64>,
    /// Checked convex gap for an interior-point or polished ADMM optimum.
    pub optimality_certificate: Option<QuadraticOptimalityCertificate>,
    /// Verified improving direction without a verified feasible origin.
    /// Only present for `DualInfeasible`.
    pub dual_infeasibility_ray: Option<Array1<f64>>,
    /// Phase I simplex pivots, including the repair of an active-set start.
    pub phase_one_iterations: usize,
    /// Final artificial sum, when a Phase I was needed.
    pub phase_one_objective: Option<f64>,
    /// Multipliers of the caller inequality rows only.
    pub inequality_multipliers: Array1<f64>,
    /// Multipliers of the caller equality rows only.
    pub equality_multipliers: Array1<f64>,
    /// One nonnegative lower-bound multiplier per coordinate; zero for an absent bound.
    pub lower_bound_multipliers: Array1<f64>,
    /// One nonnegative upper-bound multiplier per coordinate; zero for an absent bound.
    /// The guarded simplex tableau also gives zero to a bound that one caller row implies, because
    /// that row then carries the multiplier. The plain tableau has a row, and thus a multiplier,
    /// for every finite bound.
    pub upper_bound_multipliers: Array1<f64>,
    /// Tight-row mask, in the order caller inequalities, upper bounds of all coordinates, lower
    /// bounds of all coordinates. An infinite bound is never tight. A tight row can have a zero
    /// multiplier. ADMM compares the absolute residual with its feasibility tolerance.
    /// Interior point scales that tolerance by one plus the absolute right-hand side
    /// and the sum of absolute row products. Both use the original row units.
    pub active_inequalities: Array1<bool>,
    /// KKT residuals of `point` and an optional objective lower bound.
    pub evidence: KktEvidence,
    /// Verified improving recession direction from `point`. Simplex accepts a `point` that is
    /// feasible within rounding; the active-set solver requires an exactly feasible `point`. `None`
    /// when the origin or direction evidence is not available.
    pub unbounded_ray: Option<Array1<f64>>,
    /// Separating certificate of an `Infeasible` result. It equals the multipliers and the
    /// contradiction of the last listed candidate when that candidate is verified.
    pub infeasibility_certificate: Option<InfeasibilityCertificate>,
    /// Phase I multiplier candidates in build order, with their verdicts, zero to two entries.
    /// Empty unless Phase I ended stationary with a positive artificial sum, and empty for
    /// active-set results.
    pub infeasibility_candidates: Vec<InfeasibilityCandidate>,
    /// Smallest eigenvalue of the symmetric part of `Q` scaled to a unit diagonal, when `Q` is
    /// nonzero.
    pub minimum_scaled_eigenvalue: Option<f64>,
    /// Wall-clock seconds of this solver call.
    pub elapsed_seconds: f64,
    /// Retained records. Empty when history is disabled.
    pub history: Vec<ProgramIteration>,
}

/// Keep normalized inequality/equality rows and their original-unit conversion factors.
struct ConstraintModel {
    a: DMatrix<f64>,
    b: DVector<f64>,
    e: DMatrix<f64>,
    d: DVector<f64>,
    inequality_scale: Vec<f64>,
    equality_scale: Vec<f64>,
    locations: Vec<BoundLocation>,
}

/// Identify the original row or coordinate represented by one combined inequality.
#[derive(Clone, Copy)]
enum BoundLocation {
    Inequality(usize),
    Upper(usize),
    Lower(usize),
}

/// Identify the caller row or coordinate bound represented by one tableau inequality row.
#[derive(Clone, Copy)]
enum SimplexRow {
    Inequality(usize),
    Upper(usize),
}

/// Hold one linear program in the nonnegative form that the simplex tableau requires.
///
/// The tableau variables are `z = x / s - lower / s` for a coordinate with a finite lower bound.
/// A free coordinate, which has lower bound negative infinity, uses `x = x_plus - x_minus` and the scale one.
/// The columns are `n` design columns, one `x_minus` column per free coordinate, one slack per inequality row, and the artificial columns.
struct SimplexModel {
    /// Free coordinates in ascending order. Column `n + k` holds `x_minus` of `free[k]`.
    free: Vec<usize>,
    /// Positive coordinate scale `s`, with one entry per caller coordinate.
    scale: Array1<f64>,
    /// Shift `lower / s`, or zero for a free coordinate.
    scaled_lower: Array1<f64>,
    /// Meaning of each tableau inequality row. Equality rows follow these rows.
    locations: Vec<SimplexRow>,
    /// Largest coefficient of each row after coordinate scaling, or one for a zero row.
    row_scale: Vec<f64>,
    /// Plus one, or minus one for a row that changed sign to get a nonnegative right-hand side.
    signs: Vec<f64>,
    /// Number of design and `x_minus` columns.
    design_columns: usize,
    /// First artificial column, which equals the number of real columns.
    first_artificial: usize,
    /// Transformed rows with all real and artificial columns. Pivots do not change this matrix.
    matrix: DMatrix<f64>,
    /// Nonnegative transformed right-hand sides. Pivots do not change this vector.
    rhs: DVector<f64>,
    /// Basic slack or artificial column of each row before the first pivot.
    initial_basis: Vec<usize>,
    /// Phase II cost of each column in tableau units.
    cost: DVector<f64>,
    /// Largest scaled objective coefficient, or one for a zero objective.
    objective_scale: f64,
}

/// Keep the current simplex rows, the objective row of the phase, and the explicit basis.
struct Tableau {
    /// Constraint rows, then the reduced-cost row. The final column holds the right-hand side.
    rows: DMatrix<f64>,
    /// Basic column of each remaining constraint row. Cleanup can delete a redundant row.
    basis: Vec<usize>,
    /// Output buffer of the next pivot. After a successful pivot it holds the previous rows.
    /// Its shape follows `rows`, so a pivot allocates only after the shape changed.
    scratch: DMatrix<f64>,
}

/// Select the tableau rules for one run of [`simplex`].
///
/// The guarded tableau keeps rounding out of the pivot decisions, and it drops implied bound rows.
/// The plain tableau is the textbook tableau. It is the fallback run, because a guard can hide a true small entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableauRules {
    /// The pivot tolerance, the reset of a negative leaving right-hand side, and no row for an implied upper bound.
    /// Its `Optimal` decision also needs each caller row within the row's own scale ([`simplex_own_scale_violation`]).
    Guarded,
    /// Every positive entry can block or become a pivot, no right-hand side is reset, and every finite upper bound has a row.
    Plain,
}

impl TableauRules {
    /// Return the share of a column's largest entry at or below which an entry counts as zero.
    ///
    /// Output is [`PIVOT_TOLERANCE`] for the guarded tableau and zero for the plain tableau.
    /// With zero, the floor of every column is zero, so every positive entry can block.
    fn pivot_tolerance(self) -> f64 {
        match self {
            Self::Guarded => PIVOT_TOLERANCE,
            Self::Plain => 0.0,
        }
    }
}

/// Share the inputs, the tableau rules, the pivot count, and the retained history across all phases of one solve.
struct SimplexRun<'a> {
    model: &'a SimplexModel,
    program: &'a LinearProgram,
    options: &'a SimplexOptions,
    rules: TableauRules,
    pivots: usize,
    /// Original equality indices whose artificial columns leave during row deletion.
    redundant_equalities: Vec<usize>,
    /// Retained pivot records, at most `options.history_limit` of them, oldest first.
    history: VecDeque<ProgramIteration>,
}

/// Describe a simplex phase endpoint without assigning mathematical success prematurely.
enum PhaseEnd {
    Stationary,
    Limit,
    Ray(DVector<f64>),
    Numerical,
}

/// Options that select the convex quadratic program algorithm.
#[derive(Clone, Copy, Debug)]
pub enum QuadraticProgramMethod<'a> {
    /// Active set with simplex start repair.
    ActiveSet(&'a ActiveSetOptions),
    /// Homogeneous predictor-corrector method.
    InteriorPoint(&'a QuadraticInteriorPointOptions),
    /// Alternating direction method of multipliers.
    Admm(&'a AdmmOptions),
}

impl<'a> From<&'a ActiveSetOptions> for QuadraticProgramMethod<'a> {
    fn from(options: &'a ActiveSetOptions) -> Self {
        Self::ActiveSet(options)
    }
}

impl<'a> From<&'a QuadraticInteriorPointOptions> for QuadraticProgramMethod<'a> {
    fn from(options: &'a QuadraticInteriorPointOptions) -> Self {
        Self::InteriorPoint(options)
    }
}

impl<'a> From<&'a AdmmOptions> for QuadraticProgramMethod<'a> {
    fn from(options: &'a AdmmOptions) -> Self {
        Self::Admm(options)
    }
}

/// Minimize a continuous linear program with the dense simplex method.
///
/// Use the [two-phase method](self#two-phase-simplex) for a cold start.
/// Set [`SimplexOptions::warm_start`] for a [dual warm start](self#bounded-dual-simplex).
///
/// # Errors
///
/// Returns `InvalidInput` for declared integer variables, an invalid program
/// ([`LinearProgram::validate`]), or invalid options. Returns `Numerical` when coordinate
/// scaling moves a coefficient outside the floating-point range.
pub fn simplex(program: &LinearProgram, options: &SimplexOptions) -> Result<ProgramResult> {
    let started = Instant::now();
    program.require_continuous("simplex")?;
    program.validate()?;
    options.validate()?;
    if let Some(start) = &options.warm_start
        && let Some(mut result) = dual_simplex::solve(program, options, start)?
    {
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    }
    let mut result = simplex_run(program, options, TableauRules::Guarded)?;
    if result.status == OptimizationStatus::NumericalError {
        let plain = simplex_run(program, options, TableauRules::Plain)?;
        if matches!(
            plain.status,
            OptimizationStatus::Optimal
                | OptimizationStatus::Unbounded
                | OptimizationStatus::Infeasible
        ) {
            let guarded_pivots = result.n_iterations;
            let guarded_message = std::mem::take(&mut result.message);
            result = plain;
            result.n_iterations = result.n_iterations.saturating_add(guarded_pivots);
            result.message = format!(
                "{} The plain tableau gave this result, because the guarded tableau returned NumericalError after {guarded_pivots} pivots: {guarded_message}",
                result.message
            );
        }
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Solve a feasible-direction program with one pivot allowance for the default cold start.
///
/// At a degenerate vertex, a small reduced cost can require a zero-length pivot
/// before the next basis exposes descent. Tighter tolerances can reveal this pivot,
/// but can also reject an otherwise qualified endpoint. Try them only after numerical failure.
pub(crate) fn stationarity_simplex(
    program: &LinearProgram,
    options: &SimplexOptions,
) -> Result<ProgramResult> {
    let defaults = SimplexOptions::default();
    if options.warm_start.is_some()
        || options.feasibility_tolerance != defaults.feasibility_tolerance
        || options.optimality_tolerance != defaults.optimality_tolerance
    {
        return simplex(program, options);
    }
    let started = Instant::now();
    program.validate()?;
    let mut result = simplex_run(program, options, TableauRules::Guarded)?;
    let mut retry = options.clone();
    for (rules, description) in [
        (TableauRules::Plain, "the plain tableau"),
        (TableauRules::Guarded, "tighter simplex tolerances"),
    ] {
        if result.status != OptimizationStatus::NumericalError
            || result.n_iterations >= options.max_iterations
        {
            break;
        }
        retry.max_iterations = options.max_iterations - result.n_iterations;
        if matches!(rules, TableauRules::Guarded) {
            retry.feasibility_tolerance /= 10.;
            retry.optimality_tolerance /= 10.;
        }
        let previous = result;
        result = simplex_run(program, &retry, rules)?;
        for record in &mut result.history {
            record.iteration += previous.n_iterations;
        }
        result.n_iterations += previous.n_iterations;
        result.phase_one_iterations += previous.phase_one_iterations;
        result.message = format!(
            "{} Retried with {description} after a numerical failure. {}",
            result.message, previous.message
        );
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Minimize a continuous linear program with the homogeneous interior-point method.
///
/// The solver starts at zero clipped to the bounds and uses a quadratic model with zero curvature.
///
/// # Errors
/// The errors of [`solve_linear_interior_point_with_progress`].
pub fn solve_linear_interior_point(
    program: &LinearProgram,
    options: &QuadraticInteriorPointOptions,
) -> Result<ProgramResult> {
    solve_linear_interior_point_with_progress(program, options, &mut |_| false)
}

/// Solve a continuous linear program with the interior-point method and observe each step.
///
/// The observer sees every predictor-corrector pair, even without retained history.
/// Returning true requests a stop.
///
/// # Errors
/// Returns `InvalidInput` for declared integer variables. Other errors match
/// [`solve_quadratic_program_with_progress`].
pub fn solve_linear_interior_point_with_progress(
    program: &LinearProgram,
    options: &QuadraticInteriorPointOptions,
    progress: &mut dyn FnMut(&ProgramIteration) -> bool,
) -> Result<ProgramResult> {
    program.require_continuous("solve_linear_interior_point_with_progress")?;
    program.validate()?;
    let n = program.linear.len();
    let quadratic = QuadraticProgram {
        quadratic: Array2::zeros((n, n)),
        linear: program.linear.clone(),
        constant: program.constant,
        bounds: program.bounds.clone(),
        constraints: program.constraints.clone(),
    };
    solve_quadratic_program_with_progress(&quadratic, Array1::zeros(n).view(), options, progress)
}

/// Run the two-phase simplex once with one set of tableau rules, and qualify its endpoint.
///
/// Inputs are a validated program, validated options, and the tableau rules. Output is the qualified result of this run.
/// `elapsed_seconds` stays zero, because [`simplex`] times the whole solve.
/// An `Err` reports a coefficient that coordinate scaling moves outside the floating-point range.
fn simplex_run(
    program: &LinearProgram,
    options: &SimplexOptions,
    rules: TableauRules,
) -> Result<ProgramResult> {
    let n = program.linear.len();
    let model = simplex_model(program, rules)?;
    let mut tableau = initial_tableau(&model);
    let mut result = empty_result(n, &program.constraints);
    result.initial_point = simplex_origin(&program.bounds);
    let mut run = SimplexRun {
        model: &model,
        program,
        options,
        rules,
        pivots: 0,
        redundant_equalities: Vec::new(),
        history: VecDeque::new(),
    };
    let mut endpoint = PhaseEnd::Stationary;
    if model.rhs.iter().any(|value| !value.is_finite()) {
        result.message =
            "A right-hand side left the floating-point range after row scaling and the lower-bound shift.".into();
        endpoint = PhaseEnd::Numerical;
    } else if model.first_artificial < model.matrix.ncols() {
        let phase_one = DVector::from_fn(model.matrix.ncols(), |j, _| {
            if j >= model.first_artificial {
                1.0
            } else {
                0.0
            }
        });
        set_objective_row(&mut tableau, &phase_one);
        // The Phase I objective sums artificial variables in row-scaled units.
        endpoint = simplex_phase(&mut tableau, &mut run, 1, 1.0);
        result.phase_one_iterations = run.pivots;
        let artificial_sum = tableau_objective(&tableau);
        result.phase_one_objective = Some(artificial_sum);
        // Phase I never returns a ray, because the sum of nonnegative artificial variables has the lower limit zero.
        if matches!(endpoint, PhaseEnd::Stationary)
            && artificial_sum > options.feasibility_tolerance
        {
            result.infeasibility_candidates = separating_certificate(
                &model,
                &tableau,
                &phase_one,
                program,
                options.optimality_tolerance,
            );
            result.infeasibility_certificate =
                result
                    .infeasibility_candidates
                    .last()
                    .and_then(|candidate| {
                        candidate
                            .contradiction
                            .map(|contradiction| InfeasibilityCertificate {
                                inequality_multipliers: candidate.inequality_multipliers.clone(),
                                equality_multipliers: candidate.equality_multipliers.clone(),
                                contradiction,
                            })
                    });
            result.status = if result.infeasibility_certificate.is_some() {
                OptimizationStatus::Infeasible
            } else {
                OptimizationStatus::NumericalError
            };
            result.message = if result.infeasibility_certificate.is_some() {
                "Phase I found positive artificial mass, and a separating certificate passed against the caller rows."
            } else {
                "Positive Phase-I objective lacked a separating certificate that passes against the caller rows."
            }
            .into();
            endpoint = PhaseEnd::Numerical;
        } else if matches!(endpoint, PhaseEnd::Stationary) {
            endpoint = remove_artificial_basis(&mut tableau, &mut run);
            result.phase_one_iterations = run.pivots;
        }
    }
    let phase_two_started = matches!(endpoint, PhaseEnd::Stationary);
    if phase_two_started {
        let artificial_count = model.matrix.ncols() - model.first_artificial;
        if artificial_count > 0 {
            tableau.rows = std::mem::replace(&mut tableau.rows, DMatrix::zeros(0, 0))
                .remove_columns(model.first_artificial, artificial_count);
        }
        set_objective_row(&mut tableau, &model.cost);
        endpoint = simplex_phase(&mut tableau, &mut run, 2, 1.0 / model.objective_scale);
    }
    let SimplexRun {
        pivots,
        history,
        redundant_equalities,
        ..
    } = run;
    result.history = history.into();
    result.n_iterations = pivots;
    let dual_bound = simplex_endpoint_evidence(&mut result, &model, program, options, &tableau);
    let primal_feasible = result.point.iter().all(|v| v.is_finite())
        && result.evidence.primal_residual <= options.feasibility_tolerance;
    result.feasible = phase_two_started.then_some(primal_feasible);
    if result.infeasibility_certificate.is_none() {
        match endpoint {
            PhaseEnd::Stationary => {
                if result.evidence.dual_lower_bound.is_none() {
                    result.status = OptimizationStatus::NumericalError;
                    result.message =
                        "The simplex basis stopped improving, but no finite dual lower bound could be verified.".into();
                } else if basic_reduced_costs_vanish(&tableau, options.optimality_tolerance)
                    && qualified_residuals(&result, options.optimality_tolerance)
                    && simplex_gap_closed(
                        &model,
                        &design_values(&model, &tableau),
                        dual_bound,
                        options.optimality_tolerance,
                    )
                {
                    // The pivot tolerance can hide a true small entry, so the guarded run can stop at a wrong basis.
                    // The width term of a wide coordinate can then hide the row violation of that point.
                    // A guarded optimum therefore also needs every caller row within the row's own scale.
                    if rules == TableauRules::Plain
                        || simplex_own_scale_violation(&result.point, &program.constraints)
                            <= options.feasibility_tolerance
                    {
                        result.status = OptimizationStatus::Optimal;
                        result.message = "Original-model feasibility, multiplier signs, stationarity, complementarity, and the dual lower bound passed.".into();
                    } else {
                        result.status = OptimizationStatus::NumericalError;
                        result.message = "The guarded basis passed the endpoint checks, but its point violates a caller row by more than the feasibility tolerance times the row's own scale.".into();
                    }
                } else {
                    result.status = OptimizationStatus::NumericalError;
                    result.message = "The simplex basis stopped improving, but independent endpoint checks did not qualify optimality.".into();
                }
            }
            PhaseEnd::Limit => {
                result.status = OptimizationStatus::MaxIterations;
                result.message = "The shared simplex pivot budget was exhausted.".into();
            }
            PhaseEnd::Ray(ray) => {
                let ray = simplex_direction(&model, &ray);
                if simplex_verified_ray(&result.point, &ray, program) {
                    result.status = OptimizationStatus::Unbounded;
                    result.unbounded_ray = Some(ray);
                    result.message =
                        "A feasible improving recession direction passed original-model checks."
                            .into();
                } else {
                    result.status = OptimizationStatus::NumericalError;
                    result.message =
                        "The tableau origin or ray lacks reliable original-model unboundedness evidence.".into();
                }
            }
            PhaseEnd::Numerical => {
                if result.message.is_empty() {
                    result.message = "Simplex arithmetic or artificial-basis cleanup could not produce reliable evidence.".into();
                }
            }
        }
    }
    result.success = result.status == OptimizationStatus::Optimal && result.feasible == Some(true);
    if result.success
        && let Some(basis) = dual_simplex::caller_basis(&model, &tableau, &redundant_equalities)
    {
        dual_simplex::retain_basis(&mut result, program, options, basis);
    }
    mark_tight_program_rows(
        &mut result,
        &program.constraints,
        &program.bounds,
        options.feasibility_tolerance,
    );
    Ok(result)
}

/// Fill the point, objective value, multipliers, and KKT evidence of `result` from a simplex tableau.
///
/// The endpoint checks of [`simplex_run`] and the certificate test of a certificate pivot
/// ([`simplex_certificate_passes`]) both read this evidence. Output is the weak-duality lower bound in tableau units,
/// or `None` when the basis gives no dual or no finite bound.
fn simplex_endpoint_evidence(
    result: &mut ProgramResult,
    model: &SimplexModel,
    program: &LinearProgram,
    options: &SimplexOptions,
    tableau: &Tableau,
) -> Option<f64> {
    result.point = simplex_point(model, tableau);
    let dual = basis_dual(model, &tableau.basis, &model.cost);
    simplex_point_evidence(
        result,
        model,
        program,
        options,
        &tableau.basis,
        dual.as_ref(),
    )
}

/// Check a caller point and a proposed dual against the unpivoted simplex model.
fn simplex_point_evidence(
    result: &mut ProgramResult,
    model: &SimplexModel,
    program: &LinearProgram,
    options: &SimplexOptions,
    basis: &[usize],
    dual: Option<&DVector<f64>>,
) -> Option<f64> {
    restore_bound_roundoff(
        &mut result.point,
        &program.bounds,
        options.feasibility_tolerance,
    );
    result.objective_value =
        objective_value(&result.point, &program.linear, program.constant, None);
    let mut dual_bound = None;
    if let Some(dual) = dual {
        install_simplex_multipliers(result, model, basis, dual);
        dual_bound = simplex_dual_bound(model, dual, &simplex_coordinate_limits(model, program));
    }
    result.evidence = kkt_evidence(
        &result.point,
        &program.linear,
        program.constant,
        None,
        &program.constraints,
        &program.bounds,
        result,
    );
    // The tableau bound replaces the tangent bound, which is infinite for any rounding-level
    // remainder on a coordinate without an upper bound.
    result.evidence.dual_lower_bound = dual_bound
        .map(|bound| simplex_caller_bound(model, program, bound))
        .filter(|bound| bound.is_finite());
    result.evidence.duality_gap = result
        .objective_value
        .zip(result.evidence.dual_lower_bound)
        .map(|(objective, lower)| objective - lower);
    dual_bound
}

/// Minimize a convex quadratic program with the method selected by its options.
///
/// `initial_point` is a finite vector with one entry per variable. It need not be feasible: the
/// solver clips it to the bounds. Pass [`ActiveSetOptions`] by reference for the
/// [active-set method](self#active-set-method) with simplex start repair.
/// [`QuadraticInteriorPointOptions`] and [`AdmmOptions`] select methods that allow
/// infeasible iterates. A linear program has a zero Hessian.
///
/// # Errors
///
/// Returns `InvalidInput` for an invalid program ([`QuadraticProgram::validate`]), including a
/// program that is not numerically convex, invalid options, or an
/// `initial_point` with a wrong length or a non-finite entry. The active-set solver returns
/// `Numerical` when the Hessian `Q + Qᵀ` overflows.
pub fn solve_quadratic_program<'a>(
    program: &QuadraticProgram,
    initial_point: ArrayView1<'_, f64>,
    options: impl Into<QuadraticProgramMethod<'a>>,
) -> Result<ProgramResult> {
    solve_quadratic_program_with_progress(program, initial_point, options, &mut |_| false)
}

/// Solve as [`solve_quadratic_program`] and inspect each completed quadratic iteration.
///
/// The callback sees every step, including those omitted from history. Returning
/// `true` requests `Stopped` before a success can be reported. Simplex start
/// repair has its own record in [`ProgramResult::preparation_result`].
///
/// # Errors
///
/// The same as [`solve_quadratic_program`].
pub fn solve_quadratic_program_with_progress<'a>(
    program: &QuadraticProgram,
    initial_point: ArrayView1<'_, f64>,
    options: impl Into<QuadraticProgramMethod<'a>>,
    progress: &mut dyn FnMut(&ProgramIteration) -> bool,
) -> Result<ProgramResult> {
    let started = Instant::now();
    // These two checks are `program.validate()`. The second one also returns the symmetric part.
    validate_model(
        &program.linear,
        program.constant,
        &program.bounds,
        &program.constraints,
    )?;
    let n = program.linear.len();
    if initial_point.len() != n || initial_point.iter().any(|v| !v.is_finite()) {
        return invalid("initial_point must be a matching finite vector");
    }
    let options = match options.into() {
        QuadraticProgramMethod::ActiveSet(options) => options,
        QuadraticProgramMethod::InteriorPoint(options) => {
            return quadratic_interior_point::solve(program, initial_point, options, progress);
        }
        QuadraticProgramMethod::Admm(options) => {
            return admm::solve(program, initial_point, options, progress);
        }
    };
    let (q, minimum) = checked_quadratic(&program.quadratic, n)?;
    options.validate()?;
    let h = &q * 2.0;
    if h.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "quadratic Hessian overflowed; rescale the model".into(),
        ));
    }
    let c = vector(&program.linear);
    let model = constraint_model(&program.constraints, &program.bounds);
    let mut result = empty_result(n, &program.constraints);
    result.minimum_scaled_eigenvalue = minimum;
    result.point = Array1::from_iter(
        (0..n).map(|j| initial_point[j].clamp(program.bounds.lower[j], program.bounds.upper[j])),
    );
    result.initial_point = result.point.clone();
    result.evidence.primal_residual =
        primal_residual(&result.point, &program.constraints, &program.bounds);
    result.feasible = Some(result.evidence.primal_residual <= options.feasibility_tolerance);
    if result.feasible != Some(true) {
        // Solve for a displacement from the supplied start. A free, unconstrained coordinate
        // then remains unchanged because its displacement starts at zero.
        let start = result.point.clone();
        let scale = Array1::from_iter((0..n).map(|j| {
            let (lower, upper) = (program.bounds.lower[j], program.bounds.upper[j]);
            let width = upper - lower;
            if width.is_finite() && width > 0.0 {
                width
            } else if lower.is_finite() && upper.is_finite() && !width.is_finite() {
                lower.abs().max(upper.abs())
            } else {
                1.0
            }
        }));
        let start_vector = vector(&start);
        let repair = LinearProgram {
            linear: Array1::zeros(n),
            constant: 0.0,
            bounds: ProgramBounds::unbounded(n)?,
            integer_variables: Vec::new(),
            constraints: LinearConstraints {
                inequality_matrix: Array2::from_shape_fn((model.a.nrows(), n), |(i, j)| {
                    model.a[(i, j)] * scale[j]
                }),
                inequality_rhs: Array1::from_iter(
                    (0..model.a.nrows()).map(|i| model.b[i] - row_dot(&model.a, i, &start_vector)),
                ),
                equality_matrix: Array2::from_shape_fn((model.e.nrows(), n), |(i, j)| {
                    model.e[(i, j)] * scale[j]
                }),
                equality_rhs: Array1::from_iter(
                    (0..model.e.nrows()).map(|i| model.d[i] - row_dot(&model.e, i, &start_vector)),
                ),
            },
        };
        if repair.validate().is_err() {
            result.status = OptimizationStatus::NumericalError;
            result.message =
                "Supplied-start displacement scaling exceeded finite arithmetic.".into();
            result.objective_value =
                objective_value(&result.point, &program.linear, program.constant, Some(&q));
            result.elapsed_seconds = started.elapsed().as_secs_f64();
            return Ok(result);
        }
        let feasible = simplex(
            &repair,
            &SimplexOptions {
                max_iterations: options.feasibility_max_iterations,
                feasibility_tolerance: options.feasibility_tolerance,
                optimality_tolerance: options.optimality_tolerance,
                retain_history: false,
                pivot_rule: PivotRule::Dantzig,
                retain_tableau: false,
                history_limit: None,
                warm_start: None,
            },
        )?;
        result.preparation_program = Some(Box::new(repair));
        result.phase_one_iterations = feasible.n_iterations;
        result.phase_one_objective = feasible.phase_one_objective;
        if !feasible.success {
            result.status = feasible.status;
            result.message = format!(
                "Native feasibility repair stopped (feasibility_max_iterations={}): {}",
                options.feasibility_max_iterations, feasible.message
            );
            result.evidence.primal_residual =
                primal_residual(&result.point, &program.constraints, &program.bounds);
            result.feasible =
                Some(result.evidence.primal_residual <= options.feasibility_tolerance);
            result.objective_value =
                objective_value(&result.point, &program.linear, program.constant, Some(&q));
            result.preparation_result = Some(Box::new(feasible));
            result.elapsed_seconds = started.elapsed().as_secs_f64();
            return Ok(result);
        }
        let candidate = Array1::from_iter((0..n).map(|j| {
            (scale[j] * (start[j] / scale[j] + feasible.point[j]))
                .clamp(program.bounds.lower[j], program.bounds.upper[j])
        }));
        result.preparation_result = Some(Box::new(feasible));
        if candidate.iter().any(|v| !v.is_finite())
            || primal_residual(&candidate, &program.constraints, &program.bounds)
                > options.feasibility_tolerance
        {
            result.status = OptimizationStatus::NumericalError;
            result.message =
                "The restored displacement candidate failed original-model feasibility.".into();
            result.objective_value =
                objective_value(&result.point, &program.linear, program.constant, Some(&q));
            result.elapsed_seconds = started.elapsed().as_secs_f64();
            return Ok(result);
        }
        result.point = candidate;
        result.initial_point = result.point.clone();
    }
    let mut x = vector(&result.point);
    let mut active = Vec::new();
    // The basis grows with each accepted row, so it stays the row basis of the working matrix.
    let (equality_rows, mut initial_basis) = independent_rows(&model.e, options.rank_tolerance);
    for i in 0..model.a.nrows() {
        let slack = model.b[i] - row_dot(&model.a, i, &x);
        if slack.abs() <= options.feasibility_tolerance * (1.0 + model.b[i].abs())
            && add_independent_row(
                &mut initial_basis,
                model.a.row(i).transpose(),
                options.rank_tolerance,
            )
        {
            active.push(i);
        }
    }
    result.status = OptimizationStatus::MaxIterations;
    result.message = "The quadratic active-set iteration budget was exhausted.".into();
    for iteration in 1..=options.max_iterations {
        let gradient = &h * &x + &c;
        if gradient.iter().any(|v| !v.is_finite()) {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The quadratic gradient overflowed.".into();
            break;
        }
        let w = working_matrix(&model, &equality_rows, &active);
        // One orthonormal row basis per iteration serves the blocking-row test and the default tangent basis.
        let mut basis = row_basis(&w, options.rank_tolerance);
        // The Householder choice factors `Wᵀ` once, for the tangent basis and for the multipliers.
        let factor = householder_factor(&w, options.tangent_basis);
        let z = match &factor {
            Some(factor) => householder_null_space(factor, n, w.nrows()),
            None => null_space(&basis, n, options.rank_tolerance),
        };
        let (direction, ray) = match tangent_direction(&h, &gradient, &z) {
            Some(value) => value,
            None => {
                result.status = OptimizationStatus::NumericalError;
                result.message =
                    "The tangent solve could not resolve finite positive curvature or certify a flat direction.".into();
                break;
            }
        };
        // Multipliers belong to the corrected point `x + p`, where the step has removed the tangent gradient.
        let multipliers = solve_multipliers(&w, factor.as_ref(), &(&gradient + &h * &direction));
        // Smallness requests a KKT check. It cannot discard a represented nonstationary step.
        let direction_small = multipliers.as_ref().is_some_and(|multipliers| {
            quadratic_stationary(
                &h,
                &c,
                &x,
                &direction,
                &w,
                multipliers,
                ray,
                options.optimality_tolerance,
            )
        });
        let take_step = !direction_small;
        let mut step_size = 0.0;
        if direction_small {
            let Some(multipliers) = multipliers.as_ref() else {
                result.status = OptimizationStatus::NumericalError;
                result.message = "Working-set multipliers could not be resolved.".into();
                break;
            };
            let release = multiplier_release(
                &h,
                &c,
                &x,
                &w,
                multipliers,
                equality_rows.len(),
                options.lagrange_tolerance,
            );
            if let Some(k) = release {
                active.remove(k);
            } else {
                // Accept the stationary point with its final small correction.
                let corrected = &x + &direction;
                if corrected.iter().any(|v| !v.is_finite())
                    || primal_residual(&array(&corrected), &program.constraints, &program.bounds)
                        > 10.0 * options.feasibility_tolerance
                {
                    result.status = OptimizationStatus::NumericalError;
                    result.message =
                        "The final correction violates finite-state or primal-feasibility requirements."
                            .into();
                    break;
                }
                x = corrected;
                let mut lambda = DVector::zeros(model.a.nrows());
                let mut nu = DVector::zeros(model.e.nrows());
                for (k, &i) in equality_rows.iter().enumerate() {
                    nu[i] = multipliers[k] / model.equality_scale[i];
                }
                for (k, &i) in active.iter().enumerate() {
                    lambda[i] = multipliers[equality_rows.len() + k] / model.inequality_scale[i];
                }
                install_multipliers(&mut result, &model, &lambda, &nu);
                result.point = array(&x);
                result.objective_value =
                    objective_value(&result.point, &program.linear, program.constant, Some(&q));
                result.evidence = kkt_evidence(
                    &result.point,
                    &program.linear,
                    program.constant,
                    Some(&q),
                    &program.constraints,
                    &program.bounds,
                    &result,
                );
                result.feasible =
                    Some(result.evidence.primal_residual <= options.feasibility_tolerance);
                result.n_iterations = iteration;
                if qualified_optimum(&result, options.optimality_tolerance) {
                    result.status = OptimizationStatus::Optimal;
                    result.message = "Convex-model feasibility, stationarity, multiplier signs, and complementary slackness passed; available dual-gap evidence also passed.".into();
                } else {
                    result.status = OptimizationStatus::NumericalError;
                    result.message =
                        "The stationary working-set point failed its final optimality certificate."
                            .into();
                }
                active_iteration(&mut result, options.retain_history, &active, 0.0, progress);
                break;
            }
        }
        if take_step {
            let mut alpha = if ray { f64::INFINITY } else { 1.0 };
            let mut blocker = None;
            // A mask marks the working rows, so each row needs no search of the working set.
            let mut working = vec![false; model.a.nrows()];
            for &i in &active {
                working[i] = true;
            }
            for (i, &in_working) in working.iter().enumerate() {
                if in_working {
                    continue;
                }
                let slope = row_dot(&model.a, i, &direction);
                if slope > 0.0 {
                    let candidate = ((model.b[i] - row_dot(&model.a, i, &x)) / slope).max(0.0);
                    if candidate < alpha
                        || (candidate == alpha && blocker.is_none_or(|old| i < old))
                    {
                        alpha = candidate;
                        blocker = Some(i);
                    }
                }
            }
            if !alpha.is_finite() {
                let proposed = array(&direction);
                if verified_ray(
                    &array(&x),
                    &proposed,
                    &program.linear,
                    Some(&h),
                    &program.constraints,
                    &program.bounds,
                ) {
                    result.status = OptimizationStatus::Unbounded;
                    result.unbounded_ray = Some(proposed);
                    result.message =
                        "A flat-curvature improving recession ray passed original-model checks."
                            .into();
                } else {
                    result.status = OptimizationStatus::NumericalError;
                    result.message = "The tangent origin or ray lacks reliable original-model unboundedness evidence.".into();
                }
                break;
            }
            let next = &x + alpha * &direction;
            if next.iter().any(|v| !v.is_finite()) {
                result.status = OptimizationStatus::NumericalError;
                result.message = "The quadratic trial point overflowed.".into();
                break;
            }
            if primal_residual(&array(&next), &program.constraints, &program.bounds)
                > 10.0 * options.feasibility_tolerance
            {
                result.status = OptimizationStatus::NumericalError;
                result.message =
                    "The quadratic trial violates original-model primal feasibility.".into();
                break;
            }
            if next == x && alpha > 0.0 {
                // A strict coordinate-scale gate can fail on multiplier-solve roundoff even with no tangent freedom.
                // Qualify this accepted endpoint with the same independent original-model tests used for small steps.
                // Do not widen the coordinate gate or discard a representable nonstationary displacement.
                if let Some(values) = multipliers.as_ref() {
                    let mut lambda = DVector::zeros(model.a.nrows());
                    let mut nu = DVector::zeros(model.e.nrows());
                    for (k, &i) in equality_rows.iter().enumerate() {
                        nu[i] = values[k] / model.equality_scale[i];
                    }
                    for (k, &i) in active.iter().enumerate() {
                        lambda[i] = values[equality_rows.len() + k] / model.inequality_scale[i];
                    }
                    install_multipliers(&mut result, &model, &lambda, &nu);
                    result.point = array(&x);
                    result.objective_value =
                        objective_value(&result.point, &program.linear, program.constant, Some(&q));
                    result.evidence = kkt_evidence(
                        &result.point,
                        &program.linear,
                        program.constant,
                        Some(&q),
                        &program.constraints,
                        &program.bounds,
                        &result,
                    );
                    result.feasible =
                        Some(result.evidence.primal_residual <= options.feasibility_tolerance);
                    // A shortened blocking step cannot establish stationarity when the full tangent step still moves.
                    // Keep the coordinate-scale release decision ahead of the complete certificate, as on the small-step path.
                    if !ray
                        && x.iter()
                            .zip(direction.iter())
                            .all(|(&value, &change)| value + change == value)
                        && multiplier_release(
                            &h,
                            &c,
                            &x,
                            &w,
                            values,
                            equality_rows.len(),
                            options.lagrange_tolerance,
                        )
                        .is_none()
                        && qualified_optimum(&result, options.optimality_tolerance)
                    {
                        result.status = OptimizationStatus::Optimal;
                        result.message = "The represented endpoint cannot move further, and its original-model feasibility, stationarity, multiplier signs, and complementarity passed; available dual-gap evidence also passed.".into();
                        // Endpoint qualification adds no completed step or synthetic history record.
                        break;
                    }
                }
                result.status = OptimizationStatus::NoRepresentableProgress;
                result.message = "The tangent step cannot change the represented point.".into();
                break;
            }
            step_size = alpha;
            if let Some(i) = blocker {
                // A step leaves `active` unchanged, so `basis` is still the row basis of `w`.
                if add_independent_row(
                    &mut basis,
                    model.a.row(i).transpose(),
                    options.rank_tolerance,
                ) {
                    active.push(i);
                } else if alpha == 0.0 {
                    result.status = OptimizationStatus::NumericalError;
                    result.message =
                        "A dependent blocking row prevented representable feasible progress."
                            .into();
                    break;
                }
            }
            x = next;
        }
        result.n_iterations = iteration;
        result.point = array(&x);
        result.objective_value =
            objective_value(&result.point, &program.linear, program.constant, Some(&q));
        if active_iteration(
            &mut result,
            options.retain_history,
            &active,
            step_size,
            progress,
        ) {
            break;
        }
    }
    result.point = array(&x);
    result.objective_value =
        objective_value(&result.point, &program.linear, program.constant, Some(&q));
    // Return current working-set multipliers on budget and numerical endpoints as diagnostic evidence.
    if result.status != OptimizationStatus::Optimal {
        let gradient = &h * &x + &c;
        let w = working_matrix(&model, &equality_rows, &active);
        let factor = householder_factor(&w, options.tangent_basis);
        let z = match &factor {
            Some(factor) => householder_null_space(factor, n, w.nrows()),
            None => null_space(
                &row_basis(&w, options.rank_tolerance),
                n,
                options.rank_tolerance,
            ),
        };
        // An unresolved tangent solve leaves no correction, so the multipliers use the plain gradient.
        let corrected = tangent_direction(&h, &gradient, &z)
            .map_or_else(|| gradient.clone(), |(p, _)| &gradient + &h * p);
        if let Some(values) = solve_multipliers(&w, factor.as_ref(), &corrected) {
            let mut lambda = DVector::zeros(model.a.nrows());
            let mut nu = DVector::zeros(model.e.nrows());
            for (k, &i) in equality_rows.iter().enumerate() {
                nu[i] = values[k] / model.equality_scale[i];
            }
            for (k, &i) in active.iter().enumerate() {
                lambda[i] = values[equality_rows.len() + k] / model.inequality_scale[i];
            }
            install_multipliers(&mut result, &model, &lambda, &nu);
        }
    }
    result.evidence = kkt_evidence(
        &result.point,
        &program.linear,
        program.constant,
        Some(&q),
        &program.constraints,
        &program.bounds,
        &result,
    );
    result.feasible = Some(
        result.point.iter().all(|v| v.is_finite())
            && result.evidence.primal_residual <= options.feasibility_tolerance,
    );
    result.success = result.status == OptimizationStatus::Optimal && result.feasible == Some(true);
    mark_tight_rows(&mut result, &model, options.feasibility_tolerance);
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Return an input-domain error with the supplied explanation for any expected return type.
fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Validate a collection of named positive finite scalar controls.
fn positive_controls(controls: &[(&str, f64)]) -> Result<()> {
    for &(name, value) in controls {
        if !value.is_finite() || value <= 0.0 {
            return invalid(&format!("{name} must be finite and positive"));
        }
    }
    Ok(())
}

/// Check common coefficient, bound, and affine-row domains before constructing a native model.
fn validate_model(
    c: &Array1<f64>,
    constant: f64,
    bounds: &ProgramBounds,
    constraints: &LinearConstraints,
) -> Result<()> {
    bounds.validate()?;
    if c.len() != bounds.lower.len() || c.iter().any(|v| !v.is_finite()) || !constant.is_finite() {
        return invalid("objective coefficients must be finite and match the bounds");
    }
    constraints.validate(c.len())
}

/// Symmetrize finite Q and check diagonally balanced curvature without erasing tiny diagonals.
fn checked_quadratic(q: &Array2<f64>, n: usize) -> Result<(DMatrix<f64>, Option<f64>)> {
    if q.dim() != (n, n) || q.iter().any(|v| !v.is_finite()) {
        return invalid("quadratic must be a finite square matrix matching the objective");
    }
    let mut symmetric = DMatrix::zeros(n, n);
    for i in 0..n {
        if q[(i, i)] < 0.0 {
            return invalid("quadratic must be positive semidefinite; a diagonal is negative");
        }
        for j in 0..n {
            let a = q[(i, j)];
            let b = q[(j, i)];
            symmetric[(i, j)] = if a.abs().max(b.abs()) < f64::MAX / 2.0 {
                (a + b) * 0.5
            } else {
                a * 0.5 + b * 0.5
            };
            if symmetric[(i, j)] == 0.0 && a != -b {
                return invalid("a nonzero symmetric quadratic coefficient is not representable");
            }
        }
    }
    for i in 0..n {
        if symmetric[(i, i)] == 0.0 && (0..n).any(|j| symmetric[(i, j)] != 0.0) {
            return invalid("quadratic has nonzero coupling to a zero-curvature diagonal");
        }
    }
    let indices: Vec<usize> = (0..n).filter(|&i| symmetric[(i, i)] > 0.0).collect();
    if indices.is_empty() {
        return Ok((symmetric, None));
    }
    let balanced = DMatrix::from_fn(indices.len(), indices.len(), |i, j| {
        symmetric[(indices[i], indices[j])]
            / symmetric[(indices[i], indices[i])].sqrt()
            / symmetric[(indices[j], indices[j])].sqrt()
    });
    if balanced.iter().any(|v| !v.is_finite()) {
        return invalid("quadratic balancing overflowed; the model is not numerically convex");
    }
    // Only the eigenvalues are needed. They do not depend on the accumulation of eigenvectors.
    let minimum = balanced.symmetric_eigenvalues().min();
    if !minimum.is_finite() || minimum < -128.0 * f64::EPSILON * n as f64 {
        return invalid("quadratic symmetric part must be positive semidefinite");
    }
    Ok((symmetric, Some(minimum)))
}

/// Copy a possibly strided ndarray vector into a dense column vector.
fn vector(values: &Array1<f64>) -> DVector<f64> {
    DVector::from_iterator(values.len(), values.iter().copied())
}

/// Copy a dense vector into independent ndarray storage.
fn array(values: &DVector<f64>) -> Array1<f64> {
    Array1::from_iter(values.iter().copied())
}

/// Return the greatest absolute finite magnitude, propagating nonfinite arithmetic as infinity.
fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a, b| {
        if b.is_finite() {
            a.max(b.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// Evaluate a dense row against a matching column vector.
fn row_dot(matrix: &DMatrix<f64>, row: usize, x: &DVector<f64>) -> f64 {
    (0..x.len()).map(|j| matrix[(row, j)] * x[j]).sum()
}

/// Combine finite bound rows with caller inequalities and normalize each row by its largest term.
fn constraint_model(constraints: &LinearConstraints, bounds: &ProgramBounds) -> ConstraintModel {
    let n = bounds.lower.len();
    let mut locations: Vec<BoundLocation> = (0..constraints.inequality_rhs.len())
        .map(BoundLocation::Inequality)
        .collect();
    locations.extend(
        (0..n)
            .filter(|&j| bounds.upper[j].is_finite())
            .map(BoundLocation::Upper),
    );
    locations.extend(
        (0..n)
            .filter(|&j| bounds.lower[j].is_finite())
            .map(BoundLocation::Lower),
    );
    let mut a = DMatrix::zeros(locations.len(), n);
    let mut b = DVector::zeros(locations.len());
    for (i, location) in locations.iter().enumerate() {
        match *location {
            BoundLocation::Inequality(k) => {
                for j in 0..n {
                    a[(i, j)] = constraints.inequality_matrix[(k, j)];
                }
                b[i] = constraints.inequality_rhs[k];
            }
            BoundLocation::Upper(j) => {
                a[(i, j)] = 1.0;
                b[i] = bounds.upper[j];
            }
            BoundLocation::Lower(j) => {
                a[(i, j)] = -1.0;
                b[i] = -bounds.lower[j];
            }
        }
    }
    let mut e = DMatrix::from_fn(constraints.equality_rhs.len(), n, |i, j| {
        constraints.equality_matrix[(i, j)]
    });
    let mut d = vector(&constraints.equality_rhs);
    let mut inequality_scale = Vec::new();
    let mut equality_scale = Vec::new();
    for i in 0..a.nrows() {
        let scale = max_abs(a.row(i).iter().copied()).max(b[i].abs());
        let scale = if scale > 0.0 { scale } else { 1.0 };
        inequality_scale.push(scale);
        for j in 0..n {
            a[(i, j)] /= scale;
        }
        b[i] /= scale;
    }
    for i in 0..e.nrows() {
        let scale = max_abs(e.row(i).iter().copied()).max(d[i].abs());
        let scale = if scale > 0.0 { scale } else { 1.0 };
        equality_scale.push(scale);
        for j in 0..n {
            e[(i, j)] /= scale;
        }
        d[i] /= scale;
    }
    ConstraintModel {
        a,
        b,
        e,
        d,
        inequality_scale,
        equality_scale,
        locations,
    }
}

/// Write one linear program in the nonnegative form that the simplex tableau requires.
///
/// Input is a validated program with finite coefficients and ordered, possibly infinite bounds.
/// Output is a [`SimplexModel`]. An `Err` reports a scaled coefficient outside the floating-point range.
/// A coordinate with a finite lower bound becomes `z = x / s - lower / s >= 0`, so its lower bound needs no row.
/// A coordinate with lower bound negative infinity becomes `x = x_plus - x_minus`, because it has no such shift.
/// The rows are the caller inequalities, the upper bounds of free coordinates, the other finite upper bounds, and the equalities.
/// With the guarded `rules`, a finite upper bound of a coordinate with a finite lower bound gets no row when a caller
/// row implies it ([`implied_upper_bounds`]). With the plain `rules`, every finite upper bound gets a row.
/// Each row is divided by its largest coefficient. The right-hand side does not take part in this scale.
/// Thus `1e-12 * x <= 1` and `x <= 1e12` have equal rows and equal pivot decisions.
/// The row scale applies before the shift, so finite bounds with an overflowing width stay finite.
/// A row with a negative shifted right-hand side changes sign and receives a surplus and an artificial variable.
fn simplex_model(program: &LinearProgram, rules: TableauRules) -> Result<SimplexModel> {
    let (bounds, constraints) = (&program.bounds, &program.constraints);
    let n = program.linear.len();
    let scale = simplex_coordinate_scales(bounds);
    let free: Vec<usize> = (0..n)
        .filter(|&j| bounds.lower[j] == f64::NEG_INFINITY)
        .collect();
    let scaled_lower = Array1::from_iter((0..n).map(|j| {
        if bounds.lower[j].is_finite() {
            bounds.lower[j] / scale[j]
        } else {
            0.0
        }
    }));
    let mut locations: Vec<SimplexRow> = (0..constraints.inequality_rhs.len())
        .map(SimplexRow::Inequality)
        .collect();
    locations.extend(
        free.iter()
            .copied()
            .filter(|&j| bounds.upper[j].is_finite())
            .map(SimplexRow::Upper),
    );
    let implied = match rules {
        TableauRules::Guarded => implied_upper_bounds(program),
        TableauRules::Plain => vec![false; n],
    };
    locations.extend(
        (0..n)
            .filter(|&j| bounds.lower[j].is_finite() && bounds.upper[j].is_finite() && !implied[j])
            .map(SimplexRow::Upper),
    );
    let inequality_count = locations.len();
    let row_count = inequality_count + constraints.equality_rhs.len();
    let design_columns = n + free.len();
    let mut design = DMatrix::zeros(row_count, design_columns);
    let mut rhs = DVector::zeros(row_count);
    let mut copy_caller_row = |i: usize, row: ArrayView1<'_, f64>, value: f64| {
        for j in 0..n {
            design[(i, j)] = row[j] * scale[j];
        }
        for (k, &j) in free.iter().enumerate() {
            design[(i, n + k)] = -row[j] * scale[j];
        }
        rhs[i] = value;
    };
    for k in 0..constraints.inequality_rhs.len() {
        copy_caller_row(
            k,
            constraints.inequality_matrix.row(k),
            constraints.inequality_rhs[k],
        );
    }
    for k in 0..constraints.equality_rhs.len() {
        copy_caller_row(
            inequality_count + k,
            constraints.equality_matrix.row(k),
            constraints.equality_rhs[k],
        );
    }
    // An upper-bound row has the exact coefficient one, because its right-hand side uses the same coordinate scale.
    for (i, location) in locations.iter().enumerate() {
        if let SimplexRow::Upper(j) = *location {
            design[(i, j)] = 1.0;
            if let Ok(k) = free.binary_search(&j) {
                design[(i, n + k)] = -1.0;
            }
            rhs[i] = bounds.upper[j] / scale[j];
        }
    }
    if design.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "simplex coordinate scaling exceeds finite precision; rescale the model".into(),
        ));
    }
    let mut row_scale = vec![1.0; row_count];
    let mut signs = vec![1.0; row_count];
    let mut artificial_rows = Vec::new();
    for i in 0..row_count {
        let largest = max_abs(design.row(i).iter().copied());
        if largest > 0.0 {
            row_scale[i] = largest;
        }
        for j in 0..design_columns {
            design[(i, j)] /= row_scale[i];
        }
        rhs[i] /= row_scale[i];
        // One compensated sum keeps a small shift product when large products cancel.
        // Sequential subtraction computes 1 - 1e16 + 1e16 - 1 = -1 from an exact zero.
        rhs[i] -= compensated_dot((0..n).map(|j| (design[(i, j)], scaled_lower[j])));
        if rhs[i] < 0.0 {
            signs[i] = -1.0;
            rhs[i] = -rhs[i];
            for j in 0..design_columns {
                design[(i, j)] = -design[(i, j)];
            }
        }
        if signs[i] < 0.0 || i >= inequality_count {
            artificial_rows.push(i);
        }
    }
    let first_artificial = design_columns + inequality_count;
    let mut matrix = DMatrix::zeros(row_count, first_artificial + artificial_rows.len());
    matrix
        .view_mut((0, 0), (row_count, design_columns))
        .copy_from(&design);
    for i in 0..inequality_count {
        matrix[(i, design_columns + i)] = signs[i];
    }
    let mut initial_basis: Vec<usize> = (0..row_count).map(|i| design_columns + i).collect();
    for (k, &i) in artificial_rows.iter().enumerate() {
        matrix[(i, first_artificial + k)] = 1.0;
        initial_basis[i] = first_artificial + k;
    }
    let scaled_cost = Array1::from_iter((0..n).map(|j| program.linear[j] * scale[j]));
    if scaled_cost.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "simplex objective scaling exceeds finite precision; rescale the model".into(),
        ));
    }
    let largest_cost = max_abs(scaled_cost.iter().copied());
    let objective_scale = if largest_cost > 0.0 {
        largest_cost
    } else {
        1.0
    };
    let mut cost = DVector::zeros(matrix.ncols());
    for j in 0..n {
        cost[j] = scaled_cost[j] / objective_scale;
    }
    for (k, &j) in free.iter().enumerate() {
        cost[n + k] = -cost[j];
    }
    Ok(SimplexModel {
        free,
        scale,
        scaled_lower,
        locations,
        row_scale,
        signs,
        design_columns,
        first_artificial,
        matrix,
        rhs,
        initial_basis,
        cost,
        objective_scale,
    })
}

/// Return, per coordinate, whether one caller row implies its finite upper bound, so that the guarded tableau needs no bound row.
///
/// Input is a validated program. Output has one flag per coordinate. Only a coordinate with two finite bounds can have the flag.
/// An eligible row is an inequality `a' x <= b`, or an equality `a' x = b` read as `a' x <= b` or as `-a' x <= -b`.
/// Each nonzero coefficient of that row must be positive, and its coordinate must have a finite lower bound.
/// Every feasible point then satisfies `a[k] x[k] <= b - sum(a[j] lower[j], j != k)`.
/// The row therefore implies `x[k] <= upper[k]` when `a[k] upper[k] + sum(a[j] lower[j], j != k) - b >= 0`.
/// The exact sign of this sum of products decides ([`exact_dot_sign`]), so rounding never removes a bound that the rows do not imply.
/// An unavailable exact sign keeps the bound row. Example: `w1 + w2 + w3 = 1` with `w >= 0` implies `w[k] <= 1` for each `k`.
/// A rounded estimate of the sum first rejects a clearly negative sum. A rejection only keeps a bound row,
/// so the estimate saves exact arithmetic without any effect on correctness.
///
/// An implied bound is redundant, so the tableau without its row has the same feasible set and the same optimal value.
/// Each removed bound saves one row and one slack column, so every pivot updates fewer entries.
/// The bound stays part of the program. The coordinate limits of the dual bound, the final feasibility check,
/// and the infeasibility certificate use it as before.
/// Tradeoff: pivots, pivot counts, and the optimal vertex among equal optima can change, and the multiplier of an active
/// implied bound moves to the implying row, because the bound has no row of its own.
fn implied_upper_bounds(program: &LinearProgram) -> Vec<bool> {
    let (bounds, constraints) = (&program.bounds, &program.constraints);
    let n = bounds.lower.len();
    let mut implied = vec![false; n];
    if !(0..n).any(|j| bounds.lower[j].is_finite() && bounds.upper[j].is_finite()) {
        return implied;
    }
    let inequalities = (0..constraints.inequality_rhs.len()).map(|i| {
        (
            constraints.inequality_matrix.row(i),
            constraints.inequality_rhs[i],
            1.0,
        )
    });
    let equalities = (0..constraints.equality_rhs.len()).flat_map(|i| {
        [1.0, -1.0].map(|sign| {
            (
                constraints.equality_matrix.row(i),
                constraints.equality_rhs[i],
                sign,
            )
        })
    });
    let mut support = Vec::with_capacity(n);
    for (row, rhs, sign) in inequalities.chain(equalities) {
        support.clear();
        let mut eligible = true;
        for j in (0..n).filter(|&j| row[j] != 0.0) {
            if sign * row[j] < 0.0 || !bounds.lower[j].is_finite() {
                eligible = false;
                break;
            }
            support.push(j);
        }
        if !eligible {
            continue;
        }
        let lower_sum: f64 = support
            .iter()
            .map(|&j| sign * row[j] * bounds.lower[j])
            .sum();
        let lower_size: f64 = support
            .iter()
            .map(|&j| (row[j] * bounds.lower[j]).abs())
            .sum();
        let roundoff = 4.0 * (support.len() + 4) as f64 * f64::EPSILON;
        for &k in &support {
            if implied[k] || !bounds.upper[k].is_finite() {
                continue;
            }
            let coefficient = sign * row[k];
            let estimate = lower_sum - coefficient * bounds.lower[k]
                + coefficient * bounds.upper[k]
                - sign * rhs;
            let size = lower_size + (coefficient * bounds.upper[k]).abs() + rhs.abs();
            if estimate < -roundoff * size {
                continue;
            }
            let terms = support
                .iter()
                .map(|&j| {
                    let endpoint = if j == k {
                        bounds.upper[k]
                    } else {
                        bounds.lower[j]
                    };
                    (sign * row[j], endpoint)
                })
                .chain(std::iter::once((-sign * rhs, 1.0)));
            implied[k] = matches!(
                exact_dot_sign(terms),
                Some(Ordering::Greater | Ordering::Equal)
            );
        }
    }
    implied
}

/// Build the first tableau: constraint rows, one objective row, and a final right-hand-side column.
///
/// Input is a complete model. Output has the slack or artificial basis of each row.
/// The objective row stays zero until [`set_objective_row`] writes the cost of a phase.
fn initial_tableau(model: &SimplexModel) -> Tableau {
    let row_count = model.matrix.nrows();
    let column_count = model.matrix.ncols();
    let mut rows = DMatrix::zeros(row_count + 1, column_count + 1);
    rows.view_mut((0, 0), (row_count, column_count))
        .copy_from(&model.matrix);
    rows.view_mut((0, column_count), (row_count, 1))
        .copy_from(&model.rhs);
    Tableau {
        rows,
        basis: model.initial_basis.clone(),
        scratch: DMatrix::zeros(0, 0),
    }
}

/// Write the reduced-cost row of one phase for the current basis.
///
/// Input `cost` has at least one entry per tableau column.
/// The row starts at the negative cost. Basic costs are then eliminated with the constraint rows.
/// A positive entry then marks a column that improves the minimization. The final entry is the phase objective.
fn set_objective_row(tableau: &mut Tableau, cost: &DVector<f64>) {
    let objective_row = tableau.basis.len();
    let rhs_column = tableau.rows.ncols() - 1;
    for j in 0..rhs_column {
        tableau.rows[(objective_row, j)] = -cost[j];
    }
    tableau.rows[(objective_row, rhs_column)] = 0.0;
    for i in 0..objective_row {
        let basic_cost = cost[tableau.basis[i]];
        if basic_cost != 0.0 {
            for j in 0..=rhs_column {
                let term = basic_cost * tableau.rows[(i, j)];
                tableau.rows[(objective_row, j)] += term;
            }
        }
    }
}

/// Return the objective value of the current phase. It excludes the additive program constant.
fn tableau_objective(tableau: &Tableau) -> f64 {
    tableau.rows[(tableau.basis.len(), tableau.rows.ncols() - 1)]
}

/// Require a zero reduced cost for every basic column, within the positive `tolerance`.
///
/// Gauss-Jordan elimination sets these entries to zero. A larger value reveals a damaged objective row.
fn basic_reduced_costs_vanish(tableau: &Tableau, tolerance: f64) -> bool {
    let objective_row = tableau.basis.len();
    tableau
        .basis
        .iter()
        .all(|&j| tableau.rows[(objective_row, j)].abs() <= tolerance)
}

/// Solve the dual row weights of the current basis from the unmodified rows of the model.
///
/// Input `cost` has one entry per model column. Output has one entry per model row.
/// `None` means that the factorization failed or that a weight is not finite.
/// The solve `B' y = c_B` does not use the tableau, so it does not inherit accumulated pivot rounding.
/// It is a minimum-norm least-squares solve, which drops singular values below `size * eps` of the largest one.
/// An exact solve of a basis that a rounding-level pivot made nearly singular gives weights near `1 / eps`.
/// The rounding of such weights hides any stationarity residual, so the solve drops that direction, and the residual stays visible.
/// The solve uses all model rows, also after cleanup deleted a tableau row. A tableau row is a combination of model rows,
/// so its position does not name a redundant model row. The basis has full column rank on all rows, so the weights exist.
/// Three steps of iterative refinement reduce the linear residual of `y`.
///
/// A basic slack column has a zero cost and one nonzero entry, in its own row. Its equation is
/// `sign * y[row] = 0`, so the weight of that row is exactly zero. Every caller passes a zero slack cost.
/// The solve therefore removes these equations and these weights before the factorization. It
/// factors only the `k`-column system of the rows whose slack is not basic, and writes zero for the
/// removed rows. In exact arithmetic the minimum-norm solution is the same as that of the full system.
/// For many rows with basic slacks, such as the upper-bound rows of a box-constrained program,
/// this reduces the cubic cost of the factorization from all model rows to `k`.
/// The cutoff keeps the factor of all model rows, so the reduced solve drops a direction no later.
fn basis_dual(model: &SimplexModel, basis: &[usize], cost: &DVector<f64>) -> Option<DVector<f64>> {
    let rows = model.rhs.len();
    let slack_columns = model.design_columns..model.first_artificial;
    let mut slack_basic = vec![false; rows];
    let mut equations = Vec::with_capacity(basis.len());
    for &j in basis {
        if slack_columns.contains(&j) {
            slack_basic[j - model.design_columns] = true;
        } else {
            equations.push(j);
        }
    }
    let unknowns: Vec<usize> = (0..rows).filter(|&row| !slack_basic[row]).collect();
    let mut dual = DVector::zeros(rows);
    // Without an equation, no weight is constrained, and the minimum-norm weights are zero.
    if equations.is_empty() {
        return Some(dual);
    }
    let transposed = DMatrix::from_fn(equations.len(), unknowns.len(), |i, k| {
        model.matrix[(unknowns[k], equations[i])]
    });
    let target = DVector::from_iterator(equations.len(), equations.iter().map(|&j| cost[j]));
    let factor = SVD::try_new(transposed.clone(), true, true, f64::EPSILON, 10_000)?;
    let cutoff = factor.singular_values.max() * rows as f64 * f64::EPSILON;
    let mut reduced = factor.solve(&target, cutoff).ok()?;
    for _ in 0..3 {
        let residual = &target - &transposed * &reduced;
        reduced += factor.solve(&residual, cutoff).ok()?;
    }
    for (k, &row) in unknowns.iter().enumerate() {
        dual[row] = reduced[k];
    }
    dual.iter().all(|value| value.is_finite()).then_some(dual)
}

/// Exchange one basic variable with a Gauss-Jordan pivot. All row equations stay equivalent.
///
/// Inputs are a constraint row and a tableau column. Output is false for a zero or nonfinite pivot or
/// for a nonfinite result. The tableau then keeps its state from before the pivot.
/// Each new column is `old - entering * (old[leaving] / pivot)`, and its leaving entry becomes
/// `old[leaving] / pivot`. The update reads the old rows and writes the scratch buffer, so the old
/// entering column stays available. A successful pivot swaps the two buffers.
fn pivot(tableau: &mut Tableau, leaving: usize, entering: usize) -> bool {
    let value = tableau.rows[(leaving, entering)];
    if value == 0.0 || !value.is_finite() {
        return false;
    }
    let shape = tableau.rows.shape();
    if tableau.scratch.shape() != shape {
        tableau.scratch = DMatrix::zeros(shape.0, shape.1);
    }
    let row_count = shape.0;
    let entering_column = tableau.rows.column(entering);
    let mut finite = true;
    // The storage holds one column after another. Each column applies the same update to all rows.
    for (old, new) in tableau
        .rows
        .as_slice()
        .chunks_exact(row_count)
        .zip(tableau.scratch.as_mut_slice().chunks_exact_mut(row_count))
    {
        let normalized = old[leaving] / value;
        if normalized != 0.0 {
            for ((entry, &previous), factor) in new.iter_mut().zip(old).zip(entering_column.iter())
            {
                *entry = previous - factor * normalized;
            }
        } else {
            new.copy_from_slice(old);
        }
        new[leaving] = normalized;
        finite &= new.iter().all(|entry| entry.is_finite());
    }
    if !finite {
        return false;
    }
    std::mem::swap(&mut tableau.rows, &mut tableau.scratch);
    tableau.basis[leaving] = entering;
    true
}

/// Return the nonbasic columns whose positive reduced cost is a material improvement, in ascending order.
///
/// Inputs are a canonical tableau, the positive relative `tolerance`, and the tableau value of one objective unit.
/// A cost is material when it exceeds `tolerance` times the largest reduced-cost magnitude.
/// A smaller cost is material when the largest step of the ratio test changes the objective by more than
/// `tolerance * max(objective_unit, abs(objective))`. An unblocked column is always material, also when an
/// overflowing `objective_unit` makes the gain tolerance infinite.
/// The relative test ignores rounding-level costs. The gain test keeps a small slope over a wide range.
/// The largest step uses the rows that the ratio test can select, so an entry at or below [`pivot_floor`] does not block.
/// `pivot_tolerance` is the floor share of the tableau rules ([`TableauRules::pivot_tolerance`]).
fn improving_columns(
    tableau: &Tableau,
    tolerance: f64,
    objective_unit: f64,
    pivot_tolerance: f64,
) -> Vec<usize> {
    let objective_row = tableau.basis.len();
    let rhs_column = tableau.rows.ncols() - 1;
    let mut nonbasic = vec![true; rhs_column];
    for &j in &tableau.basis {
        nonbasic[j] = false;
    }
    let largest = (0..rhs_column)
        .map(|j| tableau.rows[(objective_row, j)].abs())
        .fold(0.0_f64, f64::max);
    let threshold = tolerance * largest;
    let gain_tolerance = tolerance * objective_unit.max(tableau_objective(tableau).abs());
    let mut improving = Vec::new();
    for j in (0..rhs_column).filter(|&j| nonbasic[j]) {
        let cost = tableau.rows[(objective_row, j)];
        if cost > threshold {
            improving.push(j);
        } else if cost > 0.0 {
            let step = maximum_step(tableau, j, pivot_tolerance);
            if !step.is_finite() || cost * step > gain_tolerance {
                improving.push(j);
            }
        }
    }
    improving
}

/// Return the largest ratio-test step along one nonbasic column.
///
/// Inputs are the column and the floor share `pivot_tolerance` of the tableau rules.
/// The step is the smallest `max(rhs, 0) / coefficient` over the entries above the [`pivot_floor`] of the
/// column, the rows that the ratio test can select. Output is nonnegative, and infinite when no row blocks the
/// column. The attainable gain of a column with a positive reduced cost is that cost times this step.
fn maximum_step(tableau: &Tableau, column: usize, pivot_tolerance: f64) -> f64 {
    let objective_row = tableau.basis.len();
    let rhs_column = tableau.rows.ncols() - 1;
    let floor = pivot_floor(tableau, column, pivot_tolerance);
    let mut maximum_step = f64::INFINITY;
    for i in 0..objective_row {
        let coefficient = tableau.rows[(i, column)];
        if coefficient > floor {
            maximum_step = maximum_step.min(tableau.rows[(i, rhs_column)].max(0.0) / coefficient);
        }
    }
    maximum_step
}

/// Return the nonbasic column with the largest positive attainable gain, for a certificate pivot ([`simplex_phase`]).
///
/// Input is the floor share `pivot_tolerance` of the tableau rules. `None` means that no column has a positive gain.
/// A tie keeps the lowest column.
fn largest_gain_column(tableau: &Tableau, pivot_tolerance: f64) -> Option<usize> {
    let objective_row = tableau.basis.len();
    let mut best: Option<(usize, f64)> = None;
    for j in 0..tableau.rows.ncols() - 1 {
        if tableau.basis.contains(&j) || tableau.rows[(objective_row, j)] <= 0.0 {
            continue;
        }
        let gain = tableau.rows[(objective_row, j)] * maximum_step(tableau, j, pivot_tolerance);
        if gain > best.map_or(0.0, |(_, largest)| largest) {
            best = Some((j, gain));
        }
    }
    best.map(|(j, _)| j)
}

/// Return whether the optimality certificate of the current Phase II basis passes.
///
/// The certificate is the dual part of the endpoint checks of [`simplex_run`]: a finite weak-duality lower bound that
/// closes the gap ([`simplex_gap_closed`]), and stationarity, dual, and complementarity residuals within
/// `optimality_tolerance`. Primal feasibility, the own-scale row check, and the basic reduced costs are not part of it,
/// because a certificate pivot cannot repair them.
fn simplex_certificate_passes(tableau: &Tableau, run: &SimplexRun<'_>) -> bool {
    let program = run.program;
    let mut trial = empty_result(program.linear.len(), &program.constraints);
    let dual_bound =
        simplex_endpoint_evidence(&mut trial, run.model, program, run.options, tableau);
    let tolerance = run.options.optimality_tolerance;
    let evidence = &trial.evidence;
    evidence.dual_lower_bound.is_some()
        && simplex_gap_closed(
            run.model,
            &design_values(run.model, tableau),
            dual_bound,
            tolerance,
        )
        && [
            evidence.stationarity_residual,
            evidence.dual_residual,
            evidence.complementarity_residual,
        ]
        .iter()
        .all(|residual| residual.is_some_and(|value| value <= tolerance))
}

/// Share of the largest entry of a tableau column below which an entry of that column counts as zero.
///
/// A tableau column holds `B^-1 A[j]` for the current basis `B`. Gauss-Jordan updates leave an entry whose exact value
/// is zero at about `eps` times the magnitudes that produced it, so near `1e-16` to `1e-13` of the column.
/// A pivot on such an entry divides by rounding. The next tableau then holds values near `1 / eps`, which hide
/// the true reduced costs and right-hand sides. The share `1e-11` lies far above this rounding.
/// A true entry can also lie below this share, for example in a column whose entries differ by more than `1e11`.
/// The ratio test then ignores that row. Its basic value changes by at most the floor times the step,
/// and the endpoint checks on the caller model qualify the result.
/// When these checks fail, [`simplex`] repeats the solve with the plain tableau, which keeps every positive entry.
const PIVOT_TOLERANCE: f64 = 1e-11;

/// Return the pivot floor of one tableau column: `share` times its largest constraint-row magnitude.
///
/// Inputs are a tableau column index and the floor share of the tableau rules ([`TableauRules::pivot_tolerance`]).
/// Output is nonnegative, and zero for a zero column or a zero share.
/// The ratio test, the gain test of [`improving_columns`], and a recession ray treat an entry at or below the floor as zero.
/// The floor is relative to the column, so a column whose entries are all small keeps its pivots.
fn pivot_floor(tableau: &Tableau, column: usize, share: f64) -> f64 {
    let largest = (0..tableau.basis.len())
        .map(|i| tableau.rows[(i, column)].abs())
        .fold(0.0_f64, f64::max);
    share * largest
}

/// Choose the leaving row of one entering column, and return it with the ratio of that row.
///
/// Inputs are the entering column, the relative tie `tolerance`, the pivot rule, and the floor share `pivot_tolerance`
/// of the tableau rules. `None` means that no row blocks the column.
/// Only a coefficient above the [`pivot_floor`] of the column can block, so a rounding-level entry never becomes a pivot.
/// A row that the floor skips can then change by at most the floor times the step. With a zero share, every positive coefficient can block.
/// Ratios within `tolerance * abs(minimum)` of the minimum are ties, so rounding noise does not select a row.
/// A tied row can have a ratio above the minimum. The pivot moves the entering variable by the ratio of the selected row.
/// Dantzig takes the lowest tied row. Bland takes the row with the lowest-index basic variable.
fn ratio_test(
    tableau: &Tableau,
    entering: usize,
    tolerance: f64,
    rule: PivotRule,
    pivot_tolerance: f64,
) -> Option<(usize, f64)> {
    let rhs_column = tableau.rows.ncols() - 1;
    let floor = pivot_floor(tableau, entering, pivot_tolerance);
    let ratio = |i: usize| {
        let coefficient = tableau.rows[(i, entering)];
        (coefficient > floor).then(|| tableau.rows[(i, rhs_column)].max(0.0) / coefficient)
    };
    let minimum = (0..tableau.basis.len())
        .filter_map(ratio)
        .fold(f64::INFINITY, f64::min);
    let tied = (0..tableau.basis.len())
        .filter(|&i| ratio(i).is_some_and(|value| value <= minimum + tolerance * minimum.abs()));
    let leaving = match rule {
        PivotRule::Dantzig => tied.min(),
        PivotRule::Bland => tied.min_by_key(|&i| tableau.basis[i]),
    }?;
    Some((leaving, ratio(leaving)?))
}

/// Apply the selected pivot rule until no material column remains, a ray appears, or the shared budget stops the phase.
///
/// Inputs are a canonical tableau, the phase number, and the tableau value of one objective unit.
/// Dantzig enters the largest material reduced cost. Bland enters the lowest-index material column.
/// The budget check precedes the ray check, because an improving column already needs another pivot decision.
///
/// A Phase II certificate pivot ([module docs](self#two-phase-simplex)) enters [`largest_gain_column`] when no column
/// is material and [`simplex_certificate_passes`] is false. Without a positive gain or a pivot left, the phase ends
/// `Stationary`, so the endpoint checks decide the status, and a guarded run still gets its plain run. After the
/// first certificate pivot, the budget also ends the phase `Stationary`, never `Limit`, even when the pivots exposed a
/// material column.
/// A certificate pivot never proposes a ray: a column without a blocking row is always material.
///
/// Phase I never returns a ray. Its artificial sum has the lower limit zero, so in exact arithmetic every column with
/// a positive reduced cost has a blocking row. A Phase-I column without a row above the [`pivot_floor`] therefore
/// has a rounding-level cost. The phase drops that column and enters the next material column.
///
/// In the guarded tableau, a leaving row with a negative right-hand side holds a basic value that rounding, or a
/// row skipped by the floor, moved below zero. The ratio test counts that value as zero, so the pivot first sets it
/// to zero. The entering variable then starts at zero, not at a negative value divided by the pivot.
/// This changes the represented right-hand side by that small amount. The endpoint checks on the caller model qualify the result.
/// The plain tableau keeps the value, as the textbook pivot does.
fn simplex_phase(
    tableau: &mut Tableau,
    run: &mut SimplexRun<'_>,
    phase: u8,
    objective_unit: f64,
) -> PhaseEnd {
    let pivot_tolerance = run.rules.pivot_tolerance();
    let mut certificate_continuation = false;
    loop {
        let mut improving = improving_columns(
            tableau,
            run.options.optimality_tolerance,
            objective_unit,
            pivot_tolerance,
        );
        if improving.is_empty() && phase == 2 && !simplex_certificate_passes(tableau, run) {
            certificate_continuation = true;
            match largest_gain_column(tableau, pivot_tolerance) {
                Some(j) if run.pivots < run.options.max_iterations => improving.push(j),
                _ => return PhaseEnd::Stationary,
            }
        }
        let (entering, row, step) = loop {
            let Some(&first) = improving.first() else {
                return PhaseEnd::Stationary;
            };
            if run.pivots >= run.options.max_iterations {
                return if certificate_continuation {
                    PhaseEnd::Stationary
                } else {
                    PhaseEnd::Limit
                };
            }
            let objective_row = tableau.basis.len();
            let entering = match run.options.pivot_rule {
                PivotRule::Bland => first,
                PivotRule::Dantzig => improving.iter().copied().fold(first, |best, j| {
                    if tableau.rows[(objective_row, j)] > tableau.rows[(objective_row, best)] {
                        j
                    } else {
                        best
                    }
                }),
            };
            match ratio_test(
                tableau,
                entering,
                run.options.feasibility_tolerance,
                run.options.pivot_rule,
                pivot_tolerance,
            ) {
                Some((row, step)) => break (entering, row, step),
                None if phase == 1 => improving.retain(|&j| j != entering),
                None => {
                    return PhaseEnd::Ray(tableau_ray(tableau, entering, pivot_tolerance));
                }
            }
        };
        let rhs_column = tableau.rows.ncols() - 1;
        if run.rules == TableauRules::Guarded && tableau.rows[(row, rhs_column)] < 0.0 {
            tableau.rows[(row, rhs_column)] = 0.0;
        }
        if !pivot(tableau, row, entering) {
            return PhaseEnd::Numerical;
        }
        run.pivots += 1;
        record_pivot(tableau, run, phase, step);
    }
}

/// Return the tableau direction of an unblocked entering column: one unit of that column, and the change of each basic value.
///
/// Inputs are the unblocked entering column and the floor share `pivot_tolerance` of the tableau rules.
/// Output has one entry per tableau column. A basic entry is minus the column entry of its row.
/// An entry at or below the [`pivot_floor`] counts as zero, as in the ratio test that found no blocking row.
/// A rounding-level entry would otherwise give a coordinate with a finite bound a rounding-level slope toward that bound.
/// The ray checks on the caller model would then refuse the direction for that rounding alone.
fn tableau_ray(tableau: &Tableau, entering: usize, pivot_tolerance: f64) -> DVector<f64> {
    let floor = pivot_floor(tableau, entering, pivot_tolerance);
    let mut ray = DVector::zeros(tableau.rows.ncols() - 1);
    ray[entering] = 1.0;
    for (i, &basic) in tableau.basis.iter().enumerate() {
        let coefficient = tableau.rows[(i, entering)];
        if coefficient.abs() > floor {
            ray[basic] = -coefficient;
        }
    }
    ray
}

/// Remove zero artificial basic variables by pivots, or delete their redundant rows.
///
/// Input is a tableau at the end of Phase I. Pivots count against the shared budget and belong to Phase I.
/// Each artificial row enters the first nonbasic real column with a coefficient above `feasibility_tolerance`.
/// A row with only smaller real coefficients is a redundant equation, so its deletion keeps the feasible set.
/// The artificial value has no absolute limit here. A right-hand side near `2^26` can leave rounding above an absolute limit
/// on an exactly feasible model. The relative primal and dual checks on the caller model qualify the final point.
fn remove_artificial_basis(tableau: &mut Tableau, run: &mut SimplexRun<'_>) -> PhaseEnd {
    let first_artificial = run.model.first_artificial;
    let tolerance = run.options.feasibility_tolerance;
    while let Some(row) = tableau.basis.iter().position(|&j| j >= first_artificial) {
        let entering = (0..first_artificial)
            .find(|&j| !tableau.basis.contains(&j) && tableau.rows[(row, j)].abs() > tolerance);
        if let Some(j) = entering {
            if run.pivots >= run.options.max_iterations {
                return PhaseEnd::Limit;
            }
            if !pivot(tableau, row, j) {
                return PhaseEnd::Numerical;
            }
            run.pivots += 1;
            record_pivot(tableau, run, 1, 0.0);
        } else if (0..first_artificial).all(|j| tableau.rows[(row, j)].abs() <= tolerance) {
            // The artificial column identifies its original equality even after row operations.
            if let Some(index) = run.model.initial_basis[run.model.locations.len()..]
                .iter()
                .position(|&column| column == tableau.basis[row])
            {
                run.redundant_equalities.push(index);
            }
            tableau.rows =
                std::mem::replace(&mut tableau.rows, DMatrix::zeros(0, 0)).remove_row(row);
            tableau.basis.remove(row);
        } else {
            return PhaseEnd::Numerical;
        }
    }
    PhaseEnd::Stationary
}

/// Return the caller point of the tableau origin: the lower bound, or zero clipped to the upper bound of a free coordinate.
fn simplex_origin(bounds: &ProgramBounds) -> Array1<f64> {
    Array1::from_iter((0..bounds.lower.len()).map(|j| {
        if bounds.lower[j].is_finite() {
            bounds.lower[j]
        } else {
            bounds.upper[j].min(0.0)
        }
    }))
}

/// Return the tableau value of each design and `x_minus` column. A nonbasic column has the value zero.
fn design_values(model: &SimplexModel, tableau: &Tableau) -> DVector<f64> {
    let rhs_column = tableau.rows.ncols() - 1;
    let mut values = DVector::zeros(model.design_columns);
    for (i, &j) in tableau.basis.iter().enumerate() {
        if j < model.design_columns {
            values[j] = tableau.rows[(i, rhs_column)];
        }
    }
    values
}

/// Map the basic design values of a tableau to caller coordinates.
///
/// A shifted coordinate returns `x = (z + lower / s) * s`, which stays finite for every finite bound.
/// A free coordinate returns `x = x_plus - x_minus`. Its two columns are exact negatives, so they cannot both be basic.
fn simplex_point(model: &SimplexModel, tableau: &Tableau) -> Array1<f64> {
    let values = design_values(model, tableau);
    let n = model.scale.len();
    let mut point =
        Array1::from_iter((0..n).map(|j| (values[j] + model.scaled_lower[j]) * model.scale[j]));
    for (k, &j) in model.free.iter().enumerate() {
        point[j] -= values[n + k];
    }
    point
}

/// Map a tableau direction to a caller direction. A direction has no lower-bound shift.
fn simplex_direction(model: &SimplexModel, ray: &DVector<f64>) -> Array1<f64> {
    let n = model.scale.len();
    let mut direction = Array1::from_iter((0..n).map(|j| ray[j] * model.scale[j]));
    for (k, &j) in model.free.iter().enumerate() {
        direction[j] -= ray[n + k];
    }
    direction
}

/// Retain one completed simplex pivot under the three retention controls of [`SimplexOptions`].
///
/// Inputs are the tableau after the pivot, the run, the phase (one for feasibility and cleanup, two for
/// optimization), and the ratio-test step. The record holds the absolute pivot count `run.pivots`.
/// No snapshot is built when `retain_history` is false or `history_limit` is `Some(0)`. The tableau is copied
/// only when `retain_tableau` is true. A record beyond `history_limit` removes the oldest record, so the run never
/// holds more than the cap. Retention reads the tableau only, so it cannot change a pivot or a count.
fn record_pivot(tableau: &Tableau, run: &mut SimplexRun<'_>, phase: u8, step: f64) {
    let options = run.options;
    if !options.retain_history || options.history_limit == Some(0) {
        return;
    }
    let point = simplex_point(run.model, tableau);
    let objective_value = objective_value(&point, &run.program.linear, run.program.constant, None);
    let rows = &tableau.rows;
    run.history.push_back(ProgramIteration {
        iteration: run.pivots,
        phase,
        point,
        objective_value,
        active_inequalities: Vec::new(),
        basis: tableau.basis.clone(),
        at_upper: None,
        step_size: step,
        interior_point: None,
        admm: None,
        tableau: options
            .retain_tableau
            .then(|| Array2::from_shape_fn(rows.shape(), |(i, j)| rows[(i, j)])),
    });
    if options
        .history_limit
        .is_some_and(|limit| run.history.len() > limit)
    {
        run.history.pop_front();
    }
}

/// Convert one dual row weight to the caller multiplier of that row, before any coordinate scale.
///
/// The row sign and the row scale cancel their transformation. `objective_scale` restores the caller objective unit.
/// The product `-dual * sign * objective_scale / row_scale` uses [`scaled_ratio`], so a representable multiplier stays
/// finite also when `dual * objective_scale` alone would overflow. A multiplier beyond the floating-point range is an
/// infinity, and the KKT residuals of the result are then unavailable.
fn row_multiplier(
    model: &SimplexModel,
    dual: &DVector<f64>,
    row: usize,
    objective_scale: f64,
) -> f64 {
    scaled_ratio(
        &[-dual[row] * model.signs[row], objective_scale],
        &[model.row_scale[row]],
    )
}

/// Split a finite nonzero value into a binary mantissa and an exponent: `value = mantissa * 2^exponent`.
///
/// Input is any `f64`. Output mantissa has a magnitude in `[0.5, 1)` and the sign of `value`. Zero and nonfinite values
/// return themselves with exponent zero. A subnormal value is first multiplied by `2^64`, which is exact.
/// The standard library has no `frexp`, so the function reads the exponent field of the IEEE 754 bit layout.
fn binary_parts(value: f64) -> (f64, i32) {
    if value == 0.0 || !value.is_finite() {
        return (value, 0);
    }
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // 2^64 moves every subnormal value into the normal range without rounding.
        let (mantissa, exponent) = binary_parts(value * power_of_two(64));
        return (mantissa, exponent - 64);
    }
    // The biased exponent 1022 gives the binade [0.5, 1).
    let mantissa = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1022_u64 << 52));
    (mantissa, biased - 1022)
}

/// Return the exact power of two `2^exponent` for an exponent of the normal range, `-1022..=1023`.
fn power_of_two(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// Return `value * 2^exponent` for a value with a magnitude in `[2^-3, 2^3)`, rounded once.
///
/// Each step multiplies by `2^1000` or `2^-1000`, which keeps such a value normal and finite, so only the last
/// step rounds, overflows, or underflows. With two or more steps in one direction the result lies far outside the
/// floating-point range, and every step order gives the same infinity or zero.
fn scale_by_power_of_two(mut value: f64, mut exponent: i32) -> f64 {
    while exponent > 1000 {
        value *= power_of_two(1000);
        exponent -= 1000;
    }
    while exponent < -1000 {
        value *= power_of_two(-1000);
        exponent += 1000;
    }
    value * power_of_two(exponent)
}

/// Return the product of `factors` divided by the product of `divisors`, without an early overflow or underflow.
///
/// Inputs are at most two factors and two positive divisors. The function multiplies and divides the binary mantissas
/// ([`binary_parts`]) from left to right, adds and subtracts the exponents, and rebuilds the value with
/// [`scale_by_power_of_two`]. The mantissa result has a magnitude in `(2^-2, 2^2)`, so only a result beyond the
/// floating-point range overflows or underflows. In the normal range the result has the same bits as the plain
/// left-to-right expression, because a power-of-two scale does not change a rounding. For example, `2 * 1e308 / 1e308`
/// gives `2` here and infinity as a plain expression. A zero or nonfinite input uses the plain expression.
fn scaled_ratio(factors: &[f64], divisors: &[f64]) -> f64 {
    debug_assert!(factors.len() <= 2 && divisors.len() <= 2);
    if factors
        .iter()
        .chain(divisors)
        .any(|value| *value == 0.0 || !value.is_finite())
    {
        let product: f64 = factors.iter().product();
        return divisors
            .iter()
            .fold(product, |value, divisor| value / divisor);
    }
    let mut mantissa = 1.0;
    let mut exponent = 0_i32;
    for &factor in factors {
        let (part, power) = binary_parts(factor);
        mantissa *= part;
        exponent += power;
    }
    for &divisor in divisors {
        let (part, power) = binary_parts(divisor);
        mantissa /= part;
        exponent -= power;
    }
    scale_by_power_of_two(mantissa, exponent)
}

/// Return the reduced cost `cost[j] - y' A[j]` of one design column in tableau units.
fn design_reduced_cost(model: &SimplexModel, dual: &DVector<f64>, cost: f64, column: usize) -> f64 {
    cost - (0..dual.len())
        .map(|i| model.matrix[(i, column)] * dual[i])
        .sum::<f64>()
}

/// Convert the Phase II dual row weights to multipliers in caller units.
///
/// Inputs are the model, basic columns, and one weight per model row. Outputs fill the four multiplier arrays of `result`.
/// Every conversion `a * b / c` (and `a * b / (c * d)` for an upper bound) uses [`scaled_ratio`], so a representable
/// multiplier is finite. A multiplier beyond the floating-point range stays an infinity; the KKT residuals are then
/// unavailable, so the status cannot be `Optimal`.
/// An upper-bound row works in `z`, so dividing by the coordinate scale gives its multiplier per caller unit.
/// An implied upper bound of the guarded tableau has no row, so its multiplier stays zero, and the implying row carries it.
/// A finite lower bound has no row. The nonbasic reduced cost of its column is its multiplier, by stationarity.
/// A basic column has a zero reduced cost. A free coordinate has no bound to hold a reduced cost,
/// so any remaining value appears in the stationarity residual.
fn install_simplex_multipliers(
    result: &mut ProgramResult,
    model: &SimplexModel,
    basis: &[usize],
    dual: &DVector<f64>,
) {
    let objective_scale = model.objective_scale;
    for (i, location) in model.locations.iter().enumerate() {
        match *location {
            SimplexRow::Inequality(k) => {
                result.inequality_multipliers[k] = row_multiplier(model, dual, i, objective_scale);
            }
            SimplexRow::Upper(j) => {
                result.upper_bound_multipliers[j] = scaled_ratio(
                    &[-dual[i] * model.signs[i], objective_scale],
                    &[model.row_scale[i], model.scale[j]],
                );
            }
        }
    }
    let inequality_count = model.locations.len();
    for k in 0..result.equality_multipliers.len() {
        result.equality_multipliers[k] =
            row_multiplier(model, dual, inequality_count + k, objective_scale);
    }
    for j in 0..model.scale.len() {
        if model.free.binary_search(&j).is_err() && !basis.contains(&j) {
            result.lower_bound_multipliers[j] = scaled_ratio(
                &[
                    design_reduced_cost(model, dual, model.cost[j], j),
                    objective_scale,
                ],
                &[model.scale[j]],
            );
        }
    }
}

/// Return the movement limit of each design and `x_minus` column from its bound width and from eligible rows.
///
/// Inputs are the model and its program. Output has one nonnegative or infinite limit per column.
/// For `a' z <= b` with `a >= 0`, `b >= 0`, and `z >= 0`, each column with `a[j] > 0` satisfies `z[j] <= b / a[j]`.
/// An equality row with only nonpositive coefficients and a zero right-hand side is eligible after a sign change.
/// The factor above one keeps rounding from excluding a feasible boundary. Only the dual bound uses these limits.
fn simplex_coordinate_limits(model: &SimplexModel, program: &LinearProgram) -> Vec<f64> {
    let bounds = &program.bounds;
    let mut limits = vec![f64::INFINITY; model.design_columns];
    for (j, limit) in limits.iter_mut().enumerate().take(model.scale.len()) {
        if bounds.lower[j].is_finite() {
            *limit = bounds.upper[j] / model.scale[j] - model.scaled_lower[j];
        }
    }
    let inequality_count = model.locations.len();
    for i in 0..model.rhs.len() {
        let coefficient = |j: usize| model.matrix[(i, j)];
        let columns = 0..model.design_columns;
        let rhs = model.rhs[i];
        // A sign-changed inequality had a negative right-hand side, so it does not limit a column.
        let eligible = if i < inequality_count {
            model.signs[i] > 0.0 && columns.clone().all(|j| coefficient(j) >= 0.0)
        } else {
            columns.clone().all(|j| coefficient(j) >= 0.0)
                || (rhs == 0.0 && columns.clone().all(|j| coefficient(j) <= 0.0))
        };
        if eligible {
            for j in columns.filter(|&j| coefficient(j) != 0.0) {
                let implied = (rhs / coefficient(j).abs()) * (1.0 + 4.0 * f64::EPSILON);
                limits[j] = limits[j].min(implied);
            }
        }
    }
    limits
}

/// Return a weak-duality lower bound of the tableau objective, or `None` when the dual gives no finite bound.
///
/// Inputs are the model, one Phase II weight per row, and one movement limit per design column.
/// For nonnegative `z` and sign-corrected weights `y`, `cost' z = y' rhs + r' z` with residual cost `r = cost - y' A`.
/// A negative `r[j]` lowers the bound by `r[j] * limit[j]`. On a column without a finite limit it gives no finite bound.
/// A residual within its dot-product rounding, `8 * (rows + 1) * eps * (abs(cost[j]) + abs(A[j])' abs(y))`, cannot be told
/// apart from zero. It counts as zero, because a basic or free column with an exact zero residual would otherwise fail at random.
fn simplex_dual_bound(model: &SimplexModel, dual: &DVector<f64>, limits: &[f64]) -> Option<f64> {
    let mut weights = dual.clone();
    for i in 0..model.locations.len() {
        if weights[i] * model.signs[i] > 0.0 {
            weights[i] = 0.0;
        }
    }
    let roundoff = 8.0 * (model.rhs.len() + 1) as f64 * f64::EPSILON;
    let mut bound = model.rhs.dot(&weights);
    for (j, &limit) in limits.iter().enumerate() {
        let residual = design_reduced_cost(model, &weights, model.cost[j], j);
        if !residual.is_finite() {
            return None;
        }
        if residual < 0.0 {
            if limit.is_finite() {
                bound += residual * limit;
            } else {
                let size = model.cost[j].abs()
                    + (0..weights.len())
                        .map(|i| (model.matrix[(i, j)] * weights[i]).abs())
                        .sum::<f64>();
                if residual < -roundoff * size {
                    return None;
                }
            }
        }
    }
    bound.is_finite().then_some(bound)
}

/// Convert a tableau objective bound to caller units: undo the objective scale, then add the shift and the constant.
fn simplex_caller_bound(model: &SimplexModel, program: &LinearProgram, bound: f64) -> f64 {
    let shift = compensated_dot(
        (0..model.scale.len())
            .filter(|&j| program.bounds.lower[j].is_finite())
            .map(|j| (program.linear[j], program.bounds.lower[j])),
    );
    bound * model.objective_scale + shift + program.constant
}

/// Compare the tableau objective with its dual bound, in normalized cost units.
///
/// The gap passes when `abs(gap) <= tolerance * max(1, abs(primal), abs(dual))`.
/// These units exclude the additive constant and the lower-bound shift, so large offsets cannot hide a gap.
fn simplex_gap_closed(
    model: &SimplexModel,
    values: &DVector<f64>,
    dual_bound: Option<f64>,
    tolerance: f64,
) -> bool {
    dual_bound.is_some_and(|dual| {
        let primal: f64 = (0..model.design_columns)
            .map(|j| model.cost[j] * values[j])
            .sum();
        let gap = primal - dual;
        gap.is_finite() && gap.abs() <= tolerance * primal.abs().max(dual.abs()).max(1.0)
    })
}

/// Return multipliers with their rounding noise removed, on a short binary grid.
///
/// Inputs are the caller-row and equality multipliers. Outputs have the same shapes. All-zero input stays zero.
/// The function divides all multipliers by the smallest significant magnitude. It rounds each ratio to a multiple of `2^-20`
/// and clears a magnitude below `2^-30` of the largest one.
/// Integer rows often have small rational multipliers. The noisy multipliers `[1 + 2^-52, 1, -1]` become `[1, 1, -1]`,
/// which cancel exactly on a free coordinate. The result is only a candidate: [`verified_contradiction`] still decides.
fn short_multipliers(parts: [&mut Array1<f64>; 2]) {
    let largest = parts
        .iter()
        .flat_map(|part| part.iter())
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    if largest == 0.0 {
        return;
    }
    let cutoff = largest * 2.0_f64.powi(-30);
    let unit = parts
        .iter()
        .flat_map(|part| part.iter())
        .map(|value| value.abs())
        .filter(|&value| value > cutoff)
        .fold(f64::INFINITY, f64::min);
    let grid = 2.0_f64.powi(20);
    for part in parts {
        part.mapv_inplace(|value| {
            if value.abs() > cutoff {
                (value / unit * grid).round() / grid
            } else {
                0.0
            }
        });
    }
}

/// Express the Phase-I dual as separating certificate candidates in caller units, and verify them against the caller rows.
///
/// Inputs are the model, the tableau at the end of Phase I, the Phase-I cost, the program, and the positive `tolerance`.
/// Output is the list of candidates that the function built, in build order, each with its verdict. A separating
/// vector `y` has `y' column <= 0` for each real column and `y' rhs > 0`. Together with nonnegative real variables,
/// this contradicts `Mz = rhs`. `y' rhs` equals the negative combined right-hand side of the caller multipliers, in
/// exact arithmetic. The scaled rows are rounded, so that value alone proves nothing. [`verified_contradiction`]
/// therefore decides. The upper-bound rows of the tableau give no multipliers. The verifier minimizes the combined row
/// over the box, so a bound added to that row cannot raise its minimum.
///
/// The verifier needs an exact coefficient sign on each coordinate without a bound in the descending direction.
/// A basic column has a zero reduced cost, so rounding alone would set that sign. The function therefore tries two candidates:
/// 1. Short multipliers ([`short_multipliers`]). They cancel exactly when the true multipliers are small rational numbers.
///    A free coordinate has no other way to pass.
/// 2. Multipliers with a small positive coefficient margin on every coordinate that has only a lower bound.
///    The solve targets a reduced cost equal to the margin on such a basic column.
///    The coefficient then points to the finite lower bound beyond the rounding of the solve.
///
/// Listing rule, zero to two entries:
/// - A candidate whose basis solve fails ([`basis_dual`] returns `None`, also for a nonfinite weight) is not listed,
///   and the loop stops.
/// - A candidate with a finite dual is listed with the multipliers that the verifier tests: the short-grid form for
///   the plain candidate, the unrounded form for the margin candidate.
/// - A listed candidate whose separation is not above `tolerance` (or is NaN) has no verdict (`contradiction` and
///   `stationarity_residual` are `None`), and the loop stops.
/// - The loop stops after the first verified candidate.
///
/// So infeasibility is proven exactly when the last listed candidate has a contradiction.
/// Each candidate proves infeasibility only through the verifier, so its construction needs no proof.
/// A margin can use up a very small separation; the second candidate then has no verdict.
/// Tradeoff: rounded multipliers of general real rows rarely cancel exactly on a free coordinate.
/// A truly infeasible problem with such rows and a free coordinate in the Phase-I basis can therefore give `NumericalError`.
fn separating_certificate(
    model: &SimplexModel,
    tableau: &Tableau,
    phase_one: &DVector<f64>,
    program: &LinearProgram,
    tolerance: f64,
) -> Vec<InfeasibilityCandidate> {
    let bounds = &program.bounds;
    let n = model.scale.len();
    let caller_count = program.constraints.inequality_rhs.len();
    let inequality_count = model.locations.len();
    let margin_size = 64.0 * 8.0 * (model.rhs.len() + 1) as f64 * f64::EPSILON;
    let mut candidates = Vec::new();
    for margin in [0.0, margin_size] {
        let mut target = phase_one.clone();
        for &j in &tableau.basis {
            if j < n && bounds.lower[j].is_finite() && !bounds.upper[j].is_finite() {
                target[j] = -margin;
            }
        }
        let Some(dual) = basis_dual(model, &tableau.basis, &target) else {
            break;
        };
        let separation = model.rhs.dot(&dual);
        let mut caller = Array1::zeros(caller_count);
        for (i, location) in model.locations.iter().enumerate() {
            if let SimplexRow::Inequality(k) = *location {
                caller[k] = row_multiplier(model, &dual, i, 1.0).max(0.0);
            }
        }
        let mut equality_multipliers = Array1::from_iter(
            (inequality_count..model.rhs.len()).map(|i| row_multiplier(model, &dual, i, 1.0)),
        );
        if margin == 0.0 {
            short_multipliers([&mut caller, &mut equality_multipliers]);
        }
        if separation.is_nan() || separation <= tolerance {
            candidates.push(InfeasibilityCandidate {
                separation,
                inequality_multipliers: caller,
                equality_multipliers,
                contradiction: None,
                stationarity_residual: None,
            });
            break;
        }
        let (contradiction, stationarity_residual) =
            verified_contradiction(&caller, &equality_multipliers, program);
        candidates.push(InfeasibilityCandidate {
            separation,
            inequality_multipliers: caller,
            equality_multipliers,
            contradiction,
            stationarity_residual,
        });
        if contradiction.is_some() {
            break;
        }
    }
    candidates
}

/// Hold the combination of the caller rows in one coordinate `j` for [`verified_contradiction`].
struct CombinedColumn {
    /// Pairs of a row multiplier and the coefficient of that row in coordinate `j`.
    pairs: Vec<(f64, f64)>,
    /// Combined coefficient `g[j]`, a compensated sum of the pair products.
    coefficient: f64,
    /// Term size `sum(abs(multiplier * coefficient))` of `g[j]`.
    size: f64,
}

/// Prove a contradiction from multipliers with the caller coefficients and right-hand sides.
///
/// Inputs are the nonnegative caller-row multipliers, the equality multipliers, and the program.
/// Output is `(contradiction, stationarity_residual)`. `contradiction` is the positive `min(g' x) - R`, or `None` when
/// the proof is uncertain. The combination of the rows gives `g' x <= R` for every feasible `x`. Thus `min(g' x) > R`
/// over the box is a contradiction.
/// Compensated sums evaluate `g` and `R`, because their terms cancel by design.
/// The bounds enter only through this minimum. Adding the bound row `x[j] <= u[j]` with a multiplier `v >= 0` subtracts `v * (u[j] - x[j]) >= 0`
/// from the contradiction at each box point, so bound multipliers cannot strengthen the proof.
/// The exact sign of each `g[j]` selects its descending direction. A term `g[j] * x[j]` has the minimum `g[j] * endpoint`
/// when the box has a finite endpoint in that direction. A nonzero `g[j]` without such an endpoint has no minimum, so the proof fails.
/// A small remainder is not harmless here: the rows `8*x1 + (8+2^-49)*x2 = 8`, `5*x1 + (5+2^-50)*x2 = 4` admit the distant point `[-2^52, 2^52]` exactly,
/// although rounded multipliers suggest a contradiction.
/// Each minimum term has the coefficient-evaluation error `8 * (rows + 1) * eps * sum(abs(terms)) * abs(endpoint)`.
/// The contradiction must exceed these errors and the same relative bound on `R` and on the minimum terms.
/// An unsafe product in any sum rejects the proof ([`product_is_unsafe`]). The rows `2^-1000*x = 2^-500`, `x = 2^500` are feasible,
/// but the multiplier `-2^-75` has a coefficient that underflows to zero and leaves only `R = -2^-575`.
///
/// `stationarity_residual` is a diagnostic that does not change the verdict. It is the largest `abs(g[j]) / size[j]`,
/// with `size[j] = sum_i abs(A[i, j]) * abs(y[i])`, over the coordinates without a finite bound in the descending
/// direction of the rounded `g[j]`: `g[j] > 0` with no lower bound, or `g[j] < 0` with no upper bound. Such a
/// coordinate must cancel exactly for a proof. It is zero when no such coordinate exists. It is computed after the
/// right-hand-side products passed the safety test, when `R`, every `g[j]`, and every `size[j]` are finite, and before
/// the exact-sign loop; otherwise it is `None`.
fn verified_contradiction(
    caller: &Array1<f64>,
    equality: &Array1<f64>,
    program: &LinearProgram,
) -> (Option<f64>, Option<f64>) {
    let (bounds, constraints) = (&program.bounds, &program.constraints);
    let term_size =
        |pairs: &[(f64, f64)]| -> f64 { pairs.iter().map(|&(a, b)| (a * b).abs()).sum() };
    let row_count = caller.len() + equality.len();
    let roundoff = 8.0 * (row_count + 1) as f64 * f64::EPSILON;
    let rhs_pairs: Vec<(f64, f64)> = caller
        .iter()
        .copied()
        .zip(constraints.inequality_rhs.iter().copied())
        .chain(
            equality
                .iter()
                .copied()
                .zip(constraints.equality_rhs.iter().copied()),
        )
        .collect();
    if rhs_pairs.iter().any(|&(a, b)| product_is_unsafe(a, b)) {
        return (None, None);
    }
    let combined = compensated_dot(rhs_pairs.iter().copied());
    let columns: Vec<CombinedColumn> = (0..bounds.lower.len())
        .map(|j| {
            let pairs: Vec<(f64, f64)> = caller
                .iter()
                .copied()
                .zip(constraints.inequality_matrix.column(j).iter().copied())
                .chain(
                    equality
                        .iter()
                        .copied()
                        .zip(constraints.equality_matrix.column(j).iter().copied()),
                )
                .collect();
            let coefficient = compensated_dot(pairs.iter().copied());
            let size = term_size(&pairs);
            CombinedColumn {
                pairs,
                coefficient,
                size,
            }
        })
        .collect();
    let stationarity_residual = (combined.is_finite()
        && columns
            .iter()
            .all(|column| column.coefficient.is_finite() && column.size.is_finite()))
    .then(|| {
        columns
            .iter()
            .enumerate()
            .filter(|(j, column)| {
                (column.coefficient > 0.0 && !bounds.lower[*j].is_finite())
                    || (column.coefficient < 0.0 && !bounds.upper[*j].is_finite())
            })
            .map(|(_, column)| column.coefficient.abs() / column.size)
            .fold(0.0_f64, f64::max)
    });
    let mut size = term_size(&rhs_pairs);
    let mut minimum = 0.0_f64;
    for (j, column) in columns.iter().enumerate() {
        let Some(sign) = exact_dot_sign(column.pairs.iter().copied()) else {
            return (None, stationarity_residual);
        };
        let endpoint = match sign {
            Ordering::Equal => continue,
            Ordering::Greater => bounds.lower[j],
            Ordering::Less => bounds.upper[j],
        };
        if !endpoint.is_finite() {
            return (None, stationarity_residual);
        }
        let term = column.coefficient * endpoint;
        minimum += term - roundoff * column.size * endpoint.abs();
        size += term.abs();
    }
    let contradiction = minimum - combined;
    // A nonfinite value fails this comparison, so it cannot prove a contradiction.
    (
        (contradiction > roundoff * size).then_some(contradiction),
        stationarity_residual,
    )
}

// Verify a proposed simplex ray on the caller model: a feasible origin and an improving recession direction.
///
/// Inputs are the origin and the direction in caller coordinates, and the program. Output is true only when every check passes.
/// The origin must meet each row and bound within rounding. The direction must have `A d <= 0`, `E d = 0`, `d[j] >= 0` on a finite lower bound,
/// `d[j] <= 0` on a finite upper bound, and a strictly negative objective slope. Then `origin + t * d` stays feasible for every `t >= 0`,
/// and the objective has no lower limit.
///
/// The origin and the objective slope use the cancellation error bound `8 * (n + 2) * eps * sum(abs(terms))`. An origin passes within this bound,
/// because its exact residual cannot be told apart from zero. The bound is relative to the terms, so the rows `x1 = 0`, `x1 = 1e-14` fail at the origin `x1 = 0`.
/// A true problem with `3 * x1 = 1` passes at the rounded origin. The objective slope must lie below minus its bound, because a zero slope gives no descent.
/// Thus `c = [2, -1, 1]`, `A = [[-2, 0, 1], [-2, 3, -5]]`, `b = 0`, `x >= 0`, with `d = [1, 4, 2]`, fails:
/// rounding removed a blocking coefficient, and its slope is exactly zero.
///
/// The row slopes `A d` and `E d` use exact signs ([`ray_keeps_rows`]). A wrong or unavailable sign fails the check.
/// A ray goes to any distance, so a rounding-level slope grows without limit. The free problem `c = [-1, 0]`, `E = [[1, 1 + 2^-52], [1, 1]]`, `d = 0`
/// forces `x = 0`, although a computed direction near `[1, -1]` has only a rounding-level slope.
/// Tradeoff: a computed direction rarely has an exact zero slope on a binding row with general real coefficients,
/// so a truly unbounded problem with such a row can give `NumericalError`.
///
/// Limit: the origin check stays relative, because an origin stays at one point and the solver defines feasible by a relative tolerance.
/// A ray from a rounded origin can therefore pass on rows that are inconsistent only at a rounding level.
/// `c = [0, -1]`, `E = [[3, 0], [3, 0]]`, `d = [1, 1 + 2^-51]` reports `Unbounded`, although no exact point meets both rows.
///
/// An unsafe product ([`product_is_unsafe`]) or a nonfinite value fails the check. This includes an origin residual or a sum of absolute products
/// beyond the floating-point range, because an infinite error bound accepts any residual.
fn simplex_verified_ray(origin: &Array1<f64>, ray: &Array1<f64>, program: &LinearProgram) -> bool {
    let (bounds, constraints) = (&program.bounds, &program.constraints);
    let n = ray.len();
    let roundoff = 8.0 * (n + 2) as f64 * f64::EPSILON;
    let bounded_dot = |pairs: Vec<(f64, f64)>| -> Option<(f64, f64)> {
        if pairs.iter().any(|&(a, b)| product_is_unsafe(a, b)) {
            return None;
        }
        let size: f64 = pairs.iter().map(|&(a, b)| (a * b).abs()).sum();
        let value = compensated_dot(pairs.iter().copied());
        (value.is_finite() && size.is_finite()).then_some((value, roundoff * size))
    };
    if origin.iter().chain(ray).any(|value| !value.is_finite()) {
        return false;
    }
    for j in 0..n {
        let (x, step) = (origin[j], ray[j]);
        let (lower, upper) = (bounds.lower[j], bounds.upper[j]);
        if lower.is_finite() && (step < 0.0 || x < lower - roundoff * (x.abs() + lower.abs())) {
            return false;
        }
        if upper.is_finite() && (step > 0.0 || x > upper + roundoff * (x.abs() + upper.abs())) {
            return false;
        }
    }
    for (matrix, rhs, equality) in [
        (
            &constraints.inequality_matrix,
            &constraints.inequality_rhs,
            false,
        ),
        (
            &constraints.equality_matrix,
            &constraints.equality_rhs,
            true,
        ),
    ] {
        for (row, &value) in matrix.rows().into_iter().zip(rhs) {
            let at_origin: Vec<(f64, f64)> = row
                .iter()
                .zip(origin)
                .map(|(&a, &b)| (a, b))
                .chain(std::iter::once((value, -1.0)))
                .collect();
            let Some((sum, allowance)) = bounded_dot(at_origin) else {
                return false;
            };
            let excess = if equality { sum.abs() } else { sum };
            if excess > allowance {
                return false;
            }
        }
    }
    if !ray_keeps_rows(ray, constraints) {
        return false;
    }
    bounded_dot(
        program
            .linear
            .iter()
            .zip(ray)
            .map(|(&a, &b)| (a, b))
            .collect(),
    )
    .is_some_and(|(slope, allowance)| slope < -allowance)
}

/// Create a non-successful result with correctly sized optional evidence and multiplier arrays.
fn empty_result(n: usize, constraints: &LinearConstraints) -> ProgramResult {
    ProgramResult {
        basis: None,
        tableau: None,
        point: Array1::zeros(n),
        initial_point: Array1::zeros(n),
        preparation_result: None,
        preparation_program: None,
        subproblems: 0,
        primal_residual: None,
        dual_residual: None,
        optimality_certificate: None,
        dual_infeasibility_ray: None,
        objective_value: None,
        status: OptimizationStatus::NumericalError,
        success: false,
        feasible: None,
        message: String::new(),
        n_iterations: 0,
        phase_one_iterations: 0,
        phase_one_objective: None,
        inequality_multipliers: Array1::zeros(constraints.inequality_rhs.len()),
        equality_multipliers: Array1::zeros(constraints.equality_rhs.len()),
        lower_bound_multipliers: Array1::zeros(n),
        upper_bound_multipliers: Array1::zeros(n),
        active_inequalities: Array1::from_elem(constraints.inequality_rhs.len() + 2 * n, false),
        evidence: KktEvidence {
            primal_residual: f64::INFINITY,
            stationarity_residual: None,
            dual_residual: None,
            complementarity_residual: None,
            dual_lower_bound: None,
            duality_gap: None,
        },
        unbounded_ray: None,
        infeasibility_certificate: None,
        infeasibility_candidates: Vec::new(),
        minimum_scaled_eigenvalue: None,
        elapsed_seconds: 0.0,
        history: Vec::new(),
    }
}

/// Put combined row multipliers into separate caller, lower-bound, and upper-bound arrays.
fn install_multipliers(
    result: &mut ProgramResult,
    model: &ConstraintModel,
    lambda: &DVector<f64>,
    nu: &DVector<f64>,
) {
    let m = result.inequality_multipliers.len();
    let n = result.point.len();
    result.inequality_multipliers.fill(0.0);
    result.lower_bound_multipliers.fill(0.0);
    result.upper_bound_multipliers.fill(0.0);
    result.active_inequalities.fill(false);
    for (i, location) in model.locations.iter().enumerate() {
        let value = lambda[i];
        match *location {
            BoundLocation::Inequality(j) => {
                result.inequality_multipliers[j] = value;
                result.active_inequalities[j] = value != 0.0;
            }
            BoundLocation::Upper(j) => {
                result.upper_bound_multipliers[j] = value;
                result.active_inequalities[m + j] = value != 0.0;
            }
            BoundLocation::Lower(j) => {
                result.lower_bound_multipliers[j] = value;
                result.active_inequalities[m + n + j] = value != 0.0;
            }
        }
    }
    result.equality_multipliers = array(nu);
}

/// Mark original and finite bound rows that are tight within the relative feasibility tolerance.
fn mark_tight_rows(result: &mut ProgramResult, model: &ConstraintModel, tolerance: f64) {
    result.active_inequalities.fill(false);
    let point = vector(&result.point);
    let m = result.inequality_multipliers.len();
    let n = result.point.len();
    for (i, location) in model.locations.iter().enumerate() {
        let value = row_dot(&model.a, i, &point);
        if row_is_tight(value, model.b[i], tolerance) {
            let index = match *location {
                BoundLocation::Inequality(j) => j,
                BoundLocation::Upper(j) => m + j,
                BoundLocation::Lower(j) => m + n + j,
            };
            result.active_inequalities[index] = true;
        }
    }
}

/// Return true when a normalized row value equals its normalized right-hand side within `tolerance`.
///
/// The allowance is `tolerance * (1 + abs(rhs) + abs(value))`. A nonfinite value is never tight.
fn row_is_tight(value: f64, rhs: f64, tolerance: f64) -> bool {
    let scale = 1.0 + rhs.abs() + value.abs();
    value.is_finite() && (value - rhs).abs() <= tolerance * scale
}

/// Mark the tight rows of a linear program without the dense bound rows of [`constraint_model`].
///
/// Inputs are the final point in `result`, the caller rows, the bounds, and the relative `tolerance`.
/// The rows, their normalization, and the mask layout are those of [`mark_tight_rows`] on the dense model.
/// A bound row there has one nonzero coefficient `±1 / max(1, abs(bound))`. Its value is therefore one product,
/// and the zero products of the dense row change at most the sign of a zero value. The mask is the same.
/// A nonfinite point coordinate makes every dense row value NaN, so then no row is tight.
fn mark_tight_program_rows(
    result: &mut ProgramResult,
    constraints: &LinearConstraints,
    bounds: &ProgramBounds,
    tolerance: f64,
) {
    result.active_inequalities.fill(false);
    let point = &result.point;
    if point.iter().any(|value| !value.is_finite()) {
        return;
    }
    let m = constraints.inequality_rhs.len();
    let n = point.len();
    // The row scale of `constraint_model`: the largest coefficient or right-hand-side magnitude, or one.
    let row_scale = |largest_coefficient: f64, rhs: f64| {
        let scale = largest_coefficient.max(rhs.abs());
        if scale > 0.0 { scale } else { 1.0 }
    };
    for k in 0..m {
        let row = constraints.inequality_matrix.row(k);
        let rhs = constraints.inequality_rhs[k];
        let scale = row_scale(max_abs(row.iter().copied()), rhs);
        let value: f64 = (0..n).map(|j| (row[j] / scale) * point[j]).sum();
        result.active_inequalities[k] = row_is_tight(value, rhs / scale, tolerance);
    }
    for j in 0..n {
        let upper = bounds.upper[j];
        if upper.is_finite() {
            let scale = row_scale(1.0, upper);
            result.active_inequalities[m + j] =
                row_is_tight((1.0 / scale) * point[j], upper / scale, tolerance);
        }
    }
    for j in 0..n {
        let lower = bounds.lower[j];
        if lower.is_finite() {
            let scale = row_scale(1.0, lower);
            result.active_inequalities[m + n + j] =
                row_is_tight((-1.0 / scale) * point[j], -lower / scale, tolerance);
        }
    }
}

/// Evaluate an original-coordinate linear or quadratic objective and reject nonfinite arithmetic.
fn objective_value(
    x: &Array1<f64>,
    linear: &Array1<f64>,
    constant: f64,
    q: Option<&DMatrix<f64>>,
) -> Option<f64> {
    let mut value = constant + linear.dot(x);
    if let Some(q) = q {
        let point = vector(x);
        value += point.dot(&(q * &point));
    }
    value.is_finite().then_some(value)
}

/// Return positive coordinate scales for ordered program bounds, including outward infinite endpoints.
/// Use positive finite widths, maximum endpoint magnitudes after width overflow, or one for fixed and unbounded coordinates.
fn simplex_coordinate_scales(bounds: &ProgramBounds) -> Array1<f64> {
    Array1::from_iter((0..bounds.lower.len()).map(|j| {
        let lower = bounds.lower[j];
        let upper = bounds.upper[j];
        let width = upper - lower;
        if width.is_finite() && width > 0.0 {
            width
        } else if lower.is_finite() && upper.is_finite() && !width.is_finite() {
            lower.abs().max(upper.abs())
        } else {
            1.0
        }
    }))
}

/// Normalize a finite affine row's coordinate-scale allowance before multiplying and summing its terms.
/// Supply matching finite coefficients, a finite right-hand side and point, and positive finite coordinate scales.
/// Return the coefficient divisor, coordinate divisor, and the allowance divided by both divisors.
/// Each normalized term stays bounded even when the unnormalized allowance exceeds the floating-point range.
/// Only nonzero row columns set the coordinate divisor, so unrelated coordinate scales cannot erase a residual.
/// Native simplex and its linear callback check use these same terms.
fn simplex_row_allowance(
    row: ArrayView1<'_, f64>,
    rhs: f64,
    point: &Array1<f64>,
    coordinate_scale: &Array1<f64>,
) -> (f64, f64, f64) {
    let row_scale = row
        .iter()
        .map(|value| value.abs())
        .fold(rhs.abs(), f64::max);
    let row_scale = if row_scale > 0.0 { row_scale } else { 1.0 };
    let point_scale = (0..point.len())
        .filter(|&j| row[j] != 0.0)
        .map(|j| point[j].abs().max(coordinate_scale[j]))
        .fold(1.0_f64, f64::max);
    let allowance = (rhs.abs() / row_scale) / point_scale
        + (0..point.len())
            .filter(|&j| row[j] != 0.0)
            .map(|j| {
                (row[j].abs() / row_scale)
                    * (point[j].abs() / point_scale + coordinate_scale[j] / point_scale)
            })
            .sum::<f64>();
    (row_scale, point_scale, allowance)
}

/// Qualify a finite simplex candidate against affine rows and bounds in caller coordinates.
///
/// Inputs are matching finite affine coefficients and ordered bounds, including outward infinities.
/// Return the largest violation divided by its arithmetic and coordinate scale.
/// Nonfinite candidates return infinity. An exact zero row contributes zero.
/// Coordinate scales use positive finite bound widths, maximum endpoint magnitudes after width overflow, or one otherwise.
/// Row scales are `abs(rhs) + abs(A) * (abs(x) + coordinate_scale)`.
/// Bound scales are `coordinate_scale + abs(bound) + abs(x)`.
/// Normalize row allowances before sums, an overflowing row value before its comparison, and bound operands before subtraction.
/// These steps preserve finite extreme-scale checks.
/// This simplex-only rule keeps quadratic qualification and exact recession checks independent.
/// The guarded tableau caps the row scales for its `Optimal` decision with [`simplex_own_scale_violation`].
fn simplex_primal_residual(
    x: &Array1<f64>,
    constraints: &LinearConstraints,
    bounds: &ProgramBounds,
) -> f64 {
    if x.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let coordinate_scale = simplex_coordinate_scales(bounds);
    let mut maximum = 0.0_f64;
    for (matrix, rhs, equality) in [
        (
            &constraints.inequality_matrix,
            &constraints.inequality_rhs,
            false,
        ),
        (
            &constraints.equality_matrix,
            &constraints.equality_rhs,
            true,
        ),
    ] {
        for i in 0..rhs.len() {
            let (row_scale, point_scale, allowance) =
                simplex_row_allowance(matrix.row(i), rhs[i], x, &coordinate_scale);
            let value: f64 = (0..x.len()).map(|j| matrix[(i, j)] * x[j]).sum();
            let difference = value - rhs[i];
            let difference = if difference.is_finite() {
                (difference / row_scale) / point_scale
            } else {
                // Each normalized term has a magnitude of at most one, so this sum cannot overflow.
                let normalized: f64 = (0..x.len())
                    .map(|j| (matrix[(i, j)] / row_scale) * (x[j] / point_scale))
                    .sum();
                normalized - (rhs[i] / row_scale) / point_scale
            };
            let residual = if equality {
                difference.abs()
            } else {
                difference.max(0.0)
            };
            if !residual.is_finite() || !allowance.is_finite() {
                return f64::INFINITY;
            }
            if allowance > 0.0 {
                maximum = maximum.max(residual / allowance);
            } else if residual > 0.0 {
                return f64::INFINITY;
            }
        }
    }
    for j in 0..x.len() {
        for (bound, lower) in [(bounds.lower[j], true), (bounds.upper[j], false)] {
            if !bound.is_finite() {
                continue;
            }
            let scale = coordinate_scale[j].max(bound.abs()).max(x[j].abs());
            let value = x[j] / scale;
            let endpoint = bound / scale;
            let residual = if lower {
                (endpoint - value).max(0.0)
            } else {
                (value - endpoint).max(0.0)
            };
            let allowance = coordinate_scale[j] / scale + endpoint.abs() + value.abs();
            maximum = maximum.max(residual / allowance);
        }
    }
    maximum
}

/// Return the largest caller-row violation of a simplex point, divided by the row's own scale.
///
/// Inputs are a point and matching finite affine rows. Output is a nonnegative ratio, or infinity.
/// The guarded tableau compares this ratio with `feasibility_tolerance` before it reports `Optimal`.
///
/// The own scale of a row is `abs(b) + sum(abs(A[j]) * abs(x[j]))`, the sum of the magnitudes of the row's own
/// terms `b` and `A[j] * x[j]` at the point. No coordinate width enters it, so it caps the width-scaled row allowance
/// of [`simplex_primal_residual`]. The check divides the residual and the own scale by the largest own term `m`.
/// The largest term then becomes one, and the normalized own scale lies in `[1, n + 1]` for `n` coordinates.
/// A violation thus keeps its ratio to the own scale, even when a coordinate width is far larger than the row's
/// terms. A product that rounds below the normal floating-point range loses at most `2^-1075`, which is a
/// rounding-level share of a normal `m`. Bounds are not checked here, because `feasible` already checks them.
///
/// Two conservative rules cover the range limits of binary64 (64-bit floating point). Each one returns infinity:
/// - The row cannot be measured when a product overflows, or when `m` is below the normal range and a product of
///   two nonzero factors exists. Such a product can have lost its whole value to underflow.
/// - A positive residual whose division by `m` rounds to zero counts as a violation.
///
/// These rules can reject a true optimum, which then costs one plain run. They never accept a violation that the
/// arithmetic cannot represent. A nonfinite point also returns infinity.
fn simplex_own_scale_violation(x: &Array1<f64>, constraints: &LinearConstraints) -> f64 {
    if x.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let mut maximum = 0.0_f64;
    for (matrix, rhs, equality) in [
        (
            &constraints.inequality_matrix,
            &constraints.inequality_rhs,
            false,
        ),
        (
            &constraints.equality_matrix,
            &constraints.equality_rhs,
            true,
        ),
    ] {
        for i in 0..rhs.len() {
            let term = |j: usize| matrix[(i, j)] * x[j];
            let largest = (0..x.len())
                .map(|j| term(j).abs())
                .fold(rhs[i].abs(), f64::max);
            // Below the normal range, only exact zero products keep their whole value.
            let measurable = largest.is_finite()
                && (largest >= f64::MIN_POSITIVE
                    || (0..x.len()).all(|j| matrix[(i, j)] == 0.0 || x[j] == 0.0));
            if !measurable {
                return f64::INFINITY;
            }
            if largest == 0.0 {
                // Every term and the right-hand side are exact zeros, so the row holds exactly.
                continue;
            }
            let difference = (0..x.len()).map(term).sum::<f64>() - rhs[i];
            let normalized = if difference.is_finite() {
                difference / largest
            } else {
                // Each normalized term has a magnitude of at most one, so this sum cannot overflow.
                (0..x.len()).map(|j| term(j) / largest).sum::<f64>() - rhs[i] / largest
            };
            let residual = if equality {
                normalized.abs()
            } else {
                normalized.max(0.0)
            };
            let positive = if equality {
                difference != 0.0
            } else {
                difference > 0.0
            };
            if difference.is_finite() && positive && residual == 0.0 {
                return f64::INFINITY;
            }
            let own_scale =
                (0..x.len()).map(|j| term(j).abs() / largest).sum::<f64>() + rhs[i].abs() / largest;
            maximum = maximum.max(residual / own_scale);
        }
    }
    maximum
}

/// Calculate relative positive violations without treating overflow or NaN as feasibility.
fn primal_residual(
    x: &Array1<f64>,
    constraints: &LinearConstraints,
    bounds: &ProgramBounds,
) -> f64 {
    if x.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let mut maximum = 0.0_f64;
    for (matrix, rhs, equality) in [
        (
            &constraints.inequality_matrix,
            &constraints.inequality_rhs,
            false,
        ),
        (
            &constraints.equality_matrix,
            &constraints.equality_rhs,
            true,
        ),
    ] {
        for i in 0..rhs.len() {
            let value: f64 = (0..x.len()).map(|j| matrix[(i, j)] * x[j]).sum();
            let scale = 1.0
                + rhs[i].abs()
                + (0..x.len())
                    .map(|j| (matrix[(i, j)] * x[j]).abs())
                    .sum::<f64>();
            let residual = if equality {
                (value - rhs[i]).abs()
            } else {
                (value - rhs[i]).max(0.0)
            };
            if !value.is_finite() || !scale.is_finite() {
                return f64::INFINITY;
            }
            maximum = maximum.max(residual / scale);
        }
    }
    for j in 0..x.len() {
        if bounds.lower[j].is_finite() {
            maximum = maximum.max(relative_positive_difference(bounds.lower[j], x[j]));
        }
        if bounds.upper[j].is_finite() {
            maximum = maximum.max(relative_positive_difference(x[j], bounds.upper[j]));
        }
    }
    maximum
}

/// Return `max(a-b,0)/(1+abs(a)+abs(b))` for finite operands without overflowing either operation.
///
/// Divide each operand by their maximum magnitude first. The normalized difference and sum remain finite.
fn relative_positive_difference(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(1.0);
    let left = a / scale;
    let right = b / scale;
    (left - right).max(0.0) / (1.0 / scale + left.abs() + right.abs())
}

/// Restore finite endpoints when a returned point exceeds a bound only within the feasibility tolerance.
///
/// This includes exact fixed-coordinate restoration. Subsequent original-model checks qualify the modified candidate.
fn restore_bound_roundoff(point: &mut Array1<f64>, bounds: &ProgramBounds, tolerance: f64) {
    for j in 0..point.len() {
        if point[j] < bounds.lower[j]
            && relative_positive_difference(bounds.lower[j], point[j]) <= tolerance
        {
            point[j] = bounds.lower[j];
        }
        if point[j] > bounds.upper[j]
            && relative_positive_difference(point[j], bounds.upper[j]) <= tolerance
        {
            point[j] = bounds.upper[j];
        }
    }
}

/// Independently reconstruct KKT residuals and a convex tangent lower bound in original units.
/// Linear models use simplex coordinate scales with the width-scaled row allowance.
/// Quadratic models retain the unit-floor primal rule.
/// `simplex` replaces the two bound fields with its weak-duality bound.
fn kkt_evidence(
    x: &Array1<f64>,
    linear: &Array1<f64>,
    constant: f64,
    q: Option<&DMatrix<f64>>,
    constraints: &LinearConstraints,
    bounds: &ProgramBounds,
    result: &ProgramResult,
) -> KktEvidence {
    let n = x.len();
    let mut gradient = linear.clone();
    if let Some(q) = q {
        let point = vector(x);
        let change = (q * &point) * 2.0;
        for j in 0..n {
            gradient[j] += change[j];
        }
    }
    let mut stationary = gradient.clone();
    let mut scales = gradient.mapv(|v| 1.0 + v.abs());
    let mut dual = 0.0_f64;
    let mut complementarity = 0.0_f64;
    let mut correction = 0.0;
    for i in 0..constraints.inequality_rhs.len() {
        let value = constraints.inequality_matrix.row(i).dot(x) - constraints.inequality_rhs[i];
        let lambda = result.inequality_multipliers[i];
        dual = dual.max((-lambda).max(0.0) / (1.0 + lambda.abs()));
        let product = lambda * value;
        let scale = 1.0
            + lambda.abs()
                * (constraints.inequality_rhs[i].abs()
                    + (0..n)
                        .map(|j| (constraints.inequality_matrix[(i, j)] * x[j]).abs())
                        .sum::<f64>());
        complementarity = complementarity.max(product.abs() / scale);
        correction += lambda.max(0.0) * value;
        for j in 0..n {
            let term = constraints.inequality_matrix[(i, j)] * lambda;
            stationary[j] += term;
            scales[j] += term.abs();
        }
    }
    for i in 0..constraints.equality_rhs.len() {
        let value = constraints.equality_matrix.row(i).dot(x) - constraints.equality_rhs[i];
        let nu = result.equality_multipliers[i];
        correction += nu * value;
        for j in 0..n {
            let term = constraints.equality_matrix[(i, j)] * nu;
            stationary[j] += term;
            scales[j] += term.abs();
        }
    }
    for j in 0..n {
        for (lambda, residual) in [
            (
                result.lower_bound_multipliers[j],
                if bounds.lower[j].is_finite() {
                    bounds.lower[j] - x[j]
                } else {
                    0.0
                },
            ),
            (
                result.upper_bound_multipliers[j],
                if bounds.upper[j].is_finite() {
                    x[j] - bounds.upper[j]
                } else {
                    0.0
                },
            ),
        ] {
            dual = dual.max((-lambda).max(0.0) / (1.0 + lambda.abs()));
            complementarity = complementarity.max(
                (lambda * residual).abs()
                    / (1.0 + lambda.abs() * (1.0 + x[j].abs() + residual.abs())),
            );
            correction += lambda.max(0.0) * residual;
        }
        stationary[j] += result.upper_bound_multipliers[j] - result.lower_bound_multipliers[j];
        scales[j] +=
            result.upper_bound_multipliers[j].abs() + result.lower_bound_multipliers[j].abs();
    }
    let stationarity = (0..n)
        .map(|j| stationary[j].abs() / scales[j])
        .fold(0.0_f64, f64::max);
    // Clip tiny negative multipliers before calculating a lower bound. Then recompute its linear residual.
    let mut bound_gradient = gradient;
    for i in 0..constraints.inequality_rhs.len() {
        for j in 0..n {
            bound_gradient[j] +=
                constraints.inequality_matrix[(i, j)] * result.inequality_multipliers[i].max(0.0);
        }
    }
    for i in 0..constraints.equality_rhs.len() {
        for j in 0..n {
            bound_gradient[j] +=
                constraints.equality_matrix[(i, j)] * result.equality_multipliers[i];
        }
    }
    for j in 0..n {
        bound_gradient[j] +=
            result.upper_bound_multipliers[j].max(0.0) - result.lower_bound_multipliers[j].max(0.0);
        let endpoint = if bound_gradient[j] > 0.0 {
            bounds.lower[j]
        } else if bound_gradient[j] < 0.0 {
            bounds.upper[j]
        } else {
            x[j]
        };
        correction += bound_gradient[j] * (endpoint - x[j]);
    }
    let objective = objective_value(x, linear, constant, q);
    let lower = objective.and_then(|v| {
        let lower = v + correction;
        lower.is_finite().then_some(lower)
    });
    let gap = objective.zip(lower).map(|(v, l)| v - l);
    let finite = stationarity.is_finite()
        && dual.is_finite()
        && complementarity.is_finite()
        && stationary
            .iter()
            .chain(scales.iter())
            .all(|v| v.is_finite());
    KktEvidence {
        primal_residual: if q.is_some() {
            primal_residual(x, constraints, bounds)
        } else {
            simplex_primal_residual(x, constraints, bounds)
        },
        stationarity_residual: finite.then_some(stationarity),
        dual_residual: finite.then_some(dual),
        complementarity_residual: finite.then_some(complementarity),
        dual_lower_bound: lower,
        duality_gap: gap,
    }
}

/// Require finite objective and all independent KKT tests, plus a finite lower-bound gap when available.
fn qualified_optimum(result: &ProgramResult, tolerance: f64) -> bool {
    qualified_residuals(result, tolerance)
        && result.evidence.duality_gap.is_none_or(|gap| {
            let objective = result.objective_value.unwrap_or(0.0).abs();
            let lower = result.evidence.dual_lower_bound.unwrap_or(0.0).abs();
            let scale = objective.max(lower).max(1.0);
            gap.is_finite()
                && gap.abs() / scale
                    <= tolerance * (1.0 / scale + objective / scale + lower / scale)
        })
}

/// Require feasibility, a finite objective, and passing stationarity, multiplier-sign, and complementarity residuals.
fn qualified_residuals(result: &ProgramResult, tolerance: f64) -> bool {
    result.feasible == Some(true)
        && result.objective_value.is_some()
        && result
            .evidence
            .stationarity_residual
            .is_some_and(|v| v <= tolerance)
        && result
            .evidence
            .dual_residual
            .is_some_and(|v| v <= tolerance)
        && result
            .evidence
            .complementarity_residual
            .is_some_and(|v| v <= tolerance)
}

/// Verify a feasible origin and a nonzero improving mathematical recession direction for the quadratic solver.
///
/// The finite origin must satisfy every affine row exactly and lie within every finite bound.
/// Equality slopes must be exactly zero. Inequality slopes must be nonpositive. Finite-point tolerances do not apply.
/// An unavailable exact sign or a nonzero quadratic Hessian product rejects the certificate.
fn verified_ray(
    origin: &Array1<f64>,
    ray: &Array1<f64>,
    linear: &Array1<f64>,
    h: Option<&DMatrix<f64>>,
    constraints: &LinearConstraints,
    bounds: &ProgramBounds,
) -> bool {
    if !exact_feasible_origin(origin, constraints, bounds) {
        return false;
    }
    let size = max_abs(ray.iter().copied());
    if size == 0.0 || !size.is_finite() {
        return false;
    }
    // Check the actual returned coordinates. Normalization could erase a nonzero directional violation.
    if let Some(h) = h
        && !exact_null_direction(h, &vector(ray))
    {
        return false;
    }
    if exact_dot_sign(linear.iter().zip(ray).map(|(&a, &b)| (a, b))) != Some(Ordering::Less) {
        return false;
    }
    for j in 0..ray.len() {
        if bounds.lower[j].is_finite() && ray[j] < 0.0 {
            return false;
        }
        if bounds.upper[j].is_finite() && ray[j] > 0.0 {
            return false;
        }
    }
    ray_keeps_rows(ray, constraints)
}

/// Return true when a ray has an exact nonpositive slope on each inequality row and an exact zero slope on each equality row.
///
/// Inputs have validated matching dimensions. An unavailable exact sign returns false.
/// A ray goes to any distance, so a rounding-level slope cannot count as zero: it grows without limit along the ray.
fn ray_keeps_rows(ray: &Array1<f64>, constraints: &LinearConstraints) -> bool {
    [
        (&constraints.inequality_matrix, false),
        (&constraints.equality_matrix, true),
    ]
    .into_iter()
    .all(|(matrix, equality)| {
        matrix.rows().into_iter().all(|row| {
            let sign = exact_dot_sign(row.iter().zip(ray).map(|(&a, &b)| (a, b)));
            if equality {
                sign == Some(Ordering::Equal)
            } else {
                matches!(sign, Some(Ordering::Less | Ordering::Equal))
            }
        })
    })
}

/// Prove feasibility of one finite represented point using exact affine residual signs and literal bounds.
///
/// Inputs have validated matching dimensions. Equality residuals must vanish; inequality residuals must be nonpositive.
/// Unsupported exact arithmetic returns false. Approximate finite-point feasibility remains a separate result field.
fn exact_feasible_origin(
    point: &Array1<f64>,
    constraints: &LinearConstraints,
    bounds: &ProgramBounds,
) -> bool {
    if point
        .iter()
        .enumerate()
        .any(|(j, &value)| !value.is_finite() || value < bounds.lower[j] || value > bounds.upper[j])
    {
        return false;
    }
    for (matrix, rhs, equality) in [
        (
            &constraints.inequality_matrix,
            &constraints.inequality_rhs,
            false,
        ),
        (
            &constraints.equality_matrix,
            &constraints.equality_rhs,
            true,
        ),
    ] {
        for (row, &value) in matrix.rows().into_iter().zip(rhs) {
            let sign = exact_dot_sign(
                row.iter()
                    .zip(point)
                    .map(|(&a, &b)| (a, b))
                    .chain(std::iter::once((-value, 1.0))),
            );
            let valid = if equality {
                sign == Some(Ordering::Equal)
            } else {
                matches!(sign, Some(Ordering::Less | Ordering::Equal))
            };
            if !valid {
                return false;
            }
        }
    }
    true
}

/// Verify `matrix * direction = 0` in exact arithmetic on the represented floating-point inputs.
///
/// Error-free product and sum expansions retain rounding remainders. Unsupported extreme products return false.
/// A small rounded matrix-vector product alone cannot establish a quadratic recession certificate.
fn exact_null_direction(matrix: &DMatrix<f64>, direction: &DVector<f64>) -> bool {
    (0..matrix.nrows()).all(|i| {
        exact_dot_sign((0..matrix.ncols()).map(|j| (matrix[(i, j)], direction[j])))
            == Some(Ordering::Equal)
    })
}

/// Return a sum of products, computed as if in twice the working precision (the Dot2 method).
///
/// Inputs are finite pairs. Output is finite unless the sum leaves the floating-point range, which gives a nonfinite value.
/// Fused multiply-add recovers each product remainder, and an error-free addition recovers each sum remainder.
/// The remainders are added separately at the end, so a small term survives the cancellation of large terms.
fn compensated_dot(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut sum, mut error) = (0.0_f64, 0.0_f64);
    for (a, b) in pairs {
        let product = a * b;
        let next = sum + product;
        let virtual_part = next - sum;
        error +=
            a.mul_add(b, -product) + ((sum - (next - virtual_part)) + (product - virtual_part));
        sum = next;
    }
    sum + error
}

/// Return true when a product of two nonzero factors overflows or falls below the safe floor.
///
/// A double product has at most 106 significant bits. The floor `2^54` times the smallest normal double preserves its lowest bit.
/// Below it, a sum and its size estimate can both lose the product: `2^-1000 * 2^-75` rounds to zero.
fn product_is_unsafe(a: f64, b: f64) -> bool {
    let product = a * b;
    a != 0.0
        && b != 0.0
        && (!product.is_finite() || product.abs() < f64::MIN_POSITIVE * 18014398509481984.0)
}

/// Return the exact sign of a sum of finite products, or None when its expansion is unsafe.
///
/// Fused multiply-add recovers each product remainder. The guard of [`product_is_unsafe`] keeps every product bit representable.
/// This conservative guard leaves uncertain underflow or overflow evidence unavailable.
fn exact_dot_sign(pairs: impl Iterator<Item = (f64, f64)>) -> Option<Ordering> {
    let mut expansion = Vec::new();
    for (a, b) in pairs {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        if a == 0.0 || b == 0.0 {
            continue;
        }
        let product = a * b;
        if product_is_unsafe(a, b) {
            return None;
        }
        let remainder = a.mul_add(b, -product);
        if !remainder.is_finite()
            || !grow_exact_sum(&mut expansion, product)
            || !grow_exact_sum(&mut expansion, remainder)
        {
            return None;
        }
    }
    // Components do not overlap. The final nonzero component determines the exact sum's sign.
    Some(
        expansion
            .last()
            .map_or(Ordering::Equal, |part| part.total_cmp(&0.0)),
    )
}

/// Add one finite scalar to an exact nonoverlapping sum expansion, retaining every rounded remainder.
///
/// Return false if an intermediate addition overflows. No uncertain expansion can certify a zero dot product.
fn grow_exact_sum(expansion: &mut Vec<f64>, mut value: f64) -> bool {
    let mut grown = Vec::with_capacity(expansion.len() + 1);
    for &part in expansion.iter() {
        let sum = value + part;
        let virtual_part = sum - value;
        let remainder = (value - (sum - virtual_part)) + (part - virtual_part);
        if !sum.is_finite() || !virtual_part.is_finite() || !remainder.is_finite() {
            return false;
        }
        if remainder != 0.0 {
            grown.push(remainder);
        }
        value = sum;
    }
    if value != 0.0 {
        grown.push(value);
    }
    *expansion = grown;
    true
}

/// Subtract the component of `v` along the unit vector `q` in place: `v -= q * (v · q)`.
fn subtract_projection(v: &mut DVector<f64>, q: &DVector<f64>) {
    let coefficient = v.dot(q);
    for (entry, unit) in v.iter_mut().zip(q.iter()) {
        *entry -= unit * coefficient;
    }
}

/// Remove the components of `v` along the orthonormal `vectors` with two Gram-Schmidt passes.
///
/// The second pass removes the rounding left by the first pass, so the result stays orthogonal to the vectors.
fn project_out(v: &mut DVector<f64>, vectors: &[DVector<f64>]) {
    for _ in 0..2 {
        for q in vectors {
            subtract_projection(v, q);
        }
    }
}

/// Orthonormalize independent matrix rows with two projection passes for numerical stability.
fn row_basis(matrix: &DMatrix<f64>, tolerance: f64) -> Vec<DVector<f64>> {
    let mut basis: Vec<DVector<f64>> = Vec::new();
    for row in matrix.row_iter() {
        let mut v = row.transpose();
        let original = v.norm();
        project_out(&mut v, &basis);
        let length = v.norm();
        if length > tolerance * original && length > 0.0 {
            basis.push(v / length);
        }
    }
    basis
}

/// Test whether a row adds a resolved component outside the span of an orthonormal row `basis`.
///
/// A resolved component has a norm above `tolerance` times the norm of the nonzero row.
/// An independent row appends its normalized component to `basis`, which then spans the row too.
/// The appended vector is the one that [`row_basis`] computes for the matrix with this row last,
/// so a basis grown row by row equals the basis of the whole working matrix.
fn add_independent_row(basis: &mut Vec<DVector<f64>>, row: DVector<f64>, tolerance: f64) -> bool {
    let original = row.norm();
    let mut v = row;
    project_out(&mut v, basis);
    let length = v.norm();
    let independent = length > tolerance * original && original > 0.0;
    if independent {
        basis.push(v / length);
    }
    independent
}

/// Select the original indices of independent rows using twice-projected Gram-Schmidt.
///
/// Return the indices and the orthonormal basis of the selected rows, in row order.
fn independent_rows(matrix: &DMatrix<f64>, tolerance: f64) -> (Vec<usize>, Vec<DVector<f64>>) {
    let mut indices = Vec::new();
    let mut basis = Vec::new();
    for i in 0..matrix.nrows() {
        if add_independent_row(&mut basis, matrix.row(i).transpose(), tolerance) {
            indices.push(i);
        }
    }
    (indices, basis)
}

/// Stack selected equality and active inequality rows into the current working matrix.
fn working_matrix(model: &ConstraintModel, equalities: &[usize], active: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(equalities.len() + active.len(), model.a.ncols(), |i, j| {
        if i < equalities.len() {
            model.e[(equalities[i], j)]
        } else {
            model.a[(active[i - equalities.len()], j)]
        }
    })
}

/// Construct an orthonormal tangent basis by projecting coordinate axes outside the row space.
///
/// Input `rows` is the orthonormal [`row_basis`] of the working matrix with `n` columns.
/// Each axis is projected against the row basis and then against the accepted tangent columns.
fn null_space(rows: &[DVector<f64>], n: usize, tolerance: f64) -> DMatrix<f64> {
    let mut columns: Vec<DVector<f64>> = Vec::new();
    for j in 0..n {
        let mut v = DVector::zeros(n);
        v[j] = 1.0;
        for _ in 0..2 {
            for q in rows.iter().chain(columns.iter()) {
                subtract_projection(&mut v, q);
            }
        }
        let norm = v.norm();
        if norm > tolerance {
            columns.push(v / norm);
        }
    }
    DMatrix::from_fn(n, columns.len(), |i, j| columns[j][i])
}

/// Factor `Wᵀ = Q R` by Householder QR when the option selects [`TangentBasis::Householder`].
///
/// Input is the `k x n` working matrix and the tangent basis choice. Output is the factor, or None for Gram-Schmidt.
fn householder_factor(w: &DMatrix<f64>, choice: TangentBasis) -> Option<QR<f64, Dyn, Dyn>> {
    (choice == TangentBasis::Householder).then(|| w.transpose().qr())
}

/// Return an orthonormal tangent basis from the Householder QR of `Wᵀ`.
///
/// Input is the factor of the `n x k` matrix `Wᵀ`, the number of coordinates `n`, and the number of working rows `k`.
/// Output is the `n x (n - k)` matrix of the last columns of the full orthogonal factor `Q = H_1 ... H_k`,
/// or an `n x 0` matrix when `k >= n`.
/// The first `k` columns of `Q` span the columns of `Wᵀ`, which are the working rows, and `Q` is orthogonal.
/// The last `n - k` columns are therefore orthonormal and orthogonal to every working row.
/// Applying the `k` reflectors to the identity costs about `4 n² k` operations.
fn householder_null_space(factor: &QR<f64, Dyn, Dyn>, n: usize, k: usize) -> DMatrix<f64> {
    let k = k.min(n);
    // `q_tr_mul` applies `Qᵀ`, so the rows of the result are the columns of `Q`.
    let mut transposed = DMatrix::identity(n, n);
    factor.q_tr_mul(&mut transposed);
    transposed.rows(k, n - k).transpose()
}

/// Test relative quadratic stationarity and step size in each finite coordinate.
/// Each coordinate test also allows whole-vector rounding, because a coordinate with a tiny local
/// scale cannot resolve its own terms below the error of the orthogonal solves.
/// The floor is about `8*n*eps` of the largest scale, far below `tolerance`.
/// A passed test only requests the multiplier and original-model checks, so it certifies nothing alone.
/// Return false for a recession direction or unresolved arithmetic. Multiplier signs are checked separately.
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit model, step, working-set, and tolerance inputs keep the stationarity test visible."
)]
fn quadratic_stationary(
    hessian: &DMatrix<f64>,
    linear: &DVector<f64>,
    point: &DVector<f64>,
    direction: &DVector<f64>,
    working: &DMatrix<f64>,
    multipliers: &DVector<f64>,
    ray: bool,
    tolerance: f64,
) -> bool {
    if ray {
        return false;
    }
    let n = point.len();
    let residual = hessian * point + linear + working.transpose() * multipliers;
    let scales: Vec<f64> = (0..n)
        .map(|j| {
            (0..n)
                .map(|k| hessian[(j, k)].abs() * point[k].abs())
                .sum::<f64>()
                + linear[j].abs()
                + (0..working.nrows())
                    .map(|i| working[(i, j)].abs() * multipliers[i].abs())
                    .sum::<f64>()
        })
        .collect();
    let coordinates: Vec<f64> = (0..n)
        .map(|j| {
            if hessian[(j, j)] > 0.0 {
                point[j].abs().max(scales[j] / hessian[(j, j)])
            } else {
                point[j].abs()
            }
        })
        .collect();
    // The orthogonal multiplier and tangent solves have errors relative to the whole vector.
    // A coordinate with a tiny local scale cannot resolve its own terms below that level.
    let roundoff = 8.0 * n as f64 * f64::EPSILON;
    let largest_scale = max_abs(scales.iter().copied());
    let largest_coordinate = max_abs(coordinates.iter().copied());
    (0..n).all(|j| {
        residual[j].is_finite()
            && scales[j].is_finite()
            && coordinates[j].is_finite()
            && residual[j].abs() <= tolerance * scales[j] + roundoff * largest_scale
            && direction[j].abs() <= tolerance * coordinates[j] + roundoff * largest_coordinate
    })
}

/// Return the active-inequality offset with the largest material negative multiplier contribution.
/// Coordinate-local gradient scales prevent an unrelated large derivative from hiding a required release.
fn multiplier_release(
    hessian: &DMatrix<f64>,
    linear: &DVector<f64>,
    point: &DVector<f64>,
    working: &DMatrix<f64>,
    multipliers: &DVector<f64>,
    equality_count: usize,
    tolerance: f64,
) -> Option<usize> {
    let scales: Vec<f64> = (0..point.len())
        .map(|j| {
            (0..point.len())
                .map(|k| hessian[(j, k)].abs() * point[k].abs())
                .sum::<f64>()
                + linear[j].abs()
                + (0..working.nrows())
                    .map(|i| working[(i, j)].abs() * multipliers[i].abs())
                    .sum::<f64>()
        })
        .collect();
    let mut release = None;
    let mut largest = tolerance;
    for i in equality_count..multipliers.len() {
        if multipliers[i] >= 0.0 {
            continue;
        }
        let severity = (0..point.len())
            .map(|j| (-multipliers[i] * working[(i, j)].abs()) / scales[j].max(f64::MIN_POSITIVE))
            .fold(0.0_f64, f64::max);
        if severity > largest {
            largest = severity;
            release = Some(i - equality_count);
        }
    }
    release
}

/// Solve resolved positive tangent curvature and detect independently certified flat linear descent.
///
/// Inputs are the Hessian, the gradient, and an orthonormal tangent basis `z`. The output is the
/// tangent step and a flag that marks a recession ray, or None for unresolved curvature.
/// A certified flat projected gradient gives a ray first. Clearly positive curvature in every
/// direction ([`certified_positive_step`]) gives the Newton step. Otherwise each eigen-direction
/// of the reduced Hessian is resolved separately: resolved positive curvature gives a Newton
/// component, an exactly flat direction gives a ray component, and any other direction gives None.
fn tangent_direction(
    h: &DMatrix<f64>,
    gradient: &DVector<f64>,
    z: &DMatrix<f64>,
) -> Option<(DVector<f64>, bool)> {
    if z.ncols() == 0 {
        return Some((DVector::zeros(gradient.len()), false));
    }
    let mut projected_gradient = z.transpose() * gradient;
    // Projection of a large equality-normal gradient can leave only cancellation noise.
    // This envelope qualifies numerical stationarity. Exact recession checks remain separate.
    for i in 0..z.ncols() {
        let roundoff = 8.0
            * gradient.len() as f64
            * f64::EPSILON
            * (0..gradient.len())
                .map(|j| z[(j, i)].abs() * gradient[j].abs())
                .sum::<f64>();
        if projected_gradient[i].abs() <= roundoff {
            projected_gradient[i] = 0.0;
        }
    }
    let tangent_gradient = z * &projected_gradient;
    if tangent_gradient.iter().any(|value| !value.is_finite()) {
        return None;
    }
    // A certified flat projected gradient gives descent without resolving uncertain eigenvectors.
    if tangent_gradient.iter().any(|&value| value != 0.0)
        && exact_null_direction(h, &tangent_gradient)
    {
        return Some((-tangent_gradient, true));
    }
    let reduced = z.transpose() * h * z;
    let scale = max_abs(reduced.iter().copied());
    if !scale.is_finite() {
        return None;
    }
    let scaled = if scale > 0.0 {
        &reduced / scale
    } else {
        reduced.clone()
    };
    // Clearly positive curvature in every tangent direction gives the Newton step directly.
    if let Some(step) = certified_positive_step(h, &scaled, scale, &projected_gradient) {
        let direction = z * step;
        return direction
            .iter()
            .all(|v| v.is_finite())
            .then_some((direction, false));
    }
    let eigen = SymmetricEigen::new(scaled);
    let projected = eigen.eigenvectors.transpose() * projected_gradient;
    let mut step = DVector::zeros(z.ncols());
    let mut flat = DVector::zeros(z.ncols());
    for i in 0..step.len() {
        if projected[i] == 0.0 {
            continue;
        }
        let value = eigen.eigenvalues[i] * scale;
        let axis = z * eigen.eigenvectors.column(i);
        let mut curvature = 0.0;
        let mut magnitude = 0.0;
        for row in 0..h.nrows() {
            for column in 0..h.ncols() {
                let term = axis[row] * h[(row, column)] * axis[column];
                curvature += term;
                magnitude += term.abs();
            }
        }
        if !curvature.is_finite() || !magnitude.is_finite() || !value.is_finite() {
            return None;
        }
        let error_bound = 64.0 * f64::EPSILON * h.nrows() as f64 * h.ncols() as f64 * magnitude;
        if value > 0.0 && curvature > error_bound {
            step[i] = -projected[i] / value;
        } else if exact_null_direction(h, &axis) {
            flat[i] = -projected[i];
        } else {
            return None;
        }
    }
    let ray = flat.iter().any(|&v| v != 0.0);
    let coefficients = if ray { flat } else { step };
    let direction = z * (&eigen.eigenvectors * coefficients);
    if direction.iter().all(|v| v.is_finite()) {
        Some((direction, ray))
    } else {
        None
    }
}

/// Return the reduced Newton step `-R⁻¹ g` by Cholesky when all reduced curvature is clearly positive.
///
/// Inputs are the full Hessian `h`, the reduced Hessian `R = Zᵀ h Z` divided by its largest
/// magnitude `scale`, and the projected gradient `g = Zᵀ gradient`. The output is the step in
/// tangent coordinates, or None when the curvature certificate fails. The caller then uses its
/// eigenvector path, which resolves weak, flat, and uncertain curvature direction by direction.
///
/// The eigenvector path accepts a unit direction `a` when its curvature exceeds the rounding bound
/// `64 eps n² sum |a_r h_rc a_c|`. This sum is at most `n max|h|`, so `E = 64 eps n³ max|h|` (with a
/// one percent margin for the unit length) bounds the test for every direction. The rounding of
/// `R` and of each curvature sum is below `E / 32`. The certificate requires `λmin(R) > 4E`, so every
/// eigen-direction keeps a computed curvature above its bound with margin. Then the eigenvector path
/// would take a full Newton step in every direction, and its step equals `-R⁻¹ g` up to rounding.
///
/// A completed floating-point Cholesky factorization of `A` is exact for some `A + ΔA` with
/// `‖ΔA‖₂ <= d (d + 1) eps max(diag A)` (to first order). So the success of Cholesky for
/// `R - τ I` with `τ = 4E + 2 d (d + 1) eps max(diag R)` proves `λmin(R) > 4E`.
/// A second Cholesky factorization of `R` itself gives the step. Both cost `d³/3` operations,
/// against about `9 d³` for the eigendecomposition and `d n²` for the per-direction checks.
fn certified_positive_step(
    h: &DMatrix<f64>,
    scaled: &DMatrix<f64>,
    scale: f64,
    projected_gradient: &DVector<f64>,
) -> Option<DVector<f64>> {
    let (n, d) = (h.nrows() as f64, scaled.nrows());
    // A zero reduced Hessian gives a nonfinite shift, which ends the certificate.
    let curvature_bound = 1.01 * 64.0 * f64::EPSILON * n * n * n * max_abs(h.iter().copied());
    let largest_diagonal = (0..d).map(|i| scaled[(i, i)]).fold(0.0_f64, f64::max);
    let shift = 4.0 * curvature_bound / scale
        + 2.0 * (d * (d + 1)) as f64 * f64::EPSILON * largest_diagonal;
    if !shift.is_finite() {
        return None;
    }
    let mut shifted = scaled.clone();
    for i in 0..d {
        shifted[(i, i)] -= shift;
    }
    shifted.cholesky()?;
    let factor = scaled.clone().cholesky()?;
    let step = factor.solve(&(-projected_gradient / scale));
    step.iter().all(|v| v.is_finite()).then_some(step)
}

/// Solve `Wᵀ multipliers = -gradient` in the least-squares sense by Householder QR.
///
/// Inputs are the working matrix `W`, an optional Householder QR of `Wᵀ` that the caller already has,
/// and the gradient. Without a factor, the solve factors `Wᵀ` itself. Both give the same arithmetic.
/// The caller supplies the gradient at the corrected point, `g + H p`, so the multipliers
/// describe the point that a final small correction reaches.
/// The working set has independent rows by construction, so `Wᵀ` has full column rank.
/// QR is backward stable on nearly dependent rows, and multiplier signs decide row releases.
/// Return None when a pivot is exactly zero or a multiplier is not finite.
fn solve_multipliers(
    w: &DMatrix<f64>,
    factor: Option<&QR<f64, Dyn, Dyn>>,
    gradient: &DVector<f64>,
) -> Option<DVector<f64>> {
    if w.nrows() == 0 {
        return Some(DVector::zeros(0));
    }
    let owned;
    let factor = match factor {
        Some(factor) => factor,
        None => {
            owned = w.transpose().qr();
            &owned
        }
    };
    let values = factor
        .r()
        .solve_upper_triangular(&(factor.q().transpose() * -gradient))?;
    values.iter().all(|v| v.is_finite()).then_some(values)
}

/// Retain one quadratic endpoint with its active rows, original objective, and step multiplier.
fn active_iteration(
    result: &mut ProgramResult,
    retain: bool,
    active: &[usize],
    step_size: f64,
    progress: &mut dyn FnMut(&ProgramIteration) -> bool,
) -> bool {
    let iteration = ProgramIteration {
        iteration: result.n_iterations,
        phase: 3,
        point: result.point.clone(),
        objective_value: result.objective_value,
        active_inequalities: active.to_vec(),
        basis: Vec::new(),
        at_upper: None,
        step_size,
        tableau: None,
        interior_point: None,
        admm: None,
    };
    if quadratic_evidence::record(result, iteration, retain, 1, None, progress) {
        result.status = OptimizationStatus::Stopped;
        result.message = "The progress callback requested a stop.".into();
        return true;
    }
    false
}

/// Options of the coefficient recovery and the sampled model validation of callback programs.
#[derive(Clone, Debug)]
pub struct CallbackProgramOptions {
    /// Probe geometry, callback batch size, row cap, and evidence retention. `None` probe bounds
    /// select the program bounds, and the recovery evidence reports them as its `bounds`.
    /// `probes.max_evaluations` caps each recovery and each validation operation; see
    /// [`recover_linear_program`]. Default: [`CoefficientProbeOptions::default`].
    pub probes: CoefficientProbeOptions,
    /// Check the recovered model on independent callback samples before the solve. Default: `true`.
    pub validate_model: bool,
    /// Positive finite tolerance of the sampled check. The domain is checked also when
    /// `validate_model` is false. Default: `1e-8`.
    pub validation_tolerance: f64,
}

impl Default for CallbackProgramOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            probes: CoefficientProbeOptions::default(),
            validate_model: true,
            validation_tolerance: 1e-8,
        }
    }
}

/// Sampled validation evidence of a recovered program.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ProgramValidationEvidence {
    /// True only when every sampled check passed.
    pub passed: bool,
    /// Objective samples, predictions, and callback counts.
    pub objective: CoefficientValidationEvidence,
    /// Constraint samples and counts, or `None` when there is no constraint callback.
    pub constraints: Option<CoefficientValidationEvidence>,
}

/// A recovered program and the callback evidence that produced it.
#[derive(Clone, Debug)]
pub struct ProgramRecovery<P> {
    /// Recovered program. It is present also when the validation failed.
    pub program: P,
    /// Objective probe geometry, callback work, and optional probe values.
    pub objective_evidence: CoefficientRecoveryEvidence,
    /// Constraint recovery evidence. One record covers both the inequality and the equality group.
    pub constraint_evidence: Option<CoefficientRecoveryEvidence>,
    /// Sampled checks, or `None` when `validate_model` is false.
    pub validation: Option<ProgramValidationEvidence>,
    /// Wall-clock seconds of the recovery and the validation.
    pub elapsed_seconds: f64,
}

/// Result of [`solve_linear_program_callbacks`] and [`solve_quadratic_program_callbacks`].
#[derive(Clone, Debug)]
pub struct CallbackProgramResult<P> {
    /// Recovered program and its recovery and validation evidence.
    pub recovery: ProgramRecovery<P>,
    /// Solver result, or `None` when the validation rejected the model. `None` is never a success.
    pub solver_result: Option<ProgramResult>,
    /// Constraint callback observation at the returned design, when a solve ran and a constraint
    /// callback exists.
    pub final_qualification: Option<CallbackProgramQualification>,
    /// Objective callback rows and batches of the recovery and the validation.
    pub objective_counts: CoefficientEvaluationCounts,
    /// Constraint callback rows and batches, including the final check.
    pub constraint_counts: CoefficientEvaluationCounts,
    /// Wall-clock seconds of the complete call.
    pub elapsed_seconds: f64,
}

/// Constraint callback residuals at the returned design of a callback program.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CallbackProgramQualification {
    /// Inequality residuals, in recovery output order. Negative infinity is satisfied.
    pub inequality: Array1<f64>,
    /// Equality residuals, in recovery output order. Either infinity fails qualification.
    pub equality: Array1<f64>,
    /// True when every residual is within the scaled allowance of the recovered model.
    pub feasible: bool,
    /// Callback work of this check: one row and one batch.
    pub counts: CoefficientEvaluationCounts,
}

/// Recover a linear program from an affine objective callback and affine constraint callbacks.
///
/// The objective callback returns one group with one column. The optional constraint callback
/// returns two groups: inequality residuals (`<= 0`) and equality residuals (`= 0`). An empty
/// group has zero columns. The probes stay inside `bounds`. A sampled mismatch is kept with
/// `validation.passed = false`; sampling does not prove that the callbacks are affine.
///
/// `options.probes.max_evaluations` caps each recovery and each validation operation. The
/// objective recovery runs first and needs at least as many rows as the constraint recovery, so
/// a cap rejection comes before every callback. The final constraint check row of a solver is not
/// capped; any cap that admits a recovery admits it.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid bounds or options, a callback output with the wrong
/// groups, probes that leave a movable coordinate unidentified, or an operation that needs more
/// rows than the cap. With `validate_model`, a cap below 4 gives the message
/// `coefficient validation needs 4 rows, which exceeds max_evaluations ({maximum})`.
pub fn recover_linear_program(
    objective: &mut dyn CoefficientFunction,
    mut constraints: Option<&mut dyn CoefficientFunction>,
    bounds: &ProgramBounds,
    options: &CallbackProgramOptions,
) -> Result<ProgramRecovery<LinearProgram>> {
    let started = Instant::now();
    let probes = callback_probe_options(bounds, options)?;
    let objective_recovery =
        extract_affine_coefficients(Some(&mut *objective), bounds.lower.len(), &probes)?;
    if objective_recovery.models.len() != 1 || objective_recovery.models[0].constant.len() != 1 {
        return invalid(
            "program objective callback must return one group with one scalar column per design",
        );
    }
    require_identified_coordinates(&objective_recovery.evidence, bounds)?;
    let constraint_recovery = if let Some(function) = constraints.as_mut() {
        Some(extract_affine_coefficients(
            Some(&mut **function),
            bounds.lower.len(),
            &probes,
        )?)
    } else {
        None
    };
    let model = &objective_recovery.models[0];
    let mut program = LinearProgram::new(model.linear.row(0).to_owned(), bounds.clone())?;
    program.constant = model.constant[0];
    program.constraints = recovered_constraints(constraint_recovery.as_ref(), bounds.lower.len())?;
    let validation = if options.validate_model {
        let objective_check = validate_affine_coefficients(
            objective,
            &objective_recovery.models,
            &probes,
            options.validation_tolerance,
        )?;
        let constraint_check = if let (Some(function), Some(recovered)) =
            (constraints.as_mut(), &constraint_recovery)
        {
            Some(validate_affine_coefficients(
                &mut **function,
                &recovered.models,
                &probes,
                options.validation_tolerance,
            )?)
        } else {
            None
        };
        Some(ProgramValidationEvidence {
            passed: objective_check.passed
                && constraint_check.as_ref().is_none_or(|check| check.passed),
            objective: objective_check,
            constraints: constraint_check,
        })
    } else {
        None
    };
    Ok(ProgramRecovery {
        program,
        objective_evidence: objective_recovery.evidence,
        constraint_evidence: constraint_recovery.map(|recovery| recovery.evidence),
        validation,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Recover a quadratic program `xᵀQx + cᵀx + constant` from a quadratic objective callback and
/// affine constraint callbacks.
///
/// The callbacks follow the group rules of [`recover_linear_program`]. The quadratic objective
/// recovery needs `(n_free + 1) * (n_free + 2) / 2` rows and runs before the constraint recovery,
/// so a cap rejection comes before every callback.
///
/// # Errors
///
/// The same as [`recover_linear_program`]. Also returns `InvalidInput` when the recovered model
/// fails [`QuadraticProgram::validate`], for example when it is not numerically convex.
pub fn recover_quadratic_program(
    objective: &mut dyn CoefficientFunction,
    mut constraints: Option<&mut dyn CoefficientFunction>,
    bounds: &ProgramBounds,
    options: &CallbackProgramOptions,
) -> Result<ProgramRecovery<QuadraticProgram>> {
    let started = Instant::now();
    let probes = callback_probe_options(bounds, options)?;
    let objective_recovery =
        extract_quadratic_coefficients(Some(&mut *objective), bounds.lower.len(), &probes)?;
    if objective_recovery.models.len() != 1 || objective_recovery.models[0].constant.len() != 1 {
        return invalid(
            "program objective callback must return one group with one scalar column per design",
        );
    }
    require_identified_coordinates(&objective_recovery.evidence, bounds)?;
    let constraint_recovery = if let Some(function) = constraints.as_mut() {
        Some(extract_affine_coefficients(
            Some(&mut **function),
            bounds.lower.len(),
            &probes,
        )?)
    } else {
        None
    };
    let model = &objective_recovery.models[0];
    let mut program = QuadraticProgram::new(
        model.quadratic.index_axis(Axis(0), 0).to_owned(),
        model.linear.row(0).to_owned(),
        bounds.clone(),
    )?;
    program.constant = model.constant[0];
    program.constraints = recovered_constraints(constraint_recovery.as_ref(), bounds.lower.len())?;
    let validation = if options.validate_model {
        let objective_check = validate_quadratic_coefficients(
            objective,
            &objective_recovery.models,
            &probes,
            options.validation_tolerance,
        )?;
        let constraint_check = if let (Some(function), Some(recovered)) =
            (constraints.as_mut(), &constraint_recovery)
        {
            Some(validate_affine_coefficients(
                &mut **function,
                &recovered.models,
                &probes,
                options.validation_tolerance,
            )?)
        } else {
            None
        };
        Some(ProgramValidationEvidence {
            passed: objective_check.passed
                && constraint_check.as_ref().is_none_or(|check| check.passed),
            objective: objective_check,
            constraints: constraint_check,
        })
    } else {
        None
    };
    Ok(ProgramRecovery {
        program,
        objective_evidence: objective_recovery.evidence,
        constraint_evidence: constraint_recovery.map(|recovery| recovery.evidence),
        validation,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Recover, validate, and solve a linear program given by callbacks.
///
/// The [module docs](self#callback-programs) describe the steps. The simplex method needs no start
/// design: its Phase I finds a feasible vertex. `bounds` sets the design width. The final constraint
/// check uses the coordinate-scale allowance of the simplex method.
///
/// # Errors
///
/// The errors of [`recover_linear_program`] and [`simplex`].
/// Returns `Evaluation` when the final constraint callback row has other group widths or a NaN
/// residual.
pub fn solve_linear_program_callbacks(
    objective: &mut dyn CoefficientFunction,
    mut constraints: Option<&mut dyn CoefficientFunction>,
    bounds: &ProgramBounds,
    callback_options: &CallbackProgramOptions,
    solver_options: &SimplexOptions,
) -> Result<CallbackProgramResult<LinearProgram>> {
    let started = Instant::now();
    solver_options.validate()?;
    let recovery = recover_linear_program(
        objective,
        constraints
            .as_mut()
            .map(|f| &mut **f as &mut dyn CoefficientFunction),
        bounds,
        callback_options,
    )?;
    let mut solver_result = if recovery
        .validation
        .as_ref()
        .is_none_or(|check| check.passed)
    {
        Some(simplex(&recovery.program, solver_options)?)
    } else {
        None
    };
    let final_qualification = match (constraints, solver_result.as_mut()) {
        (Some(function), Some(result)) => Some(qualify_callback_candidate(
            function,
            result,
            &recovery.program.constraints,
            solver_options.feasibility_tolerance,
            Some(bounds),
        )?),
        _ => None,
    };
    let (objective_counts, constraint_counts) =
        callback_work(&recovery, final_qualification.as_ref());
    Ok(CallbackProgramResult {
        recovery,
        solver_result,
        final_qualification,
        objective_counts,
        constraint_counts,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Recover, validate, and solve a convex quadratic program given by callbacks.
///
/// The [module docs](self#callback-programs) describe the steps. `initial` must be a finite design
/// inside `bounds`; it is the start of the active-set method, which can repair its infeasibility
/// for the constraints.
///
/// # Errors
///
/// Returns `InvalidInput` when `initial` has a wrong length, a non-finite entry, or an entry
/// outside `bounds`, and the errors of [`recover_quadratic_program`] and
/// [`solve_quadratic_program`]. Returns `Evaluation` when the final constraint callback row has
/// other group widths or a NaN residual.
pub fn solve_quadratic_program_callbacks(
    objective: &mut dyn CoefficientFunction,
    mut constraints: Option<&mut dyn CoefficientFunction>,
    initial: ArrayView1<'_, f64>,
    bounds: &ProgramBounds,
    callback_options: &CallbackProgramOptions,
    solver_options: &ActiveSetOptions,
) -> Result<CallbackProgramResult<QuadraticProgram>> {
    let started = Instant::now();
    validate_callback_initial(initial, bounds)?;
    solver_options.validate()?;
    let recovery = recover_quadratic_program(
        objective,
        constraints
            .as_mut()
            .map(|f| &mut **f as &mut dyn CoefficientFunction),
        bounds,
        callback_options,
    )?;
    let mut solver_result = if recovery
        .validation
        .as_ref()
        .is_none_or(|check| check.passed)
    {
        Some(solve_quadratic_program(
            &recovery.program,
            initial,
            solver_options,
        )?)
    } else {
        None
    };
    let final_qualification = match (constraints, solver_result.as_mut()) {
        (Some(function), Some(result)) => Some(qualify_callback_candidate(
            function,
            result,
            &recovery.program.constraints,
            solver_options.feasibility_tolerance,
            None,
        )?),
        _ => None,
    };
    let (objective_counts, constraint_counts) =
        callback_work(&recovery, final_qualification.as_ref());
    Ok(CallbackProgramResult {
        recovery,
        solver_result,
        final_qualification,
        objective_counts,
        constraint_counts,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Observe one returned candidate with the real constraint callback and retain its scaled verdict.
/// Reject changed groups, widths, row counts, or NaN. Infinite residuals retain their physical meaning.
/// Optional simplex bounds select the shared linear coordinate-scale allowance. None keeps the quadratic unit-floor rule.
fn qualify_callback_candidate(
    function: &mut dyn CoefficientFunction,
    result: &mut ProgramResult,
    model: &LinearConstraints,
    tolerance: f64,
    simplex_bounds: Option<&ProgramBounds>,
) -> Result<CallbackProgramQualification> {
    let points = result.point.clone().insert_axis(Axis(0));
    let observed = function.evaluate(points.view())?;
    if observed.values.len() != 2
        || observed.values[0].dim() != (1, model.inequality_rhs.len())
        || observed.values[1].dim() != (1, model.equality_rhs.len())
        || observed
            .values
            .iter()
            .flat_map(|group| group.iter())
            .any(|value| value.is_nan())
    {
        return Err(DesignOptError::Evaluation(
            "final constraint callback must preserve inequality/equality widths, one row, and non-NaN residuals".into(),
        ));
    }
    let inequality = observed.values[0].row(0).to_owned();
    let equality = observed.values[1].row(0).to_owned();
    let coordinate_scale = simplex_bounds.map(simplex_coordinate_scales);
    let mut feasible =
        coordinate_scale.is_none() || result.point.iter().all(|value| value.is_finite());
    for (values, matrix, rhs, is_equality) in [
        (
            &inequality,
            &model.inequality_matrix,
            &model.inequality_rhs,
            false,
        ),
        (&equality, &model.equality_matrix, &model.equality_rhs, true),
    ] {
        for i in 0..values.len() {
            let residual = if is_equality {
                values[i].abs()
            } else {
                values[i]
            };
            if residual <= 0.0 {
                continue;
            }
            if !residual.is_finite() {
                feasible = false;
                continue;
            }
            if let Some(coordinate_scale) = &coordinate_scale {
                let (row_scale, point_scale, allowance) =
                    simplex_row_allowance(matrix.row(i), rhs[i], &result.point, coordinate_scale);
                let relative_residual = ((residual / row_scale) / point_scale) / allowance;
                feasible &= relative_residual.is_finite() && relative_residual <= tolerance;
                continue;
            }
            // Divide both sides of r <= tol*(1+|b|+|A|*|x|) before multiplying large terms.
            let row_scale = matrix
                .row(i)
                .iter()
                .map(|value| value.abs())
                .fold(1.0_f64, f64::max);
            let point_scale = result
                .point
                .iter()
                .map(|value| value.abs())
                .fold(1.0_f64, f64::max);
            let allowance = (1.0 / row_scale) / point_scale
                + (rhs[i].abs() / row_scale) / point_scale
                + (0..result.point.len())
                    .map(|j| {
                        (matrix[(i, j)].abs() / row_scale) * (result.point[j].abs() / point_scale)
                    })
                    .sum::<f64>();
            feasible &= (residual / row_scale) / point_scale <= tolerance * allowance;
        }
    }
    if !feasible {
        result.feasible = Some(false);
        result.success = false;
        if result.status == OptimizationStatus::Optimal {
            result.status = OptimizationStatus::Infeasible;
            result.message = "The numeric model candidate violates callback constraints.".into();
        }
    }
    Ok(CallbackProgramQualification {
        inequality,
        equality,
        feasible,
        counts: CoefficientEvaluationCounts {
            rows: 1,
            batches: 1,
        },
    })
}

/// Sum actual callback rows and batches across recovery, optional validation, and final qualification.
/// Return separate objective and constraint totals. Diagnostic retention does not change these counts.
fn callback_work<P>(
    recovery: &ProgramRecovery<P>,
    final_qualification: Option<&CallbackProgramQualification>,
) -> (CoefficientEvaluationCounts, CoefficientEvaluationCounts) {
    let mut objective = recovery.objective_evidence.counts;
    let mut constraints = recovery
        .constraint_evidence
        .as_ref()
        .map_or(CoefficientEvaluationCounts::default(), |value| value.counts);
    if let Some(validation) = &recovery.validation {
        objective.rows += validation.objective.counts.rows;
        objective.batches += validation.objective.counts.batches;
        if let Some(value) = &validation.constraints {
            constraints.rows += value.counts.rows;
            constraints.batches += value.counts.batches;
        }
    }
    if let Some(value) = final_qualification {
        constraints.rows += value.counts.rows;
        constraints.batches += value.counts.batches;
    }
    (objective, constraints)
}

/// Validate callback workflow controls and inherit solver bounds when no narrower physical probe domain is supplied.
///
/// The check order is: program bounds, validation tolerance, probe bounds, then the validation rows. When
/// `options.validate_model` is true, the 4 rows of each validation must fit `probes.max_evaluations`. This check
/// runs before any callback, so a program route never stops after recovery callbacks because of the row cap.
fn callback_probe_options(
    bounds: &ProgramBounds,
    options: &CallbackProgramOptions,
) -> Result<CoefficientProbeOptions> {
    bounds.validate()?;
    if !options.validation_tolerance.is_finite() || options.validation_tolerance <= 0.0 {
        return invalid("callback model validation tolerance must be finite and positive");
    }
    let mut probes = options.probes.clone();
    if let Some(domain) = &probes.bounds {
        domain.validate()?;
        if domain.lower.len() != bounds.lower.len()
            || (0..bounds.lower.len())
                .any(|j| domain.lower[j] < bounds.lower[j] || domain.upper[j] > bounds.upper[j])
        {
            return invalid(
                "callback probe bounds must lie within the program bounds and have the same dimension",
            );
        }
    } else {
        probes.bounds = Some(bounds.clone());
    }
    if options.validate_model {
        require_row_budget(VALIDATION_ROWS, &probes, RowOperation::Validation)?;
    }
    Ok(probes)
}

/// Reject a recovered restriction that leaves a physically movable program coordinate unidentified.
fn require_identified_coordinates(
    evidence: &CoefficientRecoveryEvidence,
    bounds: &ProgramBounds,
) -> Result<()> {
    if (0..bounds.lower.len())
        .any(|j| evidence.scale[j] == 0.0 && bounds.lower[j] != bounds.upper[j])
    {
        return invalid(
            "callback programs need a positive probe scale for every nonfixed program coordinate",
        );
    }
    Ok(())
}

/// Convert the two recovered residual groups to original-coordinate affine rows and negative-constant right-hand sides.
fn recovered_constraints(
    recovery: Option<&CoefficientRecovery<AffineCoefficients>>,
    dimension: usize,
) -> Result<LinearConstraints> {
    let Some(recovery) = recovery else {
        return Ok(LinearConstraints::empty(dimension));
    };
    if recovery.models.len() != 2 {
        return invalid(
            "program constraint callback must return exactly two groups: inequalities and equalities",
        );
    }
    let inequality = &recovery.models[0];
    let equality = &recovery.models[1];
    LinearConstraints::new(
        inequality.linear.clone(),
        -&inequality.constant,
        equality.linear.clone(),
        -&equality.constant,
    )
}

/// Require a finite initial vector with matching dimension and literal inclusive membership in the supplied program bounds.
fn validate_callback_initial(initial: ArrayView1<'_, f64>, bounds: &ProgramBounds) -> Result<()> {
    bounds.validate()?;
    if initial.len() != bounds.lower.len()
        || initial
            .iter()
            .enumerate()
            .any(|(j, &v)| !v.is_finite() || v < bounds.lower[j] || v > bounds.upper[j])
    {
        return invalid(
            "callback program initial design must be finite, match the bounds, and lie inside them",
        );
    }
    Ok(())
}
