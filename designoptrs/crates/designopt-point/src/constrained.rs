//! Constrained optimization of a scalar objective with nonlinear constraints and point bounds.
//!
//! The methods minimize a scalar objective with inequalities `c(x) <= 0` and point bounds.
//! All except feasible directions also support equalities `h(x) = 0`. Each callback evaluates one design, and one row budget covers
//! objective and constraint rows together. Per-residual tolerances qualify feasibility; they do
//! not move the constraint boundary. The solvers report the original objective and the physical
//! residuals, never only the values of a transformed subproblem. A method first applies its own
//! stopping rule. When their `stationarity` option is set, penalty and barrier continuation,
//! SLP, SQP, and MMA then test a feasible convergence claim with a shared first-order check
//! ([`verify_constrained_stationarity`], explained below). Feasible directions and gradient
//! projection require this check. The augmented Lagrangian method uses its own stationarity
//! and complementarity tests.
//!
//! The methods, and why each works:
//!
//! - Penalty and barrier continuation ([`penalty_barrier`]) minimizes `f + sum(P(c)) / r`
//!   (exterior, for example `P = max(c, 0)^2`) or `f + r * sum(B(c))` (interior, for example
//!   `B = -log(-c)`), then reduces `r`. The minimizers approach the constrained minimum from
//!   outside or inside. Small `r` makes the subproblems stiff, and a barrier needs a strictly
//!   feasible start for a gradient inner solver.
//! - The augmented Lagrangian method minimizes the Powell-Hestenes-Rockafellar function
//!   `f + mu.h + p |h|^2 / 2 + (|max(0, lambda + p c)|^2 - |lambda|^2) / (2 p)` and then updates
//!   `lambda = max(0, lambda + p c)` and `mu = mu + p h`. The multiplier estimates let a finite
//!   penalty `p` reach the constrained minimum, so the subproblems stay well conditioned. `p` grows
//!   only when constraint progress is insufficient.
//! - Sequential linear programming (SLP) solves an elastic exact-penalty LP inside a move box.
//!   Nonnegative slack variables keep the LP feasible even when no feasible step exists, and the
//!   ratio of actual to predicted merit reduction grows or shrinks the move box.
//! - Sequential quadratic programming (SQP) solves a convex quadratic model of the Lagrangian with
//!   hard linearized constraints and a merit line search. A diagonal shift or damped BFGS keeps the
//!   model positive definite, so every feasible quadratic program has a unique step.
//! - By default the Method of Moving Asymptotes (MMA) replaces each function with a separable convex
//!   approximation in `1 / (U - x)` and `1 / (x - L)`. The asymptotes `L` and `U` move closer
//!   after oscillation and farther after steady motion. Artificial variables keep every subproblem
//!   feasible, and a primal-dual interior-point method solves it.
//! - The [method of feasible directions](mod@feasible_directions) solves a linear program for a common descent
//!   direction of the objective and active inequalities. It requires a feasible start.
//! - [Gradient projection](mod@gradient_projection) projects the negative gradient onto the active
//!   tangent space. It can restore feasibility at the start and after a trial step.
//! - Feasible-start recovery ([`feasible_start`]) minimizes the squared tolerance excess and
//!   evaluates no objective.
//!
//! # Conservative MMA
//!
//! Globally convergent MMA (GCMMA) checks the objective and each unrelaxed constraint model
//! at the trial design z. Each prediction must be at least the original function value there.
//! Each signed equality starts as a linearization. Raising a reciprocal row's curvature parameter by
//! one adds `D(z) = sum((U-L)(z-x)^2 / ((U-z)(z-L)w))` to that row, where w is design width.
//! D and its gradient vanish at the current design x. Thus the method can correct an
//! underestimate without new derivatives. It divides the error by D to estimate the correction,
//! adds a safety margin and caps the growth (Svanberg, *MMA and GCMMA*, equations 4.7–4.9).
//!
//! With inequalities alone, the upper bounds imply feasibility and a nonincreasing objective
//! under the conditions of [`MovingAsymptotesDiagnostics::monotonicity_verified`] (Svanberg,
//! 2002, doi:10.1137/S1052623499362822). The native barrier solver usually returns positive
//! artificial variables. A measured decrease alone does not establish those conditions.
//! Conservative globalization gives no global optimality certificate.
//!
//! # Conservative convex separable quadratic approximations
//!
//! The quadratic option uses the same move bounds and acceptance test. Let `sigma = (U-L)/2`.
//! Each row is `f_i(x) + grad_i · (z-x) + rho_i D(z)`, where `D(z) = sum(((z-x)/sigma)^2)/2`.
//! Small asymptote distances penalize movement more strongly. Raising `rho_i` still preserves
//! the value and slope at the center.
//!
//! For fixed nonnegative multipliers, the Lagrangian separates by coordinate. Write `g` for
//! the objective gradient plus the weighted constraint gradients. The corresponding weighted
//! curvature `R = rho_0 + lambda · rho_constraints` is positive. The minimizing design is
//! `x - sigma^2 g / R` clipped to the move bounds. The minimizing artificial variables are
//! `max(0, (lambda-c)/d)`. Each relaxed residual gives one derivative of the dual function.
//! All multipliers share the same design, so the Newton system couples the active rows.
//! Projected Newton steps maximize the dual. Regularization handles flat directions from clipping.
//! The solver checks stationarity at the rounded design, feasibility and complementarity.
//!
//! # First-order check
//!
//! The check solves a linear program (LP) for the steepest first-order descent direction `d` in
//! the linearized feasible cone, with `||d||_1 <= radius`. By Farkas' lemma, `g' d >= 0` on that
//! cone is the Karush-Kuhn-Tucker (KKT) stationarity condition with nonnegative inequality
//! multipliers. The split `d = p - q` with `p, q >= 0` is the LP form of the 1-norm ball. The
//! 1-norm ball is the dual of the infinity norm, so without an active nonlinear constraint the LP
//! value is `-radius * ||pg||_inf`. The test then agrees with the projected-gradient test of the
//! gradient methods when both use the same bound activity. This check uses `active_set_tolerance`,
//! so a design near a bound can count as bound-active; the gradient methods use exact activity.
//! Inactive bounds do not limit `d`, so a short distance to an inactive bound cannot hide a large
//! gradient: minimizing `-x` on `[0, 1e-8]` fails at every design that is not bound-active.
//!
//! # Limits
//!
//! A merit or model minimum can violate a constraint; only the residuals decide feasibility. All
//! checks give tolerance-limited first-order evidence at one design. They depend on the
//! derivative accuracy and on the constraint regularity, and they do not prove a minimum. Failure
//! to find a feasible design does not prove infeasibility.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::RefCell, collections::VecDeque, rc::Rc, time::Instant};

use designopt_core::{
    DerivativeOrder, DesignBox, DesignOptError, Result, StencilDerivativeResult, sample_box,
};
use nalgebra::{DMatrix, SVD};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::PointBounds;
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::differentiation::{
    BfgsUpdateRecord, CoordinateControl, DerivativeControls, Hessian, RecordedDerivative,
    RowEvaluator, calculate_hessian, damped_bfgs_hessian_update, evaluate_in_chunks,
    general_stencil_derivative, validate_evaluation_batch_size, validate_relative_points,
};
use crate::evaluation::{
    CountedObjective, CountedScalar, box_feasible, call_objective_rows, projected_gradient_norm,
    validate_point,
};
use crate::gradient_methods::{
    ConvergenceCallback, GradientCallbacks, GradientOptimizationResult, LocalOptions,
    QuasiNewtonOptions, objective_change_within_tolerance, quasi_newton_counted,
};
use crate::limited_memory_bfgs::limited_memory_bfgs_counted;
use crate::line_search::{FINITE_MERIT_LIMIT, MeritLineSearch, REJECTED_MERIT};
use crate::pattern_search::pattern_search_counted;
use crate::population::{
    DifferentialEvolutionOptions, PopulationHistoryOptions, PopulationOptions, PopulationResult,
    differential_evolution,
};
use crate::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, ProgramBounds, ProgramResult,
    QuadraticProgram, SimplexOptions, simplex, solve_quadratic_program,
};
use crate::results::{ConvergenceState, ObservationWitness, QualificationEvidence, qualify_result};
use crate::{
    EvaluationCounts, Gradient, LimitedMemoryBfgsOptions, Objective, OptimizationResult,
    OptimizationStatus, PatternSearchOptions, PatternSearchResult,
};

/// Decide how a solver treats a raw nonfinite objective or residual value of a physical model.
///
/// A failed model evaluation often returns such a value. The default stops the run with an error, so
/// the failure stays visible. An adapter that uses infinity as a signal selects `Reject` explicitly.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NonfiniteModelPolicy {
    /// Return an evaluation error for any nonfinite objective or residual. This is the default.
    /// `verify_constrained_stationarity` reports a refused derivative probe as `Numerical` instead, because the
    /// derivative is then unavailable.
    #[default]
    Error,
    /// Treat a positive-infinite objective or residual and an infinite equality as a rejected design.
    /// A rejected design returns a status and keeps the accepted design.
    /// Treat a negative-infinite inequality as inactive.
    /// Interior point, trust-region SQP and COBYQA require the same rows to stay inactive throughout the solve.
    /// NaN and a negative-infinite objective stay errors.
    Reject,
}

/// Store physical residuals for one design, with one entry per constraint.
///
/// `NonfiniteModelPolicy` decides the meaning of an infinite residual. NaN is always a callback error.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ConstraintResiduals {
    /// Inequality residuals, feasible when no greater than their nonnegative tolerances.
    pub inequality: Array1<f64>,
    /// Equality residuals, feasible when their magnitudes meet their nonnegative tolerances.
    pub equality: Array1<f64>,
}

impl ConstraintResiduals {
    /// Construct residual vectors and reject NaN. Empty vectors represent absent families.
    pub fn new(inequality: Array1<f64>, equality: Array1<f64>) -> Result<Self> {
        if inequality
            .iter()
            .chain(&equality)
            .any(|value| value.is_nan())
        {
            return Err(DesignOptError::Evaluation(
                "constraint residuals must not contain NaN".into(),
            ));
        }
        Ok(Self {
            inequality,
            equality,
        })
    }

    /// Return the largest positive inequality or absolute equality residual, without tolerances.
    /// Return NaN for invalid residuals constructed directly through public fields.
    pub fn violation(&self) -> f64 {
        if self
            .inequality
            .iter()
            .chain(&self.equality)
            .any(|r| r.is_nan())
        {
            return f64::NAN;
        }
        self.inequality
            .iter()
            .map(|value| value.max(0.0))
            .chain(self.equality.iter().map(|value| value.abs()))
            .fold(0.0, f64::max)
    }

    /// Check physical feasibility against vectors with matching residual counts.
    pub fn feasible(&self, tolerances: &ConstraintTolerances) -> Result<bool> {
        tolerances.validate_residuals(self)?;
        Ok(self
            .inequality
            .iter()
            .zip(&tolerances.inequality)
            .all(|(c, t)| c <= t)
            && self
                .equality
                .iter()
                .zip(&tolerances.equality)
                .all(|(h, t)| h.abs() <= *t))
    }

    /// Return true for a rejected residual vector. An inactive inequality does not reject it.
    fn rejected(&self) -> bool {
        self.inequality.iter().any(|&c| c == f64::INFINITY)
            || self.equality.iter().any(|h| !h.is_finite())
    }
}

/// Constraint tolerance that applies when the caller supplies none.
///
/// Feasibility means an inequality residual is at most this value and an equality residual has
/// absolute value at most this value. `NonlinearConstraints::with_optional_tolerances` applies this one
/// value to however many rows the first residual evaluation returns.
pub const DEFAULT_CONSTRAINT_TOLERANCE: f64 = 1e-6;

/// Give every physical residual its own finite, nonnegative absolute tolerance.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConstraintTolerances {
    /// Allowed positive inequality residuals. Empty means no inequalities.
    pub inequality: Array1<f64>,
    /// Allowed absolute equality residuals. Empty means no equalities.
    pub equality: Array1<f64>,
}

impl ConstraintTolerances {
    /// Validate tolerance vectors. Their lengths define the callback output dimensions.
    pub fn new(inequality: Array1<f64>, equality: Array1<f64>) -> Result<Self> {
        let value = Self {
            inequality,
            equality,
        };
        value.validate()?;
        Ok(value)
    }

    /// Construct equal tolerances for the specified inequality and equality counts.
    pub fn uniform(inequalities: usize, equalities: usize, tolerance: f64) -> Result<Self> {
        Self::new(
            Array1::from_elem(inequalities, tolerance),
            Array1::from_elem(equalities, tolerance),
        )
    }

    /// Reject negative or nonfinite tolerances before callback evaluation.
    fn validate(&self) -> Result<()> {
        if self
            .inequality
            .iter()
            .chain(&self.equality)
            .any(|t| !t.is_finite() || *t < 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "constraint tolerances must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }

    /// Check callback dimensions and NaN values without changing physical residuals.
    fn validate_residuals(&self, residuals: &ConstraintResiduals) -> Result<()> {
        self.validate()?;
        if residuals.inequality.len() != self.inequality.len()
            || residuals.equality.len() != self.equality.len()
        {
            return Err(DesignOptError::Evaluation(
                "constraint callback output lengths must match the tolerance vectors".into(),
            ));
        }
        if residuals
            .inequality
            .iter()
            .chain(&residuals.equality)
            .any(|r| r.is_nan())
        {
            return Err(DesignOptError::Evaluation(
                "constraint residuals must not contain NaN".into(),
            ));
        }
        Ok(())
    }
}

/// Evaluate inequality and equality residual vectors at one finite bounded design, or at a batch of rows.
///
/// Implementations can hold mutable state. Return an error for a failed model evaluation.
/// The row-batch methods follow `Objective`: by default each design is one `evaluate` call.
pub trait ConstraintCallback {
    /// Return physical residuals with the lengths specified by `ConstraintTolerances`.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals>;

    /// Report whether solvers send complete batches of independent designs to `evaluate_rows`.
    ///
    /// The default `false` keeps one `evaluate` call and one counted constraint batch per design.
    /// With `true`, a derivative stencil, a population batch, or a complete poll is one call and one
    /// counted constraint batch (`constraint_batches`). The whole batch runs before any residual is
    /// checked, so a failing row does not prevent the later rows of its batch.
    fn accepts_row_batches(&self) -> bool {
        false
    }

    /// Return the residuals of each row of `points`, one record per row, in row order.
    ///
    /// The default calls `evaluate` once per row and stops at the first error. Solvers call this
    /// method only when `accepts_row_batches` returns true, and never with an empty matrix.
    /// Another record count is an evaluation error at the solver boundary.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        points
            .rows()
            .into_iter()
            .map(|row| self.evaluate(row))
            .collect()
    }
}

impl<F> ConstraintCallback for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<ConstraintResiduals>,
{
    /// Invoke the mutable residual callback at the supplied design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        self(point)
    }
}

/// Use a closure that evaluates a matrix of design rows as a row-batch residual callback.
///
/// The closure receives one design per row and returns one residual record per row, in row order.
/// A single design arrives as a matrix with one row.
pub struct RowBatchConstraints<F> {
    callback: F,
}

impl<F> RowBatchConstraints<F>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>>,
{
    /// Own a mutable `(design rows) -> one residual record per row` closure.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> ConstraintCallback for RowBatchConstraints<F>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>>,
{
    /// Send `point` as a one-row matrix and return its only residual record.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        let mut residuals = (self.callback)(point.insert_axis(Axis(0)))?;
        if residuals.len() != 1 {
            return Err(DesignOptError::Evaluation(
                "row-batch constraints must return one residual record per design row".into(),
            ));
        }
        Ok(residuals.remove(0))
    }

    /// Accept complete row batches. This is the purpose of the adapter.
    fn accepts_row_batches(&self) -> bool {
        true
    }

    /// Send all rows to the closure in one call.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        (self.callback)(points)
    }
}

/// Associate a stateful residual callback with physical feasibility tolerances.
pub struct NonlinearConstraints<'a> {
    callback: &'a mut dyn ConstraintCallback,
    /// Known coefficients for a solver that needs the affine rows themselves.
    linear: Option<Rc<LinearConstraints>>,
    /// Absolute physical tolerances, checked again at every public solver boundary.
    /// With an omitted tolerance, these vectors stay empty until the first residual evaluation.
    pub tolerances: ConstraintTolerances,
    /// True until the first residual evaluation sizes an omitted tolerance.
    rows_pending: bool,
    /// Tolerance of every row that the first evaluation sizes: `DEFAULT_CONSTRAINT_TOLERANCE`,
    /// or the back-off tolerance of a tightened workflow source.
    pending_tolerance: f64,
    /// True for `bound_only`: a solver checks the empty widths once, then calls no more.
    bound_only: bool,
    /// Meaning of a raw nonfinite objective or residual at the solver callback boundary.
    /// The default is an error. `with_rejection` selects explicit rejection.
    pub nonfinite_policy: NonfiniteModelPolicy,
    /// True only during the derivative sweep of the public stationarity check. A nonfinite value that
    /// `nonfinite_policy` refuses then returns `Numerical`, because the derivative is unavailable; otherwise
    /// it returns `Evaluation`. The refusal error itself carries this kind, so a provider that recovers from a
    /// refused probe cannot change the kind of a later callback error.
    probing_derivatives: bool,
}

/// Keep the settings of a constraint source without its callback.
///
/// The workflows bind these settings to a wrapper of the original callback (a logger or a
/// counter), so the wrapped source keeps the tolerances, the pending row sizing, the bound-only
/// flag, and the nonfinite policy of the original source.
#[derive(Clone, Debug)]
pub(crate) struct ConstraintSettings {
    linear: Option<Rc<LinearConstraints>>,
    /// Tolerance vectors; empty while `rows_pending` is true.
    tolerances: ConstraintTolerances,
    /// True until the first residual evaluation sizes an omitted tolerance.
    rows_pending: bool,
    /// Tolerance of the rows that the first evaluation sizes.
    pending_tolerance: f64,
    /// True for an empty bound-only channel.
    bound_only: bool,
    /// Meaning of a raw nonfinite objective or residual.
    nonfinite_policy: NonfiniteModelPolicy,
}

impl ConstraintSettings {
    /// Bind these settings to `callback` and return the new source.
    ///
    /// The new source validates and sizes residual records exactly as the original source does.
    pub(crate) fn bind<'b>(
        &self,
        callback: &'b mut dyn ConstraintCallback,
    ) -> NonlinearConstraints<'b> {
        NonlinearConstraints {
            callback,
            linear: self.linear.clone(),
            tolerances: self.tolerances.clone(),
            rows_pending: self.rows_pending,
            pending_tolerance: self.pending_tolerance,
            bound_only: self.bound_only,
            nonfinite_policy: self.nonfinite_policy,
            probing_derivatives: false,
        }
    }

    /// Return the settings of a tightened source: every row gets the one tolerance `tolerance`.
    ///
    /// Known rows get uniform `tolerance`; pending rows get it when the first evaluation sizes
    /// them. The pending sizing, the bound-only flag, and the nonfinite policy stay. A workflow
    /// binds these settings to a back-off shift of the callback (`workflow::WorkflowOptions`,
    /// field `constraint_backoff`) and never copies them back to the problem source.
    /// Error: `InvalidInput` for a negative or nonfinite tolerance.
    pub(crate) fn tightened(&self, tolerance: f64) -> Result<ConstraintSettings> {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "constraint tolerances must be finite and nonnegative".into(),
            ));
        }
        let tolerances = if self.rows_pending {
            self.tolerances.clone()
        } else {
            ConstraintTolerances::uniform(
                self.tolerances.inequality.len(),
                self.tolerances.equality.len(),
                tolerance,
            )?
        };
        Ok(ConstraintSettings {
            linear: self.linear.clone(),
            tolerances,
            rows_pending: self.rows_pending,
            pending_tolerance: tolerance,
            bound_only: self.bound_only,
            nonfinite_policy: self.nonfinite_policy,
        })
    }

    /// A positive inequality back-off changes Ax <= b into Ax <= b - backoff.
    pub(crate) fn with_backoff(mut self, backoff: f64) -> Result<Self> {
        if let Some(linear) = &mut self.linear {
            let rows = Rc::make_mut(linear);
            rows.inequality_rhs -= backoff;
            rows.validate(rows.inequality_matrix.ncols())?;
        }
        Ok(self)
    }
}

/// Store physical residual derivatives, with one row per residual and one column per design coordinate.
#[derive(Clone, Debug)]
pub struct ConstraintJacobians {
    /// Derivatives of `c(x) <= 0`, in physical callback order.
    pub inequality: Array2<f64>,
    /// Derivatives of `h(x) = 0`, in physical callback order.
    pub equality: Array2<f64>,
}

/// Differentiate physical constraint residuals at one bounded design.
pub trait ConstraintJacobian {
    /// Return finite matrices with physical residual row counts and the design column count.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintJacobians>;

    /// Optionally probe the actual residual callback under the enclosing residual budget and box.
    fn evaluate_with_constraints(
        &mut self,
        _constraints: &mut dyn ConstraintCallback,
        point: ArrayView1<'_, f64>,
    ) -> Result<ConstraintJacobians> {
        self.evaluate(point)
    }
}

impl<F> ConstraintJacobian for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<ConstraintJacobians>,
{
    /// Invoke the mutable point-only physical Jacobian provider.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintJacobians> {
        self(point)
    }
}

/// Adapt a residual-context Jacobian closure without a fabricated residual model.
pub struct ContextConstraintJacobian<F> {
    callback: F,
}

impl<F> ContextConstraintJacobian<F> {
    /// Own a mutable `(actual constraints, point) -> Jacobians` callback.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> ConstraintJacobian for ContextConstraintJacobian<F>
where
    F: FnMut(&mut dyn ConstraintCallback, ArrayView1<'_, f64>) -> Result<ConstraintJacobians>,
{
    /// Reject missing residual context for a context-dependent provider.
    fn evaluate(&mut self, _point: ArrayView1<'_, f64>) -> Result<ConstraintJacobians> {
        Err(DesignOptError::InvalidInput(
            "ContextConstraintJacobian requires a solver residual context".into(),
        ))
    }
    /// Invoke the provider with counted actual residual probes.
    fn evaluate_with_constraints(
        &mut self,
        constraints: &mut dyn ConstraintCallback,
        point: ArrayView1<'_, f64>,
    ) -> Result<ConstraintJacobians> {
        (self.callback)(constraints, point)
    }
}

/// Describe a custom bounded inner optimizer endpoint. Its status is not physical convergence evidence.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CustomInnerResult {
    /// Finite candidate with one coordinate per physical box dimension.
    pub point: Array1<f64>,
    /// Actual custom stop reason. Stops and numerical failures prevent outer convergence.
    pub status: OptimizationStatus,
    /// Attempted custom iterations, when the provider records them.
    pub n_iterations: Option<usize>,
    /// Optional provider explanation. Enclosing solvers independently evaluate the endpoint.
    pub message: String,
}

/// Solve a finite transformed scalar through a caller-supplied optimizer.
pub trait ConstrainedInnerOptimizer {
    /// Return a bounded endpoint. All scalar probes use the actual enclosing hard budget.
    fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        initial_point: ArrayView1<'_, f64>,
        bounds: &PointBounds,
        max_evaluations: Option<usize>,
    ) -> Result<CustomInnerResult>;
}

impl<F> ConstrainedInnerOptimizer for F
where
    F: FnMut(
        &mut dyn Objective,
        ArrayView1<'_, f64>,
        &PointBounds,
        Option<usize>,
    ) -> Result<CustomInnerResult>,
{
    /// Invoke the custom optimizer with the counted transformed scalar and borrowed box.
    fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        initial_point: ArrayView1<'_, f64>,
        bounds: &PointBounds,
        max_evaluations: Option<usize>,
    ) -> Result<CustomInnerResult> {
        self(objective, initial_point, bounds, max_evaluations)
    }
}

/// Replace the built-in linear subproblem solve while retaining independent endpoint checks.
///
/// SLP passes its elastic LP in the variables `[d, t, u, v]`: the move box bounds `d`, and each elastic variable has
/// the finite upper bound `2 * (|r(0)| + sum_j |J_ij| * max(|lower_j|, |upper_j|))` of its linearized row over the
/// move box, or no upper bound when that bound or its scaled cost is not finite. The bounds keep every optimum.
/// The solver receives `SlpOptions::simplex_options` unchanged.
pub trait LinearSubproblemSolver {
    /// Solve the supplied finite coefficient model and return original-row physical multipliers.
    fn solve(&mut self, program: &LinearProgram, options: &SimplexOptions)
    -> Result<ProgramResult>;
}
impl<F> LinearSubproblemSolver for F
where
    F: FnMut(&LinearProgram, &SimplexOptions) -> Result<ProgramResult>,
{
    /// Invoke the mutable linear-model solver.
    fn solve(
        &mut self,
        program: &LinearProgram,
        options: &SimplexOptions,
    ) -> Result<ProgramResult> {
        self(program, options)
    }
}

/// Replace the built-in convex quadratic subproblem solve with the same coefficient convention.
pub trait QuadraticSubproblemSolver {
    /// Minimize `s^T Q s + linear^T s` and return original-row multipliers.
    fn solve(
        &mut self,
        program: &QuadraticProgram,
        initial_point: ArrayView1<'_, f64>,
        options: &ActiveSetOptions,
    ) -> Result<ProgramResult>;
}
impl<F> QuadraticSubproblemSolver for F
where
    F: FnMut(&QuadraticProgram, ArrayView1<'_, f64>, &ActiveSetOptions) -> Result<ProgramResult>,
{
    /// Invoke the mutable quadratic-model solver at its supplied displacement start.
    fn solve(
        &mut self,
        program: &QuadraticProgram,
        initial_point: ArrayView1<'_, f64>,
        options: &ActiveSetOptions,
    ) -> Result<ProgramResult> {
        self(program, initial_point, options)
    }
}

/// Select a physical move box from the current point, scalar allowance, and physical box.
pub type MoveLimitCallback<'a> =
    dyn FnMut(ArrayView1<'_, f64>, f64, &PointBounds) -> Result<DesignBox> + 'a;
/// Update a positive penalty divisor from initial divisor, current divisor, and completed iteration.
pub type PenaltyFactorCallback<'a> = dyn FnMut(f64, f64, usize) -> Result<f64> + 'a;

/// Select the actual scalar supplied to a sequential quadratic programming Hessian provider.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ConstrainedHessianModel {
    /// Differentiate the objective plus current physical constraint multipliers.
    #[default]
    Lagrangian,
    /// Differentiate only the original objective scalar.
    Objective,
}

mod local_merit; // Merit runs and final qualification of the local gradient methods.
pub(crate) use local_merit::{
    CoreOutcome, MeritRecords, minimize_merit, minimize_merit_with_records,
};
pub mod barrier;
pub(crate) mod byrd_omojokun;
pub mod cobyqa;
pub mod feasible_directions;
pub mod filter_sqp;
pub mod generalized_reduced_gradient;
pub mod gradient_projection;
pub mod interior_point;
mod mma_subproblem;
pub(crate) mod node_derivatives;
mod reduced_basis;
pub mod reduced_hessian_sqp;
pub mod trust_region_sqp;
pub use mma_subproblem::{
    MmaSubproblem, MmaSubproblemContext, MmaSubproblemOptions, MmaSubproblemResult,
    MmaSubproblemSelection, MmaSubproblemSolver, mma_subproblem,
};

/// Configure additive analytic providers and policy hooks for constrained methods.
///
/// Missing providers use the built-in defaults. Hooks receive counted models and owned or borrowed numerical data.
/// Provider success never bypasses physical feasibility, the selected optimality checks, or hard work limits.
#[derive(Default)]
pub struct ConstrainedCallbacks<'a> {
    /// Original objective gradient, with shared `evaluate_with_objective` context support.
    pub gradient: Option<&'a mut dyn Gradient>,
    /// Physical inequality and equality Jacobians, including optional counted residual context.
    pub jacobian: Option<&'a mut dyn ConstraintJacobian>,
    /// Hessian of the Lagrangian at the design and current inequality and equality multipliers.
    pub lagrangian_hessian: Option<&'a mut barrier::LagrangianHessian<'a>>,
    /// Explicit SQP Hessian. It replaces [`SqpHessian::FiniteDifferences`]. SQP rejects it with
    /// [`SqpHessian::DampedBfgs`], which never calls it.
    pub hessian: Option<&'a mut dyn Hessian>,
    /// Actual scalar differentiated by the explicit SQP Hessian provider.
    pub hessian_model: ConstrainedHessianModel,
    /// Replacement of the built-in linear-model solve of sequential linear programming.
    pub linear_solver: Option<&'a mut dyn LinearSubproblemSolver>,
    /// Replacement of the built-in convex quadratic-model solve of sequential quadratic programming.
    pub quadratic_solver: Option<&'a mut dyn QuadraticSubproblemSolver>,
    /// Physical L1 merit search. Its selected step receives an independent physical check.
    pub line_search: Option<&'a mut dyn MeritLineSearch>,
    /// Physical move-box replacement for sequential programming.
    pub move_limits: Option<&'a mut MoveLimitCallback<'a>>,
    /// Custom stop rule: it receives the `ConvergenceState` of each completed outer iteration (both designs, both
    /// original objectives, the tolerance, and the endpoint residuals) and returns true to request a stop.
    ///
    /// Method-specific gates apply to a true decision. MMA and penalty methods honor infeasible custom stops, then
    /// report `Infeasible` after qualification. Barriers also require their duality gap. SLP and SQP require
    /// feasibility before declaring convergence. The augmented Lagrangian reports `Stalled` when a custom stop fails
    /// its Karush-Kuhn-Tucker (KKT) conditions. Feasible success uses each method's selected optimality checks.
    /// For the augmented Lagrangian and penalty methods, `starting_point` is the design before the inner solve.
    pub convergence: Option<&'a mut ConvergenceCallback<'a>>,
    /// Optional convergence-hook tolerance, independent of physical first-order tolerances.
    /// None supplies the `objective_tolerance` of the method options, or the
    /// `convergence_callback_tolerance` of the augmented Lagrangian, for the hook's final scalar argument.
    pub convergence_tolerance: Option<f64>,
    /// Transformed box optimizer for penalty, augmented Lagrangian, and feasible-start recovery.
    pub inner_optimizer: Option<&'a mut dyn ConstrainedInnerOptimizer>,
    /// Positive penalty-divisor update for penalty/barrier outer iterations.
    pub penalty_update: Option<&'a mut PenaltyFactorCallback<'a>>,
    /// Reciprocal approximation replacement for moving asymptotes.
    pub mma_solver: Option<&'a mut dyn MmaSubproblemSolver>,
}

impl ConstrainedCallbacks<'_> {
    /// Report whether a named control is used by a constrained method, or None for an unknown control.
    /// Use the workflow method name or `feasible-start`, `penalty` or `barrier`.
    /// Callers select the method separately and ignore absent controls before querying this rule.
    /// This query performs no model work and leaves host type checks and error types to each adapter.
    pub fn supports_control(method: &str, control: &str) -> Option<bool> {
        Some(match control {
            "gradient" | "jacobian" => !matches!(method, "feasible-start" | "cobyqa"),
            "lagrangian_hessian" => matches!(method, "interior-point" | "trust-region-sqp"),
            "convergence" | "convergence_tolerance" => !matches!(
                method,
                "feasible-start"
                    | "feasible-directions"
                    | "gradient-projection"
                    | "interior-point"
                    | "trust-region-sqp"
                    | "filter-sqp"
                    | "reduced-hessian-sqp"
                    | "generalized-reduced-gradient"
                    | "cobyqa"
            ),
            "hessian" | "hessian_model" | "quadratic_solver" | "line_search" => method == "sqp",
            "linear_solver" | "move_limits" => method == "slp",
            "inner_optimizer" => matches!(
                method,
                "penalty" | "barrier" | "augmented-lagrangian" | "feasible-start"
            ),
            "penalty_update" => matches!(method, "penalty" | "barrier"),
            "mma_solver" => method == "mma",
            _ => return None,
        })
    }

    /// Reject an invalid optional convergence-hook tolerance before any physical model work.
    pub fn validate(&self) -> Result<()> {
        if let Some(tolerance) = self.convergence_tolerance {
            nonnegative("convergence_tolerance", tolerance)?;
        }
        Ok(())
    }
}

impl ConstraintCallback for LinearConstraints {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        self.validate(point.len())?;
        self.residuals_at(point)
    }
}

impl LinearConstraints {
    /// Evaluate validated affine rows without a model callback.
    pub(crate) fn residuals_at(&self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        let residuals = ConstraintResiduals::new(
            self.inequality_matrix.dot(&point) - &self.inequality_rhs,
            self.equality_matrix.dot(&point) - &self.equality_rhs,
        )?;
        if !residuals
            .inequality
            .iter()
            .chain(&residuals.equality)
            .all(|x| x.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "linear constraint residuals must be finite".into(),
            ));
        }
        Ok(residuals)
    }
}

impl<'a> NonlinearConstraints<'a> {
    /// Bind affine constraints to a point problem and preserve the matrices for LINCOA.
    ///
    /// Each inequality uses `Ax <= b` and each equality uses `Ex = d`.
    /// The absolute tolerance applies to every row. Use [`DEFAULT_CONSTRAINT_TOLERANCE`]
    /// for the usual point-solver tolerance.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid [`LinearConstraints`], no rows or a
    /// negative or nonfinite tolerance.
    pub fn from_linear(rows: &'a mut LinearConstraints, tolerance: f64) -> Result<Self> {
        rows.validate(rows.inequality_matrix.ncols())?;
        let tolerances = ConstraintTolerances::uniform(
            rows.inequality_rhs.len(),
            rows.equality_rhs.len(),
            tolerance,
        )?;
        let linear = Rc::new(rows.clone());
        let mut source = Self::new(rows, tolerances)?;
        source.linear = Some(linear);
        Ok(source)
    }

    pub(crate) fn linear_rows(&self) -> Option<&LinearConstraints> {
        self.linear.as_deref()
    }

    /// Bind a callback and validated tolerance vectors. At least one constraint is required.
    pub fn new(
        callback: &'a mut dyn ConstraintCallback,
        tolerances: ConstraintTolerances,
    ) -> Result<Self> {
        tolerances.validate()?;
        if tolerances.inequality.is_empty() && tolerances.equality.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "constrained optimization requires at least one residual".into(),
            ));
        }
        Ok(Self {
            callback,
            linear: None,
            tolerances,
            rows_pending: false,
            pending_tolerance: DEFAULT_CONSTRAINT_TOLERANCE,
            bound_only: false,
            nonfinite_policy: NonfiniteModelPolicy::Error,
            probing_derivatives: false,
        })
    }

    /// Select `NonfiniteModelPolicy::Reject` for an adapter that uses infinity as a rejection signal.
    ///
    /// The input and output are this binding. The default stops the run with an error instead.
    pub fn with_rejection(mut self) -> Self {
        self.nonfinite_policy = NonfiniteModelPolicy::Reject;
        self
    }

    /// Bind a callback to tolerance vectors that a caller can omit.
    ///
    /// When `inequality` and `equality` are both `None`, `DEFAULT_CONSTRAINT_TOLERANCE` (1e-6) applies to
    /// however many rows the first residual evaluation returns. That evaluation is an ordinary solver call,
    /// so it stays inside the solver's budget and counts. No callback runs before the solver starts.
    /// A first evaluation with no rows is an error, as `new` rejects no rows.
    /// When a solver budget denies every residual evaluation, the rows stay unknown and `tolerances` stays empty.
    ///
    /// When at least one family is supplied, the behavior is that of `new`: a `None` family is empty.
    /// Supplied tolerances must be finite and nonnegative.
    pub fn with_optional_tolerances(
        callback: &'a mut dyn ConstraintCallback,
        inequality: Option<Array1<f64>>,
        equality: Option<Array1<f64>>,
    ) -> Result<Self> {
        if inequality.is_none() && equality.is_none() {
            return Ok(Self {
                callback,
                linear: None,
                tolerances: ConstraintTolerances {
                    inequality: Array1::zeros(0),
                    equality: Array1::zeros(0),
                },
                rows_pending: true,
                pending_tolerance: DEFAULT_CONSTRAINT_TOLERANCE,
                bound_only: false,
                nonfinite_policy: NonfiniteModelPolicy::Error,
                probing_derivatives: false,
            });
        }
        Self::new(
            callback,
            ConstraintTolerances::new(
                inequality.unwrap_or_else(|| Array1::zeros(0)),
                equality.unwrap_or_else(|| Array1::zeros(0)),
            )?,
        )
    }

    /// Return true when `tolerances` has its final row counts.
    ///
    /// The result is false only for an omitted tolerance before its first residual evaluation.
    pub fn rows_known(&self) -> bool {
        !self.rows_pending
    }

    /// Bind an empty nonlinear channel for a bound-only sequential quadratic programming problem.
    ///
    /// The callback receives finite design vectors and must return two empty residual vectors.
    /// The solver's point bounds remain physical constraints. No artificial inequality is added.
    ///
    /// A constrained solver checks the callback once at the start: its first residual request
    /// calls the callback, counts one constraint row, and checks that both widths are empty. A
    /// callback error or a nonempty width is then an error. Every later residual request of the
    /// solve, also the fresh final check, uses empty residuals without a call or a budget
    /// reservation. So a bound-only solve charges one constraint row, and its objective rows get
    /// the rest of the budget. The standalone `evaluate` and the population solvers still call the
    /// callback every time.
    pub fn bound_only(callback: &'a mut dyn ConstraintCallback) -> Self {
        Self {
            callback,
            linear: None,
            tolerances: ConstraintTolerances {
                inequality: Array1::zeros(0),
                equality: Array1::zeros(0),
            },
            rows_pending: false,
            pending_tolerance: DEFAULT_CONSTRAINT_TOLERANCE,
            bound_only: true,
            nonfinite_policy: NonfiniteModelPolicy::Error,
            probing_derivatives: false,
        }
    }

    /// Copy the settings of this source without its callback.
    ///
    /// The output holds the tolerances, the pending row sizing, the bound-only flag, and the
    /// nonfinite policy. `ConstraintSettings::bind` attaches them to another callback, for example
    /// a logger or a counter that wraps the callback of this source.
    pub(crate) fn settings(&self) -> ConstraintSettings {
        ConstraintSettings {
            linear: self.linear.clone(),
            tolerances: self.tolerances.clone(),
            rows_pending: self.rows_pending,
            pending_tolerance: self.pending_tolerance,
            bound_only: self.bound_only,
            nonfinite_policy: self.nonfinite_policy,
        }
    }

    /// Borrow the raw callback of this source, so that a wrapper can observe or count its calls.
    ///
    /// The output is the unvalidated callback. Bind a wrapper with `ConstraintSettings::bind`, so
    /// the validation of this source still applies to every record.
    pub(crate) fn callback_mut(&mut self) -> &mut dyn ConstraintCallback {
        &mut *self.callback
    }

    /// Take the row counts that a rebound source learned at its first evaluation.
    ///
    /// Input: the settings of a source that `ConstraintSettings::bind` built from this one, read
    /// after its run. A pending tolerance of this source then gets the sized vectors, as a direct
    /// solver call would size it. Known rows stay unchanged.
    pub(crate) fn adopt_rows(&mut self, settings: &ConstraintSettings) {
        if self.rows_pending && !settings.rows_pending {
            self.tolerances = settings.tolerances.clone();
            self.rows_pending = false;
        }
    }

    /// Evaluate one finite design and validate residual dimensions and nonfinite values.
    ///
    /// The first evaluation also sizes an omitted tolerance. Later evaluations must return the same row counts.
    /// An infinite residual is an error unless `nonfinite_policy` selects rejection.
    /// This standalone call has no budget. Solver-owned calls add exact callback accounting.
    pub fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        if point.is_empty() || point.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "constraint input must be a nonempty finite design".into(),
            ));
        }
        let residuals = self.callback.evaluate(point)?;
        self.checked_residuals(residuals)
    }

    /// Report whether the bound callback accepts complete row batches.
    pub fn accepts_row_batches(&self) -> bool {
        self.callback.accepts_row_batches()
    }

    /// Evaluate every row of a nonempty finite design matrix in one row-batch callback call.
    ///
    /// Each record is validated in row order as `evaluate` validates one record. The first record
    /// also sizes an omitted tolerance. Return an evaluation error when the callback does not return
    /// one record per row. This standalone call has no budget. Solver-owned calls add the accounting.
    /// Call it only when `accepts_row_batches` is true; otherwise use `evaluate` for each row.
    pub fn evaluate_rows(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<ConstraintResiduals>> {
        if points.ncols() == 0 || points.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "constraint input must be a nonempty finite design".into(),
            ));
        }
        let records = self.callback.evaluate_rows(points)?;
        if records.len() != points.nrows() {
            return Err(DesignOptError::Evaluation(
                "row-batch constraints must return one residual record per design row".into(),
            ));
        }
        records
            .into_iter()
            .map(|residuals| self.checked_residuals(residuals))
            .collect()
    }

    /// Evaluate every row of an admitted reservation, in the form the callback selects.
    ///
    /// A callback that accepts row batches receives a nonempty matrix in one call, which is one
    /// constraint callback batch. Otherwise each row is one call and one batch, and the first error
    /// stops the later rows. Each record is validated as `evaluate` validates it.
    pub(crate) fn evaluate_channel(
        &mut self,
        points: ArrayView2<'_, f64>,
        reservation: &mut crate::EvaluationReservation,
    ) -> Result<Vec<ConstraintResiduals>> {
        if self.accepts_row_batches() && points.nrows() > 0 {
            reservation.begin_constraints(points.nrows())?;
            return self.evaluate_rows(points);
        }
        let mut records = Vec::with_capacity(points.nrows());
        for point in points.rows() {
            reservation.begin_constraints(1)?;
            records.push(self.evaluate(point)?);
        }
        Ok(records)
    }

    /// Size an omitted tolerance from the first record, then check its widths and nonfinite values.
    /// A nonfinite value that `nonfinite_policy` refuses returns the error of [`Self::refusal`].
    fn checked_residuals(&mut self, residuals: ConstraintResiduals) -> Result<ConstraintResiduals> {
        if self.rows_pending {
            if residuals.inequality.is_empty() && residuals.equality.is_empty() {
                return Err(DesignOptError::InvalidInput(
                    "constrained optimization requires at least one residual".into(),
                ));
            }
            self.tolerances = ConstraintTolerances::uniform(
                residuals.inequality.len(),
                residuals.equality.len(),
                self.pending_tolerance,
            )?;
            self.rows_pending = false;
        }
        self.tolerances.validate_residuals(&residuals)?;
        if self.nonfinite_policy == NonfiniteModelPolicy::Error
            && residuals
                .inequality
                .iter()
                .chain(&residuals.equality)
                .any(|value| !value.is_finite())
        {
            return Err(self.refusal(
                "constraint residuals must be finite; select NonfiniteModelPolicy::Reject for rejection",
            ));
        }
        Ok(residuals)
    }

    /// Validate one raw objective value against the policy of this constrained problem.
    ///
    /// The input is the value and the output is the same value. Positive infinity passes only under
    /// `Reject`. NaN and negative infinity are always errors, with the error of [`Self::refusal`].
    pub(crate) fn checked_objective(&self, value: f64) -> Result<f64> {
        let rejection =
            value == f64::INFINITY && self.nonfinite_policy == NonfiniteModelPolicy::Reject;
        if !value.is_finite() && !rejection {
            return Err(self.refusal(
                "constrained objective must be finite; select NonfiniteModelPolicy::Reject for rejection of positive infinity",
            ));
        }
        Ok(value)
    }

    /// Return the error for a nonfinite value that `nonfinite_policy` refuses.
    ///
    /// The input is the reason. The output is `Numerical` during the derivative sweep of the public stationarity
    /// check, because the refused probe leaves the derivative unavailable, and `Evaluation` everywhere else.
    fn refusal(&self, reason: &str) -> DesignOptError {
        if self.probing_derivatives {
            DesignOptError::Numerical(format!(
                "stationarity derivatives are unavailable: {reason}"
            ))
        } else {
            DesignOptError::Evaluation(reason.into())
        }
    }
}

/// Differential evolution settings for transformed constrained subproblems.
///
/// The solver draws missing population rows with a `ChaCha8` generator. Each inner solve seeds that
/// generator with `seed` plus the number of earlier inner solves of the run. A rerun with the same
/// seed therefore repeats exactly, and successive outer iterations still draw different populations.
/// Differential evolution needs finite bounds, because it samples its population inside them. An infinite bound is an input error.
#[derive(Clone, Debug)]
pub struct InnerDifferentialEvolution {
    /// Population, mutation, crossover, and stopping controls. The accepted outer design is one initial row.
    /// `population.max_evaluations` limits the merit rows of one inner solve, and `None` is unlimited.
    /// Default: the [`DifferentialEvolutionOptions`] defaults without population or generation records.
    pub options: DifferentialEvolutionOptions,
    /// Base seed of the random generator. Default: `0`.
    pub seed: u64,
}

impl Default for InnerDifferentialEvolution {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            options: DifferentialEvolutionOptions {
                population: PopulationOptions {
                    retain_populations: false,
                    history: PopulationHistoryOptions {
                        retain: false,
                        populations: false,
                        algorithm_details: false,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            },
            seed: 0,
        }
    }
}

/// Box optimizer of the transformed constrained subproblems.
///
/// Penalty and barrier subproblems default to differential evolution, because their merit can be
/// nonsmooth. Augmented Lagrangian subproblems default to quasi-Newton, because their merit stays
/// smooth.
#[derive(Clone, Debug)]
pub enum ConstrainedInnerSolver {
    /// Population search for finite merit values, including nonsmooth models. It needs finite bounds.
    DifferentialEvolution(InnerDifferentialEvolution),
    /// Dense BFGS steps with a line search for smooth merit values. It accepts infinite bounds.
    QuasiNewton(QuasiNewtonOptions),
    /// Projected limited-memory Broyden-Fletcher-Goldfarb-Shanno steps for smooth merit values.
    LimitedMemoryBfgs(LimitedMemoryBfgsOptions),
    /// Coordinate polling for finite merit values, including nonsmooth models.
    PatternSearch(PatternSearchOptions),
}

impl Default for ConstrainedInnerSolver {
    /// Use differential evolution, the penalty and barrier default.
    fn default() -> Self {
        Self::DifferentialEvolution(InnerDifferentialEvolution::default())
    }
}

impl ConstrainedInnerSolver {
    /// Return the augmented Lagrangian default: quasi-Newton with 300 iterations
    /// and an absolute objective change tolerance of 1e-12. Inner history is not retained.
    pub fn augmented_lagrangian_default() -> Self {
        Self::QuasiNewton(QuasiNewtonOptions {
            local: LocalOptions {
                max_iterations: 300,
                objective_tolerance: 1e-12,
                retain_history: false,
                retain_derivatives: false,
                retain_line_search: false,
                ..Default::default()
            },
            ..Default::default()
        })
    }

    /// Return tightly solved projected L-BFGS steps, which recover feasibility from smooth violations.
    fn recovery_default() -> Self {
        Self::LimitedMemoryBfgs(LimitedMemoryBfgsOptions {
            max_iterations: 300,
            gradient_tolerance: 1e-8,
            gradient_step: CoordinateControl::Scalar(1e-6),
            retain_history: false,
            ..Default::default()
        })
    }

    /// Validate the selected solver's own controls before any model work.
    fn validate(&self) -> Result<()> {
        match self {
            Self::DifferentialEvolution(o) => o.options.validate(),
            Self::QuasiNewton(o) => o.validate(),
            Self::LimitedMemoryBfgs(o) => o.validate(),
            Self::PatternSearch(o) => o.validate(),
        }
    }

    /// Return the solver's own limit on merit rows. Differential evolution enforces its limit itself.
    fn merit_row_limit(&self) -> Option<usize> {
        match self {
            Self::DifferentialEvolution(_) => None,
            Self::QuasiNewton(o) => o.local.max_evaluations,
            Self::LimitedMemoryBfgs(o) => o.max_evaluations,
            Self::PatternSearch(o) => o.max_evaluations,
        }
    }

    /// Return the relative derivative step of a gradient-based solver, or None for a direct search.
    fn gradient_step_mut(&mut self) -> Option<&mut CoordinateControl> {
        match self {
            Self::QuasiNewton(o) => Some(&mut o.local.gradient_step),
            Self::LimitedMemoryBfgs(o) => Some(&mut o.gradient_step),
            Self::DifferentialEvolution(_) | Self::PatternSearch(_) => None,
        }
    }

    /// Run the selected solver from `point` on a counted merit boundary.
    ///
    /// `gradient` is an optional analytic derivative of the merit for the gradient-based solvers.
    /// `stream` is added to the seed of differential evolution. Budget denial returns an error or a
    /// partial result. The caller reads the shared ledger and discards both.
    fn run(
        &self,
        counted: &mut CountedObjective<'_>,
        point: ArrayView1<'_, f64>,
        bounds: &PointBounds,
        gradient: Option<&mut dyn Gradient>,
        stream: usize,
    ) -> Result<ConstrainedInnerResult> {
        match self {
            Self::DifferentialEvolution(settings) => {
                let finite = bounds.finite_box()?;
                let mut generator =
                    ChaCha8Rng::seed_from_u64(settings.seed.wrapping_add(stream as u64));
                let initial = point.insert_axis(Axis(0));
                let mut merit = MeritObjective { counted };
                let result = differential_evolution(
                    &mut merit,
                    &finite,
                    Some(initial),
                    &mut generator,
                    &settings.options,
                    None,
                )?;
                if result.point.is_none() {
                    return Err(DesignOptError::Evaluation(
                        "differential evolution found no inner design".into(),
                    ));
                }
                Ok(ConstrainedInnerResult::DifferentialEvolution(Box::new(
                    result,
                )))
            }
            Self::QuasiNewton(options) => {
                let callbacks = GradientCallbacks {
                    gradient,
                    ..Default::default()
                };
                quasi_newton_counted(counted, point, bounds, options, callbacks)
                    .map(|result| ConstrainedInnerResult::QuasiNewton(Box::new(result)))
            }
            Self::LimitedMemoryBfgs(options) => {
                limited_memory_bfgs_counted(counted, point, bounds, options, gradient, None)
                    .map(|result| ConstrainedInnerResult::LimitedMemoryBfgs(Box::new(result)))
            }
            Self::PatternSearch(options) => {
                pattern_search_counted(counted, point, bounds, options, None)
                    .map(|result| ConstrainedInnerResult::PatternSearch(Box::new(result)))
            }
        }
    }
}

/// Present a counted merit boundary as the objective of the inner differential evolution.
///
/// A physical budget denial is an evaluation error, which the enclosing solver reads from the
/// shared ledger. The merit accepts row batches only when the physical callbacks accept them,
/// so a generation is then one merit batch and one physical batch per channel.
struct MeritObjective<'a, 'b> {
    counted: &'a mut CountedObjective<'b>,
}

impl Objective for MeritObjective<'_, '_> {
    /// Return the finite merit of one design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        self.counted
            .evaluate(point)?
            .ok_or_else(merit_budget_exhausted)
    }

    /// Follow the row-batch choice of the physical callbacks.
    fn accepts_row_batches(&self) -> bool {
        self.counted.accepts_row_batches()
    }

    /// Return the finite merits of one complete generation, sent as one merit batch.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self.counted
            .evaluate_batch(points)?
            .ok_or_else(merit_budget_exhausted)
    }
}

/// Describe a physical budget denial inside an inner merit evaluation.
fn merit_budget_exhausted() -> DesignOptError {
    DesignOptError::Evaluation("inner merit evaluation exhausted its physical budget".into())
}

/// Retain the actual inner method's termination and optional detailed history.
#[derive(Clone, Debug)]
pub enum ConstrainedInnerResult {
    /// Differential evolution result for the finite transformed objective.
    DifferentialEvolution(Box<PopulationResult>),
    /// Quasi-Newton result for the finite transformed objective.
    QuasiNewton(Box<GradientOptimizationResult>),
    /// Projected limited-memory BFGS result for the finite transformed objective.
    LimitedMemoryBfgs(Box<OptimizationResult>),
    /// Coordinate pattern-search result for the finite transformed objective.
    PatternSearch(Box<PatternSearchResult>),
    /// Caller-supplied inner endpoint. Original-model checks belong to the enclosing solver.
    Custom(CustomInnerResult),
}

impl ConstrainedInnerResult {
    /// Return the inner endpoint, which has finite coordinates inside the physical box.
    fn point(&self) -> &Array1<f64> {
        match self {
            Self::DifferentialEvolution(r) => r
                .point
                .as_ref()
                .expect("a differential evolution inner result always holds a design"),
            Self::QuasiNewton(r) => &r.point,
            Self::LimitedMemoryBfgs(r) => &r.point,
            Self::PatternSearch(r) => &r.point,
            Self::Custom(r) => &r.point,
        }
    }

    /// Return the actual inner stop reason. It never substitutes for physical verification.
    fn status(&self) -> OptimizationStatus {
        match self {
            // The population stop owns the one mapping to the public status names.
            Self::DifferentialEvolution(r) => r.status.status(),
            Self::QuasiNewton(r) => r.status,
            Self::LimitedMemoryBfgs(r) => r.status,
            Self::PatternSearch(r) => r.status,
            Self::Custom(r) => r.status,
        }
    }

    /// Return the numerical-difference gradient evaluations that the inner method completed.
    fn gradient_evaluations(&self) -> usize {
        match self {
            Self::QuasiNewton(r) => r.counts.gradient,
            Self::LimitedMemoryBfgs(r) => r.counts.gradient,
            Self::DifferentialEvolution(_) | Self::PatternSearch(_) | Self::Custom(_) => 0,
        }
    }
}

/// Options of the final first-order check ([`verify_constrained_stationarity`]).
#[derive(Clone, Debug)]
pub struct StationarityOptions {
    /// Relative descent threshold. `None` (default) uses `max(sqrt(t), 1e-6)` with the constraint
    /// tolerance `t`, because an objective change of about `t` corresponds to a first-order rate
    /// of about `sqrt(t)`.
    pub tolerance: Option<f64>,
    /// Inequality and relative-bound activity tolerance. `None` (default) uses `max(t, 1e-8)`.
    pub active_set_tolerance: Option<f64>,
    /// Positive radius of the 1-norm ball of the direction. Default: `1.0`.
    pub radius: f64,
    /// LP controls. An incomplete LP cannot certify stationarity. Default: the
    /// [`SimplexOptions`] defaults with `retain_history: false`, because the evidence keeps the LP
    /// result. A cold start with both default simplex tolerances shares one pivot limit
    /// across the guarded and plain tableaus. If both fail numerically, the check retries
    /// the guarded tableau with ten times tighter tolerances and the same derivatives.
    /// The LP reports combined work and the last attempt's history.
    pub simplex_options: SimplexOptions,
}
impl Default for StationarityOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            tolerance: None,
            active_set_tolerance: None,
            radius: 1.0,
            simplex_options: SimplexOptions {
                retain_history: false,
                ..SimplexOptions::default()
            },
        }
    }
}
impl StationarityOptions {
    /// Validate finite nonnegative tolerances and a finite positive direction radius.
    pub fn validate(&self) -> Result<()> {
        positive("stationarity radius", self.radius)?;
        for value in [self.tolerance, self.active_set_tolerance]
            .into_iter()
            .flatten()
        {
            nonnegative("stationarity tolerance", value)?;
        }
        self.simplex_options.validate()
    }
}

/// Keep the first derivatives of one linearization of the constrained model at one design.
///
/// Rows of the Jacobians follow the physical residual order of the constraint callback: one row per inequality
/// residual in `inequality_jacobian`, one row per equality residual in `equality_jacobian`, one column per design
/// coordinate. A fixed coordinate (equal bounds) has zero entries, because no feasible motion exists in it.
/// An inactive negative-infinite inequality has a zero row.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConstraintLinearization {
    /// Design where the derivatives were taken.
    pub point: Array1<f64>,
    /// Gradient of the original objective at `point`, in objective units per design unit.
    pub objective_gradient: Array1<f64>,
    /// Jacobian of the inequality residuals `c(x) <= 0` at `point`, shape `(inequalities, variables)`.
    pub inequality_jacobian: Array2<f64>,
    /// Jacobian of the equality residuals `h(x) = 0` at `point`, shape `(equalities, variables)`.
    pub equality_jacobian: Array2<f64>,
}

/// Return the verdict and the evidence of one constrained first-order stationarity check.
///
/// With no feasible direction, the design is stationary. Otherwise the linear program (LP) must
/// end `Optimal`. Both `measure` and `threshold` must be finite and `measure` must not exceed `threshold`.
/// See [`verify_constrained_stationarity`] for the check.
#[derive(Clone, Debug)]
pub struct StationarityEvidence {
    /// True when no significant first-order feasible descent remains in the linearized model.
    pub stationary: bool,
    /// Descent rate `max(0, -(g' d)) / radius`, in objective units per design unit.
    /// `None` when the LP value is not finite. Zero without an LP.
    pub measure: Option<f64>,
    /// Acceptance threshold `tolerance * scale` of the descent rate.
    pub threshold: f64,
    /// LP direction `d` with `||d||_1 <= radius`; zeros without an LP.
    pub direction: Array1<f64>,
    /// Directional derivative `g' d`, the LP value. Zero without an LP; `None` when it is not finite.
    pub directional_derivative: Option<f64>,
    /// Derivatives at the design. `None` when no derivative was needed, because every coordinate is fixed.
    pub linearization: Option<ConstraintLinearization>,
    /// Inequalities that restrict the direction, one entry per inequality residual. All false when every coordinate is fixed.
    pub active_inequalities: Array1<bool>,
    /// Coordinates whose lower bound blocks a decrease, one entry per variable. A fixed coordinate is active.
    pub active_lower_bounds: Array1<bool>,
    /// Coordinates whose upper bound blocks an increase, one entry per variable. A fixed coordinate is active.
    pub active_upper_bounds: Array1<bool>,
    /// Result of the verification LP. `None` when no LP was solved: every coordinate fixed or every direction blocked.
    pub linear_program: Option<ProgramResult>,
    /// One when this check computed the objective gradient (analytic or numerical), else zero:
    /// every coordinate fixed, or a solver reused the derivatives that it already held at the same design.
    pub gradient_evaluations: usize,
    /// One when this check computed the residual Jacobians, else zero: the cases of `gradient_evaluations`,
    /// and a problem without residual rows.
    pub jacobian_evaluations: usize,
}

/// Supply the inputs of one [`verify_constrained_stationarity`] call that do not come from the model callbacks.
#[derive(Clone, Debug)]
pub struct StationarityCheck<'a> {
    /// Positive finite scale of the threshold `tolerance * scale`. Default 1.
    /// The solvers use `max(1, ||pg_0||_inf)` with the projected objective gradient `pg_0` at their initial design.
    pub scale: f64,
    /// Known finite objective at the design, the base value of the numerical gradient stencil.
    /// `None` (default) evaluates the objective once at the design, unless every coordinate is fixed.
    pub objective_value: Option<f64>,
    /// Known residuals at the design, also the base value of the numerical Jacobian stencil.
    /// `None` (default) evaluates them once with the constraint callback.
    pub constraint_values: Option<&'a ConstraintResiduals>,
    /// Finite nonnegative inequality multiplier estimates, one per inequality residual. Default `None`.
    /// An inequality `i` is then also active when `lambda[i] * max_j |J[i, j]|` exceeds the threshold.
    pub inequality_multipliers: Option<ArrayView1<'a, f64>>,
    /// Positive finite step of the numerical objective gradient. `use_relative_step_size` sets its meaning.
    /// Default `DEFAULT_GRADIENT_STEP`. The check always uses the nominal central stencil.
    pub gradient_step: f64,
    /// Positive finite step of the numerical residual Jacobians, with the step mode of `gradient_step`.
    /// Default `DEFAULT_GRADIENT_STEP`.
    pub jacobian_step: f64,
    /// True (the default) uses the relative steps `h_i = step * max(|x_i|, typical_x_i)`. False uses `h_i = step` at
    /// every design, and `typical_x` is then unused. The `use_relative_step_size` of the method options has the same
    /// meaning.
    pub use_relative_step_size: bool,
    /// Positive finite typical coordinate magnitude of the relative steps, one scalar or one value per variable.
    /// Default 1. The `typical_x` of the method options has the same meaning.
    pub typical_x: CoordinateControl,
    /// Largest number of rows in one counted objective or residual callback call of a derivative sweep.
    ///
    /// `None` (the default) sends each sweep in one call: an objective that accepts row batches receives the whole
    /// sweep in one `evaluate_rows` call, and other objectives receive one row per `evaluate` call. `Some(k)`
    /// evaluates consecutive chunks of at most `k` rows, as the `evaluation_batch_size` of the method options does
    /// in the solvers; `Some(0)` is invalid. For a deterministic callback the cap changes the callback calls only, not the
    /// derivative values or the verdict.
    pub evaluation_batch_size: Option<usize>,
}

impl Default for StationarityCheck<'_> {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            scale: 1.0,
            objective_value: None,
            constraint_values: None,
            inequality_multipliers: None,
            gradient_step: crate::differentiation::DEFAULT_GRADIENT_STEP,
            jacobian_step: crate::differentiation::DEFAULT_GRADIENT_STEP,
            use_relative_step_size: true,
            typical_x: 1.0.into(),
            evaluation_batch_size: None,
        }
    }
}

/// Hold the derivative controls of one stationarity check: the method options or a [`StationarityCheck`].
///
/// The solver path and the public function both pass this value to [`stationarity_evidence`], so a change of
/// the derivative controls of the check lands in one place. The check always uses the nominal central stencil
/// without general offsets and keeps no finite-difference record. SLP, SQP, and MMA also form the sweeps of
/// their iterations from these controls.
#[derive(Clone, Copy, Debug)]
struct CheckDerivativeControls<'a> {
    /// Positive step of the numerical objective gradient, with the step mode `use_relative_step_size`.
    gradient_step: f64,
    /// Positive step of the numerical residual Jacobians, with the step mode `use_relative_step_size`.
    jacobian_step: f64,
    /// True scales each step by `max(|x_i|, typical_x_i)`; false uses it as the physical step.
    use_relative_step_size: bool,
    /// Positive typical coordinate magnitude of the relative steps.
    typical_x: &'a CoordinateControl,
    /// Largest number of rows in one counted callback batch, or None for one batch per sweep.
    evaluation_batch_size: Option<usize>,
}

impl CheckDerivativeControls<'_> {
    /// Return the sweep controls of one derivative with the scalar `step`.
    ///
    /// Inputs: the step of the derivative, its general offsets or None, and the record switch. The check passes
    /// None and false. Output: stencil controls with the step mode, `typical_x`, and row cap of these controls.
    fn sweep<'b>(
        &'b self,
        step: &'b CoordinateControl,
        relative_points: Option<&'b Array1<f64>>,
        retain_record: bool,
    ) -> DerivativeControls<'b> {
        DerivativeControls {
            step,
            typical_x: self.typical_x,
            use_relative_step_size: self.use_relative_step_size,
            relative_points,
            evaluation_batch_size: self.evaluation_batch_size,
            retain_record,
        }
    }
}

/// Select the finite-difference stencil of the numerical first derivatives that drive the iterations.
///
/// The scheme controls derivative sweeps in SLP, SQP, MMA, feasible directions and gradient projection.
/// It also controls analytic-merit gradients in penalty and augmented-Lagrangian inner solves
/// and the barrier step adaptation.
/// The final feasible-direction check, the augmented-Lagrangian stationarity test, and the start
/// gradients that these checks estimate themselves always use central differences. The convergence
/// evidence therefore keeps its accuracy. SLP, SQP, and MMA keep their first-iteration objective
/// gradient as the start gradient of the final check when the scheme is central; with general
/// offsets (`gradient_relative_points` of [`SlpOptions`], [`SqpOptions`], and
/// [`MovingAsymptotesOptions`]) that gradient comes from those offsets.
/// Analytic derivative providers do not use a stencil.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DifferenceScheme {
    /// Use both available sides of each free coordinate: two probes, truncation error `O(h^2)`.
    /// A coordinate at a bound uses its one available side. This is the default.
    #[default]
    Central,
    /// Use one probe per free coordinate: the upper side when it is available, else the lower side.
    ///
    /// A sweep then costs about half the callback rows. Its truncation error is `O(h)`, so it needs a
    /// smaller relative step, near `sqrt(eps) = 1.5e-8`, than the central default `6.06e-6` of
    /// `gradient_step` and `jacobian_step`. This scheme does not change these steps. Tradeoff: less
    /// accurate derivatives can change the iterates, the iteration count, and a status near a tolerance.
    /// A rejected probe leaves no second side, so the derivative is then unavailable.
    OneSided,
}

impl DifferenceScheme {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Central, Self::OneSided];

    /// Return the interface name: `central` or `one-sided`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Central => "central",
            Self::OneSided => "one-sided",
        }
    }

    /// Parse a name under the rule of [`designopt_core::choice_names`]; return `None` for an
    /// unknown name. No aliases exist.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(DifferenceScheme);

/// Options that every constrained method reads: work limits, first-derivative steps, and history
/// controls.
///
/// Each method options type embeds this record as `common` and holds its own controls next to it.
/// A method options type can change some defaults; its `common` field states which.
#[derive(Clone, Debug)]
pub struct ConstrainedOptions {
    /// Maximum outer iterations. Zero only evaluates and independently checks the initial design.
    /// Default: `50`.
    pub max_iterations: usize,
    /// Hard cap on the objective and constraint callback rows together, including numerical
    /// derivative probes. `None` (default) sets no cap.
    pub max_evaluations: Option<usize>,
    /// Positive step of the numerical objective gradients of the outer iterations and the
    /// first-order checks. Default: [`DEFAULT_GRADIENT_STEP`](crate::DEFAULT_GRADIENT_STEP).
    ///
    /// The method options type sets the step mode. The inner gradients of penalty, barrier, and
    /// augmented-Lagrangian subproblems use the step of their inner solver.
    pub gradient_step: f64,
    /// Positive step of the numerical constraint Jacobians, used where `gradient_step` is used.
    /// Default: [`DEFAULT_GRADIENT_STEP`](crate::DEFAULT_GRADIENT_STEP).
    pub jacobian_step: f64,
    /// Stencil of the numerical first derivatives of the iterations.
    /// Default: [`DifferenceScheme::Central`].
    pub difference_scheme: DifferenceScheme,
    /// Keep the outer records. Progress callbacks see every record either way. Default: `true`.
    pub retain_history: bool,
    /// Positive outer record spacing. The first and latest records are also selected.
    /// Default: `1`.
    pub history_stride: usize,
    /// Cap on the most recent selected records. `None` (default) keeps every selected record.
    /// `Some(0)` keeps no record, the same as `retain_history: false`.
    pub history_limit: Option<usize>,
}

impl Default for ConstrainedOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            max_iterations: 50,
            max_evaluations: None,
            gradient_step: crate::differentiation::DEFAULT_GRADIENT_STEP,
            jacobian_step: crate::differentiation::DEFAULT_GRADIENT_STEP,
            difference_scheme: DifferenceScheme::Central,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl ConstrainedOptions {
    /// Validate the numerical derivative steps and the history spacing.
    pub fn validate(&self) -> Result<()> {
        positive("gradient_step", self.gradient_step)?;
        positive("jacobian_step", self.jacobian_step)?;
        if self.history_stride == 0 {
            return Err(DesignOptError::InvalidInput(
                "history_stride must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Borrow the controls of the final feasible-direction check from one method options type.
///
/// Penalty, barrier, SLP, SQP, and MMA hold these controls in their own options types. This view
/// lets [`qualify_stop`] read them in one form.
#[derive(Clone, Copy, Debug)]
struct FinalCheck<'a> {
    /// Check options, or None for an unverified stopping claim.
    stationarity: Option<&'a StationarityOptions>,
    /// Hard row cap of the run. A capped run estimates the start gradient before the LP.
    max_evaluations: Option<usize>,
    /// Steps, step mode, `typical_x`, and row cap of the check sweeps.
    derivatives: CheckDerivativeControls<'a>,
}

impl<'a> FinalCheck<'a> {
    /// Collect the check controls of a method options type.
    ///
    /// Inputs: the common options, the check options, and the step mode, typical magnitude, and
    /// row cap of the method.
    fn new(
        common: &ConstrainedOptions,
        stationarity: Option<&'a StationarityOptions>,
        use_relative_step_size: bool,
        typical_x: &'a CoordinateControl,
        evaluation_batch_size: Option<usize>,
    ) -> Self {
        Self {
            stationarity,
            max_evaluations: common.max_evaluations,
            derivatives: CheckDerivativeControls {
                gradient_step: common.gradient_step,
                jacobian_step: common.jacobian_step,
                use_relative_step_size,
                typical_x,
                evaluation_batch_size,
            },
        }
    }
}

/// Validate the objective-change rule and the final-check controls of penalty, SLP, SQP, and MMA.
fn validate_check_controls(
    objective_tolerance: f64,
    objective_relative_tolerance: f64,
    stationarity: Option<&StationarityOptions>,
    typical_x: &CoordinateControl,
    evaluation_batch_size: Option<usize>,
) -> Result<()> {
    if let Some(stationarity) = stationarity {
        stationarity.validate()?;
    }
    nonnegative("objective_tolerance", objective_tolerance)?;
    nonnegative("objective_relative_tolerance", objective_relative_tolerance)?;
    typical_x.validate("typical_x")?;
    validate_evaluation_batch_size(evaluation_batch_size)
}

/// Validate the general stencil offsets of the SLP, SQP, and MMA sweeps against the stencil scheme.
fn validate_sweep_offsets(
    scheme: DifferenceScheme,
    gradient_relative_points: Option<&Array1<f64>>,
    jacobian_relative_points: Option<&Array1<f64>>,
) -> Result<()> {
    for (name, points) in [
        ("gradient_relative_points", gradient_relative_points),
        ("jacobian_relative_points", jacobian_relative_points),
    ] {
        validate_relative_points(points, name, 2)?;
        if points.is_some() && scheme == DifferenceScheme::OneSided {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} requires DifferenceScheme::Central"
            )));
        }
    }
    Ok(())
}

/// Select exterior penalties or a strict inequality barrier.
///
/// `PenaltyOptions` holds the formula of each mode as a `PenaltyFunction`, so a barrier needs one mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PenaltyMode {
    /// Add `(sum(P(c)) + sum(P_e(h))) / factor`. The default `P` is the squared excess `max(c,0)^2`.
    /// The default equality penalty `P_e` is `h^2`.
    Exterior,
    /// Add `factor * sum(B(c)) + sum(P_e(h))/factor`. The default `B` is the natural-log barrier
    /// `-log(-c)`. `B` is positive infinity at `c >= 0`. The default `P_e` is `h^2`.
    Barrier,
}

/// Transform one residual vector into one penalty or barrier value per residual.
type ConstraintTransformCallback = dyn FnMut(&Array1<f64>) -> Result<Array1<f64>>;

/// Own a mutable elementwise penalty or barrier callback without thread-safety requirements.
#[derive(Clone)]
pub struct PenaltyFunction(Rc<RefCell<ConstraintTransformCallback>>);
impl std::fmt::Debug for PenaltyFunction {
    /// Identify a callback without exposing its captured state.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PenaltyFunction")
    }
}
impl PenaltyFunction {
    /// Store a residual-vector callback returning one transformed value per residual.
    pub fn new(callback: impl FnMut(&Array1<f64>) -> Result<Array1<f64>> + 'static) -> Self {
        Self(Rc::new(RefCell::new(callback)))
    }

    /// Return the inverse barrier `-1/c` of negative inequalities, positive infinity at `c >= 0`.
    ///
    /// The other provided barrier is the default natural-log barrier of `PenaltyMode::Barrier`.
    /// The inverse barrier grows faster near the boundary. Its multipliers come from a centered
    /// difference in `log(-c)`, with a relative error near 2e-7.
    pub fn inverse_barrier() -> Self {
        Self::new(|residuals: &Array1<f64>| {
            Ok(residuals.mapv(|c| if c < 0.0 { -1.0 / c } else { f64::INFINITY }))
        })
    }

    /// Run the callback on one residual vector and return its output without any check.
    ///
    /// The input is one residual vector. The output is the raw callback vector, or the callback
    /// error. The merit module applies its own value rules to this output, so the checks of the
    /// existing solvers (`values`) stay unchanged.
    pub(crate) fn call(&self, residuals: &Array1<f64>) -> Result<Array1<f64>> {
        (self.0.borrow_mut())(residuals)
    }

    /// Validate callback dimensions and values. A barrier may return negative finite values.
    fn values(&self, residuals: &Array1<f64>, barrier: bool) -> Result<Array1<f64>> {
        let values = (self.0.borrow_mut())(residuals)?;
        if values.len() != residuals.len()
            || values
                .iter()
                .any(|v| v.is_nan() || *v == f64::NEG_INFINITY || (!barrier && *v < 0.0))
        {
            return Err(DesignOptError::InvalidInput(
                "Constraint transform returned invalid values or dimensions".into(),
            ));
        }
        Ok(values)
    }
}

/// Options of [`penalty_barrier`]: an outer sequence of penalty or barrier subproblems.
#[derive(Clone, Debug)]
pub struct PenaltyOptions {
    /// Work limits, derivative steps, and history controls.
    /// Default: [`ConstrainedOptions::default`] with `max_iterations: 100`.
    ///
    /// The steps serve the final check. The inner gradients use the step of `inner_solver`.
    pub common: ConstrainedOptions,
    /// Exterior penalty or strict inequality barrier. Default: [`PenaltyMode::Exterior`].
    pub mode: PenaltyMode,
    /// Positive initial divisor for penalties and multiplier for the barrier. Default: `1.0`.
    pub initial_penalty_factor: f64,
    /// Finite factor in `(0,1)` applied after each completed outer iteration. Default: `0.5`.
    pub factor_reduction: f64,
    /// Nonnegative largest accepted barrier duality gap. Default: `1e-6`.
    pub duality_gap_tolerance: f64,
    /// Custom exterior inequality penalty. `None` (default) uses the squared excess
    /// `max(c, 0)^2`.
    pub penalty_function: Option<PenaltyFunction>,
    /// Inequality barrier of [`PenaltyMode::Barrier`]. `None` (default) uses the natural-log
    /// barrier `-log(-c)`. [`PenaltyFunction::inverse_barrier`] is the other provided barrier.
    pub barrier_function: Option<PenaltyFunction>,
    /// Equality penalty `P_e` of both modes. `None` (default) uses `h^2`.
    ///
    /// The function receives the equality residual vector and returns one nonnegative value or
    /// positive infinity per residual. A negative, NaN, or negative-infinite value, or another
    /// length, is an `InvalidInput` error. The subproblem adds `sum(P_e(h)) / factor`. The recorded
    /// equality multipliers and the merit gradient use `P_e'(h) / factor`, estimated with the
    /// central difference `(P_e(h + t) - P_e(h - t)) / (2 t)`, `t = 1e-6 * max(|h|, 1)`. The two
    /// difference calls pass the whole shifted residual vector, so each residual keeps its position.
    /// They call only this function, never the physical model. Captured closure state supplies extra
    /// settings.
    pub equality_penalty_function: Option<PenaltyFunction>,
    /// Inner optimizer of the subproblems. `None` (default) selects differential evolution.
    pub inner_solver: Option<ConstrainedInnerSolver>,
    /// Answer known model observations from storage instead of calling the models again. Default: true.
    ///
    /// Each outer iteration starts its inner solve at the accepted design, whose objective and
    /// residuals are known. The inner endpoint is often a design that the inner solve evaluated.
    /// With this option, a one-row inner request at the accepted design, and an inner endpoint
    /// equal to the accepted design, the latest observation, or the lowest-merit inner row, reuse
    /// the stored values. A custom inner optimizer gets the same answered request; its endpoint is
    /// matched against the accepted design and the latest observation. This saves up to two
    /// objective and two residual rows per outer iteration. The inner merit rows still count the
    /// answered request, so the inner results do not change. Tradeoff: the reuse assumes a
    /// deterministic model. A caller with a model that can return other values at the same design
    /// turns it off, so every observation is fresh.
    pub reuse_observations: bool,
    /// Absolute objective change between completed outer iterations. Default: `1e-6`.
    pub objective_tolerance: f64,
    /// Finite nonnegative relative partner of `objective_tolerance`. The default `0.0` keeps the absolute rule.
    ///
    /// The default stop rule passes when
    /// `|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance * max(|f_k|, |f_(k-1)|)`
    /// ([`objective_change_within_tolerance`]), the endpoint is feasible, and a barrier duality gap
    /// is within `duality_gap_tolerance`. A custom convergence callback replaces the objective-change
    /// rule and receives only the absolute tolerance.
    pub objective_relative_tolerance: f64,
    /// Final first-order check of a feasible convergence claim. A failed check turns `Converged`
    /// into `Stalled`; an incomplete check turns it into `MaxEvaluations` (a denied probe) or
    /// `NumericalError`. `None` keeps an unverified stopping claim.
    /// Default: `Some(StationarityOptions::default())`.
    pub stationarity: Option<StationarityOptions>,
    /// Positive scalar or per-variable typical magnitude of the relative steps of the final check.
    /// Default: 1.
    ///
    /// The steps stay scalar. With finite bounds, `use_relative_step_size = true`, and
    /// `typical_x_i >= max(|lower_i|, |upper_i|)`, the physical step is the constant
    /// `step * typical_x_i` at every design inside the bounds.
    pub typical_x: CoordinateControl,
    /// Scale the steps of the final check by `max(|x_i|, typical_x_i)` (true, the default), or use
    /// them as absolute steps.
    ///
    /// With false, every coordinate uses the one scalar step. Tradeoff: an absolute step can round
    /// away at large coordinates, which makes the derivative unavailable.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted callback batch of a final-check sweep.
    ///
    /// None (the default) admits one complete sweep per channel. `Some(k)` admits and evaluates each
    /// consecutive chunk of at most `k` rows separately. `Some(0)` is invalid. Tradeoff: smaller
    /// chunks let a run near its row limit spend the rows that fit, and raise the batch counts.
    pub evaluation_batch_size: Option<usize>,
    /// Keep the inner result of each record, default `true`.
    ///
    /// False sets `ConstrainedIteration::inner_result` to `None`. The outer endpoints, multipliers,
    /// penalty parameters, duality gaps, and every decision stay, so the run does not change.
    pub retain_inner_results: bool,
}

impl Default for PenaltyOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 100,
                ..Default::default()
            },
            mode: PenaltyMode::Exterior,
            initial_penalty_factor: 1.0,
            factor_reduction: 0.5,
            duality_gap_tolerance: 1e-6,
            penalty_function: None,
            barrier_function: None,
            equality_penalty_function: None,
            inner_solver: None,
            reuse_observations: true,
            objective_tolerance: 1e-6,
            objective_relative_tolerance: 0.0,
            stationarity: Some(StationarityOptions::default()),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: None,
            retain_inner_results: true,
        }
    }
}

impl PenaltyOptions {
    /// Validate the controls and a positive decreasing penalty divisor before model evaluation.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        validate_check_controls(
            self.objective_tolerance,
            self.objective_relative_tolerance,
            self.stationarity.as_ref(),
            &self.typical_x,
            self.evaluation_batch_size,
        )?;
        if let Some(solver) = &self.inner_solver {
            solver.validate()?;
        }
        nonnegative("duality_gap_tolerance", self.duality_gap_tolerance)?;
        positive("initial_penalty_factor", self.initial_penalty_factor)?;
        if !self.factor_reduction.is_finite()
            || self.factor_reduction <= 0.0
            || self.factor_reduction >= 1.0
        {
            return Err(DesignOptError::InvalidInput(
                "require factor_reduction in (0,1)".into(),
            ));
        }
        Ok(())
    }

    /// Return the controls of the final feasible-direction check.
    fn final_check(&self) -> FinalCheck<'_> {
        FinalCheck::new(
            &self.common,
            self.stationarity.as_ref(),
            self.use_relative_step_size,
            &self.typical_x,
            self.evaluation_batch_size,
        )
    }
}

/// Options of [`augmented_lagrangian`]: the Powell-Hestenes-Rockafellar augmented Lagrangian.
#[derive(Clone, Debug)]
pub struct AugmentedLagrangianOptions {
    /// Work limits, derivative steps, and history controls.
    /// Default: [`ConstrainedOptions::default`] with `gradient_step` and `jacobian_step` `1e-6`.
    ///
    /// The stationarity test and its start gradient use the steps relative to `max(|x_i|, 1)`.
    /// The inner gradients use the step of `inner_solver`.
    pub common: ConstrainedOptions,
    /// Positive initial quadratic penalty strength. Default: `10.0`.
    pub initial_penalty: f64,
    /// Finite cap at least as large as the initial penalty. Default: `1e12`.
    pub maximum_penalty: f64,
    /// Finite growth factor greater than one when progress is insufficient. Default: `10.0`.
    pub penalty_growth: f64,
    /// Required progress fraction in `(0,1)` for feasibility and inactive multipliers
    /// (see [`AugmentedLagrangianDiagnostics`]). Default: `0.25`.
    pub required_progress: f64,
    /// Nonnegative tolerance for the projected Lagrangian-gradient infinity norm. Default: `1e-5`.
    ///
    /// The threshold is this tolerance times `max(1, projected start-gradient norm)`.
    pub stationarity_tolerance: f64,
    /// Nonnegative tolerance for `max(abs(lambda_i * c_i))`. Default: `1e-6`.
    pub complementarity_tolerance: f64,
    /// Tolerance that a custom convergence callback receives in `ConvergenceState::tolerance`
    /// when `ConstrainedCallbacks::convergence_tolerance` is None. Default: `1e-6`.
    ///
    /// The stop rule of the method tests feasibility, stationarity, and complementarity.
    pub convergence_callback_tolerance: f64,
    /// Inner optimizer of the subproblems. `None` (default) selects
    /// [`ConstrainedInnerSolver::augmented_lagrangian_default`].
    pub inner_solver: Option<ConstrainedInnerSolver>,
    /// Answer the inner start request and an exactly known inner endpoint from stored
    /// observations. Default: true. See `PenaltyOptions::reuse_observations`; the reuse assumes a
    /// deterministic model.
    pub reuse_observations: bool,
    /// Keep the inner result of each record, default `true`.
    ///
    /// False sets `ConstrainedIteration::inner_result` to `None`. The outer endpoints, multipliers,
    /// penalty parameters, and every decision stay, so the run does not change.
    pub retain_inner_results: bool,
}

impl Default for AugmentedLagrangianOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                gradient_step: 1e-6,
                jacobian_step: 1e-6,
                ..Default::default()
            },
            initial_penalty: 10.0,
            maximum_penalty: 1e12,
            penalty_growth: 10.0,
            required_progress: 0.25,
            stationarity_tolerance: 1e-5,
            complementarity_tolerance: 1e-6,
            convergence_callback_tolerance: 1e-6,
            inner_solver: None,
            reuse_observations: true,
            retain_inner_results: true,
        }
    }
}

impl AugmentedLagrangianOptions {
    /// Validate finite ordered penalty limits, growth, residual progress, tolerances, and common controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        nonnegative(
            "convergence_callback_tolerance",
            self.convergence_callback_tolerance,
        )?;
        nonnegative("stationarity_tolerance", self.stationarity_tolerance)?;
        nonnegative("complementarity_tolerance", self.complementarity_tolerance)?;
        if let Some(solver) = &self.inner_solver {
            solver.validate()?;
        }
        positive("initial_penalty", self.initial_penalty)?;
        positive("maximum_penalty", self.maximum_penalty)?;
        if self.maximum_penalty < self.initial_penalty
            || !self.penalty_growth.is_finite()
            || self.penalty_growth <= 1.0
            || !self.required_progress.is_finite()
            || self.required_progress <= 0.0
            || self.required_progress >= 1.0
        {
            return Err(DesignOptError::InvalidInput("require ordered penalty limits, penalty_growth > 1, and required_progress in (0,1)".into()));
        }
        Ok(())
    }
}

/// Evidence for the step taken by a constrained solver.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(untagged)]
pub enum ConstrainedDiagnostics {
    /// Constrained quadratic approximation without derivatives.
    Cobyqa(cobyqa::CobyqaDiagnostics),
    /// Reduced-Hessian sequential quadratic programming with a dense working basis.
    ReducedHessianSqp(reduced_hessian_sqp::ReducedHessianSqpDiagnostics),
    /// Trust-region sequential quadratic programming with normal and tangential steps.
    TrustRegionSqp(trust_region_sqp::TrustRegionSqpDiagnostics),
    /// Primal-dual interior point with a logarithmic barrier.
    InteriorPoint(interior_point::InteriorPointDiagnostics),
    /// Filter acceptance by constraint violation or objective improvement.
    FilterSqp(filter_sqp::FilterSqpDiagnostics),
    /// Generalized reduced gradient with Newton restoration.
    GeneralizedReducedGradient(generalized_reduced_gradient::GeneralizedReducedGradientDiagnostics),
}

/// Store one original-model endpoint and its constrained optimality evidence.
#[derive(Clone, Debug)]
pub struct ConstrainedIteration {
    /// Method-specific evidence for the current step, when recorded.
    pub diagnostics: Option<Box<ConstrainedDiagnostics>>,
    /// Actual stationarity acceptance threshold when measured.
    pub stationarity_threshold: Option<f64>,
    /// Barrier gap; absent outside barrier continuation.
    pub duality_gap: Option<f64>,
    /// Sequential linear-programming acceptance evidence.
    pub slp: Option<SlpDiagnostics>,
    /// Sequential quadratic-programming curvature and search evidence.
    pub sqp: Option<SqpDiagnostics>,
    /// Augmented-Lagrangian start-of-iteration evidence: starting design, starting multipliers, and progress measure.
    /// `Some` for every augmented-Lagrangian record and `None` for every other method.
    pub augmented_lagrangian: Option<AugmentedLagrangianDiagnostics>,
    /// Derivatives at `linearization.point`, the design before the step.
    /// SLP, SQP, MMA, feasible directions and gradient projection keep them with `retain_derivatives`.
    /// An initial restoration or an MMA step with all coordinates fixed has no linearization.
    pub linearization: Option<ConstraintLinearization>,
    /// One-based completed outer iteration.
    pub iteration: usize,
    /// Retained physical design.
    pub point: Array1<f64>,
    /// Original scalar. It can be positive infinity only under `NonfiniteModelPolicy::Reject`.
    pub objective_value: f64,
    /// Original inequality and equality residuals.
    pub constraints: ConstraintResiduals,
    /// Largest untoleranced physical residual violation.
    pub constraint_violation: f64,
    /// AL projected Lagrangian-gradient norm or final feasible-direction descent rate, when available.
    pub stationarity: Option<f64>,
    /// Largest absolute inequality-multiplier product, absent for invalid multiplier evidence.
    pub complementarity: Option<f64>,
    /// Nonnegative physical inequality multipliers.
    pub inequality_multipliers: Array1<f64>,
    /// Signed physical equality multipliers.
    pub equality_multipliers: Array1<f64>,
    /// Penalty strength or penalty divisor used for this inner subproblem.
    pub penalty_parameter: f64,
    /// Actual bounded inner solve of penalty, barrier, and augmented-Lagrangian records.
    /// `None` for other methods and when their `retain_inner_results` option is false.
    pub inner_result: Option<ConstrainedInnerResult>,
    /// Direction program for feasible directions or the model solve for sequential programming.
    pub program_result: Option<ProgramResult>,
    /// Search direction and accepted step of a feasible-directions iteration.
    pub feasible_directions: Option<feasible_directions::FeasibleDirectionsDiagnostics>,
    /// Active constraints and search decision of a gradient-projection iteration.
    pub gradient_projection: Option<gradient_projection::GradientProjectionDiagnostics>,
    /// Moving-asymptotes model solve with its own callback counts.
    pub approximation_result: Option<Box<MmaSubproblemResult>>,
    /// Reciprocal poles, move bounds, and model coefficients when moving-asymptotes history is retained.
    pub moving_asymptotes: Option<MovingAsymptotesDiagnostics>,
    /// Finite-difference record of the objective gradient for SLP, SQP, MMA or feasible directions.
    ///
    /// `Some` only with the `retain_derivative_records` option of the method and a numerical gradient.
    /// None for penalty and augmented-Lagrangian records and for an analytic gradient.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Finite-difference record of the stacked constraint Jacobian for SLP, SQP, MMA or feasible directions.
    ///
    /// Its columns are the inequality residuals, then the equality residuals. `Some` only with the
    /// switch, a numerical Jacobian, and at least one residual. Its `function_values` keep the raw
    /// residuals of the probes: the column of an inactive inequality holds negative infinity, and
    /// its Jacobian row is zero.
    pub constraint_jacobian_record: Option<StencilDerivativeResult>,
    /// Finite-difference record of the numerical SQP Hessian of this iteration, with the switch.
    ///
    /// None for the other methods, for BFGS curvature, for a Hessian callback, and for an
    /// iteration whose Hessian probe was rejected.
    pub hessian_record: Option<StencilDerivativeResult>,
    /// Cumulative original-model callback work.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the outer solver began.
    pub elapsed_seconds: f64,
}

/// Start-of-iteration evidence of one augmented-Lagrangian outer iteration.
///
/// Behavior: each augmented-Lagrangian record keeps the design and the multipliers that its subproblem
/// started from, and the progress measure that decides the penalty of the next subproblem.
/// Together with the record's endpoint, updated multipliers, and `penalty_parameter`, these values
/// explain each penalty decision. Progress callbacks see them also when history is off.
///
/// Theory: outer iteration `k` minimizes the augmented Lagrangian with the fixed multipliers
/// `lambda_start` and `mu_start` and the penalty `p`, starting from the accepted design of iteration `k - 1`.
/// The update then gives `lambda_next = max(0, lambda_start + p c)` and `mu_next = mu_start + p h`.
/// The progress measure is `max(max|h|, max|max(c, -lambda_start / p)|)`. It equals the largest multiplier
/// change per unit penalty, `|lambda_next - lambda_start| / p` and `|mu_next - mu_start| / p`.
/// It is zero exactly when every equality holds and each inequality is either active or feasible with a
/// zero starting multiplier, so it measures both the constraint violation and the complementarity of the
/// starting multipliers. An empty constraint family contributes zero.
/// When the measure exceeds `required_progress` times the measure of the previous iteration, the next
/// subproblem uses the penalty `min(p * penalty_growth, maximum_penalty)`. Otherwise the penalty stays.
/// Outer iteration 1 compares with positive infinity, so it never grows the penalty.
/// The update of the multipliers is the method of multipliers. The penalty grows only when this measure
/// shows insufficient progress, so an accurate multiplier estimate can converge without an ill-conditioned penalty.
#[derive(Clone, Debug, serde::Serialize)]
pub struct AugmentedLagrangianDiagnostics {
    /// Accepted design at the start of this subproblem: the previous outer endpoint, or the initial design.
    pub starting_point: Array1<f64>,
    /// Nonnegative inequality multipliers that this subproblem held fixed, in physical residual order.
    /// Zeros for outer iteration 1.
    pub starting_inequality_multipliers: Array1<f64>,
    /// Signed equality multipliers that this subproblem held fixed. Zeros for outer iteration 1.
    pub starting_equality_multipliers: Array1<f64>,
    /// `max(max|h|, max|max(c, -lambda_start / p)|)` at the endpoint, with the record's `penalty_parameter` as `p`.
    /// The penalty-growth rule compares it with the value of the previous outer iteration.
    pub progress_measure: f64,
}

/// Observe each outer endpoint and return true to stop without a convergence claim.
pub type ConstrainedProgressCallback<'a> = dyn FnMut(&ConstrainedIteration) -> bool + 'a;

/// Return original numerical evidence separately from transformed subproblem convergence.
#[derive(Clone, Debug)]
pub struct ConstrainedOptimizationResult {
    /// Primal and dual residuals for the original problem at the final barrier iterate.
    pub barrier_kkt: Option<barrier::BarrierKkt>,
    /// Final filter optimality evidence, when available.
    pub filter_sqp_kkt: Option<filter_sqp::FilterSqpKkt>,
    /// Final set of violation and cost pairs that exclude dominated trials.
    pub filter_entries: Vec<filter_sqp::FilterEntry>,
    /// Number of filter restoration steps.
    pub restoration_count: usize,
    /// Final trust-region radius for trust-region sequential quadratic programming.
    pub radius: Option<f64>,
    /// Last available ratio of actual to predicted merit reduction.
    pub reduction_ratio: Option<f64>,
    /// Algorithm status, promoted to Infeasible when completed evidence invalidates convergence.
    /// A denied final observation preserves the nominal status here.
    pub solver_status: OptimizationStatus,
    /// Exact accepted observation used for final evidence.
    pub observation_witness: Option<ObservationWitness>,
    /// Initial physical objective, absent when its evaluation was denied.
    pub initial_objective_value: Option<f64>,
    /// Actual final stationarity threshold, when measured.
    /// When the independent check completes, this equals `stationarity_evidence.threshold`.
    pub stationarity_threshold: Option<f64>,
    /// Number of positive SQP curvature shifts.
    pub curvature_modification_count: usize,
    /// Largest SQP diagonal shift.
    pub maximum_curvature_shift: f64,
    /// Failed direction program for SLP, SQP or feasible directions.
    /// Its work limit does not count as an outer budget stop.
    pub subproblem_failure: Option<ProgramResult>,
    /// Failed MMA approximation with its final numerical evidence.
    pub mma_subproblem_failure: Option<MmaSubproblemResult>,
    /// True when a required physical callback operation was denied.
    pub budget_exhausted: bool,
    /// Retained finite physical design inside the supplied point bounds.
    pub point: Array1<f64>,
    /// Selected original scalar; absent when initialization could not observe it.
    pub objective_value: Option<f64>,
    /// Accepted residual witness. A fresh final feasibility verdict does not replace these residuals.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Actual termination reason. Failure to find feasibility does not prove infeasibility.
    pub status: OptimizationStatus,
    /// True only when the stopping rule, physical feasibility, and selected verification policy pass.
    pub success: bool,
    /// Physical feasibility from retained evidence and any required fresh verdict, or None if unavailable.
    pub feasible: Option<bool>,
    /// Largest raw residual excess (tolerance zero) of `point`: the larger of the accepted witness
    /// violation and, at an unlimited budget, the fresh final residual violation. Positive
    /// inequality residuals and absolute equality residuals count, in residual units; the design
    /// lies inside the bounds, so the bound excess is zero. `0.0` for a design that meets every
    /// constraint exactly, `+inf` for a rejected residual, and `None` when `feasible` is `None`.
    /// With one shared tolerance `t`, a feasible design has `constraint_violation <= t`.
    pub constraint_violation: Option<f64>,
    /// True when final physical residual evidence is available.
    pub final_checked: bool,
    /// True when the configured convergence checks pass at a physically feasible design.
    pub converged: bool,
    /// Human-readable evidence and limitations of the termination decision.
    pub message: String,
    /// Completed outer iterations, including records omitted by history retention.
    pub n_iterations: usize,
    /// Exact physical callback work, derivative calculations, and subproblem attempts.
    pub counts: EvaluationCounts,
    /// Calls whose raw objective or physical residuals rejected the design under
    /// `NonfiniteModelPolicy::Reject`. The count is zero under the default policy.
    pub rejected_evaluations: usize,
    /// Inner merit evaluations clipped to the finite solver view, including raw rejection.
    pub finite_view_clips: usize,
    /// AL projected Lagrangian-gradient norm or final feasible-direction LP descent rate.
    /// The LP measure is unavailable when its objective is nonfinite or a final check finds infeasibility.
    pub stationarity: Option<f64>,
    /// Evidence of the final independent linearized descent check.
    ///
    /// `None` for the augmented Lagrangian, which uses its own KKT checks, when the check did not run (no
    /// convergence claim, an infeasible design, or `stationarity: None`), and when it did not complete (budget denial or
    /// unavailable derivatives). With every coordinate fixed, the evidence is the trivial evidence of
    /// [`verify_constrained_stationarity`] with the threshold `tolerance` (scale one), without any evaluation.
    pub stationarity_evidence: Option<StationarityEvidence>,
    /// Karush-Kuhn-Tucker residuals and multipliers from gradient projection, when available.
    pub kkt: Option<gradient_projection::GradientProjectionKkt>,
    /// Valid complementarity measure at the final physical design.
    pub complementarity: Option<f64>,
    /// Final nonnegative inequality multipliers, in physical residual order.
    pub inequality_multipliers: Array1<f64>,
    /// Final signed equality multipliers, in physical residual order.
    pub equality_multipliers: Array1<f64>,
    /// Wall-clock solver duration.
    pub elapsed_seconds: f64,
    /// Optional outer records with original values and actual inner results.
    pub history: Vec<ConstrainedIteration>,
}

/// Keep original-model values for one design. Raw rejection, which exists only under
/// `NonfiniteModelPolicy::Reject`, never becomes physical feasibility.
#[derive(Clone)]
struct ModelPoint {
    point: Array1<f64>,
    objective: f64,
    residuals: ConstraintResiduals,
}

impl ModelPoint {
    /// Identify raw rejection. NaN and negative infinite objectives have already raised errors.
    fn rejected(&self) -> bool {
        observation_rejected(self.objective, &self.residuals)
    }
}

/// Identify a raw rejection from one objective value and its residuals.
fn observation_rejected(objective: f64, residuals: &ConstraintResiduals) -> bool {
    !objective.is_finite() || residuals.rejected()
}

/// Distinguish an admitted objective from a complete physical observation.
enum Endpoint {
    Denied,
    ObjectiveOnly(f64),
    Complete(ModelPoint),
}

impl Endpoint {
    /// Extract only a complete objective/residual observation for physical acceptance.
    fn complete(self) -> Option<ModelPoint> {
        match self {
            Self::Complete(value) => Some(value),
            Self::Denied | Self::ObjectiveOnly(_) => None,
        }
    }

    /// Keep the initial objective even when subsequent residual admission fails.
    fn objective(&self) -> Option<f64> {
        match self {
            Self::Denied => None,
            Self::ObjectiveOnly(value) => Some(*value),
            Self::Complete(value) => Some(value.objective),
        }
    }
}

/// Count physical callbacks at their actual boundaries. Channel admission follows target order.
struct ModelCalls<'a, 'c> {
    objective: &'a mut dyn Objective,
    constraints: &'a mut NonlinearConstraints<'c>,
    ledger: EvaluationLedger,
    counts: EvaluationCounts,
    rejected: usize,
    clips: usize,
    budget_exhausted: bool,
    latest: Option<ModelPoint>,
    /// True after the first residual call of a `bound_only` binding checked its empty widths.
    bound_only_checked: bool,
}
impl ModelCalls<'_, '_> {
    /// Return empty residuals for `count` rows when a bound-only binding was already checked.
    ///
    /// Output: `Some` without a call or a reservation after the first checked residual call of a
    /// `NonlinearConstraints::bound_only` binding, else None, so the caller calls the callback.
    fn checked_empty_residuals(&self, count: usize) -> Option<Vec<ConstraintResiduals>> {
        (self.constraints.bound_only && self.bound_only_checked).then(|| {
            (0..count)
                .map(|_| ConstraintResiduals {
                    inequality: Array1::zeros(0),
                    equality: Array1::zeros(0),
                })
                .collect()
        })
    }

    /// Refresh only physical callback rows and batches. Derivative and subproblem counts stay local.
    fn refresh(&mut self) {
        let rows = self.ledger.counts();
        self.counts.objective = rows.objective;
        self.counts.constraints = rows.constraints;
        self.counts.objective_batches = rows.objective_batches;
        self.counts.constraint_batches = rows.constraint_batches;
        self.budget_exhausted |= self.ledger.exhausted();
    }
    /// Invoke one objective callback after admission. A denial invokes no callback.
    fn objective_value(
        &mut self,
        point: ArrayView1<'_, f64>,
        bounds: &PointBounds,
    ) -> Result<Option<f64>> {
        validate_point(point, bounds)?;
        let Ok(mut reservation) = self.ledger.reserve(1, 0) else {
            self.refresh();
            return Ok(None);
        };
        reservation.begin_objective(1)?;
        self.refresh();
        let value = self.objective.evaluate(point)?;
        let value = self.constraints.checked_objective(value)?;
        self.rejected += usize::from(value == f64::INFINITY);
        Ok(Some(value))
    }
    /// Invoke the combined residual callback once after its own admission.
    fn constraint_values(
        &mut self,
        point: ArrayView1<'_, f64>,
        bounds: &PointBounds,
    ) -> Result<Option<ConstraintResiduals>> {
        validate_point(point, bounds)?;
        if let Some(mut empty) = self.checked_empty_residuals(1) {
            return Ok(empty.pop());
        }
        let Ok(mut reservation) = self.ledger.reserve(0, 1) else {
            self.refresh();
            return Ok(None);
        };
        reservation.begin_constraints(1)?;
        self.refresh();
        let values = self.constraints.evaluate(point)?;
        self.bound_only_checked = self.constraints.bound_only;
        self.rejected += usize::from(values.rejected());
        Ok(Some(values))
    }
    /// Report whether either physical callback accepts row batches.
    /// Only then do merit boundaries and polls send complete batches where they otherwise send one row.
    fn accepts_row_batches(&self) -> bool {
        self.objective.accepts_row_batches() || self.constraints.accepts_row_batches()
    }

    /// Admit a whole objective channel batch before its first scalar callback.
    ///
    /// A scalar objective is one callback batch per row, and the first error stops the later rows.
    /// An objective that accepts row batches receives the nonempty matrix in one call, which is one
    /// callback batch. Each value then passes the nonfinite policy in row order.
    fn objective_batch(&mut self, points: ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>> {
        let Ok(mut reservation) = self.ledger.reserve(points.nrows(), 0) else {
            self.refresh();
            return Ok(None);
        };
        if self.objective.accepts_row_batches() && points.nrows() > 0 {
            let evaluated = call_objective_rows(self.objective, points, &mut reservation);
            self.refresh();
            let mut values = evaluated?;
            for value in &mut values {
                *value = self.constraints.checked_objective(*value)?;
                self.rejected += usize::from(*value == f64::INFINITY);
            }
            return Ok(Some(values));
        }
        let mut values = Array1::zeros(points.nrows());
        for (index, point) in points.rows().into_iter().enumerate() {
            reservation.begin_objective(1)?;
            self.refresh();
            let value = self.objective.evaluate(point)?;
            let value = self.constraints.checked_objective(value)?;
            self.rejected += usize::from(value == f64::INFINITY);
            values[index] = value;
        }
        Ok(Some(values))
    }

    /// Admit a whole residual channel batch before its first combined provider invocation.
    ///
    /// A residual callback that accepts row batches receives the nonempty matrix in one call, which
    /// is one callback batch. Otherwise each row is one call and one batch.
    fn constraint_batch(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<Vec<ConstraintResiduals>>> {
        if let Some(empty) = self.checked_empty_residuals(points.nrows()) {
            return Ok(Some(empty));
        }
        let Ok(mut reservation) = self.ledger.reserve(0, points.nrows()) else {
            self.refresh();
            return Ok(None);
        };
        if self.constraints.accepts_row_batches() && points.nrows() > 0 {
            reservation.begin_constraints(points.nrows())?;
            self.refresh();
            let values = self.constraints.evaluate_rows(points)?;
            self.bound_only_checked = self.constraints.bound_only;
            self.rejected += values.iter().filter(|values| values.rejected()).count();
            return Ok(Some(values));
        }
        let mut values = Vec::with_capacity(points.nrows());
        for point in points.rows() {
            reservation.begin_constraints(1)?;
            self.refresh();
            let residuals = self.constraints.evaluate(point)?;
            self.rejected += usize::from(residuals.rejected());
            values.push(residuals);
            // A bound-only binding passed its one width check, so the later rows need no call.
            // The reservation ends here and releases the rows that it did not use.
            if self.constraints.bound_only {
                self.bound_only_checked = true;
                let remaining = points.nrows() - values.len();
                values.extend(
                    self.checked_empty_residuals(remaining)
                        .into_iter()
                        .flatten(),
                );
                break;
            }
        }
        Ok(Some(values))
    }

    /// Admit the objective first, then the combined constraints. Keep charged partial work.
    fn evaluate(&mut self, point: &Array1<f64>) -> Result<Endpoint> {
        let rows = point.view().insert_axis(ndarray::Axis(0));
        let Some(objectives) = self.objective_batch(rows)? else {
            return Ok(Endpoint::Denied);
        };
        let objective = objectives[0];
        let Some(mut residuals) = self.constraint_batch(rows)? else {
            return Ok(Endpoint::ObjectiveOnly(objective));
        };
        let value = ModelPoint {
            point: point.clone(),
            objective,
            residuals: residuals.remove(0),
        };
        self.latest = Some(value.clone());
        Ok(Endpoint::Complete(value))
    }

    /// Evaluate a derivative batch in target channel order, preserving any charged objective work.
    ///
    /// Return one `(objective, residuals)` pair per row. The consumers read only these values,
    /// so the rows are not copied. Only the last row becomes `latest`, with its point.
    fn evaluate_batch(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<Vec<(f64, ConstraintResiduals)>>> {
        let Some(objectives) = self.objective_batch(points)? else {
            return Ok(None);
        };
        let Some(residuals) = self.constraint_batch(points)? else {
            return Ok(None);
        };
        let values: Vec<_> = objectives.into_iter().zip(residuals).collect();
        // An empty batch leaves no latest observation.
        self.latest = values
            .last()
            .zip(points.rows().into_iter().next_back())
            .map(|((objective, residuals), point)| ModelPoint {
                point: point.to_owned(),
                objective: *objective,
                residuals: residuals.clone(),
            });
        Ok(Some(values))
    }
}

/// Mark selected analytic providers as available before their first attempt.
fn derivative_counts(callbacks: &ConstrainedCallbacks<'_>) -> EvaluationCounts {
    EvaluationCounts {
        analytic_gradient: callbacks.gradient.as_ref().map(|_| 0),
        analytic_hessian: callbacks.hessian.as_ref().map(|_| 0),
        analytic_constraint_jacobian: callbacks.jacobian.as_ref().map(|_| 0),
        ..Default::default()
    }
}

/// Define one fixed transformed objective. Multiplier updates occur only between inner solves.
enum Merit<'a> {
    Penalty {
        factor: f64,
        mode: PenaltyMode,
        transform: Option<&'a PenaltyFunction>,
        /// Custom equality penalty `P_e`. None keeps the direct `h^2` formula.
        equality_transform: Option<&'a PenaltyFunction>,
    },
    Augmented {
        penalty: f64,
        inequality: &'a Array1<f64>,
        equality: &'a Array1<f64>,
    },
}

/// Select the actual scalar a policy provider can probe under the enclosing physical budgets.
enum ScalarContext<'a> {
    Objective,
    Lagrangian(&'a Array1<f64>, &'a Array1<f64>),
    /// The merit of a custom inner solve, and the accepted observation that answers a one-row request at its
    /// design when observation reuse is on.
    Transformed(&'a Merit<'a>, Option<&'a ModelPoint>),
}

/// Supply bounded, counted scalar probes and return None after any blocked budget probe.
/// Original and Lagrangian contexts retain an explicitly selected rejection; solver merit contexts stay finite.
/// The provider result is returned only when its actual probes respect the shared physical row budget.
/// A transformed context with an accepted observation answers a one-row request at that design, bit for bit, from
/// the observation, without a model call. The merit boundary still counts the row, and no physical row is charged.
/// The answered observation becomes the latest observation, as a fresh evaluation would.
fn scalar_callback<T>(
    calls: &mut ModelCalls<'_, '_>,
    bounds: &PointBounds,
    context: ScalarContext<'_>,
    provider: impl FnOnce(&mut dyn Objective) -> Result<T>,
) -> Result<Option<T>> {
    let raw_context = matches!(
        context,
        ScalarContext::Objective | ScalarContext::Lagrangian(..)
    );
    let (result, exhausted) = if raw_context {
        let mut scalar = |point: ArrayView1<'_, f64>| -> Result<f64> {
            validate_point(point, bounds)?;
            match &context {
                ScalarContext::Objective => {
                    calls.objective_value(point, bounds)?.ok_or_else(|| {
                        DesignOptError::Evaluation("constrained objective budget exhausted".into())
                    })
                }
                _ => {
                    let value = calls
                        .evaluate(&point.to_owned())?
                        .complete()
                        .ok_or_else(|| {
                            DesignOptError::Evaluation("constrained model budget exhausted".into())
                        })?;
                    Ok(match &context {
                        ScalarContext::Lagrangian(inequality, equality) => {
                            lagrangian(value.objective, &value.residuals, inequality, equality)
                                .unwrap_or(f64::INFINITY)
                        }
                        ScalarContext::Transformed(merit, _) => {
                            let (scalar, clipped) =
                                finite_merit(merit.raw_value(value.objective, &value.residuals)?);
                            calls.clips += usize::from(clipped);
                            scalar
                        }
                        ScalarContext::Objective => unreachable!(),
                    })
                }
            }
        };
        // Raw contexts preserve valid positive-infinity rejection.
        (provider(&mut scalar), false)
    } else {
        let shared = calls.ledger.clone();
        let row_batches = calls.accepts_row_batches();
        let mut batch = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
            for point in points.rows() {
                validate_point(point, bounds)?;
            }
            let ScalarContext::Transformed(merit, accepted) = &context else {
                unreachable!()
            };
            // A deterministic model returns the accepted observation again at the accepted design.
            if let Some(accepted) = accepted
                && points.nrows() == 1
                && same_design(points.row(0), accepted.point.view())
            {
                let (scalar, clipped) =
                    finite_merit(merit.raw_value(accepted.objective, &accepted.residuals)?);
                calls.clips += usize::from(clipped);
                calls.latest = Some((*accepted).clone());
                return Ok(Some(Array1::from_elem(1, scalar)));
            }
            let Some(values) = calls.evaluate_batch(points)? else {
                return Ok(None);
            };
            let mut scalars = Array1::zeros(values.len());
            for (index, (objective, residuals)) in values.iter().enumerate() {
                let (scalar, clipped) = finite_merit(merit.raw_value(*objective, residuals)?);
                calls.clips += usize::from(clipped);
                scalars[index] = scalar;
            }
            Ok(Some(scalars))
        };
        let mut counted = CountedObjective::transformed(&mut batch, shared, None, row_batches);
        let mut protected = CountedScalar::new(&mut counted, bounds.dimension());
        let result = provider(&mut protected);
        (result, protected.exhausted())
    };
    if exhausted || calls.budget_exhausted {
        calls.budget_exhausted = true;
        return Ok(None);
    }
    result.map(Some)
}

impl Merit<'_> {
    /// Compute an unmodified transformed scalar. Infinity remains rejection or arithmetic failure.
    fn raw_value(&self, objective: f64, residuals: &ConstraintResiduals) -> Result<f64> {
        if observation_rejected(objective, residuals) {
            return Ok(f64::INFINITY);
        }
        let mut merit = objective;
        match self {
            Self::Penalty {
                factor,
                mode,
                transform,
                equality_transform,
            } => {
                let terms = inequality_transform(&residuals.inequality, *mode, *transform)?;
                merit += if *mode == PenaltyMode::Exterior {
                    terms.sum() / factor
                } else {
                    factor * terms.sum()
                };
                match equality_transform {
                    None => {
                        for &h in &residuals.equality {
                            merit += h * h / factor;
                        }
                    }
                    Some(callback) if !residuals.equality.is_empty() => {
                        merit += callback.values(&residuals.equality, false)?.sum() / factor;
                    }
                    Some(_) => {}
                }
            }
            Self::Augmented {
                penalty,
                inequality,
                equality,
            } => {
                for (&c, &lambda) in residuals.inequality.iter().zip(*inequality) {
                    if c == f64::NEG_INFINITY {
                        continue;
                    }
                    let shifted = (lambda + penalty * c).max(0.0);
                    merit += (shifted - lambda) * ((shifted + lambda) / (2.0 * penalty));
                }
                for (&h, &mu) in residuals.equality.iter().zip(*equality) {
                    merit += mu * h + 0.5 * penalty * h * h;
                }
            }
        }
        Ok(merit)
    }
}

/// Evaluate elementwise transforms, omitting native inactive negative-infinite rows.
fn inequality_transform(
    residuals: &Array1<f64>,
    mode: PenaltyMode,
    custom: Option<&PenaltyFunction>,
) -> Result<Array1<f64>> {
    let active: Vec<usize> = residuals
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| (c != f64::NEG_INFINITY).then_some(i))
        .collect();
    let finite = Array1::from_iter(active.iter().map(|&i| residuals[i]));
    let transformed = if let Some(callback) = custom {
        callback.values(&finite, mode != PenaltyMode::Exterior)?
    } else {
        finite.mapv(|c| match mode {
            PenaltyMode::Exterior => c.max(0.0).powi(2),
            PenaltyMode::Barrier => {
                if c < 0.0 {
                    -(-c).ln()
                } else {
                    f64::INFINITY
                }
            }
        })
    };
    let mut result = Array1::zeros(residuals.len());
    for (j, &i) in active.iter().enumerate() {
        result[i] = transformed[j];
    }
    Ok(result)
}

/// Estimate transform derivatives in residual space without extra physical-model calls.
fn inequality_transform_derivative(
    residuals: &Array1<f64>,
    mode: PenaltyMode,
    custom: Option<&PenaltyFunction>,
) -> Result<Array1<f64>> {
    if custom.is_none() {
        return Ok(residuals.mapv(|c| {
            if c == f64::NEG_INFINITY {
                0.0
            } else {
                match mode {
                    PenaltyMode::Exterior => 2.0 * c.max(0.0),
                    PenaltyMode::Barrier => {
                        if c < 0.0 {
                            -1.0 / c
                        } else {
                            f64::INFINITY
                        }
                    }
                }
            }
        }));
    }
    let mut derivative = Array1::zeros(residuals.len());
    for (i, &c) in residuals.iter().enumerate() {
        if c == f64::NEG_INFINITY {
            continue;
        }
        // A design at or outside the barrier boundary has no barrier derivative to difference.
        if mode == PenaltyMode::Barrier && c >= 0.0 {
            derivative[i] = f64::INFINITY;
            continue;
        }
        let (near, far, denominator) = if mode == PenaltyMode::Exterior {
            let step = 1e-6 * c.abs().max(1.0);
            (c + step, c - step, 2.0 * step)
        } else {
            (c * (-0.001_f64).exp(), c * 0.001_f64.exp(), -0.002 * c)
        };
        let values = inequality_transform(&Array1::from_vec(vec![near, far]), mode, custom)?;
        derivative[i] = (values[0] - values[1]) / denominator;
    }
    Ok(derivative)
}

/// Estimate the derivative `P_e'(h)` of a custom equality penalty without physical-model calls.
///
/// Input: finite equality residuals and the custom penalty. Output: one central difference
/// `(P_e(h + t) - P_e(h - t)) / (2 t)` per residual, `t = 1e-6 * max(|h|, 1)`, the step of the exterior
/// custom inequality path. Each call passes the whole shifted vector, so a penalty that weights
/// residual positions keeps them. Errors: the `PenaltyFunction::values` checks of the two calls.
/// An empty residual vector gives an empty derivative without a call.
fn equality_transform_derivative(
    residuals: &Array1<f64>,
    custom: &PenaltyFunction,
) -> Result<Array1<f64>> {
    if residuals.is_empty() {
        return Ok(Array1::zeros(0));
    }
    let steps = residuals.mapv(|h| 1e-6 * h.abs().max(1.0));
    let near = custom.values(&(residuals + &steps), false)?;
    let far = custom.values(&(residuals - &steps), false)?;
    Ok((&near - &far) / (2.0 * &steps))
}

/// Map a raw merit into a finite ranking view. Clipping never supplies optimality evidence.
/// A rejected or clipped merit stays at or above `FINITE_MERIT_LIMIT`. A line search reads this
/// magnitude as evidence that the sample is a placeholder, and it fits no parabola through it.
fn finite_merit(raw: f64) -> (f64, bool) {
    if raw.is_nan() || raw == f64::INFINITY {
        return (REJECTED_MERIT, true);
    }
    if raw == f64::NEG_INFINITY {
        return (-FINITE_MERIT_LIMIT, true);
    }
    (
        raw.clamp(-FINITE_MERIT_LIMIT, FINITE_MERIT_LIMIT),
        raw.abs() > FINITE_MERIT_LIMIT,
    )
}

/// Return true when two designs have the same coordinates, bit for bit.
fn same_design(first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> bool {
    first.len() == second.len()
        && first
            .iter()
            .zip(second)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Run the inner algorithm. Return None for denied work or unavailable physical derivative evidence.
///
/// `scheme` is the stencil of the physical derivatives of the barrier step adaptation and of an
/// analytic merit gradient. The output pairs the inner result with the stored observation of its
/// endpoint, when `reuse` is true and the endpoint equals a stored design.
///
/// With `reuse` (observation reuse), a one-row request of the inner solver at the accepted design
/// is answered from `accepted`, without a model call, for a native and for a custom inner
/// optimizer. The inner merit boundary still counts that row, so the inner result does not change,
/// and no physical row is charged. The endpoint of a native inner solver is then matched, bit for
/// bit, against the accepted design, the latest observation, and the lowest-merit inner row. The
/// endpoint of a custom inner optimizer is matched against the accepted design and the latest
/// observation. The reuse assumes a deterministic model.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the accepted observation, the merit, the stencil, and the reuse choice explicit at each inner solve."
)]
fn inner_solve(
    calls: &mut ModelCalls<'_, '_>,
    accepted: &ModelPoint,
    bounds: &PointBounds,
    solver: &ConstrainedInnerSolver,
    merit: &Merit<'_>,
    scheme: DifferenceScheme,
    callbacks: &mut ConstrainedCallbacks<'_>,
    reuse: bool,
) -> Result<Option<(ConstrainedInnerResult, Option<ModelPoint>)>> {
    let point = &accepted.point;
    // A shrinking barrier needs smaller numerical probes than an unconstrained smooth scalar.
    // Estimate the nearest linearized boundary distance using physical residual derivatives.
    let mut solver = solver.clone();
    if let Merit::Penalty {
        mode: PenaltyMode::Barrier,
        ..
    } = merit
        && let Some(gradient_step) = solver.gradient_step_mut()
        && callbacks.inner_optimizer.is_none()
    {
        let base = accepted;
        let smallest_step = gradient_step
            .expand(point.len(), "gradient_step")?
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        // The distance reads only the inequality Jacobian, so no objective gradient is estimated.
        let derivative = if base.rejected() {
            None
        } else {
            let step = CoordinateControl::Scalar(smallest_step);
            let one = CoordinateControl::Scalar(1.0);
            constraint_derivative(
                calls,
                base,
                bounds,
                &DerivativeControls::nominal(&step, &one),
                scheme,
                callbacks,
            )?
            .map(|(jacobians, _)| jacobians)
        };
        if let Some(derivative) = derivative {
            let mut distance = f64::INFINITY;
            for (i, &c) in base.residuals.inequality.iter().enumerate() {
                let slope: f64 = derivative.inequality.row(i).iter().map(|g| g.abs()).sum();
                if c.is_finite() && c < 0.0 && slope > 0.0 {
                    distance = distance.min(-c / slope);
                }
            }
            let scale = point.iter().fold(1.0_f64, |s, x| s.max(x.abs()));
            let adapted_step = 1e-3 * distance / scale;
            if adapted_step.is_finite() && adapted_step > 0.0 {
                *gradient_step = CoordinateControl::PerCoordinate(
                    gradient_step
                        .expand(point.len(), "gradient_step")?
                        .mapv(|step| step.min(adapted_step)),
                );
            }
        }
    }
    calls.counts.subproblems += 1;
    let subproblem = calls.counts.subproblems;
    if let Some(provider) = callbacks.inner_optimizer.as_deref_mut() {
        // This allowance is physical rows, not a guessed number of merit evaluations.
        let allowance = calls.ledger.remaining();
        let context = ScalarContext::Transformed(merit, reuse.then_some(accepted));
        let Some(result) = scalar_callback(calls, bounds, context, |scalar| {
            provider.minimize(scalar, point.view(), bounds, allowance)
        })?
        else {
            return Ok(None);
        };
        validate_point(result.point.view(), bounds).map_err(|_| {
            DesignOptError::Evaluation(
                "custom inner optimizer returned an invalid bounded design".into(),
            )
        })?;
        let endpoint = reuse
            .then(|| {
                [Some(accepted), calls.latest.as_ref()]
                    .into_iter()
                    .flatten()
                    .find(|known| same_design(known.point.view(), result.point.view()))
                    .cloned()
            })
            .flatten();
        return Ok(Some((ConstrainedInnerResult::Custom(result), endpoint)));
    }
    let analytic = callbacks.gradient.is_some() || callbacks.jacobian.is_some();
    let shared = calls.ledger.clone();
    let row_batches = calls.accepts_row_batches();
    let calls_cell = std::cell::RefCell::new(calls);
    let callbacks_cell = std::cell::RefCell::new(callbacks);
    // With `reuse`, the first lowest-merit inner observation, a likely inner endpoint.
    let lowest: std::cell::RefCell<Option<(f64, ModelPoint)>> = std::cell::RefCell::new(None);
    let mut batch = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
        let mut calls = calls_cell.borrow_mut();
        for point in points.rows() {
            validate_point(point, bounds)?;
        }
        // A deterministic model returns the accepted observation again at the accepted design.
        if reuse && points.nrows() == 1 && same_design(points.row(0), accepted.point.view()) {
            let (scalar, clipped) =
                finite_merit(merit.raw_value(accepted.objective, &accepted.residuals)?);
            calls.clips += usize::from(clipped);
            calls.latest = Some(accepted.clone());
            return Ok(Some(Array1::from_elem(1, scalar)));
        }
        let Some(values) = calls.evaluate_batch(points)? else {
            return Ok(None);
        };
        let mut scalars = Array1::zeros(values.len());
        for (index, (objective, residuals)) in values.iter().enumerate() {
            let (scalar, clipped) = finite_merit(merit.raw_value(*objective, residuals)?);
            calls.clips += usize::from(clipped);
            scalars[index] = scalar;
            if reuse {
                let mut lowest = lowest.borrow_mut();
                if lowest.as_ref().is_none_or(|(best, _)| scalar < *best) {
                    *lowest = Some((
                        scalar,
                        ModelPoint {
                            point: points.row(index).to_owned(),
                            objective: *objective,
                            residuals: residuals.clone(),
                        },
                    ));
                }
            }
        }
        Ok(Some(scalars))
    };
    let mut counted =
        CountedObjective::transformed(&mut batch, shared, solver.merit_row_limit(), row_batches);
    let unavailable_derivatives = std::cell::Cell::new(false);
    let derivative_step = solver.gradient_step_mut().map_or_else(
        || crate::differentiation::DEFAULT_GRADIENT_STEP.into(),
        |step| step.clone(),
    );
    let mut gradient = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        let mut calls = calls_cell.borrow_mut();
        // The scalar was just evaluated at x. Reuse that exact physical center.
        let cached = calls
            .latest
            .as_ref()
            .filter(|value| {
                value.point.len() == x.len() && value.point.iter().zip(x).all(|(a, b)| *a == *b)
            })
            .cloned();
        let value = if let Some(value) = cached {
            value
        } else {
            calls.evaluate(&x.to_owned())?.complete().ok_or_else(|| {
                DesignOptError::Evaluation("inner gradient exhausted its physical budget".into())
            })?
        };
        let raw = merit.raw_value(value.objective, &value.residuals)?;
        if value.rejected() || raw.is_nan() || raw.abs() >= FINITE_MERIT_LIMIT {
            return Ok(Array1::zeros(value.point.len()));
        }
        let smallest_step = derivative_step
            .expand(value.point.len(), "gradient_step")?
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let derivative = model_derivatives(
            &mut calls,
            &value,
            bounds,
            smallest_step,
            smallest_step,
            scheme,
            &mut callbacks_cell.borrow_mut(),
        )?;
        let Some(derivative) = derivative else {
            unavailable_derivatives.set(true);
            return Err(DesignOptError::Numerical(
                "inner physical derivatives are unavailable".into(),
            ));
        };
        merit_gradient(&value, &derivative, merit)
    };
    let outcome = solver.run(
        &mut counted,
        point.view(),
        bounds,
        if analytic {
            Some(&mut gradient as &mut dyn Gradient)
        } else {
            None
        },
        subproblem,
    );
    if let Ok(result) = &outcome
        && !analytic
    {
        calls_cell.borrow_mut().counts.gradient += result.gradient_evaluations();
    }
    if calls_cell.borrow().budget_exhausted || unavailable_derivatives.get() {
        return Ok(None);
    }
    let result = outcome?;
    let endpoint = reuse
        .then(|| {
            let calls = calls_cell.borrow();
            let lowest = lowest.borrow();
            [
                Some(accepted),
                calls.latest.as_ref(),
                lowest.as_ref().map(|(_, known)| known),
            ]
            .into_iter()
            .flatten()
            .find(|known| same_design(known.point.view(), result.point().view()))
            .cloned()
        })
        .flatten();
    Ok(Some((result, endpoint)))
}

/// Return the observation of an inner endpoint: the stored one when `known` holds it, else a fresh one.
///
/// A stored observation becomes the latest observation, as a fresh evaluation would. Return None
/// when the budget denies the fresh evaluation.
fn endpoint_observation(
    calls: &mut ModelCalls<'_, '_>,
    candidate: &Array1<f64>,
    known: Option<ModelPoint>,
) -> Result<Option<ModelPoint>> {
    if let Some(value) = known {
        calls.latest = Some(value.clone());
        return Ok(Some(value));
    }
    Ok(calls.evaluate(candidate)?.complete())
}

/// Combine original objective and residual derivatives using the actual transformed model's chain rule.
fn merit_gradient(
    value: &ModelPoint,
    derivative: &ModelDerivatives,
    merit: &Merit<'_>,
) -> Result<Array1<f64>> {
    // The finite inner scalar is constant beyond its clipping limit.
    // Physical stationarity still uses the original, unclipped derivative providers.
    if merit.raw_value(value.objective, &value.residuals)?.abs() >= FINITE_MERIT_LIMIT {
        return Ok(Array1::zeros(value.point.len()));
    }
    let mut lambda = Array1::zeros(value.residuals.inequality.len());
    let mut mu = Array1::zeros(value.residuals.equality.len());
    match merit {
        Merit::Penalty {
            factor,
            mode,
            transform,
            equality_transform,
        } => {
            lambda =
                inequality_transform_derivative(&value.residuals.inequality, *mode, *transform)?;
            lambda *= if *mode == PenaltyMode::Exterior {
                1.0 / factor
            } else {
                *factor
            };
            match equality_transform {
                None => {
                    for (i, &h) in value.residuals.equality.iter().enumerate() {
                        mu[i] = 2.0 * h / factor;
                    }
                }
                Some(callback) => {
                    mu = equality_transform_derivative(&value.residuals.equality, callback)?
                        / *factor;
                }
            }
        }
        Merit::Augmented {
            penalty,
            inequality,
            equality,
        } => {
            for (i, &c) in value.residuals.inequality.iter().enumerate() {
                lambda[i] = if c == f64::NEG_INFINITY {
                    0.0
                } else {
                    (inequality[i] + penalty * c).max(0.0)
                };
            }
            for (i, &h) in value.residuals.equality.iter().enumerate() {
                mu[i] = equality[i] + penalty * h;
            }
        }
    }
    let gradient = lagrangian_gradient(derivative, &lambda, &mu);
    if gradient.iter().any(|g| !g.is_finite()) {
        return Err(DesignOptError::Numerical(
            "transformed gradient chain rule produced a nonfinite derivative".into(),
        ));
    }
    Ok(gradient)
}

/// Add fixed physical multipliers to a raw model scalar. Inactive zero-weight rows are omitted.
fn lagrangian(
    objective: f64,
    residuals: &ConstraintResiduals,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
) -> Option<f64> {
    if observation_rejected(objective, residuals) {
        return None;
    }
    let mut scalar = objective;
    for (&c, &lambda) in residuals.inequality.iter().zip(inequality) {
        if lambda != 0.0 {
            scalar += lambda * c;
        }
    }
    for (&h, &mu) in residuals.equality.iter().zip(equality) {
        if mu != 0.0 {
            scalar += mu * h;
        }
    }
    scalar.is_finite().then_some(scalar)
}

/// Measure physical first-order stationarity using bounded differences of the original Lagrangian.
///
/// Central differences use both available sides, whatever the difference scheme of the iterations.
/// A bound or rejected side permits a one-sided difference.
/// Fixed coordinates have zero feasible motion. Missing probes never produce convergence evidence.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the observation, multipliers, and the two derivative steps explicit at this first-order check."
)]
fn stationarity(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
    gradient_step: f64,
    jacobian_step: f64,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<f64>> {
    let Some(derivatives) = model_derivatives(
        calls,
        value,
        bounds,
        gradient_step,
        jacobian_step,
        DifferenceScheme::Central,
        callbacks,
    )?
    else {
        return Ok(None);
    };
    let gradient = lagrangian_gradient(&derivatives, inequality, equality);
    if gradient.iter().any(|g| !g.is_finite()) {
        return Ok(None);
    }
    Ok(Some(projected_gradient_norm(
        &value.point,
        &gradient,
        bounds,
    )))
}

/// Measure complementary slackness on physical inequalities, omitting inactive zero-weight rows.
fn complementarity(residuals: &ConstraintResiduals, multipliers: &Array1<f64>) -> Option<f64> {
    let mut norm: f64 = 0.0;
    for (&c, &lambda) in residuals.inequality.iter().zip(multipliers) {
        if !lambda.is_finite() || lambda < 0.0 {
            return None;
        }
        if lambda == 0.0 {
            continue;
        }
        let product = (lambda * c).abs();
        if !product.is_finite() {
            return None;
        }
        norm = norm.max(product);
    }
    Some(norm)
}

/// Let a custom convergence policy request a stop, then qualify it with independent physical evidence.
///
/// Inputs are the callbacks, the design and objective where the iteration started, the endpoint observation, the
/// one-based iteration, the common objective tolerance, and the verdict of the default checks. Without a custom
/// rule the default verdict requests the stop. Output is `Converged` for a requested stop that passed the checks,
/// `Stalled` for a requested stop that failed them, and `None` without a request.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep both designs, both objectives, and the default verdict explicit at the stop decision."
)]
fn convergence_status(
    callbacks: &mut ConstrainedCallbacks<'_>,
    starting_point: ArrayView1<'_, f64>,
    previous: f64,
    value: &ModelPoint,
    iteration: usize,
    tolerance: f64,
    passed: bool,
) -> Option<OptimizationStatus> {
    let requested = if let Some(provider) = callbacks.convergence.as_deref_mut() {
        provider(&ConvergenceState {
            iteration,
            point: value.point.view(),
            starting_point,
            objective_value: value.objective,
            starting_objective_value: previous,
            tolerance: callbacks.convergence_tolerance.unwrap_or(tolerance),
            constraints: Some(&value.residuals),
        })
    } else {
        passed
    };
    requested.then_some(if passed {
        OptimizationStatus::Converged
    } else {
        OptimizationStatus::Stalled
    })
}

/// Report whether the history keeps any outer record: `retain_history` and a cap other than `Some(0)`.
///
/// The solvers call [`retain_record`] and build record-only copies, such as the MMA diagnostics and the
/// linearization, only when this is true or a progress callback observes the record.
fn keeps_records(options: &ConstrainedOptions) -> bool {
    options.retain_history && options.history_limit != Some(0)
}

/// Validate a finite design inside bounds that can include outward infinities.
fn validate_problem(
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &NonlinearConstraints<'_>,
) -> Result<()> {
    validate_problem_with_empty(initial_point, bounds, constraints, false)
}

/// Validate a physical domain, permitting absent residuals only for explicitly supported solver routes.
fn validate_problem_with_empty(
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &NonlinearConstraints<'_>,
    allow_empty: bool,
) -> Result<()> {
    constraints.tolerances.validate()?;
    if !allow_empty
        && constraints.rows_known()
        && constraints.tolerances.inequality.is_empty()
        && constraints.tolerances.equality.is_empty()
    {
        return Err(DesignOptError::InvalidInput(
            "constrained optimization requires at least one residual".into(),
        ));
    }
    validate_point(initial_point, bounds)?;
    Ok(())
}

/// Reject a nonpositive or nonfinite numerical control before model calls.
fn positive(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be finite and positive"
        )));
    }
    Ok(())
}

/// Reject a negative or nonfinite numerical tolerance before model calls.
fn nonnegative(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(DesignOptError::InvalidInput(format!(
            "{name} must be finite and nonnegative"
        )));
    }
    Ok(())
}

/// Test first-order stationarity of one constrained design and return the evidence.
///
/// # Inputs and outputs
///
/// The function checks one design of `min f(x)` subject to `c(x) <= 0`, `h(x) = 0`, and the point bounds.
/// It computes the objective gradient and the residual Jacobians at the design, finds the active inequalities
/// and bounds, and solves a linear program (LP) for the steepest first-order descent direction in the
/// linearized feasible cone. It returns the verdict with the derivatives, the activity masks, the direction,
/// and the LP result. Methods that use this check apply it at a physically feasible candidate for convergence.
/// A failed stationarity test changes `Converged` to `Stalled`.
///
/// - `objective`: the original objective. It is called only for the base value (when `check.objective_value` is
///   `None` and not every coordinate is fixed) and for numerical gradient probes.
/// - `point`: one finite design inside `bounds`.
/// - `constraints`: the residual callback with its tolerances. A problem without residual rows uses
///   [`NonlinearConstraints::bound_only`]; the cone then holds only bound restrictions, and the check is the
///   projected-gradient test. The constraint tolerance `t` of the defaults is the smallest residual tolerance, or
///   `DEFAULT_CONSTRAINT_TOLERANCE` without rows. An omitted tolerance takes its row count from the residuals.
/// - `options`: tolerances, radius, and LP controls.
/// - `check`: the threshold scale, the known values, the multiplier estimates, and the derivative controls: the
///   steps, the step mode `use_relative_step_size`, `typical_x`, and the row cap `evaluation_batch_size`, with the
///   meanings of the method option fields of the same names, for example [`SqpOptions::typical_x`]. Without `check.constraint_values`, the function
///   evaluates the residuals once, also when every coordinate is fixed.
///
/// Output: the [`StationarityEvidence`]. No evaluation budget applies, and the function changes no counter;
/// the evidence reports its derivative counts.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`], before any callback, for invalid `options`; a `point` that is not one
///   finite design inside the bounds; a `scale` that is not finite and positive; a nonfinite `objective_value`;
///   invalid steps, `typical_x`, or `evaluation_batch_size`; `constraint_values` whose counts differ from the
///   constraints; and `inequality_multipliers` that are not finite, nonnegative, and one per inequality residual.
///   With an omitted tolerance and no `constraint_values`, the multiplier count is checked after the one residual
///   evaluation.
/// - [`DesignOptError::Evaluation`] for a failing callback, a derivative of the wrong form, or a nonfinite value at
///   the design itself that `constraints.nonfinite_policy` refuses (the default `NonfiniteModelPolicy::Error`
///   refuses every one).
/// - [`DesignOptError::Numerical`] when a derivative is unavailable: the design is rejected, the policy refuses a
///   nonfinite probe value, or the probes of a coordinate give no finite difference quotient. Under
///   `NonfiniteModelPolicy::Reject`, a rejected probe on one side leaves the one-sided difference of the other side.
///
/// # Algorithm
///
/// 1. The threshold is `T = tolerance * scale`, with `tolerance = options.tolerance` or `max(sqrt(t), 1e-6)`.
///    A coordinate is fixed when its bounds are equal. It is active at its lower bound when it is fixed or
///    `x_i - lower_i <= active_set_tolerance * w_i`, with `w_i` the finite positive bound width (else 1) and
///    `active_set_tolerance = options.active_set_tolerance` or `max(t, 1e-8)`. The same holds at the upper bound.
/// 2. If every coordinate is fixed, the only direction is zero. The function returns the stationary evidence
///    without a derivative or an LP: measure 0, threshold `T`, both bound masks all true, the inequality mask all false.
/// 3. It computes `g`, `J_c`, and `J_h` with the analytic providers or with bound-aware central differences.
///    The numerical differences use the steps, the step mode, `typical_x`, and the row cap of `check`.
///    The known objective and residuals are the stencil base values.
/// 4. Inequality i is active when `c_i >= -active_set_tolerance`, or, with multiplier estimates, when
///    `lambda_i * max_j |J_c[i, j]| > T`. A barrier subproblem keeps its design a distance `mu / lambda` inside
///    an active inequality, which can exceed the activity tolerance. Removing that row would let the LP report
///    about that rate as descent.
/// 5. It solves `min g' d` over `d = p - q` with `p, q >= 0`, `J_c[active] d <= 0`, `J_h d = 0`,
///    `sum(p) + sum(q) <= radius`, `p_i = 0` at an active upper bound, and `q_i = 0` at an active lower bound.
///    When every part is blocked, `d = 0` is the only direction, and no LP is solved.
/// 6. The measure is `max(0, -(g' d)) / radius`. The design is stationary when the LP ends `Optimal` and the
///    finite measure is at most the finite threshold `T`.
///
/// The [module docs](self#first-order-check) explain why the check works and what it cannot prove.
pub fn verify_constrained_stationarity(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &StationarityOptions,
    check: &StationarityCheck<'_>,
) -> Result<StationarityEvidence> {
    verify_constrained_stationarity_with(
        objective,
        point,
        bounds,
        constraints,
        options,
        check,
        &mut ConstrainedCallbacks::default(),
    )
}

/// Run [`verify_constrained_stationarity`] with analytic derivative providers.
///
/// Inputs, output, and errors follow [`verify_constrained_stationarity`]. The function uses only
/// `callbacks.gradient` and `callbacks.jacobian`; an analytic provider replaces the numerical derivative and still
/// counts as one evaluation in the evidence. A provider can probe the objective and residual callbacks.
/// A probe value that the nonfinite policy refuses returns `Numerical` to the provider. When the provider returns
/// that error, the check returns it. Every other provider error keeps its kind, also after the provider recovered
/// from a refused probe.
/// Without residual rows the Jacobians are empty, and the function does not call `callbacks.jacobian`.
pub fn verify_constrained_stationarity_with(
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &StationarityOptions,
    check: &StationarityCheck<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<StationarityEvidence> {
    let invalid = |message: &str| Err(DesignOptError::InvalidInput(message.into()));
    options.validate()?;
    if !box_feasible(point, bounds) {
        return invalid("point must be one finite design inside the bounds");
    }
    positive("scale", check.scale)?;
    if check
        .objective_value
        .is_some_and(|value| !value.is_finite())
    {
        return invalid("objective_value must be finite");
    }
    positive("gradient_step", check.gradient_step)?;
    positive("jacobian_step", check.jacobian_step)?;
    check.typical_x.expand(bounds.dimension(), "typical_x")?;
    validate_evaluation_batch_size(check.evaluation_batch_size)?;
    constraints.tolerances.validate()?;
    let rows_known = constraints.rows_known();
    if let Some(values) = check.constraint_values
        && rows_known
        && (values.inequality.len() != constraints.tolerances.inequality.len()
            || values.equality.len() != constraints.tolerances.equality.len())
    {
        return invalid("constraint_values must match the residual counts of the constraints");
    }
    let multipliers_invalid = |count: Option<usize>| {
        check.inequality_multipliers.is_some_and(|lambda| {
            lambda
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
                || count.is_some_and(|count| lambda.len() != count)
        })
    };
    let known_count = if rows_known {
        Some(constraints.tolerances.inequality.len())
    } else {
        check
            .constraint_values
            .map(|values| values.inequality.len())
    };
    let multiplier_message =
        "inequality_multipliers must be finite, nonnegative, and one per inequality residual";
    if multipliers_invalid(known_count) {
        return invalid(multiplier_message);
    }
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget { total: None }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let residuals = match check.constraint_values {
        // A supplied record sizes an omitted tolerance, as the first residual evaluation would.
        Some(values) => calls.constraints.checked_residuals(values.clone())?,
        None => calls
            .constraint_values(point, bounds)?
            .expect("an unlimited ledger admits every residual evaluation"),
    };
    if multipliers_invalid(Some(residuals.inequality.len())) {
        return invalid(multiplier_message);
    }
    let n = bounds.dimension();
    if (0..n).all(|j| bounds.lower()[j] == bounds.upper()[j]) {
        let (base_threshold, _) = check_tolerances(options, &calls.constraints.tolerances);
        return Ok(fixed_design_evidence(
            residuals.inequality.len(),
            n,
            base_threshold * check.scale,
        ));
    }
    let objective_value = match check.objective_value {
        Some(value) => value,
        None => calls
            .objective_value(point, bounds)?
            .expect("an unlimited ledger admits every objective evaluation"),
    };
    let value = ModelPoint {
        point: point.to_owned(),
        objective: objective_value,
        residuals,
    };
    let multipliers = check.inequality_multipliers.map(|lambda| lambda.to_owned());
    // A refused nonfinite probe value, like a rejected one, leaves the derivative unavailable. During the sweep the
    // refusal itself returns `Numerical`, so only that error changes kind. An error that a callback or a provider
    // returns keeps its kind, also after a provider recovered from a refused probe.
    calls.constraints.probing_derivatives = true;
    let evidence = stationarity_evidence(
        &mut calls,
        &value,
        bounds,
        options,
        CheckDerivativeControls {
            gradient_step: check.gradient_step,
            jacobian_step: check.jacobian_step,
            use_relative_step_size: check.use_relative_step_size,
            typical_x: &check.typical_x,
            evaluation_batch_size: check.evaluation_batch_size,
        },
        callbacks,
        multipliers.as_ref(),
        None,
        check.scale,
    );
    calls.constraints.probing_derivatives = false;
    evidence?.ok_or_else(|| {
        DesignOptError::Numerical(
            "stationarity derivatives are unavailable: the design or a derivative probe was rejected or not finite"
                .into(),
        )
    })
}

/// Run the final feasible-direction check of a solver at its final observation `value`.
///
/// Inputs are the final observation `value`, the start observation `initial` and its optional
/// gradient, the check controls and options, the providers, the barrier multipliers, and optional
/// known derivatives with the design where they were taken. The output is the evidence of the check, or None when
/// derivative evidence or the start-gradient scale is unavailable (budget denial or a rejected probe).
///
/// Known derivatives replace the final derivative sweep when their design equals the final design
/// bit for bit. The caller passes only derivatives of the same central stencil and steps, so a
/// deterministic model gives the same values without new model rows. The evidence then reports zero
/// derivative evaluations.
///
/// The threshold is `tolerance * scale` with `scale = max(1, projected start-gradient norm)`.
/// With every coordinate fixed, the only direction is zero: the check needs no evaluation, the projected
/// start gradient is zero, and the scale is exactly one. The evidence then reports the threshold `tolerance`.
/// Without multipliers, a start gradient, and an evaluation budget, the LP runs first. The scale
/// is at least one, so a measure within the unscaled threshold passes for every start gradient.
/// The start gradient is then not estimated, and the reported threshold is the unscaled one.
/// When the unscaled test fails, the start gradient is estimated, and the evidence reports the scaled
/// threshold and its verdict. The activity of the inequalities does not depend on the threshold without
/// multipliers, so this order gives the same evidence as a scaled check.
/// With a budget, the start sweep stays first, so the order of denied work does not change.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep initial/current observations, derivative controls, bounds, and activation multipliers explicit in the verification LP."
)]
fn feasible_direction_stationarity(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    initial: &ModelPoint,
    initial_gradient: Option<&Array1<f64>>,
    bounds: &PointBounds,
    check: &FinalCheck<'_>,
    stationarity: &StationarityOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    multipliers: Option<&Array1<f64>>,
    known: Option<(&Array1<f64>, &ModelDerivatives)>,
) -> Result<Option<StationarityEvidence>> {
    let all_fixed = (0..bounds.dimension()).all(|j| bounds.lower()[j] == bounds.upper()[j]);
    let defer_scale = all_fixed
        || (initial_gradient.is_none() && multipliers.is_none() && check.max_evaluations.is_none());
    let controls = check.derivatives;
    let scale = if defer_scale {
        1.0
    } else {
        let Some(scale) = start_gradient_scale(
            calls,
            initial,
            initial_gradient,
            bounds,
            &controls,
            callbacks,
        )?
        else {
            return Ok(None);
        };
        scale
    };
    // After a zero step the final design is the design of the last sweep, which is then reused.
    let known = known
        .filter(|(point, _)| same_design(point.view(), value.point.view()))
        .map(|(_, derivatives)| derivatives);
    let Some(mut evidence) = stationarity_evidence(
        calls,
        value,
        bounds,
        stationarity,
        controls,
        callbacks,
        multipliers,
        known,
        scale,
    )?
    else {
        return Ok(None);
    };
    // A fixed design or a blocked direction set is always stationary, so only a failed LP test reaches the scale.
    if defer_scale && !evidence.stationary {
        // The unscaled test failed, so the scale decides. The start gradient is estimated now.
        let Some(scale) = start_gradient_scale(calls, initial, None, bounds, &controls, callbacks)?
        else {
            return Ok(None);
        };
        evidence.threshold *= scale;
        let optimal = evidence
            .linear_program
            .as_ref()
            .is_some_and(|program| program.status == OptimizationStatus::Optimal);
        evidence.stationary = optimal
            && evidence.threshold.is_finite()
            && evidence
                .measure
                .is_some_and(|measure| measure.is_finite() && measure <= evidence.threshold);
    }
    Ok(Some(evidence))
}

/// Return the base descent threshold and the activity tolerance of a check from the residual tolerances.
///
/// Inputs are the check options and the residual tolerances of the constraints. The constraint tolerance `t` is the
/// smallest residual tolerance, or `DEFAULT_CONSTRAINT_TOLERANCE` without residual rows, because the absence of rows
/// must not tighten the descent test by a factor of 1000. Output is
/// `(options.tolerance or max(sqrt(t), 1e-6), options.active_set_tolerance or max(t, 1e-8))`.
fn check_tolerances(
    options: &StationarityOptions,
    tolerances: &ConstraintTolerances,
) -> (f64, f64) {
    let tolerance = tolerances
        .inequality
        .iter()
        .chain(&tolerances.equality)
        .copied()
        .fold(f64::INFINITY, f64::min);
    let tolerance = if tolerance.is_finite() {
        tolerance
    } else {
        DEFAULT_CONSTRAINT_TOLERANCE
    };
    (
        options.tolerance.unwrap_or(tolerance.sqrt().max(1e-6)),
        options.active_set_tolerance.unwrap_or(tolerance.max(1e-8)),
    )
}

/// Return the evidence of a design whose coordinates are all fixed.
///
/// With every bound pair equal, the only direction is zero, so the design is stationary without a derivative or
/// an LP. No inequality is examined. Inputs are the inequality count, the dimension, and the threshold to report.
/// Output has measure 0, a zero direction, no linearization, no LP, both bound masks all true, the inequality mask
/// all false, and zero derivative counts.
fn fixed_design_evidence(
    inequalities: usize,
    dimension: usize,
    threshold: f64,
) -> StationarityEvidence {
    StationarityEvidence {
        stationary: true,
        measure: Some(0.0),
        threshold,
        direction: Array1::zeros(dimension),
        directional_derivative: Some(0.0),
        linearization: None,
        active_inequalities: Array1::from_elem(inequalities, false),
        active_lower_bounds: Array1::from_elem(dimension, true),
        active_upper_bounds: Array1::from_elem(dimension, true),
        linear_program: None,
        gradient_evaluations: 0,
        jacobian_evaluations: 0,
    }
}

/// Measure first-order descent in the linearized feasible cone over a one-norm ball, and return the evidence.
///
/// This is the private core of [`verify_constrained_stationarity`] and of the final check of the solvers.
/// Inputs are the observation `value` (design, objective, residuals), the bounds, the check options, the derivative
/// controls, the providers, optional barrier multipliers, optional derivatives already known at `value.point`, and
/// the positive threshold scale. Output is the evidence, or None when a derivative is unavailable: a budget denial,
/// or a rejected or nonfinite probe. The core does not validate its inputs.
///
/// Steps: the threshold is `tolerance * scale`. A coordinate is fixed when its bounds are equal, and active at its
/// lower bound when it is fixed or `x - lower <= active_set_tolerance * w`, with `w` the finite positive bound width
/// or one; the same holds at the upper bound. With every coordinate fixed, the fixed-design evidence returns at once.
/// Otherwise the core takes the known derivatives or computes one central-difference or analytic sweep. Without
/// residual rows that sweep does not call the Jacobian provider, so `jacobian_evaluations` is zero. Inequality
/// `i` is active when its finite residual is at least `-active_set_tolerance`, or when `lambda[i] * max_j |J[i, j]|`
/// exceeds the threshold. Then it solves
///
/// ```text
/// minimize    g' d  over d = p - q, p, q >= 0
/// subject to  J_active d <= 0,  J_equality d = 0,  sum(p) + sum(q) <= radius,
///             p_j = 0 at an active upper bound,  q_j = 0 at an active lower bound.
/// ```
///
/// The split is the LP form of `||d||_1 <= radius`. When every part is blocked, `d = 0` is the only direction:
/// the evidence is stationary with measure 0 and no LP. Otherwise `measure = max(0, -(g' d)) / radius`, and the
/// design is stationary when the LP ends `Optimal` and the measure is at most the threshold.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the observation, the check options, the derivative controls, the multipliers, and the scale explicit in the verification LP."
)]
fn stationarity_evidence(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    policy: &StationarityOptions,
    controls: CheckDerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    multipliers: Option<&Array1<f64>>,
    known: Option<&ModelDerivatives>,
    scale: f64,
) -> Result<Option<StationarityEvidence>> {
    let n = bounds.dimension();
    let (base_threshold, activity) = check_tolerances(policy, &calls.constraints.tolerances);
    let threshold = base_threshold * scale;
    if (0..n).all(|j| bounds.lower()[j] == bounds.upper()[j]) {
        return Ok(Some(fixed_design_evidence(
            value.residuals.inequality.len(),
            n,
            threshold,
        )));
    }
    let mut active_lower = Array1::from_elem(n, false);
    let mut active_upper = Array1::from_elem(n, false);
    for j in 0..n {
        let (lower, upper) = (bounds.lower()[j], bounds.upper()[j]);
        let width = upper - lower;
        let width = if width.is_finite() && width > 0.0 {
            width
        } else {
            1.0
        };
        let fixed = lower == upper;
        active_lower[j] = fixed || value.point[j] - lower <= activity * width;
        active_upper[j] = fixed || upper - value.point[j] <= activity * width;
    }
    let residual_rows = value.residuals.inequality.len() + value.residuals.equality.len();
    // The full sweep also probes inactive rows. A rejected or nonfinite probe there makes the
    // derivative evidence unavailable, which the check reports instead of a stationarity verdict.
    let swept;
    let derivatives = match known {
        Some(derivatives) => derivatives,
        None => {
            // Without residual rows the Jacobians are empty, so the sweep does not call the Jacobian provider.
            // The evidence then truthfully reports no Jacobian evaluation.
            let provider = callbacks.jacobian.take_if(|_| residual_rows == 0);
            let gradient_step = CoordinateControl::Scalar(controls.gradient_step);
            let jacobian_step = CoordinateControl::Scalar(controls.jacobian_step);
            let sweep = model_derivatives_with(
                calls,
                value,
                bounds,
                &controls.sweep(&gradient_step, None, false),
                &controls.sweep(&jacobian_step, None, false),
                DifferenceScheme::Central,
                callbacks,
            );
            if provider.is_some() {
                callbacks.jacobian = provider;
            }
            let Some(derivatives) = sweep? else {
                return Ok(None);
            };
            swept = derivatives;
            &swept
        }
    };
    let gradient_evaluations = usize::from(known.is_none());
    let jacobian_evaluations = usize::from(known.is_none() && residual_rows > 0);
    let active_inequalities = Array1::from_iter(value.residuals.inequality.iter().enumerate().map(
        |(i, &c)| {
            let weighted = multipliers
                .map(|lambda| {
                    lambda[i]
                        * derivatives
                            .inequality
                            .row(i)
                            .iter()
                            .fold(0.0_f64, |a, v| a.max(v.abs()))
                })
                .unwrap_or(0.0);
            c.is_finite() && (c >= -activity || weighted > threshold)
        },
    ));
    let linearization = linearization_record(&value.point, derivatives);
    // Sign restrictions only at active bounds: no positive part at an active upper bound and no negative
    // part at an active lower bound. A fixed coordinate has neither, so its direction entry is zero.
    let mut columns = Vec::new();
    for j in 0..n {
        if !active_upper[j] {
            columns.push((j, 1.0));
        }
        if !active_lower[j] {
            columns.push((j, -1.0));
        }
    }
    if columns.is_empty() {
        return Ok(Some(StationarityEvidence {
            stationary: true,
            measure: Some(0.0),
            threshold,
            direction: Array1::zeros(n),
            directional_derivative: Some(0.0),
            linearization: Some(linearization),
            active_inequalities,
            active_lower_bounds: active_lower,
            active_upper_bounds: active_upper,
            linear_program: None,
            gradient_evaluations,
            jacobian_evaluations,
        }));
    }
    let active: Vec<usize> = (0..active_inequalities.len())
        .filter(|&i| active_inequalities[i])
        .collect();
    let k = columns.len();
    let mut matrix = Array2::ones((active.len() + 1, k));
    for (i, &row) in active.iter().enumerate() {
        for (column, &(j, sign)) in columns.iter().enumerate() {
            matrix[(i, column)] = sign * derivatives.inequality[(row, j)];
        }
    }
    let mut rhs = Array1::zeros(active.len() + 1);
    rhs[active.len()] = policy.radius;
    let equality = Array2::from_shape_fn((value.residuals.equality.len(), k), |(i, column)| {
        columns[column].1 * derivatives.equality[(i, columns[column].0)]
    });
    let linear = Array1::from_iter(
        columns
            .iter()
            .map(|&(j, sign)| sign * derivatives.objective[j]),
    );
    let mut program = LinearProgram::new(
        linear,
        ProgramBounds::new(Array1::zeros(k), Array1::from_elem(k, policy.radius))?,
    )?;
    program.constraints = LinearConstraints::new(
        matrix,
        rhs,
        equality,
        Array1::zeros(value.residuals.equality.len()),
    )?;
    let result = crate::programming::stationarity_simplex(&program, &policy.simplex_options)?;
    let slope = result.objective_value.filter(|v| v.is_finite());
    let measure = slope.map(|v| (-v).max(0.0) / policy.radius);
    let stationary = result.status == OptimizationStatus::Optimal
        && threshold.is_finite()
        && measure.is_some_and(|measure| measure.is_finite() && measure <= threshold);
    // d = p - q: each column holds one allowed part of one coordinate.
    let mut direction = Array1::zeros(n);
    for (column, &(j, sign)) in columns.iter().enumerate() {
        direction[j] += sign * result.point[column];
    }
    Ok(Some(StationarityEvidence {
        stationary,
        measure,
        threshold,
        direction,
        directional_derivative: slope,
        linearization: Some(linearization),
        active_inequalities,
        active_lower_bounds: active_lower,
        active_upper_bounds: active_upper,
        linear_program: Some(result),
        gradient_evaluations,
        jacobian_evaluations,
    }))
}

/// Return `max(1, projected start-gradient norm)`, the scale of the stationarity threshold.
///
/// A supplied start gradient is used directly. Otherwise the gradient at `initial` is estimated
/// with the analytic provider, or with the nominal central stencil and the step, step mode,
/// `typical_x`, and row cap of `controls`. Return None for budget exhaustion.
fn start_gradient_scale(
    calls: &mut ModelCalls<'_, '_>,
    initial: &ModelPoint,
    initial_gradient: Option<&Array1<f64>>,
    bounds: &PointBounds,
    controls: &CheckDerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<f64>> {
    let estimated;
    let gradient = if let Some(g) = initial_gradient {
        g
    } else {
        let step = CoordinateControl::Scalar(controls.gradient_step);
        let Some(g) = objective_gradient_at(
            calls,
            initial,
            bounds,
            &step,
            controls.typical_x,
            controls.use_relative_step_size,
            controls.evaluation_batch_size,
            callbacks,
        )?
        else {
            return Ok(None);
        };
        estimated = g;
        &estimated
    };
    Ok(Some(
        projected_gradient_norm(&initial.point, gradient, bounds).max(1.0),
    ))
}

/// Estimate only the objective gradient, reusing its known center and selected provider.
///
/// The numerical gradient uses the nominal central stencil with `step`, `typical_x`, the step mode,
/// and the row cap of one counted batch. It keeps no finite-difference record.
#[allow(clippy::too_many_arguments)]
fn objective_gradient_at(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    step: &CoordinateControl,
    typical_x: &CoordinateControl,
    use_relative_step_size: bool,
    evaluation_batch_size: Option<usize>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<Array1<f64>>> {
    if let Some(provider) = callbacks.gradient.as_deref_mut() {
        *calls.counts.analytic_gradient.get_or_insert(0) += 1;
        let result = scalar_callback(calls, bounds, ScalarContext::Objective, |scalar| {
            provider.evaluate_with_objective(scalar, value.point.view())
        })?;
        if let Some(g) = &result
            && (g.len() != value.point.len() || g.iter().any(|v| !v.is_finite()))
        {
            return Err(DesignOptError::Evaluation(
                "Objective gradient must be finite and design-sized".into(),
            ));
        }
        if result.is_some() {
            calls.counts.gradient += 1;
        }
        return Ok(result);
    }
    let base = Array1::from_vec(vec![value.objective]);
    let controls = DerivativeControls {
        step,
        typical_x,
        use_relative_step_size,
        relative_points: None,
        evaluation_batch_size,
        retain_record: false,
    };
    // This gradient scales convergence thresholds, so it keeps the central stencil.
    let result = numeric_rows(
        &value.point,
        &base,
        bounds,
        &controls,
        DifferenceScheme::Central,
        |points| {
            calls
                .objective_batch(points)
                .map(|v| v.map(|f| f.insert_axis(ndarray::Axis(1))))
        },
    )?;
    if result.is_some() {
        calls.counts.gradient += 1;
    }
    Ok(result.map(|matrix| matrix.value.row(0).to_owned()))
}

/// Return the derivatives of the last iteration for the final check, when they use its stencil.
///
/// Inputs: the stencil scheme and the general offsets of the gradient and Jacobian sweeps, and the
/// last `(design, derivatives)` pair of an SLP or SQP run. Output: the pair when the iterations use
/// the nominal central stencil (central differences and no general offsets), which is the stencil
/// of the final feasible-direction check with the same steps, step mode, and `typical_x`;
/// otherwise None, so the check sweeps its own derivatives.
fn known_derivatives<'a>(
    scheme: DifferenceScheme,
    gradient_relative_points: Option<&Array1<f64>>,
    jacobian_relative_points: Option<&Array1<f64>>,
    last: Option<&'a (Array1<f64>, ModelDerivatives)>,
) -> Option<(&'a Array1<f64>, &'a ModelDerivatives)> {
    last.filter(|_| {
        scheme == DifferenceScheme::Central
            && gradient_relative_points.is_none()
            && jacobian_relative_points.is_none()
    })
    .map(|(point, derivatives)| (point, derivatives))
}

/// Qualify an objective-change stop with original feasibility and the feasible-direction LP.
///
/// `known` holds the derivatives of the last iteration with the design where they were taken. SLP
/// and SQP pass them when their iterations use the nominal central stencil of the final check (no
/// general offsets), so a run that ends on an unchanged design does not sweep the same derivatives again.
///
/// Output is the evidence of a completed check, or None when the check did not run (no `Converged`
/// claim, an infeasible design, or `stationarity: None`) or did not complete. A failed check changes
/// `Converged` to `Stalled`; an incomplete check changes it to `MaxEvaluations` or `NumericalError`.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep accepted observations, derivative controls, multipliers, and the nominal stop decision visible during qualification."
)]
fn qualify_stop(
    calls: &mut ModelCalls<'_, '_>,
    initial: Option<&ModelPoint>,
    current: Option<&ModelPoint>,
    initial_gradient: Option<&Array1<f64>>,
    bounds: &PointBounds,
    check: &FinalCheck<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    status: &mut OptimizationStatus,
    multipliers: Option<&Array1<f64>>,
    known: Option<(&Array1<f64>, &ModelDerivatives)>,
) -> Result<Option<StationarityEvidence>> {
    if *status != OptimizationStatus::Converged {
        return Ok(None);
    }
    let Some(value) = current else {
        *status = OptimizationStatus::MaxEvaluations;
        return Ok(None);
    };
    if value.rejected() || !value.residuals.feasible(&calls.constraints.tolerances)? {
        *status = OptimizationStatus::Infeasible;
        return Ok(None);
    }
    let Some(stationarity) = check.stationarity else {
        return Ok(None);
    };
    let Some(initial) = initial else {
        *status = OptimizationStatus::MaxEvaluations;
        return Ok(None);
    };
    match feasible_direction_stationarity(
        calls,
        value,
        initial,
        initial_gradient,
        bounds,
        check,
        stationarity,
        callbacks,
        multipliers,
        known,
    )? {
        Some(evidence) => {
            if evidence.linear_program.is_some()
                && (!evidence.threshold.is_finite()
                    || evidence.measure.is_some_and(|m| !m.is_finite()))
            {
                *status = OptimizationStatus::NumericalError;
            } else if !evidence.stationary {
                *status = OptimizationStatus::Stalled;
            }
            Ok(Some(evidence))
        }
        None => {
            *status = if calls.budget_exhausted {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            Ok(None)
        }
    }
}

/// Qualify accepted evidence. Unlimited runs query residuals for a verdict without replacing the accepted witness.
#[allow(clippy::too_many_arguments)]
fn finish(
    calls: &mut ModelCalls<'_, '_>,
    point: Array1<f64>,
    last: Option<&ModelPoint>,
    bounds: &PointBounds,
    mut status: OptimizationStatus,
    mut norm: Option<f64>,
    mut comp: Option<f64>,
    inequality: Array1<f64>,
    equality: Array1<f64>,
    n_iterations: usize,
    history: VecDeque<ConstrainedIteration>,
    start: Instant,
) -> Result<ConstrainedOptimizationResult> {
    let final_value = last.cloned();
    let mut checked = final_value.is_some();
    let retained_feasible = if let Some(value) = &final_value {
        Some(
            box_feasible(point.view(), bounds)
                && value.residuals.feasible(&calls.constraints.tolerances)?,
        )
    } else {
        None
    };
    let mut evidence = retained_feasible.map_or(
        QualificationEvidence::BudgetDenied,
        QualificationEvidence::Known,
    );
    // The raw excess of the evidence that decides the verdict: the witness, and the fresh query.
    let mut violation = final_value
        .as_ref()
        .map(|value| value.residuals.violation());
    // Publication requires both retained and fresh feasibility. The accepted residual witness stays intact.
    if calls.ledger.remaining().is_none() && final_value.is_some() {
        let fresh = calls.constraint_values(point.view(), bounds)?;
        if let Some(residuals) = fresh {
            let fresh_feasible = box_feasible(point.view(), bounds)
                && residuals.feasible(&calls.constraints.tolerances)?;
            let feasible = retained_feasible == Some(true) && fresh_feasible;
            evidence = QualificationEvidence::Known(feasible);
            violation = violation.map(|witness| witness.max(residuals.violation()));
            if !feasible {
                norm = None;
                comp = None;
            }
        } else {
            checked = false;
            evidence = QualificationEvidence::BudgetDenied;
        }
    }
    let witness = last
        .map(|value| {
            ObservationWitness::new(
                point.clone(),
                Some(value.objective),
                box_feasible(point.view(), bounds)
                    && value
                        .residuals
                        .feasible(&calls.constraints.tolerances)
                        .unwrap_or(false),
                Some(value.residuals.violation()),
            )
        })
        .transpose()?;
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        calls.budget_exhausted,
    );
    status = qualified.status;
    let converged = qualified.success;
    let message = match status {
        OptimizationStatus::Converged => {
            "The stopping rule, physical feasibility, and the selected optimality checks passed. These local checks do not prove a minimum."
        }
        OptimizationStatus::MaxEvaluations => {
            "A hard callback budget stopped the method. No convergence certificate was produced."
        }
        OptimizationStatus::Stopped => {
            "The progress callback requested termination. No convergence certificate was produced."
        }
        OptimizationStatus::NumericalError => {
            "Numerical arithmetic or derivative evidence was invalid. No convergence certificate was produced."
        }
        OptimizationStatus::NoFeasibleStep => {
            "No accepted local step was found. This does not prove physical infeasibility."
        }
        OptimizationStatus::NoRepresentableProgress => {
            "Floating-point arithmetic could not represent a required bounded move or reciprocal pole. No convergence certificate was produced."
        }
        OptimizationStatus::Stalled => {
            "Progress or model consistency failed before all physical first-order checks passed."
        }
        OptimizationStatus::Infeasible => {
            "The retained physical evidence includes an infeasible observation of the selected design."
        }
        _ => {
            "The outer iteration limit was reached. Physical feasibility and convergence remain separate result signals."
        }
    };
    Ok(ConstrainedOptimizationResult {
        initial_objective_value: None,
        stationarity_threshold: None,
        curvature_modification_count: 0,
        maximum_curvature_shift: 0.0,
        subproblem_failure: None,
        mma_subproblem_failure: None,
        budget_exhausted: calls.budget_exhausted,
        point,
        objective_value: final_value.as_ref().map(|v| v.objective),
        final_constraints: final_value.map(|v| v.residuals),
        status,
        solver_status: qualified.solver_status,
        observation_witness: witness,
        success: converged,
        feasible: qualified.feasible,
        // The value describes the evidence of the verdict, so it is unavailable with the verdict.
        constraint_violation: violation.filter(|_| qualified.feasible.is_some()),
        final_checked: checked,
        converged,
        message: message.into(),
        n_iterations,
        counts: calls.counts,
        rejected_evaluations: calls.rejected,
        finite_view_clips: calls.clips,
        stationarity: norm,
        stationarity_evidence: None,
        kkt: None,
        barrier_kkt: None,
        filter_sqp_kkt: None,
        filter_entries: Vec::new(),
        restoration_count: 0,
        radius: None,
        reduction_ratio: None,
        complementarity: comp,
        inequality_multipliers: inequality,
        equality_multipliers: equality,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}

/// Minimize an original objective through exterior-penalty or barrier subproblems.
///
/// # Inputs and outputs
///
/// Supply one finite initial design inside `bounds`, stateful objective and residual callbacks, and controls.
/// A raw nonfinite objective or residual is an error, unless `NonlinearConstraints::with_rejection` selects rejection.
/// A gradient-based inner solver of a barrier needs strictly negative finite active inequalities at the
/// initial design, because its merit has no slope outside the barrier domain. Without such a start, the method
/// returns `NoFeasibleStep` before any solve. A direct inner solver, including the default differential
/// evolution, has no such need. It can reach the interior from a start outside it.
/// Return original objective and physical residuals, independent first-order evidence, counts, and optional history.
/// Finite budgets reuse accepted evidence. Unlimited runs refresh residuals without re-querying the objective.
///
/// # Algorithm and limits
///
/// Solve each transformed objective with the selected inner solver, then reduce its penalty divisor.
/// Exterior multipliers are `P'(c)/factor` and `P_e'(h)/factor`.
/// Barrier multipliers are `factor*B'(c)`; equality multipliers remain `P_e'(h)/factor`.
/// The default equality penalty is `P_e(h) = h^2`, so the default multiplier is `2*h/factor`.
/// `PenaltyOptions::equality_penalty_function` supplies another `P_e` for both modes.
/// `penalty_barrier` adds no Lagrange multiplier terms and no merit weights to its subproblems.
/// This omission is deliberate: the augmented Lagrangian method covers multiplier terms.
/// Verify physical feasibility and final feasible-direction stationarity before success.
/// Barrier continuation also requires its duality gap to pass.
/// Finite inner clipping is a search view, never a physical acceptance or convergence test.
/// Poor scaling, nonsmoothness, and stiff penalties can prevent convergence. No global optimum is certified.
pub fn penalty_barrier(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &PenaltyOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    penalty_barrier_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [`penalty_barrier`] with analytic providers and policy hooks.
///
/// Inputs and outputs follow [`penalty_barrier`]. Callback probes share the physical bounds and the
/// hard budget, and the solver checks every provider result independently.
#[allow(clippy::too_many_arguments)]
pub fn penalty_barrier_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &PenaltyOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    options.validate()?;
    let start = Instant::now();
    let controls = &options.common;
    validate_problem(initial_point, bounds, constraints)?;
    let inner_solver = options.inner_solver.clone().unwrap_or_default();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: controls.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut point = initial_point.to_owned();
    let mut current = calls.evaluate(&point)?.complete();
    let initial = current.clone();
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut status = OptimizationStatus::MaxIterations;
    let mut factor = options.initial_penalty_factor;
    let mut previous = f64::INFINITY;
    let mut lambda = Array1::zeros(calls.constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(calls.constraints.tolerances.equality.len());
    let barrier = options.mode != PenaltyMode::Exterior;
    let transform = if barrier {
        options.barrier_function.as_ref()
    } else {
        options.penalty_function.as_ref()
    };
    // A gradient inner solver has no slope at a clipped merit, so it cannot leave a start outside the
    // barrier domain. A direct inner solver or a custom optimizer ranks designs and can reach the interior.
    let gradient_inner_solver = callbacks.inner_optimizer.is_none()
        && matches!(
            inner_solver,
            ConstrainedInnerSolver::QuasiNewton(_) | ConstrainedInnerSolver::LimitedMemoryBfgs(_)
        );
    if barrier
        && gradient_inner_solver
        && current
            .as_ref()
            .is_some_and(|v| v.rejected() || v.residuals.inequality.iter().any(|&c| c >= 0.0))
    {
        status = OptimizationStatus::NoFeasibleStep;
    } else {
        for iteration in 1..=controls.max_iterations {
            if current.is_none() {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            let merit = Merit::Penalty {
                factor,
                mode: options.mode,
                transform,
                equality_transform: options.equality_penalty_function.as_ref(),
            };
            let Some((inner, known)) = inner_solve(
                &mut calls,
                current.as_ref().expect("complete accepted endpoint"),
                bounds,
                &inner_solver,
                &merit,
                controls.difference_scheme,
                callbacks,
                options.reuse_observations,
            )?
            else {
                status = if calls.budget_exhausted {
                    OptimizationStatus::MaxEvaluations
                } else {
                    OptimizationStatus::NumericalError
                };
                break;
            };
            let candidate = inner.point().clone();
            let Some(value) = endpoint_observation(&mut calls, &candidate, known)? else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            if value.rejected() {
                status = OptimizationStatus::NoFeasibleStep;
                break;
            }
            lambda = inequality_transform_derivative(
                &value.residuals.inequality,
                options.mode,
                transform,
            )?;
            lambda *= if barrier { factor } else { 1.0 / factor };
            mu = match options.equality_penalty_function.as_ref() {
                None => &value.residuals.equality * (2.0 / factor),
                Some(callback) => {
                    equality_transform_derivative(&value.residuals.equality, callback)? / factor
                }
            };
            let gap = if barrier {
                Some(if value.residuals.inequality.iter().any(|&c| c >= 0.0) {
                    f64::INFINITY
                } else {
                    lambda
                        .iter()
                        .zip(&value.residuals.inequality)
                        .filter(|(_, c)| c.is_finite())
                        .map(|(l, c)| l * (-c))
                        .sum()
                })
            } else {
                None
            };
            let criterion = objective_change_within_tolerance(
                previous,
                value.objective,
                options.objective_tolerance,
                options.objective_relative_tolerance,
            )? && value.residuals.feasible(&calls.constraints.tolerances)?
                && gap.is_none_or(|g| g <= options.duality_gap_tolerance);
            let inner_status = inner.status();
            let record = ConstrainedIteration {
                diagnostics: None,
                gradient_record: None,
                constraint_jacobian_record: None,
                hessian_record: None,
                iteration,
                point: candidate.clone(),
                objective_value: value.objective,
                constraints: value.residuals.clone(),
                constraint_violation: value.residuals.violation(),
                stationarity: None,
                stationarity_threshold: None,
                complementarity: complementarity(&value.residuals, &lambda),
                inequality_multipliers: lambda.clone(),
                equality_multipliers: mu.clone(),
                penalty_parameter: factor,
                duality_gap: gap,
                slp: None,
                sqp: None,
                augmented_lagrangian: None,
                linearization: None,
                inner_result: options.retain_inner_results.then_some(inner),
                program_result: None,
                feasible_directions: None,
                gradient_projection: None,
                approximation_result: None,
                moving_asymptotes: None,
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            previous = value.objective;
            // The inner solve started at the accepted design, which the custom stop rule receives.
            let starting_point = std::mem::replace(&mut point, candidate);
            let starting = current
                .replace(value)
                .expect("an accepted endpoint precedes each inner solve");
            n_iterations = iteration;
            let stopped = progress.as_mut().is_some_and(|p| p(&record));
            if keeps_records(controls) {
                crate::results::retain_record(
                    &mut history,
                    record,
                    controls.history_stride,
                    controls.history_limit,
                    |r| r.iteration,
                );
            }
            if stopped || inner_status == OptimizationStatus::Stopped {
                status = OptimizationStatus::Stopped;
                break;
            }
            if inner_status == OptimizationStatus::NumericalError {
                status = OptimizationStatus::NumericalError;
                break;
            }
            let requested = if let Some(rule) = callbacks.convergence.as_deref_mut() {
                rule(&ConvergenceState {
                    iteration,
                    point: point.view(),
                    starting_point: starting_point.view(),
                    objective_value: previous,
                    starting_objective_value: starting.objective,
                    tolerance: callbacks
                        .convergence_tolerance
                        .unwrap_or(options.objective_tolerance),
                    constraints: Some(&current.as_ref().expect("completed endpoint").residuals),
                })
            } else {
                criterion
            };
            if requested && (!barrier || gap.is_some_and(|g| g <= options.duality_gap_tolerance)) {
                status = OptimizationStatus::Converged;
                break;
            }
            if iteration < controls.max_iterations {
                factor = if let Some(update) = callbacks.penalty_update.as_deref_mut() {
                    update(options.initial_penalty_factor, factor, iteration)?
                } else {
                    factor * options.factor_reduction
                };
                positive("updated penalty factor", factor)?;
            }
        }
    }
    let evidence = qualify_stop(
        &mut calls,
        initial.as_ref(),
        current.as_ref(),
        None,
        bounds,
        &options.final_check(),
        callbacks,
        &mut status,
        barrier.then_some(&lambda),
        None,
    )?;
    let comp = current
        .as_ref()
        .and_then(|v| complementarity(&v.residuals, &lambda));
    let mut result = finish(
        &mut calls,
        point,
        current.as_ref(),
        bounds,
        status,
        evidence.as_ref().and_then(|evidence| evidence.measure),
        comp,
        lambda,
        mu,
        n_iterations,
        history,
        start,
    )?;
    result.initial_objective_value = initial.as_ref().map(|v| v.objective);
    result.stationarity_threshold = evidence.as_ref().map(|evidence| evidence.threshold);
    result.stationarity_evidence = evidence;
    Ok(result)
}
/// Minimize an original objective through augmented-Lagrangian subproblems.
///
/// # Inputs and outputs
///
/// Supply a finite initial design inside point bounds, original scalar and residual callbacks, and controls.
/// A raw nonfinite objective or residual is an error, unless `NonlinearConstraints::with_rejection` selects rejection.
/// Return original values, fresh physical checks, physical multipliers, callback counts, and optional outer records.
/// A nonconverged inner solve can advance the method but cannot replace physical first-order checks.
///
/// # Algorithm and limits
///
/// Minimize `f + mu*h + p*||h||^2/2 + (||max(0,lambda+p*c)||^2-||lambda||^2)/(2*p)`.
/// Update `lambda=max(0,lambda+p*c)` and `mu=mu+p*h` after each bounded inner solve.
/// Grow `p` only when feasibility and inactive-multiplier progress fail the required reduction.
/// Require physical feasibility, complementary slackness, and projected Lagrangian stationarity for success.
/// These Karush-Kuhn-Tucker checks provide local first-order evidence. They do not prove a minimum or infeasibility.
pub fn augmented_lagrangian(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &AugmentedLagrangianOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    augmented_lagrangian_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [`augmented_lagrangian`] with analytic providers and policy hooks.
///
/// Inputs and outputs follow [`augmented_lagrangian`]. Callback probes share the physical bounds and
/// the hard budget, and the solver checks every provider result independently.
#[allow(clippy::too_many_arguments)]
pub fn augmented_lagrangian_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &AugmentedLagrangianOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    augmented_lagrangian_impl(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        callbacks,
        progress,
        false,
    )
}

/// Execute multiplier updates, optionally allowing an unconstrained reciprocal coefficient subproblem.
#[allow(clippy::too_many_arguments)]
fn augmented_lagrangian_impl(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &AugmentedLagrangianOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
    allow_empty: bool,
) -> Result<ConstrainedOptimizationResult> {
    let start = Instant::now();
    let controls = &options.common;
    options.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, allow_empty)?;
    let inner_solver = options
        .inner_solver
        .clone()
        .unwrap_or_else(ConstrainedInnerSolver::augmented_lagrangian_default);
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: controls.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut point = initial_point.to_owned();
    let mut current = calls.evaluate(&point)?.complete();
    let initial = current.clone();
    let mut lambda = Array1::zeros(calls.constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(calls.constraints.tolerances.equality.len());
    let mut status = OptimizationStatus::MaxIterations;
    let mut penalty = options.initial_penalty;
    let mut previous_progress = f64::INFINITY;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut norm = None;
    let mut comp = None;
    let mut threshold = options.stationarity_tolerance;
    if controls.max_iterations > 0
        && let Some(initial) = &initial
    {
        // The augmented-Lagrangian threshold keeps the relative step with a typical magnitude of one.
        let step = CoordinateControl::Scalar(controls.gradient_step);
        let one = CoordinateControl::Scalar(1.0);
        if let Some(g) = objective_gradient_at(
            &mut calls, initial, bounds, &step, &one, true, None, callbacks,
        )? {
            threshold *= projected_gradient_norm(&initial.point, &g, bounds).max(1.0);
        } else {
            status = OptimizationStatus::MaxEvaluations;
        }
    }
    for iteration in 1..=controls.max_iterations {
        if calls.budget_exhausted || current.is_none() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let merit = Merit::Augmented {
            penalty,
            inequality: &lambda,
            equality: &mu,
        };
        let Some((inner, known)) = inner_solve(
            &mut calls,
            current.as_ref().expect("complete accepted endpoint"),
            bounds,
            &inner_solver,
            &merit,
            controls.difference_scheme,
            callbacks,
            options.reuse_observations,
        )?
        else {
            status = if calls.budget_exhausted {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            break;
        };
        let candidate = inner.point().clone();
        let Some(value) = endpoint_observation(&mut calls, &candidate, known)? else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        let mut next_lambda = lambda.clone();
        let mut next_mu = mu.clone();
        let mut measure = value.residuals.violation();
        for (i, &c) in value.residuals.inequality.iter().enumerate() {
            next_lambda[i] = if c == f64::NEG_INFINITY {
                0.0
            } else {
                (lambda[i] + penalty * c).max(0.0)
            };
            measure = measure.max(((next_lambda[i] - lambda[i]) / penalty).abs());
        }
        for (i, &h) in value.residuals.equality.iter().enumerate() {
            next_mu[i] += penalty * h;
        }
        if next_lambda.iter().chain(&next_mu).any(|v| !v.is_finite()) {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let candidate_norm = stationarity(
            &mut calls,
            &value,
            bounds,
            &next_lambda,
            &next_mu,
            controls.gradient_step,
            controls.jacobian_step,
            callbacks,
        )?;
        if calls.budget_exhausted {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let candidate_comp = complementarity(&value.residuals, &next_lambda);
        let passed = value.residuals.feasible(&calls.constraints.tolerances)?
            && candidate_norm.is_some_and(|v| v <= threshold)
            && candidate_comp.is_some_and(|v| v <= options.complementarity_tolerance);
        let old = current.as_ref().expect("accepted endpoint").objective;
        let inner_status = inner.status();
        let record = ConstrainedIteration {
            diagnostics: None,
            gradient_record: None,
            constraint_jacobian_record: None,
            hessian_record: None,
            iteration,
            point: candidate.clone(),
            objective_value: value.objective,
            constraints: value.residuals.clone(),
            constraint_violation: value.residuals.violation(),
            stationarity: candidate_norm,
            stationarity_threshold: Some(threshold),
            complementarity: candidate_comp,
            inequality_multipliers: next_lambda.clone(),
            equality_multipliers: next_mu.clone(),
            penalty_parameter: penalty,
            duality_gap: None,
            slp: None,
            sqp: None,
            // `point`, `lambda`, and `mu` still hold the start of this subproblem; they advance below.
            augmented_lagrangian: Some(AugmentedLagrangianDiagnostics {
                starting_point: point.clone(),
                starting_inequality_multipliers: lambda.clone(),
                starting_equality_multipliers: mu.clone(),
                progress_measure: measure,
            }),
            linearization: None,
            inner_result: options.retain_inner_results.then_some(inner),
            program_result: None,
            feasible_directions: None,
            gradient_projection: None,
            approximation_result: None,
            moving_asymptotes: None,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        // The custom stop rule receives the design where this inner solve started.
        let starting_point = std::mem::replace(&mut point, candidate);
        current = Some(value);
        lambda = next_lambda;
        mu = next_mu;
        norm = candidate_norm;
        comp = candidate_comp;
        n_iterations = iteration;
        let stopped = progress.as_mut().is_some_and(|p| p(&record));
        if keeps_records(controls) {
            crate::results::retain_record(
                &mut history,
                record,
                controls.history_stride,
                controls.history_limit,
                |r| r.iteration,
            );
        }
        if stopped || inner_status == OptimizationStatus::Stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if inner_status == OptimizationStatus::NumericalError {
            status = OptimizationStatus::NumericalError;
            break;
        }
        if let Some(stop) = convergence_status(
            callbacks,
            starting_point.view(),
            old,
            current.as_ref().expect("accepted endpoint"),
            iteration,
            options.convergence_callback_tolerance,
            passed,
        ) {
            status = stop;
            break;
        }
        if measure > options.required_progress * previous_progress {
            penalty = (penalty * options.penalty_growth).min(options.maximum_penalty);
        }
        previous_progress = measure;
    }
    let mut result = finish(
        &mut calls,
        point,
        current.as_ref(),
        bounds,
        status,
        norm,
        comp,
        lambda,
        mu,
        n_iterations,
        history,
        start,
    )?;
    result.initial_objective_value = initial.as_ref().map(|v| v.objective);
    result.stationarity_threshold = Some(threshold);
    Ok(result)
}
/// Return the positive inequality violation plus the weighted squared equality violation.
///
/// Input: one residual record (inequalities `c`, feasible when `c <= 0`; equalities `h`, feasible
/// when `h = 0`) and the weight `w = equality_residual_weight`, finite and nonnegative. Output:
/// `sum(max(c, 0)) + w * sum(h^2)`. A satisfied inequality adds zero, an inactive `-inf`
/// inequality adds zero, and an equality adds its squared deviation of either sign. Empty groups
/// add zero. A `+inf` inequality or an infinite equality (a rejected design under
/// `NonfiniteModelPolicy::Reject`) gives `+inf` for every weight, an overflow saturates to
/// `+inf`, and a NaN residual gives NaN, as `ConstraintResiduals::violation` does. The function
/// makes no model call.
///
/// Theory: for `w > 0` the measure is zero exactly when every inequality and every equality holds
/// with zero tolerance. The linear inequality term keeps a large violation large, and the squared
/// equality term is smooth at `h = 0`. The weight sets the exchange rate between the two groups,
/// so normalize the residuals of each group before you choose it. `w = 0` ignores the finite
/// equalities, also those whose square overflows; a zero measure then certifies only the
/// inequalities.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] when `equality_residual_weight` is not finite and
/// nonnegative.
pub fn nonlinear_constraint_violation(
    residuals: &ConstraintResiduals,
    equality_residual_weight: f64,
) -> Result<f64> {
    if !equality_residual_weight.is_finite() || equality_residual_weight < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "equality_residual_weight must be finite and nonnegative".into(),
        ));
    }
    if residuals
        .inequality
        .iter()
        .chain(&residuals.equality)
        .any(|value| value.is_nan())
    {
        return Ok(f64::NAN);
    }
    if residuals.rejected() {
        return Ok(f64::INFINITY);
    }
    let inequality: f64 = residuals.inequality.iter().map(|&c| c.max(0.0)).sum();
    if equality_residual_weight == 0.0 {
        // A zero weight ignores the finite equalities. Their squares are not formed, so an
        // overflowed square cannot give `0 * inf = NaN`.
        return Ok(inequality);
    }
    let equality: f64 = residuals.equality.iter().map(|&h| h * h).sum();
    Ok(inequality + equality_residual_weight * equality)
}

/// Options of [`feasible_start`]: residual-only recovery, optionally of a strictly interior
/// inequality start.
#[derive(Clone, Debug)]
pub struct FeasibleStartOptions {
    /// Inner optimizer of the nonnegative squared violation. Default: projected L-BFGS with 300
    /// iterations, gradient tolerance `1e-8`, and gradient step `1e-6`, without history.
    pub inner_solver: ConstrainedInnerSolver,
    /// Number of additional seeded uniform box starts after the supplied initial design; they
    /// need finite bounds. Default: `4`.
    pub random_restarts: usize,
    /// Seed of the `ChaCha8` generator of the additional starts. Default: `0`.
    pub random_seed: u64,
    /// Cap on the residual callback rows, including the independent final check. `None`
    /// (default) sets no cap.
    pub max_evaluations: Option<usize>,
    /// Nonnegative margin. When positive, require `c <= -strict_margin` for inequalities (an
    /// interior start for a barrier); zero uses the physical tolerances. Default: `0.0`.
    pub strict_margin: f64,
    /// Keep the inner results. Counts and recovery selection do not depend on it.
    /// Default: `true`.
    pub retain_history: bool,
    /// Finite positive weight `w` of the squared equality excess in the recovery objective.
    /// Default: `1.0`. The objective is `sum((c - t)_+^2) + w * sum((|h| - t)_+^2)` (with a strict
    /// margin, `(c + strict_margin)_+` replaces `(c - t)_+`). The weight changes only this
    /// preparation objective, not the feasibility test of the main solve. A zero weight would let
    /// recovery stop at an equality-violating design, so it must be positive.
    pub equality_residual_weight: f64,
}

impl Default for FeasibleStartOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            inner_solver: ConstrainedInnerSolver::recovery_default(),
            random_restarts: 4,
            random_seed: 0,
            max_evaluations: None,
            strict_margin: 0.0,
            retain_history: true,
            equality_residual_weight: 1.0,
        }
    }
}

impl FeasibleStartOptions {
    /// Check the recovery options. The solver calls this before any callback.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for a negative or nonfinite `strict_margin`, an
    /// `equality_residual_weight` that is not finite and positive, and invalid `inner_solver`
    /// controls.
    pub fn validate(&self) -> Result<()> {
        nonnegative("strict_margin", self.strict_margin)?;
        positive("equality_residual_weight", self.equality_residual_weight)?;
        self.inner_solver.validate()
    }
}

/// Return residual-only recovery evidence. This result makes no objective-optimality claim.
#[derive(Clone, Debug)]
pub struct FeasibleStartResult {
    /// Best retained bounded design, selected using actual constraint violation.
    pub point: Array1<f64>,
    /// Independently re-evaluated physical residuals, or None if the budget was zero.
    pub constraints: Option<ConstraintResiduals>,
    /// True only when the independent residual check passed the requested start criterion.
    pub success: bool,
    /// Observed physical feasibility, unavailable when the required final observation was denied.
    pub feasible: Option<bool>,
    /// Largest raw residual excess (tolerance zero) of the independent final residuals:
    /// `constraints.violation()`, or `None` when `constraints` is `None`. It measures the original
    /// residuals in their units, not the recovery objective.
    pub constraint_violation: Option<f64>,
    /// True when the independent final residual callback was invoked.
    pub final_checked: bool,
    /// Actual recovery termination. Exhausted recovery never proves physical infeasibility.
    pub status: OptimizationStatus,
    /// Nominal recovery termination before final observation qualification.
    pub solver_status: OptimizationStatus,
    /// Invoked residual callbacks, derivative attempts, and subproblem counts; objective calls are zero.
    pub counts: EvaluationCounts,
    /// Actual inner results when starts required optimization.
    pub inner_results: Vec<ConstrainedInnerResult>,
    /// Wall-clock recovery duration.
    pub elapsed_seconds: f64,
}

/// Compute tolerance-adjusted recovery residuals and their weighted squared sum, retaining an
/// explicit rejection.
///
/// Output: `sum(r_c^2) + w * sum(r_h^2)` with the inequality excess `r_c` (tolerance or strict
/// margin form) and the equality excess `r_h = (|h| - t)_+`. The terms are summed in residual
/// order, so `w = 1` gives exactly the unweighted sum.
fn recovery_score(
    residuals: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
    strict_margin: f64,
    equality_residual_weight: f64,
) -> f64 {
    let inequality = residuals
        .inequality
        .iter()
        .zip(&tolerances.inequality)
        .map(|(&c, &t)| {
            let excess = if strict_margin > 0.0 {
                (c + strict_margin).max(0.0)
            } else {
                (c - t).max(0.0)
            };
            excess * excess
        });
    let equality = residuals
        .equality
        .iter()
        .zip(&tolerances.equality)
        .map(|(&h, &t)| {
            let excess = (h.abs() - t).max(0.0);
            equality_residual_weight * (excess * excess)
        });
    inequality.chain(equality).sum()
}

/// Check the physical start criterion directly. Squared residual underflow cannot create feasibility.
fn recovery_satisfied(
    residuals: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
    strict_margin: f64,
) -> bool {
    residuals
        .equality
        .iter()
        .zip(&tolerances.equality)
        .all(|(&h, &t)| h.abs() <= t)
        && residuals
            .inequality
            .iter()
            .zip(&tolerances.inequality)
            .all(|(&c, &t)| {
                if strict_margin > 0.0 {
                    c <= -strict_margin
                } else {
                    c <= t
                }
            })
}

/// Search the finite box for physical feasibility without evaluating the objective.
///
/// # Inputs and outputs
///
/// Supply a bounded finite initial point, typed residual callback, physical tolerances, and recovery controls.
/// A positive `strict_margin` seeks an inequality interior suitable for a logarithmic barrier.
/// Return the best observed recovery point, fresh residuals, exact counts, and actual inner results.
/// Success means start feasibility only. It makes no objective-convergence or infeasibility claim.
///
/// # Algorithm and limits
///
/// Minimize squared tolerance excess using the selected inner algorithm and optional seeded box restarts.
/// Keep the best raw recovery score rather than a clipped solver scalar.
/// Reserve one residual call for independent final verification. A changed final callback can reject recovery.
/// Local recovery and finite random restarts can miss an existing feasible region.
pub fn feasible_start(
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FeasibleStartOptions,
) -> Result<FeasibleStartResult> {
    feasible_start_with_callbacks(
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
    )
}

/// Run [`feasible_start`] with a custom inner optimizer.
///
/// Inputs and outputs follow [`feasible_start`]. Independent final residuals decide physical
/// success.
pub fn feasible_start_with_callbacks(
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FeasibleStartOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<FeasibleStartResult> {
    callbacks.validate()?;
    options.validate()?;
    let _finite = bounds.finite_box()?;
    let start = Instant::now();
    validate_problem(initial_point, bounds, constraints)?;
    let mut generator = ChaCha8Rng::seed_from_u64(options.random_seed);
    let mut best = initial_point.to_owned();
    let mut best_score = f64::INFINITY;
    let mut counts = EvaluationCounts::default();
    let ledger = EvaluationLedger::new(EvaluationBudget {
        total: options.max_evaluations,
    });
    // Hold the required final residual row. Work probes still deny on the physical ledger itself.
    let mut final_reservation = ledger.reserve(0, 1).ok();
    let mut results = Vec::new();
    let mut status = OptimizationStatus::MaxIterations;
    for restart in 0..=options.random_restarts {
        let available = ledger.remaining().unwrap_or(usize::MAX);
        if ledger.exhausted() || available == 0 {
            // A required start cannot run while only its reserved final observation fits.
            let _ = ledger.reserve(0, 1);
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let point = if restart == 0 {
            initial_point.to_owned()
        } else {
            sample_box(&bounds.finite_box()?, 1, &mut generator)?
                .row(0)
                .to_owned()
        };
        counts.subproblems += 1;
        let mut found = false;
        let row_batches = constraints.accepts_row_batches();
        let mut batch = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
            for point in points.rows() {
                validate_point(point, bounds)?;
            }
            let Ok(mut reservation) = ledger.reserve(0, points.nrows()) else {
                return Ok(None);
            };
            // A row-batch residual callback evaluates the admitted rows in one call before scoring.
            let mut evaluated = if row_batches && points.nrows() > 0 {
                reservation.begin_constraints(points.nrows())?;
                Some(constraints.evaluate_rows(points)?.into_iter())
            } else {
                None
            };
            let mut scalars = Array1::zeros(points.nrows());
            for (index, x) in points.rows().into_iter().enumerate() {
                let residuals = match evaluated.as_mut() {
                    Some(records) => records.next().expect("one residual record per row"),
                    None => {
                        reservation.begin_constraints(1)?;
                        constraints.evaluate(x)?
                    }
                };
                let raw = recovery_score(
                    &residuals,
                    &constraints.tolerances,
                    options.strict_margin,
                    options.equality_residual_weight,
                );
                if raw < best_score {
                    best = x.to_owned();
                    best_score = raw;
                }
                found |=
                    recovery_satisfied(&residuals, &constraints.tolerances, options.strict_margin);
                scalars[index] = finite_merit(raw).0;
            }
            Ok(Some(scalars))
        };
        let mut counted = CountedObjective::transformed(
            &mut batch,
            ledger.clone(),
            options.inner_solver.merit_row_limit(),
            row_batches,
        );
        let result = if let Some(provider) = callbacks.inner_optimizer.as_deref_mut() {
            let mut protected = CountedScalar::new(&mut counted, bounds.dimension());
            let outcome = provider.minimize(
                &mut protected,
                point.view(),
                bounds,
                options.max_evaluations.map(|_| available),
            );
            let custom_exhausted = protected.exhausted();
            if ledger.exhausted() {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            if custom_exhausted && outcome.is_err() {
                // No custom endpoint was returned. Its own cap ends this start, not recovery.
                if found {
                    status = OptimizationStatus::ObjectiveThreshold;
                    break;
                }
                continue;
            }
            let mut outcome = outcome?;
            validate_point(outcome.point.view(), bounds).map_err(|_| {
                DesignOptError::Evaluation(
                    "custom recovery optimizer returned an invalid bounded design".into(),
                )
            })?;
            if custom_exhausted {
                outcome.status = OptimizationStatus::MaxEvaluations;
            } else {
                let checked = protected.evaluate(outcome.point.view());
                if ledger.exhausted() {
                    status = OptimizationStatus::MaxEvaluations;
                    break;
                }
                if protected.exhausted() {
                    outcome.status = OptimizationStatus::MaxEvaluations;
                } else {
                    checked?;
                }
            }
            ConstrainedInnerResult::Custom(outcome)
        } else {
            let result =
                options
                    .inner_solver
                    .run(&mut counted, point.view(), bounds, None, restart)?;
            counts.gradient += result.gradient_evaluations();
            result
        };
        let inner_status = result.status();
        if options.retain_history {
            results.push(result);
        }
        if ledger.exhausted() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if matches!(
            inner_status,
            OptimizationStatus::NumericalError | OptimizationStatus::Stopped
        ) {
            status = inner_status;
            break;
        }
        if found {
            status = OptimizationStatus::ObjectiveThreshold;
            break;
        }
    }
    let solver_status = status;
    let final_residuals = if let Some(reservation) = final_reservation.as_mut() {
        reservation.begin_constraints(1)?;
        Some(constraints.evaluate(best.view())?)
    } else {
        None
    };
    let physical_counts = ledger.counts();
    counts.constraints = physical_counts.constraints;
    counts.constraint_batches = physical_counts.constraint_batches;
    let feasible = final_residuals
        .as_ref()
        .map(|r| r.feasible(&constraints.tolerances))
        .transpose()?;
    let success = !matches!(
        status,
        OptimizationStatus::MaxEvaluations
            | OptimizationStatus::Stopped
            | OptimizationStatus::NumericalError
    ) && final_residuals
        .as_ref()
        .is_some_and(|r| recovery_satisfied(r, &constraints.tolerances, options.strict_margin));
    if success {
        status = OptimizationStatus::ObjectiveThreshold;
    } else if status == OptimizationStatus::ObjectiveThreshold {
        status = OptimizationStatus::Stalled;
    }
    let qualified = qualify_result(
        status,
        success,
        feasible.map_or(
            QualificationEvidence::BudgetDenied,
            QualificationEvidence::Known,
        ),
        ledger.exhausted(),
    );
    Ok(FeasibleStartResult {
        point: best,
        final_checked: final_residuals.is_some(),
        constraint_violation: final_residuals.as_ref().map(ConstraintResiduals::violation),
        constraints: final_residuals,
        success: qualified.success,
        feasible: qualified.feasible,
        status: qualified.status,
        solver_status,
        counts,
        inner_results: results,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Whether SQP shifts curvature or passes the assembled matrix unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SqpCurvaturePolicy {
    /// Raise the smallest eigenvalue to a resolvable positive floor.
    DiagonalShift,
    /// Let the convex QP validator reject indefinite curvature.
    Strict,
}

/// Options of [`sequential_linear_programming`] (SLP).
#[derive(Clone, Debug)]
pub struct SlpOptions {
    /// Work limits, derivative steps, and history controls.
    /// Default: [`ConstrainedOptions::default`] with `max_iterations: 100`.
    pub common: ConstrainedOptions,
    /// Positive initial move allowance. Relative moves use `max(abs(x), 1)`. Default: `0.5`.
    pub move_limit: f64,
    /// Select relative moves. False scales the allowance by design width. A `move_limits` callback
    /// replaces both selections. Default: `true`.
    pub relative_move_limit: bool,
    /// Move contraction in `(0,1)`. Expansion uses its reciprocal. Default: `0.5`.
    pub move_limit_update: f64,
    /// Positive smallest useful move allowance before slope qualification. Default: `1e-6`.
    pub minimum_move_limit: f64,
    /// Positive initial exact-penalty weight. Default: `1.0`.
    pub initial_penalty_weight: f64,
    /// Positive minimum-resolution relative merit-slope tolerance. Default: `1e-6`.
    pub optimality_tolerance: f64,
    /// Simplex controls of the elastic models. Default: the [`SimplexOptions`] defaults with
    /// feasibility and optimality tolerances `1e-6`.
    pub simplex_options: SimplexOptions,
    /// Absolute objective change between completed outer iterations. Default: `1e-6`.
    pub objective_tolerance: f64,
    /// Finite nonnegative relative partner of `objective_tolerance`. The default `0.0` keeps the absolute rule.
    ///
    /// The default stop rule passes when
    /// `|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance * max(|f_k|, |f_(k-1)|)`
    /// ([`objective_change_within_tolerance`]). A custom convergence callback replaces the rule and
    /// receives only the absolute tolerance.
    pub objective_relative_tolerance: f64,
    /// Final first-order check of a feasible convergence claim. A failed check turns `Converged`
    /// into `Stalled`; an incomplete check turns it into `MaxEvaluations` (a denied probe) or
    /// `NumericalError`. `None` keeps an unverified stopping claim.
    /// Default: `Some(StationarityOptions::default())`.
    pub stationarity: Option<StationarityOptions>,
    /// Positive scalar or per-variable typical magnitude of the relative steps of the iteration
    /// sweeps and the final check. Default: 1.
    ///
    /// The steps stay scalar. With finite bounds, `use_relative_step_size = true`, and
    /// `typical_x_i >= max(|lower_i|, |upper_i|)`, the physical step is the constant
    /// `step * typical_x_i` at every design inside the bounds.
    pub typical_x: CoordinateControl,
    /// Scale the steps of the iteration sweeps and the final check by `max(|x_i|, typical_x_i)`
    /// (true, the default), or use them as absolute steps.
    ///
    /// With false, every coordinate uses the one scalar step. Tradeoff: an absolute step can round
    /// away at large coordinates, which makes the derivative unavailable.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted callback batch of a derivative sweep.
    ///
    /// None (the default) admits one complete sweep per channel. `Some(k)` admits and evaluates each
    /// consecutive chunk of at most `k` rows separately, in the iteration sweeps and the final check.
    /// `Some(0)` is invalid. Tradeoff: smaller chunks let a run near its row limit spend the rows
    /// that fit, and raise the batch counts.
    pub evaluation_batch_size: Option<usize>,
    /// General stencil offsets of the objective gradients of the iterations, or None (the default).
    ///
    /// At least two distinct finite integers; they require `DifferenceScheme::Central`. The core
    /// plan fits them inside the bounds and replaces the base row with the known objective. A
    /// general stencil needs all its nodes, so a nonfinite or rejected probe value makes the
    /// derivative unavailable, without a one-sided fallback. The final check keeps the nominal
    /// central stencil. Tradeoff: more rows per gradient, and the default step suits the
    /// three-point stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General stencil offsets of the constraint Jacobians of the iterations, or None (the default).
    ///
    /// The rules of `gradient_relative_points` apply. One sweep differentiates the stacked
    /// inequality and equality residuals. An inequality row whose base value is negative infinity
    /// stays inactive (a zero row) only when all its probe values are negative infinity; any other
    /// nonfinite probe value of the sweep makes the Jacobian unavailable, without a one-sided fallback.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the finite-difference records of the iteration sweeps in the iteration records.
    ///
    /// False (the default) keeps `gradient_record` and `constraint_jacobian_record` None. The switch
    /// is independent of `retain_derivatives`: it neither sets nor depends on it. Tradeoff: a
    /// record holds about `2 n` rows of `n` coordinates per sweep; counts, iterates, and statuses do
    /// not change.
    pub retain_derivative_records: bool,
    /// Keep the derivatives of each record, default `true`.
    ///
    /// True keeps `ConstrainedIteration::linearization`: the objective gradient and both residual
    /// Jacobians of the iteration, about `n + n * (m + p)` numbers per record. False sets it to
    /// `None`, and the built-in elastic LPs run with `retain_tableau: false`, so their pivot records
    /// keep no tableau. A supplied `linear_solver` still receives `simplex_options` unchanged. The
    /// switch never changes the iterates, the counts, the statuses, or the stop decisions.
    pub retain_derivatives: bool,
}

impl Default for SlpOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 100,
                ..Default::default()
            },
            move_limit: 0.5,
            relative_move_limit: true,
            move_limit_update: 0.5,
            minimum_move_limit: 1e-6,
            initial_penalty_weight: 1.0,
            optimality_tolerance: 1e-6,
            simplex_options: SimplexOptions {
                feasibility_tolerance: 1e-6,
                optimality_tolerance: 1e-6,
                ..Default::default()
            },
            objective_tolerance: 1e-6,
            objective_relative_tolerance: 0.0,
            stationarity: Some(StationarityOptions::default()),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: None,
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_derivative_records: false,
            retain_derivatives: true,
        }
    }
}

impl SlpOptions {
    /// Validate the derivative and check controls, positive merit and move controls, and the simplex controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        validate_check_controls(
            self.objective_tolerance,
            self.objective_relative_tolerance,
            self.stationarity.as_ref(),
            &self.typical_x,
            self.evaluation_batch_size,
        )?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )?;
        for (name, value) in [
            ("move_limit", self.move_limit),
            ("minimum_move_limit", self.minimum_move_limit),
            ("initial_penalty_weight", self.initial_penalty_weight),
            ("optimality_tolerance", self.optimality_tolerance),
        ] {
            positive(name, value)?;
        }
        if !self.move_limit_update.is_finite()
            || self.move_limit_update <= 0.0
            || self.move_limit_update >= 1.0
        {
            return Err(DesignOptError::InvalidInput(
                "move_limit_update must lie in (0,1)".into(),
            ));
        }
        self.simplex_options.validate()
    }

    /// Return the controls of the final feasible-direction check.
    fn final_check(&self) -> FinalCheck<'_> {
        FinalCheck::new(
            &self.common,
            self.stationarity.as_ref(),
            self.use_relative_step_size,
            &self.typical_x,
            self.evaluation_batch_size,
        )
    }
}

/// Select the curvature source of the SQP step model.
///
/// A `ConstrainedCallbacks::hessian` provider replaces `FiniteDifferences`. `DampedBfgs` builds its
/// matrix from gradient differences, so SQP rejects a provider with it.
#[derive(Clone, Debug, PartialEq)]
pub enum SqpHessian {
    /// Estimate the objective or Lagrangian Hessian at each iterate with finite differences.
    ///
    /// A rejected probe keeps the previous curvature, initially the identity.
    FiniteDifferences {
        /// Positive step of the second differences. Second differences have another best step than
        /// first differences, so this step stays separate from `common.gradient_step`. The step is
        /// relative with `typical_x`, or absolute when `use_relative_step_size` is false.
        /// Default: [`DEFAULT_HESSIAN_STEP`](crate::DEFAULT_HESSIAN_STEP).
        step: f64,
        /// General stencil offsets, or None (the default) for the nominal stencil.
        ///
        /// At least three distinct finite integers. Tradeoff: about `n^2` times the rows of one
        /// offset per Hessian.
        relative_points: Option<Array1<f64>>,
    },
    /// Update a damped Broyden-Fletcher-Goldfarb-Shanno (BFGS) matrix from the change of the
    /// objective or Lagrangian gradient. It costs no extra model rows. The first iteration uses the
    /// identity.
    DampedBfgs,
}

impl Default for SqpHessian {
    /// Use finite differences with the default step and the nominal stencil.
    fn default() -> Self {
        Self::FiniteDifferences {
            step: crate::differentiation::DEFAULT_HESSIAN_STEP,
            relative_points: None,
        }
    }
}

impl SqpHessian {
    /// Validate a positive finite-difference step and its general offsets.
    pub fn validate(&self) -> Result<()> {
        if let Self::FiniteDifferences {
            step,
            relative_points,
        } = self
        {
            positive("hessian step", *step)?;
            validate_relative_points(relative_points.as_ref(), "hessian relative_points", 3)?;
        }
        Ok(())
    }
}

/// Options of [`sequential_quadratic_programming`] (SQP).
#[derive(Clone, Debug)]
pub struct SqpOptions {
    /// Work limits, derivative steps, and history controls.
    /// Default: [`ConstrainedOptions::default`] with `max_iterations: 100`.
    pub common: ConstrainedOptions,
    /// Curvature source of the step model. Default: [`SqpHessian::default`].
    pub hessian: SqpHessian,
    /// Curvature modification policy. Default: [`SqpCurvaturePolicy::DiagonalShift`].
    pub curvature_policy: SqpCurvaturePolicy,
    /// Positive eigenvalue floor before rounding adjustment. Default: `1e-8`.
    pub minimum_subproblem_curvature: f64,
    /// Normalize search directions and scale the maximum step accordingly. Default: `false`.
    pub normalize_direction: bool,
    /// Nonnegative physical inequality multiplier seed. `None` (default) starts at zero. The seeds
    /// weight the Lagrangian Hessian of the first iteration only, so SQP rejects a seed with
    /// [`SqpHessian::DampedBfgs`] or with [`ConstrainedHessianModel::Objective`].
    pub initial_inequality_multipliers: Option<Array1<f64>>,
    /// Finite signed physical equality multiplier seed. `None` (default) starts at zero. The same
    /// restriction applies.
    pub initial_equality_multipliers: Option<Array1<f64>>,
    /// Convex quadratic program (QP) controls. Default: [`ActiveSetOptions::default`].
    pub quadratic_program_options: ActiveSetOptions,
    /// Built-in merit search and its controls. A `line_search` callback replaces it.
    ///
    /// The default, `LineSearchOptions::GoldenSection(GoldenSectionOptions::default())`, brackets
    /// the merit minimum on the step interval and refines it. An improving full step costs about
    /// nine merit samples. `LineSearchOptions::Armijo` selects backtracking instead. It accepts the
    /// first trial with `merit <= start + fraction * step * slope`. The slope is the directional
    /// derivative of the L1 merit model, formed from the known gradient, Jacobians, residuals, and
    /// merit weights, so it needs no model call. An improving full step then costs one merit
    /// sample. Tradeoff: backtracking accepts a sufficient decrease, not the interval minimum of
    /// golden section. Steps, iteration counts, and a status near a tolerance can change.
    pub line_search_options: crate::line_search::LineSearchOptions,
    /// Absolute objective change between completed outer iterations. Default: `1e-6`.
    pub objective_tolerance: f64,
    /// Finite nonnegative relative partner of `objective_tolerance`. The default `0.0` keeps the absolute rule.
    ///
    /// The default stop rule passes when
    /// `|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance * max(|f_k|, |f_(k-1)|)`
    /// ([`objective_change_within_tolerance`]). A custom convergence callback replaces the rule and
    /// receives only the absolute tolerance.
    pub objective_relative_tolerance: f64,
    /// Final first-order check of a feasible convergence claim. A failed check turns `Converged`
    /// into `Stalled`; an incomplete check turns it into `MaxEvaluations` (a denied probe) or
    /// `NumericalError`. `None` keeps an unverified stopping claim.
    /// Default: `Some(StationarityOptions::default())`.
    pub stationarity: Option<StationarityOptions>,
    /// Positive scalar or per-variable typical magnitude of the relative steps of the iteration
    /// sweeps, the finite-difference Hessian, and the final check. Default: 1.
    ///
    /// The steps stay scalar. With finite bounds, `use_relative_step_size = true`, and
    /// `typical_x_i >= max(|lower_i|, |upper_i|)`, the physical step is the constant
    /// `step * typical_x_i` at every design inside the bounds.
    pub typical_x: CoordinateControl,
    /// Scale the steps of the iteration sweeps, the finite-difference Hessian, and the final check
    /// by `max(|x_i|, typical_x_i)` (true, the default), or use them as absolute steps.
    ///
    /// With false, every coordinate uses the one scalar step. Tradeoff: an absolute step can round
    /// away at large coordinates, which makes the derivative unavailable.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted callback batch of a derivative sweep.
    ///
    /// None (the default) admits one complete sweep per channel. `Some(k)` admits and evaluates each
    /// consecutive chunk of at most `k` rows separately, in the iteration sweeps, the
    /// finite-difference Hessian, and the final check. `Some(0)` is invalid. Tradeoff: smaller
    /// chunks let a run near its row limit spend the rows that fit, and raise the batch counts.
    pub evaluation_batch_size: Option<usize>,
    /// General stencil offsets of the objective gradients of the iterations, or None (the default).
    ///
    /// At least two distinct finite integers; they require `DifferenceScheme::Central`. The core
    /// plan fits them inside the bounds and replaces the base row with the known objective. A
    /// general stencil needs all its nodes, so a nonfinite or rejected probe value makes the
    /// derivative unavailable, without a one-sided fallback. The final check keeps the nominal
    /// central stencil. Tradeoff: more rows per gradient, and the default step suits the
    /// three-point stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General stencil offsets of the constraint Jacobians of the iterations, or None (the default).
    ///
    /// The rules of `gradient_relative_points` apply. One sweep differentiates the stacked
    /// inequality and equality residuals. An inequality row whose base value is negative infinity
    /// stays inactive (a zero row) only when all its probe values are negative infinity; any other
    /// nonfinite probe value of the sweep makes the Jacobian unavailable, without a one-sided fallback.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the finite-difference records of the iteration sweeps and the finite-difference Hessian
    /// in the iteration records.
    ///
    /// False (the default) keeps `gradient_record`, `constraint_jacobian_record`, and
    /// `hessian_record` None. The switch is independent of `retain_derivatives`: it neither sets nor
    /// depends on it. Tradeoff: a record holds about `2 n` rows of `n` coordinates per sweep; counts,
    /// iterates, and statuses do not change.
    pub retain_derivative_records: bool,
    /// Keep the derivatives of each record, default `true`.
    ///
    /// True keeps `ConstrainedIteration::linearization` (the objective gradient and both residual
    /// Jacobians of the iteration, about `n + n * (m + p)` numbers per record) and
    /// `SqpDiagnostics::curvature_matrix` (`n * n` more numbers). False sets these fields to `None`.
    /// The switch never changes the iterates, the counts, the statuses, or the stop decisions.
    pub retain_derivatives: bool,
}

impl Default for SqpOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 100,
                ..Default::default()
            },
            hessian: SqpHessian::default(),
            curvature_policy: SqpCurvaturePolicy::DiagonalShift,
            minimum_subproblem_curvature: 1e-8,
            normalize_direction: false,
            initial_inequality_multipliers: None,
            initial_equality_multipliers: None,
            quadratic_program_options: ActiveSetOptions::default(),
            line_search_options: crate::line_search::LineSearchOptions::GoldenSection(
                crate::line_search::GoldenSectionOptions::default(),
            ),
            objective_tolerance: 1e-6,
            objective_relative_tolerance: 0.0,
            stationarity: Some(StationarityOptions::default()),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: None,
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_derivative_records: false,
            retain_derivatives: true,
        }
    }
}

impl SqpOptions {
    /// Validate the derivative and check controls, the curvature source and policy, and the solver controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        validate_check_controls(
            self.objective_tolerance,
            self.objective_relative_tolerance,
            self.stationarity.as_ref(),
            &self.typical_x,
            self.evaluation_batch_size,
        )?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )?;
        self.hessian.validate()?;
        positive(
            "minimum_subproblem_curvature",
            self.minimum_subproblem_curvature,
        )?;
        if matches!(
            self.line_search_options,
            crate::line_search::LineSearchOptions::StrongWolfe(_)
                | crate::line_search::LineSearchOptions::ApproximateWolfe(_)
        ) {
            return Err(DesignOptError::InvalidInput(
                "line_search_options must use golden section or Armijo for the nonsmooth SQP merit"
                    .into(),
            ));
        }
        self.line_search_options.validate()?;
        self.quadratic_program_options.validate()
    }

    /// Return the controls of the final feasible-direction check.
    fn final_check(&self) -> FinalCheck<'_> {
        FinalCheck::new(
            &self.common,
            self.stationarity.as_ref(),
            self.use_relative_step_size,
            &self.typical_x,
            self.evaluation_batch_size,
        )
    }
}

/// Describe one completed SLP merit trial and its move-box adaptation.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SlpDiagnostics {
    /// Next move allowance after ratio adaptation.
    pub move_limit: f64,
    /// Exact-penalty weight after steering.
    pub penalty_weight: f64,
    /// Accepted or unchanged physical merit value.
    pub merit_value: f64,
    /// Predicted reduction of the elastic linear model.
    pub predicted_merit_reduction: f64,
    /// Actual physical merit reduction; zero for an unchanged endpoint.
    pub actual_merit_reduction: f64,
    /// Trials rejected before this completed outer iteration.
    pub rejected_trials: usize,
    /// Accepted physical displacement, zero for a zero-step termination.
    pub step: Array1<f64>,
}

/// Describe SQP's curvature and line-search decisions for one completed iteration.
#[derive(Clone, Debug)]
pub struct SqpDiagnostics {
    /// Previous physical design.
    pub starting_point: Array1<f64>,
    /// Actual, optionally normalized, search direction.
    pub search_direction: Array1<f64>,
    /// Selected scalar step, zero for rejection or a zero step.
    pub step_size: f64,
    /// Complete search evidence, absent when no search was needed.
    pub line_search: Option<crate::LineSearchResult>,
    /// Diagonal curvature modification of this step model.
    pub curvature_shift: f64,
    /// Curvature matrix of the step model before the diagonal shift, shape `(n, n)`: the numerical or supplied
    /// Hessian of the objective or the Lagrangian, or the damped BFGS matrix. The step model used this matrix plus
    /// `curvature_shift` on its diagonal. `None` when `SqpOptions::retain_derivatives` is false.
    pub curvature_matrix: Option<Array2<f64>>,
    /// Damped BFGS update diagnostics, absent before the first update or in exact-Hessian mode.
    pub bfgs_update: Option<BfgsUpdateRecord>,
    /// Row-wise inequality merit weights.
    pub inequality_weights: Array1<f64>,
    /// Row-wise equality merit weights.
    pub equality_weights: Array1<f64>,
}

/// Copy the derivatives of one sweep at `point` into a public linearization record.
///
/// The record owns copies, so later sweeps or a reused output buffer of a provider cannot change it.
fn linearization_record(
    point: &Array1<f64>,
    derivatives: &ModelDerivatives,
) -> ConstraintLinearization {
    ConstraintLinearization {
        point: point.clone(),
        objective_gradient: derivatives.objective.clone(),
        inequality_jacobian: derivatives.inequality.clone(),
        equality_jacobian: derivatives.equality.clone(),
    }
}

/// Store physical objective and constraint derivatives from the same bounded stencil sweep.
struct ModelDerivatives {
    objective: Array1<f64>,
    inequality: Array2<f64>,
    equality: Array2<f64>,
    /// Finite-difference record of the objective gradient, when its controls keep one.
    objective_record: Option<StencilDerivativeResult>,
    /// Finite-difference record of the stacked constraint Jacobian, when its controls keep one.
    constraint_record: Option<StencilDerivativeResult>,
}

/// Estimate all physical first derivatives in one nominal sweep, without using the finite merit view.
///
/// The objective uses `gradient_step`, and the residuals use `jacobian_step`, both relative with a
/// typical magnitude of one, in one batch per channel and without records. `scheme` selects the
/// stencil of the numerical parts. The penalty and augmented-Lagrangian derivatives use this form.
/// Output and counts follow [`model_derivatives_with`].
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the observation, both derivative steps, and the stencil explicit at each derivative sweep."
)]
fn model_derivatives(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    gradient_step: f64,
    jacobian_step: f64,
    scheme: DifferenceScheme,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<ModelDerivatives>> {
    let one = CoordinateControl::Scalar(1.0);
    let gradient_step = CoordinateControl::Scalar(gradient_step);
    let jacobian_step = CoordinateControl::Scalar(jacobian_step);
    model_derivatives_with(
        calls,
        value,
        bounds,
        &DerivativeControls::nominal(&gradient_step, &one),
        &DerivativeControls::nominal(&jacobian_step, &one),
        scheme,
        callbacks,
    )
}

/// Estimate all physical first derivatives in one sweep with explicit derivative controls.
///
/// The objective uses `objective_controls`, and the residuals use `constraint_controls`: step, step
/// mode, `typical_x`, optional general offsets, row cap, and record switch. `scheme` selects the
/// nominal stencil of the numerical parts. A sweep adds one to `counts.gradient`.
///
/// Return None for unavailable finite evidence or budget exhaustion. Negative infinite inequalities stay inactive.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the observation, both derivative controls, and the stencil explicit at each derivative sweep."
)]
fn model_derivatives_with(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    objective_controls: &DerivativeControls<'_>,
    constraint_controls: &DerivativeControls<'_>,
    scheme: DifferenceScheme,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<ModelDerivatives>> {
    if value.rejected() {
        return Ok(None);
    }
    let Some(objective) =
        objective_derivative(calls, value, bounds, objective_controls, scheme, callbacks)?
    else {
        return Ok(None);
    };
    calls.counts.gradient += 1;
    let Some((jacobians, constraint_record)) =
        constraint_derivative(calls, value, bounds, constraint_controls, scheme, callbacks)?
    else {
        return Ok(None);
    };
    Ok(Some(ModelDerivatives {
        objective: objective.value,
        inequality: jacobians.inequality,
        equality: jacobians.equality,
        objective_record: objective.record,
        constraint_record,
    }))
}

/// Estimate the physical objective gradient of a sweep, with zero entries for fixed coordinates.
///
/// The analytic provider runs when it exists and keeps no record. Otherwise bounded differences
/// with `controls` and `scheme` probe the objective. Return None for budget exhaustion or
/// unavailable evidence. This part of a sweep does not change `counts.gradient`;
/// [`model_derivatives_with`] counts the gradient before requesting the Jacobian.
fn objective_derivative(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    scheme: DifferenceScheme,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<RecordedDerivative<Array1<f64>>>> {
    let n = value.point.len();
    let mut record = None;
    let mut objective = if let Some(provider) = callbacks.gradient.as_deref_mut() {
        *calls.counts.analytic_gradient.get_or_insert(0) += 1;
        let Some(gradient) = scalar_callback(calls, bounds, ScalarContext::Objective, |scalar| {
            provider.evaluate_with_objective(scalar, value.point.view())
        })?
        else {
            return Ok(None);
        };
        if gradient.len() != n || gradient.iter().any(|g| !g.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "objective gradient must be a finite design-sized vector".into(),
            ));
        }
        gradient
    } else {
        let base = Array1::from_vec(vec![value.objective]);
        let Some(matrix) = numeric_rows(&value.point, &base, bounds, controls, scheme, |points| {
            calls
                .objective_batch(points)
                .map(|v| v.map(|f| f.insert_axis(ndarray::Axis(1))))
        })?
        else {
            return Ok(None);
        };
        record = matrix.record;
        matrix.value.row(0).to_owned()
    };
    for j in 0..n {
        if bounds.lower()[j] == bounds.upper()[j] {
            objective[j] = 0.0;
        }
    }
    Ok(Some(RecordedDerivative {
        value: objective,
        record,
    }))
}

/// Estimate the physical residual Jacobians of a sweep.
///
/// The analytic provider runs when it exists. Otherwise bounded differences with `controls`
/// and `scheme` probe the residual callback. Fixed-coordinate columns and the rows of inactive
/// negative-infinite inequalities are zero. Return the Jacobians with the optional record of the
/// numerical sweep, or None for unavailable finite evidence or budget exhaustion. This part of a
/// sweep does not change `counts.gradient`.
fn constraint_derivative(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    scheme: DifferenceScheme,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<(ConstraintJacobians, Option<StencilDerivativeResult>)>> {
    let Some((mut jacobians, record)) = constraint_derivative_at(
        calls,
        &value.point,
        &value.residuals,
        bounds,
        controls,
        scheme,
        callbacks,
    )?
    else {
        return Ok(None);
    };
    for j in 0..value.point.len() {
        if bounds.lower()[j] == bounds.upper()[j] {
            jacobians.inequality.column_mut(j).fill(0.0);
            jacobians.equality.column_mut(j).fill(0.0);
        }
    }
    Ok(Some((jacobians, record)))
}

/// Differentiate residuals before a restoration trial has an objective value.
/// Analytic columns at fixed coordinates contribute to bound multipliers in gradient projection.
fn constraint_derivative_at(
    calls: &mut ModelCalls<'_, '_>,
    point: &Array1<f64>,
    residuals: &ConstraintResiduals,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    scheme: DifferenceScheme,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<(ConstraintJacobians, Option<StencilDerivativeResult>)>> {
    let n = point.len();
    let mut record = None;
    let (mi, me) = (residuals.inequality.len(), residuals.equality.len());
    let mut jacobians = if let Some(provider) = callbacks.jacobian.as_deref_mut() {
        *calls.counts.analytic_constraint_jacobian.get_or_insert(0) += 1;
        let mut context = |point: ArrayView1<'_, f64>| {
            calls.constraint_values(point, bounds)?.ok_or_else(|| {
                DesignOptError::Evaluation(
                    "constraint Jacobian probe exhausted its residual budget".into(),
                )
            })
        };
        let result = provider.evaluate_with_constraints(&mut context, point.view());
        if calls.budget_exhausted {
            return Ok(None);
        }
        let result = result?;
        if result.inequality.dim() != (mi, n)
            || result.equality.dim() != (me, n)
            || result
                .inequality
                .iter()
                .chain(&result.equality)
                .any(|g| !g.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "constraint Jacobians must have finite physical-residual rows and design columns"
                    .into(),
            ));
        }
        result
    } else {
        let base = Array1::from_iter(
            residuals
                .inequality
                .iter()
                .chain(&residuals.equality)
                .copied(),
        );
        let Some(matrix) = numeric_rows(point, &base, bounds, controls, scheme, |points| {
            calls.constraint_batch(points).map(|values| {
                values.map(|rows| {
                    Array2::from_shape_fn((rows.len(), mi + me), |(i, j)| {
                        if j < mi {
                            rows[i].inequality[j]
                        } else {
                            rows[i].equality[j - mi]
                        }
                    })
                })
            })
        })?
        else {
            return Ok(None);
        };
        record = matrix.record;
        let matrix = matrix.value;
        ConstraintJacobians {
            inequality: Array2::from_shape_fn((mi, n), |(i, j)| matrix[(i, j)]),
            equality: Array2::from_shape_fn((me, n), |(i, j)| matrix[(mi + i, j)]),
        }
    };
    for i in 0..mi {
        if residuals.inequality[i] == f64::NEG_INFINITY {
            jacobians.inequality.row_mut(i).fill(0.0);
        }
    }
    Ok(Some((jacobians, record)))
}

/// Differentiate finite physical rows with bounded central or one-sided probes, reusing the base value.
///
/// `scheme` selects central probes on both available sides, or one probe per coordinate.
/// A coordinate at a bound always uses its one available side, and a fixed coordinate has a zero row.
/// Negative infinite base rows remain inactive only when their available probes remain inactive.
/// The step of coordinate j is `step * max(|x_j|, typical_x_j)`, or `step` for absolute steps.
/// General offsets of `controls` run the core plan instead (see [`general_numeric_rows`]).
/// Probe rows go to `evaluate` in one call, or in chunks of `evaluation_batch_size` rows.
/// With `retain_record`, the output also holds the record of the evaluated probes.
fn numeric_rows(
    point: &Array1<f64>,
    base: &Array1<f64>,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    scheme: DifferenceScheme,
    mut evaluate: impl FnMut(ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>>,
) -> Result<Option<RecordedDerivative<Array2<f64>>>> {
    let mut result = Array2::zeros((base.len(), point.len()));
    if base.is_empty() {
        return Ok(Some(RecordedDerivative {
            value: result,
            record: None,
        }));
    }
    if let Some(offsets) = controls.relative_points {
        return general_numeric_rows(point, base, bounds, controls, offsets, &mut evaluate);
    }
    let steps = controls.step.expand(point.len(), "step")?;
    let typical = controls.typical_x.expand(point.len(), "typical_x")?;
    let mut probes = Vec::new();
    let mut stencils = Vec::with_capacity(point.len());
    for j in 0..point.len() {
        let x = point[j];
        if bounds.lower()[j] == bounds.upper()[j] {
            stencils.push((None, None));
            continue;
        }
        let step = if controls.use_relative_step_size {
            steps[j] * x.abs().max(typical[j])
        } else {
            steps[j]
        };
        if !step.is_finite() {
            return Ok(None);
        }
        let left = (x - step).max(bounds.lower()[j]);
        let right = (x + step).min(bounds.upper()[j]);
        let mut minus = None;
        let mut plus = None;
        // A one-sided stencil takes the lower probe only when no upper probe exists.
        let lower_needed = scheme == DifferenceScheme::Central || right <= x;
        if left < x && lower_needed {
            let mut probe = point.clone();
            probe[j] = left;
            minus = Some((x - left, probes.len()));
            probes.push(probe);
        }
        if right > x {
            let mut probe = point.clone();
            probe[j] = right;
            plus = Some((right - x, probes.len()));
            probes.push(probe);
        }
        stencils.push((minus, plus));
    }
    let points = Array2::from_shape_fn((probes.len(), point.len()), |(i, j)| probes[i][j]);
    if probes.is_empty() {
        return Ok(Some(RecordedDerivative {
            record: controls
                .retain_record
                .then(|| {
                    constrained_record(
                        point,
                        bounds,
                        controls,
                        scheme,
                        &stencils,
                        points,
                        Array2::zeros((0, base.len())),
                        &result,
                    )
                })
                .transpose()?,
            value: result,
        }));
    }
    let Some(values) =
        evaluate_in_chunks(points.view(), controls.evaluation_batch_size, &mut evaluate)?
    else {
        return Ok(None);
    };
    if values.dim() != (probes.len(), base.len()) {
        return Err(DesignOptError::Evaluation(
            "physical derivative batch has an invalid output shape".into(),
        ));
    }
    for (j, (minus, plus)) in stencils.iter().enumerate() {
        for i in 0..base.len() {
            if base[i] == f64::NEG_INFINITY {
                if minus
                    .as_ref()
                    .is_some_and(|(_, k)| values[(*k, i)] != f64::NEG_INFINITY)
                    || plus
                        .as_ref()
                        .is_some_and(|(_, k)| values[(*k, i)] != f64::NEG_INFINITY)
                {
                    return Ok(None);
                }
                continue;
            }
            let m = minus.as_ref().filter(|(_, k)| values[(*k, i)].is_finite());
            let p = plus.as_ref().filter(|(_, k)| values[(*k, i)].is_finite());
            result[(i, j)] = match (m, p) {
                (Some((a, fa)), Some((b, fb))) => {
                    (a / (a + b)) * ((values[(*fb, i)] - base[i]) / b)
                        + (b / (a + b)) * ((base[i] - values[(*fa, i)]) / a)
                }
                (Some((a, fa)), None) => (base[i] - values[(*fa, i)]) / a,
                (None, Some((b, fb))) => (values[(*fb, i)] - base[i]) / b,
                (None, None) if bounds.lower()[j] == bounds.upper()[j] => 0.0,
                _ => return Ok(None),
            };
            if !result[(i, j)].is_finite() {
                return Ok(None);
            }
        }
    }
    let record = if controls.retain_record {
        Some(constrained_record(
            point, bounds, controls, scheme, &stencils, points, values, &result,
        )?)
    } else {
        None
    };
    Ok(Some(RecordedDerivative {
        value: result,
        record,
    }))
}

/// The applied lower and upper probes of one coordinate, each as `(distance, probe row)`.
type ProbeSides = (Option<(f64, usize)>, Option<(f64, usize)>);

/// Build the record of a nominal constrained sweep from its applied probe sides.
///
/// Inputs: the design, the bounds, the controls, the scheme, the applied sides of each coordinate
/// as `(distance, probe row)` pairs, the probe designs, their raw values (an inactive inequality
/// keeps its negative-infinite values), and the derivative rows. The requested offsets are
/// `[-1, 0, 1]` for the central scheme and `[0, 1]` for the one-sided scheme. The steps are the
/// requested steps. The reciprocal condition is the smallest estimate over coordinates for the
/// applied offsets in units of the requested step, `(-a/h, 0, b/h)`, `(0, b/h)`, or `(-a/h, 0)`
/// (see [`moment_reciprocal_condition`]). The record forms no derivative weights, so offsets far
/// below one unit give an estimate near zero, not an error: record retention keeps the result.
#[allow(clippy::too_many_arguments)]
fn constrained_record(
    point: &Array1<f64>,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    scheme: DifferenceScheme,
    stencils: &[ProbeSides],
    points: Array2<f64>,
    values: Array2<f64>,
    rows: &Array2<f64>,
) -> Result<StencilDerivativeResult> {
    let requested = controls.requested_steps(point)?;
    let mut reciprocal_condition = 1.0_f64;
    for (j, (minus, plus)) in stencils.iter().enumerate() {
        if bounds.lower()[j] == bounds.upper()[j] || (minus.is_none() && plus.is_none()) {
            continue;
        }
        let mut offsets = Vec::with_capacity(3);
        if let Some((a, _)) = minus {
            offsets.push(-a / requested[j]);
        }
        offsets.push(0.0);
        if let Some((b, _)) = plus {
            offsets.push(b / requested[j]);
        }
        reciprocal_condition = reciprocal_condition.min(moment_reciprocal_condition(&offsets)?);
    }
    let (outputs, n) = rows.dim();
    Ok(StencilDerivativeResult {
        jacobian: rows
            .clone()
            .into_shape_with_order((1, outputs, n))
            .expect("one sample"),
        hessian: None,
        evaluations: points.nrows(),
        evaluation_points: points,
        function_values: values,
        relative_points: if scheme == DifferenceScheme::OneSided {
            Array1::from_vec(vec![0.0, 1.0])
        } else {
            Array1::from_vec(vec![-1.0, 0.0, 1.0])
        },
        step_sizes: requested.insert_axis(Axis(0)),
        reciprocal_condition,
        ill_conditioned: reciprocal_condition < 1e-12,
        batch_metadata: Vec::new(),
    })
}

/// Estimate the reciprocal condition of the raw polynomial moment matrix of stencil offsets.
///
/// Input: two or three finite offsets in units of the requested step, each of magnitude near one
/// or below. Entry `(degree, node)` of the moment matrix is `offset[node]^degree`. Output: its
/// smallest divided by its largest singular value, from zero through one. This is the estimate of
/// `finite_differences_coefficients_with_diagnostics`, with the same decomposition. That function
/// also forms the derivative weights, which overflow when the applied probes are far shorter than
/// the requested step (offsets near 1e-309). This function forms no weights, so such a stencil gets
/// an estimate near zero instead of a `Numerical` error. Offsets that coincide after the division
/// give a singular matrix and an estimate near zero. A decomposition that does not converge returns
/// a `Numerical` error, as in the core diagnostic.
fn moment_reciprocal_condition(offsets: &[f64]) -> Result<f64> {
    let count = offsets.len();
    let matrix = DMatrix::from_fn(count, count, |degree, node| {
        offsets[node].powi(degree as i32)
    });
    let decomposition = SVD::try_new_unordered(matrix, false, false, f64::EPSILON, 1000)
        .ok_or_else(|| {
            DesignOptError::Numerical(
                "finite-difference moment-system singular-value decomposition did not converge"
                    .into(),
            )
        })?;
    let singular = &decomposition.singular_values;
    let largest = singular.iter().copied().fold(0.0, f64::max);
    let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(if largest == 0.0 {
        0.0
    } else {
        smallest / largest
    })
}

/// Differentiate physical rows with general offsets of the core plan, without a one-sided fallback.
///
/// Inputs follow [`numeric_rows`], with the offsets. A general stencil needs all its nodes, so any
/// nonfinite probe value of a row with a finite base value makes the derivative unavailable (None).
/// An inequality row whose base value is negative infinity stays inactive when every probe value of
/// that row is negative infinity: zeros replace that row in the known base row and in the evaluated
/// values before the core assembly, and its derivative row stays zero. Otherwise it is unavailable.
/// A step or a derivative that leaves the finite range (a `Numerical` error of the core plan) is
/// also unavailable, as on the nominal path. A retained record keeps the raw negative-infinite
/// values of an inactive row. Return None also for a denied batch.
fn general_numeric_rows(
    point: &Array1<f64>,
    base: &Array1<f64>,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    offsets: &Array1<f64>,
    evaluate: &mut RowEvaluator<'_>,
) -> Result<Option<RecordedDerivative<Array2<f64>>>> {
    let inactive: Vec<bool> = base.iter().map(|v| *v == f64::NEG_INFINITY).collect();
    let known = Array1::from_iter(
        base.iter()
            .zip(&inactive)
            .map(|(v, &skip)| if skip { 0.0 } else { *v }),
    );
    let mut checked = |rows: ArrayView2<'_, f64>| -> Result<Option<Array2<f64>>> {
        let Some(mut values) = evaluate(rows)? else {
            return Ok(None);
        };
        if values.dim() != (rows.nrows(), base.len()) {
            return Err(DesignOptError::Evaluation(
                "physical derivative batch has an invalid output shape".into(),
            ));
        }
        for (i, &skip) in inactive.iter().enumerate() {
            let mut column = values.column_mut(i);
            if skip {
                // An inactive row stays inactive only when every probe value stays negative
                // infinity. A finite probe has no finite base to difference against.
                if column.iter().any(|v| *v != f64::NEG_INFINITY) {
                    return Ok(None);
                }
                column.fill(0.0);
            } else if column.iter().any(|v| !v.is_finite()) {
                return Ok(None);
            }
        }
        Ok(Some(values))
    };
    let result = general_stencil_derivative(
        point,
        Some(bounds),
        DerivativeOrder::Jacobian,
        controls,
        offsets,
        known,
        &mut checked,
    );
    // A step or a derivative outside the finite range is unavailable, as on the nominal path.
    let Some(mut record) = (match result {
        Ok(record) => record,
        Err(DesignOptError::Numerical(_)) => None,
        Err(error) => return Err(error),
    }) else {
        return Ok(None);
    };
    let (_, outputs, n) = record.jacobian.dim();
    let value = record
        .jacobian
        .clone()
        .into_shape_with_order((outputs, n))
        .expect("one sample");
    for (i, &skip) in inactive.iter().enumerate() {
        if skip && record.function_values.nrows() > 0 {
            record.function_values.column_mut(i).fill(f64::NEG_INFINITY);
        }
    }
    Ok(Some(RecordedDerivative {
        value,
        record: controls.retain_record.then_some(record),
    }))
}

/// Combine physical derivatives with fixed multipliers to form the original Lagrangian gradient.
fn lagrangian_gradient(
    derivatives: &ModelDerivatives,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
) -> Array1<f64> {
    &derivatives.objective
        + &derivatives.inequality.t().dot(inequality)
        + derivatives.equality.t().dot(equality)
}

/// Build affine residual constraints for a bounded displacement, omitting inactive infinite inequalities.
fn linearized_constraints(
    value: &ModelPoint,
    derivatives: &ModelDerivatives,
) -> Result<(LinearConstraints, Vec<usize>)> {
    let active: Vec<usize> = value
        .residuals
        .inequality
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.is_finite().then_some(i))
        .collect();
    let n = value.point.len();
    let mut inequality = Array2::zeros((active.len(), n));
    let mut rhs = Array1::zeros(active.len());
    for (row, &source) in active.iter().enumerate() {
        inequality
            .row_mut(row)
            .assign(&derivatives.inequality.row(source));
        rhs[row] = -value.residuals.inequality[source];
    }
    Ok((
        LinearConstraints::new(
            inequality,
            rhs,
            derivatives.equality.clone(),
            -&value.residuals.equality,
        )?,
        active,
    ))
}

/// Sum positive inequality residuals and absolute equality residuals for exact-penalty merit models.
fn l1_violation(value: &ConstraintResiduals) -> f64 {
    value
        .inequality
        .iter()
        .map(|c| c.max(0.0))
        .chain(value.equality.iter().map(|h| h.abs()))
        .sum()
}

/// Build finite physical move bounds. A supplied callback overrides both built-in selections.
fn slp_move_bounds(
    point: &Array1<f64>,
    allowance: f64,
    bounds: &PointBounds,
    relative: bool,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<ProgramBounds> {
    let (lower, upper) = if let Some(provider) = callbacks.move_limits.as_deref_mut() {
        let selected = provider(point.view(), allowance, bounds)?;
        (selected.lower().clone(), selected.upper().clone())
    } else {
        let distance = Array1::from_iter((0..point.len()).map(|j| {
            allowance
                * if relative {
                    point[j].abs().max(1.0)
                } else {
                    bounds.upper()[j] - bounds.lower()[j]
                }
        }));
        (
            Array1::from_iter(
                (0..point.len()).map(|j| (point[j] - distance[j]).max(bounds.lower()[j])),
            ),
            Array1::from_iter(
                (0..point.len()).map(|j| (point[j] + distance[j]).min(bounds.upper()[j])),
            ),
        )
    };
    if lower.len() != point.len()
        || upper.len() != point.len()
        || (0..point.len()).any(|j| {
            !lower[j].is_finite()
                || !upper[j].is_finite()
                || lower[j] < bounds.lower()[j]
                || upper[j] > bounds.upper()[j]
        })
    {
        return Err(DesignOptError::InvalidInput(
            "SLP move box must be finite, ordered, and inside the design bounds".into(),
        ));
    }
    ProgramBounds::new(lower - point, upper - point)
}

/// Solve an elastic LP in variables [d,t,u,v], returning the design step and complete result.
///
/// The program minimizes `g' d + w * (sum(t) + sum(u) + sum(v))` subject to `c + J_c d <= t`, `h + J_h d = u - v`,
/// `t, u, v >= 0`, the elastic upper bounds below, and the move box `bounds` in step coordinates. With an infinite
/// `weight` it minimizes the violation `sum(t) + sum(u) + sum(v)` alone. Inactive negative-infinite inequalities have
/// no row. The elastic variables absorb any linearized violation, so the program is feasible, and the finite move box
/// and the positive elastic costs give it a finite optimum.
///
/// Elastic bounds: the elastic variables of the linearized row `r(d) = A_i d - b_i` (`b = -c`, or `-h` for an
/// equality) have the upper bound `2 * (|b_i| + sum_j |A_ij| * max(|lower_j|, |upper_j|))` over the move box. The sum
/// in parentheses bounds `|r(d)|` for every `d` in the box, and the factor two leaves room for the rounding of that sum.
/// The elastic costs are positive, so every optimum sets `t = max(0, r(d))`, `u = max(0, r(d))`, and `v = max(0, -r(d))`,
/// which lie inside these bounds. The bounds therefore keep every optimum. A variable stays unbounded above when its
/// bound, or its bound times its cost (`weight`, or one for an infinite `weight`), is not finite.
///
/// Theory: the bounds give each elastic column of the simplex a finite movement limit. The weak-duality bound of the
/// simplex charges a negative residual cost times that limit. Without a limit, a rounding-level negative residual cost
/// leaves no finite dual bound: an objective slope just above the penalty weight gives such a cost on an elastic column,
/// and the simplex then reports `NumericalError` for an optimal tableau. The simplex also scales a bounded column by its
/// bound width, so the scaled cost of an elastic column is its cost times its bound. An overflowing scaled cost would make
/// `simplex` return an error, so such a variable keeps no bound and is solved as an unbounded column.
/// A supplied `linear_solver` receives the bounded program.
fn elastic_step(
    value: &ModelPoint,
    derivative: &ModelDerivatives,
    bounds: &ProgramBounds,
    weight: f64,
    options: &SlpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    calls: &mut ModelCalls<'_, '_>,
) -> Result<(Option<Array1<f64>>, ProgramResult)> {
    let (affine, _) = linearized_constraints(value, derivative)?;
    let n = value.point.len();
    let mi = affine.inequality_rhs.len();
    let me = affine.equality_rhs.len();
    let size = n + mi + 2 * me;
    let linear = Array1::from_iter((0..size).map(|j| {
        if j < n {
            if weight.is_infinite() {
                0.0
            } else {
                derivative.objective[j]
            }
        } else if weight.is_infinite() {
            1.0
        } else {
            weight
        }
    }));
    let lower = Array1::from_iter(
        bounds
            .lower
            .iter()
            .copied()
            .chain(std::iter::repeat_n(0.0, size - n)),
    );
    // The largest residual magnitude of each linearized row in the move box bounds its elastic variables.
    let reach = Array1::from_iter(
        bounds
            .lower
            .iter()
            .zip(&bounds.upper)
            .map(|(lower, upper)| lower.abs().max(upper.abs())),
    );
    let row_reach = |matrix: &Array2<f64>, rhs: &Array1<f64>, row: usize| -> f64 {
        let range: f64 = matrix
            .row(row)
            .iter()
            .zip(&reach)
            .map(|(a, r)| a.abs() * r)
            .sum();
        2.0 * (rhs[row].abs() + range)
    };
    let elastic_cost = if weight.is_infinite() { 1.0 } else { weight };
    let elastic_bound = |bound: f64| -> f64 {
        // The simplex scales a bounded column by its bound, so the scaled cost is cost * bound.
        if bound.is_finite() && (elastic_cost * bound).is_finite() {
            bound
        } else {
            f64::INFINITY
        }
    };
    let inequality_bounds = (0..mi).map(|i| {
        elastic_bound(row_reach(
            &affine.inequality_matrix,
            &affine.inequality_rhs,
            i,
        ))
    });
    let equality_bounds: Vec<f64> = (0..me)
        .map(|i| elastic_bound(row_reach(&affine.equality_matrix, &affine.equality_rhs, i)))
        .collect();
    let upper = Array1::from_iter(
        bounds
            .upper
            .iter()
            .copied()
            .chain(inequality_bounds)
            .chain(equality_bounds.iter().copied())
            .chain(equality_bounds.iter().copied()),
    );
    let mut program = LinearProgram::new(linear, ProgramBounds::new(lower, upper)?)?;
    let mut inequality = Array2::zeros((mi, size));
    let mut equality = Array2::zeros((me, size));
    for i in 0..mi {
        for j in 0..n {
            inequality[(i, j)] = affine.inequality_matrix[(i, j)];
        }
        inequality[(i, n + i)] = -1.0;
    }
    for i in 0..me {
        for j in 0..n {
            equality[(i, j)] = affine.equality_matrix[(i, j)];
        }
        equality[(i, n + mi + i)] = -1.0;
        equality[(i, n + mi + me + i)] = 1.0;
    }
    program.constraints = LinearConstraints::new(
        inequality,
        affine.inequality_rhs,
        equality,
        affine.equality_rhs,
    )?;
    calls.counts.subproblems += 1;
    let result = if let Some(solver) = callbacks.linear_solver.as_deref_mut() {
        solver.solve(&program, &options.simplex_options)?
    } else if options.retain_derivatives {
        simplex(&program, &options.simplex_options)?
    } else {
        // Without retained derivatives, the pivot records of the elastic LP keep no tableau.
        simplex(
            &program,
            &SimplexOptions {
                retain_tableau: false,
                ..options.simplex_options.clone()
            },
        )?
    };
    if !result.success {
        return Ok((None, result));
    }
    if result.point.len() != size || result.point.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "SLP solver must return one finite value per elastic LP variable".into(),
        ));
    }
    Ok((
        Some(Array1::from_iter(result.point.iter().take(n).copied())),
        result,
    ))
}

/// Evaluate the original residual linearization at one displacement.
fn linear_violation(value: &ModelPoint, derivative: &ModelDerivatives, step: &Array1<f64>) -> f64 {
    let c = &value.residuals.inequality + derivative.inequality.dot(step);
    let h = &value.residuals.equality + derivative.equality.dot(step);
    c.iter()
        .map(|v| v.max(0.0))
        .chain(h.iter().map(|v| v.abs()))
        .sum()
}

/// Run elastic sequential linear programming (SLP) with feasibility steering and actual/predicted merit-ratio acceptance.
/// Use physical callbacks and finite move boxes inside the supplied point bounds.
/// Return the accepted endpoint and retain any failed elastic LP with an outer NumericalError status.
///
/// Steering at an infeasible design compares the linearized violation `v` of a step with the
/// tolerance. A step with `v <= tolerance` is feasible for every best reachable violation, so the
/// violation-only LP (infinite weight) runs only in the first steering pass of a trial with
/// `v > tolerance`. Later passes of the same trial reuse its value.
fn slp_impl(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SlpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    let controls = &options.common;
    let check = options.final_check();
    validate_problem(initial_point, bounds, constraints)?;
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: controls.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut point = initial_point.to_owned();
    let endpoint = calls.evaluate(&point)?;
    let initial_objective = endpoint.objective();
    let mut current = endpoint.complete();
    let initial = current.clone();
    let mut initial_gradient = None;
    let mut move_limit = options.move_limit;
    let mut weight = options.initial_penalty_weight;
    let mut reference_slope = None;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut status = OptimizationStatus::MaxIterations;
    let lambda = Array1::zeros(calls.constraints.tolerances.inequality.len());
    let mu = Array1::zeros(calls.constraints.tolerances.equality.len());
    let mut failed = None;
    // Derivatives of the last completed iteration, with the design where they were taken.
    let mut last_derivatives: Option<(Array1<f64>, ModelDerivatives)> = None;
    'outer: for iteration in 1..=controls.max_iterations {
        let Some(value) = &current else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        let gradient_step = CoordinateControl::Scalar(controls.gradient_step);
        let jacobian_step = CoordinateControl::Scalar(controls.jacobian_step);
        let Some(mut derivative) = model_derivatives_with(
            &mut calls,
            value,
            bounds,
            &check.derivatives.sweep(
                &gradient_step,
                options.gradient_relative_points.as_ref(),
                options.retain_derivative_records,
            ),
            &check.derivatives.sweep(
                &jacobian_step,
                options.jacobian_relative_points.as_ref(),
                options.retain_derivative_records,
            ),
            controls.difference_scheme,
            callbacks,
        )?
        else {
            status = if calls.budget_exhausted {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            break;
        };
        // The records of this sweep belong to this iteration's record.
        let derivative_records = (
            derivative.objective_record.take(),
            derivative.constraint_record.take(),
        );
        // The final check scales its threshold with this gradient, so a one-sided one is not kept.
        // General offsets require the central scheme, so their gradient is kept too.
        if initial_gradient.is_none() && controls.difference_scheme == DifferenceScheme::Central {
            initial_gradient = Some(derivative.objective.clone());
        }
        let violation = l1_violation(&value.residuals);
        let tolerance = calls
            .constraints
            .tolerances
            .inequality
            .iter()
            .chain(&calls.constraints.tolerances.equality)
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut rejected = 0usize;
        let mut selected = None;
        let mut zero;
        let mut reduction;
        let mut actual = 0.0;
        let step;
        let program;
        loop {
            let moves = slp_move_bounds(
                &point,
                move_limit,
                bounds,
                options.relative_move_limit,
                callbacks,
            )?;
            let (candidate, result) = elastic_step(
                value,
                &derivative,
                &moves,
                weight,
                options,
                callbacks,
                &mut calls,
            )?;
            let Some(mut candidate) = candidate else {
                // Elastic slacks ensure feasibility; finite moves bound its minimum.
                // An inner work limit is a step-computation failure, not an outer budget stop.
                status = OptimizationStatus::NumericalError;
                failed = Some((iteration, result));
                break 'outer;
            };
            let mut result = result;
            if violation > tolerance {
                // The smallest linearized violation in the move box, from the violation-only LP.
                let mut best_violation: Option<f64> = None;
                for _ in 0..10 {
                    let v = linear_violation(value, &derivative, &candidate);
                    // With `v <= tolerance` the step is feasible for every best violation:
                    // a best violation at or below the tolerance accepts it directly, and a larger
                    // one gives `violation - v > violation - best >= 0.1 * (violation - best)`.
                    let feasible = if v <= tolerance {
                        true
                    } else {
                        let best = match best_violation {
                            Some(best) => best,
                            None => {
                                let (best, best_result) = elastic_step(
                                    value,
                                    &derivative,
                                    &moves,
                                    f64::INFINITY,
                                    options,
                                    callbacks,
                                    &mut calls,
                                )?;
                                let Some(best) = best else {
                                    status = OptimizationStatus::NumericalError;
                                    failed = Some((iteration, best_result));
                                    break 'outer;
                                };
                                *best_violation.insert(linear_violation(value, &derivative, &best))
                            }
                        };
                        if best <= tolerance {
                            false
                        } else {
                            violation - v >= 0.1 * (violation - best)
                        }
                    };
                    let decrease =
                        weight * violation - (derivative.objective.dot(&candidate) + weight * v);
                    if feasible && decrease >= 0.05 * weight * (violation - v) {
                        break;
                    }
                    weight *= 10.0;
                    if !weight.is_finite() {
                        status = OptimizationStatus::NumericalError;
                        break 'outer;
                    }
                    let (next, r) = elastic_step(
                        value,
                        &derivative,
                        &moves,
                        weight,
                        options,
                        callbacks,
                        &mut calls,
                    )?;
                    let Some(next) = next else {
                        status = OptimizationStatus::NumericalError;
                        failed = Some((iteration, r));
                        break 'outer;
                    };
                    candidate = next;
                    result = r;
                }
            }
            let v = linear_violation(value, &derivative, &candidate);
            reduction = weight * violation - (derivative.objective.dot(&candidate) + weight * v);
            let scale = value.objective.abs()
                + derivative
                    .objective
                    .iter()
                    .zip(&candidate)
                    .map(|(g, d)| g.abs() * d.abs())
                    .sum::<f64>()
                + weight * (violation + v);
            let reference = Array2::from_shape_fn((2, point.len()), |(i, j)| {
                point[j] + if i == 0 { 0.0 } else { candidate[j] }
            });
            zero = crate::differentiation::is_negligible_step(candidate.view(), reference.view())?
                .0
                || reduction <= 10.0 * f64::EPSILON * scale;
            let slope = if zero {
                0.0
            } else {
                reduction / candidate.iter().fold(0.0_f64, |a, d| a.max(d.abs()))
            };
            let reference = *reference_slope.get_or_insert(slope);
            if zero {
                step = Array1::zeros(point.len());
                program = result;
                break;
            }
            let trial = bounds.clip((&point + &candidate).view())?;
            let Some(next) = calls.evaluate(&trial)?.complete() else {
                status = OptimizationStatus::MaxEvaluations;
                break 'outer;
            };
            let trial_merit = if next.rejected() {
                f64::INFINITY
            } else {
                next.objective + weight * l1_violation(&next.residuals)
            };
            actual = value.objective + weight * violation - trial_merit;
            let ratio = actual / reduction;
            if ratio >= 0.75 {
                move_limit = (move_limit / options.move_limit_update).min(options.move_limit);
            } else if ratio < 0.25 {
                move_limit *= options.move_limit_update;
            }
            if ratio >= 0.1 {
                step = candidate;
                selected = Some(next);
                program = result;
                break;
            }
            rejected += 1;
            actual = 0.0;
            if move_limit < options.minimum_move_limit {
                zero = slope <= options.optimality_tolerance * reference.max(1.0);
                if !zero {
                    status = OptimizationStatus::NoFeasibleStep;
                    break 'outer;
                }
                step = Array1::zeros(point.len());
                program = result;
                break;
            }
        }
        let next = selected.unwrap_or_else(|| value.clone());
        let criterion = if let Some(rule) = callbacks.convergence.as_deref_mut() {
            rule(&ConvergenceState {
                iteration,
                point: next.point.view(),
                starting_point: value.point.view(),
                objective_value: next.objective,
                starting_objective_value: value.objective,
                tolerance: callbacks
                    .convergence_tolerance
                    .unwrap_or(options.objective_tolerance),
                constraints: Some(&next.residuals),
            })
        } else {
            objective_change_within_tolerance(
                value.objective,
                next.objective,
                options.objective_tolerance,
                options.objective_relative_tolerance,
            )?
        };
        let feasible = next.residuals.feasible(&calls.constraints.tolerances)?;
        // Derivative copies serve only a retained record or a progress callback.
        let record_derivatives =
            options.retain_derivatives && (keeps_records(controls) || progress.is_some());
        let diagnostic = SlpDiagnostics {
            move_limit,
            penalty_weight: weight,
            merit_value: next.objective + weight * l1_violation(&next.residuals),
            predicted_merit_reduction: reduction,
            actual_merit_reduction: actual,
            rejected_trials: rejected,
            step,
        };
        let record = ConstrainedIteration {
            diagnostics: None,
            gradient_record: derivative_records.0,
            constraint_jacobian_record: derivative_records.1,
            hessian_record: None,
            iteration,
            point: next.point.clone(),
            objective_value: next.objective,
            constraints: next.residuals.clone(),
            constraint_violation: next.residuals.violation(),
            stationarity: None,
            stationarity_threshold: None,
            complementarity: None,
            inequality_multipliers: lambda.clone(),
            equality_multipliers: mu.clone(),
            penalty_parameter: weight,
            duality_gap: None,
            slp: Some(diagnostic),
            sqp: None,
            augmented_lagrangian: None,
            linearization: record_derivatives.then(|| linearization_record(&point, &derivative)),
            inner_result: None,
            program_result: Some(program),
            feasible_directions: None,
            gradient_projection: None,
            approximation_result: None,
            moving_asymptotes: None,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        last_derivatives = Some((point, derivative));
        point = next.point.clone();
        current = Some(next);
        n_iterations = iteration;
        let stopped = progress.as_mut().is_some_and(|p| p(&record));
        if keeps_records(controls) {
            crate::results::retain_record(
                &mut history,
                record,
                controls.history_stride,
                controls.history_limit,
                |r| r.iteration,
            );
        }
        if stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if criterion && feasible {
            status = OptimizationStatus::Converged;
            break;
        }
        if zero {
            status = if criterion {
                OptimizationStatus::Infeasible
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
    }
    let evidence = qualify_stop(
        &mut calls,
        initial.as_ref(),
        current.as_ref(),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        None,
        known_derivatives(
            controls.difference_scheme,
            options.gradient_relative_points.as_ref(),
            options.jacobian_relative_points.as_ref(),
            last_derivatives.as_ref(),
        ),
    )?;
    let mut result = finish(
        &mut calls,
        point,
        current.as_ref(),
        bounds,
        status,
        evidence.as_ref().and_then(|evidence| evidence.measure),
        None,
        lambda,
        mu,
        n_iterations,
        history,
        start,
    )?;
    result.initial_objective_value = initial_objective;
    result.objective_value = result.objective_value.or(initial_objective);
    result.stationarity_threshold = evidence.as_ref().map(|evidence| evidence.threshold);
    result.stationarity_evidence = evidence;
    if let Some((iteration, failure)) = failed {
        if result.status == OptimizationStatus::NumericalError {
            result.message = format!(
                "SLP subproblem failed at iteration {iteration}: {}: {}",
                failure.status.as_str(),
                failure.message
            );
        }
        result.subproblem_failure = Some(failure);
    }
    Ok(result)
}

/// Apply the SQP positive curvature floor without modifying the stored BFGS matrix.
fn shift_curvature(matrix: &Array2<f64>, floor: f64) -> Result<(Array2<f64>, f64)> {
    let n = matrix.nrows();
    let symmetric = 0.5 * matrix + 0.5 * &matrix.t();
    if symmetric.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Nonfinite assembled SQP Hessian".into(),
        ));
    }
    let scale = symmetric.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    // Only the smallest eigenvalue is needed, so no eigenvectors are accumulated.
    let minimum = if scale == 0.0 {
        0.0
    } else {
        DMatrix::from_fn(n, n, |i, j| symmetric[(i, j)] / scale)
            .symmetric_eigenvalues()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            * scale
    };
    let floor = floor.max(100.0 * (scale.next_up() - scale));
    let shift = (floor - minimum).max(0.0);
    let mut shifted = symmetric;
    for j in 0..n {
        shifted[(j, j)] += shift;
    }
    if !shift.is_finite() || shifted.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Required SQP diagonal shift exceeds finite arithmetic".into(),
        ));
    }
    Ok((shifted, shift))
}

/// Obtain an objective or Lagrangian Hessian from the selected provider and counted probes.
/// Result of one SQP curvature request.
enum HessianOutcome {
    /// The curvature matrix of the current iterate, with the record of a numerical objective sweep.
    Matrix(Array2<f64>, Option<Box<StencilDerivativeResult>>),
    /// The evaluation budget or an inner model call ended the request.
    Exhausted,
    /// A difference probe met a rejected design, so this iterate has no new curvature.
    ProbeRejected,
}

fn sqp_hessian(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    lambda: &Array1<f64>,
    mu: &Array1<f64>,
    controls: DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<HessianOutcome> {
    let mut record = None;
    let context = if callbacks.hessian_model == ConstrainedHessianModel::Lagrangian
        && lambda.iter().chain(mu).any(|v| *v != 0.0)
    {
        ScalarContext::Lagrangian(lambda, mu)
    } else {
        ScalarContext::Objective
    };
    let matrix = if let Some(provider) = callbacks.hessian.as_deref_mut() {
        *calls.counts.analytic_hessian.get_or_insert(0) += 1;
        scalar_callback(calls, bounds, context, |scalar| {
            provider.evaluate_with_objective(scalar, value.point.view())
        })?
    } else {
        let center = if matches!(context, ScalarContext::Objective) {
            value.objective
        } else {
            let Some(center) = lagrangian(value.objective, &value.residuals, lambda, mu) else {
                return Ok(HessianOutcome::Exhausted);
            };
            center
        };
        let shared = calls.ledger.clone();
        let row_batches = calls.accepts_row_batches();
        let mut probe_rejected = false;
        let mut batch = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
            let values = if matches!(context, ScalarContext::Objective) {
                calls.objective_batch(points)?
            } else {
                let Some(values) = calls.evaluate_batch(points)? else {
                    return Ok(None);
                };
                Some(Array1::from_iter(values.iter().map(
                    |(objective, residuals)| {
                        lagrangian(*objective, residuals, lambda, mu).unwrap_or(f64::INFINITY)
                    },
                )))
            };
            // A rejected probe has no curvature, and the stencil needs finite values.
            if values
                .as_ref()
                .is_some_and(|values| values.iter().any(|v| !v.is_finite()))
            {
                probe_rejected = true;
                return Ok(None);
            }
            Ok(values)
        };
        let mut counted = CountedObjective::transformed(&mut batch, shared, None, row_batches);
        let matrix = calculate_hessian(
            &mut counted,
            &value.point,
            center,
            bounds,
            controls,
            &mut None,
        )?;
        drop(counted);
        if probe_rejected {
            return Ok(HessianOutcome::ProbeRejected);
        }
        matrix.map(|matrix| {
            record = matrix.record;
            matrix.value
        })
    };
    let Some(matrix) = matrix else {
        return Ok(HessianOutcome::Exhausted);
    };
    if matrix.dim() != (value.point.len(), value.point.len())
        || matrix.iter().any(|v| !v.is_finite())
    {
        return Err(DesignOptError::Evaluation(
            "SQP Hessian must be a finite design-sized square matrix".into(),
        ));
    }
    let scale = matrix.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let asymmetry = matrix
        .indexed_iter()
        .fold(0.0_f64, |a, ((i, j), v)| a.max((v - matrix[(j, i)]).abs()));
    if asymmetry > 1e-8 * scale {
        return Err(DesignOptError::Evaluation(
            "SQP Hessian must be symmetric".into(),
        ));
    }
    calls.counts.hessian += 1;
    Ok(HessianOutcome::Matrix(
        0.5 * &matrix + 0.5 * &matrix.t(),
        record.map(Box::new),
    ))
}

/// Compute row-wise exact-penalty merit, preserving physical rejection as infinity.
fn sqp_merit(value: &ModelPoint, inequality: &Array1<f64>, equality: &Array1<f64>) -> f64 {
    if value.rejected() {
        return f64::INFINITY;
    }
    value.objective
        + value
            .residuals
            .inequality
            .iter()
            .zip(inequality)
            .map(|(c, w)| c.max(0.0) * w)
            .sum::<f64>()
        + value
            .residuals
            .equality
            .iter()
            .zip(equality)
            .map(|(h, w)| h.abs() * w)
            .sum::<f64>()
}

/// Return the directional derivative of the row-wise L1 merit model along `direction`.
///
/// Inputs are the current observation, its derivatives, the merit weights, and a finite direction.
/// The merit is `f + sum(w max(c, 0)) + sum(e abs(h))`. Its one-sided slope along `d` is
/// `g d + sum(w s_c) + sum(e s_h)`, where a violated row gives `s_c = a d`, a row at zero gives
/// `s_c = max(a d, 0)`, and a satisfied row gives zero. An equality gives `s_h = sign(h) b d`, or
/// `abs(b d)` at zero. Here `a` and `b` are the Jacobian rows. The result needs no model call.
fn sqp_merit_slope(
    value: &ModelPoint,
    derivatives: &ModelDerivatives,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
    direction: &Array1<f64>,
) -> f64 {
    let mut slope = derivatives.objective.dot(direction);
    for (i, &c) in value.residuals.inequality.iter().enumerate() {
        let change = derivatives.inequality.row(i).dot(direction);
        if c > 0.0 {
            slope += inequality[i] * change;
        } else if c == 0.0 {
            slope += inequality[i] * change.max(0.0);
        }
    }
    for (k, &h) in value.residuals.equality.iter().enumerate() {
        let change = derivatives.equality.row(k).dot(direction);
        slope += equality[k]
            * if h == 0.0 {
                change.abs()
            } else {
                h.signum() * change
            };
    }
    slope
}

/// Validate a multiplier seed against physical row count and sign.
fn multiplier_seed(
    seed: Option<&Array1<f64>>,
    size: usize,
    inequality: bool,
) -> Result<Array1<f64>> {
    let result = seed.cloned().unwrap_or_else(|| Array1::zeros(size));
    if result.len() != size
        || result
            .iter()
            .any(|v| !v.is_finite() || (inequality && *v < 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "Initial multipliers must have finite matching rows and valid signs".into(),
        ));
    }
    Ok(result)
}

/// Return the initial SQP multipliers for the known row counts of `tolerances`.
pub(crate) fn sqp_multiplier_seeds(
    options: &SqpOptions,
    tolerances: &ConstraintTolerances,
) -> Result<(Array1<f64>, Array1<f64>)> {
    Ok((
        multiplier_seed(
            options.initial_inequality_multipliers.as_ref(),
            tolerances.inequality.len(),
            true,
        )?,
        multiplier_seed(
            options.initial_equality_multipliers.as_ref(),
            tolerances.equality.len(),
            false,
        )?,
    ))
}

/// Check custom program endpoints against the supplied model rather than trusting a provider success flag.
fn program_endpoint_valid(
    result: &ProgramResult,
    bounds: &ProgramBounds,
    constraints: &LinearConstraints,
    tolerance: f64,
) -> Result<bool> {
    let n = bounds.lower.len();
    if result.point.len() != n
        || result.point.iter().any(|v| !v.is_finite())
        || result.inequality_multipliers.len() != constraints.inequality_rhs.len()
        || result.equality_multipliers.len() != constraints.equality_rhs.len()
        || result
            .inequality_multipliers
            .iter()
            .any(|m| !m.is_finite() || *m < 0.0)
        || result.equality_multipliers.iter().any(|m| !m.is_finite())
    {
        return Err(DesignOptError::Evaluation(
            "custom program result requires finite model-sized point and original-row multipliers"
                .into(),
        ));
    }
    for j in 0..n {
        let scale = 1.0_f64
            .max(result.point[j].abs())
            .max(if bounds.lower[j].is_finite() {
                bounds.lower[j].abs()
            } else {
                0.0
            })
            .max(if bounds.upper[j].is_finite() {
                bounds.upper[j].abs()
            } else {
                0.0
            });
        if !scale.is_finite() {
            return Ok(false);
        }
        let x = result.point[j] / scale;
        if bounds.lower[j] / scale - x > tolerance || x - bounds.upper[j] / scale > tolerance {
            return Ok(false);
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
        for i in 0..rhs.len() {
            let actual = matrix.row(i).dot(&result.point);
            let scale = 1.0_f64.max(actual.abs()).max(rhs[i].abs());
            if !actual.is_finite() || !scale.is_finite() {
                return Ok(false);
            }
            let residual = actual / scale - rhs[i] / scale;
            if (if equality { residual.abs() } else { residual }) > tolerance {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Run SQP with full displacement bounds, explicit curvature policy, and respected search decisions.
fn sqp_impl(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SqpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    // Only a computed Lagrangian Hessian reads the seeds: the first BFGS iteration makes no update,
    // and the objective Hessian has no multipliers.
    let seeded = options.initial_inequality_multipliers.is_some()
        || options.initial_equality_multipliers.is_some();
    if seeded
        && (options.hessian == SqpHessian::DampedBfgs
            || callbacks.hessian_model == ConstrainedHessianModel::Objective)
    {
        return Err(DesignOptError::InvalidInput(
            "initial multipliers need the finite-difference Hessian choice and the Lagrangian Hessian model".into(),
        ));
    }
    if callbacks.hessian.is_some() && options.hessian == SqpHessian::DampedBfgs {
        return Err(DesignOptError::InvalidInput(
            "a Hessian callback needs the finite-difference Hessian choice".into(),
        ));
    }
    let controls = &options.common;
    let check = options.final_check();
    // An empty nonlinear channel leaves the same SQP model constrained by its point bounds.
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    let start = Instant::now();
    // Tolerance vectors fix the row counts, so a bad multiplier seed fails before any model call.
    if constraints.rows_known() {
        sqp_multiplier_seeds(options, &constraints.tolerances)?;
    }
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: controls.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut point = initial_point.to_owned();
    let endpoint = calls.evaluate(&point)?;
    let initial_objective = endpoint.objective();
    let mut current = endpoint.complete();
    let initial = current.clone();
    // An omitted tolerance learns its row counts from the first residual evaluation above.
    // A budget denial leaves them unknown, and no later residual evaluation can run.
    let (mut lambda, mut mu) = if calls.constraints.rows_known() {
        sqp_multiplier_seeds(options, &calls.constraints.tolerances)?
    } else {
        (Array1::zeros(0), Array1::zeros(0))
    };
    let mut initial_gradient = None;
    let mut hessian = Array2::eye(point.len());
    let mut previous: Option<(Array1<f64>, ModelDerivatives)> = None;
    let mut iw = lambda.mapv(f64::abs);
    let mut ew = mu.mapv(f64::abs);
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut status = OptimizationStatus::MaxIterations;
    let mut modifications = 0;
    let mut maximum_shift = 0.0_f64;
    let mut failed = None;
    let mut failure_message = None;
    for iteration in 1..=controls.max_iterations {
        let Some(value) = &current else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        let gradient_step = CoordinateControl::Scalar(controls.gradient_step);
        let jacobian_step = CoordinateControl::Scalar(controls.jacobian_step);
        let Some(mut derivative) = model_derivatives_with(
            &mut calls,
            value,
            bounds,
            &check.derivatives.sweep(
                &gradient_step,
                options.gradient_relative_points.as_ref(),
                options.retain_derivative_records,
            ),
            &check.derivatives.sweep(
                &jacobian_step,
                options.jacobian_relative_points.as_ref(),
                options.retain_derivative_records,
            ),
            controls.difference_scheme,
            callbacks,
        )?
        else {
            status = if calls.budget_exhausted {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            break;
        };
        // The records of this sweep belong to this iteration's record.
        let derivative_records = (
            derivative.objective_record.take(),
            derivative.constraint_record.take(),
        );
        // The final check scales its threshold with this gradient, so a one-sided one is not kept.
        // General offsets require the central scheme, so their gradient is kept too.
        if initial_gradient.is_none() && controls.difference_scheme == DifferenceScheme::Central {
            initial_gradient = Some(derivative.objective.clone());
        }
        let mut bfgs = None;
        // Only a numerical Hessian of this iteration has a record.
        let mut hessian_record = None;
        match &options.hessian {
            SqpHessian::DampedBfgs => {
                if let Some((previous_point, previous_derivative)) = &previous {
                    let (old_g, new_g) =
                        if callbacks.hessian_model == ConstrainedHessianModel::Lagrangian {
                            (
                                lagrangian_gradient(previous_derivative, &lambda, &mu),
                                lagrangian_gradient(&derivative, &lambda, &mu),
                            )
                        } else {
                            (
                                previous_derivative.objective.clone(),
                                derivative.objective.clone(),
                            )
                        };
                    let (updated, record) = damped_bfgs_hessian_update(
                        &hessian,
                        (&point - previous_point).view(),
                        (&new_g - old_g).view(),
                    )?;
                    hessian = updated;
                    bfgs = Some(record);
                }
            }
            SqpHessian::FiniteDifferences {
                step,
                relative_points,
            } => {
                // A rejected probe keeps the last curvature, initially the identity. This matrix
                // only shapes the step: the merit search and the final check stay independent of it.
                let hessian_step = CoordinateControl::Scalar(*step);
                match sqp_hessian(
                    &mut calls,
                    value,
                    bounds,
                    &lambda,
                    &mu,
                    check.derivatives.sweep(
                        &hessian_step,
                        relative_points.as_ref(),
                        options.retain_derivative_records,
                    ),
                    callbacks,
                )? {
                    HessianOutcome::Matrix(matrix, record) => {
                        hessian = matrix;
                        hessian_record = record.map(|record| *record);
                    }
                    HessianOutcome::ProbeRejected => {}
                    HessianOutcome::Exhausted => {
                        status = OptimizationStatus::MaxEvaluations;
                        break;
                    }
                }
            }
        }
        let (quadratic, shift) = match options.curvature_policy {
            SqpCurvaturePolicy::DiagonalShift => {
                shift_curvature(&hessian, options.minimum_subproblem_curvature)?
            }
            SqpCurvaturePolicy::Strict => (hessian.clone(), 0.0),
        };
        modifications += usize::from(shift > 0.0);
        maximum_shift = maximum_shift.max(shift);
        let (affine, row_map) = linearized_constraints(value, &derivative)?;
        let moves = ProgramBounds::new(bounds.lower() - &point, bounds.upper() - &point)?;
        let mut program =
            QuadraticProgram::new(0.5 * quadratic, derivative.objective.clone(), moves)?;
        program.constant = value.objective;
        program.constraints = affine;
        calls.counts.subproblems += 1;
        let zero = Array1::zeros(point.len());
        let result = if let Some(solver) = callbacks.quadratic_solver.as_deref_mut() {
            solver.solve(&program, zero.view(), &options.quadratic_program_options)?
        } else {
            solve_quadratic_program(&program, zero.view(), &options.quadratic_program_options)?
        };
        if !result.success
            || !matches!(
                result.status,
                OptimizationStatus::Optimal | OptimizationStatus::Converged
            )
        {
            status = if result.success
                && matches!(
                    result.status,
                    OptimizationStatus::MaxIterations
                        | OptimizationStatus::MaxEvaluations
                        | OptimizationStatus::Stopped
                        | OptimizationStatus::NumericalError
                ) {
                result.status
            } else if result.status == OptimizationStatus::Infeasible {
                OptimizationStatus::NoFeasibleStep
            } else {
                OptimizationStatus::NumericalError
            };
            failure_message = Some(format!(
                "SQP subproblem failed at iteration {iteration}: {}: {}",
                result.status.as_str(),
                result.message
            ));
            failed = Some(result);
            break;
        }
        if !program_endpoint_valid(
            &result,
            &program.bounds,
            &program.constraints,
            options.quadratic_program_options.feasibility_tolerance,
        )? {
            status = OptimizationStatus::NoFeasibleStep;
            failed = Some(result);
            break;
        }
        if result.point.len() != point.len()
            || result.point.iter().any(|v| !v.is_finite())
            || result.inequality_multipliers.len() != row_map.len()
            || result.equality_multipliers.len() != mu.len()
        {
            return Err(DesignOptError::Evaluation(
                "SQP solver returned invalid design or multiplier dimensions".into(),
            ));
        }
        for j in 0..point.len() {
            if result.point[j]
                < program.bounds.lower[j] - options.quadratic_program_options.feasibility_tolerance
                || result.point[j]
                    > program.bounds.upper[j]
                        + options.quadratic_program_options.feasibility_tolerance
            {
                return Err(DesignOptError::Evaluation(
                    "SQP solver returned an out-of-bounds step".into(),
                ));
            }
        }
        let mut next_lambda = Array1::zeros(lambda.len());
        for (i, &source) in row_map.iter().enumerate() {
            next_lambda[source] = result.inequality_multipliers[i];
        }
        let next_mu = result.equality_multipliers.clone();
        for (i, &l) in next_lambda.iter().enumerate() {
            let w = l.abs() + l.abs().max(1.0);
            iw[i] = if iteration == 1 {
                w
            } else {
                w.max(0.5 * (iw[i] + w))
            };
        }
        for (i, &l) in next_mu.iter().enumerate() {
            let w = l.abs() + l.abs().max(1.0);
            ew[i] = if iteration == 1 {
                w
            } else {
                w.max(0.5 * (ew[i] + w))
            };
        }
        // The subproblem checks its bounds within its tolerance. A rounding-level outward component
        // would limit the merit search to step zero, so the step is clipped to the box first.
        let step = Array1::from_shape_fn(point.len(), |j| {
            result.point[j]
                .max(bounds.lower()[j] - point[j])
                .min(bounds.upper()[j] - point[j])
        });
        let reference = Array2::from_shape_fn((2, point.len()), |(i, j)| {
            point[j] + if i == 0 { 0.0 } else { step[j] }
        });
        let (negligible, norm, _) =
            crate::differentiation::is_negligible_step(step.view(), reference.view())?;
        let zero_step = negligible
            || (0..point.len()).all(|j| {
                let width = bounds.upper()[j] - bounds.lower()[j];
                step[j].abs()
                    <= 10.0
                        * options.quadratic_program_options.optimality_tolerance
                        * if width.is_finite() && width > 0.0 {
                            width
                        } else {
                            1.0
                        }
            });
        let mut search = None;
        let mut rejected = false;
        let mut zero_rejection = false;
        let mut step_size = 0.0;
        let direction = if zero_step {
            Array1::zeros(point.len())
        } else if options.normalize_direction {
            &step / norm
        } else {
            step.clone()
        };
        let mut next = value.clone();
        if !zero_step {
            let maximum = if options.normalize_direction {
                norm
            } else {
                1.0
            };
            let start_merit = sqp_merit(value, &iw, &ew);
            // A rejected last trial at step zero found no lower merit, so the stopping rule may still
            // decide. The native search reports that step directly, so history retention cannot change it.
            let mut last_trial_step = None;
            let outcome = {
                let mut merit = |x: ArrayView1<'_, f64>| -> Result<f64> {
                    validate_point(x, bounds)?;
                    let v = calls.evaluate(&x.to_owned())?.complete().ok_or_else(|| {
                        DesignOptError::Evaluation("SQP merit budget exhausted".into())
                    })?;
                    Ok(finite_merit(sqp_merit(&v, &iw, &ew)).0)
                };
                if let Some(provider) = callbacks.line_search.as_deref_mut() {
                    provider.search(&mut merit, point.view(), direction.view(), maximum)
                } else {
                    match &options.line_search_options {
                        crate::line_search::LineSearchOptions::StrongWolfe(_)
                        | crate::line_search::LineSearchOptions::ApproximateWolfe(_) => {
                            unreachable!(
                                "SQP rejects smooth Wolfe policies before evaluating the model"
                            )
                        }
                        crate::line_search::LineSearchOptions::GoldenSection(golden) => {
                            crate::line_search::golden_section_search(
                                &mut merit,
                                point.view(),
                                direction.view(),
                                maximum,
                                Some(bounds),
                                golden,
                                Some(start_merit),
                            )
                            .map(|search| {
                                last_trial_step = Some(search.last_trial_step);
                                search.into()
                            })
                        }
                        crate::line_search::LineSearchOptions::Armijo(armijo) => {
                            let slope = sqp_merit_slope(value, &derivative, &iw, &ew, &direction);
                            // A nonfinite model slope lets the search estimate the slope by differences.
                            crate::line_search::backtracking_search(
                                &mut merit,
                                point.view(),
                                direction.view(),
                                maximum,
                                Some(bounds),
                                slope.is_finite().then_some(slope),
                                armijo,
                                Some(start_merit),
                            )
                            .map(|search| {
                                last_trial_step = Some(search.last_trial_step);
                                search.into()
                            })
                        }
                    }
                }
            };
            if calls.budget_exhausted {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            let outcome: crate::LineSearchResult = outcome?;
            if !outcome.step_size.is_finite()
                || outcome.step_size < 0.0
                || outcome.step_size > maximum
            {
                return Err(DesignOptError::Evaluation(
                    "SQP line-search step must lie in its finite interval".into(),
                ));
            }
            rejected = !outcome.converged;
            zero_rejection = rejected
                && last_trial_step.map_or_else(
                    || {
                        outcome
                            .iterations
                            .last()
                            .is_some_and(|r| r.step_size == 0.0 && r.objective_value.is_some())
                    },
                    |step| step == 0.0,
                );
            step_size = if rejected { 0.0 } else { outcome.step_size };
            if !rejected {
                let candidate = bounds.clip((&point + step_size * &direction).view())?;
                // A native search accepts only its last sample. That sample used the same clipped
                // point arithmetic, so its observation is the endpoint. A custom search can return
                // a step that it did not evaluate last, so its endpoint is evaluated again.
                let reused = callbacks
                    .line_search
                    .is_none()
                    .then(|| {
                        calls
                            .latest
                            .as_ref()
                            .filter(|latest| latest.point == candidate)
                    })
                    .flatten()
                    .cloned();
                let endpoint = if let Some(endpoint) = reused {
                    endpoint
                } else {
                    let Some(endpoint) = calls.evaluate(&candidate)?.complete() else {
                        status = OptimizationStatus::MaxEvaluations;
                        break;
                    };
                    endpoint
                };
                if endpoint.rejected() {
                    status = OptimizationStatus::NoFeasibleStep;
                    break;
                }
                next = endpoint;
            }
            search = Some(outcome);
        }
        let criterion = if let Some(rule) = callbacks.convergence.as_deref_mut() {
            rule(&ConvergenceState {
                iteration,
                point: next.point.view(),
                starting_point: value.point.view(),
                objective_value: next.objective,
                starting_objective_value: value.objective,
                tolerance: callbacks
                    .convergence_tolerance
                    .unwrap_or(options.objective_tolerance),
                constraints: Some(&next.residuals),
            })
        } else {
            objective_change_within_tolerance(
                value.objective,
                next.objective,
                options.objective_tolerance,
                options.objective_relative_tolerance,
            )?
        };
        let feasible = next.residuals.feasible(&calls.constraints.tolerances)?;
        // Derivative copies serve only a retained record or a progress callback.
        let record_derivatives =
            options.retain_derivatives && (keeps_records(controls) || progress.is_some());
        let diagnostic = SqpDiagnostics {
            starting_point: point.clone(),
            search_direction: direction,
            step_size,
            line_search: search,
            curvature_shift: shift,
            curvature_matrix: record_derivatives.then(|| hessian.clone()),
            bfgs_update: bfgs,
            inequality_weights: iw.clone(),
            equality_weights: ew.clone(),
        };
        let record = ConstrainedIteration {
            diagnostics: None,
            gradient_record: derivative_records.0,
            constraint_jacobian_record: derivative_records.1,
            hessian_record,
            iteration,
            point: next.point.clone(),
            objective_value: next.objective,
            constraints: next.residuals.clone(),
            constraint_violation: next.residuals.violation(),
            stationarity: None,
            stationarity_threshold: None,
            complementarity: None,
            inequality_multipliers: next_lambda.clone(),
            equality_multipliers: next_mu.clone(),
            penalty_parameter: 0.0,
            duality_gap: None,
            slp: None,
            sqp: Some(diagnostic),
            augmented_lagrangian: None,
            linearization: record_derivatives.then(|| linearization_record(&point, &derivative)),
            inner_result: None,
            program_result: Some(result),
            feasible_directions: None,
            gradient_projection: None,
            approximation_result: None,
            moving_asymptotes: None,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        previous = Some((point, derivative));
        point = next.point.clone();
        current = Some(next);
        lambda = next_lambda;
        mu = next_mu;
        n_iterations = iteration;
        let stopped = progress.as_mut().is_some_and(|p| p(&record));
        if keeps_records(controls) {
            crate::results::retain_record(
                &mut history,
                record,
                controls.history_stride,
                controls.history_limit,
                |r| r.iteration,
            );
        }
        if stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if criterion && feasible && (!rejected || zero_rejection) {
            status = OptimizationStatus::Converged;
            break;
        }
        if rejected {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        if zero_step {
            status = if criterion {
                OptimizationStatus::Infeasible
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
    }
    let evidence = qualify_stop(
        &mut calls,
        initial.as_ref(),
        current.as_ref(),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        None,
        known_derivatives(
            controls.difference_scheme,
            options.gradient_relative_points.as_ref(),
            options.jacobian_relative_points.as_ref(),
            previous.as_ref(),
        ),
    )?;
    let mut result = finish(
        &mut calls,
        point,
        current.as_ref(),
        bounds,
        status,
        evidence.as_ref().and_then(|evidence| evidence.measure),
        None,
        lambda,
        mu,
        n_iterations,
        history,
        start,
    )?;
    result.initial_objective_value = initial_objective;
    result.objective_value = result.objective_value.or(initial_objective);
    result.stationarity_threshold = evidence.as_ref().map(|evidence| evidence.threshold);
    result.stationarity_evidence = evidence;
    result.curvature_modification_count = modifications;
    result.maximum_curvature_shift = maximum_shift;
    result.subproblem_failure = failed;
    if let Some(message) = failure_message {
        result.message = message;
    }
    Ok(result)
}

/// Minimize smooth constrained objectives with elastic sequential linear programming.
///
/// Supply one finite initial point, point bounds, physical residual callbacks, and sequential controls.
/// Return accepted physical endpoints, elastic-model evidence, callback counts, and optional history.
/// Feasibility steering increases exact-penalty weights when the current design is infeasible.
/// A trial solves the violation-only elastic LP only when its weighted step leaves linearized violation above the tolerance.
/// Actual/predicted merit ratios adapt finite move boxes. A final feasible-direction LP qualifies convergence.
/// Infinite global bounds are valid when relative moves or a custom callback produce a finite move box.
/// A failed elastic LP returns NumericalError at the last accepted design.
/// A zero step at an infeasible design returns `Infeasible` when the stopping rule passes, else
/// `NoFeasibleStep`; this is a termination signal, not an infeasibility proof.
/// Its finite move box bounds the minimum, and nonnegative slack variables ensure feasibility.
/// The result's subproblem_failure retains the failed LP status and message, including independent work limits.
pub fn sequential_linear_programming(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SlpOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    slp_impl(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Minimize smooth constrained objectives with sequential quadratic programming.
///
/// Supply a finite initial point, possibly infinite point bounds, physical callbacks, and curvature controls.
/// Return accepted endpoints, curvature/search diagnostics, failed subproblem evidence, counts, and optional history.
/// Empty nonlinear channels select the same bound-only SQP model; no residual row is synthesized.
/// Solve full displacement models with hard affine residual constraints. Apply the chosen curvature policy.
/// Damped BFGS is optional. Both secant gradients use the newest multipliers.
/// `line_search_options` selects the merit search: golden section by default, or Armijo backtracking.
/// A built-in search evaluates its accepted step last, and that observation is the new design.
/// A custom `line_search` endpoint is evaluated again.
/// Explicit line-search rejection retains the design. A final feasible-direction LP qualifies a stopping claim.
/// An infeasible QP linearization or a rejected line search returns `NoFeasibleStep`; another failed QP
/// returns `NumericalError`, and `subproblem_failure` keeps it. A zero step at an infeasible design
/// returns `Infeasible` when the stopping rule passes.
pub fn sequential_quadratic_programming(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SqpOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    sqp_impl(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Acceptance rule for the method of moving asymptotes (MMA).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MmaGlobalization {
    /// Solve one subproblem per outer iteration.
    #[default]
    None,
    /// Increase curvature only for rows that underestimate and repeat the solve.
    Conservative,
}

impl MmaGlobalization {
    /// Every rule in declaration order.
    pub const ALL: [Self; 2] = [Self::None, Self::Conservative];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Conservative => "conservative",
        }
    }

    /// Parse the shared name under the rule of [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|rule| designopt_core::choice_names::choice_name_matches(name, rule.as_str()))
    }
}
designopt_core::assert_choice_names!(MmaGlobalization);

/// Shape of the separable objective and constraint approximations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MmaApproximation {
    /// Reciprocal terms and an interior-point solve.
    #[default]
    Mma,
    /// Scaled quadratic terms and a projected Newton solve of the dual.
    Quadratic,
}

impl MmaApproximation {
    /// Every model in declaration order.
    pub const ALL: [Self; 2] = [Self::Mma, Self::Quadratic];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mma => "mma",
            Self::Quadratic => "quadratic",
        }
    }

    /// Parse the shared name under the rule of [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|model| designopt_core::choice_names::choice_name_matches(name, model.as_str()))
    }
}
designopt_core::assert_choice_names!(MmaApproximation);

/// Options of Svanberg's 2007 Method of Moving Asymptotes (MMA).
#[derive(Clone, Debug)]
pub struct MovingAsymptotesOptions {
    /// Work limits, derivative steps, and history controls.
    /// Default: [`ConstrainedOptions::default`] with `max_iterations: 1000`.
    pub common: ConstrainedOptions,
    /// Initial pole distance in design widths, positive and finite. Default: `1.0`.
    pub initial_asymptote_fraction: f64,
    /// Contraction factor in `(0,1]`; one keeps the pole distance fixed. Default: `0.7`.
    pub asymptote_update: f64,
    /// Nonnegative exponent of relaxation `(1/update)^exponent`. Default: `0.5`.
    pub asymptote_relaxation_exponent: f64,
    /// Fraction from a pole toward the current design, strictly between zero and one.
    /// Default: `0.1`.
    pub move_limit_fraction: f64,
    /// Positive ascending minimum and maximum pole distances in design widths.
    /// Default: `(0.01, 10.0)`.
    pub asymptote_distance_bounds: (f64, f64),
    /// Nonnegative initial curvature parameter in objective or constraint units. Default `1e-2`.
    ///
    /// With width `w`, derivative `df`, and poles `L, U`, each reciprocal row uses
    /// `common = 0.001 |df| + raa0 / w`, `p = (max(df, 0) + common) (U - x)^2`, and
    /// `q = (max(-df, 0) + common) (x - L)^2` (Svanberg 2007). `common` cancels in the first
    /// derivative and adds curvature on both reciprocal sides. A larger value shortens steps.
    pub raa0: f64,
    /// Trial acceptance rule. The default [`MmaGlobalization::None`] keeps a single solve.
    /// Conservative globalization requires positive `raa0` and a stationarity check.
    /// Objective and inequality parameters start at `raa0`. Signed equality parameters start
    /// at zero. The first equality correction lies between `raa0` and `10 * raa0`.
    /// Each new outer iteration divides positive parameters by ten with floor `raa0`.
    pub globalization: MmaGlobalization,
    /// Model family. The default [`MmaApproximation::Mma`] keeps the reciprocal model.
    /// [`MmaApproximation::Quadratic`] requires [`MmaGlobalization::Conservative`].
    pub approximation: MmaApproximation,
    /// Maximum retries per conservative outer iteration, default 30. Zero checks only the first
    /// trial. Exhaustion returns `MaxIterations` at the last accepted design.
    pub max_inner_iterations: usize,
    /// Positive artificial-variable linear cost. Default: `1000.0`.
    pub artificial_linear_cost: f64,
    /// Positive artificial-variable quadratic cost. Default: `1.0`.
    pub artificial_quadratic_cost: f64,
    /// Positive final barrier parameter bound or absolute quadratic residual tolerance. Default: `1e-7`.
    pub subproblem_tolerance: f64,
    /// Positive Newton iteration limit per barrier level or per quadratic solve. Default: `200`.
    pub subproblem_max_iterations: usize,
    /// Absolute objective change between completed outer iterations. Default: `1e-6`.
    pub objective_tolerance: f64,
    /// Finite nonnegative relative partner of `objective_tolerance`. The default `0.0` keeps the absolute rule.
    ///
    /// The default stop rule passes when
    /// `|f_k - f_(k-1)| <= objective_tolerance + objective_relative_tolerance * max(|f_k|, |f_(k-1)|)`
    /// ([`objective_change_within_tolerance`]). A custom convergence callback replaces the rule and
    /// receives only the absolute tolerance.
    pub objective_relative_tolerance: f64,
    /// Final first-order check of a feasible convergence claim. A failed check turns `Converged`
    /// into `Stalled`; an incomplete check turns it into `MaxEvaluations` (a denied probe) or
    /// `NumericalError`. `None` keeps an unverified stopping claim.
    /// Default: `Some(StationarityOptions::default())`.
    pub stationarity: Option<StationarityOptions>,
    /// Positive scalar or per-variable typical magnitude of the relative steps of the iteration
    /// sweeps and the final check. Default: 1.
    ///
    /// The steps stay scalar. With finite bounds, `use_relative_step_size = true`, and
    /// `typical_x_i >= max(|lower_i|, |upper_i|)`, the physical step is the constant
    /// `step * typical_x_i` at every design inside the bounds.
    pub typical_x: CoordinateControl,
    /// Scale the steps of the iteration sweeps and the final check by `max(|x_i|, typical_x_i)`
    /// (true, the default), or use them as absolute steps.
    ///
    /// With false, every coordinate uses the one scalar step. Tradeoff: an absolute step can round
    /// away at large coordinates, which makes the derivative unavailable.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted callback batch of a derivative sweep.
    ///
    /// None (the default) admits one complete sweep per channel. `Some(k)` admits and evaluates each
    /// consecutive chunk of at most `k` rows separately, in the iteration sweeps and the final check.
    /// `Some(0)` is invalid. Tradeoff: smaller chunks let a run near its row limit spend the rows
    /// that fit, and raise the batch counts.
    pub evaluation_batch_size: Option<usize>,
    /// General stencil offsets of the objective gradients of the iterations, or None (the default).
    ///
    /// At least two distinct finite integers; they require `DifferenceScheme::Central`. The core
    /// plan fits them inside the bounds and replaces the base row with the known objective. A
    /// general stencil needs all its nodes, so a nonfinite or rejected probe value makes the
    /// derivative unavailable, without a one-sided fallback. The final check keeps the nominal
    /// central stencil. Tradeoff: more rows per gradient, and the default step suits the
    /// three-point stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General stencil offsets of the constraint Jacobians of the iterations, or None (the default).
    ///
    /// The rules of `gradient_relative_points` apply. One sweep differentiates the stacked
    /// inequality and equality residuals. An inequality row whose base value is negative infinity
    /// stays inactive (a zero row) only when all its probe values are negative infinity; any other
    /// nonfinite probe value of the sweep makes the Jacobian unavailable, without a one-sided fallback.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the finite-difference records of the iteration sweeps in the iteration records.
    ///
    /// False (the default) keeps `gradient_record` and `constraint_jacobian_record` None. The switch
    /// is independent of `retain_derivatives`: it neither sets nor depends on it. Tradeoff: a
    /// record holds about `2 n` rows of `n` coordinates per sweep; counts, iterates, and statuses do
    /// not change.
    pub retain_derivative_records: bool,
    /// Keep the derivatives of each record, default `true`.
    ///
    /// True keeps `ConstrainedIteration::linearization` (the objective gradient and both residual
    /// Jacobians of the iteration, about `n + n * (m + p)` numbers per record) and the reciprocal
    /// coefficients `MovingAsymptotesDiagnostics::positive_coefficients` and `negative_coefficients`.
    /// False sets these fields to `None`. The switch never changes the iterates, the counts, the
    /// statuses, or the stop decisions.
    pub retain_derivatives: bool,
}
impl Default for MovingAsymptotesOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 1000,
                ..Default::default()
            },
            initial_asymptote_fraction: 1.0,
            asymptote_update: 0.7,
            asymptote_relaxation_exponent: 0.5,
            move_limit_fraction: 0.1,
            asymptote_distance_bounds: (0.01, 10.0),
            raa0: 1e-2,
            globalization: MmaGlobalization::None,
            approximation: MmaApproximation::Mma,
            max_inner_iterations: 30,
            artificial_linear_cost: 1000.0,
            artificial_quadratic_cost: 1.0,
            subproblem_tolerance: 1e-7,
            subproblem_max_iterations: 200,
            objective_tolerance: 1e-6,
            objective_relative_tolerance: 0.0,
            stationarity: Some(StationarityOptions::default()),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: None,
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_derivative_records: false,
            retain_derivatives: true,
        }
    }
}
impl MovingAsymptotesOptions {
    /// Validate the derivative and check controls, coefficient curvature, asymptote motion,
    /// artificial costs, and barrier controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        validate_check_controls(
            self.objective_tolerance,
            self.objective_relative_tolerance,
            self.stationarity.as_ref(),
            &self.typical_x,
            self.evaluation_batch_size,
        )?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )?;
        positive(
            "initial_asymptote_fraction",
            self.initial_asymptote_fraction,
        )?;
        nonnegative("raa0", self.raa0)?;
        if self.approximation == MmaApproximation::Quadratic
            && self.globalization != MmaGlobalization::Conservative
        {
            return Err(DesignOptError::InvalidInput(
                "approximation='quadratic' requires globalization='conservative'.".into(),
            ));
        }
        if self.globalization == MmaGlobalization::Conservative {
            positive("raa0", self.raa0)?;
            if self.stationarity.is_none() {
                return Err(DesignOptError::InvalidInput(
                    "Conservative globalization requires a stationarity check.".into(),
                ));
            }
        }
        nonnegative(
            "asymptote_relaxation_exponent",
            self.asymptote_relaxation_exponent,
        )?;
        positive(
            "smallest asymptote distance",
            self.asymptote_distance_bounds.0,
        )?;
        positive(
            "largest asymptote distance",
            self.asymptote_distance_bounds.1,
        )?;
        if !self.asymptote_update.is_finite()
            || self.asymptote_update <= 0.0
            || self.asymptote_update > 1.0
            || !self.move_limit_fraction.is_finite()
            || self.move_limit_fraction <= 0.0
            || self.move_limit_fraction >= 1.0
            || self.asymptote_distance_bounds.0 > self.asymptote_distance_bounds.1
        {
            return Err(DesignOptError::InvalidInput(
                "Invalid MMA asymptote update, move fraction, or distance bounds".into(),
            ));
        }
        self.subproblem_options().validate()
    }
    /// Copy the independent approximation-solve controls.
    fn subproblem_options(&self) -> MmaSubproblemOptions {
        MmaSubproblemOptions {
            artificial_linear_cost: self.artificial_linear_cost,
            artificial_quadratic_cost: self.artificial_quadratic_cost,
            tolerance: self.subproblem_tolerance,
            max_iterations: self.subproblem_max_iterations,
        }
    }

    /// Return the controls of the final feasible-direction check.
    fn final_check(&self) -> FinalCheck<'_> {
        FinalCheck::new(
            &self.common,
            self.stationarity.as_ref(),
            self.use_relative_step_size,
            &self.typical_x,
            self.evaluation_batch_size,
        )
    }
}

/// Retain model diagnostics in physical coordinate order.
#[derive(Clone, Debug, serde::Serialize)]
pub struct MovingAsymptotesDiagnostics {
    /// Original objective after the accepted step minus its value before the step.
    pub objective_change: f64,
    /// Whether the original residuals meet their tolerances at the accepted point.
    pub feasible: bool,
    /// Repeated solves after the first subproblem in this outer iteration.
    pub inner_iterations: usize,
    /// One row per solve, including the first. Columns are the objective, inequalities,
    /// positive equalities, then negative equalities. Absent without a conservative solve.
    pub rho: Option<Array2<f64>>,
    /// True only for inequalities alone, an exactly feasible start, and zero artificial
    /// variables, satisfied model constraints and a nonincreasing model objective at every
    /// accepted step through this one. Absent without a conservative solve.
    pub monotonicity_verified: Option<bool>,
    /// Physical coordinate indices included in the model.
    pub free_coordinates: Vec<usize>,
    /// Physical expansion point.
    pub matching_point: Array1<f64>,
    /// Lower poles. Fixed-coordinate entries are unavailable (NaN).
    pub lower_poles: Array1<f64>,
    /// Upper poles. Fixed-coordinate entries are unavailable (NaN).
    pub upper_poles: Array1<f64>,
    /// Inclusive physical move lower bounds.
    pub move_lower: Array1<f64>,
    /// Inclusive physical move upper bounds.
    pub move_upper: Array1<f64>,
    /// Upper reciprocal coefficients `p`, objective row first, then one row per inequality. Fixed columns are zero.
    /// `None` for a quadratic model, when `MovingAsymptotesOptions::retain_derivatives` is false or every coordinate is fixed.
    pub positive_coefficients: Option<Array2<f64>>,
    /// Lower reciprocal coefficients `q` with matching row/column order and the same presence rule.
    pub negative_coefficients: Option<Array2<f64>>,
    /// Reciprocal constants or quadratic row values at the center, kept regardless of `retain_derivatives`.
    /// Negative infinity marks omitted inactive inequalities. Empty when every coordinate is fixed.
    pub constant: Array1<f64>,
}

/// Stack the objective, inequalities and both signs of the equalities in model order.
fn mma_values(point: &ModelPoint) -> Array1<f64> {
    Array1::from_iter(
        std::iter::once(point.objective)
            .chain(point.residuals.inequality.iter().copied())
            .chain(point.residuals.equality.iter().copied())
            .chain(point.residuals.equality.iter().map(|&h| -h)),
    )
}

/// Evaluate each unrelaxed model from its exact value and gradient at the center.
/// The quadratic remainder avoids subtracting nearly equal reciprocal terms at a short step.
fn centered_predictions(
    problem: &MmaSubproblem,
    center: &ModelPoint,
    trial: &Array1<f64>,
    derivatives: &ModelDerivatives,
    free: &[usize],
    equality_weights: Option<&Array2<f64>>,
) -> Array1<f64> {
    let mut predictions = mma_values(center);
    let rows = problem.constants.len();
    let me = center.residuals.equality.len();
    for (row, value) in predictions.iter_mut().enumerate() {
        let mut linear = 0.0;
        let mut remainder = 0.0;
        for (k, &j) in free.iter().enumerate() {
            let x = center.point[j];
            let z = trial[j];
            let upper = problem.upper_asymptote[k];
            let lower = problem.lower_asymptote[k];
            let step = z - x;
            let (df, p, q) = if row < rows {
                let df = if row == 0 {
                    derivatives.objective[j]
                } else {
                    derivatives.inequality[(row - 1, j)]
                };
                (
                    df,
                    problem.positive_coefficients[(row, k)],
                    problem.negative_coefficients[(row, k)],
                )
            } else {
                let i = row - rows;
                let sign = if i < me { 1.0 } else { -1.0 };
                let weight = equality_weights.map_or(0.0, |weights| weights[(i, k)]);
                (
                    sign * derivatives.equality[(i % me, j)],
                    weight * (upper - x).powi(2),
                    weight * (x - lower).powi(2),
                )
            };
            linear += df * step;
            remainder += p / (upper - z) * (step / (upper - x)).powi(2)
                + q / (z - lower) * (step / (x - lower)).powi(2);
        }
        *value += linear + remainder;
    }
    predictions
}

/// Minimize a smooth constrained scalar with Svanberg's artificial-variable MMA subproblems.
///
/// Supply a finite initial design and finite bounds. The model omits fixed coordinates.
/// Return original physical values, optional approximation diagnostics, and final
/// feasible-direction verification. Approximations need not preserve physical feasibility.
/// An explicit subproblem failure returns `NumericalError` at the last accepted design. Rounded move
/// bounds that collide with a pole or with each other return `NoRepresentableProgress`.
/// Conservative globalization also returns `NumericalError` for nonfinite model predictions,
/// nonfinite measurements or an unavailable curvature correction.
///
/// # Examples
///
/// ```
/// use designopt_point::constrained::{MmaApproximation, MmaGlobalization, MovingAsymptotesOptions};
/// let options = MovingAsymptotesOptions {
///     globalization: MmaGlobalization::Conservative,
///     approximation: MmaApproximation::Quadratic,
///     ..Default::default()
/// };
/// options.validate()?;
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn method_of_moving_asymptotes(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &MovingAsymptotesOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    method_of_moving_asymptotes_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run MMA with original derivative providers and an optional artificial-variable solver.
///
/// A subproblem's explicit failure stops before physical candidate evaluation. A successful or
/// unknown-success candidate is evaluated directly. A raw nonfinite value is an error.
/// Under `NonlinearConstraints::with_rejection`, a rejected candidate retains the last accepted endpoint.
pub fn method_of_moving_asymptotes_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &MovingAsymptotesOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    let _finite = bounds.finite_box()?;
    let controls = &options.common;
    let check = options.final_check();
    validate_problem(initial_point, bounds, constraints)?;
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: controls.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut point = initial_point.to_owned();
    let endpoint = calls.evaluate(&point)?;
    let initial_objective = endpoint.objective();
    let mut current = endpoint.complete();
    let initial = current.clone();
    let n = point.len();
    let widths = bounds.lengths();
    let free: Vec<usize> = (0..n).filter(|&j| widths[j] > 0.0).collect();
    let mut distance = &widths * options.initial_asymptote_fraction;
    let mut previous = point.clone();
    let mut previous_previous = point.clone();
    let mut history = VecDeque::new();
    let mut status = OptimizationStatus::MaxIterations;
    let mut n_iterations = 0;
    let mut initial_gradient = None;
    let mut approximation_failure = None;
    let mut lambda = Array1::zeros(calls.constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(calls.constraints.tolerances.equality.len());
    let conservative = options.globalization == MmaGlobalization::Conservative;
    let mut rho = conservative.then(|| {
        Array1::from_shape_fn(1 + lambda.len() + 2 * mu.len(), |i| {
            if i <= lambda.len() { options.raa0 } else { 0.0 }
        })
    });
    let mut monotonicity_verified = conservative
        && mu.is_empty()
        && initial
            .as_ref()
            .is_some_and(|start| start.residuals.inequality.iter().all(|&g| g <= 0.0));
    let mut correction_failure = None;
    'outer: for iteration in 1..=controls.max_iterations {
        let Some(value) = &current else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        if free.is_empty() {
            let requested = callbacks.convergence.as_deref_mut().is_none_or(|rule| {
                rule(&ConvergenceState {
                    iteration,
                    point: value.point.view(),
                    starting_point: value.point.view(),
                    objective_value: value.objective,
                    starting_objective_value: value.objective,
                    tolerance: callbacks
                        .convergence_tolerance
                        .unwrap_or(options.objective_tolerance),
                    constraints: Some(&value.residuals),
                })
            });
            let record = ConstrainedIteration {
                diagnostics: None,
                gradient_record: None,
                constraint_jacobian_record: None,
                hessian_record: None,
                iteration,
                point: point.clone(),
                objective_value: value.objective,
                constraints: value.residuals.clone(),
                constraint_violation: value.residuals.violation(),
                stationarity: None,
                stationarity_threshold: None,
                complementarity: None,
                inequality_multipliers: lambda.clone(),
                equality_multipliers: mu.clone(),
                penalty_parameter: 0.0,
                duality_gap: None,
                slp: None,
                sqp: None,
                augmented_lagrangian: None,
                linearization: None,
                inner_result: None,
                program_result: None,
                feasible_directions: None,
                gradient_projection: None,
                approximation_result: None,
                moving_asymptotes: Some(MovingAsymptotesDiagnostics {
                    objective_change: 0.0,
                    feasible: value.residuals.feasible(&calls.constraints.tolerances)?,
                    inner_iterations: 0,
                    rho: None,
                    monotonicity_verified: None,
                    free_coordinates: Vec::new(),
                    matching_point: point.clone(),
                    lower_poles: Array1::from_elem(n, f64::NAN),
                    upper_poles: Array1::from_elem(n, f64::NAN),
                    move_lower: point.clone(),
                    move_upper: point.clone(),
                    // No model exists without a free coordinate.
                    positive_coefficients: None,
                    negative_coefficients: None,
                    constant: Array1::zeros(0),
                }),
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            n_iterations = iteration;
            let stopped = progress.as_mut().is_some_and(|p| p(&record));
            if keeps_records(controls) {
                crate::results::retain_record(
                    &mut history,
                    record,
                    controls.history_stride,
                    controls.history_limit,
                    |r| r.iteration,
                );
            }
            status = if stopped {
                OptimizationStatus::Stopped
            } else if requested {
                if value.residuals.feasible(&calls.constraints.tolerances)? {
                    OptimizationStatus::Converged
                } else {
                    OptimizationStatus::Infeasible
                }
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
        let gradient_step = CoordinateControl::Scalar(controls.gradient_step);
        let jacobian_step = CoordinateControl::Scalar(controls.jacobian_step);
        let Some(mut derivative) = model_derivatives_with(
            &mut calls,
            value,
            bounds,
            &check.derivatives.sweep(
                &gradient_step,
                options.gradient_relative_points.as_ref(),
                options.retain_derivative_records,
            ),
            &check.derivatives.sweep(
                &jacobian_step,
                options.jacobian_relative_points.as_ref(),
                options.retain_derivative_records,
            ),
            controls.difference_scheme,
            callbacks,
        )?
        else {
            status = if calls.budget_exhausted {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            break;
        };
        // The records of this sweep belong to this iteration's record.
        let derivative_records = (
            derivative.objective_record.take(),
            derivative.constraint_record.take(),
        );
        // The final check scales its threshold with this gradient, so a one-sided one is not kept.
        // General offsets require the central scheme, so their gradient is kept too.
        if initial_gradient.is_none() && controls.difference_scheme == DifferenceScheme::Central {
            initial_gradient = Some(derivative.objective.clone());
        }
        for &j in &free {
            if iteration > 2 {
                let sign = |v: f64| {
                    if v > 0.0 {
                        1
                    } else if v < 0.0 {
                        -1
                    } else {
                        0
                    }
                };
                let oscillating =
                    sign(point[j] - previous[j]) != sign(previous[j] - previous_previous[j]);
                distance[j] *= if oscillating {
                    options.asymptote_update
                } else {
                    (1.0 / options.asymptote_update).powf(options.asymptote_relaxation_exponent)
                };
            }
            distance[j] = distance[j].clamp(
                options.asymptote_distance_bounds.0 * widths[j],
                options.asymptote_distance_bounds.1 * widths[j],
            );
        }
        let lower = &point - &distance;
        let upper = &point + &distance;
        if free.iter().any(|&j| {
            !lower[j].is_finite()
                || !upper[j].is_finite()
                || lower[j] >= point[j]
                || upper[j] <= point[j]
        }) {
            status = OptimizationStatus::NoRepresentableProgress;
            break;
        }
        let alpha =
            Array1::from_iter((0..n).map(|j| {
                bounds.lower()[j].max(lower[j] + options.move_limit_fraction * distance[j])
            }));
        let beta =
            Array1::from_iter((0..n).map(|j| {
                bounds.upper()[j].min(upper[j] - options.move_limit_fraction * distance[j])
            }));
        if free.iter().any(|&j| {
            !alpha[j].is_finite()
                || !beta[j].is_finite()
                || alpha[j] <= lower[j]
                || alpha[j] >= beta[j]
                || beta[j] >= upper[j]
        }) {
            // Both models require distinct asymptotes and move bounds.
            status = OptimizationStatus::NoRepresentableProgress;
            break;
        }
        let active: Vec<usize> = value
            .residuals
            .inequality
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.is_finite().then_some(i))
            .collect();
        let rows = 1 + active.len();
        if conservative && active.len() != lambda.len() {
            status = OptimizationStatus::NumericalError;
            correction_failure =
                Some("The conservative test requires finite model and trial values.");
            break;
        }
        if iteration > 1
            && let Some(parameters) = rho.as_mut()
        {
            for parameter in parameters {
                if *parameter > 0.0 {
                    *parameter = (0.1 * *parameter).max(options.raa0);
                }
            }
        }
        let mut inner_iterations = 0;
        let mut rho_history = Vec::new();
        let move_bounds = DesignBox::new(
            Array1::from_iter(free.iter().map(|&j| alpha[j])),
            Array1::from_iter(free.iter().map(|&j| beta[j])),
        )?;
        // All quadratic retries share the signed rows and distances. Only rho changes.
        let quadratic = (options.approximation == MmaApproximation::Quadratic).then(|| {
            let values = mma_values(value);
            let derivatives = Array2::from_shape_fn((values.len(), free.len()), |(row, k)| {
                let j = free[k];
                if row == 0 {
                    derivative.objective[j]
                } else if row < rows {
                    derivative.inequality[(row - 1, j)]
                } else if row < rows + mu.len() {
                    derivative.equality[(row - rows, j)]
                } else {
                    -derivative.equality[(row - rows - mu.len(), j)]
                }
            });
            mma_subproblem::QuadraticModel {
                center: Array1::from_iter(free.iter().map(|&j| point[j])),
                sigma: Array1::from_iter(
                    free.iter()
                        .map(|&j| 0.5 * (upper[j] - point[j]) + 0.5 * (point[j] - lower[j])),
                ),
                values,
                derivatives,
            }
        });
        let (reciprocal, approximation, candidate, next) = loop {
            if let Some(parameters) = &rho
                && (keeps_records(controls) || progress.is_some())
            {
                rho_history.push(parameters.clone());
            }
            let solver = callbacks
                .mma_solver
                .as_mut()
                .map(|solver| &mut **solver as &mut dyn MmaSubproblemSolver);
            calls.counts.subproblems += 1;
            let (reciprocal, approximation) = if let Some(model) = &quadratic {
                let parameters = rho
                    .as_ref()
                    .expect("quadratic models require conservative globalization");
                let solved = model.solve(
                    parameters,
                    &move_bounds,
                    &options.subproblem_options(),
                    solver,
                )?;
                (None, solved)
            } else {
                let mut p = Array2::zeros((rows, free.len()));
                let mut q = p.clone();
                let mut constants = Array1::from_iter(
                    std::iter::once(value.objective)
                        .chain(active.iter().map(|&i| value.residuals.inequality[i])),
                );
                for row in 0..rows {
                    for (column, &j) in free.iter().enumerate() {
                        let df = if row == 0 {
                            derivative.objective[j]
                        } else {
                            derivative.inequality[(active[row - 1], j)]
                        };
                        // Equal regularization cancels in p/(U-x)^2-q/(x-L)^2, preserving df.
                        let curvature = rho.as_ref().map_or(options.raa0, |r| r[row]);
                        let common = 0.001 * df.abs() + curvature / widths[j];
                        let (up, down) = if conservative {
                            (upper[j] - point[j], point[j] - lower[j])
                        } else {
                            (distance[j], distance[j])
                        };
                        p[(row, column)] = (df.max(0.0) + common) * up.powi(2);
                        q[(row, column)] = ((-df).max(0.0) + common) * down.powi(2);
                        constants[row] -= if conservative {
                            p[(row, column)] / up + q[(row, column)] / down
                        } else {
                            (p[(row, column)] + q[(row, column)]) / distance[j]
                        };
                    }
                }
                let problem = MmaSubproblem {
                    initial_point: Array1::from_iter(free.iter().map(|&j| point[j])),
                    positive_coefficients: p,
                    negative_coefficients: q,
                    constants,
                    lower_asymptote: Array1::from_iter(free.iter().map(|&j| lower[j])),
                    upper_asymptote: Array1::from_iter(free.iter().map(|&j| upper[j])),
                    bounds: move_bounds.clone(),
                    equality_initial_values: value.residuals.equality.clone(),
                    equality_gradients: Array2::from_shape_fn(
                        (value.residuals.equality.len(), free.len()),
                        |(i, k)| derivative.equality[(i, free[k])],
                    ),
                };
                let equality_weights = rho.as_ref().filter(|_| !mu.is_empty()).map(|r| {
                    Array2::from_shape_fn((2 * mu.len(), free.len()), |(i, k)| {
                        r[rows + i] / widths[free[k]]
                    })
                });
                let approximation = mma_subproblem::solve_with_equality_weights(
                    &problem,
                    &options.subproblem_options(),
                    solver,
                    equality_weights.as_ref(),
                )?;
                (Some((problem, equality_weights)), approximation)
            };
            if approximation.success == Some(false) {
                approximation_failure = Some(approximation);
                status = OptimizationStatus::NumericalError;
                break 'outer;
            }
            if quadratic.is_some() && !approximation.objective_value.is_finite() {
                status = OptimizationStatus::NumericalError;
                correction_failure = Some("The quadratic subproblem objective is nonfinite.");
                break 'outer;
            }
            let mut candidate = point.clone();
            for (k, &j) in free.iter().enumerate() {
                candidate[j] = approximation.point[k];
            }
            candidate = bounds.clip(candidate.view())?;
            let Some(next) = calls.evaluate(&candidate)?.complete() else {
                status = OptimizationStatus::MaxEvaluations;
                break 'outer;
            };
            if next.rejected() {
                status = OptimizationStatus::NoFeasibleStep;
                break 'outer;
            }
            let Some(parameters) = rho.as_mut() else {
                break (reciprocal, approximation, candidate, next);
            };
            let actual = mma_values(&next);
            let predicted = if let Some(model) = &quadratic {
                model.predictions(&approximation.point, parameters)
            } else {
                let (problem, equality_weights) = reciprocal.as_ref().expect("reciprocal model");
                centered_predictions(
                    problem,
                    value,
                    &candidate,
                    &derivative,
                    &free,
                    equality_weights.as_ref(),
                )
            };
            if actual.iter().chain(&predicted).any(|v| !v.is_finite()) {
                status = OptimizationStatus::NumericalError;
                correction_failure =
                    Some("The conservative test requires finite model and trial values.");
                break 'outer;
            }
            if predicted.iter().zip(&actual).all(|(m, f)| m >= f) {
                monotonicity_verified &=
                    approximation.artificial_variables.iter().all(|&y| y == 0.0)
                        && predicted.iter().skip(1).all(|&g| g <= 0.0)
                        && predicted[0] <= value.objective;
                break (reciprocal, approximation, candidate, next);
            }
            if inner_iterations == options.max_inner_iterations {
                status = OptimizationStatus::MaxIterations;
                correction_failure =
                    Some("The MMA inner iteration limit left a nonconservative approximation.");
                break 'outer;
            }
            // The same trial determines D for all rows. Only an underestimate needs correction.
            let d = if let Some(model) = &quadratic {
                model.distance(&approximation.point)
            } else {
                free.iter()
                    .map(|&j| {
                        let step = candidate[j] - point[j];
                        (upper[j] - lower[j]) / widths[j]
                            * (step / (upper[j] - candidate[j]))
                            * (step / (candidate[j] - lower[j]))
                    })
                    .sum::<f64>()
            };
            if !d.is_finite() || d <= 0.0 {
                status = OptimizationStatus::NumericalError;
                correction_failure =
                    Some("No finite curvature correction is available for this MMA trial.");
                break 'outer;
            }
            for (i, parameter) in parameters.iter_mut().enumerate() {
                if actual[i] > predicted[i] {
                    let delta = (actual[i] - predicted[i]) / d;
                    let raised = (1.1 * (*parameter + delta))
                        .min(10.0 * parameter.max(options.raa0))
                        .max(options.raa0);
                    if !raised.is_finite() || raised <= *parameter {
                        status = OptimizationStatus::NumericalError;
                        correction_failure =
                            Some("No finite curvature correction is available for this MMA trial.");
                        break 'outer;
                    }
                    *parameter = raised;
                }
            }
            inner_iterations += 1;
        };
        // Only the accepted trial supplies the outer record and updates the multipliers.
        lambda.fill(0.0);
        mu.fill(0.0);
        if let Some(l) = &approximation.multipliers {
            for (i, &source) in active.iter().enumerate() {
                lambda[source] = l[i];
            }
            let mi = active.len();
            let me = mu.len();
            for i in 0..me {
                mu[i] = l[mi + i] - l[mi + me + i];
            }
        }
        let feasible = next.residuals.feasible(&calls.constraints.tolerances)?;
        // The physical-order model copies serve only a retained record or a progress callback.
        let record_derivatives =
            options.retain_derivatives && (keeps_records(controls) || progress.is_some());
        let diagnostic = (keeps_records(controls) || progress.is_some()).then(|| {
            let mut full_r = Array1::from_iter(
                std::iter::once(value.objective).chain(value.residuals.inequality.iter().copied()),
            );
            let mut positive_coefficients = None;
            let mut negative_coefficients = None;
            if let Some((model, _)) = reciprocal {
                let mut full_p = Array2::zeros((1 + lambda.len(), n));
                let mut full_q = full_p.clone();
                for row in 0..rows {
                    let physical = if row == 0 { 0 } else { active[row - 1] + 1 };
                    full_r[physical] = model.constants[row];
                    for (k, &j) in free.iter().enumerate() {
                        full_p[(physical, j)] = model.positive_coefficients[(row, k)];
                        full_q[(physical, j)] = model.negative_coefficients[(row, k)];
                    }
                }
                positive_coefficients = record_derivatives.then_some(full_p);
                negative_coefficients = record_derivatives.then_some(full_q);
            }
            MovingAsymptotesDiagnostics {
                feasible,
                objective_change: next.objective - value.objective,
                inner_iterations,
                rho: rho.as_ref().map(|parameters| {
                    Array2::from_shape_fn((rho_history.len(), parameters.len()), |(i, j)| {
                        rho_history[i][j]
                    })
                }),
                monotonicity_verified: conservative.then_some(monotonicity_verified),
                free_coordinates: free.clone(),
                matching_point: point.clone(),
                lower_poles: Array1::from_iter(
                    (0..n).map(|j| if widths[j] > 0.0 { lower[j] } else { f64::NAN }),
                ),
                upper_poles: Array1::from_iter(
                    (0..n).map(|j| if widths[j] > 0.0 { upper[j] } else { f64::NAN }),
                ),
                move_lower: alpha,
                move_upper: beta,
                positive_coefficients,
                negative_coefficients,
                constant: full_r,
            }
        });
        let requested = if let Some(rule) = callbacks.convergence.as_deref_mut() {
            rule(&ConvergenceState {
                iteration,
                point: next.point.view(),
                starting_point: value.point.view(),
                objective_value: next.objective,
                starting_objective_value: value.objective,
                tolerance: callbacks
                    .convergence_tolerance
                    .unwrap_or(options.objective_tolerance),
                constraints: Some(&next.residuals),
            })
        } else {
            objective_change_within_tolerance(
                value.objective,
                next.objective,
                options.objective_tolerance,
                options.objective_relative_tolerance,
            )? && feasible
        };
        let record = ConstrainedIteration {
            diagnostics: None,
            gradient_record: derivative_records.0,
            constraint_jacobian_record: derivative_records.1,
            hessian_record: None,
            iteration,
            point: candidate.clone(),
            objective_value: next.objective,
            constraints: next.residuals.clone(),
            constraint_violation: next.residuals.violation(),
            stationarity: None,
            stationarity_threshold: None,
            complementarity: None,
            inequality_multipliers: lambda.clone(),
            equality_multipliers: mu.clone(),
            penalty_parameter: 0.0,
            duality_gap: None,
            slp: None,
            sqp: None,
            augmented_lagrangian: None,
            linearization: record_derivatives.then(|| linearization_record(&point, &derivative)),
            inner_result: None,
            program_result: None,
            feasible_directions: None,
            gradient_projection: None,
            approximation_result: Some(Box::new(approximation)),
            moving_asymptotes: diagnostic,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        previous_previous = previous;
        previous = point;
        point = candidate;
        current = Some(next);
        n_iterations = iteration;
        let stopped = progress.as_mut().is_some_and(|p| p(&record));
        if keeps_records(controls) {
            crate::results::retain_record(
                &mut history,
                record,
                controls.history_stride,
                controls.history_limit,
                |r| r.iteration,
            );
        }
        if stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if requested {
            status = if feasible {
                OptimizationStatus::Converged
            } else {
                OptimizationStatus::Infeasible
            };
            break;
        }
    }
    let evidence = qualify_stop(
        &mut calls,
        initial.as_ref(),
        current.as_ref(),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        None,
        None,
    )?;
    let mut result = finish(
        &mut calls,
        point,
        current.as_ref(),
        bounds,
        status,
        evidence.as_ref().and_then(|evidence| evidence.measure),
        None,
        lambda,
        mu,
        n_iterations,
        history,
        start,
    )?;
    result.initial_objective_value = initial_objective;
    result.objective_value = result.objective_value.or(initial_objective);
    result.stationarity_threshold = evidence.as_ref().map(|evidence| evidence.threshold);
    result.stationarity_evidence = evidence;
    if let Some(message) = correction_failure {
        result.message = message.into();
    }
    if let Some(failure) = approximation_failure {
        result.message = format!(
            "MMA subproblem solver did not report success: {}",
            failure.message
        );
        result.mma_subproblem_failure = Some(failure);
    }
    Ok(result)
}

/// Run [`sequential_linear_programming`] with derivative providers and policy hooks.
///
/// Inputs and outputs follow [`sequential_linear_programming`]. The final physical check still runs.
pub fn sequential_linear_programming_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SlpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    slp_impl(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        callbacks,
        progress,
    )
}

/// Run [`sequential_quadratic_programming`] with derivative providers and policy hooks.
///
/// Inputs and outputs follow [`sequential_quadratic_programming`]. The final physical check still
/// runs.
pub fn sequential_quadratic_programming_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SqpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    sqp_impl(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        callbacks,
        progress,
    )
}
