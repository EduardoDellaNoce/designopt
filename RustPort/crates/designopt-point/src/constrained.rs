//! Native constrained optimization with separate physical and transformed objective evidence.
//!
//! Inequalities use `c(x) <= 0`. Equalities use `h(x) = 0`.
//! Each callback evaluates one design. See `constrained.md` for algorithms and numerical limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::differentiation::Hessian;
use crate::evaluation::{
    CountedObjective, CountedScalar, box_feasible, projected_gradient_norm, validate_point,
};
use crate::line_search::LineSearch;
use crate::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, ProgramBounds, ProgramResult,
    QuadraticProgram, SimplexOptions, solve_linear_program, solve_quadratic_program,
};
use crate::{
    EvaluationCounts, Gradient, LimitedMemoryBfgsOptions, Objective, OptimizationResult,
    OptimizationStatus, PatternSearchOptions, PatternSearchResult, limited_memory_bfgs,
    pattern_search,
};

/// Maximum magnitude of a valid finite inner merit, shared by its value and chain-rule derivative.
const FINITE_MERIT_LIMIT: f64 = 1e100;

/// Store physical residuals for one design, with one entry per constraint.
///
/// Positive infinity rejects a design. Negative infinity marks an inactive inequality.
/// Equality infinities reject a design. NaN is a callback error.
#[derive(Clone, Debug, PartialEq)]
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

/// Give every physical residual its own finite, nonnegative absolute tolerance.
#[derive(Clone, Debug)]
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

/// Evaluate inequality and equality residual vectors at one finite bounded design.
///
/// Implementations can hold mutable state. Return an error for a failed model evaluation.
pub trait ConstraintCallback {
    /// Return physical residuals with the lengths specified by `ConstraintTolerances`.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals>;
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

/// Associate a stateful residual callback with physical feasibility tolerances.
pub struct NonlinearConstraints<'a> {
    callback: &'a mut dyn ConstraintCallback,
    /// Absolute physical tolerances, checked again at every public solver boundary.
    pub tolerances: ConstraintTolerances,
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
#[derive(Clone, Debug)]
pub struct CustomInnerResult {
    /// Finite candidate with one coordinate per physical box dimension.
    pub point: Array1<f64>,
    /// Actual custom stop reason. Stopped, numerical failure, and work limits propagate outward.
    pub status: OptimizationStatus,
    /// Attempted custom iterations, when the provider records them.
    pub n_iterations: Option<usize>,
    /// Optional provider explanation. Enclosing solvers independently evaluate the endpoint.
    pub message: String,
}

/// Solve a finite transformed scalar through a caller-supplied native optimizer.
pub trait ConstrainedInnerOptimizer {
    /// Return a bounded endpoint. All scalar probes use the actual enclosing hard budget.
    fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        initial_point: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        max_evaluations: Option<usize>,
    ) -> Result<CustomInnerResult>;
}

impl<F> ConstrainedInnerOptimizer for F
where
    F: FnMut(
        &mut dyn Objective,
        ArrayView1<'_, f64>,
        &DesignBox,
        Option<usize>,
    ) -> Result<CustomInnerResult>,
{
    /// Invoke the custom optimizer with the counted transformed scalar and borrowed box.
    fn minimize(
        &mut self,
        objective: &mut dyn Objective,
        initial_point: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        max_evaluations: Option<usize>,
    ) -> Result<CustomInnerResult> {
        self(objective, initial_point, bounds, max_evaluations)
    }
}

/// Replace a native linear subproblem solve while retaining independent endpoint checks.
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

/// Replace a native convex quadratic subproblem solve with the same coefficient convention.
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
    dyn FnMut(ArrayView1<'_, f64>, f64, &DesignBox) -> Result<DesignBox> + 'a;
/// Request termination from consecutive original values and actual endpoint residuals.
/// A true decision still requires physical first-order verification before success.
pub type ConstraintConvergenceCallback<'a> =
    dyn FnMut(f64, f64, &ConstraintResiduals, usize, f64) -> bool + 'a;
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

/// Describe one convex reciprocal moving-asymptotes subproblem in physical design coordinates.
///
/// Row zero is the objective. Later rows are nonpositive inequality residuals.
/// Free coordinates use `p/(U-x) + q/(x-L)`; fixed-coordinate coefficient columns must be zero.
#[derive(Clone, Debug)]
pub struct MmaSubproblem {
    /// Matching design and bounded solver start.
    pub initial_point: Array1<f64>,
    /// Nonnegative upper-pole coefficients, with shape `(1 + inequalities, dimension)`.
    pub positive_coefficients: Array2<f64>,
    /// Nonnegative lower-pole coefficients with the same shape.
    pub negative_coefficients: Array2<f64>,
    /// One finite row constant per objective or inequality. Negative infinite inequalities are inactive.
    pub constants: Array1<f64>,
    /// Lower poles, strictly below free-coordinate move bounds.
    pub lower_asymptote: Array1<f64>,
    /// Upper poles, strictly above free-coordinate move bounds.
    pub upper_asymptote: Array1<f64>,
    /// Finite move box. Fixed coordinates remain exact physical fixed values.
    pub bounds: DesignBox,
    /// Equality residuals at `initial_point`, with one entry per equality.
    pub equality_initial_values: Array1<f64>,
    /// Equality derivative rows for the affine residual model about `initial_point`.
    pub equality_gradients: Array2<f64>,
    /// Per-residual approximation tolerances. Row counts omit the objective row.
    pub tolerances: ConstraintTolerances,
}

impl MmaSubproblem {
    /// Validate convex reciprocal coefficients, bounded pole separation, affine equalities, and physical tolerances.
    pub fn validate(&self) -> Result<()> {
        validate_point(self.initial_point.view(), &self.bounds)?;
        let n = self.bounds.dimension();
        let rows = self.constants.len();
        self.tolerances.validate()?;
        if rows == 0
            || self.positive_coefficients.dim() != (rows, n)
            || self.negative_coefficients.dim() != (rows, n)
            || self.lower_asymptote.len() != n
            || self.upper_asymptote.len() != n
            || self.equality_gradients.dim() != (self.equality_initial_values.len(), n)
            || self.tolerances.inequality.len() != rows - 1
            || self.tolerances.equality.len() != self.equality_initial_values.len()
        {
            return Err(DesignOptError::InvalidInput(
                "MMA coefficient dimensions must match objective, residual rows, and box dimension"
                    .into(),
            ));
        }
        if self
            .positive_coefficients
            .iter()
            .chain(&self.negative_coefficients)
            .any(|v| !v.is_finite() || *v < 0.0)
            || !self.constants[0].is_finite()
            || self
                .constants
                .iter()
                .skip(1)
                .any(|v| v.is_nan() || *v == f64::INFINITY)
            || self
                .lower_asymptote
                .iter()
                .chain(&self.upper_asymptote)
                .chain(&self.equality_initial_values)
                .chain(&self.equality_gradients)
                .any(|v| !v.is_finite())
        {
            return Err(DesignOptError::InvalidInput("MMA coefficients must be finite and nonnegative; only inactive inequality constants may be negative infinity".into()));
        }
        for j in 0..n {
            if self.bounds.lower()[j] == self.bounds.upper()[j] {
                if self
                    .positive_coefficients
                    .column(j)
                    .iter()
                    .chain(self.negative_coefficients.column(j).iter())
                    .any(|v| *v != 0.0)
                {
                    return Err(DesignOptError::InvalidInput(
                        "fixed MMA coordinates must have zero reciprocal coefficients".into(),
                    ));
                }
            } else if self.lower_asymptote[j] >= self.bounds.lower()[j]
                || self.upper_asymptote[j] <= self.bounds.upper()[j]
            {
                return Err(DesignOptError::InvalidInput(
                    "free MMA move bounds must lie strictly inside their reciprocal poles".into(),
                ));
            }
        }
        Ok(())
    }

    /// Evaluate the reciprocal objective inside the move box, omitting fixed-coordinate reciprocal terms.
    pub fn objective(&self, point: ArrayView1<'_, f64>) -> Result<f64> {
        self.validate()?;
        validate_point(point, &self.bounds)?;
        Ok(self.row_values(point)[0])
    }

    /// Evaluate reciprocal inequalities and affine equalities at one bounded candidate.
    pub fn evaluate_constraints(&self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        self.validate()?;
        validate_point(point, &self.bounds)?;
        let rows = self.row_values(point);
        ConstraintResiduals::new(
            Array1::from_iter(rows.iter().skip(1).copied()),
            &self.equality_initial_values
                + self.equality_gradients.dot(&(&point - &self.initial_point)),
        )
    }

    /// Sum valid coefficient rows over physical free coordinates only.
    fn row_values(&self, point: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut rows = self.constants.clone();
        for row in 0..rows.len() {
            if rows[row] == f64::NEG_INFINITY {
                continue;
            }
            for j in 0..point.len() {
                if self.bounds.lower()[j] == self.bounds.upper()[j] {
                    continue;
                }
                rows[row] += self.positive_coefficients[(row, j)]
                    / (self.upper_asymptote[j] - point[j])
                    + self.negative_coefficients[(row, j)] / (point[j] - self.lower_asymptote[j]);
            }
        }
        rows
    }
}

/// Solve one native reciprocal moving-asymptotes coefficient model, with optional independent solver replacement.
///
/// Supply nonnegative reciprocal coefficients, free-coordinate poles outside a finite move box, affine equalities,
/// and residual tolerances. Objective-only models are valid. Fixed-coordinate coefficients must be zero.
/// Return original coefficient-model values, fresh feasibility, first-order evidence, multipliers, and actual check counts.
/// A custom solver's success flag cannot replace physical coefficient-model checks or override its failure status.
/// Native solves use augmented Lagrangian; custom algebraic work remains provider-owned and is not physical callback work.
pub fn mma_subproblem(
    problem: &MmaSubproblem,
    options: &AugmentedLagrangianOptions,
    solver: Option<&mut dyn MmaSubproblemSolver>,
) -> Result<ConstrainedOptimizationResult> {
    problem.validate()?;
    options.validate()?;
    let mut objective = |point: ArrayView1<'_, f64>| problem.objective(point);
    let mut residuals = |point: ArrayView1<'_, f64>| problem.evaluate_constraints(point);
    let mut constraints = NonlinearConstraints {
        callback: &mut residuals,
        tolerances: problem.tolerances.clone(),
    };
    let Some(solver) = solver else {
        return augmented_lagrangian_impl(
            &mut objective,
            problem.initial_point.view(),
            &problem.bounds,
            &mut constraints,
            options,
            &mut ConstrainedCallbacks::default(),
            None,
            true,
        );
    };
    let supplied = solver.solve(problem, options)?;
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective: &mut objective,
        constraints: &mut constraints,
        objective_limit: options.common.max_evaluations,
        constraint_limit: options.common.max_constraint_evaluations,
        counts: EvaluationCounts::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
    };
    if supplied.point.len() != problem.bounds.dimension()
        || supplied.point.iter().any(|v| !v.is_finite())
    {
        return Err(DesignOptError::Evaluation(
            "custom MMA solver must return a finite design-sized candidate".into(),
        ));
    }
    if !box_feasible(supplied.point.view(), &problem.bounds) {
        let mut failed = supplied;
        failed.status = OptimizationStatus::NoFeasibleStep;
        failed.success = false;
        failed.converged = false;
        failed.feasible = false;
        failed.final_checked = false;
        failed.objective_value = None;
        failed.final_constraints = None;
        failed.stationarity = None;
        failed.complementarity = None;
        failed.message="Custom MMA candidate lies outside its move box. No approximation solution was verified.".into();
        failed.counts = EvaluationCounts::default();
        failed.history.clear();
        return Ok(failed);
    }
    let (lambda, mu) = (
        supplied.inequality_multipliers,
        supplied.equality_multipliers,
    );
    if lambda.len() != problem.tolerances.inequality.len()
        || mu.len() != problem.tolerances.equality.len()
        || lambda.iter().any(|m| !m.is_finite() || *m < 0.0)
        || mu.iter().any(|m| !m.is_finite())
    {
        return Err(DesignOptError::Evaluation(
            "custom MMA multipliers must match physical residual dimensions and signs".into(),
        ));
    }
    let value = calls.evaluate(&supplied.point, false)?;
    let mut norm = None;
    let mut comp = None;
    let mut status = supplied.status;
    if let Some(value) = &value {
        norm = stationarity(
            &mut calls,
            value,
            &problem.bounds,
            &lambda,
            &mu,
            options.common.gradient_step,
            &mut ConstrainedCallbacks::default(),
        )?;
        comp = complementarity(&value.residuals, &lambda);
        if matches!(
            status,
            OptimizationStatus::Converged | OptimizationStatus::Optimal
        ) {
            status = if kkt_passes(value, &problem.tolerances, norm, comp, &options.common)? {
                OptimizationStatus::Converged
            } else {
                OptimizationStatus::Stalled
            };
        }
    }
    finish(
        &mut calls,
        supplied.point,
        value.as_ref(),
        &problem.bounds,
        status,
        norm,
        comp,
        lambda,
        mu,
        supplied.n_iterations,
        Vec::new(),
        &options.common,
        start,
    )
}

/// Replace the native reciprocal approximation solve with an independently checked candidate provider.
pub trait MmaSubproblemSolver {
    /// Return approximation evidence. The enclosing method checks the actual coefficient model independently.
    fn solve(
        &mut self,
        problem: &MmaSubproblem,
        options: &AugmentedLagrangianOptions,
    ) -> Result<ConstrainedOptimizationResult>;
}
impl<F> MmaSubproblemSolver for F
where
    F: FnMut(&MmaSubproblem, &AugmentedLagrangianOptions) -> Result<ConstrainedOptimizationResult>,
{
    /// Invoke the mutable reciprocal-model solver with owned coefficient data borrowed for this call.
    fn solve(
        &mut self,
        problem: &MmaSubproblem,
        options: &AugmentedLagrangianOptions,
    ) -> Result<ConstrainedOptimizationResult> {
        self(problem, options)
    }
}

/// Configure additive analytic providers and policy hooks for constrained methods.
///
/// Missing providers use native defaults. Hooks receive counted models and owned or borrowed numerical data.
/// Provider success never bypasses fresh physical feasibility, stationarity, complementarity, or hard work limits.
#[derive(Default)]
pub struct ConstrainedCallbacks<'a> {
    /// Original objective gradient, with shared `evaluate_with_objective` context support.
    pub gradient: Option<&'a mut dyn Gradient>,
    /// Physical inequality and equality Jacobians, including optional counted residual context.
    pub jacobian: Option<&'a mut dyn ConstraintJacobian>,
    /// Explicit SQP Hessian. Omission retains guarded BFGS curvature.
    pub hessian: Option<&'a mut dyn Hessian>,
    /// Actual scalar differentiated by the explicit SQP Hessian provider.
    pub hessian_model: ConstrainedHessianModel,
    /// Native linear-model replacement for sequential linear programming.
    pub linear_solver: Option<&'a mut dyn LinearSubproblemSolver>,
    /// Native convex quadratic-model replacement for sequential quadratic programming.
    pub quadratic_solver: Option<&'a mut dyn QuadraticSubproblemSolver>,
    /// Physical L1 merit search. Its selected step receives an independent physical check.
    pub line_search: Option<&'a mut dyn LineSearch>,
    /// Physical move-box replacement for sequential programming.
    pub move_limits: Option<&'a mut MoveLimitCallback<'a>>,
    /// Original-value convergence policy. A requested stop still needs physical verification.
    pub convergence: Option<&'a mut ConstraintConvergenceCallback<'a>>,
    /// Optional convergence-hook tolerance, independent of physical first-order tolerances.
    /// None supplies the common stationarity tolerance for the hook's final scalar argument.
    pub convergence_tolerance: Option<f64>,
    /// Transformed box optimizer for penalty, augmented Lagrangian, and feasible-start recovery.
    pub inner_optimizer: Option<&'a mut dyn ConstrainedInnerOptimizer>,
    /// Positive penalty-divisor update for penalty/barrier outer iterations.
    pub penalty_update: Option<&'a mut PenaltyFactorCallback<'a>>,
    /// Reciprocal approximation replacement for moving asymptotes.
    pub mma_solver: Option<&'a mut dyn MmaSubproblemSolver>,
}

impl ConstrainedCallbacks<'_> {
    /// Reject an invalid optional convergence-hook tolerance before any physical model work.
    pub fn validate(&self) -> Result<()> {
        if let Some(tolerance) = self.convergence_tolerance {
            nonnegative("convergence_tolerance", tolerance)?;
        }
        Ok(())
    }
}

impl<'a> NonlinearConstraints<'a> {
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
            tolerances,
        })
    }

    /// Evaluate one finite design and validate residual dimensions and NaN values.
    ///
    /// This standalone call has no budget. Solver-owned calls add exact callback accounting.
    pub fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        if point.is_empty() || point.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "constraint input must be a nonempty finite design".into(),
            ));
        }
        let residuals = self.callback.evaluate(point)?;
        self.tolerances.validate_residuals(&residuals)?;
        Ok(residuals)
    }
}

/// Choose a real native box optimizer for transformed constrained subproblems.
#[derive(Clone, Debug)]
pub enum ConstrainedInnerSolver {
    /// Projected limited-memory Broyden-Fletcher-Goldfarb-Shanno steps for smooth merit values.
    LimitedMemoryBfgs(LimitedMemoryBfgsOptions),
    /// Coordinate polling for finite merit values, including nonsmooth models.
    PatternSearch(PatternSearchOptions),
}

impl Default for ConstrainedInnerSolver {
    /// Use tightly solved smooth subproblems, with inner history disabled by default.
    fn default() -> Self {
        Self::LimitedMemoryBfgs(LimitedMemoryBfgsOptions {
            max_iterations: 300,
            gradient_tolerance: 1e-8,
            gradient_step: 1e-6,
            retain_history: false,
            ..Default::default()
        })
    }
}

/// Retain the actual inner method's termination and optional detailed history.
#[derive(Clone, Debug)]
pub enum ConstrainedInnerResult {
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
            Self::LimitedMemoryBfgs(r) => &r.point,
            Self::PatternSearch(r) => &r.point,
            Self::Custom(r) => &r.point,
        }
    }

    /// Return the actual inner stop reason. It never substitutes for physical verification.
    fn status(&self) -> OptimizationStatus {
        match self {
            Self::LimitedMemoryBfgs(r) => r.status,
            Self::PatternSearch(r) => r.status,
            Self::Custom(r) => r.status,
        }
    }
}

/// Configure common stopping evidence, callback budgets, and diagnostic retention.
#[derive(Clone, Debug)]
pub struct ConstrainedOptions {
    /// Maximum outer iterations. Zero only evaluates and independently checks the initial design.
    pub max_iterations: usize,
    /// Hard total objective-callback cap, including derivatives and final independent evaluation.
    pub max_evaluations: Option<usize>,
    /// Hard total residual-callback cap, including derivatives and final independent evaluation.
    pub max_constraint_evaluations: Option<usize>,
    /// Positive relative step for bound-aware numerical Lagrangian derivatives.
    pub gradient_step: f64,
    /// Nonnegative tolerance for the projected Lagrangian-gradient infinity norm.
    pub stationarity_tolerance: f64,
    /// Nonnegative tolerance for `max(abs(lambda_i * c_i))`.
    pub complementarity_tolerance: f64,
    /// Actual native inner optimizer and its options.
    pub inner_solver: ConstrainedInnerSolver,
    /// Retain outer records. Progress observation does not depend on retention.
    pub retain_history: bool,
    /// Positive outer record spacing. The first and latest records are also selected.
    pub history_stride: usize,
    /// Positive optional cap retaining the most recent selected records.
    pub history_limit: Option<usize>,
}

impl Default for ConstrainedOptions {
    /// Use 50 outer iterations and independent first-order checks with unlimited callback counts.
    fn default() -> Self {
        Self {
            max_iterations: 50,
            max_evaluations: None,
            max_constraint_evaluations: None,
            gradient_step: 1e-6,
            stationarity_tolerance: 1e-5,
            complementarity_tolerance: 1e-6,
            inner_solver: ConstrainedInnerSolver::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl ConstrainedOptions {
    /// Validate finite tolerances, numerical derivative steps, inner controls, and history limits.
    pub fn validate(&self) -> Result<()> {
        positive("gradient_step", self.gradient_step)?;
        nonnegative("stationarity_tolerance", self.stationarity_tolerance)?;
        nonnegative("complementarity_tolerance", self.complementarity_tolerance)?;
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_stride and supplied history_limit must be positive".into(),
            ));
        }
        match &self.inner_solver {
            ConstrainedInnerSolver::LimitedMemoryBfgs(o) => o.validate()?,
            ConstrainedInnerSolver::PatternSearch(o) => o.validate()?,
        }
        Ok(())
    }
}

/// Select squared exterior penalties or a strict logarithmic inequality barrier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PenaltyMode {
    /// Add `(sum(max(c,0)^2) + sum(h^2)) / factor`.
    Exterior,
    /// Add `-factor * sum(log(-c)) + sum(h^2)/factor`; reject `c >= 0`.
    LogBarrier,
}

/// Configure an outer sequence of penalty or barrier subproblems.
#[derive(Clone, Debug)]
pub struct PenaltyOptions {
    /// Common budgets, first-order tolerances, inner optimizer, and history controls.
    pub common: ConstrainedOptions,
    /// Exterior penalty or strict logarithmic inequality barrier.
    pub mode: PenaltyMode,
    /// Positive initial divisor for squared penalties and multiplier for the log barrier.
    pub initial_penalty_factor: f64,
    /// Finite factor in `(0,1)` applied after each completed outer iteration.
    pub factor_reduction: f64,
    /// Positive lower limit on the divisor. Reaching this limit never certifies convergence.
    pub minimum_penalty_factor: f64,
}

impl Default for PenaltyOptions {
    /// Start exterior penalties at one and halve the divisor after each outer solve.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions::default(),
            mode: PenaltyMode::Exterior,
            initial_penalty_factor: 1.0,
            factor_reduction: 0.5,
            minimum_penalty_factor: 1e-14,
        }
    }
}

impl PenaltyOptions {
    /// Validate common controls and a positive decreasing penalty divisor before model evaluation.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        positive("initial_penalty_factor", self.initial_penalty_factor)?;
        positive("minimum_penalty_factor", self.minimum_penalty_factor)?;
        if self.minimum_penalty_factor > self.initial_penalty_factor
            || !self.factor_reduction.is_finite()
            || self.factor_reduction <= 0.0
            || self.factor_reduction >= 1.0
        {
            return Err(DesignOptError::InvalidInput(
                "require minimum factor <= initial factor and factor_reduction in (0,1)".into(),
            ));
        }
        Ok(())
    }
}

/// Configure multiplier updates for the Powell-Hestenes-Rockafellar augmented Lagrangian.
#[derive(Clone, Debug)]
pub struct AugmentedLagrangianOptions {
    /// Common budgets, first-order tolerances, inner optimizer, and history controls.
    pub common: ConstrainedOptions,
    /// Positive initial quadratic penalty strength.
    pub initial_penalty: f64,
    /// Finite cap at least as large as the initial penalty.
    pub maximum_penalty: f64,
    /// Finite growth factor greater than one when progress is insufficient.
    pub penalty_growth: f64,
    /// Required progress fraction in `(0,1)` for feasibility and inactive multipliers.
    pub required_progress: f64,
}

impl Default for AugmentedLagrangianOptions {
    /// Start the penalty at ten and grow only after insufficient residual progress.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions::default(),
            initial_penalty: 10.0,
            maximum_penalty: 1e12,
            penalty_growth: 10.0,
            required_progress: 0.25,
        }
    }
}

impl AugmentedLagrangianOptions {
    /// Validate finite ordered penalty limits, growth, residual progress, and common controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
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

/// Store one original-model endpoint and its constrained optimality evidence.
#[derive(Clone, Debug)]
pub struct ConstrainedIteration {
    /// One-based completed outer iteration.
    pub iteration: usize,
    /// Retained physical design.
    pub point: Array1<f64>,
    /// Original scalar, possibly positive infinity for model rejection.
    pub objective_value: f64,
    /// Original inequality and equality residuals.
    pub constraints: ConstraintResiduals,
    /// Largest untoleranced physical residual violation.
    pub constraint_violation: f64,
    /// Projected Lagrangian-gradient infinity norm, absent when no valid check was possible.
    pub stationarity: Option<f64>,
    /// Largest absolute inequality-multiplier product, absent for invalid multiplier evidence.
    pub complementarity: Option<f64>,
    /// Nonnegative physical inequality multipliers.
    pub inequality_multipliers: Array1<f64>,
    /// Signed physical equality multipliers.
    pub equality_multipliers: Array1<f64>,
    /// Penalty strength or penalty divisor used for this inner subproblem.
    pub penalty_parameter: f64,
    /// Actual bounded inner solve, when the method uses one.
    pub inner_result: Option<ConstrainedInnerResult>,
    /// Native linear or quadratic model result for sequential programming methods.
    pub program_result: Option<ProgramResult>,
    /// Reciprocal moving-asymptotes approximation solve, with its own model-only callback counts.
    pub approximation_result: Option<Box<ConstrainedOptimizationResult>>,
    /// Reciprocal poles, move bounds, and model coefficients when moving-asymptotes history is retained.
    pub moving_asymptotes: Option<MovingAsymptotesDiagnostics>,
    /// Cumulative original-model callback work.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the outer solver began.
    pub elapsed_seconds: f64,
}

/// Observe each outer endpoint and return true to stop without a convergence claim.
pub type ConstrainedProgressCallback<'a> = dyn FnMut(&ConstrainedIteration) -> bool + 'a;

/// Return original numerical evidence separately from transformed subproblem convergence.
#[derive(Clone, Debug)]
pub struct ConstrainedOptimizationResult {
    /// Retained physical design, inside the supplied finite box.
    pub point: Array1<f64>,
    /// Fresh final original scalar; absent only when the callback budget prevents evaluation.
    pub objective_value: Option<f64>,
    /// Fresh final original residuals; absent only when the callback budget prevents evaluation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Actual termination reason. Failure to find feasibility does not prove infeasibility.
    pub status: OptimizationStatus,
    /// True only for fresh physical feasibility and verified first-order convergence.
    pub success: bool,
    /// True only when the final physical constraints and box pass their feasibility checks.
    pub feasible: bool,
    /// True only when final objective and residual callbacks were independently invoked.
    pub final_checked: bool,
    /// True only for physical feasibility, stationarity, and complementarity within tolerance.
    pub converged: bool,
    /// Human-readable evidence and limitations of the termination decision.
    pub message: String,
    /// Attempted outer iterations, including attempts omitted by history retention.
    pub n_iterations: usize,
    /// Exact original-model callback counts, including the final independent check.
    pub counts: EvaluationCounts,
    /// Calls whose raw objective or physical residuals rejected the design.
    pub rejected_evaluations: usize,
    /// Inner merit evaluations clipped to the finite solver view, including raw rejection.
    pub finite_view_clips: usize,
    /// Valid projected Lagrangian-gradient norm at the final physical design.
    pub stationarity: Option<f64>,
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

/// Keep original-model values for one design. Raw rejection never becomes physical feasibility.
#[derive(Clone)]
struct ModelPoint {
    point: Array1<f64>,
    objective: f64,
    residuals: ConstraintResiduals,
}

impl ModelPoint {
    /// Identify raw rejection. NaN and negative infinite objectives have already raised errors.
    fn rejected(&self) -> bool {
        !self.objective.is_finite() || self.residuals.rejected()
    }
}

/// Count physical model calls and reserve one complete pair for independent final verification.
struct ModelCalls<'a, 'c> {
    objective: &'a mut dyn Objective,
    constraints: &'a mut NonlinearConstraints<'c>,
    objective_limit: Option<usize>,
    constraint_limit: Option<usize>,
    counts: EvaluationCounts,
    rejected: usize,
    clips: usize,
    budget_exhausted: bool,
}

impl ModelCalls<'_, '_> {
    /// Return remaining original objective or constraint calls, reserving the independent final check.
    fn remaining_family(&self, objective: bool, reserve_final: bool) -> usize {
        let (limit, count) = if objective {
            (self.objective_limit, self.counts.objective)
        } else {
            (self.constraint_limit, self.counts.constraints)
        };
        limit
            .map_or(usize::MAX, |cap| cap.saturating_sub(count))
            .saturating_sub(usize::from(reserve_final))
    }

    /// Evaluate only the original objective. Physical residuals are not queried by objective derivative probes.
    fn objective_value(
        &mut self,
        point: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<Option<f64>> {
        validate_point(point, bounds)?;
        if self.remaining_family(true, true) == 0 {
            self.budget_exhausted = true;
            return Ok(None);
        }
        self.counts.objective += 1;
        let scalar = self.objective.evaluate(point)?;
        if scalar.is_nan() || scalar == f64::NEG_INFINITY {
            return Err(DesignOptError::Evaluation(
                "constrained objectives must be finite or positive infinity".into(),
            ));
        }
        self.rejected += usize::from(scalar == f64::INFINITY);
        Ok(Some(scalar))
    }

    /// Evaluate physical residuals only, with their own cap and bounded probe validation.
    fn constraint_values(
        &mut self,
        point: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<Option<ConstraintResiduals>> {
        validate_point(point, bounds)?;
        if self.remaining_family(false, true) == 0 {
            self.budget_exhausted = true;
            return Ok(None);
        }
        self.counts.constraints += 1;
        let residuals = self.constraints.evaluate(point)?;
        self.rejected += usize::from(residuals.rejected());
        Ok(Some(residuals))
    }
    /// Return the paired evaluations still available, optionally reserving the final pair.
    fn remaining(&self, reserve_final: bool) -> usize {
        let objective = self.objective_limit.map_or(usize::MAX, |limit| {
            limit.saturating_sub(self.counts.objective)
        });
        let constraints = self.constraint_limit.map_or(usize::MAX, |limit| {
            limit.saturating_sub(self.counts.constraints)
        });
        objective
            .min(constraints)
            .saturating_sub(usize::from(reserve_final))
    }

    /// Evaluate raw objective and physical residuals, or return None before either cap is crossed.
    fn evaluate(&mut self, point: &Array1<f64>, final_check: bool) -> Result<Option<ModelPoint>> {
        if self.remaining(!final_check) == 0 {
            if !final_check {
                self.budget_exhausted = true;
            }
            return Ok(None);
        }
        self.counts.objective += 1;
        let objective = self.objective.evaluate(point.view())?;
        if objective.is_nan() || objective == f64::NEG_INFINITY {
            return Err(DesignOptError::Evaluation(
                "constrained objectives must be finite or positive infinity for rejection".into(),
            ));
        }
        self.counts.constraints += 1;
        let residuals = self.constraints.evaluate(point.view())?;
        let value = ModelPoint {
            point: point.clone(),
            objective,
            residuals,
        };
        self.rejected += usize::from(value.rejected());
        Ok(Some(value))
    }
}

/// Define one fixed transformed objective. Multiplier updates occur only between inner solves.
enum Merit<'a> {
    Penalty {
        factor: f64,
        mode: PenaltyMode,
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
    PhysicalMerit(f64),
    Transformed(&'a Merit<'a>),
}

/// Supply bounded, counted scalar probes and return None after any blocked budget probe.
/// Original and Lagrangian contexts retain positive infinite rejection; solver merit contexts stay finite.
/// The provider result is returned only when its actual probes respect both enclosing physical budgets.
fn scalar_callback<T>(
    calls: &mut ModelCalls<'_, '_>,
    bounds: &DesignBox,
    context: ScalarContext<'_>,
    provider: impl FnOnce(&mut dyn Objective) -> Result<T>,
) -> Result<Option<T>> {
    let raw_context = matches!(
        context,
        ScalarContext::Objective | ScalarContext::Lagrangian(..)
    );
    let available = match context {
        ScalarContext::Objective => calls.remaining_family(true, true),
        _ => calls.remaining(true),
    };
    let (result, exhausted) = {
        let mut scalar = |point: ArrayView1<'_, f64>| -> Result<f64> {
            validate_point(point, bounds)?;
            match &context {
                ScalarContext::Objective => {
                    calls.objective_value(point, bounds)?.ok_or_else(|| {
                        DesignOptError::Evaluation("constrained objective budget exhausted".into())
                    })
                }
                _ => {
                    let value = calls.evaluate(&point.to_owned(), false)?.ok_or_else(|| {
                        DesignOptError::Evaluation("constrained model budget exhausted".into())
                    })?;
                    Ok(match &context {
                        ScalarContext::Lagrangian(inequality, equality) => {
                            lagrangian(&value, inequality, equality).unwrap_or(f64::INFINITY)
                        }
                        ScalarContext::PhysicalMerit(weight) => {
                            let (scalar, clipped) = finite_merit(l1_merit(&value, *weight));
                            calls.clips += usize::from(clipped);
                            scalar
                        }
                        ScalarContext::Transformed(merit) => {
                            let (scalar, clipped) = finite_merit(merit.raw_value(&value));
                            calls.clips += usize::from(clipped);
                            scalar
                        }
                        ScalarContext::Objective => unreachable!(),
                    })
                }
            }
        };
        if raw_context {
            // ModelCalls already validates the domain, counts calls, and retains blocked-budget flags.
            // A finite-only adapter would turn valid physical rejection into a callback error.
            (provider(&mut scalar), false)
        } else {
            let mut ledger = CountedObjective {
                objective: &mut scalar,
                limit: Some(available),
                counts: EvaluationCounts::default(),
            };
            let mut protected = CountedScalar::new(&mut ledger, bounds.dimension());
            let result = provider(&mut protected);
            (result, protected.exhausted())
        }
    };
    if exhausted || calls.budget_exhausted {
        calls.budget_exhausted = true;
        return Ok(None);
    }
    result.map(Some)
}

impl Merit<'_> {
    /// Compute an unmodified transformed scalar. Infinity remains rejection or arithmetic failure.
    fn raw_value(&self, value: &ModelPoint) -> f64 {
        if value.rejected() {
            return f64::INFINITY;
        }
        let mut merit = value.objective;
        match self {
            Self::Penalty { factor, mode } => {
                for &c in &value.residuals.inequality {
                    if c == f64::NEG_INFINITY {
                        continue;
                    }
                    match mode {
                        PenaltyMode::Exterior => merit += c.max(0.0).powi(2) / factor,
                        PenaltyMode::LogBarrier => {
                            if c >= 0.0 {
                                return f64::INFINITY;
                            }
                            merit -= factor * (-c).ln();
                        }
                    }
                }
                for &h in &value.residuals.equality {
                    merit += h * h / factor;
                }
            }
            Self::Augmented {
                penalty,
                inequality,
                equality,
            } => {
                for (&c, &lambda) in value.residuals.inequality.iter().zip(*inequality) {
                    if c == f64::NEG_INFINITY {
                        continue;
                    }
                    let shifted = (lambda + penalty * c).max(0.0);
                    merit += (shifted - lambda) * ((shifted + lambda) / (2.0 * penalty));
                }
                for (&h, &mu) in value.residuals.equality.iter().zip(*equality) {
                    merit += mu * h + 0.5 * penalty * h * h;
                }
            }
        }
        merit
    }
}

/// Map a raw merit into a finite ranking view. Clipping never supplies optimality evidence.
fn finite_merit(raw: f64) -> (f64, bool) {
    const REJECTION: f64 = 1e110;
    if raw.is_nan() || raw == f64::INFINITY {
        return (REJECTION, true);
    }
    if raw == f64::NEG_INFINITY {
        return (-FINITE_MERIT_LIMIT, true);
    }
    (
        raw.clamp(-FINITE_MERIT_LIMIT, FINITE_MERIT_LIMIT),
        raw.abs() > FINITE_MERIT_LIMIT,
    )
}

/// Run the selected native inner algorithm without exceeding either original callback budget.
fn inner_solve(
    calls: &mut ModelCalls<'_, '_>,
    point: &Array1<f64>,
    bounds: &DesignBox,
    solver: &ConstrainedInnerSolver,
    merit: &Merit<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<ConstrainedInnerResult>> {
    // A shrinking barrier needs smaller numerical probes than an unconstrained smooth scalar.
    // Estimate the nearest linearized boundary distance using physical residual derivatives.
    let mut solver = solver.clone();
    if let (
        Merit::Penalty {
            mode: PenaltyMode::LogBarrier,
            ..
        },
        ConstrainedInnerSolver::LimitedMemoryBfgs(options),
    ) = (merit, &mut solver)
    {
        let Some(base) = calls.evaluate(point, false)? else {
            return Ok(None);
        };
        if let Some(derivative) =
            model_derivatives(calls, &base, bounds, options.gradient_step, callbacks)?
        {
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
                options.gradient_step = options.gradient_step.min(adapted_step);
            }
        }
    }
    let available = calls.remaining(true);
    if available == 0 {
        return Ok(None);
    }
    calls.counts.subproblems += 1;
    if let Some(provider) = callbacks.inner_optimizer.as_deref_mut() {
        let allowance = (calls.objective_limit.is_some() || calls.constraint_limit.is_some())
            .then_some(available);
        let Some(result) =
            scalar_callback(calls, bounds, ScalarContext::Transformed(merit), |scalar| {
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
        return Ok(Some(ConstrainedInnerResult::Custom(result)));
    }
    let analytic = callbacks.gradient.is_some() || callbacks.jacobian.is_some();
    let calls_cell = std::cell::RefCell::new(calls);
    let callbacks_cell = std::cell::RefCell::new(callbacks);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        let mut calls = calls_cell.borrow_mut();
        validate_point(x, bounds)?;
        let value = calls.evaluate(&x.to_owned(), false)?.ok_or_else(|| {
            DesignOptError::Evaluation("inner physical callback budget exhausted".into())
        })?;
        let (scalar, clipped) = finite_merit(merit.raw_value(&value));
        calls.clips += usize::from(clipped);
        Ok(scalar)
    };
    let outcome = match &solver {
        ConstrainedInnerSolver::LimitedMemoryBfgs(options) => {
            let mut options = options.clone();
            options.max_evaluations =
                Some(options.max_evaluations.unwrap_or(usize::MAX).min(available));
            let mut gradient = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
                let mut calls = calls_cell.borrow_mut();
                let value = calls.evaluate(&x.to_owned(), false)?.ok_or_else(|| {
                    DesignOptError::Evaluation(
                        "inner gradient exhausted its physical budget".into(),
                    )
                })?;
                let raw = merit.raw_value(&value);
                if value.rejected() || raw.is_nan() || raw.abs() >= FINITE_MERIT_LIMIT {
                    return Ok(Array1::zeros(value.point.len()));
                }
                let derivative = model_derivatives(
                    &mut calls,
                    &value,
                    bounds,
                    options.gradient_step,
                    &mut callbacks_cell.borrow_mut(),
                )?
                .ok_or_else(|| {
                    DesignOptError::Numerical("inner physical derivatives are unavailable".into())
                })?;
                merit_gradient(&value, &derivative, merit)
            };
            let result = limited_memory_bfgs(
                &mut objective,
                point.view(),
                bounds,
                &options,
                if analytic {
                    Some(&mut gradient as &mut dyn Gradient)
                } else {
                    None
                },
                None,
            );
            result.map(|result| {
                if !analytic {
                    calls_cell.borrow_mut().counts.gradient += result.counts.gradient;
                }
                ConstrainedInnerResult::LimitedMemoryBfgs(Box::new(result))
            })
        }
        ConstrainedInnerSolver::PatternSearch(options) => {
            let mut options = options.clone();
            options.max_evaluations =
                Some(options.max_evaluations.unwrap_or(usize::MAX).min(available));
            pattern_search(&mut objective, point.view(), bounds, &options, None)
                .map(|result| ConstrainedInnerResult::PatternSearch(Box::new(result)))
        }
    };
    if calls_cell.borrow().budget_exhausted {
        return Ok(None);
    }
    outcome.map(Some)
}

/// Combine original objective and residual derivatives using the actual transformed model's chain rule.
fn merit_gradient(
    value: &ModelPoint,
    derivative: &ModelDerivatives,
    merit: &Merit<'_>,
) -> Result<Array1<f64>> {
    // The finite inner scalar is constant beyond its clipping limit.
    // Physical stationarity still uses the original, unclipped derivative providers.
    if merit.raw_value(value).abs() >= FINITE_MERIT_LIMIT {
        return Ok(Array1::zeros(value.point.len()));
    }
    let mut lambda = Array1::zeros(value.residuals.inequality.len());
    let mut mu = Array1::zeros(value.residuals.equality.len());
    match merit {
        Merit::Penalty { factor, mode } => {
            for (i, &c) in value.residuals.inequality.iter().enumerate() {
                lambda[i] = if c == f64::NEG_INFINITY {
                    0.0
                } else {
                    match mode {
                        PenaltyMode::Exterior => 2.0 * c.max(0.0) / factor,
                        PenaltyMode::LogBarrier => {
                            if c < 0.0 {
                                -factor / c
                            } else {
                                f64::INFINITY
                            }
                        }
                    }
                };
            }
            for (i, &h) in value.residuals.equality.iter().enumerate() {
                mu[i] = 2.0 * h / factor;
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
fn lagrangian(value: &ModelPoint, inequality: &Array1<f64>, equality: &Array1<f64>) -> Option<f64> {
    if value.rejected() {
        return None;
    }
    let mut scalar = value.objective;
    for (&c, &lambda) in value.residuals.inequality.iter().zip(inequality) {
        if lambda != 0.0 {
            scalar += lambda * c;
        }
    }
    for (&h, &mu) in value.residuals.equality.iter().zip(equality) {
        if mu != 0.0 {
            scalar += mu * h;
        }
    }
    scalar.is_finite().then_some(scalar)
}

/// Measure physical first-order stationarity using bounded differences of the original Lagrangian.
///
/// Central differences use both available sides. A bound or rejected side permits a one-sided difference.
/// Fixed coordinates have zero feasible motion. Missing probes never produce convergence evidence.
fn stationarity(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &DesignBox,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
    relative_step: f64,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<f64>> {
    let Some(derivatives) = model_derivatives(calls, value, bounds, relative_step, callbacks)?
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

/// Check all physical and first-order evidence using separate feasibility and optimality tolerances.
fn kkt_passes(
    value: &ModelPoint,
    tolerances: &ConstraintTolerances,
    norm: Option<f64>,
    comp: Option<f64>,
    options: &ConstrainedOptions,
) -> Result<bool> {
    Ok(!value.rejected()
        && value.residuals.feasible(tolerances)?
        && norm.is_some_and(|r| r <= options.stationarity_tolerance)
        && comp.is_some_and(|r| r <= options.complementarity_tolerance))
}

/// Let a custom convergence policy request a stop, then qualify it with independent physical evidence.
fn convergence_status(
    callbacks: &mut ConstrainedCallbacks<'_>,
    previous: f64,
    value: &ModelPoint,
    iteration: usize,
    tolerance: f64,
    passed: bool,
) -> Option<OptimizationStatus> {
    let requested = if let Some(provider) = callbacks.convergence.as_deref_mut() {
        provider(
            previous,
            value.objective,
            &value.residuals,
            iteration,
            callbacks.convergence_tolerance.unwrap_or(tolerance),
        )
    } else {
        passed
    };
    requested.then_some(if passed {
        OptimizationStatus::Converged
    } else {
        OptimizationStatus::Stalled
    })
}

/// Keep first, stride-aligned, and latest outer records, then enforce the optional recent-record cap.
fn retain_record(
    history: &mut Vec<ConstrainedIteration>,
    record: ConstrainedIteration,
    options: &ConstrainedOptions,
) {
    if history
        .last()
        .is_some_and(|last| last.iteration != 1 && last.iteration % options.history_stride != 0)
    {
        history.pop();
    }
    history.push(record);
    if let Some(limit) = options.history_limit
        && history.len() > limit
    {
        history.drain(..history.len() - limit);
    }
}

/// Validate an optimization boundary, including finite representable box widths.
fn validate_problem(
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &NonlinearConstraints<'_>,
    options: &ConstrainedOptions,
) -> Result<()> {
    validate_problem_with_empty(initial_point, bounds, constraints, options, false)
}

/// Validate a physical domain, permitting absent residuals only for standalone reciprocal models.
fn validate_problem_with_empty(
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &NonlinearConstraints<'_>,
    options: &ConstrainedOptions,
    allow_empty: bool,
) -> Result<()> {
    options.validate()?;
    constraints.tolerances.validate()?;
    if !allow_empty
        && constraints.tolerances.inequality.is_empty()
        && constraints.tolerances.equality.is_empty()
    {
        return Err(DesignOptError::InvalidInput(
            "constrained optimization requires at least one residual".into(),
        ));
    }
    validate_point(initial_point, bounds)?;
    if bounds.lengths().iter().any(|width| !width.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "constrained methods require finite representable box widths".into(),
        ));
    }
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

/// Finalize with a new physical evaluation. A changed model invalidates earlier stationarity evidence.
#[allow(clippy::too_many_arguments)]
fn finish(
    calls: &mut ModelCalls<'_, '_>,
    point: Array1<f64>,
    last: Option<&ModelPoint>,
    bounds: &DesignBox,
    mut status: OptimizationStatus,
    mut norm: Option<f64>,
    mut comp: Option<f64>,
    inequality: Array1<f64>,
    equality: Array1<f64>,
    n_iterations: usize,
    history: Vec<ConstrainedIteration>,
    options: &ConstrainedOptions,
    start: Instant,
) -> Result<ConstrainedOptimizationResult> {
    let final_value = calls.evaluate(&point, true)?;
    let checked = final_value.is_some();
    let unchanged = final_value.as_ref().zip(last).is_some_and(|(new, old)| {
        new.point == old.point && new.objective == old.objective && new.residuals == old.residuals
    });
    if !unchanged {
        norm = None;
        comp = None;
    }
    let feasible = final_value.as_ref().is_some_and(|value| {
        box_feasible(point.view(), bounds)
            && value
                .residuals
                .feasible(&calls.constraints.tolerances)
                .unwrap_or(false)
    });
    let kkt = if let Some(value) = &final_value {
        kkt_passes(value, &calls.constraints.tolerances, norm, comp, options)?
    } else {
        false
    };
    if calls.budget_exhausted {
        status = OptimizationStatus::MaxEvaluations;
    }
    let converged = status == OptimizationStatus::Converged && kkt;
    if status == OptimizationStatus::Converged && !converged {
        status = OptimizationStatus::Stalled;
    }
    if !checked {
        status = OptimizationStatus::MaxEvaluations;
    }
    let message = match status {
        OptimizationStatus::Converged => {
            "Fresh physical residuals, projected Lagrangian stationarity, and complementarity passed. These local first-order checks do not prove a minimum."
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
        _ => {
            "The outer iteration limit was reached. Physical feasibility and convergence remain separate result signals."
        }
    };
    Ok(ConstrainedOptimizationResult {
        point,
        objective_value: final_value.as_ref().map(|v| v.objective),
        final_constraints: final_value.map(|v| v.residuals),
        status,
        success: converged,
        feasible,
        final_checked: checked,
        converged,
        message: message.into(),
        n_iterations,
        counts: calls.counts,
        rejected_evaluations: calls.rejected,
        finite_view_clips: calls.clips,
        stationarity: norm,
        complementarity: comp,
        inequality_multipliers: inequality,
        equality_multipliers: equality,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history,
    })
}

/// Minimize an original objective through exterior-penalty or logarithmic-barrier subproblems.
///
/// # Inputs and outputs
///
/// Supply one finite initial design inside `bounds`, stateful objective and residual callbacks, and controls.
/// This method accepts positive infinite raw objective values as rejection; NaN and negative infinity are errors.
/// The barrier requires strictly negative finite active inequalities at the initial design.
/// Return original objective and physical residuals, independent first-order evidence, counts, and optional history.
/// Final evaluation uses reserved budget slots. Zero budgets return no numerical evidence.
///
/// # Algorithm and limits
///
/// Solve each transformed objective with the selected native inner solver, then reduce its penalty divisor.
/// Exterior multipliers are `2*max(c,0)/factor` and `2*h/factor`.
/// Barrier multipliers are `-factor/c`; equality multipliers remain `2*h/factor`.
/// Verify physical feasibility, projected Lagrangian stationarity, and inequality complementarity before success.
/// Finite inner clipping is a search view, never a physical acceptance or convergence test.
/// Poor scaling, nonsmoothness, and stiff penalties can prevent convergence. No global optimum is certified.
pub fn penalty_barrier(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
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

/// Run `penalty_barrier` with additive analytic providers and independently checked policy hooks.
/// Inputs and outputs follow `penalty_barrier`. Callback probes share physical bounds and hard budgets.
#[allow(clippy::too_many_arguments)]
pub fn penalty_barrier_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &PenaltyOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    let start = Instant::now();
    let controls = &options.common;
    options.validate()?;
    validate_problem(initial_point, bounds, constraints, controls)?;
    let mut lambda = Array1::zeros(constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(constraints.tolerances.equality.len());
    let mut calls = ModelCalls {
        objective,
        constraints,
        objective_limit: controls.max_evaluations,
        constraint_limit: controls.max_constraint_evaluations,
        counts: EvaluationCounts::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
    };
    let mut point = initial_point.to_owned();
    let mut current = calls.evaluate(&point, false)?;
    let mut status = OptimizationStatus::MaxIterations;
    let mut factor = options.initial_penalty_factor;
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let mut norm = None;
    let mut comp = None;
    if options.mode == PenaltyMode::LogBarrier
        && current
            .as_ref()
            .is_some_and(|v| v.residuals.inequality.iter().any(|&c| c >= 0.0) || v.rejected())
    {
        status = OptimizationStatus::NoFeasibleStep;
    } else {
        for iteration in 1..=controls.max_iterations {
            n_iterations = iteration;
            if current.is_none() {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            let previous_objective = current.as_ref().expect("evaluated initial model").objective;
            let merit = Merit::Penalty {
                factor,
                mode: options.mode,
            };
            let Some(inner) = inner_solve(
                &mut calls,
                &point,
                bounds,
                &controls.inner_solver,
                &merit,
                callbacks,
            )?
            else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            point = inner.point().clone();
            current = calls.evaluate(&point, false)?;
            let Some(value) = &current else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            for (i, &c) in value.residuals.inequality.iter().enumerate() {
                lambda[i] = if c == f64::NEG_INFINITY {
                    0.0
                } else {
                    match options.mode {
                        PenaltyMode::Exterior => 2.0 * c.max(0.0) / factor,
                        PenaltyMode::LogBarrier => {
                            if c < 0.0 {
                                -factor / c
                            } else {
                                f64::INFINITY
                            }
                        }
                    }
                };
            }
            for (i, &h) in value.residuals.equality.iter().enumerate() {
                mu[i] = 2.0 * h / factor;
            }
            comp = complementarity(&value.residuals, &lambda);
            norm = stationarity(
                &mut calls,
                value,
                bounds,
                &lambda,
                &mu,
                controls.gradient_step,
                callbacks,
            )?;
            let passed = kkt_passes(value, &calls.constraints.tolerances, norm, comp, controls)?;
            let inner_status = inner.status();
            let record = ConstrainedIteration {
                iteration,
                point: point.clone(),
                objective_value: value.objective,
                constraints: value.residuals.clone(),
                constraint_violation: value.residuals.violation(),
                stationarity: norm,
                complementarity: comp,
                inequality_multipliers: lambda.clone(),
                equality_multipliers: mu.clone(),
                penalty_parameter: factor,
                inner_result: Some(inner),
                program_result: None,
                approximation_result: None,
                moving_asymptotes: None,
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
            if controls.retain_history {
                retain_record(&mut history, record, controls);
            }
            if stopped {
                status = OptimizationStatus::Stopped;
                break;
            }
            if matches!(
                inner_status,
                OptimizationStatus::NumericalError
                    | OptimizationStatus::Stopped
                    | OptimizationStatus::MaxEvaluations
            ) {
                status = inner_status;
                break;
            }
            if let Some(stop) = convergence_status(
                callbacks,
                previous_objective,
                value,
                iteration,
                controls.stationarity_tolerance,
                passed,
            ) {
                status = stop;
                break;
            }
            if calls.remaining(true) == 0 {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            if factor <= options.minimum_penalty_factor {
                status = OptimizationStatus::Stalled;
                break;
            }
            factor = if let Some(update) = callbacks.penalty_update.as_deref_mut() {
                let next = update(options.initial_penalty_factor, factor, iteration)?;
                positive("updated penalty factor", next)?;
                next
            } else {
                (factor * options.factor_reduction).max(options.minimum_penalty_factor)
            };
        }
    }
    finish(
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
        controls,
        start,
    )
}

/// Minimize an original objective through native augmented-Lagrangian subproblems.
///
/// # Inputs and outputs
///
/// Supply a finite initial design inside a finite box, original scalar and residual callbacks, and controls.
/// Positive infinite raw objective values reject designs. NaN and negative infinity are callback errors.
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
    bounds: &DesignBox,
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

/// Run `augmented_lagrangian` with additive analytic providers and independently checked policy hooks.
/// Inputs and outputs follow `augmented_lagrangian`. Callback probes share physical bounds and hard budgets.
#[allow(clippy::too_many_arguments)]
pub fn augmented_lagrangian_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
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
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &AugmentedLagrangianOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
    allow_empty: bool,
) -> Result<ConstrainedOptimizationResult> {
    let start = Instant::now();
    let controls = &options.common;
    options.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, controls, allow_empty)?;
    let mut lambda = Array1::zeros(constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(constraints.tolerances.equality.len());
    let mut calls = ModelCalls {
        objective,
        constraints,
        objective_limit: controls.max_evaluations,
        constraint_limit: controls.max_constraint_evaluations,
        counts: EvaluationCounts::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
    };
    let mut point = initial_point.to_owned();
    let mut current = calls.evaluate(&point, false)?;
    let mut status = OptimizationStatus::MaxIterations;
    let mut penalty = options.initial_penalty;
    let mut previous_progress = f64::INFINITY;
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let mut norm = None;
    let mut comp = None;
    for iteration in 1..=controls.max_iterations {
        n_iterations = iteration;
        if current.is_none() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let previous_objective = current.as_ref().expect("evaluated initial model").objective;
        let merit = Merit::Augmented {
            penalty,
            inequality: &lambda,
            equality: &mu,
        };
        let Some(inner) = inner_solve(
            &mut calls,
            &point,
            bounds,
            &controls.inner_solver,
            &merit,
            callbacks,
        )?
        else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        point = inner.point().clone();
        current = calls.evaluate(&point, false)?;
        let Some(value) = &current else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        let mut measure = value.residuals.violation();
        for (i, &c) in value.residuals.inequality.iter().enumerate() {
            let shifted = if c == f64::NEG_INFINITY {
                0.0
            } else {
                (lambda[i] + penalty * c).max(0.0)
            };
            measure = measure.max(((shifted - lambda[i]) / penalty).abs());
            lambda[i] = shifted;
        }
        for (i, &h) in value.residuals.equality.iter().enumerate() {
            mu[i] += penalty * h;
        }
        if lambda.iter().chain(&mu).any(|m| !m.is_finite()) {
            status = OptimizationStatus::NumericalError;
            break;
        }
        comp = complementarity(&value.residuals, &lambda);
        norm = stationarity(
            &mut calls,
            value,
            bounds,
            &lambda,
            &mu,
            controls.gradient_step,
            callbacks,
        )?;
        let passed = kkt_passes(value, &calls.constraints.tolerances, norm, comp, controls)?;
        let inner_status = inner.status();
        let record = ConstrainedIteration {
            iteration,
            point: point.clone(),
            objective_value: value.objective,
            constraints: value.residuals.clone(),
            constraint_violation: value.residuals.violation(),
            stationarity: norm,
            complementarity: comp,
            inequality_multipliers: lambda.clone(),
            equality_multipliers: mu.clone(),
            penalty_parameter: penalty,
            inner_result: Some(inner),
            program_result: None,
            approximation_result: None,
            moving_asymptotes: None,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
        if controls.retain_history {
            retain_record(&mut history, record, controls);
        }
        if stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if matches!(
            inner_status,
            OptimizationStatus::NumericalError
                | OptimizationStatus::Stopped
                | OptimizationStatus::MaxEvaluations
        ) {
            status = inner_status;
            break;
        }
        if let Some(stop) = convergence_status(
            callbacks,
            previous_objective,
            value,
            iteration,
            controls.stationarity_tolerance,
            passed,
        ) {
            status = stop;
            break;
        }
        if calls.remaining(true) == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if measure > options.required_progress * previous_progress {
            penalty = (penalty * options.penalty_growth).min(options.maximum_penalty);
        }
        previous_progress = measure;
    }
    finish(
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
        controls,
        start,
    )
}

/// Configure residual-only recovery, optionally seeking a strictly interior inequality start.
#[derive(Clone, Debug)]
pub struct FeasibleStartOptions {
    /// Native optimizer for the nonnegative squared violation scalar.
    pub inner_solver: ConstrainedInnerSolver,
    /// Number of additional seeded uniform box starts after the supplied initial design.
    pub random_restarts: usize,
    /// Reproducible ChaCha8 seed for additional starts.
    pub random_seed: u64,
    /// Optional total residual-callback cap, including the independent final check.
    pub max_evaluations: Option<usize>,
    /// Require `c <= -strict_margin` for inequalities when positive; zero uses physical tolerances.
    pub strict_margin: f64,
    /// Retain actual inner results. Counts and recovery selection do not depend on retention.
    pub retain_history: bool,
}

impl Default for FeasibleStartOptions {
    /// Try the initial design and four seeded restarts with residual-only smooth inner solves.
    fn default() -> Self {
        Self {
            inner_solver: ConstrainedInnerSolver::default(),
            random_restarts: 4,
            random_seed: 0,
            max_evaluations: None,
            strict_margin: 0.0,
            retain_history: true,
        }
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
    /// True only when the independent physical feasibility check passed.
    pub feasible: bool,
    /// True when the independent final residual callback was invoked.
    pub final_checked: bool,
    /// Actual recovery termination. Exhausted recovery never proves physical infeasibility.
    pub status: OptimizationStatus,
    /// Invoked residual callbacks, derivative attempts, and subproblem counts; objective calls are zero.
    pub counts: EvaluationCounts,
    /// Actual inner results when starts required optimization.
    pub inner_results: Vec<ConstrainedInnerResult>,
    /// Wall-clock recovery duration.
    pub elapsed_seconds: f64,
}

/// Compute tolerance-adjusted recovery residuals and their squared sum, retaining rejection.
fn recovery_score(
    residuals: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
    strict_margin: f64,
) -> f64 {
    let inequality = residuals
        .inequality
        .iter()
        .zip(&tolerances.inequality)
        .map(|(&c, &t)| {
            if strict_margin > 0.0 {
                (c + strict_margin).max(0.0)
            } else {
                (c - t).max(0.0)
            }
        });
    let equality = residuals
        .equality
        .iter()
        .zip(&tolerances.equality)
        .map(|(&h, &t)| (h.abs() - t).max(0.0));
    inequality.chain(equality).map(|r| r * r).sum()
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
/// Minimize squared tolerance excess using the selected native inner algorithm and optional seeded box restarts.
/// Keep the best raw recovery score rather than a clipped solver scalar.
/// Reserve one residual call for independent final verification. A changed final callback can reject recovery.
/// Local recovery and finite random restarts can miss an existing feasible region.
pub fn feasible_start(
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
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

/// Recover feasibility with a custom counted inner optimizer.
/// Inputs and outputs follow `feasible_start`. Independent final residuals decide physical success.
pub fn feasible_start_with_callbacks(
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FeasibleStartOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<FeasibleStartResult> {
    callbacks.validate()?;
    let start = Instant::now();
    let controls = ConstrainedOptions {
        inner_solver: options.inner_solver.clone(),
        ..Default::default()
    };
    validate_problem(initial_point, bounds, constraints, &controls)?;
    nonnegative("strict_margin", options.strict_margin)?;
    let mut generator = ChaCha8Rng::seed_from_u64(options.random_seed);
    let mut best = initial_point.to_owned();
    let mut best_score = f64::INFINITY;
    let mut counts = EvaluationCounts::default();
    let mut results = Vec::new();
    let mut status = OptimizationStatus::MaxIterations;
    for restart in 0..=options.random_restarts {
        let available = options
            .max_evaluations
            .unwrap_or(usize::MAX)
            .saturating_sub(counts.constraints)
            .saturating_sub(1);
        if available == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let point = if restart == 0 {
            initial_point.to_owned()
        } else {
            sample_box(bounds, 1, &mut generator)?.row(0).to_owned()
        };
        counts.subproblems += 1;
        let mut found = false;
        let mut scalar = |x: ArrayView1<'_, f64>| -> Result<f64> {
            validate_point(x, bounds)?;
            counts.constraints += 1;
            let residuals = constraints.evaluate(x)?;
            let raw = recovery_score(&residuals, &constraints.tolerances, options.strict_margin);
            if raw < best_score {
                best = x.to_owned();
                best_score = raw;
            }
            found |= recovery_satisfied(&residuals, &constraints.tolerances, options.strict_margin);
            Ok(finite_merit(raw).0)
        };
        let result = if let Some(provider) = callbacks.inner_optimizer.as_deref_mut() {
            let mut ledger = CountedObjective {
                objective: &mut scalar,
                limit: Some(available),
                counts: EvaluationCounts::default(),
            };
            let mut protected = CountedScalar::new(&mut ledger, bounds.dimension());
            let outcome = provider.minimize(
                &mut protected,
                point.view(),
                bounds,
                options.max_evaluations.map(|_| available),
            );
            let custom_exhausted = protected.exhausted();
            if custom_exhausted {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            let outcome = outcome?;
            validate_point(outcome.point.view(), bounds).map_err(|_| {
                DesignOptError::Evaluation(
                    "custom recovery optimizer returned an invalid bounded design".into(),
                )
            })?;
            let checked = protected.evaluate(outcome.point.view());
            let custom_exhausted = protected.exhausted();
            if custom_exhausted {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            checked?;
            ConstrainedInnerResult::Custom(outcome)
        } else {
            match &options.inner_solver {
                ConstrainedInnerSolver::LimitedMemoryBfgs(o) => {
                    let mut inner = o.clone();
                    inner.max_evaluations =
                        Some(o.max_evaluations.unwrap_or(usize::MAX).min(available));
                    let result =
                        limited_memory_bfgs(&mut scalar, point.view(), bounds, &inner, None, None)?;
                    counts.gradient += result.counts.gradient;
                    ConstrainedInnerResult::LimitedMemoryBfgs(Box::new(result))
                }
                ConstrainedInnerSolver::PatternSearch(o) => {
                    let mut inner = o.clone();
                    inner.max_evaluations =
                        Some(o.max_evaluations.unwrap_or(usize::MAX).min(available));
                    ConstrainedInnerResult::PatternSearch(Box::new(pattern_search(
                        &mut scalar,
                        point.view(),
                        bounds,
                        &inner,
                        None,
                    )?))
                }
            }
        };
        let inner_status = result.status();
        if options.retain_history {
            results.push(result);
        }
        if matches!(
            inner_status,
            OptimizationStatus::NumericalError
                | OptimizationStatus::Stopped
                | OptimizationStatus::MaxEvaluations
        ) {
            status = inner_status;
            break;
        }
        if found {
            status = OptimizationStatus::ObjectiveThreshold;
            break;
        }
    }
    let final_residuals = if counts.constraints < options.max_evaluations.unwrap_or(usize::MAX) {
        counts.constraints += 1;
        Some(constraints.evaluate(best.view())?)
    } else {
        None
    };
    let feasible = final_residuals
        .as_ref()
        .is_some_and(|r| r.feasible(&constraints.tolerances).unwrap_or(false));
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
    Ok(FeasibleStartResult {
        point: best,
        final_checked: final_residuals.is_some(),
        constraints: final_residuals,
        success,
        feasible,
        status,
        counts,
        inner_results: results,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Configure sequential affine or quadratic models with bounded moves and a physical merit search.
#[derive(Clone, Debug)]
pub struct SequentialOptions {
    /// Physical callback budgets, optimality checks, history, and derivative controls.
    /// The `inner_solver` field is unused; native linear or quadratic programming solves each model.
    pub common: ConstrainedOptions,
    /// Positive initial maximum coordinate move, relative to the physical box width.
    pub move_limit_fraction: f64,
    /// Positive move floor. Reaching it without first-order evidence produces a stalled result.
    pub minimum_move_fraction: f64,
    /// Finite maximum move fraction, at least the initial move fraction.
    pub maximum_move_fraction: f64,
    /// Positive initial weight for positive inequalities and absolute equalities in the merit.
    pub merit_penalty: f64,
    /// Backtracking multiplier in `(0,1)`.
    pub line_search_contraction: f64,
    /// Armijo fraction in `(0,1)` for predicted merit decrease.
    pub sufficient_decrease_fraction: f64,
    /// Positive trial limit for each physical merit search.
    pub max_line_search_iterations: usize,
    /// Nonnegative relative curvature guard for quadratic BFGS updates.
    pub curvature_tolerance: f64,
    /// Positive native model solve tolerance. This does not replace physical residual tolerances.
    pub subproblem_tolerance: f64,
    /// Native simplex pivot or active-set iteration limit per model solve.
    pub subproblem_max_iterations: usize,
    /// Keep native model solver iteration records in retained outer records.
    pub retain_subproblem_history: bool,
}

impl Default for SequentialOptions {
    /// Use quarter-box moves, guarded Lagrangian BFGS curvature, and 100 physical model iterations.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 100,
                ..Default::default()
            },
            move_limit_fraction: 0.25,
            minimum_move_fraction: 1e-10,
            maximum_move_fraction: 1.0,
            merit_penalty: 10.0,
            line_search_contraction: 0.5,
            sufficient_decrease_fraction: 1e-4,
            max_line_search_iterations: 40,
            curvature_tolerance: 1e-10,
            subproblem_tolerance: 1e-9,
            subproblem_max_iterations: 1000,
            retain_subproblem_history: false,
        }
    }
}

impl SequentialOptions {
    /// Validate positive move limits and model tolerances, finite search fractions, and curvature controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        positive("move_limit_fraction", self.move_limit_fraction)?;
        positive("minimum_move_fraction", self.minimum_move_fraction)?;
        positive("maximum_move_fraction", self.maximum_move_fraction)?;
        positive("merit_penalty", self.merit_penalty)?;
        positive("subproblem_tolerance", self.subproblem_tolerance)?;
        nonnegative("curvature_tolerance", self.curvature_tolerance)?;
        if self.minimum_move_fraction > self.move_limit_fraction
            || self.move_limit_fraction > self.maximum_move_fraction
            || self.maximum_move_fraction > 1.0
            || self.curvature_tolerance >= 1.0
            || self.max_line_search_iterations == 0
        {
            return Err(DesignOptError::InvalidInput("require ordered move fractions <= 1, curvature_tolerance < 1, and positive line-search limit".into()));
        }
        for (name, value) in [
            ("line_search_contraction", self.line_search_contraction),
            (
                "sufficient_decrease_fraction",
                self.sufficient_decrease_fraction,
            ),
        ] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must lie in (0,1)"
                )));
            }
        }
        Ok(())
    }
}

/// Store physical objective and constraint derivatives from the same bounded stencil sweep.
struct ModelDerivatives {
    objective: Array1<f64>,
    inequality: Array2<f64>,
    equality: Array2<f64>,
}

/// Estimate all physical first derivatives in one sweep, without using the finite merit view.
///
/// Return None for unavailable finite evidence or budget exhaustion. Negative infinite inequalities stay inactive.
fn model_derivatives(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &DesignBox,
    relative_step: f64,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<ModelDerivatives>> {
    calls.counts.gradient += 1;
    if value.rejected() {
        return Ok(None);
    }
    let n = value.point.len();
    let objective = if let Some(provider) = callbacks.gradient.as_deref_mut() {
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
        let Some(matrix) = numeric_rows(&value.point, &base, bounds, relative_step, |point| {
            calls
                .objective_value(point, bounds)
                .map(|v| v.map(|f| Array1::from_vec(vec![f])))
        })?
        else {
            return Ok(None);
        };
        matrix.row(0).to_owned()
    };
    let (mi, me) = (
        value.residuals.inequality.len(),
        value.residuals.equality.len(),
    );
    let mut jacobians = if let Some(provider) = callbacks.jacobian.as_deref_mut() {
        let mut context = |point: ArrayView1<'_, f64>| {
            calls.constraint_values(point, bounds)?.ok_or_else(|| {
                DesignOptError::Evaluation(
                    "constraint Jacobian probe exhausted its residual budget".into(),
                )
            })
        };
        let result = provider.evaluate_with_constraints(&mut context, value.point.view());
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
            value
                .residuals
                .inequality
                .iter()
                .chain(&value.residuals.equality)
                .copied(),
        );
        let Some(matrix) = numeric_rows(&value.point, &base, bounds, relative_step, |point| {
            calls.constraint_values(point, bounds).map(|v| {
                v.map(|r| Array1::from_iter(r.inequality.iter().chain(&r.equality).copied()))
            })
        })?
        else {
            return Ok(None);
        };
        ConstraintJacobians {
            inequality: Array2::from_shape_fn((mi, n), |(i, j)| matrix[(i, j)]),
            equality: Array2::from_shape_fn((me, n), |(i, j)| matrix[(mi + i, j)]),
        }
    };
    let mut objective = objective;
    for j in 0..n {
        if bounds.lower()[j] == bounds.upper()[j] {
            objective[j] = 0.0;
            jacobians.inequality.column_mut(j).fill(0.0);
            jacobians.equality.column_mut(j).fill(0.0);
        }
    }
    for i in 0..mi {
        if value.residuals.inequality[i] == f64::NEG_INFINITY {
            jacobians.inequality.row_mut(i).fill(0.0);
        }
    }
    Ok(Some(ModelDerivatives {
        objective,
        inequality: jacobians.inequality,
        equality: jacobians.equality,
    }))
}

/// Differentiate finite physical rows with bounded central or one-sided probes, reusing the base value.
/// Negative infinite base rows remain inactive only when their available probes remain inactive.
fn numeric_rows(
    point: &Array1<f64>,
    base: &Array1<f64>,
    bounds: &DesignBox,
    relative_step: f64,
    mut evaluate: impl FnMut(ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>>,
) -> Result<Option<Array2<f64>>> {
    let mut result = Array2::zeros((base.len(), point.len()));
    if base.is_empty() {
        return Ok(Some(result));
    }
    for j in 0..point.len() {
        let x = point[j];
        if bounds.lower()[j] == bounds.upper()[j] {
            continue;
        }
        let step = relative_step * x.abs().max(1.0);
        if !step.is_finite() {
            return Ok(None);
        }
        let left = (x - step).max(bounds.lower()[j]);
        let right = (x + step).min(bounds.upper()[j]);
        let mut minus = None;
        let mut plus = None;
        if left < x {
            let mut probe = point.clone();
            probe[j] = left;
            let Some(values) = evaluate(probe.view())? else {
                return Ok(None);
            };
            minus = Some((x - left, values));
        }
        if right > x {
            let mut probe = point.clone();
            probe[j] = right;
            let Some(values) = evaluate(probe.view())? else {
                return Ok(None);
            };
            plus = Some((right - x, values));
        }
        for i in 0..base.len() {
            if base[i] == f64::NEG_INFINITY {
                if minus
                    .as_ref()
                    .is_some_and(|(_, v)| v[i] != f64::NEG_INFINITY)
                    || plus
                        .as_ref()
                        .is_some_and(|(_, v)| v[i] != f64::NEG_INFINITY)
                {
                    return Ok(None);
                }
                continue;
            }
            let m = minus.as_ref().filter(|(_, v)| v[i].is_finite());
            let p = plus.as_ref().filter(|(_, v)| v[i].is_finite());
            result[(i, j)] = match (m, p) {
                (Some((a, fa)), Some((b, fb))) => {
                    (a / (a + b)) * ((fb[i] - base[i]) / b)
                        + (b / (a + b)) * ((base[i] - fa[i]) / a)
                }
                (Some((a, fa)), None) => (base[i] - fa[i]) / a,
                (None, Some((b, fb))) => (fb[i] - base[i]) / b,
                _ => return Ok(None),
            };
            if !result[(i, j)].is_finite() {
                return Ok(None);
            }
        }
    }
    Ok(Some(result))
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

/// Evaluate a raw physical L1 merit. Rejected model rows never receive a finite merit.
fn l1_merit(value: &ModelPoint, weight: f64) -> f64 {
    if value.rejected() {
        return f64::INFINITY;
    }
    let residual: f64 = value
        .residuals
        .inequality
        .iter()
        .map(|c| c.max(0.0))
        .chain(value.residuals.equality.iter().map(|h| h.abs()))
        .sum();
    value.objective + weight * residual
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

/// Guard the Hessian BFGS secant update using physical Lagrangian gradient changes.
/// Keep a finite positive-definite candidate, factored as a triangular matrix times its transpose.
/// This Cholesky factorization checks numerical positive curvature before the next convex subproblem.
fn update_hessian(
    hessian: &mut Array2<f64>,
    step: &Array1<f64>,
    change: &Array1<f64>,
    tolerance: f64,
) {
    let bs = hessian.dot(step);
    let curvature = step.dot(change);
    let model_curvature = step.dot(&bs);
    let scale = step.iter().fold(0.0_f64, |norm, x| norm.hypot(*x))
        * change.iter().fold(0.0_f64, |norm, y| norm.hypot(*y));
    if !curvature.is_finite()
        || !model_curvature.is_finite()
        || !scale.is_finite()
        || curvature <= tolerance * scale
        || model_curvature <= 0.0
    {
        return;
    }
    let mut candidate = hessian.clone();
    for i in 0..step.len() {
        for j in 0..step.len() {
            candidate[(i, j)] +=
                change[i] * (change[j] / curvature) - bs[i] * (bs[j] / model_curvature);
        }
    }
    if candidate.iter().all(|entry| entry.is_finite())
        && DMatrix::from_fn(step.len(), step.len(), |i, j| candidate[(i, j)])
            .cholesky()
            .is_some()
    {
        *hessian = candidate;
    }
}

/// Evaluate the supplied objective or Lagrangian Hessian, then shift resolved negative curvature for a convex model.
fn explicit_hessian(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &DesignBox,
    inequality: &Array1<f64>,
    equality: &Array1<f64>,
    callbacks: &mut ConstrainedCallbacks<'_>,
) -> Result<Option<Array2<f64>>> {
    let Some(provider) = callbacks.hessian.as_deref_mut() else {
        return Ok(None);
    };
    calls.counts.hessian += 1;
    let context = match callbacks.hessian_model {
        ConstrainedHessianModel::Objective => ScalarContext::Objective,
        ConstrainedHessianModel::Lagrangian => {
            if inequality.iter().chain(equality).any(|m| *m != 0.0) {
                ScalarContext::Lagrangian(inequality, equality)
            } else {
                ScalarContext::Objective
            }
        }
    };
    let Some(mut matrix) = scalar_callback(calls, bounds, context, |scalar| {
        provider.evaluate_with_objective(scalar, value.point.view())
    })?
    else {
        return Ok(None);
    };
    let n = value.point.len();
    if matrix.dim() != (n, n) || matrix.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "SQP Hessian must be a finite design-sized square matrix".into(),
        ));
    }
    for i in 0..n {
        for j in 0..i {
            let (a, b) = (matrix[(i, j)], matrix[(j, i)]);
            if (a - b).abs() > 1e-12 + 1e-8 * a.abs().max(b.abs()) {
                return Err(DesignOptError::Evaluation(
                    "SQP Hessian must be symmetric".into(),
                ));
            }
            let average = 0.5 * a + 0.5 * b;
            matrix[(i, j)] = average;
            matrix[(j, i)] = average;
        }
    }
    let eigen = nalgebra::SymmetricEigen::new(DMatrix::from_fn(n, n, |i, j| matrix[(i, j)]));
    let minimum = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let scale = eigen
        .eigenvalues
        .iter()
        .fold(1.0_f64, |scale, v| scale.max(v.abs()));
    if !minimum.is_finite() || !scale.is_finite() {
        return Err(DesignOptError::Numerical(
            "SQP Hessian eigensystem is nonfinite".into(),
        ));
    }
    if minimum < 0.0 {
        for i in 0..n {
            matrix[(i, i)] += -minimum + 1e-8 * scale;
        }
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "SQP Hessian convex shift overflowed".into(),
        ));
    }
    Ok(Some(matrix))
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
            .max(bounds.lower[j].abs())
            .max(bounds.upper[j].abs());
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

/// Select one custom merit-search step and independently evaluate its physical endpoint.
fn searched_endpoint(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &DesignBox,
    direction: &Array1<f64>,
    weight: f64,
    search: &mut dyn LineSearch,
) -> Result<Option<(f64, ModelPoint)>> {
    let Some(selected) = scalar_callback(
        calls,
        bounds,
        ScalarContext::PhysicalMerit(weight),
        |scalar| search.search(scalar, value.point.view(), direction.view(), 1.0),
    )?
    else {
        return Ok(None);
    };
    if !selected.step_size.is_finite() || selected.step_size < 0.0 || selected.step_size > 1.0 {
        return Err(DesignOptError::Evaluation(
            "custom constrained line-search step must be finite in [0,1]".into(),
        ));
    }
    let point = Array1::from_iter((0..value.point.len()).map(|j| {
        (value.point[j] + selected.step_size * direction[j])
            .clamp(bounds.lower()[j], bounds.upper()[j])
    }));
    if point == value.point {
        return Ok(None);
    }
    let Some(endpoint) = calls.evaluate(&point, false)? else {
        return Ok(None);
    };
    Ok(Some((selected.step_size, endpoint)))
}

/// Distinguish genuinely affine and quadratic defining models inside the shared merit-search flow.
#[derive(Clone, Copy)]
enum SequentialModel {
    Linear,
    Quadratic,
}

/// Run native sequential programming with independently checked original-model endpoint evidence.
#[allow(clippy::too_many_arguments)]
fn sequential_programming(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SequentialOptions,
    model: SequentialModel,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    let start = Instant::now();
    options.validate()?;
    let controls = &options.common;
    validate_problem(initial_point, bounds, constraints, controls)?;
    let mut lambda = Array1::zeros(constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(constraints.tolerances.equality.len());
    let mut calls = ModelCalls {
        objective,
        constraints,
        objective_limit: controls.max_evaluations,
        constraint_limit: controls.max_constraint_evaluations,
        counts: EvaluationCounts::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
    };
    let mut point = initial_point.to_owned();
    let mut current = calls.evaluate(&point, false)?;
    let mut status = OptimizationStatus::MaxIterations;
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let mut norm = None;
    let mut comp = None;
    let mut move_fraction = options.move_limit_fraction;
    let mut weight = options.merit_penalty;
    let mut hessian = Array2::eye(point.len());
    let mut derivatives = None;
    for iteration in 1..=controls.max_iterations {
        n_iterations = iteration;
        let Some(value) = current.as_ref() else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        if derivatives.is_none() {
            derivatives =
                model_derivatives(&mut calls, value, bounds, controls.gradient_step, callbacks)?;
        }
        let Some(gradient) = derivatives.as_ref() else {
            status = if calls.remaining(true) == 0 {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            break;
        };
        let lag_gradient = lagrangian_gradient(gradient, &lambda, &mu);
        norm = Some(projected_gradient_norm(&point, &lag_gradient, bounds));
        comp = complementarity(&value.residuals, &lambda);
        if callbacks.convergence.is_none()
            && kkt_passes(value, &calls.constraints.tolerances, norm, comp, controls)?
        {
            status = OptimizationStatus::Converged;
            break;
        }
        let widths = bounds.lengths();
        let lower = Array1::from_iter(
            (0..point.len())
                .map(|i| (bounds.lower()[i] - point[i]).max(-move_fraction * widths[i])),
        );
        let upper = Array1::from_iter(
            (0..point.len()).map(|i| (bounds.upper()[i] - point[i]).min(move_fraction * widths[i])),
        );
        let displacement_bounds = if let Some(provider) = callbacks.move_limits.as_deref_mut() {
            let moves = provider(point.view(), move_fraction, bounds)?;
            if moves.dimension() != point.len()
                || (0..point.len()).any(|j| {
                    moves.lower()[j] < bounds.lower()[j] || moves.upper()[j] > bounds.upper()[j]
                })
            {
                return Err(DesignOptError::Evaluation(
                    "custom move limits must be a matching sub-box of the physical box".into(),
                ));
            }
            ProgramBounds::new(moves.lower() - &point, moves.upper() - &point)?
        } else {
            ProgramBounds::new(lower, upper)?
        };
        if matches!(model, SequentialModel::Quadratic) && callbacks.hessian.is_some() {
            let Some(explicit) =
                explicit_hessian(&mut calls, value, bounds, &lambda, &mu, callbacks)?
            else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            hessian = explicit;
        }
        let (affine, row_map) = linearized_constraints(value, gradient)?;
        calls.counts.subproblems += 1;
        let program = match model {
            SequentialModel::Linear => {
                let mut program =
                    LinearProgram::new(gradient.objective.clone(), displacement_bounds)?;
                program.constraints = affine;
                let controls = SimplexOptions {
                    max_iterations: options.subproblem_max_iterations,
                    feasibility_tolerance: options.subproblem_tolerance,
                    optimality_tolerance: options.subproblem_tolerance,
                    retain_history: options.retain_subproblem_history,
                };
                let result = if let Some(solver) = callbacks.linear_solver.as_deref_mut() {
                    solver.solve(&program, &controls)?
                } else {
                    solve_linear_program(&program, &controls)?
                };
                if result.success
                    && !program_endpoint_valid(
                        &result,
                        &program.bounds,
                        &program.constraints,
                        options.subproblem_tolerance,
                    )?
                {
                    status = OptimizationStatus::NoFeasibleStep;
                    break;
                }
                result
            }
            SequentialModel::Quadratic => {
                let mut program = QuadraticProgram::new(
                    &hessian * 0.5,
                    gradient.objective.clone(),
                    displacement_bounds,
                )?;
                program.constraints = affine;
                let controls = ActiveSetOptions {
                    max_iterations: options.subproblem_max_iterations,
                    feasibility_max_iterations: options.subproblem_max_iterations,
                    feasibility_tolerance: options.subproblem_tolerance,
                    optimality_tolerance: options.subproblem_tolerance,
                    retain_history: options.retain_subproblem_history,
                    ..Default::default()
                };
                let zero = Array1::zeros(point.len());
                let result = if let Some(solver) = callbacks.quadratic_solver.as_deref_mut() {
                    solver.solve(&program, zero.view(), &controls)?
                } else {
                    solve_quadratic_program(&program, zero.view(), &controls)?
                };
                if result.success
                    && !program_endpoint_valid(
                        &result,
                        &program.bounds,
                        &program.constraints,
                        options.subproblem_tolerance,
                    )?
                {
                    status = OptimizationStatus::NoFeasibleStep;
                    break;
                }
                result
            }
        };
        if !program.success
            || !matches!(
                program.status,
                OptimizationStatus::Optimal | OptimizationStatus::Converged
            )
        {
            if program.status == OptimizationStatus::Infeasible
                && move_fraction < options.maximum_move_fraction
            {
                move_fraction = (move_fraction * 2.0).min(options.maximum_move_fraction);
                continue;
            }
            status = if program.status == OptimizationStatus::MaxIterations {
                OptimizationStatus::MaxIterations
            } else if matches!(
                program.status,
                OptimizationStatus::NumericalError
                    | OptimizationStatus::Stopped
                    | OptimizationStatus::MaxEvaluations
            ) {
                program.status
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
        let mut next_lambda = Array1::zeros(lambda.len());
        for (row, &source) in row_map.iter().enumerate() {
            next_lambda[source] = program.inequality_multipliers[row];
        }
        let next_mu = program.equality_multipliers.clone();
        let multiplier_scale = next_lambda
            .iter()
            .chain(&next_mu)
            .fold(0.0_f64, |maximum, m| maximum.max(m.abs()));
        weight = weight.max(1.5 * multiplier_scale + 1.0);
        if !weight.is_finite() {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let direction = &program.point;
        let old_merit = l1_merit(value, weight);
        let residual_cost: f64 = value
            .residuals
            .inequality
            .iter()
            .map(|c| c.max(0.0))
            .chain(value.residuals.equality.iter().map(|h| h.abs()))
            .sum();
        let predicted = gradient.objective.dot(direction) - weight * residual_cost;
        if !old_merit.is_finite() || !predicted.is_finite() {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let check_gradient = lagrangian_gradient(gradient, &next_lambda, &next_mu);
        let check_norm = Some(projected_gradient_norm(&point, &check_gradient, bounds));
        let check_comp = complementarity(&value.residuals, &next_lambda);
        if kkt_passes(
            value,
            &calls.constraints.tolerances,
            check_norm,
            check_comp,
            controls,
        )? && let Some(stop) = convergence_status(
            callbacks,
            value.objective,
            value,
            iteration,
            controls.stationarity_tolerance,
            true,
        ) {
            lambda = next_lambda;
            mu = next_mu;
            norm = check_norm;
            comp = check_comp;
            status = stop;
            break;
        }
        let mut alpha = 1.0;
        let mut accepted = None;
        if let Some(search) = callbacks.line_search.as_deref_mut() {
            if let Some((selected, endpoint)) =
                searched_endpoint(&mut calls, value, bounds, direction, weight, search)?
            {
                alpha = selected;
                let merit = l1_merit(&endpoint, weight);
                if merit.is_finite()
                    && merit < old_merit
                    && merit
                        <= old_merit
                            + options.sufficient_decrease_fraction * alpha * predicted.min(0.0)
                {
                    accepted = Some(endpoint);
                }
            }
            if calls.budget_exhausted {
                status = OptimizationStatus::MaxEvaluations;
            }
        } else {
            for _ in 0..options.max_line_search_iterations {
                let trial_point = Array1::from_iter((0..point.len()).map(|i| {
                    (point[i] + alpha * direction[i]).clamp(bounds.lower()[i], bounds.upper()[i])
                }));
                if trial_point == point {
                    break;
                }
                let Some(trial) = calls.evaluate(&trial_point, false)? else {
                    status = OptimizationStatus::MaxEvaluations;
                    break;
                };
                let merit = l1_merit(&trial, weight);
                if merit.is_finite()
                    && merit < old_merit
                    && merit
                        <= old_merit
                            + options.sufficient_decrease_fraction * alpha * predicted.min(0.0)
                {
                    accepted = Some(trial);
                    break;
                }
                alpha *= options.line_search_contraction;
            }
        }
        let Some(next) = accepted else {
            if status == OptimizationStatus::MaxEvaluations {
                break;
            }
            move_fraction *= 0.5;
            if move_fraction < options.minimum_move_fraction {
                status = OptimizationStatus::Stalled;
                break;
            }
            continue;
        };
        let next_derivatives =
            model_derivatives(&mut calls, &next, bounds, controls.gradient_step, callbacks)?;
        norm = None;
        comp = complementarity(&next.residuals, &next_lambda);
        if let Some(new_gradient) = &next_derivatives {
            let old_lagrangian = lagrangian_gradient(gradient, &next_lambda, &next_mu);
            let new_lagrangian = lagrangian_gradient(new_gradient, &next_lambda, &next_mu);
            norm = Some(projected_gradient_norm(
                &next.point,
                &new_lagrangian,
                bounds,
            ));
            if matches!(model, SequentialModel::Quadratic) && callbacks.hessian.is_none() {
                update_hessian(
                    &mut hessian,
                    &(&next.point - &point),
                    &(&new_lagrangian - &old_lagrangian),
                    options.curvature_tolerance,
                );
            }
        }
        let previous_objective = current.as_ref().expect("previous physical model").objective;
        point = next.point.clone();
        lambda = next_lambda;
        mu = next_mu;
        derivatives = next_derivatives;
        current = Some(next);
        let value = current.as_ref().expect("accepted original model");
        let passed = kkt_passes(value, &calls.constraints.tolerances, norm, comp, controls)?;
        let record = ConstrainedIteration {
            iteration,
            point: point.clone(),
            objective_value: value.objective,
            constraints: value.residuals.clone(),
            constraint_violation: value.residuals.violation(),
            stationarity: norm,
            complementarity: comp,
            inequality_multipliers: lambda.clone(),
            equality_multipliers: mu.clone(),
            penalty_parameter: weight,
            inner_result: None,
            program_result: Some(program),
            approximation_result: None,
            moving_asymptotes: None,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
        if controls.retain_history {
            retain_record(&mut history, record, controls);
        }
        if stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if let Some(stop) = convergence_status(
            callbacks,
            previous_objective,
            value,
            iteration,
            controls.stationarity_tolerance,
            passed,
        ) {
            status = stop;
            break;
        }
        if calls.remaining(true) == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        move_fraction = if alpha < 0.5 {
            (move_fraction * 0.5).max(options.minimum_move_fraction)
        } else {
            (move_fraction * 1.2).min(options.maximum_move_fraction)
        };
    }
    finish(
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
        controls,
        start,
    )
}

/// Minimize smooth nonlinear constrained objectives through native linear programming models.
///
/// Supply original scalar and residual callbacks, a finite bounded initial design, and sequential controls.
/// Return independently checked original values, physical multipliers, counts, and optional native model records.
/// Each model minimizes `gradient(f)^T s` with affine residuals and bounded displacement.
/// Native two-phase simplex solves the linear model; an L1 physical merit search selects the step.
/// Move limits expand after accepted full steps and contract after short or rejected steps.
/// Final physical Karush-Kuhn-Tucker checks qualify convergence. An infeasible affine model does not prove physical infeasibility.
pub fn sequential_linear_programming(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SequentialOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    sequential_programming(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        SequentialModel::Linear,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Minimize smooth nonlinear constrained objectives through native quadratic programming models.
///
/// Supply original scalar and residual callbacks, a finite bounded initial design, and sequential controls.
/// Return independently checked original values, physical multipliers, counts, and optional native model records.
/// Each model minimizes `gradient(f)^T s + s^T B s/2` with affine residuals and bounded displacement.
/// The native convex active-set solver repairs affine feasibility through its phase-I linear program.
/// Guarded Broyden-Fletcher-Goldfarb-Shanno updates approximate physical Lagrangian curvature from accepted steps.
/// Both secant endpoint gradients use the same updated multipliers. This keeps the curvature update mathematically consistent.
/// An L1 physical merit search selects steps. Final physical first-order checks never rely on objective stagnation alone.
pub fn sequential_quadratic_programming(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SequentialOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    sequential_programming(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        SequentialModel::Quadratic,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Configure convex reciprocal approximations with moving coordinate asymptotes.
#[derive(Clone, Debug)]
pub struct MovingAsymptotesOptions {
    /// Physical budgets, derivatives, first-order checks, and outer history controls.
    pub common: ConstrainedOptions,
    /// Positive initial distance from the design to each reciprocal pole, relative to box width.
    pub initial_asymptote_fraction: f64,
    /// Factor in `(0,1)` that shrinks pole distances after a coordinate reverses direction.
    pub asymptote_contraction: f64,
    /// Finite factor greater than one that expands distances after consecutive same-sign moves.
    pub asymptote_expansion: f64,
    /// Positive maximum coordinate move relative to physical box width, no greater than one.
    pub move_limit_fraction: f64,
    /// Fraction in `(0,1)` keeping move bounds away from each reciprocal pole.
    pub pole_margin_fraction: f64,
    /// Nonnegative relative coefficient regularization. Equal additions preserve the matched gradient.
    pub reciprocal_regularization: f64,
    /// Positive L1 physical merit weight, increased when model multipliers require it.
    pub merit_penalty: f64,
    /// Positive backtracking trial cap. Rejected physical candidates cannot be accepted.
    pub max_line_search_iterations: usize,
    /// Native augmented-Lagrangian controls for each reciprocal approximation subproblem.
    /// These callback budgets count approximation evaluations, separately from original model calls.
    pub subproblem_options: AugmentedLagrangianOptions,
}

impl Default for MovingAsymptotesOptions {
    /// Use half-box initial pole distances and native multiplier-based reciprocal subproblem solves.
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 100,
                ..Default::default()
            },
            initial_asymptote_fraction: 0.5,
            asymptote_contraction: 0.7,
            asymptote_expansion: 1.2,
            move_limit_fraction: 0.5,
            pole_margin_fraction: 0.1,
            reciprocal_regularization: 1e-5,
            merit_penalty: 10.0,
            max_line_search_iterations: 40,
            subproblem_options: AugmentedLagrangianOptions {
                common: ConstrainedOptions {
                    max_iterations: 30,
                    retain_history: false,
                    stationarity_tolerance: 1e-7,
                    complementarity_tolerance: 1e-7,
                    ..Default::default()
                },
                ..Default::default()
            },
        }
    }
}

/// Retain the defining reciprocal approximation for one moving-asymptotes iteration.
///
/// Row zero describes the objective. Subsequent rows describe physical inequalities in callback order.
/// Sum `p/(upper_poles-x) + q/(x-lower_poles)` over `free_coordinates`, then add `constant`.
/// Fixed coordinates have zero coefficients. Their pole entries equal the physical fixed value.
#[derive(Clone, Debug)]
pub struct MovingAsymptotesDiagnostics {
    /// Coordinate indices included in the reciprocal sum. Physical fixed coordinates are absent.
    pub free_coordinates: Vec<usize>,
    /// Current design at which values and first derivatives were matched.
    pub matching_point: Array1<f64>,
    /// Lower reciprocal poles, strictly below every free candidate coordinate.
    pub lower_poles: Array1<f64>,
    /// Upper reciprocal poles, strictly above every free candidate coordinate.
    pub upper_poles: Array1<f64>,
    /// Inclusive move lower bounds inside the physical box and reciprocal poles.
    pub move_lower: Array1<f64>,
    /// Inclusive move upper bounds inside the physical box and reciprocal poles.
    pub move_upper: Array1<f64>,
    /// Nonnegative coefficients p, one approximation row per objective or inequality.
    pub positive_coefficients: Array2<f64>,
    /// Nonnegative coefficients q, with the same row order.
    pub negative_coefficients: Array2<f64>,
    /// Constant row terms r. Negative infinity represents an inactive inequality.
    pub constant: Array1<f64>,
}

/// Hold a convex separable reciprocal model with matched value and first derivative.
struct ReciprocalModel {
    lower: Array1<f64>,
    upper: Array1<f64>,
    positive: Array2<f64>,
    negative: Array2<f64>,
    constant: Array1<f64>,
}

impl ReciprocalModel {
    /// Match finite values and gradient rows using only the supplied free-coordinate indices.
    /// Free coordinates lie strictly between their poles. Fixed coordinates contribute no reciprocal terms.
    fn new(
        point: &Array1<f64>,
        values: &Array1<f64>,
        gradients: &Array2<f64>,
        lower: Array1<f64>,
        upper: Array1<f64>,
        regularization: f64,
        free_coordinates: &[usize],
    ) -> Self {
        let mut positive = Array2::zeros(gradients.raw_dim());
        let mut negative = Array2::zeros(gradients.raw_dim());
        let mut constant = values.clone();
        for row in 0..values.len() {
            if values[row] == f64::NEG_INFINITY {
                continue;
            }
            for &j in free_coordinates {
                let g = gradients[(row, j)];
                let regular = regularization * g.abs().max(1e-8);
                positive[(row, j)] = (g.max(0.0) + regular) * (upper[j] - point[j]).powi(2);
                negative[(row, j)] = ((-g).max(0.0) + regular) * (point[j] - lower[j]).powi(2);
                constant[row] -= positive[(row, j)] / (upper[j] - point[j])
                    + negative[(row, j)] / (point[j] - lower[j]);
            }
        }
        Self {
            lower,
            upper,
            positive,
            negative,
            constant,
        }
    }
}

/// Minimize smooth constrained objectives with native convex reciprocal moving-asymptotes models.
///
/// # Inputs and outputs
///
/// Supply original scalar and residual callbacks, one finite box-bounded design, and approximation controls.
/// Return freshly checked physical values, original-model first-order evidence, counts, and optional approximation records.
/// Original-model budgets do not count cheap approximation callbacks; each approximation retains its own counts.
///
/// # Algorithm and limits
///
/// Match each objective and inequality row with `sum(p/(U-x) + q/(x-L)) + r`, with nonnegative coefficients.
/// Linearize equality residuals. Keep move bounds strictly between the reciprocal poles.
/// Omit fixed coordinates from reciprocal terms and pole checks. Preserve their physical fixed bounds.
/// Shrink pole distances after changing-sign coordinate motion; expand them after same-sign motion.
/// Solve each convex approximation with the native augmented-Lagrangian method, then search the physical L1 merit.
/// Independently check physical feasibility, stationarity, and complementarity before success.
/// This is a native basic moving-asymptotes method, without globally conservative approximation updates or a global-optimum certificate.
pub fn method_of_moving_asymptotes(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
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

/// Run `method_of_moving_asymptotes` with additive analytic providers and independently checked policy hooks.
/// Inputs and outputs follow `method_of_moving_asymptotes`. Callback probes share physical bounds and hard budgets.
#[allow(clippy::too_many_arguments)]
pub fn method_of_moving_asymptotes_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &MovingAsymptotesOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    let start = Instant::now();
    let controls = &options.common;
    validate_problem(initial_point, bounds, constraints, controls)?;
    options.subproblem_options.validate()?;
    for (name, value) in [
        (
            "initial_asymptote_fraction",
            options.initial_asymptote_fraction,
        ),
        ("move_limit_fraction", options.move_limit_fraction),
        ("merit_penalty", options.merit_penalty),
    ] {
        positive(name, value)?;
    }
    nonnegative(
        "reciprocal_regularization",
        options.reciprocal_regularization,
    )?;
    if !options.asymptote_contraction.is_finite()
        || options.asymptote_contraction <= 0.0
        || options.asymptote_contraction >= 1.0
        || !options.asymptote_expansion.is_finite()
        || options.asymptote_expansion <= 1.0
        || !options.pole_margin_fraction.is_finite()
        || options.pole_margin_fraction <= 0.0
        || options.pole_margin_fraction >= 1.0
        || options.move_limit_fraction > 1.0
        || options.max_line_search_iterations == 0
    {
        return Err(DesignOptError::InvalidInput(
            "invalid moving-asymptotes update, move, pole margin, or line-search control".into(),
        ));
    }
    let mut lambda = Array1::zeros(constraints.tolerances.inequality.len());
    let mut mu = Array1::zeros(constraints.tolerances.equality.len());
    let physical_tolerances = constraints.tolerances.clone();
    let mut calls = ModelCalls {
        objective,
        constraints,
        objective_limit: controls.max_evaluations,
        constraint_limit: controls.max_constraint_evaluations,
        counts: EvaluationCounts::default(),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
    };
    let mut point = initial_point.to_owned();
    let mut current = calls.evaluate(&point, false)?;
    let mut previous = point.clone();
    let mut previous_previous = point.clone();
    let widths = bounds.lengths();
    let free_coordinates: Vec<usize> = widths
        .iter()
        .enumerate()
        .filter_map(|(j, &width)| (width > 0.0).then_some(j))
        .collect();
    let mut distance = &widths * options.initial_asymptote_fraction;
    let mut status = OptimizationStatus::MaxIterations;
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let mut norm = None;
    let mut comp = None;
    let mut weight = options.merit_penalty;
    let mut derivatives = None;
    for iteration in 1..=controls.max_iterations {
        n_iterations = iteration;
        let Some(value) = current.as_ref() else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if value.rejected() {
            status = OptimizationStatus::NoFeasibleStep;
            break;
        }
        if derivatives.is_none() {
            derivatives =
                model_derivatives(&mut calls, value, bounds, controls.gradient_step, callbacks)?;
        }
        let Some(gradient) = derivatives.as_ref() else {
            status = if calls.remaining(true) == 0 {
                OptimizationStatus::MaxEvaluations
            } else {
                OptimizationStatus::NumericalError
            };
            break;
        };
        norm = Some(projected_gradient_norm(
            &point,
            &lagrangian_gradient(gradient, &lambda, &mu),
            bounds,
        ));
        comp = complementarity(&value.residuals, &lambda);
        if callbacks.convergence.is_none()
            && kkt_passes(value, &physical_tolerances, norm, comp, controls)?
        {
            status = OptimizationStatus::Converged;
            break;
        }
        if iteration > 2 {
            for &j in &free_coordinates {
                let motion = (point[j] - previous[j]) * (previous[j] - previous_previous[j]);
                if motion < 0.0 {
                    distance[j] *= options.asymptote_contraction;
                } else if motion > 0.0 {
                    distance[j] *= options.asymptote_expansion;
                }
                distance[j] = distance[j].clamp(1e-3 * widths[j], 10.0 * widths[j]);
            }
        }
        let lower_poles = &point - &distance;
        let upper_poles = &point + &distance;
        if free_coordinates.iter().any(|&j| {
            !lower_poles[j].is_finite()
                || !upper_poles[j].is_finite()
                || lower_poles[j] >= point[j]
                || upper_poles[j] <= point[j]
        }) {
            status = OptimizationStatus::NoRepresentableProgress;
            break;
        }
        let move_lower = Array1::from_iter((0..point.len()).map(|j| {
            if widths[j] == 0.0 {
                return bounds.lower()[j];
            }
            bounds.lower()[j]
                .max(point[j] - options.move_limit_fraction * widths[j])
                .max(lower_poles[j] + options.pole_margin_fraction * distance[j])
        }));
        let move_upper = Array1::from_iter((0..point.len()).map(|j| {
            if widths[j] == 0.0 {
                return bounds.upper()[j];
            }
            bounds.upper()[j]
                .min(point[j] + options.move_limit_fraction * widths[j])
                .min(upper_poles[j] - options.pole_margin_fraction * distance[j])
        }));
        let move_bounds = DesignBox::new(move_lower, move_upper)?;
        let objective_values = Array1::from_vec(vec![value.objective]);
        let objective_gradient =
            Array2::from_shape_vec((1, point.len()), gradient.objective.to_vec())
                .expect("one objective row");
        let objective_model = ReciprocalModel::new(
            &point,
            &objective_values,
            &objective_gradient,
            lower_poles.clone(),
            upper_poles.clone(),
            options.reciprocal_regularization,
            &free_coordinates,
        );
        let inequality_model = ReciprocalModel::new(
            &point,
            &value.residuals.inequality,
            &gradient.inequality,
            lower_poles,
            upper_poles,
            options.reciprocal_regularization,
            &free_coordinates,
        );
        let valid_coefficients = objective_model
            .positive
            .iter()
            .chain(&objective_model.negative)
            .chain(&inequality_model.positive)
            .chain(&inequality_model.negative)
            .all(|coefficient| coefficient.is_finite());
        let valid_constants = objective_model
            .constant
            .iter()
            .all(|constant| constant.is_finite())
            && inequality_model
                .constant
                .iter()
                .zip(&value.residuals.inequality)
                .all(|(constant, original)| *original == f64::NEG_INFINITY || constant.is_finite());
        if !valid_coefficients || !valid_constants {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let diagnostics = if controls.retain_history || progress.is_some() {
            let rows = 1 + value.residuals.inequality.len();
            let mut positive_coefficients = Array2::zeros((rows, point.len()));
            let mut negative_coefficients = Array2::zeros((rows, point.len()));
            let mut constant = Array1::zeros(rows);
            positive_coefficients
                .row_mut(0)
                .assign(&objective_model.positive.row(0));
            negative_coefficients
                .row_mut(0)
                .assign(&objective_model.negative.row(0));
            constant[0] = objective_model.constant[0];
            for row in 1..rows {
                positive_coefficients
                    .row_mut(row)
                    .assign(&inequality_model.positive.row(row - 1));
                negative_coefficients
                    .row_mut(row)
                    .assign(&inequality_model.negative.row(row - 1));
                constant[row] = inequality_model.constant[row - 1];
            }
            Some(MovingAsymptotesDiagnostics {
                free_coordinates: free_coordinates.clone(),
                matching_point: point.clone(),
                lower_poles: objective_model.lower.clone(),
                upper_poles: objective_model.upper.clone(),
                move_lower: move_bounds.lower().clone(),
                move_upper: move_bounds.upper().clone(),
                positive_coefficients,
                negative_coefficients,
                constant,
            })
        } else {
            None
        };
        let rows = 1 + value.residuals.inequality.len();
        let problem = MmaSubproblem {
            initial_point: point.clone(),
            positive_coefficients: Array2::from_shape_fn((rows, point.len()), |(i, j)| {
                if i == 0 {
                    objective_model.positive[(0, j)]
                } else {
                    inequality_model.positive[(i - 1, j)]
                }
            }),
            negative_coefficients: Array2::from_shape_fn((rows, point.len()), |(i, j)| {
                if i == 0 {
                    objective_model.negative[(0, j)]
                } else {
                    inequality_model.negative[(i - 1, j)]
                }
            }),
            constants: Array1::from_iter(
                objective_model
                    .constant
                    .iter()
                    .chain(&inequality_model.constant)
                    .copied(),
            ),
            lower_asymptote: objective_model.lower.clone(),
            upper_asymptote: objective_model.upper.clone(),
            bounds: move_bounds,
            equality_initial_values: value.residuals.equality.clone(),
            equality_gradients: gradient.equality.clone(),
            tolerances: physical_tolerances.clone(),
        };
        calls.counts.subproblems += 1;
        let approximation = if let Some(solver) = callbacks.mma_solver.as_deref_mut() {
            mma_subproblem(&problem, &options.subproblem_options, Some(solver))?
        } else {
            mma_subproblem(&problem, &options.subproblem_options, None)?
        };
        if callbacks.mma_solver.is_some() && !approximation.success {
            status = approximation.status;
            break;
        }
        if matches!(
            approximation.status,
            OptimizationStatus::NumericalError
                | OptimizationStatus::Stopped
                | OptimizationStatus::MaxEvaluations
        ) {
            status = approximation.status;
            break;
        }
        let next_lambda = approximation.inequality_multipliers.clone();
        let next_mu = approximation.equality_multipliers.clone();
        let scale = next_lambda
            .iter()
            .chain(&next_mu)
            .fold(0.0_f64, |maximum, m| maximum.max(m.abs()));
        weight = weight.max(1.5 * scale + 1.0);
        let old_merit = l1_merit(value, weight);
        if !old_merit.is_finite() {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let direction = &approximation.point - &point;
        let mut alpha = 1.0;
        let mut accepted = None;
        if let Some(search) = callbacks.line_search.as_deref_mut() {
            if let Some((_selected, endpoint)) =
                searched_endpoint(&mut calls, value, bounds, &direction, weight, search)?
            {
                let merit = l1_merit(&endpoint, weight);
                if merit.is_finite() && merit < old_merit {
                    accepted = Some(endpoint);
                }
            }
            if calls.budget_exhausted {
                status = OptimizationStatus::MaxEvaluations;
            }
        } else {
            for _ in 0..options.max_line_search_iterations {
                let trial_point = Array1::from_iter((0..point.len()).map(|j| {
                    (point[j] + alpha * direction[j]).clamp(bounds.lower()[j], bounds.upper()[j])
                }));
                if trial_point == point {
                    break;
                }
                let Some(trial) = calls.evaluate(&trial_point, false)? else {
                    status = OptimizationStatus::MaxEvaluations;
                    break;
                };
                let trial_merit = l1_merit(&trial, weight);
                if trial_merit.is_finite() && trial_merit < old_merit {
                    accepted = Some(trial);
                    break;
                }
                alpha *= 0.5;
            }
        }
        let Some(next) = accepted else {
            let candidate_norm = Some(projected_gradient_norm(
                &point,
                &lagrangian_gradient(gradient, &next_lambda, &next_mu),
                bounds,
            ));
            let candidate_comp = complementarity(&value.residuals, &next_lambda);
            if kkt_passes(
                value,
                &physical_tolerances,
                candidate_norm,
                candidate_comp,
                controls,
            )? {
                lambda = next_lambda;
                mu = next_mu;
                norm = candidate_norm;
                comp = candidate_comp;
                status = convergence_status(
                    callbacks,
                    value.objective,
                    value,
                    iteration,
                    controls.stationarity_tolerance,
                    true,
                )
                .unwrap_or(OptimizationStatus::Stalled);
            } else if status != OptimizationStatus::MaxEvaluations {
                status = OptimizationStatus::NoFeasibleStep;
            }
            break;
        };
        let next_derivatives =
            model_derivatives(&mut calls, &next, bounds, controls.gradient_step, callbacks)?;
        norm = next_derivatives.as_ref().map(|g| {
            projected_gradient_norm(
                &next.point,
                &lagrangian_gradient(g, &next_lambda, &next_mu),
                bounds,
            )
        });
        comp = complementarity(&next.residuals, &next_lambda);
        previous_previous = previous;
        previous = point;
        let previous_objective = current.as_ref().expect("previous physical model").objective;
        point = next.point.clone();
        lambda = next_lambda;
        mu = next_mu;
        current = Some(next);
        derivatives = next_derivatives;
        let value = current.as_ref().expect("accepted physical model");
        let passed = kkt_passes(value, &physical_tolerances, norm, comp, controls)?;
        let record = ConstrainedIteration {
            iteration,
            point: point.clone(),
            objective_value: value.objective,
            constraints: value.residuals.clone(),
            constraint_violation: value.residuals.violation(),
            stationarity: norm,
            complementarity: comp,
            inequality_multipliers: lambda.clone(),
            equality_multipliers: mu.clone(),
            penalty_parameter: weight,
            inner_result: None,
            program_result: None,
            approximation_result: Some(Box::new(approximation)),
            moving_asymptotes: diagnostics,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
        if controls.retain_history {
            retain_record(&mut history, record, controls);
        }
        if stopped {
            status = OptimizationStatus::Stopped;
            break;
        }
        if let Some(stop) = convergence_status(
            callbacks,
            previous_objective,
            value,
            iteration,
            controls.stationarity_tolerance,
            passed,
        ) {
            status = stop;
            break;
        }
        if calls.remaining(true) == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
    }
    finish(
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
        controls,
        start,
    )
}

/// Run `sequential_linear_programming` with original derivative and policy providers.
/// Inputs and outputs follow `sequential_linear_programming`. Final physical verification remains mandatory.
pub fn sequential_linear_programming_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SequentialOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    sequential_programming(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        SequentialModel::Linear,
        callbacks,
        progress,
    )
}

/// Run `sequential_quadratic_programming` with original derivative and policy providers.
/// Inputs and outputs follow `sequential_quadratic_programming`. Final physical verification remains mandatory.
pub fn sequential_quadratic_programming_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SequentialOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    callbacks.validate()?;
    sequential_programming(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        SequentialModel::Quadratic,
        callbacks,
        progress,
    )
}
