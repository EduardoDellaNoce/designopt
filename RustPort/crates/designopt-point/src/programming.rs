//! Solve finite coefficient models with native simplex and convex active-set methods.
//!
//! Linear programs minimize `cᵀx + constant`. Quadratic programs minimize
//! `xᵀQx + cᵀx + constant`. Rows describe `Ax <= b` and `Ex = d`.
//! Bounds can be infinite. All coefficients and right-hand sides must be finite.
//! Dense arithmetic suits small and moderate models. Results retain numerical certificates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cmp::Ordering, time::Instant};

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::{Array1, Array2, ArrayView1, Axis};

use crate::OptimizationStatus;
use crate::coefficients::{
    AffineCoefficients, CoefficientEvaluationCounts, CoefficientFunction, CoefficientProbeOptions,
    CoefficientRecovery, CoefficientRecoveryEvidence, CoefficientValidationEvidence,
    extract_affine_coefficients, extract_quadratic_coefficients, validate_affine_coefficients,
    validate_quadratic_coefficients,
};

/// Store nonempty ordered variable bounds, including outward infinite endpoints.
#[derive(Clone, Debug)]
pub struct ProgramBounds {
    /// Inclusive lower endpoints. Negative infinity means no lower bound.
    pub lower: Array1<f64>,
    /// Inclusive upper endpoints. Positive infinity means no upper bound.
    pub upper: Array1<f64>,
}

impl ProgramBounds {
    /// Construct equally sized bounds. Reject NaN, inward infinity, and reversed intervals.
    pub fn new(lower: Array1<f64>, upper: Array1<f64>) -> Result<Self> {
        let bounds = Self { lower, upper };
        bounds.validate()?;
        Ok(bounds)
    }

    /// Copy finite core-box endpoints into independent program bounds.
    pub fn from_design_box(bounds: &DesignBox) -> Self {
        Self {
            lower: bounds.lower().clone(),
            upper: bounds.upper().clone(),
        }
    }

    /// Copy validated point-domain endpoints, including outward infinities, into independent program bounds.
    pub fn from_point_bounds(bounds: &crate::PointBounds) -> Self {
        Self {
            lower: bounds.lower().clone(),
            upper: bounds.upper().clone(),
        }
    }

    /// Construct unrestricted bounds for a positive number of variables.
    pub fn unbounded(dimension: usize) -> Result<Self> {
        Self::new(
            Array1::from_elem(dimension, f64::NEG_INFINITY),
            Array1::from_elem(dimension, f64::INFINITY),
        )
    }

    /// Check endpoint domains and matching positive dimensions without changing the bounds.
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

/// Store finite affine constraints with one constraint per matrix row.
#[derive(Clone, Debug)]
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
    /// Construct finite matrices with equal column counts and matching right-hand sides.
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

    /// Check finite coefficients and row/column dimensions against the objective dimension.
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

/// Describe a linear objective and affine constraints over possibly infinite bounds.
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
}

impl LinearProgram {
    /// Construct `linearᵀx` over bounds, with zero constant and no affine rows.
    pub fn new(linear: Array1<f64>, bounds: ProgramBounds) -> Result<Self> {
        let constraints = LinearConstraints::empty(linear.len());
        let program = Self {
            linear,
            constant: 0.0,
            bounds,
            constraints,
        };
        program.validate()?;
        Ok(program)
    }

    /// Validate finite coefficients and all public fields before numerical work.
    pub fn validate(&self) -> Result<()> {
        validate_model(&self.linear, self.constant, &self.bounds, &self.constraints)
    }
}

/// Describe `xᵀQx + linearᵀx + constant` with numerically convex symmetric Q.
///
/// The Hessian is `Q + Qᵀ`. The solver uses the symmetric part of Q.
/// Positive semidefinite means nonnegative curvature in every design direction.
#[derive(Clone, Debug)]
pub struct QuadraticProgram {
    /// Finite square coefficients Q. Only their symmetric part affects the objective.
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
    /// Construct a convex quadratic model with zero constant and no affine rows.
    ///
    /// Reject negative diagonal curvature and materially negative balanced eigenvalues.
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

    /// Validate all fields and numerical positive semidefiniteness without changing the model.
    pub fn validate(&self) -> Result<()> {
        validate_model(&self.linear, self.constant, &self.bounds, &self.constraints)?;
        checked_quadratic(&self.quadratic, self.linear.len())?;
        Ok(())
    }
}

/// Select an entering column and break leaving-row ties in two-phase simplex.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PivotRule {
    /// Enter the largest improving reduced cost. Keep the first leaving row on an exact tie.
    #[default]
    Dantzig,
    /// Enter the lowest-index improving column. Prefer the lowest-index basic variable on a tie.
    Bland,
}

/// Configure two-phase simplex and its independent endpoint checks.
#[derive(Clone, Debug)]
pub struct SimplexOptions {
    /// Shared pivot limit for feasibility, artificial-variable cleanup, and optimization.
    pub max_iterations: usize,
    /// Pivot selection policy. Dantzig is the default; Bland limits exact-arithmetic cycling.
    pub pivot_rule: PivotRule,
    /// Positive relative tolerance for original-coordinate residuals, including bound-width coordinate scales.
    pub feasibility_tolerance: f64,
    /// Positive relative tolerance for dual feasibility, stationarity, and the objective gap.
    pub optimality_tolerance: f64,
    /// Keep completed pivots. Counts and certificates do not require history.
    pub retain_history: bool,
}

impl Default for SimplexOptions {
    /// Return 100 pivots, 1e-10 endpoint tolerances, and retained history.
    ///
    /// The Python package `simplex` uses the same pivot limit and tolerance.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            pivot_rule: PivotRule::Dantzig,
            feasibility_tolerance: 1e-10,
            optimality_tolerance: 1e-10,
            retain_history: true,
        }
    }
}

impl SimplexOptions {
    /// Reject nonpositive or nonfinite endpoint tolerances; a zero pivot budget is valid.
    pub fn validate(&self) -> Result<()> {
        positive_controls(&[
            ("feasibility_tolerance", self.feasibility_tolerance),
            ("optimality_tolerance", self.optimality_tolerance),
        ])
    }
}

/// Configure feasible active-set steps for convex quadratic models.
#[derive(Clone, Debug)]
pub struct ActiveSetOptions {
    /// Maximum attempted tangent-space steps or working-set releases.
    pub max_iterations: usize,
    /// Maximum simplex pivots for repairing an infeasible starting point.
    pub feasibility_max_iterations: usize,
    /// Positive relative tolerance for original-coordinate constraints.
    pub feasibility_tolerance: f64,
    /// Positive relative tolerance for Karush-Kuhn-Tucker (KKT) residuals and the gap.
    pub optimality_tolerance: f64,
    /// Positive relative rank threshold for working-set row independence.
    pub rank_tolerance: f64,
    /// Keep attempted active-set iterations.
    pub retain_history: bool,
}

impl Default for ActiveSetOptions {
    /// Return 100 active-set attempts, 100 repair pivots, 1e-10 tolerances, and retained history.
    ///
    /// The the Python package active-set solver uses the same limits and tolerances.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            feasibility_max_iterations: 100,
            feasibility_tolerance: 1e-10,
            optimality_tolerance: 1e-10,
            rank_tolerance: 1e-12,
            retain_history: true,
        }
    }
}

impl ActiveSetOptions {
    /// Reject nonpositive or nonfinite feasibility, optimality, and rank tolerances.
    pub fn validate(&self) -> Result<()> {
        positive_controls(&[
            ("feasibility_tolerance", self.feasibility_tolerance),
            ("optimality_tolerance", self.optimality_tolerance),
            ("rank_tolerance", self.rank_tolerance),
        ])?;
        if self.rank_tolerance >= 1.0 {
            return invalid("rank_tolerance must be less than one");
        }
        Ok(())
    }
}

/// Store independent original-model Karush-Kuhn-Tucker (KKT) residuals.
///
/// KKT conditions combine feasibility, stationarity, multiplier signs, and complementary slackness.
/// Each residual is dimensionless, scaled by the magnitudes of its defining terms.
#[derive(Clone, Debug)]
pub struct KktEvidence {
    /// Maximum relative equality violation, positive inequality violation, or bound violation.
    /// Simplex includes bound-width coordinate scales. Quadratic qualification retains its unit floor.
    pub primal_residual: f64,
    /// Relative infinity norm of `gradient + Aᵀλ + Eᵀν - lower + upper`.
    pub stationarity_residual: Option<f64>,
    /// Maximum relative negative inequality or bound multiplier.
    pub dual_residual: Option<f64>,
    /// Maximum relative product of inequality multiplier and unused constraint allowance.
    pub complementarity_residual: Option<f64>,
    /// Independent convex lower bound, when finite variable bounds permit its calculation.
    pub dual_lower_bound: Option<f64>,
    /// Candidate objective minus the lower bound; absent when the bound is unavailable.
    pub duality_gap: Option<f64>,
}

/// Retain one native simplex pivot or active-set attempt in caller coordinates.
#[derive(Clone, Debug)]
pub struct ProgramIteration {
    /// One-based completed pivot or active-set attempt count.
    pub iteration: usize,
    /// One for simplex feasibility, two for simplex optimization, three for quadratic steps.
    pub phase: u8,
    /// Current candidate in original design coordinates.
    pub point: Array1<f64>,
    /// Original objective, absent if its arithmetic overflowed.
    pub objective_value: Option<f64>,
    /// Working inequality indices; layout is caller rows, finite upper bounds, finite lower bounds.
    pub active_inequalities: Vec<usize>,
    /// Simplex basis columns, or an empty vector for quadratic iterations.
    pub basis: Vec<usize>,
    /// Accepted direction multiplier, including zero for a working-set release.
    pub step_size: f64,
}

/// Describe a numerical separating certificate for an infeasible affine model.
///
/// Nonnegative inequality multipliers cancel all variable coefficients with equality multipliers.
/// Their combined right-hand side is negative, which contradicts simultaneous feasibility.
#[derive(Clone, Debug)]
pub struct InfeasibilityCertificate {
    /// Multipliers for caller inequalities followed by finite upper and finite lower bounds.
    pub inequality_multipliers: Array1<f64>,
    /// Unrestricted multipliers for caller equality rows.
    pub equality_multipliers: Array1<f64>,
    /// Positive negative-of-combined right-hand side.
    pub contradiction: f64,
    /// Relative uncancelled coefficient norm.
    pub stationarity_residual: f64,
}

/// Return a native program candidate and the evidence for its termination status.
///
/// Success requires `Optimal`, feasibility, and passing endpoint KKT checks.
/// Multipliers use `gradient + Aᵀλ + Eᵀν - lower + upper = 0`.
/// Infeasible and unbounded outcomes never report success.
#[derive(Clone, Debug)]
pub struct ProgramResult {
    /// Finite candidate in original design coordinates. It can be infeasible on failure.
    pub point: Array1<f64>,
    /// Initial simplex origin, or the clipped and successfully repaired quadratic starting design.
    pub initial_point: Array1<f64>,
    /// Displacement-coordinate feasibility solve for a quadratic start, when repair was required.
    /// Its point is a scaled displacement. Its certificates apply to that retained preparation model.
    pub preparation_result: Option<Box<ProgramResult>>,
    /// Complete scaled-displacement model for checking the retained preparation certificates.
    pub preparation_program: Option<Box<LinearProgram>>,
    /// Original coefficient objective; absent only after arithmetic overflow.
    pub objective_value: Option<f64>,
    /// Explicit reason for termination, independent of history storage.
    pub status: OptimizationStatus,
    /// True only for a numerically qualified optimal candidate.
    pub success: bool,
    /// Original-model primal feasibility after qualification. None means simplex stopped during Phase I.
    pub feasible: Option<bool>,
    /// Human-readable numerical evidence and limitations.
    pub message: String,
    /// Completed simplex pivots or completed quadratic working-set changes and accepted steps.
    pub n_iterations: usize,
    /// Feasibility-phase simplex pivots, including quadratic feasibility repair.
    pub phase_one_iterations: usize,
    /// Final sum of artificial variables when a simplex feasibility phase was needed.
    pub phase_one_objective: Option<f64>,
    /// Multipliers for caller inequality rows only.
    pub inequality_multipliers: Array1<f64>,
    /// Multipliers for caller equality rows only.
    pub equality_multipliers: Array1<f64>,
    /// One nonnegative lower-bound multiplier per coordinate; zero for an absent bound.
    pub lower_bound_multipliers: Array1<f64>,
    /// One nonnegative upper-bound multiplier per coordinate; zero for an absent bound.
    pub upper_bound_multipliers: Array1<f64>,
    /// Tight-row mask: caller inequalities, all upper coordinates, all lower coordinates.
    /// An absent infinite bound is never tight. A tight row can have a zero multiplier.
    pub active_inequalities: Array1<bool>,
    /// Independent endpoint residuals and an optional convex lower bound.
    pub evidence: KktEvidence,
    /// Verified improving recession direction from the exactly feasible returned point.
    /// Unavailable exact origin or direction evidence leaves this field absent.
    pub unbounded_ray: Option<Array1<f64>>,
    /// Numerical separating certificate for an infeasible outcome.
    pub infeasibility_certificate: Option<InfeasibilityCertificate>,
    /// Smallest eigenvalue of the diagonally balanced Q, when Q is nonzero.
    pub minimum_scaled_eigenvalue: Option<f64>,
    /// Wall-clock seconds for this solver call.
    pub elapsed_seconds: f64,
    /// Selected numerical steps. Empty when history is disabled.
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

/// Keep a canonical simplex basis and the row operations used to derive its dual variables.
struct Tableau {
    dimension: usize,
    a: DMatrix<f64>,
    b: DVector<f64>,
    transform: DMatrix<f64>,
    basis: Vec<usize>,
    artificial: Vec<bool>,
    signs: Vec<f64>,
    original_a: DMatrix<f64>,
    original_b: DVector<f64>,
}

/// Describe a simplex phase endpoint without assigning mathematical success prematurely.
enum PhaseEnd {
    Stationary,
    Limit,
    Ray(DVector<f64>),
    Numerical,
}

/// Minimize a linear coefficient model with native two-phase primal simplex.
///
/// # Inputs and outputs
/// Supply finite coefficients, affine rows, ordered bounds, and validated options.
/// Return a candidate, original-row multipliers, phase counts, certificates, and optional pivots.
/// No starting point is needed. Phase I constructs a feasible basis.
/// Invalid models return `Err`; budget or numerical termination returns a non-successful result.
///
/// # Algorithm and limits
/// Split each unrestricted variable into positive and negative nonnegative variables.
/// Add finite bounds as inequalities, then add slack and artificial variables.
/// Phase I minimizes artificial variables. Phase II minimizes the original objective.
/// Dantzig selects the largest improving reduced cost. Optional Bland selection limits exact-arithmetic cycling.
/// Independent original-coordinate residuals qualify every claimed optimum or recession ray.
/// Finite-point optimality and Phase-I separating checks use the supplied numerical tolerances.
/// Final row allowances are `t * (abs(b) + abs(A) * (abs(x) + s))`.
/// Bound allowances are `t * (s + abs(bound) + abs(x))`.
/// Coordinate scale `s` is the positive finite bound width, or the maximum endpoint magnitude after width overflow.
/// Fixed or unbounded coordinates use one.
/// These scales define cross-language tolerance agreement, rather than a native tableau rounding bound.
/// Native split columns stay in caller units. Wide bounds loosen qualification; narrow bounds tighten it.
/// Unboundedness requires an exactly feasible returned origin and exact original-row recession signs.
/// Unsafe products or an approximate origin leave unboundedness unclassified.
pub fn solve_linear_program(
    program: &LinearProgram,
    options: &SimplexOptions,
) -> Result<ProgramResult> {
    let started = Instant::now();
    program.validate()?;
    options.validate()?;
    let n = program.linear.len();
    let model = constraint_model(&program.constraints, &program.bounds);
    let mut tableau = make_tableau(&model, n);
    let mut result = empty_result(n, &program.constraints);
    result.initial_point = original_point(&tableau, n);
    let mut pivots = 0;
    let mut phase_one = DVector::zeros(tableau.a.ncols());
    for (j, artificial) in tableau.artificial.iter().enumerate() {
        if *artificial {
            phase_one[j] = 1.0;
        }
    }
    let has_artificial = tableau.artificial.iter().any(|&v| v);
    let mut endpoint = PhaseEnd::Stationary;
    if has_artificial {
        endpoint = simplex_phase(
            &mut tableau,
            &phase_one,
            1,
            program,
            options,
            &mut pivots,
            &mut result.history,
        );
        result.phase_one_iterations = pivots;
        result.phase_one_objective = Some(basic_objective(&tableau, &phase_one));
        if matches!(endpoint, PhaseEnd::Stationary)
            && result.phase_one_objective.unwrap_or(f64::INFINITY) > options.feasibility_tolerance
        {
            let dual = tableau_dual(&tableau, &phase_one);
            result.infeasibility_certificate =
                separating_certificate(&model, &tableau, &dual, options.optimality_tolerance);
            result.status = if result.infeasibility_certificate.is_some() {
                OptimizationStatus::Infeasible
            } else {
                OptimizationStatus::NumericalError
            };
            result.message = if result.infeasibility_certificate.is_some() {
                "Phase I found positive artificial mass and a numerical separating certificate."
            } else {
                "Positive Phase-I objective lacked a valid separating certificate."
            }
            .into();
            endpoint = PhaseEnd::Numerical;
        } else if matches!(endpoint, PhaseEnd::Stationary) {
            endpoint = remove_artificial_basis(
                &mut tableau,
                options.max_iterations,
                &mut pivots,
                program,
                options,
                &mut result.history,
            );
            result.phase_one_iterations = pivots;
        }
    }
    let objective_scale = max_abs(program.linear.iter().copied());
    let objective_scale = if program.linear.iter().all(|&v| v == 0.0) {
        1.0
    } else {
        objective_scale
    };
    let mut cost = DVector::zeros(tableau.a.ncols());
    for j in 0..n {
        cost[j] = program.linear[j] / objective_scale;
        cost[n + j] = -cost[j];
    }
    let phase_two_started = matches!(endpoint, PhaseEnd::Stationary);
    if phase_two_started {
        endpoint = simplex_phase(
            &mut tableau,
            &cost,
            2,
            program,
            options,
            &mut pivots,
            &mut result.history,
        );
    }
    result.point = original_point(&tableau, n);
    restore_bound_roundoff(
        &mut result.point,
        &program.bounds,
        options.feasibility_tolerance,
    );
    result.objective_value =
        objective_value(&result.point, &program.linear, program.constant, None);
    result.n_iterations = pivots;
    let dual = tableau_dual(&tableau, &cost);
    let (lambda, nu) = original_multipliers(&model, &tableau, &dual, objective_scale);
    install_multipliers(&mut result, &model, &lambda, &nu);
    result.evidence = kkt_evidence(
        &result.point,
        &program.linear,
        program.constant,
        None,
        &program.constraints,
        &program.bounds,
        &result,
    );
    let primal_feasible = result.point.iter().all(|v| v.is_finite())
        && result.evidence.primal_residual <= options.feasibility_tolerance;
    result.feasible = phase_two_started.then_some(primal_feasible);
    if result.infeasibility_certificate.is_none() {
        match endpoint {
            PhaseEnd::Stationary => {
                if qualified_optimum(&result, options.optimality_tolerance) {
                    result.status = OptimizationStatus::Optimal;
                    result.message = "Original-model feasibility, multiplier signs, stationarity, and complementarity passed; available dual-gap evidence also passed.".into();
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
                let ray = Array1::from_iter((0..n).map(|j| ray[j] - ray[n + j]));
                if primal_feasible
                    && verified_ray(
                        &result.point,
                        &ray,
                        &program.linear,
                        None,
                        &program.constraints,
                        &program.bounds,
                    )
                {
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
    mark_tight_rows(&mut result, &model, options.feasibility_tolerance);
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Minimize a numerically convex quadratic model with feasible active-set steps.
///
/// # Inputs and outputs
/// Supply finite coefficients, one finite initial vector, affine rows, bounds, and options.
/// An infeasible start is repaired by the native Phase-I linear solver.
/// Return original-row multipliers, Karush-Kuhn-Tucker (KKT) residuals, a possible recession ray, and optional history.
/// Negative curvature is invalid input. Ordinary budget and arithmetic stops return explicit results.
///
/// # Algorithm and limits
/// Keep independent active rows as a working set. Tangent directions preserve these rows.
/// Solve the reduced quadratic with symmetric eigenvectors and independently resolved positive curvature.
/// Retain tiny positive curvature when cancellation does not obscure its sign.
/// An exact floating-point expansion must certify flatness before a descending component defines a ray.
/// Unresolved curvature returns numerical failure, rather than a false unbounded certificate.
/// Unboundedness also requires an exactly feasible returned origin, independently from finite-point tolerances.
/// Move to the reduced minimum or the first inactive blocking inequality.
/// Working-set multipliers solve `W' lambda = -(g + H p)`, where `p` is the tangent step, so they belong to
/// the corrected point `x + p`.
/// A small tangent step requests the KKT checks. Acceptance applies this final small correction.
/// A failed check of the corrected point returns `NumericalError`, with the failed certificate as its evidence.
/// A trial that cannot change the represented point receives the same complete KKT qualification before a no-progress stop.
/// A proposed recession ray cannot use this fallback to claim optimality.
/// The full tangent step must also leave the point unchanged, and no material multiplier may require release.
/// Numerical convexity and residual checks depend on scaling and the supplied tolerances.
pub fn solve_quadratic_program(
    program: &QuadraticProgram,
    initial_point: ArrayView1<'_, f64>,
    options: &ActiveSetOptions,
) -> Result<ProgramResult> {
    let started = Instant::now();
    program.validate()?;
    options.validate()?;
    let n = program.linear.len();
    if initial_point.len() != n || initial_point.iter().any(|v| !v.is_finite()) {
        return invalid("initial_point must be a matching finite vector");
    }
    let (q, minimum) = checked_quadratic(&program.quadratic, n)?;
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
        let feasible = solve_linear_program(
            &repair,
            &SimplexOptions {
                max_iterations: options.feasibility_max_iterations,
                feasibility_tolerance: options.feasibility_tolerance,
                optimality_tolerance: options.optimality_tolerance,
                retain_history: false,
                pivot_rule: PivotRule::Dantzig,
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
    let equality_rows = independent_rows(&model.e, options.rank_tolerance);
    for i in 0..model.a.nrows() {
        let slack = model.b[i] - row_dot(&model.a, i, &x);
        if slack.abs() <= options.feasibility_tolerance * (1.0 + model.b[i].abs()) {
            let w = working_matrix(&model, &equality_rows, &active);
            if independent_of(&w, &model.a.row(i).transpose(), options.rank_tolerance) {
                active.push(i);
            }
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
        let z = null_space(&w, options.rank_tolerance);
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
        let multipliers = solve_multipliers(&w, &(&gradient + &h * &direction));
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
                options.optimality_tolerance,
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
                retain_program_iteration(&mut result, options.retain_history, 3, &active, &[], 0.0);
                break;
            }
        }
        if take_step {
            let mut alpha = if ray { f64::INFINITY } else { 1.0 };
            let mut blocker = None;
            for i in 0..model.a.nrows() {
                if active.contains(&i) {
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
                            options.optimality_tolerance,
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
                let w = working_matrix(&model, &equality_rows, &active);
                if independent_of(&w, &model.a.row(i).transpose(), options.rank_tolerance) {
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
        retain_program_iteration(
            &mut result,
            options.retain_history,
            3,
            &active,
            &[],
            step_size,
        );
    }
    result.point = array(&x);
    result.objective_value =
        objective_value(&result.point, &program.linear, program.constant, Some(&q));
    // Return current working-set multipliers on budget and numerical endpoints as diagnostic evidence.
    if result.status != OptimizationStatus::Optimal {
        let gradient = &h * &x + &c;
        let w = working_matrix(&model, &equality_rows, &active);
        let z = null_space(&w, options.rank_tolerance);
        // An unresolved tangent solve leaves no correction, so the multipliers use the plain gradient.
        let corrected = tangent_direction(&h, &gradient, &z)
            .map_or_else(|| gradient.clone(), |(p, _)| &gradient + &h * p);
        if let Some(values) = solve_multipliers(&w, &corrected) {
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
    let eigen = SymmetricEigen::new(balanced);
    let minimum = eigen.eigenvalues.min();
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

/// Construct a feasible nonnegative basis using slacks and artificial variables.
fn make_tableau(model: &ConstraintModel, n: usize) -> Tableau {
    let rows = model.a.nrows() + model.e.nrows();
    let artificial_count =
        (0..model.a.nrows()).filter(|&i| model.b[i] < 0.0).count() + model.e.nrows();
    let columns = 2 * n + model.a.nrows() + artificial_count;
    let mut a = DMatrix::zeros(rows, columns);
    let mut b = DVector::zeros(rows);
    let mut basis = Vec::new();
    let mut artificial = vec![false; columns];
    let mut signs = Vec::new();
    let mut next_artificial = 2 * n + model.a.nrows();
    for i in 0..rows {
        let inequality = i < model.a.nrows();
        let rhs = if inequality {
            model.b[i]
        } else {
            model.d[i - model.a.nrows()]
        };
        let sign = if rhs < 0.0 { -1.0 } else { 1.0 };
        signs.push(sign);
        b[i] = sign * rhs;
        for j in 0..n {
            let coefficient = sign
                * if inequality {
                    model.a[(i, j)]
                } else {
                    model.e[(i - model.a.nrows(), j)]
                };
            a[(i, j)] = coefficient;
            a[(i, n + j)] = -coefficient;
        }
        if inequality {
            a[(i, 2 * n + i)] = sign;
        }
        if inequality && sign > 0.0 {
            basis.push(2 * n + i);
        } else {
            a[(i, next_artificial)] = 1.0;
            artificial[next_artificial] = true;
            basis.push(next_artificial);
            next_artificial += 1;
        }
    }
    Tableau {
        dimension: n,
        original_a: a.clone(),
        original_b: b.clone(),
        a,
        b,
        transform: DMatrix::identity(rows, rows),
        basis,
        artificial,
        signs,
    }
}

/// Sum basic costs times right-hand sides for a matching canonical tableau.
fn basic_objective(tableau: &Tableau, cost: &DVector<f64>) -> f64 {
    tableau
        .basis
        .iter()
        .enumerate()
        .map(|(i, &j)| cost[j] * tableau.b[i])
        .sum()
}

/// Recover dual row weights from accumulated canonical row operations and basic costs.
fn tableau_dual(tableau: &Tableau, cost: &DVector<f64>) -> DVector<f64> {
    let basic = DVector::from_iterator(tableau.basis.len(), tableau.basis.iter().map(|&j| cost[j]));
    tableau.transform.transpose() * basic
}

/// Eliminate one entering column and exchange its basic variable, preserving all row equations.
fn pivot(tableau: &mut Tableau, row: usize, column: usize) -> bool {
    let value = tableau.a[(row, column)];
    if value == 0.0 || !value.is_finite() {
        return false;
    }
    for j in 0..tableau.a.ncols() {
        tableau.a[(row, j)] /= value;
    }
    for j in 0..tableau.transform.ncols() {
        tableau.transform[(row, j)] /= value;
    }
    tableau.b[row] /= value;
    for i in 0..tableau.a.nrows() {
        if i != row {
            let multiplier = tableau.a[(i, column)];
            for j in 0..tableau.a.ncols() {
                tableau.a[(i, j)] -= multiplier * tableau.a[(row, j)];
            }
            for j in 0..tableau.transform.ncols() {
                tableau.transform[(i, j)] -= multiplier * tableau.transform[(row, j)];
            }
            tableau.b[i] -= multiplier * tableau.b[row];
            tableau.a[(i, column)] = 0.0;
        }
    }
    tableau.a[(row, column)] = 1.0;
    tableau.basis[row] = column;
    // Rebuild full-rank bases from the original equations. This limits accumulated pivot error.
    if tableau.basis.len() == tableau.original_a.nrows() {
        let basis = DMatrix::from_fn(tableau.basis.len(), tableau.basis.len(), |i, j| {
            tableau.original_a[(i, tableau.basis[j])]
        });
        let factor = basis.lu();
        let Some(a) = factor.solve(&tableau.original_a) else {
            return false;
        };
        let Some(b) = factor.solve(&tableau.original_b) else {
            return false;
        };
        let Some(transform) =
            factor.solve(&DMatrix::identity(tableau.basis.len(), tableau.basis.len()))
        else {
            return false;
        };
        tableau.a = a;
        tableau.b = b;
        tableau.transform = transform;
    }
    // Split variable columns are exact negatives. A basic column is an exact coordinate vector.
    for (i, &basic) in tableau.basis.iter().enumerate() {
        for k in 0..tableau.a.nrows() {
            tableau.a[(k, basic)] = if i == k { 1.0 } else { 0.0 };
        }
    }
    for j in 0..tableau.dimension {
        if tableau.basis.contains(&(tableau.dimension + j)) {
            for i in 0..tableau.a.nrows() {
                tableau.a[(i, j)] = -tableau.a[(i, tableau.dimension + j)];
            }
        } else {
            for i in 0..tableau.a.nrows() {
                tableau.a[(i, tableau.dimension + j)] = -tableau.a[(i, j)];
            }
        }
    }
    tableau
        .a
        .iter()
        .chain(tableau.b.iter())
        .chain(tableau.transform.iter())
        .all(|v| v.is_finite())
}

/// Apply the selected pivot rule until reduced costs, a ray, or the shared pivot budget stops the phase.
fn simplex_phase(
    tableau: &mut Tableau,
    cost: &DVector<f64>,
    phase: u8,
    program: &LinearProgram,
    options: &SimplexOptions,
    pivots: &mut usize,
    history: &mut Vec<ProgramIteration>,
) -> PhaseEnd {
    loop {
        let mut entering = None;
        let mut best_reduced = 0.0;
        let mut candidates = Vec::new();
        let mut largest_cost = 0.0_f64;
        for j in 0..tableau.a.ncols() {
            if tableau.basis.contains(&j) || (phase == 2 && tableau.artificial[j]) {
                continue;
            }
            if j < 2 * tableau.dimension {
                let opposite = if j < tableau.dimension {
                    j + tableau.dimension
                } else {
                    j - tableau.dimension
                };
                if tableau.basis.contains(&opposite) {
                    continue;
                }
            }
            let reduction: f64 = tableau
                .basis
                .iter()
                .enumerate()
                .map(|(i, &basic)| cost[basic] * tableau.a[(i, j)])
                .sum();
            let reduced = cost[j] - reduction;
            let roundoff = 32.0
                * f64::EPSILON
                * (cost[j].abs()
                    + tableau
                        .basis
                        .iter()
                        .enumerate()
                        .map(|(i, &basic)| (cost[basic] * tableau.a[(i, j)]).abs())
                        .sum::<f64>());
            if !reduced.is_finite() {
                return PhaseEnd::Numerical;
            }
            largest_cost = largest_cost.max(reduced.abs());
            if reduced < -roundoff {
                candidates.push((j, reduced));
            }
        }
        let cost_unit = if phase == 2 {
            let scale = max_abs(program.linear.iter().copied());
            if scale > 0.0 { 1.0 / scale } else { 1.0 }
        } else {
            1.0
        };
        let gain_tolerance =
            options.optimality_tolerance * cost_unit.max(basic_objective(tableau, cost).abs());
        for (j, reduced) in candidates {
            if -reduced <= options.optimality_tolerance * largest_cost {
                // A small reduced cost can still change the objective materially over a wide range.
                let mut maximum_step = f64::INFINITY;
                for i in 0..tableau.a.nrows() {
                    let coefficient = tableau.a[(i, j)];
                    let cancellation_bound = 64.0
                        * f64::EPSILON
                        * (0..tableau.original_a.nrows())
                            .map(|k| (tableau.transform[(i, k)] * tableau.original_a[(k, j)]).abs())
                            .sum::<f64>();
                    if coefficient > cancellation_bound {
                        maximum_step = maximum_step.min(tableau.b[i].max(0.0) / coefficient);
                    }
                }
                if maximum_step.is_finite() && -reduced * maximum_step <= gain_tolerance {
                    continue;
                }
            }
            if options.pivot_rule == PivotRule::Bland {
                entering = Some(j);
                break;
            }
            if entering.is_none() || reduced < best_reduced {
                entering = Some(j);
                best_reduced = reduced;
            }
        }
        let Some(column) = entering else {
            return PhaseEnd::Stationary;
        };
        let mut leaving = None;
        let mut ratio = f64::INFINITY;
        for i in 0..tableau.a.nrows() {
            let coefficient = tableau.a[(i, column)];
            let cancellation_bound = 64.0
                * f64::EPSILON
                * (0..tableau.original_a.nrows())
                    .map(|k| (tableau.transform[(i, k)] * tableau.original_a[(k, column)]).abs())
                    .sum::<f64>();
            if coefficient > cancellation_bound {
                let candidate = tableau.b[i].max(0.0) / coefficient;
                if candidate < ratio
                    || (candidate == ratio
                        && options.pivot_rule == PivotRule::Bland
                        && leaving.is_none_or(|old| tableau.basis[i] < tableau.basis[old]))
                {
                    ratio = candidate;
                    leaving = Some(i);
                }
            }
        }
        let Some(row) = leaving else {
            let mut ray = DVector::zeros(tableau.a.ncols());
            ray[column] = 1.0;
            for (i, &basic) in tableau.basis.iter().enumerate() {
                ray[basic] = -tableau.a[(i, column)];
            }
            return PhaseEnd::Ray(ray);
        };
        if *pivots >= options.max_iterations {
            return PhaseEnd::Limit;
        }
        if !pivot(tableau, row, column) {
            return PhaseEnd::Numerical;
        }
        *pivots += 1;
        record_pivot(tableau, program, options, history, *pivots, phase, ratio);
    }
}

/// Remove zero artificial basic variables by pivots, or delete redundant transformed rows.
fn remove_artificial_basis(
    tableau: &mut Tableau,
    limit: usize,
    pivots: &mut usize,
    program: &LinearProgram,
    options: &SimplexOptions,
    history: &mut Vec<ProgramIteration>,
) -> PhaseEnd {
    let mut i = 0;
    while i < tableau.basis.len() {
        if !tableau.artificial[tableau.basis[i]] {
            i += 1;
            continue;
        }
        let entering = (0..tableau.a.ncols()).find(|&j| {
            !tableau.artificial[j]
                && !tableau.basis.contains(&j)
                && tableau.a[(i, j)].abs() > 64.0 * f64::EPSILON
        });
        if let Some(j) = entering {
            if *pivots >= limit {
                return PhaseEnd::Limit;
            }
            if !pivot(tableau, i, j) {
                return PhaseEnd::Numerical;
            }
            *pivots += 1;
            record_pivot(tableau, program, options, history, *pivots, 1, 0.0);
            i += 1;
        } else {
            if tableau.b[i].abs() > options.feasibility_tolerance {
                return PhaseEnd::Numerical;
            }
            tableau.a = tableau.a.clone().remove_row(i);
            tableau.b = tableau.b.clone().remove_row(i);
            tableau.transform = tableau.transform.clone().remove_row(i);
            tableau.basis.remove(i);
        }
    }
    PhaseEnd::Stationary
}

/// Map nonnegative split basic variables back to the original unrestricted design vector.
fn original_point(tableau: &Tableau, n: usize) -> Array1<f64> {
    let mut point = Array1::zeros(n);
    for (i, &j) in tableau.basis.iter().enumerate() {
        if j < n {
            point[j] += tableau.b[i];
        } else if j < 2 * n {
            point[j - n] -= tableau.b[i];
        }
    }
    point
}

/// Retain one completed simplex pivot only when history storage is enabled.
fn record_pivot(
    tableau: &Tableau,
    program: &LinearProgram,
    options: &SimplexOptions,
    history: &mut Vec<ProgramIteration>,
    iteration: usize,
    phase: u8,
    step: f64,
) {
    if options.retain_history {
        let point = original_point(tableau, program.linear.len());
        let objective_value = objective_value(&point, &program.linear, program.constant, None);
        history.push(ProgramIteration {
            iteration,
            phase,
            point,
            objective_value,
            active_inequalities: Vec::new(),
            basis: tableau.basis.clone(),
            step_size: step,
        });
    }
}

/// Convert normalized row duals into original objective and constraint units.
fn original_multipliers(
    model: &ConstraintModel,
    tableau: &Tableau,
    dual: &DVector<f64>,
    objective_scale: f64,
) -> (DVector<f64>, DVector<f64>) {
    let lambda = DVector::from_fn(model.a.nrows(), |i, _| {
        -dual[i] * tableau.signs[i] * objective_scale / model.inequality_scale[i]
    });
    let nu = DVector::from_fn(model.e.nrows(), |i, _| {
        -dual[model.a.nrows() + i] * tableau.signs[model.a.nrows() + i] * objective_scale
            / model.equality_scale[i]
    });
    (lambda, nu)
}

/// Verify Phase-I dual cancellation and a positive infeasibility contradiction.
fn separating_certificate(
    model: &ConstraintModel,
    tableau: &Tableau,
    dual: &DVector<f64>,
    tolerance: f64,
) -> Option<InfeasibilityCertificate> {
    let mut residual = 0.0_f64;
    for j in 0..tableau.original_a.ncols() {
        if !tableau.artificial[j] {
            let coefficient: f64 = (0..dual.len())
                .map(|i| tableau.original_a[(i, j)] * dual[i])
                .sum();
            if coefficient > tolerance * (1.0 + max_abs(dual.iter().copied())) {
                return None;
            }
        }
    }
    let (lambda, nu) = original_multipliers(model, tableau, dual, 1.0);
    if lambda
        .iter()
        .chain(nu.iter())
        .any(|value| !value.is_finite())
    {
        return None;
    }
    let normalized_lambda = DVector::from_fn(model.a.nrows(), |i, _| {
        lambda[i] * model.inequality_scale[i]
    });
    let normalized_nu = DVector::from_fn(model.e.nrows(), |i, _| nu[i] * model.equality_scale[i]);
    let stationarity =
        model.a.transpose() * &normalized_lambda + model.e.transpose() * &normalized_nu;
    for v in stationarity.iter() {
        residual = residual.max(
            v.abs()
                / (1.0
                    + max_abs(
                        normalized_lambda
                            .iter()
                            .chain(normalized_nu.iter())
                            .copied(),
                    )),
        );
    }
    let contradiction = tableau.original_b.dot(dual);
    if residual > tolerance || contradiction <= tolerance || !contradiction.is_finite() {
        return None;
    }
    Some(InfeasibilityCertificate {
        inequality_multipliers: array(&lambda),
        equality_multipliers: array(&nu),
        contradiction,
        stationarity_residual: residual,
    })
}

/// Create a non-successful result with correctly sized optional evidence and multiplier arrays.
fn empty_result(n: usize, constraints: &LinearConstraints) -> ProgramResult {
    ProgramResult {
        point: Array1::zeros(n),
        initial_point: Array1::zeros(n),
        preparation_result: None,
        preparation_program: None,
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
        let scale = 1.0 + model.b[i].abs() + value.abs();
        if value.is_finite() && (value - model.b[i]).abs() <= tolerance * scale {
            let index = match *location {
                BoundLocation::Inequality(j) => j,
                BoundLocation::Upper(j) => m + j,
                BoundLocation::Lower(j) => m + n + j,
            };
            result.active_inequalities[index] = true;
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
/// Nonfinite candidates or row values return infinity. An exact zero row contributes zero.
/// Coordinate scales use positive finite bound widths, maximum endpoint magnitudes after width overflow, or one otherwise.
/// Row scales are `abs(rhs) + abs(A) * (abs(x) + coordinate_scale)`.
/// Bound scales are `coordinate_scale + abs(bound) + abs(x)`.
/// Normalize row allowances before sums and bound operands before subtraction to preserve finite extreme-scale checks.
/// This simplex-only rule keeps quadratic qualification and exact recession checks independent.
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
            let value: f64 = (0..x.len()).map(|j| matrix[(i, j)] * x[j]).sum();
            if !value.is_finite() {
                return f64::INFINITY;
            }
            let (row_scale, point_scale, allowance) =
                simplex_row_allowance(matrix.row(i), rhs[i], x, &coordinate_scale);
            let difference = value - rhs[i];
            let difference = if difference.is_finite() {
                (difference / row_scale) / point_scale
            } else {
                (value / row_scale) / point_scale - (rhs[i] / row_scale) / point_scale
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
/// Linear models use simplex coordinate scales. Quadratic models retain the unit-floor primal rule.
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
        && result.evidence.duality_gap.is_none_or(|gap| {
            let objective = result.objective_value.unwrap_or(0.0).abs();
            let lower = result.evidence.dual_lower_bound.unwrap_or(0.0).abs();
            let scale = objective.max(lower).max(1.0);
            gap.is_finite()
                && gap.abs() / scale
                    <= tolerance * (1.0 / scale + objective / scale + lower / scale)
        })
}

/// Verify a feasible origin and a nonzero improving mathematical recession direction for the supplied model.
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
    for (matrix, equality) in [
        (&constraints.inequality_matrix, false),
        (&constraints.equality_matrix, true),
    ] {
        for row in matrix.rows() {
            let sign = exact_dot_sign(row.iter().zip(ray).map(|(&a, &b)| (a, b)));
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

/// Return the exact sign of a sum of finite products, or None when its expansion is unsafe.
///
/// Fused multiply-add recovers each product remainder. The lower guard keeps every product bit representable.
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
        // A double product has at most 106 significant bits. This guard preserves its lowest bit.
        if !product.is_finite() || product.abs() < f64::MIN_POSITIVE * 18014398509481984.0 {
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

/// Orthonormalize independent matrix rows with two projection passes for numerical stability.
fn row_basis(matrix: &DMatrix<f64>, tolerance: f64) -> Vec<DVector<f64>> {
    let mut basis: Vec<DVector<f64>> = Vec::new();
    for row in matrix.row_iter() {
        let mut v = row.transpose();
        let original = v.norm();
        for _ in 0..2 {
            for q in &basis {
                v -= q * v.dot(q);
            }
        }
        let length = v.norm();
        if length > tolerance * original && length > 0.0 {
            basis.push(v / length);
        }
    }
    basis
}

/// Select the original indices of independent rows using twice-projected Gram-Schmidt.
fn independent_rows(matrix: &DMatrix<f64>, tolerance: f64) -> Vec<usize> {
    let mut indices = Vec::new();
    let mut selected = DMatrix::zeros(0, matrix.ncols());
    for i in 0..matrix.nrows() {
        if independent_of(&selected, &matrix.row(i).transpose(), tolerance) {
            indices.push(i);
            selected = DMatrix::from_fn(indices.len(), matrix.ncols(), |r, c| {
                matrix[(indices[r], c)]
            });
        }
    }
    indices
}

/// Test whether a row adds a resolved component outside the supplied matrix row space.
fn independent_of(matrix: &DMatrix<f64>, row: &DVector<f64>, tolerance: f64) -> bool {
    let original = row.norm();
    let mut v = row.clone();
    let basis = row_basis(matrix, tolerance);
    for _ in 0..2 {
        for q in &basis {
            v -= q * v.dot(q);
        }
    }
    v.norm() > tolerance * original && original > 0.0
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
fn null_space(matrix: &DMatrix<f64>, tolerance: f64) -> DMatrix<f64> {
    let rows = row_basis(matrix, tolerance);
    let n = matrix.ncols();
    let mut columns: Vec<DVector<f64>> = Vec::new();
    for j in 0..n {
        let mut v = DVector::zeros(n);
        v[j] = 1.0;
        for _ in 0..2 {
            for q in rows.iter().chain(columns.iter()) {
                v -= q * v.dot(q);
            }
        }
        let norm = v.norm();
        if norm > tolerance {
            columns.push(v / norm);
        }
    }
    DMatrix::from_fn(n, columns.len(), |i, j| columns[j][i])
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

/// Solve `Wᵀ multipliers = -gradient` in the least-squares sense by Householder QR.
///
/// The caller supplies the gradient at the corrected point, `g + H p`, so the multipliers
/// describe the point that a final small correction reaches.
/// The working set has independent rows by construction, so `Wᵀ` has full column rank.
/// QR is backward stable on nearly dependent rows, and multiplier signs decide row releases.
/// Return None when a pivot is exactly zero or a multiplier is not finite.
fn solve_multipliers(w: &DMatrix<f64>, gradient: &DVector<f64>) -> Option<DVector<f64>> {
    if w.nrows() == 0 {
        return Some(DVector::zeros(0));
    }
    let factor = w.transpose().qr();
    let values = factor
        .r()
        .solve_upper_triangular(&(factor.q().transpose() * -gradient))?;
    values.iter().all(|v| v.is_finite()).then_some(values)
}

/// Retain one quadratic endpoint with its active rows, original objective, and step multiplier.
fn retain_program_iteration(
    result: &mut ProgramResult,
    retain: bool,
    phase: u8,
    active: &[usize],
    basis: &[usize],
    step_size: f64,
) {
    if retain {
        result.history.push(ProgramIteration {
            iteration: result.n_iterations,
            phase,
            point: result.point.clone(),
            objective_value: result.objective_value,
            active_inequalities: active.to_vec(),
            basis: basis.to_vec(),
            step_size,
        });
    }
}

/// Configure bounded callback coefficient recovery and independent sampled model validation.
#[derive(Clone, Debug)]
pub struct CallbackProgramOptions {
    /// Physical probe geometry, callback batch size, and optional evidence retention.
    /// Missing probe bounds inherit the solver bounds.
    pub probes: CoefficientProbeOptions,
    /// Check independent callback samples before solving the recovered model when true.
    pub validate_model: bool,
    /// Finite positive sampled consistency tolerance, checked even when validation is disabled.
    pub validation_tolerance: f64,
}

impl Default for CallbackProgramOptions {
    /// Use inherited bounded probes, retained recovery evidence, and validation at tolerance 1e-8.
    fn default() -> Self {
        Self {
            probes: CoefficientProbeOptions::default(),
            validate_model: true,
            validation_tolerance: 1e-8,
        }
    }
}

/// Keep objective and affine-constraint validation evidence separate from coefficient recovery.
#[derive(Clone, Debug)]
pub struct ProgramValidationEvidence {
    /// True only when every requested sampled consistency check passed.
    pub passed: bool,
    /// Independent scalar objective samples, predictions, and callback counts.
    pub objective: CoefficientValidationEvidence,
    /// Independent constraint samples and counts, absent when the constraint callback is absent.
    pub constraints: Option<CoefficientValidationEvidence>,
}

/// Retain a recovered coefficient program and the callback evidence that produced it.
#[derive(Clone, Debug)]
pub struct ProgramRecovery<P> {
    /// Coefficient model in the existing native program convention, even when validation fails.
    pub program: P,
    /// Objective recovery geometry, actual callback work, and optional probe values.
    pub objective_evidence: CoefficientRecoveryEvidence,
    /// Combined inequality/equality recovery evidence; no duplicate callback work per group.
    pub constraint_evidence: Option<CoefficientRecoveryEvidence>,
    /// Independent sampled checks, absent only when validation was disabled.
    pub validation: Option<ProgramValidationEvidence>,
    /// Wall-clock seconds spent on recovery and optional validation.
    pub elapsed_seconds: f64,
}

/// Return callback recovery evidence and an optional native coefficient solve.
#[derive(Clone, Debug)]
pub struct CallbackProgramResult<P> {
    /// Recovered model, route-specific recovery counts, and separate optional validation evidence.
    pub recovery: ProgramRecovery<P>,
    /// Native result, absent when optional validation rejected the model. Absence never means success.
    pub solver_result: Option<ProgramResult>,
    /// Actual constraint observation at the returned coefficient candidate, if a solve and callback exist.
    pub final_qualification: Option<CallbackProgramQualification>,
    /// Actual objective callback rows and batches across recovery and validation.
    pub objective_counts: CoefficientEvaluationCounts,
    /// Actual constraint callback rows and batches, including final candidate qualification.
    pub constraint_counts: CoefficientEvaluationCounts,
    /// Wall-clock seconds for the complete callback workflow.
    pub elapsed_seconds: f64,
}

/// Retain the real callback residuals used to qualify a coefficient-program candidate.
/// Each residual vector belongs to the returned design. Signed infinity remains a rejection or inactive signal.
#[derive(Clone, Debug)]
pub struct CallbackProgramQualification {
    /// Inequality residuals, in recovery output order. Negative infinity is satisfied.
    pub inequality: Array1<f64>,
    /// Equality residuals, in recovery output order. Either infinity fails qualification.
    pub equality: Array1<f64>,
    /// True when every residual meets the coefficient model's scaled numerical allowance.
    pub feasible: bool,
    /// Actual final callback work: one row and one batch.
    pub counts: CoefficientEvaluationCounts,
}

/// Recover an affine scalar objective and affine inequality/equality residuals inside declared program bounds.
///
/// The objective returns one group with one column. The optional constraint callback returns two groups,
/// ordered as inequality residuals `<= 0` and equality residuals `= 0`. Empty groups have zero columns.
/// Return the native coefficient model, actual recovery counts, and separate optional validation evidence.
/// A sampled mismatch is retained with `validation.passed = false`; no polynomial identity is asserted.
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

/// Recover a quadratic scalar objective and affine constraint residuals from bounded physical callback probes.
///
/// Supply the same grouped callback convention as `recover_linear_program`. Return `x^T Q x + c^T x + constant`.
/// Separate recovery and validation records retain their actual callback work. Failed sampled validation is retained.
/// Convexity and all original-model optimality or recession certificates remain the coefficient solver's responsibility.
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

/// Recover a bounded callback linear program, optionally validate it, and qualify its simplex candidate.
///
/// Supply one finite initial design within the bounds. It checks the design contract but does not seed simplex.
/// Return all callback evidence and a native result, or no solver result when sampled validation rejects the model.
/// The returned optimum and certificates concern the recovered coefficient model, not a proven callback identity.
/// One final constraint callback checks the returned design. Its residuals and all actual callback counts are retained.
/// That linear callback check uses the same coordinate-scale allowance as native simplex.
/// A violated callback withdraws success and feasibility, and changes an optimal status to infeasible.
pub fn solve_linear_program_callbacks(
    objective: &mut dyn CoefficientFunction,
    mut constraints: Option<&mut dyn CoefficientFunction>,
    initial: ArrayView1<'_, f64>,
    bounds: &ProgramBounds,
    callback_options: &CallbackProgramOptions,
    solver_options: &SimplexOptions,
) -> Result<CallbackProgramResult<LinearProgram>> {
    let started = Instant::now();
    validate_callback_initial(initial, bounds)?;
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
        Some(solve_linear_program(&recovery.program, solver_options)?)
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

/// Recover and optionally validate a callback quadratic program, then qualify its native active-set candidate.
///
/// Supply a finite initial design within the variable bounds. The native solver can repair its affine infeasibility.
/// Return separate callback evidence and the native coefficient result. Failed validation leaves `solver_result` absent.
/// The native convexity, exact feasible-origin, affine recession, and curvature checks remain unchanged.
/// A final constraint observation checks the returned design without claiming global polynomial identity.
/// Return that observation and separate objective/constraint row and batch totals across every callback phase.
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
