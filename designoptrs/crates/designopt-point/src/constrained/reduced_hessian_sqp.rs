//! Dense reduced-Hessian sequential quadratic programming (SQP).
//!
//! A quadratic program (QP) models objective change at displacement p by
//! `g^T p + p^T H p / 2`. It keeps the original bounds and linearizes the
//! other constraints. A nonnegative slack s turns each inequality c <= 0
//! into c + s = 0. Nonbasic variables stay at bounds. Basic variables
//! maintain the equations as the independent, superbasic variables move.
//! The tangent matrix Z maps those independent changes to the full step.
//! A blocking step adds a bound. An incorrect reduced-cost sign releases one.
//!
//! Limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates estimate
//! the Lagrangian Hessian H. Both ends of an accepted step use the same
//! multipliers. Applying the updates to the design rows of Z forms the
//! reduced Hessian `Z^T H Z` without storing H. Its dense factorization
//! suits problems with few superbasic variables.
//!
//! If simplex proves the linearization infeasible, elastic variables pay a
//! linear cost for residual violations. A stationary elastic model can still
//! violate the original constraints. Increasing this cost can restore descent.
//! Each new linearization tries the ordinary QP first.
//!
//! The augmented Lagrangian adds multiplier times residual and a quadratic
//! penalty to the objective including elastic cost. The residual is c + s
//! with elastic corrections when needed. A line search interpolates design,
//! multipliers, slacks and allowances together. A minimum-norm descent
//! condition sets the individual penalties. Damping limits oscillations.
//!
//! Smooth, deterministic functions and accurate derivatives are required.
//! Nearly dependent active rows can prevent a stable basis. Elastic steps
//! cannot prove nonlinear infeasibility. The method tests first-order
//! conditions on the original problem and uses the independent linear
//! program of [the constrained solvers](crate::constrained) to check for
//! feasible descent. Neither test establishes a minimum.
//!
//! Gill, Murray and Saunders (2005), *SNOPT: An SQP Algorithm for Large-Scale
//! Constrained Optimization*, sections 2.7, 2.9 and 2.11, doi:10.1137/S0036144504446096.
//! Gill, Murray and Wright (1981), *Practical Optimization*.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::VecDeque, time::Instant};

use crate::programming::{LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector, SVD};
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice, array};

use super::reduced_basis::select_basis;
use super::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstrainedProgressCallback,
    ConstraintJacobians, ConstraintResiduals, FinalCheck, ModelCalls, ModelDerivatives, ModelPoint,
    NonlinearConstraints, StationarityOptions, constraint_derivative_at, derivative_counts, finish,
    keeps_records, known_derivatives, linearization_record, objective_derivative,
    objective_gradient_at, positive, qualify_stop, validate_problem_with_empty,
    validate_sweep_offsets,
};
use crate::differentiation::{
    CoordinateControl, DerivativeControls, validate_evaluation_batch_size,
};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationBudget, EvaluationLedger, EvaluationOptions, Objective, ObjectiveEvaluation,
    OptimizationStatus, PointBounds,
};

/// Controls of [reduced_hessian_sqp].
#[derive(Clone, Debug)]
pub struct ReducedHessianSqpOptions {
    /// Iterations, callback budget, derivative stencils and history.
    /// The default uses [ConstrainedOptions] with 200 iterations, including
    /// the final first-order test.
    pub common: ConstrainedOptions,
    /// Positive absolute limit on every original first-order residual.
    /// Source constraint tolerances must also hold. Default 1e-6.
    pub tolerance: f64,
    /// Positive maximum number of secant pairs. Default 20.
    /// Tradeoff: a smaller history saves work but can slow convergence.
    pub memory: usize,
    /// Positive finite initial cost per unit of violation. Default 1e4.
    /// Successive retries at elastic stationarity multiply the cost by 10,
    /// 100 and 1000. The run keeps the increased cost.
    pub elastic_weight: f64,
    /// Positive limit on active-set iterations per QP. The feasibility search
    /// uses the same limit on simplex pivots. Default 500.
    pub max_qp_iterations: usize,
    /// Maximum step halvings per line search. Default 40.
    pub max_backtracks: usize,
    /// Mandatory final verification controls. Defaults to [StationarityOptions].
    pub stationarity: StationarityOptions,
    /// Positive finite scalar or per-coordinate scale of relative steps. Default 1.
    pub typical_x: CoordinateControl,
    /// Scale differences by the larger of coordinate magnitude and typical value.
    /// True by default. Absolute steps can round away at large coordinates.
    pub use_relative_step_size: bool,
    /// Positive maximum derivative rows per callback, or None for a full sweep.
    /// Default Some(1).
    pub evaluation_batch_size: Option<usize>,
    /// General gradient stencil with distinct integer offsets. Requires central
    /// differences. None uses the nominal stencil, also used in verification.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General Jacobian offsets, as for the gradient. Default None.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the objective decomposition of accepted designs. Default true.
    pub retain_evaluations: bool,
    /// Keep derivatives at the start of each search. Default true.
    pub retain_derivatives: bool,
}

impl Default for ReducedHessianSqpOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 200,
                ..Default::default()
            },
            tolerance: 1e-6,
            memory: 20,
            elastic_weight: 1e4,
            max_qp_iterations: 500,
            max_backtracks: 40,
            stationarity: StationarityOptions::default(),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: Some(1),
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_evaluations: true,
            retain_derivatives: true,
        }
    }
}

impl ReducedHessianSqpOptions {
    /// Check domains and combinations before any callback.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        self.stationarity.validate()?;
        positive("tolerance", self.tolerance)?;
        positive("elastic_weight", self.elastic_weight)?;
        for (name, value) in [
            ("memory", self.memory),
            ("max_qp_iterations", self.max_qp_iterations),
        ] {
            if value == 0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive."
                )));
            }
        }
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )
    }
}

/// Final working set and merit data for one [ConstrainedIteration].
#[derive(Clone, Debug, serde::Serialize)]
pub struct ReducedHessianSqpDiagnostics {
    /// Basic columns. Design variables precede inequality slacks. Positive
    /// allowances for all rows and negative ones for equalities follow in elastic mode.
    pub basic: Vec<usize>,
    /// Independent coordinates of the reduced Hessian, in the same index space.
    pub superbasic: Vec<usize>,
    /// Coordinates held at their bounds.
    pub nonbasic: Vec<usize>,
    /// Active-set iterations, including all elastic attempts.
    pub qp_iterations: usize,
    /// Successive elastic costs attempted. Empty during an ordinary QP.
    pub elastic_weights: Array1<f64>,
    /// Final QP allowances in the order above. Empty outside elastic mode.
    pub elastic_variables: Array1<f64>,
    /// QP multipliers, inequalities before equalities.
    pub multipliers: Array1<f64>,
    /// Line-search penalties in multiplier order.
    pub penalties: Array1<f64>,
    /// Accepted fraction of the displacement. Zero means no step.
    pub step_length: f64,
    /// Largest original first-order residual before the step. None in elastic mode.
    pub optimality_residual: Option<f64>,
    /// Objective decomposition at the endpoint, if retained.
    pub evaluation: Option<ObjectiveEvaluation>,
}

/// Apply H as the identity plus signed outer products of normalized vectors.
#[derive(Default)]
struct Hessian {
    pairs: VecDeque<(Array1<f64>, Array1<f64>)>,
    factors: Vec<(Array1<f64>, Array1<f64>)>,
}
impl Hessian {
    fn apply(&self, x: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut y = x.to_owned();
        for (add, remove) in &self.factors {
            let a = add.dot(&x);
            let b = remove.dot(&x);
            for j in 0..x.len() {
                y[j] += add[j] * a - remove[j] * b;
            }
        }
        y
    }
    fn update(&mut self, step: Array1<f64>, mut change: Array1<f64>, memory: usize) -> Option<()> {
        let product = self.apply(step.view());
        let curvature = step.dot(&product);
        if curvature <= 0. {
            return Some(());
        }
        // Powell damping keeps the updated curvature positive.
        let observed = step.dot(&change);
        if observed < 0.2 * curvature {
            let fraction = 0.8 * curvature / (curvature - observed);
            change = change * fraction + product * (1. - fraction);
        }
        self.pairs.push_back((step, change));
        if self.pairs.len() > memory {
            self.pairs.pop_front();
            self.factors.clear();
        }
        // Removing the oldest pair changes the factors of every later pair.
        for (s, y) in self.pairs.iter().skip(self.factors.len()) {
            let hs = self.apply(s.view());
            let (a, b) = (s.dot(y).sqrt(), s.dot(&hs).sqrt());
            if !a.is_finite() || !b.is_finite() || a == 0. || b == 0. {
                return None;
            }
            self.factors.push((y / a, hs / b));
        }
        Some(())
    }
}

struct Step {
    direction: Array1<f64>,
    elastic: Array1<f64>,
    prices: Array1<f64>,
    basic: Vec<usize>,
    superbasic: Vec<usize>,
    nonbasic: Vec<usize>,
    iterations: usize,
}

fn residuals(rows: &ConstraintResiduals) -> Array1<f64> {
    // A negative infinite inequality has a zero Jacobian. Give its slack a
    // finite interior value so the row never enters a merit calculation.
    Array1::from_iter(
        rows.inequality
            .iter()
            .map(|&g| if g == f64::NEG_INFINITY { -1. } else { g })
            .chain(rows.equality.iter().copied()),
    )
}

struct Model<'a> {
    gradient: &'a Array1<f64>,
    hessian: &'a Hessian,
    jacobian: Array2<f64>,
    residuals: Array1<f64>,
    m: usize,
    lower: Array1<f64>,
    upper: Array1<f64>,
}

enum Start {
    Feasible(Array1<f64>),
    Elastic,
}

impl Model<'_> {
    /// Try a short normal correction before seeking a feasible simplex vertex.
    fn start(&self, options: &ReducedHessianSqpOptions) -> Option<Start> {
        let n = self.gradient.len();
        let indices: Vec<_> = (0..self.residuals.len())
            .filter(|&i| i >= self.m || self.residuals[i] > 0.)
            .collect();
        if indices.iter().all(|&i| self.residuals[i] == 0.) {
            return Some(Start::Feasible(Array1::zeros(n)));
        }
        let m = indices.len();
        let matrix = DMatrix::from_fn(m, n, |i, j| self.jacobian[(indices[i], j)]);
        let rhs = DVector::from_fn(m, |i, _| -self.residuals[indices[i]]);
        let svd = SVD::try_new_unordered(matrix, true, true, f64::EPSILON, 1000)?;
        let cutoff = f64::EPSILON * n.max(m) as f64 * svd.singular_values.amax();
        let solution = svd.solve(&rhs, cutoff).ok()?;
        let candidate =
            Array1::from_shape_fn(n, |j| solution[j].clamp(self.lower[j], self.upper[j]));
        let error = self.jacobian.dot(&candidate) + &self.residuals;
        if error
            .iter()
            .enumerate()
            .all(|(i, &r)| r <= 1e-12 && (i < self.m || r >= -1e-12))
        {
            return Some(Start::Feasible(candidate));
        }
        let mut program = LinearProgram::new(
            Array1::zeros(n),
            ProgramBounds::new(self.lower.clone(), self.upper.clone()).ok()?,
        )
        .ok()?;
        program.constraints = crate::programming::LinearConstraints::new(
            self.jacobian
                .slice_axis(Axis(0), Slice::from(..self.m))
                .to_owned(),
            -&self.residuals.slice_axis(Axis(0), Slice::from(..self.m)),
            self.jacobian
                .slice_axis(Axis(0), Slice::from(self.m..))
                .to_owned(),
            -&self.residuals.slice_axis(Axis(0), Slice::from(self.m..)),
        )
        .ok()?;
        let repair = solve_linear_program(
            &program,
            &SimplexOptions {
                max_iterations: options.max_qp_iterations,
                retain_history: false,
                ..Default::default()
            },
        )
        .ok()?;
        if repair.status == OptimizationStatus::Infeasible {
            Some(Start::Elastic)
        } else if repair.success {
            Some(Start::Feasible(Array1::from_shape_fn(n, |j| {
                repair.point[j].clamp(self.lower[j], self.upper[j])
            })))
        } else {
            None
        }
    }

    /// Solve the bounded equality QP by adding and releasing bound contacts.
    fn solve(
        &self,
        start: &Start,
        weight: f64,
        options: &ReducedHessianSqpOptions,
    ) -> Option<Step> {
        let (rows, n) = self.jacobian.dim();
        let m = self.m;
        let size = match start {
            Start::Feasible(_) => n + m,
            Start::Elastic => n + 2 * rows,
        };
        let matrix = Array2::from_shape_fn((rows, size), |(i, j)| {
            if j < n {
                self.jacobian[(i, j)]
            } else if j < n + m {
                f64::from(i == j - n)
            } else if j < n + m + rows {
                -f64::from(i == j - n - m)
            } else {
                f64::from(i == j - n - rows)
            }
        });
        let lower = Array1::from_shape_fn(size, |j| if j < n { self.lower[j] } else { 0. });
        let upper =
            Array1::from_shape_fn(size, |j| if j < n { self.upper[j] } else { f64::INFINITY });
        let mut state = Array1::zeros(size);
        match start {
            Start::Feasible(d) => {
                state.slice_axis_mut(Axis(0), Slice::from(..n)).assign(d);
                for i in 0..m {
                    state[n + i] = (-self.residuals[i] - self.jacobian.row(i).dot(d)).max(0.);
                }
            }
            Start::Elastic => {
                // Start at zero displacement with the smallest possible allowances.
                for (i, &r) in self.residuals.iter().enumerate() {
                    if i < m {
                        state[n + i] = (-r).max(0.);
                    } else {
                        state[n + rows + i] = (-r).max(0.);
                    }
                    state[n + m + i] = r.max(0.);
                }
            }
        }
        let available: Vec<_> = (0..size).map(|j| lower[j] < upper[j]).collect();
        let mut free: Vec<_> = (0..size)
            .map(|j| state[j] > lower[j] && state[j] < upper[j])
            .collect();
        // A degenerate vertex can have basic variables at bounds.
        for j in select_basis(&matrix, &available, Some(&free))?.basic {
            free[j] = true;
        }
        let threshold = 1e-9_f64.min(0.1 * options.tolerance);
        for iteration in 1..=options.max_qp_iterations {
            let basis = select_basis(&matrix, &free, None)?;
            let z = basis.tangent()?;
            let product = self
                .hessian
                .apply(state.slice_axis(Axis(0), Slice::from(..n)));
            let cost = Array1::from_shape_fn(size, |j| {
                if j < n {
                    self.gradient[j] + product[j]
                } else if j < n + m {
                    0.
                } else {
                    weight
                }
            });
            let reduced = z.t().dot(&cost);
            if reduced.iter().any(|r| !r.is_finite()) {
                return None;
            }
            if reduced.iter().all(|r| r.abs() <= threshold) {
                // A stationary face is optimal only if all bound prices have valid signs.
                let prices = basis.solve_transpose(&(-cost.select(Axis(0), &basis.basic)))?;
                let reduced_cost = cost + matrix.t().dot(&prices);
                let mut worst = threshold;
                let mut entering = None;
                for (j, &r) in reduced_cost.iter().enumerate() {
                    if !r.is_finite() {
                        return None;
                    }
                    let violation = if state[j] == lower[j] { -r } else { r };
                    if !free[j] && available[j] && violation > worst {
                        worst = violation;
                        entering = Some(j);
                    }
                }
                if let Some(j) = entering {
                    free[j] = true;
                    continue;
                }
                // The merit derivative assumes that the augmented equations hold.
                for (row, &r) in matrix.rows().into_iter().zip(&self.residuals) {
                    let scale = 1.
                        + r.abs()
                        + row
                            .iter()
                            .zip(&state)
                            .map(|(a, x)| (a * x).abs())
                            .sum::<f64>();
                    let mismatch = row.dot(&state) + r;
                    if !scale.is_finite() || !mismatch.is_finite() || mismatch.abs() > 1e-10 * scale
                    {
                        return None;
                    }
                }
                return Some(Step {
                    direction: state.slice_axis(Axis(0), Slice::from(..n)).to_owned(),
                    elastic: state.slice_axis(Axis(0), Slice::from(n + m..)).to_owned(),
                    prices,
                    basic: basis.basic,
                    superbasic: basis.independent,
                    nonbasic: (0..size).filter(|&i| !free[i]).collect(),
                    iterations: iteration,
                });
            }
            // Only design coordinates have curvature. Form Z^T H Z on this face.
            let design = z.slice_axis(Axis(0), Slice::from(..n));
            let mut hz = Array2::zeros(design.dim());
            for (j, column) in design.columns().into_iter().enumerate() {
                hz.column_mut(j).assign(&self.hessian.apply(column));
            }
            let curvature = design.t().dot(&hz);
            let k = reduced.len();
            let system = DMatrix::from_fn(k, k, |i, j| curvature[(i, j)]);
            let delta = system
                .lu()
                .solve(&DVector::from_fn(k, |i, _| -reduced[i]))?;
            let direction = z.dot(&Array1::from_iter(delta.iter().copied()));
            if direction.iter().any(|d| !d.is_finite()) {
                return None;
            }
            let mut length = f64::INFINITY;
            let mut leaving = 0;
            for (j, &d) in direction.iter().enumerate() {
                if d == 0. {
                    continue;
                }
                let bound = if d > 0. { upper[j] } else { lower[j] };
                let ratio = (bound - state[j]) / d;
                if ratio < length {
                    length = ratio;
                    leaving = j;
                }
            }
            for j in 0..size {
                state[j] = (state[j] + length.min(1.) * direction[j]).clamp(lower[j], upper[j]);
            }
            if length <= 1. {
                state[leaving] = if direction[leaving] > 0. {
                    upper[leaving]
                } else {
                    lower[leaving]
                };
                free[leaving] = false;
            }
        }
        None
    }

    /// First-order residuals at the base design, with or without elastic allowances.
    fn optimality(&self, prices: &Array1<f64>, weight: Option<f64>) -> Option<f64> {
        let lagrangian = self.gradient + &self.jacobian.t().dot(prices);
        let mut error = 0_f64;
        for (j, &d) in lagrangian.iter().enumerate() {
            if !d.is_finite() {
                return None;
            }
            error = error.max((-d).clamp(self.lower[j], self.upper[j]).abs());
        }
        for (i, &r) in self.residuals.iter().enumerate() {
            let price = prices[i];
            if let Some(w) = weight {
                // Both the positive and negative allowances have lower bound zero.
                error = error.max(price - w).max(((w - price) * r.max(0.)).abs());
                if i >= self.m {
                    error = error.max(-price - w).max(((w + price) * r.min(0.)).abs());
                }
            }
            if i < self.m {
                let residual = if weight.is_some() { r.min(0.) } else { r };
                error = error
                    .max(-price)
                    .max(residual)
                    .max((price * residual).abs());
            } else if weight.is_none() {
                error = error.max(r.abs());
            }
        }
        error.is_finite().then_some(error)
    }
}

/// Gill, Murray and Saunders, equation (2.4).
struct Penalties {
    values: Array1<f64>,
    damping: f64,
    trend: std::cmp::Ordering,
}
impl Penalties {
    fn update(&mut self, residual: &Array1<f64>, slope: f64, curvature: f64) -> Option<f64> {
        // Minimize the penalty norm subject to enough descent on the joint line.
        let squares = residual.mapv(|r| r * r);
        let target = slope + 0.5 * curvature;
        if !target.is_finite() || squares.iter().any(|r| !r.is_finite()) {
            return None;
        }
        let scale = squares.iter().copied().fold(0., f64::max);
        let old = self.values.clone();
        let mut minimum = Array1::zeros(squares.len());
        if scale > 0. && target > 0. {
            let normal = &squares / scale;
            minimum = &normal * (target / scale / normal.dot(&normal));
        }
        for (i, &v) in old.iter().enumerate() {
            let limit = minimum[i] + self.damping;
            let damped = if v < 4. * limit {
                v
            } else {
                v.sqrt() * limit.sqrt()
            };
            self.values[i] = minimum[i].max(damped);
        }
        let scale = old.iter().chain(&self.values).copied().fold(1., f64::max);
        let norm = |x: &Array1<f64>| x.iter().map(|v| (v / scale).powi(2)).sum::<f64>().sqrt();
        let trend = norm(&self.values).partial_cmp(&norm(&old))?;
        if !trend.is_eq() && trend != self.trend {
            if !self.trend.is_eq() {
                self.damping *= 2.;
            }
            self.trend = trend;
        }
        let derivative = slope - self.values.dot(&squares);
        derivative.is_finite().then_some(derivative)
    }
}

struct Search<'a> {
    current: &'a ModelPoint,
    bounds: &'a PointBounds,
    multipliers: &'a Array1<f64>,
    elastic_weight: Option<f64>,
    max_backtracks: usize,
}

#[allow(
    clippy::large_enum_variant,
    reason = "The search returns one short-lived value. Keep the array descriptors inline to avoid a new allocation on every accepted step."
)]
enum SearchOutcome {
    Accepted(ModelPoint, Array1<f64>, f64),
    Stopped(OptimizationStatus),
}

impl Search<'_> {
    /// Move the primal, dual, slack and elastic coordinates along one line.
    fn run(
        &self,
        calls: &mut ModelCalls<'_, '_>,
        model: &Model<'_>,
        step: &Step,
        penalties: &mut Penalties,
    ) -> Result<SearchOutcome> {
        let d = &step.direction;
        let dual_step = &step.prices - self.multipliers;
        let mut base = model.residuals.clone();
        let (mut cost, mut cost_change) = (0., 0.);
        if let Some(weight) = self.elastic_weight {
            base.fill(0.);
            cost = weight * super::l1_violation(&self.current.residuals);
            cost_change = weight * step.elastic.sum() - cost;
        } else {
            // Minimize the merit over nonnegative starting slacks.
            for i in 0..model.m {
                let rho = penalties.values[i];
                let price = self.multipliers[i];
                let slack = if rho > 0. {
                    (-base[i] - price / rho).max(0.)
                } else if price > 0. {
                    0.
                } else {
                    (-base[i]).max(0.)
                };
                base[i] += slack;
            }
        }
        // The QP equations determine the combined slack and elastic change.
        let correction = &base - &model.residuals;
        let correction_step = -&base - model.jacobian.dot(d);
        let slope =
            model.gradient.dot(d) + cost_change + (&dual_step - self.multipliers).dot(&base);
        let curvature = d.dot(&model.hessian.apply(d.view()));
        let Some(slope) = penalties.update(&base, slope, curvature) else {
            return Ok(SearchOutcome::Stopped(OptimizationStatus::NumericalError));
        };
        let penalty = |r: &Array1<f64>| 0.5 * penalties.values.dot(&r.mapv(|x| x * x));
        let merit = self.current.objective + cost + self.multipliers.dot(&base) + penalty(&base);
        if !merit.is_finite() {
            return Ok(SearchOutcome::Stopped(OptimizationStatus::NumericalError));
        }
        let mut alpha = 1.;
        for _ in 0..=self.max_backtracks {
            let point = Array1::from_shape_fn(d.len(), |j| {
                (self.current.point[j] + alpha * d[j])
                    .clamp(self.bounds.lower()[j], self.bounds.upper()[j])
            });
            if slope >= 0. || point == self.current.point {
                break;
            }
            if point.iter().all(|v| v.is_finite()) {
                let Some(objective) = calls.objective_value(point.view(), self.bounds)? else {
                    return Ok(SearchOutcome::Stopped(OptimizationStatus::MaxEvaluations));
                };
                if objective.is_finite() {
                    let Some(rows) = calls.constraint_values(point.view(), self.bounds)? else {
                        return Ok(SearchOutcome::Stopped(OptimizationStatus::MaxEvaluations));
                    };
                    let prices = self.multipliers + &(&dual_step * alpha);
                    let trial = residuals(&rows) + &correction + &correction_step * alpha;
                    let value = objective
                        + cost
                        + alpha * cost_change
                        + prices.dot(&trial)
                        + penalty(&trial);
                    if !rows.rejected()
                        && value.is_finite()
                        && (self.elastic_weight.is_none() || value < merit)
                        && value <= merit + 1e-4 * alpha * slope
                    {
                        return Ok(SearchOutcome::Accepted(
                            ModelPoint {
                                point,
                                objective,
                                residuals: rows,
                            },
                            prices,
                            alpha,
                        ));
                    }
                }
            }
            alpha *= 0.5;
        }
        Ok(SearchOutcome::Stopped(OptimizationStatus::NoFeasibleStep))
    }
}

/// Linear sources have exact normals. A user callback still takes precedence.
fn jacobian_at(
    calls: &mut ModelCalls<'_, '_>,
    point: &Array1<f64>,
    values: &ConstraintResiduals,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    options: &ReducedHessianSqpOptions,
) -> Result<Option<ConstraintJacobians>> {
    if calls.constraints.bound_only {
        return Ok(Some(ConstraintJacobians {
            inequality: Array2::zeros((0, point.len())),
            equality: Array2::zeros((0, point.len())),
        }));
    }
    if callbacks.jacobian.is_none()
        && let Some(rows) = calls.constraints.linear_rows()
    {
        return Ok(Some(ConstraintJacobians {
            inequality: rows.inequality_matrix.clone(),
            equality: rows.equality_matrix.clone(),
        }));
    }
    Ok(constraint_derivative_at(
        calls,
        point,
        values,
        bounds,
        controls,
        options.common.difference_scheme,
        callbacks,
    )?
    .map(|(j, _)| j))
}

/// Minimize a smooth scalar objective with equality, inequality and bound constraints.
///
/// The start must lie in the box. It may violate other constraints.
/// Use [NonlinearConstraints::bound_only] for boxes. Convergence requires
/// original first-order feasibility, stationarity and complementarity tests
/// and independent stationarity verification. Progress sees every completed record.
///
/// # Errors
///
/// Invalid controls and designs give `InvalidInput`. Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
/// use designopt_point::reduced_hessian_sqp::{
///     ReducedHessianSqpOptions, reduced_hessian_sqp,
/// };
/// use ndarray::{ArrayView1, array};
/// let mut rows = |x: ArrayView1<'_,f64>| {
///     ConstraintResiduals::new(array![],array![x[0]-2.*x[1]])
/// };
/// let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows,None,None)?;
/// let result = reduced_hessian_sqp(
///     &mut |x: ArrayView1<'_,f64>| Ok(x[0].powi(2)/2.+2.*(x[1]-5.).powi(2)), array![0.,0.].view(),
///     &PointBounds::unbounded(2)?, &mut constraints,
///     &ReducedHessianSqpOptions::default(),None,
/// )?;
/// assert!(result.success && (result.point[0]-5.).abs()<1e-5);
/// # Ok::<(),designopt_core::DesignOptError>(())
/// ```
pub fn reduced_hessian_sqp(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &ReducedHessianSqpOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    reduced_hessian_sqp_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [reduced_hessian_sqp] with optional analytic derivatives.
///
/// A gradient has one finite entry per design variable. Inequality and equality
/// Jacobians have one row per residual and one column per variable. Missing
/// providers use bounded differences or the exact coefficients of a linear source.
///
/// # Errors
///
/// As for [reduced_hessian_sqp]. Invalid callback outputs give `Evaluation`.
pub fn reduced_hessian_sqp_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &ReducedHessianSqpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    let n = bounds.dimension();
    options.typical_x.expand(n, "typical_x")?;
    let common = &options.common;
    let check = FinalCheck::new(
        common,
        Some(&options.stationarity),
        options.use_relative_step_size,
        &options.typical_x,
        options.evaluation_batch_size,
    );
    let g_step = CoordinateControl::Scalar(common.gradient_step);
    let j_step = CoordinateControl::Scalar(common.jacobian_step);
    let g_controls =
        check
            .derivatives
            .sweep(&g_step, options.gradient_relative_points.as_ref(), false);
    let j_controls =
        check
            .derivatives
            .sweep(&j_step, options.jacobian_relative_points.as_ref(), false);
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: common.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut history = VecDeque::new();
    let endpoint = calls.evaluate(&initial_point.to_owned())?;
    let initial_objective = endpoint.objective();
    let Some(initial) = endpoint.complete() else {
        let mut result = finish(
            &mut calls,
            initial_point.to_owned(),
            None,
            bounds,
            OptimizationStatus::MaxEvaluations,
            None,
            None,
            Array1::zeros(0),
            Array1::zeros(0),
            0,
            history,
            start,
        )?;
        result.initial_objective_value = initial_objective;
        result.objective_value = initial_objective;
        return Ok(result);
    };
    let mut current = initial.clone();
    let mut status = if initial.objective.is_finite() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::NoFiniteCandidate
    };
    let fixed = bounds.lower() == bounds.upper();
    let m = current.residuals.inequality.len();
    let mut multipliers = Array1::zeros(m + current.residuals.equality.len());
    let mut penalties = Penalties {
        values: multipliers.clone(),
        damping: 1.,
        trend: std::cmp::Ordering::Equal,
    };
    let mut weight = options.elastic_weight;
    let mut increases = 0;
    let mut hessian = Hessian::default();
    let mut initial_gradient = None;
    let mut last_derivatives: Option<(Array1<f64>, ModelDerivatives)> = None;
    let mut fraction = None;
    let mut completed = 0;
    let retain = keeps_records(common) || progress.is_some();
    'major: for iteration in 1..=common.max_iterations {
        if status != OptimizationStatus::MaxIterations {
            break;
        }
        if current.residuals.rejected() {
            status = OptimizationStatus::NumericalError;
            break;
        }
        if fixed {
            status = if current.residuals.feasible(&calls.constraints.tolerances)? {
                OptimizationStatus::Converged
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
        let gradient = if callbacks.gradient.is_some() {
            objective_gradient_at(
                &mut calls,
                &current,
                bounds,
                &g_step,
                &options.typical_x,
                options.use_relative_step_size,
                options.evaluation_batch_size,
                callbacks,
            )?
        } else {
            objective_derivative(
                &mut calls,
                &current,
                bounds,
                &g_controls,
                common.difference_scheme,
                callbacks,
            )?
            .map(|g| {
                calls.counts.gradient += 1;
                g.value
            })
        };
        let Some(gradient) = gradient else {
            status = unavailable(&calls);
            break;
        };
        if iteration == 1 {
            initial_gradient = Some(gradient.clone());
        }
        let Some(j) = jacobian_at(
            &mut calls,
            &current.point,
            &current.residuals,
            bounds,
            &j_controls,
            callbacks,
            options,
        )?
        else {
            status = unavailable(&calls);
            break;
        };
        let model = ModelDerivatives {
            objective: gradient,
            inequality: j.inequality,
            equality: j.equality,
            objective_record: None,
            constraint_record: None,
        };

        // 1. Compare both gradients at the same updated multiplier estimate.
        if let (Some((point, old)), Some(length)) = (&last_derivatives, fraction) {
            let change = &model.objective - &old.objective
                + (&model.inequality - &old.inequality)
                    .t()
                    .dot(&multipliers.slice_axis(Axis(0), Slice::from(..m)))
                + (&model.equality - &old.equality)
                    .t()
                    .dot(&multipliers.slice_axis(Axis(0), Slice::from(m..)));
            let displacement = &current.point - point;
            // Do not repeatedly damp a direction of negative curvature on short steps.
            if (length == 1. || displacement.dot(&change) > 0.)
                && hessian
                    .update(displacement, change, options.memory)
                    .is_none()
            {
                status = OptimizationStatus::NumericalError;
                break;
            }
        }
        let qp = Model {
            gradient: &model.objective,
            hessian: &hessian,
            jacobian: ndarray::concatenate![Axis(0), model.inequality, model.equality],
            residuals: residuals(&current.residuals),
            m,
            lower: bounds.lower() - &current.point,
            upper: bounds.upper() - &current.point,
        };
        // 2. Try the hard linearization first. Only certified infeasibility
        // permits elastic allowances. Count every attempt, including retries.
        calls.counts.subproblems += 1;
        let Some(origin) = qp.start(options) else {
            status = OptimizationStatus::NumericalError;
            break;
        };
        let elastic = matches!(origin, Start::Elastic);
        let mut weights = Vec::new();
        let mut qp_iterations = 0;
        let mut optimality_residual = None;
        let step = loop {
            if elastic {
                calls.counts.subproblems += 1;
                weights.push(weight);
            }
            let Some(step) = qp.solve(&origin, weight, options) else {
                status = OptimizationStatus::NumericalError;
                break 'major;
            };
            qp_iterations += step.iterations;
            let Some(error) = qp.optimality(&step.prices, elastic.then_some(weight)) else {
                status = OptimizationStatus::NumericalError;
                break 'major;
            };
            if !elastic {
                optimality_residual = Some(error);
                if error <= options.tolerance
                    && current.residuals.feasible(&calls.constraints.tolerances)?
                {
                    status = OptimizationStatus::Converged;
                }
                break step;
            }
            if error > options.tolerance || !step.elastic.iter().any(|&v| v > 0.) {
                break step;
            }
            // Equation (2.10) gives successive factors of 10, 100, 1000.
            let factor = 10_f64.powi(increases + 1);
            if increases == 3 || weight > f64::MAX / factor {
                status = OptimizationStatus::NoFeasibleStep;
                break step;
            }
            weight *= factor;
            increases += 1;
        };
        // 3. Update merit penalties and search the primal and dual line.
        let mut step_length = 0.;
        let mut next = None;
        if status == OptimizationStatus::MaxIterations {
            let search = Search {
                current: &current,
                bounds,
                multipliers: &multipliers,
                elastic_weight: elastic.then_some(weight),
                max_backtracks: options.max_backtracks,
            };
            match search.run(&mut calls, &qp, &step, &mut penalties)? {
                SearchOutcome::Accepted(accepted, prices, alpha) => {
                    next = Some(accepted);
                    step_length = alpha;
                    // Elastic multipliers price allowances, not the next ordinary QP.
                    if elastic {
                        multipliers.fill(0.);
                        fraction = None;
                    } else {
                        multipliers = prices;
                        fraction = Some(alpha);
                    }
                }
                SearchOutcome::Stopped(reason) => {
                    status = reason;
                    if status != OptimizationStatus::NoFeasibleStep {
                        break;
                    }
                }
            }
        }
        let linearization = (retain && options.retain_derivatives)
            .then(|| linearization_record(&current.point, &model));
        last_derivatives = Some((current.point.clone(), model));
        if let Some(accepted) = next {
            current = accepted;
        }
        completed = iteration;
        if retain {
            let evaluation = options
                .retain_evaluations
                .then(|| {
                    merit_record(
                        current.point.view(),
                        array![current.objective].view(),
                        None,
                        &EvaluationOptions::default(),
                        true,
                    )
                })
                .transpose()?;
            let diagnostics = ReducedHessianSqpDiagnostics {
                basic: step.basic,
                superbasic: step.superbasic,
                nonbasic: step.nonbasic,
                qp_iterations,
                elastic_weights: Array1::from_vec(weights),
                elastic_variables: step.elastic,
                multipliers: step.prices,
                penalties: penalties.values.clone(),
                step_length,
                optimality_residual,
                evaluation,
            };
            let record = ConstrainedIteration {
                iteration,
                point: current.point.clone(),
                objective_value: current.objective,
                constraints: current.residuals.clone(),
                constraint_violation: current.residuals.violation(),
                diagnostics: Some(Box::new(ConstrainedDiagnostics::ReducedHessianSqp(
                    diagnostics,
                ))),
                linearization,
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
                stationarity: None,
                stationarity_threshold: None,
                complementarity: None,
                inequality_multipliers: Array1::zeros(0),
                equality_multipliers: Array1::zeros(0),
                penalty_parameter: 0.,
                duality_gap: None,
                slp: None,
                sqp: None,
                augmented_lagrangian: None,
                feasible_directions: None,
                gradient_projection: None,
                inner_result: None,
                program_result: None,
                approximation_result: None,
                moving_asymptotes: None,
                gradient_record: None,
                constraint_jacobian_record: None,
                hessian_record: None,
            };
            let stopped = progress.as_mut().is_some_and(|p| p(&record));
            if keeps_records(common) {
                retain_record(
                    &mut history,
                    record,
                    common.history_stride,
                    common.history_limit,
                    |r| r.iteration,
                );
            }
            if stopped {
                status = OptimizationStatus::Stopped;
                break;
            }
        }
    }

    let evidence = qualify_stop(
        &mut calls,
        Some(&initial),
        Some(&current),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        None,
        known_derivatives(
            common.difference_scheme,
            options.gradient_relative_points.as_ref(),
            options.jacobian_relative_points.as_ref(),
            last_derivatives.as_ref(),
        ),
    )?;
    let mut result = finish(
        &mut calls,
        current.point.clone(),
        Some(&current),
        bounds,
        status,
        evidence.as_ref().and_then(|e| e.measure),
        None,
        Array1::zeros(0),
        Array1::zeros(0),
        completed,
        history,
        start,
    )?;
    result.initial_objective_value = Some(initial.objective);
    result.stationarity_threshold = evidence.as_ref().map(|e| e.threshold);
    result.stationarity_evidence = evidence;
    if status == OptimizationStatus::NoFiniteCandidate {
        result.message = "No finite objective was available at the initial design.".into();
    }
    Ok(result)
}

fn unavailable(calls: &ModelCalls<'_, '_>) -> OptimizationStatus {
    if calls.budget_exhausted {
        OptimizationStatus::MaxEvaluations
    } else {
        OptimizationStatus::NumericalError
    }
}
