//! Solve the artificial-variable Method of Moving Asymptotes (MMA) subproblem.
//!
//! Reciprocal coefficients are nonnegative. Move bounds lie strictly between finite poles.
//! Artificial variables make every finite approximation feasible. Solver success describes
//! the final perturbed Karush-Kuhn-Tucker (KKT) equations, not physical feasibility.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1};

use crate::programming::ProgramBounds;

/// Store a finite reciprocal objective and inequalities, with optional affine equalities.
///
/// Row zero is the objective. Later rows are inequalities. Each row equals
/// `r + sum(p/(U-x) + q/(x-L))`. Equalities are linearized about `initial_point`.
/// The caller removes fixed coordinates before constructing this model.
#[derive(Clone, Debug)]
pub struct MmaSubproblem {
    /// Matching design, with one finite value per free coordinate.
    pub initial_point: Array1<f64>,
    /// Nonnegative coefficients of upper reciprocal poles, shape `(1+inequalities,n)`.
    pub positive_coefficients: Array2<f64>,
    /// Nonnegative coefficients of lower reciprocal poles, with the same shape.
    pub negative_coefficients: Array2<f64>,
    /// Finite constants, with one value per objective or inequality row.
    pub constants: Array1<f64>,
    /// Finite lower poles strictly below the move bounds.
    pub lower_asymptote: Array1<f64>,
    /// Finite upper poles strictly above the move bounds.
    pub upper_asymptote: Array1<f64>,
    /// Finite move bounds with strictly positive widths.
    pub bounds: DesignBox,
    /// Finite equality residuals at the matching design.
    pub equality_initial_values: Array1<f64>,
    /// Finite equality derivatives, shape `(equalities,n)`.
    pub equality_gradients: Array2<f64>,
}

impl MmaSubproblem {
    /// Validate dimensions, convex coefficients, finite data, and strict pole separation.
    pub fn validate(&self) -> Result<()> {
        let n = self.bounds.dimension();
        let rows = self.constants.len();
        if rows == 0
            || self.initial_point.len() != n
            || self.positive_coefficients.dim() != (rows, n)
            || self.negative_coefficients.dim() != (rows, n)
            || self.lower_asymptote.len() != n
            || self.upper_asymptote.len() != n
            || self.equality_gradients.dim() != (self.equality_initial_values.len(), n)
        {
            return invalid(
                "MMA coefficient dimensions must match the free design and residual rows",
            );
        }
        if self
            .positive_coefficients
            .iter()
            .chain(&self.negative_coefficients)
            .any(|v| !v.is_finite() || *v < 0.0)
            || self
                .constants
                .iter()
                .chain(&self.initial_point)
                .chain(&self.lower_asymptote)
                .chain(&self.upper_asymptote)
                .chain(&self.equality_initial_values)
                .chain(&self.equality_gradients)
                .any(|v| !v.is_finite())
        {
            return invalid(
                "MMA coefficients must be finite and reciprocal coefficients nonnegative",
            );
        }
        for j in 0..n {
            if self.bounds.lower()[j] >= self.bounds.upper()[j]
                || self.lower_asymptote[j] >= self.bounds.lower()[j]
                || self.upper_asymptote[j] <= self.bounds.upper()[j]
            {
                return invalid(
                    "MMA move bounds must have positive widths and lie strictly inside the asymptotes",
                );
            }
        }
        Ok(())
    }
}

/// Configure artificial-variable costs and the final perturbed-KKT solve accuracy.
#[derive(Clone, Debug)]
pub struct MmaSubproblemOptions {
    /// Positive cost multiplying each nonnegative artificial variable.
    pub artificial_linear_cost: f64,
    /// Positive curvature multiplying half the squared artificial variable.
    pub artificial_quadratic_cost: f64,
    /// Positive final barrier parameter bound.
    pub tolerance: f64,
    /// Maximum Newton iterations at each barrier level, not across all levels.
    pub max_iterations: usize,
}

impl Default for MmaSubproblemOptions {
    fn default() -> Self {
        Self {
            artificial_linear_cost: 1000.0,
            artificial_quadratic_cost: 1.0,
            tolerance: 1e-7,
            max_iterations: 200,
        }
    }
}

impl MmaSubproblemOptions {
    /// Require positive finite costs and tolerance, and a positive per-level iteration limit.
    pub fn validate(&self) -> Result<()> {
        if [
            self.artificial_linear_cost,
            self.artificial_quadratic_cost,
            self.tolerance,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
            || self.max_iterations == 0
        {
            return invalid(
                "MMA artificial costs, tolerance, and iteration limit must be positive and finite",
            );
        }
        Ok(())
    }
}

/// Keep actual subproblem evidence. Unknown custom success remains `None`.
#[derive(Clone, Debug)]
pub struct MmaSubproblemResult {
    /// Free physical design coordinates.
    pub point: Array1<f64>,
    /// Nonnegative artificial variables, one per inequality and two per equality.
    pub artificial_variables: Array1<f64>,
    /// Reciprocal objective plus linear and quadratic artificial costs.
    pub objective_value: f64,
    /// True only for reported solver success; None means unavailable evidence.
    pub success: Option<bool>,
    /// Numerical termination information.
    pub message: String,
    /// Completed Newton iterations across all barrier levels, absent for custom solvers.
    pub iterations: Option<usize>,
    /// Largest final-level perturbed-KKT residual, absent for custom solvers.
    pub residual_norm: Option<f64>,
    /// Final barrier parameter, absent for custom solvers.
    pub barrier_parameter: Option<f64>,
    /// Subproblem inequality multipliers, absent when a custom solver does not supply them.
    pub multipliers: Option<Array1<f64>>,
}

/// Return one custom subproblem candidate with independent success evidence.
#[derive(Clone, Debug)]
pub struct MmaSubproblemSelection {
    /// Finite variables `[free_design, artificial_variables]`, inside context bounds.
    pub variables: Array1<f64>,
    /// Explicit success, explicit failure, or unavailable evidence.
    pub success: Option<bool>,
}

/// Own callbacks, feasible start, and bounds for one artificial-variable subproblem.
#[derive(Clone, Debug)]
pub struct MmaSubproblemContext {
    /// Feasible start `[clipped_design, max(approximation,0)]`.
    pub initial_point: Array1<f64>,
    /// Bounds `[alpha,0]` through `[beta,+infinity]`.
    pub bounds: ProgramBounds,
    model: Model,
}

impl MmaSubproblemContext {
    /// Evaluate the objective for finite `[x,y]` with `x` strictly between reciprocal poles.
    /// Probes can lie outside move bounds and can have negative artificial variables.
    pub fn objective(&self, variables: ArrayView1<'_, f64>) -> Result<f64> {
        self.validate_probe(variables)?;
        let n = self.model.n();
        let x = Array1::from_iter(variables.iter().take(n).copied());
        let y = Array1::from_iter(variables.iter().skip(n).copied());
        Ok(self.model.objective(&x) + self.model.c * y.sum() + 0.5 * self.model.d * y.dot(&y))
    }

    /// Return `approximation(x)-y` for finite pole-interior probes, including infeasible probes.
    pub fn constraints(&self, variables: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self.validate_probe(variables)?;
        let n = self.model.n();
        let x = Array1::from_iter(variables.iter().take(n).copied());
        let y = Array1::from_iter(variables.iter().skip(n).copied());
        Ok(self.model.approximation(&x) - y)
    }

    /// Check the finite callback domain without treating a probe as a selected solution.
    fn validate_probe(&self, variables: ArrayView1<'_, f64>) -> Result<()> {
        if variables.len() != self.bounds.lower.len() || variables.iter().any(|v| !v.is_finite()) {
            return invalid(
                "MMA callback probes must be finite and match the subproblem dimension",
            );
        }
        if (0..self.model.n())
            .any(|j| variables[j] <= self.model.lower[j] || variables[j] >= self.model.upper[j])
        {
            return invalid(
                "MMA callback design probes must lie strictly between reciprocal poles",
            );
        }
        Ok(())
    }

    /// Validate the returned solution separately against its move and artificial-variable bounds.
    fn validate_selection(&self, variables: ArrayView1<'_, f64>) -> Result<()> {
        if variables.len() != self.bounds.lower.len()
            || variables.iter().enumerate().any(|(j, v)| {
                !v.is_finite() || *v < self.bounds.lower[j] || *v > self.bounds.upper[j]
            })
        {
            return invalid("MMA solver must return one finite design inside its bounds");
        }
        Ok(())
    }
}

/// Replace a subproblem solve with an owned model callback context.
pub trait MmaSubproblemSolver {
    /// Return complete `[x,y]` variables and explicit or unavailable success evidence.
    fn solve(&mut self, context: &MmaSubproblemContext) -> Result<MmaSubproblemSelection>;
}

impl<F> MmaSubproblemSolver for F
where
    F: FnMut(&MmaSubproblemContext) -> Result<MmaSubproblemSelection>,
{
    fn solve(&mut self, context: &MmaSubproblemContext) -> Result<MmaSubproblemSelection> {
        self(context)
    }
}

/// Solve a finite coefficient model with artificial variables and a primal-dual Newton path.
///
/// Every equality becomes two affine inequalities. Artificial costs form an exact penalty
/// when their linear cost exceeds the required multipliers. A custom candidate is validated
/// for shape, finiteness, and bounds. Unknown success does not become a certificate.
pub fn mma_subproblem(
    problem: &MmaSubproblem,
    options: &MmaSubproblemOptions,
    solver: Option<&mut dyn MmaSubproblemSolver>,
) -> Result<MmaSubproblemResult> {
    problem.validate()?;
    options.validate()?;
    let model = Model::new(problem, options);
    let n = model.n();
    let m = model.m();
    let x = Array1::from_iter((0..n).map(|j| {
        problem.initial_point[j].clamp(problem.bounds.lower()[j], problem.bounds.upper()[j])
    }));
    let y = model.approximation(&x).mapv(|v| v.max(0.0));
    let initial_point = Array1::from_iter(x.iter().chain(&y).copied());
    let bounds = ProgramBounds::new(
        Array1::from_iter(
            problem
                .bounds
                .lower()
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, m)),
        ),
        Array1::from_iter(
            problem
                .bounds
                .upper()
                .iter()
                .copied()
                .chain(std::iter::repeat_n(f64::INFINITY, m)),
        ),
    )?;
    let context = MmaSubproblemContext {
        initial_point,
        bounds,
        model,
    };
    if let Some(solver) = solver {
        let selection = solver.solve(&context)?;
        context.validate_selection(selection.variables.view())?;
        let value = context.objective(selection.variables.view())?;
        return Ok(MmaSubproblemResult {
            point: Array1::from_iter(selection.variables.iter().take(n).copied()),
            artificial_variables: Array1::from_iter(selection.variables.iter().skip(n).copied()),
            objective_value: value,
            success: selection.success,
            message: "Custom MMA subproblem solver.".into(),
            iterations: None,
            residual_norm: None,
            barrier_parameter: None,
            multipliers: None,
        });
    }
    Ok(interior_point(&context.model, &problem.bounds, options))
}

/// Store reciprocal and affine rows in the reduced free-coordinate system.
#[derive(Clone, Debug)]
struct Model {
    p0: Array1<f64>,
    q0: Array1<f64>,
    r0: f64,
    p: Array2<f64>,
    q: Array2<f64>,
    a: Array2<f64>,
    r: Array1<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
    c: f64,
    d: f64,
}

impl Model {
    /// Assemble inequality rows and the positive/negative affine equality rows.
    fn new(problem: &MmaSubproblem, options: &MmaSubproblemOptions) -> Self {
        let n = problem.bounds.dimension();
        let mi = problem.constants.len() - 1;
        let me = problem.equality_initial_values.len();
        let m = mi + 2 * me;
        let mut p = Array2::zeros((m, n));
        let mut q = p.clone();
        let mut a = p.clone();
        let mut r = Array1::zeros(m);
        for i in 0..mi {
            p.row_mut(i)
                .assign(&problem.positive_coefficients.row(i + 1));
            q.row_mut(i)
                .assign(&problem.negative_coefficients.row(i + 1));
            r[i] = problem.constants[i + 1];
        }
        for i in 0..me {
            let value = problem.equality_initial_values[i]
                - problem
                    .equality_gradients
                    .row(i)
                    .dot(&problem.initial_point);
            r[mi + i] = value;
            r[mi + me + i] = -value;
            for j in 0..n {
                a[(mi + i, j)] = problem.equality_gradients[(i, j)];
                a[(mi + me + i, j)] = -problem.equality_gradients[(i, j)];
            }
        }
        Self {
            p0: problem.positive_coefficients.row(0).to_owned(),
            q0: problem.negative_coefficients.row(0).to_owned(),
            r0: problem.constants[0],
            p,
            q,
            a,
            r,
            lower: problem.lower_asymptote.clone(),
            upper: problem.upper_asymptote.clone(),
            c: options.artificial_linear_cost,
            d: options.artificial_quadratic_cost,
        }
    }
    /// Return the number of free design coordinates.
    fn n(&self) -> usize {
        self.lower.len()
    }
    /// Return the number of soft inequality rows, including paired equalities.
    fn m(&self) -> usize {
        self.r.len()
    }
    /// Evaluate the reciprocal objective without artificial costs.
    fn objective(&self, x: &Array1<f64>) -> f64 {
        self.r0
            + self.p0.dot(&(&self.upper - x).mapv(|v| 1.0 / v))
            + self.q0.dot(&(x - &self.lower).mapv(|v| 1.0 / v))
    }
    /// Evaluate reciprocal and affine inequalities before subtracting artificial variables.
    fn approximation(&self, x: &Array1<f64>) -> Array1<f64> {
        &self.r
            + self.p.dot(&(&self.upper - x).mapv(|v| 1.0 / v))
            + self.q.dot(&(x - &self.lower).mapv(|v| 1.0 / v))
            + self.a.dot(x)
    }
}

/// Store positive primal/dual variables of the perturbed KKT equations.
#[derive(Clone)]
struct State {
    x: Array1<f64>,
    y: Array1<f64>,
    lambda: Array1<f64>,
    s: Array1<f64>,
    xi: Array1<f64>,
    eta: Array1<f64>,
    mu: Array1<f64>,
}

impl State {
    /// Add one common Newton step to all primal and dual variable groups.
    fn step(&self, change: &Self, alpha: f64) -> Self {
        Self {
            x: &self.x + alpha * &change.x,
            y: &self.y + alpha * &change.y,
            lambda: &self.lambda + alpha * &change.lambda,
            s: &self.s + alpha * &change.s,
            xi: &self.xi + alpha * &change.xi,
            eta: &self.eta + alpha * &change.eta,
            mu: &self.mu + alpha * &change.mu,
        }
    }
}

/// Assemble stationarity, primal feasibility, and perturbed complementarity residuals.
fn residual(model: &Model, bounds: &DesignBox, state: &State, epsilon: f64) -> Array1<f64> {
    let up = &model.upper - &state.x;
    let down = &state.x - &model.lower;
    let p = &model.p0 + model.p.t().dot(&state.lambda);
    let q = &model.q0 + model.q.t().dot(&state.lambda);
    let rx = &p / &up.mapv(|v| v * v) - &q / &down.mapv(|v| v * v) + model.a.t().dot(&state.lambda)
        - &state.xi
        + &state.eta;
    let ry = model.c + model.d * &state.y - &state.lambda - &state.mu;
    let rg = model.approximation(&state.x) - &state.y + &state.s;
    let rxi = &state.xi * (&state.x - bounds.lower()) - epsilon;
    let reta = &state.eta * (bounds.upper() - &state.x) - epsilon;
    let rmu = &state.mu * &state.y - epsilon;
    let rlam = &state.lambda * &state.s - epsilon;
    Array1::from_iter(
        rx.iter()
            .chain(&ry)
            .chain(&rg)
            .chain(&rxi)
            .chain(&reta)
            .chain(&rmu)
            .chain(&rlam)
            .copied(),
    )
}

/// Solve the reduced quasi-definite Newton system for the primal and multiplier changes.
fn newton_change(model: &Model, bounds: &DesignBox, state: &State, epsilon: f64) -> Option<State> {
    let n = model.n();
    let m = model.m();
    let up = &model.upper - &state.x;
    let down = &state.x - &model.lower;
    let low = &state.x - bounds.lower();
    let high = bounds.upper() - &state.x;
    let p = &model.p0 + model.p.t().dot(&state.lambda);
    let q = &model.q0 + model.q.t().dot(&state.lambda);
    let diagonal = 2.0 * &p / &up.mapv(|v| v * v * v)
        + 2.0 * &q / &down.mapv(|v| v * v * v)
        + &state.xi / &low
        + &state.eta / &high;
    let rx = &p / &up.mapv(|v| v * v) - &q / &down.mapv(|v| v * v) + model.a.t().dot(&state.lambda)
        - epsilon / &low
        + epsilon / &high;
    let dy_diag = model.d + &state.mu / &state.y;
    let ry = model.c + model.d * &state.y - &state.lambda - epsilon / &state.y;
    let rg = model.approximation(&state.x) - &state.y + epsilon / &state.lambda;
    let multiplier_diag = &state.s / &state.lambda + dy_diag.mapv(|v| 1.0 / v);
    let jacobian = Array2::from_shape_fn((m, n), |(i, j)| {
        model.p[(i, j)] / up[j].powi(2) - model.q[(i, j)] / down[j].powi(2) + model.a[(i, j)]
    });
    let mut matrix = DMatrix::zeros(n + m, n + m);
    let mut rhs = DVector::zeros(n + m);
    for j in 0..n {
        matrix[(j, j)] = diagonal[j];
        rhs[j] = -rx[j];
    }
    for i in 0..m {
        matrix[(n + i, n + i)] = -multiplier_diag[i];
        rhs[n + i] = -rg[i] - ry[i] / dy_diag[i];
        for j in 0..n {
            matrix[(j, n + i)] = jacobian[(i, j)];
            matrix[(n + i, j)] = jacobian[(i, j)];
        }
    }
    if matrix.iter().chain(rhs.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    let direction = matrix.lu().solve(&rhs)?;
    if direction.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let dx = Array1::from_iter((0..n).map(|j| direction[j]));
    let dl = Array1::from_iter((0..m).map(|i| direction[n + i]));
    let dy = (&dl - &ry) / &dy_diag;
    let dxi = -&state.xi + epsilon / &low - &state.xi * &dx / &low;
    let deta = -&state.eta + epsilon / &high + &state.eta * &dx / &high;
    let dmu = -&state.mu + epsilon / &state.y - &state.mu * &dy / &state.y;
    let ds = -&state.s + epsilon / &state.lambda - &state.s * &dl / &state.lambda;
    Some(State {
        x: dx,
        y: dy,
        lambda: dl,
        s: ds,
        xi: dxi,
        eta: deta,
        mu: dmu,
    })
}

/// Follow barrier levels to the requested final accuracy and retain final-level evidence.
fn interior_point(
    model: &Model,
    bounds: &DesignBox,
    options: &MmaSubproblemOptions,
) -> MmaSubproblemResult {
    let n = model.n();
    let m = model.m();
    let x = 0.5 * bounds.lower() + 0.5 * bounds.upper();
    let mut state = State {
        xi: (&x - bounds.lower()).mapv(|v| (1.0 / v).max(1.0)),
        eta: (bounds.upper() - &x).mapv(|v| (1.0 / v).max(1.0)),
        x,
        y: Array1::ones(m),
        lambda: Array1::ones(m),
        s: Array1::ones(m),
        mu: Array1::from_elem(m, (model.c / 2.0).max(1.0)),
    };
    let mut epsilon = 1.0;
    let mut level = 0usize;
    let mut iterations = 0usize;
    let mut message = "Interior-point barrier path completed.".to_string();
    let mut r;
    loop {
        r = residual(model, bounds, &state, epsilon);
        for _ in 0..options.max_iterations {
            if max_abs(&r) <= 0.9 * epsilon {
                break;
            }
            iterations += 1;
            let Some(change) = newton_change(model, bounds, &state, epsilon) else {
                message = "The reduced Newton system is singular or nonfinite.".into();
                r.fill(f64::INFINITY);
                break;
            };
            let mut ratio = 1.0_f64;
            for (z, dz) in [
                (&state.y, &change.y),
                (&state.lambda, &change.lambda),
                (&state.s, &change.s),
                (&state.xi, &change.xi),
                (&state.eta, &change.eta),
                (&state.mu, &change.mu),
            ] {
                for (&z, &dz) in z.iter().zip(dz) {
                    ratio = ratio.max(-1.01 * dz / z);
                }
            }
            for j in 0..n {
                ratio = ratio.max(-1.01 * change.x[j] / (state.x[j] - bounds.lower()[j]));
                ratio = ratio.max(1.01 * change.x[j] / (bounds.upper()[j] - state.x[j]));
            }
            let mut step = 1.0 / ratio;
            let norm = l2(&r);
            let mut trial = state.step(&change, step);
            let mut trial_r = residual(model, bounds, &trial, epsilon);
            for attempt in 0..50 {
                if l2(&trial_r) < norm || attempt == 49 {
                    break;
                }
                step *= 0.5;
                trial = state.step(&change, step);
                trial_r = residual(model, bounds, &trial, epsilon);
            }
            state = trial;
            r = trial_r;
        }
        if r.iter().any(|v| !v.is_finite()) || epsilon <= options.tolerance {
            break;
        }
        level += 1;
        epsilon = 10.0_f64.powf(-(level as f64));
        if epsilon == 0.0 {
            message = "The barrier parameter underflowed.".into();
            r.fill(f64::INFINITY);
            break;
        }
    }
    let largest = max_abs(&r);
    let success = largest.is_finite() && largest <= 0.9 * epsilon;
    if !success && message == "Interior-point barrier path completed." {
        message = format!(
            "The final KKT residual {largest:.3e} exceeds 0.9 times barrier parameter {epsilon:.3e}."
        );
    }
    let objective_value =
        model.objective(&state.x) + model.c * state.y.sum() + 0.5 * model.d * state.y.dot(&state.y);
    MmaSubproblemResult {
        point: state.x,
        artificial_variables: state.y,
        objective_value,
        success: Some(success),
        message,
        iterations: Some(iterations),
        residual_norm: Some(largest),
        barrier_parameter: Some(epsilon),
        multipliers: Some(state.lambda),
    }
}

/// Return infinity for invalid residuals; otherwise return the infinity norm.
fn max_abs(values: &Array1<f64>) -> f64 {
    values.iter().fold(0.0, |a, v| {
        if v.is_finite() {
            a.max(v.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// Compute a stable Euclidean residual norm for Newton step acceptance.
fn l2(values: &Array1<f64>) -> f64 {
    values.iter().fold(0.0_f64, |a, v| a.hypot(*v))
}

/// Return an invalid-input error for a malformed coefficient model or callback candidate.
fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}
