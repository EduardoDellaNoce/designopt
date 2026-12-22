//! Solve the artificial-variable Method of Moving Asymptotes (MMA) subproblem.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice};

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
    /// Positive finite cost `c` multiplying each nonnegative artificial variable.
    ///
    /// The artificial costs are an exact penalty when `c` exceeds the required multipliers.
    /// Default: `1000.0`.
    pub artificial_linear_cost: f64,
    /// Positive finite curvature `d` multiplying half the squared artificial variable.
    /// Default: `1.0`.
    pub artificial_quadratic_cost: f64,
    /// Positive finite final barrier parameter bound.
    ///
    /// The barrier parameter takes the values 1, 0.1, 0.01, and so on, and the path stops at the
    /// first value at or below this bound. A smaller bound costs more barrier levels.
    /// Default: `1e-7`.
    pub tolerance: f64,
    /// Positive maximum of Newton iterations at each barrier level, not across all levels.
    /// Default: `200`.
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

/// Keep actual subproblem evidence of the built-in solver or a custom solver.
#[derive(Clone, Debug, serde::Serialize)]
pub struct MmaSubproblemResult {
    /// Free physical design coordinates.
    pub point: Array1<f64>,
    /// Nonnegative artificial variables, one per inequality and two per equality.
    pub artificial_variables: Array1<f64>,
    /// Model objective plus linear and quadratic artificial costs.
    pub objective_value: f64,
    /// Solver success of the subproblem, not physical feasibility.
    ///
    /// The reciprocal solver requires the largest perturbed Karush-Kuhn-Tucker (KKT)
    /// residual to be at most 0.9 times the final barrier parameter. The quadratic solver checks
    /// unperturbed KKT residuals against the specified tolerance. A custom solver reports its own
    /// value. `None` means that a custom solver gave no evidence.
    pub success: Option<bool>,
    /// Numerical termination information.
    pub message: String,
    /// Completed Newton iterations, summed over barrier levels if used. Absent for custom solvers.
    pub iterations: Option<usize>,
    /// Largest absolute KKT residual, perturbed at the final level for the reciprocal solver.
    /// Absent for custom solvers.
    pub residual_norm: Option<f64>,
    /// Final barrier parameter, absent for quadratic models and custom solvers.
    pub barrier_parameter: Option<f64>,
    /// Multipliers of the soft rows (one per inequality and two per equality), absent for
    /// custom solvers.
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
    model: CallbackModel,
    c: f64,
    d: f64,
}

/// A custom solver can retain a copy of the exact model used by the outer iteration.
#[derive(Clone, Debug)]
enum CallbackModel {
    Reciprocal(Box<Model>),
    Quadratic(Box<QuadraticModel>, Array1<f64>),
}

impl CallbackModel {
    fn n(&self) -> usize {
        match self {
            Self::Reciprocal(model) => model.n(),
            Self::Quadratic(model, _) => model.center.len(),
        }
    }

    fn constraints(&self, x: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Reciprocal(model) => model.approximation(x),
            Self::Quadratic(model, rho) => model
                .predictions(x, rho)
                .slice_axis(Axis(0), Slice::from(1..))
                .to_owned(),
        }
    }
}

impl MmaSubproblemContext {
    /// Evaluate the objective for finite `[x,y]`. Reciprocal models require `x` strictly between poles.
    /// Probes can lie outside move bounds and can have negative artificial variables.
    pub fn objective(&self, variables: ArrayView1<'_, f64>) -> Result<f64> {
        self.validate_probe(variables)?;
        let n = self.model.n();
        let x = Array1::from_iter(variables.iter().take(n).copied());
        let y = Array1::from_iter(variables.iter().skip(n).copied());
        let value = match &self.model {
            CallbackModel::Reciprocal(model) => model.objective(&x),
            CallbackModel::Quadratic(model, rho) => model.predictions(&x, rho)[0],
        };
        Ok(value + self.c * y.sum() + 0.5 * self.d * y.dot(&y))
    }

    /// Return `approximation(x)-y` for probes in the domain of [`Self::objective`].
    pub fn constraints(&self, variables: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self.validate_probe(variables)?;
        let n = self.model.n();
        let x = Array1::from_iter(variables.iter().take(n).copied());
        let y = Array1::from_iter(variables.iter().skip(n).copied());
        Ok(self.model.constraints(&x) - y)
    }

    /// Check the finite callback domain without treating a probe as a selected solution.
    fn validate_probe(&self, variables: ArrayView1<'_, f64>) -> Result<()> {
        if variables.len() != self.bounds.lower.len() || variables.iter().any(|v| !v.is_finite()) {
            return invalid(
                "MMA callback probes must be finite and match the subproblem dimension",
            );
        }
        if let CallbackModel::Reciprocal(model) = &self.model
            && (0..model.n())
                .any(|j| variables[j] <= model.lower[j] || variables[j] >= model.upper[j])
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
/// The Method of Moving Asymptotes (MMA) approximates each function by a separable convex model
/// in `1 / (U - x)` and `1 / (x - L)`. The subproblem minimizes the objective row plus
/// `c * sum(y) + d * |y|^2 / 2` subject to `approximation(x) - y <= 0`, `y >= 0`, and the move
/// bounds. The artificial variables `y` make every subproblem feasible. Every equality becomes
/// two affine inequalities. The built-in solver follows a path of perturbed Karush-Kuhn-Tucker
/// (KKT) equations with a decreasing barrier parameter and damped Newton steps. `solver`
/// replaces it; the function validates the returned candidate for shape, finiteness, and bounds,
/// and keeps its success evidence as given. See [`MmaSubproblemResult::success`].
///
/// # Errors
///
/// `InvalidInput` when `problem` or `options` fails its `validate` method, or when a custom
/// candidate is not finite, has the wrong length, or lies outside the context bounds. Errors of
/// the custom solver pass through.
pub fn mma_subproblem(
    problem: &MmaSubproblem,
    options: &MmaSubproblemOptions,
    solver: Option<&mut dyn MmaSubproblemSolver>,
) -> Result<MmaSubproblemResult> {
    solve_with_equality_weights(problem, options, solver, None)
}

/// Solve with optional reciprocal corrections for both signs of each linearized equality.
/// The weights are the curvature parameters divided by the free design widths.
pub(super) fn solve_with_equality_weights(
    problem: &MmaSubproblem,
    options: &MmaSubproblemOptions,
    solver: Option<&mut dyn MmaSubproblemSolver>,
    equality_weights: Option<&Array2<f64>>,
) -> Result<MmaSubproblemResult> {
    problem.validate()?;
    options.validate()?;
    let mut model = Model::new(problem, options);
    if let Some(weights) = equality_weights {
        model.add_equality_curvature(&problem.initial_point, weights);
    }
    if let Some(solver) = solver {
        return solve_custom(
            CallbackModel::Reciprocal(Box::new(model)),
            &problem.initial_point,
            &problem.bounds,
            options,
            solver,
        );
    }
    Ok(interior_point(&model, &problem.bounds, options))
}

/// Build the feasible callback start and validate the solver's selected variables.
fn solve_custom(
    model: CallbackModel,
    center: &Array1<f64>,
    bounds: &DesignBox,
    options: &MmaSubproblemOptions,
    solver: &mut dyn MmaSubproblemSolver,
) -> Result<MmaSubproblemResult> {
    let n = model.n();
    let x =
        Array1::from_iter((0..n).map(|j| center[j].clamp(bounds.lower()[j], bounds.upper()[j])));
    let y = model.constraints(&x).mapv(|v| v.max(0.0));
    let m = y.len();
    let initial_point = Array1::from_iter(x.iter().chain(&y).copied());
    let bounds = ProgramBounds::new(
        Array1::from_iter(
            bounds
                .lower()
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, m)),
        ),
        Array1::from_iter(
            bounds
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
        c: options.artificial_linear_cost,
        d: options.artificial_quadratic_cost,
    };
    let selection = solver.solve(&context)?;
    context.validate_selection(selection.variables.view())?;
    let value = context.objective(selection.variables.view())?;
    Ok(MmaSubproblemResult {
        point: Array1::from_iter(selection.variables.iter().take(n).copied()),
        artificial_variables: Array1::from_iter(selection.variables.iter().skip(n).copied()),
        objective_value: value,
        success: selection.success,
        message: "Custom MMA subproblem solver.".into(),
        iterations: None,
        residual_norm: None,
        barrier_parameter: None,
        multipliers: None,
    })
}

/// Centered rows in objective, inequality and signed equality order.
#[derive(Clone, Debug)]
pub(super) struct QuadraticModel {
    pub center: Array1<f64>,
    pub sigma: Array1<f64>,
    pub values: Array1<f64>,
    pub derivatives: Array2<f64>,
}

/// Minimizers of the Lagrangian at one vector of nonnegative multipliers.
struct DualState {
    x: Array1<f64>,
    y: Array1<f64>,
    lambda: Array1<f64>,
    curvature: f64,
    gradient: Array1<f64>,
    residual: Array1<f64>,
    cost: f64,
    dual: f64,
}

impl QuadraticModel {
    /// Change of any row per unit increase in its curvature.
    pub(super) fn distance(&self, x: &Array1<f64>) -> f64 {
        0.5 * ((x - &self.center) / &self.sigma).mapv(|v| v * v).sum()
    }

    /// Evaluate the unrelaxed rows before subtracting artificial variables.
    pub(super) fn predictions(&self, x: &Array1<f64>, rho: &Array1<f64>) -> Array1<f64> {
        &self.values + (self.derivatives.dot(&(x - &self.center)) + rho * self.distance(x))
    }

    /// Minimize each coordinate exactly for fixed multipliers, then evaluate the dual gradient.
    fn minimize_lagrangian(
        &self,
        lambda: Array1<f64>,
        rho: &Array1<f64>,
        bounds: &DesignBox,
        options: &MmaSubproblemOptions,
    ) -> DualState {
        let rows = Slice::from(1..);
        let curvature = rho[0] + lambda.dot(&rho.slice_axis(Axis(0), rows));
        let gradient =
            &self.derivatives.row(0) + &lambda.dot(&self.derivatives.slice_axis(Axis(0), rows));
        let scaled_step = -(&self.sigma * &gradient) / curvature;
        let x = Array1::from_shape_fn(self.center.len(), |j| {
            (self.center[j] + self.sigma[j] * scaled_step[j])
                .clamp(bounds.lower()[j], bounds.upper()[j])
        });
        let c = options.artificial_linear_cost;
        let d = options.artificial_quadratic_cost;
        let y = lambda.mapv(|v| ((v - c) / d).max(0.0));
        let predictions = self.predictions(&x, rho);
        let residual = &predictions.slice_axis(Axis(0), rows) - &y;
        let cost = predictions[0] + (c + 0.5 * d * &y).dot(&y);
        let dual = if curvature.is_finite() && scaled_step.iter().all(|v| v.is_finite()) {
            cost + lambda.dot(&residual)
        } else {
            f64::NAN
        };
        DualState {
            x,
            y,
            lambda,
            curvature,
            gradient,
            residual,
            cost,
            dual,
        }
    }

    /// Maximize the concave dual by projected Newton steps or call a supplied solver.
    pub(super) fn solve(
        &self,
        rho: &Array1<f64>,
        bounds: &DesignBox,
        options: &MmaSubproblemOptions,
        solver: Option<&mut dyn MmaSubproblemSolver>,
    ) -> Result<MmaSubproblemResult> {
        if let Some(solver) = solver {
            return solve_custom(
                CallbackModel::Quadratic(Box::new(self.clone()), rho.clone()),
                &self.center,
                bounds,
                options,
                solver,
            );
        }
        let c = options.artificial_linear_cost;
        let d = options.artificial_quadratic_cost;
        let mut state =
            self.minimize_lagrangian(Array1::zeros(rho.len() - 1), rho, bounds, options);
        let mut iterations = 0;
        let mut success = false;
        let mut norm;
        let message = loop {
            // Check the rounded minimizers. Only an inward descent direction violates
            // stationarity at an active bound.
            let scaled = (&state.x - &self.center) / &self.sigma;
            let grad_x = &state.gradient + state.curvature * &scaled / &self.sigma;
            let grad_y = c + d * &state.y - &state.lambda;
            norm = 0.0_f64;
            for (j, &g) in grad_x.iter().enumerate() {
                let error = if state.x[j] == bounds.lower()[j] {
                    g.min(0.0)
                } else if state.x[j] == bounds.upper()[j] {
                    g.max(0.0)
                } else {
                    g
                };
                norm = norm.max(error.abs());
            }
            for (i, &g) in grad_y.iter().enumerate() {
                let error = if state.y[i] == 0.0 { g.min(0.0) } else { g };
                norm = norm
                    .max(error.abs())
                    .max(state.residual[i])
                    .max((state.lambda[i] * state.residual[i]).abs());
            }
            if !state.dual.is_finite()
                || !norm.is_finite()
                || grad_x.iter().chain(&grad_y).any(|g| !g.is_finite())
            {
                norm = f64::INFINITY;
                break "nonfinite quadratic dual value or KKT residual";
            }
            if norm <= options.tolerance {
                success = true;
                break "quadratic subproblem KKT tolerance satisfied";
            }
            if iterations == options.max_iterations {
                break "quadratic dual iteration limit reached";
            }

            // The negative dual Hessian uses only coordinates that can move.
            // At zero, a multiplier can grow only when its row is violated.
            let active: Vec<_> = (0..state.lambda.len())
                .filter(|&i| state.lambda[i] > 0.0 || state.residual[i] > 0.0)
                .collect();
            let free: Vec<_> = (0..state.x.len())
                .filter(|&j| state.x[j] > bounds.lower()[j] && state.x[j] < bounds.upper()[j])
                .collect();
            let jacobian = DMatrix::from_fn(active.len(), free.len(), |i, j| {
                let row = active[i] + 1;
                let col = free[j];
                self.derivatives[(row, col)] * self.sigma[col] + rho[row] * scaled[col]
            });
            let mut system = &jacobian * jacobian.transpose() / state.curvature;
            for (i, &row) in active.iter().enumerate() {
                if state.lambda[row] >= c {
                    system[(i, i)] += 1.0 / d;
                }
            }
            if active.is_empty() || system.iter().any(|v| !v.is_finite()) {
                break "no finite quadratic dual Newton system";
            }
            // Regularize flat directions from clipping and dependent rows.
            let shift = f64::EPSILON.sqrt() * system.max().max(1.0);
            for i in 0..active.len() {
                system[(i, i)] += shift;
            }
            let rhs =
                DVector::from_iterator(active.len(), active.iter().map(|&i| state.residual[i]));
            let Some(delta) = finite_solution(system, rhs) else {
                break "quadratic dual Newton system could not be solved";
            };
            let mut direction = Array1::zeros(state.lambda.len());
            for (&i, &step) in active.iter().zip(delta.iter()) {
                direction[i] = if state.lambda[i] == 0.0 {
                    step.max(0.0)
                } else {
                    step
                };
            }
            if state.residual.dot(&direction) <= 0.0 {
                for &i in &active {
                    direction[i] = state.residual[i];
                }
            }

            // Stop at the first new multiplier bound to preserve the direction of
            // the coupled step. Set that multiplier to zero exactly.
            let hits = Array1::from_shape_fn(direction.len(), |i| {
                if direction[i] < 0.0 {
                    -state.lambda[i] / direction[i]
                } else {
                    f64::INFINITY
                }
            });
            let mut length = hits.iter().copied().fold(1.0, f64::min);
            let mut accepted = false;
            for _ in 0..60 {
                let trial = Array1::from_shape_fn(direction.len(), |i| {
                    if hits[i] == length {
                        0.0
                    } else {
                        (state.lambda[i] + length * direction[i]).max(0.0)
                    }
                });
                let change = &trial - &state.lambda;
                let gain = state.residual.dot(&change);
                if gain <= 0.0 {
                    break;
                }
                let candidate = self.minimize_lagrangian(trial, rho, bounds, options);
                // Expand about the old minimizer to avoid subtracting nearly equal dual values.
                let dx = &candidate.x - &state.x;
                let dy = &candidate.y - &state.y;
                let increase = candidate.residual.dot(&change)
                    + grad_x.dot(&dx)
                    + 0.5 * state.curvature * (&dx / &self.sigma).mapv(|v| v * v).sum()
                    + (&grad_y + 0.5 * d * &dy).dot(&dy);
                if candidate.dual.is_finite() && increase.is_finite() && increase >= 1e-4 * gain {
                    state = candidate;
                    accepted = true;
                    break;
                }
                length *= 0.5;
            }
            if !accepted {
                break "quadratic dual line search failed";
            }
            iterations += 1;
        };
        Ok(MmaSubproblemResult {
            point: state.x,
            artificial_variables: state.y,
            objective_value: state.cost,
            success: Some(success),
            message: message.into(),
            iterations: Some(iterations),
            residual_norm: Some(norm),
            barrier_parameter: None,
            multipliers: Some(state.lambda),
        })
    }
}

/// Store reciprocal and affine rows in the reduced free-coordinate system.
///
/// The `m` soft rows are the `mi` reciprocal inequalities, then `me` affine rows `+g x + r`, then
/// the `me` mirrored rows `-g x - r` of the equalities. The conservative option can also
/// give the signed equality rows reciprocal coefficients.
#[derive(Clone, Debug)]
struct Model {
    p0: Array1<f64>,
    q0: Array1<f64>,
    r0: f64,
    /// Upper reciprocal coefficients, shape `(mi,n)` or `(m,n)` with equality corrections.
    p: Array2<f64>,
    /// Lower reciprocal coefficients with the same shape.
    q: Array2<f64>,
    /// Equality gradients `g`, shape `(me,n)`. Row `mi+k` uses `+g[k]` and row `mi+me+k` uses `-g[k]`.
    equality: Array2<f64>,
    /// Constants of all `m` soft rows.
    r: Array1<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
    c: f64,
    d: f64,
}

impl Model {
    /// Assemble inequality rows and the positive/negative affine equality rows.
    fn new(problem: &MmaSubproblem, options: &MmaSubproblemOptions) -> Self {
        let mi = problem.constants.len() - 1;
        let me = problem.equality_initial_values.len();
        let m = mi + 2 * me;
        let mut r = Array1::zeros(m);
        for i in 0..mi {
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
        }
        let rows = Slice::from(1..mi + 1);
        Self {
            p0: problem.positive_coefficients.row(0).to_owned(),
            q0: problem.negative_coefficients.row(0).to_owned(),
            r0: problem.constants[0],
            p: problem
                .positive_coefficients
                .slice_axis(Axis(0), rows)
                .to_owned(),
            q: problem
                .negative_coefficients
                .slice_axis(Axis(0), rows)
                .to_owned(),
            equality: problem.equality_gradients.clone(),
            r,
            lower: problem.lower_asymptote.clone(),
            upper: problem.upper_asymptote.clone(),
            c: options.artificial_linear_cost,
            d: options.artificial_quadratic_cost,
        }
    }
    /// Add reciprocal terms with zero value and slope at the center.
    fn add_equality_curvature(&mut self, center: &Array1<f64>, weights: &Array2<f64>) {
        let mi = self.inequalities();
        let upper = &self.upper - center;
        let lower = center - &self.lower;
        let positive = weights * &upper.mapv(|d| d * d);
        let negative = weights * &lower.mapv(|d| d * d);
        for i in 0..weights.nrows() {
            self.r[mi + i] -= (&positive.row(i) / &upper + &negative.row(i) / &lower).sum();
        }
        self.p = ndarray::concatenate![Axis(0), self.p, positive];
        self.q = ndarray::concatenate![Axis(0), self.q, negative];
    }

    /// Return the number of free design coordinates.
    fn n(&self) -> usize {
        self.lower.len()
    }
    /// Return the number of soft inequality rows, including paired equalities.
    fn m(&self) -> usize {
        self.r.len()
    }
    /// Return the number of inequality rows before the signed equality rows.
    fn inequalities(&self) -> usize {
        self.m() - 2 * self.equality.nrows()
    }
    /// Evaluate the reciprocal objective without artificial costs.
    fn objective(&self, x: &Array1<f64>) -> f64 {
        self.r0
            + self.p0.dot(&(&self.upper - x).mapv(|v| 1.0 / v))
            + self.q0.dot(&(x - &self.lower).mapv(|v| 1.0 / v))
    }
    /// Evaluate reciprocal and affine inequalities before subtracting artificial variables.
    fn approximation(&self, x: &Array1<f64>) -> Array1<f64> {
        let (mi, me) = (self.inequalities(), self.equality.nrows());
        let mut rows = self.r.clone();
        let reciprocal = self.p.dot(&(&self.upper - x).mapv(|v| 1.0 / v))
            + self.q.dot(&(x - &self.lower).mapv(|v| 1.0 / v));
        let affine = self.equality.dot(x);
        for i in 0..reciprocal.len() {
            rows[i] += reciprocal[i];
        }
        for k in 0..me {
            rows[mi + k] += affine[k];
            rows[mi + me + k] -= affine[k];
        }
        rows
    }
    /// Return `Aᵀλ` of the affine rows, where the mirrored rows enter with opposite signs.
    fn affine_transpose_dot(&self, lambda: &Array1<f64>) -> Array1<f64> {
        let (mi, me) = (self.inequalities(), self.equality.nrows());
        let net = Array1::from_iter((0..me).map(|k| lambda[mi + k] - lambda[mi + me + k]));
        self.equality.t().dot(&net)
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

/// Hold the reciprocal terms that one state shares between its residual and its Newton step.
///
/// Both functions need the pole distances, the multiplier-weighted coefficients, and the
/// approximated rows at the same design. The interior-point loop computes them once per state.
/// This removes repeated matrix-vector products. Both uses see the same values.
struct StateTerms {
    /// Distances `U - x` to the upper poles.
    up: Array1<f64>,
    /// Distances `x - L` to the lower poles.
    down: Array1<f64>,
    /// Reciprocal squares `1 / (U - x)^2`.
    inverse_up_squared: Array1<f64>,
    /// Reciprocal squares `1 / (x - L)^2`.
    inverse_down_squared: Array1<f64>,
    /// Weighted upper coefficients `p = p0 + Pᵀλ`.
    p: Array1<f64>,
    /// Weighted lower coefficients `q = q0 + Qᵀλ`.
    q: Array1<f64>,
    /// Lagrangian design gradient `p/(U-x)^2 - q/(x-L)^2 + Aᵀλ`, before bound multipliers.
    gradient: Array1<f64>,
    /// Approximated soft rows before the artificial variables are subtracted.
    approximation: Array1<f64>,
}

impl StateTerms {
    /// Compute the shared terms of `state`. The design must lie strictly between the poles.
    fn new(model: &Model, state: &State) -> Self {
        let reciprocal_rows = model.p.nrows();
        let up = &model.upper - &state.x;
        let down = &state.x - &model.lower;
        let inverse_up_squared = up.mapv(|v| 1.0 / (v * v));
        let inverse_down_squared = down.mapv(|v| 1.0 / (v * v));
        let reciprocal_lambda = state
            .lambda
            .slice_axis(Axis(0), Slice::from(..reciprocal_rows));
        let p = &model.p0 + model.p.t().dot(&reciprocal_lambda);
        let q = &model.q0 + model.q.t().dot(&reciprocal_lambda);
        let gradient = &p * &inverse_up_squared - &q * &inverse_down_squared
            + model.affine_transpose_dot(&state.lambda);
        let approximation = model.approximation(&state.x);
        Self {
            up,
            down,
            inverse_up_squared,
            inverse_down_squared,
            p,
            q,
            gradient,
            approximation,
        }
    }
}

/// Assemble stationarity, primal feasibility, and perturbed complementarity residuals.
///
/// `terms` must belong to `state`. The output has `3n + 4m` entries in the order
/// stationarity in `x` and `y`, the soft rows, then the four complementarity groups.
fn residual(
    model: &Model,
    bounds: &DesignBox,
    state: &State,
    terms: &StateTerms,
    epsilon: f64,
) -> Array1<f64> {
    let rx = &terms.gradient - &state.xi + &state.eta;
    let ry = model.c + model.d * &state.y - &state.lambda - &state.mu;
    let rg = &terms.approximation - &state.y + &state.s;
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

/// Solve the Newton system of the perturbed KKT equations for one change of all variables.
///
/// Inputs are a strictly interior state, its shared `terms`, and the barrier parameter `epsilon`.
/// The output is the change of every variable group, or None when the system has a nonfinite
/// entry, or when both the reduced and the full matrix are singular or give a nonfinite change.
///
/// The bound, artificial-variable, and slack changes have closed forms. Their elimination leaves
/// the quasi-definite system in the design change `dx` and the multiplier change `dλ`:
///
/// ```text
/// [ D   Jᵀ ] [dx]   [ bx ]      bx = -rx
/// [ J  -M  ] [dλ] = [ bλ ],     bλ = -rg - ry / dy_diag
/// ```
///
/// `D` (n values) and `M` (m values) are diagonal and positive in the interior. `J` is the m-by-n
/// Jacobian of the soft rows. The function eliminates one diagonal block. This is the Schur
/// complement method of Svanberg's reference subproblem solver:
/// - for `m <= n`, solve `(M + J D⁻¹ Jᵀ) dλ = J D⁻¹ bx - bλ`, then `dx = D⁻¹ (bx - Jᵀ dλ)`;
/// - for `m > n`, solve `(D + Jᵀ M⁻¹ J) dx = bx + Jᵀ M⁻¹ bλ`, then `dλ = M⁻¹ (J dx - bλ)`.
///
/// The reduced matrix has the size `min(n,m)`, so a step costs `O(min(n,m)^2 max(n,m))`
/// instead of `O((n+m)^3)`. For positive `D` and `M` the reduced matrix is symmetric positive definite.
/// LU with partial pivoting solves it. LU fails only on an exact zero pivot, as for the full system.
/// Cholesky would also fail on a rounding-level negative pivot, which can occur when the two
/// mirrored rows of an equality make `J D⁻¹ Jᵀ` nearly singular.
/// The reduced matrix multiplies entries of `J` with each other, so it can overflow where the full matrix
/// stays finite. When the reduced form overflows, fails or gives a nonfinite change, the function solves
/// the full system with LU instead (`full_newton_direction`).
fn newton_change(
    model: &Model,
    bounds: &DesignBox,
    state: &State,
    terms: &StateTerms,
    epsilon: f64,
) -> Option<State> {
    let n = model.n();
    let m = model.m();
    let (mi, me) = (model.inequalities(), model.equality.nrows());
    let low = &state.x - bounds.lower();
    let high = bounds.upper() - &state.x;
    let diagonal = 2.0 * &terms.p * &terms.inverse_up_squared / &terms.up
        + 2.0 * &terms.q * &terms.inverse_down_squared / &terms.down
        + &state.xi / &low
        + &state.eta / &high;
    let rx = &terms.gradient - epsilon / &low + epsilon / &high;
    let dy_diag = model.d + &state.mu / &state.y;
    let ry = model.c + model.d * &state.y - &state.lambda - epsilon / &state.y;
    let rg = &terms.approximation - &state.y + epsilon / &state.lambda;
    let multiplier_diag = &state.s / &state.lambda + dy_diag.mapv(|v| 1.0 / v);
    let jacobian = Array2::from_shape_fn((m, n), |(i, j)| {
        let reciprocal = if i < model.p.nrows() {
            model.p[(i, j)] * terms.inverse_up_squared[j]
                - model.q[(i, j)] * terms.inverse_down_squared[j]
        } else {
            0.0
        };
        if i < mi {
            reciprocal
        } else if i < mi + me {
            reciprocal + model.equality[(i - mi, j)]
        } else {
            reciprocal - model.equality[(i - mi - me, j)]
        }
    });
    let bx = -&rx;
    let bl = -&rg - &ry / &dy_diag;
    if diagonal
        .iter()
        .chain(&multiplier_diag)
        .chain(&jacobian)
        .chain(&bx)
        .chain(&bl)
        .any(|v| !v.is_finite())
    {
        return None;
    }
    let reduced = if m == 0 {
        // Without soft rows, the system is the diagonal design block alone.
        Some((&bx / &diagonal, Array1::zeros(0)))
    } else if m <= n {
        // Eliminate dx: W = J D⁻¹ has the shape of J.
        let weighted = Array2::from_shape_fn((m, n), |(i, j)| jacobian[(i, j)] / diagonal[j]);
        let schur = DMatrix::from_fn(m, m, |i, k| {
            weighted.row(i).dot(&jacobian.row(k)) + if i == k { multiplier_diag[i] } else { 0.0 }
        });
        let rhs = DVector::from_iterator(m, (0..m).map(|i| weighted.row(i).dot(&bx) - bl[i]));
        finite_solution(schur, rhs).map(|solved| {
            let dl = Array1::from_iter(solved.iter().copied());
            let dx = (&bx - jacobian.t().dot(&dl)) / &diagonal;
            (dx, dl)
        })
    } else {
        // Eliminate dλ: V = M⁻¹ J has the shape of J.
        let weighted =
            Array2::from_shape_fn((m, n), |(i, j)| jacobian[(i, j)] / multiplier_diag[i]);
        let schur = DMatrix::from_fn(n, n, |j, k| {
            jacobian.column(j).dot(&weighted.column(k)) + if j == k { diagonal[j] } else { 0.0 }
        });
        let rhs = DVector::from_iterator(n, (0..n).map(|j| bx[j] + weighted.column(j).dot(&bl)));
        finite_solution(schur, rhs).map(|solved| {
            let dx = Array1::from_iter(solved.iter().copied());
            let dl = (jacobian.dot(&dx) - &bl) / &multiplier_diag;
            (dx, dl)
        })
    };
    // The reduced matrix multiplies entries of J with each other, so it can overflow or lose a pivot where the
    // full system of the same step stays finite and solvable. The full system then gives the step.
    let (dx, dl) = match reduced.filter(|(dx, dl)| dx.iter().chain(dl).all(|v| v.is_finite())) {
        Some(step) => step,
        None => full_newton_direction(&jacobian, &diagonal, &multiplier_diag, &bx, &bl)?,
    };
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

/// Solve a square system by LU when the matrix and the right side are finite, and return a finite solution.
/// Return `None` for a nonfinite input, an exact zero pivot, or a nonfinite solution.
fn finite_solution(matrix: DMatrix<f64>, rhs: DVector<f64>) -> Option<DVector<f64>> {
    if matrix.iter().chain(rhs.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    matrix
        .lu()
        .solve(&rhs)
        .filter(|solved| solved.iter().all(|v| v.is_finite()))
}

/// Solve the full Newton system `[[D, Jᵀ], [J, -M]] [dx; dλ] = [bx; bl]` by LU with partial pivoting.
///
/// Inputs: the positive design diagonal `D` (length n), the m x n soft-row Jacobian `J`, the positive
/// multiplier diagonal `M` (length m), and the right sides `bx` (length n) and `bl` (length m), all finite.
/// Output: `(dx, dλ)`, or `None` when the matrix has an exact zero pivot or the solution is not finite.
/// This is the system that the Schur forms of `newton_change` reduce. It costs `O((n+m)^3)`, so
/// `newton_change` uses it only when a reduced form overflows or fails.
fn full_newton_direction(
    jacobian: &Array2<f64>,
    diagonal: &Array1<f64>,
    multiplier_diag: &Array1<f64>,
    bx: &Array1<f64>,
    bl: &Array1<f64>,
) -> Option<(Array1<f64>, Array1<f64>)> {
    let (m, n) = jacobian.dim();
    let mut matrix = DMatrix::zeros(n + m, n + m);
    let mut rhs = DVector::zeros(n + m);
    for j in 0..n {
        matrix[(j, j)] = diagonal[j];
        rhs[j] = bx[j];
    }
    for i in 0..m {
        matrix[(n + i, n + i)] = -multiplier_diag[i];
        rhs[n + i] = bl[i];
        for j in 0..n {
            matrix[(j, n + i)] = jacobian[(i, j)];
            matrix[(n + i, j)] = jacobian[(i, j)];
        }
    }
    let direction = finite_solution(matrix, rhs)?;
    Some((
        Array1::from_iter((0..n).map(|j| direction[j])),
        Array1::from_iter((0..m).map(|i| direction[n + i])),
    ))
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
    // The terms depend on the state only, so they stay valid across barrier levels.
    let mut terms = StateTerms::new(model, &state);
    loop {
        r = residual(model, bounds, &state, &terms, epsilon);
        for _ in 0..options.max_iterations {
            if max_abs(&r) <= 0.9 * epsilon {
                break;
            }
            iterations += 1;
            let Some(change) = newton_change(model, bounds, &state, &terms, epsilon) else {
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
            let mut trial_terms = StateTerms::new(model, &trial);
            let mut trial_r = residual(model, bounds, &trial, &trial_terms, epsilon);
            for attempt in 0..50 {
                if l2(&trial_r) < norm || attempt == 49 {
                    break;
                }
                step *= 0.5;
                trial = state.step(&change, step);
                trial_terms = StateTerms::new(model, &trial);
                trial_r = residual(model, bounds, &trial, &trial_terms, epsilon);
            }
            state = trial;
            terms = trial_terms;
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
///
/// The input is any vector. The output is its Euclidean norm, which is infinite for an infinite
/// entry, NaN for a NaN entry without an infinite entry, and otherwise finite unless the true norm
/// exceeds the floating-point range. These are the results of a fold with `hypot`.
/// The largest magnitude scales each entry before it is squared, so the sum cannot overflow or
/// underflow. This scaled sum of squares (the method of the reference BLAS `nrm2`) needs two plain
/// passes instead of one `hypot` library call per entry. Its rounding differs in the last bits.
fn l2(values: &Array1<f64>) -> f64 {
    let mut largest = 0.0_f64;
    let mut invalid = false;
    for &value in values {
        if value.is_infinite() {
            return f64::INFINITY;
        }
        invalid |= value.is_nan();
        largest = largest.max(value.abs());
    }
    if invalid {
        return f64::NAN;
    }
    if largest == 0.0 {
        return 0.0;
    }
    let sum: f64 = values
        .iter()
        .map(|value| {
            let scaled = value / largest;
            scaled * scaled
        })
        .sum();
    largest * sum.sqrt()
}

/// Return an invalid-input error for a malformed coefficient model or callback candidate.
fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}
