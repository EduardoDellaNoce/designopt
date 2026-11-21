//! Independent nonlinear least-squares responses with explicit per-output numerical recovery.

use crate::linalg::{array, dense, least_squares};
use crate::protocol::{unfitted, validate_query};
use crate::{
    FitFailureAction, Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData,
};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::rc::Rc;
use std::time::Instant;

/// A finite scalar response per query row for finite parameters and sample-major designs.
/// Callback configuration and evaluation errors propagate. Only `Numerical` errors permit configured recovery.
pub type NonlinearResponse =
    Rc<dyn Fn(ArrayView1<'_, f64>, ArrayView2<'_, f64>) -> Result<Array1<f64>>>;

/// An optional analytic response Jacobian: `(query_rows, parameter_count)` finite partial derivatives.
pub type NonlinearJacobian =
    Rc<dyn Fn(ArrayView1<'_, f64>, ArrayView2<'_, f64>) -> Result<Array2<f64>>>;

/// Starting parameter vectors of the independent output fits.
///
/// Each output column is fitted alone, with the same response formula. A formula with several local minima
/// can need a different start for each output, so that each output starts in the basin of its own solution.
/// `PerOutput` gives each output its own start. `Shared` gives every output the same start.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum NonlinearInitialParameters {
    /// No explicit start. The default quadratic response starts from zero coefficients.
    /// A custom response rejects it at construction and at fit time.
    #[default]
    Automatic,
    /// One nonempty finite vector used by every output.
    Shared(Vec<f64>),
    /// One nonempty finite vector per output, in output order. The vector count must equal the output count
    /// of each fit. The vectors can have different lengths when the response formula allows it.
    PerOutput(Vec<Vec<f64>>),
}

/// Controls for damped nonlinear least squares using Levenberg-Marquardt steps.
#[derive(Debug, Clone)]
pub struct NonlinearOptions {
    /// Starting parameters of the output fits. Default: `Automatic`, the zero start of the default response.
    ///
    /// A custom response needs `Shared` or `PerOutput`. Every start vector must be nonempty and finite.
    /// `parameter_bounds` is one pair for every output. When it is set, every start vector must have its length
    /// and lie inside it. Per-output vectors of different lengths therefore need `parameter_bounds: None`.
    pub initial_parameters: NonlinearInitialParameters,
    /// Optional finite parameter bounds, shared by every output. Equal bounds fix a parameter.
    pub parameter_bounds: Option<(Vec<f64>, Vec<f64>)>,
    pub maximum_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub loss_tolerance: f64,
    pub initial_damping: f64,
    pub difference_step: f64,
    pub fit_failure_action: FitFailureAction,
    pub retain_history: bool,
}

impl Default for NonlinearOptions {
    fn default() -> Self {
        Self {
            initial_parameters: NonlinearInitialParameters::Automatic,
            parameter_bounds: None,
            maximum_iterations: 300,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-10,
            loss_tolerance: 1e-12,
            initial_damping: 1e-3,
            difference_step: f64::EPSILON.cbrt(),
            fit_failure_action: FitFailureAction::Fallback,
            retain_history: false,
        }
    }
}

/// Numerical termination of a nonlinear least-squares fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NonlinearTermination {
    GradientTolerance,
    StepTolerance,
    LossTolerance,
    LinearFallback,
}

/// Evidence retained separately for each fitted response output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NonlinearOutputDiagnostics {
    pub used_fallback: bool,
    pub primary_failure: Option<String>,
    pub termination: NonlinearTermination,
    pub iterations: usize,
    /// Response callback calls of this output: the start, one trial per iteration, and the finite-difference calls.
    /// A finite-difference Jacobian costs two calls per free parameter after each accepted step. The default quadratic
    /// response and a supplied Jacobian need none.
    pub response_evaluations: usize,
    pub squared_error: f64,
    pub objective_history: Option<Vec<f64>>,
}

#[derive(Clone)]
enum OutputFit {
    Nonlinear(Array1<f64>),
    Linear(Array1<f64>),
}

/// Independent scalar nonlinear response models for each output column.
/// The default response is an intercept plus independent linear and squared-coordinate terms.
/// It is linear in its parameters, so its fit uses its exact constant Jacobian. A custom response uses its supplied
/// Jacobian or central finite differences.
/// Configured numerical recovery fits an intercept-plus-linear response and records the failed output.
#[derive(Clone)]
pub struct NonlinearSurrogate {
    pub options: NonlinearOptions,
    response: NonlinearResponse,
    jacobian: Option<NonlinearJacobian>,
    default_response: bool,
    data: Option<TrainingData>,
    fitted_response: Option<NonlinearResponse>,
    outputs: Vec<OutputFit>,
    pub diagnostics: Vec<NonlinearOutputDiagnostics>,
    pub elapsed_seconds: Option<f64>,
}

impl Default for NonlinearSurrogate {
    fn default() -> Self {
        Self {
            options: NonlinearOptions::default(),
            response: Rc::new(quadratic_response),
            jacobian: None,
            default_response: true,
            data: None,
            fitted_response: None,
            outputs: vec![],
            diagnostics: vec![],
            elapsed_seconds: None,
        }
    }
}

impl NonlinearSurrogate {
    /// Construct an unfitted independent-quadratic model with explicit solver controls.
    pub fn new(options: NonlinearOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Construct an unfitted custom response model with explicit finite nonempty initial parameters.
    ///
    /// Inputs: the solver options, the response callback, and an optional analytic Jacobian callback.
    /// `options.initial_parameters` must be `Shared` or a nonempty `PerOutput` list. Each start vector must be
    /// nonempty and finite, and must lie inside `parameter_bounds` when they are set.
    /// The output count is not known before a fit, so `fit_weighted` checks the `PerOutput` count.
    /// Output: the unfitted model. No callback runs.
    /// Errors: `InvalidInput` for `Automatic` ("custom nonlinear models require initial_parameters"), for an empty
    /// `PerOutput` list, for an invalid start vector, and for invalid solver controls.
    pub fn with_response(
        options: NonlinearOptions,
        response: NonlinearResponse,
        jacobian: Option<NonlinearJacobian>,
    ) -> Result<Self> {
        match &options.initial_parameters {
            NonlinearInitialParameters::Automatic => return Err(custom_start_required()),
            NonlinearInitialParameters::Shared(start) => {
                validate_options(&options, ArrayView1::from(start))?;
            }
            NonlinearInitialParameters::PerOutput(starts) => {
                if starts.is_empty() {
                    return Err(DesignOptError::InvalidInput(
                        "per-output initial_parameters must hold at least one vector".into(),
                    ));
                }
                for start in starts {
                    validate_options(&options, ArrayView1::from(start))?;
                }
            }
        }
        Ok(Self {
            options,
            response,
            jacobian,
            default_response: false,
            ..Self::default()
        })
    }

    /// Return fitted parameters for nonlinear outputs, and `None` for linear recovery outputs.
    pub fn parameters(&self) -> Vec<Option<&Array1<f64>>> {
        self.outputs
            .iter()
            .map(|output| match output {
                OutputFit::Nonlinear(p) => Some(p),
                OutputFit::Linear(_) => None,
            })
            .collect()
    }

    /// Return the start vector of each output fit, in output order. No callback runs.
    ///
    /// Inputs: the output count and the design width of the accepted training data.
    /// Output: one vector per output. `Shared` repeats its vector, `PerOutput` gives vector `j` to output `j`,
    /// and `Automatic` gives `1 + 2 * dimensions` zeros to the default response.
    /// The caller validates each vector (`validate_options`).
    /// Errors: `InvalidInput` for `Automatic` with a custom response, and for a `PerOutput` list whose length
    /// differs from the output count.
    fn output_starts(&self, outputs: usize, dimensions: usize) -> Result<Vec<Array1<f64>>> {
        match &self.options.initial_parameters {
            NonlinearInitialParameters::Automatic if self.default_response => {
                Ok(vec![Array1::zeros(1 + 2 * dimensions); outputs])
            }
            NonlinearInitialParameters::Automatic => Err(custom_start_required()),
            NonlinearInitialParameters::Shared(start) => {
                Ok(vec![Array1::from_vec(start.clone()); outputs])
            }
            NonlinearInitialParameters::PerOutput(starts) if starts.len() == outputs => Ok(starts
                .iter()
                .map(|start| Array1::from_vec(start.clone()))
                .collect()),
            NonlinearInitialParameters::PerOutput(_) => Err(DesignOptError::InvalidInput(
                "initial_parameters must hold one vector per output".into(),
            )),
        }
    }
}

/// Return the input error of a custom response without explicit initial parameters.
/// The zero start describes only the default quadratic response, so it has no meaning for another formula.
fn custom_start_required() -> DesignOptError {
    DesignOptError::InvalidInput("custom nonlinear models require initial_parameters".into())
}

impl PredictionModel for NonlinearSurrogate {
    /// Evaluate fitted responses or their explicit linear recovery models. Uncertainty is unavailable.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let response = self.fitted_response.as_ref().ok_or_else(unfitted)?;
        let mut means = Array2::zeros((samples.nrows(), self.outputs.len()));
        if samples.nrows() == 0 {
            return Prediction::new(means, None, None);
        }
        for (j, output) in self.outputs.iter().enumerate() {
            let values = match output {
                OutputFit::Nonlinear(parameters) => {
                    checked_response(response, parameters.view(), samples)?
                }
                OutputFit::Linear(coefficients) => {
                    crate::regression::linear_features(samples, true).dot(coefficients)
                }
            };
            means.column_mut(j).assign(&values);
        }
        Prediction::new(means, None, None)
    }
}

impl TrainableModel for NonlinearSurrogate {
    /// Fit each output independently with damped least-squares steps.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Minimize the weighted squared residual sum independently for each output.
    /// Relative sample weights are normalized by their largest value. Numerical failure can trigger one linear recovery fit.
    ///
    /// Inputs: sample-major designs and measures with equal row counts, and optional nonnegative row weights.
    /// Rows with a nonfinite value are discarded. Output `j` starts from its vector of
    /// `options.initial_parameters` (see [`NonlinearInitialParameters`]).
    /// Output: `Ok` after every output has a nonlinear fit or a linear recovery fit; `diagnostics` reports which.
    /// Errors: `InvalidInput`, before any callback call, for invalid data, for `Automatic` with a custom response,
    /// for a `PerOutput` count that differs from the measure column count, and for an invalid start vector or
    /// solver control. Callback errors propagate. A failed fit keeps the previous fitted state.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let started = Instant::now();
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        // The options are public and can change after construction, so the starts are checked at every fit.
        let starts = self.output_starts(data.measures.ncols(), data.samples.ncols())?;
        for start in &starts {
            validate_options(&self.options, start.view())?;
        }
        let maximum = data
            .sample_weights
            .as_ref()
            .map_or(1.0, |w| w.iter().copied().fold(0.0_f64, f64::max));
        let roots = data.sample_weights.as_ref().map_or_else(
            || Array1::ones(data.samples.nrows()),
            |w| w.mapv(|v| (v / maximum).sqrt()),
        );
        // The default response is linear in its parameters, so its weighted Jacobian is one constant matrix for all
        // outputs and iterations. It replaces `2 * (1 + 2d)` finite-difference response calls per iteration.
        // It applies to each output whose start has the `1 + 2d` quadratic parameters.
        let quadratic_width = 1 + 2 * data.samples.ncols();
        let constant_jacobian = (self.default_response
            && self.jacobian.is_none()
            && starts.iter().any(|start| start.len() == quadratic_width))
        .then(|| {
            quadratic_jacobian(
                data.samples.view(),
                roots.view(),
                self.options.parameter_bounds.as_ref(),
            )
        });
        let mut outputs = Vec::new();
        let mut diagnostics = Vec::new();
        for (j, start) in starts.iter().enumerate() {
            let mut work = NonlinearWork {
                evaluations: 0,
                iterations: 0,
                history: self.options.retain_history.then(Vec::new),
            };
            let result = fit_output(
                &self.response,
                self.jacobian.as_ref(),
                constant_jacobian
                    .as_ref()
                    .filter(|_| start.len() == quadratic_width),
                data.samples.view(),
                data.measures.column(j),
                roots.view(),
                start.view(),
                &self.options,
                &mut work,
            );
            match result {
                Ok((parameters, loss, termination)) => {
                    outputs.push(OutputFit::Nonlinear(parameters));
                    diagnostics.push(NonlinearOutputDiagnostics {
                        used_fallback: false,
                        primary_failure: None,
                        termination,
                        iterations: work.iterations,
                        response_evaluations: work.evaluations,
                        squared_error: loss,
                        objective_history: work.history,
                    });
                }
                Err(error @ DesignOptError::Numerical(_))
                    if self.options.fit_failure_action == FitFailureAction::Fallback =>
                {
                    let features = crate::regression::linear_features(data.samples.view(), true);
                    let a = DMatrix::from_fn(features.nrows(), features.ncols(), |i, k| {
                        roots[i] * features[[i, k]]
                    });
                    let b = DMatrix::from_fn(features.nrows(), 1, |i, _| {
                        roots[i] * data.measures[[i, j]]
                    });
                    let beta = least_squares(&a, &b, None).map_err(|fallback| DesignOptError::Numerical(format!("nonlinear fitting failed ({error}); linear recovery failed ({fallback})")))?.0;
                    let loss = (&a * &beta - &b).norm_squared();
                    if !loss.is_finite() {
                        return Err(DesignOptError::Numerical(
                            "linear recovery residuals are not finite".into(),
                        ));
                    }
                    outputs.push(OutputFit::Linear(array(&beta).column(0).to_owned()));
                    diagnostics.push(NonlinearOutputDiagnostics {
                        used_fallback: true,
                        primary_failure: Some(error.to_string()),
                        termination: NonlinearTermination::LinearFallback,
                        iterations: work.iterations,
                        response_evaluations: work.evaluations,
                        squared_error: loss,
                        objective_history: work.history,
                    });
                }
                Err(error) => return Err(error),
            }
        }
        self.outputs = outputs;
        self.diagnostics = diagnostics;
        self.data = Some(data);
        self.fitted_response = Some(self.response.clone());
        self.elapsed_seconds = Some(started.elapsed().as_secs_f64());
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for NonlinearSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Evaluate an intercept plus independent linear and squared-coordinate terms.
/// Parameters have length `1 + 2 * input_width`: intercept, linear coefficients, then square coefficients.
/// Finite inputs and parameters must produce finite output rows. This response contains no coordinate interactions.
pub fn quadratic_response(
    parameters: ArrayView1<'_, f64>,
    samples: ArrayView2<'_, f64>,
) -> Result<Array1<f64>> {
    if parameters.len() != 1 + 2 * samples.ncols()
        || !parameters
            .iter()
            .chain(samples.iter())
            .all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "quadratic response requires finite coordinates and 1 + 2*dimensions parameters".into(),
        ));
    }
    let values = Array1::from_shape_fn(samples.nrows(), |i| {
        parameters[0]
            + (0..samples.ncols())
                .map(|j| {
                    parameters[1 + j] * samples[[i, j]]
                        + parameters[1 + samples.ncols() + j] * samples[[i, j]].powi(2)
                })
                .sum::<f64>()
    });
    if !values.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "quadratic response overflowed".into(),
        ));
    }
    Ok(values)
}

struct NonlinearWork {
    evaluations: usize,
    iterations: usize,
    history: Option<Vec<f64>>,
}

/// Validate finite initial parameters, solver controls, and optional aligned parameter bounds.
fn validate_options(options: &NonlinearOptions, initial: ArrayView1<'_, f64>) -> Result<()> {
    if initial.is_empty()
        || !initial.iter().all(|v| v.is_finite())
        || options.maximum_iterations == 0
        || [
            options.gradient_tolerance,
            options.step_tolerance,
            options.loss_tolerance,
            options.initial_damping,
            options.difference_step,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(DesignOptError::InvalidInput("nonlinear fitting requires finite initial parameters and positive finite tolerances, damping, difference step, and iteration budget".into()));
    }
    if let Some((lower, upper)) = &options.parameter_bounds
        && (lower.len() != initial.len()
            || upper.len() != initial.len()
            || lower
                .iter()
                .zip(upper.iter())
                .enumerate()
                .any(|(j, (&l, &u))| {
                    !l.is_finite() || !u.is_finite() || l > u || initial[j] < l || initial[j] > u
                }))
    {
        return Err(DesignOptError::InvalidInput("nonlinear parameter bounds must be finite, aligned, ordered, and contain the initial parameters".into()));
    }
    Ok(())
}

/// Validate one finite callback response per design row before numerical optimization uses it.
fn checked_response(
    response: &NonlinearResponse,
    parameters: ArrayView1<'_, f64>,
    samples: ArrayView2<'_, f64>,
) -> Result<Array1<f64>> {
    let values = response(parameters, samples)?;
    if values.len() != samples.nrows() {
        return Err(DesignOptError::InvalidInput(
            "nonlinear response callback must return one scalar per design row".into(),
        ));
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "nonlinear response callback returned nonfinite values".into(),
        ));
    }
    Ok(values)
}

/// Return the weighted constant Jacobian of [`quadratic_response`] for finite rows and square-root weights.
///
/// Inputs: `n` rows of width `d`, `n` square-root weights, and the optional parameter bounds of `1 + 2d` parameters.
/// Output: the `n` by `1 + 2d` matrix with row `i` equal to `w_i [1, x_i1, ..., x_id, x_i1^2, ..., x_id^2]`.
/// The response is linear in its parameters, so this matrix is its exact Jacobian at every parameter vector.
/// A parameter with equal bounds is fixed and keeps a zero column, as the finite-difference rule gives it.
fn quadratic_jacobian(
    samples: ArrayView2<'_, f64>,
    roots: ArrayView1<'_, f64>,
    bounds: Option<&(Vec<f64>, Vec<f64>)>,
) -> DMatrix<f64> {
    let width = samples.ncols();
    let fixed = |k: usize| bounds.is_some_and(|(lower, upper)| lower[k] == upper[k]);
    DMatrix::from_fn(samples.nrows(), 1 + 2 * width, |i, k| {
        let derivative = if k == 0 {
            1.0
        } else if k <= width {
            samples[[i, k - 1]]
        } else {
            samples[[i, k - 1 - width]].powi(2)
        };
        if fixed(k) { 0.0 } else { derivative * roots[i] }
    })
}

/// The weighted Jacobian and the weighted residual at the current parameters.
struct Linearization {
    a: DMatrix<f64>,
    r: DMatrix<f64>,
}

/// Fit one scalar output with projected damped Gauss-Newton steps and a finite-difference or supplied Jacobian.
///
/// Inputs: the response, an optional analytic Jacobian callback, an optional constant weighted Jacobian (the default
/// quadratic response), finite rows, the target column, square-root weights, the start, the options, and the work
/// record. Output: the parameters, the weighted squared error, and the termination, or the first error.
///
/// Each iteration solves a damped linear least-squares step (Levenberg-Marquardt) and accepts it only when the
/// squared error decreases. A rejected step changes only the damping. The parameters and the residual stay the same,
/// so the iteration keeps the Jacobian and the gradient of the current point and computes them again only after an
/// accepted step. A rejected step then costs one response call for its trial.
#[allow(clippy::too_many_arguments)] // Keep numerical response, derivative, data, controls, and work evidence visible.
fn fit_output(
    response: &NonlinearResponse,
    jacobian: Option<&NonlinearJacobian>,
    constant_jacobian: Option<&DMatrix<f64>>,
    samples: ArrayView2<'_, f64>,
    target: ArrayView1<'_, f64>,
    roots: ArrayView1<'_, f64>,
    initial: ArrayView1<'_, f64>,
    options: &NonlinearOptions,
    work: &mut NonlinearWork,
) -> Result<(Array1<f64>, f64, NonlinearTermination)> {
    let mut parameters = initial.to_owned();
    let mut damping = options.initial_damping;
    work.evaluations += 1;
    let values = checked_response(response, parameters.view(), samples)?;
    let mut residual = (&values - &target) * roots;
    let mut loss = residual.dot(&residual);
    if !loss.is_finite() {
        return Err(DesignOptError::Numerical(
            "nonlinear residual squared error is not finite".into(),
        ));
    }
    if let Some(history) = &mut work.history {
        history.push(loss);
    }
    let mut linearization: Option<Linearization> = None;
    for _ in 0..options.maximum_iterations {
        if linearization.is_none() {
            let a = match constant_jacobian {
                Some(a) => a.clone(),
                None => {
                    let mut derivative = if let Some(jacobian) = jacobian {
                        let j = jacobian(parameters.view(), samples)?;
                        if j.dim() != (samples.nrows(), parameters.len())
                            || !j.iter().all(|v| v.is_finite())
                        {
                            return Err(DesignOptError::InvalidInput(
                                "nonlinear Jacobian must be finite with shape (samples, parameters)"
                                    .into(),
                            ));
                        }
                        j
                    } else {
                        let mut j = Array2::zeros((samples.nrows(), parameters.len()));
                        for k in 0..parameters.len() {
                            let h = options.difference_step * parameters[k].abs().max(1.0);
                            let mut plus = parameters.clone();
                            let mut minus = parameters.clone();
                            plus[k] += h;
                            minus[k] -= h;
                            if let Some((lower, upper)) = &options.parameter_bounds {
                                plus[k] = plus[k].clamp(lower[k], upper[k]);
                                minus[k] = minus[k].clamp(lower[k], upper[k]);
                            }
                            let width = plus[k] - minus[k];
                            if width == 0.0 {
                                continue;
                            }
                            work.evaluations += 2;
                            let high = checked_response(response, plus.view(), samples)?;
                            let low = checked_response(response, minus.view(), samples)?;
                            j.column_mut(k).assign(&((&high - &low) / width));
                        }
                        j
                    };
                    for i in 0..derivative.nrows() {
                        derivative.row_mut(i).mapv_inplace(|v| v * roots[i]);
                    }
                    dense(derivative.view())
                }
            };
            let r = DMatrix::from_column_slice(residual.len(), 1, &residual.to_vec());
            let gradient = a.transpose() * &r;
            let projected_norm = (0..parameters.len()).fold(0.0_f64, |norm, k| {
                let mut g = gradient[(k, 0)];
                if let Some((lower, upper)) = &options.parameter_bounds
                    && ((parameters[k] <= lower[k] && g > 0.0)
                        || (parameters[k] >= upper[k] && g < 0.0))
                {
                    g = 0.0;
                }
                norm.hypot(g)
            });
            if projected_norm <= options.gradient_tolerance {
                return Ok((parameters, loss, NonlinearTermination::GradientTolerance));
            }
            linearization = Some(Linearization { a, r });
        }
        let Some(Linearization { a, r }) = &linearization else {
            unreachable!("the current point has a linearization");
        };
        let mut augmented = DMatrix::zeros(a.nrows() + a.ncols(), a.ncols());
        augmented.view_mut((0, 0), a.shape()).copy_from(a);
        let mut rhs = DMatrix::zeros(a.nrows() + a.ncols(), 1);
        rhs.view_mut((0, 0), r.shape()).copy_from(&(-r));
        for k in 0..a.ncols() {
            augmented[(a.nrows() + k, k)] = (damping * a.column(k).norm_squared().max(1.0)).sqrt();
        }
        let delta = least_squares(&augmented, &rhs, None)?.0;
        let mut trial = Array1::from_shape_fn(parameters.len(), |k| parameters[k] + delta[(k, 0)]);
        if let Some((lower, upper)) = &options.parameter_bounds {
            for k in 0..trial.len() {
                trial[k] = trial[k].clamp(lower[k], upper[k]);
            }
        }
        work.evaluations += 1;
        work.iterations += 1;
        let candidate = checked_response(response, trial.view(), samples)?;
        let new_residual = (&candidate - &target) * roots;
        let new_loss = new_residual.dot(&new_residual);
        if new_loss.is_finite() && new_loss < loss {
            let step_norm = trial
                .iter()
                .zip(parameters.iter())
                .fold(0.0_f64, |norm, (&a, &b)| norm.hypot(a - b));
            let parameter_norm = parameters.iter().copied().fold(0.0_f64, f64::hypot);
            let decrease = loss - new_loss;
            parameters = trial;
            residual = new_residual;
            loss = new_loss;
            // The point moved, so the next iteration computes its Jacobian and gradient.
            linearization = None;
            damping = (damping / 3.0).max(1e-15);
            if let Some(history) = &mut work.history {
                history.push(loss);
            }
            if step_norm <= options.step_tolerance * (options.step_tolerance + parameter_norm) {
                return Ok((parameters, loss, NonlinearTermination::StepTolerance));
            }
            if decrease <= options.loss_tolerance * (1.0 + loss) {
                return Ok((parameters, loss, NonlinearTermination::LossTolerance));
            }
        } else {
            damping *= 10.0;
            if !damping.is_finite() || damping > 1e30 {
                return Err(DesignOptError::Numerical(
                    "nonlinear damping grew without an improving step".into(),
                ));
            }
        }
    }
    Err(DesignOptError::Numerical(format!(
        "nonlinear fit reached its iteration limit after {} iterations",
        work.iterations
    )))
}
