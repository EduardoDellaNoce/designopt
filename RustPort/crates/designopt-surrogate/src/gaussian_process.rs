//! Gaussian-process conditioning with explicit observation-noise and recovery evidence.
//!
//! Fit a trend by ordinary least squares, then condition a covariance kernel on its residuals.
//! Hyperparameters use bounded search in logarithmic coordinates. This native search differs from SciPy L-BFGS-B.

use crate::linalg::{array, dense, least_squares};
use crate::protocol::{unfitted, validate_query};
use crate::regression::{linear_features, polynomial_exponents, polynomial_features};
use crate::{
    GaussianCovarianceOptimizer, GaussianCovarianceOptimizerDiagnostics,
    GaussianCovarianceOptimizerTrial, GaussianCovarianceProblem, GaussianLogParameter,
    GaussianOptimizerProvenance, GaussianOptimizerStatus, Prediction, PredictionModel,
    SurrogateModel, TrainableModel, TrainingData, UncertaintyKind,
};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, Dyn, linalg::Cholesky};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::time::Instant;
use std::{cell::RefCell, rc::Rc};

#[path = "gaussian_prediction.rs"]
mod gaussian_prediction;

#[path = "gaussian_training.rs"]
mod gaussian_training;

/// Native covariance callback in fitted coordinates. Return a finite `left.rows × right.rows` matrix.
/// Length scales are positive, with one entry per coordinate. Standardization follows model options.
/// Self covariance must be symmetric with nonnegative diagonal. Positive semidefiniteness remains the caller's responsibility.
/// Errors propagate unchanged. Only `Numerical` errors permit the configured numerical fallback.
pub trait GaussianCovariance {
    /// Evaluate finite cross covariance in fitting coordinates, with one positive length scale per input column.
    fn covariance(
        &self,
        left: ArrayView2<'_, f64>,
        right: ArrayView2<'_, f64>,
        length_scales: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>>;
}

impl<F> GaussianCovariance for F
where
    F: Fn(ArrayView2<'_, f64>, ArrayView2<'_, f64>, ArrayView1<'_, f64>) -> Result<Array2<f64>>,
{
    fn covariance(
        &self,
        left: ArrayView2<'_, f64>,
        right: ArrayView2<'_, f64>,
        length_scales: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>> {
        self(left, right, length_scales)
    }
}

/// Native mean-basis callback. Return a finite matrix with one row per fitted-coordinate input row.
/// Keep basis columns and their order identical during fitting and prediction. Zero columns express a zero trend.
/// Ordinary least squares fits the basis coefficients before covariance conditioning. Their uncertainty is excluded.
pub trait GaussianTrend {
    /// Evaluate finite basis columns for each input row. Return the same ordered columns throughout the fitted model's lifetime.
    fn basis(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>>;
}

impl<F> GaussianTrend for F
where
    F: Fn(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
{
    fn basis(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self(samples)
    }
}

/// Descriptive component identity. Callback names identify user intent, not verified code or serialized state.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum GaussianComponentProvenance {
    BuiltinCovariance(GaussianKernel),
    BuiltinTrend(GaussianBasis),
    NativeCallback { name: String },
}

/// Fitted or configured component evidence. Callback code and captured state cannot be serialized or reconstructed here.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct GaussianProcessProvenance {
    pub covariance: GaussianComponentProvenance,
    pub trend: GaussianComponentProvenance,
    pub covariance_optimizer: GaussianOptimizerProvenance,
    pub callbacks_serializable: bool,
}

#[derive(Clone, Default)]
struct GaussianCallbacks {
    covariance: Option<(String, Rc<dyn GaussianCovariance>)>,
    trend: Option<(String, Rc<dyn GaussianTrend>)>,
    optimizer: Option<(String, Rc<RefCell<dyn GaussianCovarianceOptimizer>>)>,
}

impl std::fmt::Debug for GaussianCallbacks {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaussianCallbacks")
            .field("covariance", &self.covariance.as_ref().map(|c| &c.0))
            .field("trend", &self.trend.as_ref().map(|c| &c.0))
            .field("optimizer", &self.optimizer.as_ref().map(|c| &c.0))
            .finish()
    }
}

impl GaussianCallbacks {
    fn provenance(&self, options: &GaussianProcessOptions) -> GaussianProcessProvenance {
        GaussianProcessProvenance {
            covariance: self.covariance.as_ref().map_or(
                GaussianComponentProvenance::BuiltinCovariance(options.kernel),
                |c| GaussianComponentProvenance::NativeCallback { name: c.0.clone() },
            ),
            trend: self.trend.as_ref().map_or(
                GaussianComponentProvenance::BuiltinTrend(options.basis),
                |c| GaussianComponentProvenance::NativeCallback { name: c.0.clone() },
            ),
            covariance_optimizer: if !options.optimize_hyperparameters {
                GaussianOptimizerProvenance::Fixed
            } else {
                self.optimizer.as_ref().map_or(
                    GaussianOptimizerProvenance::NativePatternSearch,
                    |callback| GaussianOptimizerProvenance::NativeCallback {
                        name: callback.0.clone(),
                    },
                )
            },
            callbacks_serializable: self.covariance.is_none()
                && self.trend.is_none()
                && self.optimizer.is_none(),
        }
    }
}

/// Unit-variance stationary Gaussian-process covariance families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum GaussianKernel {
    SquaredExponential,
    Exponential,
    Matern32,
    Matern52,
    RationalQuadratic,
}

impl GaussianKernel {
    /// Evaluate covariance between finite equal-width coordinates with positive coordinate length scales.
    /// `alpha` is positive and controls rational-quadratic scale mixing. Other kernels ignore it.
    /// Length scales measure distance in the coordinates supplied by the caller.
    pub fn covariance(
        self,
        left: ArrayView1<'_, f64>,
        right: ArrayView1<'_, f64>,
        scales: ArrayView1<'_, f64>,
        alpha: f64,
    ) -> Result<f64> {
        if left.is_empty()
            || left.len() != right.len()
            || left.len() != scales.len()
            || !left.iter().chain(right.iter()).all(|v| v.is_finite())
            || !scales.iter().all(|v| v.is_finite() && *v > 0.0)
            || !alpha.is_finite()
            || alpha <= 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "kernel requires finite aligned coordinates, positive scales, and positive alpha"
                    .into(),
            ));
        }
        Ok(kernel_value(self, left, right, scales, alpha))
    }
}

/// The fitted mean functions. Their coefficients are held fixed during covariance conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum GaussianBasis {
    Zero,
    Constant,
    Linear,
    Quadratic,
}

/// Recovery policy for numerical covariance failures or search nonconvergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitFailureAction {
    /// Return the original failure and preserve the previous successful model.
    Error,
    /// Attempt one squared-exponential fit with fixed initial scales and noise at least `1e-8`.
    Fallback,
}

/// The reason a bounded hyperparameter search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum HyperparameterTermination {
    Fixed,
    StepTolerance,
    IterationLimit,
    NumericalFailure,
    /// The native provider reported convergence and the driver validated its bounded likelihood candidate.
    OptimizerConverged,
    /// Every custom-provider start reported nonconvergence.
    OptimizerNonconvergence,
}

/// Settings for Gaussian-process regression. Noise is a variance in standardized response units.
#[derive(Debug, Clone)]
pub struct GaussianProcessOptions {
    pub kernel: GaussianKernel,
    pub basis: GaussianBasis,
    /// One positive length scale, broadcast to every coordinate, or one per coordinate. Empty means ones.
    pub length_scales: Vec<f64>,
    pub noise: f64,
    pub rational_quadratic_alpha: f64,
    pub standardize: bool,
    pub uncertainty_kind: UncertaintyKind,
    pub optimize_hyperparameters: bool,
    pub optimize_noise: bool,
    pub optimizer_starts: usize,
    pub maximum_search_iterations: usize,
    pub search_step_tolerance: f64,
    pub length_scale_bounds: (f64, f64),
    pub noise_bounds: (f64, f64),
    pub fit_failure_action: FitFailureAction,
    pub retain_history: bool,
}

impl Default for GaussianProcessOptions {
    fn default() -> Self {
        Self {
            kernel: GaussianKernel::SquaredExponential,
            basis: GaussianBasis::Constant,
            length_scales: vec![],
            noise: 1e-8,
            rational_quadratic_alpha: 1.0,
            standardize: true,
            uncertainty_kind: UncertaintyKind::Response,
            optimize_hyperparameters: true,
            optimize_noise: true,
            optimizer_starts: 5,
            maximum_search_iterations: 100,
            search_step_tolerance: 1e-3,
            length_scale_bounds: ((-8.0_f64).exp(), 8.0_f64.exp()),
            noise_bounds: ((-25.0_f64).exp(), 1.0),
            fit_failure_action: FitFailureAction::Fallback,
            retain_history: false,
        }
    }
}

/// Evidence from covariance fitting. Recovery does not establish predictive accuracy.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianProcessFitDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub used_fallback: bool,
    pub primary_failure: Option<String>,
    pub primary_search_termination: Option<HyperparameterTermination>,
    pub primary_likelihood_evaluations: Option<usize>,
    pub search_termination: HyperparameterTermination,
    pub likelihood_evaluations: usize,
    pub negative_log_marginal_likelihood: f64,
    pub hyperparameters_at_bounds: bool,
    pub objective_history: Option<Vec<f64>>,
    pub covariance_optimizer: Option<GaussianCovarianceOptimizerDiagnostics>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
struct GaussianFit {
    options: GaussianProcessOptions,
    callbacks: GaussianCallbacks,
    provenance: GaussianProcessProvenance,
    scaled_samples: Array2<f64>,
    x_mean: Array1<f64>,
    x_scale: Array1<f64>,
    y_mean: Array1<f64>,
    y_scale: Array1<f64>,
    beta: DMatrix<f64>,
    alpha: DMatrix<f64>,
    factor: Cholesky<f64, Dyn>,
    length_scales: Array1<f64>,
    noise: f64,
}

/// Multi-output Gaussian-process response model with a shared fitted covariance.
/// Marginal uncertainty excludes uncertainty in the fitted trend and hyperparameters.
/// Fitting stores quadratic-size covariance arrays and takes cubic time per likelihood calculation.
#[derive(Debug, Clone, Default)]
pub struct GaussianProcessSurrogate {
    pub options: GaussianProcessOptions,
    callbacks: GaussianCallbacks,
    data: Option<TrainingData>,
    fitted: Option<GaussianFit>,
    pub diagnostics: Option<GaussianProcessFitDiagnostics>,
}

impl GaussianProcessSurrogate {
    /// Select a named mutable native covariance optimizer for the next fit. Built-in pattern search remains the default.
    /// The provider receives enabled logarithmic coordinates, bounds, starts, and controlled likelihood access.
    /// Cloning shares its captured state. Code and state are not serialized, and callback side effects cannot roll back.
    /// Callback errors propagate unchanged. Reported nonconvergence follows the configured fit-failure policy.
    pub fn with_covariance_optimizer(
        mut self,
        name: impl Into<String>,
        optimizer: impl GaussianCovarianceOptimizer + 'static,
    ) -> Result<Self> {
        let name = name.into();
        validate_callback_name(&name)?;
        self.callbacks.optimizer = Some((name, Rc::new(RefCell::new(optimizer))));
        Ok(self)
    }

    /// Restore native multistart pattern search for the next fit. Keep the last successful fitted process unchanged.
    pub fn use_builtin_covariance_optimizer(mut self) -> Self {
        self.callbacks.optimizer = None;
        self
    }

    /// Set a named native covariance for the next fit. Existing fitted predictions keep their previous callback.
    /// Callbacks use shared ownership without thread-safety requirements. Cloning shares captured state; side effects cannot roll back.
    /// Use deterministic callbacks. An empty name is invalid. Numerical options retain their built-in meanings.
    pub fn with_covariance(
        mut self,
        name: impl Into<String>,
        callback: impl GaussianCovariance + 'static,
    ) -> Result<Self> {
        let name = name.into();
        validate_callback_name(&name)?;
        self.callbacks.covariance = Some((name, Rc::new(callback)));
        Ok(self)
    }

    /// Set a named native trend for the next fit. Coefficients use ordinary least squares on accepted rows.
    /// A failed fit preserves the previous fitted data, diagnostics, coefficients, and callback handles.
    /// Callback code and captured state are not serialized. External callback side effects cannot roll back.
    pub fn with_trend(
        mut self,
        name: impl Into<String>,
        callback: impl GaussianTrend + 'static,
    ) -> Result<Self> {
        let name = name.into();
        validate_callback_name(&name)?;
        self.callbacks.trend = Some((name, Rc::new(callback)));
        Ok(self)
    }

    /// Select the configured built-in covariance for the next fit. Keep the current fitted model intact.
    pub fn use_builtin_covariance(mut self) -> Self {
        self.callbacks.covariance = None;
        self
    }

    /// Select the configured built-in trend for the next fit. Keep the current fitted model intact.
    pub fn use_builtin_trend(mut self) -> Self {
        self.callbacks.trend = None;
        self
    }

    /// Describe the components selected for the next fit, including unavailable callback serialization.
    pub fn configured_provenance(&self) -> GaussianProcessProvenance {
        self.callbacks.provenance(&self.options)
    }

    /// Describe the last successful fit. Recovery can replace a custom covariance with the built-in fallback.
    pub fn fitted_provenance(&self) -> Option<&GaussianProcessProvenance> {
        self.fitted.as_ref().map(|fit| &fit.provenance)
    }

    /// Construct an unfitted Gaussian process. Validate all settings before numerical fitting.
    pub fn new(options: GaussianProcessOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return fitted length scales in fitted coordinate units, or `None` before fitting.
    pub fn fitted_length_scales(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|s| &s.length_scales)
    }

    /// Return fitted observation-noise variance in fitted response units, or `None` before fitting.
    pub fn fitted_noise(&self) -> Option<f64> {
        self.fitted.as_ref().map(|s| s.noise)
    }

    /// Predict finite query rows with the requested uncertainty convention.
    /// Response variance equals latent variance plus noise variance times the squared response scale.
    /// Negative variances beyond roundoff produce a numerical error instead of fabricated zero uncertainty.
    /// Built-in squared-exponential predictions can use bounded query blocks and a forward-solve norm.
    /// Custom components and numerically sensitive predictions retain the original scalar conditioning path.
    /// Batches below 16 queries also retain that path. This preserves arithmetic for scalar numerical derivatives.
    /// A covariance perturbation bound controls variance accuracy, including fits with zero responses.
    /// Checked ordinary coordinates use cached reciprocal scales. Other ranges and strided queries retain guarded direct distances.
    /// Overlapping uncertainty intervals for distinct query rows retain the original uncertainty order through scalar recomputation.
    pub fn predict_with_uncertainty(
        &self,
        samples: ArrayView2<'_, f64>,
        kind: UncertaintyKind,
    ) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.scaled_samples.ncols())?;
        let output_count = fit.y_scale.len();
        if samples.nrows() == 0 {
            return Prediction::new(
                Array2::zeros((0, output_count)),
                Some(Array2::zeros((0, output_count))),
                Some(kind),
            );
        }
        let queries = transform(samples, &fit.x_mean, &fit.x_scale)?;
        let h = checked_basis(queries.view(), &fit.options, &fit.callbacks)?;
        if h.ncols() != fit.beta.nrows() {
            return Err(DesignOptError::InvalidInput(
                "custom trend changed its fitted basis width".into(),
            ));
        }
        let mut means = array(&(dense(h.view()) * &fit.beta));
        if let Some(prediction) = gaussian_prediction::try_predict(
            fit,
            queries.view(),
            &means,
            kind,
            samples.as_slice().is_some(),
        ) {
            return Ok(prediction);
        }
        let mut deviations = Array2::zeros((samples.nrows(), output_count));
        // One query at a time bounds prediction temporaries by the training-row count.
        for i in 0..samples.nrows() {
            let query = queries.slice_axis(ndarray::Axis(0), ndarray::Slice::from(i..i + 1));
            let k = dense(
                checked_covariance(
                    fit.scaled_samples.view(),
                    query,
                    fit.length_scales.view(),
                    &fit.options,
                    &fit.callbacks,
                    false,
                )?
                .view(),
            );
            let prior = if fit.callbacks.covariance.is_some() {
                checked_covariance(
                    query,
                    query,
                    fit.length_scales.view(),
                    &fit.options,
                    &fit.callbacks,
                    true,
                )?[[0, 0]]
            } else {
                1.0
            };
            let correction = k.transpose() * &fit.alpha;
            let solved = fit.factor.solve(&k);
            let projection = k.dot(&solved);
            let variance = prior - projection;
            // Scale before adding large terms, so overflow cannot turn the error bound into infinity.
            let tolerance = (256.0 * f64::EPSILON) * prior.abs().max(projection.abs()).max(1.0);
            if !variance.is_finite() || variance < -tolerance {
                return Err(DesignOptError::Numerical(format!(
                    "Gaussian-process posterior variance is invalid: {variance}"
                )));
            }
            let variance = variance.max(0.0)
                + if kind == UncertaintyKind::Response {
                    fit.noise
                } else {
                    0.0
                };
            for output in 0..output_count {
                means[[i, output]] = (means[[i, output]] + correction[(0, output)])
                    * fit.y_scale[output]
                    + fit.y_mean[output];
                deviations[[i, output]] = variance.sqrt() * fit.y_scale[output];
            }
        }
        Prediction::new(means, Some(deviations), Some(kind))
    }
}

impl PredictionModel for GaussianProcessSurrogate {
    /// Select output columns, preserving repetitions. Empty selections validate inputs without invoking callbacks.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        columns: &[usize],
    ) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.scaled_samples.ncols())?;
        if columns.iter().any(|&j| j >= fit.y_scale.len()) {
            return Err(DesignOptError::InvalidInput(
                "prediction output index is out of range".into(),
            ));
        }
        if columns.is_empty() {
            return Prediction::new(
                Array2::zeros((samples.nrows(), 0)),
                Some(Array2::zeros((samples.nrows(), 0))),
                Some(fit.options.uncertainty_kind),
            );
        }
        self.predict(samples)?.select(columns)
    }
    /// Predict with the uncertainty convention retained by the last successful fit.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let kind = self
            .fitted
            .as_ref()
            .ok_or_else(unfitted)?
            .options
            .uncertainty_kind;
        self.predict_with_uncertainty(samples, kind)
    }

    /// Predict the underlying response function without independent observation noise.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.predict_with_uncertainty(samples, UncertaintyKind::Latent)
    }
}

impl TrainableModel for GaussianProcessSurrogate {
    /// Fit a fixed trend, then maximize the shared covariance's log marginal likelihood.
    /// Invalid settings never trigger fallback. Numerical fitting failures permit one explicit reduced fit.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        let start = Instant::now();
        validate_options(&self.options, samples.ncols())?;
        let data = TrainingData::from_arrays(samples, measures, None)?;
        let (x_mean, x_scale) = location_scale(data.samples.view(), self.options.standardize)?;
        let (y_mean, y_scale) = location_scale(data.measures.view(), self.options.standardize)?;
        let x = transform(data.samples.view(), &x_mean, &x_scale)?;
        let y = transform(data.measures.view(), &y_mean, &y_scale)?;
        let mut working_callbacks = self.callbacks.clone();
        let h = checked_basis(x.view(), &self.options, &working_callbacks)?;
        let beta = if h.ncols() == 0 {
            DMatrix::zeros(0, y.ncols())
        } else {
            least_squares(&dense(h.view()), &dense(y.view()), None)?.0
        };
        let residuals = dense(y.view()) - dense(h.view()) * &beta;
        let initial_scales = expand_scales(&self.options.length_scales, x.ncols());
        let mut working_options = self.options.clone();
        let mut work = CovarianceWork {
            evaluations: 0,
            termination: HyperparameterTermination::NumericalFailure,
            history: self.options.retain_history.then(Vec::new),
            optimizer: None,
            callback_error: false,
        };
        let primary = fit_covariance(
            &x,
            &residuals,
            &working_options,
            &working_callbacks,
            &initial_scales,
            &mut work,
        );
        let primary_termination = work.termination;
        let primary_evaluations = work.evaluations;
        let (fit, used_fallback, primary_failure) = match primary {
            Ok(result) => (result, false, None),
            Err(error)
                if self.options.fit_failure_action == FitFailureAction::Fallback
                    && matches!(error, DesignOptError::Numerical(_))
                    && !work.callback_error =>
            {
                working_options.kernel = GaussianKernel::SquaredExponential;
                working_options.optimize_hyperparameters = false;
                working_options.noise = self.options.noise.max(1e-8);
                working_callbacks.covariance = None;
                let reduced = fit_covariance(&x, &residuals, &working_options, &working_callbacks, &initial_scales, &mut work).map_err(|fallback| DesignOptError::Numerical(format!("primary Gaussian-process fit failed ({error}); fallback also failed ({fallback})")))?;
                (reduced, true, Some(error.to_string()))
            }
            Err(error) => return Err(error),
        };
        // The likelihood already solved this same factor and residual matrix.
        let alpha = fit.alpha;
        if !alpha.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "Gaussian-process solve is not finite".into(),
            ));
        }
        self.diagnostics = Some(GaussianProcessFitDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            used_fallback,
            primary_failure,
            primary_search_termination: used_fallback.then_some(primary_termination),
            primary_likelihood_evaluations: used_fallback.then_some(primary_evaluations),
            search_termination: fit.termination,
            likelihood_evaluations: work.evaluations,
            negative_log_marginal_likelihood: fit.objective,
            hyperparameters_at_bounds: fit.at_bounds,
            objective_history: work.history,
            covariance_optimizer: work.optimizer,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        });
        self.fitted = Some(GaussianFit {
            provenance: working_callbacks.provenance(&working_options),
            callbacks: working_callbacks,
            options: working_options,
            scaled_samples: x,
            x_mean,
            x_scale,
            y_mean,
            y_scale,
            beta,
            alpha,
            factor: fit.factor,
            length_scales: fit.scales,
            noise: fit.noise,
        });
        self.data = Some(data);
        Ok(())
    }
}

impl SurrogateModel for GaussianProcessSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

struct CovarianceFit {
    factor: Cholesky<f64, Dyn>,
    alpha: DMatrix<f64>,
    scales: Array1<f64>,
    noise: f64,
    objective: f64,
    termination: HyperparameterTermination,
    at_bounds: bool,
}

struct CovarianceWork {
    evaluations: usize,
    termination: HyperparameterTermination,
    history: Option<Vec<f64>>,
    optimizer: Option<GaussianCovarianceOptimizerDiagnostics>,
    callback_error: bool,
}

/// Validate model configuration separately from numerical fitting, so invalid settings cannot recover silently.
fn validate_options(options: &GaussianProcessOptions, dimensions: usize) -> Result<()> {
    let valid_bounds =
        |(lo, hi): (f64, f64)| lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi;
    if dimensions == 0
        || !(options.length_scales.is_empty()
            || options.length_scales.len() == 1
            || options.length_scales.len() == dimensions)
        || !options
            .length_scales
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
        || !options.noise.is_finite()
        || options.noise < 0.0
        || !options.rational_quadratic_alpha.is_finite()
        || options.rational_quadratic_alpha <= 0.0
        || !valid_bounds(options.length_scale_bounds)
        || !valid_bounds(options.noise_bounds)
        || options.optimizer_starts == 0
        || options.maximum_search_iterations == 0
        || !options.search_step_tolerance.is_finite()
        || options.search_step_tolerance <= 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "invalid Gaussian-process dimensions, scales, noise, search bounds, or search budget"
                .into(),
        ));
    }
    Ok(())
}

/// Expand one shared or default length scale to one positive value per coordinate.
fn expand_scales(values: &[f64], dimensions: usize) -> Array1<f64> {
    if values.is_empty() {
        Array1::ones(dimensions)
    } else if values.len() == 1 {
        Array1::from_elem(dimensions, values[0])
    } else {
        Array1::from_vec(values.to_vec())
    }
}

/// Calculate population means and standard deviations. Fixed columns use unit scale.
/// Reject nonfinite arithmetic rather than silently changing standardization.
pub(crate) fn location_scale(
    values: ArrayView2<'_, f64>,
    standardize: bool,
) -> Result<(Array1<f64>, Array1<f64>)> {
    if !standardize {
        return Ok((Array1::zeros(values.ncols()), Array1::ones(values.ncols())));
    }
    let mut mean = Array1::<f64>::zeros(values.ncols());
    let mut scale = Array1::<f64>::ones(values.ncols());
    for j in 0..values.ncols() {
        mean[j] = values
            .column(j)
            .iter()
            .map(|v| *v / values.nrows() as f64)
            .sum::<f64>();
        let norm = values
            .column(j)
            .iter()
            .fold(0.0_f64, |s, v| s.hypot(*v - mean[j]));
        let sigma = norm / (values.nrows() as f64).sqrt();
        if !mean[j].is_finite() || !sigma.is_finite() {
            return Err(DesignOptError::Numerical(
                "standardization exceeds finite numerical range".into(),
            ));
        }
        if sigma > 0.0 {
            scale[j] = sigma;
        }
    }
    Ok((mean, scale))
}

/// Standardize finite rows using supplied locations and positive scales. Reject arithmetic overflow.
pub(crate) fn transform(
    values: ArrayView2<'_, f64>,
    mean: &Array1<f64>,
    scale: &Array1<f64>,
) -> Result<Array2<f64>> {
    let result =
        Array2::from_shape_fn(values.dim(), |(i, j)| (values[[i, j]] - mean[j]) / scale[j]);
    if !result.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "coordinate standardization is not finite".into(),
        ));
    }
    Ok(result)
}

/// Require an informative callback label for provenance. Labels do not establish callback identity.
fn validate_callback_name(name: &str) -> Result<()> {
    if name.trim().is_empty() {
        return Err(DesignOptError::InvalidInput(
            "native callback name must not be empty".into(),
        ));
    }
    Ok(())
}

/// Evaluate the selected finite mean basis. Malformed callback output is a configuration error, not a recovery trigger.
fn checked_basis(
    x: ArrayView2<'_, f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
) -> Result<Array2<f64>> {
    let result = match &callbacks.trend {
        Some((_, callback)) => callback.basis(x)?,
        None => basis(x, options.basis)?,
    };
    if result.nrows() != x.nrows() || !result.iter().all(|value| value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "trend callback must return finite basis rows matching input rows".into(),
        ));
    }
    Ok(result)
}

/// Evaluate covariance in fitted coordinates, checking shape, finite entries, and self-covariance structure.
/// Symmetry and nonnegative diagonal are necessary but do not prove positive semidefiniteness.
fn checked_covariance(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    scales: ArrayView1<'_, f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    self_covariance: bool,
) -> Result<Array2<f64>> {
    let mut result = match &callbacks.covariance {
        Some((_, callback)) => callback.covariance(left, right, scales)?,
        None => Array2::from_shape_fn((left.nrows(), right.nrows()), |(i, j)| {
            kernel_value(
                options.kernel,
                left.row(i),
                right.row(j),
                scales,
                options.rational_quadratic_alpha,
            )
        }),
    };
    if result.dim() != (left.nrows(), right.nrows())
        || !result.iter().all(|value| value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "covariance callback must return a finite matrix with left rows by right rows".into(),
        ));
    }
    if self_covariance {
        for i in 0..result.nrows() {
            if result[[i, i]] < 0.0 {
                return Err(DesignOptError::InvalidInput(
                    "self covariance must have nonnegative diagonal".into(),
                ));
            }
            for j in 0..i {
                let left = result[[i, j]];
                let right = result[[j, i]];
                if (left - right).abs() > 1e-12 + 1e-10 * left.abs().max(right.abs()) {
                    return Err(DesignOptError::InvalidInput(
                        "self covariance must be symmetric".into(),
                    ));
                }
                // Remove accepted roundoff asymmetry before Cholesky uses a single triangular half.
                let average = 0.5 * left + 0.5 * right;
                result[[i, j]] = average;
                result[[j, i]] = average;
            }
        }
    }
    Ok(result)
}

/// Evaluate fixed mean functions in standardized coordinates.
fn basis(x: ArrayView2<'_, f64>, basis: GaussianBasis) -> Result<Array2<f64>> {
    match basis {
        GaussianBasis::Zero => Ok(Array2::zeros((x.nrows(), 0))),
        GaussianBasis::Constant => Ok(Array2::ones((x.nrows(), 1))),
        GaussianBasis::Linear => Ok(linear_features(x, true)),
        GaussianBasis::Quadratic => {
            polynomial_features(x, polynomial_exponents(x.ncols(), 2, 100_000)?.view())
        }
    }
}

/// Evaluate a stationary covariance using a stable Euclidean distance. Infinite distance gives zero covariance.
fn kernel_value(
    kernel: GaussianKernel,
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
    alpha: f64,
) -> f64 {
    let distance = a
        .iter()
        .zip(b.iter())
        .zip(scales.iter())
        .fold(0.0_f64, |norm, ((&x, &y), &s)| {
            norm.hypot(scaled_difference(x, y, s))
        });
    kernel_from_distance(kernel, a, b, scales, alpha, distance)
}

/// Evaluate the selected stationary kernel from its stable nonnegative scaled distance.
/// Finite aligned coordinates and positive scales support the rational-quadratic overflow recovery.
fn kernel_from_distance(
    kernel: GaussianKernel,
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
    alpha: f64,
    distance: f64,
) -> f64 {
    if !distance.is_finite() && kernel != GaussianKernel::RationalQuadratic {
        return 0.0;
    }
    match kernel {
        GaussianKernel::SquaredExponential => (-0.5 * distance * distance).exp(),
        GaussianKernel::Exponential => (-distance).exp(),
        GaussianKernel::Matern32 => {
            let r = 3.0_f64.sqrt() * distance;
            if r > 1e3 { 0.0 } else { (1.0 + r) * (-r).exp() }
        }
        GaussianKernel::Matern52 => {
            let r = 5.0_f64.sqrt() * distance;
            if r > 1e3 {
                0.0
            } else {
                (1.0 + r + r * r / 3.0) * (-r).exp()
            }
        }
        GaussianKernel::RationalQuadratic => {
            // ln(1 + r^2/(2 alpha)) remains representable when r^2 does not.
            let log_ratio = if distance == 0.0 {
                f64::NEG_INFINITY
            } else {
                let log_distance = if distance.is_finite() {
                    distance.ln()
                } else {
                    log_scaled_distance(a, b, scales)
                };
                2.0 * log_distance - std::f64::consts::LN_2 - alpha.ln()
            };
            let log_one_plus = if log_ratio > 40.0 {
                log_ratio
            } else {
                log_ratio.exp().ln_1p()
            };
            (-alpha * log_one_plus).exp()
        }
    }
}

/// Divide a coordinate difference by a positive scale without overflowing the subtraction first.
/// An overflowing subtraction requires opposite signs, so separately scaled operands cannot cancel infinities.
fn scaled_difference(left: f64, right: f64, scale: f64) -> f64 {
    let difference = left - right;
    if difference.is_finite() {
        difference / scale
    } else {
        left / scale - right / scale
    }
}

/// Return the logarithm of Euclidean scaled distance even when the distance exceeds the floating-point range.
/// Logarithmic summation preserves rational-quadratic kernels whose small alpha keeps far-field covariance appreciable.
fn log_scaled_distance(
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> f64 {
    let logarithms: Vec<f64> = left
        .iter()
        .zip(right.iter())
        .zip(scales.iter())
        .map(|((&a, &b), &scale)| {
            let difference = (a - b).abs();
            let log_difference = if difference.is_finite() {
                difference.ln()
            } else {
                let largest = a.abs().max(b.abs());
                let smallest = a.abs().min(b.abs());
                largest.ln() + (smallest / largest).ln_1p()
            };
            log_difference - scale.ln()
        })
        .collect();
    let maximum = logarithms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum == f64::NEG_INFINITY {
        return maximum;
    }
    maximum
        + 0.5
            * logarithms
                .iter()
                .map(|&value| (2.0 * (value - maximum)).exp())
                .sum::<f64>()
                .ln()
}

/// Factor covariance and evaluate the negative joint log marginal likelihood of all output residuals.
/// Return the factor, finite objective, and solved residual coefficients for the same finite training arrays.
/// Keep the coefficients to avoid repeating an identical solve after selecting the final candidate.
fn covariance_objective(
    x: &Array2<f64>,
    residuals: &DMatrix<f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    scales: &Array1<f64>,
    noise: f64,
) -> Result<(Cholesky<f64, Dyn>, f64, DMatrix<f64>)> {
    let mut covariance = if callbacks.covariance.is_none() {
        gaussian_training::builtin_covariance(x.view(), scales.view(), options)
    } else {
        dense(
            checked_covariance(x.view(), x.view(), scales.view(), options, callbacks, true)?.view(),
        )
    };
    for i in 0..covariance.nrows() {
        covariance[(i, i)] += noise;
    }
    let factor = Cholesky::new(covariance).ok_or_else(|| {
        DesignOptError::Numerical("covariance Cholesky factorization failed".into())
    })?;
    let alpha = factor.solve(residuals);
    let objective = 0.5 * residuals.dot(&alpha)
        + residuals.ncols() as f64
            * factor
                .l_dirty()
                .diagonal()
                .iter()
                .map(|v| v.ln())
                .sum::<f64>()
        + 0.5 * (residuals.nrows() * residuals.ncols()) as f64 * (2.0 * std::f64::consts::PI).ln();
    if !objective.is_finite() {
        return Err(DesignOptError::Numerical(
            "Gaussian-process marginal likelihood is not finite".into(),
        ));
    }
    Ok((factor, objective, alpha))
}

/// Minimize negative log marginal likelihood with deterministic multistart coordinate pattern search.
/// Each accepted move lowers the objective. Halving unsuccessful steps provides an explicit termination criterion.
fn fit_covariance(
    x: &Array2<f64>,
    residuals: &DMatrix<f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    initial: &Array1<f64>,
    work: &mut CovarianceWork,
) -> Result<CovarianceFit> {
    work.termination = HyperparameterTermination::NumericalFailure;
    if !options.optimize_hyperparameters {
        work.evaluations += 1;
        let (factor, objective, alpha) =
            covariance_objective(x, residuals, options, callbacks, initial, options.noise)?;
        work.termination = HyperparameterTermination::Fixed;
        if let Some(history) = &mut work.history {
            history.push(objective);
        }
        return Ok(CovarianceFit {
            factor,
            alpha,
            scales: initial.clone(),
            noise: options.noise,
            objective,
            termination: HyperparameterTermination::Fixed,
            at_bounds: false,
        });
    }
    if callbacks.optimizer.is_some() {
        return fit_covariance_with_provider(x, residuals, options, callbacks, initial, work);
    }
    let dimensions = x.ncols();
    let mut bounds = vec![
        (
            options.length_scale_bounds.0.ln(),
            options.length_scale_bounds.1.ln()
        );
        dimensions
    ];
    if options.optimize_noise {
        bounds.push((options.noise_bounds.0.ln(), options.noise_bounds.1.ln()));
    }
    let mut origin: Vec<f64> = initial.iter().map(|v| v.ln()).collect();
    if options.optimize_noise {
        origin.push(options.noise.max(options.noise_bounds.0).ln());
    }
    for (p, &(lo, hi)) in origin.iter_mut().zip(&bounds) {
        *p = p.clamp(lo, hi);
    }
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut converged = false;
    for start in 0..options.optimizer_starts {
        let mut point = origin.clone();
        if start > 0 {
            // Alternate shorter and longer correlation scales around the configured start.
            let offset = if start % 2 == 1 { -1.0 } else { 1.0 } * start.div_ceil(2) as f64;
            for (j, p) in point.iter_mut().enumerate() {
                *p = (*p + offset).clamp(bounds[j].0, bounds[j].1);
            }
        }
        let evaluate = |point: &[f64]| -> Result<f64> {
            let scales = Array1::from_iter(point[..dimensions].iter().map(|v| v.exp()));
            let noise = if options.optimize_noise {
                point[dimensions].exp()
            } else {
                options.noise
            };
            match covariance_objective(x, residuals, options, callbacks, &scales, noise) {
                Ok((_, objective, _)) => Ok(objective),
                Err(DesignOptError::Numerical(_)) => Ok(f64::INFINITY),
                Err(error) => Err(error),
            }
        };
        work.evaluations += 1;
        let mut value = evaluate(&point)?;
        let mut step = 1.0;
        let mut this_converged = false;
        for _ in 0..options.maximum_search_iterations {
            let mut improved = false;
            for j in 0..point.len() {
                let base = point[j];
                let mut selected = base;
                for sign in [-1.0, 1.0] {
                    point[j] = (base + sign * step).clamp(bounds[j].0, bounds[j].1);
                    if point[j] == base {
                        continue;
                    }
                    work.evaluations += 1;
                    let candidate = evaluate(&point)?;
                    if candidate < value {
                        value = candidate;
                        selected = point[j];
                        improved = true;
                    }
                }
                point[j] = selected;
            }
            if let Some(h) = &mut work.history
                && value.is_finite()
            {
                h.push(value);
            }
            if !improved {
                step *= 0.5;
            }
            if step <= options.search_step_tolerance {
                this_converged = true;
                break;
            }
        }
        if value.is_finite() && best.as_ref().is_none_or(|(_, v)| value < *v) {
            best = Some((point, value));
            converged = this_converged;
        }
    }
    let (parameters, objective) = best.ok_or_else(|| {
        DesignOptError::Numerical(
            "all Gaussian-process search candidates failed numerically".into(),
        )
    })?;
    if !converged {
        work.termination = HyperparameterTermination::IterationLimit;
        return Err(DesignOptError::Numerical(format!(
            "Gaussian-process hyperparameter search reached its iteration limit after {} likelihood evaluations",
            work.evaluations
        )));
    }
    let scales = Array1::from_iter(parameters[..dimensions].iter().map(|v| v.exp()));
    let noise = if options.optimize_noise {
        parameters[dimensions].exp()
    } else {
        options.noise
    };
    let at_bounds = parameters
        .iter()
        .zip(&bounds)
        .any(|(&p, &(lo, hi))| (p - lo).abs() < 1e-8 || (p - hi).abs() < 1e-8);
    work.evaluations += 1;
    let (factor, _, alpha) =
        covariance_objective(x, residuals, options, callbacks, &scales, noise)?;
    work.termination = HyperparameterTermination::StepTolerance;
    Ok(CovarianceFit {
        factor,
        alpha,
        scales,
        noise,
        objective,
        termination: HyperparameterTermination::StepTolerance,
        at_bounds,
    })
}

/// Invoke the native provider at every configured start and compare independently validated likelihood candidates.
/// Callback errors propagate without fallback. Reported nonconvergence and rejected numerical candidates remain distinct evidence.
fn fit_covariance_with_provider(
    x: &Array2<f64>,
    residuals: &DMatrix<f64>,
    options: &GaussianProcessOptions,
    callbacks: &GaussianCallbacks,
    initial: &Array1<f64>,
    work: &mut CovarianceWork,
) -> Result<CovarianceFit> {
    let (name, provider) = callbacks.optimizer.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("covariance optimizer provider missing".into())
    })?;
    let dimensions = x.ncols();
    let mut coordinates: Vec<GaussianLogParameter> = (0..dimensions)
        .map(|coordinate| GaussianLogParameter::LengthScale { coordinate })
        .collect();
    let mut bounds = vec![
        (
            options.length_scale_bounds.0.ln(),
            options.length_scale_bounds.1.ln()
        );
        dimensions
    ];
    let mut origin: Vec<f64> = initial.iter().map(|value| value.ln()).collect();
    if options.optimize_noise {
        coordinates.push(GaussianLogParameter::NoiseVariance);
        bounds.push((options.noise_bounds.0.ln(), options.noise_bounds.1.ln()));
        origin.push(options.noise.max(options.noise_bounds.0).ln());
    }
    for (value, &(lower, upper)) in origin.iter_mut().zip(&bounds) {
        *value = value.clamp(lower, upper);
    }
    let mut evidence = GaussianCovarianceOptimizerDiagnostics {
        name: name.clone(),
        coordinates: coordinates.clone(),
        log_bounds: bounds.clone(),
        trials: Vec::with_capacity(options.optimizer_starts),
        accepted_start: None,
        actual_optimizer_calls: 0,
        actual_objective_calls: 0,
        validated_candidates: 0,
    };
    let mut best: Option<CovarianceFit> = None;
    let mut numerical_rejection = false;
    for start_index in 0..options.optimizer_starts {
        let mut point = origin.clone();
        if start_index > 0 {
            // Preserve the existing native start policy, including any enabled noise coordinate.
            let offset =
                if start_index % 2 == 1 { -1.0 } else { 1.0 } * start_index.div_ceil(2) as f64;
            for (j, value) in point.iter_mut().enumerate() {
                *value = (*value + offset).clamp(bounds[j].0, bounds[j].1);
            }
        }
        let point = Array1::from_vec(point);
        let mut calls = 0_usize;
        let solution = {
            let mut objective = |parameters: ArrayView1<'_, f64>| -> Result<f64> {
                calls = calls.checked_add(1).ok_or_else(|| {
                    DesignOptError::Numerical("optimizer objective-call count overflow".into())
                })?;
                validate_log_parameters(parameters, &bounds)?;
                work.evaluations = work.evaluations.checked_add(1).ok_or_else(|| {
                    DesignOptError::Numerical("likelihood evaluation count overflow".into())
                })?;
                let evaluated = decode_log_parameters(parameters, dimensions, options).and_then(
                    |(scales, noise)| {
                        covariance_objective(x, residuals, options, callbacks, &scales, noise)
                    },
                );
                match evaluated {
                    Ok((_, value, _)) => {
                        if let Some(history) = &mut work.history {
                            history.push(value);
                        }
                        Ok(value)
                    }
                    Err(DesignOptError::Numerical(_)) => Ok(f64::INFINITY),
                    Err(error) => Err(error),
                }
            };
            let mut problem = GaussianCovarianceProblem {
                objective: &mut objective,
                initial: point.view(),
                log_bounds: &bounds,
                coordinates: &coordinates,
                start_index,
                start_count: options.optimizer_starts,
                maximum_iterations: options.maximum_search_iterations,
                step_tolerance: options.search_step_tolerance,
            };
            let mut optimizer = provider.try_borrow_mut().map_err(|_| {
                DesignOptError::InvalidInput(
                    "covariance optimizer is already borrowed by another fit".into(),
                )
            })?;
            optimizer.optimize(&mut problem)
        };
        evidence.actual_optimizer_calls += 1;
        evidence.actual_objective_calls = evidence
            .actual_objective_calls
            .checked_add(calls)
            .ok_or_else(|| {
                DesignOptError::Numerical("optimizer objective-call count overflow".into())
            })?;
        let solution = match solution {
            Ok(solution) => solution,
            Err(error) => {
                work.callback_error = true;
                work.optimizer = Some(evidence);
                return Err(error);
            }
        };
        if solution
            .reported_objective
            .is_some_and(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "covariance optimizer reported a nonfinite objective".into(),
            ));
        }
        if let Some(parameters) = &solution.log_parameters {
            validate_log_parameters(parameters.view(), &bounds)?;
        }
        let mut recomputed_objective = None;
        let mut rejected = None;
        if solution.status == GaussianOptimizerStatus::Converged {
            let parameters = solution.log_parameters.as_ref().ok_or_else(|| {
                DesignOptError::InvalidInput(
                    "a converged covariance optimizer must return logarithmic parameters".into(),
                )
            })?;
            evidence.validated_candidates += 1;
            work.evaluations = work.evaluations.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("likelihood evaluation count overflow".into())
            })?;
            let candidate = decode_log_parameters(parameters.view(), dimensions, options).and_then(
                |(scales, noise)| {
                    covariance_objective(x, residuals, options, callbacks, &scales, noise)
                        .map(|(factor, objective, alpha)| (scales, noise, factor, objective, alpha))
                },
            );
            match candidate {
                Ok((scales, noise, factor, objective, alpha)) => {
                    recomputed_objective = Some(objective);
                    if let Some(history) = &mut work.history {
                        history.push(objective);
                    }
                    if best.as_ref().is_none_or(|fit| objective < fit.objective) {
                        let at_bounds =
                            parameters
                                .iter()
                                .zip(&bounds)
                                .any(|(&value, &(lower, upper))| {
                                    (value - lower).abs() < 1e-8 || (value - upper).abs() < 1e-8
                                });
                        best = Some(CovarianceFit {
                            factor,
                            alpha,
                            scales,
                            noise,
                            objective,
                            termination: HyperparameterTermination::OptimizerConverged,
                            at_bounds,
                        });
                        evidence.accepted_start = Some(start_index);
                    }
                }
                Err(DesignOptError::Numerical(message)) => {
                    numerical_rejection = true;
                    rejected = Some(message);
                }
                Err(error) => return Err(error),
            }
        }
        evidence.trials.push(GaussianCovarianceOptimizerTrial {
            start_index,
            initial_log_parameters: point,
            solution,
            actual_objective_calls: calls,
            recomputed_objective,
            numerical_rejection: rejected,
        });
    }
    work.optimizer = Some(evidence);
    if let Some(best) = best {
        work.termination = HyperparameterTermination::OptimizerConverged;
        Ok(best)
    } else {
        work.termination = if numerical_rejection {
            HyperparameterTermination::NumericalFailure
        } else {
            HyperparameterTermination::OptimizerNonconvergence
        };
        Err(DesignOptError::Numerical(if numerical_rejection {
            "all converged covariance optimizer candidates failed numerical likelihood validation"
                .into()
        } else {
            "covariance optimizer did not converge from any configured start".into()
        }))
    }
}

/// Require one finite logarithmic value per enabled coordinate, inside its inclusive bounds.
fn validate_log_parameters(parameters: ArrayView1<'_, f64>, bounds: &[(f64, f64)]) -> Result<()> {
    if parameters.len() != bounds.len()
        || parameters
            .iter()
            .zip(bounds)
            .any(|(&value, &(lower, upper))| !value.is_finite() || value < lower || value > upper)
    {
        return Err(DesignOptError::InvalidInput("covariance optimizer parameters must be finite, bounded, and match enabled coordinates".into()));
    }
    Ok(())
}

/// Expand checked natural logarithms into positive coordinate scales and optional noise variance.
/// Reject exponential overflow or underflow rather than accepting a zero scale or nonfinite covariance setting.
fn decode_log_parameters(
    parameters: ArrayView1<'_, f64>,
    dimensions: usize,
    options: &GaussianProcessOptions,
) -> Result<(Array1<f64>, f64)> {
    let scales = Array1::from_iter(parameters.iter().take(dimensions).map(|value| value.exp()));
    let noise = if options.optimize_noise {
        parameters[dimensions].exp()
    } else {
        options.noise
    };
    if !scales.iter().all(|value| value.is_finite() && *value > 0.0)
        || !noise.is_finite()
        || noise < 0.0
        || (options.optimize_noise && noise == 0.0)
    {
        return Err(DesignOptError::Numerical(
            "logarithmic covariance parameters exceed the positive finite numerical range".into(),
        ));
    }
    Ok((scales, noise))
}
