//! Gaussian-process conditioning with explicit observation-noise and recovery evidence.
//!
//! Each output selects its family and profiles its trend against every covariance candidate.
//! Signal and noise deviations use original response units. Only design columns are standardized.

use crate::linalg::{array, dense, least_squares};
use crate::protocol::{appended_raw_rows, unfitted, validate_query};
use crate::regression::linear_features;
use crate::{
    GaussianCovarianceOptimizer, GaussianCovarianceOptimizerDiagnostics,
    GaussianCovarianceOptimizerTrial, GaussianCovarianceProblem, GaussianLogLikelihood,
    GaussianLogParameter, GaussianOptimizerProvenance, GaussianOptimizerStatus, Prediction,
    PredictionModel, SurrogateModel, TrainableModel, TrainingData, UncertaintyKind, ValidationPlan,
    ValidationSplit,
};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, Dyn, linalg::Cholesky};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::ops::Range;
use std::time::Instant;
use std::{cell::RefCell, rc::Rc};

#[path = "gaussian_training.rs"]
mod gaussian_training;

#[path = "gaussian_fitting.rs"]
mod gaussian_fitting;

/// Tiled Cholesky factorization with the bits of `nalgebra::linalg::Cholesky::new`. Kernel ridge uses it too.
#[path = "gaussian_cholesky.rs"]
pub(crate) mod gaussian_cholesky;

/// Native covariance callback in fitted coordinates. Return a finite `left.rows Ã— right.rows` matrix.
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
/// Covariance-weighted least squares profiles the basis coefficients for each covariance candidate. Their uncertainty is excluded.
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
#[serde(rename_all = "kebab-case")]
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

/// One kernel family of the family search: a built-in kernel or a named covariance callback.
///
/// A list of candidates set with [`GaussianProcessSurrogate::with_kernel_candidates`] forms the kernel axis of the
/// search. Each output scores every kernel and basis pair and keeps its own winner, also a callback.
/// The search identifies a callback by its name, so the names of one list must be unique.
#[derive(Clone)]
pub enum GaussianKernelCandidate {
    /// A built-in kernel. Its hyperparameter settings follow the options.
    Builtin(GaussianKernel),
    /// A named covariance in fitting coordinates. The callback owns its signal scale, so the fit has no signal
    /// deviation and no rational-quadratic shape for it.
    Callback {
        /// Nonempty name that identifies the callback in scores, diagnostics, and provenance.
        name: String,
        /// The covariance callback (see [`GaussianCovariance`]). Clones share it and its captured state.
        covariance: Rc<dyn GaussianCovariance>,
    },
}

impl GaussianKernelCandidate {
    /// Construct a named covariance callback candidate. The surrogate builder validates the name.
    pub fn callback(
        name: impl Into<String>,
        covariance: impl GaussianCovariance + 'static,
    ) -> Self {
        Self::Callback {
            name: name.into(),
            covariance: Rc::new(covariance),
        }
    }

    /// Return the provenance of this candidate: the built-in kernel, or the callback name.
    fn provenance(&self) -> GaussianComponentProvenance {
        match self {
            Self::Builtin(kernel) => GaussianComponentProvenance::BuiltinCovariance(*kernel),
            Self::Callback { name, .. } => {
                GaussianComponentProvenance::NativeCallback { name: name.clone() }
            }
        }
    }

    /// Return the callback name, or `None` for a built-in kernel.
    fn callback_name(&self) -> Option<&str> {
        match self {
            Self::Builtin(_) => None,
            Self::Callback { name, .. } => Some(name),
        }
    }
}

impl std::fmt::Debug for GaussianKernelCandidate {
    /// Print the variant and the kernel or callback name. Callback code cannot be printed.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Builtin(kernel) => formatter.debug_tuple("Builtin").field(kernel).finish(),
            Self::Callback { name, .. } => formatter
                .debug_struct("Callback")
                .field("name", name)
                .finish_non_exhaustive(),
        }
    }
}

/// One mean-basis family of the family search: a built-in basis or a named trend callback.
///
/// A list of candidates set with [`GaussianProcessSurrogate::with_basis_candidates`] forms the basis axis of the
/// search. The search identifies a callback by its name, so the names of one list must be unique.
#[derive(Clone)]
pub enum GaussianBasisCandidate {
    /// A built-in mean basis.
    Builtin(GaussianBasis),
    /// A named mean basis in fitting coordinates.
    Callback {
        /// Nonempty name that identifies the callback in scores, diagnostics, and provenance.
        name: String,
        /// The trend callback (see [`GaussianTrend`]). Clones share it and its captured state.
        trend: Rc<dyn GaussianTrend>,
    },
}

impl GaussianBasisCandidate {
    /// Construct a named trend callback candidate. The surrogate builder validates the name.
    pub fn callback(name: impl Into<String>, trend: impl GaussianTrend + 'static) -> Self {
        Self::Callback {
            name: name.into(),
            trend: Rc::new(trend),
        }
    }

    /// Return the provenance of this candidate: the built-in basis, or the callback name.
    fn provenance(&self) -> GaussianComponentProvenance {
        match self {
            Self::Builtin(basis) => GaussianComponentProvenance::BuiltinTrend(*basis),
            Self::Callback { name, .. } => {
                GaussianComponentProvenance::NativeCallback { name: name.clone() }
            }
        }
    }

    /// Return the callback name, or `None` for a built-in basis.
    fn callback_name(&self) -> Option<&str> {
        match self {
            Self::Builtin(_) => None,
            Self::Callback { name, .. } => Some(name),
        }
    }
}

impl std::fmt::Debug for GaussianBasisCandidate {
    /// Print the variant and the basis or callback name. Callback code cannot be printed.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Builtin(basis) => formatter.debug_tuple("Builtin").field(basis).finish(),
            Self::Callback { name, .. } => formatter
                .debug_struct("Callback")
                .field("name", name)
                .finish_non_exhaustive(),
        }
    }
}

/// One kernel candidate and one basis candidate: the family of one output fit.
#[derive(Debug, Clone)]
struct CandidatePair {
    kernel: GaussianKernelCandidate,
    basis: GaussianBasisCandidate,
}

impl CandidatePair {
    /// Return the options of a fit of this pair, with the family search disabled.
    /// A built-in candidate sets `kernel` or `basis`. A callback candidate keeps the configured value,
    /// which its fit does not read.
    fn options(&self, options: &GaussianProcessOptions) -> GaussianProcessOptions {
        let mut result = options.clone();
        if let GaussianKernelCandidate::Builtin(kernel) = self.kernel {
            result.kernel = kernel;
        }
        if let GaussianBasisCandidate::Builtin(basis) = self.basis {
            result.basis = basis;
        }
        result.kernel_candidates = None;
        result.basis_candidates = None;
        result
    }

    /// Return the callbacks of a fit of this pair: the covariance and trend callbacks of its candidates, or none
    /// for built-in candidates. The optimizer and the selection loss of `callbacks` stay. No candidate list stays.
    fn callbacks(&self, callbacks: &GaussianCallbacks) -> GaussianCallbacks {
        GaussianCallbacks {
            covariance: match &self.kernel {
                GaussianKernelCandidate::Builtin(_) => None,
                GaussianKernelCandidate::Callback { name, covariance } => {
                    Some((name.clone(), Rc::clone(covariance)))
                }
            },
            trend: match &self.basis {
                GaussianBasisCandidate::Builtin(_) => None,
                GaussianBasisCandidate::Callback { name, trend } => {
                    Some((name.clone(), Rc::clone(trend)))
                }
            },
            kernel_candidates: None,
            basis_candidates: None,
            optimizer: callbacks.optimizer.clone(),
            selection_loss: callbacks.selection_loss.clone(),
        }
    }

    /// Return true when both pairs have the same variants and the same built-in families or callback names.
    /// Callback handles have no comparable identity, so a name identifies a callback.
    fn same_family(&self, other: &CandidatePair) -> bool {
        self.kernel.provenance() == other.kernel.provenance()
            && self.basis.provenance() == other.basis.provenance()
    }
}

#[derive(Clone, Default)]
struct GaussianCallbacks {
    /// Fixed covariance of every output (`with_covariance`). Never set together with `kernel_candidates`.
    /// In the callbacks of one fit, the covariance callback of that fit, or `None` for a built-in kernel.
    covariance: Option<(String, Rc<dyn GaussianCovariance>)>,
    /// Fixed trend of every output (`with_trend`). Never set together with `basis_candidates`.
    trend: Option<(String, Rc<dyn GaussianTrend>)>,
    /// Kernel axis of the family search (`with_kernel_candidates`). `None` uses the options. Always `None` in the
    /// callbacks of one fit.
    kernel_candidates: Option<Vec<GaussianKernelCandidate>>,
    /// Basis axis of the family search (`with_basis_candidates`). `None` uses the options.
    basis_candidates: Option<Vec<GaussianBasisCandidate>>,
    optimizer: Option<(String, Rc<RefCell<dyn GaussianCovarianceOptimizer>>)>,
    selection_loss: Option<(
        String,
        Rc<RefCell<crate::validation::ModelSelectionLoss<'static>>>,
    )>,
}

impl std::fmt::Debug for GaussianCallbacks {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaussianCallbacks")
            .field("covariance", &self.covariance.as_ref().map(|c| &c.0))
            .field("trend", &self.trend.as_ref().map(|c| &c.0))
            .field("kernel_candidates", &self.kernel_candidates)
            .field("basis_candidates", &self.basis_candidates)
            .field("optimizer", &self.optimizer.as_ref().map(|c| &c.0))
            .field(
                "selection_loss",
                &self.selection_loss.as_ref().map(|c| &c.0),
            )
            .finish()
    }
}

impl GaussianCallbacks {
    /// Return true when a fit calls no callback of the caller: no custom covariance, trend, or optimizer,
    /// and no callback candidate.
    /// A selection loss does not count, because the family search calls it on the calling thread.
    /// Such a fit uses only built-in components, so it gives the same result with the default callbacks
    /// on any thread. The callback handles use `Rc` and cannot cross threads; a worker builds its own default.
    fn fits_natively(&self) -> bool {
        self.covariance.is_none()
            && self.trend.is_none()
            && self.optimizer.is_none()
            && !self.has_callback_candidate()
    }

    /// Return true when a kernel or basis candidate list holds a callback.
    fn has_callback_candidate(&self) -> bool {
        self.kernel_candidates
            .iter()
            .flatten()
            .any(|candidate| candidate.callback_name().is_some())
            || self
                .basis_candidates
                .iter()
                .flatten()
                .any(|candidate| candidate.callback_name().is_some())
    }

    /// Return the kernel axis of the family search, in search order.
    /// A fixed covariance gives one callback entry. Otherwise a candidate list of the surrogate replaces the options.
    /// Without either, the options give `kernel_candidates`, or `kernel` alone when it is `None`.
    fn kernel_axis(&self, options: &GaussianProcessOptions) -> Vec<GaussianKernelCandidate> {
        if let Some((name, covariance)) = &self.covariance {
            vec![GaussianKernelCandidate::Callback {
                name: name.clone(),
                covariance: Rc::clone(covariance),
            }]
        } else if let Some(candidates) = &self.kernel_candidates {
            candidates.clone()
        } else {
            options
                .kernel_candidates
                .as_ref()
                .map_or_else(|| vec![options.kernel], Vec::clone)
                .into_iter()
                .map(GaussianKernelCandidate::Builtin)
                .collect()
        }
    }

    /// Return the basis axis of the family search, in search order, by the rule of `kernel_axis`.
    fn basis_axis(&self, options: &GaussianProcessOptions) -> Vec<GaussianBasisCandidate> {
        if let Some((name, trend)) = &self.trend {
            vec![GaussianBasisCandidate::Callback {
                name: name.clone(),
                trend: Rc::clone(trend),
            }]
        } else if let Some(candidates) = &self.basis_candidates {
            candidates.clone()
        } else {
            options
                .basis_candidates
                .as_ref()
                .map_or_else(|| vec![options.basis], Vec::clone)
                .into_iter()
                .map(GaussianBasisCandidate::Builtin)
                .collect()
        }
    }

    /// Describe the components of these callbacks and options.
    /// A fixed callback reports its name. A candidate list of the surrogate reports its first candidate.
    /// Otherwise the built-in `kernel` and `basis` of the options are reported.
    /// The callbacks are serializable only without any callback, callback candidate, optimizer, or selection loss.
    fn provenance(&self, options: &GaussianProcessOptions) -> GaussianProcessProvenance {
        let first_kernel = self
            .kernel_candidates
            .as_ref()
            .and_then(|list| list.first());
        let first_basis = self.basis_candidates.as_ref().and_then(|list| list.first());
        GaussianProcessProvenance {
            covariance: match (&self.covariance, first_kernel) {
                (Some(callback), _) => GaussianComponentProvenance::NativeCallback {
                    name: callback.0.clone(),
                },
                (None, Some(candidate)) => candidate.provenance(),
                (None, None) => GaussianComponentProvenance::BuiltinCovariance(options.kernel),
            },
            trend: match (&self.trend, first_basis) {
                (Some(callback), _) => GaussianComponentProvenance::NativeCallback {
                    name: callback.0.clone(),
                },
                (None, Some(candidate)) => candidate.provenance(),
                (None, None) => GaussianComponentProvenance::BuiltinTrend(options.basis),
            },
            covariance_optimizer: if !options.optimize_hyperparameters {
                GaussianOptimizerProvenance::Fixed
            } else {
                self.optimizer.as_ref().map_or(
                    GaussianOptimizerProvenance::NativeBfgs,
                    |callback| GaussianOptimizerProvenance::NativeCallback {
                        name: callback.0.clone(),
                    },
                )
            },
            callbacks_serializable: self.covariance.is_none()
                && self.trend.is_none()
                && !self.has_callback_candidate()
                && self.optimizer.is_none()
                && self.selection_loss.is_none(),
        }
    }
}

/// Reject an empty candidate list, an empty callback name, and a repeated callback name.
/// Input: the callback name of each candidate (`None` for a built-in entry) and the axis name for the messages.
/// Errors: `InvalidInput`. Built-in entries may repeat, as in `GaussianProcessOptions::kernel_candidates`.
fn validate_candidate_names<'a>(
    names: impl ExactSizeIterator<Item = Option<&'a str>>,
    axis: &str,
) -> Result<()> {
    if names.len() == 0 {
        return Err(DesignOptError::InvalidInput(format!(
            "{axis} candidates must not be empty"
        )));
    }
    let mut seen: Vec<&str> = Vec::new();
    for name in names.flatten() {
        validate_callback_name(name)?;
        if seen.contains(&name) {
            return Err(DesignOptError::InvalidInput(format!(
                "{axis} candidate callback names must be unique"
            )));
        }
        seen.push(name);
    }
    Ok(())
}

/// Unit-variance stationary Gaussian-process covariance families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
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

/// Mean basis functions. Covariance-weighted minimum-norm least squares fits their coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianBasis {
    Zero,
    Constant,
    Linear,
    /// Pure quadratic `[1, x, x^2]`, without cross products.
    Quadratic,
}

/// Recovery policy after a numerical failure or continuous-optimizer nonconvergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitFailureAction {
    Error,
    Fallback,
}

/// Continuous-fit completion. Convergence does not certify a global optimum or prediction accuracy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HyperparameterTermination {
    Fixed,
    StepTolerance,
    IterationLimit,
    NumericalFailure,
    OptimizerConverged,
    OptimizerNonconvergence,
}

/// Recognized primary-fit failures. Input errors and optimizer callback errors never become recovery evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianFitFailureKind {
    Numerical,
    Convergence,
}

/// Complete nonrecursive recovery settings. Unset deviations and lengths use this output's data.
/// Recovery uses the primary standardization, uncertainty convention, optimizer, and numerical controls.
#[derive(Debug, Clone)]
pub struct GaussianFallbackOptions {
    pub kernel: GaussianKernel,
    pub basis: GaussianBasis,
    pub length_scales: Vec<f64>,
    pub signal_standard_deviation: Option<f64>,
    pub noise_standard_deviation: Option<f64>,
    pub noise_standard_deviation_lower_bound: Option<f64>,
    pub rational_quadratic_alpha: f64,
    pub optimize_hyperparameters: bool,
    pub optimize_length_scales: bool,
    pub optimize_signal: bool,
    pub optimize_noise: bool,
    pub optimize_shape: bool,
    pub optimizer_starts: usize,
}

impl Default for GaussianFallbackOptions {
    /// Retry a squared-exponential constant-trend fit from data-based settings and one optimizer start.
    fn default() -> Self {
        Self {
            kernel: GaussianKernel::SquaredExponential,
            basis: GaussianBasis::Constant,
            length_scales: Vec::new(),
            signal_standard_deviation: None,
            noise_standard_deviation: None,
            noise_standard_deviation_lower_bound: None,
            rational_quadratic_alpha: 1.0,
            optimize_hyperparameters: true,
            optimize_length_scales: true,
            optimize_signal: true,
            optimize_noise: true,
            optimize_shape: true,
            optimizer_starts: 1,
        }
    }
}

/// How an append update (`SurrogateModel::update`) reuses the previous fit. The default repeats the complete fit.
///
/// The default refits every update as a new fit: each output searches its kernel and trend family again,
/// and each hyperparameter search starts from data-based values. The two fields make an update cheaper.
/// Tradeoff: both reduce search thoroughness. A reused family can become stale as the data grow, and a
/// warm start can stay in the local optimum of the previous data. Fit counts and scores change in such updates.
/// The trend coefficients and the covariance factor are always computed again, because the standardization
/// of the design columns uses all rows and changes every covariance entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GaussianRefitPolicy {
    /// Positive update interval of the complete family search. Default: 1, a search in every update.
    /// With `k > 1`, only every `k`-th append update after a fit searches again. The other updates keep each
    /// output's previously selected kernel and trend and fit it once, instead of `kernels * bases * folds + 1` times.
    /// A kept kernel or trend can be a callback candidate; the update calls that callback again, also when other
    /// callbacks or candidate lists were set after the fit.
    pub family_search_interval: usize,
    /// Start the hyperparameter search of an output at its previous fitted values. Default: `false`.
    /// It applies when the output keeps the family of its previous fit and that fit used no fallback.
    /// The family is the same when the kernel and the basis have the same variant and the same built-in family
    /// or callback name.
    /// Only enabled, optimized settings that the options leave unset start at their previous values.
    /// The previous length scales are in the previous standardized coordinates, so they are a start value only.
    pub warm_start: bool,
}

impl Default for GaussianRefitPolicy {
    /// Search the family again and start from data-based values in every append update.
    fn default() -> Self {
        Self {
            family_search_interval: 1,
            warm_start: false,
        }
    }
}

/// Independent-output Gaussian-process settings. Deviations use original response units.
/// Empty lengths and unset deviations resolve from the fitted data.
/// Default family selection intentionally performs more work than a fixed-family fit.
#[derive(Debug, Clone)]
pub struct GaussianProcessOptions {
    pub kernel: GaussianKernel,
    pub basis: GaussianBasis,
    /// None fixes the configured `kernel`. A nonempty list searches that family axis.
    /// A candidate list set on the surrogate ([`GaussianProcessSurrogate::with_kernel_candidates`]), which can hold
    /// named covariance callbacks, replaces this field and `kernel`. A fixed covariance callback
    /// ([`GaussianProcessSurrogate::with_covariance`]) replaces them too.
    pub kernel_candidates: Option<Vec<GaussianKernel>>,
    /// None fixes the configured `basis`. A nonempty list searches that family axis.
    /// A candidate list set on the surrogate ([`GaussianProcessSurrogate::with_basis_candidates`]), which can hold
    /// named trend callbacks, replaces this field and `basis`. A fixed trend callback
    /// ([`GaussianProcessSurrogate::with_trend`]) replaces them too.
    pub basis_candidates: Option<Vec<GaussianBasis>>,
    /// Empty uses `max(1e-3, sample_std)` of each fitting coordinate. One entry broadcasts.
    pub length_scales: Vec<f64>,
    /// None uses `max(1e-3, sample_std(y) / sqrt(2))`. A custom covariance owns its amplitude and ignores it.
    pub signal_standard_deviation: Option<f64>,
    /// None uses `max(1e-3, sample_std(y) / sqrt(2))`. A fixed value below the lower bound rises to it.
    pub noise_standard_deviation: Option<f64>,
    /// None uses `max(1e-3, 0.01 sample_std(y))`.
    pub noise_standard_deviation_lower_bound: Option<f64>,
    pub rational_quadratic_alpha: f64,
    /// Standardize design columns with the sample deviation (divisor `n - 1`). Default true.
    /// Columns with deviation below `sqrt(epsilon)` stay unchanged. Responses keep their units.
    pub standardize: bool,
    pub uncertainty_kind: UncertaintyKind,
    pub optimize_hyperparameters: bool,
    pub optimize_length_scales: bool,
    pub optimize_signal: bool,
    pub optimize_noise: bool,
    pub optimize_shape: bool,
    /// Positive start count of the continuous search. Default 1. Extra starts randomize lengths and noise only.
    pub optimizer_starts: usize,
    pub seed: u64,
    /// Positive native BFGS iteration limit per start. Default: 1000. Custom providers receive the same requested limit.
    /// Each iteration permits up to 60 backtracking likelihood trials; their runtime cost is unmeasured.
    pub maximum_search_iterations: usize,
    /// Positive finite tolerance. Default: 1e-6. Bounds the absolute maximum-coordinate likelihood gradient in log parameters.
    /// Also bounds an accepted full step: `||step||_2 <= tolerance * (1 + ||log_parameters||_2)`.
    /// A backtracked displacement alone cannot establish convergence.
    pub search_step_tolerance: f64,
    pub fit_failure_action: FitFailureAction,
    pub fallback_options: GaussianFallbackOptions,
    /// Modulo folds of family scoring per output. Default 5.
    pub model_selection_folds: usize,
    /// Explicit folds address accepted rows. The validated plan must match the accepted row count.
    pub model_selection_plan: Option<ValidationPlan>,
    /// Optional raw-row scoring weights. Fitting remains unweighted.
    /// A fit needs one weight per row passed to it. An update fits `[retained rows; new rows as passed]`,
    /// so it needs one weight per retained row, then one per new row, nonfinite new rows included.
    pub model_selection_weights: Option<Array1<f64>>,
    /// Fit budget per output, including one reserved final all-data fit. Default 256.
    pub maximum_model_selection_fits: usize,
    pub retain_history: bool,
    /// Reuse of the previous fit by append updates. The default repeats the complete fit.
    pub refit_policy: GaussianRefitPolicy,
    /// Positive count of query rows that one custom covariance callback receives during prediction. Default: 1.
    ///
    /// With the default, prediction calls the callback twice per query row and output: once for the cross
    /// covariance against the training rows and once for the 1-by-1 prior covariance. With `b > 1`, one call
    /// receives up to `b` query rows for the cross covariance (training rows by `b`), and one call receives the
    /// same rows for the prior covariance (`b` by `b`, of which only the diagonal is used). A mean-only request
    /// skips the prior calls. Built-in covariances and fitting do not read this value.
    ///
    /// Tradeoff: about `2 q / b` calls replace `2 q` calls for `q` query rows, and the training matrix is sent
    /// `q / b` times instead of `q` times. The prior call computes `b * b` values instead of `b`. A callback whose
    /// values do not depend on the other rows of a call gives the same predictions. A callback that depends on
    /// the call shape or on its call count can give other values, other errors, or other admitted variances.
    pub covariance_callback_rows: usize,
    /// Largest number of threads for the native loops of a fit and of a prediction. Default: one worker,
    /// which runs every loop on the calling thread in its serial order.
    ///
    /// With more workers, three loops can run on scoped threads:
    /// the kernel and trend candidates of the family search, the optimizer starts of one hyperparameter search
    /// (when `optimizer_starts > 1`), and the query rows of a prediction. The family search runs the starts of
    /// its scoring fits serially, so the thread count stays at most `workers` (a nested-region rule).
    /// Every loop item depends only on its own input and on read-only fitted data, and the outputs are merged
    /// in the serial order. Values, statuses, scores, counters, histories, and errors are therefore the same
    /// for every worker count. Only the elapsed times change. Every positive count is valid: a loop starts
    /// no more threads than it has items.
    ///
    /// The fits stay serial when they would call a callback of the caller: a custom covariance, trend, or
    /// optimizer, or a callback kernel or basis candidate, keeps the family search and the starts on the calling
    /// thread. A selection loss always runs on the calling thread, in candidate order, after the fits of each candidate.
    /// Prediction splits rows only for a built-in covariance and only when each thread receives enough work.
    /// Prediction reads the current options, not the options of the last fit, because the count changes no result.
    pub workers: WorkerCount,
}

impl Default for GaussianProcessOptions {
    /// Search five kernels and four bases independently per output, with five modulo folds.
    fn default() -> Self {
        Self {
            kernel: GaussianKernel::SquaredExponential,
            basis: GaussianBasis::Constant,
            kernel_candidates: Some(vec![
                GaussianKernel::Exponential,
                GaussianKernel::Matern32,
                GaussianKernel::Matern52,
                GaussianKernel::RationalQuadratic,
                GaussianKernel::SquaredExponential,
            ]),
            basis_candidates: Some(vec![
                GaussianBasis::Zero,
                GaussianBasis::Constant,
                GaussianBasis::Linear,
                GaussianBasis::Quadratic,
            ]),
            length_scales: Vec::new(),
            signal_standard_deviation: None,
            noise_standard_deviation: None,
            noise_standard_deviation_lower_bound: None,
            rational_quadratic_alpha: 1.0,
            standardize: true,
            uncertainty_kind: UncertaintyKind::Response,
            optimize_hyperparameters: true,
            optimize_length_scales: true,
            optimize_signal: true,
            optimize_noise: true,
            optimize_shape: true,
            optimizer_starts: 1,
            seed: 0,
            maximum_search_iterations: 1000,
            search_step_tolerance: 1e-6,
            fit_failure_action: FitFailureAction::Fallback,
            fallback_options: GaussianFallbackOptions::default(),
            model_selection_folds: 5,
            model_selection_plan: None,
            model_selection_weights: None,
            maximum_model_selection_fits: 256,
            retain_history: false,
            refit_policy: GaussianRefitPolicy::default(),
            covariance_callback_rows: 1,
            workers: WorkerCount::ONE,
        }
    }
}

/// Held-out loss for one kernel and basis pair. Failed fits have infinite loss and retain their cause.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianFamilyScore {
    pub kernel: GaussianComponentProvenance,
    pub basis: GaussianComponentProvenance,
    pub loss: f64,
    pub failure: Option<String>,
}

/// Per-output fitting evidence. Scoring attempts are separate from continuous-likelihood evaluations.
/// On recovery, likelihood_evaluations covers recovery only; primary work has its own optional count.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianOutputFitDiagnostics {
    pub selected_kernel: GaussianComponentProvenance,
    pub selected_basis: GaussianComponentProvenance,
    pub fitted_provenance: GaussianProcessProvenance,
    pub model_selection_scores: Vec<GaussianFamilyScore>,
    pub model_selection_fit_count: usize,
    /// True when an append update kept the previous kernel and trend without a family search.
    /// Such an output has no selection scores and a zero selection fit count.
    pub reused_family: bool,
    /// True when at least one optimized hyperparameter of the search started at its previous fitted value
    /// (`GaussianRefitPolicy::warm_start`). False when no search ran or when every start came from the options or the data.
    pub warm_started: bool,
    pub used_fallback: bool,
    pub primary_failure: Option<String>,
    pub primary_failure_kind: Option<GaussianFitFailureKind>,
    pub primary_search_termination: Option<HyperparameterTermination>,
    pub primary_likelihood_evaluations: Option<usize>,
    pub primary_covariance_optimizer: Option<GaussianCovarianceOptimizerDiagnostics>,
    pub search_termination: HyperparameterTermination,
    pub likelihood_evaluations: usize,
    pub negative_log_marginal_likelihood: f64,
    pub hyperparameters_at_bounds: bool,
    pub objective_history: Option<Vec<f64>>,
    pub covariance_optimizer: Option<GaussianCovarianceOptimizerDiagnostics>,
    pub basis_coefficients: Array1<f64>,
    pub basis_rank: usize,
    pub response_sample_standard_deviation: f64,
    pub elapsed_seconds: f64,
}

/// Complete evidence from the last successful fit. No state is committed until all outputs succeed.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianProcessFitDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub outputs: Vec<GaussianOutputFitDiagnostics>,
    pub elapsed_seconds: f64,
}

/// One output's fitted covariance and profiled trend, in original response units.
#[derive(Debug, Clone)]
struct GaussianFit {
    options: GaussianProcessOptions,
    callbacks: GaussianCallbacks,
    provenance: GaussianProcessProvenance,
    scaled_samples: Rc<Array2<f64>>,
    x_mean: Array1<f64>,
    x_scale: Array1<f64>,
    beta: DMatrix<f64>,
    alpha: DMatrix<f64>,
    factor: Cholesky<f64, Dyn>,
    length_scales: Array1<f64>,
    signal_standard_deviation: Option<f64>,
    noise_standard_deviation: f64,
    noise_standard_deviation_lower_bound: f64,
    rational_quadratic_alpha: Option<f64>,
    log_marginal_likelihood: f64,
    /// Observation noise variance, `noise_standard_deviation` squared.
    noise: f64,
}

/// Independent-output Gaussian-process regression with transactional fitting and optional diagnostics.
/// Each likelihood takes cubic time and quadratic storage in the accepted training-row count.
///
/// A clone shares the fitted factors and the retained training rows of the last successful fit through
/// reference counting (`Rc`), because a fit replaces that state as a whole and never changes it in place.
/// A clone therefore costs the options and the diagnostics, not `outputs * n^2` factor entries.
///
/// Theory: every covariance candidate profiles its trend. Whiten the trend and response, then fit the trend
/// by minimum-norm least squares.
/// Built-in derivatives use the envelope theorem: optimized trend coefficients need no derivative.
/// Continuous coordinates are unconstrained. Positivity comes from exponentials, including the noise offset.
///
/// Profiled likelihood: factor `C = K + sigma^2 I = L L^T`, whiten `A = L^-1 H` and `b = L^-1 y`, and solve
/// `min ||A beta - b||` by minimum-norm singular value decomposition. This forms no normal equations and
/// handles duplicate basis columns. With `r = b - A beta`, the objective is
/// `0.5 ||r||^2 + sum(log(diag(L))) + 0.5 n log(2 pi)`. Prediction uses `H_query beta + K_query,train alpha`,
/// with `L^T alpha = r`; it excludes the estimation uncertainty of the trend coefficients and of the fitted
/// hyperparameters.
///
/// Family selection scores each kernel and basis pair by cross-validated loss on the accepted rows. Scoring
/// fits disable recovery, so a recovery family is never scored under the candidate name. A numerical failure
/// scores infinity and skips the remaining folds of that pair. Ties and all-infinite scores keep the first
/// pair. Scoring weights affect the loss only, never covariance fitting. The final fit uses all rows.
///
/// Recovery: after a numerical rejection or reported nonconvergence, `FitFailureAction::Fallback` refits
/// only the failed output with `GaussianFallbackOptions`, through the same profiled pipeline, without family
/// search or further recovery. Input errors and optimizer callback errors propagate unchanged. A failed
/// replacement fit keeps the previous predictions, training data, and diagnostics.
#[derive(Debug, Clone, Default)]
pub struct GaussianProcessSurrogate {
    pub options: GaussianProcessOptions,
    callbacks: GaussianCallbacks,
    data: Option<Rc<TrainingData>>,
    fitted: Option<Rc<Vec<GaussianFit>>>,
    pub diagnostics: Option<GaussianProcessFitDiagnostics>,
    /// Selected family of each output of the last successful fit, for the refit policy of append updates.
    families: Option<Vec<SelectedFamily>>,
    /// Append updates since the last complete family search, for `GaussianRefitPolicy::family_search_interval`.
    updates_since_search: usize,
}

/// The kernel and trend that the family search selected for one output, and whether its fit used the fallback.
/// The pair holds the callback handles of a selected callback, so an update that reuses the family fits it again.
#[derive(Debug, Clone)]
struct SelectedFamily {
    pair: CandidatePair,
    used_fallback: bool,
}

/// What an append update reuses from the previous fit of one output.
struct PreviousOutputFit {
    family: SelectedFamily,
    length_scales: Array1<f64>,
    signal_standard_deviation: Option<f64>,
    noise_standard_deviation: f64,
    rational_quadratic_alpha: Option<f64>,
}

/// The reuse plan of one append update: the previous outputs and whether their families are kept.
struct RefitPlan {
    reuse_family: bool,
    outputs: Vec<PreviousOutputFit>,
}
impl GaussianProcessSurrogate {
    /// Select a named mutable native covariance optimizer for the next fit. Native unconstrained BFGS remains the default.
    /// The provider receives enabled logarithmic coordinates, noise lower bound, starts, and controlled likelihood access.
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

    /// Restore native multistart BFGS for the next fit. Keep the last successful fitted process unchanged.
    pub fn use_builtin_covariance_optimizer(mut self) -> Self {
        self.callbacks.optimizer = None;
        self
    }

    /// Set a named native covariance for the next fit, one fixed covariance for every output.
    /// Existing fitted predictions keep their previous callback.
    /// Callbacks use shared ownership without thread-safety requirements. Cloning shares captured state; side effects cannot roll back.
    /// Use deterministic callbacks. An empty name is invalid. Numerical options retain their built-in meanings.
    ///
    /// The fixed covariance acts as a one-entry callback list of `with_kernel_candidates`: it reduces the kernel
    /// axis of the family search to itself, and the basis axis keeps its candidates. It replaces a kernel candidate
    /// list of an earlier `with_kernel_candidates` call; a later call of that method replaces it in turn.
    pub fn with_covariance(
        mut self,
        name: impl Into<String>,
        callback: impl GaussianCovariance + 'static,
    ) -> Result<Self> {
        let name = name.into();
        validate_callback_name(&name)?;
        self.callbacks.covariance = Some((name, Rc::new(callback)));
        self.callbacks.kernel_candidates = None;
        Ok(self)
    }

    /// Set a named native trend for the next fit, one fixed trend for every output.
    /// Coefficients use covariance-weighted minimum-norm least squares.
    /// A failed fit preserves the previous fitted data, diagnostics, coefficients, and callback handles.
    /// Callback code and captured state are not serialized. External callback side effects cannot roll back.
    ///
    /// The fixed trend acts as a one-entry callback list of `with_basis_candidates`: it reduces the basis axis of
    /// the family search to itself, and the kernel axis keeps its candidates. It replaces a basis candidate list of
    /// an earlier `with_basis_candidates` call; a later call of that method replaces it in turn.
    pub fn with_trend(
        mut self,
        name: impl Into<String>,
        callback: impl GaussianTrend + 'static,
    ) -> Result<Self> {
        let name = name.into();
        validate_callback_name(&name)?;
        self.callbacks.trend = Some((name, Rc::new(callback)));
        self.callbacks.basis_candidates = None;
        Ok(self)
    }

    /// Set the kernel axis of the next fit's family search, in search order.
    ///
    /// Inputs: a nonempty list of built-in kernels and named covariance callbacks. Built-in entries may repeat, as in
    /// `GaussianProcessOptions::kernel_candidates`. Callback names must be nonempty and unique in the list.
    /// Output: the surrogate. No callback runs, and the fitted model stays unchanged.
    /// Errors: `InvalidInput` for an empty list, an empty callback name, and a repeated callback name
    /// (`"kernel candidate callback names must be unique"`).
    ///
    /// The list replaces `options.kernel_candidates` and `options.kernel` for the next fits. It also replaces a fixed
    /// covariance of an earlier `with_covariance` call; a later `with_covariance` call replaces the list in turn.
    /// `use_builtin_covariance` removes both. Each output scores every pair of the kernel axis and the basis axis,
    /// in kernel-then-basis order, by its held-out loss, and keeps the first pair with the lowest loss.
    /// A numerical failure of one pair gives it an infinite loss. When every loss is infinite, the first pair wins.
    /// The fit, the prediction, and the diagnostics of each output then use its winning candidate, also a callback.
    /// A callback candidate keeps the family search and the optimizer starts on the calling thread.
    /// Recovery after a numerical failure uses the built-in fallback kernel and basis, as for a fixed callback.
    pub fn with_kernel_candidates(
        mut self,
        candidates: Vec<GaussianKernelCandidate>,
    ) -> Result<Self> {
        validate_candidate_names(
            candidates
                .iter()
                .map(GaussianKernelCandidate::callback_name),
            "kernel",
        )?;
        self.callbacks.covariance = None;
        self.callbacks.kernel_candidates = Some(candidates);
        Ok(self)
    }

    /// Set the basis axis of the next fit's family search, in search order.
    ///
    /// Inputs: a nonempty list of built-in bases and named trend callbacks. Built-in entries may repeat, as in
    /// `GaussianProcessOptions::basis_candidates`. Callback names must be nonempty and unique in the list.
    /// Output: the surrogate. No callback runs, and the fitted model stays unchanged.
    /// Errors: `InvalidInput` for an empty list, an empty callback name, and a repeated callback name
    /// (`"basis candidate callback names must be unique"`).
    ///
    /// The list replaces `options.basis_candidates` and `options.basis` for the next fits, and the rules of
    /// `with_kernel_candidates` apply to the basis axis: `with_trend` and this method replace each other, and
    /// `use_builtin_trend` removes both.
    pub fn with_basis_candidates(
        mut self,
        candidates: Vec<GaussianBasisCandidate>,
    ) -> Result<Self> {
        validate_candidate_names(
            candidates.iter().map(GaussianBasisCandidate::callback_name),
            "basis",
        )?;
        self.callbacks.trend = None;
        self.callbacks.basis_candidates = Some(candidates);
        Ok(self)
    }

    /// Select the configured built-in covariance for the next fit. Keep the current fitted model intact.
    /// Remove a fixed covariance and a kernel candidate list, so the options set the kernel axis again.
    pub fn use_builtin_covariance(mut self) -> Self {
        self.callbacks.covariance = None;
        self.callbacks.kernel_candidates = None;
        self
    }

    /// Select the configured built-in trend for the next fit. Keep the current fitted model intact.
    /// Remove a fixed trend and a basis candidate list, so the options set the basis axis again.
    pub fn use_builtin_trend(mut self) -> Self {
        self.callbacks.trend = None;
        self.callbacks.basis_candidates = None;
        self
    }

    /// Describe the components selected for the next fit, including unavailable callback serialization.
    /// A candidate list set on the surrogate reports its first candidate, and any callback candidate makes the
    /// callbacks not serializable.
    pub fn configured_provenance(&self) -> GaussianProcessProvenance {
        self.callbacks.provenance(&self.options)
    }

    /// Describe the last successful fit. Recovery can replace a custom covariance with the built-in fallback.
    pub fn fitted_provenance(&self) -> Option<Vec<GaussianProcessProvenance>> {
        self.fitted
            .as_ref()
            .map(|fits| fits.iter().map(|fit| fit.provenance.clone()).collect())
    }

    /// Construct an unfitted Gaussian process. Validate all settings before numerical fitting.
    pub fn new(options: GaussianProcessOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Select a finite scalar loss on complete original-order held-out arrays for one output.
    /// Clones share captured callback state. Errors propagate unchanged and never trigger recovery.
    pub fn with_selection_loss(
        mut self,
        name: impl Into<String>,
        loss: impl for<'a, 'b> FnMut(ArrayView2<'a, f64>, ArrayView2<'b, f64>) -> Result<f64> + 'static,
    ) -> Result<Self> {
        let name = name.into();
        validate_callback_name(&name)?;
        self.callbacks.selection_loss = Some((name, Rc::new(RefCell::new(loss))));
        Ok(self)
    }

    /// Return lengths as output rows by input columns, or None before fitting.
    pub fn fitted_length_scales(&self) -> Option<Array2<f64>> {
        self.fitted.as_ref().map(|fits| {
            Array2::from_shape_fn((fits.len(), fits[0].length_scales.len()), |(i, j)| {
                fits[i].length_scales[j]
            })
        })
    }

    /// Return original-unit fitted signal deviations. Custom covariance owns its amplitude and returns None entries.
    pub fn fitted_signal_standard_deviation(&self) -> Option<Vec<Option<f64>>> {
        self.fitted
            .as_ref()
            .map(|fits| fits.iter().map(|f| f.signal_standard_deviation).collect())
    }

    /// Return positive fitted observation-noise deviations in original response units.
    pub fn fitted_noise_standard_deviation(&self) -> Option<Array1<f64>> {
        self.fitted
            .as_ref()
            .map(|fits| Array1::from_iter(fits.iter().map(|f| f.noise_standard_deviation)))
    }

    /// Return each output's positive noise lower bound in original response units.
    pub fn fitted_noise_standard_deviation_lower_bound(&self) -> Option<Array1<f64>> {
        self.fitted.as_ref().map(|fits| {
            Array1::from_iter(fits.iter().map(|f| f.noise_standard_deviation_lower_bound))
        })
    }

    /// Return fitted positive rational-quadratic shapes. Other covariance families return None entries.
    pub fn fitted_rational_quadratic_alpha(&self) -> Option<Vec<Option<f64>>> {
        self.fitted
            .as_ref()
            .map(|fits| fits.iter().map(|f| f.rational_quadratic_alpha).collect())
    }

    /// Return the profiled log marginal likelihood of each actual fitted output.
    pub fn fitted_log_marginal_likelihood(&self) -> Option<Array1<f64>> {
        self.fitted
            .as_ref()
            .map(|fits| Array1::from_iter(fits.iter().map(|f| f.log_marginal_likelihood)))
    }

    /// Predict requested finite rows and uncertainty. Response variance adds modeled noise variance.
    /// Profiled trend coefficients are fixed at prediction time; their estimation uncertainty is excluded.
    /// Invalid negative posterior variance raises a numerical error beyond the established roundoff tolerance.
    /// `options.workers` threads can condition the rows of a built-in covariance; the values stay the same.
    pub fn predict_with_uncertainty(
        &self,
        samples: ArrayView2<'_, f64>,
        kind: UncertaintyKind,
    ) -> Result<Prediction> {
        let fits = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fits[0].scaled_samples.ncols())?;
        if samples.nrows() == 0 {
            return Prediction::new(
                Array2::zeros((0, fits.len())),
                Some(Array2::zeros((0, fits.len()))),
                Some(kind),
            );
        }
        let mut means = Array2::zeros((samples.nrows(), fits.len()));
        let mut deviations = Array2::zeros(means.dim());
        for (output, fit) in fits.iter().enumerate() {
            let prediction = predict_output(fit, samples, Some(kind), self.options.workers)?;
            means.column_mut(output).assign(&prediction.mean.column(0));
            deviations
                .column_mut(output)
                .assign(&deviation_column(&prediction)?);
        }
        Prediction::new(means, Some(deviations), Some(kind))
    }

    /// Predict the requested output columns, preserving repetitions. Each requested output is conditioned once.
    /// Inputs are finite query rows of the fitted width and output indices below the output count.
    /// `kind` selects the deviation convention. `None` returns only the means and skips every variance solve.
    /// Each output uses the same operations as `predict_with_uncertainty`, so the selected values keep their bits.
    /// An empty query batch validates the input and invokes no callback.
    fn predict_columns(
        &self,
        samples: ArrayView2<'_, f64>,
        columns: &[usize],
        kind: Option<UncertaintyKind>,
    ) -> Result<Prediction> {
        let fits = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fits[0].scaled_samples.ncols())?;
        if columns.iter().any(|&column| column >= fits.len()) {
            return Err(DesignOptError::InvalidInput(
                "prediction output index is out of range".into(),
            ));
        }
        let mut mean = Array2::zeros((samples.nrows(), columns.len()));
        let mut deviation = kind.map(|_| Array2::zeros(mean.dim()));
        if samples.nrows() != 0 {
            // Evaluate each requested output once. Repeated selections copy the same result bits.
            let mut cache: Vec<Option<Prediction>> = vec![None; fits.len()];
            for (target, &source) in columns.iter().enumerate() {
                if cache[source].is_none() {
                    cache[source] = Some(predict_output(
                        &fits[source],
                        samples,
                        kind,
                        self.options.workers,
                    )?);
                }
                let prediction = cache[source].as_ref().ok_or_else(|| {
                    DesignOptError::Numerical(
                        "Gaussian process output prediction is missing".into(),
                    )
                })?;
                mean.column_mut(target).assign(&prediction.mean.column(0));
                if let Some(deviation) = &mut deviation {
                    deviation
                        .column_mut(target)
                        .assign(&deviation_column(prediction)?);
                }
            }
        }
        Prediction::new(mean, deviation, kind)
    }
}

/// Condition one output at finite query rows. Return original-unit means and, for `Some(kind)`, deviations of that kind.
/// `None` returns only the means. It skips the prior self covariance, the forward substitution, and the variance check.
/// `workers` is the largest number of threads for the rows of a built-in covariance (see `row_chunks`).
///
/// Behavior: each query row is conditioned alone with its own cross covariance (`condition_row`).
/// For row `q`, the cross covariance `k` holds one value per training row. The mean is the trend plus
/// `k'alpha`, with `alpha = K^-1 (y - trend)` from the fit. The latent variance is `prior - ||L^-1 k||^2`,
/// where `L L'` is the fitted covariance `K`. Response variance adds the observation noise variance.
/// A built-in covariance conditions contiguous chunks of rows, on several threads when `workers > 1` and the
/// batch is large enough. The first error in row order is returned.
/// Custom covariance callbacks receive one query row per call, in row order, on the calling thread, by default.
/// With `covariance_callback_rows = b > 1` (fit-time options), one cross call and one prior call serve each block
/// of `b` rows; each row then reads its column of the cross values and its diagonal prior entry.
/// A mean-only request calls them only for the cross covariance.
///
/// Theory: `k' K^-1 k = k' L^-T L^-1 k = ||L^-1 k||^2`, so one forward substitution replaces the solve
/// with `K`. Every row uses the same operations whatever the other rows are. A query therefore gets the
/// same bits alone or in a batch, and identical queries tie exactly. For the same reason, the row chunks and
/// the worker count do not change any value. The mean sum `k'alpha` is formed
/// before the substitution changes the buffer, so a mean-only request returns the same mean bits.
/// A small negative variance is subtraction roundoff. The check allows
/// `256*EPSILON*max(|prior|, |projection|)` and raises an error beyond it.
/// The check does not certify an ill-conditioned covariance factor.
///
/// Accuracy: no admission bound guards this path. The removed blocked predictor bounded only the roundoff
/// of its reordered sums against `k'alpha` with the stored `alpha`, and it fell back to this scalar formula.
/// On ill-conditioned fits, the error of the fitted `alpha` dominates the mean error, and both paths share it.
/// Against a 50-digit reference (30 rows, noise deviation 1e-4), both paths had a mean error of 5.3e-10.
fn predict_output(
    fit: &GaussianFit,
    samples: ArrayView2<'_, f64>,
    kind: Option<UncertaintyKind>,
    workers: WorkerCount,
) -> Result<Prediction> {
    let queries = transform(samples, &fit.x_mean, &fit.x_scale)?;
    let h = checked_basis(queries.view(), &fit.options, &fit.callbacks)?;
    if h.ncols() != fit.beta.nrows() {
        return Err(DesignOptError::InvalidInput(
            "custom trend changed its fitted basis width".into(),
        ));
    }
    let mut means = array(&(dense(h.view()) * &fit.beta));
    let mut deviations = kind.map(|_| Array2::zeros((samples.nrows(), 1)));
    let (Some(training), Some(query_values), Some(scales)) = (
        fit.scaled_samples.as_slice(),
        queries.as_slice(),
        fit.length_scales.as_slice(),
    ) else {
        return Err(DesignOptError::Numerical(
            "Gaussian-process coordinates must be stored contiguously".into(),
        ));
    };
    let lower = fit.factor.l_dirty().as_slice();
    let alpha = fit.alpha.as_slice();
    if fit.callbacks.covariance.is_none() {
        let conditioning = BuiltinConditioning {
            kernel: fit.options.kernel,
            shape: fit.options.rational_quadratic_alpha,
            amplitude: fit.options.signal_standard_deviation.unwrap_or(1.0).powi(2),
            prior: fit.signal_standard_deviation.map(|signal| signal.powi(2)),
            noise: fit.noise,
            training,
            scales,
            lower,
            alpha,
        };
        let chunks = row_chunks(
            samples.nrows(),
            conditioning.row_work(kind.is_some()),
            workers,
        );
        // Each row reads only the fitted data and its own coordinates, so the chunks are independent.
        let rows = try_map_ordered(workers, &chunks, |_, chunk| {
            conditioning.condition_rows(query_values, chunk.clone(), kind)
        })?;
        for (row, (correction, deviation)) in rows.into_iter().flatten().enumerate() {
            means[[row, 0]] += correction;
            if let (Some(deviations), Some(deviation)) = (deviations.as_mut(), deviation) {
                deviations[[row, 0]] = deviation;
            }
        }
        return Prediction::new(means, deviations, kind);
    }
    // A custom covariance callback runs on the calling thread, row after row.
    let mut covariance = vec![0.0; fit.scaled_samples.nrows()];
    // Custom covariance callbacks receive `covariance_callback_rows` query rows per call. With one row per
    // call (the default) the callback values come row by row below. Otherwise one cross call and one prior
    // call serve a block of rows, and each row reads its own column and diagonal entry.
    let callback_rows = fit.options.covariance_callback_rows.max(1);
    let mut callback_block: Option<CallbackBlock> = None;
    for row in 0..samples.nrows() {
        let query = queries.slice_axis(ndarray::Axis(0), ndarray::Slice::from(row..row + 1));
        if callback_rows > 1 && row % callback_rows == 0 {
            let end = (row + callback_rows).min(samples.nrows());
            callback_block = Some(CallbackBlock::evaluate(
                fit,
                queries.slice_axis(ndarray::Axis(0), ndarray::Slice::from(row..end)),
                row,
                kind.is_some(),
            )?);
        }
        // Cross covariance between this query row and every training row.
        if let Some(block) = &callback_block {
            covariance
                .iter_mut()
                .zip(block.cross.column(row - block.first_row))
                .for_each(|(target, &value)| *target = value);
        } else {
            let cross = checked_covariance(
                fit.scaled_samples.view(),
                query,
                fit.length_scales.view(),
                &fit.options,
                &fit.callbacks,
                false,
            )?;
            covariance
                .iter_mut()
                .zip(cross.iter())
                .for_each(|(target, &value)| *target = value);
        }
        let (correction, deviation) =
            condition_row(&mut covariance, alpha, lower, kind, fit.noise, || {
                if let Some(prior) = callback_block.as_ref().and_then(|block| block.prior(row)) {
                    return Ok(prior);
                }
                Ok(checked_covariance(
                    query,
                    query,
                    fit.length_scales.view(),
                    &fit.options,
                    &fit.callbacks,
                    true,
                )?[[0, 0]])
            })?;
        means[[row, 0]] += correction;
        if let (Some(deviations), Some(deviation)) = (deviations.as_mut(), deviation) {
            deviations[[row, 0]] = deviation;
        }
    }
    Prediction::new(means, deviations, kind)
}

/// Condition one query row from its cross covariance. Return the mean correction `k'alpha` and, for
/// `Some(kind)`, the deviation of that kind. `prior` returns the prior variance of the row; it runs only
/// when a deviation is requested, after the mean correction, as the callback order of the serial loop requires.
///
/// Inputs: `covariance` holds the cross covariance `k` (one finite value per training row) and holds
/// `L^-1 k` on return when a deviation is requested; `alpha` and `lower` are the fitted weights and the
/// column-major lower Cholesky factor; `noise` is the observation noise variance.
/// Output: the correction and the optional deviation, or a numerical error for a posterior variance
/// below the roundoff allowance `256*EPSILON*max(|prior|, |projection|)` or a nonfinite variance.
fn condition_row(
    covariance: &mut [f64],
    alpha: &[f64],
    lower: &[f64],
    kind: Option<UncertaintyKind>,
    noise: f64,
    prior: impl FnOnce() -> Result<f64>,
) -> Result<(f64, Option<f64>)> {
    let correction: f64 = covariance
        .iter()
        .zip(alpha)
        .map(|(&value, &weight)| value * weight)
        .sum();
    let Some(kind) = kind else {
        return Ok((correction, None));
    };
    let prior = prior()?;
    let projection = forward_substitution_norm(lower, covariance);
    let variance = prior - projection;
    // Both covariance terms use squared response units. A unit floor would change errors when response units change.
    // This preserves the established relative roundoff allowance without asserting a bound for an ill-conditioned solve.
    let tolerance = (256.0 * f64::EPSILON) * prior.abs().max(projection.abs());
    if !variance.is_finite() || variance < -tolerance {
        return Err(DesignOptError::Numerical(format!(
            "Gaussian-process posterior variance is invalid: {variance}"
        )));
    }
    let variance = variance.max(0.0)
        + if kind == UncertaintyKind::Response {
            noise
        } else {
            0.0
        };
    Ok((correction, Some(variance.sqrt())))
}

/// Read-only data of one fitted output with a built-in covariance, for conditioning query rows.
/// It holds only slices and plain values, not the `Rc` fields of the fit, so any thread can use it.
struct BuiltinConditioning<'a> {
    kernel: GaussianKernel,
    /// Rational-quadratic shape of the fit. Other kernels ignore it.
    shape: f64,
    /// Signal variance that multiplies every unit-signal kernel value.
    amplitude: f64,
    /// Prior variance of a query row, or `None` when the fit has no resolved signal deviation.
    prior: Option<f64>,
    /// Observation noise variance.
    noise: f64,
    /// Training rows in fitted coordinates, row-major, one row per training observation.
    training: &'a [f64],
    scales: &'a [f64],
    lower: &'a [f64],
    alpha: &'a [f64],
}

impl BuiltinConditioning<'_> {
    /// Return the approximate multiply-add count of one query row: the kernel values, plus the forward
    /// substitution when a deviation is requested. `row_chunks` uses it to size the chunks.
    fn row_work(&self, with_deviation: bool) -> usize {
        let rows = self.alpha.len();
        let kernel = rows * (self.scales.len() + 1);
        if with_deviation {
            kernel + rows * rows / 2
        } else {
            kernel
        }
    }

    /// Condition the query rows `rows` of `queries` (fitted coordinates, row-major) in row order.
    /// Return one `(correction, deviation)` pair per row, or the first error in row order.
    /// One covariance buffer serves all rows of the chunk; every row overwrites all of its entries.
    fn condition_rows(
        &self,
        queries: &[f64],
        rows: Range<usize>,
        kind: Option<UncertaintyKind>,
    ) -> Result<Vec<(f64, Option<f64>)>> {
        let dimensions = self.scales.len();
        let mut covariance = vec![0.0; self.alpha.len()];
        rows.map(|row| {
            let query = &queries[row * dimensions..(row + 1) * dimensions];
            for (target, training_row) in covariance
                .iter_mut()
                .zip(self.training.chunks_exact(dimensions))
            {
                *target =
                    prediction_kernel(self.kernel, self.shape, training_row, query, self.scales)
                        * self.amplitude;
            }
            condition_row(
                &mut covariance,
                self.alpha,
                self.lower,
                kind,
                self.noise,
                || {
                    self.prior.ok_or_else(|| {
                        DesignOptError::Numerical(
                            "built-in covariance has no resolved signal standard deviation".into(),
                        )
                    })
                },
            )
        })
        .collect()
    }
}

/// Smallest multiply-add count of one row chunk on a thread: about 0.3 to 1 ms of work in a release build.
/// Smaller batches run on the calling thread. With 40 training rows in three dimensions, a batch of
/// 1094 rows or more is split; with 200 training rows, a batch of 52 rows or more.
/// Starting a thread costs some tens of microseconds on an idle computer. On an oversubscribed computer a
/// new thread can wait for milliseconds before it runs. In a measurement on such a computer, chunks of about
/// 0.3 ms made a 1000-row batch up to ten times slower than the serial loop. With this size, the batches of
/// that measurement ran serially or 1.6 to 2.3 times faster with three workers.
const MINIMUM_CHUNK_WORK: usize = 1 << 19;

/// Split `rows` query rows into contiguous chunks for `workers` threads.
/// Input: the row count, the approximate work of one row (see `BuiltinConditioning::row_work`), and the worker count.
/// Output: chunks that cover `0..rows` in order. One worker, or a batch with too little work, gives one chunk
/// (none for no rows), which `try_map_ordered` runs on the calling thread. Otherwise each chunk holds at least
/// `MINIMUM_CHUNK_WORK` operations, and about four chunks per worker balance the load when threads run at
/// different speeds. The chunks change only the schedule, never a value.
/// The sizes use at most one worker per row, so every accepted worker count, also `usize::MAX`, gives
/// valid chunks; the arithmetic saturates instead of overflowing.
fn row_chunks(rows: usize, row_work: usize, workers: WorkerCount) -> Vec<Range<usize>> {
    let minimum = MINIMUM_CHUNK_WORK.div_ceil(row_work.max(1));
    // A chunk holds at least one row, so more workers than rows cannot take work.
    let threads = workers.get().min(rows);
    let size = if threads <= 1 || rows < minimum.saturating_mul(2) {
        rows
    } else {
        minimum.max(rows.div_ceil(threads.saturating_mul(4)))
    };
    (0..rows)
        .step_by(size.max(1))
        .map(|start| start..(start + size).min(rows))
        .collect()
}

/// Custom covariance values of one block of query rows, from one cross call and an optional prior call.
/// Used only when `GaussianProcessOptions::covariance_callback_rows` is above one.
struct CallbackBlock {
    /// Index of the first query row of the block.
    first_row: usize,
    /// Cross covariance: one row per training row and one column per block query row.
    cross: Array2<f64>,
    /// Prior covariance of the block rows with themselves, when deviations are requested.
    prior: Option<Array2<f64>>,
}

impl CallbackBlock {
    /// Request the cross covariance of the block rows, and their prior covariance when `with_prior` is true.
    /// Inputs are the fitted output, the block rows in fitted coordinates, and the index of the first row.
    /// The callback checks are those of the one-row requests; the prior must also be symmetric.
    fn evaluate(
        fit: &GaussianFit,
        rows: ArrayView2<'_, f64>,
        first_row: usize,
        with_prior: bool,
    ) -> Result<Self> {
        let cross = checked_covariance(
            fit.scaled_samples.view(),
            rows,
            fit.length_scales.view(),
            &fit.options,
            &fit.callbacks,
            false,
        )?;
        let prior = with_prior
            .then(|| {
                checked_covariance(
                    rows,
                    rows,
                    fit.length_scales.view(),
                    &fit.options,
                    &fit.callbacks,
                    true,
                )
            })
            .transpose()?;
        Ok(Self {
            first_row,
            cross,
            prior,
        })
    }

    /// Return the prior variance of query row `row` (a diagonal entry), or None without a prior request.
    fn prior(&self, row: usize) -> Option<f64> {
        let local = row - self.first_row;
        self.prior.as_ref().map(|prior| prior[[local, local]])
    }
}

/// Evaluate the built-in covariance between a training row and a query row in fitted coordinates, at unit signal.
/// Inputs are aligned finite coordinates and positive length scales. Output is the kernel value in `[0, 1]`.
/// The scaled distance is a direct sum of squares when every square is a normal float and the sum is finite.
/// Otherwise the stable `hypot` distance of `kernel_value` keeps subnormal and huge differences accurate.
/// The direct sum costs one multiplication per coordinate instead of one `hypot` call.
fn prediction_kernel(
    kernel: GaussianKernel,
    alpha: f64,
    training: &[f64],
    query: &[f64],
    scales: &[f64],
) -> f64 {
    let (left, right, scale_view) = (
        ArrayView1::from(training),
        ArrayView1::from(query),
        ArrayView1::from(scales),
    );
    let mut squared = 0.0;
    for ((&left_value, &right_value), &scale) in training.iter().zip(query).zip(scales) {
        let difference = scaled_difference(left_value, right_value, scale);
        let term = difference * difference;
        if !term.is_finite() || (difference != 0.0 && term < f64::MIN_POSITIVE) {
            return kernel_value(kernel, left, right, scale_view, alpha);
        }
        squared += term;
    }
    if !squared.is_finite() {
        return kernel_value(kernel, left, right, scale_view, alpha);
    }
    kernel_from_distance(kernel, left, right, scale_view, alpha, squared.sqrt())
}

/// Replace `values` by `L^-1 values` and return its squared Euclidean norm.
/// `lower` is the column-major storage of a square lower Cholesky factor with positive diagonal; its upper
/// triangle is not read. Column-oriented forward substitution finishes pivot `i`, then subtracts its
/// multiple of factor column `i` from the later entries. The later entries are contiguous in both arrays.
///
/// The norm is close to the prior variance when the posterior variance is small, so `prior - norm` cancels
/// most digits. A plain running sum of `n` squares can lose about `sqrt(n)` units of roundoff before that
/// subtraction. Each addition therefore keeps its exact rounding error, and the errors are added back at
/// the end. This is Neumaier's compensated (Kahan-Babuska) summation. It costs a few operations per pivot,
/// against `n` operations for the substitution of that pivot.
fn forward_substitution_norm(lower: &[f64], values: &mut [f64]) -> f64 {
    let count = values.len();
    let mut squared_norm = 0.0;
    let mut compensation = 0.0;
    for pivot in 0..count {
        let column = &lower[pivot * count..(pivot + 1) * count];
        let solved = values[pivot] / column[pivot];
        values[pivot] = solved;
        let term = solved * solved;
        let total = squared_norm + term;
        // The smaller addend loses the low bits. This difference recovers them exactly.
        compensation += if squared_norm >= term {
            (squared_norm - total) + term
        } else {
            (term - total) + squared_norm
        };
        squared_norm = total;
        for (value, &factor) in values[pivot + 1..].iter_mut().zip(&column[pivot + 1..]) {
            *value -= factor * solved;
        }
    }
    squared_norm + compensation
}

/// Return finite original-unit conditional means for family scoring. Do not calculate unused posterior variances.
/// The profiled trend and cross covariance define the mean; no prior self-covariance or variance solve is required.
fn predict_output_mean(fit: &GaussianFit, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    let queries = transform(samples, &fit.x_mean, &fit.x_scale)?;
    let h = checked_basis(queries.view(), &fit.options, &fit.callbacks)?;
    if h.ncols() != fit.beta.nrows() {
        return Err(DesignOptError::InvalidInput(
            "custom trend changed its fitted basis width".into(),
        ));
    }
    let mut means = array(&(dense(h.view()) * &fit.beta));
    for row in 0..samples.nrows() {
        let query = queries.slice_axis(ndarray::Axis(0), ndarray::Slice::from(row..row + 1));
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
        means[[row, 0]] += (k.transpose() * &fit.alpha)[(0, 0)];
    }
    Prediction::new(means, None, None).map(|prediction| prediction.mean)
}

impl PredictionModel for GaussianProcessSurrogate {
    /// Select output columns, preserving repetitions. Empty requests validate input without invoking callbacks.
    /// Only the requested outputs are conditioned, in the uncertainty convention of the last successful fit.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        columns: &[usize],
    ) -> Result<Prediction> {
        let kind = self.fitted.as_ref().ok_or_else(unfitted)?[0]
            .options
            .uncertainty_kind;
        self.predict_columns(samples, columns, Some(kind))
    }

    /// Select output columns with latent deviations. Only the requested outputs are conditioned.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        columns: &[usize],
    ) -> Result<Prediction> {
        self.predict_columns(samples, columns, Some(UncertaintyKind::Latent))
    }

    /// Return the means of every output. No posterior variance is solved.
    /// The means keep the bits of `predict`, because the mean does not use the variance terms.
    /// A custom covariance callback receives only the cross covariance of each row, not the self covariance.
    /// A posterior variance that `predict` would reject as negative raises no error here.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let outputs: Vec<usize> = (0..self.fitted.as_ref().ok_or_else(unfitted)?.len()).collect();
        Ok(self.predict_columns(samples, &outputs, None)?.mean)
    }

    /// Return the means of the requested outputs. No posterior variance is solved.
    /// The means keep the bits of `predict_selected`, because the mean does not use the variance terms.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        columns: &[usize],
    ) -> Result<Array2<f64>> {
        Ok(self.predict_columns(samples, columns, None)?.mean)
    }

    /// Return the latent means of the requested outputs. A Gaussian-process mean is the same in both conventions,
    /// because observation noise changes only the variance, so this equals `predict_mean_selected`.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        columns: &[usize],
    ) -> Result<Array2<f64>> {
        self.predict_mean_selected(samples, columns)
    }

    /// Return true: both conventions compute the mean with the same code, and noise changes only the variance.
    fn latent_mean_equals_mean(&self) -> bool {
        true
    }

    /// Predict in the uncertainty convention retained by the last successful fit.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let kind = self.fitted.as_ref().ok_or_else(unfitted)?[0]
            .options
            .uncertainty_kind;
        self.predict_with_uncertainty(samples, kind)
    }

    /// Predict the response function without independent observation noise.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.predict_with_uncertainty(samples, UncertaintyKind::Latent)
    }
}

impl TrainableModel for GaussianProcessSurrogate {
    /// Filter finite paired rows, select each output family, and fit independent profiled covariances.
    /// Numerical recovery retries only the failed output. Every output must succeed before any fitted state changes.
    /// A direct fit always searches the families and starts from data-based values, whatever the refit policy.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_with_plan(samples, measures, None)?;
        self.updates_since_search = 0;
        Ok(())
    }
}

impl GaussianProcessSurrogate {
    /// Return the reuse plan of the next append update, or `None` for a complete fit.
    /// The default refit policy returns `None`, so an update is exactly a complete fit of the combined rows.
    fn refit_plan(&self) -> Option<RefitPlan> {
        let policy = self.options.refit_policy;
        if policy.family_search_interval <= 1 && !policy.warm_start {
            return None;
        }
        let fits = self.fitted.as_ref()?;
        let families = self.families.as_ref()?;
        Some(RefitPlan {
            reuse_family: self.updates_since_search + 1 < policy.family_search_interval,
            outputs: fits
                .iter()
                .zip(families)
                .map(|(fit, family)| PreviousOutputFit {
                    family: family.clone(),
                    length_scales: fit.length_scales.clone(),
                    signal_standard_deviation: fit.signal_standard_deviation,
                    noise_standard_deviation: fit.noise_standard_deviation,
                    rational_quadratic_alpha: fit.rational_quadratic_alpha,
                })
                .collect(),
        })
    }

    /// Fit as `TrainableModel::fit` describes. A refit plan changes only two steps of each output:
    /// a reused family replaces the family search, and a warm start replaces the data-based search start.
    /// Inputs are paired sample-major arrays; rows with nonfinite values are discarded. State changes only on success.
    fn fit_with_plan(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        plan: Option<&RefitPlan>,
    ) -> Result<()> {
        let start = Instant::now();
        validate_options(&self.options, samples.ncols())?;
        let data = TrainingData::from_arrays(samples, measures, None)?;
        let scoring_weights =
            gaussian_fitting::selection_weights(&self.options, &data, samples.nrows())?;
        let (x_mean, x_scale) = gp_location_scale(data.samples.view(), self.options.standardize)?;
        let x = Rc::new(transform(data.samples.view(), &x_mean, &x_scale)?);
        let mut fits = Vec::with_capacity(data.measures.ncols());
        let mut diagnostics = Vec::with_capacity(data.measures.ncols());
        let mut families = Vec::with_capacity(data.measures.ncols());
        for output in 0..data.measures.ncols() {
            let output_start = Instant::now();
            let response = data
                .measures
                .column(output)
                .to_owned()
                .insert_axis(ndarray::Axis(1));
            let previous = plan.and_then(|plan| plan.outputs.get(output));
            let reused_family = plan.is_some_and(|plan| plan.reuse_family) && previous.is_some();
            // A reused family keeps the exact previous pair, including the handle of a selected callback.
            let (pair, scores, fit_count) = match previous {
                Some(previous) if reused_family => (previous.family.pair.clone(), Vec::new(), 0),
                _ => gaussian_fitting::select_output_family(
                    &self.options,
                    &self.callbacks,
                    &data.samples,
                    &response,
                    scoring_weights.as_ref(),
                )?,
            };
            let options = pair.options(&self.options);
            let callbacks = pair.callbacks(&self.callbacks);
            let eligible = self.options.refit_policy.warm_start
                && previous.is_some_and(|previous| {
                    !previous.family.used_fallback && previous.family.pair.same_family(&pair)
                });
            // The flag reports a start that the search really used, not only the eligible policy.
            let (options, warm_started) = match previous {
                Some(previous) if eligible => warm_started_options(
                    options,
                    previous,
                    data.samples.nrows(),
                    callbacks.covariance.is_some(),
                ),
                _ => (options, false),
            };
            let selected = callbacks.provenance(&options);
            let mut work = gaussian_fitting::FitWork::new(options.retain_history);
            let primary = gaussian_fitting::fit_output(
                Rc::clone(&x),
                &x_mean,
                &x_scale,
                &response,
                &options,
                &callbacks,
                &mut work,
            );
            let mut primary_work = None;
            let (fit, basis_rank, spread, failure, failure_kind) = match primary {
                Ok((fit, rank, spread)) => (fit, rank, spread, None, None),
                Err(error)
                    if options.fit_failure_action == FitFailureAction::Fallback
                        && matches!(error, DesignOptError::Numerical(_))
                        && !work.callback_error =>
                {
                    let kind = if work.termination
                        == HyperparameterTermination::OptimizerNonconvergence
                        || work.termination == HyperparameterTermination::IterationLimit
                    {
                        GaussianFitFailureKind::Convergence
                    } else {
                        GaussianFitFailureKind::Numerical
                    };
                    let recovery = recovery_options(&options);
                    let mut recovery_callbacks = callbacks.clone();
                    recovery_callbacks.covariance = None;
                    recovery_callbacks.trend = None;
                    primary_work = Some(work);
                    work = gaussian_fitting::FitWork::new(options.retain_history);
                    let result = match gaussian_fitting::fit_output(
                        Rc::clone(&x),
                        &x_mean,
                        &x_scale,
                        &response,
                        &recovery,
                        &recovery_callbacks,
                        &mut work,
                    ) {
                        Ok(result) => result,
                        Err(fallback)
                            if matches!(fallback, DesignOptError::Numerical(_))
                                && !work.callback_error =>
                        {
                            return Err(DesignOptError::Numerical(format!(
                                "Gaussian-process fitting and fallback failed for output {output}: primary {error}; fallback {fallback}"
                            )));
                        }
                        Err(fallback) => return Err(fallback),
                    };
                    (
                        result.0,
                        result.1,
                        result.2,
                        Some(error.to_string()),
                        Some(kind),
                    )
                }
                Err(error) => return Err(error),
            };
            diagnostics.push(GaussianOutputFitDiagnostics {
                selected_kernel: selected.covariance,
                selected_basis: selected.trend,
                fitted_provenance: fit.provenance.clone(),
                model_selection_scores: scores,
                model_selection_fit_count: fit_count,
                reused_family,
                warm_started,
                used_fallback: failure.is_some(),
                primary_failure: failure,
                primary_failure_kind: failure_kind,
                primary_search_termination: primary_work.as_ref().map(|w| w.termination),
                primary_likelihood_evaluations: primary_work.as_ref().map(|w| w.evaluations),
                primary_covariance_optimizer: primary_work.and_then(|w| w.optimizer),
                search_termination: work.termination,
                likelihood_evaluations: work.evaluations,
                negative_log_marginal_likelihood: -fit.log_marginal_likelihood,
                hyperparameters_at_bounds: fit.options.optimize_hyperparameters
                    && fit.options.optimize_noise
                    && x.nrows() > 1
                    && fit.noise_standard_deviation - fit.noise_standard_deviation_lower_bound
                        <= 1e-3 * fit.noise_standard_deviation_lower_bound,
                objective_history: work.history,
                covariance_optimizer: work.optimizer,
                basis_coefficients: Array1::from_iter(fit.beta.column(0).iter().copied()),
                basis_rank,
                response_sample_standard_deviation: spread,
                elapsed_seconds: output_start.elapsed().as_secs_f64(),
            });
            families.push(SelectedFamily {
                pair,
                used_fallback: failure_kind.is_some(),
            });
            fits.push(fit);
        }
        self.diagnostics = Some(GaussianProcessFitDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            outputs: diagnostics,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        });
        self.fitted = Some(Rc::new(fits));
        self.data = Some(Rc::new(data));
        self.families = Some(families);
        Ok(())
    }
}

/// Start the hyperparameter search of one output at its previous fitted values.
/// Only settings that are optimized and that the options leave unset change, so fixed settings keep their meaning.
/// Inputs are the selected options, the previous fit of the output, the accepted training-row count, and
/// whether the selected kernel candidate of this output is a covariance callback.
/// A single row optimizes nothing, so the options stay unchanged.
/// Output: the options, and true when at least one search coordinate now starts at its previous value.
/// The coordinates follow the rule of `gaussian_fitting::fit_output`: a covariance callback has no signal and
/// no shape coordinate, and only the rational-quadratic kernel has a shape coordinate. A setting that the
/// search does not optimize can take its previous value, but it does not make the start a warm start.
fn warm_started_options(
    mut options: GaussianProcessOptions,
    previous: &PreviousOutputFit,
    rows: usize,
    covariance_callback: bool,
) -> (GaussianProcessOptions, bool) {
    if !options.optimize_hyperparameters || rows < 2 {
        return (options, false);
    }
    let mut started = false;
    if options.optimize_length_scales && options.length_scales.is_empty() {
        options.length_scales = previous.length_scales.to_vec();
        started = true;
    }
    if options.optimize_signal && options.signal_standard_deviation.is_none() {
        options.signal_standard_deviation = previous.signal_standard_deviation;
        started |= previous.signal_standard_deviation.is_some() && !covariance_callback;
    }
    if options.optimize_noise && options.noise_standard_deviation.is_none() {
        options.noise_standard_deviation = Some(previous.noise_standard_deviation);
        started = true;
    }
    if options.optimize_shape
        && let Some(shape) = previous.rational_quadratic_alpha
    {
        options.rational_quadratic_alpha = shape;
        started |= !covariance_callback && options.kernel == GaussianKernel::RationalQuadratic;
    }
    (options, started)
}

impl SurrogateModel for GaussianProcessSurrogate {
    /// Borrow the accepted original-unit paired rows from the last successful fit.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_deref()
    }

    /// Append observations and refit `[retained rows; new rows as passed]`, as the default update does.
    /// The fit drops the nonfinite new rows, and the row record uses the coordinates of that combined matrix.
    /// So `model_selection_weights`, when set, needs one entry per combined row, retained rows first.
    /// The refit policy of the options decides whether each output keeps its previous family or starts its search
    /// at its previous values. The default policy repeats the complete fit. State changes only on success.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        let plan = self.refit_plan();
        self.fit_with_plan(x.view(), y.view(), plan.as_ref())?;
        self.updates_since_search = if plan.is_some_and(|plan| plan.reuse_family) {
            self.updates_since_search + 1
        } else {
            0
        };
        Ok(())
    }
}

/// Apply complete recovery settings without family search or recursive recovery.
fn recovery_options(options: &GaussianProcessOptions) -> GaussianProcessOptions {
    let mut result = options.clone();
    let fallback = &options.fallback_options;
    result.kernel = fallback.kernel;
    result.basis = fallback.basis;
    result.kernel_candidates = None;
    result.basis_candidates = None;
    result.length_scales = fallback.length_scales.clone();
    result.signal_standard_deviation = fallback.signal_standard_deviation;
    result.noise_standard_deviation = fallback.noise_standard_deviation;
    result.noise_standard_deviation_lower_bound = fallback.noise_standard_deviation_lower_bound;
    result.rational_quadratic_alpha = fallback.rational_quadratic_alpha;
    result.optimize_hyperparameters = fallback.optimize_hyperparameters;
    result.optimize_length_scales = fallback.optimize_length_scales;
    result.optimize_signal = fallback.optimize_signal;
    result.optimize_noise = fallback.optimize_noise;
    result.optimize_shape = fallback.optimize_shape;
    result.optimizer_starts = fallback.optimizer_starts;
    result.fit_failure_action = FitFailureAction::Error;
    result
}

/// Validate primary and nonrecursive recovery settings before invoking any fitted component.
fn validate_options(options: &GaussianProcessOptions, dimensions: usize) -> Result<()> {
    validate_numerical_options(options, dimensions)?;
    validate_numerical_options(&recovery_options(options), dimensions)?;
    if options.model_selection_folds < 2
        || options.maximum_model_selection_fits == 0
        || options
            .kernel_candidates
            .as_ref()
            .is_some_and(Vec::is_empty)
        || options.basis_candidates.as_ref().is_some_and(Vec::is_empty)
    {
        return Err(DesignOptError::InvalidInput(
            "Gaussian-process family choices must be nonempty; folds >= 2 and fit budget >= 1"
                .into(),
        ));
    }
    if options.refit_policy.family_search_interval == 0 {
        return Err(DesignOptError::InvalidInput(
            "Gaussian-process family search interval must be positive".into(),
        ));
    }
    if options.covariance_callback_rows == 0 {
        return Err(DesignOptError::InvalidInput(
            "Gaussian-process covariance callback rows must be positive".into(),
        ));
    }
    Ok(())
}

/// Require finite positive lengths, shapes, deviations, and continuous-fit controls.
fn validate_numerical_options(options: &GaussianProcessOptions, dimensions: usize) -> Result<()> {
    let positive = |value: f64| value.is_finite() && value > 0.0;
    if dimensions == 0
        || !(options.length_scales.is_empty()
            || options.length_scales.len() == 1
            || options.length_scales.len() == dimensions)
        || !options.length_scales.iter().all(|&v| positive(v))
        || ![
            options.signal_standard_deviation,
            options.noise_standard_deviation,
            options.noise_standard_deviation_lower_bound,
        ]
        .into_iter()
        .flatten()
        .all(positive)
        || !positive(options.rational_quadratic_alpha)
        || options.optimizer_starts == 0
        || options.maximum_search_iterations == 0
        || !positive(options.search_step_tolerance)
    {
        return Err(DesignOptError::InvalidInput(
            "invalid Gaussian-process dimensions, scales, deviations, shape, or optimizer controls"
                .into(),
        ));
    }
    Ok(())
}

/// Return sample deviations for finite nonempty columns. One row has zero sample spread.
fn sample_spread(values: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    let mut spread = Array1::zeros(values.ncols());
    if values.nrows() < 2 {
        return Ok(spread);
    }
    for column in 0..values.ncols() {
        let mean = values
            .column(column)
            .iter()
            .map(|v| *v / values.nrows() as f64)
            .sum::<f64>();
        spread[column] = values
            .column(column)
            .iter()
            .fold(0.0_f64, |norm, v| norm.hypot(*v - mean))
            / ((values.nrows() - 1) as f64).sqrt();
        if !spread[column].is_finite() {
            return Err(DesignOptError::InvalidInput("Gaussian-process sample deviation exceeds finite numerical range; rescale the data".into()));
        }
    }
    Ok(spread)
}

/// Standardize design columns with sample deviation. Near-constant columns remain unchanged, including their location.
fn gp_location_scale(
    values: ArrayView2<'_, f64>,
    standardize: bool,
) -> Result<(Array1<f64>, Array1<f64>)> {
    let mut center = Array1::zeros(values.ncols());
    let mut scale = Array1::ones(values.ncols());
    if !standardize {
        return Ok((center, scale));
    }
    let spread = sample_spread(values)?;
    for column in 0..values.ncols() {
        let mean = values
            .column(column)
            .iter()
            .map(|v| *v / values.nrows() as f64)
            .sum::<f64>();
        if !mean.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "design_samples cannot be standardized within the finite numerical range".into(),
            ));
        }
        if spread[column] >= f64::EPSILON.sqrt()
            && values
                .column(column)
                .iter()
                .any(|v| *v != values[[0, column]])
        {
            center[column] = mean;
            scale[column] = spread[column];
        }
    }
    Ok((center, scale))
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
            ) * options.signal_standard_deviation.unwrap_or(1.0).powi(2)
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
        let magnitude = result
            .iter()
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        let absolute_tolerance = 1e-12 * magnitude;
        for i in 0..result.nrows() {
            if result[[i, i]] < 0.0 {
                return Err(DesignOptError::InvalidInput(
                    "self covariance must have nonnegative diagonal".into(),
                ));
            }
            for j in 0..i {
                let left = result[[i, j]];
                let right = result[[j, i]];
                if (left - right).abs() > absolute_tolerance + 1e-10 * left.abs().min(right.abs()) {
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

/// Evaluate mean functions in fitting coordinates. Quadratic uses pure squares without cross products,
/// so its basis grows linearly with the dimension.
fn basis(x: ArrayView2<'_, f64>, basis: GaussianBasis) -> Result<Array2<f64>> {
    match basis {
        GaussianBasis::Zero => Ok(Array2::zeros((x.nrows(), 0))),
        GaussianBasis::Constant => Ok(Array2::ones((x.nrows(), 1))),
        GaussianBasis::Linear => Ok(linear_features(x, true)),
        GaussianBasis::Quadratic => Ok(Array2::from_shape_fn(
            (x.nrows(), 1 + 2 * x.ncols()),
            |(row, column)| {
                if column == 0 {
                    1.0
                } else if column <= x.ncols() {
                    x[[row, column - 1]]
                } else {
                    x[[row, column - 1 - x.ncols()]].powi(2)
                }
            },
        )),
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
    let distance = stable_scaled_distance(a, b, scales);
    kernel_from_distance(kernel, a, b, scales, alpha, distance)
}

/// Return the scaled Euclidean distance of two finite aligned rows with positive scales, by a `hypot` fold.
/// Each `hypot` step avoids overflow and underflow, so subnormal and huge differences stay accurate.
/// The fold keeps coordinate order. The result can be infinite when the distance exceeds the `f64` range.
fn stable_scaled_distance(
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> f64 {
    a.iter()
        .zip(b.iter())
        .zip(scales.iter())
        .fold(0.0_f64, |norm, ((&x, &y), &s)| {
            norm.hypot(scaled_difference(x, y, s))
        })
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

#[cfg(test)]
#[path = "../tests/private/gaussian_conditioning_repair.rs"]
mod repair_r1_conditioning_regressions;

/// Return the single predictive-deviation column of a one-output Gaussian process prediction.
/// A missing deviation is a numerical error, not a panic.
fn deviation_column(prediction: &Prediction) -> Result<Array1<f64>> {
    prediction
        .standard_deviation
        .as_ref()
        .map(|deviation| deviation.column(0).to_owned())
        .ok_or_else(|| {
            DesignOptError::Numerical("Gaussian process prediction has no deviation".into())
        })
}
