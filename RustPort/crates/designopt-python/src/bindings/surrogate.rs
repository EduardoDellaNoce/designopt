//! Bind native multi-output regression without inventing unavailable uncertainty.

use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, RealArrayDyn, native_error, scalar_or_vector};
use designopt_surrogate::{
    EnsembleTreeOptions, EnsembleTreeSurrogate, FitFailureAction, GaussianBasis, GaussianKernel,
    GaussianProcessOptions, GaussianProcessSurrogate, HyperparameterTermination,
    KernelRidgeOptions, KernelRidgeSurrogate, LinearOptions, LinearSurrogate, NeuralActivation,
    NeuralConnections, NeuralNetworkOptions, NeuralNetworkSurrogate, NonlinearOptions,
    NonlinearSurrogate, PolynomialOptions, PolynomialSurrogate, Prediction, PredictionModel,
    RadialBasis, RadialBasisOptions, RadialBasisSurrogate, RadialTail, RegressionKernel,
    RegressionTreeOptions, RegressionTreeSurrogate, StepwiseDirection, StepwiseFeatureCount,
    StepwiseLinearOptions, StepwiseLinearSurrogate, SupportVectorRegressionOptions,
    SupportVectorSurrogate, SurrogateModel, TrainableModel, TrainingData, UncertaintyKind,
};
use ndarray::{ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::{cell::RefCell, rc::Rc};

/// Copy predicted means and optional aligned standard deviations with an explicit convention.
#[pyclass(name = "Prediction", frozen, module = "designopt_rust")]
pub(super) struct PyPrediction {
    pub(super) inner: Prediction,
}

#[pymethods]
impl PyPrediction {
    /// Validate finite mean rows and optional finite nonnegative aligned standard deviations.
    #[new]
    #[pyo3(signature = (mean, standard_deviation=None, uncertainty_kind=None))]
    fn new(
        mean: RealArray2,
        standard_deviation: Option<RealArray2>,
        uncertainty_kind: Option<&str>,
    ) -> PyResult<Self> {
        let kind = match uncertainty_kind {
            None => None,
            Some("latent") => Some(UncertaintyKind::Latent),
            Some("response") => Some(UncertaintyKind::Response),
            _ => {
                return Err(PyValueError::new_err(
                    "uncertainty_kind must be latent, response, or None",
                ));
            }
        };
        Ok(Self {
            inner: Prediction::new(mean.0, standard_deviation.map(|array| array.0), kind)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        })
    }
    /// Return copied finite sample-by-output means.
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.mean.to_owned().into_pyarray(py)
    }
    /// Return copied available standard deviations, or None when unavailable.
    #[getter]
    fn standard_deviation<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .standard_deviation
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py))
    }
    /// Return latent, response, or None when the uncertainty convention is unavailable.
    #[getter]
    fn uncertainty_kind(&self) -> Option<&'static str> {
        self.inner.uncertainty_kind.map(|kind| match kind {
            UncertaintyKind::Latent => "latent",
            UncertaintyKind::Response => "response",
        })
    }
    /// Return selected zero-based output columns, including repeats or an empty selection.
    fn select(
        &self,
        #[pyo3(from_py_with = super::scalars::checked_extract)] indices: Vec<usize>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.select(&indices).map_err(native_error)?,
        })
    }
}

/// Keep concrete models so their distinct fit evidence remains available.
#[derive(Clone)]
pub(super) enum NativeSurrogate {
    Linear(LinearSurrogate),
    Polynomial(PolynomialSurrogate),
    Gaussian(Box<GaussianProcessSurrogate>),
    Radial(RadialBasisSurrogate),
    Kernel(KernelRidgeSurrogate),
    SupportVector(SupportVectorSurrogate),
    Tree(RegressionTreeSurrogate),
    Ensemble(EnsembleTreeSurrogate),
    Neural(NeuralNetworkSurrogate),
    Nonlinear(NonlinearSurrogate),
    Stepwise(StepwiseLinearSurrogate),
}

impl NativeSurrogate {
    /// Borrow the object-safe native training and prediction protocol.
    pub(super) fn model(&self) -> &dyn SurrogateModel {
        match self {
            Self::Linear(model) => model,
            Self::Polynomial(model) => model,
            Self::Gaussian(model) => model.as_ref(),
            Self::Radial(model) => model,
            Self::Kernel(model) => model,
            Self::SupportVector(model) => model,
            Self::Tree(model) => model,
            Self::Ensemble(model) => model,
            Self::Neural(model) => model,
            Self::Nonlinear(model) => model,
            Self::Stepwise(model) => model,
        }
    }
    /// Borrow the native model mutably for transactional fit or append-and-refit updates.
    pub(super) fn model_mut(&mut self) -> &mut dyn SurrogateModel {
        match self {
            Self::Linear(model) => model,
            Self::Polynomial(model) => model,
            Self::Gaussian(model) => model.as_mut(),
            Self::Radial(model) => model,
            Self::Kernel(model) => model,
            Self::SupportVector(model) => model,
            Self::Tree(model) => model,
            Self::Ensemble(model) => model,
            Self::Neural(model) => model,
            Self::Nonlinear(model) => model,
            Self::Stepwise(model) => model,
        }
    }
}

/// Construct a native family with explicit named controls and unchanged native defaults.
pub(super) fn construct(
    kind: &str,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<NativeSurrogate> {
    match kind {
        "linear" => {
            let mut options = LinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "include_intercept" => {
                            options.include_intercept = super::scalars::checked_extract(&value)?
                        }
                        "ridge" => options.ridge = super::scalars::checked_extract(&value)?,
                        "relative_tolerance" => {
                            options.relative_tolerance = super::scalars::checked_extract(&value)?
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown linear option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Linear(LinearSurrogate::new(options)))
        }
        "polynomial" => {
            let mut options = PolynomialOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "degree" => options.degree = super::scalars::checked_extract(&value)?,
                        "maximum_terms" => {
                            options.maximum_terms = super::scalars::checked_extract(&value)?
                        }
                        "ridge" => options.ridge = super::scalars::checked_extract(&value)?,
                        "relative_tolerance" => {
                            options.relative_tolerance = super::scalars::checked_extract(&value)?
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown polynomial option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Polynomial(PolynomialSurrogate::new(
                options,
            )))
        }
        "gaussian_process" => {
            let mut options = GaussianProcessOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "kernel" => {
                            options.kernel = match value.extract::<String>()?.as_str() {
                                "squared_exponential" => GaussianKernel::SquaredExponential,
                                "exponential" => GaussianKernel::Exponential,
                                "matern32" => GaussianKernel::Matern32,
                                "matern52" => GaussianKernel::Matern52,
                                "rational_quadratic" => GaussianKernel::RationalQuadratic,
                                _ => return Err(PyValueError::new_err("unknown Gaussian kernel")),
                            }
                        }
                        "basis" => {
                            options.basis = match value.extract::<String>()?.as_str() {
                                "zero" => GaussianBasis::Zero,
                                "constant" => GaussianBasis::Constant,
                                "linear" => GaussianBasis::Linear,
                                "quadratic" => GaussianBasis::Quadratic,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "unknown Gaussian mean basis",
                                    ));
                                }
                            }
                        }
                        "length_scales" => {
                            options.length_scales = scalar_or_vector(
                                Some(value.extract::<RealArrayDyn>()?),
                                "length_scales",
                            )?
                            .expect("a supplied array remains present")
                            .to_vec()
                        }
                        "noise" => options.noise = super::scalars::checked_extract(&value)?,
                        "rational_quadratic_alpha" => {
                            options.rational_quadratic_alpha =
                                super::scalars::checked_extract(&value)?
                        }
                        "standardize" => {
                            options.standardize = super::scalars::checked_extract(&value)?
                        }
                        "uncertainty_kind" => {
                            options.uncertainty_kind = match value.extract::<String>()?.as_str() {
                                "latent" => UncertaintyKind::Latent,
                                "response" => UncertaintyKind::Response,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "unknown Gaussian uncertainty convention",
                                    ));
                                }
                            }
                        }
                        "optimize_hyperparameters" => {
                            options.optimize_hyperparameters =
                                super::scalars::checked_extract(&value)?
                        }
                        "optimize_noise" => {
                            options.optimize_noise = super::scalars::checked_extract(&value)?
                        }
                        "optimizer_starts" => {
                            options.optimizer_starts = super::scalars::checked_extract(&value)?
                        }
                        "maximum_search_iterations" => {
                            options.maximum_search_iterations =
                                super::scalars::checked_extract(&value)?
                        }
                        "search_step_tolerance" => {
                            options.search_step_tolerance = super::scalars::checked_extract(&value)?
                        }
                        "length_scale_bounds" => {
                            options.length_scale_bounds = super::scalars::checked_extract(&value)?
                        }
                        "noise_bounds" => {
                            options.noise_bounds = super::scalars::checked_extract(&value)?
                        }
                        "retain_history" => {
                            options.retain_history = super::scalars::checked_extract(&value)?
                        }
                        "fit_failure_action" => {
                            options.fit_failure_action = match value.extract::<String>()?.as_str() {
                                "error" => FitFailureAction::Error,
                                "fallback" => FitFailureAction::Fallback,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "fit_failure_action must be error or fallback",
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown Gaussian-process option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Gaussian(Box::new(
                GaussianProcessSurrogate::new(options),
            )))
        }
        "radial_basis" => {
            let mut options = RadialBasisOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "basis" => {
                            options.basis = match value.extract::<String>()?.as_str() {
                                "gaussian" => RadialBasis::Gaussian,
                                "inverse_multiquadric" => RadialBasis::InverseMultiquadric,
                                "multiquadric" => RadialBasis::Multiquadric,
                                "linear" => RadialBasis::Linear,
                                "cubic" => RadialBasis::Cubic,
                                "thin_plate_spline" => RadialBasis::ThinPlateSpline,
                                _ => return Err(PyValueError::new_err("unknown radial basis")),
                            }
                        }
                        "tail" => {
                            options.tail = match value.extract::<String>()?.as_str() {
                                "none" => RadialTail::None,
                                "constant" => RadialTail::Constant,
                                "linear" => RadialTail::Linear,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "unknown radial polynomial tail",
                                    ));
                                }
                            }
                        }
                        "shape" => options.shape = super::scalars::checked_extract(&value)?,
                        "smoothing" => options.smoothing = super::scalars::checked_extract(&value)?,
                        "standardize" => {
                            options.standardize = super::scalars::checked_extract(&value)?
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown radial-basis option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Radial(RadialBasisSurrogate::new(options)))
        }
        "kernel_ridge" => {
            let mut settings = KernelRidgeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "alpha" => settings.alpha = checked_extract(&value)?,
                        "gamma" => settings.gamma = checked_extract(&value)?,
                        "degree" => settings.degree = checked_extract(&value)?,
                        "coefficient" => settings.coefficient = checked_extract(&value)?,
                        "standardize" => settings.standardize = checked_extract(&value)?,
                        "kernel" => settings.kernel = parse_regression_kernel(&value)?,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown kernel_ridge option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Kernel(KernelRidgeSurrogate::new(settings)))
        }
        "support_vector_regression" => {
            let mut settings = SupportVectorRegressionOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "c" => settings.c = checked_extract(&value)?,
                        "epsilon" => settings.epsilon = checked_extract(&value)?,
                        "gamma" => settings.gamma = checked_extract(&value)?,
                        "degree" => settings.degree = checked_extract(&value)?,
                        "coefficient" => settings.coefficient = checked_extract(&value)?,
                        "standardize" => settings.standardize = checked_extract(&value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(&value)?
                        }
                        "objective_tolerance" => {
                            settings.objective_tolerance = checked_extract(&value)?
                        }
                        "allow_nonconvergence" => {
                            settings.allow_nonconvergence = checked_extract(&value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(&value)?,
                        "kernel" => settings.kernel = parse_regression_kernel(&value)?,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown support_vector_regression option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::SupportVector(SupportVectorSurrogate::new(
                settings,
            )))
        }
        "regression_tree" => {
            let mut settings = RegressionTreeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "maximum_depth" => settings.maximum_depth = checked_extract(&value)?,
                        "minimum_samples_split" => {
                            settings.minimum_samples_split = checked_extract(&value)?
                        }
                        "minimum_samples_leaf" => {
                            settings.minimum_samples_leaf = checked_extract(&value)?
                        }
                        "maximum_features" => settings.maximum_features = checked_extract(&value)?,
                        "minimum_impurity_decrease" => {
                            settings.minimum_impurity_decrease = checked_extract(&value)?
                        }
                        "seed" => settings.seed = checked_extract(&value)?,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown regression_tree option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Tree(RegressionTreeSurrogate::new(
                settings,
            )))
        }
        "neural_network" => {
            let mut settings = NeuralNetworkOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "hidden_layer_sizes" => {
                            settings.hidden_layer_sizes = checked_extract(&value)?
                        }
                        "standardize_inputs" => {
                            settings.standardize_inputs = checked_extract(&value)?
                        }
                        "standardize_outputs" => {
                            settings.standardize_outputs = checked_extract(&value)?
                        }
                        "l2_regularization" => {
                            settings.l2_regularization = checked_extract(&value)?
                        }
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(&value)?
                        }
                        "gradient_tolerance" => {
                            settings.gradient_tolerance = checked_extract(&value)?
                        }
                        "loss_tolerance" => settings.loss_tolerance = checked_extract(&value)?,
                        "initial_weight_scale" => {
                            settings.initial_weight_scale = checked_extract(&value)?
                        }
                        "seed" => settings.seed = checked_extract(&value)?,
                        "memory" => settings.memory = checked_extract(&value)?,
                        "maximum_parameters" => {
                            settings.maximum_parameters = checked_extract(&value)?
                        }
                        "initialize_output_least_squares" => {
                            settings.initialize_output_least_squares = checked_extract(&value)?
                        }
                        "allow_nonconvergence" => {
                            settings.allow_nonconvergence = checked_extract(&value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(&value)?,
                        "activation" => {
                            settings.activation = match value.extract::<String>()?.as_str() {
                                "tanh" => NeuralActivation::Tanh,
                                "logistic" => NeuralActivation::Logistic,
                                "relu" => NeuralActivation::Relu,
                                "identity" => NeuralActivation::Identity,
                                _ => {
                                    return Err(PyValueError::new_err("unknown neural activation"));
                                }
                            }
                        }
                        "connections" => {
                            settings.connections = match value.extract::<String>()?.as_str() {
                                "feed_forward" => NeuralConnections::FeedForward,
                                "cascade_forward" => NeuralConnections::CascadeForward,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "unknown neural connections",
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown neural_network option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Neural(NeuralNetworkSurrogate::new(
                settings,
            )))
        }
        "nonlinear" => {
            let mut settings = NonlinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "initial_parameters" => {
                            settings.initial_parameters = checked_extract(&value)?
                        }
                        "parameter_bounds" => settings.parameter_bounds = checked_extract(&value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(&value)?
                        }
                        "gradient_tolerance" => {
                            settings.gradient_tolerance = checked_extract(&value)?
                        }
                        "step_tolerance" => settings.step_tolerance = checked_extract(&value)?,
                        "loss_tolerance" => settings.loss_tolerance = checked_extract(&value)?,
                        "initial_damping" => settings.initial_damping = checked_extract(&value)?,
                        "difference_step" => settings.difference_step = checked_extract(&value)?,
                        "retain_history" => settings.retain_history = checked_extract(&value)?,
                        "fit_failure_action" => {
                            settings.fit_failure_action = parse_failure_action(&value)?
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown nonlinear option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Nonlinear(NonlinearSurrogate::new(
                settings,
            )))
        }
        "stepwise_linear" => {
            let mut settings = StepwiseLinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "tolerance" => settings.tolerance = checked_extract(&value)?,
                        "folds" => settings.folds = checked_extract(&value)?,
                        "shuffle" => settings.shuffle = checked_extract(&value)?,
                        "seed" => settings.seed = checked_extract(&value)?,
                        "standardize" => settings.standardize = checked_extract(&value)?,
                        "maximum_iterations" => {
                            settings.maximum_iterations = checked_extract(&value)?
                        }
                        "maximum_model_fits" => {
                            settings.maximum_model_fits = checked_extract(&value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(&value)?,
                        "direction" => {
                            settings.direction = match value.extract::<String>()?.as_str() {
                                "forward" => StepwiseDirection::Forward,
                                "backward" => StepwiseDirection::Backward,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "direction must be forward or backward",
                                    ));
                                }
                            }
                        }
                        "number_features" => {
                            settings.number_features = if let Ok(name) = value.extract::<String>() {
                                if name != "auto" {
                                    return Err(PyValueError::new_err(
                                        "number_features string must be auto",
                                    ));
                                }
                                StepwiseFeatureCount::Auto
                            } else if let Ok(count) = checked_extract::<usize>(&value) {
                                StepwiseFeatureCount::Count(count)
                            } else {
                                StepwiseFeatureCount::Fraction(checked_extract(&value)?)
                            }
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown stepwise_linear option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Stepwise(StepwiseLinearSurrogate::new(
                settings,
            )))
        }
        "ensemble_tree" => {
            let mut settings = EnsembleTreeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "trees" => settings.trees = checked_extract(&value)?,
                        "bootstrap" => settings.bootstrap = checked_extract(&value)?,
                        "seed" => settings.seed = checked_extract(&value)?,
                        "tree" => {
                            let dictionary = value.cast::<PyDict>()?;
                            let NativeSurrogate::Tree(tree) =
                                construct("regression_tree", Some(dictionary))?
                            else {
                                unreachable!()
                            };
                            settings.tree = tree.options;
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown ensemble_tree option: {name}"
                            )));
                        }
                    }
                }
            }
            Ok(NativeSurrogate::Ensemble(EnsembleTreeSurrogate::new(
                settings,
            )))
        }
        _ => Err(PyValueError::new_err("unknown native surrogate kind")),
    }
}

/// Fit, predict, and update a native sample-major multi-output regression model.
///
/// Kind selects a native regression family. Named
/// options retain native defaults when omitted. Nonfinite paired training rows
/// are filtered natively. Queries must be finite. Failed fits preserve the last
/// successful model. Missing predictive uncertainty remains None, never zero.
/// Models stay on their creating Python thread. Callback arguments are owned copies.
#[pyclass(name = "Surrogate", unsendable, module = "designopt_rust")]
pub(super) struct PySurrogate {
    pub(super) inner: NativeSurrogate,
    pub(super) errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PySurrogate {
    /// Construct an unfitted native family; numerical options are checked during fitting.
    #[new]
    #[pyo3(signature = (kind="linear", *, options=None, covariance=None, trend=None, response=None, jacobian=None))]
    fn new(
        kind: &str,
        options: Option<&Bound<'_, PyDict>>,
        covariance: Option<Py<PyAny>>,
        trend: Option<Py<PyAny>>,
        response: Option<Py<PyAny>>,
        jacobian: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = construct(kind, options)?;
        let errors = Rc::new(RefCell::new(None));
        if covariance.is_some() || trend.is_some() {
            let NativeSurrogate::Gaussian(model) = &mut inner else {
                return Err(PyValueError::new_err(
                    "covariance and trend require gaussian_process",
                ));
            };
            if let Some(callback) = covariance {
                let failures = errors.clone();
                **model = (**model)
                    .clone()
                    .with_covariance(
                        "python_covariance",
                        move |left: ArrayView2<'_, f64>,
                              right: ArrayView2<'_, f64>,
                              scales: ArrayView1<'_, f64>| {
                            Python::attach(|py| {
                                let result = callback
                                    .call1(
                                        py,
                                        (
                                            left.to_owned().into_pyarray(py),
                                            right.to_owned().into_pyarray(py),
                                            scales.to_owned().into_pyarray(py),
                                        ),
                                    )
                                    .and_then(|value| value.extract::<RealArray2>(py));
                                match result {
                                    Ok(value) => Ok(value.0),
                                    Err(error) => super::callback_failure(&failures, error),
                                }
                            })
                        },
                    )
                    .map_err(native_error)?;
            }
            if let Some(callback) = trend {
                let failures = errors.clone();
                **model = (**model)
                    .clone()
                    .with_trend("python_trend", move |samples: ArrayView2<'_, f64>| {
                        Python::attach(|py| {
                            match callback
                                .call1(py, (samples.to_owned().into_pyarray(py),))
                                .and_then(|value| value.extract::<RealArray2>(py))
                            {
                                Ok(value) => Ok(value.0),
                                Err(error) => super::callback_failure(&failures, error),
                            }
                        })
                    })
                    .map_err(native_error)?;
            }
        }
        if response.is_some() || jacobian.is_some() {
            let NativeSurrogate::Nonlinear(model) = &mut inner else {
                return Err(PyValueError::new_err(
                    "response and jacobian require nonlinear",
                ));
            };
            let callback =
                response.ok_or_else(|| PyValueError::new_err("jacobian requires response"))?;
            let failures = errors.clone();
            let response: designopt_surrogate::NonlinearResponse =
                Rc::new(move |parameters, samples| {
                    Python::attach(|py| {
                        match callback
                            .call1(
                                py,
                                (
                                    parameters.to_owned().into_pyarray(py),
                                    samples.to_owned().into_pyarray(py),
                                ),
                            )
                            .and_then(|value| value.extract::<RealArray1>(py))
                        {
                            Ok(value) => Ok(value.0),
                            Err(error) => super::callback_failure(&failures, error),
                        }
                    })
                });
            let jacobian: Option<designopt_surrogate::NonlinearJacobian> =
                jacobian.map(|callback| {
                    let failures = errors.clone();
                    Rc::new(
                        move |parameters: ArrayView1<'_, f64>, samples: ArrayView2<'_, f64>| {
                            Python::attach(|py| {
                                match callback
                                    .call1(
                                        py,
                                        (
                                            parameters.to_owned().into_pyarray(py),
                                            samples.to_owned().into_pyarray(py),
                                        ),
                                    )
                                    .and_then(|value| value.extract::<RealArray2>(py))
                                {
                                    Ok(value) => Ok(value.0),
                                    Err(error) => super::callback_failure(&failures, error),
                                }
                            })
                        },
                    ) as designopt_surrogate::NonlinearJacobian
                });
            *model = NonlinearSurrogate::with_response(model.options.clone(), response, jacobian);
        }
        Ok(Self { inner, errors })
    }

    /// Return the selected native family name.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            NativeSurrogate::Linear(_) => "linear",
            NativeSurrogate::Polynomial(_) => "polynomial",
            NativeSurrogate::Gaussian(_) => "gaussian_process",
            NativeSurrogate::Radial(_) => "radial_basis",
            NativeSurrogate::Kernel(_) => "kernel_ridge",
            NativeSurrogate::SupportVector(_) => "support_vector_regression",
            NativeSurrogate::Tree(_) => "regression_tree",
            NativeSurrogate::Neural(_) => "neural_network",
            NativeSurrogate::Nonlinear(_) => "nonlinear",
            NativeSurrogate::Stepwise(_) => "stepwise_linear",
            NativeSurrogate::Ensemble(_) => "ensemble_tree",
        }
    }

    /// Replace the fit from paired matrices and optional nonnegative row weights.
    /// Unsupported weighted fitting returns an error; weights are never ignored.
    #[pyo3(signature = (samples, measures, *, weights=None))]
    fn fit(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.errors.borrow_mut().take();
        let result = self.inner.model_mut().fit_weighted(
            samples.as_array(),
            measures.as_array(),
            weights.as_ref().map(|array| array.as_array()),
        );
        self.finish(result)
    }

    /// Append paired observations and refit, preserving prior state if fitting fails.
    /// Supplied weights cover retained-then-new rows before filtering the new rows.
    #[pyo3(signature = (samples, measures, *, combined_weights=None))]
    fn update(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        combined_weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.errors.borrow_mut().take();
        let result = match combined_weights {
            Some(weights) => self.inner.model_mut().update_weighted(
                samples.as_array(),
                measures.as_array(),
                weights.as_array(),
            ),
            None => self
                .inner
                .model_mut()
                .update(samples.as_array(), measures.as_array()),
        };
        self.finish(result)
    }

    /// Predict finite query rows, optionally selecting latent uncertainty or output columns.
    #[pyo3(signature = (samples, *, latent=false, outputs=None))]
    fn predict(
        &self,
        samples: RealArray2,
        #[pyo3(from_py_with = super::scalars::checked_extract)] latent: bool,
        #[pyo3(from_py_with = super::scalars::checked_extract)] outputs: Option<Vec<usize>>,
    ) -> PyResult<PyPrediction> {
        self.errors.borrow_mut().take();
        let model = self.inner.model();
        let result = if latent {
            model.predict_latent(samples.as_array())
        } else if let Some(outputs) = &outputs {
            model.predict_selected(samples.as_array(), outputs)
        } else {
            model.predict(samples.as_array())
        };
        let prediction = self.finish(result)?;
        let prediction = if latent {
            match outputs {
                Some(outputs) => prediction.select(&outputs).map_err(native_error)?,
                None => prediction,
            }
        } else {
            prediction
        };
        Ok(PyPrediction { inner: prediction })
    }

    /// Fit correlated observation weights for the linear family only.
    fn fit_generalized(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        weight_matrix: RealArray2,
    ) -> PyResult<()> {
        match &mut self.inner {
            NativeSurrogate::Linear(model) => model
                .fit_generalized(
                    samples.as_array(),
                    measures.as_array(),
                    weight_matrix.as_array(),
                )
                .map_err(native_error),
            _ => Err(PyValueError::new_err(
                "generalized least squares requires kind=linear",
            )),
        }
    }

    /// Return copied accepted training data and filtering evidence, or None before fitting.
    #[getter]
    fn training_data<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .model()
            .training_data()
            .map(|data| {
                let item = PyDict::new(py);
                item.set_item("samples", data.samples.to_owned().into_pyarray(py))?;
                item.set_item("measures", data.measures.to_owned().into_pyarray(py))?;
                item.set_item(
                    "sample_weights",
                    data.sample_weights
                        .as_ref()
                        .map(|array| array.to_owned().into_pyarray(py)),
                )?;
                item.set_item("accepted_rows", &data.accepted_rows)?;
                item.set_item("discarded_rows", data.discarded_rows)?;
                Ok(item)
            })
            .transpose()
    }

    /// Return fitted linear or polynomial coefficients, or None for unavailable families or unfitted models.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        match &self.inner {
            NativeSurrogate::Linear(model) => model.coefficients(),
            NativeSurrogate::Polynomial(model) => model.coefficients(),
            _ => None,
        }
        .map(|array| array.to_owned().into_pyarray(py))
    }

    /// Return polynomial monomial powers, or None outside a fitted polynomial model.
    #[getter]
    fn exponents<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<u32>>> {
        match &self.inner {
            NativeSurrogate::Polynomial(model) => model
                .exponents()
                .map(|array| array.to_owned().into_pyarray(py)),
            _ => None,
        }
    }

    /// Return fitted per-output stepwise input columns, or None before fitting or for another family.
    #[getter]
    fn selected_features(&self) -> Option<Vec<Vec<usize>>> {
        let NativeSurrogate::Stepwise(model) = &self.inner else {
            return None;
        };
        let data = model.training_data()?;
        Some(
            (0..data.measures.ncols())
                .map(|index| model.selected_features(index).unwrap_or(&[]).to_vec())
                .collect(),
        )
    }

    /// Return fitted Gaussian component names and callback serialization availability, or None for another family.
    #[getter]
    fn provenance<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return Ok(None);
        };
        let result = PyDict::new(py);
        result.set_item("configured", evidence(py, &model.configured_provenance())?)?;
        result.set_item(
            "fitted",
            model
                .fitted_provenance()
                .map(|value| evidence(py, value))
                .transpose()?,
        )?;
        Ok(Some(result))
    }

    /// Return fitted Gaussian length scales, or None when unavailable.
    #[getter]
    fn fitted_length_scales<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.inner {
            NativeSurrogate::Gaussian(model) => model
                .fitted_length_scales()
                .map(|array| array.to_owned().into_pyarray(py)),
            _ => None,
        }
    }

    /// Return fitted Gaussian noise variance in fitted response units, or None when unavailable.
    #[getter]
    fn fitted_noise(&self) -> Option<f64> {
        match &self.inner {
            NativeSurrogate::Gaussian(model) => model.fitted_noise(),
            _ => None,
        }
    }

    /// Return native fit evidence, including fallback and search termination for Gaussian processes.
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let item = PyDict::new(py);
        match &self.inner {
            NativeSurrogate::Linear(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("basis_terms", record.basis_terms)?;
                item.set_item("rank", record.rank)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeSurrogate::Polynomial(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("basis_terms", record.basis_terms)?;
                item.set_item("rank", record.rank)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeSurrogate::Radial(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("system_rank", record.system_rank)?;
                item.set_item("system_size", record.system_size)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeSurrogate::Gaussian(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("used_fallback", record.used_fallback)?;
                item.set_item("primary_failure", &record.primary_failure)?;
                item.set_item(
                    "primary_search_termination",
                    record.primary_search_termination.map(termination_name),
                )?;
                item.set_item(
                    "primary_likelihood_evaluations",
                    record.primary_likelihood_evaluations,
                )?;
                item.set_item(
                    "search_termination",
                    match record.search_termination {
                        HyperparameterTermination::Fixed => "fixed",
                        HyperparameterTermination::StepTolerance => "step_tolerance",
                        HyperparameterTermination::IterationLimit => "iteration_limit",
                        HyperparameterTermination::NumericalFailure => "numerical_failure",
                        HyperparameterTermination::OptimizerConverged => "optimizer_converged",
                        HyperparameterTermination::OptimizerNonconvergence => {
                            "optimizer_nonconvergence"
                        }
                    },
                )?;
                item.set_item("likelihood_evaluations", record.likelihood_evaluations)?;
                item.set_item(
                    "negative_log_marginal_likelihood",
                    record.negative_log_marginal_likelihood,
                )?;
                item.set_item(
                    "hyperparameters_at_bounds",
                    record.hyperparameters_at_bounds,
                )?;
                item.set_item("objective_history", &record.objective_history)?;
                item.set_item(
                    "covariance_optimizer",
                    record
                        .covariance_optimizer
                        .as_ref()
                        .map(|value| super::gaussian_optimizer::diagnostics_result(py, value))
                        .transpose()?,
                )?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeSurrogate::Kernel(model) => {
                let Some(rank) = model.numerical_rank else {
                    return Ok(None);
                };
                item.set_item("numerical_rank", rank)?;
            }
            NativeSurrogate::Tree(model) => {
                if model.training_data().is_none() {
                    return Ok(None);
                }
                item.set_item("node_counts", &model.node_counts)?;
            }
            NativeSurrogate::Ensemble(model) => {
                if model.training_data().is_none() {
                    return Ok(None);
                }
                item.set_item("trees_per_output", model.options.trees)?;
            }
            NativeSurrogate::SupportVector(model) => {
                if model.training_data().is_none() {
                    return Ok(None);
                }
                item.set_item("outputs", evidence(py, &model.diagnostics)?)?;
            }
            NativeSurrogate::Neural(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.update(evidence(py, record)?.cast::<PyDict>()?.as_mapping())?;
            }
            NativeSurrogate::Nonlinear(model) => {
                if model.training_data().is_none() {
                    return Ok(None);
                }
                item.set_item("outputs", evidence(py, &model.diagnostics)?)?;
                item.set_item("elapsed_seconds", model.elapsed_seconds)?;
            }
            NativeSurrogate::Stepwise(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.update(evidence(py, record)?.cast::<PyDict>()?.as_mapping())?;
            }
        }
        item.set_item("kind", self.kind())?;
        Ok(Some(item))
    }
}

impl PySurrogate {
    /// Restore the first Python callback error, including its original instance and traceback.
    pub(super) fn finish<T>(&self, result: designopt_core::Result<T>) -> PyResult<T> {
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        result.map_err(native_error)
    }

    /// Wrap a fitted native family and its shared callback exception slot.
    pub(super) fn from_native(inner: NativeSurrogate, errors: Rc<RefCell<Option<PyErr>>>) -> Self {
        Self { inner, errors }
    }
}

impl PredictionModel for NativeSurrogate {
    /// Predict finite rows using the selected native family's protocol.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.model().predict(samples)
    }
    /// Return the selected family's latent convention where available.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.model().predict_latent(samples)
    }
}
impl TrainableModel for NativeSurrogate {
    /// Forward the intact quadratic matrix to the actual native family's capability; unsupported families retain the default error.
    fn fit_generalized(
        &mut self,
        samples: ndarray::ArrayView2<'_, f64>,
        measures: ndarray::ArrayView2<'_, f64>,
        weight_matrix: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut()
            .fit_generalized(samples, measures, weight_matrix)
    }

    /// Replace a fit from paired sample-major matrices.
    fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut().fit(x, y)
    }
    /// Preserve explicit row weights at the selected native fit boundary.
    fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> designopt_core::Result<()> {
        self.model_mut().fit_weighted(x, y, weights)
    }
    /// Return native predictor-count evidence for adjusted R-squared.
    fn n_predictors(&self) -> Option<usize> {
        self.model().n_predictors()
    }
}
impl SurrogateModel for NativeSurrogate {
    /// Borrow accepted paired observations retained by the selected family.
    fn training_data(&self) -> Option<&TrainingData> {
        self.model().training_data()
    }
}

/// Convert finite scalar fit diagnostics and named enums without changing absent evidence.
pub(super) fn evidence<'py>(
    py: Python<'py>,
    value: &impl serde::Serialize,
) -> PyResult<Bound<'py, PyAny>> {
    let json = serde_json::to_string(value)
        .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
    PyModule::import(py, "json")?.call_method1("loads", (json,))
}

/// Parse a native regression kernel without changing kernel-specific numerical restrictions.
fn parse_regression_kernel(value: &Bound<'_, PyAny>) -> PyResult<RegressionKernel> {
    match value.extract::<String>()?.as_str() {
        "linear" => Ok(RegressionKernel::Linear),
        "radial_basis" => Ok(RegressionKernel::RadialBasis),
        "polynomial" => Ok(RegressionKernel::Polynomial),
        "sigmoid" => Ok(RegressionKernel::Sigmoid),
        _ => Err(PyValueError::new_err("unknown regression kernel")),
    }
}

/// Parse the explicit numerical recovery policy.
fn parse_failure_action(value: &Bound<'_, PyAny>) -> PyResult<FitFailureAction> {
    match value.extract::<String>()?.as_str() {
        "error" => Ok(FitFailureAction::Error),
        "fallback" => Ok(FitFailureAction::Fallback),
        _ => Err(PyValueError::new_err(
            "fit_failure_action must be error or fallback",
        )),
    }
}

/// Name a native Gaussian hyperparameter termination.
fn termination_name(value: HyperparameterTermination) -> &'static str {
    match value {
        HyperparameterTermination::Fixed => "fixed",
        HyperparameterTermination::StepTolerance => "step_tolerance",
        HyperparameterTermination::IterationLimit => "iteration_limit",
        HyperparameterTermination::NumericalFailure => "numerical_failure",
        HyperparameterTermination::OptimizerConverged => "optimizer_converged",
        HyperparameterTermination::OptimizerNonconvergence => "optimizer_nonconvergence",
    }
}

/// Register native predictions and mutable trainable regression models.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPrediction>()?;
    module.add_class::<PySurrogate>()?;
    Ok(())
}
