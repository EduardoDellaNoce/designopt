//! Bind native multi-output regression without inventing unavailable uncertainty.

use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_surrogate::{
    EnsembleTreeOptions, EnsembleTreeSurrogate, FitFailureAction, ForestStreams,
    GaussianProcessSurrogate, KernelRidgeOptions, KernelRidgeSurrogate, LinearOptions,
    LinearSurrogate, NeuralActivation, NeuralConnections, NeuralNetworkOptions,
    NeuralNetworkSurrogate, NonlinearInitialParameters, NonlinearOptions, NonlinearSurrogate,
    PolynomialOptions, PolynomialSurrogate, Prediction, PredictionModel, RadialBasis,
    RadialBasisOptions, RadialBasisSurrogate, RadialTail, RegressionKernel, RegressionTreeOptions,
    RegressionTreeSurrogate, StepwiseLinearOptions, StepwiseLinearSurrogate, StepwiseScreening,
    StepwiseUpper, SupportVectorRegressionOptions, SupportVectorSurrogate, SurrogateModel,
    TrainableModel, TrainingData, UncertaintyKind,
};
use designopt_surrogate::{GaussianBasisCandidate, GaussianKernelCandidate};
use designopt_surrogate::{
    RandomFeatureKernelOptions, RandomFeatureKernelSurrogate, RegressionFactoryFamily,
    RegressionFactoryOptions, RegressionFactorySearch, RegressionFactorySurrogate,
};
use ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::{cell::RefCell, rc::Rc};

/// Copy predicted means and optional aligned standard deviations with an explicit convention.
#[pyclass(name = "Prediction", frozen, module = "designoptrs")]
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
    // Boxed, as the Gaussian and factory families are: the validation fields made it the largest variant.
    Neural(Box<NeuralNetworkSurrogate>),
    Nonlinear(NonlinearSurrogate),
    Stepwise(StepwiseLinearSurrogate),
    RandomFeature(Box<RandomFeatureKernelSurrogate>),
    Factory(Box<RegressionFactorySurrogate>),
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
            Self::Neural(model) => model.as_ref(),
            Self::Nonlinear(model) => model,
            Self::Stepwise(model) => model,
            Self::RandomFeature(model) => model.as_ref(),
            Self::Factory(model) => model.as_ref(),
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
            Self::Neural(model) => model.as_mut(),
            Self::Nonlinear(model) => model,
            Self::Stepwise(model) => model,
            Self::RandomFeature(model) => model.as_mut(),
            Self::Factory(model) => model.as_mut(),
        }
    }
}

/// Canonical names of `neural activation`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const NEURAL_ACTIVATION_NAMES: &[&str] = &["tanh", "logistic", "relu", "identity"];

/// Canonical names of `neural connections`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const NEURAL_CONNECTIONS_NAMES: &[&str] = &["feed-forward", "cascade-forward"];

/// Canonical names of `radial basis`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RADIAL_BASIS_NAMES: &[&str] = &[
    "gaussian",
    "inverse-multiquadric",
    "multiquadric",
    "linear",
    "cubic",
    "thin-plate-spline",
];

/// Canonical names of `radial polynomial tail`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RADIAL_POLYNOMIAL_TAIL_NAMES: &[&str] = &["none", "constant", "linear"];

/// Canonical names of `surrogate kind`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SURROGATE_KIND_NAMES: &[&str] = &[
    "linear",
    "polynomial",
    "gaussian-process",
    "radial-basis",
    "kernel-ridge",
    "support-vector-regression",
    "regression-tree",
    "neural-network",
    "nonlinear",
    "stepwise-linear",
    "random-feature-kernel",
    "regression-factory",
    "ensemble-tree",
];

/// Construct a native family with explicit named controls and unchanged native defaults.
pub(super) fn construct(
    kind: &str,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<NativeSurrogate> {
    match designopt_core::choice!(kind, SURROGATE_KIND_NAMES) {
        Some("linear") => {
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
        Some("polynomial") => {
            let mut options = PolynomialOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "degree" => options.degree = super::scalars::checked_extract(&value)?,
                        "maximum_terms" => {
                            options.maximum_terms = super::scalars::checked_extract(&value)?
                        }
                        "maximum_feature_bytes" => {
                            options.maximum_feature_bytes = checked_extract(&value)?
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
        Some("gaussian-process") => super::gaussian_optimizer::construct_model(dictionary),
        Some("radial-basis") => {
            let mut options = RadialBasisOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "basis" => {
                            options.basis = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                RADIAL_BASIS_NAMES
                            ) {
                                Some("gaussian") => RadialBasis::Gaussian,
                                Some("inverse-multiquadric") => RadialBasis::InverseMultiquadric,
                                Some("multiquadric") => RadialBasis::Multiquadric,
                                Some("linear") => RadialBasis::Linear,
                                Some("cubic") => RadialBasis::Cubic,
                                Some("thin-plate-spline") => RadialBasis::ThinPlateSpline,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        designopt_core::choice_names::unknown_choice(
                                            "radial basis",
                                            &value.to_string(),
                                            RADIAL_BASIS_NAMES,
                                        ),
                                    ));
                                }
                            }
                        }
                        "tail" => {
                            options.tail = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                RADIAL_POLYNOMIAL_TAIL_NAMES
                            ) {
                                Some("none") => RadialTail::None,
                                Some("constant") => RadialTail::Constant,
                                Some("linear") => RadialTail::Linear,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        designopt_core::choice_names::unknown_choice(
                                            "radial polynomial tail",
                                            &value.to_string(),
                                            RADIAL_POLYNOMIAL_TAIL_NAMES,
                                        ),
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
        Some("kernel-ridge") => {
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
        Some("support-vector-regression") => {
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
                        "tolerance" => settings.tolerance = checked_extract(&value)?,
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
        Some("regression-tree") => {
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
        Some("neural-network") => {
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
                        "initialize_output_least_squares" => {
                            settings.initialize_output_least_squares = checked_extract(&value)?
                        }
                        "allow_nonconvergence" => {
                            settings.allow_nonconvergence = checked_extract(&value)?
                        }
                        "retain_history" => settings.retain_history = checked_extract(&value)?,
                        // Held-out share in [0, 1) for early stopping; zero (default) keeps every row for training.
                        "validation_fraction" => {
                            settings.validation_fraction = checked_extract(&value)?
                        }
                        // Positive count of recorded iterates without a new lowest validation loss.
                        "validation_patience" => {
                            settings.validation_patience = checked_extract(&value)?
                        }
                        "activation" => {
                            settings.activation = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                NEURAL_ACTIVATION_NAMES
                            ) {
                                Some("tanh") => NeuralActivation::Tanh,
                                Some("logistic") => NeuralActivation::Logistic,
                                Some("relu") => NeuralActivation::Relu,
                                Some("identity") => NeuralActivation::Identity,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        designopt_core::choice_names::unknown_choice(
                                            "neural activation",
                                            &value.to_string(),
                                            NEURAL_ACTIVATION_NAMES,
                                        ),
                                    ));
                                }
                            }
                        }
                        "connections" => {
                            settings.connections = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                NEURAL_CONNECTIONS_NAMES
                            ) {
                                Some("feed-forward") => NeuralConnections::FeedForward,
                                Some("cascade-forward") => NeuralConnections::CascadeForward,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        designopt_core::choice_names::unknown_choice(
                                            "neural connections",
                                            &value.to_string(),
                                            NEURAL_CONNECTIONS_NAMES,
                                        ),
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
            if settings.connections == NeuralConnections::CascadeForward
                && !dictionary
                    .map(|d| d.contains("l2_regularization"))
                    .transpose()?
                    .unwrap_or(false)
            {
                settings.l2_regularization = 0.0;
            }
            Ok(NativeSurrogate::Neural(Box::new(
                NeuralNetworkSurrogate::new(settings),
            )))
        }
        Some("nonlinear") => {
            let mut settings = NonlinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "initial_parameters" => {
                            // A list of float lists gives one start per output, in output order. One float
                            // list: empty keeps the automatic start, a nonempty list is shared by every output.
                            settings.initial_parameters = if nested_sequence(&value)? {
                                NonlinearInitialParameters::PerOutput(checked_extract(&value)?)
                            } else {
                                let start: Vec<f64> = checked_extract(&value)?;
                                if start.is_empty() {
                                    NonlinearInitialParameters::Automatic
                                } else {
                                    NonlinearInitialParameters::Shared(start)
                                }
                            };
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
        Some("stepwise-linear") => {
            let mut settings = StepwiseLinearOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "p_enter" => settings.p_enter = checked_extract(&value)?,
                        "p_remove" => settings.p_remove = checked_extract(&value)?,
                        "retain_history" => settings.retain_history = checked_extract(&value)?,
                        "workers" => settings.workers = worker_count(&value)?,
                        "upper" => {
                            settings.upper = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                ["linear", "interactions"]
                            ) {
                                Some("linear") => StepwiseUpper::Linear,
                                Some("interactions") => StepwiseUpper::Interactions,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "upper must be linear or interactions",
                                    ));
                                }
                            }
                        }
                        "screening" => {
                            settings.screening = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                ["refit", "projection"]
                            ) {
                                Some("refit") => StepwiseScreening::Refit,
                                Some("projection") => StepwiseScreening::Projection,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "screening must be refit or projection",
                                    ));
                                }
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
            if !(0.0 < settings.p_enter
                && settings.p_enter < settings.p_remove
                && settings.p_remove < 1.0)
            {
                return Err(PyValueError::new_err(
                    "stepwise thresholds require 0 < p_enter < p_remove < 1",
                ));
            }
            Ok(NativeSurrogate::Stepwise(StepwiseLinearSurrogate::new(
                settings,
            )))
        }
        Some("random-feature-kernel") => Ok(NativeSurrogate::RandomFeature(Box::new(
            RandomFeatureKernelSurrogate::new(random_feature_options(dictionary)?),
        ))),
        Some("regression-factory") => regression_factory(dictionary),
        Some("ensemble-tree") => {
            let mut settings = EnsembleTreeOptions::default();
            if let Some(dictionary) = dictionary {
                for (key, value) in dictionary {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "trees" => settings.trees = checked_extract(&value)?,
                        "bootstrap" => settings.bootstrap = checked_extract(&value)?,
                        "seed" => settings.seed = checked_extract(&value)?,
                        "workers" => settings.workers = worker_count(&value)?,
                        "streams" => {
                            settings.streams = match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                ["shared", "per-tree"]
                            ) {
                                Some("shared") => ForestStreams::Shared,
                                Some("per-tree") => ForestStreams::PerTree,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "forest streams must be shared or per-tree",
                                    ));
                                }
                            }
                        }
                        "tree" => {
                            let dictionary = value.cast::<PyDict>()?;
                            let NativeSurrogate::Tree(tree) =
                                construct("regression-tree", Some(dictionary))?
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
        _ => Err(PyValueError::new_err(
            designopt_core::choice_names::unknown_choice(
                "surrogate kind",
                kind,
                SURROGATE_KIND_NAMES,
            ),
        )),
    }
}

/// Parse the positive thread count of a native model option named `workers`. Zero is a ValueError.
/// The threads run native fitting only. They hold no Python object.
pub(super) fn worker_count(
    value: &Bound<'_, PyAny>,
) -> PyResult<designopt_core::parallel::WorkerCount> {
    designopt_core::parallel::WorkerCount::new(checked_extract(value)?)
        .ok_or_else(|| PyValueError::new_err("workers must be a positive thread count"))
}

/// Parse the distinct epsilon-insensitive random-feature learner, leaving kernel ridge options unchanged.
fn random_feature_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<RandomFeatureKernelOptions> {
    let mut settings = RandomFeatureKernelOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "kernel_scale" => settings.kernel_scale = checked_extract(&value)?,
                "n_components" => settings.n_components = checked_extract(&value)?,
                "regularization" => settings.regularization = checked_extract(&value)?,
                "epsilon" => settings.epsilon = checked_extract(&value)?,
                "maximum_iterations" => settings.maximum_iterations = checked_extract(&value)?,
                "tolerance" => settings.tolerance = checked_extract(&value)?,
                "seed" => settings.seed = checked_extract(&value)?,
                "retain_history" => settings.retain_history = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown random_feature_kernel option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Construct one supported factory base family from complete native estimator options.
fn factory_family(
    kind: &str,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<RegressionFactoryFamily> {
    let kind = designopt_core::choice!(
        kind,
        [
            "svm",
            "regression-tree",
            "ensemble-tree",
            "random-feature-kernel",
            "neural-network"
        ]
    )
    .unwrap_or(kind);
    if !matches!(
        kind,
        "regression-tree" | "ensemble-tree" | "random-feature-kernel" | "neural-network" | "svm"
    ) {
        return Err(PyValueError::new_err(
            "factory family must be regression-tree, ensemble-tree, random-feature-kernel, neural-network, or svm",
        ));
    }
    // The `svm` family holds the options of support-vector regression.
    let estimator = if kind == "svm" {
        "support-vector-regression"
    } else {
        kind
    };
    match construct(estimator, dictionary)? {
        NativeSurrogate::SupportVector(model) => Ok(RegressionFactoryFamily::Svm(model.options)),
        NativeSurrogate::Tree(model) => Ok(RegressionFactoryFamily::Tree(model.options)),
        NativeSurrogate::Ensemble(model) => Ok(RegressionFactoryFamily::Ensemble(model.options)),
        NativeSurrogate::RandomFeature(model) => Ok(RegressionFactoryFamily::Kernel(model.options)),
        NativeSurrogate::Neural(model) => Ok(RegressionFactoryFamily::Network(model.options)),
        _ => unreachable!("factory family names were checked before construction"),
    }
}

/// Parse automatic/default, explicit one-fit, or ordered-candidate factory policies.
/// Candidate dictionaries contain complete native settings for the chosen family; they are not sklearn parameter aliases.
fn regression_factory(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<NativeSurrogate> {
    let mut settings = RegressionFactoryOptions::default();
    let mut family = "regression-tree".to_owned();
    let mut estimator_options = None;
    let mut candidate_options = None;
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "family" => family = value.extract()?,
                "search" => {
                    settings.search = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["auto", "none"]
                    ) {
                        Some("auto") => RegressionFactorySearch::Automatic,
                        Some("none") => RegressionFactorySearch::OneFit,
                        _ => {
                            return Err(PyValueError::new_err(
                                "factory search must be auto or none; use candidates for explicit ordered settings",
                            ));
                        }
                    }
                }
                "trials" => settings.trials = checked_extract(&value)?,
                "folds" => settings.folds = checked_extract(&value)?,
                "seed" => settings.seed = checked_extract(&value)?,
                "retain_history" => settings.retain_history = checked_extract(&value)?,
                "search_interval" => settings.search_interval = checked_extract(&value)?,
                "workers" => settings.workers = worker_count(&value)?,
                "estimator_options" => estimator_options = Some(value.cast::<PyDict>()?.clone()),
                "candidates" => candidate_options = Some(value),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown regression-factory option: {name}"
                    )));
                }
            }
        }
    }
    settings.family = factory_family(&family, estimator_options.as_ref())?;
    if let Some(candidate_options) = candidate_options {
        if matches!(settings.search, RegressionFactorySearch::OneFit) {
            return Err(PyValueError::new_err(
                "factory candidates cannot be combined with search=none",
            ));
        }
        let mut candidates = Vec::new();
        for candidate in candidate_options.try_iter()? {
            let candidate = candidate?;
            candidates.push(factory_family(&family, Some(candidate.cast::<PyDict>()?))?);
        }
        if candidates.is_empty() {
            return Err(PyValueError::new_err("factory candidates must be nonempty"));
        }
        settings.search = RegressionFactorySearch::Candidates(candidates);
    }
    Ok(NativeSurrogate::Factory(Box::new(
        RegressionFactorySurrogate::new(settings),
    )))
}

/// Fit, predict, and update a native sample-major multi-output regression model.
///
/// Kind selects a native regression family. Named
/// options retain native defaults when omitted. Nonfinite paired training rows
/// are filtered natively. Queries must be finite. Failed fits preserve the last
/// successful model. Missing predictive uncertainty remains None, never zero.
/// Models stay on their creating Python thread. Callback arguments are owned copies.
#[pyclass(name = "Surrogate", unsendable, module = "designoptrs")]
pub(super) struct PySurrogate {
    pub(super) inner: NativeSurrogate,
    pub(super) errors: Rc<RefCell<Option<PyErr>>>,
}

/// Return true when the first entry of a sequence is itself a sequence: a list of start vectors.
///
/// Input: the `initial_parameters` value. Output: false for an empty sequence and for a flat list of numbers.
fn nested_sequence(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Some(first) = value.try_iter()?.next().transpose()? else {
        return Ok(false);
    };
    Ok(!first.is_instance_of::<pyo3::types::PyString>() && first.try_iter().is_ok())
}

/// Return true when a candidate list holds a Python callable, so the constructor installs it as callbacks.
///
/// Input: the value of `kernel_candidates` or `basis_candidates`. Output: false for None or a list of names.
pub(super) fn has_callable_entry(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_none() || value.is_instance_of::<pyo3::types::PyString>() {
        return Ok(false);
    }
    for entry in value.try_iter()? {
        if entry?.is_callable() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Wrap a Python covariance `(left, right, length_scales) -> matrix` as a native covariance callback.
///
/// The callable receives owned copies of two point blocks in fitting coordinates and the length scales, and
/// returns the covariance matrix. The first Python exception is kept in `failures`.
fn python_covariance(
    callback: Py<PyAny>,
    failures: Rc<RefCell<Option<PyErr>>>,
) -> impl Fn(
    ArrayView2<'_, f64>,
    ArrayView2<'_, f64>,
    ArrayView1<'_, f64>,
) -> designopt_core::Result<Array2<f64>>
+ 'static {
    move |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>, scales: ArrayView1<'_, f64>| {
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
    }
}

/// Wrap a Python trend `(samples) -> basis matrix` as a native trend callback.
///
/// The callable receives an owned copy of the samples in fitting coordinates and returns one basis row per sample.
/// The first Python exception is kept in `failures`.
fn python_trend(
    callback: Py<PyAny>,
    failures: Rc<RefCell<Option<PyErr>>>,
) -> impl Fn(ArrayView2<'_, f64>) -> designopt_core::Result<Array2<f64>> + 'static {
    move |samples: ArrayView2<'_, f64>| {
        Python::attach(|py| {
            match callback
                .call1(py, (samples.to_owned().into_pyarray(py),))
                .and_then(|value| value.extract::<RealArray2>(py))
            {
                Ok(value) => Ok(value.0),
                Err(error) => super::callback_failure(&failures, error),
            }
        })
    }
}

/// Return the Gaussian candidate list of the options when one entry is a Python callable, else None.
fn callable_candidates<'py>(
    options: Option<&Bound<'py, PyDict>>,
    key: &str,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let Some(list) = options
        .map(|value| value.get_item(key))
        .transpose()?
        .flatten()
    else {
        return Ok(None);
    };
    if !has_callable_entry(&list)? {
        return Ok(None);
    }
    Ok(Some(list.try_iter()?.collect::<PyResult<Vec<_>>>()?))
}

#[pymethods]
impl PySurrogate {
    /// Construct an unfitted native family; numerical options are checked during fitting.
    ///
    /// `kernel_candidates` and `basis_candidates` of the gaussian-process options may mix built-in names with
    /// Python callables of the `covariance` and `trend` forms; callable entry `k` gets the name
    /// `python_covariance_<k>` or `python_trend_<k>` (its list position) in scores and provenance. A fixed
    /// `covariance` or `trend` together with a callable list of its axis raises `ValueError`.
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
        let kernel_list = callable_candidates(options, "kernel_candidates")?;
        let basis_list = callable_candidates(options, "basis_candidates")?;
        if (covariance.is_some() && kernel_list.is_some())
            || (trend.is_some() && basis_list.is_some())
        {
            return Err(PyValueError::new_err(
                "a fixed covariance or trend replaces a callable candidate list of its axis; supply one",
            ));
        }
        if let NativeSurrogate::Gaussian(model) = &mut inner {
            if let Some(entries) = kernel_list {
                let candidates = entries
                    .iter()
                    .enumerate()
                    .map(|(position, entry)| {
                        if entry.is_callable() {
                            Ok(GaussianKernelCandidate::callback(
                                format!("python_covariance_{position}"),
                                python_covariance(entry.clone().unbind(), errors.clone()),
                            ))
                        } else {
                            Ok(GaussianKernelCandidate::Builtin(
                                super::gaussian_optimizer::kernel(entry)?,
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                **model = (**model)
                    .clone()
                    .with_kernel_candidates(candidates)
                    .map_err(native_error)?;
            }
            if let Some(entries) = basis_list {
                let candidates = entries
                    .iter()
                    .enumerate()
                    .map(|(position, entry)| {
                        if entry.is_callable() {
                            Ok(GaussianBasisCandidate::callback(
                                format!("python_trend_{position}"),
                                python_trend(entry.clone().unbind(), errors.clone()),
                            ))
                        } else {
                            Ok(GaussianBasisCandidate::Builtin(
                                super::gaussian_optimizer::basis(entry)?,
                            ))
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                **model = (**model)
                    .clone()
                    .with_basis_candidates(candidates)
                    .map_err(native_error)?;
            }
        }
        if covariance.is_some() || trend.is_some() {
            let NativeSurrogate::Gaussian(model) = &mut inner else {
                return Err(PyValueError::new_err(
                    "covariance and trend require gaussian-process",
                ));
            };
            if let Some(callback) = covariance {
                **model = (**model)
                    .clone()
                    .with_covariance(
                        "python_covariance",
                        python_covariance(callback, errors.clone()),
                    )
                    .map_err(native_error)?;
            }
            if let Some(callback) = trend {
                **model = (**model)
                    .clone()
                    .with_trend("python_trend", python_trend(callback, errors.clone()))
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
            *model = NonlinearSurrogate::with_response(model.options.clone(), response, jacobian)
                .map_err(native_error)?;
        }
        Ok(Self { inner, errors })
    }

    /// Return the selected native family name.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            NativeSurrogate::Linear(_) => "linear",
            NativeSurrogate::Polynomial(_) => "polynomial",
            NativeSurrogate::Gaussian(_) => "gaussian-process",
            NativeSurrogate::Radial(_) => "radial-basis",
            NativeSurrogate::Kernel(_) => "kernel-ridge",
            NativeSurrogate::SupportVector(_) => "support-vector-regression",
            NativeSurrogate::Tree(_) => "regression-tree",
            NativeSurrogate::Neural(_) => "neural-network",
            NativeSurrogate::Nonlinear(_) => "nonlinear",
            NativeSurrogate::Stepwise(_) => "stepwise-linear",
            NativeSurrogate::Ensemble(_) => "ensemble-tree",
            NativeSurrogate::RandomFeature(_) => "random-feature-kernel",
            NativeSurrogate::Factory(_) => "regression-factory",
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
    /// `uncertainty=False` returns means only and skips the deviation work where the family supports it.
    #[pyo3(signature = (samples, *, latent=false, outputs=None, uncertainty=true))]
    fn predict(
        &self,
        samples: RealArray2,
        #[pyo3(from_py_with = super::scalars::checked_extract)] latent: bool,
        #[pyo3(from_py_with = super::scalars::checked_extract)] outputs: Option<Vec<usize>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] uncertainty: bool,
    ) -> PyResult<PyPrediction> {
        self.errors.borrow_mut().take();
        let result = requested_prediction(
            self.inner.model(),
            samples.as_array(),
            latent,
            outputs.as_deref(),
            uncertainty,
        );
        Ok(PyPrediction {
            inner: self.finish(result)?,
        })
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

    /// Return fitted per-output stepwise terms, each listing zero-based coordinate indices, or None when unavailable.
    #[getter]
    fn selected_terms(&self) -> Option<Vec<Vec<Vec<usize>>>> {
        let NativeSurrogate::Stepwise(model) = &self.inner else {
            return None;
        };
        let data = model.training_data()?;
        Some(
            (0..data.measures.ncols())
                .map(|output| model.selected_terms(output).unwrap_or(&[]).to_vec())
                .collect(),
        )
    }

    /// Return stepwise display term names in coefficient order, or None outside a fitted stepwise model.
    #[getter]
    fn term_names(&self) -> Option<Vec<Vec<String>>> {
        let NativeSurrogate::Stepwise(model) = &self.inner else {
            return None;
        };
        let data = model.training_data()?;
        Some(
            (0..data.measures.ncols())
                .map(|output| model.term_names(output).unwrap_or_default())
                .collect(),
        )
    }

    /// Return copied stepwise intercept/term coefficient vectors in each output's retained term order.
    #[getter]
    fn term_coefficients<'py>(&self, py: Python<'py>) -> Option<Vec<Bound<'py, PyArray1<f64>>>> {
        let NativeSurrogate::Stepwise(model) = &self.inner else {
            return None;
        };
        let data = model.training_data()?;
        Some(
            (0..data.measures.ncols())
                .map(|output| {
                    model
                        .coefficients(output)
                        .expect("fitted stepwise output has coefficients")
                        .to_owned()
                        .into_pyarray(py)
                })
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
                .map(|values| {
                    let outputs = pyo3::types::PyList::empty(py);
                    for value in values {
                        outputs.append(evidence(py, &value)?)?;
                    }
                    PyResult::Ok(outputs)
                })
                .transpose()?,
        )?;
        Ok(Some(result))
    }

    /// Return fitted lengths as output rows by input columns, or None before fitting.
    #[getter]
    fn fitted_length_scales<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return None;
        };
        model
            .fitted_length_scales()
            .map(|array| array.into_pyarray(py))
    }

    /// Return positive fitted signal deviations in original response units; custom covariance returns None entries.
    #[getter]
    fn fitted_signal_standard_deviation(&self) -> Option<Vec<Option<f64>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return None;
        };
        model.fitted_signal_standard_deviation()
    }

    /// Return positive fitted noise deviations in original response units.
    #[getter]
    fn fitted_noise_standard_deviation<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray1<f64>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return None;
        };
        model
            .fitted_noise_standard_deviation()
            .map(|array| array.into_pyarray(py))
    }

    /// Return positive noise lower bounds in original response units.
    #[getter]
    fn fitted_noise_standard_deviation_lower_bound<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray1<f64>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return None;
        };
        model
            .fitted_noise_standard_deviation_lower_bound()
            .map(|array| array.into_pyarray(py))
    }

    /// Return positive fitted shapes for rational-quadratic outputs and None entries for other families.
    #[getter]
    fn fitted_rational_quadratic_alpha(&self) -> Option<Vec<Option<f64>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return None;
        };
        model.fitted_rational_quadratic_alpha()
    }

    /// Return the profiled log marginal likelihood of each fitted output.
    #[getter]
    fn fitted_log_marginal_likelihood<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray1<f64>>> {
        let NativeSurrogate::Gaussian(model) = &self.inner else {
            return None;
        };
        model
            .fitted_log_marginal_likelihood()
            .map(|array| array.into_pyarray(py))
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
                item.update(super::gaussian_optimizer::fit_diagnostics(py, record)?.as_mapping())?;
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
            NativeSurrogate::RandomFeature(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                item.set_item("accepted_rows", record.accepted_rows)?;
                item.set_item("discarded_rows", record.discarded_rows)?;
                item.set_item("positive_weight_rows", record.positive_weight_rows)?;
                item.set_item("n_components", record.n_components)?;
                item.set_item("center", record.center.to_owned().into_pyarray(py))?;
                item.set_item("scale", record.scale.to_owned().into_pyarray(py))?;
                item.set_item("outputs", evidence(py, &record.outputs)?)?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
            }
            NativeSurrogate::Factory(model) => {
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

/// Run one `predict` request of a Python model class through the native prediction protocol.
/// Inputs: finite query rows, the latent convention flag, optional output indices (repeats allowed), and
/// whether deviations are requested. Output: a Prediction with one column per requested output.
/// A selection conditions only the requested outputs when the model supports it; the values keep their bits.
/// Without uncertainty, the Prediction holds only means, and a supporting model skips its deviation work.
/// Such a request does not raise deviation errors and does not call deviation-only callbacks.
pub(super) fn requested_prediction(
    model: &dyn PredictionModel,
    samples: ArrayView2<'_, f64>,
    latent: bool,
    outputs: Option<&[usize]>,
    uncertainty: bool,
) -> designopt_core::Result<Prediction> {
    match (uncertainty, latent, outputs) {
        (true, true, Some(indices)) => model.predict_latent_selected(samples, indices),
        (true, true, None) => model.predict_latent(samples),
        (true, false, Some(indices)) => model.predict_selected(samples, indices),
        (true, false, None) => model.predict(samples),
        (false, true, Some(indices)) => Prediction::new(
            model.predict_latent_mean_selected(samples, indices)?,
            None,
            None,
        ),
        // A model that declares equal latent and ordinary means can skip the latent deviations.
        (false, true, None) => {
            let mean = if model.latent_mean_equals_mean() {
                model.predict_mean(samples)?
            } else {
                model.predict_latent(samples)?.mean
            };
            Prediction::new(mean, None, None)
        }
        (false, false, Some(indices)) => {
            Prediction::new(model.predict_mean_selected(samples, indices)?, None, None)
        }
        (false, false, None) => Prediction::new(model.predict_mean(samples)?, None, None),
    }
}

/// Every method forwards to the selected native family, so its specialized work saving applies.
impl PredictionModel for NativeSurrogate {
    /// Predict finite rows using the selected native family's protocol.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.model().predict(samples)
    }
    /// Return the selected family's latent convention where available.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Prediction> {
        self.model().predict_latent(samples)
    }
    /// Return the selected family's means without unused deviation work where available.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> designopt_core::Result<Array2<f64>> {
        self.model().predict_mean(samples)
    }
    /// Predict only the selected outputs where the family supports it.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Prediction> {
        self.model().predict_selected(samples, indices)
    }
    /// Predict only the selected outputs in the latent convention where the family supports it.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Prediction> {
        self.model().predict_latent_selected(samples, indices)
    }
    /// Return only the means of the selected outputs where the family supports it.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Array2<f64>> {
        self.model().predict_mean_selected(samples, indices)
    }
    /// Return only the latent means of the selected outputs where the family supports it.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> designopt_core::Result<Array2<f64>> {
        self.model().predict_latent_mean_selected(samples, indices)
    }
    /// Report the mean-equality capability of the selected family.
    fn latent_mean_equals_mean(&self) -> bool {
        self.model().latent_mean_equals_mean()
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
    /// Forward the weight capability of the selected native family.
    fn supports_sample_weights(&self) -> bool {
        self.model().supports_sample_weights()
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

    /// Forward an append update to the selected family, so it keeps its own update behavior.
    /// The Gaussian-process refit policy, the neural-network warm start, and the regression-factory
    /// search interval act only in the family's `update`. A family without its own update uses the
    /// protocol default, which appends the rows and fits again.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut().update(samples, measures)
    }

    /// Forward a weighted append update to the selected family, as `update` does.
    fn update_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        combined_weights: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<()> {
        self.model_mut()
            .update_weighted(samples, measures, combined_weights)
    }

    /// Carry the refit schedule of `previous` into the next fit when both hold the same family.
    /// Each family applies `SurrogateModel::carry_selection_from`; different families carry nothing.
    /// Boxed families call the method on the concrete model, because a box keeps the no-op default.
    fn carry_selection_from(&mut self, previous: &Self) {
        match (self, previous) {
            (Self::Linear(model), Self::Linear(p)) => model.carry_selection_from(p),
            (Self::Polynomial(model), Self::Polynomial(p)) => model.carry_selection_from(p),
            (Self::Gaussian(model), Self::Gaussian(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            (Self::Radial(model), Self::Radial(p)) => model.carry_selection_from(p),
            (Self::Kernel(model), Self::Kernel(p)) => model.carry_selection_from(p),
            (Self::SupportVector(model), Self::SupportVector(p)) => model.carry_selection_from(p),
            (Self::Tree(model), Self::Tree(p)) => model.carry_selection_from(p),
            (Self::Ensemble(model), Self::Ensemble(p)) => model.carry_selection_from(p),
            (Self::Neural(model), Self::Neural(p)) => model.carry_selection_from(p),
            (Self::Nonlinear(model), Self::Nonlinear(p)) => model.carry_selection_from(p),
            (Self::Stepwise(model), Self::Stepwise(p)) => model.carry_selection_from(p),
            (Self::RandomFeature(model), Self::RandomFeature(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            (Self::Factory(model), Self::Factory(p)) => {
                model.as_mut().carry_selection_from(p.as_ref())
            }
            _ => {}
        }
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

/// Canonical names of `regression kernel`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const REGRESSION_KERNEL_NAMES: &[&str] = &["linear", "radial-basis", "polynomial", "sigmoid"];

/// Parse a native regression kernel without changing kernel-specific numerical restrictions.
fn parse_regression_kernel(value: &Bound<'_, PyAny>) -> PyResult<RegressionKernel> {
    match designopt_core::choice!(value.extract::<String>()?.as_str(), REGRESSION_KERNEL_NAMES) {
        Some("linear") => Ok(RegressionKernel::Linear),
        Some("radial-basis") => Ok(RegressionKernel::RadialBasis),
        Some("polynomial") => Ok(RegressionKernel::Polynomial),
        Some("sigmoid") => Ok(RegressionKernel::Sigmoid),
        _ => Err(PyValueError::new_err(
            designopt_core::choice_names::unknown_choice(
                "regression kernel",
                &value.to_string(),
                REGRESSION_KERNEL_NAMES,
            ),
        )),
    }
}

/// Parse the explicit numerical recovery policy.
fn parse_failure_action(value: &Bound<'_, PyAny>) -> PyResult<FitFailureAction> {
    match designopt_core::choice!(value.extract::<String>()?.as_str(), ["error", "fallback"]) {
        Some("error") => Ok(FitFailureAction::Error),
        Some("fallback") => Ok(FitFailureAction::Fallback),
        _ => Err(PyValueError::new_err(
            "fit_failure_action must be error or fallback",
        )),
    }
}

/// Register native predictions and mutable trainable regression models.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPrediction>()?;
    module.add_class::<PySurrogate>()?;
    Ok(())
}
