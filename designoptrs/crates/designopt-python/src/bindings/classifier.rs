//! Boolean classifiers: support-vector machines (SVM) and two-class logistic regression.

use super::scalars::checked_extract;
use super::{BooleanArray1, RealArray1, RealArray2, native_error};
use designopt_surrogate::{
    ClassifierModel, LogisticClassifier, LogisticOptions, RegressionKernel, SvmClassifier,
    SvmClassifierOptions, SvmSearchValidation,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Read the `search_validation` option of an SVM classifier.
///
/// Accepted forms: `{"method": "k-fold", "fold_count": 5, "repartition": False}`, `{"method": "holdout",
/// "fraction": f, "repartition": False}`, or `{"method": "partition", "folds": [...]}` with one zero-based fold
/// per training row. An omitted `method` is "k-fold"; omitted `fold_count` and `repartition` are 5 and False.
/// The fit checks the domains: `fold_count >= 2`, `fraction` in (0, 1), and every fold validates once.
/// Raises `ValueError` for an unknown method, a key of another method, or a missing `fraction` or `folds`.
fn search_validation(value: &Bound<'_, PyDict>) -> PyResult<SvmSearchValidation> {
    let method = value
        .get_item("method")?
        .map(|item| item.extract::<String>())
        .transpose()?
        .unwrap_or_else(|| "k-fold".into());
    let keys: &[&str] =
        match designopt_core::choice!(method.as_str(), ["k-fold", "holdout", "partition"]) {
            Some("k-fold") => &["method", "fold_count", "repartition"],
            Some("holdout") => &["method", "fraction", "repartition"],
            Some("partition") => &["method", "folds"],
            _ => {
                return Err(PyValueError::new_err(
                    "search_validation method must be k-fold, holdout, or partition",
                ));
            }
        };
    for (key, _) in value {
        let name: String = key.extract()?;
        if !keys.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown SVM search validation option: {name}"
            )));
        }
    }
    let required = |name: &str| {
        value.get_item(name)?.ok_or_else(|| {
            PyValueError::new_err(format!("{method} search_validation requires {name}"))
        })
    };
    let repartition = value
        .get_item("repartition")?
        .map(|item| checked_extract::<bool>(&item))
        .transpose()?
        .unwrap_or(false);
    Ok(
        match designopt_core::choice!(method.as_str(), ["k-fold", "holdout"]) {
            Some("k-fold") => SvmSearchValidation::KFold {
                fold_count: value
                    .get_item("fold_count")?
                    .map(|item| checked_extract::<usize>(&item))
                    .transpose()?
                    .unwrap_or(5),
                repartition,
            },
            Some("holdout") => SvmSearchValidation::Holdout {
                fraction: checked_extract(&required("fraction")?)?,
                repartition,
            },
            _ => SvmSearchValidation::Partition {
                folds: ndarray::Array1::from_vec(checked_extract::<Vec<usize>>(&required(
                    "folds",
                )?)?),
            },
        },
    )
}

/// The concrete classifier family, which keeps its own fit diagnostics.
#[derive(Clone)]
pub(super) enum NativeClassifier {
    Svm(Box<SvmClassifier>),
    Logistic(Box<LogisticClassifier>),
}

/// A Boolean classifier: a support-vector machine (SVM) or two-class logistic regression.
///
/// The SVM decision is a signed margin without a calibrated probability. The logistic decision is the
/// log-odds. A one-label SVM fit learns the occupied design region; a one-label logistic fit is constant.
/// A failed fit keeps the last successful state. Numerical convergence does not measure predictive accuracy.
#[pyclass(name = "Classifier", module = "designoptrs")]
pub(super) struct PyClassifier {
    pub(super) inner: NativeClassifier,
}

#[pymethods]
impl PyClassifier {
    /// Create an unfitted classifier of `kind` "svm" (default) or "logistic".
    ///
    /// SVM `options` and defaults: `kernel` ("radial-basis", "linear", or "polynomial"; default
    /// "radial-basis"), `c` (1.0), `gamma` (None: 1 / design width), `degree` (3), `coefficient` (0.0),
    /// `standardize` (True), `balance_classes` (True), `hyperparameter_trials` (50; None disables the search),
    /// `search_seed` (0), `search_validation` (5-fold), `nu` (0.05), `tolerance` (1e-6), `maximum_iterations`
    /// (100000), `allow_nonconvergence` (False), `retain_history` (False), and `workers` (1). Logistic
    /// `options` and defaults: `ridge` (1.0), `maximum_iterations` (100), `gradient_tolerance` (1e-8),
    /// `standardize` (True), `balance_classes` (True), and `retain_history` (False). An unknown kind or key
    /// raises `ValueError`.
    #[new]
    #[pyo3(signature=(kind="svm", *, options=None))]
    fn new(kind: &str, options: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let inner = match designopt_core::choice!(kind, ["svm", "logistic"]) {
            Some("svm") => {
                let mut settings = SvmClassifierOptions::default();
                if let Some(options) = options {
                    for (key, value) in options {
                        let name: String = key.extract()?;
                        match name.as_str() {
                            "kernel" => {
                                settings.kernel = match designopt_core::choice!(
                                    value.extract::<String>()?.as_str(),
                                    ["linear", "radial-basis", "polynomial"]
                                ) {
                                    Some("linear") => RegressionKernel::Linear,
                                    Some("radial-basis") => RegressionKernel::RadialBasis,
                                    Some("polynomial") => RegressionKernel::Polynomial,
                                    _ => {
                                        return Err(PyValueError::new_err(
                                            "SVM kernel must be linear, radial_basis, or polynomial",
                                        ));
                                    }
                                }
                            }
                            "c" => settings.c = checked_extract(&value)?,
                            "gamma" => settings.gamma = checked_extract(&value)?,
                            "hyperparameter_trials" => {
                                settings.hyperparameter_trials = checked_extract(&value)?
                            }
                            "search_seed" => settings.search_seed = checked_extract(&value)?,
                            "degree" => settings.degree = checked_extract(&value)?,
                            "coefficient" => settings.coefficient = checked_extract(&value)?,
                            "standardize" => settings.standardize = checked_extract(&value)?,
                            "balance_classes" => {
                                settings.balance_classes = checked_extract(&value)?
                            }
                            "nu" => settings.nu = checked_extract(&value)?,
                            "tolerance" => settings.tolerance = checked_extract(&value)?,
                            "maximum_iterations" => {
                                settings.maximum_iterations = checked_extract(&value)?
                            }
                            "allow_nonconvergence" => {
                                settings.allow_nonconvergence = checked_extract(&value)?
                            }
                            "retain_history" => settings.retain_history = checked_extract(&value)?,
                            "workers" => settings.workers = super::surrogate::worker_count(&value)?,
                            "search_validation" => {
                                settings.search_validation =
                                    search_validation(value.cast::<PyDict>()?)?
                            }
                            _ => {
                                return Err(PyValueError::new_err(format!(
                                    "unknown SVM classifier option: {name}"
                                )));
                            }
                        }
                    }
                }
                NativeClassifier::Svm(Box::new(SvmClassifier::new(settings)))
            }
            Some("logistic") => {
                let mut settings = LogisticOptions::default();
                if let Some(options) = options {
                    for (key, value) in options {
                        let name: String = key.extract()?;
                        match name.as_str() {
                            "ridge" => settings.ridge = checked_extract(&value)?,
                            "maximum_iterations" => {
                                settings.maximum_iterations = checked_extract(&value)?
                            }
                            "gradient_tolerance" => {
                                settings.gradient_tolerance = checked_extract(&value)?
                            }
                            "standardize" => settings.standardize = checked_extract(&value)?,
                            "balance_classes" => {
                                settings.balance_classes = checked_extract(&value)?
                            }
                            "retain_history" => settings.retain_history = checked_extract(&value)?,
                            _ => {
                                return Err(PyValueError::new_err(format!(
                                    "unknown logistic classifier option: {name}"
                                )));
                            }
                        }
                    }
                }
                NativeClassifier::Logistic(Box::new(LogisticClassifier::new(settings)))
            }
            _ => {
                return Err(PyValueError::new_err(
                    "classifier kind must be svm or logistic",
                ));
            }
        };
        Ok(Self { inner })
    }

    /// Fit designs (one per row) to Boolean labels with optional nonnegative row weights.
    ///
    /// The SVM rejects nonfinite designs; the logistic fit filters the paired rows. A failed fit keeps the
    /// previous state. Numeric labels raise `TypeError`.
    #[pyo3(signature=(samples, labels, *, weights=None))]
    fn fit(
        &mut self,
        samples: RealArray2,
        labels: BooleanArray1,
        weights: Option<RealArray1>,
    ) -> PyResult<()> {
        let weights = weights.as_ref().map(|array| array.as_array());
        match &mut self.inner {
            NativeClassifier::Svm(model) => model.fit(samples.as_array(), labels.0.view(), weights),
            NativeClassifier::Logistic(model) => {
                model.fit(samples.as_array(), labels.0.view(), weights)
            }
        }
        .map_err(native_error)
    }

    /// Classify finite query rows; return `{labels, decision, probability_true}`.
    ///
    /// `decision` is positive for True. To use it as a signed deficit when True means good, negate it.
    /// `probability_true` is None for the SVM; the logistic probabilities are model values, not accuracy
    /// guarantees.
    fn classify<'py>(&self, py: Python<'py>, samples: RealArray2) -> PyResult<Bound<'py, PyDict>> {
        let prediction = match &self.inner {
            NativeClassifier::Svm(model) => model.classify(samples.as_array()),
            NativeClassifier::Logistic(model) => model.classify(samples.as_array()),
        }
        .map_err(native_error)?;
        let result = PyDict::new(py);
        result.set_item("labels", prediction.labels.into_pyarray(py))?;
        result.set_item("decision", prediction.decision.into_pyarray(py))?;
        result.set_item(
            "probability_true",
            prediction
                .probability_true
                .map(|array| array.into_pyarray(py)),
        )?;
        Ok(result)
    }

    /// Return the fit diagnostics of the family as a dict with `kind`, or None before a successful fit.
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let result = PyDict::new(py);
        match &self.inner {
            NativeClassifier::Svm(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                result.set_item("kind", "svm")?;
                result.set_item("converged", record.converged)?;
                result.set_item("iterations", record.iterations)?;
                result.set_item("kkt_gap", record.kkt_gap)?;
                result.set_item("dual_objective", record.dual_objective)?;
                result.set_item("equality_residual", record.equality_residual)?;
                result.set_item("one_class_label", record.one_class_label)?;
                result.set_item("gap_history", record.gap_history.clone())?;
                result.set_item("support_vectors", record.support_vectors)?;
                result.set_item("box_constraint", record.box_constraint)?;
                result.set_item("kernel_scale", record.kernel_scale)?;
                result.set_item("search_score", record.search_score)?;
                result.set_item("training_score", record.training_score)?;
                result.set_item("search_trials", record.search_trials)?;
                result.set_item("estimator_fits", record.estimator_fits)?;
                result.set_item(
                    "folds",
                    record
                        .folds
                        .as_ref()
                        .map(|folds| folds.to_owned().into_pyarray(py)),
                )?;
            }
            NativeClassifier::Logistic(model) => {
                let Some(record) = &model.diagnostics else {
                    return Ok(None);
                };
                result.set_item("kind", "logistic")?;
                result.set_item("converged", record.converged)?;
                result.set_item("iterations", record.iterations)?;
                result.set_item("gradient_norm", record.gradient_norm)?;
                result.set_item("objective_history", record.objective_history.clone())?;
                result.set_item("constant_class", record.constant_class)?;
            }
        }
        Ok(Some(result))
    }

    /// Return a copy of the SVM support vectors in original coordinates.
    ///
    /// The value is None before a fit and for logistic models.
    #[getter]
    fn support_vectors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        match &self.inner {
            NativeClassifier::Svm(model) => model
                .support_vectors()
                .map(|array| array.to_owned().into_pyarray(py)),
            NativeClassifier::Logistic(_) => None,
        }
    }

    /// Return the fitted SVM weighted center in original coordinates, or None when unavailable.
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.inner {
            NativeClassifier::Svm(model) => model
                .center()
                .map(|values| values.to_owned().into_pyarray(py)),
            NativeClassifier::Logistic(_) => None,
        }
    }

    /// Return the fitted positive SVM scale, or None when unavailable.
    #[getter]
    fn scale<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.inner {
            NativeClassifier::Svm(model) => model
                .scale()
                .map(|values| values.to_owned().into_pyarray(py)),
            NativeClassifier::Logistic(_) => None,
        }
    }
}

impl ClassifierModel for NativeClassifier {
    /// Classify finite sample-major designs through the selected native family.
    fn classify(
        &self,
        samples: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<designopt_surrogate::ClassificationPrediction> {
        match self {
            Self::Svm(model) => model.classify(samples),
            Self::Logistic(model) => model.classify(samples),
        }
    }
}

impl designopt_surrogate::TrainableClassifier for NativeClassifier {
    /// Fit Boolean labels with optional weights through the selected family.
    fn fit_labels(
        &mut self,
        samples: ndarray::ArrayView2<'_, f64>,
        labels: ndarray::ArrayView1<'_, bool>,
        weights: Option<ndarray::ArrayView1<'_, f64>>,
    ) -> designopt_core::Result<()> {
        match self {
            Self::Svm(model) => model.fit(samples, labels, weights),
            Self::Logistic(model) => model.fit(samples, labels, weights),
        }
    }
}

/// Register the `Classifier` class.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyClassifier>()?;
    Ok(())
}
