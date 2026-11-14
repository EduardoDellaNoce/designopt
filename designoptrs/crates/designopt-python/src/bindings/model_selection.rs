//! Native held-out validation, regression diagnostics, and heterogeneous model selection.

use super::callback_surrogate::{BindingModel, ModelTemplate, model_to_python};
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_surrogate::{
    CrossValidationOptions, ModelCandidate, ModelSelectionOptions, RegressionMetrics,
    SurrogateModel, ValidationPlan, ValidationSplit, ValidationTrainingWeights,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, rc::Rc};

/// Parse a fitting weight vector or a quadratic residual weight matrix. Native code checks the row count and values.
fn training_weights(value: &Bound<'_, PyAny>) -> PyResult<Option<ValidationTrainingWeights>> {
    if value.is_none() {
        return Ok(None);
    }
    if let Ok(vector) = value.extract::<RealArray1>() {
        return Ok(Some(ValidationTrainingWeights::Observation(vector.0)));
    }
    if let Ok(matrix) = value.extract::<RealArray2>() {
        return Ok(Some(ValidationTrainingWeights::QuadraticMatrix(matrix.0)));
    }
    Err(PyTypeError::new_err(
        "training_weights must be a real vector or a square real matrix",
    ))
}

/// Parse native fold, grouping, weight, and retention options without silently ignoring keys.
pub(super) fn validation_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<CrossValidationOptions> {
    let mut options = CrossValidationOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "folds" => options.folds = checked_extract(&value)?,
                "partition" => options.partition = checked_extract(&value)?,
                "shuffle" => options.shuffle = checked_extract(&value)?,
                "seed" => options.seed = checked_extract(&value)?,
                "training_weights" => options.training_weights = training_weights(&value)?,
                "diagnostic_weights" => {
                    options.diagnostic_weights = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "retain_folds" => options.retain_folds = checked_extract(&value)?,
                "refit_all_rows" => options.refit_all_rows = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown cross-validation option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy per-output native metrics while preserving undefined NaN and infinite percentage errors.
pub(super) fn metrics_result<'py>(
    py: Python<'py>,
    metrics: &RegressionMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("mae", metrics.mae.to_owned().into_pyarray(py))?;
    result.set_item("mse", metrics.mse.to_owned().into_pyarray(py))?;
    result.set_item("rmse", metrics.rmse.to_owned().into_pyarray(py))?;
    result.set_item("mape", metrics.mape.to_owned().into_pyarray(py))?;
    result.set_item("smape", metrics.smape.to_owned().into_pyarray(py))?;
    result.set_item(
        "median_absolute_error",
        metrics.median_absolute_error.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "mean_bias_error",
        metrics.mean_bias_error.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "mean_absolute_deviation",
        metrics.mean_absolute_deviation.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "maximum_error",
        metrics.maximum_error.to_owned().into_pyarray(py),
    )?;
    result.set_item("msle", metrics.msle.to_owned().into_pyarray(py))?;
    result.set_item("rmsle", metrics.rmsle.to_owned().into_pyarray(py))?;
    result.set_item("r_squared", metrics.r_squared.to_owned().into_pyarray(py))?;
    result.set_item(
        "adjusted_r_squared",
        metrics.adjusted_r_squared.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "explained_variance",
        metrics.explained_variance.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "standard_deviation_residuals",
        metrics
            .standard_deviation_residuals
            .to_owned()
            .into_pyarray(py),
    )?;
    result.set_item("invalid_log_outputs", &metrics.invalid_log_outputs)?;
    Ok(result)
}

/// Compare equally shaped finite response matrices using optional finite nonnegative row weights.
/// Undefined mathematical ratios retain NaN. Residuals are truth minus prediction, so positive bias means underprediction.
#[pyfunction]
#[pyo3(signature=(truth, predicted, *, weights=None, n_predictors=None))]
fn regression_metrics<'py>(
    py: Python<'py>,
    truth: RealArray2,
    predicted: RealArray2,
    weights: Option<RealArray1>,
    #[pyo3(from_py_with=checked_extract)] n_predictors: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let metrics = designopt_surrogate::regression_metrics(
        truth.as_array(),
        predicted.as_array(),
        weights.as_ref().map(|value| value.as_array()),
        n_predictors,
    )
    .map_err(native_error)?;
    metrics_result(py, &metrics)
}

/// Fit independent copies for held-out folds and one all-data model. Return predictions in accepted input order.
/// Native filtering aligns data, groups, and weights. Callback handles share their captured Python state.
/// `options["refit_all_rows"] = False` skips the all-data fit; the result model is then None.
#[pyfunction]
#[pyo3(signature=(model, samples, measures, *, options=None))]
fn cross_validate<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    samples: RealArray2,
    measures: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = validation_options(options)?;
    model.errors.borrow_mut().take();
    let result = designopt_surrogate::cross_validate(
        || model.inner.clone(),
        samples.as_array(),
        measures.as_array(),
        &options,
    );
    cross_validation_result(py, model.finish(result)?, model.errors.clone())
}

/// Copy native held-out results, preserving raw accepted-row mapping and local fitted-model filtering evidence separately.
pub(super) fn cross_validation_result<'py>(
    py: Python<'py>,
    record: designopt_surrogate::CrossValidationResult<BindingModel>,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("predictions", record.predictions.into_pyarray(py))?;
    result.set_item("true_measures", record.true_measures.into_pyarray(py))?;
    result.set_item("fold_index", record.fold_index)?;
    result.set_item("accepted_rows", record.accepted_rows)?;
    result.set_item("metrics", metrics_result(py, &record.metrics)?)?;
    // The all-rows model is None when `refit_all_rows` was false.
    let model = record
        .model
        .map(|model| model_to_python(py, model, errors.clone()))
        .transpose()?;
    result.set_item("model", model)?;
    let metrics = PyList::empty(py);
    for value in &record.fold_metrics {
        metrics.append(
            value
                .as_ref()
                .map(|value| metrics_result(py, value))
                .transpose()?,
        )?;
    }
    result.set_item("fold_metrics", metrics)?;
    let folds = record
        .folds
        .map(|records| {
            let folds = PyList::empty(py);
            for record in records {
                let fold = PyDict::new(py);
                fold.set_item("training_indices", record.training_indices)?;
                fold.set_item("validation_indices", record.validation_indices)?;
                fold.set_item(
                    "predictions",
                    PyPrediction {
                        inner: record.predictions,
                    },
                )?;
                fold.set_item(
                    "metrics",
                    record
                        .metrics
                        .as_ref()
                        .map(|value| metrics_result(py, value))
                        .transpose()?,
                )?;
                fold.set_item("model", model_to_python(py, record.model, errors.clone())?)?;
                folds.append(fold)?;
            }
            PyResult::Ok(folds)
        })
        .transpose()?;
    result.set_item("folds", folds)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// A selected native model with prediction and transactional append/refit support.
/// This class retains the heterogeneous native trait object, including non-Send callback ownership.
#[pyclass(name = "SelectedSurrogate", unsendable, module = "designoptrs")]
struct PySelectedSurrogate {
    model: Box<dyn SurrogateModel>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PySelectedSurrogate {
    /// Predict finite query rows; optional latent uncertainty and output columns preserve native conventions.
    /// A selection conditions only the requested outputs where the selected family supports it.
    /// `uncertainty=False` returns means only and skips the deviation work where the family supports it.
    #[pyo3(signature=(samples, *, latent=false, outputs=None, uncertainty=true))]
    fn predict(
        &self,
        samples: RealArray2,
        #[pyo3(from_py_with=checked_extract)] latent: bool,
        #[pyo3(from_py_with=checked_extract)] outputs: Option<Vec<usize>>,
        #[pyo3(from_py_with=checked_extract)] uncertainty: bool,
    ) -> PyResult<PyPrediction> {
        self.errors.borrow_mut().take();
        let prediction = super::surrogate::requested_prediction(
            self.model.as_ref(),
            samples.as_array(),
            latent,
            outputs.as_deref(),
            uncertainty,
        );
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        Ok(PyPrediction {
            inner: prediction.map_err(native_error)?,
        })
    }

    /// Replace a selected fit with paired observations and optional nonnegative row weights.
    #[pyo3(signature=(samples, measures, *, weights=None))]
    fn fit(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.errors.borrow_mut().take();
        let result = self.model.fit_weighted(
            samples.as_array(),
            measures.as_array(),
            weights.as_ref().map(|value| value.as_array()),
        );
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        result.map_err(native_error)
    }

    /// Append finite paired observations and refit; explicit weights cover every retained-then-new raw row.
    #[pyo3(signature=(samples, measures, *, combined_weights=None))]
    fn update(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        combined_weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.errors.borrow_mut().take();
        let result = match combined_weights {
            Some(weights) => self.model.update_weighted(
                samples.as_array(),
                measures.as_array(),
                weights.as_array(),
            ),
            None => self.model.update(samples.as_array(), measures.as_array()),
        };
        if let Some(error) = self.errors.borrow_mut().take() {
            return Err(error);
        }
        result.map_err(native_error)
    }
}

/// Own an immutable native held-out plan addressing accepted finite observations after paired row filtering.
#[pyclass(name = "ValidationPlan", frozen, module = "designoptrs")]
pub(super) struct PyValidationPlan {
    pub(super) inner: ValidationPlan,
}

#[pymethods]
impl PyValidationPlan {
    /// Validate at least two nonempty disjoint training/validation folds with exactly one held-out prediction per accepted row.
    /// Fold dictionaries contain strict zero-based training_indices and validation_indices; training sets need not be complements.
    #[new]
    fn new(
        #[pyo3(from_py_with=checked_extract)] observation_count: usize,
        folds: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let mut splits = Vec::new();
        for fold in folds.try_iter()? {
            let fold = fold?;
            let fold = fold.cast::<PyDict>()?;
            for (key, _) in fold {
                let name: String = key.extract()?;
                if !matches!(name.as_str(), "training_indices" | "validation_indices") {
                    return Err(PyValueError::new_err(format!(
                        "unknown validation split field: {name}"
                    )));
                }
            }
            let training = fold.get_item("training_indices")?.ok_or_else(|| {
                PyValueError::new_err("validation split requires training_indices")
            })?;
            let validation = fold.get_item("validation_indices")?.ok_or_else(|| {
                PyValueError::new_err("validation split requires validation_indices")
            })?;
            splits.push(ValidationSplit {
                training_indices: checked_extract(&training)?,
                validation_indices: checked_extract(&validation)?,
            });
        }
        Ok(Self {
            inner: ValidationPlan::new(observation_count, splits).map_err(native_error)?,
        })
    }

    /// Return the accepted finite observation count used by this native plan.
    #[getter]
    fn observation_count(&self) -> usize {
        self.inner.observation_count()
    }

    /// Return fresh fold dictionaries in their configured order, preserving each training/validation index order.
    #[getter]
    fn folds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let result = PyList::empty(py);
        for fold in self.inner.folds() {
            let item = PyDict::new(py);
            item.set_item("training_indices", &fold.training_indices)?;
            item.set_item("validation_indices", &fold.validation_indices)?;
            result.append(item)?;
        }
        Ok(result)
    }
}

/// Parse held-out validation, output weighting, and the optional fold plan without silently accepting unknown options.
pub(super) fn selection_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<ModelSelectionOptions> {
    let mut settings = ModelSelectionOptions::default();
    if let Some(options) = dictionary {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "validation" => {
                    settings.validation = validation_options(Some(value.cast::<PyDict>()?))?
                }
                "output_weights" => {
                    settings.output_weights = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "plan" => {
                    settings.plan = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<PyRef<'_, PyValidationPlan>>()?
                                .inner
                                .clone(),
                        )
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown model-selection option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Select the minimum held-out loss, then refit the chosen family on all accepted rows.
/// Candidates are named native or explicit callback templates. Numerical failures remain score evidence; original Python callback errors propagate.
/// `options["plan"]` holds a literal accepted-row validation plan. Plan training sets are never replaced by complements.
/// The optional strict finite scalar loss receives copied complete original-unit truth/prediction matrices, owns its weighting, and is preflighted on truth/truth.
#[pyfunction]
#[pyo3(signature=(candidates, samples, measures, *, options=None, loss=None))]
fn select_model<'py>(
    py: Python<'py>,
    candidates: Vec<(String, ModelTemplate)>,
    samples: RealArray2,
    measures: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
    loss: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if loss
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(PyTypeError::new_err("loss must be callable or None"));
    }
    let settings = selection_options(options)?;
    let mut errors = Vec::new();
    let mut factories = Vec::new();
    for (name, model) in candidates {
        model.errors.borrow_mut().take();
        errors.push(model.errors.clone());
        let template = model.inner.clone();
        factories.push(ModelCandidate::new(name, move || {
            Box::new(template.clone()) as Box<dyn SurrogateModel>
        }));
    }
    let loss_errors = RefCell::new(None);
    let mut scorer = |truth: ndarray::ArrayView2<'_, f64>,
                      predicted: ndarray::ArrayView2<'_, f64>| {
        let callback = loss
            .as_ref()
            .expect("the loss adapter is installed only when supplied");
        let result = callback
            .call1(
                py,
                (
                    truth.to_owned().into_pyarray(py),
                    predicted.to_owned().into_pyarray(py),
                ),
            )
            .and_then(|value| checked_extract::<f64>(value.bind(py)));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&loss_errors, error),
        }
    };
    let scorer = if loss.is_some() {
        Some(&mut scorer as &mut designopt_surrogate::ModelSelectionLoss<'_>)
    } else {
        None
    };
    let record = designopt_surrogate::select_model(
        &mut factories,
        samples.as_array(),
        measures.as_array(),
        &settings,
        scorer,
    );
    if let Some(error) = loss_errors.borrow_mut().take() {
        return Err(error);
    }
    for slot in &errors {
        if let Some(error) = slot.borrow_mut().take() {
            return Err(error);
        }
    }
    let record = record.map_err(native_error)?;
    let selected_errors = errors[record.selected_index].clone();
    selection_result(py, record, selected_errors)
}

/// Copy native selection evidence without inventing a raw-row map or unavailable weight retention.
pub(super) fn selection_result<'py>(
    py: Python<'py>,
    record: designopt_surrogate::ModelSelectionResult,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "model",
        PySelectedSurrogate {
            model: record.model,
            errors,
        },
    )?;
    result.set_item("selected_index", record.selected_index)?;
    let scores = PyList::empty(py);
    for record in record.scores {
        let score = PyDict::new(py);
        score.set_item("name", record.name)?;
        score.set_item("loss", record.loss)?;
        score.set_item("numerical_failure", record.numerical_failure)?;
        scores.append(score)?;
    }
    result.set_item("scores", scores)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Register complete native regression metrics, held-out validation, and model selection.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySelectedSurrogate>()?;
    module.add_function(wrap_pyfunction!(regression_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(cross_validate, module)?)?;
    module.add_function(wrap_pyfunction!(select_model, module)?)?;
    module.add_class::<PyValidationPlan>()?;
    Ok(())
}
