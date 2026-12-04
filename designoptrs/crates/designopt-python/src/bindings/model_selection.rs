//! Regression metrics, cross-validation, and model selection among surrogate families.

use super::callback_surrogate::{BindingModel, ModelTemplate, model_to_python};
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_surrogate::{
    CrossValidationOptions, ModelCandidate, ModelSelectionOptions, ModelSelectionValidation,
    RegressionMetrics, SurrogateModel, ValidationPlan, ValidationSplit, ValidationTrainingWeights,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, rc::Rc};

/// Parse `training_weights`: one weight per row, or a square residual weight matrix.
///
/// Another value raises `TypeError`.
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

/// Parse the cross-validation options that `cross_validate` lists; an unknown key raises `ValueError`.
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

/// Parse the `validation` option of model selection: the cross-validation options without `retain_folds` and
/// `refit_all_rows`.
///
/// An unknown key raises `ValueError`.
fn selection_validation_options(
    dictionary: &Bound<'_, PyDict>,
) -> PyResult<ModelSelectionValidation> {
    let mut options = ModelSelectionValidation::default();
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
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown model-selection validation option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Copy the metrics of each output; an undefined metric stays NaN, and a percentage error can be infinite.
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

/// Return the regression metrics of each output for finite `truth` and `predicted` matrices of equal shape.
///
/// `weights` are optional finite nonnegative row weights. `n_predictors` sets the adjusted coefficient of
/// determination. An undefined ratio is NaN. A residual is truth minus prediction, so a positive bias means
/// underprediction.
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

/// Cross-validate `model`: fit one copy per fold, predict the held-out rows, and fit one model on all rows.
///
/// The rows with nonfinite values are removed first, together with their groups and weights. The predictions
/// follow the order of the accepted rows. Copies of a callback model share its Python state. `options` takes
/// the keys `folds` 5 (ignored with `partition`), `partition` None (one group label per row; each group is
/// one fold), `shuffle` True, `seed` 0, `training_weights` None (one weight per row, or a square residual
/// weight matrix), `diagnostic_weights` None, `retain_folds` True, and `refit_all_rows` True. With
/// `refit_all_rows=False`, the all-row fit is skipped and the result model is None.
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

/// Copy a cross-validation result, with the accepted-row map and the row filter records of each fitted model.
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

/// The model that `select_model` chose, refitted on all accepted rows.
///
/// A failed `fit` or `update` keeps the previous fit. Use the object only on the Python thread that created it.
#[pyclass(name = "SelectedSurrogate", unsendable, module = "designoptrs")]
struct PySelectedSurrogate {
    model: Box<dyn SurrogateModel>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

#[pymethods]
impl PySelectedSurrogate {
    /// Return the `Prediction` of finite query rows.
    ///
    /// `latent=True` gives the latent uncertainty. `outputs` selects zero-based output columns; a family that
    /// supports it then computes only those outputs. `uncertainty=False` returns means only and skips the
    /// deviation work where the family supports it.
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

    /// Replace the fit with new observations and optional nonnegative row weights.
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

    /// Append observations and refit.
    ///
    /// `combined_weights` holds one weight per row of the retained rows followed by the new rows as passed.
    /// Without it, the refit uses no weights.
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

/// A fixed cross-validation plan over the accepted rows (the rows left after nonfinite rows are removed).
#[pyclass(name = "ValidationPlan", frozen, module = "designoptrs")]
pub(super) struct PyValidationPlan {
    pub(super) inner: ValidationPlan,
}

#[pymethods]
impl PyValidationPlan {
    /// Create a plan for `observation_count` accepted rows from a list of fold dicts.
    ///
    /// Each fold dict holds zero-based `training_indices` and `validation_indices`, nonempty and disjoint. A
    /// training set need not be the complement of its validation set. The plan needs at least two folds, and
    /// each accepted row is held out exactly once. A violation raises `ValueError`.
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

    /// Return the number of accepted rows of the plan.
    #[getter]
    fn observation_count(&self) -> usize {
        self.inner.observation_count()
    }

    /// Return new fold dicts, in plan order and with the index order of each fold.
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

/// Parse the model selection options `validation`, `output_weights`, and `plan`.
///
/// An unknown key raises `ValueError`.
pub(super) fn selection_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<ModelSelectionOptions> {
    let mut settings = ModelSelectionOptions::default();
    if let Some(options) = dictionary {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "validation" => {
                    settings.validation = selection_validation_options(value.cast::<PyDict>()?)?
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

/// Choose the candidate with the smallest held-out loss and refit it on all accepted rows.
///
/// `candidates` is a list of `(name, model)` pairs. A numerical failure of a candidate counts in its score;
/// a Python exception of a callback propagates unchanged. `options` takes `validation` (the
/// cross-validation options without `retain_folds` and `refit_all_rows`; `shuffle` defaults to False),
/// `output_weights` (default None), and `plan` (a `ValidationPlan`, used as
/// given). `loss(truth, prediction)` receives copies of the full matrices in original units, applies its own
/// weighting, and returns a finite real value; it is first called once with `(truth, truth)` as a check.
/// Raises `TypeError` when `loss` is not callable.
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

/// Copy a model selection result; fields that the selection did not record stay absent.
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

/// Register the model selection bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySelectedSurrogate>()?;
    module.add_function(wrap_pyfunction!(regression_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(cross_validate, module)?)?;
    module.add_function(wrap_pyfunction!(select_model, module)?)?;
    module.add_class::<PyValidationPlan>()?;
    Ok(())
}
