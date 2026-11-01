//! Independent diagnostic vectors and observation or direct quadratic training weights through native validation.

use super::callback_surrogate::ModelTemplate;
use super::model_selection::{
    PyValidationPlan, cross_validation_result, selection_options, selection_result,
    validation_options,
};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_surrogate::{
    ModelCandidate, SurrogateModel, ValidationTrainingWeights, ValidationWeightOptions,
};
use ndarray::Array2;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Inspect a real numeric array without requesting a float64 copy; Boolean arrays follow the separate numeric-array contract.
/// Existing ndarray inputs normally keep their storage during inspection. Python sequences can allocate during numpy.asarray.
fn inspected_array<'py>(value: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let array = PyModule::import(value.py(), "numpy")?.call_method1("asarray", (value,))?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    if !matches!(kind.as_str(), "b" | "i" | "u" | "f") {
        return Err(PyTypeError::new_err(
            "validation weights require real numeric arrays, excluding complex and object values",
        ));
    }
    let dimensions = checked_extract::<usize>(&array.getattr("ndim")?)?;
    Ok((array, dimensions))
}

/// Check one square matrix's raw-row shape and entry budget before making its owned native float64 copy.
/// Numerical finiteness, symmetry, and positive-semidefinite fit checks remain native or model-owned.
fn matrix_from_python(
    value: &Bound<'_, PyAny>,
    raw_rows: usize,
    maximum_entries: usize,
) -> PyResult<Array2<f64>> {
    let (array, dimensions) = inspected_array(value)?;
    if dimensions != 2 {
        return Err(PyTypeError::new_err(
            "quadratic training weights must be a two-dimensional matrix",
        ));
    }
    let shape = checked_extract::<Vec<usize>>(&array.getattr("shape")?)?;
    if shape.as_slice() != [raw_rows, raw_rows] {
        return Err(PyValueError::new_err(
            "quadratic training weights must be square with one row and column per raw observation",
        ));
    }
    let entries = raw_rows
        .checked_mul(raw_rows)
        .ok_or_else(|| PyValueError::new_err("quadratic weight matrix entry count overflows"))?;
    if entries > maximum_entries {
        return Err(PyValueError::new_err(
            "quadratic weight matrix exceeds maximum_matrix_entries before native copying",
        ));
    }
    Ok(array.extract::<RealArray2>()?.0)
}

/// Copy a one-dimensional real weight vector after checking its raw observation alignment.
fn vector_from_python(value: &Bound<'_, PyAny>, raw_rows: usize) -> PyResult<ndarray::Array1<f64>> {
    let (array, dimensions) = inspected_array(value)?;
    if dimensions != 1 {
        return Err(PyTypeError::new_err(
            "observation and diagnostic weights must be one-dimensional vectors",
        ));
    }
    let shape = checked_extract::<Vec<usize>>(&array.getattr("shape")?)?;
    if shape.as_slice() != [raw_rows] {
        return Err(PyValueError::new_err(
            "weight vector must have one entry per raw observation",
        ));
    }
    Ok(array.extract::<RealArray1>()?.0)
}

/// Resolve independent weights and native resource budgets; inspect caps before copying a matrix regardless of dictionary order.
fn weight_options(
    dictionary: Option<&Bound<'_, PyDict>>,
    raw_rows: usize,
) -> PyResult<ValidationWeightOptions> {
    let mut options = ValidationWeightOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, _) in dictionary {
        let name: String = key.extract()?;
        if !matches!(
            name.as_str(),
            "training_weights"
                | "diagnostic_weights"
                | "maximum_matrix_entries"
                | "maximum_model_fits"
        ) {
            return Err(PyValueError::new_err(format!(
                "unknown validation weight option: {name}"
            )));
        }
    }
    if let Some(value) = dictionary.get_item("maximum_matrix_entries")? {
        options.maximum_matrix_entries = checked_extract(&value)?;
    }
    if let Some(value) = dictionary.get_item("maximum_model_fits")? {
        options.maximum_model_fits = checked_extract(&value)?;
    }
    if let Some(value) = dictionary.get_item("training_weights")?
        && !value.is_none()
    {
        let (array, dimensions) = inspected_array(&value)?;
        options.training_weights = Some(match dimensions {
            1 => ValidationTrainingWeights::Observation(vector_from_python(&array, raw_rows)?),
            2 => ValidationTrainingWeights::QuadraticMatrix(matrix_from_python(
                &array,
                raw_rows,
                options.maximum_matrix_entries,
            )?),
            _ => {
                return Err(PyTypeError::new_err(
                    "training_weights must be a vector or square matrix; scalar weights are not supported",
                ));
            }
        });
    }
    if let Some(value) = dictionary.get_item("diagnostic_weights")?
        && !value.is_none()
    {
        options.diagnostic_weights = Some(vector_from_python(&value, raw_rows)?);
    }
    Ok(options)
}

/// Fit fresh native or explicit callback models with independently selected diagnostic and training weights.
/// A square W defines r^T W r directly. Native code filters raw paired rows once and selects both matrix axes for every fold and final fit.
/// Resource, shape, ambiguity, and positive held-out diagnostic-mass checks precede model factories; unsupported generalized models reject fitting.
#[pyfunction]
#[pyo3(signature=(model, samples, measures, *, options=None, weights=None))]
fn cross_validate_with_weights<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    samples: RealArray2,
    measures: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
    weights: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = validation_options(options)?;
    let weights = weight_options(weights, samples.0.nrows())?;
    model.errors.borrow_mut().take();
    let record = designopt_surrogate::cross_validate_with_weights(
        || model.inner.clone(),
        samples.as_array(),
        measures.as_array(),
        &settings,
        &weights,
    );
    cross_validation_result(py, model.finish(record)?, model.errors.clone())
}

/// Select models with independent training/diagnostic weights, optional literal accepted-row folds, and optional strict scalar loss.
/// The native loss sees complete accepted-order truth/prediction copies and is preflighted on truth/truth before any model fit.
/// Final fitting uses all accepted rows and the full accepted training weights. Selection has no invented raw-row mapping field.
#[pyfunction]
#[pyo3(signature=(candidates, samples, measures, *, options=None, plan=None, loss=None, weights=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep literal folds, scoring policy, and independent fitting weights explicit."
)]
fn select_model_with_weights<'py>(
    py: Python<'py>,
    candidates: Vec<(String, ModelTemplate)>,
    samples: RealArray2,
    measures: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
    plan: Option<&PyValidationPlan>,
    loss: Option<Py<PyAny>>,
    weights: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    if loss
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(PyTypeError::new_err("loss must be callable or None"));
    }
    let settings = selection_options(options)?;
    let weights = weight_options(weights, samples.0.nrows())?;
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
        let result = loss
            .as_ref()
            .expect("installed custom loss")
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
    let record = designopt_surrogate::select_model_with_weights(
        &mut factories,
        samples.as_array(),
        measures.as_array(),
        &settings,
        plan.map(|value| &value.inner),
        scorer,
        &weights,
    );
    if let Some(error) = loss_errors.borrow_mut().take() {
        return Err(error);
    }
    for error in &errors {
        if let Some(error) = error.borrow_mut().take() {
            return Err(error);
        }
    }
    let record = record.map_err(native_error)?;
    let selected_errors = errors[record.selected_index].clone();
    selection_result(py, record, selected_errors)
}

/// Register the complete additive native validation-weight entry points.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(cross_validate_with_weights, module)?)?;
    module.add_function(wrap_pyfunction!(select_model_with_weights, module)?)?;
    Ok(())
}
