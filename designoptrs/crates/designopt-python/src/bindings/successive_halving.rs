//! Bind successive halving and Hyperband with one resource per objective batch.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::choice_names::unknown_choice;
use designopt_point::successive_halving::{
    SuccessiveHalvingBrackets, SuccessiveHalvingIteration, SuccessiveHalvingOptions,
    successive_halving,
};
use designopt_point::{EvaluationBudget, MultiFidelityProblem};
use ndarray::{Array1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList};

use super::scalars::checked_extract;
use super::{
    callback_failure, core_evaluation::callback_array, extract_point_bounds, native_error,
    point_records,
};

/// Read the supplied fields before the native solver checks their domains and combinations.
fn settings(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<SuccessiveHalvingOptions> {
    let mut options = SuccessiveHalvingOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        match key.extract::<&str>()? {
            "brackets" => {
                let name = value.extract::<&str>()?;
                options.brackets = SuccessiveHalvingBrackets::from_name(name).ok_or_else(|| {
                    PyValueError::new_err(unknown_choice(
                        "brackets",
                        name,
                        &SuccessiveHalvingBrackets::ALL.map(SuccessiveHalvingBrackets::as_str),
                    ))
                })?;
            }
            "reduction_factor" => options.reduction_factor = checked_extract(&value)?,
            "n_designs" => options.n_designs = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "seed" => options.seed = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown successive_halving option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Restore exact Python integers when the native serializer needs a decimal string.
fn rung_to_python<'py>(
    py: Python<'py>,
    rung: &SuccessiveHalvingIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, rung, &[])?;
    if rung.planned_size.bits() > 64 {
        let digits = item.as_any().get_item("planned_size")?;
        item.set_item("planned_size", py.get_type::<PyInt>().call1((digits,))?)?;
    }
    Ok(item)
}

/// Minimize a multi-fidelity objective by promoting promising designs.
///
/// Each rung evaluates a batch at one resource. The best fraction advances to a
/// higher resource. A promotion costs a new row and the full higher resource.
///
/// - `objective(points, resource)` receives a copy of the design matrix and a
///   scalar resource. Return one finite value per row as a vector or single column.
/// - `bounds` is a finite PointBounds or DesignBox. Resources are finite with
///   `0 < min_resource <= max_resource`. The maximum defines the target.
/// - `evaluation_budget` limits objective rows. `resource_budget` limits their total
///   resource. Both accept nonnegative limits or None for no limit.
/// - `options["brackets"]` selects "hyperband" (default) or "single". A single
///   bracket spends less but depends more on early rankings. Only "single"
///   accepts a positive `n_designs` to replace the automatic sample size.
/// - `reduction_factor` is an integer of at least 2 (default 3). The best
///   floor(n / reduction_factor) rows advance. `seed` is an unsigned 64-bit
///   integer (default 0).
/// - `max_iterations` limits completed rungs (default None). `max_evaluations`
///   adds a row limit (default 100000). Both accept nonnegative integers or None.
/// - `progress(record)` sees each completed rung. Return True to stop. Positive
///   `history_stride` (1) and `history_limit` (None for no cap) affect only history.
///
/// Return the best design at the highest observed resource, work counts and
/// all nonempty rungs. A partial rung can supply the best design. Its rows
/// count toward both budgets. The target value is None until a design reaches
/// max_resource. Schedule completion gives no convergence evidence.
/// Invalid controls or rows raise TypeError or ValueError. Callback exceptions propagate.
#[pyfunction(name = "successive_halving", signature = (objective, bounds, min_resource, max_resource, *, evaluation_budget=None, resource_budget=None, options=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the resource domain and the independent budgets explicit."
)]
fn py_successive_halving<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] min_resource: f64,
    #[pyo3(from_py_with = checked_extract)] max_resource: f64,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] resource_budget: Option<f64>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    let options = settings(options)?;
    let errors = RefCell::new(None);
    let mut evaluate = |points: ArrayView2<'_, f64>, resource: f64| {
        let rows = objective
            .call1((points.to_owned().into_pyarray(py), resource))
            .and_then(|value| callback_array(&value))
            .and_then(|rows| {
                if !matches!(rows.shape(), [_] | [_, 1]) {
                    return Err(PyValueError::new_err(
                        "objective must return a vector or a single column of values",
                    ));
                }
                Ok(Array1::from_iter(rows))
            });
        match rows {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut problem = MultiFidelityProblem::new(
        &mut evaluate,
        extract_point_bounds(bounds)?,
        min_resource,
        max_resource,
        EvaluationBudget {
            total: evaluation_budget,
        },
        resource_budget,
    )
    .map_err(native_error)?;
    let mut observer = |record: &SuccessiveHalvingIteration| {
        let answer = rung_to_python(py, record)
            .and_then(|row| progress.as_ref().expect("supplied progress").call1((row,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match answer {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = successive_halving(
        &mut problem,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let item = point_records::record(py, &result, &["rungs", "history"])?;
    for (name, records) in [("rungs", &result.rungs), ("history", &result.history)] {
        let rows = PyList::empty(py);
        for record in records {
            rows.append(rung_to_python(py, record)?)?;
        }
        item.set_item(name, rows)?;
    }
    Ok(item)
}

/// Register the multi-fidelity solver with the native extension.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_successive_halving, module)?)
}
