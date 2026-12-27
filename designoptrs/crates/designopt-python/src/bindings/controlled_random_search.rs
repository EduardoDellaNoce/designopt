//! Read controlled random search options and copy each simplex and its trial evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::scalars::checked_extract;
use designopt_point::population::{
    ControlledRandomSearchIteration, ControlledRandomSearchOptions, PopulationOptions,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Keep the dimension-dependent size unless the caller supplies a population size.
pub(super) fn options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<ControlledRandomSearchOptions> {
    let mut controls = ControlledRandomSearchOptions::default();
    let Some(options) = options else {
        return Ok(controls);
    };
    let shared = PyDict::new(options.py());
    for (key, value) in options {
        let name: String = key.extract()?;
        match name.as_str() {
            "population_size" => controls.population_size = checked_extract(&value)?,
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "history" | "evaluation_budget" => shared.set_item(key, value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown controlled-random-search option: {name}"
                )));
            }
        }
    }
    let mut population = PopulationOptions {
        history: controls.history,
        ..Default::default()
    };
    population_options(&shared, &mut population)?;
    controls.history = population.history;
    controls.evaluation_ledger = population.evaluation_ledger;
    Ok(controls)
}

/// Copy the starting rows, the reflection and any mutation in evaluation order.
pub(super) fn details<'py>(
    py: Python<'py>,
    record: &ControlledRandomSearchIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "starting_population",
        record.starting_population.clone().into_pyarray(py),
    )?;
    item.set_item("simplex_indices", &record.simplex_indices)?;
    item.set_item("worst_index", record.worst_index)?;
    item.set_item("trials", record.trials.clone().into_pyarray(py))?;
    item.set_item("trial_objectives", &record.trial_objectives)?;
    item.set_item("trial_constraint_excess", &record.trial_constraint_excess)?;
    item.set_item("accepted", record.accepted)?;
    Ok(item)
}
