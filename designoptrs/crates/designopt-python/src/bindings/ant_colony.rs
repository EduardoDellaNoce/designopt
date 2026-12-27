//! Bind ranked Gaussian kernels and archive controls for continuous ant colony search.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::scalars::checked_extract;
use designopt_point::population::{AntColonyIteration, AntColonyOptions, PopulationOptions};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Read the flat controls and apply shared population history and budget rules.
pub(super) fn options(options: Option<&Bound<'_, PyDict>>) -> PyResult<AntColonyOptions> {
    let mut controls = AntColonyOptions::default();
    let Some(dictionary) = options else {
        return Ok(controls);
    };
    let shared = PyDict::new(dictionary.py());
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "archive_size" => controls.archive_size = checked_extract(&value)?,
            "ants" => controls.ants = checked_extract(&value)?,
            "q" => controls.q = checked_extract(&value)?,
            "xi" => controls.xi = checked_extract(&value)?,
            "rotate" => controls.rotate = checked_extract(&value)?,
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "retain_populations" => controls.retain_populations = checked_extract(&value)?,
            "history" | "evaluation_budget" => shared.set_item(key, value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown ant-colony option: {name}"
                )));
            }
        }
    }
    let mut common = PopulationOptions {
        history: controls.history,
        ..Default::default()
    };
    population_options(&shared, &mut common)?;
    controls.history = common.history;
    controls.evaluation_ledger = common.evaluation_ledger;
    Ok(controls)
}

/// Keep one direction matrix per ant and the trial records in evaluation order.
pub(super) fn details<'py>(
    py: Python<'py>,
    record: &AntColonyIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "starting_population",
        record.starting_population.clone().into_pyarray(py),
    )?;
    item.set_item(
        "rank_probabilities",
        record.rank_probabilities.clone().into_pyarray(py),
    )?;
    item.set_item("center_indices", &record.center_indices)?;
    let directions = record.directions.as_ref().map(|matrices| {
        matrices
            .iter()
            .map(|matrix| matrix.clone().into_pyarray(py))
            .collect::<Vec<_>>()
    });
    item.set_item("directions", directions)?;
    item.set_item(
        "standard_deviations",
        record.standard_deviations.clone().into_pyarray(py),
    )?;
    item.set_item("trials", record.trials.clone().into_pyarray(py))?;
    item.set_item(
        "trial_objectives",
        record.trial_objectives.clone().into_pyarray(py),
    )?;
    item.set_item(
        "trial_constraint_excess",
        record.trial_constraint_excess.clone().into_pyarray(py),
    )?;
    item.set_item(
        "trial_evaluations",
        record
            .trial_evaluations
            .as_ref()
            .map(|records| super::point_records::optional_evaluations(py, records))
            .transpose()?,
    )?;
    Ok(item)
}
