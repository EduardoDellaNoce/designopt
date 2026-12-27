//! Convert natural evolution strategy controls and Gaussian distribution evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::scalars::checked_extract;
use designopt_point::population::{
    NaturalEvolutionCovariance, NaturalEvolutionStrategyIteration, NaturalEvolutionStrategyOptions,
    PopulationOptions,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Read the supplied fields while preserving the native distribution and budget defaults.
pub(super) fn options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<NaturalEvolutionStrategyOptions> {
    let mut controls = NaturalEvolutionStrategyOptions::default();
    let Some(options) = options else {
        return Ok(controls);
    };
    let shared_fields = PyDict::new(options.py());
    for (key, value) in options {
        let name: String = key.extract()?;
        match name.as_str() {
            "covariance" => {
                controls.covariance = match designopt_core::choice!(
                    value.extract::<String>()?.as_str(),
                    ["full", "separable"]
                ) {
                    Some("full") => NaturalEvolutionCovariance::Full,
                    Some("separable") => NaturalEvolutionCovariance::Separable,
                    _ => {
                        return Err(PyValueError::new_err(
                            "covariance must be full or separable",
                        ));
                    }
                }
            }
            "initial_step_size" => controls.initial_step_size = checked_extract(&value)?,
            "population_size" => controls.population_size = checked_extract(&value)?,
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "history" | "invalid_objective" | "retain_populations" | "evaluation_budget" => {
                shared_fields.set_item(key, value)?;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown natural-evolution-strategy option: {name}"
                )));
            }
        }
    }
    let mut shared = PopulationOptions {
        history: controls.history,
        invalid_objective: controls.invalid_objective,
        retain_populations: controls.retain_populations,
        evaluation_ledger: controls.evaluation_ledger,
        ..Default::default()
    };
    population_options(&shared_fields, &mut shared)?;
    controls.history = shared.history;
    controls.invalid_objective = shared.invalid_objective;
    controls.retain_populations = shared.retain_populations;
    controls.evaluation_ledger = shared.evaluation_ledger;
    Ok(controls)
}

/// Copy the free-coordinate evidence, retaining the rank of the shape factors.
pub(super) fn details<'py>(
    py: Python<'py>,
    record: &NaturalEvolutionStrategyIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("free_indices", &record.free_indices)?;
    item.set_item(
        "natural_samples",
        record.natural_samples.clone().into_pyarray(py),
    )?;
    item.set_item("utilities", record.utilities.clone().into_pyarray(py))?;
    item.set_item(
        "starting_mean",
        record.starting_mean.clone().into_pyarray(py),
    )?;
    item.set_item("mean", record.mean.clone().into_pyarray(py))?;
    item.set_item("starting_step_size", record.starting_step_size)?;
    item.set_item("step_size", record.step_size)?;
    item.set_item(
        "starting_shape_factor",
        record.starting_shape_factor.clone().into_pyarray(py),
    )?;
    item.set_item("shape_factor", record.shape_factor.clone().into_pyarray(py))?;
    Ok(item)
}
