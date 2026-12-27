//! Read controls for the evolutionary strategy with Cauchy distribution (ESCH).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::scalars::checked_extract;
use designopt_point::population::{EschOptions, PopulationOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Keep the native mutation rule when the caller omits the count or supplies None.
pub(super) fn options(options: Option<&Bound<'_, PyDict>>) -> PyResult<EschOptions> {
    let mut controls = EschOptions::default();
    let Some(options) = options else {
        return Ok(controls);
    };
    let shared = PyDict::new(options.py());
    for (key, value) in options {
        match key.extract::<&str>()? {
            "population_size" => controls.population_size = checked_extract(&value)?,
            "offspring_count" => controls.offspring_count = checked_extract(&value)?,
            "mutation_count" => controls.mutation_count = checked_extract(&value)?,
            "cauchy_scale" => controls.cauchy_scale = checked_extract(&value)?,
            "max_iterations" => controls.max_iterations = checked_extract(&value)?,
            "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
            "history" | "evaluation_budget" => shared.set_item(&key, value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown esch option: {name}"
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
