//! Artificial bee colony controls and recorded source choices.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::scalars::checked_extract;
use designopt_point::population::{ArtificialBeeColonyIteration, ArtificialBeeColonyOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Apply only the supplied population controls to the native colony defaults.
pub(super) fn options(options: Option<&Bound<'_, PyDict>>) -> PyResult<ArtificialBeeColonyOptions> {
    let mut controls = ArtificialBeeColonyOptions::default();
    if let Some(fields) = options {
        for (key, value) in fields {
            let name: String = key.extract()?;
            match name.as_str() {
                "population" => {
                    population_options(value.cast::<PyDict>()?, &mut controls.population)?
                }
                "limit" => controls.limit = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown artificial bee colony option: {name}"
                    )));
                }
            }
        }
    }
    Ok(controls)
}

/// Copy the trial matrices and the per-source and per-visit lists in native order.
pub(super) fn details<'py>(
    py: Python<'py>,
    record: &ArtificialBeeColonyIteration,
) -> PyResult<Bound<'py, PyDict>> {
    super::point_records::record(py, record, &[])
}
