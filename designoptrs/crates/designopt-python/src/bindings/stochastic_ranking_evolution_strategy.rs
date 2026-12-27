//! Convert stochastic ranking controls and per-generation evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::native_error;
use super::population::population_options;
use super::scalars::checked_extract;
use designopt_point::population::{
    StochasticRankingEvolutionStrategyIteration, StochasticRankingEvolutionStrategyOptions,
    StochasticRankingVariant,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Read only recognized controls. Missing fields keep the native defaults.
pub(super) fn options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<StochasticRankingEvolutionStrategyOptions> {
    let mut controls = StochasticRankingEvolutionStrategyOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "population" => {
                    population_options(value.cast::<PyDict>()?, &mut controls.population)?
                }
                "variant" => {
                    let given: String = value.extract()?;
                    controls.variant =
                        StochasticRankingVariant::from_name(&given).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "variant",
                                &given,
                                &["isres", "sres"],
                            ))
                        })?;
                }
                "parent_count" => controls.parent_count = checked_extract(&value)?,
                "objective_probability" => {
                    controls.objective_probability = checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown stochastic ranking option: {name}"
                    )));
                }
            }
        }
    }
    controls.validate().map_err(native_error)?;
    Ok(controls)
}

/// Copy the starting rows, selected parents and offspring diagnostics in native order.
pub(super) fn details<'py>(
    py: Python<'py>,
    record: &StochasticRankingEvolutionStrategyIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "starting_population",
        record.starting_population.to_owned().into_pyarray(py),
    )?;
    item.set_item("selected_indices", &record.selected_indices)?;
    item.set_item("step_sizes", record.step_sizes.to_owned().into_pyarray(py))?;
    item.set_item(
        "ranking_violation",
        record.ranking_violation.to_owned().into_pyarray(py),
    )?;
    Ok(item)
}
