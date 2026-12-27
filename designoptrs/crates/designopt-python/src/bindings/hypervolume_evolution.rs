//! Bind single-child hypervolume selection and its deletion evidence.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population_domain::{pareto_candidate_to_python, pareto_candidates_to_python};
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2};
use designopt_point::population::{
    HypervolumeEvolutionIteration, HypervolumeEvolutionOptions, PopulationOptions,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Preserve native defaults and use the shared history parser for nested controls.
fn read_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<HypervolumeEvolutionOptions> {
    let mut options = HypervolumeEvolutionOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name = key.extract::<String>()?;
        match name.as_str() {
            "population_size" => options.population_size = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "evaluation_budget" => {
                options.evaluation_ledger = super::population::evaluation_ledger(&value)?
            }
            "hypervolume_reference_point" => {
                options.hypervolume_reference_point =
                    value.extract::<Option<RealArray1>>()?.map(|a| a.0)
            }
            "monte_carlo_samples" => options.monte_carlo_samples = checked_extract(&value)?,
            "crossover_rate" => options.crossover_rate = checked_extract(&value)?,
            "mutation_rate" => options.mutation_rate = checked_extract(&value)?,
            "crossover_index" => options.crossover_index = checked_extract(&value)?,
            "mutation_index" => options.mutation_index = checked_extract(&value)?,
            "retain_populations" => options.retain_populations = checked_extract(&value)?,
            "history" => {
                let shared = PyDict::new(value.py());
                shared.set_item("history", value)?;
                let mut population = PopulationOptions::default();
                super::population::population_options(&shared, &mut population)?;
                options.history = population.history;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown hypervolume evolution option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// The child is a single observed design. Each candidate carries its original residuals.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &HypervolumeEvolutionIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = super::point_records::record(py, record, &["population", "archive", "offspring"])?;
    for (key, rows) in [
        ("population", &record.population),
        ("archive", &record.archive),
    ] {
        item.set_item(
            key,
            rows.as_ref()
                .map(|rows| pareto_candidates_to_python(py, rows))
                .transpose()?,
        )?;
    }
    item.set_item(
        "offspring",
        record
            .offspring
            .as_ref()
            .map(|child| pareto_candidate_to_python(py, child))
            .transpose()?,
    )?;
    Ok(item)
}

/// Approximate a Pareto front with one child and one deletion per generation.
///
/// The S metric selection evolutionary multiobjective algorithm (SMS-EMOA)
/// compares exclusive hypervolume only within the worst front. It removes
/// the largest summed constraint excess first if any design is infeasible.
///
/// Parameters:
/// - `objective` returns at least two finite costs to minimize for each design.
///   With `vectorized=True`, it returns a matrix with one row per input row.
/// - `bounds`, `initial`, `constraints`, `nonfinite_policy`, `inequality_tolerances`,
///   `equality_tolerances`, `integer_variables`, `seed` and `vectorized` follow
///   `pareto_search_domain`.
/// - `options` accepts the fields of `HypervolumeEvolutionOptions`. A fixed
///   `hypervolume_reference_point` overrides automatic extreme protection.
///   Exact contributions can be expensive for four or more objectives.
///   Tradeoff: positive `monte_carlo_samples` can reduce cost but change selection.
/// - `verify_final_archive` checks the constraints again by default. Tradeoff:
///   False saves callback rows but leaves only the original observations.
/// - `progress` receives each completed generation. Return True to stop.
///
/// Returns the nondominated survivor archive, verification evidence, callback
/// counts and retained deletion records. The result does not certify optimality.
///
/// Raises `ValueError` for invalid controls or unknown keys. Callback exceptions
/// propagate. An inconsistent objective width raises `RuntimeError`.
#[pyfunction(signature = (objective, bounds, *, initial=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, verify_final_archive=true, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Use the same domain and callback arguments as other Pareto searches."
)]
fn hypervolume_evolution<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    verify_final_archive: bool,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = read_options(options)?;
    super::strength_pareto_evolution::solve(
        py,
        objective,
        bounds,
        initial,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        integer_variables,
        seed,
        &options,
        verify_final_archive,
        progress,
        vectorized,
        "hypervolume-evolution",
        designopt_point::population::hypervolume_evolution,
        iteration_to_python,
    )
}

/// Register the standalone hypervolume solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(hypervolume_evolution, module)?)
}
