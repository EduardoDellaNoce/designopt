//! Bind decomposition evolution with its weight vectors and neighbor comparisons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population_domain::pareto_candidates_to_python;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2};
use designopt_core::choice_names::unknown_choice;
use designopt_point::population::{
    DecompositionEvolutionIteration, DecompositionEvolutionOptions, DecompositionScalarization,
    DecompositionVariation, PopulationOptions,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Leave omitted options at their native defaults.
fn read_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<DecompositionEvolutionOptions> {
    let mut options = DecompositionEvolutionOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let field = key.extract::<&str>()?;
        match field {
            "population_size" => options.population_size = checked_extract(&value)?,
            "weights" => options.weights = value.extract::<Option<RealArray2>>()?.map(|a| a.0),
            "neighborhood_size" => options.neighborhood_size = checked_extract(&value)?,
            "neighborhood_probability" => {
                options.neighborhood_probability = checked_extract(&value)?
            }
            "max_replacements" => options.max_replacements = checked_extract(&value)?,
            "scalarization" => {
                let name = value.extract::<&str>()?;
                options.scalarization =
                    DecompositionScalarization::from_name(name).ok_or_else(|| {
                        PyValueError::new_err(unknown_choice(
                            field,
                            name,
                            &DecompositionScalarization::ALL
                                .map(DecompositionScalarization::as_str),
                        ))
                    })?;
            }
            "boundary_penalty" => options.boundary_penalty = checked_extract(&value)?,
            "variation" => {
                let name = value.extract::<&str>()?;
                options.variation = DecompositionVariation::from_name(name).ok_or_else(|| {
                    PyValueError::new_err(unknown_choice(
                        field,
                        name,
                        &DecompositionVariation::ALL.map(DecompositionVariation::as_str),
                    ))
                })?;
            }
            "differential_weight" => options.differential_weight = checked_extract(&value)?,
            "mutation_rate" => options.mutation_rate = checked_extract(&value)?,
            "mutation_index" => options.mutation_index = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "evaluation_budget" => {
                options.evaluation_ledger = super::population::evaluation_ledger(&value)?
            }
            "archive_size_limit" => options.archive_size_limit = checked_extract(&value)?,
            "history" => {
                let shared = PyDict::new(value.py());
                shared.set_item("history", value)?;
                let mut population = PopulationOptions::default();
                super::population::population_options(&shared, &mut population)?;
                options.history = population.history;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown decomposition evolution option: {field}"
                )));
            }
        }
    }
    Ok(options)
}

/// Copy the signed replacement matrix and preserve each candidate's residuals.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &DecompositionEvolutionIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = super::point_records::record(py, record, &["population", "archive", "offspring"])?;
    for (key, rows) in [
        ("population", &record.population),
        ("archive", &record.archive),
        ("offspring", &record.offspring),
    ] {
        item.set_item(
            key,
            rows.as_ref()
                .map(|rows| pareto_candidates_to_python(py, rows))
                .transpose()?,
        )?;
    }
    Ok(item)
}

/// Search for tradeoffs with the multiobjective evolutionary algorithm based on decomposition (MOEA/D).
///
/// Each weight vector defines one population slot. Each feasible child updates
/// the ideal point before competing with neighbors under their own weights.
/// Even after global mating, only neighboring slots can change.
///
/// Parameters:
/// - `objective` returns at least two finite minimized values per design.
///   With `vectorized=True`, it returns a matrix with one row per design.
///   Initialization uses a batch and later children arrive one at a time.
/// - `bounds`, `initial`, `constraints`, `nonfinite_policy`, `inequality_tolerances`,
///   `equality_tolerances`, `integer_variables`, `seed` and `vectorized` follow
///   `pareto_search_domain`.
/// - `options` accepts the fields of `DecompositionEvolutionOptions`. Supply
///   `weights` with one row per slot and one column per objective. Omit
///   `weights` for generated simplex directions.
/// - `verify_final_archive` checks the constraints again by default. Tradeoff:
///   False saves constraint rows but leaves only the original observations.
/// - `progress` receives each completed generation. Return True to stop.
///
/// Returns the archive, final population, counts and retained generation records.
/// The archive also considers rejected children. Nondominance holds only within
/// the returned archive. No stop certifies Pareto optimality.
///
/// Raises `ValueError` for invalid controls or unknown keys. Callback exceptions
/// propagate. An inconsistent objective width raises `RuntimeError`.
#[pyfunction(signature = (objective, bounds, *, initial=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, verify_final_archive=true, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The Pareto methods share a domain and callback interface."
)]
fn decomposition_evolution<'py>(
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
        "decomposition-evolution",
        designopt_point::population::decomposition_evolution,
        iteration_to_python,
    )
}

/// Register the standalone decomposition solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(decomposition_evolution, module)?)
}
