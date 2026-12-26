//! Bind the Bayesian tradeoff search and its acquisition evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::bayesian::PyBayesianSurrogate;
use super::constrained::PyConstraintResiduals;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, counts_to_python};
use designopt_point::multiobjective_bayesian_optimization::{
    MultiobjectiveBayesianAcquisition, MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions, MultiobjectiveBayesianResult,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::rc::Rc;

/// Keep native defaults for omitted keys. The first objective row determines the sampling policy.
fn read_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<MultiobjectiveBayesianOptions> {
    let mut options = MultiobjectiveBayesianOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name = key.extract::<String>()?;
        match name.as_str() {
            "acquisition" => {
                let text: String = checked_extract(&value)?;
                options.acquisition = MultiobjectiveBayesianAcquisition::from_name(&text)
                    .ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "acquisition",
                            &text,
                            &MultiobjectiveBayesianAcquisition::ALL
                                .map(MultiobjectiveBayesianAcquisition::as_str),
                        ))
                    })?;
            }
            "initial_evaluations" => options.initial_evaluations = checked_extract(&value)?,
            "trial_batch_size" => options.trial_batch_size = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "evaluation_budget" => {
                options.evaluation_ledger = super::population::evaluation_ledger(&value)?
            }
            "augmentation" => options.augmentation = checked_extract(&value)?,
            "hypervolume_reference_point" => {
                options.hypervolume_reference_point =
                    value.extract::<Option<RealArray1>>()?.map(|a| a.0)
            }
            "monte_carlo_samples" => options.monte_carlo_samples = checked_extract(&value)?,
            "fit_hyperparameters" => options.fit_hyperparameters = checked_extract(&value)?,
            "retain_surrogates" => options.retain_surrogates = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown multiobjective Bayesian optimization option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// The observer and retained history receive the same model and array types.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &MultiobjectiveBayesianIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    item.set_item("front_change", record.front_change)?;
    item.set_item("stall_iterations", record.stall_iterations)?;
    for (name, rows) in [
        ("offspring", &record.offspring),
        ("offspring_objectives", &record.offspring_objectives),
        ("population", &record.population),
        ("population_objectives", &record.population_objectives),
        ("pareto_designs", &record.pareto_designs),
        ("pareto_objectives", &record.pareto_objectives),
        ("trial_points", &record.trial_points),
    ] {
        item.set_item(name, rows.to_owned().into_pyarray(py))?;
    }
    item.set_item(
        "population_violations",
        record.population_violations.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "nondominated",
        record.nondominated.to_owned().into_pyarray(py),
    )?;
    item.set_item("hypervolume", record.hypervolume)?;
    item.set_item("acquisition", record.acquisition.as_str())?;
    item.set_item(
        "weights",
        record
            .weights
            .as_ref()
            .map(|w| w.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "predicted_improvement",
        record.predicted_improvement.to_owned().into_pyarray(py),
    )?;
    let surrogates = PyList::empty(py);
    for model in &record.surrogates {
        surrogates.append(PyBayesianSurrogate {
            model: Rc::new(model.clone()),
        })?;
    }
    item.set_item("surrogates", surrogates)?;
    item.set_item(
        "log_marginal_likelihoods",
        record.log_marginal_likelihoods.to_owned().into_pyarray(py),
    )?;
    item.set_item("training_sample_count", record.training_sample_count)?;
    Ok(item)
}

/// Keep unavailable qualification distinct from an empty archive.
fn result_to_python<'py>(
    py: Python<'py>,
    result: MultiobjectiveBayesianResult,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("method", "multiobjective-bayesian-optimization")?;
    item.set_item("seed", seed)?;
    item.set_item("random_algorithm", "ChaCha8Rng (rand_chacha 0.9)")?;
    item.set_item("pareto_designs", result.pareto_designs.into_pyarray(py))?;
    item.set_item(
        "pareto_objectives",
        result.pareto_objectives.into_pyarray(py),
    )?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("budget_exhausted", result.budget_exhausted)?;
    item.set_item("qualification_available", result.qualification_available)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    item.set_item("final_population", result.final_population.into_pyarray(py))?;
    item.set_item(
        "final_population_objectives",
        result.final_population_objectives.into_pyarray(py),
    )?;
    if let Some(rows) = result.final_population_constraints {
        let residuals = PyList::empty(py);
        for inner in rows {
            residuals.append(PyConstraintResiduals { inner })?;
        }
        item.set_item("final_population_constraints", residuals)?;
    } else {
        item.set_item("final_population_constraints", py.None())?;
    }
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    item.set_item(
        "hypervolume_reference_point",
        result
            .hypervolume_reference_point
            .map(|r| r.into_pyarray(py)),
    )?;
    item.set_item("final_hypervolume", result.final_hypervolume)?;
    item.set_item("model_fits", result.model_fits)?;
    item.set_item("acquisition_rows", result.acquisition_rows)?;
    Ok(item)
}

/// Search for feasible tradeoffs with one new observation per acquisition.
///
/// The default acquisition `"parego"` fits a Gaussian process to a new weighted
/// score at each step. Expected hypervolume improvement (`"ehvi"`) fits a model
/// to each objective. Both rank distinct projected trials by latent predictions.
///
/// Parameters
/// ----------
/// - `objective` returns at least two finite minimized values per design, even at
///   infeasible designs. With `vectorized=True`, it returns a matrix with one row per design.
/// - `bounds`, `initial`, `constraints`, `nonfinite_policy`, `inequality_tolerances`,
///   `equality_tolerances`, `integer_variables`, `seed` and `vectorized` follow
///   `pareto_search_domain`. All starts must fit `initial_evaluations`.
/// - `options` accepts the fields of `MultiobjectiveBayesianOptions`. The `"ehvi"`
///   acquisition uses exact planar integration. Above two objectives it requires
///   positive `monte_carlo_samples`. Fewer samples save work but can change the ranking.
/// - `verify_final_archive` checks the constraints again by default. False saves
///   callback rows and relies on the original observations.
/// - `progress` receives every completed acquisition. Return True to stop.
///
/// Returns the feasible observed archive, trial scores, fit diagnostics and callback
/// counts. A denied archive check leaves feasibility and final volume unavailable.
/// No stop certifies Pareto optimality.
///
/// Raises `ValueError` for invalid controls or unknown keys and `RuntimeError`
/// for changed objective width or nonfinite objectives. Callback exceptions propagate.
#[pyfunction(signature = (objective, bounds, *, initial=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, verify_final_archive=true, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The Pareto methods share a domain and callback interface."
)]
fn multiobjective_bayesian_optimization<'py>(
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
    let result = super::strength_pareto_evolution::run(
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
        &read_options(options)?,
        verify_final_archive,
        progress,
        vectorized,
        designopt_point::multiobjective_bayesian_optimization::multiobjective_bayesian_optimization,
        iteration_to_python,
    )?;
    result_to_python(py, result, seed)
}

/// Register the standalone Bayesian tradeoff search.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        multiobjective_bayesian_optimization,
        module
    )?)
}
