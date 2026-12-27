//! Strength Pareto evolution and shared Python callbacks for vector evolution methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::point::{PythonConstraints, PythonMultiObjective};
use super::population_domain::{evolution_result_to_python, pareto_candidates_to_python};
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::population::{
    FeasibleParetoResult, ParetoProblem, PopulationOptions, StrengthParetoEvolutionIteration,
    StrengthParetoEvolutionOptions,
};
use ndarray::ArrayView2;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Keep native defaults and use the domain population rules for nested options.
fn read_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<StrengthParetoEvolutionOptions> {
    let mut options = StrengthParetoEvolutionOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name = key.extract::<String>()?;
        match name.as_str() {
            "population_size" => options.population_size = checked_extract(&value)?,
            "archive_size" => options.archive_size = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "evaluation_budget" => {
                options.evaluation_ledger = super::population::evaluation_ledger(&value)?
            }
            "crossover_rate" => options.crossover_rate = checked_extract(&value)?,
            "mutation_rate" => options.mutation_rate = checked_extract(&value)?,
            "mutation_scale" => options.mutation_scale = checked_extract(&value)?,
            "retain_pool" => options.retain_pool = checked_extract(&value)?,
            "history" => {
                let shared = PyDict::new(value.py());
                shared.set_item("history", value)?;
                let mut population = PopulationOptions::default();
                super::population::population_options(&shared, &mut population)?;
                options.history = population.history;
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown strength Pareto evolution option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Convert each retained observation with its own constraint witness.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &StrengthParetoEvolutionIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item =
        super::point_records::record(py, record, &["archive", "population", "offspring", "pool"])?;
    for (key, rows) in [
        ("archive", &record.archive),
        ("population", &record.population),
        ("offspring", &record.offspring),
        ("pool", &record.pool),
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

type EvolutionSolver<O, I, R> = for<'a> fn(
    &mut ParetoProblem<'_, '_>,
    Option<ArrayView2<'_, f64>>,
    &mut ChaCha8Rng,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + 'a)>,
) -> designopt_core::Result<R>;

/// Use the same candidate representation for progress and retained records.
#[allow(
    clippy::too_many_arguments,
    reason = "The standalone methods share their Python signature, solver and record conversion."
)]
pub(super) fn solve<'py, O, I>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    integer_variables: Option<Vec<usize>>,
    seed: u64,
    options: &O,
    verify_final_archive: bool,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    method: &str,
    solver: EvolutionSolver<O, I, FeasibleParetoResult<I>>,
    convert: fn(Python<'py>, &I) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = run(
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
        options,
        verify_final_archive,
        progress,
        vectorized,
        solver,
        convert,
    )?;
    evolution_result_to_python(py, &result, seed, method, convert)
}

/// Share callback validation and error propagation across Pareto searches.
#[allow(
    clippy::too_many_arguments,
    reason = "The search inputs follow the Python signature."
)]
pub(super) fn run<'py, O, I, R>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    integer_variables: Option<Vec<usize>>,
    seed: u64,
    options: &O,
    verify_final_archive: bool,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    solver: EvolutionSolver<O, I, R>,
    convert: fn(Python<'py>, &I) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<R> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("constraints", constraints.as_ref()),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|callback| !callback.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "residual tolerances require constraints",
        ));
    }
    let errors = RefCell::new(None);
    let mut vector = PythonMultiObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints.as_ref().map(|callable| PythonConstraints {
        py,
        callable,
        errors: &errors,
        vectorized,
    });
    let mut nonlinear = if let Some(residuals) = residuals.as_mut() {
        Some(super::constrained::apply_nonfinite_policy(
            NonlinearConstraints::with_optional_tolerances(
                residuals,
                inequality_tolerances.map(|a| a.0),
                equality_tolerances.map(|a| a.0),
            )
            .map_err(native_error)?,
            nonfinite_policy,
        )?)
    } else {
        if designopt_core::choice!(nonfinite_policy, ["error", "reject"]).is_none() {
            return Err(PyValueError::new_err(
                "nonfinite_policy must be error or reject",
            ));
        }
        None
    };
    let mut problem = ParetoProblem::new(&mut vector, &bounds.inner);
    problem.constraints = nonlinear.as_mut();
    problem.integer_variables = integer_variables.unwrap_or_default();
    problem.verify_final_archive = verify_final_archive;
    let mut observer = |record: &I| {
        let reply = convert(py, record)
            .and_then(|item| progress.as_ref().expect("progress supplied").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = solver(
        &mut problem,
        initial.as_ref().map(|array| array.as_array()),
        &mut ChaCha8Rng::seed_from_u64(seed),
        options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Approximate a feasible front by the Strength Pareto Evolutionary Algorithm 2 (SPEA2).
///
/// The mating archive keeps dominated parents when the nondominated rows leave
/// vacancies. When too many rows qualify, SPEA2 removes one crowded member at
/// a time and updates the neighbor distances before each removal.
///
/// Parameters:
/// - `objective` returns at least two finite minimized values per design, even at
///   infeasible designs. With `vectorized=True`, it returns a matrix with one row per design.
/// - `bounds`, `initial`, `constraints`, `nonfinite_policy`, `inequality_tolerances`,
///   `equality_tolerances`, `integer_variables`, `seed` and `vectorized` follow
///   `pareto_search_domain`.
/// - `options` accepts the fields of `StrengthParetoEvolutionOptions`. Set `archive_size`
///   to limit the number of parents. Set `retain_pool` to inspect all fitness inputs.
/// - `verify_final_archive` checks the constraints again by default. Setting it
///   to False saves one constraint evaluation per tradeoff and relies on the original observations.
/// - `progress` receives each completed generation. Return True to stop.
///
/// Returns the mating archive in `final_population`. The `archive` field reports
/// distinct feasible nondominated observations. A denied final check leaves
/// qualification unavailable. No stop certifies Pareto optimality.
///
/// Raises `ValueError` for invalid controls or unknown keys and `RuntimeError`
/// for an invalid objective width. Callback exceptions propagate.
#[pyfunction(signature = (objective, bounds, *, initial=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, verify_final_archive=true, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The Pareto methods share a domain and callback interface."
)]
fn strength_pareto_evolution<'py>(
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
    solve(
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
        "strength-pareto-evolution",
        designopt_point::population::strength_pareto_evolution,
        iteration_to_python,
    )
}

/// Register the standalone strength Pareto solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(strength_pareto_evolution, module)?)
}
