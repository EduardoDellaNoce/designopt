//! Derivative-free pattern search by coordinate polling.

use super::{PyDesignBox, RealArray1, callback_failure, native_error};
use designopt_point::{
    PatternSearchIteration, PatternSearchOptions, PatternSearchResult, pattern_search,
};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Read the pattern search options over the defaults; an unknown key raises `ValueError`.
pub(super) fn options_from_python(
    dictionary: Option<&Bound<'_, PyDict>>,
    mut options: PatternSearchOptions,
) -> PyResult<PatternSearchOptions> {
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "initial_mesh_size" => {
                    options.initial_mesh_size = super::scalars::checked_extract(&value)?
                }
                "mesh_expansion" => {
                    options.mesh_expansion = super::scalars::checked_extract(&value)?
                }
                "mesh_contraction" => {
                    options.mesh_contraction = super::scalars::checked_extract(&value)?
                }
                "mesh_tolerance" => {
                    options.mesh_tolerance = super::scalars::checked_extract(&value)?
                }
                "objective_tolerance" => {
                    options.objective_tolerance = super::scalars::checked_extract(&value)?
                }
                "complete_poll" => options.complete_poll = super::scalars::checked_extract(&value)?,
                "randomize_poll" => {
                    options.randomize_poll = super::scalars::checked_extract(&value)?
                }
                "random_seed" => options.random_seed = super::scalars::checked_extract(&value)?,
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "history_stride" => {
                    options.history_stride = super::scalars::checked_extract(&value)?
                }
                "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown pattern-search option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Return a new dict with the default pattern search options.
///
/// The defaults poll in order and stop at the first improvement (`complete_poll=False`).
#[pyfunction]
fn pattern_search_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let options = PatternSearchOptions::default();
    let dictionary = PyDict::new(py);
    dictionary.set_item("max_iterations", options.max_iterations)?;
    dictionary.set_item("max_evaluations", options.max_evaluations)?;
    dictionary.set_item("initial_mesh_size", options.initial_mesh_size)?;
    dictionary.set_item("mesh_expansion", options.mesh_expansion)?;
    dictionary.set_item("mesh_contraction", options.mesh_contraction)?;
    dictionary.set_item("mesh_tolerance", options.mesh_tolerance)?;
    dictionary.set_item("objective_tolerance", options.objective_tolerance)?;
    dictionary.set_item("complete_poll", options.complete_poll)?;
    dictionary.set_item("randomize_poll", options.randomize_poll)?;
    dictionary.set_item("random_seed", options.random_seed)?;
    dictionary.set_item("retain_history", options.retain_history)?;
    dictionary.set_item("history_stride", options.history_stride)?;
    dictionary.set_item("history_limit", options.history_limit)?;
    Ok(dictionary)
}

/// Copy one poll iteration and its evaluated candidates.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &PatternSearchIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("iteration", record.iteration)?;
    dictionary.set_item(
        "starting_point",
        record.starting_point.to_owned().into_pyarray(py),
    )?;
    dictionary.set_item("point", record.point.to_owned().into_pyarray(py))?;
    dictionary.set_item("objective_value", record.objective_value)?;
    dictionary.set_item("mesh_size", record.mesh_size)?;
    dictionary.set_item("next_mesh_size", record.next_mesh_size)?;
    dictionary.set_item("poll_complete", record.poll_complete)?;
    dictionary.set_item("n_poll_evaluations", record.n_poll_evaluations)?;
    dictionary.set_item("accepted", record.accepted)?;
    let evaluations = PyList::empty(py);
    for trial in &record.poll_evaluations {
        let item = PyDict::new(py);
        item.set_item("point", trial.point.to_owned().into_pyarray(py))?;
        item.set_item("objective_value", trial.objective_value)?;
        item.set_item("accepted", trial.accepted)?;
        evaluations.append(item)?;
    }
    dictionary.set_item("poll_evaluations", evaluations)?;
    let counts = super::counts_to_python(py, &record.counts)?;
    dictionary.set_item("counts", counts)?;
    dictionary.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(dictionary)
}

/// Copy a pattern search result: the best design, the status, and the optional history.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &PatternSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("point", result.point.to_owned().into_pyarray(py))?;
    dictionary.set_item("objective_value", result.objective_value)?;
    dictionary.set_item(
        "initial_point",
        result.initial_point.to_owned().into_pyarray(py),
    )?;
    dictionary.set_item("initial_objective_value", result.initial_objective_value)?;
    dictionary.set_item("status", result.status.as_str())?;
    dictionary.set_item("solver_status", result.solver_status.as_str())?;
    dictionary.set_item("success", result.success)?;
    dictionary.set_item("feasible", result.feasible)?;
    dictionary.set_item("message", &result.message)?;
    dictionary.set_item("n_iterations", result.n_iterations)?;
    let counts = super::counts_to_python(py, &result.counts)?;
    dictionary.set_item("counts", counts)?;
    dictionary.set_item("final_mesh_size", result.final_mesh_size)?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    dictionary.set_item("history", history)?;
    Ok(dictionary)
}

/// Minimize `objective` inside a finite box without derivatives, by pattern search.
///
/// Convergence means that an unsuccessful complete poll reduced the mesh to the tolerance. It does not prove
/// gradient stationarity or global optimality.
///
/// Parameters:
/// - `objective(point)`: receives a copy of a point and returns a finite real value.
/// - `options`: `max_iterations` 100, `max_evaluations` 10000 (it counts objective and constraint rows),
///   `initial_mesh_size` 0.1, `mesh_expansion` 2.0, `mesh_contraction` 0.5, `mesh_tolerance` 1e-6,
///   `objective_tolerance` 0.0, `complete_poll` False, `randomize_poll` False, `random_seed` 0,
///   `retain_history` True, `history_stride` 1, and `history_limit` None. A complete poll can cost more and
///   follow another path than the default first-improvement poll.
/// - `progress(poll)`: receives a copy of each poll dict; True requests a stop.
/// - `vectorized`: when True, `objective` receives a 2-D array of design rows and returns one value per row.
///   Only a complete poll is one call; the first-improvement poll passes one row per call.
///
/// Returns a dict with the best point, `status`, `solver_status` (the stop of the loop), the counts, the
/// mesh size, the elapsed time, and the optional history. When the initial evaluation is denied, `feasible`
/// is None. A callback exception propagates unchanged.
#[pyfunction(name = "pattern_search", signature = (objective, initial_point, bounds, *, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the objective, its row form, controls, and observation separately."
)]
fn py_pattern_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &PyDesignBox,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = options_from_python(options, PatternSearchOptions::default())?;
    let errors = RefCell::new(None);
    let mut objective_callback = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut progress_callback = |record: &PatternSearchIteration| {
        let observed = iteration_to_python(py, record)
            .and_then(|item| {
                progress
                    .as_ref()
                    .expect("progress adapter is used only when supplied")
                    .call1((item,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match observed {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = pattern_search(
        &mut objective_callback,
        initial_point.as_array(),
        &bounds.inner,
        &options,
        if progress.is_some() {
            Some(&mut progress_callback)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Register the pattern search bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_pattern_search, module)?)?;
    module.add_function(wrap_pyfunction!(pattern_search_defaults, module)?)?;
    Ok(())
}
