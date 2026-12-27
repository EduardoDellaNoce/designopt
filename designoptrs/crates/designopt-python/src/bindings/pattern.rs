//! Derivative-free coordinate and mesh adaptive direct search.

use super::point_records;
use super::{PyDesignBox, RealArray1, callback_failure, native_error};
use designopt_point::{
    PatternSearchConstraintHandling, PatternSearchIteration, PatternSearchOptions,
    PatternSearchPoll, PatternSearchResult, pattern_search,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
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
                "poll" => {
                    let name = value.extract::<String>()?;
                    options.poll = PatternSearchPoll::from_name(&name).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "poll",
                            &name,
                            &PatternSearchPoll::ALL.map(PatternSearchPoll::as_str),
                        ))
                    })?;
                }
                "constraint_handling" => {
                    let name = value.extract::<String>()?;
                    options.constraint_handling = PatternSearchConstraintHandling::from_name(&name)
                        .ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "constraint_handling",
                                &name,
                                &PatternSearchConstraintHandling::ALL
                                    .map(PatternSearchConstraintHandling::as_str),
                            ))
                        })?;
                }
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
                "reuse_poll_values" => {
                    options.reuse_poll_values = super::scalars::checked_extract(&value)?
                }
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
    dictionary.set_item("poll", options.poll.as_str())?;
    dictionary.set_item("constraint_handling", options.constraint_handling.as_str())?;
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
    dictionary.set_item("reuse_poll_values", options.reuse_poll_values)?;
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
    let item = point_records::record(py, record, &[])?;
    point_records::move_before(item, &["accepted"], "poll_evaluations")
}

/// Copy a pattern search result: the best design, the status, and the optional history.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &PatternSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    point_records::with_history(py, result, &result.history, iteration_to_python)
}

/// Minimize `objective` inside a finite box without derivatives, by pattern search.
///
/// A complete unsuccessful poll can reduce the mesh to tolerance. This does not prove stationarity.
/// Set `poll` to `coordinate` (default), `ltmads` for random triangular bases or `orthomads` for
/// deterministic orthogonal bases. Both adaptive bases require the default mesh factors.
/// `frame_size` limits the reach of a poll. `mesh_size` spaces its steps.
/// `constraint_handling` defaults to `current`. The `progressive-barrier` limit stays unbounded
/// without nonlinear constraints.
///
/// Parameters:
/// - `objective(point)`: receives a copy of a point and returns a finite real value.
/// - `options`: `max_iterations` 100, `max_evaluations` 10000 (it counts objective and constraint rows),
///   `initial_mesh_size` 0.1, `mesh_expansion` 2.0, `mesh_contraction` 0.5, `mesh_tolerance` 1e-6,
///   `objective_tolerance` 0.0, `complete_poll` False, `randomize_poll` False, `random_seed` 0,
///   `retain_history` True, `history_stride` 1, and `history_limit` None. A complete poll can cost more and
///   follow another path than the default first-improvement poll. `reuse_poll_values` (default False)
///   stores one observation per design. Exact repeats skip callbacks and can change budget stops.
///   This requires deterministic callbacks. Each poll reports the number of repeats in `n_reused_values`.
/// - `progress(poll)`: receives a copy of each poll dict; True requests a stop.
/// - `vectorized`: when True, `objective` receives a 2-D array of design rows and returns one value per row.
///   A complete poll batches the rows that need evaluation. A first-improvement poll passes one row per call.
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
