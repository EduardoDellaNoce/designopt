//! Latin hypercube sampling, modified Lloyd relaxation, hit-and-run sampling, and filtered box sampling.

use super::core_regions::metric_source;
use super::scalars::checked_extract;
use super::{BooleanArray1, PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{
    BoxRegionSamplingOptions, BoxSamplingMethod, HitAndRunOptions, HitAndRunProposal,
    HitAndRunTermination, HitAndRunThinning, LatinHypercubeCriterion, LatinHypercubeOptions,
    LatinHypercubeResult, LatinHypercubeStrength, LatinOptimization, LloydGeometryDiagnostics,
    LloydOptions, LloydResult, LloydVoronoiMode, LloydWork, RaySearchStrategy, SamplingResult,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Parse the options of `relax_lloyd_unit`; an omitted key keeps the native default.
fn lloyd_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<LloydOptions> {
    let mut options = LloydOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "maximum_iterations" => options.maximum_iterations = checked_extract(&value)?,
                "tolerance" => options.tolerance = checked_extract(&value)?,
                "maximum_geometry_work" => options.maximum_geometry_work = checked_extract(&value)?,
                "maximum_vertices" => options.maximum_vertices = checked_extract(&value)?,
                "geometry_tolerance" => options.geometry_tolerance = checked_extract(&value)?,
                "minimum_reciprocal_condition" => {
                    options.minimum_reciprocal_condition = checked_extract(&value)?
                }
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "history_stride" => options.history_stride = checked_extract(&value)?,
                "history_limit" => options.history_limit = checked_extract(&value)?,
                "retain_geometry" => options.retain_geometry = checked_extract(&value)?,
                "voronoi_mode" => {
                    options.voronoi_mode = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["scipy-mean-site", "input-sites"]
                    ) {
                        Some("scipy-mean-site") => LloydVoronoiMode::ScipyMeanSite,
                        Some("input-sites") => LloydVoronoiMode::InputSites,
                        _ => {
                            return Err(PyValueError::new_err(
                                "voronoi_mode must be scipy_mean_site or input_sites",
                            ));
                        }
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown Lloyd option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy the applied Lloyd options; a zero resource limit stays zero, and an absent history limit stays None.
fn lloyd_options_result<'py>(
    py: Python<'py>,
    options: &LloydOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("maximum_iterations", options.maximum_iterations)?;
    result.set_item("tolerance", options.tolerance)?;
    result.set_item("maximum_geometry_work", options.maximum_geometry_work)?;
    result.set_item("maximum_vertices", options.maximum_vertices)?;
    result.set_item("geometry_tolerance", options.geometry_tolerance)?;
    result.set_item(
        "minimum_reciprocal_condition",
        options.minimum_reciprocal_condition,
    )?;
    result.set_item(
        "voronoi_mode",
        match options.voronoi_mode {
            LloydVoronoiMode::ScipyMeanSite => "scipy-mean-site",
            LloydVoronoiMode::InputSites => "input-sites",
        },
    )?;
    result.set_item("retain_history", options.retain_history)?;
    result.set_item("history_stride", options.history_stride)?;
    result.set_item("history_limit", options.history_limit)?;
    result.set_item("retain_geometry", options.retain_geometry)?;
    Ok(result)
}

/// Copy the geometry work counts, with separate build and vertex counts.
///
/// Discarded partial attempts count too.
fn lloyd_work_result<'py>(py: Python<'py>, record: &LloydWork) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("total", record.total)?;
    result.set_item("triangulation_tests", record.triangulation_tests)?;
    result.set_item("simplex_tests", record.simplex_tests)?;
    result.set_item("site_tests", record.site_tests)?;
    result.set_item("vertex_comparisons", record.vertex_comparisons)?;
    result.set_item("separation_pairs", record.separation_pairs)?;
    result.set_item("singular_simplices", record.singular_simplices)?;
    result.set_item("vertices", record.vertices)?;
    result.set_item("attempted_builds", record.attempted_builds)?;
    result.set_item("completed_builds", record.completed_builds)?;
    Ok(result)
}

/// Copy the Voronoi geometry as computed.
///
/// The vertices are not clipped, and an unavailable cell proposal stays None.
fn lloyd_geometry_result<'py>(
    py: Python<'py>,
    record: LloydGeometryDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("sites", record.sites.into_pyarray(py))?;
    result.set_item("vertices", record.vertices.into_pyarray(py))?;
    result.set_item("cell_vertices", record.cell_vertices)?;
    result.set_item(
        "vertex_means",
        record
            .vertex_means
            .into_iter()
            .map(|value| value.map(|value| value.into_pyarray(py)))
            .collect::<Vec<_>>(),
    )?;
    result.set_item(
        "proposals",
        record
            .proposals
            .into_iter()
            .map(|value| value.map(|value| value.into_pyarray(py)))
            .collect::<Vec<_>>(),
    )?;
    result.set_item("accepted", record.accepted)?;
    result.set_item("complete", record.complete)?;
    result.set_item("committed", record.committed)?;
    Ok(result)
}

/// Copy a Lloyd result: the last complete unit design, the termination, and the optional records.
///
/// The optional records are the separation, the geometry, and the history.
fn lloyd_result<'py>(py: Python<'py>, record: LloydResult) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("samples", record.samples.into_pyarray(py))?;
    result.set_item("termination", record.termination.as_str())?;
    result.set_item("converged", record.converged)?;
    result.set_item("detail", record.detail)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("initial_minimum_l1", record.initial_minimum_l1)?;
    result.set_item("final_minimum_l1", record.final_minimum_l1)?;
    result.set_item("work", lloyd_work_result(py, &record.work)?)?;
    result.set_item("options", lloyd_options_result(py, &record.options)?)?;
    let history = record
        .history
        .map(|records| {
            let result = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("iteration", record.iteration)?;
                item.set_item("relaxation", record.relaxation)?;
                item.set_item("minimum_l1_before", record.minimum_l1_before)?;
                item.set_item("minimum_l1_after", record.minimum_l1_after)?;
                item.set_item("separation_change", record.separation_change)?;
                item.set_item("maximum_displacement", record.maximum_displacement)?;
                item.set_item("moved_sites", record.moved_sites)?;
                item.set_item("boundary_rejections", record.boundary_rejections)?;
                item.set_item("empty_cells", record.empty_cells)?;
                item.set_item("work", lloyd_work_result(py, &record.work)?)?;
                item.set_item("samples", record.samples.into_pyarray(py))?;
                item.set_item(
                    "geometry",
                    record
                        .geometry
                        .map(|value| lloyd_geometry_result(py, value))
                        .transpose()?,
                )?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
                result.append(item)?;
            }
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item(
        "last_geometry",
        record
            .last_geometry
            .map(|value| lloyd_geometry_result(py, value))
            .transpose()?,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Spread finite rows in the unit cube by modified Lloyd relaxation.
///
/// Each step moves a row toward the mean of the finite vertices of its Voronoi cell and rejects a proposal
/// outside the cube. A nonempty batch needs at least two coordinates. When a resource cap stops the
/// relaxation, the result holds the last complete design and reports nonconvergence. The relaxation runs
/// without the GIL, so other Python threads can run meanwhile.
#[pyfunction]
#[pyo3(signature=(samples, *, options=None))]
fn relax_lloyd_unit<'py>(
    py: Python<'py>,
    samples: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = lloyd_options(options)?;
    let record = py.detach(|| designopt_core::relax_lloyd_unit(samples.as_array(), &options));
    lloyd_result(py, record.map_err(native_error)?)
}

/// Parse the Latin hypercube options; `optimization` None keeps the automatic quality search.
fn latin_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<LatinHypercubeOptions> {
    let mut options = LatinHypercubeOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "scramble" => options.scramble = checked_extract(&value)?,
                "iterations" => options.iterations = checked_extract(&value)?,
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "strength" => {
                    options.strength = match checked_extract::<usize>(&value)? {
                        1 => LatinHypercubeStrength::One,
                        2 => LatinHypercubeStrength::Two,
                        _ => return Err(PyValueError::new_err("Latin strength must be 1 or 2")),
                    }
                }
                "criterion" => {
                    options.criterion = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["none", "maximin", "correlation"]
                    ) {
                        Some("none") => LatinHypercubeCriterion::None,
                        Some("maximin") => LatinHypercubeCriterion::Maximin,
                        Some("correlation") => LatinHypercubeCriterion::Correlation,
                        _ => {
                            return Err(PyValueError::new_err(
                                "Latin criterion must be none, maximin, or correlation",
                            ));
                        }
                    }
                }
                "optimization" => {
                    options.optimization = if value.is_none() {
                        None
                    } else if let Ok(choice) = value.extract::<String>() {
                        let choice = designopt_core::choice!(&choice, ["none"])
                            .map(str::to_owned)
                            .unwrap_or(choice);
                        if choice != "none" {
                            return Err(PyValueError::new_err(
                                "Latin optimization string must be none; use a budget dictionary for coordinate descent",
                            ));
                        }
                        Some(LatinOptimization::None)
                    } else {
                        let dictionary = value.cast::<PyDict>()?;
                        if let Some(method) = dictionary.get_item("method")? {
                            if method.extract::<String>()? != "lloyd" {
                                return Err(PyValueError::new_err(
                                    "optimization method must be lloyd; use a swap-budget dictionary for coordinate descent",
                                ));
                            }
                            for (key, _) in dictionary {
                                let name: String = key.extract()?;
                                if !matches!(name.as_str(), "method" | "options") {
                                    return Err(PyValueError::new_err(format!(
                                        "unknown Lloyd optimization field: {name}"
                                    )));
                                }
                            }
                            let nested = dictionary.get_item("options")?;
                            let nested = nested
                                .as_ref()
                                .filter(|value| !value.is_none())
                                .map(|value| value.cast::<PyDict>())
                                .transpose()?;
                            options.optimization =
                                Some(LatinOptimization::Lloyd(lloyd_options(nested)?));
                            continue;
                        }
                        let mut maximum_swaps = 10_000;
                        let mut maximum_stall = 100;
                        for (key, value) in dictionary {
                            let name: String = key.extract()?;
                            match name.as_str() {
                                "maximum_swaps" => maximum_swaps = checked_extract(&value)?,
                                "maximum_stall" => maximum_stall = checked_extract(&value)?,
                                _ => {
                                    return Err(PyValueError::new_err(format!(
                                        "unknown Latin coordinate-descent option: {name}"
                                    )));
                                }
                            }
                        }
                        Some(LatinOptimization::CoordinateDescent {
                            maximum_swaps,
                            maximum_stall,
                        })
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown Latin option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy the Latin hypercube samples and the optional quality-search record.
fn latin_result<'py>(
    py: Python<'py>,
    record: LatinHypercubeResult,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("samples", record.samples.into_pyarray(py))?;
    result.set_item("quality", record.quality)?;
    result.set_item("candidates", record.candidates)?;
    result.set_item("proposed_swaps", record.proposed_swaps)?;
    result.set_item("accepted_swaps", record.accepted_swaps)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "lloyd",
        record
            .lloyd
            .map(|value| lloyd_result(py, value))
            .transpose()?,
    )?;
    result.set_item(
        "lloyd_work",
        record
            .lloyd_work
            .map(|value| lloyd_work_result(py, &value))
            .transpose()?,
    )?;
    result.set_item(
        "lloyd_terminations",
        record.lloyd_terminations.map(|records| {
            records
                .into_iter()
                .map(|value| value.as_str())
                .collect::<Vec<_>>()
        }),
    )?;
    result.set_item("lloyd_free_coordinates", record.lloyd_free_coordinates)?;
    let history = record
        .history
        .map(|records| {
            let history = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("iteration", record.iteration)?;
                item.set_item("quality", record.quality)?;
                item.set_item("discrepancy", record.discrepancy)?;
                item.set_item("proposed_swaps", record.proposed_swaps)?;
                item.set_item("accepted_swaps", record.accepted_swaps)?;
                item.set_item("samples", record.samples.into_pyarray(py))?;
                item.set_item(
                    "lloyd",
                    record
                        .lloyd
                        .map(|value| lloyd_result(py, value))
                        .transpose()?,
                )?;
                history.append(item)?;
            }
            PyResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Draw `count` Latin hypercube samples in `bounds`.
///
/// The options control scrambling, strength, the quality search, and coordinate descent.
///
/// Fixed coordinates stay exact. More candidates or swaps cost more work and can improve the design.
/// Coordinate descent keeps the Latin strata but can change the pair balance of strength two. A modified
/// Lloyd relaxation can change both the strata and the pair balance.
#[pyfunction]
#[pyo3(signature=(bounds, count, *, options=None, seed=0))]
fn sample_latin_hypercube_with_options<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let options = latin_options(options)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    latin_result(
        py,
        designopt_core::sample_latin_hypercube_with_options(
            &bounds.inner,
            count,
            &mut rng,
            &options,
        )
        .map_err(native_error)?,
    )
}

/// Parse the options of `sample_hit_and_run`; an omitted key keeps the native default.
///
/// `line_search_batched_first_search` (default False) evaluates all initial probes of each ray in one
/// predicate call. For a deterministic predicate that treats each row on its own, the samples do not change;
/// the call count falls, and the evaluated row count can rise.
fn hit_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<HitAndRunOptions> {
    let mut options = HitAndRunOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "initial_random_draws" => options.initial_random_draws = checked_extract(&value)?,
                "initial_line_scans" => options.initial_line_scans = checked_extract(&value)?,
                "initial_line_scan_grid_points" => {
                    options.initial_line_scan_grid_points = checked_extract(&value)?
                }
                "burn_in_steps" => options.burn_in_steps = checked_extract(&value)?,
                "max_steps" => options.max_steps = checked_extract(&value)?,
                "thinning_steps" => options.thinning_steps = checked_extract(&value)?,
                "ball_walk_probability" => options.ball_walk_probability = checked_extract(&value)?,
                "ball_walk_initial_radius_factor" => {
                    options.ball_walk_initial_radius_factor = checked_extract(&value)?
                }
                "ball_walk_minimum_radius_factor" => {
                    options.ball_walk_minimum_radius_factor = checked_extract(&value)?
                }
                "ball_walk_maximum_radius_factor" => {
                    options.ball_walk_maximum_radius_factor = checked_extract(&value)?
                }
                "ball_walk_update_frequency" => {
                    options.ball_walk_update_frequency = checked_extract(&value)?
                }
                "ball_walk_minimum_acceptance_ratio" => {
                    options.ball_walk_minimum_acceptance_ratio = checked_extract(&value)?
                }
                "ball_walk_maximum_acceptance_ratio" => {
                    options.ball_walk_maximum_acceptance_ratio = checked_extract(&value)?
                }
                "ball_walk_target_acceptance_ratio" => {
                    options.ball_walk_target_acceptance_ratio = checked_extract(&value)?
                }
                "ball_walk_radius_update_factor" => {
                    options.ball_walk_radius_update_factor = checked_extract(&value)?
                }
                "ball_walk_ensure_in_box" => {
                    options.ball_walk_ensure_in_box = checked_extract(&value)?
                }
                "line_search_iterations" => {
                    options.line_search_iterations = checked_extract(&value)?
                }
                "line_search_tolerance" => options.line_search_tolerance = checked_extract(&value)?,
                "line_search_batched_first_search" => {
                    options.line_search_batched_first_search = checked_extract(&value)?
                }
                "thinning_normalize_dimensions" => {
                    options.thinning_normalize_dimensions = checked_extract(&value)?
                }
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "initial_point" => {
                    options.initial_point = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "thinning_criterion" => {
                    options.thinning_criterion = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["last", "max-distance"]
                    ) {
                        Some("last") => HitAndRunThinning::Last,
                        Some("max-distance") => HitAndRunThinning::MaxDistance,
                        _ => {
                            return Err(PyValueError::new_err(
                                "thinning_criterion must be last or max_distance",
                            ));
                        }
                    }
                }
                "line_search_first_search" => {
                    options.line_search_first_search = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["bracketing", "linear", "none"]
                    ) {
                        Some("bracketing") => RaySearchStrategy::Bracketing,
                        Some("linear") => RaySearchStrategy::Linear,
                        Some("none") => RaySearchStrategy::None,
                        _ => {
                            return Err(PyValueError::new_err(
                                "line_search_first_search must be bracketing, linear, or none",
                            ));
                        }
                    }
                }
                // A record with source "pooled" estimates the statistics from the chain states at each selection.
                "thinning_distance_metric" => {
                    options.thinning_distance_metric = metric_source(value.cast::<PyDict>()?)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown core hit-and-run option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Sample `count` rows of the region inside `bounds` where `criterion` is True, by hit-and-run moves.
///
/// `criterion(rows)` receives a copy of the rows and returns one Boolean label per row. The chain moves along
/// bounded rays and adaptive shells within the predicate work limits of `options`. When the initialization or
/// the budget stops the chain early, the status reports it. The adaptive moves and the distance thinning do
/// not make the rows independent or uniformly distributed.
#[pyfunction]
#[pyo3(signature=(bounds, count, criterion, *, options=None, seed=0))]
fn sample_hit_and_run<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] count: usize,
    criterion: Py<PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    if !criterion.bind(py).is_callable() {
        return Err(PyTypeError::new_err("criterion must be callable"));
    }
    let options = hit_options(options)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let errors = RefCell::new(None);
    let mut callback = |samples: ndarray::ArrayView2<'_, f64>| match criterion
        .call1(py, (samples.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<BooleanArray1>(py))
    {
        Ok(value) => Ok(value.0),
        Err(error) => callback_failure(&errors, error),
    };
    let record =
        designopt_core::sample_hit_and_run(&bounds.inner, count, &mut rng, &mut callback, &options);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let record = record.map_err(native_error)?;
    let result = PyDict::new(py);
    result.set_item("samples", record.samples.into_pyarray(py))?;
    result.set_item(
        "current_point",
        record.current_point.map(|value| value.into_pyarray(py)),
    )?;
    result.set_item(
        "termination",
        match record.termination {
            HitAndRunTermination::SampleCountReached => "sample-count-reached",
            HitAndRunTermination::InitializationFailed => "initialization-failed",
        },
    )?;
    result.set_item("evaluations", record.evaluations)?;
    result.set_item("calls", record.calls)?;
    result.set_item("transitions", record.transitions)?;
    result.set_item("accepted_transitions", record.accepted_transitions)?;
    result.set_item("moved_transitions", record.moved_transitions)?;
    result.set_item("ball_radius_factor", record.ball_radius_factor)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    let history = record
        .history
        .map(|record| {
            let result = PyDict::new(py);
            result.set_item("evaluated_points", record.evaluated_points.into_pyarray(py))?;
            result.set_item("labels", record.labels.into_pyarray(py))?;
            let transitions = PyList::empty(py);
            for record in record.transitions {
                let item = PyDict::new(py);
                item.set_item("transition", record.transition)?;
                item.set_item("burn_in", record.burn_in)?;
                item.set_item(
                    "proposal",
                    match record.proposal {
                        HitAndRunProposal::Directional => "directional",
                        HitAndRunProposal::BallWalkShell => "ball-walk-shell",
                    },
                )?;
                item.set_item("accepted", record.accepted)?;
                item.set_item("moved", record.moved)?;
                item.set_item("point", record.point.into_pyarray(py))?;
                item.set_item("ball_radius_factor", record.ball_radius_factor)?;
                transitions.append(item)?;
            }
            result.set_item("transitions", transitions)?;
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Copy the accepted samples, the proposal counts, and the status.
fn sampling_result<'py>(py: Python<'py>, record: SamplingResult) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("samples", record.samples.into_pyarray(py))?;
    result.set_item("proposals", record.proposals)?;
    result.set_item("batches", record.batches)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    let history = record
        .history
        .map(|record| {
            let result = PyDict::new(py);
            result.set_item("proposals", record.proposals.into_pyarray(py))?;
            result.set_item("accepted", record.accepted.into_pyarray(py))?;
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Draw `count` rows in `bounds` from full proposal batches, and keep the rows that `criterion` accepts.
///
/// `method` is "uniform" (default) or "latin-hypercube" (with `latin_options`). `criterion(rows)` returns one
/// Boolean label per row; None accepts every row. The rejection, the truncation, and the combined batches can
/// remove the Latin balance. When the iteration budget ends, the result holds the partial samples.
#[pyfunction]
#[pyo3(signature=(bounds, count, *, criterion=None, method="uniform", latin_options=None, options=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep proposal construction and the independent rejection budget explicit."
)]
fn sample_box_region<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] count: usize,
    criterion: Option<Py<PyAny>>,
    method: &str,
    latin_options: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    if criterion
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(PyTypeError::new_err("criterion must be callable or None"));
    }
    let method = match designopt_core::choice!(method, ["uniform", "latin-hypercube"]) {
        Some("uniform") => {
            if latin_options.is_some() {
                return Err(PyValueError::new_err(
                    "latin_options requires method=latin-hypercube",
                ));
            }
            BoxSamplingMethod::Uniform
        }
        Some("latin-hypercube") => {
            BoxSamplingMethod::LatinHypercube(self::latin_options(latin_options)?)
        }
        _ => {
            return Err(PyValueError::new_err(
                "method must be uniform or latin-hypercube",
            ));
        }
    };
    let mut settings = BoxRegionSamplingOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => settings.max_iterations = checked_extract(&value)?,
                "max_proposals" => settings.max_proposals = checked_extract(&value)?,
                "adaptive_batch_size" => settings.adaptive_batch_size = checked_extract(&value)?,
                "retain_history" => settings.retain_history = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown box-region sampling option: {name}"
                    )));
                }
            }
        }
    }
    let errors = RefCell::new(None);
    let mut callback = |samples: ndarray::ArrayView2<'_, f64>| {
        let callback = criterion
            .as_ref()
            .expect("the criterion is installed only when supplied");
        match callback
            .call1(py, (samples.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<BooleanArray1>(py))
        {
            Ok(value) => Ok(value.0),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let callback = if criterion.is_some() {
        Some(&mut callback as &mut designopt_core::BoxRegionCriterion<'_>)
    } else {
        None
    };
    let record = designopt_core::sample_box_region(
        &bounds.inner,
        count,
        &mut rng,
        callback,
        &method,
        &settings,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let record = record.map_err(native_error)?;
    let result = PyDict::new(py);
    result.set_item("sampling", sampling_result(py, record.sampling)?)?;
    let latin = record
        .latin_batches
        .map(|records| {
            let result = PyList::empty(py);
            for record in records {
                result.append(latin_result(py, record)?)?;
            }
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("latin_batches", latin)?;
    Ok(result)
}

/// Register the sampling bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(relax_lloyd_unit, module)?)?;
    module.add_function(wrap_pyfunction!(
        sample_latin_hypercube_with_options,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sample_hit_and_run, module)?)?;
    module.add_function(wrap_pyfunction!(sample_box_region, module)?)?;
    Ok(())
}
