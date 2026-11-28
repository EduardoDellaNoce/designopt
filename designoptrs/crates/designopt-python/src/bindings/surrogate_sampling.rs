//! Native regional pool and two-ray sampling with copied collaborators and original Python callback failures.

use super::acquisition::selection_result;
use super::callback_surrogate::ModelTemplate;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{DistanceMetric, RaySearchStrategy};
use designopt_surrogate::{
    CandidateRequest, LineSearchSamplingDiagnostics, LineSearchSamplingOptions,
    LineSearchSamplingResult, RaySamplingCallbacks, RegionalPoolOptions,
    RegionalSamplingDiagnostics, RegionalSamplingResult, SamplingRayResult, SamplingTarget,
    TwoRaySamplingEvidence,
};
use ndarray::Array2;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return the dimension-based default random-pool count without allocating samples.
/// The two-ray samplers divide this count by 85 (limit) or 84 (exploration) rows per ray, with a minimum of one ray.
#[pyfunction]
fn default_candidate_count(
    #[pyo3(from_py_with=checked_extract)] n_dimensions: usize,
) -> PyResult<usize> {
    designopt_surrogate::default_candidate_count(n_dimensions).map_err(native_error)
}

/// Canonical names of `distance metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const DISTANCE_METRIC_NAMES: &[&str] = &[
    "euclidean",
    "sqeuclidean",
    "cityblock",
    "chebyshev",
    "cosine",
    "correlation",
    "minkowski",
    "seuclidean",
    "mahalanobis",
];

/// Parse an explicit fixed distance metric and its checked numerical parameters.
fn distance_metric(dictionary: &Bound<'_, PyDict>) -> PyResult<DistanceMetric> {
    let mut name = "euclidean".to_string();
    let mut power = None;
    let mut variance = None;
    let mut inverse_covariance = None;
    for (key, value) in dictionary {
        let key: String = key.extract()?;
        match key.as_str() {
            "metric" => name = value.extract()?,
            "power" => power = Some(checked_extract::<f64>(&value)?),
            "variance" => variance = Some(value.extract::<RealArray1>()?.0),
            "inverse_covariance" => inverse_covariance = Some(value.extract::<RealArray2>()?.0),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown sampling distance option: {key}"
                )));
            }
        }
    }
    let name = designopt_core::choice!(
        &name,
        [
            "minkowski",
            "seuclidean",
            "mahalanobis",
            "euclidean",
            "sqeuclidean",
            "cityblock",
            "chebyshev",
            "cosine",
            "correlation"
        ]
    )
    .map(str::to_owned)
    .unwrap_or(name);
    if (power.is_some() && name != "minkowski")
        || (variance.is_some() && name != "seuclidean")
        || (inverse_covariance.is_some() && name != "mahalanobis")
    {
        return Err(PyValueError::new_err(
            "distance parameters must belong to the selected metric",
        ));
    }
    Ok(
        match designopt_core::choice!(name.as_str(), DISTANCE_METRIC_NAMES) {
            Some("euclidean") => DistanceMetric::Euclidean,
            Some("sqeuclidean") => DistanceMetric::SquaredEuclidean,
            Some("cityblock") => DistanceMetric::Manhattan,
            Some("chebyshev") => DistanceMetric::Chebyshev,
            Some("cosine") => DistanceMetric::Cosine,
            Some("correlation") => DistanceMetric::Correlation,
            Some("minkowski") => DistanceMetric::Minkowski {
                power: power.ok_or_else(|| PyValueError::new_err("minkowski requires power"))?,
            },
            Some("seuclidean") => DistanceMetric::StandardizedEuclidean {
                variance: variance
                    .ok_or_else(|| PyValueError::new_err("seuclidean requires variance"))?,
            },
            Some("mahalanobis") => DistanceMetric::Mahalanobis {
                inverse_covariance: inverse_covariance.ok_or_else(|| {
                    PyValueError::new_err("mahalanobis requires inverse_covariance")
                })?,
            },
            _ => {
                return Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "distance metric",
                        name.as_str(),
                        DISTANCE_METRIC_NAMES,
                    ),
                ));
            }
        },
    )
}

/// Copy a fixed distance metric to the same named-parameter dictionary accepted at the boundary.
fn distance_result<'py>(py: Python<'py>, metric: &DistanceMetric) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let name = match metric {
        DistanceMetric::Euclidean => "euclidean",
        DistanceMetric::SquaredEuclidean => "sqeuclidean",
        DistanceMetric::Manhattan => "cityblock",
        DistanceMetric::Chebyshev => "chebyshev",
        DistanceMetric::Cosine => "cosine",
        DistanceMetric::Correlation => "correlation",
        DistanceMetric::Minkowski { power } => {
            result.set_item("power", power)?;
            "minkowski"
        }
        DistanceMetric::StandardizedEuclidean { variance } => {
            result.set_item("variance", variance.to_owned().into_pyarray(py))?;
            "seuclidean"
        }
        DistanceMetric::Mahalanobis { inverse_covariance } => {
            result.set_item(
                "inverse_covariance",
                inverse_covariance.to_owned().into_pyarray(py),
            )?;
            "mahalanobis"
        }
    };
    result.set_item("metric", name)?;
    Ok(result)
}

/// Parse native two-ray controls without replacing the native default search policy.
pub(super) fn line_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<LineSearchSamplingOptions> {
    let mut options = LineSearchSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "vector_norm" => options.vector_norm = checked_extract(&value)?,
                "maximum_line_search_iterations" => {
                    options.maximum_line_search_iterations = checked_extract(&value)?
                }
                "step_tolerance" => options.step_tolerance = checked_extract(&value)?,
                "sample_starts_with_replacement" => {
                    options.sample_starts_with_replacement = checked_extract(&value)?
                }
                "direction_bounds" => options.direction_bounds = checked_extract(&value)?,
                "minimum_tolerance_cutoff" => {
                    options.minimum_tolerance_cutoff = checked_extract(&value)?
                }
                "maximum_tolerance_cutoff" => {
                    options.maximum_tolerance_cutoff = checked_extract(&value)?
                }
                "retain_rays" => options.retain_rays = checked_extract(&value)?,
                "retain_history" => options.retain_history = checked_extract(&value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                "first_search" => {
                    options.first_search = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["bracketing", "linear", "none"]
                    ) {
                        Some("bracketing") => RaySearchStrategy::Bracketing,
                        Some("linear") => RaySearchStrategy::Linear,
                        Some("none") => RaySearchStrategy::None,
                        _ => {
                            return Err(PyValueError::new_err(
                                "first_search must be bracketing, linear, or none",
                            ));
                        }
                    }
                }
                "distance_metric" => {
                    options.distance_metric = distance_metric(value.cast::<PyDict>()?)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown line-search sampling option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse native regional pool controls and reject unsupported option names.
pub(super) fn pool_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<RegionalPoolOptions> {
    let mut options = RegionalPoolOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "region_growth_rate" => options.region_growth_rate = checked_extract(&value)?,
                "minimum_tolerance_cutoff" => {
                    options.minimum_tolerance_cutoff = checked_extract(&value)?
                }
                "maximum_tolerance_cutoff" => {
                    options.maximum_tolerance_cutoff = checked_extract(&value)?
                }
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                "distance_metric" => {
                    options.distance_metric = distance_metric(value.cast::<PyDict>()?)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown regional-pool option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy both regional bracket endpoints and optional vectorized ray query history.
fn ray_result<'py>(py: Python<'py>, record: &SamplingRayResult) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "initial_membership",
        record.initial_membership.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "same_state_steps",
        record.same_state_steps.to_owned().into_pyarray(py),
    )?;
    result.set_item("changed_state_steps", &record.changed_state_steps)?;
    result.set_item(
        "box_boundary_steps",
        record.box_boundary_steps.to_owned().into_pyarray(py),
    )?;
    result.set_item(
        "termination",
        super::surrogate::evidence(py, &record.termination)?,
    )?;
    let history = record
        .history
        .as_ref()
        .map(|records| {
            let history = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("phase", super::surrogate::evidence(py, &record.phase)?)?;
                item.set_item("ray_indices", &record.ray_indices)?;
                item.set_item("steps", record.steps.to_owned().into_pyarray(py))?;
                item.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
                item.set_item("membership", record.membership.to_owned().into_pyarray(py))?;
                history.append(item)?;
            }
            PyResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    Ok(result)
}

/// Copy the two normalized ray batches and their independent stopping evidence.
fn two_rays_result<'py>(
    py: Python<'py>,
    record: &TwoRaySamplingEvidence,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("starts", record.starts.to_owned().into_pyarray(py))?;
    result.set_item("directions", record.directions.to_owned().into_pyarray(py))?;
    result.set_item("positive", ray_result(py, &record.positive)?)?;
    result.set_item("negative", ray_result(py, &record.negative)?)?;
    result.set_item(
        "chord_fractions",
        record
            .chord_fractions
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    Ok(result)
}

/// Copy truthful two-ray work counts, regional fallbacks, and optional proposal arrays.
pub(super) fn line_diagnostics<'py>(
    py: Python<'py>,
    record: &LineSearchSamplingDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("proposed_candidates", record.proposed_candidates)?;
    result.set_item("novel_candidates", record.novel_candidates)?;
    result.set_item("eligible_candidates", record.eligible_candidates)?;
    result.set_item("selected_rows", record.selected_rows)?;
    result.set_item("used_all_training_starts", record.used_all_training_starts)?;
    result.set_item("boundary_cutoff", record.boundary_cutoff)?;
    result.set_item(
        "used_closest_boundary_fallback",
        record.used_closest_boundary_fallback,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "predicted_measures",
        record
            .predicted_measures
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_margins",
        record
            .candidate_margins
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_membership",
        record
            .candidate_membership
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "rays",
        record
            .rays
            .as_ref()
            .map(|value| two_rays_result(py, value))
            .transpose()?,
    )?;
    Ok(result)
}

/// Copy a full native two-ray selection without adding fields to CandidateSelection.
fn line_result<'py>(
    py: Python<'py>,
    record: LineSearchSamplingResult,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("selection", selection_result(py, &record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record
            .is_in_requested_region
            .map(|value| value.into_pyarray(py)),
    )?;
    result.set_item("diagnostics", line_diagnostics(py, &record.diagnostics)?)?;
    Ok(result)
}

/// Copy native regional-pool evidence; optional candidate arrays remain absent when disabled.
pub(super) fn pool_diagnostics<'py>(
    py: Python<'py>,
    record: &RegionalSamplingDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let target = PyDict::new(py);
    target.set_item("output", record.target.output)?;
    target.set_item("lower", record.target.lower)?;
    target.set_item("upper", record.target.upper)?;
    result.set_item("target", target)?;
    result.set_item("mode", super::surrogate::evidence(py, &record.mode)?)?;
    let options = PyDict::new(py);
    options.set_item(
        "region_growth_rate",
        record.effective_options.region_growth_rate,
    )?;
    options.set_item(
        "minimum_tolerance_cutoff",
        record.effective_options.minimum_tolerance_cutoff,
    )?;
    options.set_item(
        "maximum_tolerance_cutoff",
        record.effective_options.maximum_tolerance_cutoff,
    )?;
    options.set_item(
        "retain_candidates",
        record.effective_options.retain_candidates,
    )?;
    options.set_item(
        "distance_metric",
        distance_result(py, &record.effective_options.distance_metric)?,
    )?;
    result.set_item("effective_options", options)?;
    result.set_item(
        "sampling_region",
        PyDesignBox {
            inner: record.sampling_region.clone(),
        },
    )?;
    result.set_item("proposed_candidates", record.proposed_candidates)?;
    result.set_item("novel_candidates", record.novel_candidates)?;
    result.set_item("eligible_candidates", record.eligible_candidates)?;
    result.set_item("selected_rows", record.selected_rows)?;
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("used_all_training_region", record.used_all_training_region)?;
    result.set_item("boundary_cutoff", record.boundary_cutoff)?;
    result.set_item(
        "used_closest_boundary_fallback",
        record.used_closest_boundary_fallback,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    result.set_item(
        "proposals",
        record
            .proposals
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "predicted_measures",
        record
            .predicted_measures
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_margins",
        record
            .candidate_margins
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidate_membership",
        record
            .candidate_membership
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    Ok(result)
}

/// Copy regional pool selection and its separate membership and work evidence.
fn pool_result<'py>(
    py: Python<'py>,
    record: RegionalSamplingResult,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("selection", selection_result(py, &record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record
            .is_in_requested_region
            .map(|value| value.into_pyarray(py)),
    )?;
    result.set_item("diagnostics", pool_diagnostics(py, &record.diagnostics)?)?;
    Ok(result)
}

/// Execute the selected native two-ray sampler with optional checked Python collaborators.
#[allow(
    clippy::too_many_arguments,
    reason = "Retain distinct native sampler inputs without hidden configuration."
)]
fn sample_line<'py>(
    py: Python<'py>,
    model: &ModelTemplate,
    bounds: &PyDesignBox,
    target: SamplingTarget,
    ray_count: Option<usize>,
    evaluation_ledger: Option<RealArray2>,
    allow_repeated_evaluations: bool,
    requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    seed: u64,
    start_selector: Option<Py<PyAny>>,
    direction_sampler: Option<Py<PyAny>>,
    exploration: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = line_options(options)?;
    let ledger = evaluation_ledger.map_or_else(
        || Array2::zeros((0, bounds.inner.dimension())),
        |value| value.0,
    );
    let request = CandidateRequest {
        model: &model.inner,
        bounds: &bounds.inner,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations,
        requested_count,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    model.errors.borrow_mut().take();
    let mut select = |available: usize, count: usize, _rng: &mut dyn RngCore| {
        Python::attach(|py| {
            let callback = start_selector
                .as_ref()
                .expect("the selector is installed only when supplied");
            match callback
                .call1(py, (available, count))
                .and_then(|value| checked_extract::<Vec<usize>>(value.bind(py)))
            {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&model.errors, error),
            }
        })
    };
    let mut directions = |count: usize, dimension: usize, _rng: &mut dyn RngCore| {
        Python::attach(|py| {
            let callback = direction_sampler
                .as_ref()
                .expect("the direction sampler is installed only when supplied");
            match callback
                .call1(py, (count, dimension))
                .and_then(|value| value.extract::<RealArray2>(py))
            {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&model.errors, error),
            }
        })
    };
    let mut callbacks = RaySamplingCallbacks {
        start_selector: if start_selector.is_some() {
            Some(&mut select)
        } else {
            None
        },
        direction_sampler: if direction_sampler.is_some() {
            Some(&mut directions)
        } else {
            None
        },
    };
    let result = if exploration {
        designopt_surrogate::sample_exploration_line_search(
            &request,
            &target,
            ray_count,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )
    } else {
        designopt_surrogate::sample_limit_line_search(
            &request,
            &target,
            ray_count,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )
    };
    line_result(py, model.finish(result)?)
}

/// Execute a native regional pool sampler with an optional owned-array Python box sampler.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep region, eligibility ledger, proposal count, and callback explicit."
)]
fn sample_pool<'py>(
    py: Python<'py>,
    model: &ModelTemplate,
    bounds: &PyDesignBox,
    target: SamplingTarget,
    candidate_count: Option<usize>,
    evaluation_ledger: Option<RealArray2>,
    allow_repeated_evaluations: bool,
    requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    seed: u64,
    sampler: Option<Py<PyAny>>,
    exploration: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = pool_options(options)?;
    let ledger = evaluation_ledger.map_or_else(
        || Array2::zeros((0, bounds.inner.dimension())),
        |value| value.0,
    );
    let request = CandidateRequest {
        model: &model.inner,
        bounds: &bounds.inner,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations,
        requested_count,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    model.errors.borrow_mut().take();
    let mut sample = |region: &designopt_core::DesignBox, count: usize, _rng: &mut dyn RngCore| {
        Python::attach(|py| {
            let callback = sampler
                .as_ref()
                .expect("the sampler is installed only when supplied");
            match callback
                .call1(
                    py,
                    (
                        PyDesignBox {
                            inner: region.clone(),
                        },
                        count,
                    ),
                )
                .and_then(|value| value.extract::<RealArray2>(py))
            {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&model.errors, error),
            }
        })
    };
    let callback = if sampler.is_some() {
        Some(&mut sample as &mut dyn designopt_surrogate::BoxSamplingFunction)
    } else {
        None
    };
    let result = if exploration {
        designopt_surrogate::sample_exploration_random(
            &request,
            &target,
            candidate_count,
            &options,
            callback,
            &mut rng,
        )
    } else {
        designopt_surrogate::sample_limit_random(
            &request,
            &target,
            candidate_count,
            &options,
            callback,
            &mut rng,
        )
    };
    pool_result(py, model.finish(result)?)
}

/// Select up to one novel design using native limit line search and retain independent diagnostic evidence.
/// Optional target sides keep native interval/exterior semantics. Collaborators receive copied values; original Python failures propagate.
/// An omitted `ray_count` uses `max(1, default_candidate_count(d) / 85)` rays: about the predicted rows of one default pool.
#[pyfunction]
#[pyo3(signature=(model, bounds, output, ray_count=None, *, lower=None, upper=None, evaluation_ledger=None, allow_repeated_evaluations=false, requested_count=1, options=None, seed=0, start_selector=None, direction_sampler=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose numerical target, native strategy controls, and optional collaborators explicitly."
)]
fn sample_limit_line_search<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] ray_count: Option<usize>,
    #[pyo3(from_py_with=checked_extract)] lower: Option<f64>,
    #[pyo3(from_py_with=checked_extract)] upper: Option<f64>,
    evaluation_ledger: Option<RealArray2>,
    #[pyo3(from_py_with=checked_extract)] allow_repeated_evaluations: bool,
    #[pyo3(from_py_with=checked_extract)] requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    start_selector: Option<Py<PyAny>>,
    direction_sampler: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    sample_line(
        py,
        &model,
        bounds,
        SamplingTarget {
            output,
            lower,
            upper,
        },
        ray_count,
        evaluation_ledger,
        allow_repeated_evaluations,
        requested_count,
        options,
        seed,
        start_selector,
        direction_sampler,
        false,
    )
}

/// Select up to one novel design using native exploration line search and retain independent diagnostic evidence.
/// Optional target sides keep native interval/exterior semantics. Collaborators receive copied values; original Python failures propagate.
/// An omitted `ray_count` uses `max(1, default_candidate_count(d) / 84)` rays: about the predicted rows of one default pool.
#[pyfunction]
#[pyo3(signature=(model, bounds, output, ray_count=None, *, lower=None, upper=None, evaluation_ledger=None, allow_repeated_evaluations=false, requested_count=1, options=None, seed=0, start_selector=None, direction_sampler=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose numerical target, native strategy controls, and optional collaborators explicitly."
)]
fn sample_exploration_line_search<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] ray_count: Option<usize>,
    #[pyo3(from_py_with=checked_extract)] lower: Option<f64>,
    #[pyo3(from_py_with=checked_extract)] upper: Option<f64>,
    evaluation_ledger: Option<RealArray2>,
    #[pyo3(from_py_with=checked_extract)] allow_repeated_evaluations: bool,
    #[pyo3(from_py_with=checked_extract)] requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    start_selector: Option<Py<PyAny>>,
    direction_sampler: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    sample_line(
        py,
        &model,
        bounds,
        SamplingTarget {
            output,
            lower,
            upper,
        },
        ray_count,
        evaluation_ledger,
        allow_repeated_evaluations,
        requested_count,
        options,
        seed,
        start_selector,
        direction_sampler,
        true,
    )
}

/// Select up to one novel design using native limit random and retain independent diagnostic evidence.
/// Optional target sides keep native interval/exterior semantics. Collaborators receive copied values; original Python failures propagate.
#[pyfunction]
#[pyo3(signature=(model, bounds, output, candidate_count=None, *, lower=None, upper=None, evaluation_ledger=None, allow_repeated_evaluations=false, requested_count=1, options=None, seed=0, sampler=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose numerical target, native strategy controls, and optional collaborators explicitly."
)]
fn sample_limit_random<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] candidate_count: Option<usize>,
    #[pyo3(from_py_with=checked_extract)] lower: Option<f64>,
    #[pyo3(from_py_with=checked_extract)] upper: Option<f64>,
    evaluation_ledger: Option<RealArray2>,
    #[pyo3(from_py_with=checked_extract)] allow_repeated_evaluations: bool,
    #[pyo3(from_py_with=checked_extract)] requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    sampler: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    sample_pool(
        py,
        &model,
        bounds,
        SamplingTarget {
            output,
            lower,
            upper,
        },
        candidate_count,
        evaluation_ledger,
        allow_repeated_evaluations,
        requested_count,
        options,
        seed,
        sampler,
        false,
    )
}

/// Select up to one novel design using native exploration random and retain independent diagnostic evidence.
/// Optional target sides keep native interval/exterior semantics. Collaborators receive copied values; original Python failures propagate.
#[pyfunction]
#[pyo3(signature=(model, bounds, output, candidate_count=None, *, lower=None, upper=None, evaluation_ledger=None, allow_repeated_evaluations=false, requested_count=1, options=None, seed=0, sampler=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose numerical target, native strategy controls, and optional collaborators explicitly."
)]
fn sample_exploration_random<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] output: usize,
    #[pyo3(from_py_with=checked_extract)] candidate_count: Option<usize>,
    #[pyo3(from_py_with=checked_extract)] lower: Option<f64>,
    #[pyo3(from_py_with=checked_extract)] upper: Option<f64>,
    evaluation_ledger: Option<RealArray2>,
    #[pyo3(from_py_with=checked_extract)] allow_repeated_evaluations: bool,
    #[pyo3(from_py_with=checked_extract)] requested_count: usize,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    sampler: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    sample_pool(
        py,
        &model,
        bounds,
        SamplingTarget {
            output,
            lower,
            upper,
        },
        candidate_count,
        evaluation_ledger,
        allow_repeated_evaluations,
        requested_count,
        options,
        seed,
        sampler,
        true,
    )
}

/// Register complete native regional random-pool and two-ray sampling interfaces.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(default_candidate_count, module)?)?;
    module.add_function(wrap_pyfunction!(sample_limit_line_search, module)?)?;
    module.add_function(wrap_pyfunction!(sample_exploration_line_search, module)?)?;
    module.add_function(wrap_pyfunction!(sample_limit_random, module)?)?;
    module.add_function(wrap_pyfunction!(sample_exploration_random, module)?)?;
    Ok(())
}
