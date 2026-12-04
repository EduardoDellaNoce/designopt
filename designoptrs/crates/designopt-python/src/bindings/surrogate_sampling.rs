//! Bind the regional random-pool and two-ray samplers of surrogate learning.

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

/// Return the default random-pool size for `n_dimensions` design variables; nothing is sampled.
///
/// The two-ray samplers divide this count by 85 (limit) or 84 (exploration) predicted rows per ray,
/// with at least one ray.
#[pyfunction]
fn default_candidate_count(
    #[pyo3(from_py_with=checked_extract)] n_dimensions: usize,
) -> PyResult<usize> {
    designopt_surrogate::default_candidate_count(n_dimensions).map_err(native_error)
}

/// Accepted names of the `metric` of a `distance_metric` mapping.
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

/// Parse a `distance_metric` mapping and its parameters; `sample_limit_random` documents the keys.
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

/// Copy a distance metric to the mapping that `distance_metric` reads.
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

/// Read the `options` mapping of the two-ray samplers; omitted keys keep the native defaults.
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

/// Read the `options` mapping of the random-pool samplers; omitted keys keep the native defaults.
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

/// Copy both bracket endpoints of a ray and its optional query history.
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

/// Copy the two normalized ray batches and their stop records.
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

/// Copy the two-ray work counts, the regional fallbacks, and the optional proposal arrays.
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

/// Copy a two-ray selection: the selection record and its diagnostics.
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

/// Copy the random-pool diagnostics; the candidate arrays are None unless retained.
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

/// Copy a random-pool selection with its membership and work records.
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

/// Run the limit or exploration two-ray sampler with the optional Python callbacks.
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

/// Run the limit or exploration random-pool sampler with the optional Python box sampler.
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

/// Select up to one novel design near the response limits by searching along rays.
///
/// From each start, two rays search for the limit crossing. A cutoff on the normalized distance to
/// the limit expands until a crossing qualifies; among the qualified endpoints, the design farthest
/// from the nearest training design wins. When no endpoint meets the largest cutoff, the closest
/// finite endpoint is returned and the fallback is reported.
///
/// Parameters:
/// - `model`, `bounds`, `output`, `lower`, `upper`, `evaluation_ledger`,
///   `allow_repeated_evaluations`, `requested_count`, `seed`: as for `sample_limit_random`.
/// - `ray_count` (int or None): the number of rays. None uses `max(1, default_candidate_count(d) //
///   85)`, about the predicted rows of one default pool.
/// - `options` (`designoptrs.LineSearchSamplingOptions` or None): omitted keys keep their defaults.
///   - `vector_norm` (float, `>= 1` or inf; default 2.0): power `p` of the vector norm that
///     normalizes the ray directions; ray steps are lengths in this norm.
///   - `maximum_line_search_iterations` (int, positive; default 20): the probe iterations, and also
///     the bisection refinements, in each direction.
///   - `first_search` ("bracketing", "linear", or "none"; default "bracketing"): the probe schedule.
///     "bracketing" doubles the step from `2**-iterations` times the box step, "linear" uses equal
///     steps, and "none" probes only the box face.
///   - `step_tolerance` (float, finite and positive, or None; default None): stop a bisection when
///     the bracket is at most this step width. None uses the full refinement allowance.
///   - `sample_starts_with_replacement` (bool; default True): draw the ray starts with
///     replacement. Without replacement, the ray count must not exceed the available starts.
///   - `direction_bounds` (finite increasing pair; default (-1.0, 1.0)): the interval of the
///     uniform direction components before normalization.
///   - `minimum_tolerance_cutoff` and `maximum_tolerance_cutoff` (finite, positive, minimum not
///     above maximum; defaults 1e-6 and 0.1): the first and the largest boundary-margin cutoff of
///     limit sampling. While no candidate is eligible, the cutoff grows tenfold.
///   - `distance_metric` (default Euclidean): see `sample_limit_random`.
///   - `retain_rays`, `retain_history`, `retain_candidates` (bool; default False): keep the ray
///     starts, directions, and results; the rays and every predictor query of the ray search; the
///     novel candidates with their predictions and margins.
/// - `start_selector` (callable or None): `start_selector(available, count)` returns `count`
///   zero-based indices of the training rows that start the rays.
/// - `direction_sampler` (callable or None): `direction_sampler(count, dimension)` returns a
///   `(count, dimension)` array of ray directions.
///
/// Returns: the selection record with its diagnostics, as for `sample_limit_random`.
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

/// Select up to one novel design inside the requested response region by searching along rays.
///
/// Two limits include their boundaries. With only an upper limit, the region is the values above
/// it; with only a lower limit, the values below it. When no novel point belongs to the region, the
/// point with the largest signed regional margin is returned and the fallback is reported. The
/// membership describes the prediction, not the unevaluated truth.
///
/// Parameters are as for `sample_limit_line_search`, but at least one of `lower` and `upper` is
/// required. None as `ray_count` uses `max(1, default_candidate_count(d) // 84)`.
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

/// Select up to one novel design near the response limits from a random pool.
///
/// The sampler draws a pool in a grown region around the observed limit interval, removes repeated
/// designs, and selects the maximin design among the points near either limit. A point is near a
/// limit when its normalized distance is within a cutoff, which expands up to
/// `maximum_tolerance_cutoff`. When no point meets the largest cutoff, the closest boundary point
/// is returned and the fallback is reported.
///
/// Parameters:
/// - `model` (`Surrogate` or `CallbackSurrogate`): the model; it is copied, and the original is not
///   changed.
/// - `bounds` (`DesignBox`): the design space.
/// - `output` (int): the zero-based response column.
/// - `lower`, `upper` (float or None): the response limits. An absent side is unbounded.
/// - `candidate_count` (int or None): the pool size. None uses `default_candidate_count(d)`.
/// - `evaluation_ledger` (2D array of float or None): the designs evaluated so far; a novel design
///   differs from every row.
/// - `allow_repeated_evaluations` (bool): also accept a design of the ledger. Default False.
/// - `requested_count` (int): the number of designs requested. Default 1.
/// - `options` (dict or None): the fields of the native `RegionalPoolOptions`
///   (designopt-surrogate), which documents their meanings and defaults: `region_growth_rate`,
///   `minimum_tolerance_cutoff`, `maximum_tolerance_cutoff`, `retain_candidates`, and
///   `distance_metric`. A `distance_metric` mapping has `metric` ("euclidean", "sqeuclidean",
///   "cityblock", "chebyshev", "cosine", "correlation", "minkowski" with `power`, "seuclidean" with
///   `variance`, or "mahalanobis" with `inverse_covariance`).
/// - `seed` (int): the seed of an independent ChaCha8 stream. The draws do not reproduce NumPy.
///   Default 0.
/// - `sampler` (callable or None): `sampler(region, count)` takes a `DesignBox` and returns `count`
///   rows; None draws uniform rows.
///
/// Returns: a dictionary with `selection` (the selected design, at most one row),
/// `is_in_requested_region` (exploration with a selected design only: whether the prediction puts
/// it in the region, False for the fallback; None otherwise), and `diagnostics` (the sampling
/// region, the candidate counts, the predictor calls and rows, the cutoff and fallback flags, the
/// elapsed time, and the optional candidate arrays).
///
/// Raises:
/// - `TypeError`: a model of another type.
/// - `ValueError`: invalid input or an unknown option key.
///
/// The first exception of a Python callable is raised unchanged.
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

/// Select up to one novel design inside the requested response region from a random pool.
///
/// The sampler draws a pool in a grown region around the observed response region, removes repeated
/// designs, and maximizes the distance to the nearest training design among the predicted members.
/// When no eligible point belongs, the point with the largest signed regional margin is returned,
/// and the fallback and outside-region membership are reported.
///
/// Parameters are as for `sample_limit_random`, but at least one of `lower` and `upper` is
/// required.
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

/// Register the random-pool and two-ray samplers and `default_candidate_count`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(default_candidate_count, module)?)?;
    module.add_function(wrap_pyfunction!(sample_limit_line_search, module)?)?;
    module.add_function(wrap_pyfunction!(sample_exploration_line_search, module)?)?;
    module.add_function(wrap_pyfunction!(sample_limit_random, module)?)?;
    module.add_function(wrap_pyfunction!(sample_exploration_random, module)?)?;
    Ok(())
}
