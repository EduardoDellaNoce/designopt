//! Region helpers: distance metrics, boundary samples, distance-based selection, and region limit line search.

use super::distance::{PyPreparedDistance, metric_from_python, metric_to_python};
use super::dynamic_regions::finish;
use super::regions::{PyCandidateRegion, to_python};
use super::scalars::checked_extract;
use super::{BooleanArray1, PyDesignBox, RealArray2, callback_failure, native_error};
use designopt_core::{
    BoundarySelectionOptions, BoundarySelectionResult, DesignBox, DistanceMetric,
    DistanceMetricSource, PointDistanceOptions, RaySearchStrategy, RegionDistanceOptions,
    RegionLineSearchOptions, StatisticalDistance,
};
use designopt_regions::CandidateRegion;
use ndarray::{Array2, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Parse a metric record: a supplied metric, or a pooled statistical metric.
///
/// The optional `source` is "supplied" (default) or "pooled". A supplied record holds `metric` and its
/// parameters; a pooled record holds only `metric` ("seuclidean" or "mahalanobis"), whose statistics are
/// estimated from the data. Raises `ValueError` for another source, another pooled metric, or a pooled record
/// with parameters.
pub(super) fn metric_source(value: &Bound<'_, PyDict>) -> PyResult<DistanceMetricSource> {
    let source = value
        .get_item("source")?
        .map(|value| value.extract::<String>())
        .transpose()?
        .unwrap_or_else(|| "supplied".into());
    let parameters = PyDict::new(value.py());
    for (key, item) in value {
        if key.extract::<String>()? != "source" {
            parameters.set_item(key, item)?;
        }
    }
    match designopt_core::choice!(source.as_str(), ["supplied", "pooled"]) {
        Some("supplied") => Ok(DistanceMetricSource::Supplied(metric_from_python(Some(
            &parameters,
        ))?)),
        Some("pooled") => {
            let name: String = parameters
                .get_item("metric")?
                .ok_or_else(|| PyValueError::new_err("pooled metric requires metric"))?
                .extract()?;
            let name = designopt_core::choice!(&name, ["seuclidean", "mahalanobis"])
                .map(str::to_owned)
                .unwrap_or(name);
            if name != "seuclidean" && parameters.contains("variance")? {
                parameters.del_item("variance")?;
            }
            if name != "mahalanobis" && parameters.contains("inverse_covariance")? {
                parameters.del_item("inverse_covariance")?;
            }
            if parameters.len() != 1 || !parameters.contains("metric")? {
                return Err(PyValueError::new_err(
                    "pooled metrics require only source and metric; supplied parameters remain authoritative",
                ));
            }
            Ok(DistanceMetricSource::Pooled(
                match designopt_core::choice!(name.as_str(), ["seuclidean", "mahalanobis"]) {
                    Some("seuclidean") => StatisticalDistance::StandardizedEuclidean,
                    Some("mahalanobis") => StatisticalDistance::Mahalanobis,
                    _ => {
                        return Err(PyValueError::new_err(
                            "pooled metric must be seuclidean or mahalanobis",
                        ));
                    }
                },
            ))
        }
        _ => Err(PyValueError::new_err(
            "metric source must be supplied or pooled",
        )),
    }
}

/// A Python distance function, called once per distance block of a selector.
///
/// `metric(first, second)` receives copies of two finite point blocks of equal width, in the coordinates of
/// the operation, and returns the (n_first, n_second) matrix of finite nonnegative distances. The native
/// selector checks the shape and the values. The first Python exception is kept in `errors` and raised after
/// the native call returns.
struct PythonDistanceFunction<'a, 'py> {
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl designopt_core::DistanceFunction for PythonDistanceFunction<'_, '_> {
    /// Copy both blocks into Python and copy the returned real matrix.
    fn distances(
        &mut self,
        first: ArrayView2<'_, f64>,
        second: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Array2<f64>> {
        let py = self.callback.py();
        match self
            .callback
            .call1((
                first.to_owned().into_pyarray(py),
                second.to_owned().into_pyarray(py),
            ))
            .and_then(|value| Ok(value.extract::<RealArray2>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Return the callable `metric` of a distance record, or None for a metric record.
///
/// A metric record is then parsed with `distance_options`. An unknown key raises `ValueError`.
fn metric_function<'py>(value: Option<&Bound<'py, PyDict>>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut function = None;
    if let Some(value) = value {
        for (key, item) in value {
            match key.extract::<String>()?.as_str() {
                "metric" if item.is_callable() => function = Some(item),
                "metric" => {}
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown region distance option: {name}"
                    )));
                }
            }
        }
    }
    Ok(function)
}

/// Raise the first kept Python exception of a distance function, or map the native result.
fn finish_distance<T>(
    result: designopt_core::Result<T>,
    errors: RefCell<Option<PyErr>>,
) -> PyResult<T> {
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Parse the distance options of one operation; an unknown key raises `ValueError`.
fn distance_options(value: Option<&Bound<'_, PyDict>>) -> PyResult<RegionDistanceOptions> {
    let mut options = RegionDistanceOptions::default();
    if let Some(value) = value {
        for (key, item) in value {
            match key.extract::<String>()?.as_str() {
                "metric" => options.metric = metric_source(item.cast::<PyDict>()?)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown region distance option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Check the keys and names of a boundary metric record without reading its statistical arrays.
///
/// A supplied metric can omit its statistic here, because a single-class input never computes distances.
/// Unknown keys, unknown names, and pooled records with parameters raise `ValueError`.
fn boundary_metric_schema(value: &Bound<'_, PyDict>) -> PyResult<()> {
    for (key, _) in value {
        match key.extract::<String>()?.as_str() {
            "source" | "metric" | "power" | "variance" | "inverse_covariance" => {}
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown distance option: {name}"
                )));
            }
        }
    }
    let source = value
        .get_item("source")?
        .map(|value| value.extract::<String>())
        .transpose()?
        .unwrap_or_else(|| "supplied".into());
    let metric = value
        .get_item("metric")?
        .map(|value| value.extract::<String>())
        .transpose()?;
    match designopt_core::choice!(source.as_str(), ["supplied", "pooled"]) {
        Some("supplied") => {
            let given = metric.as_deref().unwrap_or("euclidean");
            designopt_core::choice!(given, super::distance::METRIC_NAMES)
                .map(|_| ())
                .ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "metric",
                        given,
                        super::distance::METRIC_NAMES,
                    ))
                })
        }
        Some("pooled") => {
            let metric =
                metric.ok_or_else(|| PyValueError::new_err("pooled metric requires metric"))?;
            let metric = designopt_core::choice!(&metric, ["seuclidean", "mahalanobis"])
                .map(str::to_owned)
                .unwrap_or(metric);
            if !matches!(metric.as_str(), "seuclidean" | "mahalanobis") {
                return Err(PyValueError::new_err(
                    "pooled metric must be seuclidean or mahalanobis",
                ));
            }
            if value.contains("power")?
                || (metric == "seuclidean" && value.contains("variance")?)
                || (metric == "mahalanobis" && value.contains("inverse_covariance")?)
            {
                return Err(PyValueError::new_err(
                    "pooled metrics require only source and metric; supplied parameters remain authoritative",
                ));
            }
            Ok(())
        }
        _ => Err(PyValueError::new_err(
            "metric source must be supplied or pooled",
        )),
    }
}

/// Check the boundary distance options before the native input checks, without converting statistical arrays.
///
/// The variance and inverse covariance arrays are converted only when both classes are present.
fn boundary_distance_schema(value: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    if let Some(value) = value {
        for (key, item) in value {
            match key.extract::<String>()?.as_str() {
                "metric" => boundary_metric_schema(item.cast::<PyDict>()?)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown region distance option: {name}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Parse the options `{normalize_dimensions, distance}` of a point selector.
///
/// Returns the native options and the Python distance function of `distance.metric` when it is callable; the
/// options then keep the default metric, which the selectors with a function do not read. Unknown keys and
/// invalid metric records raise `ValueError`.
fn point_options<'py>(
    value: Option<&Bound<'py, PyDict>>,
) -> PyResult<(PointDistanceOptions, Option<Bound<'py, PyAny>>)> {
    let mut options = PointDistanceOptions::default();
    let mut function = None;
    if let Some(value) = value {
        for (key, item) in value {
            match key.extract::<String>()?.as_str() {
                "normalize_dimensions" => options.normalize_dimensions = checked_extract(&item)?,
                "distance" => {
                    let distance = item.cast::<PyDict>()?;
                    function = metric_function(Some(distance))?;
                    if function.is_none() {
                        options.distance = distance_options(Some(distance))?;
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown point distance option: {name}"
                    )));
                }
            }
        }
    }
    Ok((options, function))
}

/// Copy a native record to a dict; nonfinite values and empty arrays keep their form.
fn record<'py, T: serde::Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyDict>> {
    Ok(to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?)
}

/// Replace the serialized geometry of a result with a `DesignBox` and metric objects.
fn point_geometry(
    py: Python<'_>,
    output: &Bound<'_, PyDict>,
    metric: Option<&DistanceMetric>,
    normalization: Option<&DesignBox>,
) -> PyResult<()> {
    output.set_item(
        "effective_metric",
        metric
            .map(|value| metric_to_python(py, value))
            .transpose()?,
    )?;
    output.set_item(
        "normalization",
        normalization.map(|inner| PyDesignBox {
            inner: inner.clone(),
        }),
    )?;
    Ok(())
}

/// Copy a boundary selection record with its counts and the metrics that it used.
fn boundary_record<'py>(
    py: Python<'py>,
    result: &BoundarySelectionResult,
) -> PyResult<Bound<'py, PyDict>> {
    let output = record(py, result)?;
    let metrics = PyList::empty(py);
    for metric in &result.effective_metrics {
        metrics.append(metric_to_python(py, metric)?)?;
    }
    output.set_item("effective_metrics", metrics)?;
    Ok(output)
}

/// Prepare a distance metric from finite sample rows; supplied parameters are kept, not estimated again.
#[pyfunction(name="prepare_distance_metric",signature=(population,*,options=None))]
fn py_prepare_distance(
    population: RealArray2,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyPreparedDistance> {
    Ok(PyPreparedDistance {
        inner: designopt_core::prepare_distance_metric(
            population.as_array(),
            &distance_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Select, for each label, the rows nearest to a row of the opposite label.
///
/// `labels` is Boolean, one per row. `distance` holds the metric record; a callable `distance["metric"]` is a
/// distance function `(first, second) -> (n_first, n_second)` distances, which receives the negative rows as
/// `first` and the positive rows as `second`, and leaves `effective_metrics` empty.
/// `maximum_pairwise_distances` (default 1000000; positive or None) caps the entries of one distance block.
/// A single-class input computes no distance.
#[pyfunction(
    name = "closest_points_with_different_labels",
    signature=(samples,labels,*,distance=None,maximum_pairwise_distances=Some(1_000_000)),
    text_signature = "(samples, labels, *, distance=None, maximum_pairwise_distances=1000000)"
)]
fn py_closest<'py>(
    py: Python<'py>,
    samples: RealArray2,
    labels: BooleanArray1,
    distance: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] maximum_pairwise_distances: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(callback) = metric_function(distance)? {
        let errors = RefCell::new(None);
        let mut function = PythonDistanceFunction {
            callback,
            errors: &errors,
        };
        let result = designopt_core::closest_points_with_different_labels_with(
            samples.as_array(),
            labels.0.view(),
            &mut function,
            maximum_pairwise_distances,
        );
        return boundary_record(py, &finish_distance(result, errors)?);
    }
    boundary_distance_schema(distance)?;
    let distance_required = designopt_core::validate_boundary_inputs(
        samples.as_array(),
        labels.0.view(),
        maximum_pairwise_distances,
    )
    .map_err(native_error)?;
    let distance = if distance_required {
        distance_options(distance)?
    } else {
        RegionDistanceOptions::default()
    };
    let result = designopt_core::closest_points_with_different_labels(
        samples.as_array(),
        labels.0.view(),
        &distance,
        maximum_pairwise_distances,
    )
    .map_err(native_error)?;
    boundary_record(py, &result)
}

/// Return the union of the nearest-opposite-label selections of several metrics.
///
/// `options["metrics"]` lists metric records and distance functions; the selections of the functions join
/// the union after every metric record, and `effective_metrics` lists the metric records only. A
/// single-class input converts no statistical array.
#[pyfunction(name="boundary_samples",signature=(samples,labels,*,options=None))]
fn py_boundary<'py>(
    py: Python<'py>,
    samples: RealArray2,
    labels: BooleanArray1,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed = BoundarySelectionOptions::default();
    let mut metric_sources: Option<Vec<Bound<'py, PyDict>>> = None;
    let mut functions: Vec<Bound<'py, PyAny>> = Vec::new();
    let mut entries = 0;
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "metrics" => {
                    // Callable entries are distance functions; the other entries are metric records.
                    let mut sources = Vec::new();
                    for item in value.try_iter()? {
                        let item = item?;
                        entries += 1;
                        if item.is_callable() {
                            functions.push(item);
                        } else {
                            sources.push(item.cast_into::<PyDict>()?);
                        }
                    }
                    metric_sources = Some(sources);
                }
                "maximum_pairwise_distances" => {
                    parsed.maximum_pairwise_distances = checked_extract(&value)?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown boundary selection option: {name}"
                    )));
                }
            }
        }
    }
    if let Some(sources) = &metric_sources {
        for source in sources {
            boundary_metric_schema(source)?;
        }
    }
    let block_limit = if metric_sources.is_some() && entries == 0 {
        None
    } else {
        parsed.maximum_pairwise_distances
    };
    let distance_required =
        designopt_core::validate_boundary_inputs(samples.as_array(), labels.0.view(), block_limit)
            .map_err(native_error)?;
    if distance_required {
        if let Some(sources) = metric_sources {
            parsed.metrics = sources.iter().map(metric_source).collect::<PyResult<_>>()?;
        }
    } else {
        parsed.metrics.clear();
    }
    if functions.is_empty() {
        let result = designopt_core::boundary_samples(samples.as_array(), labels.0.view(), &parsed)
            .map_err(native_error)?;
        return boundary_record(py, &result);
    }
    let errors = RefCell::new(None);
    let mut adapters: Vec<PythonDistanceFunction<'_, 'py>> = functions
        .into_iter()
        .map(|callback| PythonDistanceFunction {
            callback,
            errors: &errors,
        })
        .collect();
    let mut distances: Vec<&mut dyn designopt_core::DistanceFunction> = adapters
        .iter_mut()
        .map(|adapter| adapter as &mut dyn designopt_core::DistanceFunction)
        .collect();
    let result = designopt_core::boundary_samples_with(
        samples.as_array(),
        labels.0.view(),
        &parsed,
        &mut distances,
    );
    drop(distances);
    drop(adapters);
    boundary_record(py, &finish_distance(result, errors)?)
}

/// Select `count` distinct query rows, farthest first from the reference rows and the rows already chosen.
///
/// Returns the indices, the distances, and the comparison counts. A callable `options["distance"]["metric"]`
/// is a distance function: it receives query blocks as `first`, and the reference rows and then each chosen
/// row as `second`, after normalization; `effective_metric` is then None.
#[pyfunction(name="select_max_distance",signature=(reference,query,count=None,*,options=None))]
fn py_select<'py>(
    py: Python<'py>,
    reference: RealArray2,
    query: RealArray2,
    #[pyo3(from_py_with=checked_extract)] count: Option<usize>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (settings, function) = point_options(options)?;
    let result = match function {
        Some(callback) => {
            let errors = RefCell::new(None);
            let result = designopt_core::select_max_distance_with(
                reference.as_array(),
                query.as_array(),
                count,
                settings.normalize_dimensions,
                &mut PythonDistanceFunction {
                    callback,
                    errors: &errors,
                },
            );
            finish_distance(result, errors)?
        }
        None => designopt_core::select_max_distance(
            reference.as_array(),
            query.as_array(),
            count,
            &settings,
        )
        .map_err(native_error)?,
    };
    let output = record(py, &result)?;
    point_geometry(
        py,
        &output,
        result.effective_metric.as_ref(),
        result.normalization.as_ref(),
    )?;
    Ok(output)
}

/// Order the query rows along a short path by nearest-neighbor steps, from several start rows.
///
/// `initial_starts` is the number of start rows to test; a value below one counts as one. A callable
/// `options["distance"]["metric"]` is a distance function: it receives all rows twice in one call, after
/// normalization, and the segment a -> b is entry (a, b); `effective_metric` is then None.
#[pyfunction(name="sort_min_distance",signature=(query,initial_starts=None,*,options=None))]
fn py_sort<'py>(
    py: Python<'py>,
    query: RealArray2,
    #[pyo3(from_py_with=checked_extract)] initial_starts: Option<i64>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let starts = initial_starts.map(|value| value.max(1) as usize);
    let (settings, function) = point_options(options)?;
    let result = match function {
        Some(callback) => {
            let errors = RefCell::new(None);
            let result = designopt_core::sort_min_distance_with(
                query.as_array(),
                starts,
                settings.normalize_dimensions,
                &mut PythonDistanceFunction {
                    callback,
                    errors: &errors,
                },
            );
            finish_distance(result, errors)?
        }
        None => designopt_core::sort_min_distance(query.as_array(), starts, &settings)
            .map_err(native_error)?,
    };
    let output = record(py, &result)?;
    point_geometry(
        py,
        &output,
        result.effective_metric.as_ref(),
        result.normalization.as_ref(),
    )?;
    Ok(output)
}

/// Parse the options of `region_limit_line_search`; an omitted key keeps the native default.
///
/// `batched_first_search` (default False) evaluates the initial probes of all rays in one criterion call.
/// For a deterministic criterion that treats each row on its own, the endpoints do not change; the call
/// count falls, and the evaluated row count can rise.
fn line_options(value: Option<&Bound<'_, PyDict>>) -> PyResult<RegionLineSearchOptions> {
    let mut options = RegionLineSearchOptions::default();
    if let Some(value) = value {
        for (key, item) in value {
            match key.extract::<String>()?.as_str() {
                "max_iterations" => options.max_iterations = checked_extract(&item)?,
                "tolerance" => options.tolerance = checked_extract(&item)?,
                "retain_history" => options.retain_history = checked_extract(&item)?,
                "batched_first_search" => options.batched_first_search = checked_extract(&item)?,
                "first_search" => {
                    options.first_search = match designopt_core::choice!(
                        item.extract::<String>()?.as_str(),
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
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown region line-search option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Search along rays from `initial` rows in `directions` for the limit of a region inside `bounds`.
///
/// `criterion` is a callable that returns one Boolean label per row, a `CandidateRegion`, or None; None
/// computes only the steps to the box boundary, without a call. Returns the limit points, the observed
/// states, and the work counts.
#[pyfunction(name="region_limit_line_search",signature=(initial,directions,bounds,*,criterion=None,options=None))]
fn py_line<'py>(
    py: Python<'py>,
    initial: RealArray2,
    directions: RealArray2,
    bounds: &PyDesignBox,
    criterion: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = line_options(options)?;
    let region = criterion
        .and_then(|value| value.extract::<PyRef<'_, PyCandidateRegion>>().ok())
        .map(|value| value.inner.clone());
    if criterion.is_some_and(|value| region.is_none() && !value.is_callable()) {
        return Err(PyTypeError::new_err(
            "criterion must be a Boolean callback, CandidateRegion, or None",
        ));
    }
    let errors = RefCell::new(None);
    let mut callback = |samples: ArrayView2<'_, f64>| {
        let result = if let Some(region) = &region {
            finish(region.classify(samples), &[region]).map(|value| value.is_inside)
        } else {
            criterion
                .unwrap()
                .call1((samples.to_owned().into_pyarray(py),))
                .and_then(|value| value.extract::<BooleanArray1>().map(|value| value.0))
        };
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let criterion = if criterion.is_some() {
        Some(&mut callback as &mut designopt_core::BoxRegionCriterion<'_>)
    } else {
        None
    };
    let result = designopt_core::region_limit_line_search(
        criterion,
        initial.as_array(),
        directions.as_array(),
        &bounds.inner,
        &options,
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    record(py, &result.map_err(native_error)?)
}

/// Register the region helper bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_prepare_distance, module)?)?;
    module.add_function(wrap_pyfunction!(py_closest, module)?)?;
    module.add_function(wrap_pyfunction!(py_boundary, module)?)?;
    module.add_function(wrap_pyfunction!(py_select, module)?)?;
    module.add_function(wrap_pyfunction!(py_sort, module)?)?;
    module.add_function(wrap_pyfunction!(py_line, module)?)?;
    Ok(())
}
