//! Prepared distance metrics for repeated distance calculations.

use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_core::parallel::WorkerCount;
use designopt_core::{
    DistanceMetric, PreparedDistanceMetric, StatisticalDistance, pairwise_distances_with_workers,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Return the thread count of a pairwise distance call. Zero raises ValueError.
pub(super) fn worker_count(workers: usize) -> PyResult<WorkerCount> {
    WorkerCount::new(workers).ok_or_else(|| PyValueError::new_err("workers must be at least one"))
}

/// Canonical names of `metric`, matched under the rule of `designopt_core::choice_names`.
pub(super) const METRIC_NAMES: &[&str] = &[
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

/// Parse the metric options `metric` (default "euclidean"), `power`, `variance`, and `inverse_covariance`.
///
/// The parser ignores `variance` and `inverse_covariance` when the metric does not use them. An unknown key,
/// or `power` with a metric other than "minkowski", raises `ValueError`.
pub(super) fn metric_from_python(options: Option<&Bound<'_, PyDict>>) -> PyResult<DistanceMetric> {
    let mut metric = "euclidean".to_owned();
    let mut power = None;
    let mut variance = None;
    let mut inverse_covariance = None;
    if let Some(options) = options {
        if let Some(value) = options.get_item("metric")? {
            metric = value.extract()?;
        }
        metric = designopt_core::choice!(
            &metric,
            [
                "seuclidean",
                "mahalanobis",
                "minkowski",
                "euclidean",
                "sqeuclidean",
                "cityblock",
                "chebyshev",
                "cosine",
                "correlation"
            ]
        )
        .map(str::to_owned)
        .unwrap_or(metric);
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "metric" => {}
                "power" => power = checked_extract(&value)?,
                "variance" if metric == "seuclidean" => {
                    variance = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "inverse_covariance" if metric == "mahalanobis" => {
                    inverse_covariance = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray2>()?.0)
                    }
                }
                "variance" | "inverse_covariance" => {}
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown distance option: {name}"
                    )));
                }
            }
        }
    }
    if power.is_some() && metric != "minkowski" {
        return Err(PyValueError::new_err(
            "metric parameters must belong to the selected metric",
        ));
    }
    Ok(
        match designopt_core::choice!(metric.as_str(), METRIC_NAMES) {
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
                        "metric",
                        metric.as_str(),
                        METRIC_NAMES,
                    ),
                ));
            }
        },
    )
}
/// Return the metric and its parameters as a flat dictionary.
pub(super) fn metric_to_python<'py>(
    py: Python<'py>,
    metric: &DistanceMetric,
) -> PyResult<Bound<'py, PyDict>> {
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

/// A distance metric with fixed parameters, ready for repeated comparisons.
///
/// Parameters that come from a population stay fixed, so later comparisons use the same statistics.
#[pyclass(name = "PreparedDistanceMetric", frozen, module = "designoptrs")]
pub(super) struct PyPreparedDistance {
    pub(super) inner: PreparedDistanceMetric,
}
#[pymethods]
impl PyPreparedDistance {
    /// Prepare a metric for `dimension` coordinates from an options dictionary.
    ///
    /// The keys are `metric` (default "euclidean"), `power` ("minkowski"), `variance` ("seuclidean"), and
    /// `inverse_covariance` ("mahalanobis"). The parameters are used as given; no statistics are estimated.
    #[new]
    #[pyo3(signature=(dimension,*,options=None))]
    fn new(
        #[pyo3(from_py_with=checked_extract)] dimension: usize,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PreparedDistanceMetric::new(metric_from_python(options)?, dimension)
                .map_err(native_error)?,
        })
    }
    /// Prepare a statistical metric from the unbiased statistics of finite sample rows.
    ///
    /// `metric` is "mahalanobis" (default) or "seuclidean". Raises `ValueError` for another metric, a
    /// nonfinite value, a zero variance, or a singular covariance, and `RuntimeError` when a statistic is not
    /// representable or the eigensolver does not converge.
    #[staticmethod]
    #[pyo3(signature=(samples,*,metric="mahalanobis"))]
    fn from_population(samples: RealArray2, metric: &str) -> PyResult<Self> {
        let metric = match designopt_core::choice!(metric, ["mahalanobis", "seuclidean"]) {
            Some("mahalanobis") => StatisticalDistance::Mahalanobis,
            Some("seuclidean") => StatisticalDistance::StandardizedEuclidean,
            _ => {
                return Err(PyValueError::new_err(
                    "pooled metric must be mahalanobis or seuclidean",
                ));
            }
        };
        Ok(Self {
            inner: PreparedDistanceMetric::from_population(samples.as_array(), metric)
                .map_err(native_error)?,
        })
    }
    /// Return the number of coordinates; it can be zero when the metric allows it.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    /// Return the metric name and its parameters as a dictionary.
    #[getter]
    fn metric<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metric_to_python(py, self.inner.metric())
    }

    /// Return the matrix of distances between the rows of two finite sample matrices of equal width.
    ///
    /// `workers` is the number of threads that fill blocks of output rows (default 1, the serial fill).
    /// The distances do not depend on it. Zero raises ValueError.
    #[pyo3(signature = (first, second, *, workers=1))]
    fn pairwise<'py>(
        &self,
        py: Python<'py>,
        first: RealArray2,
        second: RealArray2,
        #[pyo3(from_py_with = checked_extract)] workers: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let workers = worker_count(workers)?;
        Ok(pairwise_distances_with_workers(
            first.as_array(),
            second.as_array(),
            &self.inner,
            workers,
        )
        .map_err(native_error)?
        .into_pyarray(py))
    }
    /// Return the distance between two finite coordinate vectors.
    fn distance(&self, first: RealArray1, second: RealArray1) -> PyResult<f64> {
        self.inner
            .distance(first.as_array(), second.as_array())
            .map_err(native_error)
    }
}
/// Register the prepared distance metric binding.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedDistance>()?;
    Ok(())
}
