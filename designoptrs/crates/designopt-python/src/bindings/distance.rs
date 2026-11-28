//! Prepare supplied or pooled native statistical geometry before repeated distance calculations.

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

/// Canonical names of `metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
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

/// Parse canonical metric settings and ignore unused variance or inverse covariance without conversion.
/// Relevant parameters retain their real-array domains. Unknown keys, including retired policy keys, return errors.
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
/// Copy effective native metric parameters into the canonical flat Python dictionary.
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

/// Immutable prepared native geometry; population estimates remain fixed for later pairwise comparisons.
#[pyclass(name = "PreparedDistanceMetric", frozen, module = "designoptrs")]
pub(super) struct PyPreparedDistance {
    pub(super) inner: PreparedDistanceMetric,
}
#[pymethods]
impl PyPreparedDistance {
    /// Prepare supplied parameters for a strict integer coordinate dimension; no statistics are inferred here.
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
    /// Estimate fixed unbiased statistics from finite sample rows; singular or ill-conditioned statistics raise.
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
    /// Return the checked coordinate width, including zero-coordinate geometry when the native metric permits it.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    /// Return copied parameters for the chosen supplied or pooled metric.
    #[getter]
    fn metric<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metric_to_python(py, self.inner.metric())
    }

    /// Compare finite equal-width sample matrices using the stored geometry and return finite nonnegative distances.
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
    /// Compare two finite coordinate vectors without recomputing supplied or pooled statistics.
    fn distance(&self, first: RealArray1, second: RealArray1) -> PyResult<f64> {
        self.inner
            .distance(first.as_array(), second.as_array())
            .map_err(native_error)
    }
}
/// Register checked supplied and pooled distance geometry without changing existing pairwise_distances defaults.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedDistance>()?;
    Ok(())
}
