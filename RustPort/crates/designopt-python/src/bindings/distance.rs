//! Prepare supplied or pooled native statistical geometry before repeated distance calculations.

use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_core::{
    DegenerateDistancePolicy, DistanceMetric, PreparedDistanceMetric, StatisticalDistance,
    pairwise_distances,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Parse the canonical flat metric dictionary; supplied parameters belong only to their selected metric family.
pub(super) fn metric_from_python(options: Option<&Bound<'_, PyDict>>) -> PyResult<DistanceMetric> {
    let mut metric = "euclidean".to_owned();
    let mut power = None;
    let mut variance = None;
    let mut inverse_covariance = None;
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "metric" => metric = value.extract()?,
                "power" => power = checked_extract(&value)?,
                "variance" => {
                    variance = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "inverse_covariance" => {
                    inverse_covariance = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray2>()?.0)
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown distance option: {name}"
                    )));
                }
            }
        }
    }
    if (power.is_some() && metric != "minkowski")
        || (variance.is_some() && metric != "standardized_euclidean")
        || (inverse_covariance.is_some() && metric != "mahalanobis")
    {
        return Err(PyValueError::new_err(
            "metric parameters must belong to the selected metric",
        ));
    }
    Ok(match metric.as_str() {
        "euclidean" => DistanceMetric::Euclidean,
        "squared_euclidean" => DistanceMetric::SquaredEuclidean,
        "manhattan" => DistanceMetric::Manhattan,
        "chebyshev" => DistanceMetric::Chebyshev,
        "cosine" => DistanceMetric::Cosine,
        "correlation" => DistanceMetric::Correlation,
        "minkowski" => DistanceMetric::Minkowski {
            power: power.ok_or_else(|| PyValueError::new_err("minkowski requires power"))?,
        },
        "standardized_euclidean" => DistanceMetric::StandardizedEuclidean {
            variance: variance
                .ok_or_else(|| PyValueError::new_err("standardized_euclidean requires variance"))?,
        },
        "mahalanobis" => DistanceMetric::Mahalanobis {
            inverse_covariance: inverse_covariance
                .ok_or_else(|| PyValueError::new_err("mahalanobis requires inverse_covariance"))?,
        },
        _ => return Err(PyValueError::new_err("unsupported native distance metric")),
    })
}
/// Parse the explicit policy for singular estimates and supplied semidefinite Mahalanobis geometry.
pub(super) fn degeneracy_policy(value: &str) -> PyResult<DegenerateDistancePolicy> {
    match value {
        "error" => Ok(DegenerateDistancePolicy::Error),
        "euclidean" => Ok(DegenerateDistancePolicy::Euclidean),
        "pseudoinverse" => Ok(DegenerateDistancePolicy::Pseudoinverse),
        _ => Err(PyValueError::new_err(
            "degenerate_policy must be error, euclidean, or pseudoinverse",
        )),
    }
}

/// Copy effective native metric parameters into the canonical flat Python dictionary.
pub(super) fn metric_to_python<'py>(
    py: Python<'py>,
    metric: &DistanceMetric,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let name = match metric {
        DistanceMetric::Euclidean => "euclidean",
        DistanceMetric::SquaredEuclidean => "squared_euclidean",
        DistanceMetric::Manhattan => "manhattan",
        DistanceMetric::Chebyshev => "chebyshev",
        DistanceMetric::Cosine => "cosine",
        DistanceMetric::Correlation => "correlation",
        DistanceMetric::Minkowski { power } => {
            result.set_item("power", power)?;
            "minkowski"
        }
        DistanceMetric::StandardizedEuclidean { variance } => {
            result.set_item("variance", variance.to_owned().into_pyarray(py))?;
            "standardized_euclidean"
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
#[pyclass(name = "PreparedDistanceMetric", frozen, module = "designopt_rust")]
pub(super) struct PyPreparedDistance {
    pub(super) inner: PreparedDistanceMetric,
}
#[pymethods]
impl PyPreparedDistance {
    /// Prepare supplied parameters for a strict integer coordinate dimension; no statistics are inferred here.
    #[new]
    #[pyo3(signature=(dimension,*,options=None,degenerate_policy="error"))]
    fn new(
        #[pyo3(from_py_with=checked_extract)] dimension: usize,
        options: Option<&Bound<'_, PyDict>>,
        degenerate_policy: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PreparedDistanceMetric::new_with_policy(
                metric_from_python(options)?,
                dimension,
                degeneracy_policy(degenerate_policy)?,
            )
            .map_err(native_error)?,
        })
    }
    /// Estimate unbiased pooled variance/covariance once from finite sample rows with explicit degeneracy handling.
    #[staticmethod]
    #[pyo3(signature=(samples,*,metric="mahalanobis",degenerate_policy="error"))]
    fn from_population(
        samples: RealArray2,
        metric: &str,
        degenerate_policy: &str,
    ) -> PyResult<Self> {
        let metric = match metric {
            "mahalanobis" => StatisticalDistance::Mahalanobis,
            "standardized_euclidean" => StatisticalDistance::StandardizedEuclidean,
            _ => {
                return Err(PyValueError::new_err(
                    "pooled metric must be mahalanobis or standardized_euclidean",
                ));
            }
        };
        Ok(Self {
            inner: PreparedDistanceMetric::from_population(
                samples.as_array(),
                metric,
                degeneracy_policy(degenerate_policy)?,
            )
            .map_err(native_error)?,
        })
    }
    /// Return the checked coordinate width, including zero-coordinate geometry when the native metric permits it.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    /// Return effective copied parameters, including an explicitly selected native Euclidean fallback.
    #[getter]
    fn metric<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metric_to_python(py, self.inner.metric())
    }

    /// Compare finite equal-width sample matrices using stored geometry; pseudoinverse null directions can have zero distance.
    fn pairwise<'py>(
        &self,
        py: Python<'py>,
        first: RealArray2,
        second: RealArray2,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(
            pairwise_distances(first.as_array(), second.as_array(), &self.inner)
                .map_err(native_error)?
                .into_pyarray(py),
        )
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
