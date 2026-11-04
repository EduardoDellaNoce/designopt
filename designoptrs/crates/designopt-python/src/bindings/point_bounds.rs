//! Own finite or outward-infinite bounds at point-optimization boundaries.

use super::{PyDesignBox, RealArray1, native_error};
use designopt_point::PointBounds;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// A closed point domain with finite or outward-infinite endpoints.
/// Lower negative infinity and upper positive infinity leave a coordinate unrestricted.
/// Designs evaluated by a solver remain finite. Fixed finite coordinates are valid.
#[pyclass(name = "PointBounds", frozen, module = "designopt_rust")]
pub(crate) struct PyPointBounds {
    pub(crate) inner: PointBounds,
}

#[pymethods]
impl PyPointBounds {
    /// Own ordered, nonempty one-dimensional endpoint arrays without NaN or inward infinities.
    #[new]
    fn new(lower: RealArray1, upper: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: PointBounds::new(lower.0, upper.0).map_err(native_error)?,
        })
    }

    /// Return an unrestricted domain with a positive number of coordinates.
    #[staticmethod]
    fn unbounded(
        #[pyo3(from_py_with = super::scalars::checked_extract)] dimension: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PointBounds::unbounded(dimension).map_err(native_error)?,
        })
    }

    /// Return an independent lower-endpoint array, possibly containing negative infinity.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lower().clone().into_pyarray(py)
    }

    /// Return an independent upper-endpoint array, possibly containing positive infinity.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.upper().clone().into_pyarray(py)
    }

    /// Return the positive coordinate count.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// Return nonnegative widths. Unbounded or overflowing widths are positive infinity.
    #[getter]
    fn lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lengths().into_pyarray(py)
    }

    /// Return whether one finite, matching point satisfies every inclusive bound.
    fn contains(&self, point: RealArray1) -> bool {
        self.inner.contains(point.as_array())
    }

    /// Return a finite projected point. Reject NaN or an infinite result on an unrestricted face.
    fn clip<'py>(&self, py: Python<'py>, point: RealArray1) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .clip(point.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Return the feasible step limit from a contained finite point along a finite direction.
    /// An unrestricted ray returns positive infinity. Both vectors must match the domain.
    fn maximum_step(&self, point: RealArray1, direction: RealArray1) -> PyResult<f64> {
        self.inner
            .maximum_step(point.as_array(), direction.as_array())
            .map_err(native_error)
    }
}

/// Copy point bounds or convert a checked finite sampling box for one solver call.
/// These distinct domains share finite box inputs without changing sampling-box validation.
pub(crate) fn extract_point_bounds(value: &Bound<'_, PyAny>) -> PyResult<PointBounds> {
    if let Ok(bounds) = value.extract::<PyRef<'_, PyPointBounds>>() {
        return Ok(bounds.inner.clone());
    }
    if let Ok(bounds) = value.extract::<PyRef<'_, PyDesignBox>>() {
        return Ok(PointBounds::from(&bounds.inner));
    }
    Err(PyTypeError::new_err(
        "bounds must be PointBounds or DesignBox",
    ))
}
