//! Bind `PointBounds`, the domain of the point-optimization methods.

use super::{PyDesignBox, RealArray1, native_error};
use designopt_point::PointBounds;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// A closed box domain of point optimization whose endpoints can be infinite outward.
///
/// A lower endpoint of `-inf` or an upper endpoint of `+inf` leaves that side of a coordinate
/// unrestricted. Equal finite endpoints fix a coordinate. The designs that a solver evaluates stay
/// finite.
///
/// Parameters:
/// - `lower`, `upper` (1D arrays of float): nonempty, of equal length, with `lower <= upper`. NaN
///   and inward infinities (`+inf` lower, `-inf` upper) raise `ValueError`.
#[pyclass(name = "PointBounds", frozen, module = "designoptrs")]
pub(crate) struct PyPointBounds {
    pub(crate) inner: PointBounds,
}

#[pymethods]
impl PyPointBounds {
    /// Copy the checked endpoint arrays.
    #[new]
    fn new(lower: RealArray1, upper: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: PointBounds::new(lower.0, upper.0).map_err(native_error)?,
        })
    }

    /// Return an unrestricted domain with `dimension` coordinates (a positive int).
    #[staticmethod]
    fn unbounded(
        #[pyo3(from_py_with = super::scalars::checked_extract)] dimension: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PointBounds::unbounded(dimension).map_err(native_error)?,
        })
    }

    /// The lower endpoints, as a new array; entries can be `-inf`.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lower().clone().into_pyarray(py)
    }

    /// The upper endpoints, as a new array; entries can be `+inf`.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.upper().clone().into_pyarray(py)
    }

    /// The positive coordinate count.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// The nonnegative widths. An unbounded or overflowing width is `+inf`.
    #[getter]
    fn lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lengths().into_pyarray(py)
    }

    /// Return whether `point` is finite and inside the closed bounds; a wrong length gives False.
    fn contains(&self, point: RealArray1) -> bool {
        self.inner.contains(point.as_array())
    }

    /// Return the projection of `point` onto the domain, as a new finite array.
    ///
    /// An infinite coordinate projects onto a finite face when that face exists. Raises
    /// `ValueError` for NaN or a length mismatch, and `RuntimeError` when a projected coordinate
    /// stays infinite.
    fn clip<'py>(&self, py: Python<'py>, point: RealArray1) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .clip(point.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Return the largest feasible step from a contained finite point along a finite direction.
    ///
    /// The step is `+inf` along an unrestricted ray. Raises `ValueError` when the point is not
    /// contained, or when the direction has a wrong length or a nonfinite entry.
    fn maximum_step(&self, point: RealArray1, direction: RealArray1) -> PyResult<f64> {
        self.inner
            .maximum_step(point.as_array(), direction.as_array())
            .map_err(native_error)
    }
}

/// Copy `PointBounds`, or convert a `DesignBox`, for one solver call; another type raises
/// `TypeError`.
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
