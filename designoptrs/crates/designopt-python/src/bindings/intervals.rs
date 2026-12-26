//! Expose native intervals as immutable arithmetic operands and preserve callback evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{RealArray1, RealArrayDyn, callback_failure, native_error, scalars::checked_extract};
use designopt_core::DesignOptError;
use designopt_point::intervals::{self, HessianBounds, Interval};
use ndarray::{Array2, Axis, Ix1, Ix2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyTuple};
use std::cell::RefCell;

/// Check exactness before using a Python scalar as a singleton interval.
fn scalar(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let number: f64 = checked_extract(value).map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(value.py()) {
            PyValueError::new_err("an interval operand exceeds the binary64 range")
        } else {
            error
        }
    })?;
    // NumPy can round an integer to the precision of the float during comparison.
    // Its index protocol gives a Python integer with the original bits.
    let exact = if value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
        value.eq(number)?
    } else {
        let numpy = PyModule::import(value.py(), "numpy")?;
        if value.is_instance(&numpy.getattr("integer")?)? {
            value.call_method0("__index__")?.eq(number)?
        } else if value.is_instance(&numpy.getattr("floating")?)? {
            value.eq(number)?
        } else {
            return Err(PyTypeError::new_err(
                "an interval requires real scalar operands",
            ));
        }
    };
    if !exact {
        return Err(PyValueError::new_err(
            "an interval operand must be exactly representable in binary64",
        ));
    }
    Ok(number)
}

fn guarantee(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value.cast::<PyBool>()?;
    checked_extract(value)
}

fn operand(other: &Bound<'_, PyAny>) -> PyResult<Interval> {
    if let Ok(interval) = other.cast::<PyInterval>() {
        return Ok(interval.get().inner);
    }
    let number = scalar(other)?;
    Interval::new(number, number).map_err(native_error)
}

/// A closed scalar interval. Supply ordered real lower and upper endpoints.
///
/// Finite endpoints assert an enclosure unless bound_rigorous is False. A false
/// flag propagates through all operations. Basic arithmetic with intervals or
/// real scalars rounds outward. Integral powers use repeated squaring.
/// Fractional powers and elementary functions give estimates. Division by an
/// interval containing zero, a domain error or overflow gives an unverified
/// range from negative to positive infinity.
#[pyclass(name = "Interval", frozen, eq, module = "designoptrs")]
#[derive(PartialEq)]
struct PyInterval {
    inner: Interval,
}

#[pymethods]
impl PyInterval {
    #[new]
    #[pyo3(signature = (lower, upper, *, bound_rigorous=true))]
    fn new(
        #[pyo3(from_py_with = scalar)] lower: f64,
        #[pyo3(from_py_with = scalar)] upper: f64,
        #[pyo3(from_py_with = guarantee)] bound_rigorous: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Interval::with_rigor(lower, upper, bound_rigorous).map_err(native_error)?,
        })
    }

    /// Lower endpoint, possibly negative infinity.
    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower()
    }

    /// Upper endpoint, possibly positive infinity.
    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper()
    }

    /// True for a guaranteed finite enclosure.
    #[getter]
    fn bound_rigorous(&self) -> bool {
        self.inner.bound_rigorous()
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner + operand(other)?,
        })
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__add__(other)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner - operand(other)?,
        })
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: operand(other)? - self.inner,
        })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner * operand(other)?,
        })
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__mul__(other)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner / operand(other)?,
        })
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: operand(other)? / self.inner,
        })
    }

    fn __pow__(
        &self,
        exponent: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("interval powers take no modulus"));
        }
        Ok(Self {
            inner: self.inner.powf(scalar(exponent)?).map_err(native_error)?,
        })
    }

    /// Estimate the exponential range.
    fn exp(&self) -> Self {
        Self {
            inner: self.inner.exp(),
        }
    }

    /// Estimate the natural logarithm range for a positive interval.
    fn log(&self) -> Self {
        Self {
            inner: self.inner.log(),
        }
    }

    /// Estimate the sine range for angles in radians.
    fn sin(&self) -> Self {
        Self {
            inner: self.inner.sin(),
        }
    }

    /// Estimate the cosine range for angles in radians.
    fn cos(&self) -> Self {
        Self {
            inner: self.inner.cos(),
        }
    }

    /// Estimate the tangent range in radians, unavailable across a possible pole.
    fn tan(&self) -> Self {
        Self {
            inner: self.inner.tan(),
        }
    }
}

/// Eigenvalue limits for a symmetric Hessian. Unavailable limits span both infinities.
#[pyclass(name = "HessianBounds", frozen, eq, module = "designoptrs")]
#[derive(PartialEq)]
struct PyHessianBounds {
    inner: HessianBounds,
}

#[pymethods]
impl PyHessianBounds {
    /// Lower eigenvalue limit.
    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower
    }

    /// Upper eigenvalue limit.
    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper
    }

    /// True if the supplied intervals and the computed limits give a finite enclosure.
    #[getter]
    fn bound_rigorous(&self) -> bool {
        self.inner.bound_rigorous
    }
}

fn matrix(value: &Bound<'_, PyAny>) -> PyResult<Array2<Interval>> {
    let n = value.len()?;
    let mut entries = Vec::new();
    for row in value.try_iter()? {
        let row = row?;
        if row.len()? != n {
            return Err(PyValueError::new_err("hessian must be square"));
        }
        for item in row.try_iter()? {
            entries.push(item?.cast::<PyInterval>()?.get().inner);
        }
    }
    Array2::from_shape_vec((n, n), entries)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Give the callback one immutable interval per coordinate and read all matrices in order.
pub(super) fn call_interval_hessians(
    callback: &Bound<'_, PyAny>,
    coordinates: &[Interval],
) -> PyResult<Vec<Array2<Interval>>> {
    let box_intervals = PyTuple::new(
        callback.py(),
        coordinates.iter().map(|&inner| PyInterval { inner }),
    )?;
    callback
        .call1((box_intervals,))?
        .try_iter()?
        .map(|item| matrix(&item?))
        .collect()
}

/// Bound the eigenvalues of a symmetric Hessian by Gershgorin's theorem.
///
/// Supply a nonempty square sequence of rows of Interval entries that enclose
/// all second derivatives throughout the box. Symmetric entries must overlap.
/// A positive dimension, if given, checks the expected row count.
/// Invalid shapes and incompatible entries raise ValueError.
#[pyfunction(signature = (hessian, *, dimension=None))]
fn hessian_eigenvalue_bounds(
    hessian: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_extract)] dimension: Option<usize>,
) -> PyResult<PyHessianBounds> {
    let hessian = matrix(hessian)?;
    Ok(PyHessianBounds {
        inner: intervals::hessian_eigenvalue_bounds(hessian.view(), dimension)
            .map_err(native_error)?,
    })
}

fn responses(callback: &Bound<'_, PyAny>, points: Array2<f64>) -> PyResult<Array2<f64>> {
    let output = callback
        .call1((points.into_pyarray(callback.py()),))?
        .extract::<RealArrayDyn>()?
        .0;
    match output.ndim() {
        1 => Ok(output
            .into_dimensionality::<Ix1>()
            .unwrap()
            .insert_axis(Axis(1))),
        2 => Ok(output.into_dimensionality::<Ix2>().unwrap()),
        _ => Err(PyValueError::new_err(
            "values must return a real vector or matrix",
        )),
    }
}

/// Estimate eigenvalue ranges from finite differences at the center of a finite box.
///
/// The values callback receives one batch of design rows and returns a real vector
/// or matrix with one row per design. The tuple has one unverified HessianBounds
/// per output column. Nonfinite outputs give unavailable limits. Invalid bounds,
/// shapes or unrepresentable sample points raise ValueError. Callback exceptions propagate.
#[pyfunction]
fn estimate_hessian_bounds<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lower: RealArray1,
    upper: RealArray1,
) -> PyResult<Bound<'py, PyTuple>> {
    let errors = RefCell::new(None);
    let result = intervals::estimate_hessian_bounds(
        |points| {
            responses(values, points.to_owned()).or_else(|error| callback_failure(&errors, error))
        },
        lower.as_array(),
        upper.as_array(),
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    let bounds = result.map_err(|error| match error {
        DesignOptError::Numerical(message) => PyValueError::new_err(message),
        other => native_error(other),
    })?;
    PyTuple::new(
        py,
        bounds.into_iter().map(|inner| PyHessianBounds { inner }),
    )
}

/// Register interval objects and estimated and enclosed Hessian limits.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyInterval>()?;
    module.add_class::<PyHessianBounds>()?;
    module.add_function(wrap_pyfunction!(hessian_eigenvalue_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(estimate_hessian_bounds, module)?)?;
    Ok(())
}
