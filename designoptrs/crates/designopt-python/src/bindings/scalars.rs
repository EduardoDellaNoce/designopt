//! Check scalar kind and dimensionality before Python numeric conversion can discard information.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt};

/// A real zero-dimensional scalar, excluding Boolean, complex, string, and object values.
pub(super) struct StrictReal(pub f64);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictReal {
    type Error = PyErr;

    /// Check built-in or NumPy real scalar kind before invoking the float protocol.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        validate_scalar(&value, false)?;
        Ok(Self(value.extract::<f64>()?))
    }
}

/// Verify an actual zero-dimensional real or integer scalar without coercing Boolean or complex values.
fn validate_scalar(value: &Bound<'_, PyAny>, integer: bool) -> PyResult<()> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Boolean values are not real or integer scalar controls",
        ));
    }
    if value.is_instance_of::<PyInt>() || (!integer && value.is_instance_of::<PyFloat>()) {
        return Ok(());
    }
    let numpy = PyModule::import(value.py(), "numpy")?;
    let array = numpy.call_method1("asarray", (value,))?;
    let dimensions: usize = array.getattr("ndim")?.extract()?;
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    if dimensions != 0 || !(matches!(kind.as_str(), "i" | "u") || (!integer && kind == "f")) {
        return Err(PyTypeError::new_err(if integer {
            "expected a zero-dimensional integer scalar, excluding Boolean values"
        } else {
            "expected a zero-dimensional real scalar, excluding Boolean and complex values"
        }));
    }
    Ok(())
}

/// Extract explicitly supported scalar and nested control types through one checked boundary.
pub(super) trait CheckedFromPython: Sized {
    /// Validate Python input kind and dimensions, then preserve the requested Rust value type.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self>;

    /// Validate each entry of a Python sequence and return the entries in order.
    ///
    /// The default checks one entry at a time. Integer types override it with a typed read of
    /// NumPy index arrays; the result and the errors stay the same.
    fn checked_vec_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<Self>> {
        value
            .try_iter()?
            .map(|item| item.and_then(|value| Self::checked_from_python(&value)))
            .collect()
    }
}

/// Read an exact one-dimensional NumPy int64 or uint64 array in one typed pass.
///
/// Input: any Python object. Output: one converted value per entry, in order, or None.
/// None means that the input is another type, dtype, byte order, or dimension, or that an entry
/// is outside the range of `T`. The caller then checks each entry separately. That path accepts
/// exactly the same values, because each NumPy integer scalar is an integer of the same value,
/// and it raises the original error for the first invalid entry. Boolean arrays never use this path.
/// `numpy.argsort` and `numpy.arange` return such int64 arrays on 64-bit platforms.
fn integer_array<T: TryFrom<i64> + TryFrom<u64>>(value: &Bound<'_, PyAny>) -> Option<Vec<T>> {
    if let Ok(array) = value.cast_exact::<PyArray1<i64>>() {
        return array
            .try_readonly()
            .ok()?
            .as_array()
            .iter()
            .map(|&entry| T::try_from(entry).ok())
            .collect();
    }
    if let Ok(array) = value.cast_exact::<PyArray1<u64>>() {
        return array
            .try_readonly()
            .ok()?
            .as_array()
            .iter()
            .map(|&entry| T::try_from(entry).ok())
            .collect();
    }
    None
}

/// Convert one checked Python control; use this helper for PyO3 arguments and option dictionaries.
pub(super) fn checked_extract<T: CheckedFromPython>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    T::checked_from_python(value)
}

impl CheckedFromPython for f64 {
    /// Extract only a checked real zero-dimensional scalar.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.extract::<StrictReal>()?.0)
    }
}

macro_rules! checked_integer {
    ($($kind:ty),+ $(,)?) => {$ (
        impl CheckedFromPython for $kind {
            /// Reject Boolean, fractional, complex, and nonscalar input before integer extraction.
            fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                validate_scalar(value, true)?;
                value.extract::<$kind>()
            }

            /// Read a NumPy index array in one pass; check other sequences one entry at a time.
            fn checked_vec_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<Self>> {
                if let Some(values) = integer_array::<$kind>(value) {
                    return Ok(values);
                }
                value
                    .try_iter()?
                    .map(|item| item.and_then(|value| Self::checked_from_python(&value)))
                    .collect()
            }
        }
    )+};
}
checked_integer!(usize, u64, u32, u16, u8, i64, i32, i16, i8, isize);

impl CheckedFromPython for bool {
    /// Accept actual Python or zero-dimensional NumPy Boolean values only.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if value.is_instance_of::<PyBool>() {
            return value.extract();
        }
        let numpy = PyModule::import(value.py(), "numpy")?;
        let array = numpy.call_method1("asarray", (value,))?;
        let dimensions: usize = array.getattr("ndim")?.extract()?;
        let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
        if dimensions != 0 || kind != "b" {
            return Err(PyTypeError::new_err("expected an actual Boolean scalar"));
        }
        array.call_method0("item")?.extract()
    }
}

impl CheckedFromPython for String {
    /// Preserve strict string extraction for named policy controls.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        value.extract()
    }
}

impl<T: CheckedFromPython> CheckedFromPython for Option<T> {
    /// Preserve None as absent; otherwise validate the contained control recursively.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if value.is_none() {
            Ok(None)
        } else {
            T::checked_from_python(value).map(Some)
        }
    }
}

impl<T: CheckedFromPython> CheckedFromPython for Vec<T> {
    /// Validate each sequence entry, including nested optional values and integer indices.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        T::checked_vec_from_python(value)
    }
}

impl<T: CheckedFromPython, const N: usize> CheckedFromPython for [T; N] {
    /// Require exactly N recursively checked values for a fixed-size control vector.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Vec::<T>::checked_from_python(value)?
            .try_into()
            .map_err(|_| PyValueError::new_err(format!("expected exactly {N} values")))
    }
}

impl<A: CheckedFromPython, B: CheckedFromPython> CheckedFromPython for (A, B) {
    /// Require exactly two recursively checked scalar bounds.
    fn checked_from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let values: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
        if values.len() != 2 {
            return Err(PyValueError::new_err("expected exactly two values"));
        }
        Ok((
            A::checked_from_python(&values[0])?,
            B::checked_from_python(&values[1])?,
        ))
    }
}
