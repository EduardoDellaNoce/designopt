//! Boundary-band selection of the training designs near a requirement limit.

use super::native_error;
use super::regions::to_python;
use designopt_surrogate::{BoundaryBandOptions, select_boundary_band};
use ndarray::{Array2, Axis, Ix2};
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt};

/// Return true for a Python `bool` or a `numpy.bool_` value.
///
/// The control readers check the Python types before the native call, because a Boolean, a float count, or a
/// Boolean array would otherwise convert silently to a typed native field. Python treats `bool` as a subclass
/// of `int`, so this check comes before the integer checks.
fn is_boolean(value: &Bound<'_, PyAny>, numpy: &Bound<'_, PyModule>) -> PyResult<bool> {
    Ok(value.is_instance_of::<PyBool>() || value.is_instance(&numpy.getattr("bool_")?)?)
}

/// Read `band` as a finite positive float, with the errors that `select_boundary_band` lists.
///
/// An integer too large for a float raises the `OverflowError` of `float(band)`.
fn checked_band(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let numpy = PyModule::import(value.py(), "numpy")?;
    let is_real = value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>()
        || value.is_instance(&numpy.getattr("integer")?)?
        || value.is_instance(&numpy.getattr("floating")?)?;
    if is_boolean(value, &numpy)? || !is_real {
        return Err(PyTypeError::new_err("band must be a real number"));
    }
    let band: f64 = value.extract()?;
    if !band.is_finite() || band <= 0.0 {
        return Err(PyValueError::new_err("band must be positive and finite"));
    }
    Ok(band)
}

/// Read `minimum_count` as an integer in `[1, usize::MAX]`, with the errors that `select_boundary_band` lists.
fn checked_minimum_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    let py = value.py();
    let numpy = PyModule::import(py, "numpy")?;
    let is_integer =
        value.is_instance_of::<PyInt>() || value.is_instance(&numpy.getattr("integer")?)?;
    if is_boolean(value, &numpy)? || !is_integer {
        return Err(PyTypeError::new_err(format!(
            "minimum_count must be a positive integer; received {}",
            value.get_type().name()?
        )));
    }
    // A built-in integer holds every magnitude, so the text of a count below one shows its exact value.
    let count = py.get_type::<PyInt>().call1((value,))?;
    if count.lt(1)? {
        return Err(PyValueError::new_err(format!(
            "minimum_count must be a positive integer; received {count}"
        )));
    }
    count.extract()
}

/// Read `deficits` as an owned `(n_samples, n_requirements)` float64 matrix.
///
/// A one-dimensional input becomes one requirement column. The native call checks the column count and the
/// finiteness. The errors are those that `select_boundary_band` lists, and those of `numpy.asarray`.
fn checked_deficits(deficits: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    let numpy = PyModule::import(deficits.py(), "numpy")?;
    let raw = numpy.call_method1("asarray", (deficits,))?;
    // A real array has a NumPy number type that is not complex. Boolean, text, and object data types are
    // not number types, so a Boolean array is not read as zeros and ones.
    let is_real = numpy
        .call_method1(
            "issubdtype",
            (raw.getattr("dtype")?, numpy.getattr("number")?),
        )?
        .is_truthy()?
        && !numpy.call_method1("iscomplexobj", (&raw,))?.is_truthy()?;
    let rank: usize = raw.getattr("ndim")?.extract()?;
    if !is_real || !matches!(rank, 1 | 2) {
        return Err(PyValueError::new_err(
            "deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)",
        ));
    }
    let matrix = numpy
        .call_method1("asarray", (&raw, numpy.getattr("float64")?))?
        .cast_into::<PyArrayDyn<f64>>()?
        .readonly()
        .as_array()
        .to_owned();
    // A one-dimensional input is one requirement column.
    let matrix = if rank == 1 {
        matrix.insert_axis(Axis(1))
    } else {
        matrix
    };
    matrix
        .into_dimensionality::<Ix2>()
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Select the training designs whose absolute deficit lies in a band, widened to a minimum count.
///
/// A refit on the selected designs is a local fit: a weighted least-squares fit with weight one inside the
/// band and zero outside it. It spends the shape of the model on the region that decides the labels.
///
/// Parameters: `deficits` holds the finite deficits of the evaluated training designs, with shape
/// (n_samples,) or (n_samples, n_requirements) and at least one column; for example the output of
/// `measure_to_deficit`. `band` (default 0.1) is the finite positive largest absolute deficit inside the
/// band. `minimum_count` (default 20) is the smallest number of selected designs, an integer in
/// `[1, 2**64 - 1]` on 64-bit platforms.
///
/// Returns `{band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit, is_widened}`.
/// The absolute deficit of a row is `|max_j d_ij|`. A row is selected when this value is at most `band`.
/// When fewer than `minimum_count` rows lie in the band, the selection widens to the `min(minimum_count, n)`
/// rows of smallest absolute deficit (equal values keep their row order), and `is_widened` is True.
/// `largest_deficit` is the largest selected absolute deficit, or None when there are no rows.
///
/// Raises, before any work: `TypeError` when `band` is a Boolean or not a real number, or when
/// `minimum_count` is a Boolean or not an integer (also `2.0`); `ValueError` when `band` is not positive and
/// finite, when `minimum_count` is below one, when `deficits` is not a real array of rank one or two, has no
/// column, or holds NaN or an infinity; `OverflowError` when `minimum_count` exceeds `2**64 - 1`.
#[pyfunction(
    name = "select_boundary_band",
    signature = (deficits, *, band=0.1, minimum_count=20)
)]
fn py_select_boundary_band(
    py: Python<'_>,
    deficits: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_band)] band: f64,
    #[pyo3(from_py_with = checked_minimum_count)] minimum_count: usize,
) -> PyResult<Py<PyAny>> {
    // PyO3 reads the arguments in declaration order, so `band` and then `minimum_count` are checked before the
    // deficits are read.
    let deficits = checked_deficits(deficits)?;
    let options = BoundaryBandOptions {
        band,
        minimum_count,
    };
    to_python(
        py,
        &select_boundary_band(deficits.view(), &options).map_err(native_error)?,
    )
}

/// Register the boundary-band selection of the surrogate family.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_select_boundary_band, module)?)?;
    Ok(())
}
