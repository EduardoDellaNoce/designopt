//! Native boundary-band selection of the training designs near a requirement limit.
//!
//! Behavior: `select_boundary_band` receives the requirement deficits of evaluated training designs, one row per
//! design. It selects every design whose absolute deficit is at most `band` and widens the selection to the
//! `minimum_count` designs nearest to a limit when fewer lie in the band. It returns the native selection record
//! as a dictionary.
//!
//! Theory: a refit on the selected designs is a weighted least-squares fit with weight one inside the band and
//! zero outside it (a local fit). It spends the shape of the model on the region that decides the labels. The
//! selection rule and the checks of the deficit values stay in `designopt_surrogate::select_boundary_band`. This
//! file checks the Python types and the control values first, with the DesignOptPy order and texts, because a
//! Python call can pass a Boolean, a float count, a negative count, or a Boolean array that the typed native
//! fields cannot hold or would read silently.

use super::native_error;
use super::regions::to_python;
use designopt_surrogate::{BoundaryBandOptions, select_boundary_band};
use ndarray::{Array2, Axis, Ix2};
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt};

/// Return whether a Python value is a Python or NumPy Boolean.
///
/// Input: any Python object. Output: True for `bool` and `numpy.bool_` values. Python treats `bool` as a subclass
/// of `int`, so the control readers call this check before their integer checks.
fn is_boolean(value: &Bound<'_, PyAny>, numpy: &Bound<'_, PyModule>) -> PyResult<bool> {
    Ok(value.is_instance_of::<PyBool>() || value.is_instance(&numpy.getattr("bool_")?)?)
}

/// Read `band` with the DesignOptPy type and value rule.
///
/// Input: any Python object. Output: the band as a finite positive `f64`.
/// Errors: `TypeError("band must be a real number")` for a Python or NumPy Boolean and for a value that is not a
/// Python or NumPy integer or float; `ValueError("band must be positive and finite")` for zero, a negative value,
/// NaN, or an infinity. An integer too large for a float raises the `OverflowError` of the float conversion, as
/// `float(band)` does in DesignOptPy.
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

/// Read `minimum_count` with the rule and texts of the DesignOptPy `validate_integer(..., minimum=1)`.
///
/// Input: any Python object. Output: the count as `usize`, in `[1, usize::MAX]` (`usize::MAX` is `2**64 - 1` on
/// 64-bit platforms). The count is read without a narrower intermediate type, so every count that the native
/// field holds is accepted.
/// Errors: `TypeError("minimum_count must be a positive integer; received <type name>")` for a Python or NumPy
/// Boolean and for a value that is not a Python or NumPy integer, also a float such as `2.0`;
/// `ValueError("minimum_count must be a positive integer; received <value>")` for an integer below one; and
/// `OverflowError` for an integer above `usize::MAX`, which the native count cannot hold.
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

/// Read `deficits` with the DesignOptPy type and rank rule as a `(n_samples, n_requirements)` matrix.
///
/// Input: any object that `numpy.asarray` accepts. Output: an owned float64 matrix; a one-dimensional input becomes
/// one requirement column. The native call checks the column count and the finiteness afterwards.
/// Errors: `ValueError("deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)")` when
/// the NumPy data type is not a real number type (Boolean, complex, text, and object arrays) or the rank is not one
/// or two; the errors of `numpy.asarray` itself, for example for a ragged list.
fn checked_deficits(deficits: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    let numpy = PyModule::import(deficits.py(), "numpy")?;
    let raw = numpy.call_method1("asarray", (deficits,))?;
    // The DesignOptPy rule: a NumPy number type that is not complex. Boolean, text, and object data types are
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
/// Inputs: `deficits`, finite real deficits of the evaluated training designs, shape (n_samples,) for one
/// requirement or (n_samples, n_requirements) with at least one column (a deficit at or below zero satisfies its
/// requirement; pass the finite training rows of the model, for example from `measure_to_deficit`); `band`
/// (default 0.1), the finite positive largest absolute deficit inside the band, a Python or NumPy integer or
/// float; `minimum_count` (default 20), the smallest number of selected designs, a Python or NumPy integer in
/// `[1, 2**64 - 1]` on 64-bit platforms.
///
/// Output: `{band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit, is_widened}`. The
/// absolute deficit of a row is `|max_j d_ij|`, in `[0, inf)`. A row is selected when it is at most `band`
/// (inclusive). When fewer than `minimum_count` rows lie in the band, the selection widens to the
/// `min(minimum_count, n)` rows of smallest absolute deficit, in a stable order (equal values keep their row
/// order), and `is_widened` is True. `largest_deficit` is the largest selected absolute deficit, or None without a
/// selected row (zero rows only). The outputs are exact functions of the inputs.
///
/// Errors, in the DesignOptPy order and with its texts, all before any work: `TypeError("band must be a real
/// number")` for a Boolean or a value that is not an integer or a float; `ValueError("band must be positive and
/// finite")`; `TypeError("minimum_count must be a positive integer; received <type name>")` for a Boolean or a
/// value that is not an integer, also `2.0`; `ValueError("minimum_count must be a positive integer; received
/// <value>")` for a count below one (`OverflowError` above `2**64 - 1`, which the native count cannot hold);
/// `ValueError("deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)")` for a
/// Boolean, complex, text, or object array or another rank; `ValueError("deficits must have at least one
/// requirement column")`; and `ValueError("deficits must be finite")` for NaN or a signed infinity.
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
    // deficits are read, as in DesignOptPy and in the native call.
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
