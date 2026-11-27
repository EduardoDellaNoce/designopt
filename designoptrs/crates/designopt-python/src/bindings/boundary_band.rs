//! Native boundary-band selection of the training designs near a requirement limit.
//!
//! Behavior: `select_boundary_band` receives the requirement deficits of evaluated training designs, one row per
//! design. It selects every design whose absolute deficit is at most `band` and widens the selection to the
//! `minimum_count` designs nearest to a limit when fewer lie in the band. It returns the native selection record
//! as a dictionary.
//!
//! Theory: a refit on the selected designs is a weighted least-squares fit with weight one inside the band and
//! zero outside it (a local fit). It spends the shape of the model on the region that decides the labels. Every
//! rule and every value check stays in `designopt_surrogate::select_boundary_band`; this file converts the
//! Python values only.

use super::regions::to_python;
use super::scalars::checked_extract;
use super::{RealArrayDyn, native_error};
use designopt_surrogate::{BoundaryBandOptions, select_boundary_band};
use ndarray::{Axis, Ix2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Read `minimum_count` as a checked integer scalar.
///
/// Output: the count as `usize`; the native options check then rejects 0. Errors: `TypeError` for a Boolean,
/// fractional, or nonscalar value (`checked_extract`), and `ValueError("minimum_count must be a positive
/// integer; received <value>")` for a negative value, the native text of a count below one.
fn checked_minimum_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    let count: i64 = checked_extract(value)?;
    usize::try_from(count).map_err(|_| {
        PyValueError::new_err(format!(
            "minimum_count must be a positive integer; received {count}"
        ))
    })
}

/// Select the training designs whose absolute deficit lies in a band, widened to a minimum count.
///
/// Inputs: `deficits`, finite real deficits of the evaluated training designs, shape (n_samples,) for one
/// requirement or (n_samples, n_requirements) with at least one column (a deficit at or below zero satisfies its
/// requirement; pass the finite training rows of the model, for example from `measure_to_deficit`); `band`
/// (default 0.1), the finite positive largest absolute deficit inside the band; `minimum_count` (default 20), the
/// positive smallest number of selected designs.
///
/// Output: `{band, minimum_count, absolute_deficit, is_selected, design_count, largest_deficit, is_widened}`. The
/// absolute deficit of a row is `|max_j d_ij|`, in `[0, inf)`. A row is selected when it is at most `band`
/// (inclusive). When fewer than `minimum_count` rows lie in the band, the selection widens to the
/// `min(minimum_count, n)` rows of smallest absolute deficit, in a stable order (equal values keep their row
/// order), and `is_widened` is True. `largest_deficit` is the largest selected absolute deficit, or None without a
/// selected row (zero rows only). The outputs are exact functions of the inputs.
///
/// Errors, in this order: at the argument boundary, `TypeError` for a Boolean, complex, or nonscalar control and
/// `ValueError("minimum_count must be a positive integer; received <value>")` for a negative count; then
/// `ValueError("band must be positive and finite")`; `ValueError("minimum_count must be a positive integer;
/// received 0")`; `TypeError` for complex, string, or object deficits; `ValueError("deficits must be a real array of shape
/// (n_samples,) or (n_samples, n_requirements)")` for another rank; `ValueError("deficits must have at least one
/// requirement column")`; and `ValueError("deficits must be finite")` for NaN or a signed infinity.
#[pyfunction(
    name = "select_boundary_band",
    signature = (deficits, *, band=0.1, minimum_count=20)
)]
fn py_select_boundary_band(
    py: Python<'_>,
    deficits: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_extract)] band: f64,
    #[pyo3(from_py_with = checked_minimum_count)] minimum_count: usize,
) -> PyResult<Py<PyAny>> {
    // The controls come first, as in the native call, so an invalid control is reported before the deficits.
    let options = BoundaryBandOptions {
        band,
        minimum_count,
    };
    options.validate().map_err(native_error)?;
    let deficits = deficits.extract::<RealArrayDyn>()?.0;
    // A one-dimensional input is one requirement column.
    let deficits = match deficits.ndim() {
        1 => deficits.insert_axis(Axis(1)),
        2 => deficits,
        _ => {
            return Err(PyValueError::new_err(
                "deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)",
            ));
        }
    }
    .into_dimensionality::<Ix2>()
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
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
