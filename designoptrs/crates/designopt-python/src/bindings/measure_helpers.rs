//! Expose native box-measure policies and finite solver residuals without changing raw engineering evidence.

use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray2, RealArrayDyn, native_error, scalar_or_vector};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

/// Return native weighted volume times a finite useful fraction in `[0,1]`.
///
/// Positive weights are exponents on interval lengths. One weight broadcasts.
/// A fixed coordinate gives zero after input validation. Unsupported nonzero
/// overflow or underflow raises RuntimeError rather than reporting a false measure.
#[pyfunction(name="box_measure_volume",signature=(bounds,useful_fraction=1.0,*,weights=None))]
fn py_volume(
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] useful_fraction: f64,
    weights: Option<RealArrayDyn>,
) -> PyResult<f64> {
    let weights = scalar_or_vector(weights, "weights")?
        .unwrap_or_else(|| ndarray::Array1::from_vec(vec![1.0]));
    designopt_sso::box_measure_volume_with_weights(&bounds.inner, useful_fraction, weights.view())
        .map_err(native_error)
}

/// Return the native minimum of interval length divided by its positive weight.
///
/// One weight broadcasts. This policy intentionally ignores useful_fraction,
/// including NaN and infinity. Fixed coordinates give a true zero minimum.
/// The native implementation checks representable positive quotients.
#[pyfunction(name="box_measure_minimum_length",signature=(bounds,useful_fraction=1.0,*,weights=None))]
fn py_minimum(
    bounds: &PyDesignBox,
    #[pyo3(from_py_with=checked_extract)] useful_fraction: f64,
    weights: Option<RealArrayDyn>,
) -> PyResult<f64> {
    let weights = scalar_or_vector(weights, "weights")?
        .unwrap_or_else(|| ndarray::Array1::from_vec(vec![1.0]));
    designopt_sso::box_measure_minimum_length_with_weights(
        &bounds.inner,
        useful_fraction,
        weights.view(),
    )
    .map_err(native_error)
}

/// Copy native finite solver residuals from signed deficits without changing the raw input.
///
/// Replace negative and positive infinity with -1 and +1 before optional positive
/// column weights. NaN and invalid scalar weights fail even for zero-column groups.
/// These finite values lose the raw rejection marker. Solver adapters must retain
/// an independent unweighted rejection inequality and qualify final raw evaluations.
#[pyfunction(name="finite_solver_residuals",signature=(deficits,weights=None))]
fn py_residuals<'py>(
    py: Python<'py>,
    deficits: RealArray2,
    weights: Option<RealArrayDyn>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let weights = scalar_or_vector(weights, "weights")?;
    Ok(designopt_core::finite_solver_residuals(
        deficits.as_array(),
        weights.as_ref().map(|array| array.view()),
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Register the complete checked measure policies and explicit finite solver-data conversion.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_volume, module)?)?;
    module.add_function(wrap_pyfunction!(py_minimum, module)?)?;
    module.add_function(wrap_pyfunction!(py_residuals, module)?)?;
    Ok(())
}
