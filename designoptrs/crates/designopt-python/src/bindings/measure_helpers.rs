//! Box measure policies and the conversion of deficits to finite solver residuals.

use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray2, RealArrayDyn, native_error, scalar_or_vector};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

/// Return the weighted volume of `bounds` times `useful_fraction`, a finite value in `[0, 1]`.
///
/// The positive `weights` are exponents on the interval lengths; one weight applies to every coordinate.
/// A fixed coordinate gives zero. A final overflow gives +inf, and a final underflow gives zero. A weighted
/// side-length exponent outside the float range raises `ValueError`.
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

/// Return the minimum over the coordinates of the interval length divided by its positive weight.
///
/// One weight applies to every coordinate. This policy ignores `useful_fraction`, including NaN and
/// infinity. A fixed coordinate gives zero. A positive minimum that overflows or rounds to zero raises
/// `RuntimeError`.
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

/// Return finite solver residuals from signed deficits; the input is not changed.
///
/// The function replaces -inf and +inf with -1 and +1, then applies the optional positive column `weights`.
/// NaN and invalid weights raise `ValueError`, also for zero columns. The finite values lose the +inf
/// rejection marker, so a solver must keep a separate rejection check and qualify the final raw evaluations.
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

/// Register the box measure and solver residual bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_volume, module)?)?;
    module.add_function(wrap_pyfunction!(py_minimum, module)?)?;
    module.add_function(wrap_pyfunction!(py_residuals, module)?)?;
    Ok(())
}
