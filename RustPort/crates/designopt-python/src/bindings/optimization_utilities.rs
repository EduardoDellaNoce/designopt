//! Expose native bounded derivatives, stationarity, and guarded curvature utilities.

use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_point::{differentiation, gradient_methods};
use ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use std::cell::RefCell;

/// Differentiate a finite scalar with native bounded three-point coordinate stencils.
///
/// Objective receives an owned finite point and returns a finite real scalar.
/// Point lies in the finite box. Relative step is positive and finite.
/// Optional value_at_point reuses the known finite center value. Return a finite
/// gradient vector; fixed coordinates contribute zero. Every probe remains
/// bounded. Smaller steps reduce truncation error but can amplify rounding/noise.
/// Three distinct representable probes and normal squared steps are required.
#[pyfunction(name = "finite_difference_gradient", signature = (objective, point, bounds, *, relative_step=1.4901161193847656e-8, value_at_point=None))]
fn py_gradient<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] relative_step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] value_at_point: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let errors = RefCell::new(None);
    let mut scalar = |point: ArrayView1<'_, f64>| match objective
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<f64>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = differentiation::finite_difference_gradient(
        &mut scalar,
        point.as_array(),
        &bounds.inner,
        relative_step,
        value_at_point,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Approximate a finite scalar Hessian with native bounded tensor-product three-point stencils.
///
/// Inputs follow finite_difference_gradient. Return a symmetric finite square
/// Hessian. Fixed variables contribute zero rows and columns. Native code reuses
/// center and axial values for mixed derivatives. Work grows quadratically with
/// free variable count. Local smoothness and representable bounded probes are required.
#[pyfunction(name = "finite_difference_hessian", signature = (objective, point, bounds, *, relative_step=6.055454452393343e-6, value_at_point=None))]
fn py_hessian<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] relative_step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] value_at_point: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let errors = RefCell::new(None);
    let mut scalar = |point: ArrayView1<'_, f64>| match objective
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<f64>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = differentiation::finite_difference_hessian(
        &mut scalar,
        point.as_array(),
        &bounds.inner,
        relative_step,
        value_at_point,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Approximate native bounded vector derivatives with response rows and variable columns.
///
/// Function receives owned finite points and returns a fixed finite vector,
/// including zero responses. Point lies in bounds. Relative step is positive
/// and finite. Optional value_at_point reuses the known finite center vector.
/// Return a finite response-by-variable Jacobian. Fixed variables contribute
/// zero columns. Every native probe remains inside the box.
#[pyfunction(name = "finite_difference_jacobian", signature = (function, point, bounds, *, relative_step=1.4901161193847656e-8, value_at_point=None))]
fn py_jacobian<'py>(
    py: Python<'py>,
    function: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] relative_step: f64,
    value_at_point: Option<RealArray1>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let errors = RefCell::new(None);
    let mut vector = |point: ArrayView1<'_, f64>| match function
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<RealArray1>().map(|array| array.0))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = differentiation::finite_difference_jacobian(
        &mut vector,
        point.as_array(),
        &bounds.inner,
        relative_step,
        value_at_point.as_ref().map(|array| array.as_array()),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Return stable native projected-gradient stationarity for finite matching point and gradient vectors.
///
/// Point lies in the finite box. Return the infinity norm of the exact-arithmetic
/// mapping x-clip(x-gradient). Native arithmetic uses derivatives and available
/// bound distances before subtraction. It retains small nonzero derivatives
/// even when large coordinates cannot represent their coordinate displacement.
#[pyfunction(name = "projected_gradient_norm")]
fn py_projected_norm(
    point: RealArray1,
    gradient: RealArray1,
    bounds: &PyDesignBox,
) -> PyResult<f64> {
    differentiation::projected_gradient_norm(point.as_array(), gradient.as_array(), &bounds.inner)
        .map_err(native_error)
}

/// Update a native finite symmetric inverse Hessian when positive secant curvature passes its guards.
///
/// Supply a square inverse_hessian and matching finite nonempty displacement and
/// gradient-change vectors. Curvature tolerance lies in [0,1). Return an owned
/// matrix and the actual application flag. A rejected numerical update returns
/// an unchanged copy and false. Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates
/// satisfy H_new*gradient_change=step in exact arithmetic. Positive curvature
/// preserves positive definiteness there. Invalid input raises before arithmetic.
#[pyfunction(name = "bfgs_inverse_update", signature = (inverse_hessian, step, gradient_change, *, curvature_tolerance=1e-12))]
fn py_inverse_update<'py>(
    py: Python<'py>,
    inverse_hessian: RealArray2,
    step: RealArray1,
    gradient_change: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] curvature_tolerance: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, bool)> {
    let (matrix, applied) = differentiation::bfgs_inverse_update(
        &inverse_hessian.0,
        step.as_array(),
        gradient_change.as_array(),
        curvature_tolerance,
    )
    .map_err(native_error)?;
    Ok((matrix.into_pyarray(py), applied))
}

/// Update a native finite symmetric Hessian when both positive relative curvature guards pass.
///
/// Supply a square Hessian and matching finite nonempty displacement and gradient
/// change vectors. Curvature tolerance lies in [0,1). Return an independent matrix
/// and the actual application flag. Rejected arithmetic or curvature returns an
/// unchanged copy and false. The direct Broyden-Fletcher-Goldfarb-Shanno (BFGS)
/// secant relation is B_new*step=gradient_change. Positive curvature preserves
/// positive definiteness in exact arithmetic. Invalid input raises explicitly.
#[pyfunction(name = "bfgs_hessian_update", signature = (hessian, step, gradient_change, *, curvature_tolerance=1e-12))]
fn py_hessian_update<'py>(
    py: Python<'py>,
    hessian: RealArray2,
    step: RealArray1,
    gradient_change: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] curvature_tolerance: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, bool)> {
    let (matrix, applied) = differentiation::bfgs_hessian_update(
        &hessian.0,
        step.as_array(),
        gradient_change.as_array(),
        curvature_tolerance,
    )
    .map_err(native_error)?;
    Ok((matrix.into_pyarray(py), applied))
}

/// Classify a native finite displacement against a reference-scaled floating-point tolerance.
///
/// Step and reference are finite vectors with independent lengths; either can be
/// empty. Return decision, Euclidean step norm, and tolerance. Native scaled norms
/// evaluate norm(step)<=sqrt(machine epsilon)*max(1,norm(reference)). Diagnostics
/// remain finite or raise an error. A negligible displacement indicates numerical
/// stagnation. It does not certify stationarity, feasibility, or optimality.
#[pyfunction(name = "is_negligible_step")]
fn py_negligible_step(step: RealArray1, reference: RealArray1) -> PyResult<(bool, f64, f64)> {
    differentiation::is_negligible_step(step.as_array(), reference.as_array()).map_err(native_error)
}

/// Return the guarded native Fletcher-Reeves coefficient from matching finite nonempty gradients.
///
/// Divide squared current-gradient norm by squared previous-gradient norm.
/// Return zero for a denominator at most machine epsilon or a nonfinite ratio.
/// Exact line searches on a quadratic make the resulting successive directions
/// conjugate. Other nonlinear paths do not carry that guarantee.
#[pyfunction(name = "fletcher_reeves_coefficient")]
fn py_fletcher_reeves(current: RealArray1, previous: RealArray1) -> PyResult<f64> {
    gradient_methods::fletcher_reeves_coefficient(current.as_array(), previous.as_array())
        .map_err(native_error)
}

/// Register complete public native bounded derivative and curvature utilities.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(py_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(py_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(py_projected_norm, module)?)?;
    module.add_function(wrap_pyfunction!(py_inverse_update, module)?)?;
    module.add_function(wrap_pyfunction!(py_hessian_update, module)?)?;
    module.add_function(wrap_pyfunction!(py_negligible_step, module)?)?;
    module.add_function(wrap_pyfunction!(py_fletcher_reeves, module)?)?;
    Ok(())
}
