//! Expose native bounded derivatives, stationarity, and guarded curvature utilities.

use super::{RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_core::DesignOptError;
use designopt_point::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DEFAULT_HESSIAN_STEP,
};
use designopt_point::gradient_methods::LocalOptions;
use designopt_point::{differentiation, gradient_methods};
use ndarray::{Array1, Array2, ArrayView1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyFloatingPointError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Extract a positive real scalar or one-dimensional coordinate control before model work.
pub(super) fn coordinate_control(
    value: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<CoordinateControl> {
    let array = value.extract::<RealArrayDyn>()?.0;
    let control = match array.ndim() {
        0 => CoordinateControl::Scalar(*array.iter().next().expect("scalar array")),
        1 => CoordinateControl::PerCoordinate(Array1::from_iter(array.iter().copied())),
        _ => {
            return Err(PyValueError::new_err(format!(
                "{name} must be a real scalar or vector"
            )));
        }
    };
    control.validate(name).map_err(native_error)?;
    Ok(control)
}

/// Copy a scalar/vector control into its corresponding Python scalar/NumPy representation.
pub(super) fn control_to_python<'py>(
    py: Python<'py>,
    control: &CoordinateControl,
) -> PyResult<Bound<'py, PyAny>> {
    match control {
        CoordinateControl::Scalar(value) => Ok(value.into_pyobject(py)?.into_any()),
        CoordinateControl::PerCoordinate(values) => Ok(values.clone().into_pyarray(py).into_any()),
    }
}

/// Resolve omitted numerical controls to their documented native defaults.
fn default_control(
    value: Option<&Bound<'_, PyAny>>,
    default: f64,
    name: &str,
) -> PyResult<CoordinateControl> {
    value.map_or_else(
        || Ok(CoordinateControl::Scalar(default)),
        |value| coordinate_control(value, name),
    )
}

/// Differentiate a finite scalar with native bounded three-point coordinate stencils.
///
/// Objective receives an owned finite point and returns a finite real scalar.
/// Optional PointBounds or DesignBox contains the finite point. Controls are positive scalars or vectors.
/// The default relative step is cbrt(machine epsilon), with typical_x equal to one.
/// Optional value_at_point reuses the known finite center value. Return a finite
/// gradient vector; fixed coordinates contribute zero. Every probe remains
/// bounded. Smaller steps reduce truncation error but can amplify rounding/noise.
/// Three distinct probes must preserve their nominal offsets. No squared-step restriction applies.
#[pyfunction(name = "finite_difference_gradient", signature = (objective, point, bounds=None, *, relative_step=None, typical_x=None, value_at_point=None))]
fn py_gradient<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    relative_step: Option<&Bound<'py, PyAny>>,
    typical_x: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] value_at_point: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let relative_step = default_control(relative_step, DEFAULT_GRADIENT_STEP, "relative_step")?;
    let typical_x = default_control(typical_x, 1.0, "typical_x")?;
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
        bounds.as_ref(),
        &relative_step,
        &typical_x,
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
#[pyfunction(name = "finite_difference_hessian", signature = (objective, point, bounds=None, *, relative_step=None, typical_x=None, value_at_point=None))]
fn py_hessian<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    relative_step: Option<&Bound<'py, PyAny>>,
    typical_x: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] value_at_point: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let relative_step = default_control(relative_step, DEFAULT_HESSIAN_STEP, "relative_step")?;
    let typical_x = default_control(typical_x, 1.0, "typical_x")?;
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
        bounds.as_ref(),
        &relative_step,
        &typical_x,
        value_at_point,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Copied gradient vector and square Hessian matrix returned by combined finite differences.
type GradientHessianArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Return native gradient and Hessian arrays from the same second-order probes.
///
/// Inputs follow finite_difference_gradient. Return a symmetric finite square
/// Hessian. Fixed variables contribute zero rows and columns. Native code reuses
/// center and axial values for mixed derivatives. Work grows quadratically with
/// free variable count. Local smoothness and representable bounded probes are required.
#[pyfunction(name = "finite_difference_gradient_and_hessian", signature = (objective, point, bounds=None, *, relative_step=None, typical_x=None, value_at_point=None))]
fn py_gradient_hessian<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    relative_step: Option<&Bound<'py, PyAny>>,
    typical_x: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] value_at_point: Option<f64>,
) -> PyResult<GradientHessianArrays<'py>> {
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let relative_step = default_control(relative_step, DEFAULT_HESSIAN_STEP, "relative_step")?;
    let typical_x = default_control(typical_x, 1.0, "typical_x")?;
    let errors = RefCell::new(None);
    let mut scalar = |point: ArrayView1<'_, f64>| match objective
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<f64>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = differentiation::finite_difference_gradient_and_hessian(
        &mut scalar,
        point.as_array(),
        bounds.as_ref(),
        &relative_step,
        &typical_x,
        value_at_point,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let (gradient, hessian) = result.map_err(native_error)?;
    Ok((gradient.into_pyarray(py), hessian.into_pyarray(py)))
}

/// Approximate native bounded vector derivatives with response rows and variable columns.
///
/// Function receives owned finite points and returns a fixed finite vector,
/// including zero responses. Point lies in bounds. Relative step is positive
/// and finite. Optional value_at_point reuses the known finite center vector.
/// Return a finite response-by-variable Jacobian. Fixed variables contribute
/// zero columns. Every native probe remains inside the box.
#[pyfunction(name = "finite_difference_jacobian", signature = (function, point, bounds=None, *, relative_step=None, typical_x=None, value_at_point=None))]
fn py_jacobian<'py>(
    py: Python<'py>,
    function: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    relative_step: Option<&Bound<'py, PyAny>>,
    typical_x: Option<&Bound<'py, PyAny>>,
    value_at_point: Option<RealArray1>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let relative_step = default_control(relative_step, DEFAULT_GRADIENT_STEP, "relative_step")?;
    let typical_x = default_control(typical_x, 1.0, "typical_x")?;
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
        bounds.as_ref(),
        &relative_step,
        &typical_x,
        value_at_point.as_ref().map(|array| array.as_array()),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Return stable native projected-gradient stationarity for finite matching point and gradient vectors.
///
/// Point lies inside PointBounds or DesignBox. Zero only outward components at exact active faces.
/// Return the infinity norm of the remaining components, retaining full interior gradient units.
/// A narrow interval or rounded coordinate displacement cannot create stationarity.
#[pyfunction(name = "projected_gradient_norm")]
fn py_projected_norm(
    point: RealArray1,
    gradient: RealArray1,
    bounds: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let bounds = super::extract_point_bounds(bounds)?;
    differentiation::projected_gradient_norm(point.as_array(), gradient.as_array(), &bounds)
        .map_err(native_error)
}

/// Update a native finite symmetric inverse Hessian when positive secant curvature passes its guards.
///
/// Supply a square inverse_hessian and matching finite nonempty displacement and
/// gradient-change vectors. Curvature tolerance is finite and nonnegative. Return an owned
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

/// Update a native inverse BFGS matrix and explain the decision in a record.
///
/// Inputs follow bfgs_inverse_update: a finite symmetric square inverse_hessian H, finite step s and
/// gradient_change y of the same nonzero length, and a finite nonnegative curvature_tolerance t.
/// include_terms=True also stores the three n-by-n terms of H + second_term - third_term when the
/// update arithmetic ran. Return the next matrix (an unchanged copy when skipped) and a record with
/// applied, skip_reason (None, "no-change", "curvature", or "nonfinite", checked in that order),
/// curvature s^T y, curvature_threshold t*|s||y|, first_term, second_term, and third_term.
/// The matrix and applied flag equal those of bfgs_inverse_update bit for bit. An absent term is
/// None, which means unavailable, not zero. Invalid input raises ValueError before arithmetic.
#[pyfunction(name = "bfgs_inverse_update_with_record", signature = (inverse_hessian, step, gradient_change, *, curvature_tolerance=1e-12, include_terms=false))]
fn py_inverse_update_with_record<'py>(
    py: Python<'py>,
    inverse_hessian: RealArray2,
    step: RealArray1,
    gradient_change: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] curvature_tolerance: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] include_terms: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>)> {
    let (matrix, record) = differentiation::bfgs_inverse_update_with_record(
        &inverse_hessian.0,
        step.as_array(),
        gradient_change.as_array(),
        curvature_tolerance,
        include_terms,
    )
    .map_err(native_error)?;
    let item = PyDict::new(py);
    item.set_item("applied", record.applied)?;
    item.set_item(
        "skip_reason",
        record
            .skip_reason
            .map(differentiation::BfgsSkipReason::as_str),
    )?;
    item.set_item("curvature", record.curvature)?;
    item.set_item("curvature_threshold", record.curvature_threshold)?;
    for (name, term) in [
        ("first_term", record.first_term),
        ("second_term", record.second_term),
        ("third_term", record.third_term),
    ] {
        item.set_item(name, term.map(|term| term.into_pyarray(py)))?;
    }
    Ok((matrix.into_pyarray(py), item))
}

/// Decide whether two successive objective values differ by at most a combined tolerance.
///
/// Return True when |current_value - previous_value| <= absolute_tolerance + relative_tolerance *
/// max(|current_value|, |previous_value|). Either value NaN or infinite returns False; two zeros pass.
/// The tolerances are finite and nonnegative, else ValueError. The default absolute_tolerance 1e-6
/// is the native objective_tolerance of the local methods; relative_tolerance=0 keeps the plain absolute
/// test bit for bit. The relative branch divides by max(|current_value|, |previous_value|), so it cannot
/// overflow near the float64 limit. A small change shows stagnation, not stationarity.
#[pyfunction(name = "objective_change_within_tolerance", signature = (previous_value, current_value, *, absolute_tolerance=LocalOptions::default().objective_tolerance, relative_tolerance=0.0), text_signature = "(previous_value, current_value, *, absolute_tolerance=1e-06, relative_tolerance=0.0)")]
fn py_objective_change_within_tolerance(
    #[pyo3(from_py_with = super::scalars::checked_extract)] previous_value: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] current_value: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] absolute_tolerance: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] relative_tolerance: f64,
) -> PyResult<bool> {
    gradient_methods::objective_change_within_tolerance(
        previous_value,
        current_value,
        absolute_tolerance,
        relative_tolerance,
    )
    .map_err(native_error)
}

/// Apply a native Powell-damped direct BFGS Hessian update.
///
/// Return an owned finite matrix and a record with skipped,damping,curvature,model_curvature.
/// A zero step or nonpositive model curvature skips the update. Nonfinite update arithmetic raises FloatingPointError.
#[pyfunction(name = "damped_bfgs_hessian_update")]
fn py_damped_update<'py>(
    py: Python<'py>,
    hessian: RealArray2,
    step: RealArray1,
    gradient_change: RealArray1,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>)> {
    let (matrix, record) = differentiation::damped_bfgs_hessian_update(
        &hessian.0,
        step.as_array(),
        gradient_change.as_array(),
    )
    .map_err(|error| match error {
        DesignOptError::Numerical(message) => PyFloatingPointError::new_err(message),
        other => native_error(other),
    })?;
    let item = PyDict::new(py);
    item.set_item("skipped", record.skipped)?;
    item.set_item("damping", record.damping)?;
    item.set_item("curvature", record.curvature)?;
    item.set_item("model_curvature", record.model_curvature)?;
    Ok((matrix.into_pyarray(py), item))
}

/// Classify a finite step using ten float64 spacings per reference coordinate.
///
/// Reference is one design vector or rows of designs. Return decision,norm,and one tolerance per coordinate.
/// Empty reference rows use the spacing at zero. A large coordinate cannot hide motion in another coordinate.
#[pyfunction(name = "is_negligible_step")]
fn py_negligible_step<'py>(
    py: Python<'py>,
    step: RealArray1,
    reference: RealArrayDyn,
) -> PyResult<(bool, f64, Bound<'py, PyArray1<f64>>)> {
    let array = reference.0;
    let rows = if array.is_empty() {
        Array2::zeros((0, step.0.len()))
    } else if array.ndim() == 1 && array.len() == step.0.len() {
        Array2::from_shape_vec((1, step.0.len()), array.iter().copied().collect())
            .expect("checked vector width")
    } else {
        array.into_dimensionality::<Ix2>().map_err(|_| {
            PyValueError::new_err("reference must be a design vector or rows of designs")
        })?
    };
    let (negligible, norm, tolerance) =
        differentiation::is_negligible_step(step.as_array(), rows.view()).map_err(native_error)?;
    Ok((negligible, norm, tolerance.into_pyarray(py)))
}

/// Return the guarded native Fletcher-Reeves coefficient from matching finite nonempty gradients.
///
/// Divide squared current-gradient norm by squared previous-gradient norm.
/// Use scaled norms without an epsilon floor. Return zero for a nonfinite ratio.
/// Exact line searches on a quadratic make the resulting successive directions
/// conjugate. Other nonlinear paths do not carry that guarantee.
#[pyfunction(name = "fletcher_reeves_coefficient")]
fn py_fletcher_reeves(current: RealArray1, previous: RealArray1) -> PyResult<f64> {
    gradient_methods::fletcher_reeves_coefficient(current.as_array(), previous.as_array())
        .map_err(native_error)
}

/// Read optional general stencil offsets of a numerical derivative.
///
/// Input: None, which keeps the nominal stencil, or a real vector. The native option validation requires
/// distinct finite integers (at least two for a first derivative, three for a Hessian) before any callback.
pub(super) fn relative_points(value: &Bound<'_, PyAny>) -> PyResult<Option<ndarray::Array1<f64>>> {
    if value.is_none() {
        Ok(None)
    } else {
        Ok(Some(value.extract::<super::RealArray1>()?.0))
    }
}

/// Register complete public native bounded derivative and curvature utilities.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(py_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(py_gradient_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(py_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(py_projected_norm, module)?)?;
    module.add_function(wrap_pyfunction!(py_inverse_update, module)?)?;
    module.add_function(wrap_pyfunction!(py_inverse_update_with_record, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_objective_change_within_tolerance,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(py_damped_update, module)?)?;
    module.add_function(wrap_pyfunction!(py_negligible_step, module)?)?;
    module.add_function(wrap_pyfunction!(py_fletcher_reeves, module)?)?;
    Ok(())
}
