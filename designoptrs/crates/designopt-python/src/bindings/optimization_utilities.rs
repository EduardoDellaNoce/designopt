//! Bounded finite differences, stationarity checks, and quasi-Newton update utilities.

use super::{RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_core::DesignOptError;
use designopt_point::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DEFAULT_HESSIAN_STEP, HessianDifferences,
};
use designopt_point::gradient_methods::LocalOptions;
use designopt_point::{differentiation, gradient_methods};
use ndarray::{Array1, Array2, ArrayView1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyFloatingPointError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Read a coordinate control: a positive real scalar or one value per coordinate.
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

/// Return a coordinate control as a Python float or a NumPy vector.
pub(super) fn control_to_python<'py>(
    py: Python<'py>,
    control: &CoordinateControl,
) -> PyResult<Bound<'py, PyAny>> {
    match control {
        CoordinateControl::Scalar(value) => Ok(value.into_pyobject(py)?.into_any()),
        CoordinateControl::PerCoordinate(values) => Ok(values.clone().into_pyarray(py).into_any()),
    }
}

/// Read an optional coordinate control; None gives the scalar `default`.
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

/// Return the gradient of a scalar `objective` at a finite point by three-point finite differences.
///
/// `objective(point)` receives a copy of a point and returns a finite real value. `bounds` is an optional
/// PointBounds or DesignBox that holds the point; every probe stays inside it, and a fixed coordinate has a
/// zero derivative. `relative_step` (default `cbrt(machine epsilon)`, about 6.06e-6) and `typical_x`
/// (default 1.0) are positive scalars or one value per coordinate. `value_at_point` is the known finite
/// objective value at the point, so that it is not evaluated again. A smaller step reduces the truncation
/// error but amplifies rounding error and noise. The three probes of each coordinate must keep their
/// nominal offsets.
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

/// Return the symmetric Hessian of a scalar `objective` by tensor-product three-point finite differences.
///
/// The inputs are as for `finite_difference_gradient`. A fixed coordinate gives a zero row and column. The
/// mixed derivatives reuse the center and axial values. The work grows with the square of the number of free
/// coordinates. The estimate assumes a smooth objective near the point.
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

/// The gradient vector and the square Hessian matrix of combined finite differences.
type GradientHessianArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Return `(gradient, hessian)` of a scalar `objective` from the same probes.
///
/// The inputs and the Hessian are as for `finite_difference_hessian`.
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

/// Return the response-by-variable Jacobian of a vector `function` by finite differences.
///
/// `function(point)` receives a copy of a point and returns a finite vector of fixed length (it can be
/// empty). The other inputs are as for `finite_difference_gradient`; `value_at_point` is then the known
/// vector at the point. A fixed coordinate gives a zero column, and every probe stays inside the bounds.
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

/// Return the infinity norm of the projected gradient at a point inside `bounds` (a PointBounds or DesignBox).
///
/// The projection sets to zero only the components whose negative gradient direction points out of the box at
/// a face where the point lies exactly. The other components keep their full value, so a narrow interval or a
/// rounded coordinate cannot create a false stationarity.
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

/// Return `(matrix, applied)`: the BFGS update of a symmetric inverse Hessian.
///
/// BFGS is the Broyden-Fletcher-Goldfarb-Shanno quasi-Newton update. `inverse_hessian` is square and
/// finite; `step` and `gradient_change` are finite, nonempty, and of matching length; `curvature_tolerance` is
/// finite and nonnegative. The update satisfies `H_new @ gradient_change == step` in exact arithmetic, and
/// positive curvature keeps the matrix positive definite. A skipped update returns an unchanged copy and
/// False. Invalid input raises `ValueError`.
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

/// Parse the arithmetic choice for the solver or a direct update.
pub(super) fn inverse_update_form(
    name: &str,
    field: &str,
) -> PyResult<differentiation::InverseUpdateForm> {
    use differentiation::InverseUpdateForm;
    InverseUpdateForm::from_name(name).ok_or_else(|| {
        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
            field,
            name,
            &InverseUpdateForm::ALL.map(InverseUpdateForm::as_str),
        ))
    })
}

/// Update a symmetric positive definite inverse Hessian with Davidon-Fletcher-Powell (DFP).
///
/// Pass a square matrix H, step s and gradient change y of matching dimension. The update
/// needs `s @ y > curvature_tolerance * norm(s) * norm(y)` and positive `y @ H @ y`.
/// Returns (matrix, True) or an unchanged copy and False on a failed guard or nonfinite result.
/// The "product" form uses two matrix products. Tradeoff: "rank-two" reduces cubic work to
/// quadratic work but rounding can destroy positive definiteness.
/// Invalid sizes, form or negative or nonfinite tolerance raise ValueError.
#[pyfunction(signature = (inverse_hessian, step, gradient_change, *, curvature_tolerance=1e-12, form="product"))]
fn dfp_inverse_update<'py>(
    py: Python<'py>,
    inverse_hessian: RealArray2,
    step: RealArray1,
    gradient_change: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] curvature_tolerance: f64,
    form: &str,
) -> PyResult<(Bound<'py, PyArray2<f64>>, bool)> {
    let (matrix, applied) = differentiation::dfp_inverse_update(
        &inverse_hessian.0,
        step.as_array(),
        gradient_change.as_array(),
        curvature_tolerance,
        inverse_update_form(form, "form")?,
    )
    .map_err(native_error)?;
    Ok((matrix.into_pyarray(py), applied))
}

/// Return the BFGS inverse update of `bfgs_inverse_update` and a record that explains the decision.
///
/// The inputs are those of `bfgs_inverse_update`: the inverse Hessian `H`, the step `s`, the gradient change
/// `y`, and the curvature tolerance `t`. Returns `(matrix, record)`. The matrix and `applied` equal those of
/// `bfgs_inverse_update`; a skipped update returns an unchanged copy. The record holds:
///
/// - `applied` (bool) and `skip_reason`: None, "no-change", "curvature", or "nonfinite". Checks run in this
///   order: no change, nonfinite curvature, curvature threshold, nonfinite update arithmetic.
/// - `curvature` (`s^T y`) and `curvature_threshold` (`t * |s| * |y|`).
/// - `first_term`, `second_term`, and `third_term`: the n-by-n terms of `H + second_term - third_term`. They
///   are stored only with `include_terms=True` and when the update arithmetic ran; otherwise they are None,
///   which means unavailable, not zero.
///
/// Invalid input raises `ValueError` before any arithmetic.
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
/// Return True when `|current_value - previous_value| <= absolute_tolerance + relative_tolerance *
/// max(|current_value|, |previous_value|)`. Either value NaN or infinite returns False; two zeros pass. The
/// tolerances are finite and nonnegative; otherwise `ValueError` is raised. The default `absolute_tolerance`
/// is the `objective_tolerance` default of the local methods. The test does not overflow near the float64
/// limit. A small change shows stagnation, not stationarity.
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

/// Return `(matrix, record)`: the Powell-damped BFGS update of a Hessian (not its inverse).
///
/// The record holds `skipped`, `damping`, `curvature`, and `model_curvature`. A zero step or a nonpositive
/// model curvature skips the update. A nonfinite update raises `FloatingPointError`.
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

/// Return `(negligible, norm, tolerance)`: whether a finite step is negligible in every coordinate.
///
/// A step is negligible when each of its coordinates is at most ten float64 spacings of the reference.
/// `reference` is one design vector or rows of designs; the tolerance of a coordinate uses its largest
/// reference magnitude. `norm` is the Euclidean norm of the step. An empty reference uses the spacing at zero.
/// Each coordinate has its own tolerance, so a large coordinate cannot hide a motion in another one.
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

/// Return the Fletcher-Reeves coefficient `(norm(g) / norm(p))^2`.
///
/// Use projected gradients `g` (current) and `p` (previous).
/// The direction is unused by this formula. A zero denominator or nonfinite result gives zero.
/// Raises `ValueError` if the vectors used differ in length.
#[pyfunction]
fn fletcher_reeves_coefficient(
    current_gradient: RealArray1,
    previous_gradient: RealArray1,
    previous_direction: RealArray1,
) -> PyResult<f64> {
    gradient_methods::fletcher_reeves_coefficient(
        current_gradient.as_array(),
        previous_gradient.as_array(),
        previous_direction.as_array(),
    )
    .map_err(native_error)
}

/// Return the Polak-Ribiere-Plus coefficient `max(0, (g @ y) / (p @ p))`.
///
/// Use projected gradients `g` (current) and `p` (previous), with `y = g - p`.
/// The direction is unused by this formula. A zero denominator or nonfinite result gives zero.
/// Raises `ValueError` if the vectors used differ in length.
#[pyfunction]
fn polak_ribiere_plus_coefficient(
    current_gradient: RealArray1,
    previous_gradient: RealArray1,
    previous_direction: RealArray1,
) -> PyResult<f64> {
    gradient_methods::polak_ribiere_plus_coefficient(
        current_gradient.as_array(),
        previous_gradient.as_array(),
        previous_direction.as_array(),
    )
    .map_err(native_error)
}

/// Return the Hestenes-Stiefel coefficient `(g @ y) / (d @ y)`.
///
/// Use projected gradients `g` (current) and `p` (previous), with `y = g - p`.
/// Use the previous unnormalized direction `d`. A zero denominator or nonfinite result gives zero.
/// Raises `ValueError` if the vectors used differ in length.
#[pyfunction]
fn hestenes_stiefel_coefficient(
    current_gradient: RealArray1,
    previous_gradient: RealArray1,
    previous_direction: RealArray1,
) -> PyResult<f64> {
    gradient_methods::hestenes_stiefel_coefficient(
        current_gradient.as_array(),
        previous_gradient.as_array(),
        previous_direction.as_array(),
    )
    .map_err(native_error)
}

/// Return the Dai-Yuan coefficient `(g @ g) / (d @ y)`.
///
/// Use projected gradients `g` (current) and `p` (previous), with `y = g - p`.
/// Use the previous unnormalized direction `d`. A zero denominator or nonfinite result gives zero.
/// Raises `ValueError` if the vectors used differ in length.
#[pyfunction]
fn dai_yuan_coefficient(
    current_gradient: RealArray1,
    previous_gradient: RealArray1,
    previous_direction: RealArray1,
) -> PyResult<f64> {
    gradient_methods::dai_yuan_coefficient(
        current_gradient.as_array(),
        previous_gradient.as_array(),
        previous_direction.as_array(),
    )
    .map_err(native_error)
}

/// Return the Hager-Zhang coefficient `(y - 2*d*(y @ y)/(d @ y)) @ g / (d @ y)`.
///
/// Use projected gradients `g` (current) and `p` (previous), with `y = g - p`.
/// Use the previous unnormalized direction `d`. A zero denominator or nonfinite result gives zero.
/// Raises `ValueError` if the vectors used differ in length.
#[pyfunction]
fn hager_zhang_coefficient(
    current_gradient: RealArray1,
    previous_gradient: RealArray1,
    previous_direction: RealArray1,
) -> PyResult<f64> {
    gradient_methods::hager_zhang_coefficient(
        current_gradient.as_array(),
        previous_gradient.as_array(),
        previous_direction.as_array(),
    )
    .map_err(native_error)
}

/// Read optional stencil offsets of a numerical derivative.
///
/// None keeps the nominal stencil. A real vector must hold distinct finite integers (at least two for a first
/// derivative, three for a Hessian); the option check runs before any callback.
pub(super) fn relative_points(value: &Bound<'_, PyAny>) -> PyResult<Option<ndarray::Array1<f64>>> {
    if value.is_none() {
        Ok(None)
    } else {
        Ok(Some(value.extract::<super::RealArray1>()?.0))
    }
}

/// Read the `hessian_differences` name of a Newton-type solver.
///
/// Raises `ValueError` that lists `objective-four-probe`, `objective-two-probe`, and
/// `gradient-differences` for an unknown name.
pub(super) fn hessian_differences(value: &Bound<'_, PyAny>) -> PyResult<HessianDifferences> {
    let name: String = value.extract()?;
    HessianDifferences::from_name(&name).ok_or_else(|| {
        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
            "hessian_differences",
            &name,
            &HessianDifferences::ALL.map(HessianDifferences::as_str),
        ))
    })
}

/// Register the finite-difference and quasi-Newton utility bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(py_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(py_gradient_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(py_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(py_projected_norm, module)?)?;
    module.add_function(wrap_pyfunction!(py_inverse_update, module)?)?;
    module.add_function(wrap_pyfunction!(py_inverse_update_with_record, module)?)?;
    module.add_function(wrap_pyfunction!(dfp_inverse_update, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_objective_change_within_tolerance,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(py_damped_update, module)?)?;
    module.add_function(wrap_pyfunction!(py_negligible_step, module)?)?;
    module.add_function(wrap_pyfunction!(fletcher_reeves_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(polak_ribiere_plus_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(hestenes_stiefel_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(dai_yuan_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(hager_zhang_coefficient, module)?)?;
    Ok(())
}
