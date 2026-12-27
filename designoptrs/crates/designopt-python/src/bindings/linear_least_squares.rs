//! Bind the active-set linear least-squares fits and their coefficient model.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::scalars::checked_extract;
use super::{
    PyPointBounds, RealArray1, RealArray2, RealArrayDyn, extract_point_bounds, native_error,
    point_records,
};
use designopt_point::linear_least_squares::{
    self, LinearLeastSquares, LinearLeastSquaresIteration, LinearLeastSquaresOptions,
    LinearLeastSquaresProgressCallback,
};
use ndarray::{Axis, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Dense linear residuals with one interval per variable.
///
/// Supply a finite nonempty matrix, one finite target per row in rhs and
/// PointBounds or DesignBox bounds with one interval per column.
#[pyclass(name = "LinearLeastSquares", frozen, module = "designoptrs")]
struct PyLinearLeastSquares {
    inner: LinearLeastSquares,
}

#[pymethods]
impl PyLinearLeastSquares {
    /// Copy and validate the coefficients and bounds.
    #[new]
    fn new(matrix: RealArray2, rhs: RealArray1, bounds: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: LinearLeastSquares::new(matrix.0, rhs.0, extract_point_bounds(bounds)?)
                .map_err(native_error)?,
        })
    }

    /// Copy the coefficient matrix with one column per variable.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.matrix().clone().into_pyarray(py)
    }

    /// Copy the target vector with one entry per matrix row.
    #[getter]
    fn rhs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.rhs().clone().into_pyarray(py)
    }

    /// Return the closed intervals as PointBounds.
    #[getter]
    fn bounds(&self) -> PyPointBounds {
        PyPointBounds {
            inner: self.inner.bounds().clone(),
        }
    }

    /// Return half the squared residual norm per finite design row. A vector gives one row.
    fn objective<'py>(
        &self,
        py: Python<'py>,
        points: RealArrayDyn,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let points = if points.0.ndim() == 1 {
            points.0.insert_axis(Axis(0))
        } else {
            points.0
        };
        let rows = points.into_dimensionality::<Ix2>().map_err(|_| {
            PyValueError::new_err("points must be a design vector or a matrix of design rows")
        })?;
        Ok(self
            .inner
            .objective(rows.view())
            .map_err(native_error)?
            .into_pyarray(py))
    }
}

/// Keep native defaults for omitted keys. Reject a misspelling before any callback.
fn settings(options: Option<&Bound<'_, PyDict>>) -> PyResult<LinearLeastSquaresOptions> {
    let mut settings = LinearLeastSquaresOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => settings.max_iterations = checked_extract(&value)?,
                "tolerance" => settings.tolerance = checked_extract(&value)?,
                "history_stride" => settings.history_stride = checked_extract(&value)?,
                "history_limit" => settings.history_limit = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown LinearLeastSquaresOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Copy the observations and preserve callback exceptions across the native loop.
fn solve<'py>(
    py: Python<'py>,
    matrix: RealArray2,
    rhs: RealArray1,
    bounds: Option<(RealArray1, RealArray1)>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = settings(options)?;
    if progress.is_some_and(|callback| !callback.is_callable()) {
        return Err(PyTypeError::new_err("progress must be callable"));
    }
    let mut failure = None;
    let mut observe = |step: &LinearLeastSquaresIteration| {
        let response = point_records::record(py, step, &[])
            .and_then(|record| progress.expect("supplied progress").call1((record,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match response {
            Ok(stop) => stop,
            Err(error) => {
                failure = Some(error);
                true
            }
        }
    };
    let observer = progress.map(|_| &mut observe as &mut LinearLeastSquaresProgressCallback<'_>);
    let result = if let Some((lower, upper)) = bounds {
        linear_least_squares::bounded_least_squares(
            matrix.as_array(),
            rhs.as_array(),
            lower.as_array(),
            upper.as_array(),
            &options,
            observer,
        )
    } else {
        linear_least_squares::nonnegative_least_squares(
            matrix.as_array(),
            rhs.as_array(),
            &options,
            observer,
        )
    };
    if let Some(error) = failure {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let fields = point_records::record(py, &result, &["model"])?;
    fields.set_item(
        "model",
        PyLinearLeastSquares {
            inner: result.model,
        },
    )?;
    Ok(fields)
}

/// Fit A @ x to b with nonnegative variables by the Lawson-Hanson method.
///
/// Supply a finite nonempty matrix A and a finite vector b with one entry per row.
/// The options dictionary sets max_iterations (1000), tolerance (1e-10 in gradient
/// units), history_stride (1) and history_limit (None). A zero limit drops history.
/// All counts must be nonnegative and the stride positive. The tolerance must be
/// finite and nonnegative. True from progress(step) stops after any completed step.
///
/// Return a dictionary with the model, fit, residuals, counts and history.
/// The Karush-Kuhn-Tucker (KKT) check reports the largest gradient violation
/// in kkt_violation, or None when evidence is unavailable. A passing check
/// sets kkt_satisfied even when progress overrides optimal status with stopped.
#[pyfunction(signature = (A, b, *, options=None, progress=None))]
#[allow(
    non_snake_case,
    reason = "A is the public matrix keyword in DesignOptPy."
)]
fn nonnegative_least_squares<'py>(
    py: Python<'py>,
    A: RealArray2,
    b: RealArray1,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    solve(py, A, b, None, options, progress)
}

/// Fit A @ x to b between lower and upper by the Stark-Parker method.
///
/// Supply one lower and upper bound per column. Equal bounds fix a variable.
/// Lower bounds allow -inf and upper bounds allow +inf. The remaining arguments,
/// options, progress callback and result follow nonnegative_least_squares.
#[pyfunction(signature = (A, b, lower, upper, *, options=None, progress=None))]
#[allow(
    non_snake_case,
    reason = "A is the public matrix keyword in DesignOptPy."
)]
fn bounded_least_squares<'py>(
    py: Python<'py>,
    A: RealArray2,
    b: RealArray1,
    lower: RealArray1,
    upper: RealArray1,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    solve(py, A, b, Some((lower, upper)), options, progress)
}

/// Register both solvers and the model returned with each fit.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearLeastSquares>()?;
    module.add_function(wrap_pyfunction!(nonnegative_least_squares, module)?)?;
    module.add_function(wrap_pyfunction!(bounded_least_squares, module)?)?;
    Ok(())
}
