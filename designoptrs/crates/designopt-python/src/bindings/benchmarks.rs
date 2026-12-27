//! Expose reference problems as native solver callbacks and return one problem per result.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constrained::PyConstraintResiduals;
use super::point_bounds::PyPointBounds;
use super::programming::PyQuadraticProgram;
use super::{RealArray1, RealArrayDyn, native_error};
use designopt_point::benchmarks::{self, ReferenceMinimum, ResidualBenchmark, ScalarBenchmark};
use ndarray::{Array2, Axis, Ix1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// A scalar test problem for point solvers.
///
/// The start is inside the bounds but may violate constraints. Both callbacks
/// take one finite vector of the starting width. Invalid inputs raise ValueError.
#[pyclass(name = "ScalarBenchmark", frozen, module = "designoptrs")]
struct PyScalarBenchmark(ScalarBenchmark);

#[pymethods]
impl PyScalarBenchmark {
    /// Problem name.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// Starting point as a new vector.
    #[getter]
    fn initial_design<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.initial_design.clone().into_pyarray(py)
    }

    /// Variable intervals, with outward infinities for unbounded variables.
    #[getter]
    fn bounds(&self) -> PyPointBounds {
        PyPointBounds {
            inner: self.0.bounds.clone(),
        }
    }

    /// Zero-based indices of the integer variables.
    #[getter]
    fn integer_variables(&self) -> Vec<usize> {
        self.0.integer_variables.clone()
    }

    /// Affine matrices and right sides. Missing families have zero rows.
    #[getter]
    fn linear_constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        super::point_records::record(py, &self.0.linear_constraints, &[])
    }

    /// Return the scalar cost at one point.
    fn objective(&self, point: RealArray1) -> PyResult<f64> {
        self.0.objective(point.as_array()).map_err(native_error)
    }

    /// Return ConstraintResiduals at one point. Linear rows precede nonlinear rows.
    fn evaluate_constraints(&self, point: RealArray1) -> PyResult<PyConstraintResiduals> {
        Ok(PyConstraintResiduals {
            inner: self
                .0
                .evaluate_constraints(point.as_array())
                .map_err(native_error)?,
        })
    }
}

/// A residual problem with a single-point callback for optimize_least_squares.
///
/// Both callbacks take one finite vector of the starting width. A wrong width
/// raises ValueError. Singular and overflowing formulas raise a numerical error.
#[pyclass(name = "ResidualBenchmark", frozen, module = "designoptrs")]
struct PyResidualBenchmark(ResidualBenchmark);

#[pymethods]
impl PyResidualBenchmark {
    /// Problem name.
    #[getter]
    fn name(&self) -> &str {
        self.0.name
    }

    /// Starting point as a new vector.
    #[getter]
    fn initial_design<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.initial_design.clone().into_pyarray(py)
    }

    /// Return the residual vector at one point.
    fn residual<'py>(
        &self,
        py: Python<'py>,
        point: RealArray1,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .0
            .residual(point.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Return half the squared residual norm at one point.
    fn objective(&self, point: RealArray1) -> PyResult<f64> {
        self.0.objective(point.as_array()).map_err(native_error)
    }
}

fn reference<'py, T, P: IntoPyObject<'py>>(
    py: Python<'py>,
    case: ReferenceMinimum<T>,
    wrap: impl FnOnce(T) -> P,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("problem", wrap(case.problem))?;
    output.set_item("design", case.design.into_pyarray(py))?;
    output.set_item("value", case.value)?;
    output.set_item(
        "active_set",
        PyTuple::new(py, case.active_set.iter().copied())?,
    )?;
    Ok(output)
}

/// Return a reference minimum for Moré-Garbow-Hillstrom problem 1 to 35.
///
/// The problem holds a starting point and residual callback. The reference
/// value is half the published sum of squares. Compare nonzero fit costs to
/// relative tolerance 1e-5. An unknown number raises ValueError.
#[pyfunction]
fn more_garbow_hillstrom(
    py: Python<'_>,
    #[pyo3(from_py_with=super::scalars::checked_extract)] number: usize,
) -> PyResult<Bound<'_, PyDict>> {
    reference(
        py,
        benchmarks::more_garbow_hillstrom(number).map_err(native_error)?,
        PyResidualBenchmark,
    )
}

/// Return a constrained problem, reference design, value and active set.
///
/// Supported numbers are 1, 3 to 10, 12, 14, 15, 18, 22, 24, 26, 28 to 30 and 37.
/// Any other number raises ValueError.
#[pyfunction]
fn hock_schittkowski(
    py: Python<'_>,
    #[pyo3(from_py_with=super::scalars::checked_extract)] number: usize,
) -> PyResult<Bound<'_, PyDict>> {
    reference(
        py,
        benchmarks::hock_schittkowski(number).map_err(native_error)?,
        PyScalarBenchmark,
    )
}

/// Return a quadratic program and its reference minimum, including the objective offset.
///
/// Select HS21, HS35 or HS51. Any other name raises ValueError.
#[pyfunction]
fn maros_meszaros<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    reference(
        py,
        benchmarks::maros_meszaros(name).map_err(native_error)?,
        |inner| PyQuadraticProgram { inner },
    )
}

/// Return a linear capacity problem and its minimum over three integer choices.
#[pyfunction]
fn mixed_integer_linear(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    reference(
        py,
        benchmarks::mixed_integer_linear().map_err(native_error)?,
        PyScalarBenchmark,
    )
}

/// Return a quarter disk problem and its minimum over three integer choices.
#[pyfunction]
fn mixed_integer_nonlinear(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    reference(
        py,
        benchmarks::mixed_integer_nonlinear().map_err(native_error)?,
        PyScalarBenchmark,
    )
}

/// Return a three-point enclosing disk problem and its minimum radius.
#[pyfunction]
fn minimum_enclosing_ball(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    reference(
        py,
        benchmarks::minimum_enclosing_ball().map_err(native_error)?,
        PyScalarBenchmark,
    )
}

/// Return the five-cycle semidefinite problem and its negative theta minimum.
///
/// Coordinates hold the upper triangle in row order, including the diagonal.
#[pyfunction]
fn lovasz_theta_cycle(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    reference(
        py,
        benchmarks::lovasz_theta_cycle().map_err(native_error)?,
        PyScalarBenchmark,
    )
}

fn rows(points: RealArrayDyn) -> PyResult<Array2<f64>> {
    match points.0.ndim() {
        1 => Ok(points
            .0
            .into_dimensionality::<Ix1>()
            .expect("checked dimension")
            .insert_axis(Axis(0))),
        2 => Ok(points
            .0
            .into_dimensionality::<Ix2>()
            .expect("checked dimension")),
        _ => Err(PyValueError::new_err("expected a design vector or matrix")),
    }
}

/// Return two objectives per row for Zitzler-Deb-Thiele problem 1 to 6.
///
/// Supply at least two variables in [0, 1]. ZDT4 allows [-5, 5] after the
/// first variable. ZDT5 takes 80 bits. Invalid inputs raise ValueError.
#[pyfunction(signature=(points,*,number=1))]
fn zdt(
    py: Python<'_>,
    points: RealArrayDyn,
    #[pyo3(from_py_with=super::scalars::checked_extract)] number: usize,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    Ok(benchmarks::zdt(rows(points)?.view(), number)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Return objectives for each design of Deb-Thiele-Laumanns-Zitzler problem 1 to 7.
///
/// Each row needs at least as many variables in [0, 1] as objectives.
/// Fewer than two objectives or invalid rows raise ValueError.
#[pyfunction(signature=(points,*,number=2,objectives=3))]
fn dtlz(
    py: Python<'_>,
    points: RealArrayDyn,
    #[pyo3(from_py_with=super::scalars::checked_extract)] number: usize,
    #[pyo3(from_py_with=super::scalars::checked_extract)] objectives: usize,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    Ok(benchmarks::dtlz(rows(points)?.view(), number, objectives)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Return objectives for each design of Walking Fish Group problem 4 or 5.
///
/// Coordinate i lies in [0, 2i] counting from one. The position variable count
/// is a positive multiple of objectives minus one below the design width.
/// None selects one such group. Invalid inputs raise ValueError.
#[pyfunction(signature=(points,*,number=4,objectives=3,position_variables=None))]
fn wfg(
    py: Python<'_>,
    points: RealArrayDyn,
    #[pyo3(from_py_with=super::scalars::checked_extract)] number: usize,
    #[pyo3(from_py_with=super::scalars::checked_extract)] objectives: usize,
    #[pyo3(from_py_with=super::scalars::checked_extract)] position_variables: Option<usize>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    Ok(
        benchmarks::wfg(rows(points)?.view(), number, objectives, position_variables)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Map position rows to ZDT1-6, DTLZ1-7, WFG4 or WFG5 reference objectives.
///
/// Use one fewer coordinate in [0, 1] than objectives. ZDT5 takes one integer
/// bit count in [0, 30]. DTLZ5 and DTLZ6 give the zero-cost curve only.
/// Unknown names, invalid positions and gaps in disconnected fronts raise ValueError.
#[pyfunction]
fn pareto_reference_front<'py>(
    py: Python<'py>,
    name: &str,
    parameters: RealArrayDyn,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(
        benchmarks::pareto_reference_front(name, rows(parameters)?.view())
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Register the native problem handles and benchmark functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScalarBenchmark>()?;
    module.add_class::<PyResidualBenchmark>()?;
    module.add_function(wrap_pyfunction!(more_garbow_hillstrom, module)?)?;
    module.add_function(wrap_pyfunction!(hock_schittkowski, module)?)?;
    module.add_function(wrap_pyfunction!(maros_meszaros, module)?)?;
    module.add_function(wrap_pyfunction!(mixed_integer_linear, module)?)?;
    module.add_function(wrap_pyfunction!(mixed_integer_nonlinear, module)?)?;
    module.add_function(wrap_pyfunction!(minimum_enclosing_ball, module)?)?;
    module.add_function(wrap_pyfunction!(lovasz_theta_cycle, module)?)?;
    module.add_function(wrap_pyfunction!(zdt, module)?)?;
    module.add_function(wrap_pyfunction!(dtlz, module)?)?;
    module.add_function(wrap_pyfunction!(wfg, module)?)?;
    module.add_function(wrap_pyfunction!(pareto_reference_front, module)?)?;
    Ok(())
}
