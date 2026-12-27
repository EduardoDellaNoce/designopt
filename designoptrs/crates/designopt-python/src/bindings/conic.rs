//! Bind the conic coefficient model, its ordered cone blocks and the homogeneous solver.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error, point_records};
use designopt_point::conic_interior_point::{
    ConicInteriorPointOptions, solve_conic_program_with_progress,
};
use designopt_point::conic_program::{
    Cone, ConicProgram, NonnegativeCone, PositiveSemidefiniteCone, SecondOrderCone,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyTuple};

/// Keep integer controls separate from Boolean values and zero-dimensional arrays.
fn count(value: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>()
        || (!value.is_instance_of::<PyInt>()
            && !value.is_instance(&PyModule::import(value.py(), "numpy")?.getattr("integer")?)?)
    {
        return Err(PyTypeError::new_err(format!("{name} must be an integer.")));
    }
    checked_extract(value).map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(value.py()) {
            PyValueError::new_err(format!(
                "{name} is outside the supported nonnegative range."
            ))
        } else {
            error
        }
    })
}

/// Require each slack entry to be nonnegative. The dimension must be positive.
#[pyclass(name = "NonnegativeCone", frozen, eq, module = "designoptrs")]
#[derive(PartialEq)]
struct PyNonnegativeCone {
    inner: NonnegativeCone,
}

#[pymethods]
impl PyNonnegativeCone {
    #[new]
    fn new(dimension: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: NonnegativeCone::new(count(dimension, "dimension")?).map_err(native_error)?,
        })
    }

    /// Number of slack entries.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
}

/// Require the first slack entry to equal or exceed the Euclidean norm of the others.
///
/// The dimension includes the first entry and must be at least two.
#[pyclass(name = "SecondOrderCone", frozen, eq, module = "designoptrs")]
#[derive(PartialEq)]
struct PySecondOrderCone {
    inner: SecondOrderCone,
}

#[pymethods]
impl PySecondOrderCone {
    #[new]
    fn new(dimension: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: SecondOrderCone::new(count(dimension, "dimension")?).map_err(native_error)?,
        })
    }

    /// Number of slack entries.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
}

/// Require the symmetric slack matrix to have only nonnegative eigenvalues.
///
/// The order is the positive number of matrix rows. Use the same packing for
/// the corresponding block of h and every column of G.
#[pyclass(name = "PositiveSemidefiniteCone", frozen, eq, module = "designoptrs")]
#[derive(PartialEq)]
struct PyPositiveSemidefiniteCone {
    inner: PositiveSemidefiniteCone,
}

#[pymethods]
impl PyPositiveSemidefiniteCone {
    #[new]
    fn new(order: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: PositiveSemidefiniteCone::new(count(order, "order")?).map_err(native_error)?,
        })
    }

    /// Number of rows of the symmetric matrix.
    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    /// Number of packed slack entries, order * (order + 1) // 2.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// Pack a finite symmetric matrix of the specified order by upper triangle rows.
    ///
    /// Scaling off-diagonal entries by sqrt(2) preserves the trace inner product.
    /// Unequal triangles and nonfinite packed entries raise ValueError.
    fn pack<'py>(
        &self,
        py: Python<'py>,
        matrix: RealArray2,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .pack(matrix.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Recover the symmetric matrix from a finite vector of length `dimension`.
    fn unpack<'py>(
        &self,
        py: Python<'py>,
        vector: RealArray1,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .unpack(vector.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }
}

/// Copy the typed cone blocks in the original row order.
fn read_cones(cones: &Bound<'_, PyAny>) -> PyResult<Vec<Cone>> {
    if !cones.is_instance_of::<PyTuple>() && !cones.is_instance_of::<PyList>() {
        return Err(PyTypeError::new_err(
            "cones must be a tuple or list of cone blocks in row order.",
        ));
    }
    let mut blocks = Vec::new();
    for entry in cones.try_iter()? {
        let entry = entry?;
        let cone = if let Ok(block) = entry.cast::<PyNonnegativeCone>() {
            block.get().inner.into()
        } else if let Ok(block) = entry.cast::<PySecondOrderCone>() {
            block.get().inner.into()
        } else if let Ok(block) = entry.cast::<PyPositiveSemidefiniteCone>() {
            block.get().inner.into()
        } else {
            return Err(PyTypeError::new_err(
                "cones must contain only NonnegativeCone, SecondOrderCone, or PositiveSemidefiniteCone blocks.",
            ));
        };
        blocks.push(cone);
    }
    Ok(blocks)
}

/// Minimize c @ x with A @ x == b and h - G @ x in a product of cones.
///
/// Supply a nonempty vector c, matrices A and G with one column per variable,
/// and vectors b and h with one entry per corresponding matrix row.
/// All entries must be finite. Use zero rows for an absent constraint family.
/// The list or tuple of cones partitions G and h in row order.
#[pyclass(name = "ConicProgram", frozen, eq, module = "designoptrs")]
#[derive(PartialEq)]
struct PyConicProgram {
    inner: ConicProgram,
}

#[pymethods]
impl PyConicProgram {
    #[new]
    #[allow(
        non_snake_case,
        reason = "A and G are the matrix keywords in DesignOptPy."
    )]
    fn new(
        c: RealArray1,
        A: RealArray2,
        b: RealArray1,
        G: RealArray2,
        h: RealArray1,
        cones: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ConicProgram::new(c.0, A.0, b.0, G.0, h.0, read_cones(cones)?)
                .map_err(native_error)?,
        })
    }

    /// Copy the linear objective coefficients.
    #[getter]
    fn c<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.c().clone().into_pyarray(py)
    }

    /// Copy the equality matrix.
    #[getter(A)]
    fn a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.a().clone().into_pyarray(py)
    }

    /// Copy the equality right-hand sides.
    #[getter]
    fn b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.b().clone().into_pyarray(py)
    }

    /// Copy the cone coefficient matrix.
    #[getter(G)]
    fn g<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.g().clone().into_pyarray(py)
    }

    /// Copy the cone right-hand sides.
    #[getter]
    fn h<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.h().clone().into_pyarray(py)
    }

    /// Return the cone blocks in row order.
    #[getter]
    fn cones<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut blocks = Vec::with_capacity(self.inner.cones().len());
        for &cone in self.inner.cones() {
            let block = match cone {
                Cone::Nonnegative(inner) => Py::new(py, PyNonnegativeCone { inner })?.into_any(),
                Cone::SecondOrder(inner) => Py::new(py, PySecondOrderCone { inner })?.into_any(),
                Cone::PositiveSemidefinite(inner) => {
                    Py::new(py, PyPositiveSemidefiniteCone { inner })?.into_any()
                }
            };
            blocks.push(block);
        }
        PyTuple::new(py, blocks)
    }
}

fn settings(options: Option<&Bound<'_, PyDict>>) -> PyResult<ConicInteriorPointOptions> {
    let mut result = ConicInteriorPointOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => result.max_iterations = count(&value, &name)?,
                "tolerance" => result.tolerance = checked_extract(&value)?,
                "step_fraction" => result.step_fraction = checked_extract(&value)?,
                "history_stride" => result.history_stride = count(&value, &name)?,
                "history_limit" if value.is_none() => result.history_limit = None,
                "history_limit" => result.history_limit = Some(count(&value, &name)?),
                "retain_history" | "print_progress" if !value.is_instance_of::<PyBool>() => {
                    return Err(PyTypeError::new_err(format!("{name} must be a Boolean.")));
                }
                "retain_history" => result.retain_history = checked_extract(&value)?,
                "print_progress" => result.print_progress = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown ConicInteriorPointOptions option {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}

/// Solve a conic program by the homogeneous primal-dual interior-point method.
///
/// The options dictionary accepts the fields of ConicInteriorPointOptions.
/// True from progress(step) requests a stop after a completed pair, even without history.
/// An unknown option or an invalid numerical domain raises ValueError.
///
/// Return a ConicProgrammingResult dictionary. Only a verified primal-dual gap
/// gives success. Unavailable bounds, rays and certificates are None.
#[pyfunction(signature = (program, *, options=None, progress=None))]
fn solve_conic_program<'py>(
    py: Python<'py>,
    program: &PyConicProgram,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = settings(options)?;
    if progress.is_some_and(|callback| !callback.is_callable()) {
        return Err(PyTypeError::new_err("progress must be callable"));
    }
    let mut failure = None;
    let result = solve_conic_program_with_progress(&program.inner, &options, &mut |step| {
        let Some(callback) = progress else {
            return false;
        };
        let response = point_records::record(py, step, &[])
            .and_then(|record| callback.call1((record,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match response {
            Ok(stop) => stop,
            Err(error) => {
                failure = Some(error);
                true
            }
        }
    });
    if let Some(error) = failure {
        return Err(error);
    }
    point_records::record(py, &result.map_err(native_error)?, &[])
}

/// Register conic program blocks, the coefficient model and the solver.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNonnegativeCone>()?;
    module.add_class::<PySecondOrderCone>()?;
    module.add_class::<PyPositiveSemidefiniteCone>()?;
    module.add_class::<PyConicProgram>()?;
    module.add_function(wrap_pyfunction!(solve_conic_program, module)?)?;
    Ok(())
}
