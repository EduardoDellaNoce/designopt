//! Bind symmetric indefinite factors and the trust-region secular equation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{RealArray1, RealArray2, RealArrayDyn, native_error};
use designopt_point::BunchKaufmanFactorization;
use ndarray::{Ix1, Ix2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Permuted factors of a symmetric matrix A. Obtain them with bunch_kaufman.
///
/// With permutation p, A[np.ix_(p, p)] equals lower @ block_diagonal @ lower.T.
#[pyclass(name = "BunchKaufmanFactorization", frozen, module = "designoptrs")]
struct PyBunchKaufmanFactorization {
    inner: BunchKaufmanFactorization,
}

#[pymethods]
impl PyBunchKaufmanFactorization {
    /// Original zero-based indices in elimination order.
    #[getter]
    fn permutation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner
            .permutation()
            .iter()
            .map(|&i| i as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    /// Unit lower triangular factor.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.lower().clone().into_pyarray(py)
    }

    /// Symmetric factor with scalar and two-by-two pivots.
    #[getter]
    fn block_diagonal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.block_diagonal().clone().into_pyarray(py)
    }

    /// Positive, negative and zero eigenvalue counts of the computed pivots.
    ///
    /// Only exact zeros count as zero. Rounding can affect signs near singularity.
    #[getter]
    fn inertia(&self) -> (usize, usize, usize) {
        self.inner.inertia()
    }

    /// Solve A @ x = rhs and return x in the original order with the shape of rhs.
    ///
    /// Supply a finite vector or a matrix with one right-hand side per column.
    /// Invalid inputs raise ValueError. Singular factors or arithmetic failures raise RuntimeError.
    fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs: RealArrayDyn,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let solution = py.detach(|| {
            match rhs.0.ndim() {
                1 => self
                    .inner
                    .solve(rhs.as_array().into_dimensionality::<Ix1>().unwrap())
                    .map(|x| x.into_dyn()),
                2 => self
                    .inner
                    .solve_matrix(rhs.as_array().into_dimensionality::<Ix2>().unwrap())
                    .map(|x| x.into_dyn()),
                _ => return Err(PyValueError::new_err("rhs must be a vector or matrix")),
            }
            .map_err(native_error)
        })?;
        Ok(solution.into_pyarray(py))
    }
}

/// Factor a finite, nonempty, exactly symmetric matrix with Bunch–Kaufman pivots.
///
/// Return a BunchKaufmanFactorization, also for singular inputs. An invalid matrix
/// raises ValueError. An arithmetic failure raises RuntimeError.
#[pyfunction]
fn bunch_kaufman(py: Python<'_>, matrix: RealArray2) -> PyResult<PyBunchKaufmanFactorization> {
    let inner = py
        .detach(|| designopt_point::bunch_kaufman(matrix.as_array()))
        .map_err(native_error)?;
    Ok(PyBunchKaufmanFactorization { inner })
}

/// Evaluate 1 / norm(step) - 1 / radius and its derivative with respect to the shift.
///
/// Supply the finite nonzero step, lower Cholesky factor of the shifted matrix and
/// positive finite radius. Invalid inputs raise ValueError. Arithmetic failures raise RuntimeError.
#[pyfunction]
fn trust_region_secular_equation(
    py: Python<'_>,
    step: RealArray1,
    lower_cholesky: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] radius: f64,
) -> PyResult<(f64, f64)> {
    py.detach(|| {
        designopt_point::trust_region_secular_equation(
            step.as_array(),
            lower_cholesky.as_array(),
            radius,
        )
    })
    .map_err(native_error)
}

/// Expose the factory, its returned object and the secular equation.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBunchKaufmanFactorization>()?;
    module.add_function(wrap_pyfunction!(bunch_kaufman, module)?)?;
    module.add_function(wrap_pyfunction!(trust_region_secular_equation, module)?)?;
    Ok(())
}
