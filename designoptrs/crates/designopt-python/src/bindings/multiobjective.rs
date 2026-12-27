//! Bind reference geometry and exclusive hypervolume for minimized objectives.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{RealArray1, RealArray2, native_error, scalars::checked_extract};
use designopt_point::multiobjective as native;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return distinct Das-Dennis simplex directions in lexicographic order within each layer.
///
/// Use at least two objectives and positive partition counts. Setting inner_partitions
/// adds an inner lattice halfway toward the center. Invalid counts raise ValueError.
#[pyfunction(signature = (n_objectives, partitions, *, inner_partitions=None))]
fn reference_directions(
    py: Python<'_>,
    #[pyo3(from_py_with = checked_extract)] n_objectives: usize,
    #[pyo3(from_py_with = checked_extract)] partitions: usize,
    #[pyo3(from_py_with = checked_extract)] inner_partitions: Option<usize>,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let rows = py
        .detach(|| native::reference_directions(n_objectives, partitions, inner_partitions))
        .map_err(native_error)?;
    Ok(rows.into_pyarray(py))
}

/// Return the column minima of a nonempty finite objective matrix.
///
/// Empty or nonfinite inputs raise ValueError.
#[pyfunction]
fn ideal_point(py: Python<'_>, objectives: RealArray2) -> PyResult<Bound<'_, PyArray1<f64>>> {
    Ok(py
        .detach(|| native::ideal_point(objectives.as_array()))
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Return the column maxima among the nondominated rows of a finite objective matrix.
///
/// Empty or nonfinite inputs raise ValueError.
#[pyfunction]
fn nadir_estimate(py: Python<'_>, objectives: RealArray2) -> PyResult<Bound<'_, PyArray1<f64>>> {
    Ok(py
        .detach(|| native::nadir_estimate(objectives.as_array()))
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Subtract the ideal point and scale by Deb-Jain intercepts, preserving input shape.
///
/// Degenerate fits use front and population spans. Constant columns become zero.
/// Missing objective columns, nonfinite values and overflow raise ValueError.
#[pyfunction]
fn normalize_by_intercepts(
    py: Python<'_>,
    objectives: RealArray2,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    Ok(py
        .detach(|| native::normalize_by_intercepts(objectives.as_array()))
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Return max(d) + augmentation * sum(d) per row for d = (row - reference) / weights.
///
/// Supply a finite matrix and one finite target and positive divisor per column.
/// Invalid data, negative or nonfinite augmentation and overflow raise ValueError.
#[pyfunction(signature = (objectives, reference, weights, *, augmentation=0.0))]
fn achievement_scalarizing_function(
    py: Python<'_>,
    objectives: RealArray2,
    reference: RealArray1,
    weights: RealArray1,
    #[pyo3(from_py_with = checked_extract)] augmentation: f64,
) -> PyResult<Bound<'_, PyArray1<f64>>> {
    let scores = py
        .detach(|| {
            native::achievement_scalarizing_function(
                objectives.as_array(),
                reference.as_array(),
                weights.as_array(),
                augmentation,
            )
        })
        .map_err(native_error)?;
    Ok(scores.into_pyarray(py))
}

// Test integer magnitudes before RealArray converts them to float64.
fn check_integer_range(value: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    let raw = PyModule::import(value.py(), "numpy")?.call_method1("asarray", (value,))?;
    let kind = raw.getattr("dtype")?.getattr("kind")?.extract::<String>()?;
    let limit = 1_i64 << 53;
    if matches!(kind.as_str(), "i" | "u")
        && raw.getattr("size")?.extract::<usize>()? != 0
        && (raw.call_method0("max")?.gt(limit)?
            || (kind == "i" && raw.call_method0("min")?.lt(-limit)?))
    {
        return Err(PyValueError::new_err(format!(
            "{name} holds integers beyond 2**53 in magnitude"
        )));
    }
    Ok(())
}

/// Return exclusive hypervolumes in input order or None outside numerical range.
///
/// Supply finite objective rows and one finite reference value per column. Integer
/// magnitudes must be at most 2**53. Exact geometry is the default. A positive sample
/// count enables Monte Carlo estimation. It can miss small contributions. Use rng to
/// supply a nonnegative 64-bit ChaCha8 seed for sampling. Invalid data raise ValueError.
#[pyfunction(signature = (front, reference, *, monte_carlo_samples=None, rng=None))]
fn hypervolume_contributions<'py>(
    py: Python<'py>,
    front: &Bound<'py, PyAny>,
    reference: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] monte_carlo_samples: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] rng: Option<u64>,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
    check_integer_range(front, "front")?;
    check_integer_range(reference, "reference")?;
    let rows = front.extract::<RealArray2>()?;
    let target = reference.extract::<RealArray1>()?;
    let values = py
        .detach(|| {
            let mut stream = rng.map(ChaCha8Rng::seed_from_u64);
            native::hypervolume_contributions(
                rows.as_array(),
                target.as_array(),
                monte_carlo_samples,
                stream.as_mut().map(|r| r as &mut dyn RngCore),
            )
        })
        .map_err(native_error)?;
    Ok(values.map(|shares| shares.into_pyarray(py)))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(reference_directions, module)?)?;
    module.add_function(wrap_pyfunction!(ideal_point, module)?)?;
    module.add_function(wrap_pyfunction!(nadir_estimate, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_by_intercepts, module)?)?;
    module.add_function(wrap_pyfunction!(achievement_scalarizing_function, module)?)?;
    module.add_function(wrap_pyfunction!(hypervolume_contributions, module)?)?;
    Ok(())
}
