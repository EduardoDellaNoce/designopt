//! Bind the genetic-algorithm fitness, parent selection, crossover, and mutation operators.

use super::{PyDesignBox, RealArray1, RealArray2, native_error};
use designopt_point::population;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the normalized fitness in [0, 1] of minimization objectives.
///
/// A lower objective gets a higher fitness, and constant objectives all get 1. A row with `+inf` (a
/// rejected design) gets 0. `exponent` (finite, at least 0; default 1) above 1 increases the
/// selection pressure toward better designs. Returns a new array of the same length. At least one
/// objective must be finite. Raises `ValueError` for NaN, `-inf`, no finite objective, or an
/// invalid exponent.
#[pyfunction(name = "normalized_fitness", signature = (objectives, *, exponent=1.0))]
fn py_normalized<'py>(
    py: Python<'py>,
    objectives: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] exponent: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(
        population::normalized_fitness(objectives.as_array(), exponent)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Return `min(objectives) / objectives` for finite, strictly positive objectives.
///
/// The scaling keeps the reciprocal selection probabilities and avoids overflow for tiny
/// objectives. An empty input returns an empty array. Raises `ValueError` for a zero, negative, or
/// nonfinite value.
#[pyfunction(name = "inverse_fitness")]
fn py_inverse<'py>(py: Python<'py>, objectives: RealArray1) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(population::inverse_fitness(objectives.as_array())
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Draw weighted parent pairs of distinct zero-based indices.
///
/// Parameters:
/// - `fitness` (1D array of float): nonempty, finite, nonnegative, with a positive sum.
/// - `pairs` (int or None): the number of pairs; None draws `len(fitness) // 2`. A nonempty result
///   needs at least two members.
/// - `seed` (int): the seed of a local ChaCha8 stream; the same seed repeats the draw, and no
///   global random state changes. The draws do not reproduce NumPy. Default 0.
///
/// Returns a list of `(first, second)` index tuples. When the first parent holds all positive
/// weight, the second parent is drawn uniformly from the others.
#[pyfunction(name = "roulette_wheel_selection", signature = (fitness, *, pairs=None, seed=0))]
fn py_selection(
    fitness: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] pairs: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<Vec<(usize, usize)>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok(
        population::roulette_wheel_selection(fitness.as_array(), pairs, &mut rng)
            .map_err(native_error)?
            .into_iter()
            .map(|pair| (pair[0], pair[1]))
            .collect(),
    )
}

/// Return two complementary convex averages of paired parent rows.
///
/// `one` and `two` are finite matrices of one shape, with one parent pair per row and a positive
/// coordinate count; zero rows are valid. One factor is drawn per row. `seed` (int, default 0) is
/// as for `roulette_wheel_selection`. Returns two new matrices of the input shape; each child stays
/// in the interval of its paired coordinates.
#[pyfunction(name = "arithmetic_crossover", signature = (one, two, *, seed=0))]
#[allow(
    clippy::type_complexity,
    reason = "The public operator returns two distinct owned child matrices."
)]
fn py_arithmetic<'py>(
    py: Python<'py>,
    one: RealArray2,
    two: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (first, second) =
        population::arithmetic_crossover(one.as_array(), two.as_array(), &mut rng)
            .map_err(native_error)?;
    Ok((first.into_pyarray(py), second.into_pyarray(py)))
}

/// Exchange paired coordinates independently with probability 1/2.
///
/// `one` and `two` are finite matrices of one shape with a positive coordinate count; zero rows are
/// valid. `seed` (int, default 0) is as for `roulette_wheel_selection`. Returns two new matrices of
/// the input shape; each coordinate equals one parent coordinate.
#[pyfunction(name = "variable_exchange_crossover", signature = (one, two, *, seed=0))]
#[allow(
    clippy::type_complexity,
    reason = "The public operator returns two distinct owned child matrices."
)]
fn py_exchange<'py>(
    py: Python<'py>,
    one: RealArray2,
    two: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (first, second) =
        population::variable_exchange_crossover(one.as_array(), two.as_array(), &mut rng)
            .map_err(native_error)?;
    Ok((first.into_pyarray(py), second.into_pyarray(py)))
}

/// Copy the fitter parent and extrapolate a second child away from the worse parent.
///
/// `one` and `two` are finite matrices of one shape with a positive coordinate count; `fitness_one`
/// and `fitness_two` hold one finite fitness per row. A higher fitness wins; a tie selects parent
/// two. Zero rows are valid. `seed` (int, default 0) is as for `roulette_wheel_selection`. Returns
/// two new finite matrices. The extrapolation can leave the parent bounds. Raises `RuntimeError` on
/// overflow.
#[pyfunction(name = "heuristic_crossover", signature = (one, two, fitness_one, fitness_two, *, seed=0))]
#[allow(
    clippy::type_complexity,
    reason = "The public operator returns two distinct owned child matrices."
)]
fn py_heuristic<'py>(
    py: Python<'py>,
    one: RealArray2,
    two: RealArray2,
    fitness_one: RealArray1,
    fitness_two: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (first, second) = population::heuristic_crossover(
        one.as_array(),
        two.as_array(),
        fitness_one.as_array(),
        fitness_two.as_array(),
        &mut rng,
    )
    .map_err(native_error)?;
    Ok((first.into_pyarray(py), second.into_pyarray(py)))
}

/// Replace one random coordinate per parent row with a uniform value inside `bounds`.
///
/// `parents` holds finite rows with the dimension of the `DesignBox` `bounds`; zero rows are valid,
/// and fixed box coordinates are valid. `seed` (int, default 0) is as for
/// `roulette_wheel_selection`. Returns a new matrix of the same shape. The other coordinates keep
/// their input values, even outside the bounds.
#[pyfunction(name = "uniform_mutation", signature = (parents, bounds, *, seed=0))]
fn py_uniform<'py>(
    py: Python<'py>,
    parents: RealArray2,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok(
        population::uniform_mutation(parents.as_array(), &bounds.inner, &mut rng)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Move one random coordinate per parent row to a box endpoint, each endpoint with probability 1/2.
///
/// Inputs and output are as for `uniform_mutation`. The other coordinates keep their input values,
/// even outside the bounds.
#[pyfunction(name = "boundary_mutation", signature = (parents, bounds, *, seed=0))]
fn py_boundary<'py>(
    py: Python<'py>,
    parents: RealArray2,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok(
        population::boundary_mutation(parents.as_array(), &bounds.inner, &mut rng)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Register the fitness, selection, crossover, and mutation operators.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_normalized, module)?)?;
    module.add_function(wrap_pyfunction!(py_inverse, module)?)?;
    module.add_function(wrap_pyfunction!(py_selection, module)?)?;
    module.add_function(wrap_pyfunction!(py_arithmetic, module)?)?;
    module.add_function(wrap_pyfunction!(py_exchange, module)?)?;
    module.add_function(wrap_pyfunction!(py_heuristic, module)?)?;
    module.add_function(wrap_pyfunction!(py_uniform, module)?)?;
    module.add_function(wrap_pyfunction!(py_boundary, module)?)?;
    Ok(())
}
