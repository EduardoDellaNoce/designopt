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

/// Shift each parent by a shared Laplace draw times their absolute coordinate difference.
///
/// The two finite matrices must have the same shape. Each pair and column gets an independent
/// draw with finite `location` and positive finite `scale`. At zero-based `integer_variables`
/// the draw uses `integer_scale`. Set `truncate=False` to keep fractional values for power
/// mutation. Returns two matrices of the input shape. The children can leave the box.
/// A local ChaCha8 stream uses `seed`. Invalid inputs or overflow raise `ValueError`.
#[pyfunction(name = "laplace_crossover", signature = (one, two, *, seed=0, location=0.0, scale=0.15, integer_scale=0.35, integer_variables=None, truncate=true))]
#[allow(
    clippy::type_complexity,
    clippy::too_many_arguments,
    reason = "The operator takes named distribution controls and returns two child matrices."
)]
fn py_laplace<'py>(
    py: Python<'py>,
    one: RealArray2,
    two: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] location: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] scale: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_scale: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] truncate: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let options = population::LaplaceCrossoverOptions {
        location,
        scale,
        integer_scale,
    };
    let (first, second) = population::laplace_crossover(
        one.as_array(),
        two.as_array(),
        integer_variables.as_deref().unwrap_or_default(),
        truncate,
        &options,
        &mut rng,
    )
    .map_err(native_error)?;
    Ok((first.into_pyarray(py), second.into_pyarray(py)))
}

/// Move each coordinate toward a bound by a uniform draw raised to a positive finite power.
///
/// Parent rows must lie inside the `DesignBox`. The zero-based `integer_variables` use
/// `integer_exponent` and round up or down with equal probability before enforcing bounds.
/// The remaining columns use `exponent`. Returns a new matrix of the parent shape.
/// A local ChaCha8 stream uses `seed`. Invalid bounds, rows or powers raise `ValueError`.
#[pyfunction(name = "power_mutation", signature = (parents, bounds, *, seed=0, exponent=10.0, integer_exponent=4.0, integer_variables=None))]
fn py_power<'py>(
    py: Python<'py>,
    parents: RealArray2,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] exponent: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_exponent: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let options = population::PowerMutationOptions {
        exponent,
        integer_exponent,
    };
    Ok(population::power_mutation(
        parents.as_array(),
        &bounds.inner,
        integer_variables.as_deref().unwrap_or_default(),
        &options,
        &mut rng,
    )
    .map_err(native_error)?
    .into_pyarray(py))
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
    module.add_function(wrap_pyfunction!(py_laplace, module)?)?;
    module.add_function(wrap_pyfunction!(py_power, module)?)?;
    module.add_function(wrap_pyfunction!(py_uniform, module)?)?;
    module.add_function(wrap_pyfunction!(py_boundary, module)?)?;
    Ok(())
}
