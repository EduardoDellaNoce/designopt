//! Expose native genetic fitness, parent selection, crossover, and mutation utilities.

use super::{PyDesignBox, RealArray1, RealArray2, native_error};
use designopt_point::population;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Convert finite minimization objectives and rejected positive infinity into native normalized fitness in `[0,1]`.
///
/// Exponent is finite and nonnegative. Infinite rows get zero weight. Lower objectives receive higher fitness;
/// constant objectives receive ones. Return an independent vector of matching
/// length. Exponents above one increase selection pressure toward better designs.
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

/// Return min(objectives)/objectives for finite strictly positive objectives.
///
/// Scaling preserves reciprocal selection probabilities and prevents overflow for tiny positive objectives.
/// Empty input returns an empty vector. Zero, negative, and nonfinite values are errors.
#[pyfunction(name = "inverse_fitness")]
fn py_inverse<'py>(py: Python<'py>, objectives: RealArray1) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(population::inverse_fitness(objectives.as_array())
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Draw native weighted zero-based parent pairs with distinct members in each pair.
///
/// Fitness is a nonempty finite nonnegative vector with positive mass. Pairs is
/// an optional nonnegative integer; None uses floor(population_size/2). Nonempty
/// output requires two members. Return a list of index tuples. Seed initializes
/// a local ChaCha8 stream. Reusing a seed repeats the draw without global state.
/// If excluding parent one removes all positive mass, parent two is uniform.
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

/// Return two native complementary convex parent averages from matching finite matrices.
///
/// Each row is a parent pair. Both matrices have the same positive coordinate
/// count; zero rows are valid. Native code draws one factor per row from a local
/// seeded ChaCha8 stream. Return two independent matrices of the input shape.
/// Each child stays in its paired coordinate interval. Seed repeats draws.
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

/// Exchange native paired coordinates independently with probability one-half.
///
/// Supply matching finite matrices with a positive coordinate count; zero rows
/// are valid. Return two independent matrices of the input shape. Each coordinate
/// equals one parental coordinate. A local seeded ChaCha8 stream supplies draws.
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

/// Copy the fitter parent and extrapolate a native second child away from the worse parent.
///
/// Supply matching finite matrices with positive coordinate count and one finite
/// fitness per row in each vector. Higher fitness wins; ties select parent two.
/// Zero rows are valid. Return two independent finite matrices or an overflow
/// error. Extrapolation can leave parental bounds. Seed selects a local stream.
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

/// Replace one random coordinate per native parent row with a uniform bounded value.
///
/// Parents are finite rows matching the finite box dimension. Zero rows are
/// valid. Return an independent matrix of matching shape. Only the selected
/// coordinate is bounded by this operation; other coordinates retain their input
/// values. Fixed box coordinates are valid. Seed selects a local ChaCha8 stream.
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

/// Move one random native parent coordinate per row to an equiprobable box endpoint.
///
/// Inputs and output shapes follow uniform_mutation. Empty rows remain empty.
/// Other coordinates retain their original values, including any outside bounds.
/// Fixed coordinates are valid. Seed selects a local reproducible ChaCha8 stream.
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

/// Register complete native fitness and standalone genetic variation utilities.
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
