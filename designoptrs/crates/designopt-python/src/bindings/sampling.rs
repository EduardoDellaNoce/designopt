//! Bind box designs and rejection sampling.

use super::{PyDesignBox, callback_failure, native_error};
use designopt_core::{
    BoxRegionSamplingOptions, BoxSamplingMethod, sample_box_region, sample_full_factorial,
    sample_latin_hypercube,
};
use ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Return `n_sample` consecutive Halton points in `design_box`, one point per row.
///
/// Each free coordinate uses a different prime base. Row zero is the lower bound before
/// scrambling. Set `scramble=True` to permute the digits. Repeat the ChaCha8 `seed` and
/// advance `start_index` to extend a scrambled design. NumPy uses a different generator.
///
/// Raises `ValueError` when `start_index + n_sample` exceeds `2**53`.
#[pyfunction(signature = (design_box, n_sample, *, start_index=0, scramble=false, seed=0))]
fn halton_sample<'py>(
    py: Python<'py>,
    design_box: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] n_sample: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] start_index: u64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] scramble: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let options = designopt_core::LowDiscrepancyOptions {
        start_index,
        scramble,
    };
    Ok(designopt_core::halton_sample(
        &design_box.inner,
        n_sample,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &options,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Return `n_sample` consecutive Sobol points in `design_box`, one point per row in Gray code order.
///
/// For balance, take `2**k` rows starting at a multiple of `2**k`. Set `scramble=True` for
/// linear matrix scrambling and a digital shift. Repeat the ChaCha8 `seed` and advance
/// `start_index` to extend a scrambled design. NumPy uses a different generator.
///
/// Raises `ValueError` for more than 21201 free coordinates or `start_index + n_sample > 2**53`.
#[pyfunction(signature = (design_box, n_sample, *, start_index=0, scramble=false, seed=0))]
fn sobol_sample<'py>(
    py: Python<'py>,
    design_box: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] n_sample: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] start_index: u64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] scramble: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let options = designopt_core::LowDiscrepancyOptions {
        start_index,
        scramble,
    };
    Ok(designopt_core::sobol_sample(
        &design_box.inner,
        n_sample,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &options,
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Draw `count` randomized Latin hypercube rows from a finite box.
///
/// Each free coordinate uses every equal-width interval once, with independent permutations and a
/// uniform position inside each interval. Fixed coordinates stay fixed. No maximin refinement runs.
///
/// Parameters:
/// - `bounds` (`DesignBox`): the box.
/// - `count` (int): the number of rows.
/// - `seed` (int): the seed of an independent ChaCha8 stream. The draws do not reproduce NumPy.
///   Default 0.
///
/// Returns: a 2D array with `count` rows.
#[pyfunction(name = "sample_latin_hypercube", signature = (bounds, count, *, seed=0))]
fn py_latin_hypercube<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] count: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok(sample_latin_hypercube(&bounds.inner, count, &mut rng)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Return every combination of equally spaced coordinate levels in a finite box.
///
/// The first coordinate changes fastest. One level uses the midpoint. With `condensed=True`, the
/// levels exclude the endpoints; otherwise several levels include them. A fixed coordinate can
/// repeat rows. The row count is `levels ** dimension`.
#[pyfunction(name = "sample_full_factorial", signature = (bounds, levels, *, condensed=false))]
fn py_full_factorial<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] levels: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] condensed: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(sample_full_factorial(&bounds.inner, levels, condensed)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Draw uniform proposals in a box and keep the rows that a Boolean criterion accepts.
///
/// The rows are uniform on the accepted region when membership is deterministic and the region has
/// a positive volume.
///
/// Parameters:
/// - `bounds` (`DesignBox`): the proposal box.
/// - `count` (int): the number of rows to keep. With 0, the criterion is never called.
/// - `criterion` (callable): takes a copied proposal matrix and returns a 1D NumPy bool array with
///   one entry per row.
/// - `seed` (int): as for `sample_latin_hypercube`.
/// - `max_iterations` (int): the maximum number of proposal batches. Default 1000.
/// - `max_proposals` (int or None): the maximum number of proposed rows; None sets no cap.
/// - `retain_history` (bool): keep the proposals and labels of each batch. Default False.
///
/// Returns: `{samples, proposals, batches, elapsed_seconds, history}`; `history` is None unless
/// retained.
///
/// Raises:
/// - `RuntimeError`: a budget runs out before `count` rows are accepted. No partial sample is
///   returned.
///
/// The first exception of `criterion` is raised unchanged.
#[pyfunction(name = "sample_rejection", signature = (bounds, count, criterion, *, seed=0, max_iterations=1000, max_proposals=None, retain_history=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keyword controls expose proposal budget and diagnostic retention directly."
)]
fn py_rejection<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] count: usize,
    criterion: Bound<'py, PyAny>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] max_iterations: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] max_proposals: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] retain_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = BoxRegionSamplingOptions {
        max_iterations,
        max_proposals,
        adaptive_batch_size: false,
        retain_history,
    };
    let errors = RefCell::new(None);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut callback = |samples: ArrayView2<'_, f64>| {
        let result = criterion
            .call1((samples.to_owned().into_pyarray(py),))
            .and_then(|value| {
                value
                    .extract::<PyReadonlyArray1<'_, bool>>()
                    .map(|array| array.as_array().to_owned())
            });
        match result {
            Ok(labels) => Ok(labels),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let result = sample_box_region(
        &bounds.inner,
        count,
        &mut rng,
        Some(&mut callback),
        &BoxSamplingMethod::Uniform,
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?.sampling;
    let dictionary = PyDict::new(py);
    dictionary.set_item("samples", result.samples.into_pyarray(py))?;
    dictionary.set_item("proposals", result.proposals)?;
    dictionary.set_item("batches", result.batches)?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = result
        .history
        .map(|record| -> PyResult<_> {
            let item = PyDict::new(py);
            item.set_item("proposals", record.proposals.into_pyarray(py))?;
            item.set_item("accepted", record.accepted.into_pyarray(py))?;
            Ok(item)
        })
        .transpose()?;
    dictionary.set_item("history", history)?;
    Ok(dictionary)
}

/// Register box designs and rejection sampling.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(halton_sample, module)?)?;
    module.add_function(wrap_pyfunction!(sobol_sample, module)?)?;
    module.add_function(wrap_pyfunction!(py_latin_hypercube, module)?)?;
    module.add_function(wrap_pyfunction!(py_full_factorial, module)?)?;
    module.add_function(wrap_pyfunction!(py_rejection, module)?)?;
    Ok(())
}
