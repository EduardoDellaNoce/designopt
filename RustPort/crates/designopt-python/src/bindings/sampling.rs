//! Expose native alternative sample designs and budgeted region sampling.

use super::{PyDesignBox, callback_failure, native_error};
use designopt_core::{
    RejectionSamplingOptions, SamplingTermination, sample_full_factorial, sample_latin_hypercube,
    sample_rejection,
};
use ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Draw count randomized Latin hypercube rows from a finite box.
///
/// Each free coordinate uses every equal-width interval once, with independent
/// permutations and uniform within-interval jitter. Fixed coordinates stay fixed.
/// Seed owns an independent ChaCha8 stream. No maximin refinement is performed.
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
/// The first coordinate changes fastest. One level uses midpoints. Condensed
/// levels exclude endpoints; otherwise multiple levels include endpoints.
/// Fixed coordinates can repeat rows. Row count grows as levels**dimension.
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

/// Draw uniform proposals and retain rows accepted by a Boolean region criterion.
///
/// The criterion receives an owned proposal matrix and returns a Boolean NumPy
/// vector with one entry per row. Return samples, proposal and batch counts,
/// termination, elapsed seconds, and optional proposal history. Budget exhaustion
/// returns partial samples with proposal_budget_exhausted. Zero target calls no
/// criterion. Original callback exceptions propagate unchanged. Uniformity on
/// the region assumes deterministic membership and positive region volume.
#[pyfunction(name = "sample_rejection", signature = (bounds, count, criterion, *, seed=0, batch_size=1024, max_proposals=1_000_000, retain_history=false))]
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
    #[pyo3(from_py_with = super::scalars::checked_extract)] batch_size: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] max_proposals: usize,
    #[pyo3(from_py_with = super::scalars::checked_extract)] retain_history: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = RejectionSamplingOptions {
        batch_size,
        max_proposals,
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
    let result = sample_rejection(&bounds.inner, count, &mut rng, &mut callback, &options);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    let dictionary = PyDict::new(py);
    dictionary.set_item("samples", result.samples.into_pyarray(py))?;
    dictionary.set_item("proposals", result.proposals)?;
    dictionary.set_item("batches", result.batches)?;
    dictionary.set_item(
        "termination",
        match result.termination {
            SamplingTermination::SampleCountReached => "sample_count_reached",
            SamplingTermination::ProposalBudgetExhausted => "proposal_budget_exhausted",
        },
    )?;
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

/// Register native Latin hypercube, factorial, and rejection sampling functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_latin_hypercube, module)?)?;
    module.add_function(wrap_pyfunction!(py_full_factorial, module)?)?;
    module.add_function(wrap_pyfunction!(py_rejection, module)?)?;
    Ok(())
}
