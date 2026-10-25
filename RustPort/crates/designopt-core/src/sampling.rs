//! Alternative box designs and budgeted rejection sampling retain explicit completion signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2};
use rand::{Rng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

use crate::{DesignBox, DesignOptError, Result, sample_box};

// RBT-07 (Rust Basics Teaching): Build a sampling work list.
// validate_size(...)? continues with its Ok value or returns its error from this function.
// Vec<usize> owns a growable index list. collect builds it from the integer range.
// &mut lends the random generator for exclusive access during this borrow; the caller keeps ownership.
// into_iter consumes order and yields its owned indices. See RBT-06 for iter, which borrows entries.
// usize stores counts and indices. as f64 converts an index for arithmetic and can round large integers.
// random::<f64>() selects its generic type explicitly. Rust calls the ::<...> form turbofish syntax.

/// Draw a randomized Latin hypercube with one sample in each equal-width coordinate interval.
///
/// Return `count` finite sample rows. Each free coordinate uses every interval exactly once.
/// Independent coordinate permutations reduce alignment between dimensions.
/// Fixed coordinates retain their bound. Zero count returns a zero-row matrix.
/// This implementation uses random permutations and jitter without a maximin optimization stage.
pub fn sample_latin_hypercube(
    bounds: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
) -> Result<Array2<f64>> {
    validate_size(count, bounds.dimension())?;
    let mut samples = Array2::zeros((count, bounds.dimension()));
    for column in 0..bounds.dimension() {
        let low = bounds.lower()[column];
        let high = bounds.upper()[column];
        if low == high {
            samples.column_mut(column).fill(low);
            continue;
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.shuffle(rng);
        for (row, interval) in order.into_iter().enumerate() {
            let fraction = (interval as f64 + rng.random::<f64>()) / count as f64;
            samples[(row, column)] = (low * (1.0 - fraction) + high * fraction).clamp(low, high);
        }
    }
    Ok(samples)
}

/// Return all coordinate combinations of `levels` equally spaced values per coordinate.
///
/// `levels` must be positive. The matrix has `levels.pow(dimension)` rows.
/// The first coordinate changes fastest. One level uses each interval midpoint.
/// `condensed` excludes endpoints using fractions `i / (levels + 1)`, for `i` from one through levels.
/// Otherwise include both endpoints when more than one level is requested.
/// Fixed coordinates can produce repeated rows. Sample count grows exponentially with dimension.
pub fn sample_full_factorial(
    bounds: &DesignBox,
    levels: usize,
    condensed: bool,
) -> Result<Array2<f64>> {
    if levels == 0 {
        return Err(DesignOptError::InvalidInput(
            "full factorial levels must be positive".into(),
        ));
    }
    let count = (0..bounds.dimension())
        .try_fold(1usize, |count, _| count.checked_mul(levels))
        .ok_or_else(|| {
            DesignOptError::InvalidInput("full factorial sample count overflowed".into())
        })?;
    validate_size(count, bounds.dimension())?;
    let mut samples = Array2::zeros((count, bounds.dimension()));
    for row in 0..count {
        let mut combination = row;
        for column in 0..bounds.dimension() {
            let level = combination % levels;
            combination /= levels;
            let fraction = if levels == 1 {
                0.5
            } else if condensed {
                (level as f64 + 1.0) / (levels as f64 + 1.0)
            } else {
                level as f64 / (levels - 1) as f64
            };
            let low = bounds.lower()[column];
            let high = bounds.upper()[column];
            samples[(row, column)] = (low * (1.0 - fraction) + high * fraction).clamp(low, high);
        }
    }
    Ok(samples)
}

// RBT-08: Read defaults and missing evidence.
// RejectionSamplingOptions::default() constructs the settings in its Default implementation.
// SamplingResult.history can hold Some(record) or None.
// Rust represents this choice with Option<SamplingHistory>.
// None means evidence is unavailable. Some with empty arrays still holds an available record.
// SamplingTermination names why sampling stopped.
// Exhausting a proposal budget can return an ordinary Ok result.

/// Settings for uniform proposals followed by a supplied region-membership test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RejectionSamplingOptions {
    /// Maximum rows sent to one criterion call. Must be positive.
    pub batch_size: usize,
    /// Total proposal budget, including rejected and unused accepted rows.
    pub max_proposals: usize,
    /// Retain proposed points and their acceptance labels for later inspection.
    pub retain_history: bool,
}

impl Default for RejectionSamplingOptions {
    fn default() -> Self {
        Self {
            batch_size: 1024,
            max_proposals: 1_000_000,
            retain_history: false,
        }
    }
}

/// Ordinary rejection-sampling termination. Configuration and callback failures return errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SamplingTermination {
    /// The requested number of accepted rows was produced.
    SampleCountReached,
    /// The proposal budget ended before enough rows were accepted.
    ProposalBudgetExhausted,
}

/// Optional evidence for all evaluated proposals, including rows unused after the target was reached.
#[derive(Debug, Clone, Serialize)]
pub struct SamplingHistory {
    /// Proposed finite design rows, in evaluation order.
    pub proposals: Array2<f64>,
    /// Criterion result for each proposal row.
    pub accepted: Array1<bool>,
}

/// Accepted design rows with counts, timing, and an explicit completion signal.
#[derive(Debug, Clone, Serialize)]
pub struct SamplingResult {
    /// Accepted rows, truncated to the target count. This can be a partial result.
    pub samples: Array2<f64>,
    /// Total number of rows evaluated by the acceptance criterion.
    pub proposals: usize,
    /// Number of evaluated batches.
    pub batches: usize,
    /// Reason sampling stopped.
    pub termination: SamplingTermination,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
    /// Optional proposal evidence.
    pub history: Option<SamplingHistory>,
}

/// Draw uniform box proposals and retain rows accepted by a mutable region criterion.
///
/// The criterion returns one Boolean per proposal row or a typed failure.
/// Return accepted rows with counts and a completion signal. Exhausting the proposal budget is an ordinary partial result.
/// A zero target succeeds without calling the criterion. A zero budget permits only this empty success.
/// Rejection sampling is uniform on the accepted region when the criterion is deterministic and the region has positive volume.
pub fn sample_rejection<F>(
    bounds: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
    criterion: &mut F,
    options: &RejectionSamplingOptions,
) -> Result<SamplingResult>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    if options.batch_size == 0 {
        return Err(DesignOptError::InvalidInput(
            "rejection-sampling batch size must be positive".into(),
        ));
    }
    let started = Instant::now();
    let dimension = bounds.dimension();
    let mut accepted = Vec::new();
    let mut history_points = Vec::new();
    let mut history_labels = Vec::new();
    let mut proposals = 0;
    let mut batches = 0;
    let mut accepted_rows = 0;
    while accepted_rows < count && proposals < options.max_proposals {
        let batch_count = options.batch_size.min(options.max_proposals - proposals);
        let batch = sample_box(bounds, batch_count, rng)?;
        let labels = criterion(batch.view())?;
        if labels.len() != batch_count {
            return Err(DesignOptError::Evaluation(
                "region criterion must return one label per proposal row".into(),
            ));
        }
        proposals += batch_count;
        batches += 1;
        for (row, label) in batch.rows().into_iter().zip(labels.iter()) {
            if *label && accepted_rows < count {
                accepted.extend(row.iter().copied());
                accepted_rows += 1;
            }
        }
        if options.retain_history {
            history_points.extend(batch.iter().copied());
            history_labels.extend(labels.iter().copied());
        }
    }
    let samples = Array2::from_shape_vec((accepted_rows, dimension), accepted)
        .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
    let history = if options.retain_history {
        Some(SamplingHistory {
            proposals: Array2::from_shape_vec((proposals, dimension), history_points)
                .map_err(|error| DesignOptError::Numerical(error.to_string()))?,
            accepted: Array1::from_vec(history_labels),
        })
    } else {
        None
    };
    Ok(SamplingResult {
        samples,
        proposals,
        batches,
        termination: if accepted_rows == count {
            SamplingTermination::SampleCountReached
        } else {
            SamplingTermination::ProposalBudgetExhausted
        },
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history,
    })
}

/// Reject matrix shapes whose byte count exceeds signed pointer range before allocation.
fn validate_size(rows: usize, columns: usize) -> Result<()> {
    if rows
        .checked_mul(columns)
        .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "sample matrix exceeds addressable memory".into(),
        ));
    }
    Ok(())
}
