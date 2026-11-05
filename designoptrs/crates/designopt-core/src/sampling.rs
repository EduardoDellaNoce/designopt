//! Latin hypercube and full factorial box designs, and the result records of region sampling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2};
use rand::{Rng, seq::SliceRandom};
use serde::Serialize;

use crate::{DesignBox, DesignOptError, Result};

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

// RBT-08 (Rust Basics Teaching): Read optional evidence.
// SamplingResult.history can hold Some(record) or None.
// Rust represents this choice with Option<SamplingHistory>.
// None means evidence is unavailable. Some with empty arrays still holds an available record.

/// Optional evidence for all evaluated proposals, including rows unused after the target was reached.
#[derive(Debug, Clone, Serialize)]
pub struct SamplingHistory {
    /// Proposed finite design rows, in evaluation order.
    pub proposals: Array2<f64>,
    /// Criterion result for each proposal row.
    pub accepted: Array1<bool>,
}

/// Accepted design rows with work counts, timing, and optional proposal evidence.
/// A result exists only when the requested number of rows was accepted.
#[derive(Debug, Clone, Serialize)]
pub struct SamplingResult {
    /// Accepted rows in proposal order. The row count equals the requested count.
    pub samples: Array2<f64>,
    /// Total number of rows evaluated by the acceptance criterion.
    pub proposals: usize,
    /// Number of evaluated batches.
    pub batches: usize,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
    /// Optional proposal evidence.
    pub history: Option<SamplingHistory>,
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
