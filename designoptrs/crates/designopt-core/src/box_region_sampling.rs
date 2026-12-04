//! Rejection sampling of a box with uniform or Latin proposal batches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::{
    DesignBox, DesignOptError, LatinHypercubeOptions, LatinHypercubeResult, Result,
    SamplingHistory, SamplingResult, sample_box, sample_latin_hypercube_with_options,
};

/// A region criterion: it returns one Boolean per row of finite proposals, true inside the region.
///
/// It can borrow state for `'callback` and need not be `Send` or `Sync`. Its errors propagate unchanged.
pub type BoxRegionCriterion<'callback> =
    dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<Array1<bool>> + 'callback;

/// How [`sample_box_region`] draws each proposal batch. Default: [`Uniform`](Self::Uniform).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BoxSamplingMethod {
    /// Independent uniform rows in the box.
    #[default]
    Uniform,
    /// One Latin hypercube per batch, with these options.
    LatinHypercube(LatinHypercubeOptions),
}

/// Options of [`sample_box_region`]: work limits, batch sizing, and history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoxRegionSamplingOptions {
    /// Largest number of proposal batches, at least 1. It bounds the work for a region with a tiny acceptance
    /// fraction. Default: `1000`.
    pub max_iterations: usize,
    /// Largest total number of proposed rows, rejected rows included. It bounds the criterion evaluations exactly,
    /// which matters for an expensive criterion. Default: `None`, no cap.
    pub max_proposals: Option<usize>,
    /// Size each uniform batch after an accepted row by the rows still missing. Default: `false`.
    ///
    /// False: every batch proposes `count` rows, shortened only by the remaining proposal budget.
    /// True: a batch after at least one accepted row proposes [`need_sized_batch`] rows, also shortened by the
    /// remaining proposal budget. The option applies to [`BoxSamplingMethod::Uniform`] only. A Latin batch is one
    /// stratified design of its full size, so the option with a Latin method is an input error.
    ///
    /// Rows after the last needed accepted row are discarded. At acceptance fraction 0.9 and 1000 rows, the second
    /// full batch makes the criterion label 1000 rows to find about 100; a batch sized by the need labels about
    /// 112. Uniform rows come one after another from one generator, so the batches only cut one proposal stream
    /// at other places. For a criterion that labels each row independently of the other rows of its call, both
    /// modes keep the same accepted rows.
    ///
    /// Tradeoff: the generator advances less, so later draws of the caller from the same generator differ.
    /// `proposals`, `batches`, and the history differ, and the criterion receives more calls with fewer rows.
    /// A short batch can need one more batch, so `max_iterations` can stop a request that the default completes.
    #[serde(default)]
    pub adaptive_batch_size: bool,
    /// Keep every proposed row and its label in the history, also accepted rows beyond the target.
    /// Default: `false`.
    pub retain_history: bool,
}

impl Default for BoxRegionSamplingOptions {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            max_proposals: None,
            adaptive_batch_size: false,
            retain_history: false,
        }
    }
}

/// Return the size of a later rejection batch sized by the remaining need.
///
/// The ratio `proposals / accepted` is the inverse of the observed acceptance fraction. Before rounding and clipping,
/// the size targets the missing count if the observed acceptance fraction stays constant. The rule has no safety
/// factor: a batch fills the need in about half of the cases, and a third small batch then follows. In exchange, few
/// rows are labeled after the last needed one. A low acceptance fraction gives the full batch, so no batch is larger
/// than the first one.
///
/// Inputs: `missing`, the positive count of accepted rows still needed; `proposals`, the rows tested so far;
/// `accepted`, the accepted rows among them; and `full_batch`, the positive size of the first batch.
///
/// Output: `full_batch` when `accepted == 0`, because there is no acceptance evidence yet. Otherwise
/// `ceil(missing * proposals / accepted)` clipped to `[1, full_batch]`. The product is computed in `u128`
/// integers, so the fraction is not rounded. Because `proposals >= accepted`, a value below `full_batch` is at
/// least `missing`.
///
/// # Examples
///
/// ```
/// use designopt_core::need_sized_batch;
///
/// assert_eq!(need_sized_batch(100, 1000, 900, 1000), 112);
/// assert_eq!(need_sized_batch(100, 1000, 0, 1000), 1000);
/// ```
pub fn need_sized_batch(
    missing: usize,
    proposals: usize,
    accepted: usize,
    full_batch: usize,
) -> usize {
    if accepted == 0 {
        return full_batch;
    }
    let needed = (missing as u128 * proposals as u128).div_ceil(accepted as u128);
    // The clipped value is at most `full_batch`, so the conversion back to usize cannot truncate.
    needed.min(full_batch as u128).max(1) as usize
}

/// Result of [`sample_box_region`].
#[derive(Debug, Clone, Serialize)]
pub struct BoxRegionSamplingResult {
    /// Accepted rows, work counts, and the optional proposal history.
    pub sampling: SamplingResult,
    /// One Latin hypercube result per batch, when the Latin options keep their history; otherwise `None`.
    pub latin_batches: Option<Vec<LatinHypercubeResult>>,
}

/// Draw `count` rows inside a region of the box by rejection sampling.
///
/// Rejection sampling proposes rows in the box and keeps those that the criterion accepts. With uniform proposals
/// and a deterministic criterion whose region has positive volume, the kept rows are uniform in the region. Latin
/// proposals stratify each batch, but rejection, truncation, and the combination of batches can remove the Latin
/// or orthogonal-array balance of the result.
///
/// Each batch proposes `count` rows (see [`BoxRegionSamplingOptions::adaptive_batch_size`]). The accepted rows
/// keep proposal order; the last batch is cut at the target. `None` as the criterion accepts every row. A zero
/// `count` checks the options and returns an empty design without random draws or criterion calls.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for zero `max_iterations`, invalid Latin options, `adaptive_batch_size` with
///   a Latin method, or a size beyond the addressable range.
/// - [`DesignOptError::Numerical`] when the limits end the search before `count` rows are accepted. The message
///   starts with "maximum iterations reached" or "proposal limit reached". No partial sample is returned, because
///   it would not follow the requested distribution. The error does not prove that the region is empty.
/// - [`DesignOptError::Evaluation`] when the criterion returns another length. Criterion errors propagate.
pub fn sample_box_region(
    bounds: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
    mut criterion: Option<&mut BoxRegionCriterion<'_>>,
    method: &BoxSamplingMethod,
    options: &BoxRegionSamplingOptions,
) -> Result<BoxRegionSamplingResult> {
    if options.max_iterations == 0 {
        return Err(DesignOptError::InvalidInput(
            "box-region sampling requires a positive maximum iteration count".into(),
        ));
    }
    let dimension = bounds.dimension();
    validate_shape(count, dimension)?;
    let maximum_proposals = match count.checked_mul(options.max_iterations) {
        Some(count) => count.min(options.max_proposals.unwrap_or(usize::MAX)),
        None => options.max_proposals.ok_or_else(|| {
            DesignOptError::InvalidInput(
                "box-region proposal count exceeds the native count range".into(),
            )
        })?,
    };
    if options.retain_history {
        validate_shape(maximum_proposals, dimension)?;
    }
    if let BoxSamplingMethod::LatinHypercube(latin_options) = method {
        if options.adaptive_batch_size {
            return Err(DesignOptError::InvalidInput(
                "adaptive_batch_size applies to uniform proposals only".into(),
            ));
        }
        // The zero-count path validates backend controls without drawing random values.
        sample_latin_hypercube_with_options(bounds, 0, rng, latin_options)?;
    }
    let started = Instant::now();
    let mut accepted = Vec::new();
    let mut history_points = Vec::new();
    let mut history_labels = Vec::new();
    let mut latin_batches = match method {
        BoxSamplingMethod::LatinHypercube(settings) if settings.retain_history => Some(Vec::new()),
        _ => None,
    };
    let mut accepted_rows = 0;
    let mut proposals = 0;
    let mut batches = 0;
    while accepted_rows < count && batches < options.max_iterations {
        // The option is checked above, so only uniform batches reach the need-sized rule.
        let target_batch = if options.adaptive_batch_size && accepted_rows > 0 {
            need_sized_batch(count - accepted_rows, proposals, accepted_rows, count)
        } else {
            count
        };
        let batch_count = target_batch.min(
            options
                .max_proposals
                .map_or(usize::MAX, |cap| cap.saturating_sub(proposals)),
        );
        if batch_count == 0 {
            return Err(DesignOptError::Numerical(format!(
                "proposal limit reached; accepted {accepted_rows} of {count} rows after {proposals} proposals"
            )));
        }
        let batch = match method {
            BoxSamplingMethod::Uniform => sample_box(bounds, batch_count, rng)?,
            BoxSamplingMethod::LatinHypercube(settings) => {
                let result =
                    sample_latin_hypercube_with_options(bounds, batch_count, rng, settings)?;
                if let Some(evidence) = &mut latin_batches {
                    let samples = result.samples.clone();
                    evidence.push(result);
                    samples
                } else {
                    result.samples
                }
            }
        };
        let labels = match &mut criterion {
            Some(callback) => callback(batch.view())?,
            None => Array1::from_elem(batch_count, true),
        };
        if labels.len() != batch_count {
            return Err(DesignOptError::Evaluation(
                "box-region criterion must return one Boolean per proposed row".into(),
            ));
        }
        proposals += batch_count;
        batches += 1;
        for (row, label) in batch.rows().into_iter().zip(&labels) {
            if *label && accepted_rows < count {
                accepted.extend(row.iter().copied());
                accepted_rows += 1;
            }
        }
        if options.retain_history {
            history_points.extend(batch.iter().copied());
            history_labels.extend(labels);
        }
    }
    if accepted_rows < count {
        return Err(DesignOptError::Numerical(format!(
            "maximum iterations reached; accepted {accepted_rows} of {count} rows"
        )));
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
    Ok(BoxRegionSamplingResult {
        sampling: SamplingResult {
            samples,
            proposals,
            batches,
            elapsed_seconds: started.elapsed().as_secs_f64(),
            history,
        },
        latin_batches,
    })
}

/// Reject a row buffer too large to address, before allocation.
fn validate_shape(rows: usize, columns: usize) -> Result<()> {
    if rows > isize::MAX as usize
        || rows
            .checked_mul(columns)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "box-region sample or history shape exceeds addressable memory".into(),
        ));
    }
    Ok(())
}
