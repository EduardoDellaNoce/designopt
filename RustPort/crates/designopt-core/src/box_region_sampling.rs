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

/// A mutable region predicate for finite sample-major proposal rows, with one Boolean output per input row.
/// Callback failures propagate unchanged. The explicit lifetime permits borrowed state without thread-safety restrictions.
pub type BoxRegionCriterion<'callback> =
    dyn for<'sample> FnMut(ArrayView2<'sample, f64>) -> Result<Array1<bool>> + 'callback;

/// Construction used for each complete batch before optional region rejection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BoxSamplingMethod {
    /// Independent uniform coordinates in the finite box.
    #[default]
    Uniform,
    /// One native Latin design per batch, with explicit scrambling, strength, and quality controls.
    LatinHypercube(LatinHypercubeOptions),
}

/// Limits and diagnostics for uniform or Latin box sampling.
/// The defaults are 1000 batches and no proposal cap, as in Python `random_sample`. The batch limit bounds the work of a region with a tiny acceptance rate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoxRegionSamplingOptions {
    /// Positive maximum number of proposal batches. Each batch contains the original target row count.
    pub max_iterations: usize,
    /// Hard total proposed-row cap, including rejected rows. None leaves this cap disabled.
    /// A cap bounds the number of criterion evaluations exactly. This matters for an expensive criterion.
    pub max_proposals: Option<usize>,
    /// Retain all proposed rows and their region labels, including unused accepted rows in the last batch.
    pub retain_history: bool,
}

impl Default for BoxRegionSamplingOptions {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            max_proposals: None,
            retain_history: false,
        }
    }
}

/// Accepted samples and optional evidence for complete Latin proposal searches.
#[derive(Debug, Clone, Serialize)]
pub struct BoxRegionSamplingResult {
    /// Accepted rows, actual work counts, and optional region history.
    pub sampling: SamplingResult,
    /// One complete Latin result per evaluated batch when the Latin method requests its own history.
    /// Uniform sampling and disabled Latin history return None.
    pub latin_batches: Option<Vec<LatinHypercubeResult>>,
}

/// Draw uniform or Latin box batches and retain rows accepted by an optional mutable region criterion.
///
/// The finite validated box determines the coordinate width. `count` is the target accepted row count.
/// Each iteration proposes `count` rows, shortened only by the remaining optional proposal budget.
/// A criterion returns one Boolean per proposed row. None accepts all proposed rows.
/// Retain accepted rows in proposal order and truncate the last batch to the remaining target.
/// A zero target validates options, returns an empty design, and makes no random draws or criterion calls.
///
/// The result always holds exactly `count` rows.
/// If `max_iterations` batches end first, the function returns a numerical error that starts with
/// "maximum iterations reached". If `max_proposals` ends first, the error starts with "proposal limit reached".
/// Both errors return no partial sample, because a partial sample would not follow the requested distribution.
/// Such an error does not prove that the region is empty. It shows that the limits ended the search.
/// Invalid settings return input errors. Criterion shape failures return evaluation errors; callback errors propagate unchanged.
/// Neither criterion nor random generator needs a global state, thread-safety bound, or static lifetime.
///
/// Uniform proposals give rejection sampling on the selected region when its criterion is deterministic and has positive volume.
/// Latin proposals stratify each original batch. Rejection, truncation, and combining batches can remove final Latin or orthogonal-array balance.
/// Optional Latin history retains candidate-quality evidence separately from optional proposal membership history.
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
        let batch_count = count.min(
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

/// Validate a finite sample-major buffer size before allocating accepted rows or retained proposal history.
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
