//! Estimate the fraction of valid designs inside a returned solution space.
//!
//! An optimizer reports its own sampled purity, which steers its growth and trimming. This module draws
//! new designs, independent of the run, to check the returned region. Uniform draws inside the region
//! estimate the volume fraction of valid designs in it. The result is sampled evidence, not a
//! feasibility certificate.
//!
//! A component product draws each component inside its own region with
//! [`designopt_regions::sample_region`]. Native regions use rejection sampling. A custom region can use
//! its own direct sampler. Drawing from a box around a planar or corner region instead would place only
//! a share of the draws inside, and that share falls with the dimension. Rejection draws are independent
//! and uniform when each component sampling box contains its region. The volume-fraction meaning needs
//! independent uniform draws over each complete region.
//!
//! The interval is the Wilson score interval ([`designopt_regions::wilson_interval`]). It stays inside
//! `[0, 1]` and keeps a positive width when every draw is valid. Its binomial model assumes independent
//! uniform draws and fixed labels.
//!
//! Purity is a volume fraction, so a thin bad layer at the region boundary gets few draws.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::components::ComponentLayout;
use designopt_core::{DesignBox, DesignEvaluator, DesignOptError, Result, sample_box};
use designopt_regions::{
    CandidateRegion, Region, RegionError, RegionSamplingOptions, RegionSamplingTermination,
    sample_region, wilson_interval,
};
use ndarray::{Array1, Array2};
use rand::Rng;
use serde::Serialize;

/// Borrow a box or a product of component regions for validation sampling.
pub enum PurityRegion<'a> {
    /// Draw full designs uniformly in one inclusive box.
    Box(&'a DesignBox),
    /// Draw each component uniformly inside its own region, using the complete coordinate layout.
    Components {
        /// One region per layout group.
        regions: &'a [Region],
        /// Complete mapping from local coordinates to full designs.
        layout: &'a ComponentLayout,
    },
}

/// Sampled purity of a region with a 95 percent Wilson score interval.
#[derive(Debug, Clone, Serialize)]
pub struct SolutionSpacePurityEstimate {
    /// Independent uniform draws inside the region, all evaluated. Zero when a component region
    /// could not be sampled within the sampler limit.
    pub draw_count: usize,
    /// Evaluated draws that are valid designs: every performance and physical feasibility deficit is nonpositive.
    pub accepted_count: usize,
    /// Evaluated draws, one full design per row.
    pub design_samples: Array2<f64>,
    /// Valid-design label of each row of `design_samples`.
    pub labels: Array1<bool>,
    /// Accepted count divided by draw count; unavailable without draws.
    pub empirical_purity: Option<f64>,
    /// Lower and upper 95 percent Wilson bounds; unavailable without draws.
    pub purity_interval: Option<(f64, f64)>,
    /// Membership rows that rejection sampling tested inside the component sampling boxes.
    /// A box region draws directly and tests no row.
    pub proposal_count: usize,
    /// `Complete`, or the sampler limit that left a component region without its draws.
    pub sampling_termination: RegionSamplingTermination,
}

/// Draw finite designs uniformly inside a region and estimate the fraction of valid designs.
///
/// A box draws `sample_count` rows uniformly from itself. A component product draws `sample_count` rows
/// inside each component region with the default sampler options (at most 1000 proposal batches), one
/// component at a time, and assembles full designs through the layout. A draw is a valid design when
/// every performance and physical feasibility deficit is nonpositive: negative infinity is inactive, and
/// positive infinity rejects the row. [`estimate_solution_space_purity_with_sampling`] sets other sampler
/// limits.
///
/// Returns `None` for `sample_count = 0`, after the layout checks and without evaluator calls. A
/// component region that the sampler cannot fill gives `draw_count = 0`, no evaluator call, no purity,
/// and the sampler limit in `sampling_termination`.
///
/// # Errors
///
/// - `InvalidInput` for a partial layout (`ComponentLayout::new_partial`), or for regions that do not
///   match the layout groups in count and width.
/// - `Evaluation` when the sampler fails for another reason than its limit, or when the evaluator
///   returns another row count. Evaluator errors propagate.
/// - `Numerical` when the Wilson interval is unavailable.
pub fn estimate_solution_space_purity(
    evaluator: &mut impl DesignEvaluator,
    region: PurityRegion<'_>,
    sample_count: usize,
    rng: &mut impl Rng,
) -> Result<Option<SolutionSpacePurityEstimate>> {
    estimate_solution_space_purity_with_sampling(
        evaluator,
        region,
        sample_count,
        rng,
        &RegionSamplingOptions::default(),
    )
}

/// Estimate purity as [`estimate_solution_space_purity`] does, with caller limits of the component sampler.
///
/// Each component draws its `sample_count` rows with [`designopt_regions::sample_region`] and `sampling`.
/// `maximum_evaluations` and `maximum_batches` bound the membership rows that one component tests, and
/// `maximum_refill_batch_size` bounds the proposal rows of one batch. A box region ignores `sampling`.
/// `RegionSamplingOptions::default()` gives the results of [`estimate_solution_space_purity`].
///
/// With acceptance share `p` of the sampling box, one component tests about `sample_count / p` rows. A
/// region of very small share can reach the default limit of `1000 * sample_count` rows. A lower cap
/// stops such a region earlier, with the limit in `sampling_termination` and no evaluator call. Another
/// batch size or cap changes how many random numbers the sampler draws, so the draws of a seeded run
/// change with it.
///
/// # Errors
///
/// The errors of [`estimate_solution_space_purity`].
pub fn estimate_solution_space_purity_with_sampling(
    evaluator: &mut impl DesignEvaluator,
    region: PurityRegion<'_>,
    sample_count: usize,
    rng: &mut impl Rng,
    sampling: &RegionSamplingOptions,
) -> Result<Option<SolutionSpacePurityEstimate>> {
    if let PurityRegion::Components { layout, .. } = &region {
        crate::components::require_complete_layout(layout)?;
    }
    if let PurityRegion::Components { regions, layout } = &region
        && (regions.len() != layout.indices().len()
            || regions
                .iter()
                .zip(layout.indices())
                .any(|(candidate, indices)| candidate.bounds().dimension() != indices.len()))
    {
        return Err(DesignOptError::InvalidInput(
            "purity component layout and regions must align".into(),
        ));
    }
    if sample_count == 0 {
        return Ok(None);
    }
    let mut proposal_count = 0;
    let designs = match region {
        PurityRegion::Box(bounds) => sample_box(bounds, sample_count, rng)?,
        PurityRegion::Components { regions, layout } => {
            let mut designs = Array2::zeros((sample_count, layout.dimension()));
            for (candidate, indices) in regions.iter().zip(layout.indices()) {
                match sample_region(candidate, sample_count, rng, sampling) {
                    Ok(draws) => {
                        proposal_count += draws.attempted_count;
                        for (local, &global) in indices.iter().enumerate() {
                            designs
                                .column_mut(global)
                                .assign(&draws.samples.column(local));
                        }
                    }
                    Err(RegionError::SamplingLimit {
                        limit,
                        attempted_count,
                        ..
                    }) => {
                        return Ok(Some(SolutionSpacePurityEstimate {
                            draw_count: 0,
                            accepted_count: 0,
                            design_samples: Array2::zeros((0, layout.dimension())),
                            labels: Array1::from_elem(0, false),
                            empirical_purity: None,
                            purity_interval: None,
                            proposal_count: proposal_count + attempted_count,
                            sampling_termination: limit,
                        }));
                    }
                    Err(error) => {
                        return Err(DesignOptError::Evaluation(format!(
                            "purity sampling failed: {error}"
                        )));
                    }
                }
            }
            designs
        }
    };
    let evaluation = evaluator.evaluate(designs.view())?;
    if evaluation.n_samples() != sample_count {
        return Err(DesignOptError::Evaluation(
            "purity evaluator must return one row per draw".into(),
        ));
    }
    let labels = Array1::from_shape_fn(sample_count, |row| {
        evaluation
            .performance_deficit()
            .row(row)
            .iter()
            .all(|value| *value <= 0.0)
            && evaluation
                .physical_feasibility_deficit()
                .row(row)
                .iter()
                .all(|value| *value <= 0.0)
    });
    let accepted_count = labels.iter().filter(|label| **label).count();
    let purity_interval = wilson_interval(accepted_count, sample_count, 0.95).map_err(|error| {
        DesignOptError::Numerical(format!("purity interval is unavailable: {error}"))
    })?;
    Ok(Some(SolutionSpacePurityEstimate {
        draw_count: sample_count,
        accepted_count,
        design_samples: designs,
        labels,
        empirical_purity: Some(accepted_count as f64 / sample_count as f64),
        purity_interval: Some(purity_interval),
        proposal_count,
        sampling_termination: RegionSamplingTermination::Complete,
    }))
}
