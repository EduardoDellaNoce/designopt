//! Independently estimate the accepted fraction inside a returned solution space.
//! Uniform box draws give conditional in-region evidence, not a feasibility certificate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::components::ComponentLayout;
use designopt_core::{DesignBox, DesignEvaluator, DesignOptError, Result, sample_box};
use designopt_regions::{CandidateRegion, Region};
use ndarray::{Array1, Array2, Axis};
use rand::Rng;
use serde::Serialize;

/// Borrow a box or a product of component regions for validation sampling.
pub enum PurityRegion<'a> {
    /// Classify full-design coordinates in one inclusive box.
    Box(&'a DesignBox),
    /// Require membership in every component using the complete coordinate layout.
    Components {
        /// One region per layout group.
        regions: &'a [Region],
        /// Complete mapping from local coordinates to full designs.
        layout: &'a ComponentLayout,
    },
}

/// Independent sampled evidence with a 95 percent Wilson score interval.
#[derive(Debug, Clone, Serialize)]
pub struct SolutionSpacePurityEstimate {
    /// Uniform draws attempted from the supplied sampling box.
    pub draw_count: usize,
    /// Draws inside the region product and submitted to the evaluator.
    pub in_region_count: usize,
    /// Evaluated rows satisfying every performance and physical deficit.
    pub accepted_count: usize,
    /// Inside draws only, with one full design per row.
    pub design_samples: Array2<f64>,
    /// Acceptance labels aligned with design_samples.
    pub labels: Array1<bool>,
    /// Accepted count divided by in-region count; unavailable without inside draws.
    pub empirical_purity: Option<f64>,
    /// Lower and upper 95 percent Wilson bounds; unavailable without inside draws.
    pub purity_interval: Option<(f64, f64)>,
}

/// Draw finite designs uniformly from a box and evaluate only in-region rows.
///
/// The sampling box and region must have matching dimensions. Component layouts must
/// contain one complete coordinate group per region. sample_count=0 returns None
/// after these configuration checks, without draws or evaluator calls.
/// Positive counts return inside designs, acceptance labels, counts, and an optional
/// purity estimate. No inside draw leaves purity and interval unavailable.
/// Both deficit groups must be nonpositive for acceptance; negative infinity is
/// inactive and positive infinity rejects a row. The caller owns the RNG and seed.
///
/// Conditional uniform draws estimate the accepted fraction of the part of the
/// region covered by sampling_box. The Wilson interval uses z=1.959963984540054.
/// Its binomial model assumes independent draws and fixed acceptance decisions.
pub fn estimate_solution_space_purity(
    evaluator: &mut impl DesignEvaluator,
    region: PurityRegion<'_>,
    sampling_box: &DesignBox,
    sample_count: usize,
    rng: &mut impl Rng,
) -> Result<Option<SolutionSpacePurityEstimate>> {
    match &region {
        PurityRegion::Box(bounds) if bounds.dimension() != sampling_box.dimension() => {
            return Err(DesignOptError::InvalidInput(
                "purity region and sampling box dimensions differ".into(),
            ));
        }
        PurityRegion::Components { regions, layout }
            if layout.dimension() != sampling_box.dimension()
                || regions.len() != layout.indices().len()
                || regions
                    .iter()
                    .zip(layout.indices())
                    .any(|(candidate, indices)| {
                        candidate.bounds().dimension() != indices.len()
                    }) =>
        {
            return Err(DesignOptError::InvalidInput(
                "purity component layout, regions and sampling box must align".into(),
            ));
        }
        _ => {}
    }
    if sample_count == 0 {
        return Ok(None);
    }
    let draws = sample_box(sampling_box, sample_count, rng)?;
    let inside = match region {
        PurityRegion::Box(bounds) => bounds.contains(draws.view())?,
        PurityRegion::Components { regions, layout } => {
            let mut inside = Array1::from_elem(sample_count, true);
            for (candidate, indices) in regions.iter().zip(layout.indices()) {
                let local = draws.select(Axis(1), indices);
                let labels = candidate
                    .classify(local.view())
                    .map_err(|error| {
                        DesignOptError::Evaluation(format!("purity membership failed: {error}"))
                    })?
                    .is_inside;
                for (all, component) in inside.iter_mut().zip(labels) {
                    *all &= component;
                }
            }
            inside
        }
    };
    let indices: Vec<usize> = inside
        .iter()
        .enumerate()
        .filter_map(|(index, inside)| inside.then_some(index))
        .collect();
    let designs = draws.select(Axis(0), &indices);
    let count = designs.nrows();
    let mut labels = Array1::from_elem(count, false);
    let mut empirical_purity = None;
    let mut purity_interval = None;
    if count > 0 {
        let evaluation = evaluator.evaluate(designs.view())?;
        if evaluation.n_samples() != count {
            return Err(DesignOptError::Evaluation(
                "purity evaluator must return one row per inside draw".into(),
            ));
        }
        for row in 0..count {
            labels[row] = evaluation
                .performance_deficit()
                .row(row)
                .iter()
                .all(|value| *value <= 0.0)
                && evaluation
                    .physical_feasibility_deficit()
                    .row(row)
                    .iter()
                    .all(|value| *value <= 0.0);
        }
        let accepted = labels.iter().filter(|label| **label).count();
        let purity = accepted as f64 / count as f64;
        let z = 1.959963984540054_f64;
        let z_squared = z * z;
        let n = count as f64;
        let denominator = 1.0 + z_squared / n;
        let center = (purity + z_squared / (2.0 * n)) / denominator;
        let half_width =
            z * (purity * (1.0 - purity) / n + z_squared / (4.0 * n * n)).sqrt() / denominator;
        empirical_purity = Some(purity);
        purity_interval = Some((
            (center - half_width).max(0.0),
            (center + half_width).min(1.0),
        ));
    }
    Ok(Some(SolutionSpacePurityEstimate {
        draw_count: sample_count,
        in_region_count: count,
        accepted_count: labels.iter().filter(|label| **label).count(),
        design_samples: designs,
        labels,
        empirical_purity,
        purity_interval,
    }))
}
