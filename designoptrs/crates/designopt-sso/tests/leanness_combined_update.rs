//! Leanness applies the accepted cuts of an exact-mask component in one combined update.
//!
//! These tests protect the contract of the combined update: it keeps every kept design, it gives the
//! regions of one update per exclusion, and the run records count the updates of each kind.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{CandidateRegion, CornerRemovalRegion, PlanarRegion, Region};
use designopt_sso::LeannessPolicy;
use designopt_sso::components::*;
use ndarray::{Array1, Array2, ArrayView2, array};

/// Two planar and corner components in the unit square, with kept rows near the center and
/// removable rows near the corners.
fn leanness_fixture() -> (Vec<Region>, ComponentLayout, ComponentTrimData) {
    let square = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let regions = vec![
        Region::Planar(PlanarRegion::new(square.clone(), Vec::new()).unwrap()),
        Region::CornerRemoval(CornerRemovalRegion::new(square, Vec::new()).unwrap()),
    ];
    let layout = ComponentLayout::new(vec![vec![0, 1], vec![2, 3]], 4).unwrap();
    let samples = array![
        [0.45, 0.50, 0.50, 0.45],
        [0.55, 0.45, 0.45, 0.55],
        [0.50, 0.55, 0.55, 0.50],
        [0.05, 0.10, 0.95, 0.90],
        [0.90, 0.05, 0.10, 0.95],
        [0.95, 0.95, 0.05, 0.10],
        [0.10, 0.90, 0.90, 0.05],
    ];
    let rows = samples.nrows();
    let useful = Array1::from_shape_fn(rows, |row| row < 3);
    let data = ComponentTrimData {
        acceptable: useful.clone(),
        score: Array1::from_shape_fn(rows, |row| row as f64),
        is_auxiliary: Array1::from_elem(rows, false),
        useful,
        samples,
    };
    (regions, layout, data)
}

/// The combined update keeps every kept design and gives the regions of one update per exclusion.
/// It protects against a deferred update that loses a protected row or changes the returned geometry.
/// Regression: DesignOptRs combines leanness updates by default, unlike DesignOptPy, whose default
/// `defer_leanness_updates = False` applies one update per exclusion.
#[test]
fn combined_leanness_update_keeps_kept_designs() {
    let (regions, layout, data) = leanness_fixture();
    let combined = make_components_lean(
        &regions,
        &layout,
        &data,
        &ComponentTrimmingOptions {
            defer_leanness_updates: true,
            ..ComponentTrimmingOptions::default()
        },
    )
    .unwrap();
    // The default applies one update per exclusion.
    let per_removal = make_components_lean(
        &regions,
        &layout,
        &data,
        &ComponentTrimmingOptions::default(),
    )
    .unwrap();
    assert!(combined.search_complete);
    assert_eq!(combined.combined_updates, 2);
    assert_eq!(combined.per_removal_updates, 0);
    assert_eq!(combined.combined_update_fallbacks, 0);
    assert_eq!(per_removal.combined_updates, 0);
    assert!(per_removal.per_removal_updates > 0);
    assert!(combined.cuts_applied > 0);
    assert_eq!(combined.cuts_applied, per_removal.cuts_applied);
    assert_eq!(combined.is_inside, per_removal.is_inside);
    assert_eq!(combined.residual_removals, per_removal.residual_removals);
    assert_eq!(combined.measure, per_removal.measure);
    for (first, second) in combined
        .candidate_regions
        .iter()
        .zip(&per_removal.candidate_regions)
    {
        match (first, second) {
            (Region::Planar(a), Region::Planar(b)) => assert_eq!(a.cuts(), b.cuts()),
            (Region::CornerRemoval(a), Region::CornerRemoval(b)) => assert_eq!(a.cuts(), b.cuts()),
            _ => panic!("leanness changed a region class"),
        }
    }
    // Every protected row stays inside every returned component.
    for (component, indices) in layout.indices().iter().enumerate() {
        let local = data.samples.select(ndarray::Axis(1), indices);
        let inside = combined.candidate_regions[component]
            .inside_labels(local.view())
            .unwrap();
        assert!((0..3).all(|row| inside[row]));
    }
    assert!((0..3).all(|row| combined.is_inside[row]));
}

/// A component run records the leanness update counts of each iteration and of the whole run.
/// It protects against counters that do not reach the iteration records or the run totals.
#[test]
fn component_run_records_leanness_update_counts() -> Result<()> {
    let square = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let domain = DesignBox::new(Array1::zeros(4), Array1::ones(4))?;
    let layout = ComponentLayout::new(vec![vec![0, 1], vec![2, 3]], 4)?;
    let initial = vec![
        Region::Planar(
            PlanarRegion::from_box(
                square.clone(),
                DesignBox::new(array![0.3, 0.3], array![0.7, 0.7])?,
                Vec::new(),
            )
            .unwrap(),
        ),
        Region::CornerRemoval(
            CornerRemovalRegion::from_box(
                square.clone(),
                DesignBox::new(array![0.3, 0.3], array![0.7, 0.7])?,
                Vec::new(),
            )
            .unwrap(),
        ),
    ];
    // Designs near the center are good; designs far from it are bad.
    let mut model = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_shape_fn((rows.nrows(), 1), |(row, _)| {
                rows.row(row).iter().map(|x| (x - 0.5).powi(2)).sum::<f64>() - 0.12
            }),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    let result = optimize_components_seeded(
        &mut model,
        &initial,
        &domain,
        &layout,
        &ComponentSsoOptions {
            number_samples: 40,
            maximum_exploration_iterations: Some(2),
            maximum_consolidation_iterations: Some(2),
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            apply_leanness: LeannessPolicy::Always,
            retain_iterations: true,
            retain_trimming: true,
            ..Default::default()
        },
        5,
    )?;
    let mut totals = [0_usize; 3];
    let mut ran = false;
    for record in &result.iterations {
        if let Some(combined) = record.leanness_combined_updates {
            ran = true;
            totals[0] += combined;
            totals[1] += record.leanness_per_removal_updates.unwrap();
            totals[2] += record.leanness_combined_update_fallbacks.unwrap();
        } else {
            assert!(record.leanness_per_removal_updates.is_none());
            assert!(record.leanness_combined_update_fallbacks.is_none());
        }
    }
    assert!(ran, "leanness must run in this fixture");
    let final_counts = result.final_leanness.as_ref().map_or([0; 3], |lean| {
        [
            lean.combined_updates,
            lean.per_removal_updates,
            lean.combined_update_fallbacks,
        ]
    });
    assert_eq!(
        result.leanness_combined_updates,
        Some(totals[0] + final_counts[0])
    );
    assert_eq!(
        result.leanness_per_removal_updates,
        Some(totals[1] + final_counts[1])
    );
    assert_eq!(
        result.leanness_combined_update_fallbacks,
        Some(totals[2] + final_counts[2])
    );
    Ok(())
}
