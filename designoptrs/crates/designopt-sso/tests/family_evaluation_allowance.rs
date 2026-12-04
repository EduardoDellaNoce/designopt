//! Protect the checked design of a family cost search that reaches its evaluation allowance.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_sso::family::{
    AssignmentScheme, ContinuousSearchOptions, FamilyGeometry, FamilyOptimizationOptions,
    FamilyTermination, SearchOutcome, optimize_product_family,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// A cost search that reaches its evaluation allowance still checks its start and keeps the valid start.
#[test]
fn allowance_limited_cost_search_keeps_a_checked_design() {
    // The constraint `2.5 - x <= 0` admits the start 2.5. 10 evaluations is the largest allowance that SQP still
    // exceeds, because its final stationarity check reuses the derivatives of the last sweep.
    let boxes = [
        DesignBox::new(array![1.0], array![3.0]).unwrap(),
        DesignBox::new(array![2.0], array![4.0]).unwrap(),
    ];
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            maximum_evaluations: Some(10),
            ..FamilyOptimizationOptions::default().continuous
        },
        feasibility_tolerance: 0.0,
        ..Default::default()
    };
    let mut constraint = |design: ArrayView1<'_, f64>| Ok(vec![2.5 - design[0]]);
    let result = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        Some(&[AssignmentScheme::new(vec![0, 0]).unwrap()]),
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        |design, _| Ok(design.sum()),
        Some(&mut constraint),
        None,
    )
    .unwrap();
    let best = result.best.expect("a checked family design");
    assert_eq!(best.outcome, SearchOutcome::Feasible);
    assert_eq!(best.termination, FamilyTermination::EvaluationLimit);
    let cost = best.cost.expect("a checked cost");
    assert!((2.5..=3.0).contains(&cost));
}
