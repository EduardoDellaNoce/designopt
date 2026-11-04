//! Independent purity keeps unavailable evidence separate from finite binomial estimates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{BoundingBoxRegion, Region};
use designopt_sso::components::ComponentLayout;
use designopt_sso::purity::{PurityRegion, estimate_solution_space_purity};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// All accepted draws give a finite Wilson lower bound; zero/empty draws call no evaluator.
#[test]
fn purity_counts_and_wilson_interval_keep_unavailable_cases_explicit() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut good = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((rows.nrows(), 1), -1.0),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    let result = estimate_solution_space_purity(
        &mut good,
        PurityRegion::Box(&bounds),
        &bounds,
        5,
        &mut rng,
    )?
    .unwrap();
    let z = 1.959963984540054_f64;
    assert_eq!(result.accepted_count, 5);
    assert_eq!(result.empirical_purity, Some(1.0));
    let (lower, upper) = result.purity_interval.unwrap();
    assert!((lower - 5.0 / (5.0 + z * z)).abs() < 1e-14 && (upper - 1.0).abs() < 1e-14);
    let mut forbidden = |_rows: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        panic!("empty estimate evaluated")
    };
    assert!(
        estimate_solution_space_purity(
            &mut forbidden,
            PurityRegion::Box(&bounds),
            &bounds,
            0,
            &mut rng
        )?
        .is_none()
    );
    let outside = DesignBox::new(array![2.0], array![3.0])?;
    let empty = estimate_solution_space_purity(
        &mut forbidden,
        PurityRegion::Box(&outside),
        &bounds,
        5,
        &mut rng,
    )?
    .unwrap();
    assert_eq!(empty.in_region_count, 0);
    assert!(empty.empirical_purity.is_none() && empty.purity_interval.is_none());
    Ok(())
}

/// Product membership filters every coordinate group before acceptance evaluation.
#[test]
fn component_product_purity_evaluates_only_joint_inside_draws() -> Result<()> {
    let unit = DesignBox::new(array![0.0], array![1.0])?;
    let sampling = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let regions = vec![
        Region::BoundingBox(
            BoundingBoxRegion::from_box(unit.clone(), DesignBox::new(array![0.0], array![0.5])?)
                .unwrap(),
        ),
        Region::BoundingBox(
            BoundingBoxRegion::from_box(unit, DesignBox::new(array![0.5], array![1.0])?).unwrap(),
        ),
    ];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let mut model = |rows: ArrayView2<'_, f64>| {
        assert!(
            rows.rows()
                .into_iter()
                .all(|row| row[0] <= 0.5 && row[1] >= 0.5)
        );
        DesignEvaluation::new(
            Array2::from_shape_fn((rows.nrows(), 1), |(row, _)| {
                if rows[[row, 0]] < 0.25 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            }),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    let result = estimate_solution_space_purity(
        &mut model,
        PurityRegion::Components {
            regions: &regions,
            layout: &layout,
        },
        &sampling,
        64,
        &mut ChaCha8Rng::seed_from_u64(7),
    )?
    .unwrap();
    assert!(result.in_region_count > 0);
    for (row, label) in result.design_samples.rows().into_iter().zip(result.labels) {
        assert_eq!(label, row[0] < 0.25);
    }
    Ok(())
}
