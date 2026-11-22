//! Independent purity draws inside the region and keeps unavailable evidence separate from finite binomial estimates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, PlanarCut, PlanarRegion, Region, RegionSamplingOptions,
    RegionSamplingTermination,
};
use designopt_sso::components::ComponentLayout;
use designopt_sso::purity::{
    PurityRegion, estimate_solution_space_purity, estimate_solution_space_purity_with_sampling,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// All accepted draws give a finite Wilson lower bound; a zero request calls no evaluator.
/// It protects against a zero-width interval for an all-valid sample and against evaluator calls without draws.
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
    let result =
        estimate_solution_space_purity(&mut good, PurityRegion::Box(&bounds), 5, &mut rng)?
            .unwrap();
    let z = 1.959963984540054_f64;
    assert_eq!(result.draw_count, 5);
    assert_eq!(result.accepted_count, 5);
    assert_eq!(result.empirical_purity, Some(1.0));
    let (lower, upper) = result.purity_interval.unwrap();
    assert!((lower - 5.0 / (5.0 + z * z)).abs() < 1e-14 && upper == 1.0);
    let mut forbidden = |_rows: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        panic!("empty estimate evaluated")
    };
    assert!(
        estimate_solution_space_purity(&mut forbidden, PurityRegion::Box(&bounds), 0, &mut rng)?
            .is_none()
    );
    Ok(())
}

/// Every draw of a component product lies inside every component, and every method gets all its draws.
///
/// It protects against draws from a box around the regions, which put only a share of the draws
/// inside a planar region and evaluate a different number of rows for each method.
#[test]
fn component_purity_draws_every_row_inside_every_component() -> Result<()> {
    let unit = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    // The planar component keeps x + y >= 1.5, a small corner of its square.
    let planar = Region::Planar(
        PlanarRegion::new(
            unit.clone(),
            vec![PlanarCut::new(array![0.75, 0.75], array![1.0, 1.0], array![1.0, 1.0]).unwrap()],
        )
        .unwrap(),
    );
    let line = DesignBox::new(array![0.0], array![1.0])?;
    let interval = Region::BoundingBox(
        BoundingBoxRegion::from_box(line, DesignBox::new(array![0.5], array![1.0])?).unwrap(),
    );
    let regions = vec![planar, interval];
    let layout = ComponentLayout::new(vec![vec![0, 2], vec![1]], 3)?;
    let mut model = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_shape_fn((rows.nrows(), 1), |(row, _)| {
                if rows[[row, 1]] < 0.75 {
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
        64,
        &mut ChaCha8Rng::seed_from_u64(7),
    )?
    .unwrap();
    assert_eq!(result.draw_count, 64);
    assert_eq!(result.design_samples.nrows(), 64);
    assert_eq!(
        result.sampling_termination,
        RegionSamplingTermination::Complete
    );
    assert!(result.proposal_count >= 64);
    let planar_rows = result.design_samples.select(ndarray::Axis(1), &[0, 2]);
    let interval_rows = result.design_samples.select(ndarray::Axis(1), &[1]);
    assert!(
        regions[0]
            .inside_labels(planar_rows.view())
            .unwrap()
            .iter()
            .all(|x| *x)
    );
    assert!(
        regions[1]
            .inside_labels(interval_rows.view())
            .unwrap()
            .iter()
            .all(|x| *x)
    );
    for (row, label) in result.design_samples.rows().into_iter().zip(&result.labels) {
        assert_eq!(*label, row[1] < 0.75);
    }
    Ok(())
}

/// A component region without volume cannot be filled within the sampler limit, so the estimate is unavailable.
/// It protects against a purity reported from fewer draws than requested.
#[test]
fn unsampleable_component_gives_no_draws_and_no_purity() -> Result<()> {
    let unit = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    // Two opposite cuts keep only the line x + y = 1, which uniform proposals never hit.
    let line = Region::Planar(
        PlanarRegion::new(
            unit,
            vec![
                PlanarCut::new(array![0.5, 0.5], array![1.0, 1.0], array![1.0, 1.0]).unwrap(),
                PlanarCut::new(array![0.5, 0.5], array![-1.0, -1.0], array![1.0, 1.0]).unwrap(),
            ],
        )
        .unwrap(),
    );
    let layout = ComponentLayout::new(vec![vec![0, 1]], 2)?;
    let mut forbidden = |_rows: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        panic!("an unsampleable region must not be evaluated")
    };
    let result = estimate_solution_space_purity(
        &mut forbidden,
        PurityRegion::Components {
            regions: &[line],
            layout: &layout,
        },
        4,
        &mut ChaCha8Rng::seed_from_u64(3),
    )?
    .unwrap();
    assert_eq!(result.draw_count, 0);
    assert_eq!(result.labels, Array1::from_elem(0, false));
    assert!(result.empirical_purity.is_none() && result.purity_interval.is_none());
    assert_eq!(
        result.sampling_termination,
        RegionSamplingTermination::BatchLimit
    );
    Ok(())
}

/// A caller-set proposal cap stops the sampling of an unsampleable component at that cap.
/// It protects against purity validation that ignores the caller's sampler limits and tests
/// `1000 * sample_count` rows before it reports the unavailable estimate.
#[test]
fn caller_proposal_cap_bounds_component_purity_sampling() -> Result<()> {
    let unit = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    // Two opposite cuts keep only the line x + y = 1, which uniform proposals never hit.
    let line = Region::Planar(
        PlanarRegion::new(
            unit,
            vec![
                PlanarCut::new(array![0.5, 0.5], array![1.0, 1.0], array![1.0, 1.0]).unwrap(),
                PlanarCut::new(array![0.5, 0.5], array![-1.0, -1.0], array![1.0, 1.0]).unwrap(),
            ],
        )
        .unwrap(),
    );
    let layout = ComponentLayout::new(vec![vec![0, 1]], 2)?;
    let mut forbidden = |_rows: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        panic!("an unsampleable region must not be evaluated")
    };
    let sampling = RegionSamplingOptions {
        maximum_evaluations: Some(40),
        ..RegionSamplingOptions::default()
    };
    let result = estimate_solution_space_purity_with_sampling(
        &mut forbidden,
        PurityRegion::Components {
            regions: &[line],
            layout: &layout,
        },
        4,
        &mut ChaCha8Rng::seed_from_u64(3),
        &sampling,
    )?
    .unwrap();
    assert_eq!(result.draw_count, 0);
    assert!(result.empirical_purity.is_none() && result.purity_interval.is_none());
    assert!(result.proposal_count <= 40);
    assert_eq!(
        result.sampling_termination,
        RegionSamplingTermination::ProposalLimit
    );
    Ok(())
}
