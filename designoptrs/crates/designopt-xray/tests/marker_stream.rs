//! Check that the Random violation markers draw from their own stream and never change the samples.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignEvaluation;
use designopt_xray::{
    JobControl, MarkerCriterion, ProjectionResult, XRayConfig, XRayDomain, XRayEvaluation,
    compute_projections, demo,
};
use ndarray::{Array2, ArrayView2};

/// Compute the projections of the three-variable demo domain with `criterion` and seed 11.
///
/// The model violates both performance quantities by 1 in every row, so every row is bad and
/// both quantities are candidates of the Random criterion. Each pair has 20 samples.
fn always_violated_run(criterion: MarkerCriterion) -> ProjectionResult {
    let mut config: XRayConfig = demo::configuration().unwrap();
    config.samples_per_pair = 20;
    config.batch_size = 20;
    config.marker_criterion = Some(criterion);
    let domain = XRayDomain::new(config).unwrap();
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        designopt_xray::Result::Ok(XRayEvaluation::deficits(DesignEvaluation::new(
            Array2::ones((samples.nrows(), 2)),
            Array2::zeros((samples.nrows(), 0)),
        )?))
    };
    compute_projections(&domain, &mut model, 11, &JobControl::new(30.0).unwrap()).unwrap()
}

/// With one seed, the Worst and the Random criteria give equal samples in every pair, and two runs
/// with the Random criterion give equal markers.
///
/// Fixture: the demo domain (three variables, so several drawn pairs) with a model that violates
/// both quantities in every row, seed 11. The Random markers must select both quantities, so the
/// test shows that the criterion draws. Samples are compared exactly.
///
/// Regression: a marker draw on the sampling stream. Before, the Random criterion drew its
/// markers from the sample stream after the samples of each pair, so the samples of every later
/// pair differed from those of the Worst criterion.
#[test]
fn random_markers_leave_the_projection_samples_unchanged() {
    let worst = always_violated_run(MarkerCriterion::Worst);
    let random = always_violated_run(MarkerCriterion::Random);
    let repeated = always_violated_run(MarkerCriterion::Random);
    assert!(worst.projections.len() > 1);
    assert_eq!(worst.projections.len(), random.projections.len());
    let mut selected = [false; 2];
    for ((worst, random), repeated) in worst
        .projections
        .iter()
        .zip(&random.projections)
        .zip(&repeated.projections)
    {
        let (worst, random, repeated) = (worst.arrays(), random.arrays(), repeated.arrays());
        assert_eq!(worst.samples, random.samples);
        assert!(worst.violated_requirement.iter().all(|&m| m == Some(0)));
        assert_eq!(random.violated_requirement, repeated.violated_requirement);
        for marker in random.violated_requirement.iter() {
            selected[marker.expect("every row is bad and marked")] = true;
        }
    }
    assert_eq!(selected, [true, true]);
}
