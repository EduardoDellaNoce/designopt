//! Protect the final processing times of box and component runs and their place in the run time.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use designopt_sso::{BoxSsoOptions, FinalizationTimings, LeannessPolicy, optimize_box_seeded};
use ndarray::{Array2, ArrayView2, Axis, array};

/// Return the disk performance deficit `x1^2 + x2^2 - 0.5` without physical requirements.
fn disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Check the final processing times of one run against its run time and its iteration times.
/// Inputs: the final processing times, the policy of the run, the run time, and the sum of the iteration totals.
/// The final leanness time is a measured, finite duration within the final processing exactly when leanness ran.
fn assert_finalization(
    timings: &FinalizationTimings,
    leanness: LeannessPolicy,
    elapsed_seconds: f64,
    iteration_seconds: f64,
) {
    assert!(
        timings.total.is_finite() && timings.total >= 0.0,
        "{timings:?}"
    );
    match leanness {
        LeannessPolicy::Never => assert_eq!(timings.leanness, None),
        _ => {
            let seconds = timings.leanness.expect("final leanness ran");
            assert!(seconds.is_finite() && seconds >= 0.0, "{timings:?}");
            assert!(seconds <= timings.total, "{timings:?}");
        }
    }
    assert!(elapsed_seconds >= timings.total, "{timings:?}");
    assert!(elapsed_seconds >= iteration_seconds, "{timings:?}");
}

/// Box and component runs time their final processing and their final leanness apart from the iterations.
///
/// The disk fixture runs 2 + 2 iterations of 20 samples with final leanness (`Always`) and without it (`Never`).
/// Regression: final leanness time hides inside an untimed tail of the run.
#[test]
fn finalization_timings_separate_final_leanness() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    for leanness in [LeannessPolicy::Always, LeannessPolicy::Never] {
        let options = BoxSsoOptions {
            number_samples: 20,
            maximum_exploration_iterations: Some(2),
            maximum_consolidation_iterations: Some(2),
            apply_leanness: leanness,
            ..BoxSsoOptions::default()
        };
        let result = optimize_box_seeded(&mut disk, &seed, &domain, &options, 3)?;
        assert_eq!(result.iterations.len(), 4);
        assert_finalization(
            &result.finalization_timings,
            leanness,
            result.elapsed_seconds,
            result
                .iterations
                .iter()
                .map(|record| record.timings.total)
                .sum(),
        );

        let options = ComponentSsoOptions {
            number_samples: 20,
            maximum_exploration_iterations: Some(2),
            maximum_consolidation_iterations: Some(2),
            apply_leanness: leanness,
            ..ComponentSsoOptions::default()
        };
        let result =
            optimize_components_seeded(&mut disk, &regions, &domain, &layout, &options, 3)?;
        assert!(!result.iterations.is_empty());
        assert_finalization(
            &result.finalization_timings,
            leanness,
            result.elapsed_seconds,
            result
                .iterations
                .iter()
                .map(|record| record.timings.total)
                .sum(),
        );
    }
    Ok(())
}
