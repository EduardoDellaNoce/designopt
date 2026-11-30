//! Behavior tests of the bead-slide study: the time order of the curves, the component groups, the
//! common random numbers of the three searches, and the checks of the study settings.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::bead::BEAD_GRAVITY;
use designopt_examples::bead_slide_solution_spaces::{BeadSlideStudyOptions, run_bead_slide_study};

/// The small study orders the three times, groups the heights, and starts every search from one seed.
///
/// Fixture: the small settings of the DesignOptPy integration test: four heights, 100 grid points,
/// one iteration per phase, 10 samples, 10 to 100 padding rows, and the other defaults. Tolerance:
/// the straight-line time within `1e-12` relative of `sqrt(2*(16 + 4)/(9.8*2))`.
///
/// Regression: a minimum-time stage slower than its start or faster than the cycloid, wrong
/// component groups, or methods that lose their common random numbers.
#[test]
fn small_bead_study_orders_times_and_shares_the_seed() -> Result<()> {
    let options = BeadSlideStudyOptions {
        number_heights: 4,
        interpolation_points: 100,
        iterations_per_phase: 1,
        number_samples: 10,
        minimum_padding: 10,
        maximum_padding: 100,
        ..Default::default()
    };
    let study = run_bead_slide_study(&options)?;
    assert!(study.cycloid_time < study.minimum_time);
    assert!(study.minimum_time < study.straight_line_time);
    let exact = (2.0 * (16.0 + 4.0) / (BEAD_GRAVITY * 2.0_f64)).sqrt();
    assert!((study.straight_line_time - exact).abs() <= 1e-12 * exact);
    assert_eq!(study.travel_time_limit, study.straight_line_time);
    assert_eq!(study.component_indices, vec![vec![0, 1, 2], vec![3]]);
    assert!(study.cycloid_evidence.failed_checks.is_empty());
    let seeds: Vec<Option<u64>> = [
        &study.box_result.random_provenance,
        &study.planar_result.random_provenance,
        &study.corner_result.random_provenance,
    ]
    .iter()
    .map(|provenance| provenance.as_ref().map(|record| record.seed))
    .collect();
    assert_eq!(seeds, vec![Some(options.seed); 3]);
    Ok(())
}

/// Settings outside their domains are input errors before any work.
///
/// Fixture: one invalid field at a time: group size 4, one grid point, zero heights, padding 20 to
/// 10, a zero travel-time limit, and a zero growth rate with iterations.
///
/// Regression: work that an invalid setting cannot use, such as searches whose point regions cannot
/// grow with a zero growth rate.
#[test]
fn bead_study_rejects_invalid_settings_before_any_work() {
    let defaults = BeadSlideStudyOptions::default;
    for options in [
        BeadSlideStudyOptions {
            component_group_size: 4,
            ..defaults()
        },
        BeadSlideStudyOptions {
            interpolation_points: 1,
            ..defaults()
        },
        BeadSlideStudyOptions {
            number_heights: 0,
            ..defaults()
        },
        BeadSlideStudyOptions {
            minimum_padding: 20,
            maximum_padding: 10,
            ..defaults()
        },
        BeadSlideStudyOptions {
            travel_time_limit: Some(0.0),
            ..defaults()
        },
        BeadSlideStudyOptions {
            growth_rate: 0.0,
            ..defaults()
        },
    ] {
        assert!(matches!(
            run_bead_slide_study(&options),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}
