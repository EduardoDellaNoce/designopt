//! Behavioral regression for the deferred measure of a trim that iteration leanness replaces.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{CandidateRegion, GeometryWorkPolicy, MeasureOptions};
use designopt_sso::components::*;
use ndarray::{Array2, ArrayView2, array};

/// Run one exploration iteration of planar components whose measure cap admits the lean regions only.
///
/// The trimming rows hold 200 padding rows besides the 20 evaluated rows, so the default Monte Carlo count
/// of the trimmed regions (10 rows per evidence row) exceeds the cap of 800 membership rows. The lean
/// regions hold only the evaluated rows, so their count fits under the cap.
fn capped_run(retain_trimming: bool) -> Result<ComponentOptimizationResult> {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let initial = DesignBox::new(array![0.2, 0.2], array![0.6, 0.6])?;
    let regions = initialize_component_regions(
        &initial,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let options = ComponentSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        minimum_padding: 200,
        maximum_padding: Some(200),
        shape_exploration: None,
        retain_trimming,
        trimming: ComponentTrimmingOptions {
            measure: MeasureOptions {
                maximum_membership_rows: Some(800),
                ..MeasureOptions::default()
            },
            ..ComponentTrimmingOptions::default()
        },
        ..ComponentSsoOptions::default()
    };
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| {
                samples[[i, 0]] + samples[[i, 1]] - 0.9
            }),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    optimize_components_seeded(&mut evaluator, &regions, &domain, &layout, &options, 3)
}

/// Protects the deferred trim measure of the component run. With leanness after every trim and no
/// retained trim record, the trim is not measured first, so a measure cap that only the trimmed regions
/// exceed no longer rejects the iteration: the measurable lean regions are accepted. A retained trim
/// record keeps its measure, so there the capped trim measure still rejects the iteration.
#[test]
fn deferred_trim_measure_accepts_measurable_lean_regions() -> Result<()> {
    let deferred = capped_run(false)?;
    let record = &deferred.iterations[0];
    assert_eq!(record.trimming_status, Some(ComponentTrimStatus::Complete));
    assert_eq!(record.leanness_search_complete, Some(true));
    assert!(record.measures_after.iter().all(|m| m.value.is_some()));
    assert_ne!(
        deferred.candidate_regions[0].sampling_box(),
        deferred.initial_regions[0].sampling_box()
    );

    let measured = capped_run(true)?;
    let record = &measured.iterations[0];
    assert_eq!(record.trimming_status, Some(ComponentTrimStatus::WorkLimit));
    assert_eq!(record.leanness_search_complete, None);
    let trim = record.trimming.as_ref().expect("retained trim record");
    assert_eq!(trim.measure, None);
    Ok(())
}
