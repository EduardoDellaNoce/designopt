//! Protect changed target decisions with small controlled numerical examples.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluation, DesignEvaluator, Result,
    StatisticalDistance,
};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, PlanarRegion, ReferenceDesigns, Region,
};
use designopt_sso::components::*;
use designopt_sso::evaluation::*;
use designopt_sso::*;
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// An unfunded whole batch reports not-run before the refusing cap.
#[test]
fn unfunded_batch_keeps_both_stop_facts_without_model_work() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut forbidden =
        |_rows: ArrayView2<'_, f64>| -> Result<DesignEvaluation> { panic!("unfunded model call") };
    let result = optimize_box_seeded(
        &mut forbidden,
        &bounds,
        &bounds,
        &BoxSsoOptions {
            number_samples: 2,
            maximum_function_evaluations: Some(1),
            ..Default::default()
        },
        1,
    )?;
    assert_eq!(
        result.termination_reasons,
        vec![
            SsoTerminationReason::NotRun,
            SsoTerminationReason::EvaluationLimit
        ]
    );
    assert!(!result.has_useful_retained_evidence);
    Ok(())
}

/// Rollback reduces growth even with full acceptable purity and disabled retained histories.
#[test]
fn unusable_full_purity_reduces_each_next_rate() -> Result<()> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let seed = DesignBox::new(array![0.4], array![0.6])?;
    let mut model = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((rows.nrows(), 1), -1.0),
            Array2::from_elem((rows.nrows(), 1), 1.0),
        )
    };
    let result = optimize_box_seeded(
        &mut model,
        &seed,
        &domain,
        &BoxSsoOptions {
            number_samples: 2,
            maximum_exploration_iterations: Some(3),
            maximum_consolidation_iterations: Some(0),
            ..Default::default()
        },
        1,
    )?;
    for (record, expected) in result.iterations.iter().zip([0.1, 0.02, 0.004]) {
        assert!((record.growth_rate.unwrap() - expected).abs() < 1e-14);
        assert_eq!(
            record.growth_rate_update,
            Some(GrowthRateUpdate::ReducedAfterRollback)
        );
        assert!((record.growth_rate_after_rollback.unwrap() - expected * 0.2).abs() < 1e-14);
    }
    assert_eq!(result.candidate_box, seed);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::NoValidSample
    );
    Ok(())
}

/// Pure consolidation applies leanness during each iteration rather than only at the end.
#[test]
fn pure_consolidation_leanness_changes_the_next_sampling_box() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut model = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((rows.nrows(), 1), -1.0),
            Array2::from_shape_fn(
                (rows.nrows(), 1),
                |(row, _)| if row == 0 { 1.0 } else { -1.0 },
            ),
        )
    };
    let mut sampler = |bounds: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        bounds.interpolate(array![[0.1], [0.2], [0.9]].view())
    };
    let result = optimize_box_with(
        &mut model,
        &bounds,
        &bounds,
        &BoxSsoOptions {
            number_samples: 3,
            maximum_exploration_iterations: Some(0),
            maximum_consolidation_iterations: Some(2),
            save_candidate_box_after_trim: true,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            ..Default::default()
        },
    )?;
    for (record, expected) in result.iterations.iter().zip([0.15, 0.2775]) {
        assert!(
            (record.candidate_box_after_trim.as_ref().unwrap().lower()[0] - expected).abs() < 1e-14
        );
        assert!(record.trimming.is_none());
    }
    assert!(result.has_useful_retained_evidence);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::ConsolidationComplete
    );
    Ok(())
}

/// Reduced search covers only the best order of each anchor group; coincident leanness is a no-op.
#[test]
fn reduced_anchor_coverage_and_coincident_leanness_keep_target_decisions() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    for (passes, count) in [(TrimmingPasses::Reduced, 6), (TrimmingPasses::Full, 8)] {
        let result = trim_box(
            array![[0.1], [0.2], [0.45], [0.6], [0.95]].view(),
            array![true, false, true, false, true].view(),
            &[vec![1, 3], vec![3, 1]],
            &bounds,
            &TrimOptions {
                passes,
                ..Default::default()
            },
        )?;
        assert_eq!(result.passes_completed, count);
        assert!((result.candidate_box.lower()[0] - 0.775).abs() < 1e-14);
    }
    let square = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    assert_eq!(
        make_box_lean(
            array![[0.2, 0.5], [0.8, 0.5], [0.5, 0.5]].view(),
            array![true, true, false].view(),
            &[2],
            &square,
            0.5
        )?,
        square
    );
    Ok(())
}

/// Trusted screening protects a refusing predictor and constructor validation precedes all prediction.
#[test]
fn trusted_screening_never_predicts_an_outside_row() -> Result<()> {
    let group = PredictionGroup::new(
        |rows: ArrayView2<'_, f64>| {
            assert!(rows.iter().all(|x| (0.0..=1.0).contains(x)));
            Ok(Array2::from_elem((rows.nrows(), 1), -4.0))
        },
        DeficitConversionPolicy::default(),
        PredictionRange::from_bounds(array![0.0], array![1.0])?,
    )?;
    let mut evaluator =
        FastForwardEvaluator::new(group, PredictionGroup::default_deficit(Array1::zeros(0))?);
    evaluator.set_diagnostics(true);
    let result = evaluator.evaluate(array![[0.5], [2.0]].view())?;
    assert_eq!(
        result.performance_deficit(),
        &array![[-4.0], [f64::INFINITY]]
    );
    assert_eq!(
        evaluator
            .diagnostics()
            .unwrap()
            .performance_prediction_range_valid,
        Some(array![true, false])
    );
    assert!(
        evaluator
            .diagnostics()
            .unwrap()
            .physical_prediction_range_valid
            .is_none()
    );
    assert!(
        PredictionGroup::new(
            |_rows| panic!("invalid conversion predicted"),
            DeficitConversionPolicy {
                normalization_factor: Some(array![0.0]),
                ..Default::default()
            },
            PredictionRange::Unrestricted
        )
        .is_err()
    );
    Ok(())
}

/// Unit A coordinates select a different nearest witness than physical coordinates.
#[test]
fn witness_normalization_and_zero_persistence_cap_are_independent() -> Result<()> {
    for (normalize, expected) in [(true, 0.1), (false, 0.9)] {
        let space = CompensationSpace::new(
            vec![true, true, false],
            array![0.0, 0.0, 0.0],
            array![100.0, 1.0, 1.0],
        )?;
        let mut evaluator = CompensationEvaluator::new(
            |rows: ArrayView2<'_, f64>| {
                DesignEvaluation::new(
                    Array2::from_elem((rows.nrows(), 1), -1.0),
                    Array2::zeros((rows.nrows(), 0)),
                )
            },
            space,
            CompensationOptions {
                normalize_witness_dimensions: normalize,
                maximum_closest: Some(1),
                maximum_optimizations: Some(0),
                use_center: false,
                use_given_initial: false,
                maximum_cached_designs: Some(0),
                append_new_closest: true,
                retention: CompensationRetention {
                    designs: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        evaluator.set_precomputed_designs(array![[10.0, 0.0, 0.1], [0.0, 0.9, 0.9]].view())?;
        evaluator.evaluate(array![[0.0, 0.0]].view())?;
        assert_eq!(
            evaluator.diagnostics().unwrap().samples[0].b_space_selected,
            Some(array![expected])
        );
        assert!(evaluator.precomputed_designs().is_empty());
    }
    Ok(())
}

/// Extra starts precede the generic midpoint and preserve the first-satisfying shortcut count.
#[test]
fn additional_start_precedes_the_generic_center() -> Result<()> {
    let space = CompensationSpace::new(vec![true, false], array![0.0, 0.0], array![1.0, 1.0])?;
    let mut evaluator = CompensationEvaluator::new(
        |rows: ArrayView2<'_, f64>| {
            DesignEvaluation::new(
                -rows.column(1).to_owned().insert_axis(ndarray::Axis(1)),
                Array2::zeros((rows.nrows(), 0)),
            )
        },
        space,
        CompensationOptions {
            use_closest: false,
            additional_starts: vec![array![0.75]],
            retention: CompensationRetention {
                designs: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    evaluator.evaluate(array![[0.5]].view())?;
    let row = &evaluator.diagnostics().unwrap().samples[0];
    assert_eq!(row.b_space_selected, Some(array![0.75]));
    assert_eq!(row.attempted_starts, 1);
    Ok(())
}

/// Center-only planar cuts can relax an impossible anchor while removing the target.
#[test]
fn component_anchor_is_a_preference_and_viable_volume_is_a_sample_statistic() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let region =
        Region::Planar(PlanarRegion::from_box(bounds.clone(), bounds.clone(), Vec::new()).unwrap());
    let result = trim_components(
        &[region],
        &layout,
        array![[0.1], [0.3], [0.7], [0.9]].view(),
        array![true, false, true, true].view(),
        array![true, true, true, true].view(),
        array![-1.0, 1.0, -1.0, -1.0].view(),
        &ComponentTrimmingOptions {
            planar: designopt_regions::PlanarTrimmingOptions {
                reference_designs: ReferenceDesigns::Center,
                ..Default::default()
            },
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
    )?;
    assert_eq!(result.residual_exclusions, 0);
    assert_eq!(result.is_inside, array![false, false, true, true]);
    let box_region = Region::BoundingBox(BoundingBoxRegion::new(bounds).unwrap());
    let no_cut = trim_components(
        &[box_region],
        &layout,
        array![[0.2], [0.4], [0.6]].view(),
        array![true, true, true].view(),
        array![true, false, true].view(),
        array![-1.0, -1.0, -1.0].view(),
        &ComponentTrimmingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
    )?;
    assert!((no_cut.viable_volume.unwrap() - 0.4 * 2.0 / 3.0).abs() < 1e-14);
    let options = ComponentSsoOptions {
        growth_rate: 0.0,
        adaptive_growth: false,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        ..Default::default()
    };
    assert!(
        options
            .validate_numeric_seed(&DesignBox::new(array![0.5], array![0.5])?)
            .is_err()
    );
    Ok(())
}

/// Statistical nearest-witness scaling excludes unrelated query rows from the estimated covariance.
#[test]
fn witness_statistics_exclude_the_query_batch() -> Result<()> {
    for metric in [
        None,
        Some(StatisticalDistance::StandardizedEuclidean),
        Some(StatisticalDistance::Mahalanobis),
    ] {
        let space = CompensationSpace::new(
            vec![true, true, false],
            array![0.0, 0.0, 0.0],
            array![1.0, 1.0, 1.0],
        )?;
        let mut evaluator = CompensationEvaluator::new(
            |rows: ArrayView2<'_, f64>| {
                DesignEvaluation::new(
                    Array2::from_elem((rows.nrows(), 1), -1.0),
                    Array2::zeros((rows.nrows(), 0)),
                )
            },
            space,
            CompensationOptions {
                distance: metric.map_or_else(CompensationDistancePolicy::default, |metric| {
                    CompensationDistancePolicy::Pooled { metric }
                }),
                use_center: false,
                use_given_initial: false,
                maximum_closest: Some(1),
                maximum_optimizations: Some(0),
                retention: CompensationRetention {
                    designs: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        evaluator.set_precomputed_designs(
            array![
                [0.5, 0.58, 0.1],
                [0.6, 0.5, 0.9],
                [1.0, 0.55, 0.5],
                [0.0, 0.45, 0.3]
            ]
            .view(),
        )?;
        evaluator.evaluate(array![[0.5, 0.5], [0.4, 0.0], [0.7, 1.0]].view())?;
        assert_eq!(
            evaluator.diagnostics().unwrap().samples[0].b_space_selected,
            Some(array![if metric.is_none() { 0.1 } else { 0.9 }])
        );
    }
    Ok(())
}

/// A custom metric replaces endpoint displacement only at the configured exploration convergence gate.
#[test]
fn custom_geometry_change_controls_exploration_convergence() -> Result<()> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let seed = DesignBox::new(array![0.4], array![0.6])?;
    let mut model = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((rows.nrows(), 1), -1.0),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    let mut zero = |_prior: &DesignBox, _current: &DesignBox| Ok(0.0);
    let result = optimize_box_with(
        &mut model,
        &seed,
        &domain,
        &BoxSsoOptions {
            number_samples: 2,
            maximum_exploration_iterations: Some(3),
            maximum_consolidation_iterations: Some(0),
            fixed_exploration_iterations: false,
            adaptive_growth: false,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut BoxSsoCallbacks {
            geometry_change: Some(&mut zero),
            ..Default::default()
        },
    )?;
    assert_eq!(result.n_iterations, 1);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::ExplorationConverged
    );
    assert_eq!(result.iterations[0].geometry_change, Some(0.0));
    let fixed = optimize_box_seeded(
        &mut model,
        &seed,
        &domain,
        &BoxSsoOptions {
            number_samples: 2,
            maximum_exploration_iterations: Some(2),
            maximum_consolidation_iterations: Some(0),
            save_geometry_change: true,
            adaptive_growth: false,
            ..Default::default()
        },
        1,
    )?;
    assert_eq!(fixed.n_iterations, 2);
    assert!(
        fixed
            .iterations
            .iter()
            .all(|record| (record.geometry_change.unwrap() - 0.1).abs() < 1e-14)
    );
    Ok(())
}

/// A box batch below the exploration purity runs the geometry metric only with `save_geometry_change`.
#[test]
fn geometry_change_skips_a_box_batch_that_cannot_converge() -> Result<()> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let seed = DesignBox::new(array![0.3], array![0.7])?;
    // Rows at or below 0.5 are good, so about half of the batch is good: purity below 0.95.
    let mut model = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            rows.column(0)
                .mapv(|x| x - 0.5)
                .insert_axis(ndarray::Axis(1)),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    for save in [false, true] {
        let mut calls = 0_usize;
        let mut counted = |_prior: &DesignBox, _current: &DesignBox| {
            calls += 1;
            Ok(0.0)
        };
        let result = optimize_box_with(
            &mut model,
            &seed,
            &domain,
            &BoxSsoOptions {
                number_samples: 40,
                maximum_exploration_iterations: Some(1),
                maximum_consolidation_iterations: Some(0),
                fixed_exploration_iterations: false,
                save_geometry_change: save,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(1),
            &mut BoxSsoCallbacks {
                geometry_change: Some(&mut counted),
                ..Default::default()
            },
        )?;
        assert_eq!(calls, usize::from(save));
        assert_eq!(result.iterations[0].geometry_change.is_some(), save);
    }
    Ok(())
}

/// A pending native trim generates evidence before its first geometric measurement.
#[test]
fn pending_native_trim_refreshes_before_measurement() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let result = trim_components(
        &[Region::Planar(
            PlanarRegion::new(bounds, Vec::new()).unwrap(),
        )],
        &layout,
        array![[0.25], [0.75]].view(),
        array![true, true].view(),
        array![true, true].view(),
        array![-1.0, -1.0].view(),
        &ComponentTrimmingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
    )?;
    assert!((result.candidate_regions[0].sampling_box().lower()[0] - 0.25).abs() < 1e-14);
    assert!((result.measure.unwrap() - 0.5).abs() < 1e-14);
    Ok(())
}

/// Protects the refresh before a trim: the anchors of a corner trim must reach the shape rows of the next iteration.
#[test]
fn corner_trim_keeps_its_anchors_for_the_next_shape_rows() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let region = Region::CornerRemoval(
        designopt_regions::CornerRemovalRegion::from_box(bounds.clone(), bounds, Vec::new())
            .unwrap(),
    );
    let result = trim_components(
        &[region],
        &layout,
        array![[0.2], [0.4], [0.9]].view(),
        array![true, true, false].view(),
        array![true, true, true].view(),
        array![-1.0, -1.0, 1.0].view(),
        &ComponentTrimmingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
    )?;
    let Region::CornerRemoval(corner) = &result.candidate_regions[0] else {
        panic!("the region type stays");
    };
    let anchor = corner.cuts()[0].anchor()[0];
    let definition = result.candidate_regions[0].definition().unwrap();
    assert!(
        definition
            .samples()
            .rows()
            .into_iter()
            .zip(definition.is_shape())
            .any(|(row, shape)| *shape && row[0] == anchor)
    );
    Ok(())
}

/// Protects the redundancy cadence: one trim adds one to the counter, and the detailed proof at the boundary resets it.
#[test]
fn planar_detailed_proof_runs_after_five_counted_trims() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let mut regions = vec![Region::Planar(
        PlanarRegion::from_box(bounds.clone(), bounds, Vec::new()).unwrap(),
    )];
    let mut counts = Vec::new();
    // Slack 0.5 places each cut halfway to the kept row, so each target lies inside the previous region.
    for target in [0.9, 0.45, 0.25, 0.17, 0.13, 0.112] {
        let result = trim_components(
            &regions,
            &layout,
            array![[0.1], [target]].view(),
            array![true, false].view(),
            array![true, true].view(),
            array![-1.0, 1.0].view(),
            &ComponentTrimmingOptions::default(),
            &mut ChaCha8Rng::seed_from_u64(1),
        )?;
        assert_eq!(result.residual_exclusions, 0);
        regions = result.candidate_regions;
        let Region::Planar(planar) = &regions[0] else {
            panic!("the region type stays");
        };
        counts.push(planar.redundancy_check_count());
    }
    // The first update holds one cut, so it does not count: the proof needs at least two cuts.
    assert_eq!(counts, vec![0, 1, 2, 3, 4, 0]);
    Ok(())
}

/// Protects the evidence of leanness and reuse: leanness sees evaluated rows, and the first consolidation batch reuses exploration rows.
#[test]
fn leanness_and_reuse_receive_evaluated_rows_only() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let layout = ComponentLayout::new(vec![vec![0]], 1)?;
    let region = Region::Planar(
        PlanarRegion::from_box(
            bounds.clone(),
            DesignBox::new(array![0.3], array![0.6])?,
            Vec::new(),
        )
        .unwrap(),
    );
    let options = ComponentSsoOptions {
        number_samples: 8,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(1),
        reuse_previous_samples: true,
        minimum_padding: 3,
        retain_trimming: true,
        ..ComponentSsoOptions::default()
    };
    let mut evaluator = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(rows.mapv(|x| x - 0.65), Array2::zeros((rows.nrows(), 0)))
    };
    let result =
        optimize_components_seeded(&mut evaluator, &[region], &bounds, &layout, &options, 4)?;
    assert_eq!(result.iterations[1].reused_samples, 8);
    assert_eq!(
        result.iterations[0]
            .leanness
            .as_ref()
            .unwrap()
            .is_inside
            .len(),
        8
    );
    Ok(())
}
