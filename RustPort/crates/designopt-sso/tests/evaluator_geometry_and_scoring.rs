//! Protect shared statistical geometry, component projection, and mutable score behavior in compensation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DegenerateDistancePolicy, DesignEvaluation, DistanceMetric, Result, StatisticalDistance,
};
use designopt_sso::{LabelScorers, evaluation::*, model_work::*};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

/// Return one satisfying performance requirement and no physical requirements per finite design row.
fn satisfying(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), -1.0),
        Array2::zeros((samples.nrows(), 0)),
    )
}

#[test]
/// Preserve A bounds and initial values while dropping B columns and empty component groups.
fn full_coordinate_components_and_initial_values_project_into_a_space() {
    let space = CompensationSpace::new(
        vec![true, false, true, false, true],
        Array1::zeros(5),
        Array1::ones(5),
    )
    .unwrap();
    let options = CompensationOptions {
        initial_design: Some(array![0.1, 0.2, 0.3, 0.4, 0.5]),
        component_index: Some(vec![vec![1, 3], vec![0, 4], vec![2]]),
        ..Default::default()
    };
    let evaluator =
        CompensationEvaluator::new(LeafEvaluator::new(satisfying), space.clone(), options).unwrap();
    assert_eq!(evaluator.a_space_component_index(), &[vec![0, 2], vec![1]]);
    assert_eq!(
        evaluator.a_space_initial_design(),
        Some(&array![0.1, 0.3, 0.5])
    );
    assert_eq!(evaluator.options().initial_design, Some(array![0.2, 0.4]));
    assert_eq!(space.a_lower(), Some(array![0.0, 0.0, 0.0]));
    assert_eq!(space.a_upper(), Some(array![1.0, 1.0, 1.0]));
    assert!(space.remap_components(&[vec![5]]).is_err());
    assert!(space.remap_components(&[vec![0, 0]]).is_err());
    let b_only = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
    assert!(b_only.a_lower().is_none());
}

#[test]
/// Use one unbiased pooled variance for every retained path segment, matching analytic standardized distances.
fn pooled_path_variance_remains_fixed_across_all_segments() {
    let space = CompensationSpace::new(vec![true, true, false], array![0.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        use_closest: false,
        path: CompensationPathPolicy::NearestNeighbor {
            starts: Some(1),
            maximum_starts: 1,
            normalize: false,
        },
        distance: CompensationDistancePolicy::Pooled {
            metric: StatisticalDistance::StandardizedEuclidean,
            degenerate_policy: DegenerateDistancePolicy::Error,
        },
        retention: CompensationRetention {
            path: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut evaluator =
        CompensationEvaluator::new(LeafEvaluator::new(satisfying), space, options).unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0, 0.0], [1.0, 100.0], [2.0, 100.0], [3.0, 0.0]].view(),
        ModelWorkPolicy::default(),
    );
    operation.result.unwrap();
    assert_eq!(operation.model_work.total_rows, 4);
    let output = evaluator.diagnostics().unwrap();
    let mut distances = output.a_space_path_distance.as_ref().unwrap().clone();
    distances.sort_by(f64::total_cmp);
    for (actual, expected) in
        distances
            .iter()
            .zip([0.0, 0.6_f64.sqrt(), 3.6_f64.sqrt(), 3.6_f64.sqrt()])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    match output.path_metric.as_ref().unwrap() {
        DistanceMetric::StandardizedEuclidean { variance } => {
            assert!((variance[0] - 5.0 / 3.0).abs() < 1e-12);
            assert!((variance[1] - 10000.0 / 3.0).abs() < 1e-10);
        }
        other => panic!("expected prepared standardized metric, got {other:?}"),
    }
}

#[test]
/// Keep singular statistical geometry an error unless an explicit Euclidean or Mahalanobis pseudoinverse policy permits it.
fn singular_metric_policies_remain_explicit_and_precede_model_work() {
    for policy in [
        DegenerateDistancePolicy::Error,
        DegenerateDistancePolicy::Euclidean,
        DegenerateDistancePolicy::Pseudoinverse,
    ] {
        let space =
            CompensationSpace::new(vec![true, true, false], array![0.0], array![1.0]).unwrap();
        let options = CompensationOptions {
            use_closest: false,
            distance: CompensationDistancePolicy::Pooled {
                metric: StatisticalDistance::Mahalanobis,
                degenerate_policy: policy,
            },
            retention: CompensationRetention {
                path: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut evaluator =
            CompensationEvaluator::new(LeafEvaluator::new(satisfying), space, options).unwrap();
        let operation = evaluate_with_work(
            &mut evaluator,
            array![[0.0, 0.0], [1.0, 1.0]].view(),
            ModelWorkPolicy::default(),
        );
        if policy == DegenerateDistancePolicy::Error {
            assert!(operation.result.is_err());
            assert_eq!(operation.model_work.total_rows, 0);
        } else {
            operation.result.unwrap();
            assert_eq!(operation.model_work.total_rows, 2);
            assert!(
                evaluator
                    .diagnostics()
                    .unwrap()
                    .a_space_path_distance
                    .as_ref()
                    .unwrap()[1]
                    .is_finite()
            );
        }
    }
}

#[test]
/// Honor supplied scales and a mutable distance override while retaining actual current-A model evaluation.
fn nearby_starts_use_configured_or_custom_distance_without_reusing_old_deficits() {
    let space = CompensationSpace::new(vec![true, true, false], array![0.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        use_center: false,
        maximum_closest: Some(1),
        distance: CompensationDistancePolicy::Supplied(DistanceMetric::StandardizedEuclidean {
            variance: array![0.01, 100.0],
        }),
        retention: CompensationRetention {
            designs: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut evaluator =
        CompensationEvaluator::new(LeafEvaluator::new(satisfying), space, options).unwrap();
    evaluator
        .set_precomputed_designs(array![[1.0, 0.0, 0.25], [0.0, 3.0, 0.75]].view())
        .unwrap();
    let ordinary = evaluate_with_work(
        &mut evaluator,
        array![[0.0, 0.0]].view(),
        ModelWorkPolicy::default(),
    );
    ordinary.result.unwrap();
    assert_eq!(ordinary.model_work.total_rows, 1);
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0].b_space_selected,
        Some(array![0.75])
    );
    let mut calls = 0;
    let mut custom = |first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>| {
        calls += 1;
        Ok((first[0] - second[0]).abs() + (first[1] - second[1]).abs())
    };
    let mut callbacks = CompensationCallbacks {
        distance: Some(&mut custom),
        ..Default::default()
    };
    evaluator
        .evaluate_with_callbacks(
            array![[0.0, 0.0]].view(),
            &mut ModelWorkContext::default(),
            &mut callbacks,
        )
        .unwrap();
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0].b_space_selected,
        Some(array![0.25])
    );
    assert!(evaluator.diagnostics().unwrap().custom_distance);
    assert_eq!(calls, 2);

    let mut zero_distance = |_: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>| {
        Ok(if second[0] == 0.0 { -0.0 } else { 0.0 })
    };
    evaluator
        .evaluate_with_callbacks(
            array![[0.0, 0.0]].view(),
            &mut ModelWorkContext::default(),
            &mut CompensationCallbacks {
                distance: Some(&mut zero_distance),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0].b_space_selected,
        Some(array![0.25])
    );
}

#[test]
/// Keep completed actual rows when a later warm-start distance callback fails before its first model evaluation.
fn later_distance_failure_retains_completed_rows_without_fabricating_rejection() {
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        path: CompensationPathPolicy::InputOrder,
        ..Default::default()
    };
    let mut evaluator =
        CompensationEvaluator::new(LeafEvaluator::new(satisfying), space, options).unwrap();
    let mut calls = 0;
    let mut distance = |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| {
        calls += 1;
        if calls == 1 {
            Ok(1.0)
        } else {
            Err(designopt_core::DesignOptError::Evaluation(
                "distance failed".into(),
            ))
        }
    };
    let mut context = ModelWorkContext::default();
    let failure = evaluator
        .evaluate_with_callbacks(
            array![[0.0], [1.0]].view(),
            &mut context,
            &mut CompensationCallbacks {
                distance: Some(&mut distance),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(failure.work_limit().is_none());
    assert!(matches!(failure.reason, EvaluationFailureReason::Model(_)));
    assert_eq!(context.summary().total_rows, 1);
    let frame = failure.partial_evidence.last().unwrap();
    assert_eq!(frame.sample_indices, vec![0]);
    assert_eq!(frame.finalized, vec![true]);
    assert_eq!(frame.evaluation.performance_deficit(), &array![[-1.0]]);
    let diagnostics = evaluator.diagnostics().unwrap();
    assert!(!diagnostics.completed);
    assert_eq!(
        diagnostics.samples[0].status,
        CompensationRowStatus::Complete
    );
    assert_eq!(
        diagnostics.samples[1].status,
        CompensationRowStatus::NotProcessed
    );
}

#[test]
/// Apply arbitrary score signs without changing satisfaction and bypass every custom scorer for physical model rejection.
fn mutable_scores_rank_actual_witnesses_without_owning_satisfaction() {
    let model = |samples: ArrayView2<'_, f64>| {
        let performance = if samples[(0, 1)] == 0.0 {
            array![[4.0, 1.0, f64::NEG_INFINITY]]
        } else {
            array![[1.0, 4.0, f64::NEG_INFINITY]]
        };
        DesignEvaluation::new(performance, array![[-1.0]])
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        initial_design: Some(array![0.0]),
        additional_starts: vec![array![1.0]],
        use_center: false,
        maximum_optimizations: Some(0),
        scoring: CompensationScoring {
            performance_weights: Some(array![2.0]),
            ..Default::default()
        },
        retention: CompensationRetention {
            scores: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut evaluator =
        CompensationEvaluator::new(LeafEvaluator::new(model), space, options).unwrap();
    let mut score = |deficits: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        assert_eq!(deficits[(0, 2)], 0.0);
        Ok(deficits.column(1).mapv(|value| -value * weights[1]))
    };
    let mut callbacks = CompensationCallbacks {
        scorers: LabelScorers {
            performance_bad: Some(&mut score),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = evaluator
        .evaluate_with_callbacks(
            array![[0.0]].view(),
            &mut ModelWorkContext::default(),
            &mut callbacks,
        )
        .unwrap();
    assert_eq!(
        result.performance_deficit(),
        &array![[1.0, 4.0, f64::NEG_INFINITY]]
    );
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0].performance_score,
        Some(-8.0)
    );
    let mut unexpected =
        |_deficits: ArrayView2<'_, f64>, _weights: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            panic!("rejection must bypass custom scores")
        };
    let rejected = CompensationScoring::default()
        .candidate_with_scorers(
            array![0.0],
            DesignEvaluation::new(array![[1.0]], array![[f64::INFINITY]]).unwrap(),
            &mut LabelScorers {
                performance_bad: Some(&mut unexpected),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!rejected.satisfying && !rejected.physically_feasible);
    assert_eq!(rejected.score, f64::INFINITY);
}

#[test]
/// Keep prediction quantities aligned with training evidence, even after explicit empty-range rejection.
fn prediction_training_schema_rejects_changed_quantities_before_claiming_trust() {
    use designopt_core::{DeficitConversionPolicy, DesignEvaluator};
    for measure in [-1.0, 1.0] {
        let range = PredictionRange::from_training(
            array![[0.0], [1.0]].view(),
            array![[measure], [measure]].view(),
            &DeficitConversionPolicy::default(),
            EmptyPredictionRangePolicy::RejectAll,
        )
        .unwrap();
        let group = PredictionGroup::new(
            |samples: ArrayView2<'_, f64>| Ok(Array2::zeros((samples.nrows(), 2))),
            DeficitConversionPolicy::default(),
            range,
        )
        .unwrap();
        let mut evaluator = FastForwardEvaluator::new(
            group,
            PredictionGroup::default_deficit(Array1::zeros(0)).unwrap(),
        );
        assert!(evaluator.evaluate(array![[0.5]].view()).is_err());
    }
}

#[test]
/// Use mutable threshold ranks without changing deficit satisfaction or invoking unused conservative callbacks.
fn mutable_threshold_scores_preserve_rejection_and_conservative_evidence() {
    let evaluation =
        DesignEvaluation::new(array![[1.0], [f64::INFINITY]], Array2::zeros((2, 0))).unwrap();
    let decision = ScoreThresholdDecision {
        performance: ScoreThreshold {
            interval: Some((-3.0, -1.0)),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut score = |deficits: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
        Ok(Array1::from_elem(deficits.nrows(), -2.0))
    };
    let mut scorers = LabelScorers {
        performance_bad: Some(&mut score),
        ..Default::default()
    };
    assert_eq!(
        decision
            .select_with_scorers(array![[0.0], [1.0]].view(), &evaluation, &mut scorers)
            .unwrap(),
        array![true, false]
    );
    let conservative = ScoreThreshold {
        calibration: CalibrationEvidence::InsufficientEvidence,
        ..Default::default()
    };
    let mut unused = |_: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        panic!("conservative selection needs no scores")
    };
    assert_eq!(
        conservative
            .select_with_callbacks(array![[1.0]].view(), None, Some(&mut unused))
            .unwrap(),
        array![true]
    );
}
