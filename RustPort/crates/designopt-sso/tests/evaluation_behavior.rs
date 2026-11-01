//! Protect native composite evidence, actual leaf accounting, and bounded compensation behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::Cell, rc::Rc};

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluation, DesignEvaluator, MappedDesignEvaluator,
    MappingResponse, Result,
};
use designopt_sso::{evaluation::*, model_work::*};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

/// Return constant performance and physical deficits for every requested row.
fn constant_evaluation(
    samples: ArrayView2<'_, f64>,
    performance: f64,
    physical: Option<f64>,
) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), performance),
        physical.map_or_else(
            || Array2::zeros((samples.nrows(), 0)),
            |value| Array2::from_elem((samples.nrows(), 1), value),
        ),
    )
}

/// Select every row for detailed performance evaluation.
fn select_all(
    samples: ArrayView2<'_, f64>,
    _evaluation: &DesignEvaluation,
) -> Result<Array1<bool>> {
    Ok(Array1::from_elem(samples.nrows(), true))
}

/// Select no row unless the adapter forces fallback for a rejected low-model result.
fn select_none(
    samples: ArrayView2<'_, f64>,
    _evaluation: &DesignEvaluation,
) -> Result<Array1<bool>> {
    Ok(Array1::from_elem(samples.nrows(), false))
}

#[test]
/// Reject a whole leaf batch against all caps before changing any counter or invoking its callback.
fn nested_limits_count_only_admitted_leaf_rows() {
    let calls = Cell::new(0);
    let mut model = |samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        constant_evaluation(samples, -1.0, None)
    };
    let mut context = ModelWorkContext::new(ModelWorkPolicy {
        maximum_rows: Some(4),
    });
    let inner = context.with_operation(
        ModelWorkPolicy {
            maximum_rows: Some(100),
        },
        |context| {
            context.evaluate_leaf(
                &mut model,
                array![[0.0], [1.0], [2.0]].view(),
                WorkChannel::Low,
            )?;
            context.evaluate_leaf(&mut model, array![[0.0], [1.0]].view(), WorkChannel::High)
        },
    );
    let failure = inner.result.unwrap_err();
    let limit = failure.work_limit().unwrap();
    assert_eq!(limit.operation_depth, 0);
    assert_eq!(limit.summary.total_rows, 3);
    assert_eq!(inner.model_work, context.summary());
    assert_eq!(inner.model_work.low_rows, 3);
    assert_eq!(inner.model_work.high_rows, 0);
    assert_eq!(calls.get(), 1);
    let capped = context.with_operation(
        ModelWorkPolicy {
            maximum_rows: Some(0),
        },
        |context| context.evaluate_leaf(&mut model, array![[0.0]].view(), WorkChannel::Base),
    );
    assert_eq!(
        capped
            .result
            .unwrap_err()
            .work_limit()
            .unwrap()
            .operation_depth,
        1
    );
    assert_eq!(capped.model_work.total_rows, 0);
    assert_eq!(context.summary().total_rows, 3);
}

#[test]
/// Keep nested operation scopes usable after callback failure or panic and count admitted failed rows.
fn failed_callbacks_keep_attempted_work_and_remove_nested_caps() {
    let mut context = ModelWorkContext::default();
    let mut failure = |_samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        Err(designopt_core::DesignOptError::Evaluation(
            "model failed".into(),
        ))
    };
    let operation = context.with_operation(
        ModelWorkPolicy {
            maximum_rows: Some(1),
        },
        |context| context.evaluate_leaf(&mut failure, array![[0.0]].view(), WorkChannel::Base),
    );
    assert!(operation.result.is_err());
    assert_eq!(operation.model_work.base_rows, 1);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        context.with_operation(
            ModelWorkPolicy {
                maximum_rows: Some(0),
            },
            |_context| -> EvaluationResult<()> { panic!("intentional scope cleanup check") },
        );
    }));
    assert!(panic.is_err());
    context.charge(1, WorkChannel::High).unwrap();
    assert_eq!(context.summary().total_rows, 2);
}

#[test]
/// Force detailed fallback for positive infinity in either group while preserving inactive negative infinity.
fn rejected_low_rows_force_aligned_high_fidelity_replacement() {
    let low = LeafEvaluator::new(|_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            array![[f64::NEG_INFINITY], [f64::INFINITY], [-1.0]],
            array![[0.0], [0.0], [f64::INFINITY]],
        )
    });
    let high = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            samples.to_owned(),
            Array2::from_elem((samples.nrows(), 1), -2.0),
        )
    });
    let mut evaluator = MultiFidelityEvaluator::new(low, high, select_none);
    evaluator.set_physical_policy(PhysicalFidelityPolicy::TrustLowFidelity);
    evaluator.set_retain_evaluations(true);
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0], [1.0], [2.0]].view(),
        ModelWorkPolicy::default(),
    );
    let result = operation.result.unwrap();
    assert_eq!(
        result.performance_deficit(),
        &array![[f64::NEG_INFINITY], [1.0], [2.0]]
    );
    assert_eq!(
        result.physical_feasibility_deficit(),
        &array![[0.0], [-2.0], [-2.0]]
    );
    assert_eq!(operation.model_work.total_rows, 5);
    assert_eq!(operation.model_work.low_rows, 3);
    assert_eq!(operation.model_work.high_rows, 2);
    assert_eq!(
        evaluator
            .diagnostics()
            .unwrap()
            .performance_selected
            .as_ref()
            .unwrap(),
        &array![false, true, true]
    );
}

#[test]
/// Verify every physical row by default without replacing unselected approximate performance deficits.
fn final_physical_evidence_uses_explicit_fidelity_policy() {
    let low = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        constant_evaluation(samples, -1.0, Some(-1.0))
    });
    let high = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        constant_evaluation(samples, 7.0, Some(2.0))
    });
    let mut evaluator = MultiFidelityEvaluator::new(low, high, select_none);
    let result = evaluate_with_work(
        &mut evaluator,
        array![[0.0], [1.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert_eq!(result.model_work.total_rows, 4);
    let evaluation = result.result.unwrap();
    assert_eq!(evaluation.performance_deficit(), &array![[-1.0], [-1.0]]);
    assert_eq!(
        evaluation.physical_feasibility_deficit(),
        &array![[2.0], [2.0]]
    );
    evaluator.set_physical_policy(PhysicalFidelityPolicy::TrustLowFidelity);
    let trusted = evaluate_with_work(
        &mut evaluator,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert_eq!(trusted.model_work.total_rows, 1);
    assert_eq!(
        trusted.result.unwrap().physical_feasibility_deficit(),
        &array![[-1.0]]
    );
}

#[test]
/// Preserve evaluated low deficits and unfinished-row flags when physical verification exceeds the outer cap.
fn work_limit_returns_partial_low_evidence_without_claiming_final_truth() {
    let high_calls = Cell::new(0);
    let low = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        constant_evaluation(samples, -1.0, Some(-1.0))
    });
    let high = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        high_calls.set(high_calls.get() + 1);
        constant_evaluation(samples, -1.0, Some(-1.0))
    });
    let mut evaluator = MultiFidelityEvaluator::new(low, high, select_none);
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0], [1.0]].view(),
        ModelWorkPolicy {
            maximum_rows: Some(3),
        },
    );
    let failure = operation.result.unwrap_err();
    assert_eq!(operation.model_work.total_rows, 2);
    assert_eq!(high_calls.get(), 0);
    assert_eq!(failure.partial_evidence.len(), 1);
    let partial = &failure.partial_evidence[0];
    assert_eq!(partial.sample_indices, vec![0, 1]);
    assert_eq!(partial.finalized, vec![false, false]);
    assert_eq!(
        partial.evaluation.physical_feasibility_deficit(),
        &array![[-1.0], [-1.0]]
    );
    assert!(!evaluator.diagnostics().unwrap().completed);
}

#[test]
/// Count three leaves through two composite levels, without counting either logical composite row.
fn nested_composites_report_actual_leaf_work() {
    let inner = MultiFidelityEvaluator::new(
        LeafEvaluator::new(|samples: ArrayView2<'_, f64>| constant_evaluation(samples, 1.0, None)),
        LeafEvaluator::new(|samples: ArrayView2<'_, f64>| constant_evaluation(samples, -1.0, None)),
        select_all,
    );
    let mut outer = MultiFidelityEvaluator::new(
        inner,
        LeafEvaluator::new(|samples: ArrayView2<'_, f64>| constant_evaluation(samples, -2.0, None)),
        select_all,
    );
    let operation =
        evaluate_with_work(&mut outer, array![[0.0]].view(), ModelWorkPolicy::default());
    assert_eq!(
        operation.result.unwrap().performance_deficit(),
        &array![[-2.0]]
    );
    assert_eq!(operation.model_work.total_rows, 3);
    assert_eq!(operation.model_work.low_rows, 1);
    assert_eq!(operation.model_work.high_rows, 2);
}

#[test]
/// Distinguish absent bands, an explicit zero band, and unavailable calibration evidence.
fn uncertainty_thresholds_preserve_missing_and_zero_semantics() {
    let deficits = array![[-1.0], [0.0], [1.0]];
    assert_eq!(
        ScoreThreshold::default().select(deficits.view()).unwrap(),
        array![false, false, false]
    );
    assert_eq!(
        ScoreThreshold::symmetric(0.0)
            .unwrap()
            .select(deficits.view())
            .unwrap(),
        array![false, true, false]
    );
    let mut policy = ScoreThreshold {
        calibration: CalibrationEvidence::NoErrorsConservative,
        ..ScoreThreshold::default()
    };
    assert_eq!(
        policy.select(deficits.view()).unwrap(),
        array![true, true, true]
    );
    policy.calibration = CalibrationEvidence::NoErrorsEmpirical;
    assert!(policy.select(deficits.view()).is_err());
    policy.interval = Some((-0.1, 0.1));
    assert_eq!(
        policy.select(deficits.view()).unwrap(),
        array![false, true, false]
    );
    policy.calibration = CalibrationEvidence::InsufficientEvidence;
    policy.interval = Some((1.0, -1.0));
    assert!(policy.select(deficits.view()).is_err());
    let extreme = array![[f64::MAX, f64::MAX]];
    assert_eq!(
        ScoreThreshold::default().select(extreme.view()).unwrap(),
        array![false]
    );
    assert_eq!(
        ScoreThreshold {
            calibration: CalibrationEvidence::InsufficientEvidence,
            ..ScoreThreshold::default()
        }
        .select(extreme.view())
        .unwrap(),
        array![true]
    );
}

#[test]
/// Screen predictions before model work and retain effective measures with their trusted-range mask.
fn prediction_range_screening_preserves_only_available_evidence() {
    let conversion = DeficitConversionPolicy::default();
    let range = PredictionRange::from_training(
        array![[0.0], [1.0]].view(),
        array![[-4.0], [-4.0]].view(),
        &conversion,
        EmptyPredictionRangePolicy::Error,
    )
    .unwrap();
    let group = PredictionGroup::new(
        |samples| Ok(Array2::from_elem((samples.nrows(), 1), -4.0)),
        conversion,
        range,
    )
    .unwrap();
    let mut evaluator = FastForwardEvaluator::new(
        group,
        PredictionGroup::default_deficit(Array1::zeros(0)).unwrap(),
    );
    evaluator.set_diagnostics(true);
    let result = evaluator.evaluate(array![[0.5], [2.0]].view()).unwrap();
    assert_eq!(
        result.performance_deficit(),
        &array![[-4.0], [f64::INFINITY]]
    );
    assert_eq!(
        evaluator.diagnostics().unwrap().performance_measure,
        array![[-4.0], [f64::INFINITY]]
    );
    assert_eq!(
        evaluator
            .diagnostics()
            .unwrap()
            .performance_prediction_range_valid,
        Some(array![true, false])
    );
    assert!(
        PredictionRange::from_training(
            array![[0.0]].view(),
            array![[1.0]].view(),
            &DeficitConversionPolicy::default(),
            EmptyPredictionRangePolicy::Error
        )
        .is_err()
    );
    let empty_range = PredictionRange::from_training(
        array![[0.0]].view(),
        array![[1.0]].view(),
        &DeficitConversionPolicy::default(),
        EmptyPredictionRangePolicy::RejectAll,
    )
    .unwrap();
    let group = PredictionGroup::new(
        |samples: ArrayView2<'_, f64>| Ok(Array2::from_elem((samples.nrows(), 1), -4.0)),
        DeficitConversionPolicy::default(),
        empty_range,
    )
    .unwrap();
    let mut rejected = FastForwardEvaluator::new(
        group,
        PredictionGroup::default_deficit(Array1::zeros(0)).unwrap(),
    );
    assert_eq!(
        rejected
            .evaluate(array![[0.0]].view())
            .unwrap()
            .performance_deficit(),
        &array![[f64::INFINITY]]
    );
}

#[test]
/// Reuse core mapping conversion, including asymmetric signed deficits and inactive requirements.
fn mapped_evaluations_reuse_shared_conversion_without_losing_rejection() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![f64::NEG_INFINITY]),
        upper_limit: Some(array![f64::INFINITY]),
        ..DeficitConversionPolicy::default()
    };
    let mapped = MappedDesignEvaluator::new(
        |samples: ArrayView2<'_, f64>| {
            MappingResponse::new(samples.to_owned(), Array2::zeros((samples.nrows(), 0)))
        },
        policy,
        DeficitConversionPolicy::default(),
    )
    .unwrap();
    let mut leaf = LeafEvaluator::new(mapped);
    let operation = evaluate_with_work(
        &mut leaf,
        array![[0.0], [1.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert_eq!(
        operation.result.unwrap().performance_deficit(),
        &array![[f64::NEG_INFINITY], [f64::NEG_INFINITY]]
    );
    assert_eq!(operation.model_work.base_rows, 2);
    // A finite design can produce an explicit raw model rejection even with inactive limits.
    let mut rejected = MappedDesignEvaluator::new(
        |samples: ArrayView2<'_, f64>| {
            MappingResponse::new(
                Array2::from_elem((samples.nrows(), 1), f64::INFINITY),
                Array2::zeros((samples.nrows(), 0)),
            )
        },
        DeficitConversionPolicy {
            upper_limit: Some(array![f64::INFINITY]),
            ..DeficitConversionPolicy::default()
        },
        DeficitConversionPolicy::default(),
    )
    .unwrap();
    assert_eq!(
        rejected
            .evaluate(array![[0.0]].view())
            .unwrap()
            .performance_deficit()[(0, 0)],
        f64::INFINITY
    );
}

#[test]
/// Find bounded compensating coordinates and return rows in original order despite nearest-neighbor traversal.
fn compensation_finds_actual_satisfying_designs_in_input_order() {
    let space =
        CompensationSpace::new(vec![true, false], array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        let deficit = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
            (samples[(row, 0)] + samples[(row, 1)]).abs() - 0.01
        });
        DesignEvaluation::new(deficit, Array2::zeros((samples.nrows(), 0)))
    });
    let options = CompensationOptions {
        retention: CompensationRetention {
            designs: true,
            path: true,
            searches: true,
            ..CompensationRetention::default()
        },
        ..CompensationOptions::default()
    };
    let mut evaluator = CompensationEvaluator::new(base, space, options).unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[1.0], [-1.0], [0.0]].view(),
        ModelWorkPolicy::default(),
    );
    let evaluation = operation.result.unwrap();
    assert!(
        evaluation
            .performance_deficit()
            .iter()
            .all(|value| *value <= 0.0)
    );
    let diagnostics = evaluator.diagnostics().unwrap();
    assert_eq!(
        diagnostics.a_space_path_order.as_ref().unwrap(),
        &vec![0, 2, 1]
    );
    for (index, a) in [1.0_f64, -1.0, 0.0].iter().enumerate() {
        let b = diagnostics.samples[index]
            .b_space_selected
            .as_ref()
            .unwrap()[0];
        assert!((a + b).abs() <= 0.01);
        assert_eq!(
            diagnostics.samples[index].status,
            CompensationRowStatus::Complete
        );
    }
    assert_eq!(
        diagnostics
            .samples
            .iter()
            .map(|row| row.number_of_evaluations)
            .sum::<usize>(),
        operation.model_work.total_rows
    );
    assert_eq!(
        operation.model_work.base_rows,
        operation.model_work.total_rows
    );
}

struct ProposedDesignOptimizer;

impl CompensationOptimizer for ProposedDesignOptimizer {
    /// Return an unevaluated proposal to ensure the compensation adapter resolves real model evidence.
    fn optimize(
        &mut self,
        _objective: &mut dyn CompensationObjective,
        _initial: ArrayView1<'_, f64>,
        _bounds: &DesignBox,
        _options: &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult> {
        Ok(CompensationSearchResult {
            design: array![1.0],
            termination: CompensationSearchTermination::CustomReturned,
            iterations: 0,
        })
    }
}

#[test]
/// Verify custom proposals before ranking and retain the better actual initial design.
fn compensation_custom_proposals_cannot_supply_false_success() {
    let calls = Cell::new(0);
    let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + samples.nrows());
        DesignEvaluation::new(
            samples
                .column(1)
                .mapv(|b| b + 0.5)
                .insert_axis(ndarray::Axis(1)),
            Array2::zeros((samples.nrows(), 0)),
        )
    });
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let mut evaluator = CompensationEvaluator::with_optimizer(
        base,
        space,
        CompensationOptions::default(),
        ProposedDesignOptimizer,
    )
    .unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert_eq!(
        operation.result.unwrap().performance_deficit(),
        &array![[0.5]]
    );
    assert_eq!(calls.get(), 2);
    assert_eq!(operation.model_work.base_rows, 2);
}

#[test]
/// Recover physical feasibility during native polling and reject a custom proposal with better performance but violated physics.
fn compensation_uses_physical_constraints_for_search_and_selection() {
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        let b = samples.column(1).to_owned().insert_axis(ndarray::Axis(1));
        DesignEvaluation::new(b.mapv(|b| b - 0.75), b.mapv(|b| 0.25 - b))
    });
    let mut native =
        CompensationEvaluator::new(base, space.clone(), CompensationOptions::default()).unwrap();
    let recovered = evaluate_with_work(
        &mut native,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    )
    .result
    .unwrap();
    assert!(
        recovered
            .performance_deficit()
            .iter()
            .all(|value| *value <= 0.0)
    );
    assert!(
        recovered
            .physical_feasibility_deficit()
            .iter()
            .all(|value| *value <= 0.0)
    );

    let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        let b = samples.column(1).to_owned().insert_axis(ndarray::Axis(1));
        DesignEvaluation::new(
            b.mapv(|b| if b > 0.0 { -10.0 } else { 1.0 }),
            b.mapv(|b| b - 0.5),
        )
    });
    let propose = |_objective: &mut dyn CompensationObjective,
                   _initial: ArrayView1<'_, f64>,
                   _bounds: &DesignBox,
                   _options: &CompensationSearchOptions| {
        Ok(CompensationSearchResult {
            design: array![1.0],
            termination: CompensationSearchTermination::CustomReturned,
            iterations: 0,
        })
    };
    let mut custom =
        CompensationEvaluator::with_optimizer(base, space, CompensationOptions::default(), propose)
            .unwrap();
    let selected = evaluate_with_work(
        &mut custom,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    )
    .result
    .unwrap();
    assert_eq!(selected.performance_deficit(), &array![[1.0]]);
    assert_eq!(selected.physical_feasibility_deficit(), &array![[-0.5]]);
}

#[test]
/// Rank conflicting infeasible starts consistently, verify custom proposals, and preserve fresh noisy final evidence and work counts.
fn explicit_selection_policy_controls_infeasible_starts_and_actual_final_evidence() {
    assert_eq!(
        CompensationOptions::default().selection_policy,
        CompensationSelectionPolicy::PerformanceScore
    );
    for policy in [
        CompensationSelectionPolicy::PerformanceScore,
        CompensationSelectionPolicy::PhysicalViolationThenPerformance,
    ] {
        for noisy in [false, true] {
            let calls = Cell::new(0_usize);
            let first_solver_start = Cell::new(None);
            let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
                calls.set(calls.get() + samples.nrows());
                let (performance, physical) = if noisy && calls.get() == 4 {
                    // Fresh verification can contradict the better earlier observation at this exact design.
                    (99.0, 7.0)
                } else if samples[(0, 1)] == 0.0 {
                    (-10.0, 5.0)
                } else {
                    (2.0, 1.0)
                };
                constant_evaluation(samples, performance, Some(physical))
            });
            let optimizer = |_objective: &mut dyn CompensationObjective,
                             initial: ArrayView1<'_, f64>,
                             _bounds: &DesignBox,
                             _search: &CompensationSearchOptions| {
                first_solver_start.set(Some(initial[0]));
                // Propose the other already examined witness. Its real evidence must govern selection.
                Ok(CompensationSearchResult {
                    design: array![1.0 - initial[0]],
                    termination: CompensationSearchTermination::CustomReturned,
                    iterations: 0,
                })
            };
            let options = CompensationOptions {
                initial_design: Some(array![0.0]),
                additional_starts: vec![array![1.0]],
                use_center: false,
                use_closest: false,
                maximum_optimizations: Some(1),
                noisy_repeats: noisy,
                selection_policy: policy,
                retention: CompensationRetention {
                    designs: true,
                    scores: true,
                    initial_counts: true,
                    searches: true,
                    ..CompensationRetention::default()
                },
                ..CompensationOptions::default()
            };
            let space =
                CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
            let mut evaluator =
                CompensationEvaluator::with_optimizer(base, space, options, optimizer).unwrap();
            let operation = evaluate_with_work(
                &mut evaluator,
                array![[0.0]].view(),
                ModelWorkPolicy::default(),
            );
            let evaluation = operation.result.unwrap();
            let (selected_b, performance, physical) = match policy {
                CompensationSelectionPolicy::PerformanceScore => (0.0, -10.0, 5.0),
                CompensationSelectionPolicy::PhysicalViolationThenPerformance => (1.0, 2.0, 1.0),
            };
            assert_eq!(first_solver_start.get(), Some(selected_b));
            assert_eq!(
                evaluation.performance_deficit(),
                &array![[if noisy { 99.0 } else { performance }]]
            );
            assert_eq!(
                evaluation.physical_feasibility_deficit(),
                &array![[if noisy { 7.0 } else { physical }]]
            );
            let expected_rows = if noisy { 4 } else { 2 };
            assert_eq!(operation.model_work.total_rows, expected_rows);
            assert_eq!(operation.model_work.base_rows, expected_rows);
            assert_eq!(calls.get(), expected_rows);
            let diagnostics = evaluator.diagnostics().unwrap();
            assert_eq!(diagnostics.selection_policy, policy);
            let row = &diagnostics.samples[0];
            assert_eq!(row.b_space_selected.as_ref().unwrap(), &array![selected_b]);
            assert_eq!(row.number_of_evaluations, expected_rows);
            assert_eq!(row.number_initial_evaluations, Some(2));
            let expected_score = if noisy { 99.0 } else { performance };
            assert!((row.performance_score.unwrap() - expected_score).abs() < 1e-12);
            assert_eq!(
                row.search_outputs.as_ref().unwrap()[0].design,
                array![1.0 - selected_b]
            );
            assert_eq!(
                row.final_evaluation_source,
                Some(if noisy {
                    CompensationEvidenceSource::FreshFinalVerification
                } else {
                    CompensationEvidenceSource::OwnedModelEvaluation
                })
            );
        }
    }
}

#[test]
/// Retain the policy's best actual solver trial even when a custom optimizer returns a different proposal or hits a work limit.
fn selection_policy_retains_actual_trial_evidence_through_proposal_and_work_limit() {
    for policy in [
        CompensationSelectionPolicy::PerformanceScore,
        CompensationSelectionPolicy::PhysicalViolationThenPerformance,
    ] {
        for maximum_rows in [None, Some(2)] {
            let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
                let (performance, physical) = if samples[(0, 1)] == 0.0 {
                    (-10.0, 5.0)
                } else if samples[(0, 1)] == 0.25 {
                    (2.0, 1.0)
                } else {
                    (1.0, 2.0)
                };
                constant_evaluation(samples, performance, Some(physical))
            });
            let optimizer = |objective: &mut dyn CompensationObjective,
                             _initial: ArrayView1<'_, f64>,
                             _bounds: &DesignBox,
                             _search: &CompensationSearchOptions| {
                objective.evaluate(array![0.25].view())?;
                Ok(CompensationSearchResult {
                    design: array![0.5],
                    termination: CompensationSearchTermination::CustomReturned,
                    iterations: 1,
                })
            };
            let options = CompensationOptions {
                initial_design: Some(array![0.0]),
                use_center: false,
                use_closest: false,
                maximum_optimizations: Some(1),
                selection_policy: policy,
                retention: CompensationRetention {
                    designs: true,
                    ..CompensationRetention::default()
                },
                ..CompensationOptions::default()
            };
            let space =
                CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
            let mut evaluator =
                CompensationEvaluator::with_optimizer(base, space, options, optimizer).unwrap();
            let operation = evaluate_with_work(
                &mut evaluator,
                array![[0.0]].view(),
                ModelWorkPolicy { maximum_rows },
            );
            let (selected_b, performance, physical) = match policy {
                CompensationSelectionPolicy::PerformanceScore => (0.0, -10.0, 5.0),
                CompensationSelectionPolicy::PhysicalViolationThenPerformance => (0.25, 2.0, 1.0),
            };
            let evaluation = if maximum_rows.is_some() {
                let failure = operation.result.unwrap_err();
                assert!(failure.work_limit().is_some());
                let partial = failure.partial_evidence.last().unwrap();
                assert_eq!(partial.sample_indices, vec![0]);
                assert_eq!(partial.finalized, vec![false]);
                partial.evaluation.clone()
            } else {
                operation.result.unwrap()
            };
            assert_eq!(evaluation.performance_deficit(), &array![[performance]]);
            assert_eq!(
                evaluation.physical_feasibility_deficit(),
                &array![[physical]]
            );
            assert_eq!(
                operation.model_work.total_rows,
                if maximum_rows.is_some() { 2 } else { 3 }
            );
            let diagnostics = evaluator.diagnostics().unwrap();
            assert_eq!(diagnostics.selection_policy, policy);
            assert_eq!(
                diagnostics.samples[0].b_space_selected.as_ref().unwrap(),
                &array![selected_b]
            );
            assert_eq!(
                diagnostics.samples[0].status,
                if maximum_rows.is_some() {
                    CompensationRowStatus::Incomplete
                } else {
                    CompensationRowStatus::Complete
                }
            );
        }
    }
}

#[test]
/// Stop before custom-proposal verification exceeds the actual-work cap and preserve the initial evidence as incomplete.
fn compensation_limit_preserves_partial_candidate_and_counts() {
    let base =
        LeafEvaluator::new(|samples: ArrayView2<'_, f64>| constant_evaluation(samples, 1.0, None));
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let mut evaluator = CompensationEvaluator::with_optimizer(
        base,
        space,
        CompensationOptions::default(),
        ProposedDesignOptimizer,
    )
    .unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0], [1.0]].view(),
        ModelWorkPolicy {
            maximum_rows: Some(1),
        },
    );
    let failure = operation.result.unwrap_err();
    assert!(failure.work_limit().is_some());
    assert_eq!(operation.model_work.total_rows, 1);
    let partial = failure.partial_evidence.last().unwrap();
    assert_eq!(partial.sample_indices, vec![0]);
    assert_eq!(partial.finalized, vec![false]);
    assert_eq!(partial.evaluation.performance_deficit(), &array![[1.0]]);
    let diagnostics = evaluator.diagnostics().unwrap();
    assert_eq!(diagnostics.samples[0].number_of_evaluations, 1);
    assert_eq!(
        diagnostics.samples[1].status,
        CompensationRowStatus::NotProcessed
    );
}

#[test]
/// Attribute every nested low/high leaf to its A row, including partial work in a stopped second A row.
fn compensation_counts_nested_fidelity_work_before_outer_limit() {
    let base = MultiFidelityEvaluator::new(
        LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
            constant_evaluation(samples, 1.0, Some(-1.0))
        }),
        LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
            constant_evaluation(samples, -1.0, Some(-1.0))
        }),
        select_all,
    );
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let mut evaluator =
        CompensationEvaluator::new(base, space, CompensationOptions::default()).unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0], [1.0]].view(),
        ModelWorkPolicy {
            maximum_rows: Some(3),
        },
    );
    let failure = operation.result.unwrap_err();
    assert_eq!(operation.model_work.total_rows, 3);
    assert_eq!(operation.model_work.low_rows, 2);
    assert_eq!(operation.model_work.high_rows, 1);
    let diagnostics = evaluator.diagnostics().unwrap();
    assert_eq!(diagnostics.samples[0].number_of_evaluations, 2);
    assert_eq!(diagnostics.samples[1].number_of_evaluations, 1);
    assert_eq!(
        failure.partial_evidence.last().unwrap().finalized,
        vec![true]
    );
}

#[test]
/// Disable deterministic cache reuse in noisy mode and return fresh final selected-design evidence.
fn noisy_compensation_does_not_reuse_stale_satisfying_deficits() {
    let calls = Rc::new(Cell::new(0));
    let shared = Rc::clone(&calls);
    let base = LeafEvaluator::new(move |samples: ArrayView2<'_, f64>| {
        shared.set(shared.get() + 1);
        constant_evaluation(samples, if shared.get() < 3 { -1.0 } else { 7.0 }, None)
    });
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        initial_design: Some(array![0.0]),
        noisy_repeats: true,
        maximum_optimizations: Some(0),
        do_not_optimize_if_initial_is_valid: false,
        ..CompensationOptions::default()
    };
    let mut evaluator = CompensationEvaluator::new(base, space, options).unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert_eq!(
        operation.result.unwrap().performance_deficit(),
        &array![[7.0]]
    );
    assert_eq!(operation.model_work.total_rows, 3);
    assert_eq!(calls.get(), 3);
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0].final_evaluation_source,
        Some(CompensationEvidenceSource::FreshFinalVerification)
    );
}

#[test]
/// Return a declared empty schema without model work and distinguish retained empty paths from disabled paths.
fn empty_compensation_requires_available_schema_and_preserves_retention() {
    let calls = Cell::new(0);
    let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        constant_evaluation(samples, -1.0, None)
    });
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![0.0]).unwrap();
    let options = CompensationOptions {
        requirement_widths: Some((2, 0)),
        retention: CompensationRetention {
            path: true,
            ..CompensationRetention::default()
        },
        ..CompensationOptions::default()
    };
    let mut evaluator = CompensationEvaluator::new(base, space, options).unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        Array2::zeros((0, 1)).view(),
        ModelWorkPolicy {
            maximum_rows: Some(0),
        },
    );
    let evaluation = operation.result.unwrap();
    assert_eq!(evaluation.performance_deficit().dim(), (0, 2));
    assert_eq!(evaluation.physical_feasibility_deficit().dim(), (0, 0));
    assert_eq!(operation.model_work.total_rows, 0);
    assert_eq!(calls.get(), 0);
    assert_eq!(
        evaluator.diagnostics().unwrap().a_space_path_order,
        Some(Vec::new())
    );
}

#[test]
/// Reject malformed inputs before any model rows, and keep extreme finite midpoints representable.
fn compensation_validates_a_bounds_and_preserves_extreme_midpoint() {
    let space = CompensationSpace::new(
        vec![true, false],
        array![-1.0, -f64::MAX],
        array![1.0, f64::MAX],
    )
    .unwrap();
    let calls = Cell::new(0);
    let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        assert_eq!(samples[(0, 1)], 0.0);
        constant_evaluation(samples, -1.0, None)
    });
    let mut evaluator =
        CompensationEvaluator::new(base, space, CompensationOptions::default()).unwrap();
    let invalid = evaluate_with_work(
        &mut evaluator,
        array![[2.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert!(invalid.result.is_err());
    assert_eq!(invalid.model_work.total_rows, 0);
    assert_eq!(calls.get(), 0);
    let valid = evaluate_with_work(
        &mut evaluator,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    );
    assert!(valid.result.is_ok());
    assert_eq!(calls.get(), 1);
}
