//! Protect native constrained compensation, original rejection signals, and actual model-work termination.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_point::constrained::SequentialOptions;
use designopt_sso::{LabelScorers, evaluation::*, model_work::*};
use ndarray::{Array2, ArrayView1, ArrayView2, array};

#[test]
/// Minimize configured mutable performance scores with native quadratic models while retaining inactive physical requirements.
fn native_constrained_default_uses_actual_custom_scores_and_retains_solver_evidence() {
    let model = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            array![[(samples[(0, 1)] - 0.3).powi(2) + 1.0]],
            array![[f64::NEG_INFINITY]],
        )
    };
    let options = CompensationOptions {
        initial_design: Some(array![0.8]),
        use_center: false,
        retention: CompensationRetention {
            designs: true,
            scores: true,
            searches: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
    let mut evaluator =
        CompensationEvaluator::new(LeafEvaluator::new(model), space, options).unwrap();
    let mut scoring = |deficits: ArrayView2<'_, f64>, _weights: ArrayView1<'_, f64>| {
        Ok(deficits.column(0).mapv(|value| value * 7.0))
    };
    let mut callbacks = CompensationCallbacks {
        scorers: LabelScorers {
            performance_bad: Some(&mut scoring),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut context = ModelWorkContext::default();
    let evaluation = evaluator
        .evaluate_with_callbacks(array![[0.0]].view(), &mut context, &mut callbacks)
        .unwrap();
    let diagnostics = evaluator.diagnostics().unwrap();
    let row = &diagnostics.samples[0];
    assert!((row.b_space_selected.as_ref().unwrap()[0] - 0.3).abs() < 1e-4);
    assert!((row.performance_score.unwrap() - 7.0).abs() < 1e-7);
    assert_eq!(
        evaluation.physical_feasibility_deficit(),
        &array![[f64::NEG_INFINITY]]
    );
    assert_eq!(row.number_of_evaluations, context.summary().total_rows);
    let solver = row.solver_evidence.as_ref().unwrap()[0].as_ref().unwrap();
    assert_eq!(solver.feasible, Some(true));
    assert!(solver.final_checked);
    assert!(solver.objective_calls > 0 && solver.constraint_calls > 0);
    assert_eq!(
        row.search_outputs.as_ref().unwrap()[0].termination,
        CompensationSearchTermination::NativeConstrained
    );
    let (_, native) = evaluator.into_parts();
    assert!(native.last_result().is_some());
}

#[test]
/// Return original positive-infinity rejection in either group without certifying physical feasibility from finite solver views.
fn native_constrained_rejection_cannot_become_successful_compensation() {
    for physical_rejection in [false, true] {
        let model = |_: ArrayView2<'_, f64>| {
            DesignEvaluation::new(
                array![[if physical_rejection {
                    -1.0
                } else {
                    f64::INFINITY
                }]],
                array![[if physical_rejection {
                    f64::INFINITY
                } else {
                    -1.0
                }]],
            )
        };
        let options = CompensationOptions {
            retention: CompensationRetention {
                searches: true,
                scores: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
        let mut evaluator =
            CompensationEvaluator::new(LeafEvaluator::new(model), space, options).unwrap();
        let operation = evaluate_with_work(
            &mut evaluator,
            array![[0.0]].view(),
            ModelWorkPolicy::default(),
        );
        let result = operation.result.unwrap();
        assert!(
            result
                .performance_deficit()
                .iter()
                .chain(result.physical_feasibility_deficit().iter())
                .any(|value| *value == f64::INFINITY)
        );
        assert_eq!(operation.model_work.total_rows, 1);
        let row = &evaluator.diagnostics().unwrap().samples[0];
        assert_eq!(row.performance_score, Some(f64::INFINITY));
        let evidence = row.solver_evidence.as_ref().unwrap()[0].as_ref().unwrap();
        assert_eq!(evidence.feasible, Some(false));
        assert!(!evidence.converged);
    }
}

#[test]
/// Preserve the rich actual-leaf limit from inside native differentiation, including its partial observed candidate and exact count.
fn native_constrained_work_limit_remains_typed_partial_evidence() {
    let model = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            array![[(samples[(0, 1)] - 0.3).powi(2) + 1.0]],
            array![[-1.0]],
        )
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
    let mut evaluator = CompensationEvaluator::new(
        LeafEvaluator::new(model),
        space,
        CompensationOptions::default(),
    )
    .unwrap();
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0]].view(),
        ModelWorkPolicy {
            maximum_rows: Some(1),
        },
    );
    let failure = operation.result.unwrap_err();
    let limit = failure.work_limit().unwrap();
    assert_eq!(limit.summary.total_rows, 1);
    assert_eq!(limit.requested_rows, 1);
    assert_eq!(operation.model_work.total_rows, 1);
    let partial = failure.partial_evidence.last().unwrap();
    assert_eq!(partial.sample_indices, vec![0]);
    assert_eq!(partial.finalized, vec![false]);
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0].status,
        CompensationRowStatus::Incomplete
    );
}

struct RepeatObjective {
    rows: usize,
    noisy: bool,
}

impl CompensationObjective for RepeatObjective {
    /// Count one actual model row and return a fixed violating performance response with inactive physics.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> EvaluationResult<CompensationCandidate> {
        self.rows += 1;
        Ok(CompensationScoring::default().candidate(
            point.to_owned(),
            DesignEvaluation::new(array![[1.0]], array![[f64::NEG_INFINITY]])?,
        )?)
    }
    /// Expose repeat policy so separate native scalar and residual queries share evidence only when deterministic.
    fn noisy_repeats(&self) -> bool {
        self.noisy
    }
}

#[test]
/// Share deterministic objective/constraint queries and preserve every explicitly noisy repeat through the native adapter.
fn native_callback_cache_respects_explicit_noisy_repeats() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    for noisy in [false, true] {
        let mut options = SequentialOptions::default();
        options.common.max_iterations = 0;
        let mut optimizer = SequentialCompensationOptimizer::new(options)?;
        let mut objective = RepeatObjective { rows: 0, noisy };
        optimizer
            .optimize(
                &mut objective,
                array![0.5].view(),
                &bounds,
                &CompensationSearchOptions::default(),
            )
            .unwrap();
        // Unlimited qualification refreshes residuals without repeating the scalar objective.
        assert_eq!(objective.rows, if noisy { 4 } else { 1 });
        let result = optimizer.last_result().unwrap();
        assert_eq!(result.counts.objective, 1);
        assert_eq!(result.counts.constraints, 2);
        assert!(!result.converged);
    }
    Ok(())
}

#[test]
/// Reject malformed standalone optimizer observations as errors before indexing rows or trusting claimed satisfaction.
fn compensation_strategies_validate_observed_shape_identity_and_labels() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for malformed in 0..4 {
        for mut optimizer in [
            Box::new(SequentialCompensationOptimizer::default()) as Box<dyn CompensationOptimizer>,
            Box::new(CoordinateCompensationOptimizer),
        ] {
            let mut objective = |point: ArrayView1<'_, f64>| {
                let mut candidate = CompensationScoring::default().candidate(
                    point.to_owned(),
                    DesignEvaluation::new(array![[1.0]], array![[-1.0]])?,
                )?;
                match malformed {
                    0 => {
                        candidate.evaluation =
                            DesignEvaluation::new(Array2::zeros((0, 1)), Array2::zeros((0, 1)))?
                    }
                    1 => candidate.design[0] = 0.25,
                    2 => candidate.satisfying = true,
                    _ => candidate.score = f64::INFINITY,
                }
                Ok(candidate)
            };
            let failure = optimizer
                .optimize(
                    &mut objective,
                    array![0.5].view(),
                    &bounds,
                    &CompensationSearchOptions::default(),
                )
                .unwrap_err();
            assert!(matches!(failure.reason, EvaluationFailureReason::Model(_)));
        }
    }
}

#[test]
/// A changed response schema during native finite differences remains a model error, even if the solver catches transport errors.
fn native_solver_cannot_swallow_changed_observation_schema() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut optimizer = SequentialCompensationOptimizer::default();
    let mut calls = 0;
    let mut objective = |point: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(CompensationScoring::default().candidate(
            point.to_owned(),
            DesignEvaluation::new(Array2::ones((1, calls)), array![[-1.0]])?,
        )?)
    };
    let failure = optimizer
        .optimize(
            &mut objective,
            array![0.5].view(),
            &bounds,
            &CompensationSearchOptions::default(),
        )
        .unwrap_err();
    assert!(matches!(failure.reason, EvaluationFailureReason::Model(_)));
    assert!(optimizer.last_result().is_none());
    assert!(calls > 1);
}
