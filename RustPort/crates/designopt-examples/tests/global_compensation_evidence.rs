//! Protect actual global compensation witnesses and unchanged typed leaf-work exhaustion.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, Result};
use designopt_examples::global_compensation::{
    GlobalCompensationOptimizer, GlobalCompensationOptions,
};
use designopt_sso::evaluation::{
    CompensationEvaluator, CompensationEvidenceSource, CompensationOptions, CompensationRetention,
    CompensationSelectionPolicy, CompensationSpace,
};
use designopt_sso::model_work::{LeafEvaluator, ModelWorkPolicy, evaluate_with_work};
use ndarray::{Array2, array};

/// Discover an explicitly supplied disconnected basin, verify its actual model response, then preserve an exact small row cap.
#[test]
fn global_compensation_keeps_owned_witnesses_and_typed_leaf_limits() -> Result<()> {
    for cap in [64, 4] {
        let mut rows = 0;
        let model = |samples: ndarray::ArrayView2<'_, f64>| {
            rows += samples.nrows();
            let performance = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
                (samples[(row, 1)] - 0.8).powi(2) - 0.0001
            });
            let physical = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
                ((samples[(row, 1)] - 0.15).powi(2) - 0.0004)
                    .min((samples[(row, 1)] - 0.8).powi(2) - 0.0004)
            });
            DesignEvaluation::new(performance, physical)
        };
        let mut global = GlobalCompensationOptions {
            initial_population: Some(array![[0.15], [0.35], [0.6], [0.8]]),
            seed: 42,
            ..Default::default()
        };
        global.global.population.population_size = 4;
        global.global.population.max_iterations = 2;
        global.global.population.max_evaluations = 16;
        let mut evaluator = CompensationEvaluator::with_optimizer(
            LeafEvaluator::new(model),
            CompensationSpace::new(vec![true, false], array![0.0], array![1.0])?,
            CompensationOptions {
                selection_policy: CompensationSelectionPolicy::PhysicalViolationThenPerformance,
                initial_design: Some(array![0.15]),
                use_center: false,
                use_closest: false,
                use_current: false,
                use_additional: false,
                maximum_optimizations: Some(1),
                noisy_repeats: true,
                model_work: ModelWorkPolicy {
                    maximum_rows: Some(cap),
                },
                retention: CompensationRetention {
                    designs: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            GlobalCompensationOptimizer {
                options: global,
                diagnostics: None,
            },
        )?;
        let operation = evaluate_with_work(
            &mut evaluator,
            array![[0.0]].view(),
            ModelWorkPolicy::default(),
        );
        if cap == 64 {
            let evaluation = operation
                .result
                .expect("the explicit population contains a satisfying basin");
            assert!(evaluation.performance_deficit()[(0, 0)] <= 0.0);
            assert!(evaluation.physical_feasibility_deficit()[(0, 0)] <= 0.0);
            let evidence = &evaluator.diagnostics().unwrap().samples[0];
            let b = evidence.b_space_selected.as_ref().unwrap()[0];
            assert!((b - 0.8).abs() <= 0.01);
            assert_eq!(
                evidence.final_evaluation_source,
                Some(CompensationEvidenceSource::FreshFinalVerification)
            );
        } else {
            let failure = operation
                .result
                .expect_err("the fifth leaf attempt must exceed the four-row cap");
            assert_eq!(failure.work_limit().unwrap().maximum_rows, 4);
            assert!(!failure.partial_evidence.is_empty());
            assert_eq!(operation.model_work.total_rows, 4);
        }
        drop(evaluator);
        assert_eq!(rows, operation.model_work.total_rows);
    }
    Ok(())
}
