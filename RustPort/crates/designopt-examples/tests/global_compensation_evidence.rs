//! Protect actual global compensation witnesses and unchanged typed leaf-work exhaustion.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, DesignEvaluator, Result};
use designopt_examples::global_compensation::{
    GlobalCompensationOptimizer, GlobalCompensationOptions,
};
use designopt_sso::evaluation::{
    CompensationEvaluator, CompensationOptions, CompensationRetention, CompensationRowTermination,
    CompensationSelectionPolicy, CompensationSpace,
};
use ndarray::{Array2, array};

/// Discover an explicitly supplied disconnected basin and verify its actual model response.
/// Protects against a global proposal that replaces the owned model evidence of the selected row.
#[test]
fn global_compensation_keeps_owned_witnesses() -> Result<()> {
    let model = |samples: ndarray::ArrayView2<'_, f64>| {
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
    global.global.population.max_evaluations = Some(16);
    let mut evaluator = CompensationEvaluator::with_optimizer(
        model,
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
    let evaluation = evaluator.evaluate(array![[0.0]].view())?;
    assert!(evaluation.performance_deficit()[(0, 0)] <= 0.0);
    assert!(evaluation.physical_feasibility_deficit()[(0, 0)] <= 0.0);
    let evidence = &evaluator.diagnostics().unwrap().samples[0];
    let b = evidence.b_space_selected.as_ref().unwrap()[0];
    assert!((b - 0.8).abs() <= 0.01);
    assert_eq!(
        evidence.termination,
        Some(CompensationRowTermination::ValidRefinement)
    );
    Ok(())
}
