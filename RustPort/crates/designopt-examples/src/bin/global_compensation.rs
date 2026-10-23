//! Find a satisfying adjustment across disconnected physically feasible intervals using an explicit global search policy.
//! From `RustPort`: `cargo run -p designopt-examples --bin global_compensation -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, Result};
use designopt_examples::{
    LessonOptions,
    global_compensation::{GlobalCompensationOptimizer, GlobalCompensationOptions},
};
use designopt_sso::evaluation::{
    CompensationEvaluator, CompensationOptions, CompensationRetention, CompensationSearchOptions,
    CompensationSelectionPolicy, CompensationSpace,
};
use designopt_sso::model_work::{LeafEvaluator, ModelWorkPolicy, evaluate_with_work};
use ndarray::{Array2, ArrayView2, array};

/// Evaluate finite `[fixed_a, adjustable_b]` rows for a dimensionless disconnected adjustment study.
/// Physical intervals are centered at 0.15 and 0.8 with half-width 0.02. Performance needs `|b-(0.805+a)| <= 0.01`.
/// This analytic example separates basin discovery from the physical model's actual deficit evidence.
fn disconnected_model(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let performance = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (samples[(row, 1)] - (0.805 + samples[(row, 0)])).powi(2) - 0.01_f64.powi(2)
    });
    let physical = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        ((samples[(row, 1)] - 0.15).powi(2) - 0.02_f64.powi(2))
            .min((samples[(row, 1)] - 0.8).powi(2) - 0.02_f64.powi(2))
    });
    DesignEvaluation::new(performance, physical)
}

/// Keep `a=0`, start at `b=0.15`, then test a declared global initial population spanning two physical basins.
/// Every trial passes through the owned compensation objective. Final verification is fresh because noisy repeats are explicitly enabled.
/// Population size and search budgets change discovery cost and can change solution quality. They do not certify global completeness.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let command = LessonOptions::from_env()?;
    let mut options = GlobalCompensationOptions {
        initial_population: Some(array![[0.15], [0.35], [0.6], [0.8]]),
        seed: 42,
        retain_diagnostics: command.diagnostics,
        ..Default::default()
    };
    options.global.population.population_size = 4;
    options.global.population.max_iterations = 8;
    options.global.population.max_evaluations = 40;
    let optimizer = GlobalCompensationOptimizer {
        options,
        diagnostics: None,
    };
    let mut evaluator = CompensationEvaluator::with_optimizer(
        LeafEvaluator::new(disconnected_model),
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
                maximum_rows: Some(128),
            },
            search: CompensationSearchOptions {
                stop_when_satisfied: false,
                ..Default::default()
            },
            retention: CompensationRetention {
                designs: true,
                evaluations: command.diagnostics,
                searches: command.diagnostics,
                ..Default::default()
            },
            ..Default::default()
        },
        optimizer,
    )?;
    let operation = evaluate_with_work(
        &mut evaluator,
        array![[0.0]].view(),
        ModelWorkPolicy::default(),
    );
    println!(
        "Actual leaf-model rows: {}",
        operation.model_work.total_rows
    );
    let evaluation = operation.result?;
    println!(
        "Selected performance deficits {}; physical deficits {}",
        evaluation.performance_deficit(),
        evaluation.physical_feasibility_deficit()
    );
    let diagnostics = evaluator
        .diagnostics()
        .expect("a completed evaluation retains counts");
    println!(
        "Final evidence selection policy: {:?}",
        diagnostics.selection_policy
    );
    for row in &diagnostics.samples {
        println!(
            "Selected B {:?}; final witness source {:?}; actual rows {}",
            row.b_space_selected, row.final_evaluation_source, row.number_of_evaluations
        );
    }
    let (_, optimizer) = evaluator.into_parts();
    if let Some(diagnostics) = optimizer.diagnostics {
        println!(
            "Global stop {:?}; global objective calls {}; objective requests {}; local polish {}; completed {}",
            diagnostics.global_stop,
            diagnostics.global_objective_calls,
            diagnostics.oracle_requests,
            diagnostics.local_polish_attempted,
            diagnostics.completed
        );
    }
    println!("The declared population includes the second basin. Random populations can miss it.");
    println!(
        "This run requests margin improvement after satisfaction, so local polishing spends additional counted model work."
    );
    Ok(())
}
