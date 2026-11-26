//! Find a satisfying adjustment across disconnected physically feasible intervals using an explicit global search policy.
//! From `designoptrs`: `cargo run -p designopt-examples --bin global_compensation -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, DesignEvaluator, Result};
use designopt_examples::{
    Capabilities, RunOptions,
    global_compensation::{GlobalCompensationOptimizer, GlobalCompensationOptions},
    say,
};
use designopt_sso::evaluation::{
    CompensationEvaluator, CompensationOptions, CompensationRetention, CompensationSelectionPolicy,
    CompensationSpace,
};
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

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Find a satisfying adjustment across disconnected physically \
     feasible intervals using an explicit global search policy.";

/// Keep `a=0`, start at `b=0.15`, then test a declared global initial population spanning two physical basins.
/// Every trial passes through the owned compensation objective. Final verification is fresh because noisy repeats are explicitly enabled.
/// Population size and search budgets change discovery cost and can change solution quality. They do not certify global completeness.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut options = GlobalCompensationOptions {
        initial_population: Some(array![[0.15], [0.35], [0.6], [0.8]]),
        seed: 42,
        retain_diagnostics: out.diagnostics(),
        ..Default::default()
    };
    options.global.population.population_size = 4;
    options.global.population.max_iterations = 8;
    options.global.population.max_evaluations = Some(40);
    // Keep searching after the first valid design, for a better margin.
    options.stop_when_valid = false;
    let optimizer = GlobalCompensationOptimizer {
        options,
        diagnostics: None,
    };
    let mut evaluator = CompensationEvaluator::with_optimizer(
        disconnected_model,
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
                evaluations: out.diagnostics(),
                searches: out.diagnostics(),
                ..Default::default()
            },
            ..Default::default()
        },
        optimizer,
    )?;
    let evaluation = evaluator.evaluate(array![[0.0]].view())?;
    say!(
        out,
        "Selected performance deficits {}; physical deficits {}",
        evaluation.performance_deficit(),
        evaluation.physical_feasibility_deficit()
    );
    let diagnostics = evaluator
        .diagnostics()
        .expect("a completed evaluation retains counts");
    say!(out, "Model rows: {}", diagnostics.number_of_evaluations);
    say!(
        out,
        "Final evidence selection policy: {:?}",
        diagnostics.selection_policy
    );
    for row in &diagnostics.samples {
        say!(
            out,
            "Selected B-space design {:?}; stop reason {:?}; model rows {}",
            row.b_space_selected,
            row.termination,
            row.number_of_evaluations
        );
    }
    let (_, optimizer) = evaluator.into_parts();
    if let Some(diagnostics) = optimizer.diagnostics {
        say!(
            out,
            "Global stop {:?}; global objective calls {}; objective requests {}; completed {}",
            diagnostics.global_stop,
            diagnostics.global_objective_calls,
            diagnostics.oracle_requests,
            diagnostics.completed
        );
    }
    say!(
        out,
        "The declared population includes the second basin. Random populations can miss it."
    );
    say!(
        out,
        "This run keeps searching after the first valid design, so it spends additional counted model rows."
    );
    out.finish()?;
    Ok(())
}
