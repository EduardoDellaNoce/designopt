//! Find a satisfying adjustment across disconnected physically feasible intervals using an explicit global search policy.
//! From `designoptrs`: `cargo run -p designopt-examples --bin global_compensation -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--diagnostics` also retains the evaluations and the search records of the run. `--help` lists the options.
//!
//! Problem: a design is `[a, b]`. The A-space coordinate `a` is fixed at 0. The B-space coordinate `b` in `[0, 1]`
//! compensates. `b` is physically feasible within 0.02 of 0.15 or of 0.8, two disconnected intervals. A design is
//! good when `|b - (0.805 + a)| <= 0.01`. For `a = 0`, the valid designs are `b` in `[0.795, 0.815]`, inside the
//! second interval only. The search starts at `b = 0.15`, inside the first interval, where no design is good.
//!
//! Why: a search that starts in the first interval can stay there. The global policy runs differential evolution
//! with a declared initial population `[0.15, 0.35, 0.6, 0.8]` that reaches into the second interval. Every trial
//! passes through the compensation objective, so the counts include every model row. `noisy_repeats` evaluates
//! each refinement result again before it competes, so the final selection rests on a fresh observation.
//!
//! Output: the selected performance and physical feasibility deficits (both at most zero for a valid design), the
//! number of model rows, the selection policy, the selected B-space design with its stop reason, and the stop and
//! the objective-call counts of the global search.
//!
//! Limits: the population size and the search budgets change the discovery cost and can change the solution
//! quality. A finished search does not certify that no better design exists. Change the initial population, for
//! example to drop the member 0.8, and compare the selected design.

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

/// Evaluate finite `[a, b]` rows of the dimensionless problem of the file header.
///
/// Output: one performance deficit `(b - (0.805 + a))^2 - 0.01^2` and one physical feasibility deficit, the
/// smaller of `(b - 0.15)^2 - 0.02^2` and `(b - 0.8)^2 - 0.02^2`, per row.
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

/// Run the global compensation search for `a = 0` and print the selected design and its work counts.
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
