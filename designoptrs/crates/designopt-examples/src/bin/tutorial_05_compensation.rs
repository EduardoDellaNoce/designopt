//! Hold an early design choice fixed and search a bounded adjustment for each input row.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_05_compensation -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, DesignEvaluator, Result, score_deficits};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::evaluation::{
    CompensationEvaluator, CompensationOptions, CompensationRetention, CompensationSpace,
};
use ndarray::{Array2, ArrayView2, array};

/// Search `b` in `[0, 1]` for each dimensionless fixed `a`, with `(a+b-1)^2 <= 0.01`.
/// A-space contains fixed choices. B-space contains adjustable choices. Output deficits retain original A-row order.
/// Satisfying candidates need only enter the tolerance band. A failed local search does not prove infeasibility.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: false,
        },
    )?
    .start()?;
    let a_samples = array![[-0.2], [0.1], [0.5], [0.9], [1.2]];
    let model = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        let deficit = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
            (samples[(row, 0)] + samples[(row, 1)] - 1.0).powi(2) - 0.01
        });
        DesignEvaluation::new(deficit, Array2::zeros((samples.nrows(), 0)))
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0])?;
    let options = CompensationOptions {
        retention: CompensationRetention {
            designs: out.diagnostics(),
            searches: out.diagnostics(),
            path: out.diagnostics(),
            scores: out.diagnostics(),
            evaluations: out.diagnostics(),
            // Retains completed verification records without requesting extra model rows.
            base_evaluations: out.diagnostics(),
        },
        ..Default::default()
    };
    let mut evaluator = CompensationEvaluator::new(model, space, options)?;
    // Native sequential quadratic programming builds local derivative-based B-space subproblems.
    // Physical residual checks remain separate from the solver's numerical convergence evidence.
    // The valid-start shortcut saves work and can select a smaller margin than a full search.
    let evaluation = evaluator.evaluate(a_samples.view())?;
    say!(
        out,
        "Model rows: {}",
        evaluator
            .diagnostics()
            .expect("the evaluation ran")
            .number_of_evaluations
    );
    let labels = score_deficits(evaluation.performance_deficit().view(), None)?.0;
    say!(out, "Fixed A rows: {}", a_samples.column(0));
    say!(
        out,
        "Selected deficits: {}",
        evaluation.performance_deficit().column(0)
    );
    say!(out, "Satisfying evidence: {labels}");
    say!(
        out,
        "Analytic existence interval for A: [-0.1, 1.1], because |a+b-1| <= 0.1 and b is in [0,1]"
    );
    if let Some(diagnostics) = evaluator.diagnostics() {
        say!(
            out,
            "Search policy completed: {}; elapsed {:.6} seconds",
            diagnostics.completed,
            diagnostics.elapsed_seconds
        );
        for (index, sample) in diagnostics.samples.iter().enumerate() {
            say!(
                out,
                "A row {index}: {:?}, {} actual model rows",
                sample.status,
                sample.number_of_evaluations
            );
            if out.diagnostics() {
                say!(
                    out,
                    "  Selected B: {:?}; searches: {:?}",
                    sample.b_space_selected,
                    sample.search_outputs
                );
            }
        }
    }
    out.finish()?;
    Ok(())
}
