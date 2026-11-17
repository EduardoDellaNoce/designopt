//! Correct selected approximate responses near a requirement boundary with a detailed native model.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_04_multi_fidelity -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, DesignEvaluator, Result, score_deficits};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::evaluation::{MultiFidelityEvaluator, ScoreThreshold, ScoreThresholdDecision};
use ndarray::{Array2, ArrayView2, array};

/// Compare biased and exact dimensionless squared-radius deficits for finite scalar designs.
/// The exact requirement is `x^2 <= 1`. Low fidelity adds a known positive bias of 0.1.
/// The chosen score band is an illustrative rule. Its validity does not extend to other approximation errors.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: false,
        },
    )?
    .start()?;
    let samples = array![[0.0], [0.8], [0.96], [1.0], [1.02], [1.3]];
    let low = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        DesignEvaluation::new(
            samples.mapv(|x| x * x - 1.0 + 0.1),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let high = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        DesignEvaluation::new(
            samples.mapv(|x| x * x - 1.0),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let low_labels = score_deficits(low(samples.view())?.performance_deficit().view(), None)?.0;
    let decision = ScoreThresholdDecision {
        performance: ScoreThreshold::symmetric(0.2)?,
        ..Default::default()
    };
    let mut combined = MultiFidelityEvaluator::new(low, high, decision);
    combined.set_retain_evaluations(out.diagnostics());

    // All rows use low fidelity. Only selected rows need detailed performance replacement.
    // By default, unselected rows keep their low-fidelity physical deficits.
    let corrected = combined.evaluate(samples.view())?;
    let diagnostics = combined.diagnostics().expect("the evaluation ran");
    say!(
        out,
        "Model rows: low {}, high {}",
        diagnostics.low_rows,
        diagnostics.high_rows
    );
    let corrected_labels = score_deficits(corrected.performance_deficit().view(), None)?.0;
    let exact_labels = score_deficits(high(samples.view())?.performance_deficit().view(), None)?.0;
    say!(out, "Approximate labels: {low_labels}");
    say!(out, "Corrected labels:   {corrected_labels}");
    say!(out, "Exact labels:       {exact_labels}");
    say!(
        out,
        "Unselected rows retain approximate evidence. A narrow band can miss model errors outside the band."
    );
    if let Some(diagnostics) = combined.diagnostics() {
        say!(
            out,
            "Policy completed: {}; elapsed {:.6} seconds",
            diagnostics.completed,
            diagnostics.elapsed_seconds
        );
        if out.diagnostics() {
            say!(
                out,
                "Detailed performance mask: {:?}",
                diagnostics.performance_selected
            );
        }
    }
    out.finish()?;
    Ok(())
}
