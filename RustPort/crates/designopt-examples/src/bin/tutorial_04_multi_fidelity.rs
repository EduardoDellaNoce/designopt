//! Correct selected approximate responses near a requirement boundary with a detailed native model.
//! From `RustPort`: `cargo run -p designopt-examples --bin tutorial_04_multi_fidelity -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignEvaluation, Result, score_deficits};
use designopt_examples::LessonOptions;
use designopt_sso::evaluation::{MultiFidelityEvaluator, ScoreThreshold, ScoreThresholdDecision};
use designopt_sso::model_work::{LeafEvaluator, ModelWorkPolicy, evaluate_with_work};
use ndarray::{Array2, ArrayView2, array};

/// Compare biased and exact dimensionless squared-radius deficits for finite scalar designs.
/// The exact requirement is `x^2 <= 1`. Low fidelity adds a known positive bias of 0.1.
/// The chosen score band is an illustrative rule. Its validity does not extend to other approximation errors.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let command = LessonOptions::from_env()?;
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
    let mut combined =
        MultiFidelityEvaluator::new(LeafEvaluator::new(low), LeafEvaluator::new(high), decision);
    combined.set_retain_evaluations(command.diagnostics);

    // All rows use low fidelity. Only selected rows need detailed performance replacement.
    // The default independently verifies every physical row when physical channels exist.
    let operation = evaluate_with_work(
        &mut combined,
        samples.view(),
        ModelWorkPolicy {
            maximum_rows: Some(20),
        },
    );
    println!(
        "Actual model rows: low {}, high {}, total {}",
        operation.model_work.low_rows,
        operation.model_work.high_rows,
        operation.model_work.total_rows
    );
    let corrected = operation.result?;
    let corrected_labels = score_deficits(corrected.performance_deficit().view(), None)?.0;
    let exact_labels = score_deficits(high(samples.view())?.performance_deficit().view(), None)?.0;
    println!("Approximate labels: {low_labels}");
    println!("Corrected labels:   {corrected_labels}");
    println!("Exact labels:       {exact_labels}");
    println!(
        "Unselected rows retain approximate evidence. A narrow band can miss model errors outside the band."
    );
    if let Some(diagnostics) = combined.diagnostics() {
        println!(
            "Policy completed: {}; elapsed {:.6} seconds",
            diagnostics.completed, diagnostics.elapsed_seconds
        );
        if command.diagnostics {
            println!(
                "Detailed performance mask: {:?}",
                diagnostics.performance_selected
            );
        }
    }
    Ok(())
}
