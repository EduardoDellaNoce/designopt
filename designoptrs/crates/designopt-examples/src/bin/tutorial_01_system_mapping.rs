//! Map beam dimensions to physical responses, then convert responses to signed requirement deficits.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_01_system_mapping -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    BottomUpMapping, DeficitConversionPolicy, DesignBox, DesignEvaluator, FixedVariableMapping,
    MappedDesignEvaluator, Result, sample_latin_hypercube, score_deficits,
};
use designopt_examples::{BeamParameters, Capabilities, RunOptions, say};
use ndarray::{ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Map beam dimensions to physical responses, then \
     convert responses to signed requirement deficits.";

/// Evaluate finite beam widths and heights in metres and print response and requirement labels.
/// Limits are 30 kilograms, 0.005 metres deflection, and 150 megapascals stress.
/// A positive deficit violates a limit. A nonpositive deficit satisfies it, including equality.
fn main() -> Result<()> {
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
    let beam = BeamParameters::default();
    let known = array![[0.04, 0.04], [0.04, 0.08]];
    let response = beam.map(known.view())?;
    say!(
        out,
        "Columns: mass [kg], tip deflection [m], peak stress [Pa]"
    );
    say!(out, "Responses:\n{}", response.performance_measure());
    say!(
        out,
        "Reference at width 0.04 m, height 0.08 m: mass = 25.12 kg"
    );

    // Fixed scales make labels independent of the other designs evaluated in the same batch.
    let performance = DeficitConversionPolicy {
        upper_limit: Some(array![30.0, 0.005, 150e6]),
        normalization_factor: Some(array![30.0, 0.005, 150e6]),
        ..Default::default()
    };
    let mapping = move |samples: ArrayView2<'_, f64>| beam.map(samples);
    let mut evaluator =
        MappedDesignEvaluator::new(mapping, performance, DeficitConversionPolicy::default())?;
    evaluator.set_diagnostics(out.diagnostics());
    let evaluation = evaluator.evaluate(known.view())?;
    let (satisfied, score) = score_deficits(evaluation.performance_deficit().view(), None)?;
    say!(out, "Deficits:\n{}", evaluation.performance_deficit());
    say!(
        out,
        "Satisfied: {satisfied}; aggregate ranking scores: {score}"
    );

    // Latin hypercube sampling visits each coordinate stratum once. It does not optimize spacing between rows.
    let domain = DesignBox::new(array![0.02, 0.02], array![0.06, 0.10])?;
    let samples = sample_latin_hypercube(&domain, 8, &mut ChaCha8Rng::seed_from_u64(11))?;
    let sampled = evaluator.evaluate(samples.view())?;
    let sampled_labels = score_deficits(sampled.performance_deficit().view(), None)?.0;
    say!(
        out,
        "Latin hypercube: {} of {} designs satisfy all limits",
        sampled_labels.iter().filter(|label| **label).count(),
        samples.nrows()
    );

    // Removing the width coordinate exposes a one-variable design problem without changing the physical model.
    let mut fixed_width = FixedVariableMapping::new(
        move |samples: ArrayView2<'_, f64>| beam.map(samples),
        vec![Some(0.04), None],
    )?;
    say!(
        out,
        "Fixed-width response at height 0.08 m: {}",
        fixed_width
            .map(array![[0.08]].view())?
            .performance_measure()
    );
    if let Some(diagnostics) = evaluator.diagnostics() {
        say!(
            out,
            "Mapping diagnostics: {} calls, {} rows, {:.6} seconds",
            diagnostics.evaluations,
            diagnostics.samples,
            diagnostics.elapsed_seconds
        );
    }
    out.finish()
}
