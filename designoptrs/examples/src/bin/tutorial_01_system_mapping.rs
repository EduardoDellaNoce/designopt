//! Map beam dimensions to physical responses, then convert responses to signed requirement deficits.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_01_system_mapping -- --diagnostics`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--diagnostics` also prints the mapping work: calls, rows, and seconds. `--help` lists the options.
//!
//! Problem: a beam design is `[width, height]` in metres. The bottom-up mapping of `BeamParameters` returns three
//! physical responses per design: the mass in kg, the tip deflection in m, and the peak stress in Pa. The
//! performance requirements are the upper limits 30 kg, 0.005 m, and 150 MPa.
//!
//! Steps:
//!
//! 1. Map the designs `[0.04, 0.04]` and `[0.04, 0.08]` to their responses. The second has the mass 25.12 kg.
//! 2. Convert each response to a signed deficit `(response - limit) / limit`. A positive deficit violates its
//!    limit; a deficit at or below zero satisfies it, including equality. The fixed scales make the labels
//!    independent of the other designs in the same batch. A design is good when all three deficits are at most
//!    zero. The run prints the labels and the aggregate ranking scores.
//! 3. Evaluate eight Latin-hypercube designs in `[0.02, 0.06] x [0.02, 0.10]` and count the good ones. Latin
//!    hypercube sampling visits each coordinate stratum once; it does not optimize the spacing between rows.
//! 4. Fix the width at 0.04 m. The fixed-variable mapping leaves a one-variable design problem in the height,
//!    without a change of the physical model.
//!
//! Tutorial 02 continues with a box solution space of good designs.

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

/// Run the four steps of the file header and print the responses, deficits, and labels.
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
    // Step 1: the responses of two known designs.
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

    // Step 2: signed deficits with fixed scales.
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

    // Step 3: Latin-hypercube designs.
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

    // Step 4: the width fixed at 0.04 m.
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
