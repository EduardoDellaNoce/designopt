//! Compare sample counts using matched generator states in the native batch runner.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_07_batch_analysis`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::batch::{BatchCase, run_batch};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Estimate the mean of a uniform variable on `[0, 1)` from 50 and 200 dimensionless samples.
/// Each case receives a clone of the same generator state. Its first 50 draws therefore match.
/// Print the exact mean 0.5 and standard error `sqrt(1/(12*n))`. One comparison has no significance claim.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    )?
    .start()?;
    let cases = [
        BatchCase::new("50 samples", None, 50usize)?,
        BatchCase::new("200 samples", Some("50 samples".into()), 200usize)?,
    ];
    let baseline = ChaCha8Rng::seed_from_u64(17);
    let results = run_batch(
        &cases,
        &baseline,
        |count| {
            if *count == 0 {
                Err(DesignOptError::InvalidInput(
                    "sample count must be positive".into(),
                ))
            } else {
                Ok(())
            }
        },
        |case, rng| {
            let sum: f64 = (0..case.options).map(|_| rng.random::<f64>()).sum();
            Ok(sum / case.options as f64)
        },
    )?;
    for run in results {
        say!(
            out,
            "{}: sample mean {:.6}; analytic mean 0.5; standard error {:.6}",
            run.case.id,
            run.result,
            (1.0 / (12.0 * run.case.options as f64)).sqrt()
        );
    }
    say!(
        out,
        "Common random numbers reduce unrelated variation. Different algorithms can consume later draws differently."
    );
    out.finish()?;
    Ok(())
}
