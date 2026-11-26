//! Repeat a paired SSO batch over independent seeds and summarize the outcomes of both configurations.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_10_independent_replicates`.
//! A plain run saves its console lines and `Results.json` in a new run folder below `RESULTS`; the lesson draws no
//! figure. Add `--no-save` to write no file, or `--fast-first-run` for 3 instead of 10 replicates.
//! `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result, format_general};
use designopt_examples::lesson_records::{box_search_record, statistics_record};
use designopt_examples::run_results::{optional_number, unavailable};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::batch::{
    BatchCase, descriptive_statistics, iter_batch_box, paired_difference_statistics,
};
use designopt_sso::{BoxSsoOptions, LeannessPolicy};
use ndarray::{Array1, Array2, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Number of independent replicates of the default run.
const REPLICATE_COUNT: usize = 10;
/// Number of replicates of `--fast-first-run`. Fewer replicates give less precise statistics.
const FAST_FIRST_RUN_REPLICATES: usize = 3;
/// Iteration limit of each phase, exploration and consolidation.
const MAXIMUM_ITERATIONS: usize = 20;
/// Designs per iteration of the configuration `larger`; `smaller` uses half of them.
const NUMBER_SAMPLES: usize = 200;
/// Seed of replicate 1; replicate `i` (one-based) uses `SEED + i - 1`.
const SEED: u64 = 4;
/// Radius of the ball of good designs.
const SPHERE_RADIUS: f64 = 5.0;

/// Return the deficit `(distance - 5) / 5` of each finite three-column design row.
///
/// The distance is the Euclidean distance from the origin, as in tutorial 02. A design is good when its deficit is
/// at most zero. There is no physical feasibility requirement.
fn sphere_distance(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (samples.row(row).dot(&samples.row(row)).sqrt() - SPHERE_RADIUS) / SPHERE_RADIUS
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Read the command words: `--fast-first-run`, `--help`, and the common options of [`RunOptions::accept`].
///
/// Output: the run options and the fast-first-run choice, or `None` after `--help`, which prints the options before
/// any run starts. Errors: an input error for an unknown word and the errors of `RunOptions::accept`.
fn arguments() -> Result<Option<(RunOptions, bool)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    );
    let mut fast_first_run = false;
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--fast-first-run" => fast_first_run = true,
            "--help" | "-h" => {
                println!(
                    "Tutorial 10: independent replicates\n\n\
                     --fast-first-run   {FAST_FIRST_RUN_REPLICATES} instead of {REPLICATE_COUNT} replicates\n\
                     --no-save          Write no file\n\
                     --output DIRECTORY Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown argument {flag:?}; this lesson accepts --fast-first-run, --help, {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, fast_first_run)))
}

/// Return a number with four significant digits (the `%.4g` text of DesignOptPy), or `missing` for `None`.
fn general(value: Option<f64>, missing: &str) -> String {
    value.map_or_else(|| missing.to_owned(), |value| format_general(value, 4))
}

/// Repeat the paired batch `larger`/`smaller` over the seeds `4, 5, ...` and summarize the outcomes.
///
/// One batch with one seed compares two configurations once, and the comparison can reflect the draws of that
/// seed instead of the configurations. This lesson repeats the same paired batch with independent seeds:
/// independent replicates. Both configurations search a box in the radius-5 sphere from `[0, 0, 0]` in `[-6, 6]^3`
/// with the growth rate 0.2 without adaptive growth, the consolidation purity 1, no leanness, 20 + 20 iterations,
/// and the evaluation cap `2 * 20 * 200`. Only the sample count differs: `larger` samples 200 designs per iteration;
/// `smaller` samples 100 and names `larger` as its reference. The outcome of a run is its last sampled volume before
/// trimming; a run without iterations has an unavailable outcome, never zero.
///
/// Replicate `i` (zero-based) creates `ChaCha8Rng::seed_from_u64(4 + i)`, and `iter_batch_box` starts both
/// configurations from copies of it: the common random numbers technique. `seed_from_u64` expands each seed through
/// the PCG32 generator into a full ChaCha8 key, so consecutive seeds give unrelated streams, and each replicate can
/// be repeated by its seed alone. Native seeds do not reproduce the NumPy samples of the DesignOptPy lesson, so the
/// outcomes differ.
///
/// Statistics: `descriptive_statistics` gives the mean and the unbiased sample variance (divisor `n - 1`) of the
/// available outcomes. The sample standard deviation is its square root, and the standard error divides it by the
/// square root of the available count; it estimates the uncertainty of the mean. Fewer than two available outcomes
/// give unavailable values (`-`), not zero.
///
/// Paired difference: within a replicate both configurations share the start state, so the variance of their
/// difference `smaller - larger` (the case minus its reference) is `var(a) + var(b) - 2 cov(a, b)`. It is smaller
/// than the sum of the two variances only when common random numbers correlate the outcomes positively; a shared
/// start state does not guarantee a positive covariance. Compare the mean difference with its standard error: a mean
/// difference within about two standard errors is consistent with seed variation. This rule uses the normal
/// approximation, which is valid for many replicates.
///
/// Stopping reasons: the `larger` runs evaluate exactly the scheduled `2 * 20 * 200` rows, which equals the cap, so
/// `evaluation-limit` appears among their reasons; when the last consolidation batch does not meet the purity 1, it
/// is the only and primary reason. The cap refuses no batch, so it does not change the outcome. The `smaller` runs
/// use half of the cap.
///
/// Limits: a completed run does not certify convergence. A supplied function with its own random numbers, such as a
/// closure with a generator, needs separate control of its randomness. Very small budgets can give identical outcomes
/// for both configurations. The lesson keeps the default log threshold `Warn`, so the replicates print no
/// per-iteration records. The run writes `Results.json` with every replicate's search records; under `--no-save`
/// the document is still built and checked, and nothing is written.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let Some((run, fast_first_run)) = arguments()? else {
        return Ok(());
    };
    let out = run.start()?;
    let replicate_count = if fast_first_run {
        FAST_FIRST_RUN_REPLICATES
    } else {
        REPLICATE_COUNT
    };
    let smaller_samples = (NUMBER_SAMPLES / 2).max(1);
    // The two paired configurations: only the sample count differs. The history holds the outcome.
    let configuration = |number_samples| BoxSsoOptions {
        growth_rate: 0.2,
        adaptive_growth: false,
        consolidation_purity: 1.0,
        apply_leanness: LeannessPolicy::Never,
        number_samples,
        maximum_exploration_iterations: Some(MAXIMUM_ITERATIONS),
        maximum_consolidation_iterations: Some(MAXIMUM_ITERATIONS),
        maximum_function_evaluations: Some(2 * MAXIMUM_ITERATIONS * NUMBER_SAMPLES),
        retain_history: true,
        ..Default::default()
    };
    let cases = [
        BatchCase::new("larger", None, configuration(NUMBER_SAMPLES))?,
        BatchCase::new(
            "smaller",
            Some("larger".into()),
            configuration(smaller_samples),
        )?,
    ];
    let domain = DesignBox::new(Array1::from_elem(3, -6.0), Array1::from_elem(3, 6.0))?;
    let origin = DesignBox::new(Array1::zeros(3), Array1::zeros(3))?;

    let mut replicate_seeds = Vec::new();
    let mut outcomes: Vec<(Option<f64>, Option<f64>)> = Vec::new();
    let mut replicate_records = Vec::new();
    for index in 0..replicate_count {
        let replicate_started = Instant::now();
        let seed = SEED.checked_add(index as u64).ok_or_else(|| {
            DesignOptError::InvalidInput("seed plus replicate count exceeds u64".into())
        })?;
        // Both configurations start from copies of the generator of this seed: common random numbers.
        let baseline = ChaCha8Rng::seed_from_u64(seed);
        let runs = iter_batch_box(
            &cases,
            &mut sphere_distance,
            &origin,
            &domain,
            &baseline,
            true,
            None,
        )?
        .collect::<std::result::Result<Vec<_>, _>>()?;
        // The outcome is the last sampled volume before trimming, or unavailable without iterations.
        let outcome = |position: usize| {
            runs[position]
                .result
                .metrics
                .history
                .as_ref()
                .and_then(|history| history.last())
                .map(|record| record.measure_before_trim)
        };
        let (larger, smaller) = (outcome(0), outcome(1));
        say!(
            out,
            "Replicate {} of {replicate_count} (seed {seed}): larger {}, smaller {}, {:.1} s",
            index + 1,
            general(larger, "unavailable"),
            general(smaller, "unavailable"),
            replicate_started.elapsed().as_secs_f64()
        );
        let mut searches = serde_json::Map::new();
        for run in &runs {
            let result = run.result.optimization_result.as_ref().ok_or_else(|| {
                DesignOptError::InvalidInput(
                    "the batch keeps every optimization result for the search records".into(),
                )
            })?;
            searches.insert(run.case.id.clone(), box_search_record(result)?);
        }
        replicate_records.push(json!({"seed": seed, "searches": Value::Object(searches)}));
        replicate_seeds.push(seed);
        outcomes.push((larger, smaller));
    }

    let summary = [
        descriptive_statistics(outcomes.iter().map(|outcome| outcome.0))?,
        descriptive_statistics(outcomes.iter().map(|outcome| outcome.1))?,
    ];
    // The case minus its reference: smaller names larger as its reference.
    let paired =
        paired_difference_statistics(outcomes.iter().map(|&(larger, smaller)| (smaller, larger)))?;
    say!(out);
    say!(
        out,
        "Last sampled volume before trimming over {replicate_count} replicates"
    );
    say!(
        out,
        "  {:<10} {:>10} {:>10} {:>10} {:>10}",
        "Case",
        "Mean",
        "Std. dev.",
        "Std. err.",
        "Available"
    );
    for (case, statistics) in cases.iter().zip(&summary) {
        say!(
            out,
            "  {:<10} {:>10} {:>10} {:>10} {:>10}",
            case.id,
            general(statistics.mean, "-"),
            general(statistics.sample_variance.map(f64::sqrt), "-"),
            general(statistics.standard_error, "-"),
            statistics.count
        );
    }
    say!(
        out,
        "  Paired difference smaller - larger: mean {}, standard error {}, {} complete pairs",
        general(paired.mean, "-"),
        general(paired.standard_error, "-"),
        paired.count
    );
    say!(out);
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // The search records always exist here, so the document is built and checked also under `--no-save`.
    out.write_results(
        json!({
            "seed": SEED,
            "replicate_count": replicate_count,
            "maximum_iterations": MAXIMUM_ITERATIONS,
            "number_samples": NUMBER_SAMPLES,
        }),
        json!({
            "cases": [
                {"id": "larger", "reference_id": unavailable(), "number_samples": NUMBER_SAMPLES},
                {"id": "smaller", "reference_id": "larger", "number_samples": smaller_samples},
            ],
            "replicate_seeds": replicate_seeds,
            "outcomes": outcomes
                .iter()
                .map(|&(larger, smaller)| json!([optional_number(larger), optional_number(smaller)]))
                .collect::<Vec<_>>(),
            "summary": {
                "larger": statistics_record(&summary[0]),
                "smaller": statistics_record(&summary[1]),
            },
            "paired_difference": statistics_record(&paired),
            "replicates": replicate_records,
        }),
    )?;
    out.finish()?;
    Ok(())
}
