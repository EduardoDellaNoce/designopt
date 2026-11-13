//! Compare box, planar, and corner solution spaces for continuous-area parallel bars.
//! From designoptrs, run `cargo run --release -p designopt-examples --bin application_continuous_area_stiffness`.
//! Each result includes independent sampled purity with a 95 percent Wilson interval.
//!
//! A call without options runs the study configuration of `ContinuousAreaStudyOptions::default()`.
//! The regions then grow well away from the start design, so the three methods can differ.
//! Options replace single study settings: `--divisions N`, `--samples N`, `--iterations N`,
//! `--integration-points N`, `--validation-samples N`, and `--seed N`.
//! For a fast first run with small budgets, use
//! `-- --divisions 1 --samples 32 --iterations 2 --validation-samples 64`.
//! The example writes no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::continuous_area_stiffness::{
    ContinuousAreaStudyOptions, run_continuous_area_study_with_progress,
};

/// Read the study options from the command line, starting from the study configuration.
/// Every count option needs an unsigned integer value. `--help` prints the options and returns `None`.
/// Return an input error for an unknown option, a missing value, or a value that is not an integer.
/// The study itself checks the domains of the values (for example, positive divisions).
fn arguments() -> Result<Option<ContinuousAreaStudyOptions>> {
    let mut options = ContinuousAreaStudyOptions::default();
    let mut inputs = std::env::args().skip(1);
    while let Some(flag) = inputs.next() {
        if flag == "--help" || flag == "-h" {
            println!(
                "Continuous-area study\n\n--divisions N           Area values per bar (default {})\n--samples N             Model rows per iteration (default {})\n--iterations N          Fixed iterations of each phase (default {})\n--integration-points N  Quadrature points per bar (default {})\n--validation-samples N  Independent draws per region; 0 skips validation (default {})\n--seed N                Native search seed (default {})",
                options.divisions,
                options.number_samples,
                options.iterations_per_phase,
                options.integration_points,
                options.validation_samples,
                options.seed
            );
            return Ok(None);
        }
        let target = match flag.as_str() {
            "--divisions" => &mut options.divisions,
            "--samples" => &mut options.number_samples,
            "--iterations" => &mut options.iterations_per_phase,
            "--integration-points" => &mut options.integration_points,
            "--validation-samples" => &mut options.validation_samples,
            "--seed" => {
                let value = inputs.next().ok_or_else(|| {
                    DesignOptError::InvalidInput("--seed requires a value".into())
                })?;
                options.seed = value.parse().map_err(|_| {
                    DesignOptError::InvalidInput("--seed requires an unsigned integer".into())
                })?;
                continue;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        };
        let value = inputs
            .next()
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        *target = value.parse().map_err(|_| {
            DesignOptError::InvalidInput(format!("{flag} requires an unsigned integer"))
        })?;
    }
    Ok(Some(options))
}

/// Run the study, print each method's status, region measure, run time, and validation evidence as
/// it finishes, then compare the region measures with the box measure.
/// Areas lie in `[0.001,1]` square metres. Each bar is one metre long with Young's modulus 45 GPa.
/// The acceptable stiffness band is within ten percent of the center design.
/// The normalized measure is the region volume divided by the design-space volume.
/// Sampled purity is an estimate, not a certificate.
fn main() -> Result<()> {
    let Some(options) = arguments()? else {
        return Ok(());
    };
    println!(
        "Searching box, planar, and corner regions: {} area values per bar, {} model rows per iteration, {} fixed iterations per phase, seed {}.",
        options.divisions, options.number_samples, options.iterations_per_phase, options.seed
    );
    println!(
        "Each method receives {} independent validation draws inside its region after its search.",
        options.validation_samples
    );
    println!(
        "Fast first run: add -- --divisions 1 --samples 32 --iterations 2 --validation-samples 64"
    );
    let searches = run_continuous_area_study_with_progress(
        &options,
        Some(&mut |message| println!("{message}")),
    )?;
    // The box is the reference: a larger component product holds more of the acceptable designs.
    let box_measure = searches[0].normalized_measure;
    println!("Region measure relative to the box:");
    for search in &searches {
        match (search.normalized_measure, box_measure) {
            (Some(measure), Some(reference)) if reference > 0.0 => {
                println!(
                    "    {}: {:.1} times the box",
                    search.method,
                    measure / reference
                )
            }
            _ => println!("    {}: unavailable", search.method),
        }
    }
    Ok(())
}
