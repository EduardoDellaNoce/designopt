//! Independently qualify and repair stored quadrotor product starts with the component catalogues.
//!
//! Each quadrotor variant has a stored start design. The lesson checks whether it is valid: it meets every
//! performance requirement and lies inside every component catalogue. When it does not, a local repair
//! search runs ([`designopt_examples::uav_seed_search`]). Each line prints whether the variant has an
//! accepted design and its final deficits: a value at or below zero satisfies a requirement. A variant
//! without an accepted design shows an incomplete local search, not proof that no valid design exists.
//!
//! From `designoptrs`, run `cargo run --release -p designopt-examples --bin application_uav_seed_search`.
//! The example uses the bundled quadrotor catalogue of [`designopt_examples::applications`].
//! `--catalogue-folder DIRECTORY` reads the five component facet files of DIRECTORY instead.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/application_uav_seed_search/YYYY-MM-DD_HH-MM-SS` below the current folder. The example draws no figure.
//! `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder.
//! The options can come in any order. `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_examples::applications::{bundled_quadrotor_catalogues, load_quadrotor_catalogues};
use designopt_examples::uav_seed_search::{
    UavSeedSearchOptions, UavSeedStarts, uav_problem, uav_seed_search, uav_variant_evaluator,
};
use designopt_examples::{Capabilities, RunOptions, say};
use ndarray::{Axis, Slice};

/// Check each product's stored start, repair it with a local search when it fails, and report the
/// qualification. The catalogues are read before the run folder is created, so an invalid folder creates
/// no run folder. `--help` prints the options and starts no run.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    );
    let mut folder: Option<OsString> = None;
    let mut arguments = std::env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        if run.accept(&argument, &mut arguments)? {
            continue;
        }
        if argument == "--help" || argument == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "{}",
                run.help_text(
                    "Independently qualify and repair stored quadrotor product starts with the component \
                     catalogues.\n\n\
                     --catalogue-folder DIRECTORY  Read the five component facet files of DIRECTORY (default: the \
                     bundled catalogue)"
                )
            );
            return Ok(());
        }
        if argument != "--catalogue-folder" {
            return Err(format!(
                "unknown argument {argument:?}; this example accepts --catalogue-folder DIRECTORY and {}",
                run.accepted_options()
            )
            .into());
        }
        // A missing value must not consume the next option, as for --output.
        let value = arguments
            .next()
            .filter(|value| !value.to_string_lossy().starts_with("--"))
            .ok_or("--catalogue-folder requires a directory")?;
        if folder.replace(value).is_some() {
            return Err("give --catalogue-folder at most once".into());
        }
    }
    let catalogues = match &folder {
        Some(folder) => load_quadrotor_catalogues(folder, &Default::default())?.catalogues,
        None => bundled_quadrotor_catalogues()?,
    };
    // The library progress records appear live.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    match &folder {
        Some(folder) => say!(
            out,
            "Catalogue: files of {}.",
            std::path::Path::new(folder).display()
        ),
        None => say!(out, "Catalogue: bundled quadrotor catalogue."),
    }
    let problem = uav_problem()?;
    let mut options = UavSeedSearchOptions::new(1, 1)?;
    // The quadrotor model is deterministic, so a repeated repair design can reuse its model row.
    options.repair.reuse_repeated_designs = true;
    for (variant, name) in problem.variant_names.iter().enumerate() {
        say!(
            out,
            "Checking stored start for {name}; repair runs only when qualification fails."
        );
        let mut evaluator = uav_variant_evaluator(&problem, variant, &catalogues)?;
        let rows = problem
            .initial_designs
            .slice_axis(Axis(0), Slice::from(variant..variant + 1));
        let result = uav_seed_search(
            &mut evaluator,
            &problem.design_space,
            UavSeedStarts::Samples(rows),
            &options,
            None,
        )?;
        say!(
            out,
            "{name}: accepted {}, attempts {}, complete {}, repaired {}, elapsed {:.3} s",
            result.accepted,
            result.attempts,
            result.complete,
            result.repairs.first().is_some_and(Option::is_some),
            result.elapsed_seconds,
        );
        say!(
            out,
            "    final original deficits: {:?}",
            result.residuals.first()
        );
        if let Some(Some(repair)) = result.repairs.first() {
            say!(
                out,
                "    repair model rows: {}; epigraph slack: {}",
                repair.model_evaluations,
                repair.largest_deficit
            );
            if let Some(solver) = &repair.solver_result {
                say!(
                    out,
                    "    native solver status: {:?}; iterations: {}; message: {}",
                    solver.status,
                    solver.n_iterations,
                    solver.message
                );
            }
        }
    }
    out.finish()?;
    Ok(())
}
