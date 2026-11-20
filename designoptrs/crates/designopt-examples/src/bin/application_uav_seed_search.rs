//! Independently qualify and repair stored quadrotor product starts with caller-owned component catalogues.
//! From designoptrs, run `cargo run --release -p designopt-examples --features catalogue-io --bin application_uav_seed_search -- CATALOGUE_FOLDER`.
//! The folder must hold the five component facet files of `designopt-applications`. This example has no bundled catalogue default.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/application_uav_seed_search/YYYY-MM-DD_HH-MM-SS` below the current folder. The example draws no figure.
//! `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder.
//! These options can come before or after the catalogue folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_applications::load_quadrotor_catalogues;
use designopt_examples::uav_seed_search::{
    UavSeedSearchOptions, UavSeedStarts, uav_problem, uav_seed_search, uav_variant_evaluator,
};
use designopt_examples::{Capabilities, RunOptions, say};
use ndarray::{Axis, Slice};

/// Check each product's stored start, apply at most 60 local BFGS SQP iterations when it fails, and report independent qualification.
/// A missing seed is an incomplete local search, not proof of infeasibility. All model units follow the component guide.
/// The catalogues are read before the run folder is created, so an invalid folder creates no run folder.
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
        if folder.is_some() || argument.to_string_lossy().starts_with("--") {
            return Err(format!(
                "unknown argument {argument:?}; supply exactly one caller-owned catalogue folder and optionally {}",
                run.accepted_options()
            )
            .into());
        }
        folder = Some(argument);
    }
    let folder = folder.ok_or("supply exactly one caller-owned catalogue folder")?;
    let loaded = load_quadrotor_catalogues(&folder, &Default::default())?;
    // The DesignOptPy counterpart displays INFO records, so the library progress records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    say!(
        out,
        "Read the five caller-owned component catalogue boundaries from {}.",
        std::path::Path::new(&folder).display()
    );
    let problem = uav_problem()?;
    let mut options = UavSeedSearchOptions::new(1, 1)?;
    // The quadrotor model is deterministic, so a repeated repair design can reuse its model row.
    options.repair.reuse_repeated_designs = true;
    for (variant, name) in problem.variant_names.iter().enumerate() {
        say!(
            out,
            "Checking stored start for {name}; repair runs only when qualification fails."
        );
        let mut evaluator = uav_variant_evaluator(&problem, variant, &loaded.catalogues)?;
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
