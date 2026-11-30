//! Compare the four clique search policies on product families with a known minimum group count.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_family_clique_policies`.
//!
//! Clique grouping covers the products of a family with groups that share one verified component design. Its four
//! policies (`auto`, `repeat-search`, `depth-level`, `pure-backtracking`) test different subsets. Each product of
//! the five constructed families has a one-dimensional region on `[0, 1]` that accepts only a few known points, the
//! sites, and retains them as inside samples. The common-design search checks only these retained samples and runs
//! no numerical solver, so every witness is a site. This finite witness pool makes every count deterministic and
//! gives an exact reference: the smallest number of sites that cover every product.
//!
//! The lesson prints one table row per family and policy, one summary line per family, and the limits of the
//! comparison. A plain run saves `Console Output.txt` and `clique-policy-evidence.csv` (the records, a file format
//! shared with DesignOptPy) into a new run folder `RESULTS/product_family_clique_policies/YYYY-MM-DD_HH-MM-SS` below
//! the current folder. `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the
//! run folder. `--evaluation-budget N` limits the new common-design searches of each grouping call (default 10000;
//! `none` means no limit). `--help` lists the options. The lesson draws no figure.
//!
//! Arrays, site columns, and assignment group labels are zero-based, as the library returns them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::product_family_demos::{
    CLIQUE_POLICY_METHODS, CliquePolicyRecord, clique_policy_cases, clique_policy_csv,
    compare_clique_policies,
};
use designopt_examples::{Capabilities, RunOptions, say};

/// Command-line inputs: the evaluation budget and the run options.
struct Arguments {
    /// New common-design searches of each grouping call, or `None` for no limit. Default 10000.
    evaluation_budget: Option<usize>,
    run: RunOptions,
}

/// Read the options from the command line. `--help` prints the options and returns `None`.
/// Return an input error for an unknown option, a missing value, or a budget that is neither a nonnegative integer
/// nor `none`. Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    );
    let mut evaluation_budget = Some(10_000);
    // `args_os` keeps a non-Unicode word, such as a Windows path with an unpaired surrogate, as an `OsString`.
    // `args` would panic on that word, so `--output` passes the directory to `RunOptions` unchanged.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(argument) = inputs.next() {
        if run.accept(&argument, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = argument.to_string_lossy();
        match flag.as_ref() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Clique search policies on five site families\n\n\
                     --evaluation-budget N      New common-design searches of each grouping call, or none (default 10000)\n\
                     --no-save                  Write no file (no run folder, no CSV file)\n\
                     --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--evaluation-budget" => {
                // The lossy text of a non-Unicode value is neither `none` nor an integer, so it fails the check.
                let value = inputs
                    .next()
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput("--evaluation-budget requires a value".into())
                    })?
                    .to_string_lossy()
                    .into_owned();
                evaluation_budget = if value == "none" {
                    None
                } else {
                    Some(value.parse().map_err(|_| {
                        DesignOptError::InvalidInput(
                            "--evaluation-budget must be a nonnegative integer or none".into(),
                        )
                    })?)
                };
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some(Arguments {
        evaluation_budget,
        run,
    }))
}

/// Return the summary line of one family: the searches of each policy and the group-count check.
///
/// A complete record is compared with the exact minimum: the line lists every policy above it, or says that every
/// policy reaches it (`"every complete policy ..."` when an incomplete record also exists). An incomplete record
/// (budget stop) is listed after `"incomplete:"` instead. Parts are joined with `"; "`, as in DesignOptPy, for
/// example `overlap-medium: searches auto 46, ...; above the minimum of 3: pure-backtracking (4 groups)`.
/// Input: the records of one family, in policy order, at least one.
fn summary_line(case: &str, records: &[&CliquePolicyRecord]) -> String {
    let minimum = records[0].exact_minimum_groups;
    let searches = records
        .iter()
        .map(|record| {
            format!(
                "{} {}",
                record.requested_method.as_str(),
                record.common_design_searches
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut parts = vec![format!("{case}: searches {searches}")];
    let complete: Vec<&CliquePolicyRecord> = records
        .iter()
        .copied()
        .filter(|record| record.complete)
        .collect();
    let incomplete: Vec<&str> = records
        .iter()
        .filter(|record| !record.complete)
        .map(|record| record.requested_method.as_str())
        .collect();
    let above: Vec<String> = complete
        .iter()
        .filter(|record| record.groups > minimum)
        .map(|record| {
            format!(
                "{} ({} groups)",
                record.requested_method.as_str(),
                record.groups
            )
        })
        .collect();
    if !above.is_empty() {
        parts.push(format!(
            "above the minimum of {minimum}: {}",
            above.join(", ")
        ));
    } else if !complete.is_empty() {
        let qualifier = if incomplete.is_empty() {
            "policy"
        } else {
            "complete policy"
        };
        parts.push(format!(
            "every {qualifier} reaches the minimum of {minimum}"
        ));
    }
    if !incomplete.is_empty() {
        parts.push(format!("incomplete: {}", incomplete.join(", ")));
    }
    parts.join("; ")
}

/// Compare the four policies on the five site families, print the records, and save them.
///
/// Expected default result: every policy reaches the exact minimum, except pure backtracking on `overlap-medium`
/// (4 groups instead of 3) and on `pairwise-without-joint` (3 instead of 2). On `separated-medium` the policies need
/// 463 (repeat search), 66 (depth level), and 48 (pure backtracking) searches. The counts equal the DesignOptPy
/// counts. A thorough policy tests more subsets; a restricted one saves searches but can commit a group that blocks
/// a smaller cover. Limits: the counts explain policy differences only; no policy proves a minimum.
fn main() -> Result<()> {
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let mut run = arguments.run;
    // The DesignOptPy counterpart displays INFO records, so library INFO records appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let cases = clique_policy_cases();
    // The comparison loop: each family with each policy, checked against the exact minimum.
    let records =
        compare_clique_policies(&cases, &CLIQUE_POLICY_METHODS, arguments.evaluation_budget)?;
    say!(
        out,
        "{:<23} {:>3} {:<18} {:<18} {:>6} {:>7} {:>8} {:>7} {:>8} {:>4} {:>6} {:>8} {:>8} {:>8}",
        "case",
        "n",
        "requested",
        "selected",
        "groups",
        "minimum",
        "feasible",
        "subsets",
        "searches",
        "hits",
        "misses",
        "complete",
        "assigned",
        "seconds"
    );
    for record in &records {
        say!(
            out,
            "{:<23} {:>3} {:<18} {:<18} {:>6} {:>7} {:>8} {:>7} {:>8} {:>4} {:>6} {:>8} {:>8} {:>8.3}",
            record.case,
            record.variants,
            record.requested_method.as_str(),
            record.selected_method.as_str(),
            record.groups,
            record.exact_minimum_groups,
            record.feasible,
            record.subset_results,
            record.common_design_searches,
            record.cache_hits,
            record.search_misses,
            record.complete,
            record.assigned_products,
            record.elapsed_seconds
        );
    }
    say!(out);
    for case in &cases {
        let case_records: Vec<&CliquePolicyRecord> = records
            .iter()
            .filter(|record| record.case == case.name)
            .collect();
        say!(out, "{}", summary_line(case.name, &case_records));
    }
    say!(out);
    say!(
        out,
        "Limits: the finite site pools make every count deterministic."
    );
    say!(
        out,
        "The counts explain policy differences. They do not calibrate the 8 and 30 product thresholds of the \
         automatic policy or engineering workloads."
    );
    say!(
        out,
        "Every policy commits each group before it groups the rest, so no policy proves a minimum group count."
    );
    say!(
        out,
        "Elapsed times include setup effects and are not compared against limits."
    );
    if let Some(folder) = out.folder() {
        let path = folder.join("clique-policy-evidence.csv");
        std::fs::write(&path, clique_policy_csv(&records))
            .map_err(|error| DesignOptError::Io(format!("write {}: {error}", path.display())))?;
        say!(out, "Saved the records in {}", path.display());
    }
    out.finish()
}
