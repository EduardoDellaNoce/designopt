//! Grow commonality patterns level by level, and skip every superset of a failed pattern.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_family_commonality_frontier`.
//!
//! Before a product family is optimized, a validation decides which product subsets can share one component design.
//! A subset is a commonality pattern: a Boolean mask with one entry per product. The validation starts with the
//! singletons and grows the patterns that were not proven infeasible by one product per level. This lesson shows the
//! growth step and its use.
//!
//! Part 1, the expansion step. The cardinality of a mask is its number of selected products.
//! `increase_binary_cardinality` turns each zero of each row into a one and keeps every resulting mask once, in
//! descending binary order. All input rows must have one cardinality. The lesson checks seven cases, including
//! duplicates, full and empty inputs, and the error for mixed cardinalities, and the Boolean vectors of one
//! cardinality (`BinaryVectorIter`).
//!
//! Part 2, the commonality frontier. Three products are closed intervals, and a design is inside a product exactly in
//! its interval. The common-design search skips retained samples and replaces the numerical solver by a midpoint rule
//! (`MidpointOptimizer`): the proposal is the midpoint of the search bounds, the common bounds of the subset. The
//! search also starts at that midpoint, so the proposal equals the start; the family workflow verifies both and keeps
//! the start on the exact tie. A subset whose common bounds are empty is certified infeasible, and every superset of it
//! is pruned without a search.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/product_family_commonality_frontier/YYYY-MM-DD_HH-MM-SS` below the current folder. `--no-save` writes no
//! file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder. `--help` lists the options. The
//! lesson has no other option and draws no figure. Every printed value is checked against its hand-calculated
//! reference.
//!
//! Printed product numbers are one-based ("products 2 and 3"). Arrays, pattern masks, and assignment group labels are
//! zero-based, as the library returns them; mask `011` selects products 2 and 3.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::product_family_demos::{
    interval_commonality_frontier, pattern_mask, stop_reason_name,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::family::{
    BinaryVectorIter, CommonalityValidationResult, FamilyStopReason, increase_binary_cardinality,
};

/// Interval family with one failed pair: `[0, 4]`, `[1, 3]`, `[3.5, 5]`.
const MIXED_INTERVALS: [[f64; 2]; 3] = [[0.0, 4.0], [1.0, 3.0], [3.5, 5.0]];
/// Interval family in which every pair fails: `[0, 1]`, `[2, 3]`, `[4, 5]`.
const DISJOINT_INTERVALS: [[f64; 2]; 3] = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]];

/// Hand-calculated frontier of one interval family: the witnessed masks with (witness, lower, upper), the failed
/// masks, the explicit checks, and the pruned patterns. No pattern of either family is unresolved.
struct Frontier {
    witnessed: &'static [(&'static str, [f64; 3])],
    failed: &'static [&'static str],
    checks: usize,
    pruned: usize,
}

/// Reference of the mixed family: the pair of products 2 and 3 fails, and the triple is pruned.
const MIXED_FRONTIER: Frontier = Frontier {
    witnessed: &[
        ("100", [2.0, 0.0, 4.0]),
        ("010", [2.0, 1.0, 3.0]),
        ("001", [4.25, 3.5, 5.0]),
        ("110", [2.0, 1.0, 3.0]),
        ("101", [3.75, 3.5, 4.0]),
    ],
    failed: &["011"],
    checks: 6,
    pruned: 1,
};

/// Reference of the disjoint family: every pair fails, so no triple is generated.
const DISJOINT_FRONTIER: Frontier = Frontier {
    witnessed: &[
        ("100", [0.5, 0.0, 1.0]),
        ("010", [2.5, 2.0, 3.0]),
        ("001", [4.5, 4.0, 5.0]),
    ],
    failed: &["110", "101", "011"],
    checks: 6,
    pruned: 0,
};

/// Read the run options from the command line before the run folder exists. The lesson has only the common options.
/// `--help` prints the options and returns `None`. Return an input error for an unknown option, for `--output` without
/// a directory, or for a second save choice. Reading creates no file.
fn arguments() -> Result<Option<RunOptions>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    );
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
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "Commonality frontier of interval products\n\n\
                 --no-save                  Write no file (no run folder)\n\
                 --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        return Err(DesignOptError::InvalidInput(format!(
            "unknown option {flag}; use --help to list the options"
        )));
    }
    Ok(Some(run))
}

/// Return text masks such as `"1001"` as Boolean rows.
fn rows(masks: &[&str]) -> Vec<Vec<bool>> {
    masks
        .iter()
        .map(|mask| mask.chars().map(|digit| digit == '1').collect())
        .collect()
}

/// Return Boolean rows as comma-separated text masks, or `"no row"` for zero rows.
fn masks(rows: &[Vec<bool>]) -> String {
    if rows.is_empty() {
        return "no row".into();
    }
    rows.iter()
        .map(|row| pattern_mask(row))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Return an error that names `name` when two row lists differ in length, values, or order.
/// Errors (`Numerical`): `"the <name> case must match its reference"`.
fn check_rows(name: &str, actual: &[Vec<bool>], expected: &[Vec<bool>]) -> Result<()> {
    if actual != expected {
        return Err(DesignOptError::Numerical(format!(
            "the {name} case must match its reference"
        )));
    }
    Ok(())
}

/// Return an error when a frontier differs from its hand-calculated reference.
///
/// Witnesses and bounds are compared within absolute `1e-12`; patterns, counts, and the stop reason exactly. Patterns
/// are compared as sets, because the result lists them in level order.
/// Errors (`Numerical`): `"the <name> frontier must match its interval reference"`.
fn check_frontier(
    name: &str,
    result: &CommonalityValidationResult,
    expected: &Frontier,
) -> Result<()> {
    let found: Vec<(String, [f64; 3])> = result
        .patterns
        .iter()
        .zip(&result.designs)
        .zip(result.lower_bounds.iter().zip(&result.upper_bounds))
        .map(|((pattern, design), (lower, upper))| {
            (pattern_mask(pattern), [design[0], lower[0], upper[0]])
        })
        .collect();
    let witnessed_match = found.len() == expected.witnessed.len()
        && expected.witnessed.iter().all(|(mask, values)| {
            found.iter().any(|(actual, found_values)| {
                actual == mask
                    && found_values
                        .iter()
                        .zip(values)
                        .all(|(value, target)| (value - target).abs() <= 1e-12)
            })
        });
    let failed: BTreeSet<String> = result
        .failed_patterns
        .iter()
        .map(|row| pattern_mask(row))
        .collect();
    let expected_failed: BTreeSet<String> = expected
        .failed
        .iter()
        .map(|mask| (*mask).to_owned())
        .collect();
    if !witnessed_match
        || failed != expected_failed
        || !result.unresolved_patterns.is_empty()
        || result.number_evaluations != expected.checks
        || result.number_pruned != expected.pruned
        || result.stop_reason != FamilyStopReason::Completed
    {
        return Err(DesignOptError::Numerical(format!(
            "the {name} frontier must match its interval reference"
        )));
    }
    Ok(())
}

/// Return a number in the shortest general format with up to six significant digits, right-aligned in 8 columns.
fn column(value: f64) -> String {
    format!("{:>8}", format_general(value, 6))
}

/// Print the frontier table: witnessed rows first, then failed rows with their plain intersection (largest selected
/// lower bound and smallest selected upper bound), then the counts and the stop reason.
fn print_frontier(
    out: &designopt_examples::RunOutput,
    result: &CommonalityValidationResult,
    bounds: &[[f64; 2]],
) {
    say!(
        out,
        "  {:<6} {:>8} {:>8} {:>9} {:>8}",
        "mask",
        "lower",
        "upper",
        "verified",
        "witness"
    );
    for (pattern, (design, (lower, upper))) in result.patterns.iter().zip(
        result
            .designs
            .iter()
            .zip(result.lower_bounds.iter().zip(&result.upper_bounds)),
    ) {
        say!(
            out,
            "  {:<6} {} {} {:>9} {}",
            pattern_mask(pattern),
            column(lower[0]),
            column(upper[0]),
            "yes",
            column(design[0])
        );
    }
    for pattern in &result.failed_patterns {
        let selected = bounds
            .iter()
            .zip(pattern)
            .filter(|(_, selected)| **selected)
            .map(|(bounds, _)| *bounds);
        let (lower, upper) = selected
            .fold((f64::NEG_INFINITY, f64::INFINITY), |(low, high), [a, b]| {
                (low.max(a), high.min(b))
            });
        say!(
            out,
            "  {:<6} {} {} {:>9} {:>8}",
            pattern_mask(pattern),
            column(lower),
            column(upper),
            "no",
            "none"
        );
    }
    say!(
        out,
        "  checks {}, pruned {}, unresolved {}, stop reason {}",
        result.number_evaluations,
        result.number_pruned,
        result.unresolved_patterns.len(),
        stop_reason_name(result.stop_reason)
    );
}

/// Show the cardinality expansion and the commonality frontier of two interval families, and check every printed
/// value against its hand-calculated reference.
///
/// Expansion cases (input rows, then output rows): `1001, 0011, 0101` give `1101, 1011, 0111`; `1010` gives
/// `1110, 1011`; the ten rows of width 5 and cardinality 2 give the ten rows of cardinality 3; `1001, 1001, 0011` give
/// `1101, 1011, 0111`; `1111` gives no row; no row gives no row; `100, 110` is an input error, because the rows have
/// different cardinalities.
///
/// Mixed family `[0, 4]`, `[1, 3]`, `[3.5, 5]`: the pair of products 2 and 3 has the empty intersection `[3.5, 3]`, so
/// it is certified infeasible. The triple contains this pair, so it is pruned without a search: adding a product can
/// only shrink an intersection. Disjoint family `[0, 1]`, `[2, 3]`, `[4, 5]`: every pair fails, so the next level is
/// empty and no triple is generated. The values equal the DesignOptPy values.
///
/// Limits: an empty subset intersection proves every containing group empty. This exact one-dimensional case does not
/// show the completeness of a nonlinear search, where a search miss stays inconclusive and prunes nothing.
fn main() -> Result<()> {
    let Some(mut run) = arguments()? else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so library INFO records appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;

    // Part 1: the expansion step, checked against hand-calculated rows.
    let cases = [
        (
            "example",
            rows(&["1001", "0011", "0101"]),
            rows(&["1101", "1011", "0111"]),
        ),
        ("single", rows(&["1010"]), rows(&["1110", "1011"])),
        (
            "full level",
            BinaryVectorIter::new(5, 2).collect(),
            BinaryVectorIter::new(5, 3).collect(),
        ),
        (
            "duplicates",
            rows(&["1001", "1001", "0011"]),
            rows(&["1101", "1011", "0111"]),
        ),
        ("full cardinality", rows(&["1111"]), Vec::new()),
        ("empty", Vec::new(), Vec::new()),
    ];
    let mut expansions = Vec::new();
    for (name, input, expected) in &cases {
        let grown = increase_binary_cardinality(input)?;
        check_rows(name, &grown, expected)?;
        expansions.push((*name, input, grown));
    }
    let (_, example_input, example_output) = &expansions[0];
    let proposals: usize = example_input
        .iter()
        .map(|row| row.iter().filter(|selected| !**selected).count())
        .sum();
    say!(out, "Expansion input: {}", masks(example_input));
    say!(out, "Expansion output: {}", masks(example_output));
    say!(
        out,
        "{proposals} one-step proposals become {} distinct masks.",
        example_output.len()
    );
    say!(
        out,
        "For example, both 1001 and 0101 produce 1101, so the expansion removes duplicates."
    );
    for (name, input, grown) in &expansions[1..] {
        say!(out, "  {name}: {} -> {}", masks(input), masks(grown));
    }
    let message = match increase_binary_cardinality(&rows(&["100", "110"])) {
        Err(DesignOptError::InvalidInput(message)) => message,
        Err(error) => return Err(error),
        Ok(_) => {
            return Err(DesignOptError::Numerical(
                "the mixed case must be rejected".into(),
            ));
        }
    };
    say!(out, "  mixed: 100, 110 -> error: {message}");
    let vectors = [
        (
            "BinaryVectorIter::new(4, 2)",
            BinaryVectorIter::new(4, 2),
            rows(&["1100", "1010", "1001", "0110", "0101", "0011"]),
        ),
        (
            "BinaryVectorIter::new(4, 0)",
            BinaryVectorIter::new(4, 0),
            rows(&["0000"]),
        ),
        (
            "BinaryVectorIter::new(3, 4)",
            BinaryVectorIter::new(3, 4),
            Vec::new(),
        ),
    ];
    let mut texts = Vec::new();
    for (name, iterator, expected) in vectors {
        let found: Vec<Vec<bool>> = iterator.collect();
        check_rows(name, &found, &expected)?;
        texts.push(format!("{name} = {}", masks(&found)));
    }
    say!(out, "Binary vectors: {}.", texts.join("; "));

    // Part 2: the frontier of two interval families with the midpoint rule.
    let mixed = interval_commonality_frontier(&MIXED_INTERVALS)?;
    check_frontier("mixed", &mixed, &MIXED_FRONTIER)?;
    say!(out, "Mixed intervals [0, 4], [1, 3], [3.5, 5]:");
    print_frontier(&out, &mixed, &MIXED_INTERVALS);
    say!(
        out,
        "A one selects a product that must share the same component design."
    );
    say!(
        out,
        "For products 2 and 3, the lower bound 3.5 exceeds the upper bound 3.0."
    );
    say!(
        out,
        "Their intersection is empty, so no verified design exists."
    );
    say!(
        out,
        "The three-product mask contains this failed pair and cannot restore its intersection."
    );
    say!(
        out,
        "The search therefore skips that superset instead of repeating a feasibility search."
    );
    let disjoint = interval_commonality_frontier(&DISJOINT_INTERVALS)?;
    check_frontier("disjoint", &disjoint, &DISJOINT_FRONTIER)?;
    say!(out, "Disjoint intervals [0, 1], [2, 3], [4, 5]:");
    print_frontier(&out, &disjoint, &DISJOINT_INTERVALS);
    say!(
        out,
        "Every pair fails, so the search stops after the pair level; no triple is searched."
    );
    say!(
        out,
        "Limits: an empty subset intersection proves every containing group empty. This exact one-dimensional case \
         does not prove the completeness of a nonlinear search, where a search miss stays inconclusive."
    );
    out.finish()
}
