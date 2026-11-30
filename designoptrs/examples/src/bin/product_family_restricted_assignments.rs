//! Check that the pruned assignment search returns exactly the assignments of an exhaustive filter.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_family_restricted_assignments`.
//!
//! A product-family assignment gives each product a group label; the products of one group share one component
//! design. When only some product groups can share a design (the allowed patterns), an assignment is usable only when
//! each of its groups equals an allowed pattern exactly. The library finds these assignments with a pruned
//! depth-first search (`restricted_assignment_schemes`). This lesson checks it against an exhaustive filter of all
//! `B(n)` set partitions of `n` products (`B` is the Bell number) on random allowed sets. For `n = 2 ..
//! maximum-variants` and each of `trials` random trials:
//!
//! 1. Take all `2^n - 1` nonempty patterns of `n` products, in the library order.
//! 2. Keep each pattern with probability 0.3: draw one uniform number per pattern from the lesson generator and keep
//!    the pattern when the number is below 0.3. When nothing is kept, keep the first pattern (the all-product pattern).
//! 3. Run the restricted search (by-groups order, no budget).
//! 4. Filter every partition of the products by the allowed patterns.
//! 5. Compare the two sets of assignments. A difference is an error of the lesson.
//!
//! Then one enumeration call handles two independent component types together.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/product_family_restricted_assignments/YYYY-MM-DD_HH-MM-SS` below the current folder. `--no-save` writes no
//! file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder. Options:
//! `--maximum-variants N` (2 to 6, default 4), `--trials N` (at least 1, default 3), and `--seed N` (default 4).
//! `--help` lists them. The lesson draws no figure. The generator is `ChaCha8Rng`; native seeds do not reproduce the
//! NumPy draws of DesignOptPy, so the random allowed sets differ between the implementations. The checked property,
//! the equality of the two assignment sets, does not depend on the draws.
//!
//! Printed product numbers are one-based ("product 2"). Arrays, pattern masks, and assignment group labels are
//! zero-based, as the library returns them; mask `110` selects products 1 and 2.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use designopt_core::{DesignOptError, Result};
use designopt_examples::product_family_demos::{checked_count, group_labels, pattern_mask};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::family::{
    AssignmentOrder, AssignmentScheme, all_assignment_schemes, all_commonality_patterns,
    bell_number, restricted_assignment_schemes,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Probability with which a trial keeps each nonempty pattern.
const KEEP_PROBABILITY: f64 = 0.3;
/// Domain message of `--maximum-variants`, the DesignOptPy message of `maximum_variants`.
const VARIANTS_MESSAGE: &str = "maximum_variants must be an integer from 2 through 6";
/// Domain message of `--trials`.
const TRIALS_MESSAGE: &str = "trials must be a positive integer";

/// Command-line inputs of the lesson.
struct Arguments {
    /// Largest number of products, 2 to 6.
    maximum_variants: usize,
    /// Random trials per product count, at least 1.
    trials: usize,
    /// Seed of the lesson generator.
    seed: u64,
    run: RunOptions,
}

/// Read the options from the command line and check their domains before the run folder exists.
/// `--help` prints the options and returns `None`. Return an input error for an unknown option, a missing value, or a
/// value outside its domain. Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    );
    let (mut maximum_variants, mut trials, mut seed) = (4, 3, 4);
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
                "Restricted versus exhaustive assignments\n\n\
                 --maximum-variants N       Largest number of products, 2 to 6 (default 4)\n\
                 --trials N                 Random trials per product count, at least 1 (default 3)\n\
                 --seed N                   Seed of the ChaCha8 lesson generator (default 4)\n\
                 --no-save                  Write no file (no run folder)\n\
                 --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        // Every value is numeric, so the lossy text of a non-Unicode value fails its domain check.
        let value = inputs
            .next()
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?
            .to_string_lossy()
            .into_owned();
        match flag.as_ref() {
            "--maximum-variants" => {
                maximum_variants = checked_count(&value, 2..=6, VARIANTS_MESSAGE)?;
            }
            "--trials" => trials = checked_count(&value, 1..=usize::MAX, TRIALS_MESSAGE)?,
            "--seed" => {
                seed = value.parse().map_err(|_| {
                    DesignOptError::InvalidInput("--seed must be a nonnegative integer".into())
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some(Arguments {
        maximum_variants,
        trials,
        seed,
        run,
    }))
}

/// Return every partition of `n_variants` products whose groups all equal allowed rows exactly.
///
/// The function enumerates all `B(n_variants)` partitions with `all_assignment_schemes` (by-groups order) and keeps
/// a partition when the membership mask of each of its groups is a row of `allowed`. This filter is the definition of
/// an allowed assignment and needs no pruning argument, so it is an independent reference for the pruned search. The
/// work grows with the Bell number.
///
/// Inputs: the product count and the allowed rows of that width (zero rows allow no partition). Output: the kept
/// partitions, in by-groups order. Errors: the input errors of `all_assignment_schemes`.
fn exhaustive_allowed_assignments(
    n_variants: usize,
    allowed: &[Vec<bool>],
) -> Result<Vec<AssignmentScheme>> {
    let masks: BTreeSet<&[bool]> = allowed.iter().map(Vec::as_slice).collect();
    Ok(
        all_assignment_schemes(n_variants, AssignmentOrder::ByGroups)?
            .into_iter()
            .filter(|scheme| {
                (0..scheme.number_of_groups()).all(|label| {
                    let mask: Vec<bool> = scheme
                        .groups()
                        .iter()
                        .map(|&group| group == label)
                        .collect();
                    masks.contains(mask.as_slice())
                })
            })
            .collect(),
    )
}

/// Return the group labels of several assignments as text, or `"none"` for no assignment.
fn labels(schemes: &[AssignmentScheme]) -> String {
    if schemes.is_empty() {
        return "none".into();
    }
    schemes
        .iter()
        .map(|scheme| group_labels(scheme.groups()))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Compare the restricted assignment search with an exhaustive filter on random allowed sets.
///
/// Expected result: every trial reports equality, and the joint enumeration gives no assignment for the first
/// component type and `(0, 0)`, `(0, 1)` for the second, as in DesignOptPy. The pruned search extends a partial
/// assignment only while each of its groups can still grow into an allowed pattern, so it visits far fewer states than
/// the `B(n)` partitions of the filter when few patterns are allowed.
///
/// Limits: small random cases do not prove correctness for every family; the exhaustive filter grows with the Bell
/// number, so it is a reference only for few products.
fn main() -> Result<()> {
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let mut run = arguments.run;
    // The DesignOptPy counterpart displays INFO records, so library INFO records appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut rng = ChaCha8Rng::seed_from_u64(arguments.seed);
    for n_variants in 2..=arguments.maximum_variants {
        let patterns = all_commonality_patterns(n_variants, false)?;
        let partitions = bell_number(n_variants)?;
        for trial in 1..=arguments.trials {
            // Step 2: keep each pattern with probability 0.3, at least the first one.
            let mut keep: Vec<bool> = patterns
                .iter()
                .map(|_| rng.random::<f64>() < KEEP_PROBABILITY)
                .collect();
            if !keep.contains(&true) {
                keep[0] = true;
            }
            let allowed: Vec<Vec<bool>> = patterns
                .iter()
                .zip(&keep)
                .filter(|(_, kept)| **kept)
                .map(|(pattern, _)| pattern.clone())
                .collect();
            // Steps 3 to 5: the pruned search, the exhaustive filter, and their comparison.
            let restricted = restricted_assignment_schemes(
                &[n_variants],
                std::slice::from_ref(&allowed),
                AssignmentOrder::ByGroups,
                None,
            )?;
            let found = &restricted.schemes_by_component[0];
            let exhaustive = exhaustive_allowed_assignments(n_variants, &allowed)?;
            let equivalent =
                found.iter().collect::<BTreeSet<_>>() == exhaustive.iter().collect::<BTreeSet<_>>();
            if !equivalent {
                return Err(DesignOptError::Numerical(format!(
                    "restricted and exhaustive assignments differ for n={n_variants}, trial {trial}"
                )));
            }
            let rows = allowed.len();
            let count = found.len();
            say!(
                out,
                "n={n_variants} trial {trial}: {rows} allowed pattern{}, {count} assignment{}, {} search states for \
                 B({n_variants})={partitions} partitions, equal: {equivalent}",
                if rows == 1 { "" } else { "s" },
                if count == 1 { "" } else { "s" },
                restricted.visited_states
            );
        }
    }

    // Two independent component types in one enumeration call.
    let first = vec![vec![true, true, false], vec![false, true, true]];
    let second = vec![vec![true, false], vec![false, true], vec![true, true]];
    let joint = restricted_assignment_schemes(
        &[3, 2],
        &[first.clone(), second.clone()],
        AssignmentOrder::ByGroups,
        None,
    )?;
    say!(
        out,
        "Component type 1 (three products, allowed {} and {}): {}. Its two allowed groups overlap in product 2, so no \
         partition uses only them.",
        pattern_mask(&first[0]),
        pattern_mask(&first[1]),
        labels(&joint.schemes_by_component[0])
    );
    say!(
        out,
        "Component type 2 (two products, allowed {}): {}.",
        second
            .iter()
            .map(|row| pattern_mask(row))
            .collect::<Vec<_>>()
            .join(", "),
        labels(&joint.schemes_by_component[1])
    );
    say!(
        out,
        "Limits: small random cases do not prove correctness for every family. The exhaustive filter grows with the \
         Bell number, so it is a reference only for few products."
    );
    out.finish()
}
