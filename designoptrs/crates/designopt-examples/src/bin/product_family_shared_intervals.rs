//! Group products whose one-dimensional good intervals overlap, and decide every product subset alone.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_family_shared_intervals`.
//!
//! Six products use one component with one design value. Product `i` accepts the values in its good interval
//! (`SHARED_INTERVALS`). Products that share one component design need a value inside all of their intervals. The
//! intervals are closed and exact: the intersection of a subset runs from the largest selected lower bound to the
//! smallest selected upper bound, and it is empty when the lower end exceeds the upper end. No numerical search runs,
//! so every result is exact. Two different questions arise, and the lesson answers both:
//!
//! 1. Greedy interval grouping (the stabbing rule): take the largest remaining lower endpoint, group every remaining
//!    interval that contains it, and repeat. It gives one complete grouping, and in one dimension its group count is
//!    minimal.
//! 2. Every nonempty pattern (product subset) is decided alone by its intersection.
//! 3. The first `--maximum-plot-patterns` feasible patterns (default 4), in the library order of decreasing member
//!    count, become the overlays of the figure. The option changes no result; 0 draws no overlay.
//!
//! A plain run saves `Console Output.txt` and `shared_intervals.svg` (the product intervals and, side by side inside
//! them, the shared intervals of the overlay patterns) into a new run folder
//! `RESULTS/product_family_shared_intervals/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure
//! index. `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY` replaces
//! `RESULTS` as the parent of the run folder. `--help` lists the options.
//!
//! Printed product numbers are one-based ("product 1"). Arrays, pattern rows, and assignment group labels are
//! zero-based, as the library returns them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_examples::product_family_demos::{
    MARKER_SHAPES, SHARED_INTERVALS, checked_count, group_labels, item_pattern, legend_height,
    rectangle,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{PHASE_COLOR, item_color};
use designopt_plotting::{OverlayGeometry, OverlayLayer, OverlayOptions, PlotOptions, overlay_svg};
use designopt_sso::family::{box_commonality, group_intervals};
use ndarray::array;

/// Domain message of `--maximum-plot-patterns`, the DesignOptPy message of `maximum_plot_patterns`.
const PLOT_MESSAGE: &str = "maximum_plot_patterns must be a nonnegative integer";
/// Labeled legend entries of the default run: the product intervals and four overlays.
const DEFAULT_LEGEND_ENTRIES: usize = 5;

/// Read the options from the command line before the run folder exists: the overlay limit and the run options.
/// `--help` prints the options and returns `None`. Return an input error for an unknown option, a missing value, or a
/// value that is not a nonnegative integer. Reading creates no file.
fn arguments() -> Result<Option<(usize, RunOptions)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut maximum_plot_patterns = 4;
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
                    "Shared intervals of six products\n\n\
                     --maximum-plot-patterns N  Feasible patterns drawn as overlays, 0 or more (default 4)\n\
                     --no-show                  Save the run folder, but do not open the figure index\n\
                     --no-save                  Write no file (no run folder, no figure)\n\
                     --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--maximum-plot-patterns" => {
                // The lossy text of a non-Unicode value is no integer, so it fails the domain check.
                let value = inputs
                    .next()
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "--maximum-plot-patterns requires a value".into(),
                        )
                    })?
                    .to_string_lossy()
                    .into_owned();
                maximum_plot_patterns = checked_count(&value, 0..=usize::MAX, PLOT_MESSAGE)?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some((maximum_plot_patterns, run)))
}

/// Return an interval as text in the shortest general format, such as `"[5, 6]"`.
fn interval(lower: f64, upper: f64) -> String {
    format!(
        "[{}, {}]",
        format_general(lower, 6),
        format_general(upper, 6)
    )
}

/// Return the one-based product numbers of a pattern row, such as `"1, 3, 4, 5"`.
fn products(pattern: &[bool]) -> String {
    pattern
        .iter()
        .enumerate()
        .filter(|(_, selected)| **selected)
        .map(|(index, _)| (index + 1).to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Group the six product intervals and decide every product subset by its intersection.
///
/// Expected result: group labels `(0, 1, 2, 2, 0, 2)` with the shared intervals `[4, 6]`, `[2, 3]`, and `[8, 8]`;
/// 23 feasible patterns (6 singletons, 10 pairs, 6 triples, and 1 quadruple). The first feasible pattern is the
/// quadruple of products 1, 3, 4, and 5, which share `[5, 6]`. The values equal the DesignOptPy values.
///
/// Why the greedy count is minimal (an exchange argument): any grouping must cover the interval with the largest
/// lower endpoint at or above that endpoint. Moving that value down to the endpoint keeps every other interval it
/// covered, because their lower bounds are no larger. Repeating the step on the rest gives the greedy grouping.
fn main() -> Result<()> {
    let Some((maximum_plot_patterns, mut run)) = arguments()? else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so library INFO records appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    for (index, [lower, upper]) in SHARED_INTERVALS.iter().enumerate() {
        say!(
            out,
            "product {}: good interval {}",
            index + 1,
            interval(*lower, *upper)
        );
    }

    // Step 1: one complete grouping with the fewest groups (greedy stabbing rule).
    let grouping = group_intervals(&SHARED_INTERVALS)?;
    let shared = &grouping.shared_boxes;
    if grouping.assignment.number_of_groups() != 3
        || shared
            .iter()
            .any(|bounds| bounds.lower()[0] > bounds.upper()[0])
    {
        return Err(DesignOptError::Numerical(
            "the greedy grouping must give three nonempty shared intervals".into(),
        ));
    }
    say!(
        out,
        "Greedy grouping: labels {}",
        group_labels(grouping.assignment.groups())
    );
    for (group, members) in grouping.assignment.memberships().iter().enumerate() {
        let numbers: Vec<String> = members
            .iter()
            .map(|member| (member + 1).to_string())
            .collect();
        let text = interval(shared[group].lower()[0], shared[group].upper()[0]);
        if members.len() == 1 {
            say!(out, "  group {group}: product {} uses {text}", numbers[0]);
        } else {
            say!(
                out,
                "  group {group}: products {} share {text}",
                numbers.join(", ")
            );
        }
    }
    say!(
        out,
        "{} groups; minimal for one-dimensional intervals.",
        grouping.assignment.number_of_groups()
    );

    // Step 2: decide every nonempty pattern alone by its intersection, in the library order.
    let boxes: Vec<DesignBox> = SHARED_INTERVALS
        .iter()
        .map(|[lower, upper]| DesignBox::new(array![*lower], array![*upper]))
        .collect::<Result<_>>()?;
    let entries = box_commonality(&boxes, None, None, None, None)?
        .remove(0)
        .entries;
    let feasible: Vec<usize> = (0..entries.len())
        .filter(|&row| entries[row].intersection.is_some())
        .collect();
    let mut sizes = std::collections::BTreeMap::new();
    for &row in &feasible {
        *sizes
            .entry(
                entries[row]
                    .pattern
                    .iter()
                    .filter(|&&selected| selected)
                    .count(),
            )
            .or_insert(0) += 1;
    }
    let counts: Vec<String> = sizes
        .iter()
        .map(|(size, number)| format!("{number} of size {size}"))
        .collect();
    say!(
        out,
        "Feasible patterns: {} of {} ({}).",
        feasible.len(),
        entries.len(),
        counts.join(", ")
    );

    // Step 3: the first feasible patterns in library order become the overlays.
    let overlays: Vec<usize> = feasible
        .iter()
        .copied()
        .take(maximum_plot_patterns)
        .collect();
    let bounds = |row: usize| {
        let intersection = entries[row]
            .intersection
            .as_ref()
            .expect("an overlay row is feasible");
        (intersection.lower()[0], intersection.upper()[0])
    };
    for &row in &overlays {
        let (lower, upper) = bounds(row);
        say!(
            out,
            "  overlay: products {} share {}",
            products(&entries[row].pattern),
            interval(lower, upper)
        );
    }
    say!(
        out,
        "The grouping answers which complete cover needs the fewest component variants. The pattern table answers \
         which product subsets can share one value at all."
    );

    // The figure: one light bar of width 0.8 per product interval, then the overlays side by side inside the bars.
    if out.folder().is_some() {
        let mut layers = Vec::new();
        for (index, [lower, upper]) in SHARED_INTERVALS.iter().enumerate() {
            let center = (index + 1) as f64;
            layers.push(OverlayLayer {
                label: if index == 0 {
                    "product interval".into()
                } else {
                    String::new()
                },
                color: PHASE_COLOR,
                geometry: OverlayGeometry::Polygon {
                    vertices: rectangle([center - 0.4, *lower], [center + 0.4, *upper]),
                    fill_opacity: 1.0,
                    outline: None,
                    line_width: 1.0,
                },
            });
        }
        for (number, &row) in overlays.iter().enumerate() {
            // Overlay k of m sits at the offset -0.3 + 0.6 (k + 0.5) / m inside each member bar. A marker at both ends
            // keeps a degenerate interval such as [8, 8] visible.
            let offset = -0.3 + 0.6 * (number as f64 + 0.5) / overlays.len() as f64;
            let (lower, upper) = bounds(row);
            let mut ends = Vec::new();
            for (member, _) in entries[row]
                .pattern
                .iter()
                .enumerate()
                .filter(|(_, selected)| **selected)
            {
                let x = (member + 1) as f64 + offset;
                layers.push(OverlayLayer {
                    label: String::new(),
                    color: item_color(number),
                    geometry: OverlayGeometry::Polyline {
                        points: vec![[x, lower], [x, upper]],
                        pattern: item_pattern(number),
                        line_width: 2.0,
                    },
                });
                ends.extend([[x, lower], [x, upper]]);
            }
            layers.push(OverlayLayer {
                label: format!(
                    "products {} share {}",
                    products(&entries[row].pattern),
                    interval(lower, upper)
                ),
                color: item_color(number),
                geometry: OverlayGeometry::Markers {
                    points: ends,
                    shape: MARKER_SHAPES[number % MARKER_SHAPES.len()],
                    size: 6.0,
                },
            });
        }
        let labeled = layers
            .iter()
            .filter(|layer| !layer.label.is_empty())
            .count();
        let plot = overlay_svg(
            &layers,
            &OverlayOptions {
                integer_x_ticks: true,
            },
            &PlotOptions {
                title: format!(
                    "{} of {} feasible patterns shown",
                    overlays.len(),
                    feasible.len()
                ),
                x_label: "product".into(),
                y_label: "component value".into(),
                x_limits: Some((0.4, SHARED_INTERVALS.len() as f64 + 0.6)),
                equal_aspect: Some(false),
                height: legend_height(
                    PlotOptions::default().height,
                    labeled,
                    DEFAULT_LEGEND_ENTRIES,
                ),
                ..Default::default()
            },
        )?;
        out.write_svg("shared_intervals.svg", &plot)?;
    }
    out.finish()
}
