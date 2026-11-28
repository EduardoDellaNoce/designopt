//! Map two performance measures to deficits, good/bad labels, and scores on a grid.
//! From `designoptrs`: `cargo run -p designopt-examples --bin performance_score_contour`.
//! A plain run saves `Console Output.txt` and `score_contour.svg` in a new run folder below `RESULTS`, then opens
//! the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Options: `--grid-size N` (default 21), an integer of at least 2 (a contour needs a 2-by-2 grid), is the number of
//! values of each measure. `--score-good NAME` (`geometric-mean` or `worst-case`, default `geometric-mean`) and
//! `--score-bad NAME` (`euclidean-norm` or `worst-case`, default `euclidean-norm`) select the built-in scoring
//! policies by their names (choice-name rule). `--help` lists the options. DesignOptPy also accepts custom scorers.
//!
//! Problem: a design has two performance measures, and each measure must lie between 2 and 3. The lesson
//! evaluates a grid of measure pairs, converts each measure to a deficit, labels each pair good or bad, ranks the
//! pairs with a score, and draws the score contours. Both measures run over `c_k = 1 + k * 3 / (N - 1)` for
//! `k = 0, ..., N - 2` and `c_(N-1) = 4` (the values of `numpy.linspace(1, 4, N)`). Row `r` (starting at zero) of
//! the grid is `[c[r / N], c[r % N]]`: the first measure is constant over `N` consecutive rows, and the second
//! measure varies fastest. The deficit of a measure `m` with the limits `[2, 3]` is `max(2 - m, m - 3)` divided by
//! the automatic normalization factor, the limit span 1.
//!
//! The run prints the grid shape, the normalization factors, the count of good rows, the score range, and two
//! worked examples. The figure shows the score contours at the levels -0.4, -0.3, -0.2, -0.1, 0, 0.25, 0.5, 0.75,
//! 1, and 1.25. The score is signed (negative for good rows, positive for bad rows), so `contour_svg` colors the
//! levels with the diverging role map (grey zero) and dashes the negative levels. Its level legend and the inline
//! labels on the curves replace the colorbar of DesignOptPy; the zero level is not drawn thicker.
//!
//! Theory: a deficit at or below zero satisfies its requirement. A good design meets all performance
//! requirements, so a row is good when both deficits are at most zero; the label uses only these inequalities.
//! The score only ranks rows. With the default scoring policy, a good row scores the negative geometric mean of
//! its margin magnitudes, and a bad row scores the Euclidean norm of its positive deficits. The measures
//! `[2.5, 2.5]` give the deficits `[-0.5, -0.5]`, a good label, and the score `-0.5`. The measures `[4, 4]` give
//! the deficits `[1, 1]`, a bad label, and the score `sqrt(2)`. A score is not a general distance to the
//! satisfying square. Other scoring policies use other rankings and can change every score, but no label. A
//! coarse grid can miss a small satisfying region, so the contour plot does not replace the requirement
//! inequalities.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_core::{
    BadScorePolicy, DeficitConversionPolicy, DeficitScoringPolicy, DesignOptError, GoodScorePolicy,
    Result, measure_to_deficit, score_deficits_with_policy,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{FigureColumn, FigureShape};
use designopt_plotting::{FieldLimits, PlotOptions, SvgPlot, contour_svg, contours_2d};
use ndarray::{Array1, Array2, array};

/// Score levels of the contour figure; the zero level is included.
const CONTOUR_LEVELS: [f64; 10] = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25];

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--no-show`, `--no-save`, and `--output DIRECTORY` go to the returned [`RunOptions`].
/// `--grid-size N` takes an integer of at least 2; `--score-good NAME` and `--score-bad NAME` take exact policy
/// names (`GoodScorePolicy::from_name`, `BadScorePolicy::from_name`). `--help` prints the options and returns
/// `None`. The checks run here, so invalid input creates no run folder.
/// Output: the run options, which have not created a folder yet, the grid size, and the scoring policy.
/// Errors: an input error for an unknown option, a missing value, or a value outside its domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, usize, DeficitScoringPolicy)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut grid_size = 21;
    let mut policy = DeficitScoringPolicy::default();
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "Map a grid of two measures to deficits, labels, and scores.\n\n\
                 --grid-size N       Values of each measure, at least 2 (default 21)\n\
                 --score-good NAME   geometric-mean or worst-case (default geometric-mean)\n\
                 --score-bad NAME    euclidean-norm or worst-case (default euclidean-norm)\n\
                 --no-show           Save the run folder, but do not open the figure index\n\
                 --no-save           Write no file\n\
                 --output DIRECTORY  Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        let value = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--grid-size" => {
                grid_size = value.parse().map_err(|_| {
                    DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
                })?;
            }
            "--score-good" => {
                policy.good = GoodScorePolicy::from_name(&value).ok_or_else(|| {
                    DesignOptError::InvalidInput(format!(
                        "--score-good accepts geometric-mean or worst-case, not {value:?}"
                    ))
                })?;
            }
            "--score-bad" => {
                policy.bad = BadScorePolicy::from_name(&value).ok_or_else(|| {
                    DesignOptError::InvalidInput(format!(
                        "--score-bad accepts euclidean-norm or worst-case, not {value:?}"
                    ))
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --grid-size, --score-good, and --score-bad, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    if grid_size < 2 {
        return Err(DesignOptError::InvalidInput(
            "--grid-size must be an integer of at least 2".into(),
        ));
    }
    Ok(Some((run, grid_size, policy)))
}

/// Return `n` even coordinates from 1 to 4: `1 + k * step` with `step = 3 / (n - 1)`, and exactly 4 last.
/// This is the rule of `numpy.linspace(1, 4, n)`. Input: `n >= 2`.
fn even_coordinates(n: usize) -> Vec<f64> {
    let step = 3.0 / (n - 1) as f64;
    let mut coordinates: Vec<f64> = (0..n).map(|k| k as f64 * step + 1.0).collect();
    coordinates[n - 1] = 4.0;
    coordinates
}

/// Return the deficits and the normalization factors of measure rows with the limits `[2, 3]` on both measures
/// and automatic normalization.
fn deficits_of(measures: &Array2<f64>) -> Result<(Array2<f64>, Array1<f64>)> {
    measure_to_deficit(
        measures.view(),
        &DeficitConversionPolicy {
            lower_limit: Some(array![2.0, 2.0]),
            upper_limit: Some(array![3.0, 3.0]),
            ..Default::default()
        },
    )
}

/// Evaluate the measure grid, print the summary and two worked examples, and draw the score contours.
///
/// Reference result: with the default grid, 49 of 441 rows are good (the 7-by-7 coordinates 2.05, 2.2, ..., 2.95),
/// and the scores range over `[-0.5, sqrt(2)]` with the default policy and `[-0.5, 1]` with `worst-case` for both.
/// The run returns an error when a label differs from `deficit_1 <= 0 and deficit_2 <= 0`, or when the default
/// policy scores the worked examples `[2.5, 2.5]` and `[4, 4]` other than `-0.5` and `sqrt(2)` within `1e-12`.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, grid_size, policy)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let coordinates = even_coordinates(grid_size);
    // Row r is [c[r / n], c[r % n]]: the second measure varies fastest.
    let measures = Array2::from_shape_fn((grid_size * grid_size, 2), |(row, column)| {
        if column == 0 {
            coordinates[row / grid_size]
        } else {
            coordinates[row % grid_size]
        }
    });
    let (deficits, factors) = deficits_of(&measures)?;
    let (labels, scores) = score_deficits_with_policy(deficits.view(), None, &policy)?;
    say!(
        out,
        "Grid shape: ({grid_size}, {grid_size}), {} rows",
        measures.nrows()
    );
    say!(
        out,
        "Automatic normalization factors (limit spans): {:?}",
        factors.to_vec()
    );
    say!(
        out,
        "Good rows (both deficits <= 0): {}",
        labels.iter().filter(|label| **label).count()
    );
    let (low, high) = scores
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), score| {
            (low.min(*score), high.max(*score))
        });
    say!(out, "Score range: [{low:?}, {high:?}]");
    let examples = array![[2.5, 2.5], [4.0, 4.0]];
    let (example_deficits, _) = deficits_of(&examples)?;
    let (example_labels, example_scores) =
        score_deficits_with_policy(example_deficits.view(), None, &policy)?;
    for row in 0..examples.nrows() {
        say!(
            out,
            "Measures {:?}: deficits {:?}, {}, score {:?}",
            examples.row(row).to_vec(),
            example_deficits.row(row).to_vec(),
            if example_labels[row] { "good" } else { "bad" },
            example_scores[row]
        );
    }
    say!(
        out,
        "The labels come from the deficits alone; the scores only rank the designs."
    );

    // Self-check: the labels follow the deficit inequalities, and the default policy gives the worked scores.
    let labels_follow_deficits = labels
        .iter()
        .zip(deficits.rows())
        .all(|(label, row)| *label == (row[0] <= 0.0 && row[1] <= 0.0));
    let (_, default_scores) = score_deficits_with_policy(
        example_deficits.view(),
        None,
        &DeficitScoringPolicy::default(),
    )?;
    let worked = (default_scores[0] + 0.5).abs() <= 1e-12
        && (default_scores[1] - 2.0_f64.sqrt()).abs() <= 1e-12;
    if !labels_follow_deficits || !worked {
        return Err(DesignOptError::Numerical(
            "the labels must follow the deficit inequalities, and the default policy must score the worked examples -0.5 and sqrt(2)".into(),
        ));
    }

    if out.folder().is_some() {
        out.write_svg("score_contour.svg", &contour_figure(&coordinates, &scores)?)?;
    }
    out.finish()
}

/// Draw the score contours over the two measures.
///
/// Inputs: the `n` coordinates of each measure and the `n * n` scores in grid row order. Output: the SVG figure.
/// `values[[i, j]]` is the score of the row with the first measure `c[j]` and the second measure `c[i]` (row
/// `j * n + i`), because `contours_2d` indexes its values `[y, x]`. One screen scale on both axes.
/// Errors: the input errors of `contours_2d` and `contour_svg`.
fn contour_figure(coordinates: &[f64], scores: &Array1<f64>) -> Result<SvgPlot> {
    let n = coordinates.len();
    let values = Array2::from_shape_fn((n, n), |(i, j)| scores[j * n + i]);
    let data = contours_2d(
        coordinates,
        coordinates,
        values.view(),
        &CONTOUR_LEVELS,
        &FieldLimits::default(),
    )?;
    contour_svg(
        &data,
        &PlotOptions {
            title: "Requirement score; the good/bad label uses both deficits".into(),
            color_label: "score".into(),
            x_label: "first measure".into(),
            y_label: "second measure".into(),
            equal_aspect: Some(true),
            ..PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
    )
}
