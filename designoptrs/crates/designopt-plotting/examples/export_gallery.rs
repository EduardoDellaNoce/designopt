//! Export a small native SVG gallery, save it in a run folder, and open its figure index.
//!
//! Run `cargo run -p designopt-plotting --example export_gallery` from any folder.
//! The example writes one SVG per supported numerical display into the new run folder
//! `RESULTS/export_gallery/YYYY-MM-DD_HH-MM-SS` below the current folder. The time is UTC.
//! It then writes `index.html`, which shows every figure, and opens it in the default viewer.
//! The viewer is a separate program, so the example ends without waiting for it.
//!
//! Options: `--output DIRECTORY` uses DIRECTORY instead of `RESULTS` as the parent of the run folder.
//! `--no-show` saves the figures and the index without opening the viewer.
//! The example exists to export SVG files, so it has no option that skips saving.
//! All samples are illustrative. They do not represent a solved optimization or structural problem.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::path::PathBuf;

use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use designopt_plotting::style::{BAD_COLOR, BLUE, GOOD_COLOR, PHASE_COLOR};
use designopt_plotting::{
    BoxOverlay, ColorCategory, DesignOptError, PlotOptions, Result, boxes_svg, heatmap_svg,
    history_svg, intervals_svg, population_svg, scatter_svg, scatter_svg_colored_with_boxes,
    surrogate_svg, truss_svg,
};
use ndarray::array;

/// Read `--output DIRECTORY` and `--no-show` from `arguments` (the process arguments without the
/// program name). Return the parent of the run folder (default `RESULTS`) and whether to open the
/// figure index. Return an input error for an unknown argument, a repeated `--output`, or a missing
/// directory.
fn parse_arguments(arguments: impl IntoIterator<Item = OsString>) -> Result<(PathBuf, bool)> {
    let mut parent = None;
    let mut show = true;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        if argument == "--output" && parent.is_none() {
            let directory = arguments.next().ok_or_else(|| {
                DesignOptError::InvalidInput("--output requires a directory".into())
            })?;
            // A missing value must not consume the next option, for example `--output --no-show`.
            if directory.to_string_lossy().starts_with("--") {
                return Err(DesignOptError::InvalidInput(format!(
                    "--output requires a directory, not the option {directory:?}"
                )));
            }
            parent = Some(PathBuf::from(directory));
        } else if argument == "--no-show" {
            show = false;
        } else {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown or repeated argument {argument:?}; use --output DIRECTORY or --no-show"
            )));
        }
    }
    Ok((parent.unwrap_or_else(|| PathBuf::from("RESULTS")), show))
}

/// Write a small gallery into a new run folder, write its figure index, and open the index.
/// Return a typed input or file failure. A viewer that does not start prints a note and does not fail the run.
fn main() -> Result<()> {
    // Check the arguments before any folder is created.
    let (parent, show) = parse_arguments(std::env::args_os().skip(1))?;
    let output = create_run_folder(&parent, env!("CARGO_BIN_NAME"))?;
    println!("Run folder: {}", output.display());
    let options = |title: &str, x: &str, y: &str| PlotOptions {
        title: title.into(),
        x_label: x.into(),
        y_label: y.into(),
        ..PlotOptions::default()
    };
    let samples = array![
        [0.0, 0.5],
        [0.2, 0.8],
        [0.4, 0.4],
        [0.6, 0.3],
        [0.8, 0.8],
        [1.0, 0.6]
    ];
    scatter_svg(
        samples.view(),
        Some(&[true, true, true, false, false, false]),
        &options("Sampled projection", "design x", "design y"),
    )?
    .write(output.join("samples.svg"))?;
    scatter_svg_colored_with_boxes(
        samples.view(),
        &[
            GOOD_COLOR,
            GOOD_COLOR,
            PHASE_COLOR,
            BAD_COLOR,
            BAD_COLOR,
            BAD_COLOR,
        ],
        &[
            ColorCategory {
                color: GOOD_COLOR,
                label: "good design".into(),
            },
            ColorCategory {
                color: PHASE_COLOR,
                label: "not evaluated".into(),
            },
            ColorCategory {
                color: BAD_COLOR,
                label: "bad design".into(),
            },
        ],
        &[BoxOverlay {
            lower: [0.0, 0.3],
            upper: [0.4, 0.8],
            color: BLUE,
            label: "solution rectangle".into(),
            dashed: false,
        }],
        &options(
            "Categories and a solution rectangle",
            "design x",
            "design y",
        ),
    )?
    .write(output.join("categories.svg"))?;
    intervals_svg(
        &[-1.0, 0.5, 2.0],
        &[1.0, 0.5, 3.0],
        &options("Design intervals", "coordinate value", "coordinate index"),
    )?
    .write(output.join("intervals.svg"))?;
    boxes_svg(
        array![[0.0, 0.1], [0.3, 0.4]].view(),
        array![[0.7, 0.8], [0.9, 0.9]].view(),
        &options("Design boxes", "design x", "design y"),
    )?
    .write(output.join("boxes.svg"))?;
    history_svg(
        &[3.0, 1.8, f64::NAN, 1.2, 0.7, 0.65],
        &options(
            "Objective history with an unavailable result",
            "iteration",
            "objective",
        ),
    )?
    .write(output.join("history.svg"))?;
    heatmap_svg(
        &[0.0, 0.25, 0.5, 0.75, 1.0],
        &[0.0, 0.5, 1.0],
        array![[0.0, 0.2, 0.4, 0.8], [0.3, f64::NAN, 0.7, 1.0]].view(),
        &PlotOptions {
            color_label: "response value".into(),
            ..options("Sampled scalar cells", "design x", "design y")
        },
    )?
    .write(output.join("heatmap.svg"))?;
    population_svg(
        samples.view(),
        0,
        1,
        Some(&[0, 0, 0, 1, 2, 2]),
        &options(
            "Population projection with supplied ranks",
            "objective 1",
            "objective 2",
        ),
    )?
    .write(output.join("population.svg"))?;
    surrogate_svg(
        &[0.0, 0.25, 0.5, 0.75, 1.0],
        &[0.05, 0.3, 0.45, 0.8, 0.95],
        Some(&[0.1, 0.1, 0.15, 0.1, 0.15]),
        &options(
            "Surrogate responses with supplied deviations",
            "observed",
            "predicted",
        ),
    )?
    .write(output.join("surrogate.svg"))?;
    truss_svg(
        array![[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]].view(),
        &[[0, 1], [1, 2], [2, 0]],
        [0, 1],
        Some(&[-1.0, 0.5, 1.0]),
        None,
        1.0,
        &PlotOptions {
            color_label: "member scalar".into(),
            ..options("Generic truss geometry and member scalars", "x", "y")
        },
    )?
    .write(output.join("truss.svg"))?;
    // The index page shows every SVG file of the run folder through relative links.
    if let Some(index) = write_gallery_index(&output, "Native SVG export gallery")? {
        println!("Figure index: {}", index.display());
        if show && let Err(error) = open_in_default_viewer(&index) {
            println!(
                "Note: the figure index did not open ({error}). Open the file above manually."
            );
        }
    }
    Ok(())
}
