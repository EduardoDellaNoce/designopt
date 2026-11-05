//! Export a small native SVG gallery without opening a window.
//!
//! Run `cargo run -p designopt-plotting --example export_gallery -- OUTPUT_DIRECTORY`.
//! The example creates the supplied directory and writes one SVG per supported numerical display.
//! All samples are illustrative. They do not represent a solved optimization or structural problem.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    BoxOverlay, PlotOptions, Result, boxes_svg, heatmap_svg, history_svg, intervals_svg,
    population_svg, scatter_svg, scatter_svg_colored_with_boxes, surrogate_svg, truss_svg,
};
use ndarray::array;

/// Write a small gallery to the first command-line directory, or return a typed file/input failure.
fn main() -> Result<()> {
    let output = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            designopt_plotting::DesignOptError::InvalidInput("supply an output directory".into())
        })?;
    std::fs::create_dir_all(&output)
        .map_err(|e| designopt_plotting::DesignOptError::Io(e.to_string()))?;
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
            [52, 211, 153],
            [52, 211, 153],
            [156, 163, 175],
            [251, 146, 60],
            [248, 113, 113],
            [248, 113, 113],
        ],
        &[BoxOverlay {
            lower: [0.0, 0.3],
            upper: [0.4, 0.8],
            color: [96, 165, 250],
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
        &options("Sampled scalar cells", "design x", "design y"),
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
        &options("Generic truss geometry and member scalars", "x", "y"),
    )?
    .write(output.join("truss.svg"))?;
    println!("Native SVG gallery written to {}", output.display());
    Ok(())
}
