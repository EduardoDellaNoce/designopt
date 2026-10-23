// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Export native scientific diagnostics from explicit numerical evidence, without opening a window.
//!
//! Run `cargo run -p designopt-plotting --example scientific_gallery -- OUTPUT_DIRECTORY`.
//! Inputs are illustrative. Boundary plots describe sampled fields, not solved feasibility proofs.

use designopt_plotting::{
    Band2d, Camera3d, CoordinateOrder, FieldLimits, PlotOptions, ReferenceLine, Result, Series2d,
    SeriesStyle, TrussData, TrussPlotOptions, contour_svg, contours_2d, diagnostic_svg,
    isosurface_scene, isosurfaces_3d, scatter_matrix_svg, scene3d_svg, svg_grid,
    truss_diagnostic_svg,
};
use ndarray::{Array2, Array3, array};

/// Write a compact scientific gallery to a caller-selected directory and report typed failures.
fn main() -> Result<()> {
    let output = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            designopt_plotting::DesignOptError::InvalidInput("supply an output directory".into())
        })?;
    std::fs::create_dir_all(&output)
        .map_err(|e| designopt_plotting::DesignOptError::Io(e.to_string()))?;
    // Retained records use their actual evaluation counts. Missing values break the comparison curve.
    let options = PlotOptions {
        title: "Retained metric comparison".into(),
        x_label: "Cumulative model evaluations".into(),
        y_label: "Normalized measure".into(),
        ..PlotOptions::default()
    };
    let metric = diagnostic_svg(
        &[
            Series2d {
                label: "before trimming".into(),
                points: vec![[10.0, 0.1], [30.0, 0.35], [80.0, f64::NAN], [160.0, 0.55]],
                color: [86, 180, 233],
                style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
            },
            Series2d {
                label: "after trimming".into(),
                points: vec![[10.0, 0.08], [30.0, 0.3], [80.0, 0.4], [160.0, 0.5]],
                color: [0, 158, 115],
                style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
            },
        ],
        &[],
        &[ReferenceLine::Vertical {
            value: 80.0,
            label: "consolidation starts".into(),
            color: [204, 121, 167],
        }],
        &options,
    )?;
    metric.write(output.join("retained-metrics.svg"))?;
    // A surrogate section uses supplied mean/bounds and projected observations. Bounds are not recalibrated.
    let x: Vec<_> = (0..21).map(|i| i as f64 / 10.0 - 1.0).collect();
    let section = diagnostic_svg(
        &[
            Series2d {
                label: "predicted mean".into(),
                points: x.iter().map(|&x| [x, x * x]).collect(),
                color: [86, 180, 233],
                style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
            },
            Series2d {
                label: "training observations".into(),
                points: vec![[-1.0, 1.1], [0.0, 0.05], [1.0, 0.9]],
                color: [230, 159, 0],
                style: SeriesStyle::Scatter,
            },
        ],
        &[Band2d {
            label: "supplied uncertainty envelope".into(),
            values: x.iter().map(|&x| [x, x * x - 0.15, x * x + 0.15]).collect(),
            color: [86, 180, 233],
            order: CoordinateOrder::StrictlyIncreasing,
        }],
        &[],
        &PlotOptions {
            title: "Surrogate section".into(),
            ..PlotOptions::default()
        },
    )?;
    section.write(output.join("surrogate-section.svg"))?;
    svg_grid(&[metric, section], 2)?.write(output.join("diagnostic-panels.svg"))?;
    let field = Array2::from_shape_fn((x.len(), x.len()), |(j, i)| x[i] * x[i] + x[j] * x[j]);
    let contours = contours_2d(&x, &x, field.view(), &[0.25, 0.75], &FieldLimits::default())?;
    contour_svg(
        &contours,
        &PlotOptions {
            title: "Sampled response levels".into(),
            ..PlotOptions::default()
        },
    )?
    .write(output.join("sampled-contours.svg"))?;
    let axis: Vec<_> = (0..9).map(|i| i as f64 / 4.0 - 1.0).collect();
    let values = Array3::from_shape_fn((9, 9, 9), |(k, j, i)| {
        axis[i] * axis[i] + axis[j] * axis[j] + axis[k] * axis[k]
    });
    let boundary = isosurfaces_3d(
        &axis,
        &axis,
        &axis,
        values.view(),
        &[0.7],
        &FieldLimits::default(),
    )?;
    let scene = isosurface_scene(&boundary, 0.5)?;
    scene3d_svg(
        &scene,
        &Camera3d::default(),
        &PlotOptions {
            title: "Sampled spatial response boundary".into(),
            ..PlotOptions::default()
        },
    )?
    .write(output.join("sampled-isosurface.svg"))?;
    let nodes = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let displacements = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, -0.2]];
    let truss = TrussData {
        nodes: nodes.view(),
        members: &[[0, 1], [0, 2], [1, 2]],
        areas: Some(&[1.0, 2.0, 1.5]),
        responses: Some(&[0.0, -20.0, 35.0]),
        displacement: Some(displacements.view()),
    };
    truss_diagnostic_svg(
        &truss,
        &TrussPlotOptions {
            member_numbers: true,
            response_label: "Member stress (MPa)".into(),
            ..TrussPlotOptions::default()
        },
        &PlotOptions {
            title: "Supplied structural results".into(),
            ..PlotOptions::default()
        },
    )?
    .write(output.join("truss-response-overlay.svg"))?;
    scatter_matrix_svg(
        array![[0.0, 1.0, 2.0], [0.3, 0.4, 1.0], [0.7, 0.5, 0.1]].view(),
        &["design x".into(), "design y".into(), "response".into()],
        true,
        &PlotOptions::default(),
    )?
    .write(output.join("paired-data.svg"))?;
    println!(
        "Exported scientific SVG diagnostics to {}",
        output.display()
    );
    Ok(())
}
