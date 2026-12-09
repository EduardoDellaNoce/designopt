// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Export native scientific diagnostics from explicit numerical evidence, save them in a run folder,
//! and open their figure index.
//!
//! Run `cargo run -p designopt-plotting --example scientific_gallery` from any folder.
//! The example writes its SVG files into the new run folder
//! `RESULTS/scientific_gallery/YYYY-MM-DD_HH-MM-SS` below the current folder. The time is UTC.
//! It then writes `index.html`, which shows every figure, and opens it in the default viewer.
//! The viewer is a separate program, so the example ends without waiting for it.
//!
//! Options: `--output DIRECTORY` uses DIRECTORY instead of `RESULTS` as the parent of the run folder.
//! `--no-show` saves the figures and the index without opening the viewer.
//! The example exists to export SVG files, so it has no option that skips saving.
//! Inputs are illustrative. Boundary plots describe sampled fields, not solved feasibility proofs.

use std::ffi::OsString;
use std::path::PathBuf;

use designopt_plotting::output::{create_run_folder, open_in_default_viewer, write_gallery_index};
use designopt_plotting::style::{BLUE, CYAN, NEUTRAL_COLOR, YELLOW};
use designopt_plotting::{
    AxesOptions, Band2d, Camera3d, ComponentPlotOptions, CoordinateOrder, DesignOptError,
    FieldLimits, FigureOptions, MatrixLayout, MatrixPairs, ReferenceLine, Result, Series2d,
    SeriesStyle, TrussData, TrussPlotOptions, TrussStructureData, TrussStructureOptions,
    component_boxes_svg, contour_svg, contours_2d, diagnostic_svg, isosurface_scene,
    isosurfaces_3d, scatter_matrix_svg, scene3d_svg, svg_grid, truss_diagnostic_svg,
    truss_structure_svg,
};
use ndarray::{Array2, Array3, array};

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

/// Write a compact scientific gallery into a new run folder, write its figure index, and open the index.
/// Return a typed input or file failure. A viewer that does not start prints a note and does not fail the run.
fn main() -> Result<()> {
    // Check the arguments before any folder is created.
    let (parent, show) = parse_arguments(std::env::args_os().skip(1))?;
    let output = create_run_folder(&parent, env!("CARGO_BIN_NAME"))?;
    println!("Run folder: {}", output.display());
    // Retained records use their actual evaluation counts. Missing values break the comparison curve.
    let options = FigureOptions {
        title: "Retained metric comparison".into(),
        ..FigureOptions::default()
    };
    let options_axes = AxesOptions {
        x_label: "Cumulative model evaluations".into(),
        y_label: "Normalized measure".into(),
        ..AxesOptions::default()
    };
    let metric = diagnostic_svg(
        &[
            Series2d {
                label: "before trimming".into(),
                points: vec![[10.0, 0.1], [30.0, 0.35], [80.0, f64::NAN], [160.0, 0.55]],
                color: BLUE,
                style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
                dashed: true,
            },
            Series2d {
                label: "after trimming".into(),
                points: vec![[10.0, 0.08], [30.0, 0.3], [80.0, 0.4], [160.0, 0.5]],
                color: CYAN,
                style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
                dashed: false,
            },
        ],
        &[],
        &[ReferenceLine::Vertical {
            value: 80.0,
            label: "consolidation starts".into(),
            color: NEUTRAL_COLOR,
        }],
        &options,
        &options_axes,
    )?;
    metric.write(output.join("retained-metrics.svg"))?;
    // A surrogate section uses supplied mean/bounds and projected observations. Bounds are not recalibrated.
    let x: Vec<_> = (0..21).map(|i| i as f64 / 10.0 - 1.0).collect();
    let section = diagnostic_svg(
        &[
            Series2d {
                label: "predicted mean".into(),
                points: x.iter().map(|&x| [x, x * x]).collect(),
                color: BLUE,
                style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
                dashed: false,
            },
            Series2d {
                label: "training observations".into(),
                points: vec![[-1.0, 1.1], [0.0, 0.05], [1.0, 0.9]],
                color: YELLOW,
                style: SeriesStyle::Scatter,
                dashed: false,
            },
        ],
        &[Band2d {
            label: "supplied uncertainty envelope".into(),
            values: x.iter().map(|&x| [x, x * x - 0.15, x * x + 0.15]).collect(),
            color: BLUE,
            order: CoordinateOrder::StrictlyIncreasing,
        }],
        &[],
        &FigureOptions {
            title: "Surrogate section".into(),
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )?;
    section.write(output.join("surrogate-section.svg"))?;
    svg_grid(&[metric, section], 2)?.write(output.join("diagnostic-panels.svg"))?;
    let field = Array2::from_shape_fn((x.len(), x.len()), |(j, i)| x[i] * x[i] + x[j] * x[j]);
    let contours = contours_2d(&x, &x, field.view(), &[0.25, 0.75], &FieldLimits::default())?;
    contour_svg(
        &contours,
        "",
        &FigureOptions {
            title: "Sampled response levels".into(),
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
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
        &FigureOptions {
            title: "Sampled spatial response boundary".into(),
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )?
    .write(output.join("sampled-isosurface.svg"))?;
    let nodes = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let displacements = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, -0.2]];
    let truss = TrussData {
        node_positions: nodes.view(),
        connectivity: &[[0, 1], [0, 2], [1, 2]],
        cross_section_areas: Some(&[1.0, 2.0, 1.5]),
        element_response: Some(&[0.0, -20.0, 35.0]),
        node_displacements: Some(displacements.view()),
    };
    truss_diagnostic_svg(
        &truss,
        &TrussPlotOptions {
            show_bar_numbers: true,
            response_label: "Member stress (MPa)".into(),
            // This camera looks at the plane of the three nodes almost face-on.
            camera: Some(Camera3d {
                azimuth: -60.0,
                elevation: 30.0,
                ..Camera3d::default()
            }),
            ..TrussPlotOptions::default()
        },
        &FigureOptions {
            title: "Supplied structural results".into(),
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )?
    .write(output.join("truss-response-overlay.svg"))?;
    // A 4-bar truss with one movable node (node 1): the initial and the optimized design, the
    // magnified deformation of the optimized truss, three sampled designs, the support wall at
    // x = 0, the pinned supports, and the load at the movable node.
    let free = f64::NAN;
    let base = array![[0.0, 0.0], [free, free], [1.0, 1.0], [0.0, 1.0]];
    let prescribed = array![[0.0, 0.0], [free, free], [free, free], [0.0, 0.0]];
    let forces = array![[0.0, 0.0], [0.0, -60000.0], [0.0, 0.0], [0.0, 0.0]];
    let motion = array![[0.0, 0.0], [0.001, -0.004], [0.0005, -0.0015], [0.0, 0.0]];
    let samples = array![[1.2, 0.6], [1.35, 0.7], [1.1, 0.75]];
    let structure = TrussStructureData {
        node_forces: Some(forces.view()),
        prescribed_displacements: Some(prescribed.view()),
        initial_design: Some(&[1.0, 0.5]),
        optimized_design: Some(&[1.5, 0.8]),
        optimized_displacements: Some(motion.view()),
        sample_designs: Some(samples.view()),
        ..TrussStructureData::new(base.view(), &[[0, 1], [1, 2], [2, 3], [1, 3]])
    };
    truss_structure_svg(
        &structure,
        &TrussStructureOptions {
            show_supports: true,
            show_legend: true,
            ..TrussStructureOptions::default()
        },
        &FigureOptions {
            title: "Initial, optimized, and sampled trusses".into(),
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )?
    .write(output.join("truss-structure.svg"))?;
    // Component boxes in each component's own variables: one tile per truss element (thickness
    // and modulus), then the boxes of two movable nodes overlaid on one pair of axes.
    let element_tiles = component_boxes_svg(
        &[2.0, 60.0, 3.0, 150.0],
        &[4.0, 80.0, 5.0, 210.0],
        &[vec![0, 1], vec![2, 3]],
        &[
            "thickness 1 (mm)",
            "modulus 1 (GPa)",
            "thickness 2 (mm)",
            "modulus 2 (GPa)",
        ]
        .map(String::from),
        &ComponentPlotOptions {
            titles: vec!["element 1".into(), "element 2".into()],
            ..ComponentPlotOptions::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )?;
    let node_overlay = component_boxes_svg(
        &[0.9, 0.4, 1.4, 0.7],
        &[1.1, 0.6, 1.6, 0.9],
        &[vec![0, 1], vec![2, 3]],
        &["x (m)", "y (m)", "x (m)", "y (m)"].map(String::from),
        &ComponentPlotOptions {
            overlay: true,
            ..ComponentPlotOptions::default()
        },
        &FigureOptions {
            title: "Boxes of two movable nodes".into(),
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )?;
    svg_grid(&[element_tiles, node_overlay], 1)?.write(output.join("component-tiles.svg"))?;
    scatter_matrix_svg(
        array![[0.0, 1.0, 2.0], [0.3, 0.4, 1.0], [0.7, 0.5, 0.1]].view(),
        &["design x".into(), "design y".into(), "response".into()],
        None,
        None,
        &MatrixLayout {
            pairs: MatrixPairs::LowerTriangle,
            ..MatrixLayout::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )?
    .write(output.join("paired-data.svg"))?;
    // The index page shows every SVG file of the run folder through relative links.
    if let Some(index) = write_gallery_index(&output, "Native scientific SVG diagnostics")? {
        println!("Figure index: {}", index.display());
        if show && let Err(error) = open_in_default_viewer(&index) {
            println!(
                "Note: the figure index did not open ({error}). Open the file above manually."
            );
        }
    }
    Ok(())
}
