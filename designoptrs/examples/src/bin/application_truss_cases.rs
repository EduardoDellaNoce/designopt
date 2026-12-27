//! Analyze five planar and spatial trusses and draw their deformation, strain, and stress.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_truss_cases`.
//! A plain run saves `Console Output.txt` and one figure per case, named after the case (for example
//! `two-bar-planar.svg`), in a new run folder below `RESULTS`, then opens the figure index.
//! Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Option: `--deformation-scale S` (default 1000), a finite nonzero number, magnifies the displacements in the
//! deformation panels. It changes no computed result. `--help` lists the options.
//!
//! Problem: solve the linear equilibrium of five pin-jointed trusses (two planar, three spatial) and report their
//! displacements, support reactions, axial forces, strains, and stresses. The first case is small enough to check
//! by hand. Coordinates are in millimeters (mm) and forces in newtons (N). Every bar of every case has the
//! cross-section area `A = 100 mm^2` and Young's modulus `E = 210000 N/mm^2` (MPa). Displacements are then in mm,
//! stresses in MPa, and strains are dimensionless. A support fixes a node coordinate at zero. The later cases use
//! their coordinates as written with the same `A` and `E`: they are illustrative calculations, not qualified
//! designs. In the twelve-bar spatial case, the sixth bar (between the third and the fifth node) comes from an
//! unverified model sketch; the lesson keeps it. The six-bar spatial case, a tetrahedron with mixed supports, is
//! adapted from a course example (Purdue University CE297, Chapter 6,
//! <https://engineering.purdue.edu/~aprakas/CE297/CE297-Ch6.pdf>).
//!
//! The run prints for each case the displacements, reactions, axial forces (tension positive), geometric strain,
//! constitutive strain, stress, and the equilibrium residual. After the first case, it prints the hand-statics
//! check beside the computed values. Each figure has a case title, three panels, and a key: the undeformed reference
//! and the magnified deformed truss with its supports and loads (`truss_structure_svg`), the bars colored by
//! geometric strain, and the bars colored by stress (`truss_diagnostic_svg`). The key cell names the layers
//! "undeformed" and "deformed, displacement × s", the supports, the load, the line styles of tension and
//! compression, and, when a bar carries no force, the open circle of a zero-force bar.
//! The twelve-bar panels use zero-based node numbers to trace each joint across the views.
//!
//! Theory: the direct stiffness method assembles one axial stiffness `E A / L` per bar into the equilibrium
//! equations `K u = f` of the free node coordinates. The solved displacements `u` give the bar extensions, the
//! axial forces, and the support reactions. The geometric strain `(|deformed| - |original|) / |original|` uses the
//! exact deformed bar lengths. The constitutive strain `stress / E` is the linear small-displacement strain. Both
//! are close for small motion. A bar without axial force can still show a small geometric strain when its ends
//! move across the bar, as the zero-force bars of the twelve-bar case show. The deformation figures magnify the
//! displacements by `deformation_scale` for inspection; the scale changes no result.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::str::FromStr;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{NEUTRAL_COLOR, diverging_color, nearest_shape_height};
use designopt_plotting::{
    AxesOptions, Camera3d, FigureOptions, LinePattern, SvgPlot, TrussData, TrussDeformationOptions,
    TrussKeySymbol, TrussPlotOptions, TrussStructureData, TrussStructureOptions,
    svg_grid_with_title, truss_diagnostic_svg, truss_structure_svg,
};
use designopt_truss::{
    TrussModel, TrussResult, analyze_truss, prescribed_displacements_from_mask, truss_strain,
    truss_stress,
};
use ndarray::{Array1, Array2, Axis, array};

/// Cross-section area of every bar, mm^2.
const CROSS_SECTION_AREA: f64 = 100.0;

/// Young's modulus of every bar, N/mm^2 (MPa).
const YOUNGS_MODULUS: f64 = 210_000.0;

/// Input data of one truss case.
struct CaseData {
    /// Shared case name, such as `"two-bar-planar"`.
    name: &'static str,
    /// Printed and figure title, such as `"Two-bar planar truss"`.
    title: &'static str,
    /// Node rows in mm, two or three columns.
    node_positions: Array2<f64>,
    /// Support mask with the shape of `node_positions`; true fixes the coordinate at zero.
    fixed: Array2<bool>,
    /// Applied node forces in N, with the shape of `node_positions`.
    node_forces: Array2<f64>,
    /// Zero-based node pairs of the bars.
    connectivity: Array2<usize>,
}

/// One solved truss case.
struct SolvedCase {
    /// Input data of the case.
    data: CaseData,
    /// Displacements (mm), reactions (N), axial forces (N, tension positive), and constitutive strain.
    result: TrussResult,
    /// Engineering strain of each bar from the exact deformed length.
    geometric_strain: Array1<f64>,
    /// Engineering stress `axial_force / A` of each bar, MPa.
    stress: Array1<f64>,
}

/// Return the input data of the five truss cases, in the order two-bar planar, six-bar planar, three-bar
/// spatial, twelve-bar spatial, and six-bar spatial.
fn truss_cases() -> Vec<CaseData> {
    let (t, f) = (true, false);
    vec![
        CaseData {
            name: "two-bar-planar",
            title: "Two-bar planar truss",
            node_positions: array![[0.0, 0.0], [0.0, 1000.0 * 3.0_f64.sqrt()], [1000.0, 0.0]],
            fixed: array![[t, t], [t, t], [f, f]],
            node_forces: array![[0.0, 0.0], [0.0, 0.0], [0.0, -1000.0]],
            connectivity: array![[0, 2], [1, 2]],
        },
        CaseData {
            name: "six-bar-planar",
            title: "Six-bar planar truss",
            node_positions: array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 0.5]],
            fixed: array![[t, t], [t, t], [f, f], [f, f], [f, f]],
            node_forces: array![
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, -1000.0]
            ],
            connectivity: array![[0, 2], [1, 3], [1, 2], [2, 3], [2, 4], [3, 4]],
        },
        CaseData {
            name: "three-bar-spatial",
            title: "Three-bar spatial truss",
            node_positions: array![
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 1.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.5, 0.5]
            ],
            fixed: array![[t, t, t], [t, t, t], [t, t, t], [f, f, f]],
            node_forces: array![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -1000.0]
            ],
            connectivity: array![[0, 3], [1, 3], [2, 3]],
        },
        CaseData {
            name: "twelve-bar-spatial",
            title: "Twelve-bar spatial truss",
            node_positions: array![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [2.0, 0.5, 0.5]
            ],
            fixed: array![
                [t, t, t],
                [t, t, t],
                [t, t, t],
                [f, f, f],
                [f, f, f],
                [f, f, f],
                [f, f, f]
            ],
            node_forces: array![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -1000.0]
            ],
            // The sixth bar, [2, 4], comes from an unverified model sketch.
            connectivity: array![
                [0, 3],
                [1, 4],
                [2, 5],
                [0, 4],
                [2, 3],
                [2, 4],
                [3, 4],
                [4, 5],
                [3, 5],
                [3, 6],
                [4, 6],
                [5, 6]
            ],
        },
        CaseData {
            name: "six-bar-spatial",
            title: "Six-bar spatial truss",
            node_positions: array![
                [0.0, 4.8, 0.0],
                [-0.8, 0.0, 2.1],
                [2.0, 0.0, 0.0],
                [-0.8, 0.0, -2.1]
            ],
            fixed: array![[f, f, f], [t, t, t], [f, t, f], [t, t, f]],
            node_forces: array![
                [0.0, -2184.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0]
            ],
            connectivity: array![[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        },
    ]
}

/// Read the next word after `flag` as a value of type `T`.
/// Return an input error that names the flag when the value is missing or does not parse.
fn value_of<T: FromStr>(flag: &str, inputs: &mut impl Iterator<Item = OsString>) -> Result<T> {
    let text = inputs
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
    text.parse()
        .map_err(|_| DesignOptError::InvalidInput(format!("{flag} cannot read the value {text:?}")))
}

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--no-show`, `--no-save`, and `--output DIRECTORY` go to the returned [`RunOptions`].
/// `--deformation-scale S` takes a finite nonzero number. `--help` prints the options and returns `None`.
/// The check runs here, so invalid input creates no run folder.
/// Output: the run options, which have not created a folder yet, and the deformation scale.
/// Errors: an input error for an unknown option, a missing value, or a value outside its domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, f64)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut deformation_scale: f64 = 1000.0;
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Analyze five planar and spatial trusses.\n\n\
                     --deformation-scale S  Display magnification of the displacements, finite and nonzero (default 1000)\n\
                     --no-show              Save the run folder, but do not open the figure index\n\
                     --no-save              Write no file\n\
                     --output DIRECTORY     Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--deformation-scale" => deformation_scale = value_of(&flag, &mut inputs)?,
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson option is --deformation-scale, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    if !deformation_scale.is_finite() || deformation_scale == 0.0 {
        return Err(DesignOptError::InvalidInput(format!(
            "deformation_scale must be a finite nonzero number; received {deformation_scale}"
        )));
    }
    Ok(Some((run, deformation_scale)))
}

/// Return the largest absolute coordinate of `sum(reactions) + sum(loads)` over the nodes, in N.
/// A NaN coordinate gives NaN, so the equilibrium check cannot pass it.
fn equilibrium_residual(case: &SolvedCase) -> f64 {
    let residual =
        case.result.reactions.sum_axis(Axis(0)) + case.data.node_forces.sum_axis(Axis(0));
    residual.iter().fold(0.0, |largest: f64, value| {
        if largest.is_nan() || value.is_nan() {
            f64::NAN
        } else {
            largest.max(value.abs())
        }
    })
}

/// Print the response of one case and its equilibrium residual.
fn print_case(out: &RunOutput, case: &SolvedCase) {
    say!(out, "{}", "=".repeat(72));
    say!(out, "{} ({})", case.data.title, case.data.name);
    say!(
        out,
        "Displacements (mm), one row per node:\n{:.6e}",
        case.result.displacements
    );
    say!(
        out,
        "Reactions (N), one row per node:\n{:.6e}",
        case.result.reactions
    );
    say!(
        out,
        "Axial forces (N, tension positive): {:.6e}",
        case.result.axial_force
    );
    say!(
        out,
        "Geometric strain (-):               {:.6e}",
        case.geometric_strain
    );
    say!(
        out,
        "Constitutive strain stress / E (-): {:.6e}",
        case.result.strain
    );
    say!(
        out,
        "Stress (MPa):                       {:.6e}",
        case.stress
    );
    say!(
        out,
        "Equilibrium: largest |sum(reactions) + sum(loads)| = {} N",
        format_general(equilibrium_residual(case), 3)
    );
}

/// Return the hand-statics values of the two-bar case: axial forces (N), free-node displacement (mm), and
/// stresses (MPa).
fn hand_statics() -> ([f64; 2], [f64; 2], [f64; 2]) {
    let root3 = 3.0_f64.sqrt();
    (
        [-1000.0 / root3, 2000.0 / root3],
        [-1.0 / (21.0 * root3), -1.0 / 7.0],
        [-10.0 / root3, 20.0 / root3],
    )
}

/// Print the hand statics of the two-bar case beside the computed values.
fn print_hand_check(out: &RunOutput, case: &SolvedCase) {
    let (forces, displacement, stress) = hand_statics();
    let (forces, displacement, stress) = (
        Array1::from(forces.to_vec()),
        Array1::from(displacement.to_vec()),
        Array1::from(stress.to_vec()),
    );
    say!(
        out,
        "Hand statics: sqrt(3) T2 / 2 = 1000 N gives T2 = 2000/sqrt(3) N; T1 = -T2/2."
    );
    say!(
        out,
        "  axial forces (N):       hand {forces:.9e}, computed {:.9e}",
        case.result.axial_force
    );
    say!(
        out,
        "  free-node displacement: hand {displacement:.9e}, computed {:.9e} (mm)",
        case.result.displacements.row(2)
    );
    say!(
        out,
        "  stresses (MPa):         hand {stress:.9e}, computed {:.9e}",
        case.stress
    );
}

/// Check the hand statics of the two-bar case and the equilibrium of every case.
///
/// The two-bar axial forces and stresses must equal the hand values within the relative `1e-9`, and the free-node
/// displacement within `1e-12` mm. For every case, each coordinate of `|sum(reactions) + sum(loads)|` must be at
/// most `1e-9` times the sum of the absolute loads. Errors: a numerical error that names the failed check.
fn check_cases(cases: &[SolvedCase]) -> Result<()> {
    let (forces, displacement, stress) = hand_statics();
    let relative = |values: &Array1<f64>, expected: &[f64; 2]| {
        values
            .iter()
            .zip(expected)
            .all(|(value, wanted)| (value - wanted).abs() <= 1e-9 * wanted.abs())
    };
    let two_bar = &cases[0];
    let node = two_bar.result.displacements.row(2);
    let displaced = (0..2).all(|k| (node[k] - displacement[k]).abs() <= 1e-12);
    if !relative(&two_bar.result.axial_force, &forces)
        || !relative(&two_bar.stress, &stress)
        || !displaced
    {
        return Err(DesignOptError::Numerical(
            "the two-bar truss disagrees with its hand statics".into(),
        ));
    }
    for case in cases {
        let load_sum: f64 = case.data.node_forces.iter().map(|value| value.abs()).sum();
        // A NaN residual fails this test.
        let balanced = equilibrium_residual(case) <= 1e-9 * load_sum;
        if !balanced {
            return Err(DesignOptError::Numerical(format!(
                "the {} truss violates the equilibrium of reactions and loads",
                case.data.name
            )));
        }
    }
    Ok(())
}

/// Solve the five trusses, print their responses, and draw one three-panel figure each.
///
/// Reference result (hand statics of the two-bar case): axial forces `[-1000/sqrt(3), 2000/sqrt(3)]` N, free-node
/// displacement `[-1/(21 sqrt(3)), -1/7]` mm, and stresses `[-10/sqrt(3), 20/sqrt(3)]` MPa. Every case satisfies
/// the equilibrium of reactions and loads. The run returns an error when a check of `check_cases` fails.
/// Limits: pin joints, linear elasticity, axial action, and small displacements define the model's domain.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, deformation_scale)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    say!(
        out,
        "Units: mm, N, MPa; every bar has A = {} mm^2 and E = {} MPa. Tension is positive.",
        format_general(CROSS_SECTION_AREA, 6),
        format_general(YOUNGS_MODULUS, 6)
    );
    let mut cases = Vec::new();
    for data in truss_cases() {
        let model = TrussModel::new(
            data.node_positions.clone(),
            data.connectivity.clone(),
            CROSS_SECTION_AREA,
            YOUNGS_MODULUS,
            data.node_forces.clone(),
            prescribed_displacements_from_mask(data.fixed.view()),
        )?;
        let result = analyze_truss(&model, None)?;
        let geometric_strain = truss_strain(
            data.node_positions.view(),
            result.displacements.view(),
            data.connectivity.view(),
        )?;
        let stress = truss_stress(result.axial_force.view(), CROSS_SECTION_AREA)?;
        let case = SolvedCase {
            data,
            result,
            geometric_strain,
            stress,
        };
        print_case(&out, &case);
        if case.data.name == "two-bar-planar" {
            print_hand_check(&out, &case);
        }
        if case.data.name == "twelve-bar-spatial" {
            say!(
                out,
                "The sixth bar (nodes 2 and 4, zero-based) comes from an unverified model sketch. Bars without axial force still show a small geometric strain, because their ends move across the bar; their constitutive strain is zero."
            );
        }
        cases.push(case);
    }
    say!(
        out,
        "The deformation panels magnify the displacements {} times. The scale changes no computed result.",
        format_general(deformation_scale, 6)
    );
    check_cases(&cases)?;

    if out.folder().is_some() {
        for case in &cases {
            out.write_svg(
                &format!("{}.svg", case.data.name),
                &case_svg(case, deformation_scale)?,
            )?;
        }
    }
    out.finish()
}

/// The response panels need room for color keys beside the truss.
const CASE_PANEL_SIZE: [u32; 2] = [475, 290];

/// Spatial panels need room for the color key and three labeled axes. A narrower panel
/// foreshortens the depth axis of the twelve-bar case below the tick threshold.
const SPATIAL_CASE_PANEL_SIZE: [u32; 2] = [550, 427];

/// Draw the deformation, geometric-strain, and stress panels of one case below the case title, with a key cell.
///
/// Inputs: one solved case and the display magnification of the deformation panel.
/// Output: one SVG grid of four cells in two rows of two. Panel (a), `truss_structure_svg`, draws the undeformed
/// truss as the dotted grey reference and the magnified deformed truss as the solid dark grey result, with the support
/// triangles (filled: pinned, white: roller) and the load arrows. The reference is dotted, not dashed, because
/// dashes can mean compression in response panels. Panels (b) and (c), `truss_diagnostic_svg`, draw the undeformed
/// truss colored by the geometric strain and by the stress; a signed response uses the diverging map, and
/// compression bars are hollow. Open circles mark the zero-force bars in the stress panel. The geometric strain is
/// shown in units of 10^-6 (microstrain), so its key needs no separate power of ten. The three panels share explicit
/// limits (planar axes limits, or spatial scene limits), so the three drawings have one scale. The fourth cell is
/// the shared key (`legend_only`), in rows of two. Every bar has the same area, so no area widths are given. Spatial
/// cases use the orthographic views of the DesignOptPy example (at the default azimuth, two
/// compressed bars of the twelve-bar truss share one projected path), with the axis
/// names `x (mm)`, `y (mm)`, and `z (mm)`, and the z axis at the left. The three spatial panels draw thinner bars (2.8 pixels), so the small scenes keep the dotted reference apart from the deformed truss and the zero-force
/// circles clear of the bars.
/// Errors: the input errors of the three figure functions and of `svg_grid_with_title`.
fn case_svg(case: &SolvedCase, deformation_scale: f64) -> Result<SvgPlot> {
    let data = &case.data;
    let connectivity: Vec<[usize; 2]> = data
        .connectivity
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1]])
        .collect();
    let spatial = data.node_positions.ncols() == 3;
    let show_node_numbers = data.name == "twelve-bar-spatial";
    let (azimuth, elevation) = if show_node_numbers {
        (-74.0, 32.0)
    } else if data.name == "six-bar-spatial" {
        (-53.0, 25.0)
    } else {
        (-75.0, 30.0)
    };
    let camera = spatial.then(|| Camera3d {
        azimuth,
        elevation,
        axis_labels: ["x (mm)".into(), "y (mm)".into(), "z (mm)".into()],
        // The z axis at the left, as in the DesignOptPy example, keeps the right side free for
        // the color key.
        z_axis_left: true,
        ..Camera3d::default()
    });
    // The three panels and the key fill a 2 x 2 grid below the case title; one row of three would be about 3.7:1.
    // The panel height makes the whole figure, title band included, the nearest figure shape (`nearest_shape_height`). A truss
    // drawing is drawn to scale inside its panel.
    let title_size = FigureOptions::default().title_font_size;
    let band = (title_size + 16.0).ceil();
    let panel_size = if spatial {
        SPATIAL_CASE_PANEL_SIZE
    } else {
        CASE_PANEL_SIZE
    };
    let natural = band + 2.0 * f64::from(panel_size[1]);
    let figure_height = f64::from(nearest_shape_height(2 * panel_size[0], natural));
    let panel_height = ((figure_height - band) / 2.0).round() as u32;
    // The title of a panel is a panel title: it takes the axis-label size, below the grid title.
    let panel_figure = |title: &str| FigureOptions {
        title: title.into(),
        width: panel_size[0],
        height: panel_height,
        title_font_size: FigureOptions::default().label_font_size,
        ..Default::default()
    };
    // One scale for the three drawings: the panels share the extent of the deformation panel, which holds the
    // undeformed and deformed nodes and the load arrows. A longer load arrow leaves a visible shaft
    // after projection. The limits hold the
    // arrows. Both possible arrow ends count, so an arrow fits whether it pushes or pulls.
    // Margins keep the ground hatching clear of the axes.
    let positions = &data.node_positions;
    let dimension = positions.ncols();
    let deformed = positions + &(deformation_scale * &case.result.displacements);
    let span = |j: usize| {
        let column = positions.column(j);
        column.fold(f64::NEG_INFINITY, |m, &v| m.max(v))
            - column.fold(f64::INFINITY, |m, &v| m.min(v))
    };
    let largest_span = (0..dimension).map(span).fold(0.0_f64, f64::max);
    let load_length = if spatial { 0.34 } else { 0.20 } * largest_span;
    let force_norm = |node: usize| {
        (0..dimension)
            .map(|j| data.node_forces[[node, j]].powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let largest_force = (0..positions.nrows())
        .map(force_norm)
        .fold(0.0_f64, f64::max);
    let arrow = if largest_force > 0.0 {
        load_length / largest_force
    } else {
        0.0
    };
    let mut points: Vec<Vec<f64>> = Vec::new();
    for node in 0..positions.nrows() {
        let p: Vec<f64> = (0..dimension).map(|j| positions[[node, j]]).collect();
        points.push((0..dimension).map(|j| deformed[[node, j]]).collect());
        points.push(
            (0..dimension)
                .map(|j| p[j] - arrow * data.node_forces[[node, j]])
                .collect(),
        );
        points.push(
            (0..dimension)
                .map(|j| p[j] + arrow * data.node_forces[[node, j]])
                .collect(),
        );
        points.push(p);
    }
    let bounds = |j: usize| {
        let low = points.iter().fold(f64::INFINITY, |m, p| m.min(p[j]));
        let high = points.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p[j]));
        (low, high)
    };
    let (x_limits, y_limits, scene_limits) = if spatial {
        (
            None,
            None,
            Some(std::array::from_fn(|j| {
                let (low, high) = bounds(j);
                [low - 0.12 * largest_span, high + 0.03 * largest_span]
            })),
        )
    } else {
        let ((x0, x1), (y0, y1)) = (bounds(0), bounds(1));
        let margin = 0.12 * (x1 - x0).max(y1 - y0);
        (
            Some((x0 - margin, x1 + margin)),
            Some((y0 - margin, y1 + margin)),
            None,
        )
    };
    let panel_axes = AxesOptions {
        x_label: "x (mm)".into(),
        y_label: "y (mm)".into(),
        x_limits,
        y_limits,
        ..Default::default()
    };
    let prescribed = prescribed_displacements_from_mask(data.fixed.view());
    let structure = TrussStructureData {
        node_forces: Some(data.node_forces.view()),
        prescribed_displacements: Some(prescribed.view()),
        initial_displacements: Some(case.result.displacements.view()),
        ..TrussStructureData::new(data.node_positions.view(), &connectivity)
    };
    // The deformed truss is the dark grey result at the width of the response bars; the reference is dotted.
    let structure_style = TrussStructureOptions {
        initial_options: TrussDeformationOptions {
            show_node_numbers,
            deformation_scale,
            maximum_linewidth: 2.8,
            ..Default::default()
        },
        show_wall: false,
        show_supports: true,
        show_loads: true,
        load_length: Some(load_length),
        show_axes: true,
        camera: camera.clone(),
        scene_limits,
        ..Default::default()
    };
    // Each panel keeps the room of the widest response key, so the three drawings take one
    // offset in their cells and the scenes of a grid column line up.
    let microstrain = &case.geometric_strain * 1e6;
    let extremes = |values: &Array1<f64>| {
        (
            values.fold(f64::INFINITY, |m, &v| m.min(v)),
            values.fold(f64::NEG_INFINITY, |m, &v| m.max(v)),
        )
    };
    let strain_key = (
        extremes(&microstrain),
        "geometric strain (10^-6)".to_owned(),
    );
    let stress_key = (extremes(&case.stress), "stress (MPa)".to_owned());
    let room = |keys: &[&((f64, f64), String)]| -> Vec<((f64, f64), String)> {
        keys.iter().map(|&key| key.clone()).collect()
    };
    let deformation = truss_structure_svg(
        &structure,
        &TrussStructureOptions {
            key_room: room(&[&strain_key, &stress_key]),
            ..structure_style.clone()
        },
        &panel_figure("Deformation"),
        &panel_axes,
    )?;
    // The key cell: the entries of the deformation panel, then the line styles of the response panels. The sign
    // colors are the two ends of the diverging map.
    let mut extra_legend = vec![
        (
            "tension".to_string(),
            diverging_color(1.0),
            TrussKeySymbol::Line(LinePattern::Solid),
        ),
        (
            "compression".to_string(),
            diverging_color(0.0),
            TrussKeySymbol::HollowLine,
        ),
    ];
    // The zero-force entry appears only when a bar carries no force, with the open circle of the stress panel
    // (the tolerance of `TrussPlotOptions::mark_zero` decides, as in that panel).
    let largest_stress = case.stress.fold(0.0_f64, |m, s| m.max(s.abs()));
    if case.stress.iter().any(|s| s.abs() <= 1e-6 * largest_stress) {
        extra_legend.push((
            "near-zero strain or stress".to_string(),
            diverging_color(0.5),
            TrussKeySymbol::Line(LinePattern::Solid),
        ));
        extra_legend.push((
            "zero force (bar midpoint)".to_string(),
            NEUTRAL_COLOR,
            TrussKeySymbol::Ring,
        ));
    }
    let key = truss_structure_svg(
        &structure,
        &TrussStructureOptions {
            legend_only: true,
            extra_legend,
            ..structure_style.clone()
        },
        &panel_figure(""),
        &panel_axes,
    )?;
    // The shared key names the line styles, so the panels draw no sign keys of their own.
    let response = |values: &Array1<f64>,
                    label: &str,
                    title: &str,
                    mark_zero: bool,
                    key_room: Vec<((f64, f64), String)>| {
        truss_diagnostic_svg(
            &TrussData {
                node_positions: data.node_positions.view(),
                connectivity: &connectivity,
                cross_section_areas: None,
                element_response: Some(
                    values
                        .as_slice()
                        .expect("truss responses are contiguous arrays"),
                ),
                node_displacements: None,
            },
            &TrussPlotOptions {
                show_node_numbers,
                response_label: label.into(),
                // The width of the deformed truss, so the three drawings match.
                maximum_linewidth: 2.8,
                camera: camera.clone(),
                scene_limits,
                mark_zero,
                sign_key: false,
                key_room,
                ..Default::default()
            },
            &panel_figure(title),
            &panel_axes,
        )
    };
    let strain = response(
        &microstrain,
        "geometric strain (10^-6)",
        "Geometric strain",
        false,
        room(&[&stress_key]),
    )?;
    // Open circles mark the zero-force bars: a small stress is also grey on the diverging map.
    let stress = response(
        &case.stress,
        "stress (MPa)",
        "Stress",
        true,
        room(&[&strain_key]),
    )?;
    svg_grid_with_title(
        &[deformation, strain, stress, key],
        2,
        data.title,
        title_size,
    )
}
