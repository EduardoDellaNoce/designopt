//! Classify Latin-hypercube samples against a rotated ellipse and a rotated ellipsoid.
//! From `designoptrs`: `cargo run -p designopt-examples --bin ellipse_classification`.
//! A plain run saves `Console Output.txt`, `ellipse_2d.svg`, and `ellipsoid_3d.svg` in a new run folder below
//! `RESULTS`, then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Options: `--seed N` (default 18) seeds the one `ChaCha8Rng` of the run; `--number-samples N` (default 1000,
//! at least 1) is the number of samples in each box. `--help` lists the options.
//!
//! Problem: decide which samples of a design box lie inside a rotated ellipse (two dimensions) and inside a
//! rotated ellipsoid (three dimensions). The lesson compares the sampled inside fraction with the exact ratio of
//! the shape measure to the box measure. The ellipse has the center `[2, 1]`, the semi-axes `[4, 3]`, and the
//! counterclockwise rotation 0.5 rad; its box is `[-3, 7] x [-3, 5]`. The ellipsoid has the center `[2, 1, 3]`,
//! the semi-axes `[4, 3, 5]`, and the angles `[0.5, -0.1, 0.2]` rad about the x, y, and z axes, applied as
//! `Rz * Ry * Rx`; its box is `[-3, 7] x [-3, 5] x [-3, 9]`. Both shapes lie completely inside their boxes.
//! The generator draws the two-dimensional samples first and the three-dimensional samples second.
//!
//! The run prints for each shape the inside count, the sampled inside fraction, and the expected fraction with
//! its formula. The figures show the shape boundaries with the inside samples (green) and the outside samples
//! (red; squares in the ellipse figure, crosses in the ellipsoid figure).
//!
//! Theory: subtract the center from a sample, rotate the difference into the local axes of the shape, divide
//! each local coordinate by its semi-axis, and sum the squares. This sum is the normalized squared radius. It
//! equals one on the boundary, so a sample with a value of at most one is inside or on the boundary. Because
//! each shape lies inside its box, the expected inside fraction of uniform samples is the area or volume ratio:
//! `pi * 4 * 3 / 80` for the ellipse and `(4/3) * pi * 4 * 3 * 5 / 960` for the ellipsoid. A Latin hypercube
//! puts one sample in each of `number_samples` equal intervals of every coordinate (a stratum), so its fraction
//! estimates the ratio with stratified samples. Finite samples illustrate the boundary equation; they do not
//! certify the boundary or the coverage of the shape.
//!
//! The ellipsoid surface is nearly transparent (opacity 0.08), so the inside samples stay visible through it.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::str::FromStr;

use designopt_core::{
    DesignBox, DesignOptError, Result, ellipse_2d, ellipsoid_3d, sample_latin_hypercube,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{BAD_COLOR, FigureColumn, FigureShape, GOOD_COLOR, item_color};
use designopt_plotting::{
    AxesOptions, Camera3d, CoordinateOrder, FieldLimits, FigureOptions, Point3d, PointRole,
    SceneLegendEntry, SceneMarker, SceneSymbol, Series2d, SeriesStyle, diagnostic_svg,
    ellipsoid_scene, scene3d_svg,
};
use ndarray::{Array1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Lesson options of this binary.
struct LessonOptions {
    /// Seed of the one generator of the run. Default 18.
    seed: u64,
    /// Number of Latin-hypercube samples in each box; at least 1. Default 1000.
    number_samples: usize,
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
/// `--seed N` takes any `u64`; `--number-samples N` takes an integer of at least 1. `--help` prints the
/// options and returns `None`. The checks run here, so invalid input creates no run folder.
/// Output: the run options, which have not created a folder yet, and the lesson options.
/// Errors: an input error for an unknown option, a missing value, or a value outside its domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, LessonOptions)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut lesson = LessonOptions {
        seed: 18,
        number_samples: 1000,
    };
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
                    "Classify samples against a rotated ellipse and ellipsoid.\n\n\
                     --seed N             Seed of the ChaCha8Rng generator (default 18)\n\
                     --number-samples N   Latin-hypercube samples in each box, at least 1 (default 1000)\n\
                     --no-show            Save the run folder, but do not open the figure index\n\
                     --no-save            Write no file\n\
                     --output DIRECTORY   Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--seed" => lesson.seed = value_of(&flag, &mut inputs)?,
            "--number-samples" => lesson.number_samples = value_of(&flag, &mut inputs)?,
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --seed and --number-samples, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    if lesson.number_samples < 1 {
        return Err(DesignOptError::InvalidInput(
            "--number-samples must be an integer of at least 1".into(),
        ));
    }
    Ok(Some((run, lesson)))
}

/// Print the inside count, the sampled inside fraction, and the expected fraction `expected` with its `formula`.
fn print_fraction(out: &RunOutput, name: &str, inside: &[bool], expected: f64, formula: &str) {
    let count = inside.iter().filter(|label| **label).count();
    say!(
        out,
        "{name}: {count} of {} samples inside, sampled fraction {:.3}, expected {expected:.7} = {formula}",
        inside.len(),
        count as f64 / inside.len() as f64
    );
}

/// Sample both boxes, classify the samples, print the fractions, and draw both shapes.
///
/// Reference result: the expected inside fractions are `pi * 12 / 80 = 0.4712389` (ellipse) and
/// `(4/3) * pi * 60 / 960 = 0.2617994` (ellipsoid).
/// The sampled fractions are random, so the run checks only structural claims: every sample lies in its box and
/// every normalized squared radius is finite and nonnegative. It returns an error when a check fails.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, lesson)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let box_2d = DesignBox::new(array![-3.0, -3.0], array![7.0, 5.0])?;
    let box_3d = DesignBox::new(array![-3.0, -3.0, -3.0], array![7.0, 5.0, 9.0])?;
    let ellipse = ellipse_2d(array![2.0, 1.0], array![4.0, 3.0], 0.5)?;
    let ellipsoid = ellipsoid_3d(array![2.0, 1.0, 3.0], array![4.0, 3.0, 5.0], 0.5, -0.1, 0.2)?;

    // One generator, in a fixed order: the two-dimensional samples first.
    let mut rng = ChaCha8Rng::seed_from_u64(lesson.seed);
    let samples_2d = sample_latin_hypercube(&box_2d, lesson.number_samples, &mut rng)?;
    let samples_3d = sample_latin_hypercube(&box_3d, lesson.number_samples, &mut rng)?;
    let radius_2d = ellipse.normalized_radius_squared(samples_2d.view())?;
    let radius_3d = ellipsoid.normalized_radius_squared(samples_3d.view())?;
    // A sample with a normalized squared radius of at most one is inside or on the boundary.
    let inside_2d: Vec<bool> = radius_2d.iter().map(|radius| *radius <= 1.0).collect();
    let inside_3d: Vec<bool> = radius_3d.iter().map(|radius| *radius <= 1.0).collect();
    // Each shape lies inside its box, so the expected fraction is the measure ratio.
    let expected_2d = std::f64::consts::PI * 4.0 * 3.0 / 80.0;
    let expected_3d = (4.0 / 3.0) * std::f64::consts::PI * 4.0 * 3.0 * 5.0 / 960.0;
    print_fraction(
        &out,
        "Ellipse",
        &inside_2d,
        expected_2d,
        "pi * 4 * 3 / 80 (ellipse area / box area)",
    );
    print_fraction(
        &out,
        "Ellipsoid",
        &inside_3d,
        expected_3d,
        "(4/3) * pi * 4 * 3 * 5 / 960 (ellipsoid volume / box volume)",
    );
    say!(
        out,
        "The sampled fraction estimates the measure ratio; it does not certify the boundary."
    );

    // Structural self-check: the sampler stays in its box, and the radii have their domain.
    let in_boxes = box_2d.contains(samples_2d.view())?.iter().all(|row| *row)
        && box_3d.contains(samples_3d.view())?.iter().all(|row| *row);
    let radii_valid = radius_2d
        .iter()
        .chain(radius_3d.iter())
        .all(|radius| radius.is_finite() && *radius >= 0.0);
    if !in_boxes || !radii_valid {
        return Err(DesignOptError::Numerical(
            "a sample lies outside its box or has an invalid normalized squared radius".into(),
        ));
    }

    if out.folder().is_some() {
        out.write_svg(
            "ellipse_2d.svg",
            &ellipse_svg(&ellipse, &box_2d, samples_2d.view(), &inside_2d)?,
        )?;
        out.write_svg(
            "ellipsoid_3d.svg",
            &ellipsoid_svg(&ellipsoid, samples_3d.view(), &inside_3d)?,
        )?;
    }
    out.finish()
}

/// Split the sample rows by their labels.
///
/// Inputs: `samples` with at least `N` columns and one label per row. Output: the inside rows and the outside
/// rows, in row order, as records of their first `N` coordinates.
fn split_rows<const N: usize>(
    samples: ArrayView2<'_, f64>,
    inside: &[bool],
) -> (Vec<[f64; N]>, Vec<[f64; N]>) {
    let mut inner = Vec::new();
    let mut outer = Vec::new();
    for (row, label) in samples.rows().into_iter().zip(inside) {
        let point = std::array::from_fn(|k| row[k]);
        if *label {
            inner.push(point);
        } else {
            outer.push(point);
        }
    }
    (inner, outer)
}

/// Draw the ellipse boundary and the classified two-dimensional samples.
///
/// Inputs: the ellipse, its design box (the axis limits), the samples (two columns), and their labels.
/// Output: the SVG figure. Inside samples come first (green circles) and outside samples second (red squares),
/// the marker rule of `diagnostic_svg`. The boundary is one closed line of 200 points
/// `center + R * [a1 cos(t), a2 sin(t)]` with `t = 2 pi k / 200`, and the first point repeated at the end.
/// Errors: the input errors of `diagnostic_svg`.
fn ellipse_svg(
    ellipse: &designopt_core::Ellipsoid,
    bounds: &DesignBox,
    samples: ArrayView2<'_, f64>,
    inside: &[bool],
) -> Result<designopt_plotting::SvgPlot> {
    let (inner, outer) = split_rows::<2>(samples, inside);
    let (center, axes, rotation) = (ellipse.center(), ellipse.semi_axes(), ellipse.rotation());
    let mut boundary: Vec<[f64; 2]> = (0..200)
        .map(|k| {
            let t = std::f64::consts::TAU * k as f64 / 200.0;
            let local = [axes[0] * t.cos(), axes[1] * t.sin()];
            std::array::from_fn(|i| {
                center[i] + rotation[[i, 0]] * local[0] + rotation[[i, 1]] * local[1]
            })
        })
        .collect();
    boundary.push(boundary[0]);
    let series = [
        Series2d {
            label: format!("inside ({})", inner.len()),
            points: inner,
            color: GOOD_COLOR,
            style: SeriesStyle::Scatter,
            dashed: false,
        },
        Series2d {
            label: format!("outside ({})", outer.len()),
            points: outer,
            color: BAD_COLOR,
            style: SeriesStyle::Scatter,
            dashed: false,
        },
        Series2d {
            label: "ellipse boundary".into(),
            points: boundary,
            color: item_color(0),
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        },
    ];
    diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: "Rotated ellipse: normalized squared radius ≤ 1 inside".into(),
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
        &AxesOptions {
            x_label: "x1".into(),
            y_label: "x2".into(),
            x_limits: Some((bounds.lower()[0], bounds.upper()[0])),
            y_limits: Some((bounds.lower()[1], bounds.upper()[1])),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        },
    )
}

/// Draw the ellipsoid surface and the classified three-dimensional samples.
///
/// Inputs: the ellipsoid, the samples (three columns), and their labels.
/// Output: the SVG scene. The surface is `ellipsoid_scene` with 24 latitude and 48 longitude subdivisions, where
/// the axis vector `i` is semi-axis `i` times column `i` of the rotation; every triangle has opacity 0.08. Each
/// sample is one point of radius 2 (a green disc inside, a red cross outside). The
/// legend names the two sample classes with their counts; the surface has no legend entry.
/// Errors: the input errors of `ellipsoid_scene` and `scene3d_svg`.
fn ellipsoid_svg(
    ellipsoid: &designopt_core::Ellipsoid,
    samples: ArrayView2<'_, f64>,
    inside: &[bool],
) -> Result<designopt_plotting::SvgPlot> {
    let (center, semi_axes, rotation): (&Array1<f64>, _, _) = (
        ellipsoid.center(),
        ellipsoid.semi_axes(),
        ellipsoid.rotation(),
    );
    let axes: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|k| semi_axes[i] * rotation[[k, i]]));
    let mut scene = ellipsoid_scene(
        std::array::from_fn(|k| center[k]),
        axes,
        24,
        48,
        &FieldLimits::default(),
    )?;
    for triangle in &mut scene.triangles {
        triangle.opacity = 0.08;
    }
    let (inner, outer) = split_rows::<3>(samples, inside);
    for (points, color) in [(&inner, GOOD_COLOR), (&outer, BAD_COLOR)] {
        scene.points.extend(points.iter().map(|position| Point3d {
            position: *position,
            color,
            radius: 2.0,
            opacity: 1.0,
            marker: if color == BAD_COLOR {
                SceneMarker::Cross
            } else {
                SceneMarker::Disc
            },
            role: PointRole::Design,
        }));
    }
    // `count` makes the renderer add the count of finite points of each color: "inside (n)".
    scene.legend = vec![
        SceneLegendEntry {
            label: "inside".into(),
            color: GOOD_COLOR,
            symbol: SceneSymbol::Point,
            count: true,
        },
        SceneLegendEntry {
            label: "outside".into(),
            color: BAD_COLOR,
            symbol: SceneSymbol::Point,
            count: true,
        },
    ];
    scene.title = "Rotated ellipsoid".into();
    scene3d_svg(
        &scene,
        &Camera3d {
            axis_labels: ["x1".into(), "x2".into(), "x3".into()],
            ..Camera3d::default()
        },
        &FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full),
        &AxesOptions::default(),
    )
}
