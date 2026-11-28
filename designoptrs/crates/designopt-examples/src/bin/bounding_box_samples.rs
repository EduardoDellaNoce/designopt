//! Fit strict and relaxed bounding boxes to labeled samples and mark the boundary samples.
//! From `designoptrs`: `cargo run -p designopt-examples --bin bounding_box_samples`.
//! A plain run saves `Console Output.txt` and `bounding_boxes.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Options: `--seed N` (default 4) seeds the one `ChaCha8Rng` of the run; `--number-included N` (default 200) and
//! `--number-excluded N` (default 100) are the sample counts. Each count is an integer of at least 1, and their
//! sum is at least 3: the Mahalanobis distance of the boundary selection estimates one covariance matrix from all
//! samples, and two samples in two coordinates give a covariance of rank one at most, which is singular and has no
//! inverse. `--help` lists the options. Native seeds do not reproduce the NumPy draws of DesignOptPy, so the
//! counts differ from the DesignOptPy run.
//!
//! Problem: a set of samples carries the label true (included) or false (excluded). The lesson finds the
//! smallest axis-aligned box that holds every included sample, widens it toward the nearest excluded samples,
//! and marks the samples that define the box faces and the samples that lie next to the other label. The
//! included samples are uniform in `[-1, 1]^2` and the excluded samples uniform in `[-2, 2]^2`, drawn in this
//! order. The excluded samples can lie inside the included square, so the labels overlap there. The candidate
//! region of the shape-definition samples is fitted in the design space `[-2, 2]^2`.
//!
//! The run prints the sample counts, the bounds of the strict and the relaxed box, the count of excluded samples
//! inside the strict box, and the counts of boundary and shape-definition samples. The figure shows the labeled
//! samples, both boxes, the boundary samples, and the shape-definition samples. Its category markers follow the
//! library rule (category `i` uses shape `i mod 4`; red is a cross), so the boundary and shape-definition markers
//! are a diamond and a triangle.
//!
//! Theory: the coordinate minima and maxima of the included samples give the unique smallest axis-aligned box
//! that contains them (the strict box). The strict box can also contain excluded samples. The relaxed box moves
//! each face outward to the nearest excluded sample whose other coordinates lie inside the strict box (a
//! projected excluded sample); without such a sample, the face moves to the overall sample extremum of that
//! coordinate. Projected expansion uses observed nearby samples, not a certified boundary. The shape-definition
//! samples of a bounding-box candidate region are, for each face, the nearest samples on each side of the face
//! among the samples whose other coordinates lie in the box. The boundary samples are the union, over the
//! Euclidean, standardized Euclidean, city-block, Chebyshev, and Mahalanobis distances, of each sample's nearest
//! sample of the other label. Different distances emphasize different coordinate relationships, so their union
//! broadens the observed boundary estimate. Neither box certifies the labels in its interior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::str::FromStr;

use designopt_core::{
    BoundarySelectionOptions, DesignBox, DesignOptError, Result, boundary_samples, bounding_boxes,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{
    BAD_COLOR, BLUE, CYAN, FigureColumn, FigureShape, GOOD_COLOR, NEUTRAL_COLOR, PURPLE,
    darker_color, is_light_color,
};
use designopt_plotting::{BoxOverlay, ColorCategory, PlotOptions, scatter_svg_colored_with_boxes};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use ndarray::{Array1, Array2, Axis, array, concatenate};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Lesson options of this binary.
struct LessonOptions {
    /// Seed of the one generator of the run. Default 4.
    seed: u64,
    /// Number of included samples, uniform in `[-1, 1]^2`; at least 1. Default 200.
    number_included: usize,
    /// Number of excluded samples, uniform in `[-2, 2]^2`; at least 1. Default 100.
    number_excluded: usize,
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
/// `--seed N` takes any `u64`. `--number-included N` and `--number-excluded N` take integers of at least 1 whose
/// sum is at least 3. `--help` prints the options and returns `None`. The checks run here, before
/// `RunOptions::start`, so invalid input creates no run folder.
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
        seed: 4,
        number_included: 200,
        number_excluded: 100,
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
                    "Fit strict and relaxed bounding boxes to labeled samples.\n\n\
                     --seed N              Seed of the ChaCha8Rng generator (default 4)\n\
                     --number-included N   Included samples in [-1, 1]^2, at least 1 (default 200)\n\
                     --number-excluded N   Excluded samples in [-2, 2]^2, at least 1 (default 100)\n\
                     \x20                     The two counts sum to at least 3: the Mahalanobis boundary\n\
                     \x20                     distance needs a nonsingular covariance of the two coordinates.\n\
                     --no-show             Save the run folder, but do not open the figure index\n\
                     --no-save             Write no file\n\
                     --output DIRECTORY    Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--seed" => lesson.seed = value_of(&flag, &mut inputs)?,
            "--number-included" => lesson.number_included = value_of(&flag, &mut inputs)?,
            "--number-excluded" => lesson.number_excluded = value_of(&flag, &mut inputs)?,
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --seed, --number-included, and --number-excluded, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    if lesson.number_included < 1 || lesson.number_excluded < 1 {
        return Err(DesignOptError::InvalidInput(
            "--number-included and --number-excluded must be integers of at least 1".into(),
        ));
    }
    if lesson
        .number_included
        .saturating_add(lesson.number_excluded)
        < 3
    {
        return Err(DesignOptError::InvalidInput(
            "number_included + number_excluded must be at least 3, because the Mahalanobis boundary distance needs a nonsingular covariance of the two coordinates".into(),
        ));
    }
    Ok(Some((run, lesson)))
}

/// Return `rows` uniform samples in `[low, high]^2` as `low + (high - low) * U`, with one draw per coordinate,
/// row by row, from `rng`.
fn uniform_rows(rows: usize, low: f64, high: f64, rng: &mut ChaCha8Rng) -> Array2<f64> {
    Array2::from_shape_fn((rows, 2), |_| low + (high - low) * rng.random::<f64>())
}

/// Draw labeled samples, fit both bounding boxes, mark boundary samples, and draw them.
///
/// Reference result: the strict box holds every included sample, and the relaxed box holds the strict box. The
/// counts depend on the random draws (DesignOptPy with its default seed: 94 boundary samples, 8 shape-definition
/// samples, and 21 excluded samples inside the strict box). The run returns an error when the strict box misses
/// an included sample, the relaxed box misses the strict box, or no shape-definition row exists.
/// Limits: samples that lie almost on one line can fail the conditioning test of the boundary selection.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, lesson)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    // Uniform draws lower + (upper - lower) * U, the included rows first.
    let mut rng = ChaCha8Rng::seed_from_u64(lesson.seed);
    let included = uniform_rows(lesson.number_included, -1.0, 1.0, &mut rng);
    let excluded = uniform_rows(lesson.number_excluded, -2.0, 2.0, &mut rng);
    let samples = concatenate(Axis(0), &[included.view(), excluded.view()])?;
    let labels: Array1<bool> = (0..samples.nrows())
        .map(|row| row < lesson.number_included)
        .collect();
    say!(
        out,
        "Samples: {} included (label true), {} excluded (label false)",
        lesson.number_included,
        lesson.number_excluded
    );
    let (strict_box, relaxed_box) = bounding_boxes(samples.view(), Some(labels.view()))?;
    say!(
        out,
        "Strict box:  lower {}, upper {}",
        strict_box.lower(),
        strict_box.upper()
    );
    say!(
        out,
        "Relaxed box: lower {}, upper {}",
        relaxed_box.lower(),
        relaxed_box.upper()
    );
    let excluded_inside = strict_box
        .contains(excluded.view())?
        .iter()
        .filter(|inside| **inside)
        .count();
    say!(
        out,
        "Excluded samples inside the strict box: {excluded_inside} (a strict box can contain excluded samples)"
    );
    let design_space = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let region = BoundingBoxRegion::fit(design_space, samples.view(), labels.view())?;
    // A fitted region always holds its definition, and the fit marks the face-support rows.
    let is_shape = region
        .definition()
        .ok_or("a fitted bounding-box region holds its definition")?
        .is_shape()
        .clone();
    let is_boundary = boundary_samples(
        samples.view(),
        labels.view(),
        &BoundarySelectionOptions::default(),
    )?
    .selected;
    let count = |mask: &Array1<bool>| mask.iter().filter(|value| **value).count();
    say!(
        out,
        "Boundary samples: {}; shape-definition samples: {}",
        count(&is_boundary),
        count(&is_shape)
    );

    // Self-check of the structural claims.
    let strict_holds_included = strict_box.contains(included.view())?.iter().all(|row| *row);
    let strict_corners = array![
        [strict_box.lower()[0], strict_box.lower()[1]],
        [strict_box.upper()[0], strict_box.upper()[1]]
    ];
    let relaxed_holds_strict = relaxed_box
        .contains(strict_corners.view())?
        .iter()
        .all(|row| *row);
    if !strict_holds_included || !relaxed_holds_strict || count(&is_shape) == 0 {
        return Err(
            "the strict box must hold every included sample, the relaxed box must hold the strict box, and at least one shape-definition row must exist"
                .into(),
        );
    }

    if out.folder().is_some() {
        let plot = boxes_svg(
            samples.view(),
            &labels,
            &is_boundary,
            &is_shape,
            [&strict_box, &relaxed_box],
        )?;
        out.write_svg("bounding_boxes.svg", &plot)?;
    }
    out.finish()?;
    Ok(())
}

/// Draw the labeled samples, both boxes, and the two kinds of marked samples.
///
/// Inputs: the two-column `samples`, their `labels`, the boundary and shape-definition masks, and the strict and
/// relaxed boxes. Output: the SVG figure. The stacked rows are, in this order, the included rows (green circles),
/// the excluded rows (red crosses), a copy of the boundary rows (grey diamonds), and a copy of the
/// shape-definition rows (purple triangles). The copies draw the two markings over the label markers, as the
/// DesignOptPy layers do. The legend adds each count. The strict box is a solid blue outline and the relaxed box a
/// dashed cyan outline; a light outline color gets a darker shade (factor 0.7), as in DesignOptPy, so that it
/// stays visible on white.
/// Errors: the input errors of `scatter_svg_colored_with_boxes`.
fn boxes_svg(
    samples: ndarray::ArrayView2<'_, f64>,
    labels: &Array1<bool>,
    is_boundary: &Array1<bool>,
    is_shape: &Array1<bool>,
    boxes: [&DesignBox; 2],
) -> Result<designopt_plotting::SvgPlot> {
    let layers = [
        (labels.mapv(|label| label), GOOD_COLOR),
        (labels.mapv(|label| !label), BAD_COLOR),
        (is_boundary.clone(), NEUTRAL_COLOR),
        (is_shape.clone(), PURPLE),
    ];
    let mut rows = Vec::new();
    let mut colors = Vec::new();
    for (mask, color) in &layers {
        for (row, selected) in samples.rows().into_iter().zip(mask) {
            if *selected {
                rows.extend([row[0], row[1]]);
                colors.push(*color);
            }
        }
    }
    let points = Array2::from_shape_vec((colors.len(), 2), rows)
        .expect("each stacked row has two coordinates and one color");
    let categories = [
        (GOOD_COLOR, "included (label true)"),
        (BAD_COLOR, "excluded (label false)"),
        (NEUTRAL_COLOR, "boundary samples"),
        (PURPLE, "shape-definition samples"),
    ]
    .map(|(color, label)| ColorCategory {
        color,
        label: label.into(),
    });
    let outline = |color: [u8; 3]| {
        if is_light_color(color) {
            darker_color(color, 0.7)
        } else {
            color
        }
    };
    let overlays = [
        (boxes[0], BLUE, "strict box", false),
        (boxes[1], CYAN, "relaxed box", true),
    ]
    .map(|(bounds, color, label, dashed)| BoxOverlay {
        lower: [bounds.lower()[0], bounds.lower()[1]],
        upper: [bounds.upper()[0], bounds.upper()[1]],
        color: outline(color),
        label: label.into(),
        dashed,
    });
    scatter_svg_colored_with_boxes(
        points.view(),
        &colors,
        &categories,
        &overlays,
        &PlotOptions {
            title: "Strict and relaxed bounding boxes".into(),
            x_label: "x1".into(),
            y_label: "x2".into(),
            equal_aspect: Some(true),
            ..PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
    )
}
