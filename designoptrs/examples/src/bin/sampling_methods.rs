//! Compare region samplers and extend Halton and Sobol sequences on the unit square.
//! From `designoptrs`: `cargo run -p designopt-examples --bin sampling_methods`.
//! A plain run saves `Console Output.txt`, `sampling_box.svg`, `sampling_outside_circle.svg`,
//! `sampling_corner.svg`, and `sampling_sequences.svg` in a run folder below `RESULTS`. It opens the figure index.
//! Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Options: `--seed N` (default 4) seeds the one `ChaCha8Rng` of the run; `--number-samples N` (default 64) is
//! the row count of each method and region, a positive perfect square, so that the full factorial grid has
//! `sqrt(N)` levels per coordinate; `--burn-in-steps N` (default 100, at least 0) is the discarded start of each
//! hit-and-run chain; `--thinning-steps A,B,C` (default `10,20,30`) gives three positive transition counts between
//! two returned chain rows, one per region in the order box, outside-circle, corner. `--help` lists the options.
//!
//! Problem: draw `number_samples` points from each of three two-dimensional regions with several sampling
//! methods and compare how the points cover the region. The three regions, in this order, are
//!
//! - `box`: the whole box `[-2, 1] x [-2, 3]`;
//! - `outside-circle`: the points of `[0, 6]^2` at a distance of at least 2 from `[3, 3]`;
//! - `corner`: the points of `[0, 6]^2` with `x1 >= 2` and `x2 >= 2`, but not both `x1 >= 2.1` and `x2 >= 2.1`,
//!   an L-shaped strip of width 0.1.
//!
//! One generator draws the random samples, region by region, in the order random, Latin hypercube, hit-and-run.
//! The full factorial grid needs no random draw and is made for the box only, because a grid cannot follow a
//! region criterion. Every sampler uses its library defaults for the other settings: rejection batches of
//! `number_samples` proposals, and a hit-and-run chain with max-distance thinning.
//!
//! The run prints for each region and method the row count and the smallest distance between two returned rows,
//! and the level count of the full factorial grid. Each region figure shows its samples and boundary.
//!
//! The sequence figure adds a second block of `number_samples` points without moving the first block.
//! Its headings give the range of counts over the displayed cells before and after the extension.
//! The first 64 Sobol points fill each cell of an eight-by-eight grid once. The next 64 fill each cell
//! once more. This balance depends on the grid and block size. Neither sequence draws random numbers here.
//!
//! Theory: full factorial levels give every combination of equally spaced coordinate values. A Latin hypercube
//! divides each coordinate into `number_samples` equal intervals (strata) and puts one value in each stratum
//! before rejection. Rejection sampling discards proposals outside the region, so a constrained Latin batch can
//! lose the global stratification. Hit-and-run is a Markov chain: each next point depends on the current one, so
//! neighboring samples can stay dependent. Burn-in discards the first transitions, and thinning keeps one state
//! per group of transitions. The default thinning keeps the state of each group that lies farthest from the rows
//! already returned (max-distance thinning), which spreads the returned rows. Neither proves uniform or
//! independent samples. The smallest distance between two rows is a simple coverage cue: a grid or a stratified
//! design keeps it larger than independent random rows do. A chain can return close neighbors, unless its
//! thinning spreads the rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::fmt::Write;
use std::str::FromStr;

use designopt_core::{
    BoxRegionCriterion, BoxRegionSamplingOptions, BoxSamplingMethod, DesignBox, DesignOptError,
    HitAndRunOptions, LatinHypercubeOptions, LowDiscrepancyOptions, Result, halton_sample,
    sample_box_region, sample_full_factorial, sample_hit_and_run, sobol_sample,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{
    FONT_FAMILY, FigureColumn, FigureShape, NEUTRAL_COLOR, item_color,
};
use designopt_plotting::{
    AxesOptions, CoordinateOrder, FigureOptions, Series2d, SeriesStyle, SvgPlot, diagnostic_svg,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Lesson options of this binary.
struct LessonOptions {
    /// Seed of the one generator of the run. Default 4.
    seed: u64,
    /// Rows per method and region; a positive perfect square. Default 64.
    number_samples: usize,
    /// Discarded initial transitions of each hit-and-run chain. Default 100.
    burn_in_steps: usize,
    /// Transitions between two returned hit-and-run rows, one positive count per region. Default `[10, 20, 30]`.
    thinning_steps: [usize; 3],
}

/// The criterion of one region: which rows of its bounds belong to it.
#[derive(Clone, Copy)]
enum RegionKind {
    /// The whole box.
    Box,
    /// The points at a distance of at least 2 from `[3, 3]`.
    OutsideCircle,
    /// The L-shaped strip `x1 >= 2` and `x2 >= 2`, but not both `x1 >= 2.1` and `x2 >= 2.1`.
    Corner,
}

impl RegionKind {
    /// Return whether one finite two-coordinate row belongs to the region (true means inside).
    fn accepts(self, row: ArrayView1<'_, f64>) -> bool {
        let (x1, x2) = (row[0], row[1]);
        match self {
            Self::Box => true,
            Self::OutsideCircle => (x1 - 3.0).hypot(x2 - 3.0) >= 2.0,
            Self::Corner => (x1 >= 2.0 && x2 >= 2.0) && !(x1 >= 2.1 && x2 >= 2.1),
        }
    }

    /// Return one label per row of `rows`: the region criterion in the batch form that the samplers call.
    fn labels(self, rows: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
        Ok(rows
            .rows()
            .into_iter()
            .map(|row| self.accepts(row))
            .collect())
    }
}

/// Samples of one region from each sampling method.
struct RegionSamples {
    /// Region name: `"box"`, `"outside-circle"`, or `"corner"`.
    name: &'static str,
    /// Bounds of the region.
    bounds: DesignBox,
    /// The criterion of the region.
    kind: RegionKind,
    /// The rows of each method, in the order random, Latin hypercube, hit-and-run, and full factorial
    /// (box only), with the printed method name.
    methods: Vec<(&'static str, Array2<f64>)>,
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
/// `--seed N` takes any `u64`; `--number-samples N` a positive perfect square; `--burn-in-steps N` any integer of
/// at least 0; `--thinning-steps A,B,C` exactly three integers of at least 1. `--help` prints the options and
/// returns `None`. The checks run here, so invalid input creates no run folder.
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
        number_samples: 64,
        burn_in_steps: 100,
        thinning_steps: [10, 20, 30],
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
                    "Compare region samplers and extend Halton and Sobol sequences.\n\n\
                     --seed N                Seed of the ChaCha8Rng generator (default 4)\n\
                     --number-samples N      Rows per method and region, a positive perfect square (default 64)\n\
                     --burn-in-steps N       Discarded initial transitions of each chain, at least 0 (default 100)\n\
                     --thinning-steps A,B,C  Transitions between returned chain rows for the box, outside-circle,\n\
                     \x20                       and corner regions, each at least 1 (default 10,20,30)\n\
                     --no-show               Save the run folder, but do not open the figure index\n\
                     --no-save               Write no file\n\
                     --output DIRECTORY      Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--seed" => lesson.seed = value_of(&flag, &mut inputs)?,
            "--number-samples" => lesson.number_samples = value_of(&flag, &mut inputs)?,
            "--burn-in-steps" => lesson.burn_in_steps = value_of(&flag, &mut inputs)?,
            "--thinning-steps" => {
                let text: String = value_of(&flag, &mut inputs)?;
                let steps = text
                    .split(',')
                    .map(|item| {
                        item.trim().parse::<usize>().ok().filter(|step| *step >= 1).ok_or_else(
                            || {
                                DesignOptError::InvalidInput(format!(
                                    "--thinning-steps must hold exactly three integers of at least 1, not {text:?}"
                                ))
                            },
                        )
                    })
                    .collect::<Result<Vec<usize>>>()?;
                lesson.thinning_steps = steps.try_into().map_err(|steps: Vec<usize>| {
                    DesignOptError::InvalidInput(format!(
                        "--thinning-steps must hold exactly three integers of at least 1; received {}",
                        steps.len()
                    ))
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --seed, --number-samples, --burn-in-steps, and --thinning-steps, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    let n = lesson.number_samples;
    if n < 1 || n.isqrt() * n.isqrt() != n {
        return Err(DesignOptError::InvalidInput(
            "number_samples must be a perfect square for the two-dimensional full factorial grid"
                .into(),
        ));
    }
    Ok(Some((run, lesson)))
}

/// Return the smallest Euclidean distance over all row pairs of `rows`, or `None` for fewer than two rows.
fn smallest_distance(rows: ArrayView2<'_, f64>) -> Option<f64> {
    let mut smallest: Option<f64> = None;
    for first in 0..rows.nrows() {
        for second in first + 1..rows.nrows() {
            let distance =
                (rows[[first, 0]] - rows[[second, 0]]).hypot(rows[[first, 1]] - rows[[second, 1]]);
            smallest = Some(smallest.map_or(distance, |best| best.min(distance)));
        }
    }
    smallest
}

/// Print the row count and the smallest distance between two rows of one method.
/// With fewer than two rows, the distance is unavailable.
fn print_cue(out: &RunOutput, method: &str, rows: ArrayView2<'_, f64>) {
    let smallest = smallest_distance(rows).map_or_else(
        || "unavailable".to_owned(),
        |distance| format!("{distance:.4}"),
    );
    say!(
        out,
        "  {method:16} {:4} rows, smallest distance between rows {smallest}",
        rows.nrows()
    );
}

/// Check the claims of one region: every method returned exactly `count` rows, every row lies in the bounds and
/// satisfies the region criterion, and the full factorial grid has `count` distinct rows.
/// Errors: a numerical error that names the region and the method. A hit-and-run chain whose initialization
/// failed returns no rows, so the count check turns that ordinary stop into an error exit.
fn check_region(region: &RegionSamples, count: usize) -> Result<()> {
    for (method, rows) in &region.methods {
        let inside = region.bounds.contains(rows.view())?;
        let valid = rows.nrows() == count
            && rows
                .rows()
                .into_iter()
                .zip(&inside)
                .all(|(row, in_bounds)| *in_bounds && region.kind.accepts(row));
        if !valid {
            return Err(DesignOptError::Numerical(format!(
                "{method} sampling of region {} returned {} of {count} rows, or a row outside the region",
                region.name,
                rows.nrows()
            )));
        }
        if *method == "full factorial" {
            let distinct = (0..rows.nrows()).all(|first| {
                (first + 1..rows.nrows()).all(|second| rows.row(first) != rows.row(second))
            });
            if !distinct {
                return Err(DesignOptError::Numerical(
                    "the full factorial grid repeats a row".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Sample the three regions with every method, print coverage cues, and draw the samples.
///
/// Reference result: every method returns `number_samples` rows inside its region, and the box grid has
/// `sqrt(number_samples)` levels per coordinate with both bounds included. The run returns an error when a check
/// of `check_region` fails, or when a rejection sampler reaches its batch limit. The row positions are random.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, lesson)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let n = lesson.number_samples;
    let regions = [
        (
            "box",
            DesignBox::new(array![-2.0, -2.0], array![1.0, 3.0])?,
            RegionKind::Box,
        ),
        (
            "outside-circle",
            DesignBox::new(array![0.0, 0.0], array![6.0, 6.0])?,
            RegionKind::OutsideCircle,
        ),
        (
            "corner",
            DesignBox::new(array![0.0, 0.0], array![6.0, 6.0])?,
            RegionKind::Corner,
        ),
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(lesson.seed);
    let mut results = Vec::new();
    for ((name, bounds, kind), thinning_steps) in regions.into_iter().zip(lesson.thinning_steps) {
        say!(out, "Region {name}:");
        let mut criterion = |rows: ArrayView2<'_, f64>| kind.labels(rows);
        // The box accepts every proposal, so its rejection samplers take no criterion.
        let rejection = |method: &BoxSamplingMethod, rng: &mut ChaCha8Rng| -> Result<Array2<f64>> {
            let mut box_criterion = |rows: ArrayView2<'_, f64>| kind.labels(rows);
            let criterion: Option<&mut BoxRegionCriterion<'_>> = match kind {
                RegionKind::Box => None,
                _ => Some(&mut box_criterion),
            };
            Ok(sample_box_region(
                &bounds,
                n,
                rng,
                criterion,
                method,
                &BoxRegionSamplingOptions::default(),
            )?
            .sampling
            .samples)
        };
        let mut methods = Vec::new();
        let random = rejection(&BoxSamplingMethod::Uniform, &mut rng)?;
        print_cue(&out, "random", random.view());
        methods.push(("random", random));
        let latin = rejection(
            &BoxSamplingMethod::LatinHypercube(LatinHypercubeOptions::default()),
            &mut rng,
        )?;
        print_cue(&out, "Latin hypercube", latin.view());
        methods.push(("Latin hypercube", latin));
        // The chain always needs a criterion; for the box it accepts every row.
        let chain = sample_hit_and_run(
            &bounds,
            n,
            &mut rng,
            &mut criterion,
            &HitAndRunOptions {
                burn_in_steps: lesson.burn_in_steps,
                thinning_steps,
                ..Default::default()
            },
        )?
        .samples;
        print_cue(&out, "hit-and-run", chain.view());
        methods.push(("hit-and-run", chain));
        if matches!(kind, RegionKind::Box) {
            let grid = sample_full_factorial(&bounds, n.isqrt(), false)?;
            print_cue(&out, "full factorial", grid.view());
            say!(out, "  full factorial levels per coordinate: {}", n.isqrt());
            methods.push(("full factorial", grid));
        }
        let region = RegionSamples {
            name,
            bounds,
            kind,
            methods,
        };
        check_region(&region, n)?;
        results.push(region);
    }

    if out.folder().is_some() {
        for region in &results {
            let stem = region.name.replace('-', "_");
            out.write_svg(&format!("sampling_{stem}.svg"), &region_svg(region)?)?;
        }
        out.write_svg("sampling_sequences.svg", &sequence_svg(n, &mut rng)?)?;
    }
    out.finish()
}

/// Add one block to the counts of the displayed cells and return the range, including empty cells.
fn occupancy(rows: &Array2<f64>, edges: &[f64], counts: &mut [usize]) -> String {
    // At an interior boundary, use the cell on its right or above it.
    let bin = |value| edges.partition_point(|&edge| edge <= value);
    for row in rows.rows() {
        counts[bin(row[1]) * (edges.len() + 1) + bin(row[0])] += 1;
    }
    let low = counts.iter().min().unwrap();
    let high = counts.iter().max().unwrap();
    if low == high {
        format!("{low} each")
    } else {
        format!("{low} to {high}")
    }
}

/// Compare the first two blocks of `count` points on a common grid. Propagate sampling errors.
///
/// The grid lines mark the exact cell boundaries. Drawing them here avoids a second grid at
/// automatic tick positions and lets markers on the axes extend beyond the frame.
fn sequence_svg(count: usize, rng: &mut ChaCha8Rng) -> Result<SvgPlot> {
    let unit = DesignBox::new(array![0., 0.], array![1., 1.])?;
    let first = LowDiscrepancyOptions::default();
    let next = LowDiscrepancyOptions {
        start_index: count as u64,
        ..first
    };
    let total = 2 * count;
    let side = count.isqrt();
    // Keep individual cells visible even when the design is dense.
    let divisions = side.min(16);
    let step = 1.0 / divisions as f64;
    let edges: Vec<_> = (1..divisions).map(|i| i as f64 * step).collect();
    let radius = (29.0 / side as f64).clamp(2.6, 4.8);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let stroke = if divisions > 12 { 1.15 } else { 1.35 } / radius;
    let grid_width = if divisions > 12 { 0.75 } else { 1.0 };
    let mut lesson = "Sobol balance depends on the block size and the grid.";
    let blue = hex(item_color(0));
    let purple = hex(item_color(3));
    let title = format!("Doubling from {count} to {total} points ({divisions} × {divisions} grid)");
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="640" height="484" viewBox="0 0 640 484">
<title>{title}</title><desc>Circles stay fixed. Open triangles extend each sequence.</desc>
<rect width="640" height="484" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" font-size="14">
<text x="320" y="24" font-size="17">{title}</text>"##
    );

    for (name, left, initial, added) in [
        (
            "Halton",
            50,
            halton_sample(&unit, count, rng, &first)?,
            halton_sample(&unit, count, rng, &next)?,
        ),
        (
            "Sobol",
            354,
            sobol_sample(&unit, count, rng, &first)?,
            sobol_sample(&unit, count, rng, &next)?,
        ),
    ] {
        let mut counts = vec![0; divisions * divisions];
        let before = occupancy(&initial, &edges, &mut counts);
        let after = occupancy(&added, &edges, &mut counts);
        if name == "Sobol" {
            if count.is_power_of_two() {
                lesson =
                    "This power-of-two block puts the same number of Sobol points in each cell.";
            } else if counts.iter().any(|&value| value != counts[0]) {
                lesson = "This block size is not a power of two. Sobol counts vary across cells.";
            }
        }
        // Coordinates within a panel start at the upper left corner of the unit square.
        write!(
            svg,
            r##"<g transform="translate({left} 90)">
<text x="132" y="-38" font-size="16">{name} points per cell</text>
<text x="132" y="-16" font-size="15">Before {before}  |  After {after}</text>
<g stroke="#8795a6" stroke-width="{grid_width}" fill="none">"##
        )
        .unwrap();
        for edge in &edges {
            let at = edge * 264.0;
            write!(svg, r#"<path d="M{at:.3} 0v264 M0 {at:.3}h264"/>"#).unwrap();
        }
        svg.push_str(r#"</g><rect width="264" height="264" fill="none" stroke="black"/>
<text y="284">0</text><text x="132" y="284">0.5</text><text x="264" y="284">1</text>
<text x="132" y="305" font-size="16"><tspan font-style="italic">x</tspan><tspan dy="3" font-size="12">1</tspan></text>"#);
        if name == "Halton" {
            svg.push_str(r#"<g text-anchor="end">
<text x="-10" y="269">0</text><text x="-10" y="137">0.5</text><text x="-10" y="5">1</text></g>
<text x="-10" y="-17" font-size="16"><tspan font-style="italic">x</tspan><tspan dy="3" font-size="12">2</tspan></text>"#);
        }
        for row in initial.rows() {
            let (x, y) = (264.0 * row[0], 264.0 * (1.0 - row[1]));
            write!(
                svg,
                r#"<circle cx="{x:.3}" cy="{y:.3}" r="{radius:.2}" fill="{blue}"/>"#
            )
            .unwrap();
        }
        for row in added.rows() {
            let (x, y) = (264.0 * row[0], 264.0 * (1.0 - row[1]));
            write!(
                svg,
                r#"<path transform="translate({x:.3} {y:.3}) scale({radius:.2})"
d="M0 -1.3L1.12 0.65H-1.12Z" stroke="{purple}" stroke-width="{stroke:.3}" fill="none"/>"#
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    write!(
        svg,
        r##"<g text-anchor="start" font-size="15">
<circle cx="181" cy="417" r="{radius:.2}" fill="{blue}"/><text x="194" y="422">First {count} (fixed)</text>
<path transform="translate(330 417) scale({radius:.2})" d="M0 -1.3L1.12 0.65H-1.12Z" stroke="{purple}" stroke-width="{stroke:.3}" fill="none"/>
<text x="343" y="422">Next {count} ({total} total)</text></g>
<text x="320" y="447" font-size="15">{lesson}</text>
<text x="320" y="468" fill="#273240">A point on a line belongs to the cell above or to the right. At crossings, use the upper-right cell.</text>
</g></svg>"##
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted: 2 * total,
        skipped: 0,
        hidden_back_faces: 0,
    })
}

/// Draw the samples of every method and the region boundary of one region.
///
/// Input: the samples of one region. Output: the SVG figure. No sample is good or bad here, so method `i` takes
/// `item_color(i)`, and its series index gives the marker shape circle, square, diamond, or triangle. The region
/// boundary is a grey dashed reference line: the circle of radius 2 about `[3, 3]` through 361 points at the
/// angles `2 pi k / 360`, or the closed L outline of the corner strip. The box has none, because its boundary is
/// the axes frame. The axis limits are the region bounds, with one screen scale on both axes.
/// Errors: the input errors of `diagnostic_svg`.
fn region_svg(region: &RegionSamples) -> Result<SvgPlot> {
    let mut series: Vec<Series2d> = region
        .methods
        .iter()
        .enumerate()
        .map(|(index, (method, rows))| Series2d {
            label: (*method).into(),
            points: rows
                .rows()
                .into_iter()
                .map(|row| [row[0], row[1]])
                .collect(),
            color: item_color(index),
            style: SeriesStyle::Scatter,
            dashed: false,
        })
        .collect();
    let outline: Option<Vec<[f64; 2]>> = match region.kind {
        RegionKind::Box => None,
        RegionKind::OutsideCircle => Some(
            (0..=360)
                .map(|k| {
                    let angle = std::f64::consts::TAU * k as f64 / 360.0;
                    [3.0 + 2.0 * angle.cos(), 3.0 + 2.0 * angle.sin()]
                })
                .collect(),
        ),
        RegionKind::Corner => Some(vec![
            [2.0, 2.0],
            [6.0, 2.0],
            [6.0, 2.1],
            [2.1, 2.1],
            [2.1, 6.0],
            [2.0, 6.0],
            [2.0, 2.0],
        ]),
    };
    if let Some(points) = outline {
        series.push(Series2d {
            label: "region boundary".into(),
            points,
            color: NEUTRAL_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: true,
        });
    }
    let (lower, upper) = (region.bounds.lower(), region.bounds.upper());
    diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: format!("Sampling methods: region {}", region.name),
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
        &AxesOptions {
            x_label: "x1".into(),
            y_label: "x2".into(),
            x_limits: Some((lower[0], upper[0])),
            y_limits: Some((lower[1], upper[1])),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        },
    )
}

#[cfg(test)]
#[path = "../../tests/private/sampling_sequences.rs"]
mod tests;
