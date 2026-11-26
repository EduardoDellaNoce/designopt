//! Compare growth-rate models and box measures of box solution space optimization on an ellipse.
//! From `designoptrs`: `cargo run -p designopt-examples --bin growth_and_measure_alternatives`.
//!
//! Problem. Two design variables lie in `[-1.5, 1.5]^2`. A design is good when `x1^2 + 4 x2^2 <= 1`: the performance
//! deficit is `x1^2 + 4 x2^2 - 1`, and no physical feasibility requirement exists. The good designs fill an ellipse
//! with the semi-axes 1 and 0.5. Box solution space optimization (SSO) starts from the design `[0, 0]`.
//!
//! Analytic references. The inscribed axis-aligned box with the largest area has the half-widths `a = 1/sqrt(2)` and
//! `b = 1/(2 sqrt(2))`, from maximizing `4ab` subject to `a^2 + 4b^2 = 1`: widths `sqrt(2) = 1.414` and
//! `sqrt(2)/2 = 0.707`, area 1. The inscribed square with the largest smallest width has the half-width `s` with
//! `s^2 + 4 s^2 = 1`: width `2/sqrt(5) = 0.894`, area 0.8.
//!
//! Steps. The lesson runs box SSO four times. Each run starts a new `ChaCha8Rng` with seed 1, so the first batch of
//! every run evaluates the same designs. Each run changes one setting of the defaults:
//!
//! - `"volume"`: default growth model and volume measure (no change).
//! - `"volume-conservative"`: conservative volume growth model (`GrowthAdaptation::VolumeConservative`).
//! - `"linear"`: linear purity growth model (`GrowthAdaptation::Linear`).
//! - `"minimum-length"`: smallest-width measure (`box_measure_minimum_length` as `BoxSsoCallbacks::measure`).
//!
//! Every run takes 50 samples per iteration and 10 exploration and 10 consolidation iterations. The run logger keeps
//! its default threshold `Warn`, as the DesignOptPy lesson shows WARNING records only: a rollback or a run without an
//! acceptable sample appears, the INFO iteration records of the four runs do not.
//!
//! Theory. The notation follows the growth-adaptation policies: `p` is the sampled purity (the fraction of acceptable
//! samples), `t` the target purity, `d` the dimension, `a` the estimated acceptable fraction of the added volume, `m`
//! the minimum growth exponent, and `e = d - (d - m) a` the growth exponent.
//!
//! - Exploration grows the accepted box on every face by the growth rate times the domain width. After an accepted
//!   batch, the growth-rate update multiplies the rate by a factor from `p` and `t`. `a` only sets the exponent `e`.
//!   Every run uses `BoxSsoOptions::minimum_growth_exponent` 1.0 (the default `m = 1`), so `e = 2 - a` here.
//! - Volume model (default): factor `((p (1 - t)) / (t (1 - p)))^(1/e)`. It compares the ratio of accepted to rejected
//!   volume with its target ratio.
//! - Conservative volume model: factor `((1 - t) / (1 - p))^(1/e)`, the volume factor divided by `(p/t)^(1/e)`. For
//!   `t < p < 1` it increases the rate less than the volume model; for `p < t` it decreases the rate less.
//! - Linear model: factor `p / t`. It ignores the dimension and the added-volume evidence.
//! - The measure function ranks trimming alternatives and reports measures. The volume measure maximizes the area
//!   times the useful fraction. The smallest-width measure maximizes the smallest width, so it prefers a balanced box
//!   with a smaller area. It is a length, not a volume.
//! - The growth-rate update never uses the configured measure: box runs estimate `a` from normalized geometric
//!   volumes, because the update formula assumes that purity times volume estimates the acceptable volume. A changed
//!   measure therefore changes trimming decisions and reported measures, not the growth formula.
//!
//! Limit. Every result is sampled evidence of a finite run. `inside_ellipse` is an exact check of the returned box,
//! but the search does not certify the box. Validate a box with independent samples before use.
//!
//! A plain run prints the problem, one progress line for each search, a table of the returned boxes, the exploration
//! growth rates, and the analytic references. It saves `Console Output.txt` and the figure
//! `growth_and_measure_alternatives.svg` (the growth rates of each run, and the returned boxes over the ellipse) in a
//! new run folder `RESULTS/growth_and_measure_alternatives/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens
//! the figure index. Options: `--no-show` saves without opening the index; `--no-save` writes no file;
//! `--output DIRECTORY` replaces `RESULTS`. `--help` lists the options.
//!
//! Interactive path. Change `NUMBER_SAMPLES` or `SEED` and run again. Watch which conclusions remain: does the
//! smallest-width run still return the most balanced box, and does every box still leave the ellipse at a corner?
//! Compare the printed growth rates of the three growth models.
//!
//! Figure. Run `i` takes the item color `i` in both panels. The DesignOptPy figure pairs each run with a line style as
//! the second cue; here each run keeps one marker shape in both panels instead, because `diagnostic_svg` gives series
//! `i` the marker shape `i mod 4`. The ellipse is the last series of the box panel, a line without markers. Each panel
//! has its own legend.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    CoordinateOrder, PlotOptions, Series2d, SeriesStyle, SvgPlot, diagnostic_svg, svg_grid,
};
use designopt_sso::{
    BoxOptimizationResult, BoxSsoCallbacks, BoxSsoOptions, GrowthAdaptation, OptimizationPhase,
    SsoTerminationReason, box_measure_minimum_length, optimize_box_with,
};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// `(name, description)` of each run, in run order. The first three names equal `GrowthAdaptation::as_str`.
const ALTERNATIVES: [(&str, &str); 4] = [
    ("volume", "default growth model and volume measure"),
    ("volume-conservative", "conservative volume growth model"),
    ("linear", "linear purity growth model"),
    ("minimum-length", "smallest-width measure"),
];

/// Samples per iteration of every run.
const NUMBER_SAMPLES: usize = 50;

/// Exploration iterations of every run.
const EXPLORATION_ITERATIONS: usize = 10;

/// Consolidation iterations of every run.
const CONSOLIDATION_ITERATIONS: usize = 10;

/// Seed of the generator of every run. Each run starts a new generator with it, so all four start from one state.
const SEED: u64 = 1;

/// One box SSO run of the comparison and the geometry of its returned box. The field names equal those of the
/// DesignOptPy record `AlternativeRun`.
struct AlternativeRun {
    /// Run name of [`ALTERNATIVES`].
    name: &'static str,
    /// Run description of [`ALTERNATIVES`].
    description: &'static str,
    /// Result of `optimize_box_with`. Each iteration record holds its evaluated samples (`save_evaluated_samples`).
    result: BoxOptimizationResult,
    /// Product of the widths of the returned box.
    area: f64,
    /// Smallest width of the returned box.
    minimum_width: f64,
    /// Growth rate of every exploration record, in iteration order.
    growth_rates: Vec<f64>,
    /// True when all four corners of the returned box satisfy `x1^2 + 4 x2^2 <= 1`. The ellipse is convex and the box
    /// is the convex hull of its corners, so this check is exact for the whole box.
    inside_ellipse: bool,
}

/// Return the performance deficit `x1^2 + 4 x2^2 - 1` of each design.
///
/// Input: finite designs, one per row, with two columns. Output: an evaluation with one deficit column and no
/// physical feasibility column. A deficit at or below zero marks a good design, inside the ellipse with the
/// semi-axes 1 and 0.5. Errors: an input error for another column count or a nonfinite value.
fn ellipse_deficit(designs: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    if designs.ncols() != 2 || designs.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "ellipse designs need two finite columns".into(),
        ));
    }
    let deficits = Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        designs[(row, 0)].powi(2) + 4.0 * designs[(row, 1)].powi(2) - 1.0
    });
    DesignEvaluation::new(deficits, Array2::zeros((designs.nrows(), 0)))
}

/// Return the kebab-case name of a termination reason, the DesignOptPy value, such as `consolidation-complete`.
///
/// Errors: a `Numerical` error when the serialized form is not a string, which the derived serialization never gives.
fn termination_name(reason: SsoTerminationReason) -> Result<String> {
    match serde_json::to_value(reason) {
        Ok(serde_json::Value::String(name)) => Ok(name),
        _ => Err(DesignOptError::Numerical(
            "a termination reason has no kebab-case name".into(),
        )),
    }
}

/// Return the four corners of a two-coordinate box in the order lower-left, lower-right, upper-right, upper-left.
fn corners(bounds: &DesignBox) -> [[f64; 2]; 4] {
    let (lower, upper) = (bounds.lower(), bounds.upper());
    [
        [lower[0], lower[1]],
        [upper[0], lower[1]],
        [upper[0], upper[1]],
        [lower[0], upper[1]],
    ]
}

/// Run box SSO on the ellipse problem with each growth model and box measure.
///
/// The function prints one line that states the problem and the settings. It then runs `optimize_box_with` once for
/// each entry of [`ALTERNATIVES`], from the initial design `[0, 0]` in `[-1.5, 1.5]^2`, each with a new
/// `ChaCha8Rng` seeded with [`SEED`], and prints one progress line when each run finishes.
///
/// Output: one run for each entry of [`ALTERNATIVES`], in that order. Errors: the errors of `optimize_box_with`, and a
/// `Numerical` error when an exploration record has no growth rate. The library always records one, so this error
/// marks a broken contract, never a zero rate.
fn compare_alternatives(out: &RunOutput) -> Result<Vec<AlternativeRun>> {
    say!(
        out,
        "Ellipse x1^2 + 4 x2^2 <= 1 in [-1.5, 1.5]^2 from [0, 0]: {NUMBER_SAMPLES} samples per iteration, \
         {EXPLORATION_ITERATIONS} exploration and {CONSOLIDATION_ITERATIONS} consolidation iterations"
    );
    let domain = DesignBox::new(array![-1.5, -1.5], array![1.5, 1.5])?;
    let initial = DesignBox::new(array![0.0, 0.0], array![0.0, 0.0])?;
    // `save_evaluated_samples` retains each evaluated batch and changes no result. It makes the shared start
    // observable: the first record of every run holds the same designs.
    let common = BoxSsoOptions {
        number_samples: NUMBER_SAMPLES,
        maximum_exploration_iterations: Some(EXPLORATION_ITERATIONS),
        maximum_consolidation_iterations: Some(CONSOLIDATION_ITERATIONS),
        save_evaluated_samples: true,
        ..Default::default()
    };
    // The smallest width ignores the useful fraction.
    let minimum_length =
        |bounds: &DesignBox, _fraction: Option<f64>| box_measure_minimum_length(bounds, 1.0);
    let mut runs = Vec::new();
    for (index, (name, description)) in ALTERNATIVES.into_iter().enumerate() {
        // Each run changes one setting of the defaults.
        let growth_adaptation = match name {
            "volume-conservative" => GrowthAdaptation::VolumeConservative,
            "linear" => GrowthAdaptation::Linear,
            _ => GrowthAdaptation::Volume,
        };
        let options = BoxSsoOptions {
            growth_adaptation,
            ..common.clone()
        };
        let mut callbacks = BoxSsoCallbacks::default();
        if name == "minimum-length" {
            callbacks.measure = Some(&minimum_length);
        }
        let started = Instant::now();
        let result = optimize_box_with(
            &mut ellipse_deficit,
            &initial,
            &domain,
            &options,
            &mut ChaCha8Rng::seed_from_u64(SEED),
            &mut callbacks,
        )?;
        let seconds = started.elapsed().as_secs_f64();
        let growth_rates = result
            .iterations
            .iter()
            .filter(|record| record.phase == OptimizationPhase::Exploration)
            .map(|record| {
                record.growth_rate.ok_or_else(|| {
                    DesignOptError::Numerical(format!(
                        "an exploration record of run {name} has no growth rate"
                    ))
                })
            })
            .collect::<Result<Vec<f64>>>()?;
        let lengths = result.candidate_box.lengths();
        let inside_ellipse = corners(&result.candidate_box)
            .iter()
            .all(|[x1, x2]| x1 * x1 + 4.0 * x2 * x2 - 1.0 <= 0.0);
        let item = AlternativeRun {
            name,
            description,
            area: lengths.product(),
            minimum_width: lengths.fold(f64::INFINITY, |smallest, &value| smallest.min(value)),
            growth_rates,
            inside_ellipse,
            result,
        };
        say!(
            out,
            "Run {} of {}, {} ({}): {} in {seconds:.2} s",
            index + 1,
            ALTERNATIVES.len(),
            item.name,
            item.description,
            termination_name(item.result.termination_reason)?
        );
        runs.push(item);
    }
    Ok(runs)
}

/// Print the table of returned boxes, the growth rates, and the analytic references, with the wording, column widths,
/// and number formats of the DesignOptPy lesson.
fn print_runs(out: &RunOutput, runs: &[AlternativeRun]) -> Result<()> {
    let interval = |lower: f64, upper: f64| format!("[{lower:.3}, {upper:.3}]");
    say!(
        out,
        "{:<22}{:<24}{:<19}{:<19}{:<7}{:<15}inside ellipse",
        "name",
        "termination",
        "x1 interval",
        "x2 interval",
        "area",
        "minimum width"
    );
    for item in runs {
        let bounds = &item.result.candidate_box;
        say!(
            out,
            "{:<22}{:<24}{:<19}{:<19}{:<7.3}{:<15.3}{}",
            item.name,
            termination_name(item.result.termination_reason)?,
            interval(bounds.lower()[0], bounds.upper()[0]),
            interval(bounds.lower()[1], bounds.upper()[1]),
            item.area,
            item.minimum_width,
            if item.inside_ellipse { "yes" } else { "no" }
        );
    }
    say!(out, "Exploration growth rates:");
    for item in runs {
        let rates: Vec<String> = item
            .growth_rates
            .iter()
            .map(|rate| format!("{rate:.3}"))
            .collect();
        say!(out, "  {}: {}", item.name, rates.join(" "));
    }
    let (wide, narrow) = (2.0_f64.sqrt(), 2.0_f64.sqrt() / 2.0);
    let square = 2.0 / 5.0_f64.sqrt();
    say!(
        out,
        "Analytic references: largest-area inscribed box widths {wide:.3} and {narrow:.3}, area {:.3}; \
         inscribed square width {square:.3}, area {:.3}",
        wide * narrow,
        square * square
    );
    Ok(())
}

/// Check the invariants of the runs and return a `Numerical` error that names the first failed one.
///
/// The checks: the first iteration record of every run holds the same evaluated designs, exactly, because every run
/// starts from the same generator state; and `area` and `minimum_width` equal the product and the minimum of the
/// lengths of the returned box.
fn check_runs(runs: &[AlternativeRun]) -> Result<()> {
    let first = |item: &AlternativeRun| {
        item.result
            .iterations
            .first()
            .and_then(|record| record.samples.clone())
    };
    let reference = first(&runs[0]);
    for item in runs {
        if reference.is_none() || first(item) != reference {
            return Err(DesignOptError::Numerical(format!(
                "the first batch of run {} differs from the first batch of run {}",
                item.name, runs[0].name
            )));
        }
        let lengths = item.result.candidate_box.lengths();
        let smallest = lengths.iter().copied().fold(f64::INFINITY, f64::min);
        if item.area != lengths.product() || item.minimum_width != smallest {
            return Err(DesignOptError::Numerical(format!(
                "the area or minimum width of run {} differs from its box lengths",
                item.name
            )));
        }
    }
    Ok(())
}

/// Draw the exploration growth rates and the returned boxes of the runs as two panels.
///
/// The left panel draws the growth rates of each run against the one-based exploration iteration, as a line with
/// markers. The right panel draws each returned box as a closed five-point outline with markers at its corners, and
/// the ellipse boundary (200 points of `[cos t, 0.5 sin t]`, `t` in `[0, 2 pi]`) as the last series, a line without
/// markers, with one screen scale on both axes and the limits `[-1.2, 1.2] x [-0.75, 0.75]`. Run `i` is series `i`
/// in both panels, so it has the same item color and marker shape in both. Errors: the errors of `diagnostic_svg` and
/// `svg_grid`.
fn draw_alternatives(runs: &[AlternativeRun]) -> Result<SvgPlot> {
    let rates: Vec<Series2d> = runs
        .iter()
        .enumerate()
        .map(|(index, item)| Series2d {
            label: item.name.into(),
            points: item
                .growth_rates
                .iter()
                .enumerate()
                .map(|(iteration, &rate)| [(iteration + 1) as f64, rate])
                .collect(),
            color: item_color(index),
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
            dashed: false,
        })
        .collect();
    let mut boxes: Vec<Series2d> = runs
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let mut outline = corners(&item.result.candidate_box).to_vec();
            outline.push(outline[0]);
            Series2d {
                label: item.name.into(),
                points: outline,
                color: item_color(index),
                style: SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided),
                dashed: false,
            }
        })
        .collect();
    boxes.push(Series2d {
        // The legend draws its text without markup, so the squares are superscript characters.
        label: "x1² + 4 x2² = 1".into(),
        points: (0..200)
            .map(|k| {
                let angle = 2.0 * std::f64::consts::PI * k as f64 / 199.0;
                [angle.cos(), 0.5 * angle.sin()]
            })
            .collect(),
        color: NEUTRAL_COLOR,
        style: SeriesStyle::Line(CoordinateOrder::AsProvided),
        dashed: false,
    });
    let rates_panel = diagnostic_svg(
        &rates,
        &[],
        &[],
        &PlotOptions {
            title: "Exploration growth rates".into(),
            x_label: "exploration iteration".into(),
            y_label: "growth rate".into(),
            width: 520,
            height: 460,
            ..Default::default()
        },
    )?;
    let boxes_panel = diagnostic_svg(
        &boxes,
        &[],
        &[],
        &PlotOptions {
            title: "Returned boxes".into(),
            x_label: "x1".into(),
            y_label: "x2".into(),
            x_limits: Some((-1.2, 1.2)),
            y_limits: Some((-0.75, 0.75)),
            equal_aspect: Some(true),
            width: 520,
            height: 460,
            ..Default::default()
        },
    )?;
    svg_grid(&[rates_panel, boxes_panel], 2)
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Compare growth-rate models and box measures of box solution space optimization on an ellipse.";

/// Compare the growth models and box measures, print the results, check them, and save one figure.
///
/// Reference results: the analytic largest-area inscribed box has the widths 1.414 and 0.707 and the area 1; the
/// inscribed square of the largest smallest width has the width 0.894 and the area 0.8. With seed 1, the DesignOptPy
/// lesson returns, for the volume run, a box of area 1.169 that is not inside the ellipse. The native seeds do not
/// reproduce the NumPy draws, so the native boxes and rates differ.
///
/// Limits: the boxes are sampled evidence of finite runs, not certified solution spaces; `inside_ellipse` is exact
/// for each returned box. Errors: the errors of the runs and of the figure; a `Numerical` error when a self-check of
/// `check_runs` fails.
fn main() -> Result<()> {
    // The run logger keeps the default threshold `Warn`, the WARNING threshold of the DesignOptPy lesson.
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let runs = compare_alternatives(&out)?;
    print_runs(&out, &runs)?;
    check_runs(&runs)?;
    if out.folder().is_some() {
        out.write_svg(
            "growth_and_measure_alternatives.svg",
            &draw_alternatives(&runs)?,
        )?;
    }
    out.finish()
}
