//! Search a box requirement space between two ellipses with a selectable requirement-space rule.
//! From `designoptrs`: `cargo run -p designopt-examples --bin two_ellipses_box_requirement_space`.
//!
//! The problem has two design variables, `x1` and `x2`. A design is good when it lies inside the
//! performance ellipse, physically feasible when it lies inside the physical feasibility ellipse, and
//! valid when both hold (`ellipses::two_ellipses_requirement_space`). The lesson searches a box with
//! solution space optimization (SSO) from the initial design `(10, 6)`, which lies inside both ellipses.
//! It prints the requirement-space rule, the box, its area, its termination reason, and the elapsed time.
//!
//! A plain run saves into a new run folder `RESULTS/two_ellipses_box_requirement_space/YYYY-MM-DD_HH-MM-SS`
//! below the current folder: `Console Output.txt`, `ellipses_and_box.svg` (both ellipses, the box, and the
//! initial design, with one screen scale on both axes), the SSO metric views of the search, one figure
//! per metric over the iterations, and `Results.json` (the checked inputs, the box, its area, and its
//! termination reason). At its end, the run opens the figure index.
//!
//! Options: `--requirement-space NAME` (`Omega0`, `Omega1`, `Omega2`, or `Omega3`; default `Omega2`),
//! `--iterations N` (fixed iterations of each phase, default 20), `--samples N` (samples per iteration,
//! default 300), `--growth-rate G` (initial growth rate, finite and nonnegative, default 0.1), `--seed S`
//! (default 6), and `--help`. `--no-show`, `--no-save`, and `--output DIRECTORY` work as for every lesson.
//! The ellipses, the design space `[-2, 14] x [-2, 12]`, and the initial design keep their lesson values;
//! change them in the source of this file to study another problem.
//!
//! Compare the rules with the same seed, for example `-- --requirement-space Omega1`, or try a fast
//! first run with `-- --iterations 5 --samples 100 --no-save`.
//! The search uses `ChaCha8Rng::seed_from_u64(seed)`.
//!
//! Theory:
//!
//! 1. Ellipse measure. For an ellipse with center `v`, semi-axes `a` and `b`, and the counterclockwise
//!    rotation `theta`, the measure of a design `x` is `m(x) = (u_1/a)^2 + (u_2/b)^2`, with `u` the vector
//!    `x - v` rotated by `-theta`. The design lies inside when `m(x) <= 1`. Both requirements therefore
//!    have no lower limit and the upper limit 1.
//! 2. Requirement spaces. A rule decides which sampled designs the search accepts and which it counts as
//!    useful (G good, F physically feasible): Omega0 accepts G, every design useful; Omega1 accepts G and
//!    F, every design useful; Omega2 accepts G, F useful; Omega3 accepts G or not F, F useful. This lesson
//!    uses Omega2 by default: it accepts every good sample and counts only physically feasible samples as
//!    useful, so the box can hold physically infeasible designs. The component lesson
//!    `two_ellipses_component_requirement_space` uses Omega1 by default, so the region sizes of the two
//!    lessons do not compare the methods alone.
//! 3. Box search. SSO samples designs in a candidate box, grows and trims it in the exploration phase,
//!    and only trims it in the consolidation phase. Leanness, a final trim of the regions without useful
//!    samples, runs only at the end (`end-only`).
//!
//! Limits: the box comes from finite samples and certifies nothing; a smaller budget can give a smaller
//! or less pure box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, MappedDesignEvaluator, Result,
    format_general,
};
use designopt_examples::ellipses::{
    EllipseDefinition, TwoEllipses, two_ellipses_requirement_space,
};
use designopt_examples::lesson_records::{bounds_record, box_reason_text};
use designopt_examples::run_results::{number, numbers};
use designopt_examples::sso_figures::box_run_history;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{BLUE, FigureColumn, FigureShape, MarkerShape, NEUTRAL_COLOR};
use designopt_plotting::{
    AxesOptions, CoordinateOrder, FigureOptions, Series2d, SeriesStyle, SsoMetricOptions,
    diagnostic_svg_with_note, sso_metric_views,
};
use designopt_sso::{BoxSsoOptions, LeannessPolicy, RequirementSpace, optimize_box};
use ndarray::{ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// The design space of the lesson: `x1` in `[-2, 14]` and `x2` in `[-2, 12]`.
const DESIGN_SPACE: ([f64; 2], [f64; 2]) = ([-2.0, -2.0], [14.0, 12.0]);
/// The initial design, inside both ellipses (measures about 0.169 and 0.737).
const INITIAL_DESIGN: [f64; 2] = [10.0, 6.0];

/// The lesson settings that the command line can change.
struct Settings {
    /// Requirement-space rule of the search.
    requirement_space: RequirementSpace,
    /// Fixed iterations of each phase.
    iterations_per_phase: usize,
    /// Samples per iteration, at least one.
    number_samples: usize,
    /// Initial growth rate, finite and nonnegative.
    growth_rate: f64,
    /// Seed of the search generator.
    seed: u64,
}

/// Return one ellipse as the five values of `EllipseDefinition::from_row` for `Results.json`: center `x_1`,
/// center `x_2`, the two semi-axes, and the counterclockwise rotation in radians.
fn ellipse_row(ellipse: &EllipseDefinition) -> Value {
    numbers([
        ellipse.center[0],
        ellipse.center[1],
        ellipse.semi_axes[0],
        ellipse.semi_axes[1],
        ellipse.rotation,
    ])
}

/// Return the words of a rule: the designs that the search accepts, then the designs that it counts as
/// useful.
fn rule_words(rule: RequirementSpace) -> (&'static str, &'static str) {
    match rule {
        RequirementSpace::Omega0 => ("good", "every design"),
        RequirementSpace::Omega1 => ("good and physically feasible", "every design"),
        RequirementSpace::Omega2 => ("good", "physically feasible"),
        RequirementSpace::Omega3 => ("good or physically infeasible", "physically feasible"),
    }
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Read the options from the command line, delegate the common ones to `run`, and check every value.
///
/// `--help` prints the options and returns `None`. Reading creates no file.
///
/// # Errors
///
/// `InvalidInput` for an unknown option, a missing value, a value that does not parse, an unknown rule, zero
/// samples, or a growth rate that is negative or not finite.
fn settings(run: &mut RunOptions) -> Result<Option<Settings>> {
    let mut settings = Settings {
        requirement_space: RequirementSpace::Omega2,
        iterations_per_phase: 20,
        number_samples: 300,
        growth_rate: 0.1,
        seed: 6,
    };
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let mut inputs = std::env::args_os().skip(1);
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
                "Two-ellipse box requirement space\n\n\
                 --requirement-space NAME  Omega0, Omega1, Omega2, or Omega3 (default Omega2)\n\
                 --iterations N            Fixed iterations of each phase (default 20)\n\
                 --samples N               Samples per iteration, at least 1 (default 300)\n\
                 --growth-rate G           Initial growth rate, finite and nonnegative (default 0.1)\n\
                 --seed S                  Seed of the search generator (default 6)\n\
                 --no-show                 Save the run folder, but do not open the figure index\n\
                 --no-save                 Write no file\n\
                 --output DIRECTORY        Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        let value = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--requirement-space" => {
                settings.requirement_space =
                    RequirementSpace::from_name(&value).ok_or_else(|| {
                        DesignOptError::InvalidInput(format!(
                            "--requirement-space accepts Omega0, Omega1, Omega2, or Omega3, not {value:?}"
                        ))
                    })?;
            }
            "--iterations" => settings.iterations_per_phase = parse(&flag, &value)?,
            "--samples" => settings.number_samples = parse(&flag, &value)?,
            "--growth-rate" => settings.growth_rate = parse(&flag, &value)?,
            "--seed" => settings.seed = parse(&flag, &value)?,
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    if settings.number_samples == 0 {
        return Err(DesignOptError::InvalidInput(
            "--samples must be at least 1".into(),
        ));
    }
    if !settings.growth_rate.is_finite() || settings.growth_rate < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "--growth-rate must be finite and nonnegative".into(),
        ));
    }
    Ok(Some(settings))
}

/// Return the outline series of the two ellipses: performance solid, physical feasibility dashed, both
/// in the neutral reference color. Green and red mean good and bad designs only.
fn ellipse_series(ellipses: &TwoEllipses) -> Result<Vec<Series2d>> {
    let outline = |ellipse: &EllipseDefinition, label: &str, dashed: bool| -> Result<Series2d> {
        Ok(Series2d {
            label: label.into(),
            points: ellipse.outline(361)?,
            color: NEUTRAL_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed,
        })
    };
    Ok(vec![
        outline(
            &ellipses.performance_ellipse,
            "performance ellipse (good inside)",
            false,
        )?,
        outline(
            &ellipses.physical_feasibility_ellipse,
            "physical feasibility ellipse (physically feasible inside)",
            true,
        )?,
    ])
}

/// Convert a `CamelCase` variant name to kebab case, such as `ConsolidationComplete` to
/// `consolidation-complete`, the text of the termination reasons in the result records.
fn kebab_case(name: &str) -> String {
    let mut text = String::with_capacity(name.len() + 4);
    for (index, character) in name.chars().enumerate() {
        if character.is_uppercase() && index > 0 {
            text.push('-');
        }
        text.extend(character.to_lowercase());
    }
    text
}

/// Return the closed five-point outline of a two-dimensional box.
fn box_outline(lower: [f64; 2], upper: [f64; 2]) -> Vec<[f64; 2]> {
    vec![
        [lower[0], lower[1]],
        [upper[0], lower[1]],
        [upper[0], upper[1]],
        [lower[0], upper[1]],
        [lower[0], lower[1]],
    ]
}

/// Search the box requirement space of the default ellipses and save its figures.
///
/// Reference result: the initial design `(10, 6)` lies inside both ellipses (measures about 0.169 and
/// 0.737), and the returned box lies inside the design space. The binary returns an error when either
/// fact fails.
fn main() -> Result<()> {
    let started = Instant::now();
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let Some(settings) = settings(&mut run)? else {
        return Ok(());
    };
    // Show INFO records, so the SSO iteration records appear live.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let rule = settings.requirement_space;
    let (accepted, useful) = rule_words(rule);
    say!(
        out,
        "Requirement space {}: accepted {accepted}; useful {useful}.",
        rule.as_str()
    );

    // Both measures are inside at most one: the upper limit of each requirement is 1.
    let ellipses = TwoEllipses::default();
    let mut evaluator = MappedDesignEvaluator::new(
        |designs: ArrayView2<'_, f64>| two_ellipses_requirement_space(designs, &ellipses),
        DeficitConversionPolicy {
            upper_limit: Some(array![1.0]),
            ..Default::default()
        },
        DeficitConversionPolicy {
            upper_limit: Some(array![1.0]),
            ..Default::default()
        },
    )?;
    let design_space = DesignBox::new(
        DESIGN_SPACE.0.to_vec().into(),
        DESIGN_SPACE.1.to_vec().into(),
    )?;
    let initial = DesignBox::new(
        INITIAL_DESIGN.to_vec().into(),
        INITIAL_DESIGN.to_vec().into(),
    )?;

    // Analytic check: the initial design is valid, so the search starts inside both ellipses.
    let initial_response =
        two_ellipses_requirement_space(array![INITIAL_DESIGN].view(), &ellipses)?;
    if initial_response.performance_measure()[(0, 0)] > 1.0
        || initial_response.physical_feasibility_measure()[(0, 0)] > 1.0
    {
        return Err(DesignOptError::Numerical(
            "two_ellipses_box_requirement_space found an initial design outside an ellipse; inspect the printed evidence"
                .into(),
        ));
    }

    // Search settings: the rule, leanness only at the end, the sample count, the growth rate, and fixed
    // iteration counts in both phases. The IntervalBounds metric view reads the box before and after
    // each trim. Every other option keeps the library default.
    let options = BoxSsoOptions {
        requirement_space: rule,
        apply_leanness: LeannessPolicy::EndOnly,
        number_samples: settings.number_samples,
        growth_rate: settings.growth_rate,
        maximum_exploration_iterations: Some(settings.iterations_per_phase),
        maximum_consolidation_iterations: Some(settings.iterations_per_phase),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        adaptive_growth: true,
        save_candidate_box_before_trim: true,
        save_candidate_box_after_trim: true,
        ..Default::default()
    };
    let result = optimize_box(
        &mut evaluator,
        &initial,
        &design_space,
        &options,
        &mut ChaCha8Rng::seed_from_u64(settings.seed),
    )?;
    let candidate = &result.candidate_box;
    let lower = [candidate.lower()[0], candidate.lower()[1]];
    let upper = [candidate.upper()[0], candidate.upper()[1]];
    say!(
        out,
        "Box requirement space: x_1 in [{}, {}], x_2 in [{}, {}].",
        format_general(lower[0], 4),
        format_general(upper[0], 4),
        format_general(lower[1], 4),
        format_general(upper[1], 4)
    );
    let area = (upper[0] - lower[0]) * (upper[1] - lower[1]);
    say!(
        out,
        "Box area {}; termination {}.",
        format_general(area, 4),
        kebab_case(&format!("{:?}", result.termination_reason))
    );

    // Analytic check: the box lies inside the design space with ordered bounds.
    let inside = (0..2).all(|axis| {
        DESIGN_SPACE.0[axis] <= lower[axis]
            && lower[axis] <= upper[axis]
            && upper[axis] <= DESIGN_SPACE.1[axis]
    });
    if !inside {
        return Err(DesignOptError::Numerical(
            "two_ellipses_box_requirement_space returned a box outside the design space; inspect the printed evidence"
                .into(),
        ));
    }

    // Figures: both ellipses, the box, and the initial design, with one screen scale on both axes, so
    // the ellipses keep their true shape and rotation. Then the SSO metric views of the search.
    if out.folder().is_some() {
        let mut series = ellipse_series(&ellipses)?;
        series.push(Series2d {
            label: "box requirement space".into(),
            points: box_outline(lower, upper),
            color: BLUE,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        });
        series.push(Series2d {
            label: "initial design".into(),
            points: vec![INITIAL_DESIGN],
            color: NEUTRAL_COLOR,
            // A cross marks the exact position, as in DesignOptPy.
            style: SeriesStyle::ScatterShape(MarkerShape::Cross),
            dashed: false,
        });
        // The rule decides whether the box can leave the physical feasibility ellipse; the note
        // says so below the plot, as in DesignOptPy.
        let mut note = format!(
            "{} accepts {accepted} designs; it counts {}",
            rule.as_str(),
            if useful == "every design" {
                "every design as useful".to_string()
            } else {
                format!("only {useful} designs as useful")
            }
        );
        if rule != RequirementSpace::Omega1 {
            note.push_str(", so the box can hold physically infeasible designs");
        }
        let plot = diagnostic_svg_with_note(
            &series,
            &[],
            &[],
            &FigureOptions {
                title: format!("{}: box requirement space", rule.as_str()),
                // The square shape, 35 pixels (0.35 inch) taller for the three lines of the
                // note, so the plot keeps about two thirds of the width (as in DesignOptPy).
                height: FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full).height
                    + 35,
                ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
            },
            &AxesOptions {
                x_label: "$x_1$".into(),
                y_label: "$x_2$".into(),
                x_limits: Some((DESIGN_SPACE.0[0], DESIGN_SPACE.1[0])),
                y_limits: Some((DESIGN_SPACE.0[1], DESIGN_SPACE.1[1])),
                equal_aspect: Some(true),
                ..AxesOptions::default()
            },
            &note,
        )?;
        out.write_svg("ellipses_and_box.svg", &plot)?;
        if !result.iterations.is_empty() {
            for view in sso_metric_views(&box_run_history(&result)?, &SsoMetricOptions::default())?
            {
                out.write_svg(&format!("{}.svg", view.name), &view.plot)?;
            }
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // The results file is the last result file: the checked inputs and the box. A `--no-save` run builds and
    // checks it and writes nothing.
    out.write_results(
        json!({
            "performance_ellipse": ellipse_row(&ellipses.performance_ellipse),
            "physical_feasibility_ellipse": ellipse_row(&ellipses.physical_feasibility_ellipse),
            "design_space": bounds_record(&design_space),
            "initial_design": numbers(INITIAL_DESIGN),
            "requirement_space": rule.as_str(),
            "iterations_per_phase": settings.iterations_per_phase,
            "number_samples": settings.number_samples,
            "growth_rate": number(settings.growth_rate),
            "seed": settings.seed,
        }),
        json!({
            "box": bounds_record(candidate),
            "box_area": number(area),
            "termination_reason": box_reason_text(result.termination_reason),
        }),
    )?;
    out.finish()
}
