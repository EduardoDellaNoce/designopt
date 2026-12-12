//! Search component requirement spaces between two ellipses with configurable component groups.
//! From `designoptrs`: `cargo run -p designopt-examples --bin two_ellipses_component_requirement_space`.
//!
//! The problem is the one of the box lesson `two_ellipses_box_requirement_space`: two design variables
//! `x1` and `x2`, a performance ellipse (good inside), and a physical feasibility ellipse (physically
//! feasible inside). The lesson groups the variables into components and searches one planar-trimming
//! region per component with solution space optimization (SSO). The default groups `0,1` give one
//! component per variable. The group `0+1` gives one component of both variables, whose region is a
//! convex polygon. It prints the requirement-space rule, the components, the box of the component
//! sampling boxes, the measure of each component region, the product measure with the termination
//! reason, and the elapsed time.
//!
//! A plain run saves into a new run folder
//! `RESULTS/two_ellipses_component_requirement_space/YYYY-MM-DD_HH-MM-SS` below the current folder:
//! `Console Output.txt`, `ellipses_and_components.svg` (both ellipses, the box of the sampling boxes,
//! the interval of each one-variable component as a bar beside its axis, the outline of each two-variable
//! component region with `x1` horizontal, and the initial design, with one screen scale on both axes), the SSO metric views of the search, and `Results.json` (the checked
//! inputs, the box of the sampling boxes, the measures, and the termination reason). At its end, the run
//! opens the figure index.
//!
//! Options: `--requirement-space NAME` (`Omega0` to `Omega3`, default `Omega1`), `--components SPEC`
//! (groups separated by `,`, the zero-based variables of one group joined by `+`, in the coordinate order
//! of the component: `0,1` (default), `0+1`, `1+0`, or `1,0`), `--iterations N` (fixed iterations of each
//! phase, default 10), `--samples N` (samples per iteration, default 300), `--growth-rate G` (initial
//! growth rate, finite and nonnegative, and positive when `--iterations` is positive; default 0.2),
//! `--seed S` (default 18), and `--help`. `--no-show`, `--no-save`, and `--output DIRECTORY` work as for
//! every lesson. The ellipses, the design space `[-2, 14] x [-2, 12]`, and the initial design `(10, 6)`
//! keep their lesson values; change them in the source of this file to study another problem.
//!
//! Compare one polygon with the default two intervals, `-- --components 0+1`, or another rule,
//! `-- --requirement-space Omega2`.
//! The search uses `ChaCha8Rng::seed_from_u64(seed)`.
//!
//! Theory:
//!
//! 1. Ellipse measure. For an ellipse with center `v`, semi-axes `a` and `b`, and the counterclockwise
//!    rotation `theta`, the measure of a design `x` is `m(x) = (u_1/a)^2 + (u_2/b)^2`, with `u` the vector
//!    `x - v` rotated by `-theta`. The design lies inside when `m(x) <= 1`, so both requirements have the
//!    upper limit 1.
//! 2. Requirement spaces. A rule decides which sampled designs the search accepts and which it counts as
//!    useful (see the box lesson for Omega0 to Omega3). This lesson uses Omega1 by default: it accepts
//!    only valid designs (good and physically feasible), and every accepted sample is useful, so the
//!    regions show the intersection of the ellipses. The box lesson uses Omega2 by default, so the region
//!    sizes of the two lessons do not compare the methods alone.
//! 3. Component search. Each component gets its own candidate region. Planar trimming cuts each region
//!    with planes. Padding samples, extra draws of the component regions, also take part in trimming,
//!    and the consolidation phase reuses the samples of earlier iterations.
//! 4. Product of the components. The region of the whole design is the Cartesian product of the
//!    component regions. For one variable, a planar cut is a point that ends an interval, so `0,1` gives
//!    a box. For two variables, a cut is a line of any direction, so the region of `0+1` is a convex
//!    polygon that can follow the accepted region more closely than a box.
//!
//! Limits: the regions come from finite samples and certify nothing. A component region measure can be
//! a Monte Carlo estimate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, MappedDesignEvaluator, Result,
    format_general,
};
use designopt_examples::ellipses::{
    EllipseDefinition, TwoEllipses, parse_component_groups, two_ellipses_requirement_space,
};
use designopt_examples::lesson_records::{bounds_record, component_reason_text};
use designopt_examples::run_results::{number, numbers, optional_number, unavailable};
use designopt_examples::sso_figures::{component_run_history, region_outline_2d};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{
    FigureColumn, FigureShape, MarkerShape, NEUTRAL_COLOR, PURPLE, item_color,
};
use designopt_plotting::{
    AxesOptions, CoordinateOrder, FigureOptions, Series2d, SeriesStyle, SsoMetricOptions,
    diagnostic_svg, sso_metric_views,
};
use designopt_regions::{CandidateRegion, GeometryWorkPolicy};
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, ComponentTrimmingOptions,
    initialize_component_regions, optimize_components_with,
};
use designopt_sso::{LeannessPolicy, RequirementSpace, TrimmingOrderMode, TrimmingPasses};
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
    /// Zero-based variable groups, in the coordinate order of each component.
    component_indices: Vec<Vec<usize>>,
    /// Fixed iterations of each phase.
    iterations_per_phase: usize,
    /// Samples per iteration, at least one.
    number_samples: usize,
    /// Initial growth rate, finite and nonnegative; positive when `iterations_per_phase` is positive.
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
/// `InvalidInput` for an unknown option, a missing value, a value that does not parse, an unknown rule, invalid
/// component groups, zero samples, a growth rate that is negative or not finite, or a zero growth rate with
/// iterations.
fn settings(run: &mut RunOptions) -> Result<Option<Settings>> {
    let mut settings = Settings {
        requirement_space: RequirementSpace::Omega1,
        component_indices: vec![vec![0], vec![1]],
        iterations_per_phase: 10,
        number_samples: 300,
        growth_rate: 0.2,
        seed: 18,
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
                "Two-ellipse component requirement spaces\n\n\
                 --requirement-space NAME  Omega0, Omega1, Omega2, or Omega3 (default Omega1)\n\
                 --components SPEC         Groups separated by ',', variables of one group joined by '+' (default 0,1; also 0+1, 1+0, 1,0)\n\
                 --iterations N            Fixed iterations of each phase (default 10)\n\
                 --samples N               Samples per iteration, at least 1 (default 300)\n\
                 --growth-rate G           Initial growth rate, finite and nonnegative, positive with iterations (default 0.2)\n\
                 --seed S                  Seed of the search generator (default 18)\n\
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
            "--components" => settings.component_indices = parse_component_groups(&value, 2)?,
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
    // The search starts from one design, a box of zero width. Zero growth keeps it flat, so the
    // regions could not grow; the check rejects that work before it starts.
    if settings.growth_rate == 0.0 && settings.iterations_per_phase > 0 {
        return Err(DesignOptError::InvalidInput(
            "--growth-rate must be positive when --iterations is positive".into(),
        ));
    }
    Ok(Some(settings))
}

/// Return the one-based variable names of one component in braces, for example `{x_2, x_1}`.
fn group_text(group: &[usize]) -> String {
    let names: Vec<String> = group
        .iter()
        .map(|variable| format!("x_{}", variable + 1))
        .collect();
    format!("{{{}}}", names.join(", "))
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

/// Search the component requirement spaces of the default ellipses and save their figures.
///
/// Reference result: with the default groups `0,1`, two interval components whose product is the box of
/// the sampling boxes; with `0+1`, one convex polygon. The binary returns an error when the region count differs
/// from the group count or the box of the sampling boxes leaves the design space.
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
    let groups = &settings.component_indices;
    let (accepted, useful) = rule_words(rule);
    say!(
        out,
        "Requirement space {}: accepted {accepted}; useful {useful}.",
        rule.as_str()
    );
    let names: Vec<String> = groups.iter().map(|group| group_text(group)).collect();
    say!(out, "Components: {}.", names.join(", "));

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
    let layout = ComponentLayout::new(groups.clone(), 2)?;

    // Search settings: the rule, the samples per iteration in both phases, fixed iteration counts in
    // both phases, the growth rate, leanness only at the end, padding samples in trimming, reuse of
    // earlier samples in consolidation, reduced trimming passes, and the score-ascending-then-
    // descending trimming order. Every component is a planar-trimming region.
    let options = ComponentSsoOptions {
        requirement_space: rule,
        number_samples: settings.number_samples,
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        maximum_exploration_iterations: Some(settings.iterations_per_phase),
        maximum_consolidation_iterations: Some(settings.iterations_per_phase),
        growth_rate: settings.growth_rate,
        apply_leanness: LeannessPolicy::EndOnly,
        use_padding: true,
        reuse_previous_samples: true,
        trimming: ComponentTrimmingOptions {
            passes: TrimmingPasses::Reduced,
            order: TrimmingOrderMode::ScoreAscendingThenDescending,
            ..Default::default()
        },
        ..Default::default()
    };
    let initial_regions = initialize_component_regions(
        &initial,
        &design_space,
        &layout,
        &vec![ComponentRegionKind::Planar; layout.n_components()],
        &GeometryWorkPolicy::default(),
    )?;
    let result = optimize_components_with(
        &mut evaluator,
        &initial_regions,
        &design_space,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(settings.seed),
        None,
    )?;

    // Analytic check: one region per group.
    if result.candidate_regions.len() != groups.len() {
        return Err(DesignOptError::Numerical(
            "two_ellipses_component_requirement_space returned another region count than groups; inspect the printed evidence"
                .into(),
        ));
    }
    // The box of the sampling boxes: each component writes its sampling box into the columns of its
    // variables, in the coordinate order of the component.
    let mut lower = [0.0; 2];
    let mut upper = [0.0; 2];
    for (group, region) in groups.iter().zip(&result.candidate_regions) {
        let sampling = region.sampling_box();
        for (local, &variable) in group.iter().enumerate() {
            lower[variable] = sampling.lower()[local];
            upper[variable] = sampling.upper()[local];
        }
    }
    say!(
        out,
        "Sampling boxes of the component requirement spaces: x_1 in [{}, {}], x_2 in [{}, {}].",
        format_general(lower[0], 4),
        format_general(upper[0], 4),
        format_general(lower[1], 4),
        format_general(upper[1], 4)
    );
    let measures: Option<Vec<f64>> = result
        .final_component_measures
        .iter()
        .map(|estimate| estimate.value)
        .collect();
    for (index, group) in groups.iter().enumerate() {
        let measure = measures
            .as_ref()
            .map_or("unavailable".to_string(), |values| {
                format_general(values[index], 4)
            });
        let variables: Vec<String> = group
            .iter()
            .map(|variable| format!("x_{}", variable + 1))
            .collect();
        say!(
            out,
            "Component {} (variables {}): measure {measure}",
            index + 1,
            variables.join(", ")
        );
    }
    say!(
        out,
        "Product measure {}; termination {}.",
        result
            .final_measure
            .map_or("unavailable".to_string(), |value| format_general(value, 4)),
        kebab_case(&format!("{:?}", result.termination_reason))
    );

    // Analytic check: the box of the sampling boxes lies inside the design space with ordered bounds.
    let inside = (0..2).all(|axis| {
        DESIGN_SPACE.0[axis] <= lower[axis]
            && lower[axis] <= upper[axis]
            && upper[axis] <= DESIGN_SPACE.1[axis]
    });
    if !inside {
        return Err(DesignOptError::Numerical(
            "two_ellipses_component_requirement_space found a sampling box outside the design space; inspect the printed evidence"
                .into(),
        ));
    }

    // Figures: both ellipses, the box of the sampling boxes, the outline of each two-variable region
    // with x1 horizontal, and the initial design, with one screen scale on both axes. Then the SSO
    // metric views of the search.
    if out.folder().is_some() {
        let mut series = ellipse_series(&ellipses)?;
        // A one-variable component region is an interval: a bar on the axis of its variable, in
        // the exact component color of the metric views, inside the axes so that it covers
        // neither the axis line nor the ticks. Its center lies half the bar width (2 points,
        // about 0.15 at the 19 pixels per unit of this square figure) from the axis line.
        for (index, group) in groups.iter().enumerate() {
            if let [variable] = group[..] {
                let edge = DESIGN_SPACE.0[1 - variable] + 0.15;
                let ends = [lower[variable], upper[variable]];
                series.push(Series2d {
                    label: format!(
                        "component {} requirement space ($x_{{{}}}$)",
                        index + 1,
                        variable + 1
                    ),
                    points: ends
                        .iter()
                        .map(|&end| {
                            let mut point = [edge; 2];
                            point[variable] = end;
                            point
                        })
                        .collect(),
                    color: item_color(index),
                    style: SeriesStyle::Bar,
                    dashed: false,
                });
            }
        }
        // A one-variable component requirement space is an interval, equal to its sampling box; the
        // product of the sampling boxes is then the product of the component requirement spaces.
        let intervals_only = groups.iter().all(|group| group.len() == 1);
        series.push(Series2d {
            label: if intervals_only {
                "product of the component requirement spaces".into()
            } else {
                "product of the component sampling boxes".into()
            },
            points: vec![
                [lower[0], lower[1]],
                [upper[0], lower[1]],
                [upper[0], upper[1]],
                [lower[0], upper[1]],
                [lower[0], lower[1]],
            ],
            // Purple: the colors of the metric views name the components.
            color: PURPLE,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        });
        let mut region_points: Vec<[f64; 2]> = Vec::new();
        for (group, region) in groups.iter().zip(&result.candidate_regions) {
            if group.len() != 2 {
                continue;
            }
            for polyline in region_outline_2d(region, 0.005)? {
                // A missing coordinate breaks the line between two polylines.
                if let Some(&[x, _]) = region_points.last() {
                    region_points.push([x, f64::NAN]);
                }
                // Reorder each point so that x1 is horizontal, also for the group 1+0.
                region_points.extend(polyline.into_iter().map(|point| {
                    let mut design = [0.0; 2];
                    design[group[0]] = point[0];
                    design[group[1]] = point[1];
                    design
                }));
            }
        }
        if !region_points.is_empty() {
            series.push(Series2d {
                label: "two-variable component region".into(),
                points: region_points,
                color: PURPLE,
                style: SeriesStyle::Line(CoordinateOrder::AsProvided),
                dashed: false,
            });
        }
        series.push(Series2d {
            label: "initial design".into(),
            points: vec![INITIAL_DESIGN],
            color: NEUTRAL_COLOR,
            // A cross marks the exact position, as in DesignOptPy.
            style: SeriesStyle::ScatterShape(MarkerShape::Cross),
            dashed: false,
        });
        let plot = diagnostic_svg(
            &series,
            &[],
            &[],
            &FigureOptions {
                title: format!("{}: component requirement spaces", rule.as_str()),
                ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
            },
            &AxesOptions {
                x_label: "$x_1$".into(),
                y_label: "$x_2$".into(),
                x_limits: Some((DESIGN_SPACE.0[0], DESIGN_SPACE.1[0])),
                y_limits: Some((DESIGN_SPACE.0[1], DESIGN_SPACE.1[1])),
                equal_aspect: Some(true),
                // One entry per row, as in DesignOptPy: the long entry of the product box would
                // otherwise share a row with the initial design.
                legend_columns: Some(1),
                ..AxesOptions::default()
            },
        )?;
        out.write_svg("ellipses_and_components.svg", &plot)?;
        if !result.iterations.is_empty() {
            for view in sso_metric_views(
                &component_run_history(&result)?,
                &SsoMetricOptions::default(),
            )? {
                out.write_svg(&format!("{}.svg", view.name), &view.plot)?;
            }
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // The results file is the last result file: the checked inputs, the box of the sampling boxes, and the
    // measures. The component measures are unavailable as a whole when one of them is unavailable. A
    // `--no-save` run builds and checks it and writes nothing.
    out.write_results(
        json!({
            "performance_ellipse": ellipse_row(&ellipses.performance_ellipse),
            "physical_feasibility_ellipse": ellipse_row(&ellipses.physical_feasibility_ellipse),
            "design_space": bounds_record(&design_space),
            "initial_design": numbers(INITIAL_DESIGN),
            "requirement_space": rule.as_str(),
            "component_indices": settings.component_indices,
            "iterations_per_phase": settings.iterations_per_phase,
            "number_samples": settings.number_samples,
            "growth_rate": number(settings.growth_rate),
            "seed": settings.seed,
        }),
        json!({
            "sampling_box": {"lower": numbers(lower), "upper": numbers(upper)},
            "component_measures": measures
                .as_ref()
                .map_or_else(unavailable, |values| numbers(values.iter().copied())),
            "product_measure": optional_number(result.final_measure),
            "termination_reason": component_reason_text(result.termination_reason),
        }),
    )?;
    out.finish()
}
