//! Compare box, planar-trimming, and corner-removal solution spaces of the heights of a bead-slide curve.
//!
//! The study minimizes the travel time of a frictionless bead over the heights of a curve, solves the
//! analytical reference, the cycloid, and searches a box solution space and two component solution
//! spaces around the numerical minimum-time curve ([`designopt_examples::bead_slide_solution_spaces`]).
//! A component region can follow the shape of the good designs, so its measure can exceed the box
//! measure; the printed ratios to the box show this gain. The regions come from finite samples and
//! certify nothing.
//!
//! From `designoptrs`, run `cargo run --release -p designopt-examples --bin application_bead_slide_solution_spaces`.
//! A call without options runs the full study of `BeadSlideStudyOptions::default()`: 15 heights,
//! 200 iterations per phase, and 100 samples per iteration. It is a long run.
//! For a fast first run with 20 iterations and 50 samples, add `-- --fast-first-run`.
//!
//! A plain run saves into a new run folder `RESULTS/application_bead_slide_solution_spaces/YYYY-MM-DD_HH-MM-SS`
//! below the current folder: `Console Output.txt`, the summary figures `minimum_time_curve.svg`,
//! `box_solution_space_curve.svg`, and `component_solution_space_<j>.svg` (one per component), the
//! comparison views in `ResultsComparison`, the metric views of each search (the case figures) in
//! `ResultsBox`, `ResultsPlanarTrimming`, and `ResultsCornerRemoval`, and `Results.json` (the settings
//! and the numerical outcomes). At its end, the run opens the figure index. `--no-case-figures` skips
//! the case figures, `--seed S` replaces the seed 4 of the searches, `--no-show` saves without opening
//! the index, `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as the parent of
//! the run folder. `--help` lists the options.
//! The other settings keep their study values; change them in `BeadSlideStudyOptions` in code.
//! The searches use `ChaCha8Rng::seed_from_u64(seed)`, so the regions and the printed measures depend
//! on the seed.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Instant;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::bead_slide_solution_spaces::{
    BeadSlideStudy, BeadSlideStudyOptions, METHOD_LABELS, run_bead_slide_study_with_progress,
};
use designopt_examples::lesson_records::{bounds_record, box_reason_text, component_reason_text};
use designopt_examples::run_results::{
    number, numbers, optional_count, optional_number, unavailable,
};
use designopt_examples::sso_figures::{
    box_run_history, component_run_history, region_outline_2d, region_slice,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, height_below_title, say};
use designopt_plotting::style::{
    BLUE, CYAN, FigureColumn, FigureShape, NEUTRAL_COLOR, PHASE_COLOR, PURPLE,
};
use designopt_plotting::{
    AxesOptions, BoxSceneStyle, Camera3d, CoordinateOrder, FigureOptions, NamedPlot, ReferenceLine,
    SceneLegendEntry, SceneSymbol, Series2d, SeriesStyle, SsoComparisonOptions, SsoComparisonRun,
    SsoMetricOptions, SvgPlot, Triangle3d, box_scene, diagnostic_svg, scene3d_svg,
    sso_comparison_views, sso_metric_views, svg_grid_with_title,
};
use designopt_regions::Region;
use designopt_sso::components::ComponentOptimizationResult;
use serde_json::json;

/// The colors of the box, planar trimming, and corner removal: item colors, never the green or red of
/// good and bad designs.
const METHOD_COLORS: [[u8; 3]; 3] = [BLUE, PURPLE, CYAN];

/// Command-line inputs: the study options, the run options, and the case-figure choice.
struct Arguments {
    options: BeadSlideStudyOptions,
    run: RunOptions,
    /// Save the metric views of each search. Default: true; a run without a folder saves no figure.
    case_figures: bool,
}

/// Read the options from the command line. Reading creates no file.
///
/// `--fast-first-run` sets the small budgets wherever it appears; `--seed S` replaces the seed. The run
/// options `--no-show`, `--no-save`, and `--output DIRECTORY` go to [`RunOptions`]. `--help` prints the
/// options and returns `None`. Return an input error for an unknown option, a missing value, or a seed
/// that does not parse.
fn arguments() -> Result<Option<Arguments>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mut options = if inputs.iter().any(|input| input == "--fast-first-run") {
        BeadSlideStudyOptions::fast_first_run()
    } else {
        BeadSlideStudyOptions::default()
    };
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut case_figures = true;
    let mut inputs = inputs.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                let defaults = BeadSlideStudyOptions::default();
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Bead-slide solution-space study\n\n\
                     --fast-first-run    Use the small budgets of BeadSlideStudyOptions::fast_first_run() (20 iterations, 50 samples)\n\
                     --seed S            Seed of the generator of every search (default {})\n\
                     --no-case-figures   Skip the metric views of each search (ResultsBox, ResultsPlanarTrimming, ResultsCornerRemoval)\n\
                     --no-show           Save the run folder, but do not open the figure index\n\
                     --no-save           Write no file (no run folder, figures, or Results.json)\n\
                     --output DIRECTORY  Create the run folder below DIRECTORY instead of RESULTS",
                    defaults.seed
                );
                return Ok(None);
            }
            "--fast-first-run" => continue,
            "--no-case-figures" => {
                case_figures = false;
                continue;
            }
            "--seed" => {
                let value = inputs
                    .next()
                    .map(|value| value.to_string_lossy().into_owned())
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput("--seed requires a value".into())
                    })?;
                options.seed = value.parse().map_err(|_| {
                    DesignOptError::InvalidInput(format!(
                        "--seed cannot read the value {value:?}; use a nonnegative integer"
                    ))
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some(Arguments {
        options,
        run,
        case_figures,
    }))
}

/// Return the numerical error of a failed analytic check of this lesson.
fn failed_check(message: &str) -> DesignOptError {
    DesignOptError::Numerical(format!(
        "application_bead_slide_solution_spaces {message}; inspect the printed evidence"
    ))
}

/// Format a measure with four significant digits, or `unavailable`.
fn measure_text(measures: Option<&[f64]>, index: usize) -> String {
    measures.map_or("unavailable".to_string(), |values| {
        format_general(values[index], 4)
    })
}

/// Return the two curve series of the curve figures: the numerical minimum-time curve through its
/// nodes and the analytical cycloid. Both are references for the solution spaces, so they take the
/// neutral color; the markers and the dashes tell them apart without color.
fn curve_series(study: &BeadSlideStudy) -> Result<Vec<Series2d>> {
    let options = &study.options;
    let mut nodes = vec![[0.0, options.vertical_distance]];
    nodes.extend(
        study
            .node_positions
            .iter()
            .zip(&study.minimum_time_design)
            .map(|(&x, &h)| [x, h]),
    );
    nodes.push([options.horizontal_distance, 0.0]);
    let cycloid = study.cycloid.sample(options.interpolation_points)?;
    Ok(vec![
        Series2d {
            label: format!(
                "numerical minimum-time curve, T = {:.4} s",
                study.minimum_time
            ),
            points: nodes,
            color: NEUTRAL_COLOR,
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
            dashed: false,
        },
        Series2d {
            label: format!("analytical cycloid, T = {:.4} s", study.cycloid_time),
            points: cycloid
                .rows()
                .into_iter()
                .map(|row| [row[0], row[1]])
                .collect(),
            color: NEUTRAL_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: true,
        },
    ])
}

/// Draw `minimum_time_curve` (the numerical curve and the cycloid) or, with `with_box`,
/// `box_solution_space_curve` (the same curves and one box interval per height).
fn curve_figure(study: &BeadSlideStudy, with_box: bool) -> Result<SvgPlot> {
    let mut series = curve_series(study)?;
    let title = if with_box {
        let candidate = &study.box_result.candidate_box;
        for (index, &x) in study.node_positions.iter().enumerate() {
            series.push(Series2d {
                label: if index == 0 {
                    "box solution space: one interval per height".into()
                } else {
                    String::new()
                },
                points: vec![[x, candidate.lower()[index]], [x, candidate.upper()[index]]],
                color: METHOD_COLORS[0],
                style: SeriesStyle::Line(CoordinateOrder::AsProvided),
                dashed: false,
            });
        }
        format!(
            "Numerical time {} s; travel-time limit {} s",
            format_general(study.minimum_time, 4),
            format_general(study.travel_time_limit, 4)
        )
    } else {
        format!(
            "Numerical time {} s; cycloid time {} s",
            format_general(study.minimum_time, 4),
            format_general(study.cycloid_time, 4)
        )
    };
    diagnostic_svg(
        &series,
        &[],
        &[ReferenceLine::Horizontal {
            value: 0.0,
            label: "end height".into(),
            color: PHASE_COLOR,
        }],
        &FigureOptions {
            title,
            ..FigureOptions::default()
        },
        &AxesOptions {
            x_label: "horizontal distance x (m)".into(),
            y_label: "height h (m)".into(),
            x_limits: Some((0.0, study.options.horizontal_distance)),
            ..AxesOptions::default()
        },
    )
}

/// Join pieces of one method into one series: each piece is a polyline, and a record with a missing
/// height breaks the line between two pieces, so one method keeps one legend entry.
fn joined_series(
    label: &str,
    pieces: Vec<Vec<[f64; 2]>>,
    color: [u8; 3],
    dashed: bool,
) -> Series2d {
    let mut points: Vec<[f64; 2]> = Vec::new();
    for (index, piece) in pieces.into_iter().enumerate() {
        if index > 0
            && let Some(&[x, _]) = points.last()
        {
            points.push([x, f64::NAN]);
        }
        points.extend(piece);
    }
    Series2d {
        label: label.into(),
        points,
        color,
        style: SeriesStyle::Line(CoordinateOrder::AsProvided),
        dashed,
    }
}

/// Draw `component_solution_space_<j>`: the box of the heights of component `index` and its planar and
/// corner regions.
///
/// One height gives three rows: the box interval (row 0, dashed), the planar intervals (row 1), and the
/// corner intervals (row 2), from `region_slice` with the step 0.001, in a landscape figure. Two heights give the
/// box outline (dashed) and the outlines of the two regions from `region_outline_2d` with the step 0.01. Three
/// heights give a 3D scene with the box edges and the two regions as translucent surfaces from `region_slice` with
/// the step 0.05. Two and three heights share one scale (metres), so they take a 480 x 480 square figure: a title
/// band inside the square names the component, and the view below it gives the measures. The regions are drawn
/// from classified grids, so their boundaries are approximate.
fn component_figure<'a>(study: &'a BeadSlideStudy, index: usize) -> Result<SvgPlot> {
    let group = &study.component_indices[index];
    let candidate = &study.box_result.candidate_box;
    let lower: Vec<f64> = group.iter().map(|&h| candidate.lower()[h]).collect();
    let upper: Vec<f64> = group.iter().map(|&h| candidate.upper()[h]).collect();
    let region = |result: &'a ComponentOptimizationResult| -> Result<&'a Region> {
        result.candidate_regions.get(index).ok_or_else(|| {
            DesignOptError::InvalidInput(
                "a component result must hold one region for each component".into(),
            )
        })
    };
    let regions = [region(&study.planar_result)?, region(&study.corner_result)?];
    let labels: Vec<String> = group.iter().map(|h| format!("h{} (m)", h + 1)).collect();
    let title = format!(
        "Component {}: box {}, planar trimming {}, corner removal {}",
        index + 1,
        format_general(study.box_measures[index], 4),
        measure_text(study.planar_measures.as_deref(), index),
        measure_text(study.corner_measures.as_deref(), index)
    );
    // Two or three heights: a square figure. Its view holds one short title line, so the component name goes into a
    // grid title band inside the square, and the measures stay the view title.
    let square = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    let (name, measures) = title
        .split_once(": ")
        .map_or((title.as_str(), ""), |(name, measures)| (name, measures));
    let below_name = || -> Result<FigureOptions> {
        Ok(FigureOptions {
            title: measures.into(),
            height: height_below_title([square.width, square.height], square.title_font_size)?,
            ..square.clone()
        })
    };
    match group.len() {
        1 => {
            let mut series = vec![joined_series(
                METHOD_LABELS[0],
                vec![vec![[lower[0], 0.0], [upper[0], 0.0]]],
                METHOD_COLORS[0],
                true,
            )];
            for (row, region) in regions.iter().enumerate() {
                let height = (row + 1) as f64;
                let pieces = region_slice(region, None, 0.001)?
                    .intervals
                    .into_iter()
                    .map(|[low, high]| vec![[low, height], [high, height]])
                    .collect();
                series.push(joined_series(
                    METHOD_LABELS[row + 1],
                    pieces,
                    METHOD_COLORS[row + 1],
                    false,
                ));
            }
            diagnostic_svg(
                &series,
                &[],
                &[],
                &FigureOptions {
                    title,
                    ..FigureOptions::default()
                },
                &AxesOptions {
                    x_label: labels[0].clone(),
                    y_label: "row: 0 box, 1 planar trimming, 2 corner removal".into(),
                    y_limits: Some((-0.5, 2.5)),
                    ..AxesOptions::default()
                },
            )
        }
        2 => {
            let outline = vec![
                [lower[0], lower[1]],
                [upper[0], lower[1]],
                [upper[0], upper[1]],
                [lower[0], upper[1]],
                [lower[0], lower[1]],
            ];
            let mut series = vec![joined_series(
                METHOD_LABELS[0],
                vec![outline],
                METHOD_COLORS[0],
                true,
            )];
            for (row, region) in regions.iter().enumerate() {
                series.push(joined_series(
                    METHOD_LABELS[row + 1],
                    region_outline_2d(region, 0.01)?,
                    METHOD_COLORS[row + 1],
                    false,
                ));
            }
            let view = diagnostic_svg(
                &series,
                &[],
                &[],
                &below_name()?,
                &AxesOptions {
                    x_label: labels[0].clone(),
                    y_label: labels[1].clone(),
                    ..AxesOptions::default()
                },
            )?;
            svg_grid_with_title(&[view], 1, name, square.title_font_size)
        }
        _ => {
            // `box_scene` draws solid edges, so the box legend symbol is a line.
            let mut scene = box_scene(
                &lower,
                &upper,
                None,
                &BoxSceneStyle {
                    color: METHOD_COLORS[0],
                    alpha: 0.0,
                    line_width: 1.5,
                },
            )?;
            for (row, (region, opacity)) in regions.iter().zip([0.25, 0.35]).enumerate() {
                let slice = region_slice(region, None, 0.05)?;
                scene
                    .triangles
                    .extend(slice.faces.iter().map(|face| Triangle3d {
                        points: face.map(|vertex| slice.vertices[vertex]),
                        color: METHOD_COLORS[row + 1],
                        opacity,
                        closed_surface: slice.closed_surface,
                    }));
            }
            scene.legend = METHOD_LABELS
                .iter()
                .zip(METHOD_COLORS)
                .zip([
                    SceneSymbol::Line,
                    SceneSymbol::Surface,
                    SceneSymbol::Surface,
                ])
                .map(|((label, color), symbol)| SceneLegendEntry {
                    label: (*label).into(),
                    color,
                    symbol,
                    count: false,
                })
                .collect();
            let view = scene3d_svg(
                &scene,
                &Camera3d {
                    axis_labels: [labels[0].clone(), labels[1].clone(), labels[2].clone()],
                    ..Default::default()
                },
                &below_name()?,
                &AxesOptions::default(),
            )?;
            svg_grid_with_title(&[view], 1, name, square.title_font_size)
        }
    }
}

/// Return the comparison views of the three searches, named `ResultsComparison/<view>`, and, with
/// `case_figures`, the metric views of each search, named `ResultsBox/<view>`,
/// `ResultsPlanarTrimming/<view>`, and `ResultsCornerRemoval/<view>`. A search without retained
/// iterations has no history, so it gets no metric view, and the comparison needs all three.
fn history_figures(study: &BeadSlideStudy, case_figures: bool) -> Result<Vec<NamedPlot>> {
    let histories = [
        (!study.box_result.iterations.is_empty())
            .then(|| box_run_history(&study.box_result))
            .transpose()?,
        (!study.planar_result.iterations.is_empty())
            .then(|| component_run_history(&study.planar_result))
            .transpose()?,
        (!study.corner_result.iterations.is_empty())
            .then(|| component_run_history(&study.corner_result))
            .transpose()?,
    ];
    let mut figures = Vec::new();
    if case_figures {
        let folders = [
            "ResultsBox",
            "ResultsPlanarTrimming",
            "ResultsCornerRemoval",
        ];
        for (history, folder) in histories.iter().zip(folders) {
            let Some(history) = history else { continue };
            for view in sso_metric_views(history, &SsoMetricOptions::default())? {
                figures.push(NamedPlot {
                    name: format!("{folder}/{}", view.name),
                    plot: view.plot,
                });
            }
        }
    }
    if let [Some(box_history), Some(planar), Some(corner)] = histories {
        let run = |history, index: usize| SsoComparisonRun {
            history,
            label: Some(METHOD_LABELS[index].into()),
            color: Some(METHOD_COLORS[index]),
            marker: None,
            line_dash: None,
        };
        for view in sso_comparison_views(
            &[run(box_history, 0)],
            &[run(planar, 1), run(corner, 2)],
            &SsoComparisonOptions::default(),
        )? {
            figures.push(NamedPlot {
                name: format!("ResultsComparison/{}", view.name),
                plot: view.plot,
            });
        }
    }
    Ok(figures)
}

/// Save one figure below the run folder. A name such as `ResultsBox/TotalMeasure` holds `/` for a
/// subfolder; each part is joined on its own, so the printed path keeps the separator of the platform.
fn write_figure(out: &RunOutput, name: &str, plot: &SvgPlot) -> Result<()> {
    let mut parts: Vec<&str> = name.split('/').collect();
    let stem = parts.pop().unwrap_or_default();
    let mut file_name: PathBuf = parts.into_iter().collect();
    file_name.push(format!("{stem}.svg"));
    out.write_svg(&file_name.to_string_lossy(), plot)
}

/// Run the study, print each line as it occurs, check the analytic facts, and save the figures.
///
/// Reference results: the straight-line time `sqrt(2*(H^2 + V^2)/(g*V))` (1.42857 s for the defaults);
/// the numerical minimum time between the cycloid time (about 1.1398 s) and the straight-line time;
/// box, planar-trimming, and corner-removal regions whose measures and ratios the study prints. The
/// binary returns an error when the straight-line time differs from its formula by more than `1e-9`
/// relative, when the minimum time lies outside `[cycloid time, straight-line time]`, or when the three
/// searches do not record the same seed. Limits: the regions come from finite samples and certify
/// nothing; with fixed iteration counts, the termination reason describes only the last batch.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let options = &arguments.options;
    // Check the settings before the start lines and before any folder is created.
    options.validate()?;
    // The study prints its own iteration lines through the progress callbacks, so the run logger keeps
    // the default threshold `Warn`: INFO records would repeat those lines.
    let out = arguments.run.start()?;
    say!(
        out,
        "Bead-slide study: H {} m, V {} m, {} heights, {} grid points, {} fixed iterations per phase, \
         {} samples per iteration, growth rate {}, groups of at most {} heights, {} to {} padding rows, seed {}.",
        options.horizontal_distance,
        options.vertical_distance,
        options.number_heights,
        options.interpolation_points,
        options.iterations_per_phase,
        options.number_samples,
        options.growth_rate,
        options.component_group_size,
        options.minimum_padding,
        options.maximum_padding,
        options.seed
    );
    say!(out, "Fast first run: add -- --fast-first-run");
    let study = run_bead_slide_study_with_progress(options, &mut |line| {
        say!(out, "{line}");
        Ok(())
    })?;

    // Analytic checks: the exact straight line, the time order, and the common random numbers.
    let (horizontal, vertical) = (options.horizontal_distance, options.vertical_distance);
    let exact = (2.0 * (horizontal * horizontal + vertical * vertical)
        / (designopt_examples::bead::BEAD_GRAVITY * vertical))
        .sqrt();
    if (study.straight_line_time - exact).abs() > 1e-9 * exact {
        return Err(failed_check(
            "found a straight-line time that differs from sqrt(2*(H^2 + V^2)/(g*V))",
        ));
    }
    if !(study.cycloid_time <= study.minimum_time && study.minimum_time <= study.straight_line_time)
    {
        return Err(failed_check(
            "found a minimum time outside [cycloid time, straight-line time]",
        ));
    }
    let seeds = [
        &study.box_result.random_provenance,
        &study.planar_result.random_provenance,
        &study.corner_result.random_provenance,
    ]
    .map(|provenance| provenance.as_ref().map(|record| record.seed));
    if seeds != [Some(options.seed); 3] {
        return Err(failed_check(
            "found searches that do not record the same seed",
        ));
    }

    // Figures: the summary figures, the comparison views, and the case figures.
    if out.folder().is_some() {
        out.write_svg("minimum_time_curve.svg", &curve_figure(&study, false)?)?;
        out.write_svg("box_solution_space_curve.svg", &curve_figure(&study, true)?)?;
        for index in 0..study.component_indices.len() {
            out.write_svg(
                &format!("component_solution_space_{}.svg", index + 1),
                &component_figure(&study, index)?,
            )?;
        }
        for figure in history_figures(&study, arguments.case_figures)? {
            write_figure(&out, &figure.name, &figure.plot)?;
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // The results file is the last result file. A `--no-save` run builds and checks it and writes nothing.
    // `settings` holds the study settings after the defaults; an unset travel-time
    // limit or minimum-time budget is the unavailable tag. `results` holds numbers, text, and Booleans only; the
    // study record keeps the mapping, the solver results, and the regions. A box `final_measure` that is not
    // finite and an unavailable component measure are the unavailable tag.
    let evidence = &study.cycloid_evidence;
    let measures = |values: &Option<Vec<f64>>| {
        values
            .as_ref()
            .map_or_else(unavailable, |values| numbers(values.iter().copied()))
    };
    let component_search = |result: &ComponentOptimizationResult| {
        json!({
            "termination_reason": component_reason_text(result.termination_reason),
            "final_measure": optional_number(result.final_measure),
        })
    };
    out.write_results(
        json!({
            "horizontal_distance": number(options.horizontal_distance),
            "vertical_distance": number(options.vertical_distance),
            "number_heights": options.number_heights,
            "interpolation_points": options.interpolation_points,
            "travel_time_limit": optional_number(options.travel_time_limit),
            "minimum_time_evaluation_budget": optional_count(options.minimum_time_evaluation_budget),
            "iterations_per_phase": options.iterations_per_phase,
            "number_samples": options.number_samples,
            "growth_rate": number(options.growth_rate),
            "component_group_size": options.component_group_size,
            "minimum_padding": options.minimum_padding,
            "maximum_padding": options.maximum_padding,
            "reference_endpoint_tolerance": number(options.reference_endpoint_tolerance),
            "case_figures": arguments.case_figures,
            "seed": options.seed,
        }),
        json!({
            "node_positions": numbers(study.node_positions.iter().copied()),
            "design_space": bounds_record(&study.design_space),
            "component_indices": study.component_indices,
            "straight_line_design": numbers(study.straight_line_design.iter().copied()),
            "straight_line_time": number(study.straight_line_time),
            "travel_time_limit": number(study.travel_time_limit),
            "minimum_time_design": numbers(study.minimum_time_design.iter().copied()),
            "minimum_time": number(study.minimum_time),
            "minimum_time_status": study.minimum_time_result.optimization.status.as_str(),
            "minimum_time_evaluations": study.minimum_time_result.number_of_evaluations,
            "cycloid_time": number(study.cycloid_time),
            "cycloid_evidence": {
                "termination": evidence.termination.as_str(),
                "iterations": evidence.iterations,
                "function_evaluations": evidence.function_evaluations,
                "angle": number(evidence.angle),
                "angle_residual": number(evidence.angle_residual),
                "radius": optional_number(evidence.radius),
                "endpoint_residual": evidence.endpoint_residual.map_or_else(unavailable, numbers),
                "failed_checks": evidence
                    .failed_checks
                    .iter()
                    .map(|check| check.as_str())
                    .collect::<Vec<_>>(),
                "max_function_evaluations": optional_count(evidence.max_function_evaluations),
                "endpoint_tolerance": number(evidence.endpoint_tolerance),
            },
            "box": bounds_record(&study.box_result.candidate_box),
            "box_search": {
                "termination_reason": box_reason_text(study.box_result.termination_reason),
                "final_measure": optional_number(
                    Some(study.box_result.final_measure).filter(|measure| measure.is_finite())
                ),
            },
            "planar_search": component_search(&study.planar_result),
            "corner_search": component_search(&study.corner_result),
            "box_measures": numbers(study.box_measures.iter().copied()),
            "planar_measures": measures(&study.planar_measures),
            "corner_measures": measures(&study.corner_measures),
            "planar_measure_ratio": optional_number(study.planar_measure_ratio),
            "corner_measure_ratio": optional_number(study.corner_measure_ratio),
        }),
    )?;
    out.finish()
}
