//! Plot the retained checks of a multidisciplinary design optimization run.
//!
//! One discipline row counts one evaluated sample. The horizontal distance
//! between observations includes inner solves, retries and derivative work.
//! Separate marks avoid inferring progress between retained observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{Architecture, CoordinationResult, MdoResult, Work};
use designopt_plotting::{
    AxesOptions, AxisScale, FigureOptions, ReferenceLine, Series2d, SeriesStyle, SvgPlot,
    diagnostic_svg_with_note,
    style::{BLUE, GOOD_COLOR, MarkerShape, NEUTRAL_COLOR, darker_color},
    svg_grid,
};

struct Check {
    number: usize,
    discipline_rows: usize,
    scaled_error: f64,
    feasible: bool,
    objective_value: f64,
}

// Each example imports this module but only uses one of its entry points.
#[allow(dead_code)]
/// Draw agreement checks and any improvements in verified feasible cost.
///
/// Use a short model name to distinguish runs on different problems.
/// The supplied live or archived result provides all samples. The cost panel
/// includes the first and best feasible trials even if history was disabled.
///
/// # Errors
/// Returns a plotting error if the records exceed the figure limits.
pub fn plot_progress(model: &str, result: &MdoResult) -> Result<SvgPlot> {
    let trials: Vec<_> = result
        .history
        .iter()
        .chain(&result.first_feasible)
        .chain(&result.best_feasible)
        .chain(&result.final_observation)
        .map(|t| Check {
            number: t.number,
            discipline_rows: t.discipline_rows,
            scaled_error: t.scaled_error,
            feasible: t.feasible,
            objective_value: t.objective_value,
        })
        .collect();
    let feedback = result.architecture == Architecture::Mdf;
    let (threshold, label) = if feedback {
        (result.settings.analysis.tolerance, "Feedback tolerance")
    } else {
        (result.tolerance, "Agreement tolerance")
    };
    plot(
        model,
        result.architecture.as_str(),
        &result.work,
        threshold,
        label,
        trials,
        &[],
    )
}

/// Draw agreement and cost from distributed system checks.
#[allow(dead_code)]
pub fn plot_coordination_progress(model: &str, result: &CoordinationResult) -> Result<SvgPlot> {
    let trials: Vec<_> = result
        .history
        .iter()
        .chain(&result.first_feasible)
        .chain(&result.best_feasible)
        .chain(&result.final_observation)
        .map(|t| Check {
            number: t.number,
            discipline_rows: t.discipline_rows,
            scaled_error: t.scaled_error,
            feasible: t.feasible,
            objective_value: t.objective_value,
        })
        .collect();
    // A tighter projection starts another search. The apparent jumps in
    // agreement can occur at these restarts, even near a local solution.
    let mut previous = None;
    let mut transitions = Vec::new();
    for check in &result.history {
        if let Some(value) = check
            .decisions
            .iter()
            .find(|d| d.label == "relaxation")
            .and_then(|d| d.values.first())
        {
            if previous.is_some_and(|v| v != *value) {
                transitions.push(check.discipline_rows.to_string());
            }
            previous = Some(*value);
        }
    }
    plot(
        model,
        result.architecture.as_str(),
        &result.work,
        result.options.tolerance,
        "Agreement tolerance",
        trials,
        &transitions,
    )
}

fn plot(
    model: &str,
    architecture: &str,
    work: &Work,
    threshold: f64,
    label: &str,
    mut trials: Vec<Check>,
    transitions: &[String],
) -> Result<SvgPlot> {
    trials.sort_by_key(|trial| trial.number);
    trials.dedup_by_key(|trial| trial.number);

    let feasible = trials.iter().filter(|t| t.feasible).count();
    let count = trials.len();
    let first_check = trials.first().map_or(0, |t| t.discipline_rows);
    let last_check = trials.last().map_or(0, |t| t.number);
    let first_feasible = trials.iter().find(|t| t.feasible);
    let first_row = first_feasible.map_or(0, |t| t.discipline_rows);
    let final_only = feasible == 1 && first_feasible.is_some_and(|t| t.number == last_check);
    let trend = match (trials.first(), trials.last()) {
        (Some(a), Some(b)) if a.scaled_error.is_finite() && b.scaled_error.is_finite() => {
            let rises = trials
                .windows(2)
                .filter(|pair| {
                    pair[1].scaled_error.is_finite() && pair[1].scaled_error > pair[0].scaled_error
                })
                .count();
            let met = if b.scaled_error <= threshold {
                "met"
            } else {
                "exceeded"
            };
            let changes = match rises {
                0 => "It never increased between consecutive checks.".into(),
                1 => "It increased once between consecutive checks.".into(),
                _ => format!("It increased between consecutive checks {rises} times."),
            };
            let value = |x: f64| {
                if (0.001..10000.).contains(&x) {
                    format!(
                        "{x:.precision$}",
                        precision = (3. - x.log10().floor()) as usize
                    )
                } else {
                    format!("{x:.3e}")
                }
            };
            format!(
                "Scaled error started at {} and ended at {}. {changes} The last error {met} the {threshold:e} tolerance.",
                value(a.scaled_error),
                value(b.scaled_error)
            )
        }
        _ => String::new(),
    };
    let near_miss = trials
        .iter()
        .find(|t| !t.feasible && t.scaled_error <= threshold)
        .map_or(0, |t| t.discipline_rows);
    let mut errors = [Vec::new(), Vec::new()];
    let mut improvements = Vec::new();
    let mut best_row = 0;
    let mut best = f64::INFINITY;
    for trial in trials {
        let work = trial.discipline_rows as f64;
        if trial.scaled_error.is_finite() {
            errors[usize::from(trial.feasible)].push([work, trial.scaled_error]);
        }
        if trial.feasible && trial.objective_value < best {
            best = trial.objective_value;
            best_row = trial.discipline_rows;
            improvements.push([work, best]);
        }
    }

    let method = format!("{model} · {}", architecture.to_ascii_uppercase());
    let rows = work.total();
    let end = (rows as f64 * 1.04 / 10.).ceil().max(1.) * 10.;
    let work_axis = AxesOptions {
        x_label: "Cumulative discipline rows".into(),
        x_limits: Some((0.0, end)),
        ..Default::default()
    };
    let largest = errors
        .iter()
        .flatten()
        .map(|p| p[1])
        .fold(threshold, f64::max);
    let logarithmic = threshold > 0.0 && largest > 100.0 * threshold;
    let (scale, limits) = if logarithmic {
        (
            AxisScale::SymmetricLog {
                linear_threshold: threshold,
            },
            Some((-0.4 * threshold, (largest * 2.0).min(f64::MAX))),
        )
    } else if largest > 0.0 {
        (
            AxisScale::Linear,
            Some((-0.06 * largest, (largest * 1.15).min(f64::MAX))),
        )
    } else {
        (AxisScale::Linear, None)
    };
    let checks = if count == 1 { "check" } else { "checks" };
    let title = if work.exhausted {
        let cap = work.max_discipline_rows.unwrap_or(rows);
        format!("{method} / {count} retained {checks} at the {cap}-row limit")
    } else {
        format!("{method} / Agreement at {count} retained {checks}")
    };
    let inside = errors[0].iter().filter(|p| p[1] <= threshold).count();
    let note = if count == 0 {
        "No completed checks retained. No verified feasible cost.".into()
    } else if errors[0].len() + errors[1].len() < count {
        "Unavailable errors are omitted. Marks can overlap.".into()
    } else if inside > 0 && architecture == "mdf" {
        "Meeting the feedback tolerance alone does not ensure feasibility. Marks can overlap."
            .into()
    } else if inside == 1 {
        format!(
            "Row {near_miss} met tolerance but failed a bound or constraint. Marks can overlap."
        )
    } else if inside > 1 {
        format!(
            "{inside} checks met the tolerance but failed bounds or constraints. Marks can overlap."
        )
    } else if feasible == 0 {
        "No feasible check. Marks can overlap and may include solver probes.".into()
    } else if !transitions.is_empty() {
        let changes = match transitions {
            [row] => format!("after row {row}"),
            [a, b] => format!("after rows {a} and {b}"),
            _ => "in stages".into(),
        };
        format!("Tighter relaxation {changes}. Feasibility also requires bounds and constraints.")
    } else if first_check as f64 > 0.25 * rows as f64 {
        format!(
            "First check at row {first_check}. Marks can overlap. Feasibility also requires bounds and constraints."
        )
    } else {
        "Marks can overlap. Feasibility also requires bounds and constraints.".into()
    };
    let series: Vec<_> = errors
        .into_iter()
        .enumerate()
        .filter(|(_, points)| !points.is_empty())
        .map(|(i, points)| Series2d {
            label: if i == 0 {
                "Infeasible".into()
            } else {
                "Feasible".into()
            },
            color: if i == 0 {
                darker_color(BLUE, 0.8)
            } else {
                GOOD_COLOR
            },
            style: SeriesStyle::ScatterShape(if i == 0 {
                MarkerShape::Circle
            } else {
                MarkerShape::Square
            }),
            points,
            dashed: false,
        })
        .collect();
    let agreement = diagnostic_svg_with_note(
        &series,
        &[],
        &[ReferenceLine::Horizontal {
            value: threshold,
            label: label.into(),
            color: NEUTRAL_COLOR,
        }],
        &FigureOptions {
            title,
            ..Default::default()
        },
        &AxesOptions {
            y_label: "Maximum scaled error".into(),
            y_scale: scale,
            y_limits: limits,
            ..work_axis.clone()
        },
        &note,
    )?;

    let Some(&[_, high]) = improvements.first() else {
        return Ok(agreement);
    };

    let single = improvements.len() == 1;
    let offset = high > best && high - best < 0.001 * high.abs();
    let value = if best == 0. || (1e-4..1e7).contains(&best.abs()) {
        format!("{best:.8}")
    } else {
        format!("{best:.6e}")
    };
    let shown = improvements.len();
    let cost_note = if final_only {
        format!("Only the final retained check was feasible. Cost {value} at row {best_row}.")
    } else if single {
        format!("First feasible at row {first_row}. Its cost of {value} remained the best.")
    } else {
        format!("First feasible at row {first_row}. Best cost {value} at row {best_row}.")
    };
    let label = if offset {
        for p in &mut improvements {
            p[1] -= best;
        }
        "Cost above best"
    } else {
        "Cost"
    };
    let margin = if high > best {
        high * 0.1 - best * 0.1
    } else {
        high.abs().max(1.0) * 0.1
    };
    let (lo, hi) = if offset {
        (0., high - best)
    } else {
        (best, high)
    };
    let cost = diagnostic_svg_with_note(
        &[Series2d {
            label: String::new(),
            points: improvements,
            color: GOOD_COLOR,
            style: SeriesStyle::ScatterShape(MarkerShape::Square),
            dashed: false,
        }],
        &[],
        &[],
        &FigureOptions {
            title: if feasible == 1 {
                format!("{method} / One retained feasible check")
            } else if single {
                format!("{method} / Best cost among {feasible} retained feasible checks")
            } else {
                format!(
                    "{method} / {shown} successive best costs in {feasible} retained feasible checks"
                )
            },
            ..Default::default()
        },
        &AxesOptions {
            y_label: label.into(),
            y_limits: Some(((lo - margin).max(f64::MIN), (hi + margin).min(f64::MAX))),
            ..work_axis
        },
        &cost_note,
    )?;
    let mut figure = svg_grid(&[agreement, cost], 2)?;
    // The grid exposes the panel titles. Describe the numerical evidence
    // in the parent image so it is available without inspecting markers.
    if let Some(end) = figure.svg.find("</title>") {
        let stages = if transitions.is_empty() {
            ""
        } else {
            " Marks can overlap. Error can level off during a stage and jump when the relaxation tightens."
        };
        let description = format!(
            "<desc>{trend} {note}{stages} Checks may include solver probes. First feasible row {first_row}. Best cost {value} at row {best_row}.</desc>"
        );
        figure.svg.insert_str(end + "</title>".len(), &description);
    }
    Ok(figure)
}
