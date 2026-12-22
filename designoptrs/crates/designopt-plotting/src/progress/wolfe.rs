//! Retained Wolfe tests on a line. Each panel classifies the same trials independently.
//!
//! The decrease test bounds the change from the starting objective. The curvature test
//! bounds the directional derivative. Ordinary Wolfe imposes only the lower slope limit.
//! Approximate Wolfe relaxes the change limit near a minimum, where subtraction loses
//! precision. At the first box boundary a search can accept sufficient decrease alone.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::line_search::{ACCEPTED_WIDTH, SELECTED_RING, WIDE_STEP_RATIO};
use super::{Captions, FigureKey, Placed, check_records, compose, entry, group, panel_options};
use crate::frame::{
    CountNote, Handle, ItemCount, Shape, marker_svg, number_form, vertical_axis_margin,
};
use crate::style::{BAD_COLOR, GOOD_COLOR, NEUTRAL_COLOR, darker_color, hex, item_color};
use crate::{Axis, AxisScale, Canvas, Decor, FigureOptions, Result, SvgPlot, invalid};
use std::fmt::Write;

/// One line evaluation. The first record gives the value and slope at step zero.
#[derive(Clone, Copy, Debug)]
pub struct WolfeTrial {
    /// Finite step along the direction. Each trial after the start has a positive step.
    pub step_size: f64,
    /// Measured objective. A missing or nonfinite observation omits the trial from both panels.
    pub objective_value: Option<f64>,
    /// Gradient dotted with the direction. A rejected barrier trial can lack a derivative.
    pub directional_derivative: Option<f64>,
    /// Largest objective change allowed by Armijo at this step, from `WolfeOptions::armijo_change`.
    pub armijo_change: f64,
}

impl WolfeTrial {
    fn observation(&self) -> Option<(f64, f64)> {
        let (value, slope) = (self.objective_value?, self.directional_derivative?);
        (value.is_finite() && slope.is_finite()).then_some((value, slope))
    }
}

/// A retained search and the limits from `WolfeOptions::limits` in designopt-point.
///
/// A bound acceptance uses the ordinary decrease test. A rejected approximate search
/// shows the relaxed limits. Supply the actual decision, since close trials can share a pixel.
#[derive(Clone, Copy, Debug)]
pub struct WolfeTrace<'a> {
    /// Start and at least one trial in evaluation order. An accepted trial is last.
    pub trials: &'a [WolfeTrial],
    /// Lower limit on the slope, from the curvature fraction and the starting slope.
    pub slope_lower: f64,
    /// Upper limit for the strong or approximate test. None for the ordinary test.
    pub slope_upper: Option<f64>,
    /// Allowed rise from the initial value for approximate Wolfe. None uses the Armijo line.
    pub relaxed_change: Option<f64>,
    /// "strong-wolfe", "wolfe", "approximate-wolfe", "bound-endpoint", or None on rejection.
    pub acceptance_condition: Option<&'a str>,
}

fn number(value: f64) -> String {
    number_form(value, |m, e| {
        let exponent = e.replace('−', "-");
        if m == "1" {
            format!("10^{exponent}")
        } else {
            format!("{m}×10^{exponent}")
        }
    })
}

// Keep the mark for each test visible inside the acceptance ring.
fn ring(x: f64, y: f64) -> String {
    format!(
        r#"<circle cx="{x:.2}" cy="{y:.2}" r="{SELECTED_RING}" fill="none" stroke="{}" stroke-width="{ACCEPTED_WIDTH}"/>"#,
        hex(GOOD_COLOR)
    )
}

/// Compare objective changes and slopes with the retained Wolfe limits.
///
/// The slope is the directional derivative along the search direction.
/// Each panel uses a circle for a pass and a cross for a failure. The ring marks the
/// accepted step in both panels. A missing value or slope omits the pair. The two panels
/// share the step scale. Each uses the requested width and height.
///
/// # Errors
///
/// Returns an input error for an invalid figure, incomplete start, invalid limits or
/// inconsistent decision, or a displayed magnitude above `1e307`.
pub fn wolfe_conditions_svg(trace: &WolfeTrace<'_>, figure: &FigureOptions) -> Result<SvgPlot> {
    figure.validate()?;
    check_records(trace.trials.len(), figure.max_points)?;
    let [start, trials @ .., last] = trace.trials else {
        return Err(invalid(
            "a Wolfe trace needs the start and at least one trial",
        ));
    };
    let Some((initial, slope)) = start.observation() else {
        return Err(invalid("the Wolfe start needs a finite value and slope"));
    };
    if start.step_size != 0.0
        || slope >= 0.0
        || trace.slope_lower > 0.0
        || trace.slope_lower < slope
        || trace.slope_upper.is_some_and(|x| x < 0.0)
        || trace
            .relaxed_change
            .is_some_and(|x| x < 0.0 || trace.slope_upper.is_none())
    {
        return Err(invalid("invalid Wolfe start or limits"));
    }
    let accepted = trace.acceptance_condition.is_some();
    let relaxed = trace.relaxed_change.is_some();
    let ordinary = trace.slope_upper.is_none();
    let decision = match trace.acceptance_condition {
        Some("strong-wolfe") if !ordinary && !relaxed => "Strong Wolfe",
        Some("wolfe") if ordinary => "Ordinary Wolfe",
        Some("approximate-wolfe") if relaxed => "Approximate Wolfe",
        Some("bound-endpoint") if ordinary => "Approximate Wolfe search",
        Some("bound-endpoint") if !relaxed => "Strong Wolfe search",
        None if relaxed => "Approximate Wolfe search",
        None if ordinary => "Ordinary Wolfe search",
        None => "Strong Wolfe search",
        _ => return Err(invalid("the Wolfe decision and limits disagree")),
    };
    let mut smallest = f64::INFINITY;
    let mut farthest = last;
    let mut omitted = 0;
    let check = |x: f64| {
        if x.abs() <= 1e307 {
            Ok(())
        } else {
            Err(invalid(
                "displayed Wolfe values must not exceed 1e307 in magnitude",
            ))
        }
    };
    for limit in [
        Some(slope),
        Some(trace.slope_lower),
        trace.slope_upper,
        trace.relaxed_change,
    ]
    .into_iter()
    .flatten()
    {
        check(limit)?;
    }
    for trial in trials.iter().chain([last]) {
        check(trial.step_size)?;
        if trial.step_size <= 0.0 {
            return Err(invalid("trial steps must be positive"));
        }
        smallest = smallest.min(trial.step_size);
        if trial.step_size > farthest.step_size {
            farthest = trial;
        }
        if !relaxed {
            check(trial.armijo_change)?;
            if trial.armijo_change > 0.0 {
                return Err(invalid("Armijo requires a decrease"));
            }
        }
        if let Some((value, derivative)) = trial.observation() {
            check(value - initial)?;
            check(derivative)?;
        } else {
            omitted += 1;
        }
    }
    let passes_decrease = |trial: &WolfeTrial, value: f64| {
        let change = value - initial;
        match trace.relaxed_change {
            Some(limit) => change <= limit,
            None => value < initial && change <= trial.armijo_change,
        }
    };
    let passes_slope = |v: f64| v >= trace.slope_lower && trace.slope_upper.is_none_or(|u| v <= u);
    let endpoint = trace.acceptance_condition == Some("bound-endpoint");
    let shown = trace.trials.len() - 1 - omitted;
    let mut decrease = 0;
    let mut curvature = 0;
    for t in &trace.trials[1..] {
        if let Some((f, v)) = t.observation() {
            decrease += usize::from(passes_decrease(t, f));
            curvature += usize::from(passes_slope(v));
        }
    }
    let mut title = decision.to_string();
    let mut notes = Vec::new();
    if accepted {
        let Some((value, derivative)) = last.observation() else {
            return Err(invalid("accepted Wolfe trial lacks evidence"));
        };
        if !passes_decrease(last, value) || (!endpoint && !passes_slope(derivative)) {
            return Err(invalid("accepted trial fails the recorded test"));
        }
        let step = number(last.step_size);
        if endpoint {
            write!(title, " accepted the step bound at {step}").unwrap();
            notes.push("Sufficient decrease allows a failed slope test at the bound.".to_owned());
        } else {
            write!(title, " accepted step {step}").unwrap();
        }
        if let Some(limit) = trace.relaxed_change {
            let change = value - initial;
            if value < initial && change <= last.armijo_change {
                return Err(invalid("the trial already satisfies ordinary Wolfe"));
            }
            let armijo = if last.armijo_change.is_finite() {
                format!("the Armijo limit of {}", number(last.armijo_change))
            } else {
                "the Armijo limit".to_owned()
            };
            notes.push(format!(
                "Change {} missed {armijo} but met the relaxed limit of {}.",
                number(change),
                number(limit)
            ));
        }
    } else {
        title.push_str(" rejected all trials");
        if shown > 0 {
            let test = if relaxed {
                "Relaxed change"
            } else {
                "Decrease"
            };
            let trials = if shown == 1 { "trial" } else { "trials" };
            notes.push(format!(
                "{test} test passed at {decrease} of {shown} {trials}."
            ));
            notes.push(format!(
                "Slope test passed at {curvature} of {shown} {trials}."
            ));
        }
    }
    let scale = if farthest.step_size > smallest * WIDE_STEP_RATIO {
        AxisScale::SymmetricLog {
            linear_threshold: smallest,
        }
    } else {
        AxisScale::Linear
    };
    let at = |step| scale.scaled(step).expect("finite step");
    let x = Axis {
        low: 0.0,
        high: at(farthest.step_size),
    };
    let change_limit = trace.relaxed_change.unwrap_or(farthest.armijo_change);
    let observations = trace.trials.iter().filter_map(WolfeTrial::observation);
    let changes = Axis::from_values(
        observations
            .clone()
            .map(|(f, _)| f - initial)
            .chain([change_limit]),
        None,
    );
    let slopes = Axis::from_values(
        observations
            .map(|(_, v)| v)
            .chain([trace.slope_lower])
            .chain(trace.slope_upper),
        None,
    );
    let text = figure.text();
    let left_margin = [changes, slopes]
        .into_iter()
        .map(|y| vertical_axis_margin(y, false, AxisScale::Linear, 1, text))
        .fold(0., f64::max);
    let size = (figure.width, figure.height);
    let counts = [ItemCount {
        items: "observations",
        shown: trace.trials.len() - omitted,
        nonfinite: omitted,
        nonpositive: 0,
        shared: true,
    }];
    let limit_color = item_color(3);
    let blue = item_color(0);
    let fail = darker_color(BAD_COLOR, 0.82);
    let mut key = vec![entry(
        "Start",
        Handle::Marker {
            color: NEUTRAL_COLOR,
            shape: Shape::Square,
        },
    )];
    if decrease > 0 || curvature > 0 {
        key.push(entry(
            "Pass",
            Handle::Marker {
                color: blue,
                shape: Shape::Circle,
            },
        ));
    }
    if decrease < shown || curvature < shown {
        key.push(entry(
            "Fail",
            Handle::Marker {
                color: fail,
                shape: Shape::Cross,
            },
        ));
    }
    key.push(entry(
        "Limit",
        Handle::Line {
            color: limit_color,
            width: 1.6,
            dash: Some("5 3"),
            marker: None,
            open: false,
        },
    ));
    if accepted {
        key.push(entry(
            "Accepted",
            Handle::Mark {
                markup: ring(0., 0.),
                half_height: SELECTED_RING + 1.0,
            },
        ));
    }
    let mut panels = Vec::new();
    for (row, y) in [changes, slopes].into_iter().enumerate() {
        let top = row == 0;
        let label = if top {
            "Objective change"
        } else {
            "Search-line slope"
        };
        let (panel, mut axes) = panel_options(
            figure,
            size,
            (
                if top {
                    ""
                } else if figure.interpreter == crate::TextInterpreter::None {
                    "Step size α"
                } else {
                    "Step size $α$"
                },
                label,
            ),
            (None, None),
        );
        axes.x_scale = scale;
        let note = if top {
            if relaxed {
                "Change at or below the relaxed limit"
            } else {
                "Decrease to or below the Armijo line"
            }
        } else if ordinary {
            "Slope at or above the limit (shaded)"
        } else {
            "Slope in the shaded band or on its edges"
        };
        let decor = Decor {
            name: Some(crate::axes_name(label, "Step size α")),
            note: note.to_owned(),
            note_heading: true,
            reserve_x_label: true,
            axis_scales: true,
            pad: true,
            y_pad_pixels: 11.0,
            left_margin: Some(left_margin),
            count_note: CountNote::InFigure,
            ..Decor::default()
        };
        let mut canvas = Canvas::new(&panel, &axes, x, y, &decor)?;
        let mut limits = String::new();
        let ink = hex(limit_color);
        if top && !relaxed {
            // A straight line in step size bends on the logarithmic part of the axis.
            let parts = if scale == AxisScale::Linear {
                1
            } else {
                (64.0 * x.high).ceil() as usize
            };
            let mut path = String::new();
            for j in 0..=parts {
                let t = x.high * (j as f64 / parts as f64);
                let step = if j == parts {
                    farthest.step_size
                } else {
                    scale.unscaled(t)
                };
                let (px, py) = canvas.point(step, (step / farthest.step_size) * change_limit);
                write!(path, "{}{px:.2},{py:.2}", if j == 0 { 'M' } else { 'L' }).unwrap();
            }
            write!(limits,r#"<path d="{path}" stroke="{ink}" stroke-width="1.6" stroke-dasharray="5 3" fill="none"/>"#).unwrap();
        } else {
            let lower = if top { change_limit } else { trace.slope_lower };
            let upper = if top { None } else { trace.slope_upper };
            let left = canvas.left;
            let width = canvas.width;
            if !top {
                let py = upper.map_or(canvas.top, |high| canvas.point(0., high).1);
                let height = canvas.point(0., lower).1 - py;
                write!(limits,r#"<rect x="{left:.2}" y="{py:.2}" width="{width:.2}" height="{height:.2}" fill="{}" fill-opacity="0.15"/>"#,hex(blue)).unwrap();
            }
            for bound in [Some(lower), upper].into_iter().flatten() {
                let (_, py) = canvas.point(0., bound);
                write!(limits,r#"<path d="M{left:.2},{py:.2}h{width:.2}" stroke="{ink}" stroke-width="1.6" stroke-dasharray="5 3"/>"#).unwrap();
            }
        }
        group(&mut canvas.svg, "wolfe-limits", &limits);
        for (i, t) in trace.trials.iter().enumerate() {
            let Some((f, v)) = t.observation() else {
                continue;
            };
            let (value, pass) = if top {
                (f - initial, passes_decrease(t, f))
            } else {
                (v, passes_slope(v))
            };
            let (px, py) = canvas.point(t.step_size, value);
            let (class, shape, color) = if i == 0 {
                ("start", Shape::Square, NEUTRAL_COLOR)
            } else if pass {
                ("pass", Shape::Circle, blue)
            } else {
                ("fail", Shape::Cross, fail)
            };
            let mut mark = String::new();
            marker_svg(&mut mark, shape, px, py, 4.0, color, 1.0);
            group(&mut canvas.svg, class, &mark);
            if accepted && i + 1 == trace.trials.len() {
                group(&mut canvas.svg, "selected-step", &ring(px, py));
            }
        }
        panels.push(Placed {
            plot: canvas.finish(counts[0].shown, omitted),
            row,
            column: 0,
        });
    }
    let mut titles = Vec::new();
    if !figure.title.is_empty() {
        titles.push(figure.title.clone());
    }
    titles.extend(crate::panels::count_lines(
        &title,
        size.0 as f64,
        text.title,
    ));
    if scale != AxisScale::Linear {
        notes.push(format!(
            "To separate small steps, the step scale is linear to {} and logarithmic above it.",
            number(smallest)
        ));
        if !relaxed {
            notes.push("This scale makes the Armijo line appear curved.".to_owned());
        }
    }
    let lines: Vec<_> = notes
        .iter()
        .flat_map(|note| {
            crate::panels::count_lines(note, size.0 as f64, super::title_note_size(text))
        })
        .collect();
    let captions = Captions {
        notes: &lines,
        counts: &counts,
        bound: &counts,
        key: Some(FigureKey {
            title: &[],
            entries: &key,
            columns: key.len(),
        }),
        ..Captions::default()
    };
    compose(&titles, captions, text, size, 2, 1, panels)
}
