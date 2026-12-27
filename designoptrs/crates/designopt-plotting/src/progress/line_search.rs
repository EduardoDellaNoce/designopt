//! Line-search trial progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    at_end, check_records, end_result, entry, finite_limits, group, panel_options, ring_svg,
    shown_frame,
};
use crate::diagnostic::label_check;
use crate::frame::{Handle, Shape, marker_svg, number};
use crate::style::{BAD_COLOR, BLUE, GOOD_COLOR, NEUTRAL_COLOR, PHASE_COLOR, hex, item_color};
use crate::{Axis, AxisScale, Canvas, Decor, FigureOptions, Result, SvgPlot, escape, invalid};
use std::fmt::Write;

/// Radius of a trial marker in pixels.
const TRIAL_RADIUS: f64 = 4.0;

/// Ratio of the largest to the smallest positive trial step above which the step axis is
/// symmetric logarithmic: about six halvings or doublings of the step.
pub(super) const WIDE_STEP_RATIO: f64 = 50.0;

/// One trial of a line search.
#[derive(Clone, Debug)]
pub struct LineSearchTrial<'a> {
    /// Trial multiplier of the search direction; a nonfinite value omits the trial and counts it
    /// as skipped.
    pub step_size: f64,
    /// Observed scalar of the search at this step, or `None` when the trial was not evaluated.
    pub objective_value: Option<f64>,
    /// Saved phase name, for example `LineSearchPhase::as_str()` of `designopt-point`. It selects
    /// the marker; see [`line_search_progress_svg`].
    pub phase: &'a str,
}

/// Retained trace of one line search and the solver record that it ends.
#[derive(Clone, Debug)]
pub struct LineSearchTrace<'a> {
    /// One-based iteration of the enclosing solver record.
    pub iteration: usize,
    /// Trials in evaluation order; at least one.
    pub trials: &'a [LineSearchTrial<'a>],
    /// Step returned by the search (`ScalarLineSearchResult::step_size`). The selected step equals
    /// it, except for a no-motion fallback, whose selected step is zero.
    pub search_step_size: f64,
    /// Design-update step of the solver record (`GradientIteration::step_size`); zero after a
    /// rejected search.
    pub design_step_size: f64,
    /// Completion test of the search (`ScalarLineSearchResult::converged`).
    pub converged: bool,
    /// Objective of the solver record at the retained design.
    pub selected_objective_value: f64,
}

/// Kind of the selected step of a line search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineSearchSelection {
    /// The completion test of the search passed; the selected step is the returned step.
    Accepted,
    /// The search returned a step without passing its completion test.
    CriterionUnmet,
    /// The search was rejected and the design did not move; the selected step is zero.
    NoMotionFallback,
}

impl LineSearchSelection {
    /// Return the interface name: `accepted`, `criterion-unmet`, or `no-motion-fallback`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::CriterionUnmet => "criterion-unmet",
            Self::NoMotionFallback => "no-motion-fallback",
        }
    }

    /// Return the selection kind that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["accepted", "criterion-unmet", "no-motion-fallback"]) {
            Some("accepted") => Some(Self::Accepted),
            Some("criterion-unmet") => Some(Self::CriterionUnmet),
            Some("no-motion-fallback") => Some(Self::NoMotionFallback),
            _ => None,
        }
    }

    /// Return the legend text of the selection marker. The marker covers the phase marker of
    /// its trial, so an accepted trial names `phase`, the phase category of the trial.
    fn label(self, phase: Option<&str>) -> String {
        let phase = phase.map(|name| format!(", {name}")).unwrap_or_default();
        match self {
            Self::Accepted => format!("accepted trial{phase}"),
            Self::CriterionUnmet => format!("accepted trial{phase} (criterion unmet)"),
            Self::NoMotionFallback => "no-motion fallback (search rejected)".into(),
        }
    }
}

impl LineSearchTrace<'_> {
    /// Return the number of animation frames: one per trial.
    pub fn frame_count(&self) -> usize {
        self.trials.len()
    }

    /// Return the kind of the selected step.
    ///
    /// A search that did not converge and returned step zero, or whose solver record has step
    /// zero, is a no-motion fallback: the design did not move. A search that did not converge
    /// otherwise selected its step with the criterion unmet. A converged search accepted its step.
    pub fn selection(&self) -> LineSearchSelection {
        if !self.converged && (self.search_step_size == 0.0 || self.design_step_size == 0.0) {
            LineSearchSelection::NoMotionFallback
        } else if !self.converged {
            LineSearchSelection::CriterionUnmet
        } else {
            LineSearchSelection::Accepted
        }
    }

    /// Return the zero-based index of the selected trial, if a trial matches the selected step.
    ///
    /// For a no-motion fallback, the last trial with step exactly zero, because zero identifies the
    /// unchanged design and a tiny rejected trial is different evidence. Otherwise the last trial
    /// with `|step - search_step_size| <= 1e-14 + 1e-12 |search_step_size|`.
    pub fn selected_trial(&self) -> Option<usize> {
        let fallback = self.selection() == LineSearchSelection::NoMotionFallback;
        let target = self.search_step_size;
        self.trials.iter().rposition(|trial| {
            if fallback {
                trial.step_size == 0.0
            } else {
                (trial.step_size - target).abs() <= 1e-14 + 1e-12 * target.abs()
            }
        })
    }

    /// Return the selected step: zero for a no-motion fallback, else the returned step.
    fn selected_step(&self) -> f64 {
        if self.selection() == LineSearchSelection::NoMotionFallback {
            0.0
        } else {
            self.search_step_size
        }
    }

    /// Return the largest of the finite trial steps, the returned step, and zero.
    fn maximum_step(&self) -> f64 {
        self.trials
            .iter()
            .map(|trial| trial.step_size)
            .filter(|step| step.is_finite())
            .fold(self.search_step_size.max(0.0), f64::max)
    }

    /// Return the step sizes of a reference curve: `discretization` values from 0 to the maximum
    /// step (the largest of the finite trial steps, the returned step, and zero), equally spaced
    /// on the step axis of [`line_search_progress_svg`]. On a symmetric logarithmic step axis they
    /// are equally spaced in its scaled values, so the logarithmic part of the curve is smooth too.
    ///
    /// The caller evaluates its objective at `starting_point + step * search_direction` for each
    /// value and passes the values as `curve` to [`line_search_progress_svg`].
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when
    /// `discretization < 2` or `search_step_size` is not finite.
    pub fn curve_step_sizes(&self, discretization: usize) -> Result<Vec<f64>> {
        if discretization < 2 {
            return Err(invalid("curve discretization must be at least 2"));
        }
        if !self.search_step_size.is_finite() {
            return Err(invalid("search_step_size must be finite"));
        }
        Ok(step_samples(
            self.maximum_step(),
            self.step_scale(),
            discretization,
        ))
    }

    /// Return the scale of the step axis: symmetric logarithmic, linear up to the smallest
    /// positive finite trial step, when the largest such step is more than [`WIDE_STEP_RATIO`]
    /// times it; else linear. Without the logarithmic part, the trials after a bracketing
    /// expansion press onto zero.
    fn step_scale(&self) -> AxisScale {
        let (low, high) = self
            .trials
            .iter()
            .map(|trial| trial.step_size)
            .filter(|step| step.is_finite() && *step > 0.0)
            .fold((f64::INFINITY, 0.0f64), |(low, high), step| {
                (low.min(step), high.max(step))
            });
        if high > WIDE_STEP_RATIO * low {
            AxisScale::SymmetricLog {
                linear_threshold: low,
            }
        } else {
            AxisScale::Linear
        }
    }
}

/// Return `count >= 2` values from 0 to `end`: value `i` is `i * (end / (count - 1))`, and the last
/// value is `end` exactly.
fn linspace(end: f64, count: usize) -> Vec<f64> {
    let step = end / (count - 1) as f64;
    let mut values: Vec<f64> = (0..count).map(|i| i as f64 * step).collect();
    values[count - 1] = end;
    values
}

/// Return `count >= 2` steps from 0 to a finite `end`, equally spaced in the scaled values of
/// `scale`; the first step is 0 and the last is `end` exactly.
fn step_samples(end: f64, scale: AxisScale, count: usize) -> Vec<f64> {
    let high = scale
        .scaled(end)
        .expect("a finite step has a position on a linear or symmetric logarithmic axis");
    let mut steps: Vec<f64> = linspace(high, count)
        .into_iter()
        .map(|value| scale.unscaled(value))
        .collect();
    steps[0] = 0.0;
    steps[count - 1] = end;
    steps
}

/// Return the phase category of a saved phase name: case-folded names that start with `bracket`
/// are `bracketing`; `backtracking` or `armijo`, `backtracking`; `section`, `sectioning`; other
/// names keep their spelling with `_` replaced by a space.
pub(crate) fn phase_category(phase: &str) -> String {
    let folded = phase.to_lowercase();
    if folded.starts_with("bracket") {
        "bracketing".into()
    } else if folded.starts_with("backtracking") || folded.starts_with("armijo") {
        "backtracking".into()
    } else if folded.starts_with("section") {
        "sectioning".into()
    } else {
        phase.replace('_', " ")
    }
}

/// Return the marker shape and color of a phase category: bracketing cyan circles, sectioning
/// yellow squares, backtracking purple downward triangles, other phases grey diamonds.
fn phase_marker(category: &str) -> (Shape, [u8; 3]) {
    match category {
        "bracketing" => (Shape::Circle, item_color(1)),
        "sectioning" => (Shape::Square, item_color(2)),
        "backtracking" => (Shape::Triangle, item_color(3)),
        _ => (Shape::Diamond, PHASE_COLOR),
    }
}

/// Draw the trials of one line search: step size against objective, with the selected step.
///
/// Backtracking tests sufficient decrease and sectioning refines an interval; neither phase implies
/// that a trial was accepted. The selected step and its kind come from
/// [`LineSearchTrace::selection`]. A rejected search leaves the design unchanged, so the view marks
/// it in red, the color of rejection.
///
/// `curve`, when given, holds at least two objective values that the caller evaluated at the steps
/// of [`LineSearchTrace::curve_step_sizes`]. `frame: None` draws the static view; `frame: Some(j)`
/// draws trial `j`, and an animation of a trace uses the slider label "trial". `figure.width` and
/// `figure.height` set the panel size, `figure.max_points` bounds the drawn records, and a nonempty
/// `figure.title` sets the figure title. The view names and limits its own axes. The
/// [crate docs](crate) state the rules that all progress views share.
///
/// # Panel
///
/// The axes are "step size α", from 0 to the maximum step with 2 % of the span added on each
/// side, and "objective". The step axis is symmetric logarithmic when the trial steps span a wide
/// range (see [`LineSearchTrace::curve_step_sizes`]); its threshold is the smallest positive trial
/// step, and the legend title then adds "step axis: linear up to {t}, logarithmic above". A
/// logarithmic objective axis starts at or below a power of ten, so a labeled decade lies below
/// every value. Each trial is a marker of its phase category, with the legend "{phase} trial": bracketing cyan circles,
/// sectioning yellow squares, backtracking purple downward triangles, and other phases grey
/// diamonds. A faint dotted vertical guide marks each trial step ("trial step size"). The selected
/// trial leaves its phase group:
/// - [`LineSearchSelection::Accepted`]: a large open green ring with a green center dot and a
///   green dashed line "accepted step, {α}";
/// - [`LineSearchSelection::CriterionUnmet`]: a large dashed green ring with a green center dot
///   and a grey line "selected step, {α}";
/// - [`LineSearchSelection::NoMotionFallback`]: a red cross and a grey line "selected no-motion
///   step, {α}".
///
/// The selection ring is open, so the trial markers under and beside it stay visible, and its
/// center dot marks the selected step among them; the entry of an accepted trial
/// names the phase category, for example "accepted trial, quadratic interpolation". Without a
/// matching trial, the selection marker sits at the selected step and the record objective. The blue curve is "objective along the search direction". The legend heading, in the
/// text color at the axis-label size, is "iteration {k}: {n} trials". Frame `j` reveals trials `0..=j`, rings the newest finite trial,
/// and titles the legend "iteration {k}, trial {j+1} of {n} (ringed): {phase}". Every
/// frame draws the reference line, marked "(end result)". The selection marker appears with its
/// trial, or in the last frame without a matching trial, marked "(at end)".
///
/// # Counts
///
/// `plotted` counts the revealed trials with a finite step and objective, a selection marker
/// without a matching trial, and the finite curve values. `skipped` counts revealed trials with a
/// nonfinite step (no guide), trials without a finite objective (their guide stays), and nonfinite
/// curve values, which break the curve.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when:
/// - the trace has no trial, or `search_step_size` or `design_step_size` is not finite;
/// - `curve` has fewer than two values;
/// - a phase name is too long or holds characters that XML forbids;
/// - `frame` is not below the trial count;
/// - the drawn records exceed `figure.max_points`;
/// - `figure` fails [`FigureOptions::validate`].
pub fn line_search_progress_svg(
    trace: &LineSearchTrace<'_>,
    curve: Option<&[f64]>,
    frame: Option<usize>,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    if trace.trials.is_empty() {
        return Err(invalid("line-search trace needs at least one trial"));
    }
    if !trace.search_step_size.is_finite() || !trace.design_step_size.is_finite() {
        return Err(invalid(
            "search_step_size and design_step_size must be finite",
        ));
    }
    if curve.is_some_and(|values| values.len() < 2) {
        return Err(invalid("curve needs at least two values"));
    }
    for trial in trace.trials {
        label_check(trial.phase)?;
    }
    check_records(
        trace.trials.len() + 1 + curve.map_or(0, <[f64]>::len),
        figure.max_points,
    )?;
    let j = shown_frame(frame, trace.frame_count())?;
    let animated = frame.is_some();
    let count = trace.trials.len();
    let selection = trace.selection();
    let selected = trace.selected_trial();
    let selected_step = trace.selected_step();
    let maximum = trace.maximum_step();
    let scale = trace.step_scale();
    let curve_steps = curve.map(|values| step_samples(maximum, scale, values.len()));
    // Canvas::screen takes scaled coordinates. Canvas::point would scale them again.
    let at = |step: f64| {
        scale
            .scaled(step)
            .expect("a finite step has a position on a linear or symmetric logarithmic axis")
    };
    // Categories in the order of their first trial; the selected trial leaves its group.
    let mut categories: Vec<String> = Vec::new();
    let trial_categories: Vec<String> = trace
        .trials
        .iter()
        .map(|trial| phase_category(trial.phase))
        .collect();
    for (index, category) in trial_categories.iter().enumerate() {
        if Some(index) != selected && !categories.contains(category) {
            categories.push(category.clone());
        }
    }
    let objective = |trial: &LineSearchTrial<'_>| trial.objective_value.filter(|v| v.is_finite());
    let marker_value = match selected {
        Some(index) => objective(&trace.trials[index]),
        None => Some(trace.selected_objective_value).filter(|v| v.is_finite()),
    };
    // Vertical range from the whole record, so every frame keeps one layout.
    let y_values: Vec<f64> = trace
        .trials
        .iter()
        .filter(|trial| trial.step_size.is_finite())
        .filter_map(objective)
        .chain(curve.into_iter().flatten().copied())
        .chain(marker_value)
        .collect();
    // Two percent of the scaled span on each side keeps the markers at zero and at the largest
    // step whole.
    let x_limits = finite_limits(0.0, maximum);
    let (low, high) = (at(x_limits.0), at(x_limits.1));
    let x = Axis {
        low: low - 0.02 * (high - low),
        high: high + 0.02 * (high - low),
    };
    let (panel, mut panel_axes) = panel_options(
        figure,
        (figure.width, figure.height),
        ("step size $α$", "objective"),
        (Some((scale.unscaled(x.low), scale.unscaled(x.high))), None),
    );
    panel_axes.x_scale = scale;
    // Trials far from the minimum can be decades above the others, which a linear axis would
    // flatten onto one line.
    let y_scale = AxisScale::log_if_wide(y_values.iter().copied());
    panel_axes.y_scale = y_scale;
    if y_scale == AxisScale::Log {
        // The axis starts at or below a power of ten, so a labeled decade lies below every value
        // and the trials near the minimum read against a label. A 5 % logarithmic margin keeps
        // the extreme markers off the axis lines.
        let (low, high) = y_values
            .iter()
            .map(|value| value.log10())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                (a.min(v), b.max(v))
            });
        let margin = 0.05 * (high - low);
        panel_axes.y_limits = Some((
            10f64.powf(low.floor().min(low - margin)),
            10f64.powf(high + margin),
        ));
    } else if let Some((low, high)) = y_values.iter().fold(None, |range: Option<(f64, f64)>, &v| {
        Some(range.map_or((v, v), |(a, b)| (a.min(v), b.max(v))))
    }) {
        // The accepted-trial ring usually sits at the lowest objective. An 8 % margin below
        // (5 % above) keeps the whole ring off the axis line, as in DesignOptPy.
        let (low, high) = finite_limits(low, high);
        panel_axes.y_limits = Some((low - 0.08 * (high - low), high + 0.05 * (high - low)));
    }
    // Scaled position of a finite objective on the objective axis: a logarithmic axis is chosen
    // only when every finite value is positive.
    let y_at = |value: f64| {
        y_scale
            .scaled(value)
            .expect("a finite objective has a position on the chosen objective axis")
    };
    let mut panel = panel;
    panel.title = figure.title.clone();
    let reference_text = match selection {
        LineSearchSelection::Accepted => format!("accepted step, {}", number(selected_step)),
        LineSearchSelection::CriterionUnmet => format!("selected step, {}", number(selected_step)),
        LineSearchSelection::NoMotionFallback => {
            format!("selected no-motion step, {}", number(selected_step))
        }
    };
    let reference_color = if selection == LineSearchSelection::Accepted {
        GOOD_COLOR
    } else {
        NEUTRAL_COLOR
    };
    let mut legend = Vec::new();
    if curve.is_some() {
        legend.push(entry(
            "objective along the search direction",
            Handle::Line {
                color: BLUE,
                width: 1.6,
                dash: None,
                marker: None,
                open: false,
            },
        ));
    }
    // The reference line comes next, so the two long entries share the first column.
    // The reference markup keeps the number markup of its value.
    legend.push(crate::frame::LegendEntry {
        text: if animated {
            end_result(&reference_text)
        } else {
            reference_text
        },
        handle: Handle::Line {
            color: reference_color,
            width: 1.4,
            dash: Some("5 3"),
            marker: None,
            open: false,
        },
    });
    // The selected trial follows the reference line, so the long entries come first.
    let selected_phase = selected
        .filter(|_| selection != LineSearchSelection::NoMotionFallback)
        .map(|index| trial_categories[index].as_str());
    let selection_text = selection.label(selected_phase);
    let selection_text = if animated {
        at_end(&selection_text)
    } else {
        selection_text
    };
    legend.push(entry(&selection_text, selection_handle(selection)));
    for category in &categories {
        let (shape, color) = phase_marker(category);
        legend.push(entry(
            &format!("{category} trial"),
            Handle::Marker { color, shape },
        ));
    }
    if trace.trials.iter().any(|trial| trial.step_size.is_finite()) {
        legend.push(entry(
            "trial step size",
            Handle::Line {
                color: PHASE_COLOR,
                width: 0.9,
                dash: Some("1.5 3"),
                marker: None,
                open: false,
            },
        ));
    }
    let scale_note = match scale {
        AxisScale::SymmetricLog { linear_threshold } => format!(
            "\nstep axis: linear up to {} (long tick), logarithmic above",
            number(linear_threshold)
        ),
        _ => String::new(),
    };
    let note = if animated {
        format!(
            "iteration {}, trial {} of {count} (ringed): {}",
            trace.iteration,
            j + 1,
            escape(&trace.trials[j].phase.replace('_', " "))
        )
    } else {
        format!("iteration {}: {count} trials", trace.iteration)
    } + &scale_note;
    let decor = Decor {
        legend,
        note,
        // The note names the iteration and the shown trial, so it is the heading of the legend.
        note_heading: true,
        // The count note counts the trials and the samples of the reference curve.
        items: "trials and curve samples",
        axis_scales: true,
        // Five bins on a linear step axis, as in DesignOptPy: the step labels then need at most
        // one decimal.
        x_tick_count: (scale == AxisScale::Linear).then_some(5),
        // The trial keys copy the plotted trial markers.
        legend_marker: Some((TRIAL_RADIUS, 1.0)),
        ..Decor::default()
    };
    // The canvas takes its vertical range from `y`; the limits above only mark it as explicit.
    let y = match panel_axes.y_limits {
        Some((low, high)) => Axis {
            low: y_at(low),
            high: y_at(high),
        },
        None => Axis::from_values(y_values.iter().map(|&value| y_at(value)), None),
    };
    let mut canvas = Canvas::new(&panel, &panel_axes, x, y, &decor)?;
    if let AxisScale::SymmetricLog { linear_threshold } = scale {
        // A long tick below the step axis marks where it turns from linear to logarithmic.
        let (px, _) = canvas.screen(at(linear_threshold), y.low);
        let bottom = canvas.top + canvas.height;
        // The tick lies outside the clipped data group, which closes and opens again around it.
        write!(
            canvas.svg,
            "</g><g class=\"linear-threshold\"><path d=\"M{px:.2},{bottom:.2}v8\" stroke=\"{}\" stroke-width=\"1.6\" fill=\"none\"/></g><g clip-path=\"url(#data)\">",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let revealed = if animated { j + 1 } else { count };
    let (mut plotted, mut skipped) = (0usize, 0usize);
    // Guides of the revealed trials with a finite step.
    let mut guides = String::new();
    for trial in &trace.trials[..revealed] {
        if !trial.step_size.is_finite() {
            continue;
        }
        let (px, _) = canvas.screen(at(trial.step_size), y.low);
        write!(
            guides,
            "<path d=\"M{px:.2},{:.2}v{:.2}\" stroke=\"{}\" stroke-width=\"0.9\" stroke-dasharray=\"1.5 3\" fill=\"none\"/>",
            canvas.top,
            canvas.height,
            hex(PHASE_COLOR)
        )
        .unwrap();
    }
    group(&mut canvas.svg, "trial-guide", &guides);
    if let (Some(values), Some(steps)) = (curve, &curve_steps) {
        let mut path = String::new();
        let mut active = false;
        for (&step, &value) in steps.iter().zip(values) {
            if !value.is_finite() {
                skipped += 1;
                active = false;
                continue;
            }
            plotted += 1;
            let (px, py) = canvas.screen(at(step), y_at(value));
            write!(path, "{}{px:.2},{py:.2}", if active { "L" } else { "M" }).unwrap();
            active = true;
        }
        let mut line = String::new();
        write!(
            line,
            "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{:.2}\" fill=\"none\" stroke-linejoin=\"round\"/>",
            hex(BLUE),
            canvas.text.line_width()
        )
        .unwrap();
        group(&mut canvas.svg, "line-curve", &line);
    }
    let (rx, _) = canvas.screen(at(selected_step), y.low);
    let mut reference = String::new();
    write!(
        reference,
        "<path d=\"M{rx:.2},{:.2}v{:.2}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"5 3\" fill=\"none\"/>",
        canvas.top,
        canvas.height,
        hex(reference_color)
    )
    .unwrap();
    group(&mut canvas.svg, "selected-step-line", &reference);
    // Count the revealed trials once each, the selected trial included: a drawn marker, or an
    // omitted value.
    for trial in &trace.trials[..revealed] {
        if trial.step_size.is_finite() && objective(trial).is_some() {
            plotted += 1;
        } else {
            skipped += 1;
        }
    }
    for category in &categories {
        let (shape, color) = phase_marker(category);
        let mut marks = String::new();
        for (index, trial) in trace.trials[..revealed].iter().enumerate() {
            if Some(index) == selected || &trial_categories[index] != category {
                continue;
            }
            if let (true, Some(value)) = (trial.step_size.is_finite(), objective(trial)) {
                let (px, py) = canvas.screen(at(trial.step_size), y_at(value));
                marker_svg(&mut marks, shape, px, py, TRIAL_RADIUS, color, 1.0);
            }
        }
        group(
            &mut canvas.svg,
            &format!("trial-{}", category.replace(' ', "-")),
            &marks,
        );
    }
    // The selection marker: with its trial once revealed (counted above), or at the record
    // objective in the last frame when no trial matches (a record of its own).
    let marker = match selected {
        Some(index) if index < revealed => {
            let trial = &trace.trials[index];
            objective(trial)
                .filter(|_| trial.step_size.is_finite())
                .map(|value| (trial.step_size, value))
        }
        Some(_) => None,
        None if revealed == count => {
            if marker_value.is_some() {
                plotted += 1;
            } else {
                skipped += 1;
            }
            marker_value.map(|value| (selected_step, value))
        }
        None => None,
    };
    let mut marks = String::new();
    if let Some((step, value)) = marker {
        let (px, py) = canvas.screen(at(step), y_at(value));
        match selection {
            // Open rings: the trial markers under and beside the selected trial stay visible.
            LineSearchSelection::Accepted => selection_ring(&mut marks, px, py, false),
            LineSearchSelection::CriterionUnmet => selection_ring(&mut marks, px, py, true),
            LineSearchSelection::NoMotionFallback => {
                marker_svg(&mut marks, Shape::Cross, px, py, 6.0, BAD_COLOR, 1.0);
            }
        }
    }
    group(&mut canvas.svg, "selected-step", &marks);
    if animated {
        let newest = &trace.trials[j];
        if let (true, Some(value)) = (newest.step_size.is_finite(), objective(newest)) {
            let (px, py) = canvas.screen(at(newest.step_size), y_at(value));
            let mut ring = String::new();
            ring_svg(&mut ring, px, py);
            group(&mut canvas.svg, "current-trial", &ring);
        }
    }
    Ok(canvas.finish(plotted, skipped))
}

/// Radius in pixels of the ring around the selected trial.
pub(super) const SELECTED_RING: f64 = 8.2;
/// Stroke width in pixels of the ring of an accepted step.
pub(super) const ACCEPTED_WIDTH: f64 = 2.0;
/// Stroke width in pixels of the dashed ring of a step whose criterion is unmet.
const UNMET_WIDTH: f64 = 1.6;
/// Dash array of the ring of a step whose criterion is unmet.
const UNMET_DASH: &str = "4 2.5";

/// Return the legend symbol of a selection kind: the plotted green ring with its center dot,
/// dashed as on the plot when the criterion is unmet, or a red cross.
fn selection_handle(selection: LineSearchSelection) -> Handle {
    // The key of a ring is the plotted ring and its center dot, scaled to the key limit.
    let ring = |dashed: bool| {
        let mut markup = String::new();
        selection_ring(&mut markup, 0.0, 0.0, dashed);
        Handle::Mark {
            markup,
            half_height: SELECTED_RING + 1.0,
        }
    };
    match selection {
        LineSearchSelection::Accepted => ring(false),
        LineSearchSelection::CriterionUnmet => ring(true),
        LineSearchSelection::NoMotionFallback => Handle::Marker {
            color: BAD_COLOR,
            shape: Shape::Cross,
        },
    }
}

/// Draw the green selection ring at `(px, py)` (dashed when the criterion was unmet) and a small
/// green dot at its center, as one group (one mark). The ring is wide enough to surround the neighboring trial markers;
/// the dot marks the selected step itself among them.
fn selection_ring(svg: &mut String, px: f64, py: f64, dashed: bool) {
    let (width, dash) = if dashed {
        (UNMET_WIDTH, format!(" stroke-dasharray=\"{UNMET_DASH}\""))
    } else {
        (ACCEPTED_WIDTH, String::new())
    };
    write!(
        svg,
        "<g><circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{SELECTED_RING}\" fill=\"none\" stroke=\"{0}\" stroke-width=\"{width}\"{dash}/><circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"2.2\" fill=\"{0}\" stroke=\"{1}\" stroke-width=\"0.8\"/></g>",
        hex(GOOD_COLOR),
        hex(crate::style::BACKGROUND_COLOR),
    )
    .unwrap();
}
