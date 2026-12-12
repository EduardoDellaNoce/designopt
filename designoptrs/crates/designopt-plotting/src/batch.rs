// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Batch comparison and one-option sensitivity figures of several solution space optimization
//! (SSO) runs, and the export folder names of batch figures.
//!
//! [`batch_comparison_svgs`] compares the runs of a batch, and an optional box run of a component
//! batch, in up to three views. [`batch_sensitivity_svg`] draws one one-option-at-a-time
//! selection against the option value. In every view, reference runs are dark grey (with
//! diamonds in the last-value views), the box run is neutral and dashed with squares, and an open (white) marker means a last sample
//! purity below 1. [`export_component`] encodes a case ID or option name as one portable folder
//! name. The functions take plain records and no solver type; `designopt_examples::batch_figures`
//! converts SSO batches into them.
//!
//! A run is non-dominated when no other run has an equal or larger last measure for equal or
//! fewer evaluations, one of them strictly. Larger measure is better and fewer evaluations are
//! cheaper, so the non-dominated runs form the front of the best measure for a given cost; runs
//! with exactly equal cost and measure do not dominate each other. The front ignores the sample
//! purity, an estimate from samples, so a second front shows the runs with purity 1. A sensitivity
//! view compares runs that differ from their reference in one option alone; the other related runs
//! can also change other options, so they are only context. The figures describe observed runs;
//! they do not prove that a returned region is acceptable, and they do not isolate interacting
//! option effects.

use crate::fonts::text_width;
use crate::frame::{GlyphPaint, Ticks};
use crate::sso_comparison::{
    ALTERNATE_NOTE, BOX_DASHES, COMPONENT_DASHES, DEGREE_NOTE, SharedMarks, count_into, fit_shape,
    fixed_decimals, history_scale, is_wide, log_limits, nice_ticks, purity_ticks,
};
use crate::sso_frame::{
    Anchor, AxisSpec, FigureSpec, Fill, FrameText, Hatch, Key, LabelCenter, Mark, Panel, PanelRow,
    Pos, Stroke, TickSpec, label_stack_height, left_margin, render, right_margin, shape_frame,
    spread_labels,
};
use crate::sso_history::validate_history;
use crate::sso_metrics::{figure, finite_max, finite_min, finite_or_nan, open};
use crate::sso_text::{general, number};
use crate::style::{
    FigureColumn, GUIDE_COLOR, ITEM_COLORS, MarkerShape, NEUTRAL_COLOR, PHASE_COLOR, darker_color,
    is_light_color, item_color,
};
use crate::{
    Axis, FigureText, NamedPlot, Result, SsoRunHistory, SvgPlot, invalid, invalid_xml_character,
};
use designopt_core::sha256_hex;

/// One run of the batch comparison views.
///
/// The views read `cumulative_evaluations`, `purity`, and `measure_before_trim` of the history.
#[derive(Debug, Clone, Copy)]
pub struct BatchFigureRun<'a> {
    /// Case ID, written as typed (see the identifier rule of [`batch_comparison_svgs`]).
    pub id: &'a str,
    /// Reference ID of the case, or its own ID when it has none. Consecutive rows of different
    /// families are separated in `PerformanceComparisonFinal`.
    pub family: &'a str,
    /// The run history, validated as the SSO views validate it.
    pub history: &'a SsoRunHistory,
    /// The ID is the `reference_id` of some drawn case, itself included.
    pub is_reference: bool,
}

/// Measure divisor, axis texts, and caption lines of the batch views.
///
/// The default is the raw scale. [`BatchMeasureScale::relative`] gives the scale of a component
/// batch with a box measure.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchMeasureScale {
    /// Divisor of `measure_before_trim`, finite and positive. Default: `None` (the raw measure).
    pub normalization: Option<f64>,
    /// Measure axis label of the history view; a line break starts a second line. Default:
    /// `"measure $V$"`.
    pub history_label: String,
    /// Measure axis label of the last-value views. Default: `"last measure $V$"`.
    pub final_label: String,
    /// Caption lines, in order, before the notes of each view. Default: the one line
    /// `"$V$: measure before trimming, in the units of the design space"`.
    pub notes: Vec<String>,
    /// Value and name of a dashed guide line in the cost and sensitivity views, such as
    /// `(1.0, "$V = V_{box}$")`. Default: `None` (no guide).
    pub measure_reference: Option<(f64, String)>,
}

/// Caption of the measure.
pub(crate) const MEASURE_NOTE: &str =
    "$V$: measure before trimming, in the units of the design space";

impl Default for BatchMeasureScale {
    /// Return the raw scale that the field docs state.
    fn default() -> Self {
        Self {
            normalization: None,
            history_label: "measure $V$".into(),
            final_label: "last measure $V$".into(),
            notes: vec![MEASURE_NOTE.into()],
            measure_reference: None,
        }
    }
}

impl BatchMeasureScale {
    /// Return the scale of measures divided by a box measure.
    ///
    /// `normalization` is the box measure, finite and positive (the views reject another value).
    /// `source` says where it comes from, such as `given box measure`, `last sampled box measure
    /// before trimming`, or `returned box measure`. The result has the labels
    /// `relative measure\n$V/V_{box}$` and `last relative measure\n$V/V_{box}$`, the notes
    /// `$V$: measure ...` and `$V_{box}$: <source>, <normalization>`, and the guide
    /// `(1.0, "$V = V_{box}$")`.
    pub fn relative(normalization: f64, source: &str) -> Self {
        Self {
            normalization: Some(normalization),
            history_label: "relative measure\n$V/V_{box}$".into(),
            final_label: "last relative measure\n$V/V_{box}$".into(),
            notes: vec![
                MEASURE_NOTE.into(),
                format!("$V_{{box}}$: {source}, {}", number(normalization)),
            ],
            measure_reference: Some((1.0, "$V = V_{box}$".into())),
        }
    }
}

/// Print width and size cap of the batch views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchViewOptions {
    /// Print width: `Full` (640 pixels; 720 for the dot chart) or `Single` (340 pixels). Default:
    /// `Full`.
    pub column: FigureColumn,
    /// Largest number of records one view may draw, at least 1; more records are an error, not
    /// subsampled. Default: 100 000.
    pub max_points: usize,
}

impl Default for BatchViewOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            column: FigureColumn::Full,
            max_points: 100_000,
        }
    }
}

/// Last values of one run in a sensitivity view. A nonfinite value is unavailable and draws nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensitivityPoint {
    /// Option value of the run (executed or declared; see [`SensitivityView::value_source`]).
    pub option_value: f64,
    /// Last measure before trimming, raw; the view divides it by `BatchMeasureScale::normalization`.
    pub measure: f64,
    /// Total evaluations: the last cumulative evaluation count.
    pub evaluations: f64,
    /// Last sample purity, in `[0, 1]`.
    pub purity: f64,
    /// Growth rate of the first exploration iteration when it is finite, else `None`. The view
    /// reads it only for the option `growth_rate`, to find runs that started at a clipped rate.
    pub started_rate: Option<f64>,
}

/// One one-option sensitivity selection to draw.
#[derive(Debug, Clone, Copy)]
pub struct SensitivityView<'a> {
    /// Option whose effect the view shows.
    pub option_name: &'a str,
    /// ID of the reference case.
    pub reference_id: &'a str,
    /// Source of the option values: `executed` or `declared` (`OptionValueSource::as_str`).
    pub value_source: &'a str,
    /// The reference run.
    pub reference: SensitivityPoint,
    /// The runs that change only this option, the reference included, sorted by option value.
    pub individual: &'a [SensitivityPoint],
    /// The related runs that are not individual runs (they also change other options).
    pub others: &'a [SensitivityPoint],
}

/// Iterations of a run above which only its last point keeps a marker.
const DENSE_POINTS: usize = 40;
/// Width in pixels of the line of a named run, against which the history view states each curve
/// width (see [`curve_line`]).
const CURVE_LINE: f64 = 1.6;
/// Radius in pixels of the marker of a named run, against which the history view states each
/// curve marker radius (see [`curve_marker`]).
const CURVE_MARKER: f64 = 3.0;
/// Runs above which only the reference and the highlighted runs keep a color.
const MANY_RUNS: usize = 6;
/// Markers of the colored runs, in position order. Squares and diamonds belong to the box and
/// reference runs.
const RUN_MARKERS: [MarkerShape; 6] = [
    MarkerShape::Circle,
    MarkerShape::TriangleUp,
    MarkerShape::TriangleDown,
    MarkerShape::FilledPlus,
    MarkerShape::FilledCross,
    MarkerShape::Hexagon,
];
/// Dash patterns of the colored runs, in multiples of the line width: solid, dash-dot, dotted,
/// dash-dot-dot. Dashed lines belong to the box run.
const RUN_DASHES: [&[f64]; 4] = [&[], BOX_DASHES[2], COMPONENT_DASHES[1], COMPONENT_DASHES[2]];
/// Dash patterns of the reference runs: solid, dash-dot, dotted.
const REFERENCE_DASHES: [&[f64]; 3] = [&[], BOX_DASHES[2], COMPONENT_DASHES[1]];
/// Markers of the reference runs, in the order of the dash patterns: diamond, pentagon, thin
/// diamond. The last-value views mark every reference run with the diamond of its kind.
const REFERENCE_MARKERS: [MarkerShape; 3] = [
    MarkerShape::Diamond,
    MarkerShape::Pentagon,
    MarkerShape::ThinDiamond,
];
/// Dash pattern of the box run and of the box guides, in multiples of the line width.
const BOX_DASH: &[f64] = BOX_DASHES[0];
/// Dark grey of reference runs (#222222): a baseline, not a good or bad result.
const REFERENCE_RUN_COLOR: [u8; 3] = [0x22, 0x22, 0x22];
/// Thin grey of context runs and context dots (#BBBBBB).
const CONTEXT_COLOR: [u8; 3] = PHASE_COLOR;
/// Marker of a context run: light grey inside and outside.
const CONTEXT_PAINT: GlyphPaint = GlyphPaint {
    fill: Some(CONTEXT_COLOR),
    edge: Some((CONTEXT_COLOR, 0.8)),
    opacity: 1.0,
};
/// Faint row guides of the final-value view (#F3F3F3), lighter than the grid.
const ROW_GUIDE_COLOR: [u8; 3] = [0xF3, 0xF3, 0xF3];
/// Fill of the box-run end square (#808080).
const BOX_FILL: [u8; 3] = [0x80, 0x80, 0x80];
/// Dark dash-dot line of the purity-1 front (#444444), drawn over the wide light line of the
/// front that ignores purity, so both stay visible where they share a path.
const PURE_FRONT_COLOR: [u8; 3] = NEUTRAL_COLOR;
/// Wide light line of the front that ignores purity (#C4C4C4).
const FRONT_COLOR: [u8; 3] = [0xC4, 0xC4, 0xC4];
/// Width of the line of the front that ignores purity, in pixels.
const FRONT_WIDTH: f64 = 5.0;
/// Text of the values beside dots, of point names, and of the other figure texts: the text ink
/// of the figure (black).
pub(crate) const VALUE_TEXT: [u8; 3] = [0x00, 0x00, 0x00];
/// Legend text of the open-marker key.
const OPEN_KEY: &str = "open: last sample purity below 1";
/// Relative and absolute tolerance of a clipped growth rate: a run started at a clipped rate when
/// `|started - value| > ATOL + RTOL * |value|`. The line rule and the clipping marks share it.
const CLIPPED_RATE_RTOL: f64 = 1e-9;
/// Absolute tolerance of a clipped growth rate (see [`CLIPPED_RATE_RTOL`]).
const CLIPPED_RATE_ATOL: f64 = 1e-12;

/// Return a case ID or option name as figure text that reads as typed.
///
/// A control character (`\n` and `\t` included) and a character that XML 1.0 cannot hold become
/// `?`. Format and separator characters are kept. A word joiner (U+2060, no width) follows each
/// `^` that the label rule would draw as a power (`^2`, `^-2`), so the frame draws the `^` as
/// typed. Put the result into a caption, legend entry, or tick label of a batch view, such as the
/// case IDs of the caption line `omitted (no retained history): <ID>, <ID>`.
pub fn identifier(text: &str) -> String {
    let characters: Vec<char> = text
        .chars()
        .map(|c| {
            if c.is_control() || invalid_xml_character(c) {
                '?'
            } else {
                c
            }
        })
        .collect();
    let mut output = String::with_capacity(text.len());
    for (index, c) in characters.iter().enumerate() {
        output.push(*c);
        if *c == '^' {
            let next = characters.get(index + 1);
            let after = characters.get(index + 2);
            let power = next.is_some_and(char::is_ascii_digit)
                || (matches!(next, Some('-' | '\u{2212}'))
                    && after.is_some_and(char::is_ascii_digit));
            if power {
                output.push('\u{2060}');
            }
        }
    }
    output
}

/// Return the runs that no other run beats in last measure for equal or less cost.
///
/// Inputs: the last measure of each run (larger is better) and its total evaluations (fewer is
/// better). Output: zero-based positions of the non-dominated runs in increasing cost. Runs
/// without a finite measure or cost are left out.
///
/// Algorithm: sort the finite runs by increasing evaluations, ties
/// by decreasing measure, with a stable sort, so exact ties keep the case order; walk them and keep
/// a run when its measure exceeds the measure of the last kept run, or when its measure and its
/// evaluations both equal those of the last kept run (an exact tie, which neither run beats
/// strictly). The last kept run has the largest measure so far, so the walk compares each run with
/// that run only.
pub(crate) fn non_dominated_runs(measure: &[f64], evaluations: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..measure.len().min(evaluations.len()))
        .filter(|&i| measure[i].is_finite() && evaluations[i].is_finite())
        .collect();
    order.sort_by(|&a, &b| {
        evaluations[a]
            .total_cmp(&evaluations[b])
            .then(measure[b].total_cmp(&measure[a]))
    });
    let mut front: Vec<usize> = Vec::new();
    for index in order {
        match front.last() {
            None => front.push(index),
            Some(&last) => {
                if measure[index] > measure[last]
                    || (measure[index] == measure[last] && evaluations[index] == evaluations[last])
                {
                    front.push(index);
                }
            }
        }
    }
    front
}

/// Return whether a started growth rate differs from the option value beyond the clipping
/// tolerance: `|started - value| > ATOL + RTOL * |value|` (NumPy `not isclose(started, value)`).
fn clipped(started: f64, value: f64) -> bool {
    (started - value).abs() > CLIPPED_RATE_ATOL + CLIPPED_RATE_RTOL * value.abs()
}

/// Return round integer ticks from 0 to `top` with about `bins` intervals.
///
/// Rule (Matplotlib `MaxNLocator(nbins, steps=[1, 2, 2.5, 5, 10], integer=True)`): the step is
/// the smallest of 1, 2, 2.5, 5, or 10 times a power of
/// ten that is at least `top / bins` and an integer; the ticks are its multiples up to `top`.
/// Input: a finite positive `top`. Output: at least the tick 0.
fn count_ticks(top: f64, bins: usize) -> Vec<f64> {
    let raw = top / bins.max(1) as f64;
    if !(raw.is_finite() && raw > 0.0) {
        return vec![0.0];
    }
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .iter()
        .map(|m| m * magnitude)
        .find(|s| *s >= raw * (1.0 - 1e-9) && s.fract() == 0.0)
        .unwrap_or(10.0 * magnitude)
        .max(1.0);
    let count = (top / step * (1.0 + 1e-9)).floor() as usize;
    (0..=count.min(1000)).map(|k| k as f64 * step).collect()
}

/// Return the label of a count axis and its fixed ticks, with the thousands rule.
///
/// Inputs: the axis top (the axis starts at 0), the largest plotted count, the label, the number of
/// tick intervals (about; see [`count_ticks`]), and whether the unit goes on a second label line.
/// Output: ticks at round integers; from 10 000 on, the ticks are thousands (`{value / 1000:g}`,
/// `10`, `20`) and the label adds `(thousands)`.
pub(crate) fn count_axis(
    top: f64,
    largest: f64,
    label: &str,
    bins: usize,
    narrow: bool,
) -> AxisSpec {
    let thousands = largest >= 1e4;
    let ticks = count_ticks(top, bins)
        .into_iter()
        .map(|value| {
            (
                value,
                general(if thousands { value / 1000.0 } else { value }),
            )
        })
        .collect();
    let text = match (thousands, narrow) {
        (true, true) => format!("{label}\n(thousands)"),
        (true, false) => format!("{label} (thousands)"),
        (false, _) => label.to_string(),
    };
    AxisSpec::linear(0.0, top, &text).with_ticks(TickSpec::Fixed(ticks))
}

/// Return tick texts with one number of decimals, the fewest (at most 20) that write each value to
/// a relative error of `1e-9`, plus more while two distinct values would read the same. A whole
/// number has no decimals, as on the automatic axes ("0.05, 0.10, 1"; see the module
/// documentation of `frame`).
pub(crate) fn tick_texts(values: &[f64]) -> Vec<String> {
    let round = |value: f64, decimals: usize| -> f64 {
        format!("{value:.decimals$}").parse().unwrap_or(value)
    };
    let mut decimals = 0;
    while decimals < 20
        && values
            .iter()
            .any(|v| (round(*v, decimals) - v).abs() > 1e-9 * v.abs())
    {
        decimals += 1;
    }
    let mut distinct = values.to_vec();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    let texts = |decimals: usize| -> usize {
        let mut texts: Vec<String> = values.iter().map(|v| format!("{v:.decimals$}")).collect();
        texts.sort();
        texts.dedup();
        texts.len()
    };
    while decimals < 20 && texts(decimals) < distinct.len() {
        decimals += 1;
    }
    values
        .iter()
        .map(|v| {
            let text = format!("{v:.decimals$}");
            match text.split_once('.') {
                Some((whole, fraction)) if fraction.trim_end_matches('0').is_empty() => {
                    if whole == "-0" {
                        "0".into()
                    } else {
                        whole.to_string()
                    }
                }
                _ => text,
            }
        })
        .collect()
}

/// Return count texts in the unit of their axis: whole numbers when the largest finite count is
/// below 10 000; otherwise thousands with the fewest decimals (one to three) that write every
/// count exactly (`22.5`, `12.345`); `unavailable` for a nonfinite count.
pub(crate) fn count_texts(counts: &[f64]) -> Vec<String> {
    let finite: Vec<f64> = counts.iter().copied().filter(|v| v.is_finite()).collect();
    let thousands = finite.iter().any(|v| *v >= 1e4);
    let mut decimals = 1;
    while decimals < 3
        && finite.iter().any(|v| {
            let text = format!("{:.decimals$}", v / 1000.0);
            (text.parse::<f64>().unwrap_or(f64::NAN) * 1000.0 - v).abs() > 1e-6
        })
    {
        decimals += 1;
    }
    counts
        .iter()
        .map(|v| {
            if !v.is_finite() {
                "unavailable".into()
            } else if thousands {
                format!("{:.decimals$}", v / 1000.0)
            } else {
                format!("{v:.0}")
            }
        })
        .collect()
}

/// Return the axis label of a narrow side-by-side panel: unchanged at full width; at one column,
/// each line wrapped at 14 characters. A mathematics span (`$V/V_{box}$`) has no space, so it
/// stays on one line.
fn panel_label(text: &str, single: bool) -> String {
    if !single {
        return text.to_string();
    }
    let mut lines = Vec::new();
    for line in text.split('\n') {
        let mut current = String::new();
        for word in line.split(' ').filter(|w| !w.is_empty()) {
            if current.is_empty() {
                current = word.to_string();
            } else if current.chars().count() + 1 + word.chars().count() <= 14 {
                current = format!("{current} {word}");
            } else {
                lines.push(std::mem::take(&mut current));
                current = word.to_string();
            }
        }
        lines.push(current);
    }
    lines.join("\n").replace('\u{a0}', " ")
}

/// Return a linear range over values with a relative margin, widened to at least 10 % of the
/// magnitude of the values, then extended to hold `extra` values such as a guide line.
fn value_range(values: &[f64], margin: f64, spanned: &[f64], extra: &[f64]) -> [f64; 2] {
    let (Some(low), Some(high)) = (
        finite_min(values.iter().copied()),
        finite_max(values.iter().copied()),
    ) else {
        return [0.0, 1.0];
    };
    let span = high - low;
    let mut range = if span > 0.0 {
        [low - margin * span, high + margin * span]
    } else {
        let pad = (0.05 * low.abs()).max(1e-12);
        [low - pad, high + pad]
    };
    if let (Some(a), Some(b)) = (
        finite_min(spanned.iter().copied()),
        finite_max(spanned.iter().copied()),
    ) {
        let center = 0.5 * (a + b);
        let magnitude = spanned
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        let need = 0.1 * center.abs().max(magnitude);
        if need > 0.0 && range[1] - range[0] < need {
            range = [center - 0.5 * need, center + 0.5 * need];
        }
    }
    for value in extra.iter().copied().filter(|v| v.is_finite()) {
        let pad = 0.05 * (range[1] - range[0]);
        if value < range[0] {
            range[0] = value - pad;
        }
        if value > range[1] {
            range[1] = value + pad;
        }
    }
    // A limit just outside a tick puts the grid line of that tick beside the axis line, where the
    // two read as a double line. A limit within 3.5 % of the span from a multiple of the tick step
    // (five intervals, the steps of `nice_ticks`) moves onto that multiple, when no value lies
    // beyond it.
    let span = range[1] - range[0];
    let raw = span / 5.0;
    if raw.is_finite() && raw > 0.0 {
        let magnitude = 10f64.powf(raw.log10().floor());
        let step = [1.0, 2.0, 2.5, 5.0, 10.0]
            .iter()
            .map(|m| m * magnitude)
            .find(|s| *s >= raw * (1.0 - 1e-9))
            .unwrap_or(10.0 * magnitude);
        let inside = values
            .iter()
            .chain(extra)
            .copied()
            .filter(|v| v.is_finite());
        let (Some(low), Some(high)) = (finite_min(inside.clone()), finite_max(inside)) else {
            return range;
        };
        let low_tick = (range[0] / step).ceil() * step;
        if low_tick - range[0] < 0.035 * span && low_tick <= low {
            range[0] = low_tick;
        }
        let high_tick = (range[1] / step).floor() * step;
        if range[1] - high_tick < 0.035 * span && high_tick >= high {
            range[1] = high_tick;
        }
    }
    range
}

/// Return the data width of the stacked single-panel rows of a figure, with the shared margins
/// that `render` gives them.
fn stacked_width(figure: &FigureSpec) -> f64 {
    let text = FrameText::of(figure.text);
    let rows = figure.rows.iter().filter(|row| row.panels.len() == 1);
    let left = rows
        .clone()
        .map(|row| left_margin(&row.panels[0], row.height, text))
        .fold(0.0, f64::max);
    let right = rows
        .map(|row| right_margin(&row.panels[0], row.height, text))
        .fold(0.0, f64::max);
    (figure.width - left - right).max(20.0)
}

/// Return the data widths of the panels of one row of side-by-side panels, as `render` lays out
/// with the text sizes `text`.
pub(crate) fn row_widths(row: &PanelRow, width: f64, text: FrameText) -> Vec<f64> {
    let weights: Vec<f64> = if row.weights.len() == row.panels.len() {
        row.weights.clone()
    } else {
        vec![1.0; row.panels.len()]
    };
    let total: f64 = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    row.panels
        .iter()
        .zip(&weights)
        .map(|(panel, weight)| {
            (width * weight / total
                - left_margin(panel, row.height, text)
                - right_margin(panel, row.height, text))
            .max(20.0)
        })
        .collect()
}

/// Return the screen position of a data point in a panel of `width` by `height` pixels, from the
/// top left corner of its data area, or `None` without a place on the axes.
fn screen(panel: &Panel, point: [f64; 2], width: f64, height: f64) -> Option<(f64, f64)> {
    Some((
        panel.x.fraction(point[0])? * width,
        (1.0 - panel.y.fraction(point[1])?) * height,
    ))
}

/// Return the name of a horizontal guide line, above the line where it covers no drawn point.
///
/// Inputs: the panel, the guide value, its name, the drawn points, and the data area size in
/// pixels. Output: a text mark above the line at the left end, else at the right end, else in the
/// middle, whichever box keeps 5 pixels from every drawn point first; the left end when none does.
fn guide_name(
    panel: &Panel,
    value: f64,
    name: &str,
    points: &[[f64; 2]],
    width: f64,
    height: f64,
    text_size: f64,
) -> Mark {
    // The baseline stands 6 pixels above the line, so the descender of an underscore, as in
    // "V_box", stays clear of the dashes.
    const LIFT: f64 = 6.0;
    let w = text_width(&crate::escape(name), text_size);
    let screen_points: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|p| screen(panel, *p, width, height))
        .collect();
    let base = panel
        .y
        .fraction(value)
        .map_or(height, |f| (1.0 - f) * height)
        - LIFT;
    let candidates = [
        (Pos::Frac(0.0), 4.0, Anchor::Start, 4.0),
        (Pos::Frac(1.0), -4.0, Anchor::End, width - 4.0 - w),
        (Pos::Frac(0.5), 0.0, Anchor::Middle, 0.5 * (width - w)),
    ];
    let free = candidates.iter().find(|(_, _, _, left)| {
        let rect = [
            left - 5.0,
            base - text_size - 4.0,
            left + w + 5.0,
            base + 7.0,
        ];
        !screen_points
            .iter()
            .any(|(x, y)| *x > rect[0] && *x < rect[2] && *y > rect[1] && *y < rect[3])
    });
    let (x, dx, anchor, _) = free.copied().unwrap_or(candidates[0]);
    Mark::Text {
        x,
        y: Pos::Data(value),
        dx,
        dy: -LIFT,
        text: name.to_string(),
        anchor,
        color: NEUTRAL_COLOR,
        size: text_size,
        clip: true,
    }
}

/// Return the value at an axis fraction: the inverse of [`AxisSpec::fraction`].
pub(crate) fn axis_value(axis: &AxisSpec, fraction: f64) -> f64 {
    if axis.log {
        let (low, high) = (axis.low.log10(), axis.high.log10());
        10f64.powf(low + fraction * (high - low))
    } else {
        axis.low + fraction * (axis.high - axis.low)
    }
}

/// Return points along polylines in data-area pixels, at most 4 pixels apart.
fn sampled_points(
    panel: &Panel,
    lines: &[Vec<[f64; 2]>],
    width: f64,
    height: f64,
) -> Vec<(f64, f64)> {
    let mut points = Vec::new();
    for line in lines {
        let drawn: Vec<Option<(f64, f64)>> = line
            .iter()
            .map(|p| screen(panel, *p, width, height))
            .collect();
        for pair in drawn.windows(2) {
            match (pair[0], pair[1]) {
                (Some(a), Some(b)) => {
                    let steps = ((b.0 - a.0).hypot(b.1 - a.1) / 4.0)
                        .ceil()
                        .clamp(1.0, 2000.0);
                    for k in 0..=steps as usize {
                        let t = k as f64 / steps;
                        points.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
                    }
                }
                (Some(a), None) | (None, Some(a)) => points.push(a),
                (None, None) => {}
            }
        }
        if line.len() == 1
            && let Some(a) = drawn[0]
        {
            points.push(a);
        }
    }
    points
}

/// One line end that gets a direct label.
pub(crate) struct EndName {
    /// Last drawn point of the line, in data coordinates.
    pub(crate) point: [f64; 2],
    /// Name written at the end.
    pub(crate) text: String,
    /// Line color; a light color is written in a darker shade.
    pub(crate) color: [u8; 3],
}

/// Smallest distance between two stacked end names, in pixels.
const NAME_GAP: f64 = 14.0;
/// Horizontal distance from a line end to its name, in pixels.
const NAME_OFFSET: f64 = 9.0;
/// Color of the thin leader that joins a moved name to its line end.
const LEADER_COLOR: [u8; 3] = [0x9A, 0x9A, 0x9A];

/// Return the direct labels of line ends in a panel, the right room they need, and the data
/// height that their largest stack needs.
///
/// Inputs: the panel with its final axes, the ends, the drawn lines that a name must not cover,
/// and the data area size in pixels. Each name stands 9 pixels right of its end, at the height of
/// the end; a name that would start just inside the right edge starts just past it. Ends within 4 % of the data width form one group; the names of a group stand at least
/// 14 pixels apart and stay inside the panel ([`spread_labels`]). When a name of a group that is
/// not the rightmost one would cover a point of `obstacles`, a lone name moves below or above its
/// end, where that is free; otherwise the group joins the rightmost group, and its names stand
/// right of the rightmost end of that group. A thin leader joins each name that moved by more
/// than one pixel beside its end. The caller sets the returned height as the
/// [`Panel::min_height`] of the panel.
pub(crate) fn end_labels(
    panel: &Panel,
    ends: &[EndName],
    obstacles: &[Vec<[f64; 2]>],
    width: f64,
    height: f64,
    size: f64,
) -> (Vec<Mark>, f64, f64) {
    let dy = 4.0;
    // One font size of text above the baseline and a quarter font size below it; the baseline
    // lies `dy` below the anchor.
    let extent = [size - dy, dy + 0.25 * size];
    let unit = AxisSpec::linear(0.0, 1.0, "");
    let mut kept: Vec<(usize, f64, f64)> = ends
        .iter()
        .enumerate()
        .filter_map(|(i, end)| {
            let fx = panel.x.fraction(end.point[0])?;
            let fy = panel.y.fraction(end.point[1])?;
            ((-1e-9..=1.0 + 1e-9).contains(&fy)).then_some((i, fx, fy))
        })
        .collect();
    kept.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut groups: Vec<Vec<(usize, f64, f64)>> = Vec::new();
    for item in kept {
        match groups.last_mut() {
            Some(group) if item.1 - group[group.len() - 1].1 <= 0.04 => group.push(item),
            _ => groups.push(vec![item]),
        }
    }
    let points = sampled_points(panel, obstacles, width, height);
    let name_width = |i: usize| text_width(&crate::escape(&ends[i].text), size);
    // A placed name: end, horizontal fraction of its anchor, vertical fraction, and the shift of
    // its baseline below the anchor in pixels; a shift other than `dy` centers the name on the
    // anchor (below or above the end).
    type Label = (usize, f64, f64, f64);
    let place = |group: &[(usize, f64, f64)], joined: bool| -> Vec<Label> {
        let anchor = group.iter().map(|m| m.1).fold(f64::NEG_INFINITY, f64::max);
        let mut members = group.to_vec();
        members.sort_by(|a, b| a.2.total_cmp(&b.2));
        let heights: Vec<f64> = members.iter().map(|m| m.2).collect();
        let placed = spread_labels(&heights, &unit, height, NAME_GAP, extent);
        members
            .iter()
            .zip(placed)
            .map(|(m, fy)| (m.0, if joined { anchor } else { m.1 }, fy, dy))
            .collect()
    };
    let covers = |labels: &[Label]| {
        labels.iter().any(|&(i, fx, fy, shift)| {
            let w = name_width(i);
            let left = if shift == dy {
                fx * width + NAME_OFFSET - 2.0
            } else {
                fx * width - 0.5 * w - 2.0
            };
            let base = (1.0 - fy) * height + shift;
            let rect = [
                left,
                base - 0.8 * size - 2.0,
                left + w + 4.0,
                base + 0.25 * size + 2.0,
            ];
            points
                .iter()
                .any(|(x, y)| *x > rect[0] && *x < rect[2] && *y > rect[1] && *y < rect[3])
        })
    };
    let mut labels: Vec<Label> = Vec::new();
    let mut tallest = 0;
    if let Some((last, rest)) = groups.split_last() {
        let mut rightmost = last.clone();
        let mut joined = false;
        for group in rest {
            let placed = place(group, false);
            if !covers(&placed) {
                tallest = tallest.max(group.len());
                labels.extend(placed);
                continue;
            }
            // A lone name tries the places below and above its end, inside the panel.
            let (i, fx, fy) = group[0];
            let free = (group.len() == 1)
                .then(|| {
                    [dy + 0.8 * size + 8.0, dy - 0.8 * size - 8.0]
                        .into_iter()
                        .map(|shift| (i, fx, fy, shift))
                        .find(|label| {
                            let base = (1.0 - fy) * height + label.3;
                            base - 0.8 * size > 0.0
                                && base + 0.25 * size < height
                                && !covers(&[*label])
                        })
                })
                .flatten();
            match free {
                Some(label) => {
                    tallest = tallest.max(1);
                    labels.push(label);
                }
                None => {
                    rightmost.extend(group.iter().copied());
                    joined = true;
                }
            }
        }
        tallest = tallest.max(rightmost.len());
        labels.extend(place(&rightmost, joined));
    }
    let mut marks = Vec::new();
    let mut leaders = Vec::new();
    let mut room: f64 = 0.0;
    for (i, fx, fy, shift) in labels {
        let end = &ends[i];
        let beside = shift == dy;
        let (end_x, end_y) = (
            panel.x.fraction(end.point[0]).unwrap_or(fx) * width,
            (1.0 - panel.y.fraction(end.point[1]).unwrap_or(fy)) * height,
        );
        let (label_x, label_y) = (fx * width + NAME_OFFSET, (1.0 - fy) * height);
        if beside && ((label_y - end_y).abs() > 1.0 || label_x - end_x > NAME_OFFSET + 1.0) {
            leaders.push([
                end.point,
                [
                    axis_value(&panel.x, (label_x - 2.0) / width),
                    axis_value(&panel.y, fy),
                ],
            ]);
        }
        // A name that would start just inside the right edge of the panel starts just past it, so
        // its white halo does not cut into a shaded region there; this shift adds no leader.
        let edge = width + 2.0;
        let push = if beside && width - NAME_OFFSET < label_x && label_x < edge {
            edge - label_x
        } else {
            0.0
        };
        let right = if beside {
            label_x + push + name_width(i)
        } else {
            fx * width + 0.5 * name_width(i)
        };
        room = room.max(right + 4.0 - width);
        marks.push(Mark::Text {
            x: Pos::Frac(fx),
            y: Pos::Frac(fy),
            dx: if beside { NAME_OFFSET + push } else { 0.0 },
            dy: shift,
            text: end.text.clone(),
            anchor: if beside {
                Anchor::Start
            } else {
                Anchor::Middle
            },
            color: if is_light_color(end.color) {
                darker_color(end.color, 0.6)
            } else {
                end.color
            },
            size,
            clip: false,
        });
    }
    if !leaders.is_empty() {
        marks.insert(
            0,
            Mark::Segments {
                segments: leaders,
                stroke: Stroke::exact(LEADER_COLOR, 0.7),
            },
        );
    }
    (
        marks,
        room.max(0.0),
        label_stack_height(tallest, NAME_GAP, extent),
    )
}

/// Return the dash pattern of the purity-1 front in pixels: dash-dot at a 1.2-pixel line.
fn pure_dash() -> Vec<f64> {
    BOX_DASHES[2].iter().map(|d| d * 1.2).collect()
}

/// Direct labels of points: the marks, the positions (in the input order) left without a label,
/// each cluster letter with the positions of its points, from the highest point down, and whether
/// a stacked label names an open point ("°") and whether any label is stacked.
pub(crate) struct PointLabels {
    pub(crate) marks: Vec<Mark>,
    pub(crate) unlabeled: Vec<usize>,
    pub(crate) clusters: Vec<(char, Vec<usize>)>,
    pub(crate) marked: bool,
    pub(crate) stacked: bool,
}

/// Gap in pixels (2.4 points at 100 pixels per inch) between the outer edge of a drawn mark and a
/// label beside it, so a name does not touch the ring of a front run.
const LABEL_GAP: f64 = 3.3;

/// Return the labels of points without collisions.
///
/// Inputs: the panel with its final axes; the points with their names, in priority order;
/// further marked points that no label may cover; drawn lines that no label may cover; and the
/// data area size in pixels.
///
/// Points whose markers overlap (closer than one marker diameter, 8.4 pixels, chained) form a
/// cluster. With `letters`, a cluster gets one capital letter, run from left to right, and the
/// caller lists the members (a key). Otherwise its label stacks the names from the highest point
/// down, as in DesignOptPy, each name of an `open` point with "°". Reference runs merge too, so a
/// run under a reference marker does not get a label of its own that points at the reference
/// marker. A label first tries the places beside, above, below,
/// and diagonal to its point (the center of a cluster), then farther places with a thin leader.
/// The near places keep [`LABEL_GAP`] from the outer edge of the largest drawn mark of the group
/// (`radii`, in pixels; a run of the front carries its ring), and at least 9 pixels from the
/// center. Every label box keeps that gap from the outer edge of each mark of its group, at the
/// center of that mark.
/// A label without a leader stands above or below its point only when no other point of the same
/// column lies on that side; in a vertical stack, the places beside the point come first, so every
/// name stands beside its marker.
/// It keeps the first place whose box stays inside the panel, covers no marker and no line stroke
/// (`line_width` pixels wide), keeps 3 pixels from earlier labels, and lies clearly nearer its own
/// point than any other point (twice as near without a leader). Beside a point in a vertical
/// stack, a point of the same column counts by its vertical distance: the label box reaches at
/// most one third of the way to it. A leader keeps 1.25 marker diameters from every other marker
/// and crosses no label or earlier leader. A label without such a place is left out and
/// reported.
#[allow(
    clippy::too_many_arguments,
    reason = "The panel, the points and their marks, the obstacles, the canvas size, and the text size are distinct inputs of one placement."
)]
pub(crate) fn label_points(
    panel: &Panel,
    points: &[([f64; 2], String)],
    open: &[bool],
    letters: bool,
    radii: &[f64],
    extra: &[[f64; 2]],
    lines: &[Vec<[f64; 2]>],
    line_width: f64,
    [width, height]: [f64; 2],
    size: f64,
) -> PointLabels {
    // Clearance radius around a marker of radius 4.2, and the marker diameter.
    let (radius, merge) = (5.0, 8.4);
    let at = |p: [f64; 2]| screen(panel, p, width, height);
    let screens: Vec<Option<(f64, f64)>> = points.iter().map(|(p, _)| at(*p)).collect();
    let extra_screens: Vec<(f64, f64)> = extra.iter().filter_map(|p| at(*p)).collect();
    let line_points = sampled_points(panel, lines, width, height);
    // Chained groups of overlapping markers, in priority order.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (index, point) in screens.iter().enumerate() {
        let Some(point) = point else { continue };
        let (touching, kept): (Vec<Vec<usize>>, Vec<Vec<usize>>) =
            groups.drain(..).partition(|group| {
                group.iter().any(|&m| {
                    screens[m].is_some_and(|q| (q.0 - point.0).hypot(q.1 - point.1) < merge)
                })
            });
        groups = kept;
        let mut merged: Vec<usize> = touching.into_iter().flatten().collect();
        merged.push(index);
        merged.sort_unstable();
        groups.push(merged);
    }
    groups.sort_by_key(|group| group[0]);
    let center_of = |group: &[usize]| -> (f64, f64) {
        let n = group.len() as f64;
        group
            .iter()
            .filter_map(|&m| screens[m])
            .fold((0.0, 0.0), |a, q| (a.0 + q.0 / n, a.1 + q.1 / n))
    };
    let mut clustered: Vec<&Vec<usize>> = groups.iter().filter(|g| g.len() > 1).collect();
    clustered.sort_by(|a, b| {
        let (ca, cb) = (center_of(a), center_of(b));
        ca.0.total_cmp(&cb.0).then(ca.1.total_cmp(&cb.1))
    });
    let letter_of = |group: &Vec<usize>| -> Option<char> {
        clustered
            .iter()
            .position(|g| *g == group)
            .filter(|&n| n < 26)
            .map(|n| char::from(b'A' + n as u8))
    };
    // Places: offset in pixels, the horizontal and vertical alignment of the box (-1 left or top
    // at the offset, 0 centered, 1 right or bottom at the offset), and whether a leader joins it.
    // The near places of a group scale with its clearance (below); the far ones are fixed.
    let near_places = |clearance: f64| -> Vec<(f64, f64, i8, i8, bool)> {
        let (c, d, e) = (clearance, clearance * 8.0 / 9.0, clearance * 7.0 / 9.0);
        vec![
            (c, 0.0, -1, 0, false),
            (-c, 0.0, 1, 0, false),
            (0.0, -c, 0, 1, false),
            (0.0, c, 0, -1, false),
            (d, -e, -1, 1, false),
            (d, e, -1, -1, false),
            (-d, -e, 1, 1, false),
            (-d, e, 1, -1, false),
        ]
    };
    let mut far_places: Vec<(f64, f64, i8, i8, bool)> = Vec::new();
    for reach in [24.0, 40.0, 60.0, 80.0, 107.0, 133.0] {
        for (ux, uy, h, v) in [
            (1.0, 0.0, -1, 0),
            (-1.0, 0.0, 1, 0),
            (0.7, -0.7, -1, 1),
            (-0.7, -0.7, 1, 1),
            (0.7, 0.7, -1, -1),
            (-0.7, 0.7, 1, -1),
            (0.0, -1.0, 0, 1),
            (0.0, 1.0, 0, -1),
        ] {
            far_places.push((reach * ux, reach * uy, h, v, true));
        }
    }
    let mut boxes: Vec<[f64; 4]> = Vec::new();
    let mut leaders: Vec<[(f64, f64); 2]> = Vec::new();
    let mut result = PointLabels {
        marks: Vec::new(),
        unlabeled: Vec::new(),
        clusters: Vec::new(),
        marked: false,
        stacked: false,
    };
    // Baseline step of the lines of a stacked label.
    let step = 1.2 * size;
    let mut segments = Vec::new();
    for group in &groups {
        let anchor: Vec<(f64, f64)> = group.iter().filter_map(|&m| screens[m]).collect();
        // Labels and leaders start at the center of the group, so a cluster leader points at the
        // cluster and not at one of its markers.
        let first = center_of(group);
        let mut ranked = group.clone();
        ranked.sort_by(|&a, &b| points[b].0[1].total_cmp(&points[a].0[1]));
        let letter = (letters && group.len() > 1)
            .then(|| letter_of(group))
            .flatten();
        let label: Vec<String> = match letter {
            Some(letter) => vec![letter.to_string()],
            None if group.len() == 1 => vec![points[group[0]].1.clone()],
            None if !letters => ranked
                .iter()
                .map(|&m| {
                    let degree = if open.get(m).copied().unwrap_or(false) {
                        "°"
                    } else {
                        ""
                    };
                    format!("{}{degree}", points[m].1)
                })
                .collect(),
            None => {
                result.unlabeled.extend(ranked);
                continue;
            }
        };
        let w = label
            .iter()
            .map(|line| text_width(&crate::escape(line), size))
            .fold(0.0, f64::max);
        // The box height of the label: one text size, and one step per further line.
        let label_height = size + step * (label.len() - 1) as f64;
        let others: Vec<(f64, f64)> = screens
            .iter()
            .enumerate()
            .filter(|(m, _)| !group.contains(m))
            .filter_map(|(_, q)| *q)
            .chain(extra_screens.iter().copied())
            .collect();
        let gap = |b: &[f64; 4], q: (f64, f64)| {
            let gx = (b[0] - q.0).max(q.0 - b[2]).max(0.0);
            let gy = (b[1] - q.1).max(q.1 - b[3]).max(0.0);
            gx.hypot(gy)
        };
        // Points in the same column (closer than one marker diameter horizontally) above and
        // below the group, in pixels from the top.
        let column = |above: bool| {
            others.iter().any(|q| {
                (q.0 - first.0).abs() < merge && if above { q.1 < first.1 } else { q.1 > first.1 }
            })
        };
        let (column_above, column_below) = (column(true), column(false));
        // In a vertical stack, every place beside the point comes first, so the names stand left
        // and right of the stack.
        let drawn = group
            .iter()
            .filter_map(|&m| radii.get(m).copied())
            .fold(0.0, f64::max);
        let mut order = near_places((drawn + LABEL_GAP).max(9.0));
        order.extend(far_places.iter().copied());
        if column_above || column_below {
            order.sort_by_key(|place| place.1 != 0.0);
        }
        let found = order.iter().find_map(|&(ox, oy, h, v, leader)| {
            // A label without a leader above or below its point must not stand between two
            // points of one column: there, a reader cannot tell which one it names.
            if !leader && ((oy < 0.0 && column_above) || (oy > 0.0 && column_below)) {
                return None;
            }
            let (x, y) = (first.0 + ox, first.1 + oy);
            let left = match h {
                -1 => x,
                1 => x - w,
                _ => x - 0.5 * w,
            };
            let top = match v {
                -1 => y,
                1 => y - label_height,
                _ => y - 0.5 * label_height,
            };
            let b = [left, top, left + w, top + label_height];
            if b[0] < 0.0 || b[2] > width || b[1] < 0.0 || b[3] > height {
                return None;
            }
            let to_others = others
                .iter()
                .map(|q| gap(&b, *q))
                .fold(f64::INFINITY, f64::min);
            let to_own = anchor
                .iter()
                .map(|q| gap(&b, *q))
                .fold(f64::INFINITY, f64::min);
            // Without a leader, the label sits twice as near its own point as any other point.
            // Beside the point, a neighbor of the same column lies above or below the label:
            // there, the vertical distances decide, and the box reaches at most one third of
            // the way to that neighbor.
            let stacked = |q: &(f64, f64)| oy == 0.0 && !leader && (q.0 - first.0).abs() < merge;
            let to_unstacked = others
                .iter()
                .filter(|q| !stacked(q))
                .map(|q| gap(&b, *q))
                .fold(f64::INFINITY, f64::min);
            let stack_clear = others.iter().filter(|q| stacked(q)).all(|q| {
                if q.1 < first.1 {
                    3.0 * (first.1 - b[1]) < first.1 - q.1
                } else {
                    3.0 * (b[3] - first.1) < q.1 - first.1
                }
            });
            // The members of a group can have other centers and other radii, so each member
            // keeps the gap from its own outer edge; the tolerance absorbs rounding only.
            let own_edges_clear = group.iter().all(|&m| match (screens[m], radii.get(m)) {
                (Some(q), Some(&r)) => gap(&b, q) >= r + LABEL_GAP - 1e-9,
                _ => true,
            });
            if to_own <= 0.6 * radius
                || !own_edges_clear
                || to_others <= radius
                || (!leader && (!stack_clear || to_unstacked <= 2.0 * to_own))
            {
                return None;
            }
            let center = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]));
            let distance = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).hypot(p.1 - q.1);
            if !leader {
                let own = anchor
                    .iter()
                    .map(|q| distance(*q, center))
                    .fold(f64::INFINITY, f64::min);
                let other = others
                    .iter()
                    .map(|q| distance(*q, center))
                    .fold(f64::INFINITY, f64::min);
                if own >= other {
                    return None;
                }
            }
            // Half the stroke width: the distance from a sampled center point to the stroke edge.
            let stroke = 0.5 * line_width;
            if line_points.iter().any(|q| {
                q.0 > b[0] - stroke
                    && q.0 < b[2] + stroke
                    && q.1 > b[1] - stroke
                    && q.1 < b[3] + stroke
            }) {
                return None;
            }
            if boxes.iter().any(|o| {
                b[0] < o[2] + 4.0 && o[0] - 4.0 < b[2] && b[1] < o[3] + 4.0 && o[1] - 4.0 < b[3]
            }) {
                return None;
            }
            let inside = |p: (f64, f64), o: &[f64; 4], pad: f64| {
                p.0 > o[0] - pad && p.0 < o[2] + pad && p.1 > o[1] - pad && p.1 < o[3] + pad
            };
            if leaders.iter().any(|[a, e]| {
                (0..12).any(|k| {
                    let t = k as f64 / 11.0;
                    inside((a.0 + t * (e.0 - a.0), a.1 + t * (e.1 - a.1)), &b, 2.0)
                })
            }) {
                return None;
            }
            if leader {
                let path: Vec<(f64, f64)> = (0..8)
                    .map(|k| {
                        let t = 0.15 + 0.7 * k as f64 / 7.0;
                        (
                            first.0 + t * (center.0 - first.0),
                            first.1 + t * (center.1 - first.1),
                        )
                    })
                    .collect();
                let crosses = leaders
                    .iter()
                    .any(|[a, e]| segments_cross(first, center, *a, *e))
                    || path
                        .iter()
                        .any(|p| boxes.iter().any(|o| inside(*p, o, 0.0)))
                    || path
                        .iter()
                        .any(|p| others.iter().any(|q| distance(*p, *q) < 1.25 * merge));
                if crosses {
                    return None;
                }
            }
            Some((b, leader, center))
        });
        let Some((b, leader, center)) = found else {
            result.unlabeled.extend(ranked);
            continue;
        };
        boxes.push(b);
        let to_data = |q: (f64, f64)| {
            [
                axis_value(&panel.x, q.0 / width),
                axis_value(&panel.y, 1.0 - q.1 / height),
            ]
        };
        if leader {
            // From the marker edge to 3 pixels before the label box.
            let (dx, dy) = (center.0 - first.0, center.1 - first.1);
            let length = dx.hypot(dy);
            let (ux, uy) = (dx / length, dy / length);
            let reach = (0.5 * w / ux.abs().max(1e-9)).min(0.5 * label_height / uy.abs().max(1e-9));
            leaders.push([first, center]);
            segments.push([
                to_data((first.0 + radius * ux, first.1 + radius * uy)),
                to_data((center.0 - (reach + 3.0) * ux, center.1 - (reach + 3.0) * uy)),
            ]);
        }
        let point = to_data(first);
        if label.len() > 1 {
            result.stacked = true;
            result.marked |= label.iter().any(|line| line.ends_with('°'));
        }
        for (k, line) in label.into_iter().enumerate() {
            result.marks.push(Mark::Text {
                x: Pos::Data(point[0]),
                y: Pos::Data(point[1]),
                dx: b[0] - first.0,
                // The baseline lies a quarter font size above the bottom of its line.
                dy: b[1] + 0.75 * size + step * k as f64 - first.1,
                text: line,
                anchor: Anchor::Start,
                color: VALUE_TEXT,
                size,
                clip: false,
            });
        }
        if let Some(letter) = letter {
            result.clusters.push((letter, ranked));
        }
    }
    if !segments.is_empty() {
        result.marks.insert(
            0,
            Mark::Segments {
                segments,
                stroke: Stroke::exact([0x77; 3], 0.8),
            },
        );
    }
    result.clusters.sort_by_key(|(letter, _)| *letter);
    result
}

/// Return whether two segments in pixels cross (proper intersection).
fn segments_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let side = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
}

/// Return a filled marker paint with an outline in the same color (a darker outline for light
/// colors).
fn solid(color: [u8; 3]) -> GlyphPaint {
    let edge = if is_light_color(color) {
        darker_color(color, 0.6)
    } else {
        color
    };
    GlyphPaint {
        fill: Some(color),
        edge: Some((edge, 1.0)),
        opacity: 1.0,
    }
}

/// Return the paint of a marker: open (white face) when `is_open`, else filled.
fn marker_paint(color: [u8; 3], is_open: bool) -> GlyphPaint {
    if is_open { open(color) } else { solid(color) }
}

/// Radius in pixels of the run markers of the cost and final-value views.
const GROUP_MARKER: f64 = 4.2;
/// Radius in pixels of the box-run marker of the final-value view.
const BOX_ROW_MARKER: f64 = 4.4;
/// Radius in pixels of the ring around a non-dominated run of the cost view.
const FRONT_RING: f64 = 8.0;
/// Radius in pixels of the markers of the sensitivity view: runs with other options, runs with
/// only the shown option changed, and the reference run.
const CONTEXT_MARKER: f64 = 2.6;
const INDIVIDUAL_MARKER: f64 = 3.3;
const REFERENCE_MARKER: f64 = 4.0;

/// Return the legend key of an open marker of `radius` pixels, the radius of the open markers of
/// the panel.
fn open_key(radius: f64) -> Key {
    Key::Glyph {
        text: OPEN_KEY.into(),
        shape: MarkerShape::Circle,
        paint: open(NEUTRAL_COLOR),
        radius,
    }
}

/// Return the error of a run without iterations.
fn empty_run() -> crate::DesignOptError {
    invalid("cannot plot batch results with empty measure")
}

/// Check the options and the scale of a batch view.
///
/// Errors (`InvalidInput`): `max_points must be positive`; `measure normalization must be finite
/// and positive`; the label check of every scale text.
fn validate_common(scale: &BatchMeasureScale, options: &BatchViewOptions) -> Result<()> {
    if options.max_points == 0 {
        return Err(invalid("max_points must be positive"));
    }
    if scale
        .normalization
        .is_some_and(|value| !(value.is_finite() && value > 0.0))
    {
        return Err(invalid("measure normalization must be finite and positive"));
    }
    for text in [&scale.history_label, &scale.final_label]
        .into_iter()
        .chain(&scale.notes)
        .chain(scale.measure_reference.iter().map(|(_, name)| name))
    {
        crate::diagnostic::label_check(text)?;
    }
    Ok(())
}

/// Return the measure of a raw value divided by the normalization; an infinite result is NaN.
fn scaled_measure(value: f64, scale: &BatchMeasureScale) -> f64 {
    let value = scale.normalization.map_or(value, |divisor| value / divisor);
    if value.is_finite() { value } else { f64::NAN }
}

/// One run prepared for drawing.
struct Run {
    /// Figure text of the ID (see [`identifier`]).
    name: String,
    /// Family of the run (view 3 separators); `None` for the box run.
    family: Option<String>,
    /// Reference run.
    reference: bool,
    /// Box run of a component batch.
    is_box: bool,
    /// Cumulative evaluations per iteration.
    x: Vec<f64>,
    /// Measure per iteration, divided by the normalization; NaN unavailable.
    measure: Vec<f64>,
    /// Sample purity per iteration; NaN unavailable.
    purity: Vec<f64>,
}

impl Run {
    /// Prepare one run: validate its history, divide its measure, and prepare its name.
    ///
    /// Errors (`InvalidInput`): the history validation, `cannot plot batch results with empty
    /// measure` for a history without iterations, and the label check of the name.
    fn new(
        name: &str,
        family: Option<&str>,
        reference: bool,
        history: &SsoRunHistory,
        scale: &BatchMeasureScale,
    ) -> Result<Self> {
        validate_history(history)?;
        if history.iterations() == 0 {
            return Err(empty_run());
        }
        let name = identifier(name);
        crate::diagnostic::label_check(&name)?;
        Ok(Self {
            name,
            family: family.map(str::to_string),
            reference,
            is_box: family.is_none(),
            x: history
                .cumulative_evaluations
                .iter()
                .map(|&e| e as f64)
                .collect(),
            measure: history
                .measure_before_trim
                .iter()
                .map(|&v| scaled_measure(v, scale))
                .collect(),
            purity: finite_or_nan(&history.purity),
        })
    }

    /// Return the last measure, purity, and total evaluations (NaN when unavailable).
    fn last(&self) -> [f64; 3] {
        let last = |values: &[f64]| values.last().copied().unwrap_or(f64::NAN);
        [last(&self.measure), last(&self.purity), last(&self.x)]
    }

    /// Return whether the last sample purity is below 1.
    fn open(&self) -> bool {
        self.last()[1] < 1.0
    }

    /// Return the number of iterations.
    fn len(&self) -> usize {
        self.measure.len()
    }
}

/// Return the drawn width in pixels of a history curve line that the view states as `width`
/// against [`CURVE_LINE`]: the data line width of the size table at the scale of the width class
/// ([`FigureText::line_width`]) times that ratio. A named run draws the table line.
fn curve_line(sizes: FigureText, width: f64) -> f64 {
    width / CURVE_LINE * sizes.line_width()
}

/// Return the drawn radius in pixels of a history curve marker that the view states as `radius`
/// against [`CURVE_MARKER`], as [`curve_line`] does for the marker radius of the size table.
fn curve_marker(sizes: FigureText, radius: f64) -> f64 {
    radius / CURVE_MARKER * sizes.marker_radius()
}

/// Line and marker style of one curve of the history view.
#[derive(Clone)]
struct CurveStyle {
    /// Line and marker color.
    color: [u8; 3],
    /// Line width in pixels.
    width: f64,
    /// Dash lengths in pixels; empty is solid.
    dash: Vec<f64>,
    /// Marker shape.
    marker: MarkerShape,
    /// Marker radius in pixels.
    radius: f64,
    /// Mark every point; otherwise only the last one.
    every: bool,
    /// Legend text; `None` for a context run without a legend entry.
    label: Option<String>,
    /// Marker paint of a filled marker.
    paint: GlyphPaint,
    /// Draw the line color exactly, also when it is light (context runs).
    exact: bool,
}

impl CurveStyle {
    /// Return the line stroke of the style.
    fn stroke(&self) -> Stroke {
        let stroke = if self.exact {
            Stroke::exact(self.color, self.width)
        } else {
            Stroke::solid(self.color, self.width)
        };
        stroke.dashed(&self.dash)
    }

    /// Return the style of a named run: color, marker, and a dash pattern in multiples of the line
    /// width; dotted patterns get a 1.35 times thicker line, as in the SSO comparison views.
    fn named(
        sizes: FigureText,
        color: [u8; 3],
        marker: MarkerShape,
        pattern: &[f64],
        dense: bool,
        label: String,
    ) -> Self {
        let base = curve_line(sizes, if dense { 1.5 } else { 1.6 });
        let dotted = !pattern.is_empty() && pattern.iter().step_by(2).all(|d| *d <= 1.0);
        let width = if dotted { 1.35 * base } else { base };
        Self {
            color,
            width,
            dash: pattern.iter().map(|d| d * width).collect(),
            marker,
            radius: curve_marker(sizes, if dense { 3.6 } else { 3.0 }),
            every: !dense,
            label: Some(label),
            paint: solid(color),
            exact: false,
        }
    }
}

/// Return the line and marker marks of one curve inside a value range, and whether an open end
/// marker was drawn (last purity below 1 and the last value inside the range).
///
/// `taken` holds the points that earlier curves of the panel marked: runs with equal values
/// alternate their markers along the shared points (see `SharedMarks`).
fn curve_marks(
    sizes: FigureText,
    style: &CurveStyle,
    x: &[f64],
    y: &[f64],
    range: [f64; 2],
    open_end: bool,
    taken: &mut SharedMarks,
) -> (Vec<Mark>, bool) {
    let points: Vec<[f64; 2]> = x.iter().zip(y).map(|(a, b)| [*a, *b]).collect();
    let inside = |i: usize| y[i].is_finite() && y[i] >= range[0] && y[i] <= range[1];
    let mut marks = vec![Mark::Line {
        points: points.clone(),
        stroke: style.stroke(),
    }];
    let last = points.len().saturating_sub(1);
    let own: Vec<[f64; 2]> = (0..points.len())
        .filter(|&i| (style.every || i == last) && inside(i))
        .map(|i| points[i])
        .collect();
    // The first shared point shows this run, the next one the earlier run, and so on.
    let mut shared = 0;
    let marked: Vec<[f64; 2]> = own
        .iter()
        .copied()
        .filter(|p| {
            if taken.points.contains(p) {
                shared += 1;
                shared % 2 == 1
            } else {
                true
            }
        })
        .collect();
    taken.alternated |= marked.len() < own.len();
    taken.points.extend(own);
    marks.push(Mark::Glyphs {
        points: marked,
        shape: style.marker,
        radius: style.radius,
        paint: style.paint,
    });
    let opened = open_end && !points.is_empty() && inside(last);
    if opened {
        marks.push(Mark::Glyphs {
            points: vec![points[last]],
            shape: style.marker,
            radius: style.radius.max(curve_marker(sizes, 3.6)),
            // A context run keeps the light grey of its legend key: a darker ring would be a
            // color that the legend does not show.
            paint: if style.color == CONTEXT_COLOR {
                GlyphPaint {
                    fill: Some(crate::style::BACKGROUND_COLOR),
                    edge: Some((CONTEXT_COLOR, 1.2)),
                    opacity: 1.0,
                }
            } else {
                open(style.color)
            },
        });
    }
    (marks, opened)
}

/// Draw the batch comparison views of several runs and an optional box run.
///
/// `runs` are the drawn runs in case order; each history has at least one iteration. `box_run`
/// is the history of the box run of a component batch, named `box run` and drawn above the grey
/// context runs. The
/// measure of a run at iteration `k` is `measure_before_trim[k]` divided by `scale.normalization`
/// (raw without one). The last measure, last purity, and total evaluations are the values of the
/// last iteration; a nonfinite last value is unavailable, not replaced by an earlier value. Case
/// IDs are drawn as typed (see [`identifier`]). The views draw the text sizes of
/// their width class (see [`crate::FigureOptions::with_shape`]) with the
/// [`crate::TextInterpreter::Tex`] markup.
///
/// The result is `PerformanceComparison-Evaluations`, then `PerformanceComparison-Cost` when the
/// finite totals of the runs (the box run does not count) take more than one distinct value, then
/// `PerformanceComparisonFinal`, as [`NamedPlot`] values; it is empty for no run and no box run.
/// Every run is named in `PerformanceComparisonFinal`. Each plot counts its finite records in
/// `plotted` and its nonfinite records in `skipped`.
///
/// - Evaluations view: measure (top) and sample purity (bottom, `[0, 1.05]`) over the cumulative
///   evaluations. Reference runs are `#222222`, listed first in the legend, each with its own line
///   pattern and marker (solid with a diamond, dash-dot with a pentagon, dotted with a thin
///   diamond). Up to six
///   runs, every other run has its own item color, line pattern, and marker (circle, triangle up,
///   triangle down, filled plus, filled cross, hexagon). With more runs, up to eight non-dominated
///   runs of the cost view (one per item color) keep a color and the legend text `<ID> (non-dominated)`; the other runs
///   are thin grey context lines, counted in `other runs (<n>)`. The measure axis is logarithmic
///   when the last finite measures (box run included) are positive and span more than a factor of
///   100; otherwise start peaks above 1.6 times the settled values move to a short upper panel (an
///   axis break), and a single such value gets an arrow at the top edge. Up to eight named runs are
///   named at their line ends, apart from each other and from the named lines, with a thin leader
///   for a moved name; a degree sign follows a name whose last purity is below 1.
/// - Cost view: the last measure against the total evaluations (`0` to `1.1 max(1, largest finite
///   total)`, box run included). Runs are blue circles, reference runs dark diamonds, the box run a
///   grey square. Grey rings mark the non-dominated runs; a ring that encloses the marker center of
///   a dominated run puts `(non-dominated)` after the name of its run. With two or more distinct
///   points, a wide light grey step line joins them. A dark dash-dot step line on top shows the front of the runs
///   with purity 1 when it has two or more points. Labels name the runs (references first, then the
///   front, then the others by crowding) and keep off markers, lines, and other labels; a far label
///   gets a thin leader. Overlapping markers share one capital letter, and the caption lists the
///   members of each letter with their measures (a key). A run without room is named in the
///   caption.
/// - Final-value view: one row per run in case order and a `box run` row at the top, with the last
///   measure, the last sample purity, and the total evaluations, each value written beside its dot.
///   A dashed line marks the box measure, and a dotted line the measure of the reference run when
///   exactly one reference run exists. Thin lines separate rows of different families.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for a zero `max_points`, a normalization that is not
/// finite and positive, a history that fails the SSO history validation or has no iteration, a
/// text over 4096 bytes or with a character that XML 1.0 forbids, more records than `max_points`,
/// or labels so wide that a data area would leave the figure ("figure is too small for its text
/// sizes").
pub fn batch_comparison_svgs(
    runs: &[BatchFigureRun<'_>],
    box_run: Option<&SsoRunHistory>,
    scale: &BatchMeasureScale,
    options: &BatchViewOptions,
) -> Result<Vec<NamedPlot>> {
    validate_common(scale, options)?;
    let prepared = runs
        .iter()
        .map(|run| {
            Run::new(
                run.id,
                Some(run.family),
                run.is_reference,
                run.history,
                scale,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let box_prepared = box_run
        .map(|history| Run::new("box run", None, false, history, scale))
        .transpose()?;
    if prepared.is_empty() && box_prepared.is_none() {
        return Ok(Vec::new());
    }
    let column = options.column;
    let single = column == FigureColumn::Single;
    let mut views = Vec::new();
    // `build` draws one view with the given factor of its row heights; `frame` says how the view
    // takes its height.
    let mut push = |name: &str, frame: Frame, build: &dyn Fn(f64) -> FigureSpec| -> Result<()> {
        let mut figure = build(column.height_scale());
        // A framed view takes a figure shape (see `shape_frame` and `fit_shape`): it is built
        // again with its row heights scaled to fill the frame.
        let frame = match frame {
            Frame::Square => fit_shape(&figure, column, 1.0),
            Frame::Shape => shape_frame(&figure, column, false),
            Frame::Natural => None,
        };
        if let Some((height, factor)) = frame {
            figure = build(column.height_scale() * factor);
            figure.fixed_height = Some(height);
        }
        if figure.plotted + figure.skipped > options.max_points {
            return Err(invalid("view records exceed max_points"));
        }
        views.push(NamedPlot {
            name: name.into(),
            plot: render(&figure)?,
        });
        Ok(())
    };
    push(
        "PerformanceComparison-Evaluations",
        Frame::Square,
        &|height_scale| {
            evaluations_view(
                &prepared,
                box_prepared.as_ref(),
                scale,
                column,
                height_scale,
            )
        },
    )?;
    let mut costs: Vec<f64> = prepared
        .iter()
        .map(|run| run.last()[2])
        .filter(|v| v.is_finite())
        .collect();
    costs.sort_by(f64::total_cmp);
    costs.dedup();
    if costs.len() > 1 {
        // One plot of six or so points reads best in the golden landscape, as in DesignOptPy. At
        // one column, the plot keeps its height and the figure grows with its labels and notes,
        // so overlapping points stay apart.
        let frame = if single { Frame::Natural } else { Frame::Shape };
        push("PerformanceComparison-Cost", frame, &|height_scale| {
            cost_view(
                &prepared,
                box_prepared.as_ref(),
                scale,
                column,
                height_scale,
            )
        })?;
    }
    push("PerformanceComparisonFinal", Frame::Shape, &|_| {
        final_view(&prepared, box_prepared.as_ref(), scale, single)
    })?;
    Ok(views)
}

/// How a batch view takes its figure height.
#[derive(Clone, Copy)]
enum Frame {
    /// The 1:1 shape when the rows fit it, else the frame of [`shape_frame`].
    Square,
    /// The frame of [`shape_frame`]: the nearest figure shape.
    Shape,
    /// The rows at their own heights; the figure grows with its title, legend, and notes.
    Natural,
}

/// View 1, `PerformanceComparison-Evaluations`: measure and sample purity over the evaluations.
///
/// `height_scale` is the factor of every row height: the height scale of `column`, times the
/// factor of the shape frame when the view is built for it.
fn evaluations_view(
    runs: &[Run],
    box_run: Option<&Run>,
    scale: &BatchMeasureScale,
    column: FigureColumn,
    height_scale: f64,
) -> FigureSpec {
    let single = column == FigureColumn::Single;
    let sizes = FigureText::for_column(column);
    let mut figure = figure(f64::from(column.width()), sizes);
    let lasts: Vec<[f64; 3]> = runs.iter().map(Run::last).collect();
    let many = runs.len() > MANY_RUNS;
    let measures: Vec<f64> = lasts.iter().map(|l| l[0]).collect();
    let totals: Vec<f64> = lasts.iter().map(|l| l[2]).collect();
    let highlighted: Vec<usize> = non_dominated_runs(&measures, &totals)
        .into_iter()
        .filter(|&i| !runs[i].reference)
        .take(ITEM_COLORS.len())
        .collect();
    // Styles of the box run, then of the runs in case order.
    let mut curves: Vec<(&Run, CurveStyle)> = Vec::new();
    if let Some(run) = box_run {
        let dense = run.len() > DENSE_POINTS;
        let width = curve_line(sizes, if dense { 1.4 } else { 1.6 });
        curves.push((
            run,
            CurveStyle {
                color: NEUTRAL_COLOR,
                width,
                dash: BOX_DASH.iter().map(|d| d * width).collect(),
                marker: MarkerShape::Square,
                radius: curve_marker(sizes, 5.0),
                every: false,
                label: Some("box run".into()),
                paint: if run.open() {
                    open(NEUTRAL_COLOR)
                } else {
                    GlyphPaint {
                        fill: Some(BOX_FILL),
                        edge: Some((NEUTRAL_COLOR, 1.2)),
                        opacity: 1.0,
                    }
                },
                exact: false,
            },
        ));
    }
    let mut position = 0;
    let mut reference_position = 0;
    for (index, run) in runs.iter().enumerate() {
        let dense = run.len() > DENSE_POINTS;
        let style = if many && !run.reference && !highlighted.contains(&index) {
            CurveStyle {
                color: CONTEXT_COLOR,
                width: curve_line(sizes, 0.8),
                dash: Vec::new(),
                marker: MarkerShape::Circle,
                radius: curve_marker(sizes, 1.8),
                every: false,
                label: None,
                paint: CONTEXT_PAINT,
                exact: true,
            }
        } else if run.reference {
            let pattern = REFERENCE_DASHES[reference_position % REFERENCE_DASHES.len()];
            let marker = REFERENCE_MARKERS[reference_position % REFERENCE_MARKERS.len()];
            reference_position += 1;
            CurveStyle::named(
                sizes,
                REFERENCE_RUN_COLOR,
                marker,
                pattern,
                dense,
                format!("{} (reference)", run.name),
            )
        } else {
            let style = CurveStyle::named(
                sizes,
                item_color(position),
                RUN_MARKERS[position % RUN_MARKERS.len()],
                RUN_DASHES[position % RUN_DASHES.len()],
                dense,
                if many {
                    format!("{} (non-dominated)", run.name)
                } else {
                    run.name.clone()
                },
            );
            position += 1;
            style
        };
        curves.push((run, style));
    }
    // Every curve marks only its last point when no run is drawn with markers on every point.
    let dense = curves.iter().all(|(_, style)| !style.every);
    let measure_curves: Vec<(Vec<f64>, Vec<f64>)> = curves
        .iter()
        .map(|(run, _)| (run.x.clone(), run.measure.clone()))
        .collect();
    let rule = history_scale(&measure_curves, true, true, None, dense);
    let largest = finite_max(curves.iter().flat_map(|(run, _)| run.x.iter().copied()));
    let smallest = finite_min(curves.iter().flat_map(|(run, _)| run.x.iter().copied()));
    let top = match (largest, smallest) {
        (Some(high), Some(low)) if high > 0.0 => high + 0.05 * (high - low.min(high)).max(0.0),
        _ => 1.0,
    };
    let top = if top > 0.0 { top } else { 1.0 };
    let x_axis = |labeled: bool| {
        let axis = count_axis(
            top,
            largest.unwrap_or(0.0).max(0.0),
            if labeled { "total evaluations" } else { "" },
            if single { 3 } else { 6 },
            false,
        );
        if labeled {
            axis
        } else {
            let mut axis = axis.unlabeled();
            axis.label = String::new();
            axis
        }
    };
    let y_main =
        if rule.log {
            AxisSpec::log(rule.main[0], rule.main[1], &scale.history_label)
        } else {
            AxisSpec::linear(rule.main[0], rule.main[1], &scale.history_label)
                .with_ticks(nice_ticks(rule.main[0], rule.main[1], 5))
        };
    let mut main = Panel::new(x_axis(false), y_main);
    let mut strip = rule.upper.map(|(limits, log)| {
        let y = if log {
            AxisSpec::log(limits[0], limits[1], "")
        } else {
            AxisSpec::linear(limits[0], limits[1], "")
        };
        let mut panel = Panel::new(x_axis(false), y);
        panel.break_bottom = true;
        panel
    });
    main.break_top = strip.is_some();
    // The label of a broken axis names both parts: it stands at the middle of the strip and the
    // main panel.
    if strip.is_some() {
        main.label_center = LabelCenter::WithRowAbove;
    }
    let mut purity = Panel::new(
        x_axis(true),
        AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(purity_ticks()),
    );
    let threshold = rule.strip.map_or(f64::INFINITY, |s| s.0);
    let mut any_open = false;
    // Drawing order: the grey context runs, the box run, the other named runs, then the
    // reference runs, so the end markers of the named runs stay above the context markers.
    let layer = |(run, style): &(&Run, CurveStyle)| match (style.label.is_some(), run.is_box) {
        (false, _) => 0,
        (true, true) => 1,
        (true, false) if !run.reference => 2,
        _ => 3,
    };
    let mut drawing: Vec<&(&Run, CurveStyle)> = curves.iter().collect();
    drawing.sort_by_key(|curve| layer(curve));
    // Marked points per panel: runs with equal values alternate their markers.
    let (mut taken_main, mut taken_strip, mut taken_purity) = (
        SharedMarks::default(),
        SharedMarks::default(),
        SharedMarks::default(),
    );
    for (run, style) in drawing {
        let open_end = run.open();
        let (marks, opened) = curve_marks(
            sizes,
            style,
            &run.x,
            &run.measure,
            [f64::NEG_INFINITY, threshold],
            open_end && !run.is_box,
            &mut taken_main,
        );
        any_open |= opened || (run.is_box && open_end && run.last()[0].is_finite());
        main.marks.extend(marks);
        if let Some(panel) = strip.as_mut() {
            let (marks, opened) = curve_marks(
                sizes,
                style,
                &run.x,
                &run.measure,
                [threshold, f64::INFINITY],
                open_end && !run.is_box,
                &mut taken_strip,
            );
            any_open |= opened;
            panel.marks.extend(marks);
        }
        let (marks, _) = curve_marks(
            sizes,
            style,
            &run.x,
            &run.purity,
            [f64::NEG_INFINITY, f64::INFINITY],
            open_end && !run.is_box,
            &mut taken_purity,
        );
        purity.marks.extend(marks);
        count_into(&mut figure, &run.measure);
        count_into(&mut figure, &run.purity);
    }
    if let Some((index, x, value)) = rule.single {
        let (_, style) = &curves[index];
        let color = if is_light_color(style.color) {
            darker_color(style.color, 0.6)
        } else {
            style.color
        };
        main.marks.push(Mark::Arrow { x, color });
        main.marks.push(Mark::Text {
            x: Pos::Data(x),
            y: Pos::Frac(1.0),
            dx: 0.0,
            dy: -4.0,
            text: match style.label.as_deref() {
                Some(name) => format!("{} ({name})", number(value)),
                None => number(value),
            },
            anchor: Anchor::Middle,
            color: VALUE_TEXT,
            size: sizes.text,
            clip: false,
        });
    }
    // Direct labels at the line ends of the measure panel, at most eight (see `end_labels`).
    let named: Vec<&(&Run, CurveStyle)> =
        curves.iter().filter(|(_, s)| s.label.is_some()).collect();
    let main_height = 240.0 * height_scale;
    let marked_names = named.len() <= 8 && named.iter().any(|(run, _)| run.open());
    if named.len() <= 8 {
        let ends: Vec<EndName> = named
            .iter()
            .filter_map(|(run, style)| {
                let last = (0..run.x.len())
                    .rev()
                    .find(|&k| run.x[k].is_finite() && run.measure[k].is_finite())?;
                let value = run.measure[last];
                (value <= threshold).then(|| EndName {
                    point: [run.x[last], value],
                    text: if run.open() {
                        format!("{}°", run.name)
                    } else {
                        run.name.clone()
                    },
                    color: style.color,
                })
            })
            .collect();
        let obstacles: Vec<Vec<[f64; 2]>> = named
            .iter()
            .map(|(run, _)| {
                run.x
                    .iter()
                    .zip(&run.measure)
                    .map(|(x, y)| [*x, *y])
                    .collect()
            })
            .collect();
        // The data width before the names set the right room: the room of the longest name.
        let size = sizes.text;
        main.right_room = ends
            .iter()
            .map(|end| text_width(&crate::escape(&end.text), size) + 10.0)
            .fold(0.0, f64::max);
        let text = FrameText::of(figure.text);
        let width = (figure.width
            - left_margin(&main, main_height, text)
            - right_margin(&main, main_height, text))
        .max(20.0);
        let (marks, room, needed) =
            end_labels(&main, &ends, &obstacles, width, main_height, sizes.text);
        main.marks.extend(marks);
        main.right_room = room;
        // A fitted frame grows the row until the stack fits (see `shape_frame`).
        main.min_height = needed;
    }
    if let Some(panel) = strip {
        figure
            .rows
            .push(PanelRow::single(60.0 * height_scale, panel));
    }
    figure.rows.push(PanelRow::single(main_height, main));
    figure
        .rows
        .push(PanelRow::single(120.0 * height_scale, purity));
    // Legend: the box run, the reference runs, the other named runs, the context count.
    let key = |style: &CurveStyle| Key::Line {
        casing: None,
        text: style.label.clone().unwrap_or_default(),
        stroke: style.stroke(),
        glyph: Some((style.marker, style.paint, style.radius)),
    };
    for (run, style) in &curves {
        if run.is_box {
            figure.legend.push(key(style));
        }
    }
    for (run, style) in &curves {
        if run.reference && style.label.is_some() {
            figure.legend.push(key(style));
        }
    }
    for (run, style) in &curves {
        if !run.is_box && !run.reference && style.label.is_some() {
            figure.legend.push(key(style));
        }
    }
    if many {
        let others = runs
            .iter()
            .enumerate()
            .filter(|(i, run)| !run.reference && !highlighted.contains(i))
            .count();
        figure.legend.push(Key::Line {
            casing: None,
            text: format!("other runs ({others})"),
            stroke: Stroke::exact(CONTEXT_COLOR, curve_line(sizes, 0.8)),
            glyph: Some((MarkerShape::Circle, CONTEXT_PAINT, curve_marker(sizes, 1.8))),
        });
    }
    if any_open {
        figure.legend.push(open_key(curve_marker(sizes, 3.6)));
    }
    figure.notes = scale.notes.clone();
    if many && !highlighted.is_empty() {
        figure
            .notes
            .push("grey: other runs; colored: the non-dominated runs of the cost view".into());
    }
    figure.notes.extend(rule.note);
    if taken_main.alternated || taken_strip.alternated || taken_purity.alternated {
        figure.notes.push(ALTERNATE_NOTE.into());
    }
    if marked_names {
        figure.notes.push(DEGREE_NOTE.into());
    }
    figure
}

/// Return the marker groups of the last-value views: plain and reference runs, filled and open.
/// Each group holds the run positions, the shape, the color, and whether it is open.
fn run_groups(runs: &[Run]) -> Vec<(Vec<usize>, MarkerShape, [u8; 3], bool)> {
    let mut groups = Vec::new();
    for (reference, is_open) in [(false, false), (false, true), (true, false), (true, true)] {
        let members: Vec<usize> = (0..runs.len())
            .filter(|&i| runs[i].reference == reference && runs[i].open() == is_open)
            .collect();
        if !members.is_empty() {
            let (shape, color) = if reference {
                (MarkerShape::Diamond, REFERENCE_RUN_COLOR)
            } else {
                (MarkerShape::Circle, item_color(0))
            };
            groups.push((members, shape, color, is_open));
        }
    }
    groups
}

/// Return the legend keys of the marker groups: `run` and `reference run` (filled when a filled
/// marker of the kind is drawn, else open), and the open key when some run is open. The glyphs
/// have the radius of the group markers, [`GROUP_MARKER`] pixels.
fn group_keys(groups: &[(Vec<usize>, MarkerShape, [u8; 3], bool)]) -> Vec<Key> {
    let mut keys = Vec::new();
    for (shape, text) in [
        (MarkerShape::Circle, "run"),
        (MarkerShape::Diamond, "reference run"),
    ] {
        let kind: Vec<_> = groups.iter().filter(|g| g.1 == shape).collect();
        if let Some(first) = kind.first() {
            let filled = kind.iter().any(|g| !g.3);
            keys.push(Key::Glyph {
                text: text.into(),
                shape,
                paint: marker_paint(first.2, !filled),
                radius: GROUP_MARKER,
            });
        }
    }
    if groups.iter().any(|g| g.3) {
        keys.push(open_key(GROUP_MARKER));
    }
    keys
}

/// View 2, `PerformanceComparison-Cost`: last measure against total evaluations, with the
/// non-dominated front.
///
/// `height_scale` is the factor of the row height, as in [`evaluations_view`].
fn cost_view(
    runs: &[Run],
    box_run: Option<&Run>,
    scale: &BatchMeasureScale,
    column: FigureColumn,
    height_scale: f64,
) -> FigureSpec {
    let single = column == FigureColumn::Single;
    let height = 300.0 * height_scale;
    let sizes = FigureText::for_column(column);
    let mut figure = figure(f64::from(column.width()), sizes);
    let lasts: Vec<[f64; 3]> = runs.iter().map(Run::last).collect();
    let measure: Vec<f64> = lasts.iter().map(|l| l[0]).collect();
    let purity: Vec<f64> = lasts.iter().map(|l| l[1]).collect();
    let evaluations: Vec<f64> = lasts.iter().map(|l| l[2]).collect();
    let box_last = box_run.map(Run::last);
    let finite: Vec<bool> = (0..runs.len())
        .map(|i| measure[i].is_finite() && evaluations[i].is_finite())
        .collect();
    let front = non_dominated_runs(&measure, &evaluations);
    let points = |members: &[usize]| {
        let mut distinct: Vec<(f64, f64)> = Vec::new();
        for &i in members {
            if !distinct.contains(&(evaluations[i], measure[i])) {
                distinct.push((evaluations[i], measure[i]));
            }
        }
        distinct.len()
    };
    let front_points = points(&front);
    let pure_measure: Vec<f64> = (0..runs.len())
        .map(|i| {
            if purity[i] >= 1.0 {
                measure[i]
            } else {
                f64::NAN
            }
        })
        .collect();
    let pure_front = non_dominated_runs(&pure_measure, &evaluations);
    let pure_points = points(&pure_front);
    let step = |members: &[usize]| -> Vec<[f64; 2]> {
        let mut path = Vec::new();
        for (k, &i) in members.iter().enumerate() {
            if k > 0 {
                path.push([evaluations[i], measure[members[k - 1]]]);
            }
            path.push([evaluations[i], measure[i]]);
        }
        path
    };
    // Axes.
    let largest = finite_max(
        (0..runs.len())
            .filter(|&i| finite[i])
            .map(|i| evaluations[i])
            .chain(box_last.map(|l| l[2])),
    )
    .unwrap_or(0.0)
    .max(1.0);
    let x = count_axis(
        1.1 * largest,
        largest,
        "total evaluations",
        if single { 3 } else { 6 },
        false,
    );
    let shown: Vec<f64> = measure
        .iter()
        .copied()
        .chain(box_last.map(|l| l[0]))
        .collect();
    let guide = scale.measure_reference.as_ref().map(|(value, _)| *value);
    let range = value_range(&shown, 0.12, &shown, guide.as_slice());
    let mut panel = Panel::new(
        x,
        AxisSpec::linear(range[0], range[1], &scale.final_label)
            .with_ticks(nice_ticks(range[0], range[1], 5)),
    );
    // Front lines and rings, the guide, then the markers. The front that ignores purity is a
    // wide light line under the dark dash-dot front of the runs with purity 1.
    if front_points > 1 {
        panel.marks.push(Mark::Line {
            points: step(&front),
            stroke: Stroke::exact(FRONT_COLOR, FRONT_WIDTH),
        });
    }
    let pure_line = pure_points > 1;
    if pure_line {
        panel.marks.push(Mark::Line {
            points: step(&pure_front),
            stroke: Stroke::exact(PURE_FRONT_COLOR, 1.2).dashed(&pure_dash()),
        });
    }
    if let Some((value, _)) = &scale.measure_reference {
        panel.marks.push(Mark::HLine {
            y: *value,
            x: [Pos::Frac(0.0), Pos::Frac(1.0)],
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.0).dashed(BOX_DASH),
        });
    }
    for &i in &front {
        panel.marks.push(Mark::Ring {
            point: [evaluations[i], measure[i]],
            radius: FRONT_RING,
            color: GUIDE_COLOR,
        });
    }
    let groups = run_groups(runs);
    // A white halo of 0.8 pixels past the outline of each marker, drawn with that marker, keeps two
    // runs at almost one point two marks: the later one cuts its outline into the earlier one, as
    // in DesignOptPy.
    let halo = GlyphPaint {
        fill: Some(crate::style::BACKGROUND_COLOR),
        edge: None,
        opacity: 1.0,
    };
    for (members, shape, color, is_open) in &groups {
        for &i in members {
            let point = vec![[evaluations[i], measure[i]]];
            panel.marks.push(Mark::Glyphs {
                points: point.clone(),
                shape: *shape,
                radius: GROUP_MARKER + 0.5 + 0.8,
                paint: halo,
            });
            panel.marks.push(Mark::Glyphs {
                points: point,
                shape: *shape,
                radius: GROUP_MARKER,
                paint: marker_paint(*color, *is_open),
            });
        }
    }
    if let Some(last) = box_last {
        panel.marks.push(Mark::Glyphs {
            points: vec![[last[2], last[0]]],
            shape: MarkerShape::Square,
            radius: GROUP_MARKER,
            paint: marker_paint(NEUTRAL_COLOR, last[1] < 1.0),
        });
    }
    let drawn_points = finite.iter().filter(|f| **f).count();
    figure.plotted += drawn_points;
    figure.skipped += runs.len() - drawn_points;
    if let Some(last) = box_last {
        if last[0].is_finite() && last[2].is_finite() {
            figure.plotted += 1;
        } else {
            figure.skipped += 1;
        }
    }
    // Labels: references first, then the front, then the others with the fewest neighbors.
    let text = FrameText::of(figure.text);
    let width =
        (figure.width - left_margin(&panel, height, text) - right_margin(&panel, height, text))
            .max(20.0);
    let place = |i: usize| screen(&panel, [evaluations[i], measure[i]], width, height);
    let neighbors = |i: usize| -> usize {
        let Some((x0, y0)) = place(i) else { return 0 };
        (0..runs.len())
            .filter_map(place)
            .filter(|(x1, y1)| (x1 - x0).hypot(y1 - y0) < 30.0)
            .count()
    };
    let mut priority: Vec<usize> = (0..runs.len())
        .filter(|&i| runs[i].reference && finite[i])
        .collect();
    priority.extend(
        front
            .iter()
            .copied()
            .filter(|i| !runs[*i].reference && finite[*i]),
    );
    let mut rest: Vec<usize> = (0..runs.len())
        .filter(|&i| finite[i] && !runs[i].reference && !front.contains(&i))
        .collect();
    rest.sort_by_key(|&i| (neighbors(i), i));
    priority.extend(rest);
    let mut lines = Vec::new();
    if front_points > 1 {
        lines.push(step(&front));
    }
    if pure_line {
        lines.push(step(&pure_front));
    }
    if let Some((value, _)) = &scale.measure_reference {
        lines.push(vec![[panel.x.low, *value], [panel.x.high, *value]]);
    }
    let extra: Vec<[f64; 2]> = box_last
        .map(|last| [last[2], last[0]])
        .into_iter()
        .collect();
    // The outer edge of each drawn mark: the ring of a front run (radius 8, stroke 1.2), or the
    // run marker otherwise.
    let radii: Vec<f64> = priority
        .iter()
        .map(|i| if front.contains(i) { 8.6 } else { 4.2 })
        .collect();
    // Up to MANY_RUNS runs, overlapping points get a stacked label, as in DesignOptPy; more runs
    // get cluster letters and a key.
    // A ring that encloses the marker center of a dominated run does not show which of the two
    // runs it marks: the label of the ringed run says so, as in DesignOptPy.
    let enclosing = |i: usize| -> bool {
        let Some((x0, y0)) = place(i) else {
            return false;
        };
        front.contains(&i)
            && (0..runs.len())
                .filter(|j| finite[*j] && !front.contains(j))
                .filter_map(place)
                .any(|(x1, y1)| (x1 - x0).hypot(y1 - y0) < FRONT_RING)
    };
    let placed = label_points(
        &panel,
        &priority
            .iter()
            .map(|&i| {
                let suffix = if enclosing(i) { " (non-dominated)" } else { "" };
                (
                    [evaluations[i], measure[i]],
                    format!("{}{suffix}", runs[i].name),
                )
            })
            .collect::<Vec<_>>(),
        &priority.iter().map(|&i| runs[i].open()).collect::<Vec<_>>(),
        runs.len() > MANY_RUNS,
        &radii,
        &extra,
        &lines,
        FRONT_WIDTH,
        [width, height],
        sizes.text,
    );
    panel.marks.extend(placed.marks);
    let unlabeled: Vec<usize> = placed.unlabeled.iter().map(|&k| priority[k]).collect();
    if let Some((value, name)) = &scale.measure_reference {
        let mut drawn: Vec<[f64; 2]> = (0..runs.len())
            .map(|i| [evaluations[i], measure[i]])
            .collect();
        drawn.extend(box_last.map(|last| [last[2], last[0]]));
        panel.marks.push(guide_name(
            &panel, *value, name, &drawn, width, height, sizes.text,
        ));
    }
    figure.rows.push(PanelRow::single(height, panel));
    // Legend.
    figure.legend = group_keys(&groups);
    let ring = GlyphPaint {
        fill: None,
        edge: Some((GUIDE_COLOR, 1.0)),
        opacity: 1.0,
    };
    figure.legend.push(if front_points > 1 {
        Key::Line {
            casing: None,
            text: "non-dominated (purity ignored)".into(),
            stroke: Stroke::exact(FRONT_COLOR, FRONT_WIDTH),
            glyph: Some((MarkerShape::Circle, ring, FRONT_RING)),
        }
    } else {
        Key::Glyph {
            text: "non-dominated (purity ignored)".into(),
            shape: MarkerShape::Circle,
            paint: ring,
            radius: FRONT_RING,
        }
    });
    if pure_line {
        figure.legend.push(Key::Line {
            casing: None,
            text: "front of the runs with purity 1".into(),
            stroke: Stroke::exact(PURE_FRONT_COLOR, 1.2).dashed(&pure_dash()),
            glyph: None,
        });
    }
    if let Some(last) = box_last {
        figure.legend.push(Key::Glyph {
            text: "box run".into(),
            shape: MarkerShape::Square,
            paint: marker_paint(NEUTRAL_COLOR, last[1] < 1.0),
            radius: GROUP_MARKER,
        });
        if last[1] < 1.0 && !purity.iter().any(|p| *p < 1.0) {
            figure.legend.push(open_key(GROUP_MARKER));
        }
    }
    // The key comes first, directly below the plot, so a reader finds a cluster letter and its
    // runs on a short path.
    figure.notes = Vec::new();
    if !placed.clusters.is_empty() {
        let symbol = scale.final_label.lines().last().unwrap_or("").trim();
        figure.notes.push(format!(
            "key: letter = overlapping points, highest first, with their {symbol}"
        ));
        let values = fixed_decimals(&measure);
        let mut marked = false;
        for (letter, members) in &placed.clusters {
            let names: Vec<String> = members
                .iter()
                .map(|&k| {
                    let i = priority[k];
                    marked |= runs[i].open();
                    let degree = if runs[i].open() { "°" } else { "" };
                    // A reference run says so: the reference marker of the cluster belongs to
                    // it.
                    let role = if runs[i].reference {
                        " (reference)"
                    } else {
                        ""
                    };
                    format!("{}{degree}{role} {}", runs[i].name, values[i])
                })
                .collect();
            figure.notes.push(format!("{letter}: {}", names.join(", ")));
        }
        if marked {
            figure
                .notes
                .push("° in the key: last sample purity below 1".into());
        }
    }
    figure.notes.extend(scale.notes.iter().cloned());
    // The members are named: a ring can enclose the markers of two runs at one cost.
    let mut front_names: Vec<&str> = front.iter().map(|&i| runs[i].name.as_str()).collect();
    front_names.sort_unstable();
    figure.notes.push(format!(
        "non-dominated ({}): no other run has at least its measure at no more cost and is strictly better in one",
        front_names.join(", ")
    ));
    if pure_points == 1 && pure_front != front {
        let names: Vec<&str> = pure_front.iter().map(|&i| runs[i].name.as_str()).collect();
        figure.notes.push(format!(
            "front of the runs with purity 1: {} alone",
            names.join(", ")
        ));
    }
    if placed.stacked {
        // The merge rule and the degree sign are explained only when a label uses them.
        figure.notes.push(format!(
            "merged labels: overlapping points from top to bottom{}",
            if placed.marked {
                "; °: last sample purity below 1"
            } else {
                ""
            }
        ));
    }
    if !unlabeled.is_empty() {
        let names: Vec<&str> = unlabeled.iter().map(|&i| runs[i].name.as_str()).collect();
        figure.notes.push(format!(
            "unlabeled (no room): {}; see the final-value view",
            names.join(", ")
        ));
    }
    figure
}

/// View 3, `PerformanceComparisonFinal`: one row per run with the last measure, the last purity,
/// and the total evaluations.
fn final_view(
    runs: &[Run],
    box_run: Option<&Run>,
    scale: &BatchMeasureScale,
    single: bool,
) -> FigureSpec {
    let column = if single {
        FigureColumn::Single
    } else {
        FigureColumn::Full
    };
    let sizes = FigureText::for_column(column);
    let mut figure = figure(f64::from(column.width()), sizes);
    let has_box = box_run.is_some();
    let count = runs.len() + usize::from(has_box);
    // Rows from the top: the box run first, then the runs in case order.
    let row_of = |i: usize| (count - 1 - i) as f64;
    let ordered: Vec<&Run> = box_run.into_iter().chain(runs).collect();
    let lasts: Vec<[f64; 3]> = ordered.iter().map(|run| run.last()).collect();
    let column_values = |k: usize| -> Vec<f64> { lasts.iter().map(|l| l[k]).collect() };
    let (measures, purities, totals) = (column_values(0), column_values(1), column_values(2));
    let names: Vec<(f64, String)> = ordered
        .iter()
        .enumerate()
        .map(|(i, run)| (row_of(i), run.name.clone()))
        .collect();
    // Only the first panel names the rows; the others have no row ticks.
    let rows_axis = |labels: bool| {
        AxisSpec::linear(-0.7, count as f64 - 0.3, "").with_ticks(TickSpec::Fixed(if labels {
            names.clone()
        } else {
            Vec::new()
        }))
    };
    let reference_rows: Vec<usize> = (0..runs.len()).filter(|&i| runs[i].reference).collect();
    let mut guides: Vec<(f64, Vec<f64>, String)> = Vec::new();
    if let Some(run) = box_run {
        guides.push((run.last()[0], BOX_DASH.to_vec(), "box-run measure".into()));
    }
    if let [only] = reference_rows.as_slice() {
        guides.push((
            runs[*only].last()[0],
            COMPONENT_DASHES[1].to_vec(),
            format!("measure of reference run {}", runs[*only].name),
        ));
    }
    let measure_label = panel_label(&scale.final_label, single);
    let wide = is_wide(
        &measures
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect::<Vec<_>>(),
    );
    let measure_axis = if wide {
        let low = finite_min(measures.iter().copied()).unwrap_or(1.0);
        let high = finite_max(measures.iter().copied()).unwrap_or(10.0);
        // A margin of 10 % of the span in decades (DesignOptPy `margins(x=0.1)` on a logarithmic
        // axis). The span is a difference of logarithms: the ratio `high / low` can overflow
        // although the widened limits exist.
        let pad = 10f64.powf(0.1 * (high.log10() - low.log10()));
        let [left, right] = log_limits(low, high, pad);
        AxisSpec::log(left, right, &measure_label)
    } else {
        let guide_values: Vec<f64> = guides.iter().map(|g| g.0).collect();
        let spanned: Vec<f64> = measures
            .iter()
            .copied()
            .chain(guide_values.clone())
            .collect();
        let range = value_range(&measures, 0.1, &spanned, &guide_values);
        let axis = AxisSpec::linear(range[0], range[1], &measure_label);
        if single {
            let ticks = Ticks::new(
                Axis {
                    low: range[0],
                    high: range[1],
                },
                2,
                false,
            )
            .values
            .into_iter()
            .filter(|v| *v >= range[0] && *v <= range[1])
            .collect::<Vec<f64>>();
            let chosen = if ticks.len() >= 3 {
                vec![ticks[0], ticks[ticks.len() - 1]]
            } else {
                ticks
            };
            axis.with_ticks(TickSpec::Fixed(
                chosen
                    .into_iter()
                    .map(|v| (v, crate::sso_text::math_number(v)))
                    .collect(),
            ))
        } else {
            axis.with_ticks(nice_ticks(range[0], range[1], 5))
        }
    };
    let largest = finite_max(totals.iter().copied()).unwrap_or(0.0).max(0.0);
    let evaluation_axis = count_axis(
        if largest > 0.0 { 1.1 * largest } else { 1.0 },
        largest,
        &panel_label("total evaluations", single),
        if single { 2 } else { 4 },
        true,
    );
    let mut panels = vec![
        Panel::new(measure_axis, rows_axis(true)),
        Panel::new(
            AxisSpec::linear(0.0, 1.05, &panel_label("last sample purity", single))
                .with_ticks(purity_ticks()),
            rows_axis(false),
        ),
        Panel::new(evaluation_axis, rows_axis(false)),
    ];
    // Separators between families and below the box row.
    let mut breaks: Vec<f64> = (1..runs.len())
        .filter(|&r| runs[r].family != runs[r - 1].family)
        .map(|r| {
            let i = r + usize::from(has_box);
            0.5 * (row_of(i - 1) + row_of(i))
        })
        .collect();
    if has_box && !runs.is_empty() {
        breaks.push(0.5 * (row_of(0) + row_of(1)));
    }
    let groups = run_groups(runs);
    let height = (20.0 * count as f64 + 24.0) * column.height_scale().max(0.8);
    // The data widths, not the cells, follow the shares (equal, or 1.25 : 0.75 : 1.25 at single
    // width): each cell adds the margin of its panel, so the run names of the first panel do not
    // narrow its data area.
    let shares = if single { [1.25, 0.75, 1.25] } else { [1.0; 3] };
    let weights: Vec<f64> = {
        let text = FrameText::of(figure.text);
        let margins: Vec<f64> = panels
            .iter()
            .map(|panel| left_margin(panel, height, text) + right_margin(panel, height, text))
            .collect();
        let unit =
            ((figure.width - margins.iter().sum::<f64>()) / shares.iter().sum::<f64>()).max(20.0);
        margins
            .iter()
            .zip(shares)
            .map(|(margin, share)| share * unit + margin)
            .collect()
    };
    for (index, panel) in panels.iter_mut().enumerate() {
        panel.grid = false;
        let values = [&measures, &purities, &totals][index];
        if index == 0 {
            for (value, dash, _) in &guides {
                panel.marks.push(Mark::VLine {
                    x: *value,
                    stroke: Stroke::solid(NEUTRAL_COLOR, 1.1)
                        .dashed(&dash.iter().map(|d| d * 1.1).collect::<Vec<f64>>()),
                });
            }
        }
        // Faint row guides help the eye follow one run across the three panels.
        for i in 0..count {
            panel.marks.push(Mark::HLine {
                y: row_of(i),
                x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                stroke: Stroke::exact(ROW_GUIDE_COLOR, 0.8),
            });
        }
        for y in &breaks {
            panel.marks.push(Mark::HLine {
                y: *y,
                x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                stroke: Stroke::exact(PHASE_COLOR, 0.7),
            });
        }
        for (members, shape, color, is_open) in &groups {
            panel.marks.push(Mark::Glyphs {
                points: members
                    .iter()
                    .map(|&r| {
                        let i = r + usize::from(has_box);
                        [values[i], row_of(i)]
                    })
                    .collect(),
                shape: *shape,
                radius: GROUP_MARKER,
                paint: marker_paint(*color, *is_open),
            });
        }
        if has_box {
            panel.marks.push(Mark::Glyphs {
                points: vec![[values[0], row_of(0)]],
                shape: MarkerShape::Square,
                radius: BOX_ROW_MARKER,
                paint: marker_paint(NEUTRAL_COLOR, purities[0] < 1.0),
            });
        }
        count_into(&mut figure, values);
    }
    // Values beside the dots: right of a dot, or left of a dot in the right quarter; never on a
    // guide line.
    let row = PanelRow {
        height,
        panels: panels.clone(),
        weights: weights.clone(),
        gap: 0.0,
        heading: String::new(),
    };
    let widths = row_widths(&row, figure.width, FrameText::of(figure.text));
    let purity_texts: Vec<String> = purities.iter().map(|p| format!("{p:.3}")).collect();
    for (index, texts) in [
        (0, fixed_decimals(&measures)),
        (1, purity_texts),
        (2, count_texts(&totals)),
    ] {
        let values = [&measures, &purities, &totals][index];
        let panel_width = widths[index];
        let mut marks = Vec::new();
        for (i, text) in texts.into_iter().enumerate() {
            let Some(fraction) = panels[index].x.fraction(values[i]) else {
                continue;
            };
            let needed = text_width(&crate::escape(&text), sizes.text) + 9.0;
            let dot = fraction * panel_width;
            let right = if single {
                let (fits_right, fits_left) = (dot + needed <= panel_width, dot - needed >= 0.0);
                fits_right || (!fits_left && panel_width - dot >= dot)
            } else {
                fraction < 0.75
            };
            // A text that a guide line would cross starts 3 pixels past the line, on its side.
            let mut dx = if right { 9.0 } else { -9.0 };
            let width = needed - 9.0;
            for (guide, _, _) in guides.iter().filter(|_| index == 0) {
                let Some(line) = panels[0].x.fraction(*guide).map(|f| f * panel_width - dot) else {
                    continue;
                };
                let (start, end) = if right {
                    (dx, dx + width)
                } else {
                    (dx - width, dx)
                };
                if (start - 1.0..=end + 1.0).contains(&line) {
                    dx = if right { line + 3.0 } else { line - 3.0 };
                }
            }
            marks.push(Mark::Text {
                x: Pos::Data(values[i]),
                y: Pos::Data(row_of(i)),
                dx,
                dy: 4.0,
                text,
                anchor: if right { Anchor::Start } else { Anchor::End },
                color: VALUE_TEXT,
                size: sizes.text,
                clip: false,
            });
        }
        panels[index].marks.extend(marks);
    }
    figure.rows.push(PanelRow {
        height,
        panels,
        weights,
        gap: 0.0,
        heading: String::new(),
    });
    figure.legend = group_keys(&groups);
    if has_box {
        figure.legend.push(Key::Glyph {
            text: "box run".into(),
            shape: MarkerShape::Square,
            paint: marker_paint(NEUTRAL_COLOR, purities[0] < 1.0),
            radius: BOX_ROW_MARKER,
        });
        if purities[0] < 1.0 && !runs.iter().any(Run::open) {
            figure.legend.push(open_key(GROUP_MARKER));
        }
    }
    for (_, dash, label) in guides {
        figure.legend.push(Key::Line {
            casing: None,
            text: label,
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.1)
                .dashed(&dash.iter().map(|d| d * 1.1).collect::<Vec<f64>>()),
            glyph: None,
        });
    }
    figure.notes = scale.notes.clone();
    figure
}

/// Draw the one-option sensitivity view of one selection.
///
/// Each `measure` is divided by `scale.normalization`. The view draws the text sizes of
/// its width class (see [`crate::FigureOptions::with_shape`]) with the
/// [`crate::TextInterpreter::Tex`] markup.
///
/// The result is one figure with three stacked panels that share the option value as horizontal
/// coordinate: the last measure, the total evaluations (`0` to `1.15 max(1, largest finite
/// total)`), and the last sample purity (`[0, 1.05]`). Small grey dots show every related run (the
/// individual runs and the other runs), open below purity 1; the legend key `other runs (other
/// options differ)` appears when some other run exists. Blue points joined by a line show the
/// individual runs (`only <option> changed`), with the purity written below a point below 1. A dark
/// diamond marks the reference run (`reference run <ID>`). `+n hidden` below left of a marker counts
/// the other runs whose marker lies inside its outline, per panel, with their values where they
/// differ and the number of hidden runs of the other fill (`+1 hidden (1 open)`). The option axis is logarithmic when all related option values are
/// positive and span more than a factor of 100; on a linear axis, ticks stand at the tested values
/// when 2 to 8 distinct values are far enough apart. The horizontal label is `option <name>
/// (<source>)`, or `option growth_rate (<source>, before clipping)` when an individual run started
/// at a clipped growth rate; such runs get no line. For `growth_rate`, a hatched band or `ran at`
/// texts mark the runs that the optimizer clipped. A nonfinite value draws no point and counts in
/// `skipped`; the evaluation axis takes only finite totals.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for a zero `max_points`, a normalization that is not
/// finite and positive, a `value_source` other than `executed` or `declared`, a text over 4096
/// bytes or with a character that XML 1.0 forbids, more records than `max_points`, or labels so
/// wide that a data area would leave the figure ("figure is too small for its text sizes").
pub fn batch_sensitivity_svg(
    view: &SensitivityView<'_>,
    scale: &BatchMeasureScale,
    options: &BatchViewOptions,
) -> Result<SvgPlot> {
    validate_common(scale, options)?;
    if !matches!(view.value_source, "executed" | "declared") {
        return Err(invalid("value_source must be executed or declared"));
    }
    let option = identifier(view.option_name);
    let reference_name = identifier(view.reference_id);
    crate::diagnostic::label_check(&option)?;
    crate::diagnostic::label_check(&reference_name)?;
    let column = options.column;
    let build = |height_scale: f64| {
        sensitivity_figure(view, &option, &reference_name, scale, column, height_scale)
    };
    let mut figure = build(column.height_scale());
    // The view takes a figure shape (see `shape_frame`): it is built again with its row heights
    // scaled to fill the frame.
    if let Some((height, factor)) = shape_frame(&figure, column, false) {
        figure = build(column.height_scale() * factor);
        figure.fixed_height = Some(height);
    }
    if figure.plotted + figure.skipped > options.max_points {
        return Err(invalid("view records exceed max_points"));
    }
    let mut plot = render(&figure)?;
    plot.svg = stroked_plus(&plot.svg);
    Ok(plot)
}

/// Return `svg` with the leading "+" of each text element (the "+n" counts and their note) in a
/// `tspan` stroked in the text fill, 0.017 em wide.
///
/// The "+" of the bundled face is a hairline beside digits of full weight, and "+" is the
/// symbol that the note defines. The stroke gives it the weight of the digits; the text keeps
/// one glyph, so search and copy still read "+n".
fn stroked_plus(svg: &str) -> String {
    let mut out = String::with_capacity(svg.len() + 256);
    let mut rest = svg;
    while let Some(start) = rest.find("<text ") {
        let Some(close) = rest[start..].find('>').map(|i| start + i) else {
            break;
        };
        let tag = &rest[start..close];
        let attribute = |name: &str| {
            let key = format!(" {name}=\"");
            tag.find(&key).and_then(|i| {
                let value = &tag[i + key.len()..];
                value.find('"').map(|end| &value[..end])
            })
        };
        let (fill, size) = (attribute("fill"), attribute("font-size"));
        out.push_str(&rest[..=close]);
        rest = &rest[close + 1..];
        if let (Some(body), Some(fill), Some(size)) = (
            rest.strip_prefix('+'),
            fill,
            size.and_then(|size| size.parse::<f64>().ok()),
        ) {
            out.push_str(&format!(
                "<tspan stroke=\"{fill}\" stroke-width=\"{:.2}\">+</tspan>",
                0.017 * size
            ));
            rest = body;
        }
    }
    out.push_str(rest);
    out
}

/// Return the drawn values of a sensitivity point: option value, measure, evaluations, purity.
fn drawn(point: &SensitivityPoint, scale: &BatchMeasureScale) -> [f64; 4] {
    let finite = |v: f64| if v.is_finite() { v } else { f64::NAN };
    [
        finite(point.option_value),
        scaled_measure(point.measure, scale),
        finite(point.evaluations),
        finite(point.purity),
    ]
}

/// Build the sensitivity figure of one selection (see [`batch_sensitivity_svg`]) with its row
/// heights times `height_scale`.
fn sensitivity_figure(
    view: &SensitivityView<'_>,
    option: &str,
    reference_name: &str,
    scale: &BatchMeasureScale,
    column: FigureColumn,
    height_scale: f64,
) -> FigureSpec {
    let single = column == FigureColumn::Single;
    let heights = [
        210.0 * height_scale,
        140.0 * height_scale,
        112.0 * height_scale,
    ];
    let sizes = FigureText::for_column(column);
    let mut figure = figure(f64::from(column.width()), sizes);
    let mut individual: Vec<[f64; 4]> = view.individual.iter().map(|p| drawn(p, scale)).collect();
    let mut started: Vec<Option<f64>> = view.individual.iter().map(|p| p.started_rate).collect();
    let mut order: Vec<usize> = (0..individual.len()).collect();
    order.sort_by(|&a, &b| individual[a][0].total_cmp(&individual[b][0]));
    individual = order.iter().map(|&i| individual[i]).collect();
    started = order.iter().map(|&i| started[i]).collect();
    let others: Vec<[f64; 4]> = view.others.iter().map(|p| drawn(p, scale)).collect();
    let related: Vec<[f64; 4]> = individual.iter().chain(&others).copied().collect();
    let related_started: Vec<Option<f64>> = started
        .iter()
        .copied()
        .chain(view.others.iter().map(|p| p.started_rate))
        .collect();
    let reference = drawn(&view.reference, scale);
    let growth = view.option_name == "growth_rate";
    let is_clipped: Vec<bool> = individual
        .iter()
        .zip(&started)
        .map(|(point, rate)| {
            growth && rate.is_some_and(|r| point[0].is_finite() && clipped(r, point[0]))
        })
        .collect();
    let any_clipped = is_clipped.iter().any(|c| *c);
    // Horizontal axis over the related option values.
    let values: Vec<f64> = related
        .iter()
        .map(|p| p[0])
        .filter(|v| v.is_finite())
        .collect();
    let wide = is_wide(&values);
    let (low, high) = (
        finite_min(values.iter().copied()).unwrap_or(0.0),
        finite_max(values.iter().copied()).unwrap_or(1.0),
    );
    let label = format!(
        "option {option} ({}{})",
        view.value_source,
        if any_clipped { ", before clipping" } else { "" }
    );
    let mut x_axis = if wide {
        // A margin of 6 % of the span in decades, computed as in the final-value view.
        let pad = 10f64.powf(0.06 * (high.log10() - low.log10()));
        let [left, right] = log_limits(low, high, pad);
        AxisSpec::log(left, right, &label)
    } else {
        let span = high - low;
        let pad = if span > 0.0 {
            0.06 * span
        } else {
            (0.05 * low.abs()).max(1e-12)
        };
        AxisSpec::linear(low - pad, high + pad, &label)
    };
    let mut tested_ticks: Option<Vec<f64>> = None;
    if !wide {
        let mut tested: Vec<f64> = values
            .iter()
            .map(|v| format!("{v:.12}").parse::<f64>().unwrap_or(*v))
            .collect();
        tested.sort_by(f64::total_cmp);
        tested.dedup();
        let spread = tested.last().copied().unwrap_or(0.0) - tested.first().copied().unwrap_or(0.0);
        let factor = if single { 6.4 / 3.4 } else { 1.0 };
        let gap = tested
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min);
        if (2..=8).contains(&tested.len()) && gap >= 0.05 * spread * factor {
            x_axis = x_axis.with_ticks(TickSpec::Fixed(
                tested.iter().copied().zip(tick_texts(&tested)).collect(),
            ));
            tested_ticks = Some(tested);
        }
    }
    let hidden_axis = |axis: &AxisSpec| {
        let mut axis = axis.clone().unlabeled();
        axis.label = String::new();
        axis
    };
    // Vertical axes.
    let guide = scale.measure_reference.as_ref().map(|(value, _)| *value);
    let measures: Vec<f64> = related.iter().map(|p| p[1]).collect();
    let spanned: Vec<f64> = measures.iter().copied().chain(guide).collect();
    let measure_range = value_range(&spanned, 0.15, &spanned, &[]);
    let largest_total = finite_max(related.iter().map(|p| p[2]))
        .unwrap_or(1.0)
        .max(1.0);
    let mut panels = [
        Panel::new(
            hidden_axis(&x_axis),
            AxisSpec::linear(measure_range[0], measure_range[1], &scale.final_label)
                .with_ticks(nice_ticks(measure_range[0], measure_range[1], 5)),
        ),
        Panel::new(
            hidden_axis(&x_axis),
            count_axis(
                1.15 * largest_total,
                largest_total,
                "total evaluations",
                if single { 2 } else { 4 },
                true,
            ),
        ),
        Panel::new(
            x_axis.clone(),
            AxisSpec::linear(0.0, 1.05, "last sample\npurity").with_ticks(purity_ticks()),
        ),
    ];
    // Growth-rate clipping marks over all related runs.
    let mut mark_notes = Vec::new();
    let clipped_related: Vec<usize> = (0..related.len())
        .filter(|&i| {
            growth
                && related_started[i]
                    .is_some_and(|r| related[i][0].is_finite() && clipped(r, related[i][0]))
        })
        .collect();
    let mut band: Option<(f64, bool)> = None;
    if !clipped_related.is_empty() {
        let rate = |i: usize| related_started[i].expect("a clipped run has a started rate");
        let mut rates: Vec<f64> = clipped_related
            .iter()
            .map(|&i| format!("{:.12}", rate(i)).parse::<f64>().unwrap_or(rate(i)))
            .collect();
        rates.sort_by(f64::total_cmp);
        rates.dedup();
        let above = clipped_related.iter().all(|&i| related[i][0] > rate(i));
        let below = clipped_related.iter().all(|&i| related[i][0] < rate(i));
        if rates.len() == 1 && (above || below) {
            let limit = rates[0];
            let beyond: Vec<usize> = (0..related.len())
                .filter(|&i| {
                    let value = related[i][0];
                    (if above { value > limit } else { value < limit }) && clipped(value, limit)
                })
                .collect();
            if beyond == clipped_related {
                band = Some((limit, above));
            }
        }
        if band.is_none() {
            for &i in &clipped_related {
                panels[0].marks.push(Mark::Text {
                    x: Pos::Data(related[i][0]),
                    y: Pos::Frac(1.0),
                    dx: 0.0,
                    dy: 14.0,
                    text: format!("ran at {}", number(rate(i))),
                    anchor: Anchor::Middle,
                    color: NEUTRAL_COLOR,
                    size: sizes.text,
                    clip: true,
                });
            }
            mark_notes.push("ran at: the optimizer clipped the requested growth rate to [minimum_growth_rate, maximum_growth_rate]; the run started at the written rate".to_string());
        }
    }
    if let Some((limit, above)) = band {
        let (low_edge, high_edge) = (panels[2].x.low, panels[2].x.high);
        for panel in &mut panels {
            panel.marks.push(Mark::Span {
                x: if above {
                    [limit, high_edge]
                } else {
                    [low_edge, limit]
                },
                y: [0.0, 1.0],
                fill: Fill::plain(NEUTRAL_COLOR, 0.05)
                    .hatched(Some(Hatch::Forward), [0xD6, 0xD6, 0xD6]),
            });
            panel.marks.push(Mark::VLine {
                x: limit,
                stroke: Stroke::solid(NEUTRAL_COLOR, 1.0).dashed(&crate::sso_frame::DOTTED),
            });
        }
        // A tick at the limit on a linear axis, unless a tick lies within 6 % of the axis span.
        if !wide {
            let span = high_edge - low_edge;
            let mut ticks = tested_ticks.clone().unwrap_or_else(|| {
                Ticks::new(
                    Axis {
                        low: low_edge,
                        high: high_edge,
                    },
                    5,
                    false,
                )
                .values
                .into_iter()
                .filter(|v| *v >= low_edge && *v <= high_edge)
                .collect()
            });
            if ticks.iter().all(|t| (t - limit).abs() > 0.06 * span) {
                ticks.push(limit);
                ticks.sort_by(f64::total_cmp);
                let fixed =
                    TickSpec::Fixed(ticks.iter().copied().zip(tick_texts(&ticks)).collect());
                for panel in &mut panels {
                    panel.x.ticks = fixed.clone();
                }
            }
        }
        let fraction = panels[2].x.fraction(limit).unwrap_or(0.5);
        let narrow = if above {
            fraction > 0.55
        } else {
            fraction < 0.45
        };
        let inside = above != narrow;
        panels[0].marks.push(Mark::Text {
            x: Pos::Data(limit),
            y: Pos::Frac(1.0),
            dx: if inside { 7.0 } else { -7.0 },
            dy: 14.0,
            text: format!("initial growth capped at {}", general(limit)),
            anchor: if inside { Anchor::Start } else { Anchor::End },
            color: NEUTRAL_COLOR,
            size: sizes.text,
            clip: true,
        });
        mark_notes.push(format!(
            "hatched: requested growth rate {} {}; these runs started at the clipped rate {}",
            if above { "above" } else { "below" },
            general(limit),
            general(limit)
        ));
    }
    if let Some((value, _)) = &scale.measure_reference {
        panels[0].marks.push(Mark::HLine {
            y: *value,
            x: [Pos::Frac(0.0), Pos::Frac(1.0)],
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.0).dashed(BOX_DASH),
        });
    }
    // Points of every panel.
    // An open context point has a white face, as the open markers of the runs, and a darker, wider
    // edge, as in DesignOptPy: the white face of a small open marker is the only cue of its purity.
    let context_paint = |is_open: bool| GlyphPaint {
        fill: Some(if is_open {
            crate::style::BACKGROUND_COLOR
        } else {
            CONTEXT_COLOR
        }),
        edge: Some(if is_open {
            (NEUTRAL_COLOR, 1.0)
        } else {
            (GUIDE_COLOR, 0.6)
        }),
        opacity: 1.0,
    };
    let blue = item_color(0);
    for (row, panel) in panels.iter_mut().enumerate() {
        let k = row + 1;
        for is_open in [false, true] {
            panel.marks.push(Mark::Glyphs {
                points: related
                    .iter()
                    .filter(|p| (p[3] < 1.0) == is_open)
                    .map(|p| [p[0], p[k]])
                    .collect(),
                shape: MarkerShape::Circle,
                radius: CONTEXT_MARKER,
                paint: context_paint(is_open),
            });
        }
        panel.marks.push(Mark::Line {
            points: individual
                .iter()
                .zip(&is_clipped)
                .filter(|(_, c)| !**c)
                .map(|(p, _)| [p[0], p[k]])
                .collect(),
            stroke: Stroke::solid(blue, 1.4),
        });
        for is_open in [false, true] {
            panel.marks.push(Mark::Glyphs {
                points: individual
                    .iter()
                    .filter(|p| (p[3] < 1.0) == is_open)
                    .map(|p| [p[0], p[k]])
                    .collect(),
                shape: MarkerShape::Circle,
                radius: INDIVIDUAL_MARKER,
                paint: marker_paint(blue, is_open),
            });
        }
        panel.marks.push(Mark::Glyphs {
            points: vec![[reference[0], reference[k]]],
            shape: MarkerShape::Diamond,
            radius: REFERENCE_MARKER,
            paint: marker_paint(REFERENCE_RUN_COLOR, reference[3] < 1.0),
        });
        for point in &related {
            if point[0].is_finite() && point[k].is_finite() {
                figure.plotted += 1;
            } else {
                figure.skipped += 1;
            }
        }
    }
    for point in &individual {
        if point[3] < 1.0 && point[0].is_finite() {
            panels[2].marks.push(Mark::Text {
                x: Pos::Data(point[0]),
                y: Pos::Data(point[3]),
                dx: 0.0,
                dy: 19.0,
                text: format!("{:.3}", point[3]),
                anchor: Anchor::Middle,
                color: VALUE_TEXT,
                size: sizes.text,
                clip: false,
            });
        }
    }
    // Equal totals of the joined runs form a flat line: its value is written once, above the
    // last joined point, so it reads without an estimate between the ticks. The text ends at
    // that point, so a "+n hidden" count, below left of the marker, stays clear of it.
    let costs: Vec<f64> = individual
        .iter()
        .map(|p| p[2])
        .chain([reference[2]])
        .collect();
    if costs.len() > 2
        && costs.iter().all(|c| c.is_finite() && *c == costs[0])
        && let Some(last) = individual
            .iter()
            .filter(|p| p[0].is_finite())
            .max_by(|a, b| a[0].total_cmp(&b[0]))
    {
        let totals: Vec<f64> = related.iter().map(|p| p[2]).chain([costs[0]]).collect();
        let text = count_texts(&totals).pop().unwrap_or_default();
        // The total belongs to the runs on the line only; other runs can differ.
        panels[1].marks.push(Mark::Text {
            x: Pos::Data(last[0]),
            y: Pos::Data(costs[0]),
            dx: -6.0,
            dy: -5.0,
            text: format!("joined runs: {text}"),
            anchor: Anchor::End,
            color: VALUE_TEXT,
            size: sizes.text,
            clip: false,
        });
    }
    for (row, panel) in panels.into_iter().enumerate() {
        let mut panel_row = PanelRow::single(heights[row], panel);
        if row == 2 {
            // The purity panel stands a little apart, so a reference marker near purity 1
            // stays clear of the tick marks of the evaluation panel.
            panel_row.gap = 8.0;
        }
        figure.rows.push(panel_row);
    }
    // "+n": other runs hidden under a marker, per panel, in screen pixels, as in DesignOptPy. An
    // other run is hidden when its marker lies inside the outline of a marker drawn above it,
    // within HIDDEN_TOLERANCE: a circle of outer radius r at the distance d lies in a circle of
    // inner radius a when d + r <= a, and in a diamond of inner radius a when
    // (|dx| + |dy|) / sqrt(2) + r <= a. A marker that stays partly visible is not counted. The
    // reference and the joined runs lie above the other runs, and open other runs above filled
    // ones (later points of one kind above earlier ones), so each other run goes to the first
    // marker above it that covers it.
    let width = stacked_width(&figure);
    /// A marker part of at most half a pixel does not show beside the dark outline of the marker
    /// above it.
    const HIDDEN_TOLERANCE: f64 = 0.5;
    /// One marker that covers other runs.
    struct Stack {
        /// The covering point: option value, then the three panel values.
        top: [f64; 4],
        /// Screen position of the covering marker, in pixels.
        at: (f64, f64),
        /// Shape and inner radius of the covering marker, in pixels.
        outline: (MarkerShape, f64),
        /// Panel values and purities of the hidden runs.
        hidden: Vec<(f64, f64)>,
        /// Whether the covering marker is the reference run, which the count then names.
        reference: bool,
    }
    let edge = |paint: GlyphPaint| paint.edge.map_or(0.0, |(_, w)| 0.5 * w);
    // Inner radius of the reference diamond and of the joined circles; outer radius of the other
    // runs, from their paint as drawn.
    let shown_outline = |p: &[f64; 4], is_reference: bool| {
        if is_reference {
            let paint = marker_paint(REFERENCE_RUN_COLOR, p[3] < 1.0);
            (MarkerShape::Diamond, REFERENCE_MARKER * 0.886 + edge(paint))
        } else {
            let paint = marker_paint(blue, p[3] < 1.0);
            (MarkerShape::Circle, INDIVIDUAL_MARKER + edge(paint))
        }
    };
    let mut others_order: Vec<&[f64; 4]> = others.iter().rev().collect();
    others_order.sort_by_key(|p| p[3] >= 1.0);
    let mut hidden_note = false;
    let mut fills: Vec<&str> = Vec::new();
    for (row, k) in (0..3).zip(1..4) {
        let panel = &figure.rows[row].panels[0];
        let at = |p: &[f64; 4]| screen(panel, [p[0], p[k]], width, heights[row]);
        let mut stacks: Vec<Stack> = std::iter::once((&reference, true))
            .chain(individual.iter().map(|p| (p, false)))
            .filter_map(|(p, is_reference)| {
                at(p).map(|xy| Stack {
                    top: *p,
                    at: xy,
                    outline: shown_outline(p, is_reference),
                    hidden: Vec::new(),
                    reference: is_reference,
                })
            })
            .collect();
        for &p in &others_order {
            let Some((x, y)) = at(p) else {
                continue;
            };
            let paint = context_paint(p[3] < 1.0);
            let outer = CONTEXT_MARKER + edge(paint);
            match stacks.iter_mut().find(|stack| {
                let (dx, dy) = ((x - stack.at.0).abs(), (y - stack.at.1).abs());
                let distance = match stack.outline.0 {
                    MarkerShape::Diamond => (dx + dy) / std::f64::consts::SQRT_2,
                    _ => dx.hypot(dy),
                };
                distance + outer <= stack.outline.1 + HIDDEN_TOLERANCE
            }) {
                Some(stack) => stack.hidden.push((p[k], p[3])),
                None => stacks.push(Stack {
                    top: *p,
                    at: (x, y),
                    outline: (MarkerShape::Circle, CONTEXT_MARKER + edge(paint)),
                    hidden: Vec::new(),
                    reference: false,
                }),
            }
        }
        // Screen positions and half widths of the value labels of the purity panel.
        let value_labels: Vec<((f64, f64), f64)> = if k == 3 {
            individual
                .iter()
                .filter(|p| p[3] < 1.0)
                .filter_map(|p| {
                    at(p).map(|xy| (xy, 0.5 * text_width(&format!("{:.3}", p[3]), sizes.text)))
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut counts = Vec::new();
        for Stack {
            top,
            at,
            hidden,
            reference,
            ..
        } in &stacks
        {
            let sx = at.0;
            if hidden.is_empty() {
                continue;
            }
            hidden_note = true;
            // Hidden runs whose values read differently from the covering value give their
            // range, so "+n" never hides a different value (such as a purity below 1).
            let values: Vec<f64> = hidden.iter().map(|h| h.0).collect();
            let texts = hidden_value_texts(k, &values, top[k]);
            // A count under the reference marker names it, so a visible marker beside the
            // count does not read as its owner.
            let count = if *reference {
                format!("+{} hidden under {reference_name}", hidden.len())
            } else {
                format!("+{} hidden", hidden.len())
            };
            let (top_text, hidden_texts) = texts.split_last().expect("covering text");
            let text = match (
                hidden_texts.iter().min_by(|a, b| a.1.total_cmp(&b.1)),
                hidden_texts.iter().max_by(|a, b| a.1.total_cmp(&b.1)),
            ) {
                (Some(low), Some(high)) if hidden_texts.iter().any(|(t, _)| t != &top_text.0) => {
                    if low.0 == high.0 {
                        format!("{count}: {}", low.0)
                    } else {
                        format!("{count}: {} to {}", low.0, high.0)
                    }
                }
                _ => count,
            };
            // The fill encodes the purity in every panel: hidden runs of the other fill are
            // counted, so the covering marker does not stand for them.
            let top_open = top[3] < 1.0;
            let other_fill = hidden.iter().filter(|h| (h.1 < 1.0) != top_open).count();
            let text = if other_fill > 0 {
                let fill = if top_open { "filled" } else { "open" };
                if !fills.contains(&fill) {
                    fills.push(fill);
                }
                format!("{text} ({other_fill} {fill})")
            } else {
                text
            };
            // The count stands below left of its marker, as in DesignOptPy, so one rule names
            // its owner; when it would leave the panel on the left, it stands below right. The
            // word "hidden" ties its values to the covered runs, not to a visible marker beside
            // the count.
            // In the purity panel, a value label below a marker can take that room; the count
            // then keeps 4 pixels from the side of the label.
            let text_room = text_width(&crate::escape(&text), sizes.text);
            let count_rows = (at.1 + 5.0, at.1 + 5.0 + sizes.text);
            let label_room = |left_side: bool| {
                value_labels
                    .iter()
                    .filter(|&&((lx, ly), half)| {
                        let (low, high) = if left_side {
                            (sx - 6.0 - text_room, sx - 6.0)
                        } else {
                            (sx + 6.0, sx + 6.0 + text_room)
                        };
                        let rows = (ly + 19.0 - 0.75 * sizes.text, ly + 19.0 + 0.25 * sizes.text);
                        lx + half > low
                            && lx - half < high
                            && rows.0 < count_rows.1
                            && rows.1 > count_rows.0
                    })
                    .map(|&((lx, _), half)| {
                        if left_side {
                            sx - (lx - half - 4.0)
                        } else {
                            lx + half + 4.0 - sx
                        }
                    })
                    .fold(6.0, f64::max)
            };
            let fits_left = sx - label_room(true) - text_room >= 0.0;
            counts.push(Mark::Text {
                x: Pos::Data(top[0]),
                y: Pos::Data(top[k]),
                dx: if fits_left {
                    -label_room(true)
                } else {
                    label_room(false)
                },
                // Baseline offset: the text top 5 pixels below the point.
                dy: 5.0 + 0.75 * sizes.text,
                text,
                anchor: if fits_left {
                    Anchor::End
                } else {
                    Anchor::Start
                },
                color: NEUTRAL_COLOR,
                // The general text size, as the value labels of the purity panel.
                size: sizes.text,
                clip: false,
            });
        }
        figure.rows[row].panels[0].marks.extend(counts);
    }
    if let Some((value, name)) = &scale.measure_reference {
        let drawn: Vec<[f64; 2]> = related
            .iter()
            .chain(std::iter::once(&reference))
            .map(|p| [p[0], p[1]])
            .collect();
        let panel = &figure.rows[0].panels[0];
        let mark = guide_name(panel, *value, name, &drawn, width, heights[0], sizes.text);
        figure.rows[0].panels[0].marks.push(mark);
    }
    // Legend.
    let unclipped = is_clipped.iter().filter(|c| !**c).count();
    let all_open = !individual.is_empty() && individual.iter().all(|p| p[3] < 1.0);
    let individual_text = format!("only {option} changed");
    figure.legend.push(if unclipped >= 2 {
        Key::Line {
            casing: None,
            text: individual_text,
            stroke: Stroke::solid(blue, 1.4),
            glyph: Some((
                MarkerShape::Circle,
                marker_paint(blue, all_open),
                INDIVIDUAL_MARKER,
            )),
        }
    } else {
        Key::Glyph {
            text: individual_text,
            shape: MarkerShape::Circle,
            paint: marker_paint(blue, all_open),
            radius: INDIVIDUAL_MARKER,
        }
    });
    figure.legend.push(Key::Glyph {
        text: format!("reference run {reference_name}"),
        shape: MarkerShape::Diamond,
        paint: marker_paint(REFERENCE_RUN_COLOR, reference[3] < 1.0),
        radius: REFERENCE_MARKER,
    });
    if !others.is_empty() {
        // The key copies the drawn state, as the key of the joined runs does.
        let others_open = others.iter().all(|p| p[3] < 1.0);
        figure.legend.push(Key::Glyph {
            text: "other runs (other options differ)".into(),
            shape: MarkerShape::Circle,
            paint: context_paint(others_open),
            radius: CONTEXT_MARKER,
        });
    }
    if related.iter().any(|p| p[3] < 1.0) || reference[3] < 1.0 {
        figure.legend.push(open_key(INDIVIDUAL_MARKER));
    }
    figure.notes = scale.notes.clone();
    figure.notes.push(if view.value_source == "executed" {
        "(executed): values from the options that each run used".into()
    } else {
        "(declared): values from the batch cases, which can differ from the options that ran".into()
    });
    if any_clipped {
        figure
            .notes
            .push("no line joins the runs that started at a clipped rate".into());
    }
    figure.notes.extend(mark_notes);
    if hidden_note {
        figure.notes.push(
            "+n hidden: n more runs under the marker, with their values where they differ".into(),
        );
    }
    if fills.contains(&"open") {
        figure
            .notes
            .push("(k open): k of the hidden runs have a last sample purity below 1".into());
    }
    if fills.contains(&"filled") {
        figure
            .notes
            .push("(k filled): k of the hidden runs have a last sample purity of 1".into());
    }
    figure
}

/// Return the texts of the values of runs hidden under a marker in panel `k` (1 measure, 2
/// evaluations, 3 purity), with the value of the covering marker last, each with its value. The
/// texts use the precision of the panel labels: three decimals for purity, the count rule for
/// evaluations, and three significant digits for the measure.
fn hidden_value_texts(k: usize, hidden: &[f64], covering: f64) -> Vec<(String, f64)> {
    let values: Vec<f64> = hidden.iter().copied().chain([covering]).collect();
    let texts: Vec<String> = match k {
        3 => values.iter().map(|v| format!("{v:.3}")).collect(),
        2 => count_texts(&values),
        _ => values.iter().map(|v| number(*v)).collect(),
    };
    texts.into_iter().zip(values).collect()
}

/// Return a case ID or option name as one portable, distinct folder name.
///
/// The result is a nonempty ASCII name without `/`, `\`, or `.`. The rules:
///
/// - Percent-encode the UTF-8 bytes of the name with uppercase hexadecimal digits, keeping ASCII
///   letters, digits, `-`, `_`, and `~` (so `.` becomes `%2E` and no name can climb folders).
/// - An empty name gives `%45`.
/// - When the Unicode uppercase of the name is a Windows device name (`CON`, `PRN`, `AUX`, `NUL`,
///   `COM1` to `COM9`, `LPT1` to `LPT9`), prefix `%52`.
/// - When the result is longer than 180 characters, it becomes `%54`, its first 100 characters,
///   `-`, and the lowercase hexadecimal SHA-256 digest of the UTF-8 bytes of the name.
///
/// Letter case is kept, so two names that differ only in letter case can share one folder on a
/// file system that ignores case; reject such IDs before export.
pub fn export_component(name: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(name.len());
    for &byte in name.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
    if encoded.is_empty() {
        encoded = "%45".into();
    }
    let upper = name.to_uppercase();
    let device = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|prefix| {
            upper.strip_prefix(prefix).is_some_and(|digit| {
                matches!(digit, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9")
            })
        });
    if device {
        encoded = format!("%52{encoded}");
    }
    if encoded.len() > 180 {
        encoded = format!("%54{}-{}", &encoded[..100], sha256_hex(name.as_bytes()));
    }
    encoded
}

#[cfg(test)]
#[path = "../tests/private/batch_front.rs"]
mod batch_front;

#[cfg(test)]
#[path = "../tests/private/batch_tick_texts.rs"]
mod batch_tick_texts;
