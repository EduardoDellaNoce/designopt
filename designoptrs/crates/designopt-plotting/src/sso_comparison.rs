// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Comparison views of several box and component SSO run histories.

use crate::batch::{EndName, VALUE_TEXT, count_axis, end_labels, row_widths};
use crate::fonts::text_width;
use crate::frame::GlyphPaint;
use crate::sso_frame::{
    Anchor, AxisSpec, FigureSpec, Fill, FrameText, Key, LabelCenter, Mark, Panel, PanelRow, Pos,
    Stroke, TickSpec, left_margin, render, right_margin, shape_frame,
};
use crate::sso_history::validate_history;
use crate::sso_metrics::{figure, finite_max, finite_min, finite_or_nan};
use crate::sso_text::{general, number, time_unit};
use crate::style::FigureShape;
use crate::style::{
    CONTEXT_RUN_COLOR, FigureColumn, GUIDE_COLOR, MarkerShape, NEUTRAL_COLOR, OTHER_METHOD_BAND,
    OTHER_METHOD_EDGE, PHASE_COLOR, PHASE_EDGE_COLOR, RATIO_REFERENCE_COLOR, darker_color,
    is_light_color, item_color,
};
use crate::{FigureText, NamedPlot, Result, SsoPhase, SsoRunHistory, SsoRunKind, invalid};

/// One run of a comparison and its optional style.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SsoComparisonRun {
    /// The run history; its kind must match the family of the run list.
    pub history: SsoRunHistory,
    /// Run name; `None` gives `"box {i+1}"` or `"component {i+1}"` by position in the family.
    pub label: Option<String>,
    /// Run color; `None` gives the family color by position: the eight item colors, then repeated,
    /// so both families start at the first item color.
    pub color: Option<[u8; 3]>,
    /// Run marker; `None` gives the family marker by position (box: square, diamond, filled
    /// plus, filled cross, pentagon, thin diamond; component: circle, triangle-up,
    /// triangle-down, hexagon, triangle-left, triangle-right; cycled).
    pub marker: Option<MarkerShape>,
    /// Dash pattern in multiples of the line width; `Some(vec![])` is solid. `None` gives the
    /// family pattern by position (box dashed patterns, component solid then dotted patterns).
    pub line_dash: Option<Vec<f64>>,
}

/// Options of [`sso_comparison_views`].
#[derive(Clone, Debug, PartialEq)]
pub struct SsoComparisonOptions {
    /// Width class of the figures. Default: [`FigureColumn::Full`].
    pub column: FigureColumn,
    /// Largest number of records that one view may draw, positive; nothing is subsampled.
    /// Default: `100_000`.
    pub max_points: usize,
}

impl Default for SsoComparisonOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            column: FigureColumn::Full,
            max_points: 100_000,
        }
    }
}

/// Default markers of the box (first) and component (second) runs, one per run position.
const FAMILY_MARKERS: [[MarkerShape; 6]; 2] = [
    [
        MarkerShape::Square,
        MarkerShape::Diamond,
        MarkerShape::FilledPlus,
        MarkerShape::FilledCross,
        MarkerShape::Pentagon,
        MarkerShape::ThinDiamond,
    ],
    [
        MarkerShape::Circle,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Hexagon,
        MarkerShape::TriangleLeft,
        MarkerShape::TriangleRight,
    ],
];

/// Default dash patterns of the box runs, in multiples of the line width.
pub(crate) const BOX_DASHES: [&[f64]; 4] = [
    &[3.7, 1.6],
    &[8.0, 3.0],
    &[6.4, 1.6, 1.0, 1.6],
    &[8.0, 2.5, 1.5, 2.5],
];
/// Default dash patterns of the component runs, in multiples of the line width.
pub(crate) const COMPONENT_DASHES: [&[f64]; 6] = [
    &[],
    &[1.0, 1.65],
    &[5.0, 1.5, 1.0, 1.5, 1.0, 1.5],
    &[1.0, 3.0],
    &[5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    &[3.0, 1.0, 1.0, 1.0],
];
/// Caption of the degree sign after a run name.
pub(crate) const DEGREE_NOTE: &str = "° after a name: last sample purity below 1";

/// Caption of alternating markers: a point without a marker could be read as a missing iteration.
pub(crate) const ALTERNATE_NOTE: &str =
    "runs with equal values alternate their markers; an unmarked point is still recorded";

/// Points that earlier curves of a panel marked, and whether a later curve left out a marker on
/// one of them (see `curve`).
#[derive(Default)]
pub(crate) struct SharedMarks {
    pub(crate) points: Vec<[f64; 2]>,
    pub(crate) alternated: bool,
}
/// Opacity of the grey band of the other method's runs: darker than the consolidation shading
/// (opacity 0.25 of a lighter grey), so the band stays visible on top of it.
const BAND_OPACITY: f64 = 0.55;
/// Iterations of the longest run above which only the last point keeps its marker.
const DENSE_POINTS: usize = 40;

/// One run with its resolved style.
#[derive(Clone)]
struct Series<'a> {
    history: &'a SsoRunHistory,
    /// Box runs are family 0, component runs family 1.
    family: usize,
    label: String,
    color: [u8; 3],
    marker: MarkerShape,
    /// Dash lengths in pixels; empty is solid.
    dash: Vec<f64>,
    width: f64,
    /// Name in captions and rows.
    run_name: String,
    /// Name at the end of a line in a panel shared by both methods.
    end_name: String,
}

impl Series<'_> {
    /// Return the purity with infinite values as NaN.
    fn purity(&self) -> Vec<f64> {
        finite_or_nan(&self.history.purity)
    }

    /// Return whether the last sample purity is below 1.
    fn open_end(&self) -> bool {
        self.history.purity.last().is_some_and(|p| *p < 1.0)
    }

    /// Return the line stroke of the run.
    fn stroke(&self) -> Stroke {
        Stroke::solid(self.color, self.width).dashed(&self.dash)
    }

    /// Return the marker paint of the run, open (white inside) or filled.
    fn paint(&self, open: bool) -> GlyphPaint {
        let edge = if is_light_color(self.color) {
            darker_color(self.color, 0.6)
        } else {
            self.color
        };
        GlyphPaint {
            fill: (!open).then_some(self.color),
            edge: Some((edge, 1.0)),
            opacity: 1.0,
        }
    }
}

/// Shared state of one comparison.
#[derive(Clone)]
struct Ctx<'a> {
    series: Vec<Series<'a>>,
    boxes: usize,
    dense: bool,
    x_range: [f64; 2],
    /// First consolidation iteration shared by every run.
    shared_start: Option<usize>,
    width: f64,
    /// Text sizes of the width class.
    text: FigureText,
    /// Factor of every row height: the height scale of the width class, times the factor of the
    /// shape frame when a view is built for it.
    height_scale: f64,
    /// Box and component members of the method blocks, when the runs are split.
    blocks: Option<Vec<Vec<usize>>>,
    headed: bool,
    single: bool,
}

/// Draw the comparison views of several box and component run histories.
///
/// `box_runs` hold box histories and `component_runs` component histories. Each run keeps one
/// color, marker, and line pattern in every view (see [`SsoComparisonRun`]). The views use the
/// text sizes of their width class (see [`crate::FigureOptions::with_shape`]) with the
/// [`crate::TextInterpreter::Tex`] markup.
///
/// # Views
///
/// The result holds these views in order, as [`NamedPlot`] values: `Measure`,
/// `NormalizedMeasure`, `GrowthRate`, `NumberSamples` (not when every run keeps one sample count),
/// `TotalTime`, `MeasureRatioPurity`, `PurityNormalizedMeasure`,
/// `EvaluationsPurityNormalizedMeasure` (only when more than one per-iteration sample count
/// exists), and `ComparisonFinal`. A run whose last sample purity is below 1 gets an open end
/// marker. With both methods and more than four runs, the history views draw the box runs above
/// the component runs on one scale, each block with the range of the other method's runs as a
/// grey band. A run without iterations draws no curve and keeps its "unavailable" row in
/// `ComparisonFinal`. When no run has an iteration, the result is empty. Each plot counts its
/// drawn finite records in `plotted` and its omitted nonfinite records in `skipped`.
///
/// # Axis scales
///
/// A measure axis is logarithmic when the last values span more than a factor of 100. Otherwise
/// an early peak far above the settled values moves to a short upper panel (an axis break). The
/// settled level of a history is the 98th percentile (linear interpolation between order
/// statistics) of its values after the first tenth, where start peaks lie, using at least two
/// values. A break is placed only when the largest value exceeds 1.6 times that level, in the
/// lowest clear gap (ratio at least 1.25) among the distinct values at or above it. Each panel
/// keeps one scale, so no value is read against the wrong axis.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput), before any drawing,
/// when:
/// - both run lists are empty, or a list holds a history of the other kind;
/// - `options.max_points` is zero;
/// - a `line_dash` does not hold nonnegative finite lengths with a positive sum;
/// - a label is too long or holds characters that XML forbids;
/// - a history breaks a history rule in the errors of [`crate::sso_metric_views`].
///
/// It also returns this error when the records of a view exceed `options.max_points`, or when
/// labels are so wide that a data area would leave the figure.
pub fn sso_comparison_views(
    box_runs: &[SsoComparisonRun],
    component_runs: &[SsoComparisonRun],
    options: &SsoComparisonOptions,
) -> Result<Vec<NamedPlot>> {
    if box_runs.is_empty() && component_runs.is_empty() {
        return Err(invalid("at least one box or component result is required"));
    }
    if box_runs.iter().any(|r| r.history.kind != SsoRunKind::Box)
        || component_runs
            .iter()
            .any(|r| r.history.kind != SsoRunKind::Component)
    {
        return Err(invalid(
            "box_runs must hold box histories and component_runs component histories",
        ));
    }
    if options.max_points == 0 {
        return Err(invalid("max_points must be positive"));
    }
    for run in box_runs.iter().chain(component_runs) {
        if let Some(dash) = &run.line_dash
            && !dash.is_empty()
            && (dash.iter().any(|v| !v.is_finite() || *v < 0.0) || dash.iter().sum::<f64>() <= 0.0)
        {
            return Err(invalid(
                "line_dash must hold nonnegative finite lengths with a positive sum",
            ));
        }
        if let Some(label) = &run.label {
            crate::diagnostic::label_check(label)?;
        }
        validate_history(&run.history)?;
    }
    let longest = box_runs
        .iter()
        .chain(component_runs)
        .map(|r| r.history.iterations())
        .max()
        .unwrap_or(0);
    if longest == 0 {
        // No run has a retained iteration, so no view has evidence to draw.
        return Ok(Vec::new());
    }
    let ctx = Ctx::new(box_runs, component_runs, options.column, longest);
    let mut views = Vec::new();
    // `build` draws one view from the shared comparison values; `ratio` asks for one figure
    // shape when the rows fit it.
    let mut push =
        |name: &str, ratio: Option<f64>, build: &dyn Fn(&Ctx<'_>) -> FigureSpec| -> Result<()> {
            let mut figure = build(&ctx);
            // Every view takes a figure shape (see `shape_frame` and `fit_shape`): it is built again
            // with its row heights scaled to fill the frame.
            let frame = match ratio {
                Some(ratio) => fit_shape(&figure, options.column, ratio),
                None => shape_frame(&figure, options.column, false),
            };
            if let Some((height, factor)) = frame {
                let fitted = Ctx {
                    height_scale: ctx.height_scale * factor,
                    ..ctx.clone()
                };
                figure = build(&fitted);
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
    let (samples_note, constant_counts, varying) = ctx.samples_note();
    push("Measure", ctx.blocks.is_some().then_some(1.0), &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: "measure V".into(),
            values: Box::new(|s: &Series<'_>| finite_or_nan(&s.history.measure_before_trim)),
            allow_break: true,
            log_rule: true,
            notes: vec!["V: measure before trimming, in the units of the design space".into()],
            blocks: true,
            end_names: true,
            growth: false,
            counts: false,
        })
    })?;
    push(
        "NormalizedMeasure",
        ctx.blocks.is_some().then_some(1.0),
        &|ctx| {
            ctx.history_view(&HistoryView {
                ylabel: "normalized measure\n$V_{after}/V_{ds}$".into(),
                values: Box::new(normalized),
                allow_break: true,
                log_rule: true,
                notes: vec![NORMALIZED_NOTE.into()],
                blocks: true,
                end_names: true,
                growth: false,
                counts: false,
            })
        },
    )?;
    let growth_note = ctx
        .series
        .iter()
        .any(|s| s.history.growth_rate.iter().any(|v| !v.is_finite()))
        && ctx.shared_start.is_none();
    let growth_notes: Vec<String> = if growth_note {
        vec![
            "gaps: iterations without a recorded growth rate, such as consolidation iterations"
                .into(),
        ]
    } else {
        Vec::new()
    };
    push("GrowthRate", ctx.blocks.is_some().then_some(1.0), &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: "growth rate".into(),
            values: Box::new(|s: &Series<'_>| s.history.growth_rate.clone()),
            allow_break: false,
            log_rule: false,
            notes: growth_notes.clone(),
            blocks: true,
            end_names: false,
            growth: true,
            counts: false,
        })
    })?;
    if !constant_counts {
        push("NumberSamples", None, &|ctx| {
            ctx.history_view(&HistoryView {
                ylabel: "samples per iteration".into(),
                values: Box::new(|s: &Series<'_>| {
                    s.history.evaluations.iter().map(|&e| e as f64).collect()
                }),
                allow_break: false,
                log_rule: false,
                notes: samples_note.clone().into_iter().collect(),
                blocks: false,
                end_names: false,
                growth: false,
                counts: true,
            })
        })?;
    }
    let longest_time = finite_max(
        ctx.series
            .iter()
            .flat_map(|s| s.history.cumulative_time.iter().copied()),
    )
    .unwrap_or(0.0);
    let (factor, unit) = time_unit(longest_time);
    let mut time_notes =
        vec!["wall-clock time of the machine that ran the optimization".to_string()];
    if constant_counts {
        time_notes.extend(samples_note.clone());
    }
    push("TotalTime", None, &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: format!("cumulative time ({unit})"),
            values: Box::new(move |s: &Series<'_>| {
                finite_or_nan(&s.history.cumulative_time)
                    .iter()
                    .map(|v| v * factor)
                    .collect()
            }),
            allow_break: false,
            log_rule: false,
            notes: time_notes.clone(),
            blocks: false,
            end_names: true,
            growth: false,
            counts: false,
        })
    })?;
    push(
        "MeasureRatioPurity",
        ctx.blocks
            .is_some()
            .then_some(FigureShape::IsoPortrait.ratio()),
        &|ctx| ctx.ratio_view(),
    )?;
    push("PurityNormalizedMeasure", None, &|ctx| ctx.path_view())?;
    if varying {
        push(
            "EvaluationsPurityNormalizedMeasure",
            ctx.blocks
                .is_some()
                .then_some(FigureShape::IsoPortrait.ratio()),
            &|ctx| ctx.evaluations_view(),
        )?;
    }
    push("ComparisonFinal", None, &|ctx| ctx.final_view())?;
    Ok(views)
}

/// Return the height and the row-height factor of a figure frame with the shape `ratio` (width
/// over height, one of [`crate::FigureShape::ratio`]), or the frame of [`shape_frame`] when that
/// shape would push a row below its floor (60 pixels, or its [`Panel::min_height`]).
///
/// Views whose content reads better in a taller frame than the default of [`shape_frame`] use it,
/// such as stacked history blocks (1:1).
pub(crate) fn fit_shape(
    figure: &FigureSpec,
    column: FigureColumn,
    ratio: f64,
) -> Option<(f64, f64)> {
    let (height, factor) = shape_frame(figure, column, false)?;
    let data: f64 = figure.rows.iter().map(|row| row.height).sum();
    let bands = height - factor * data;
    let target = (figure.width / ratio).round();
    let fitted = (target - bands) / data;
    let fits = figure.rows.iter().all(|row| {
        let need = row
            .panels
            .iter()
            .map(|panel| panel.min_height)
            .fold(60.0, f64::max);
        fitted * row.height >= need - 0.5
    });
    Some(if fits {
        (target, fitted)
    } else {
        (height, factor)
    })
}

/// Return integer iteration ticks over `[low, high]` for a data area about `width` pixels wide:
/// the smallest step of 1, 2, or 5 times a power of ten that keeps the labels at least 42 pixels
/// apart, with ticks at its multiples (and at 1 for the step 1).
pub(crate) fn iteration_ticks(low: f64, high: f64, width: f64) -> TickSpec {
    let bins = (width / 42.0).floor().clamp(2.0, 12.0);
    let span = (high - low).max(1.0);
    let mut step = 1.0;
    'search: for magnitude in [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6] {
        for m in [1.0, 2.0, 5.0] {
            step = m * magnitude;
            if span / step <= bins {
                break 'search;
            }
        }
    }
    let first = (low / step).ceil().max(1.0);
    let ticks = (0..)
        .map(|k| (first + k as f64) * step)
        .take_while(|v| *v <= high)
        .take(200)
        .map(|v| (v, format!("{v:.0}")))
        .collect();
    TickSpec::Fixed(ticks)
}

/// Return round ticks over `[low, high]` with about `bins` intervals.
///
/// Rule (Matplotlib `MaxNLocator(nbins, steps=[1, 2, 2.5, 5, 10])`): the step is the smallest of
/// 1, 2, 2.5, 5, or 10 times a power of ten that is at least `(high - low) / bins`; the ticks are
/// its multiples inside the range, written with one number of decimals.
pub(crate) fn nice_ticks(low: f64, high: f64, bins: usize) -> TickSpec {
    let raw = (high - low) / bins.max(1) as f64;
    if !(raw.is_finite() && raw > 0.0) {
        return TickSpec::Auto;
    }
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .iter()
        .map(|m| m * magnitude)
        .find(|s| *s >= raw * (1.0 - 1e-9))
        .unwrap_or(10.0 * magnitude);
    let first = (low / step - 1e-9).ceil() as i64;
    let last = (high / step + 1e-9).floor() as i64;
    let values: Vec<f64> = (first..=last.min(first + 100))
        .map(|k| {
            let value = k as f64 * step;
            if value.abs() < 1e-9 * step {
                0.0
            } else {
                value
            }
        })
        .collect();
    let texts = crate::batch::tick_texts(&values);
    TickSpec::Fixed(values.into_iter().zip(texts).collect())
}

/// Return the ticks of a sample purity axis from 0 to 1.05, written with one decimal.
pub(crate) fn purity_ticks() -> TickSpec {
    TickSpec::Fixed(vec![
        (0.0, "0.0".into()),
        (0.5, "0.5".into()),
        (1.0, "1.0".into()),
    ])
}

/// Return the part of the segment from `a` to `b` inside the rectangle from the origin to `size`
/// (Liang-Barsky clipping): the start and end fractions along the segment, or `None` when no
/// part of positive length lies inside.
fn visible_part(a: [f64; 2], b: [f64; 2], size: [f64; 2]) -> Option<(f64, f64)> {
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    for axis in 0..2 {
        let step = b[axis] - a[axis];
        for (p, q) in [(-step, a[axis]), (step, size[axis] - a[axis])] {
            if p == 0.0 {
                if q < 0.0 {
                    return None;
                }
            } else if p < 0.0 {
                enter = enter.max(q / p);
            } else {
                leave = leave.min(q / p);
            }
        }
    }
    (leave > enter).then_some((enter, leave))
}

/// Name of the guide line of the measure ratio 1.
const GUIDE_NAME: &str = "$V_{k} = V_{k-1}$";
/// Caption of the normalized measure.
const NORMALIZED_NOTE: &str = "$V_{after}$: measure after trimming; $V_{ds}$: design-space measure";

/// Return the normalized measure of a run, NaN where it is not recorded.
fn normalized(series: &Series<'_>) -> Vec<f64> {
    match &series.history.normalized_measure {
        Some(values) => finite_or_nan(values),
        None => vec![f64::NAN; series.history.iterations()],
    }
}

/// The values of one quantity for one run.
type ValueFn<'f> = Box<dyn Fn(&Series<'_>) -> Vec<f64> + 'f>;

/// Sample-count levels: the count and, per method, the run labels on that level.
type Levels<'a> = Vec<(usize, Vec<(&'a str, Vec<String>)>)>;

/// One history view: the quantity and its rules.
struct HistoryView<'f> {
    ylabel: String,
    values: ValueFn<'f>,
    allow_break: bool,
    log_rule: bool,
    notes: Vec<String>,
    blocks: bool,
    end_names: bool,
    growth: bool,
    /// The values are counts: the linear axis gets integer ticks.
    counts: bool,
}

/// Return the linear percentile `q` of values: sort the `N` values, take `h = (N - 1) q / 100`,
/// and interpolate between the values at `floor(h)` and `ceil(h)`.
pub(crate) fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let h = (sorted.len() - 1) as f64 * q / 100.0;
    let (low, high) = (h.floor() as usize, h.ceil() as usize);
    sorted[low] + (h - low as f64) * (sorted[high] - sorted[low])
}

/// Return the value just below the lowest clear gap (next value at least 1.25 times the one
/// before) among the distinct values at or above `base`, the value below the widest gap when no
/// clear gap exists, or `base` when fewer than two values lie at or above it.
pub(crate) fn widest_gap(values: &[f64], base: f64) -> f64 {
    let mut upper: Vec<f64> = values.iter().copied().filter(|v| *v >= base).collect();
    upper.sort_by(f64::total_cmp);
    upper.dedup();
    if upper.len() < 2 {
        return base;
    }
    let ratios: Vec<f64> = upper.windows(2).map(|w| w[1] / w[0]).collect();
    let index = ratios.iter().position(|r| *r >= 1.25).unwrap_or_else(|| {
        let mut best = 0;
        for (i, r) in ratios.iter().enumerate() {
            if *r > ratios[best] {
                best = i;
            }
        }
        best
    });
    upper[index]
}

/// Return the break value and the largest value of a linear history axis whose start peaks
/// would squeeze the settled values, or `None` when one axis shows all values well.
pub(crate) fn peak_break(curves: &[Vec<f64>], dense: bool) -> Option<(f64, f64)> {
    let later: Vec<f64> = curves
        .iter()
        .flat_map(|values| {
            let skip = 2usize.max(values.len().div_ceil(10));
            values.iter().skip(skip).copied().filter(|v| v.is_finite())
        })
        .collect();
    if later.is_empty() {
        return None;
    }
    let finite: Vec<f64> = curves
        .iter()
        .flatten()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let mut settled = percentile(&later, 98.0);
    let pooled_max = later.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if pooled_max <= 1.15 * settled {
        settled = pooled_max;
    }
    let largest = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if settled <= 0.0 || largest <= 1.6 * settled {
        return None;
    }
    if dense {
        let top = percentile(&later, 99.5);
        return (largest > 1.6 * top).then_some((1.1 * top, largest));
    }
    Some((widest_gap(&finite, settled), largest))
}

/// Return whether positive values span more than a factor of 100 (the logarithmic-scale rule).
pub(crate) fn is_wide(values: &[f64]) -> bool {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    !finite.is_empty()
        && finite.iter().all(|v| *v > 0.0)
        && finite.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            > 100.0 * finite.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Return the limits `[low / pad, high * pad]` of a logarithmic axis over the values `low` to
/// `high`. The factor `pad` widens each side by the same distance on the axis, `log10(pad)`
/// decades.
///
/// Input: finite values `0 < low <= high` and a factor `pad >= 1`. Output: positive finite limits
/// that hold `[low, high]`. A widened limit without a positive finite `f64` value (the quotient
/// underflows to zero, or the product overflows to infinity) is replaced by the value limit of its
/// side. That side then has no margin, but every finite value keeps its place on the axis.
/// [`AxisSpec::log`] would replace a zero or infinite limit with a default range that hides the
/// values.
pub(crate) fn log_limits(low: f64, high: f64, pad: f64) -> [f64; 2] {
    let representable = |limit: f64| limit.is_finite() && limit > 0.0;
    let (below, above) = (low / pad, high * pad);
    [
        if representable(below) { below } else { low },
        if representable(above) { above } else { high },
    ]
}

/// The vertical rule of one history quantity: scale, break, and limits.
pub(crate) struct Scale {
    /// The main axis is logarithmic.
    pub(crate) log: bool,
    /// Break value and largest value of an axis break with an upper panel.
    pub(crate) strip: Option<(f64, f64)>,
    /// One value above the break, drawn as an edge arrow: run, iteration, value.
    pub(crate) single: Option<(usize, f64, f64)>,
    /// Limits of the main panel.
    pub(crate) main: [f64; 2],
    /// Limits and log flag of the upper panel.
    pub(crate) upper: Option<([f64; 2], bool)>,
    /// Caption of the break.
    pub(crate) note: Option<String>,
}

/// Return the vertical rule of a history quantity: log scale, axis break, and limits.
///
/// Inputs: the curves as horizontal and vertical values; `allow_break`, whether the axis may
/// break; `log_rule`, whether the logarithmic rule applies; `fixed_break`, a value that switches the
/// break on instead of [`peak_break`]; `dense`, whether the curves mark only their last point.
/// Output: the [`Scale`]. The logarithmic rule tests the last finite value of each curve with
/// [`is_wide`]. A logarithmic main or upper panel widens its value range by the factor 1.3 on
/// each side with [`log_limits`]. The SSO comparison and batch views share this one rule.
pub(crate) fn history_scale(
    curves: &[(Vec<f64>, Vec<f64>)],
    allow_break: bool,
    log_rule: bool,
    fixed_break: Option<f64>,
    dense: bool,
) -> Scale {
    let ys: Vec<Vec<f64>> = curves.iter().map(|c| c.1.clone()).collect();
    let finite: Vec<f64> = ys
        .iter()
        .flatten()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let lasts: Vec<f64> = ys
        .iter()
        .filter_map(|values| values.iter().rev().find(|v| v.is_finite()).copied())
        .collect();
    let log = fixed_break.is_none() && allow_break && log_rule && is_wide(&lasts);
    let mut peaks = if !allow_break {
        None
    } else if let Some(fixed) = fixed_break {
        let largest = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (largest > fixed).then(|| (widest_gap(&finite, 0.75 * fixed), largest))
    } else if !log {
        peak_break(&ys, dense)
    } else {
        None
    };
    let mut single = None;
    if let Some((threshold, _)) = peaks {
        let above: Vec<(usize, f64, f64)> = curves
            .iter()
            .enumerate()
            .flat_map(|(i, (x, y))| {
                x.iter()
                    .zip(y)
                    .filter(|(_, v)| v.is_finite() && **v > threshold)
                    .map(move |(a, b)| (i, *a, *b))
            })
            .collect();
        if above.len() == 1 {
            single = Some(above[0]);
        }
    }
    // A logarithmic axis has no place for zero, so its lower limit comes from the smallest
    // positive value: a history that starts at zero keeps its positive values on the axis.
    let low_all = if log {
        finite_min(finite.iter().copied().filter(|v| *v > 0.0))
    } else {
        finite_min(finite.iter().copied())
    }
    .unwrap_or(0.0);
    let high_all = finite_max(finite.iter().copied()).unwrap_or(1.0);
    // Lower limit of a linear main axis; a logarithmic one takes its limits from `log_limits`.
    let bottom = if low_all >= 0.0 {
        0.0
    } else {
        low_all - 0.05 * (high_all - low_all).abs().max(1e-12)
    };
    let mut note = None;
    let mut upper = None;
    let main = if log {
        log_limits(low_all, high_all, 1.3)
    } else if let (Some((threshold, _)), Some(_)) = (peaks, single) {
        note =
            Some("arrow at the top edge: one value above the axis, written above the arrow".into());
        [bottom, threshold + 0.08 * (threshold - bottom)]
    } else if let Some((threshold, largest)) = peaks {
        let lower: Vec<f64> = finite.iter().copied().filter(|v| *v <= threshold).collect();
        let upper_values: Vec<f64> = finite.iter().copied().filter(|v| *v > threshold).collect();
        let below_top = finite_max(lower.iter().copied()).unwrap_or(threshold);
        let smallest = finite_min(upper_values.iter().copied()).unwrap_or(threshold);
        upper = Some(if largest > 10.0 * smallest {
            let [below, above] = log_limits(smallest, largest, 1.3);
            (
                [below.max(threshold + 0.5 * (smallest - threshold)), above],
                true,
            )
        } else {
            let spread = if largest > smallest {
                largest - smallest
            } else {
                0.2 * smallest
            };
            (
                [
                    (smallest - 0.15 * spread).max(threshold + 0.5 * (smallest - threshold)),
                    largest + 0.1 * spread,
                ],
                false,
            )
        });
        note = Some(format!(
            "axis break: values above {} in the upper panel (largest {})",
            number(threshold),
            number(largest)
        ));
        [bottom, below_top + 0.05 * (below_top - bottom)]
    } else {
        let top = high_all + 0.05 * (high_all - bottom).abs().max(1e-12);
        [bottom, if top > bottom { top } else { bottom + 1.0 }]
    };
    if single.is_some() {
        peaks = peaks.map(|(t, _)| (t, t));
    }
    Scale {
        log,
        strip: if single.is_some() { None } else { peaks },
        single,
        main,
        upper,
        note,
    }
}

impl<'a> Ctx<'a> {
    /// Resolve the run styles and the shared rules.
    fn new(
        box_runs: &'a [SsoComparisonRun],
        component_runs: &'a [SsoComparisonRun],
        column: FigureColumn,
        longest: usize,
    ) -> Self {
        let dense = longest > DENSE_POINTS;
        let text = FigureText::for_column(column);
        let width = if dense {
            text.dense_line_width()
        } else {
            text.line_width()
        };
        let headed = box_runs
            .iter()
            .chain(component_runs)
            .any(|r| r.label.is_some())
            && !box_runs.is_empty()
            && !component_runs.is_empty();
        let single = column == FigureColumn::Single;
        let mut series = Vec::new();
        for (family, runs) in [box_runs, component_runs].into_iter().enumerate() {
            let method = if family == 0 { "box" } else { "component" };
            for (i, run) in runs.iter().enumerate() {
                let label = run
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("{method} {}", i + 1));
                let color = run.color.unwrap_or_else(|| item_color(i));
                let marker = run
                    .marker
                    .unwrap_or(FAMILY_MARKERS[family][i % FAMILY_MARKERS[family].len()]);
                let pattern: Vec<f64> = match &run.line_dash {
                    Some(dash) => dash.clone(),
                    None if family == 0 => BOX_DASHES[i % BOX_DASHES.len()].to_vec(),
                    None => COMPONENT_DASHES[i % COMPONENT_DASHES.len()].to_vec(),
                };
                // Dotted patterns (every dash at most one line width) get a thicker line.
                let dotted = !pattern.is_empty() && pattern.iter().step_by(2).all(|d| *d <= 1.0);
                let line_width = if dotted { 1.35 * width } else { width };
                let short = if single { "comp." } else { "component" };
                let run_name = if headed {
                    format!("{label} ({})", if family == 0 { "box" } else { short })
                } else {
                    label.clone()
                };
                let end_name = if label.starts_with(method) {
                    label.clone()
                } else {
                    format!("{label} ({})", if family == 0 { "box" } else { "comp." })
                };
                series.push(Series {
                    history: &run.history,
                    family,
                    label,
                    color,
                    marker,
                    dash: pattern.iter().map(|d| d * line_width).collect(),
                    width: line_width,
                    run_name,
                    end_name,
                });
            }
        }
        let pad = (0.012 * longest as f64).max(0.5);
        let starts: Vec<Option<usize>> = series
            .iter()
            .map(|s| {
                s.history
                    .phase
                    .iter()
                    .position(|p| *p == SsoPhase::Consolidation)
                    .map(|i| i + 1)
            })
            .collect();
        let shared_start = if starts.iter().all(|s| *s == starts[0]) {
            starts[0]
        } else {
            None
        };
        let boxes = box_runs.len();
        let split = boxes > 0 && !component_runs.is_empty() && series.len() > 4;
        Self {
            blocks: split.then(|| vec![(0..boxes).collect(), (boxes..series.len()).collect()]),
            series,
            boxes,
            dense,
            x_range: [1.0 - pad, longest as f64 + pad],
            shared_start,
            width: f64::from(column.width()),
            text,
            height_scale: column.height_scale(),
            headed,
            single,
        }
    }

    /// Return the samples note, whether every run keeps one count, and whether more than one
    /// distinct count exists over all runs and iterations.
    fn samples_note(&self) -> (Option<String>, bool, bool) {
        let mut all: Vec<usize> = self
            .series
            .iter()
            .flat_map(|s| s.history.evaluations.iter().copied())
            .collect();
        all.sort_unstable();
        all.dedup();
        let mut levels: Levels<'_> = Vec::new();
        let mut constant = 0;
        for s in &self.series {
            let counts = &s.history.evaluations;
            if counts.is_empty() || counts.iter().any(|&c| c != counts[0]) {
                continue;
            }
            constant += 1;
            let method = if s.family == 0 { "box" } else { "comp." };
            let label = s
                .label
                .strip_prefix("box ")
                .or_else(|| s.label.strip_prefix("component "))
                .unwrap_or(&s.label)
                .to_string();
            let level = match levels.iter_mut().find(|(value, _)| *value == counts[0]) {
                Some(level) => level,
                None => {
                    levels.push((counts[0], Vec::new()));
                    levels.last_mut().expect("a level exists")
                }
            };
            match level.1.iter_mut().find(|(m, _)| *m == method) {
                Some((_, labels)) => labels.push(label),
                None => level.1.push((method, vec![label])),
            }
        }
        let constant_counts = constant == self.series.len();
        let note = if all.len() == 1 {
            Some(format!(
                "all runs: {} samples in every iteration",
                general(all[0] as f64)
            ))
        } else if constant_counts {
            levels.sort_by_key(|(value, _)| *value);
            let parts: Vec<String> = levels
                .iter()
                .map(|(value, methods)| {
                    let names: Vec<String> = methods
                        .iter()
                        .map(|(method, labels)| format!("{method} {}", labels.join(", ")))
                        .collect();
                    format!("{}: {}", general(*value as f64), names.join(", "))
                })
                .collect();
            Some(format!("samples per iteration: {}", parts.join("; ")))
        } else {
            None
        };
        (note, constant_counts, all.len() > 1)
    }

    /// Return the width of the wide views (`PurityNormalizedMeasure`, `ComparisonFinal`): 720
    /// pixels at full width, the single-column width otherwise.
    fn wide_width(&self) -> f64 {
        if self.single { self.width } else { 720.0 }
    }

    /// Return the members of each block of a view.
    fn view_blocks(&self, blocks: bool) -> Vec<Vec<usize>> {
        match (&self.blocks, blocks) {
            (Some(groups), true) => groups.clone(),
            _ => vec![(0..self.series.len()).collect()],
        }
    }

    /// Return the iteration axis.
    fn iteration_axis(&self, labeled: bool) -> AxisSpec {
        // The data area is about the figure width less the tick labels and the end names.
        let axis = AxisSpec::linear(
            self.x_range[0],
            self.x_range[1],
            if labeled { "iteration k" } else { "" },
        )
        .with_ticks(iteration_ticks(
            self.x_range[0],
            self.x_range[1],
            self.width - 190.0,
        ));
        if labeled { axis } else { axis.unlabeled() }
    }

    /// Return the shading marks of the shared consolidation phase.
    fn shading(&self) -> Vec<Mark> {
        match self.shared_start {
            Some(start) => vec![
                Mark::Span {
                    x: [start as f64 - 0.5, self.x_range[1]],
                    y: [0.0, 1.0],
                    fill: Fill::plain(PHASE_COLOR, 0.25),
                },
                Mark::VLine {
                    x: start as f64 - 0.5,
                    stroke: Stroke::solid(PHASE_EDGE_COLOR, 0.8),
                },
            ],
            None => Vec::new(),
        }
    }

    /// Return the legend: one key per run. Headed runs of both methods form two columns, box runs
    /// left and component runs right, under their headers, one variant per row.
    fn legend(&self, line_only: bool) -> Vec<Key> {
        let key = |s: &Series<'_>, text: String| Key::Line {
            text,
            stroke: s.stroke(),
            glyph: (!line_only).then_some((s.marker, s.paint(false))),
        };
        let families: [Vec<&Series<'_>>; 2] =
            [0, 1].map(|family| self.series.iter().filter(|s| s.family == family).collect());
        if !(self.headed && families.iter().all(|members| !members.is_empty())) {
            let mut keys = Vec::new();
            for members in families.iter().filter(|members| !members.is_empty()) {
                if !keys.is_empty() {
                    keys.push(Key::Break);
                }
                keys.extend(members.iter().map(|s| key(s, s.label.clone())));
            }
            return keys;
        }
        // The legend centers each row, so every row gets the same width: each text is padded
        // to the widest entry of its column (see `padded`).
        let size = self.text.legend;
        let headers = ["box runs:", "component runs:"];
        let widths: Vec<f64> = (0..2)
            .map(|family| {
                families[family]
                    .iter()
                    .map(|s| 36.0 + text_width(&crate::escape(&s.label), size))
                    .fold(text_width(headers[family], size), f64::max)
            })
            .collect();
        let rows = families[0].len().max(families[1].len());
        let mut keys = Vec::new();
        for (family, header) in headers.iter().enumerate() {
            keys.push(Key::Header {
                text: padded(header, widths[family], size),
            });
        }
        for row in 0..rows {
            keys.push(Key::Break);
            for family in 0..2 {
                keys.push(match families[family].get(row) {
                    Some(s) => key(s, padded(&s.label, widths[family] - 36.0, size)),
                    None => Key::Header {
                        text: padded("", widths[family], size),
                    },
                });
            }
        }
        keys
    }

    /// Return the line and marker marks of one curve between `low` and `high`, and whether an
    /// open end marker was drawn. Dense histories mark only their last finite point.
    ///
    /// `taken` holds the points that earlier curves of the panel marked; this curve leaves out
    /// every second marker on them, adds its own marked points, and sets `taken.alternated` when
    /// it left out a marker. Runs with equal values share their points, and a marker on top would
    /// hide every marker below: so the markers of such runs alternate along the shared points,
    /// and each run shows its marker at every second point.
    fn curve(
        &self,
        position: usize,
        x: &[f64],
        y: &[f64],
        range: [f64; 2],
        open_end: bool,
        taken: Option<&mut SharedMarks>,
    ) -> (Vec<Mark>, bool) {
        let s = &self.series[position];
        let points: Vec<[f64; 2]> = x.iter().zip(y).map(|(a, b)| [*a, *b]).collect();
        let mut marks = vec![Mark::Line {
            points: points.clone(),
            stroke: s.stroke(),
        }];
        let finite: Vec<usize> = (0..points.len()).filter(|&i| y[i].is_finite()).collect();
        let marked: Vec<usize> = if self.dense {
            finite.last().copied().into_iter().collect()
        } else {
            finite.clone()
        };
        let inside = |i: &usize| y[*i] >= range[0] && y[*i] <= range[1];
        let radius = 3.0;
        let mut chosen: Vec<[f64; 2]> = marked
            .iter()
            .filter(|i| inside(i))
            .map(|&i| points[i])
            .collect();
        if let Some(taken) = taken {
            // The first shared point shows this run, the next one the earlier run, and so on.
            let mut shared = 0;
            let own = chosen.clone();
            chosen.retain(|p| {
                if taken.points.contains(p) {
                    shared += 1;
                    shared % 2 == 1
                } else {
                    true
                }
            });
            taken.alternated |= chosen.len() < own.len();
            taken.points.extend(own);
        }
        marks.push(Mark::Glyphs {
            points: chosen,
            shape: s.marker,
            radius,
            paint: s.paint(false),
        });
        let mut opened = false;
        if open_end
            && s.open_end()
            && let Some(&last) = finite.last()
            && last + 1 == points.len()
            && inside(&last)
        {
            marks.push(Mark::Glyphs {
                points: vec![points[last]],
                shape: s.marker,
                radius,
                paint: s.paint(true),
            });
            opened = true;
        }
        (marks, opened)
    }

    /// Return the grey band of the minimum-to-maximum range of other curves.
    ///
    /// Each curve counts only where its drawn line exists: on a segment between two neighboring
    /// recorded points at different positions that both have a finite value. The grid holds every
    /// recorded position of the curves. On each interval between neighboring grid positions, the
    /// band spans the lowest and the highest of the segments that cover the whole interval, taken
    /// at both ends and where two of them cross, so the band edges follow the drawn lines. Where
    /// the covering segments change, such as at the end of a run, the band edge steps
    /// vertically. An interval that no segment covers breaks the band, so the fill and its edges
    /// leave the gap open, as the lines do. A curve without a drawn segment, such as
    /// `[1, NaN, 2]`, adds nothing; without any drawn segment, no band is drawn.
    fn range_band(&self, curves: &[(Vec<f64>, Vec<f64>)], others: &[usize]) -> Vec<Mark> {
        // Drawn segments `[x0, y0, x1, y1]` of the other curves, from recorded points with a
        // finite position sorted by position.
        let mut segments: Vec<[f64; 4]> = Vec::new();
        for &i in others {
            let mut line: Vec<[f64; 2]> = curves[i]
                .0
                .iter()
                .zip(&curves[i].1)
                .filter(|(x, _)| x.is_finite())
                .map(|(x, y)| [*x, *y])
                .collect();
            line.sort_by(|a, b| a[0].total_cmp(&b[0]));
            for pair in line.windows(2) {
                let ([x0, y0], [x1, y1]) = (pair[0], pair[1]);
                if x1 > x0 && y0.is_finite() && y1.is_finite() {
                    segments.push([x0, y0, x1, y1]);
                }
            }
        }
        let mut grid: Vec<f64> = segments.iter().flat_map(|s| [s[0], s[2]]).collect();
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        let at = |s: &[f64; 4], x: f64| s[1] + (x - s[0]) / (s[2] - s[0]) * (s[3] - s[1]);
        // Pieces of the band: lower and upper edges over joined covered intervals.
        type Piece = (Vec<[f64; 2]>, Vec<[f64; 2]>);
        let mut pieces: Vec<Piece> = Vec::new();
        let mut open = false;
        for pair in grid.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let covering: Vec<&[f64; 4]> =
                segments.iter().filter(|s| s[0] <= a && s[2] >= b).collect();
            if covering.is_empty() {
                open = false;
                continue;
            }
            // Breakpoints: both ends and every crossing of two covering segments inside.
            let mut stops = vec![a, b];
            for (k, s) in covering.iter().enumerate() {
                for t in &covering[k + 1..] {
                    let (da, db) = (at(s, a) - at(t, a), at(s, b) - at(t, b));
                    if da * db < 0.0 {
                        stops.push(a + da / (da - db) * (b - a));
                    }
                }
            }
            stops.sort_by(f64::total_cmp);
            if !open {
                pieces.push((Vec::new(), Vec::new()));
                open = true;
            }
            let (lower, upper) = pieces.last_mut().expect("a piece is open");
            for x in stops {
                let values = covering.iter().map(|s| at(s, x));
                lower.push([x, values.clone().fold(f64::INFINITY, f64::min)]);
                upper.push([x, values.fold(f64::NEG_INFINITY, f64::max)]);
            }
        }
        let mut marks = Vec::new();
        for (lower, upper) in pieces {
            let mut polygon = lower.clone();
            polygon.extend(upper.iter().rev());
            marks.push(Mark::Polygon {
                points: polygon,
                fill: Fill::plain(OTHER_METHOD_BAND, BAND_OPACITY),
            });
            for edge in [lower, upper] {
                marks.push(Mark::Line {
                    points: edge,
                    stroke: Stroke::solid(OTHER_METHOD_EDGE, 0.8),
                });
            }
        }
        marks
    }

    /// Return the vertical rule of a quantity: log scale, axis break, and limits
    /// ([`history_scale`] with the density of this comparison).
    fn scale(
        &self,
        curves: &[(Vec<f64>, Vec<f64>)],
        allow_break: bool,
        log_rule: bool,
        fixed_break: Option<f64>,
    ) -> Scale {
        history_scale(curves, allow_break, log_rule, fixed_break, self.dense)
    }

    /// Return the end-name marks of the curves of a panel, the right room they need, and the data
    /// height their stack needs.
    ///
    /// Inputs: the drawn runs, their curves, the panel with its final axes, its drawn data height
    /// in pixels, and whether a name gives the method. The names stand at the line ends and keep
    /// clear of each other and of the lines ([`crate::batch::end_labels`]); the caller sets the
    /// returned height as the [`Panel::min_height`] of the panel.
    fn end_names(
        &self,
        members: &[usize],
        curves: &[(Vec<f64>, Vec<f64>)],
        panel: &Panel,
        height: f64,
        shared: bool,
    ) -> (Vec<Mark>, f64, f64) {
        let size = self.text.text;
        let ends: Vec<EndName> = members
            .iter()
            .filter_map(|&i| {
                let (x, y) = &curves[i];
                let last = (0..y.len().min(x.len()))
                    .rev()
                    .find(|&k| x[k].is_finite() && y[k].is_finite())?;
                // Only a curve that reaches its last record gets a name.
                (last + 1 == y.len()).then_some(())?;
                let s = &self.series[i];
                let mut text = if shared {
                    s.end_name.clone()
                } else {
                    s.label.clone()
                };
                if s.open_end() {
                    text.push('°');
                }
                Some(EndName {
                    point: [x[last], y[last]],
                    text,
                    color: s.color,
                })
            })
            .collect();
        let obstacles: Vec<Vec<[f64; 2]>> = members
            .iter()
            .map(|&i| {
                curves[i]
                    .0
                    .iter()
                    .zip(&curves[i].1)
                    .map(|(a, b)| [*a, *b])
                    .collect()
            })
            .collect();
        // The data width before the names set the right room: the room of the longest name.
        let mut sized = panel.clone();
        sized.right_room = ends
            .iter()
            .map(|end| text_width(&crate::escape(&end.text), size) + 10.0)
            .fold(0.0, f64::max);
        let text = FrameText::of(self.text);
        let width =
            (self.width - left_margin(&sized, height, text) - right_margin(&sized, height, text))
                .max(20.0);
        end_labels(panel, &ends, &obstacles, width, height, self.text.text)
    }

    /// Return the open-marker and degree captions of a view.
    fn status_notes(opened: bool, named: bool) -> Option<String> {
        match (opened, named) {
            (true, true) => {
                Some("open end marker or ° after a name: last sample purity below 1".into())
            }
            (true, false) => Some("open end marker: last sample purity below 1".into()),
            (false, true) => Some(DEGREE_NOTE.into()),
            (false, false) => None,
        }
    }

    /// Return the panels of one history quantity for each block: optional upper panel, main
    /// panel, and the block members, with the captions of the break and the band.
    #[allow(
        clippy::type_complexity,
        clippy::too_many_arguments,
        reason = "Blocks of panels with their members are one result of the layout, and each argument is one rule of the quantity."
    )]
    fn history_blocks(
        &self,
        curves: &[(Vec<f64>, Vec<f64>)],
        x_axis: &dyn Fn(bool) -> AxisSpec,
        ylabel: &str,
        rule: (bool, bool, Option<f64>),
        blocks: bool,
        two_panel: bool,
        last_labels_x: bool,
    ) -> (Vec<(Option<Panel>, Panel, Vec<usize>)>, Vec<String>, bool) {
        let scale = self.scale(curves, rule.0, rule.1, rule.2);
        let groups = self.view_blocks(blocks);
        let mut notes = Vec::new();
        let mut opened = false;
        let mut banded = false;
        let mut alternated = false;
        let mut result = Vec::new();
        let count = groups.len();
        for (index, members) in groups.iter().enumerate() {
            let labeled = last_labels_x && index + 1 == count;
            let y = if scale.log {
                AxisSpec::log(scale.main[0], scale.main[1], ylabel)
            } else {
                AxisSpec::linear(scale.main[0], scale.main[1], ylabel).with_ticks(nice_ticks(
                    scale.main[0],
                    scale.main[1],
                    7,
                ))
            };
            let mut main = Panel::new(x_axis(labeled), y);
            let mut band = Vec::new();
            if self.blocks.is_some() && blocks {
                let others: Vec<usize> = (0..self.series.len())
                    .filter(|i| !members.contains(i))
                    .collect();
                band = self.range_band(curves, &others);
                banded |= !band.is_empty();
                main.marks.extend(band.clone());
            }
            let mut strip = scale.upper.map(|(limits, log)| {
                let y = if log {
                    AxisSpec::log(limits[0], limits[1], "")
                } else {
                    AxisSpec::linear(limits[0], limits[1], "")
                };
                let mut panel = Panel::new(x_axis(false), y);
                panel.break_bottom = true;
                // Both parts of the broken axis show the band; each panel clips it.
                panel.marks.extend(band.clone());
                panel
            });
            if strip.is_some() {
                main.break_top = true;
                // The label of a broken axis names both parts: it stands at the middle of the
                // strip and the main panel.
                main.label_center = LabelCenter::WithRowAbove;
            }
            // Marked points per panel: runs with equal values alternate their markers.
            let (mut taken_main, mut taken_strip) =
                (SharedMarks::default(), SharedMarks::default());
            for &i in members {
                let (x, y) = &curves[i];
                let threshold = scale.strip.map_or(f64::INFINITY, |s| s.0);
                let (marks, open) = self.curve(
                    i,
                    x,
                    y,
                    [f64::NEG_INFINITY, threshold.min(f64::INFINITY)],
                    true,
                    Some(&mut taken_main),
                );
                opened |= open;
                main.marks.extend(marks);
                if let Some(panel) = strip.as_mut() {
                    let (marks, open) = self.curve(
                        i,
                        x,
                        y,
                        [threshold, f64::INFINITY],
                        true,
                        Some(&mut taken_strip),
                    );
                    opened |= open;
                    panel.marks.extend(marks);
                }
            }
            if let Some((position, x, value)) = scale.single
                && members.contains(&position)
            {
                let s = &self.series[position];
                main.marks.push(Mark::Arrow { x, color: s.color });
                main.marks.push(Mark::Text {
                    x: Pos::Data(x),
                    y: Pos::Frac(1.0),
                    dx: 0.0,
                    dy: -4.0,
                    text: format!("{} ({})", number(value), s.label),
                    anchor: Anchor::Middle,
                    color: [0x22; 3],
                    size: self.text.text,
                    clip: false,
                });
            }
            alternated |= taken_main.alternated || taken_strip.alternated;
            result.push((strip, main, members.clone()));
        }
        if banded {
            notes.push(format!(
                "grey band{}: minimum-to-maximum range of the other method's runs",
                if two_panel {
                    " (in the measure panels)"
                } else {
                    ""
                }
            ));
        }
        if let Some(note) = scale.note {
            notes.push(if count > 1 {
                note.replace("the upper panel", "the upper panel of each method")
            } else {
                note
            });
        }
        if alternated {
            notes.push(ALTERNATE_NOTE.into());
        }
        (result, notes, opened)
    }

    /// Return a figure of block rows from the panels of each block.
    fn block_rows(&self, figure: &mut FigureSpec, blocks: Vec<Vec<Panel>>, heights: &[f64]) {
        let count = blocks.len();
        for (index, panels) in blocks.into_iter().enumerate() {
            for (row, panel) in panels.into_iter().enumerate() {
                let heading = if count > 1 && row == 0 {
                    if index == 0 {
                        "box runs"
                    } else {
                        "component runs"
                    }
                    .to_string()
                } else {
                    String::new()
                };
                figure.rows.push(PanelRow {
                    height: heights[row.min(heights.len() - 1)] * self.height_scale,
                    panels: vec![panel],
                    weights: Vec::new(),
                    gap: if row == 0 && index > 0 { 10.0 } else { 0.0 },
                    heading,
                });
            }
        }
    }

    /// Return a history view over the iterations: one line per run.
    fn history_view(&self, view: &HistoryView<'_>) -> FigureSpec {
        let mut figure = figure(self.width, self.text);
        let curves: Vec<(Vec<f64>, Vec<f64>)> = self
            .series
            .iter()
            .map(|s| {
                let y = (view.values)(s);
                ((1..=y.len()).map(|k| k as f64).collect(), y)
            })
            .collect();
        for (_, y) in &curves {
            count_into(&mut figure, y);
        }
        let x_axis = |labeled: bool| self.iteration_axis(labeled);
        let (blocks, block_notes, mut opened) = self.history_blocks(
            &curves,
            &x_axis,
            &view.ylabel,
            (view.allow_break, view.log_rule, None),
            view.blocks,
            false,
            true,
        );
        let line_only = view.growth && self.dense;
        let shared = blocks.len() == 1;
        let mut named = false;
        let mut panel_blocks = Vec::new();
        let main_height = if blocks.len() > 1 { 200.0 } else { 300.0 };
        let mut heights = Vec::new();
        for (strip, mut main, members) in blocks {
            let mut shading = self.shading();
            if view.growth
                && let Some(start) = self.shared_start
            {
                shading.push(Mark::Text {
                    x: Pos::Data(0.5 * (start as f64 - 0.5 + self.x_range[1])),
                    y: Pos::Frac(0.5),
                    dx: 0.0,
                    dy: 0.0,
                    text: "growth rate\nnot recorded".into(),
                    anchor: Anchor::Middle,
                    color: NEUTRAL_COLOR,
                    size: self.text.text,
                    clip: true,
                });
            }
            if line_only {
                main.marks.retain(|m| !matches!(m, Mark::Glyphs { .. }));
            }
            if view.counts && !main.y.log {
                main.y.ticks = TickSpec::Integer;
            }
            shading.append(&mut main.marks);
            main.marks = shading;
            if view.end_names && members.len() <= 8 {
                let drawn = main_height * self.height_scale;
                let (marks, room, needed) = self.end_names(&members, &curves, &main, drawn, shared);
                named |= self.series.iter().any(|s| s.open_end());
                main.marks.extend(marks);
                main.right_room = room;
                main.min_height = needed;
            }
            if view.growth && self.shared_start.is_some() {
                let top = growth_top(&curves);
                main.y =
                    AxisSpec::linear(0.0, top, &view.ylabel).with_ticks(nice_ticks(0.0, top, 7));
                main.y.tick_labels = true;
            }
            let mut panels = Vec::new();
            heights.clear();
            if let Some(mut strip) = strip {
                strip.marks.splice(0..0, self.shading());
                panels.push(strip);
                heights.push(main_height * 0.25);
            }
            panels.push(main);
            heights.push(main_height);
            panel_blocks.push(panels);
        }
        if view.growth {
            opened = opened && !line_only;
        }
        self.block_rows(&mut figure, panel_blocks, &heights);
        figure.legend = self.legend(line_only);
        figure.notes = view.notes.clone();
        figure.notes.extend(block_notes);
        if self.shared_start.is_some() {
            figure.notes.push("shaded: consolidation phase".into());
        }
        let labeled_open = view.end_names && self.series.iter().any(|s| s.open_end());
        figure
            .notes
            .extend(Self::status_notes(opened, labeled_open && named));
        figure
    }

    /// View 6, `MeasureRatioPurity`: the measure ratio of consecutive iterations above the
    /// sample purity, with a fixed break when a ratio exceeds 2.
    fn ratio_view(&self) -> FigureSpec {
        let mut figure = figure(self.width, self.text);
        let curves: Vec<(Vec<f64>, Vec<f64>)> = self
            .series
            .iter()
            .map(|s| {
                let before = finite_or_nan(&s.history.measure_before_trim);
                let ratio: Vec<f64> = before
                    .windows(2)
                    .map(|w| if w[0] != 0.0 { w[1] / w[0] } else { f64::NAN })
                    .collect();
                ((2..=before.len()).map(|k| k as f64).collect(), ratio)
            })
            .collect();
        for (_, y) in &curves {
            count_into(&mut figure, y);
        }
        let x_axis = |labeled: bool| self.iteration_axis(labeled);
        let (blocks, block_notes, mut opened) = self.history_blocks(
            &curves,
            &x_axis,
            "measure ratio\n$V_{k}/V_{k-1}$",
            (true, false, Some(2.0)),
            true,
            true,
            false,
        );
        let mut notes = vec!["$V_{k}$: measure before trimming in iteration $k$".to_string()];
        // The band of this view holds measure ratios.
        notes.extend(block_notes.into_iter().map(|note| {
            if note.starts_with("grey band") {
                "grey band: minimum-to-maximum measure ratio of the other method's runs".into()
            } else {
                note
            }
        }));
        let count = blocks.len();
        let shared = count == 1;
        let mut panel_blocks = Vec::new();
        let mut heights = Vec::new();
        let fraction = purity_ticks();
        for (index, (strip, mut main, members)) in blocks.into_iter().enumerate() {
            let mut marks = self.shading();
            marks.push(Mark::HLine {
                y: 1.0,
                x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                stroke: Stroke::solid(RATIO_REFERENCE_COLOR, 0.8),
            });
            // The guide name stands right of the panel, where no line passes.
            marks.push(Mark::Text {
                x: Pos::Frac(1.0),
                y: Pos::Data(1.0),
                dx: 5.0,
                dy: 4.0,
                text: GUIDE_NAME.into(),
                anchor: Anchor::Start,
                // Dark text, as the other guide names: the line grey is too light for text.
                color: NEUTRAL_COLOR,
                size: self.text.text,
                clip: false,
            });
            marks.append(&mut main.marks);
            main.marks = marks;
            let mut purity = Panel::new(
                self.iteration_axis(index + 1 == count),
                AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction.clone()),
            );
            purity.marks = self.shading();
            let mut purity_curves = Vec::new();
            // The purity panel alternates the markers of equal values as the ratio panel does.
            let mut taken = SharedMarks::default();
            for &i in &members {
                let y = self.series[i].purity();
                let x: Vec<f64> = (1..=y.len()).map(|k| k as f64).collect();
                let (marks, open) = self.curve(
                    i,
                    &x,
                    &y,
                    [f64::NEG_INFINITY, f64::INFINITY],
                    true,
                    Some(&mut taken),
                );
                opened |= open;
                purity.marks.extend(marks);
                count_into(&mut figure, &y);
                purity_curves.push((x, y));
            }
            if taken.alternated && !notes.iter().any(|note| note == ALTERNATE_NOTE) {
                notes.push(ALTERNATE_NOTE.into());
            }
            if members.len() <= 8 {
                let all: Vec<(Vec<f64>, Vec<f64>)> = self
                    .series
                    .iter()
                    .map(|s| {
                        let y = s.purity();
                        ((1..=y.len()).map(|k| k as f64).collect(), y)
                    })
                    .collect();
                let drawn = 95.0 * self.height_scale;
                let (marks, room, needed) = self.end_names(&members, &all, &purity, drawn, shared);
                purity.marks.extend(marks);
                purity.right_room = room;
                purity.min_height = needed;
                main.right_room = room;
            }
            let guide_room = text_width(GUIDE_NAME, self.text.text) + 10.0;
            main.right_room = main.right_room.max(guide_room);
            purity.right_room = purity.right_room.max(guide_room);
            heights.clear();
            let mut panels = Vec::new();
            if let Some(mut strip) = strip {
                strip.marks.splice(0..0, self.shading());
                // Tall enough that the shape frame keeps it at the 60-pixel floor.
                panels.push(strip);
                heights.push(80.0);
            }
            panels.push(main);
            heights.push(130.0);
            panels.push(purity);
            heights.push(95.0);
            panel_blocks.push(panels);
        }
        self.block_rows(&mut figure, panel_blocks, &heights);
        figure.legend = self.legend(false);
        if self.shared_start.is_some() {
            notes.push("shaded: consolidation phase".into());
        }
        let named = self.series.len() <= 8 && self.series.iter().any(|s| s.open_end());
        notes.extend(Self::status_notes(opened, named));
        figure.notes = notes;
        figure
    }

    /// View 7, `PurityNormalizedMeasure`: the consolidation path of each run in the plane of
    /// purity and normalized measure, with detail panels near purity 1.
    fn path_view(&self) -> FigureSpec {
        let mut figure = figure(self.wide_width(), self.text);
        let detail_low = 0.9;
        let paths: Vec<Option<(Vec<f64>, Vec<f64>)>> = self
            .series
            .iter()
            .map(|s| {
                let n = s.history.iterations();
                if n == 0 {
                    return None;
                }
                let start = s
                    .history
                    .phase
                    .iter()
                    .position(|p| *p == SsoPhase::Consolidation)
                    .map(|i| i + 1);
                let first = match start {
                    Some(start) if start >= 2 => start - 2,
                    _ => n - 1,
                };
                Some((
                    s.purity()[first..].to_vec(),
                    normalized(s)[first..].to_vec(),
                ))
            })
            .collect();
        let window: Vec<f64> = paths
            .iter()
            .flatten()
            .flat_map(|(x, y)| {
                x.iter()
                    .zip(y)
                    .filter(|(p, v)| **p >= detail_low && v.is_finite())
                    .map(|(_, v)| *v)
            })
            .collect();
        let drawn = |x: &[f64], y: &[f64], i: usize| x[i].is_finite() && y[i].is_finite();
        let any_path = paths
            .iter()
            .flatten()
            .any(|(x, y)| (1..x.len()).any(|i| drawn(x, y, i - 1) && drawn(x, y, i)));
        let any_end = paths
            .iter()
            .flatten()
            .any(|(x, y)| drawn(x, y, x.len() - 1));
        let lasts: Vec<f64> = paths
            .iter()
            .flatten()
            .filter_map(|(_, y)| y.iter().rev().find(|v| v.is_finite()).copied())
            .collect();
        let all_y: Vec<f64> = paths
            .iter()
            .flatten()
            .flat_map(|(_, y)| y.iter().copied())
            .collect();
        let log = is_wide(&lasts);
        // A logarithmic axis starts below the smallest positive value, as in the history views.
        let low = if log {
            finite_min(all_y.iter().copied().filter(|v| *v > 0.0))
        } else {
            finite_min(all_y.iter().copied())
        }
        .unwrap_or(0.0);
        let high = finite_max(all_y.iter().copied()).unwrap_or(1.0);
        let groups = self.view_blocks(true);
        let mut opened = false;
        let fraction = purity_ticks();
        let mut overviews = Vec::new();
        let detailed: Vec<usize> = if window.is_empty() {
            Vec::new()
        } else {
            (0..self.series.len())
                .filter(|&i| paths[i].is_some())
                .collect()
        };
        let window_range = if window.is_empty() {
            [0.0, 1.0]
        } else {
            let (a, b) = (
                finite_min(window.iter().copied()).unwrap_or(0.0),
                finite_max(window.iter().copied()).unwrap_or(1.0),
            );
            let pad = if b > a {
                0.08 * (b - a)
            } else {
                0.05 * a.abs().max(1e-12)
            };
            [a - pad, b + pad]
        };
        // The overview axis spans the drawn values and the detail window, 5 % beyond them.
        let y_axis = |label: &str| {
            if log {
                AxisSpec::log(low / 1.3, high * 1.3, label)
            } else {
                let (a, b) = if detailed.is_empty() {
                    (low, high)
                } else {
                    (low.min(window_range[0]), high.max(window_range[1]))
                };
                let pad = if b > a {
                    0.05 * (b - a)
                } else {
                    0.05 * b.abs().max(1e-12)
                };
                AxisSpec::linear(a - pad, b + pad, label).with_ticks(nice_ticks(
                    a - pad,
                    b + pad,
                    6,
                ))
            }
        };
        let overview_height = 230.0 * self.height_scale;
        // The overview panels share their scales; only the first writes the tick labels.
        for index in 0..groups.len() {
            let y = y_axis(if index == 0 {
                "normalized measure\n$V_{after}/V_{ds}$"
            } else {
                ""
            });
            let mut panel = Panel::new(
                AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction.clone()),
                if index == 0 { y } else { y.unlabeled() },
            );
            if groups.len() > 1 {
                panel.title_left = if index == 0 {
                    "box runs"
                } else {
                    "component runs"
                }
                .into();
            }
            if !detailed.is_empty() {
                panel.marks.push(Mark::Polygon {
                    points: vec![
                        [0.895, window_range[0]],
                        [1.005, window_range[0]],
                        [1.005, window_range[1]],
                        [0.895, window_range[1]],
                    ],
                    fill: Fill {
                        color: None,
                        opacity: 0.0,
                        hatch: None,
                        hatch_color: GUIDE_COLOR,
                        edge: Some(Stroke::solid(GUIDE_COLOR, 1.0)),
                    },
                });
            }
            overviews.push(panel);
        }
        // Equal data widths, so equal purity changes travel equal distances in both panels: a
        // panel weight is the shared data width plus its own margins.
        let text = FrameText::of(figure.text);
        let margins: Vec<f64> = overviews
            .iter()
            .map(|panel| {
                left_margin(panel, overview_height, text)
                    + right_margin(panel, overview_height, text)
            })
            .collect();
        let data =
            ((figure.width - margins.iter().sum::<f64>()) / margins.len().max(1) as f64).max(20.0);
        let mut overview = PanelRow {
            height: overview_height,
            panels: overviews,
            weights: margins.iter().map(|m| data + m).collect(),
            gap: 0.0,
            heading: String::new(),
        };
        let sizes = row_widths(&overview, figure.width, text);
        // The grey frame hides the movements that the small panels show, so each overview
        // arrowhead stands outside it.
        let overview_frame =
            (!detailed.is_empty()).then_some([[0.895, window_range[0]], [1.005, window_range[1]]]);
        for ((panel, members), width) in overview.panels.iter_mut().zip(&groups).zip(sizes) {
            for &i in members {
                if let Some((x, y)) = &paths[i] {
                    opened |=
                        self.path_marks(panel, i, x, y, [width, overview_height], overview_frame);
                    count_into(&mut figure, y);
                }
            }
        }
        figure.rows.push(overview);
        // Small panels: one run each, at most four per row (two at one column); each method
        // starts a new row, and its rows hold about equal numbers of panels. The first panel
        // of a row names the method in its axis label and writes the shared tick labels.
        let columns = if self.single { 2 } else { 4 };
        let detail_ticks = TickSpec::Fixed(vec![
            (0.90, "0.90".into()),
            (0.95, "0.95".into()),
            (1.00, "1.00".into()),
        ]);
        let detail_height = 120.0 * self.height_scale;
        let mut detail_rows: Vec<(PanelRow, Vec<usize>)> = Vec::new();
        for (index, members) in groups.iter().enumerate() {
            let shown: Vec<usize> = members
                .iter()
                .copied()
                .filter(|i| detailed.contains(i))
                .collect();
            if shown.is_empty() {
                continue;
            }
            let count = shown.len().div_ceil(columns);
            let per_row = shown.len().div_ceil(count);
            let method = match (groups.len() > 1, index) {
                (false, _) => "",
                (true, 0) => "box runs\n",
                (true, _) => "component runs\n",
            };
            for chunk in shown.chunks(per_row) {
                let mut panels = Vec::new();
                for (position, &i) in chunk.iter().enumerate() {
                    let y = AxisSpec::linear(
                        window_range[0],
                        window_range[1],
                        &if position == 0 {
                            format!("{method}$V_{{after}}/V_{{ds}}$")
                        } else {
                            String::new()
                        },
                    )
                    .with_ticks(nice_ticks(
                        window_range[0],
                        window_range[1],
                        4,
                    ));
                    let mut panel = Panel::new(
                        AxisSpec::linear(0.895, 1.005, "").with_ticks(detail_ticks.clone()),
                        if position == 0 { y } else { y.unlabeled() },
                    );
                    let s = &self.series[i];
                    panel.title_left = if method.is_empty() {
                        s.run_name.clone()
                    } else {
                        s.label.clone()
                    };
                    panels.push(panel);
                }
                detail_rows.push((
                    PanelRow {
                        height: detail_height,
                        panels,
                        weights: Vec::new(),
                        gap: 6.0,
                        heading: String::new(),
                    },
                    chunk.to_vec(),
                ));
            }
        }
        // Every small panel gets the data width of a full row of `columns` panels: a panel
        // weight is that width plus its own margins, and a short row leaves the rest empty.
        let widest = detail_rows
            .iter()
            .map(|(row, _)| row.panels.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let rows_count = detail_rows.len();
        for (number, (mut row, members)) in detail_rows.into_iter().enumerate() {
            if number + 1 == rows_count {
                for panel in &mut row.panels {
                    panel.x.label = "sample purity".into();
                }
            }
            let margins: Vec<f64> = row
                .panels
                .iter()
                .map(|panel| {
                    left_margin(panel, detail_height, text)
                        + right_margin(panel, detail_height, text)
                })
                .collect();
            let first = margins.first().copied().unwrap_or(0.0);
            let other = margins.get(1).copied().unwrap_or(first);
            let data =
                ((figure.width - first - (widest - 1) as f64 * other) / widest as f64).max(20.0);
            row.weights = margins.iter().map(|m| data + m).collect();
            let rest = figure.width - row.weights.iter().sum::<f64>();
            if rest > 1.0
                && let (Some(panel), Some(weight)) = (row.panels.last_mut(), row.weights.last_mut())
            {
                // A short row: the last panel keeps the rest as empty room at its right.
                panel.right_room += rest;
                *weight += rest;
            }
            for (panel, &i) in row.panels.iter_mut().zip(&members) {
                for (j, path) in paths.iter().enumerate() {
                    if j != i
                        && let Some((x, y)) = path
                    {
                        panel.marks.push(Mark::Line {
                            points: x.iter().zip(y).map(|(a, b)| [*a, *b]).collect(),
                            stroke: Stroke::exact(CONTEXT_RUN_COLOR, 0.7),
                        });
                    }
                }
                if let Some((x, y)) = &paths[i] {
                    opened |= self.path_marks(panel, i, x, y, [data, detail_height], None);
                }
            }
            figure.rows.push(row);
        }
        figure.legend = self.legend(false);
        figure.notes.push(NORMALIZED_NOTE.into());
        if any_path {
            figure.notes.push(
                "lines: recorded consolidation path, from the last exploration iteration (short bar) to the last iteration (run marker)".into(),
            );
            figure.notes.push("arrowhead: direction of travel".into());
        } else if any_end {
            figure
                .notes
                .push("markers: last iteration of each run".into());
        }
        if !detailed.is_empty() {
            figure.notes.push(
                "small panels: one run each, purity 0.9 to 1 (grey frame), shared scales".into(),
            );
            figure
                .notes
                .push("light grey in the small panels: the other runs".into());
        }
        figure.notes.extend(Self::status_notes(opened, false));
        figure
    }

    /// Add the path of one run to a panel: line, start bar, arrowhead, and end marker. Return
    /// whether the end marker is open.
    ///
    /// `size` is the data area of the panel in pixels: the start bar and the arrowhead keep
    /// their pixel size and the arrowhead points along its segment on the screen. `frame` holds
    /// two opposite corners (purity, measure) of a region whose movements the arrowhead skips.
    fn path_marks(
        &self,
        panel: &mut Panel,
        position: usize,
        x: &[f64],
        y: &[f64],
        [width, height]: [f64; 2],
        frame: Option<[[f64; 2]; 2]>,
    ) -> bool {
        let s = &self.series[position];
        let points: Vec<[f64; 2]> = x.iter().zip(y).map(|(a, b)| [*a, *b]).collect();
        let drawn: Vec<bool> = points
            .iter()
            .map(|p| p[0].is_finite() && p[1].is_finite())
            .collect();
        let segments: Vec<usize> = (1..points.len())
            .filter(|&i| drawn[i - 1] && drawn[i])
            .collect();
        // Pixel position of a data point from the bottom left corner, and back.
        let to_screen = |p: [f64; 2]| -> Option<[f64; 2]> {
            Some([
                panel.x.fraction(p[0])? * width,
                panel.y.fraction(p[1])? * height,
            ])
        };
        let to_data = |q: [f64; 2]| -> [f64; 2] {
            [
                crate::batch::axis_value(&panel.x, q[0] / width),
                crate::batch::axis_value(&panel.y, q[1] / height),
            ]
        };
        if !segments.is_empty() {
            panel.marks.push(Mark::Line {
                points: points.clone(),
                stroke: s.stroke(),
            });
            let edge = darker_color(s.color, 0.6);
            // A short vertical bar marks the start.
            if let Some(start) = to_screen(points[0]) {
                panel.marks.push(Mark::Segments {
                    segments: vec![[
                        to_data([start[0], start[1] - 5.0]),
                        to_data([start[0], start[1] + 5.0]),
                    ]],
                    stroke: Stroke::exact(edge, 1.6),
                });
            }
            // An arrowhead stands in the middle of the last long movement inside the panel: the
            // last visible segment part at least half as long as the longest. So every panel
            // with a visible segment shows the latest direction of travel, also where a path
            // turns back on its own line, and the head stays clear of the end marker. A part
            // inside `frame` is not visible; a part that crosses it keeps its longer piece
            // outside.
            let frame_screen =
                frame.and_then(|[low, high]| Some((to_screen(low)?, to_screen(high)?)));
            let visible = |i: usize| -> Option<([f64; 2], [f64; 2])> {
                let (a, b) = (to_screen(points[i - 1])?, to_screen(points[i])?);
                let (mut enter, mut leave) = visible_part(a, b, [width, height])?;
                if let Some((low, high)) = frame_screen {
                    let corner = [low[0].min(high[0]), low[1].min(high[1])];
                    let span = [(high[0] - low[0]).abs(), (high[1] - low[1]).abs()];
                    let shift = |p: [f64; 2]| [p[0] - corner[0], p[1] - corner[1]];
                    if let Some((inside_enter, inside_leave)) =
                        visible_part(shift(a), shift(b), span)
                    {
                        // The pieces before and after the frame; the longer one stays.
                        let before = inside_enter.min(leave) - enter;
                        let after = leave - inside_leave.max(enter);
                        if before >= after {
                            leave = leave.min(inside_enter);
                        } else {
                            enter = enter.max(inside_leave);
                        }
                        if leave <= enter {
                            return None;
                        }
                    }
                }
                let at = |t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                Some((at(enter), at(leave)))
            };
            let length =
                |i: usize| visible(i).map_or(0.0, |(a, b)| (b[0] - a[0]).hypot(b[1] - a[1]));
            let longest = segments.iter().map(|&i| length(i)).fold(0.0, f64::max);
            let chosen = segments
                .iter()
                .copied()
                .rfind(|&i| length(i) >= 0.5 * longest)
                .unwrap_or(segments[0]);
            if let Some((a, b)) = visible(chosen)
                && length(chosen) > 0.0
            {
                let (ux, uy) = (
                    (b[0] - a[0]) / length(chosen),
                    (b[1] - a[1]) / length(chosen),
                );
                // The tip stands in the middle of the visible part; the head is 8 pixels long,
                // 7 wide.
                let tip = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                let base = [tip[0] - 8.0 * ux, tip[1] - 8.0 * uy];
                panel.marks.push(Mark::Polygon {
                    points: vec![
                        to_data(tip),
                        to_data([base[0] - 3.5 * uy, base[1] + 3.5 * ux]),
                        to_data([base[0] + 3.5 * uy, base[1] - 3.5 * ux]),
                    ],
                    fill: Fill::plain(
                        if is_light_color(s.color) {
                            edge
                        } else {
                            s.color
                        },
                        1.0,
                    ),
                });
            }
        }
        let last = points.len() - 1;
        let open = x[last] < 1.0;
        if drawn[last] {
            panel.marks.push(Mark::Glyphs {
                points: vec![points[last]],
                shape: s.marker,
                radius: 3.2,
                paint: s.paint(open),
            });
        }
        open && drawn[last]
    }

    /// View 8, `EvaluationsPurityNormalizedMeasure`: the normalized measure and the purity
    /// over the cumulative evaluations.
    fn evaluations_view(&self) -> FigureSpec {
        let mut figure = figure(self.width, self.text);
        let curves: Vec<(Vec<f64>, Vec<f64>)> = self
            .series
            .iter()
            .map(|s| {
                (
                    s.history
                        .cumulative_evaluations
                        .iter()
                        .map(|&e| e as f64)
                        .collect(),
                    normalized(s),
                )
            })
            .collect();
        for (_, y) in &curves {
            count_into(&mut figure, y);
        }
        let largest = finite_max(curves.iter().flat_map(|c| c.0.iter().copied())).unwrap_or(1.0);
        let top = if largest > 0.0 { largest * 1.04 } else { 1.0 };
        let bins = if self.single { 3 } else { 6 };
        let x_axis = |labeled: bool| {
            let axis = count_axis(top, largest, "total evaluations", bins, false);
            if labeled {
                axis
            } else {
                let mut axis = axis.unlabeled();
                axis.label = String::new();
                axis
            }
        };
        let (blocks, block_notes, mut opened) = self.history_blocks(
            &curves,
            &x_axis,
            "normalized measure\n$V_{after}/V_{ds}$",
            (true, true, None),
            true,
            true,
            false,
        );
        let fraction = purity_ticks();
        let count = blocks.len();
        let shared = count == 1;
        let mut purity_alternated = false;
        let mut named = false;
        let mut panel_blocks = Vec::new();
        let mut heights = Vec::new();
        for (index, (strip, mut main, members)) in blocks.into_iter().enumerate() {
            if members.len() <= 8 {
                let drawn = 180.0 * self.height_scale;
                let (marks, room, needed) = self.end_names(&members, &curves, &main, drawn, shared);
                named |= members.iter().any(|&i| self.series[i].open_end());
                main.marks.extend(marks);
                main.right_room = room;
                main.min_height = needed;
            }
            let mut purity = Panel::new(
                x_axis(index + 1 == count),
                AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction.clone()),
            );
            // The purity panel alternates the markers of equal values as the measure panel does.
            let mut taken = SharedMarks::default();
            for &i in &members {
                let y = self.series[i].purity();
                let (marks, open) = self.curve(
                    i,
                    &curves[i].0,
                    &y,
                    [f64::NEG_INFINITY, f64::INFINITY],
                    true,
                    Some(&mut taken),
                );
                opened |= open;
                purity.marks.extend(marks);
                count_into(&mut figure, &y);
            }
            purity_alternated |= taken.alternated;
            purity.right_room = main.right_room;
            heights.clear();
            let mut panels = Vec::new();
            if let Some(strip) = strip {
                panels.push(strip);
                heights.push(60.0);
            }
            panels.push(main);
            heights.push(180.0);
            panels.push(purity);
            heights.push(110.0);
            panel_blocks.push(panels);
        }
        self.block_rows(&mut figure, panel_blocks, &heights);
        figure.legend = self.legend(false);
        figure.notes.push(NORMALIZED_NOTE.into());
        figure.notes.extend(block_notes);
        if purity_alternated && !figure.notes.iter().any(|note| note == ALTERNATE_NOTE) {
            figure.notes.push(ALTERNATE_NOTE.into());
        }
        figure.notes.extend(Self::status_notes(opened, named));
        figure
    }

    /// View 9, `ComparisonFinal`: one row per run with the last normalized measure, the last
    /// purity, and the total evaluations.
    fn final_view(&self) -> FigureSpec {
        let mut figure = figure(self.wide_width(), self.text);
        let count = self.series.len();
        let last = |values: &[f64]| values.last().copied().unwrap_or(f64::NAN);
        let measure: Vec<f64> = self.series.iter().map(|s| last(&normalized(s))).collect();
        let purity: Vec<f64> = self.series.iter().map(|s| last(&s.purity())).collect();
        let evaluations: Vec<f64> = self
            .series
            .iter()
            .map(|s| {
                s.history
                    .cumulative_evaluations
                    .last()
                    .map_or(f64::NAN, |&e| e as f64)
            })
            .collect();
        let positions: Vec<f64> = (0..count).map(|r| (count - 1 - r) as f64).collect();
        let names: Vec<(f64, String)> = positions
            .iter()
            .zip(&self.series)
            .map(|(p, s)| (*p, s.run_name.clone()))
            .collect();
        let rows_axis = |labels: bool| {
            let axis = AxisSpec::linear(-0.7, count as f64 - 0.3, "")
                .with_ticks(TickSpec::Fixed(names.clone()));
            if labels { axis } else { axis.unlabeled() }
        };
        let finite_measure: Vec<f64> = measure.iter().copied().filter(|v| v.is_finite()).collect();
        let measure_axis = if is_wide(&finite_measure) {
            let (a, b) = (
                finite_min(finite_measure.iter().copied()).unwrap_or(1.0),
                finite_max(finite_measure.iter().copied()).unwrap_or(10.0),
            );
            AxisSpec::log(
                a / 1.5,
                b * 1.5,
                "last normalized measure\n$V_{after}/V_{ds}$",
            )
        } else {
            let (a, b) = (
                finite_min(finite_measure.iter().copied()).unwrap_or(0.0),
                finite_max(finite_measure.iter().copied()).unwrap_or(1.0),
            );
            let span = if b > a {
                b - a
            } else {
                0.1 * b.abs().max(1e-12)
            };
            AxisSpec::linear(
                a - 0.12 * span,
                b + 0.12 * span,
                "last normalized measure\n$V_{after}/V_{ds}$",
            )
        };
        let largest = finite_max(evaluations.iter().copied()).unwrap_or(0.0);
        let evaluations_top = if largest > 0.0 { 1.12 * largest } else { 1.0 };

        let mut panels = vec![
            Panel::new(measure_axis, rows_axis(true)),
            Panel::new(
                AxisSpec::linear(0.0, 1.05, "last sample purity").with_ticks(purity_ticks()),
                rows_axis(false),
            ),
            Panel::new(
                count_axis(
                    evaluations_top,
                    largest,
                    "total evaluations",
                    if self.single { 3 } else { 5 },
                    false,
                ),
                rows_axis(false),
            ),
        ];
        let measure_texts = fixed_decimals(&measure);
        let count_texts = crate::batch::count_texts(&evaluations);
        for (column, values) in [&measure, &purity, &evaluations].into_iter().enumerate() {
            let panel = &mut panels[column];
            panel.grid = false;
            if 0 < self.boxes && self.boxes < count {
                panel.marks.push(Mark::HLine {
                    y: 0.5 * (positions[self.boxes - 1] + positions[self.boxes]),
                    x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                    stroke: Stroke::solid(PHASE_COLOR, 0.7),
                });
            }
            for (row, s) in self.series.iter().enumerate() {
                let value = values[row];
                if !value.is_finite() {
                    panel.marks.push(Mark::Text {
                        x: Pos::Frac(0.5),
                        y: Pos::Data(positions[row]),
                        dx: 0.0,
                        dy: 4.0,
                        text: "unavailable".into(),
                        anchor: Anchor::Middle,
                        color: NEUTRAL_COLOR,
                        size: self.text.text,
                        clip: true,
                    });
                    continue;
                }
                panel.marks.push(Mark::Glyphs {
                    points: vec![[value, positions[row]]],
                    shape: s.marker,
                    radius: 3.0 * 1.35,
                    paint: s.paint(purity[row] < 1.0),
                });
                // Each value stands right of its dot, or left of a dot in the right quarter.
                let text = match column {
                    0 => measure_texts[row].clone(),
                    1 => format!("{value:.3}"),
                    _ => count_texts[row].clone(),
                };
                let right = panel.x.fraction(value).is_some_and(|f| f < 0.75);
                let (anchor, dx) = if right {
                    (Anchor::Start, 8.0)
                } else {
                    (Anchor::End, -8.0)
                };
                {
                    panel.marks.push(Mark::Text {
                        x: Pos::Data(value),
                        y: Pos::Data(positions[row]),
                        dx,
                        dy: 4.0,
                        text,
                        anchor,
                        color: VALUE_TEXT,
                        size: self.text.text,
                        clip: false,
                    });
                }
            }
            count_into(&mut figure, values);
        }
        figure.rows.push(PanelRow {
            height: (28.0 * count as f64 + 30.0) * self.height_scale.max(0.8),
            panels,
            weights: if self.single {
                vec![1.25, 0.75, 1.25]
            } else {
                vec![1.4, 1.0, 1.0]
            },
            gap: 0.0,
            heading: String::new(),
        });
        if purity.iter().any(|p| *p < 1.0) {
            figure.legend.push(Key::Glyph {
                text: "open: last sample purity below 1".into(),
                shape: MarkerShape::Circle,
                paint: GlyphPaint {
                    fill: None,
                    edge: Some((NEUTRAL_COLOR, 1.2)),
                    opacity: 1.0,
                },
            });
        }
        figure.notes.push(NORMALIZED_NOTE.into());
        figure
    }
}

/// Return a text padded with trailing spaces to about `width` pixels at the text size `size`, as
/// [`text_width`] measures it: spaces (0.67 of a digit) and thin spaces (one digit) together come
/// within a fraction of a pixel. The padding is invisible; it sets the width of a legend entry.
fn padded(text: &str, width: f64, size: f64) -> String {
    let units = ((width - text_width(&crate::escape(text), size)) / (0.5 * size)).max(0.0);
    let mut best = (f64::INFINITY, 0, 0);
    for thin in 0..=(units.floor() as usize) {
        let spaces = ((units - thin as f64) / 0.67).round() as usize;
        let error = (thin as f64 + 0.67 * spaces as f64 - units).abs();
        if error < best.0 {
            best = (error, thin, spaces);
        }
    }
    format!("{text}{}{}", "\u{2009}".repeat(best.1), " ".repeat(best.2))
}

/// Return the top of a growth-rate axis that starts at zero.
fn growth_top(curves: &[(Vec<f64>, Vec<f64>)]) -> f64 {
    match finite_max(curves.iter().flat_map(|c| c.1.iter().copied())) {
        Some(top) if top > 0.0 => top * 1.08,
        _ => 1.0,
    }
}

/// Return the texts of values of one quantity with one number of decimals: three significant
/// digits for the largest magnitude, up to two more when distinct values would read alike;
/// `unavailable` for a nonfinite value; the power form of `number` outside `[0.001, 10 000)`.
pub(crate) fn fixed_decimals(values: &[f64]) -> Vec<String> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let largest = finite.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if largest != 0.0 && !(1e-3..1e4).contains(&largest) {
        return values
            .iter()
            .map(|v| {
                if v.is_finite() {
                    number(*v)
                } else {
                    "unavailable".into()
                }
            })
            .collect();
    }
    let mut decimals = if largest != 0.0 {
        (2 - largest.log10().floor() as i64).max(0) as usize
    } else {
        0
    };
    let mut distinct = finite.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    for _ in 0..2 {
        let mut texts: Vec<String> = distinct.iter().map(|v| format!("{v:.decimals$}")).collect();
        texts.sort();
        texts.dedup();
        if texts.len() == distinct.len() {
            break;
        }
        decimals += 1;
    }
    values
        .iter()
        .map(|v| {
            if v.is_finite() {
                format!("{v:.decimals$}")
            } else {
                "unavailable".into()
            }
        })
        .collect()
}

/// Add the finite and nonfinite counts of values to a figure.
pub(crate) fn count_into(figure: &mut FigureSpec, values: &[f64]) {
    let finite = values.iter().filter(|v| v.is_finite()).count();
    figure.plotted += finite;
    figure.skipped += values.len() - finite;
}
