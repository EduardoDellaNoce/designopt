// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-run view suite of stochastic solution space optimization (SSO) histories.

use crate::fonts::text_width;
use crate::frame::{GlyphPaint, scale_by_power_of_ten};
use crate::sso_frame::{
    Anchor, AxisSpec, DASHED, DOTTED, FigureSpec, Fill, Hatch, Key, LabelCenter, Mark, Panel,
    PanelRow, Pos, Stroke, TickSpec, TopAxis, data_areas, label_stack_height, render, shape_frame,
    spread_labels,
};
use crate::sso_history::validate_history;
use crate::sso_text::{
    distinct_math_numbers, general, math_number, percent_text, thousands, three_digits, time_unit,
};
use crate::style::{
    BAD_COLOR, BLUE, FigureColumn, GOOD_COLOR, ITEM_COLORS, ITEMS_PER_LINE_STYLE, MarkerShape,
    NEUTRAL_COLOR, PHASE_COLOR, PHASE_EDGE_COLOR, PURPLE, UNATTRIBUTED_COLOR, YELLOW, darker_color,
    is_light_color, item_color,
};
use crate::{
    DesignOptError, GrowthTarget, NamedPlot, Result, SsoPhase, SsoRunHistory, SsoRunKind, invalid,
};
use crate::{FigureText, TextInterpreter};

/// Options of [`sso_metric_views`].
#[derive(Clone, Debug, PartialEq)]
pub struct SsoMetricOptions {
    /// Target purity to draw in `GrowthRate`, finite in `(0, 1]`. Default: `None`, which draws the
    /// target of the run when the history records one. The value must agree with the recorded
    /// [`GrowthTarget`]: see [`sso_metric_views`].
    pub target_accepted_fraction: Option<f64>,
    /// Known reference measure, finite and positive, drawn as a dotted line in `TotalMeasure`.
    /// Default: `None`, which draws no line.
    pub reference_measure: Option<f64>,
    /// Name of the reference measure in the legend, followed by a comma and its value. Default:
    /// `"reference"`.
    pub reference_label: String,
    /// Width class of the figures. Default: [`FigureColumn::Full`].
    pub column: FigureColumn,
    /// Largest number of records that one view may draw, positive; nothing is subsampled.
    /// Default: `100_000`, the [`crate::FigureOptions`] default.
    pub max_points: usize,
}

impl Default for SsoMetricOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            target_accepted_fraction: None,
            reference_measure: None,
            reference_label: "reference".into(),
            column: FigureColumn::Full,
            max_points: 100_000,
        }
    }
}

/// Item markers in index order: circle, square, triangle-up, diamond, triangle-down, filled plus,
/// filled cross.
pub(crate) const ITEM_MARKERS: [MarkerShape; 7] = [
    MarkerShape::Circle,
    MarkerShape::Square,
    MarkerShape::TriangleUp,
    MarkerShape::Diamond,
    MarkerShape::TriangleDown,
    MarkerShape::FilledPlus,
    MarkerShape::FilledCross,
];

/// Iterations above which lines lose their markers and bars become step areas.
const DENSE_ITERATIONS: usize = 40;
/// Opacity of the consolidation shading.
const PHASE_ALPHA: f64 = 0.25;
/// Opacity of the binomial band around the target purity in `GrowthRate`.
const BAND_ALPHA: f64 = 0.22;
/// Grey of the bars of the evaluated samples in `NumberLabelSamplePoints`, drawn at 0.55 opacity.
const EVALUATED_GREY: [u8; 3] = [0xBB; 3];
/// Width in pixels of the primary data line, against which the views state each data line width
/// (see [`Run::line_width`]).
const LINE: f64 = 1.8;
/// Radius in pixels of the primary marker, against which the views state each marker radius (see
/// [`Run::marker_radius`]).
const MARKER: f64 = 3.3;
/// Radius in pixels of the ring around the last-iteration point of `TotalMeasure`.
const RING_RADIUS: f64 = 5.5;
/// Color of the result values written in a plot (callouts, intervals, times): the text color,
/// as in DesignOptPy. The muted gray is for notes.
const VALUE_COLOR: [u8; 3] = [0x00; 3];

/// Primary radius of the diamond of the returned measure (scaled as [`MARKER`]).
const RETURNED_MARKER: f64 = 4.2;
/// Natural data-area height of a single-axes view at full width, in pixels. Every view is then
/// fitted to a shape frame (see [`sso_metric_views`]), so this height sets only the first layout
/// pass and, for views with three or more rows, the shape that the rows are nearest to.
const AXES_HEIGHT: f64 = 320.0;
/// Smallest axes height of a one-axes view at one column, as a fraction of the figure width.
const SINGLE_AXES_RATIO: f64 = 1.92 / 3.4;
/// Smallest axes height of a one-axes view at full width, as a fraction of the figure width.
const FULL_AXES_RATIO: f64 = 1.5 / 6.4;

/// Draw the single-run views of an SSO run history.
///
/// Stage timers measure parts of an iteration and can overlap or miss work, so the timing views
/// report the time that no stage covers ("not attributed to a stage") instead of hiding it. The
/// views use the text sizes of their width class (see [`crate::FigureOptions::with_shape`]) with
/// the [`crate::TextInterpreter::Tex`] markup.
///
/// # Views
///
/// The result holds these views in order, as [`NamedPlot`] values, and leaves out a view whose
/// evidence is not recorded: `TotalMeasure` (always); `IntervalSizeNormalized` (box) or
/// `ComponentMeasures` (component) when an item series is recorded; `IntervalBounds` (box, with
/// `box_bounds`); `GrowthRate`; `NumberLabelSamplePoints`; `TotalMeasureRelativeChange`;
/// `NormalizedMeasureSample` (always); `PaddingRatio` (component, with `padding_ratio`);
/// `TimeElapsed` (some stage series or the iteration time recorded); `CumulativeTimeElapsed` (the
/// stage times stack, or `cumulative_time` has a finite value); and `TotalTimeElapsed` (the stage
/// times stack). A history without iterations gives no view. The item view splits 7 to 24
/// items into stacked panels of at most six, so no item color repeats in a panel.
/// `NormalizedMeasureSample` uses the logarithmic range rule of `TotalMeasure` (at most 8
/// decades); a point below the axis is marked on the bottom edge, with a label of its iterations
/// beside the mark, and named in a caption note. A callout of a point that several iterations
/// share names them all ("last, k = 35 to 40"). For crowded phase endings, detail panels
/// show purity and measure before trimming against the same iteration numbers. Each panel
/// uses its own vertical scale.
///
/// Views over both phases by iteration shade the consolidation phase. Dashed lines with open markers
/// mean "before trimming", and solid lines with filled markers mean "after trimming". Green and
/// red mean good and bad samples; item colors tell variables, components, and stages apart.
/// Unavailable values (NaN, or an infinite measure, purity, or normalized measure) break lines
/// and never become zero. A NaN stage time means that the stage did not run (zero seconds in a
/// stack); an infinite stage time makes the stack incomplete, so the timing views then draw one
/// line per stage. Each plot counts its drawn finite records in `plotted` and its omitted
/// nonfinite records in `skipped`. The figures draw no count line: instead, a caption note names
/// the iterations where a recorded measure, purity, width, bound, or exploration growth rate is
/// not finite. A value that a view leaves out by design, such as the growth rate of a
/// consolidation iteration, gets no note.
///
/// Labels use the mathematics spans of the frame markup (`$V_{ds}$`): variables in italics,
/// subscripts and superscripts set smaller.
///
/// # Size
///
/// A view with one or two rows of one panel each is a golden landscape figure of
/// [`crate::style::figure_size`]. Another view, such as `IntervalBounds` with three or more
/// variables (84 pixels per variable row at full width) or `TotalTimeElapsed` (30 pixels per stage
/// bar), takes the shape nearest to the height of its rows ([`crate::style::nearest_shape_height`]),
/// and its rows fill that shape. The title, legend, and notes take their room inside the frame.
/// When the text would leave a row less than 60 pixels, or less than the height of its stack of
/// line-end names, the figure takes the next taller shape. A view with one axes keeps axes at
/// least 0.234 times as high as the figure is wide at [`FigureColumn::Full`] and 0.565 times at
/// [`FigureColumn::Single`] (as in DesignOptPy), so it takes the lowest shape that holds them.
///
/// # Target purity
///
/// The `GrowthRate` target depends on `history.growth_target`: `Unrecorded` draws
/// `options.target_accepted_fraction` as given; `NotAdapted` draws none and rejects a given value;
/// `Purity(t)` draws `t` and accepts a given value only when `|value - t| <= 1e-12 |t|`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when:
/// - a series of `history` does not have one value per iteration (see [`SsoRunHistory`]), a stage
///   is outside the stage table of `history.kind` or appears twice, a field of the other run kind
///   is set, or a recorded purity target is outside `(0, 1]`;
/// - `options.max_points` is zero;
/// - `target_accepted_fraction` is outside `(0, 1]`, or the target rule rejects it;
/// - `reference_measure` is not finite and positive;
/// - `reference_label` is too long or holds characters that XML forbids;
/// - the records of a view exceed `options.max_points`;
/// - labels are so wide that a data area would leave the figure.
pub fn sso_metric_views(
    history: &SsoRunHistory,
    options: &SsoMetricOptions,
) -> Result<Vec<NamedPlot>> {
    validate_history(history)?;
    if options.max_points == 0 {
        return Err(invalid("max_points must be positive"));
    }
    if let Some(target) = options.target_accepted_fraction
        && !(target.is_finite() && target > 0.0 && target <= 1.0)
    {
        return Err(invalid("target_accepted_fraction must lie in (0, 1]"));
    }
    if let Some(reference) = options.reference_measure
        && !(reference.is_finite() && reference > 0.0)
    {
        return Err(invalid("reference_measure must be finite and positive"));
    }
    crate::diagnostic::label_check(&options.reference_label)?;
    let target = run_target(history.growth_target, options.target_accepted_fraction)?;
    let n = history.iterations();
    if n == 0 {
        return Ok(Vec::new());
    }
    let run = Run::new(history, options.column);
    let timing = Timing::new(history);
    let mut views = Vec::new();
    let limit = options.max_points;
    // `build` draws one view from the shared run values, or `None` when its evidence is missing.
    let mut push = |name: &str, build: &dyn Fn(&Run<'_>) -> Option<FigureSpec>| -> Result<()> {
        let Some(mut figure) = build(&run) else {
            return Ok(());
        };
        // Every view takes a figure shape (see `shape_frame`): it is built again with its row
        // heights scaled to fill the frame. The bar rows of `TotalTimeElapsed` follow the stage
        // count, so that view takes the nearest shape, not the golden history frame.
        let content_height = name == "TotalTimeElapsed";
        let axes_floor = |figure: &mut FigureSpec| {
            // A view with one axes keeps axes that are 0.234 (full width, 1.5 of 6.4 inches)
            // or 0.565 (one column, 1.92 of 3.4 inches) times as high as the figure is wide,
            // as in DesignOptPy, so a long legend or caption does not flatten the data; the
            // figure then takes the lowest shape that holds them. One column needs the larger
            // floor: its legend and caption take more lines.
            let ratio = if options.column == FigureColumn::Single {
                SINGLE_AXES_RATIO
            } else {
                FULL_AXES_RATIO
            };
            if !content_height
                && let [row] = figure.rows.as_mut_slice()
                && let [panel] = row.panels.as_mut_slice()
            {
                panel.min_height = panel.min_height.max(ratio * figure.width);
            }
        };
        axes_floor(&mut figure);
        let mut fitted = None;
        if let Some((height, factor)) = shape_frame(&figure, options.column, content_height) {
            let shaped = Run {
                height_scale: run.height_scale * factor,
                ..run.clone()
            };
            figure = build(&shaped).unwrap_or(figure);
            axes_floor(&mut figure);
            figure.fixed_height = Some(height);
            fitted = Some(shaped);
        }
        if matches!(name, "IntervalSizeNormalized" | "ComponentMeasures") {
            // The nested markers keep their clearance in pixels of the final layout: the view is
            // built again with the data areas of its layout. Its caption can change with the
            // markers and so change the row heights; a further pass then takes the smaller
            // areas, which every outcome reaches.
            let mut scaled = fitted.unwrap_or_else(|| run.clone());
            let mut areas = data_areas(&figure);
            for _ in 0..3 {
                scaled.data_areas = areas.clone();
                let Some(mut next) = build(&scaled) else {
                    break;
                };
                axes_floor(&mut next);
                next.fixed_height = figure.fixed_height;
                let laid_out = data_areas(&next);
                figure = next;
                if laid_out
                    .iter()
                    .zip(&areas)
                    .all(|(new, old)| new[0] >= old[0] && new[1] >= old[1])
                {
                    break;
                }
                for (old, new) in areas.iter_mut().zip(&laid_out) {
                    *old = [old[0].min(new[0]), old[1].min(new[1])];
                }
            }
        }
        if figure.plotted + figure.skipped > limit {
            return Err(invalid("view records exceed max_points"));
        }
        // The notes of each view name its unavailable values; no count line.
        figure.items = "";
        views.push(NamedPlot {
            name: name.into(),
            plot: render(&figure)?,
        });
        Ok(())
    };
    push("TotalMeasure", &|run| {
        Some(total_measure(
            run,
            options.reference_measure,
            &options.reference_label,
        ))
    })?;
    match history.kind {
        SsoRunKind::Box => push("IntervalSizeNormalized", &item_view)?,
        SsoRunKind::Component => push("ComponentMeasures", &item_view)?,
    }
    if history.kind == SsoRunKind::Box {
        push("IntervalBounds", &interval_bounds)?;
    }
    push("GrowthRate", &|run| Some(growth_rate(run, target)))?;
    push("NumberLabelSamplePoints", &|run| Some(sample_counts(run)))?;
    push("TotalMeasureRelativeChange", &|run| {
        Some(relative_change(run))
    })?;
    push("NormalizedMeasureSample", &|run| Some(measure_sample(run)))?;
    if history.kind == SsoRunKind::Component {
        push("PaddingRatio", &padding_ratio)?;
    }
    push("TimeElapsed", &|run| time_elapsed(run, &timing))?;
    push("CumulativeTimeElapsed", &|run| {
        cumulative_time(run, &timing)
    })?;
    push("TotalTimeElapsed", &|run| total_time(run, &timing))?;
    Ok(views)
}

/// Apply the target rule of the run to a caller value and return the purity target to draw.
///
/// Inputs: the recorded target of the run and the validated caller value.
/// Output: the target to draw, or `None`. Errors: the two target messages of
/// [`sso_metric_views`].
fn run_target(recorded: GrowthTarget, given: Option<f64>) -> Result<Option<f64>> {
    match (recorded, given) {
        (GrowthTarget::Unrecorded, given) => Ok(given),
        (GrowthTarget::NotAdapted, None) => Ok(None),
        (GrowthTarget::NotAdapted, Some(_)) => Err(invalid(
            "target_accepted_fraction is given, but the run does not adapt its growth rate (adaptive_growth=false), so it has no target",
        )),
        (GrowthTarget::Purity(t), None) => Ok(Some(t)),
        (GrowthTarget::Purity(t), Some(value)) => {
            if (value - t).abs() <= 1e-12 * t.abs() {
                Ok(Some(t))
            } else {
                Err(DesignOptError::InvalidInput(format!(
                    "target_accepted_fraction {} differs from the target of the run, {}; omit it to draw the run's target",
                    general(value),
                    general(t)
                )))
            }
        }
    }
}

/// Values shared by every view of one run.
#[derive(Clone)]
pub(crate) struct Run<'a> {
    /// The validated history.
    pub(crate) history: &'a SsoRunHistory,
    /// Number of iterations, at least one.
    pub(crate) n: usize,
    /// One-based iterations `1..=n`.
    pub(crate) steps: Vec<f64>,
    /// Measure before trimming, with infinite values as NaN.
    pub(crate) before: Vec<f64>,
    /// Measure after trimming, with infinite values as NaN.
    pub(crate) after: Vec<f64>,
    /// Purity, with infinite values as NaN.
    pub(crate) purity: Vec<f64>,
    /// More than [`DENSE_ITERATIONS`] iterations.
    pub(crate) dense: bool,
    /// Lower and upper limit of the iteration axis.
    pub(crate) x_range: [f64; 2],
    /// One-based index of the last exploration iteration, or `None` without exploration.
    pub(crate) exploration_end: Option<usize>,
    /// Start of the consolidation shading, or `None` without consolidation.
    pub(crate) consolidation_start: Option<f64>,
    /// `"box"` or `"total"`.
    pub(crate) region: &'static str,
    /// Factor `1 / V_ds` from the recorded normalized measure, when recoverable.
    pub(crate) scale: Option<f64>,
    /// Normalized measure before trimming, recorded or recovered with `scale`.
    pub(crate) normalized_before: Option<Vec<f64>>,
    /// Figure width in pixels.
    pub(crate) width: f64,
    /// Text sizes of the width class.
    pub(crate) text: FigureText,
    /// Factor of every row height: the height scale of the width class, times the factor of the
    /// shape frame when a view is built for it.
    pub(crate) height_scale: f64,
    /// Data width and height in pixels of each panel row, from a layout of the same view; empty
    /// before the first layout. The nested markers of [`item_view`] read it for their clearance.
    pub(crate) data_areas: Vec<[f64; 2]>,
}

/// Replace infinite values by NaN, so they read as unavailable.
pub(crate) fn finite_or_nan(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|&v| if v.is_finite() { v } else { f64::NAN })
        .collect()
}

/// Return the median of finite values (the mean of the two middle values for an even count), or
/// `None` for no value.
fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    })
}

/// Return the largest finite value, or `None`.
pub(crate) fn finite_max(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    values
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(None, |best, v| Some(best.map_or(v, |b: f64| b.max(v))))
}

/// Return the smallest finite value, or `None`.
pub(crate) fn finite_min(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    values
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(None, |best, v| Some(best.map_or(v, |b: f64| b.min(v))))
}

/// Return the finite and nonfinite counts of values.
fn counts(values: &[f64]) -> (usize, usize) {
    let finite = values.iter().filter(|v| v.is_finite()).count();
    (finite, values.len() - finite)
}

impl<'a> Run<'a> {
    /// Derive the shared values of a validated history with at least one iteration.
    pub(crate) fn new(history: &'a SsoRunHistory, column: FigureColumn) -> Self {
        let n = history.iterations();
        let before = finite_or_nan(&history.measure_before_trim);
        let after = finite_or_nan(&history.measure_after_trim);
        let purity = finite_or_nan(&history.purity);
        // The end marks (the ring of the last iteration and the returned-box diamond reach 6.1
        // pixels from their center) keep 3.6 pixels of room to the axis line: with `u` data
        // units per pixel, `pad >= 9.7 u` and `u = (n - 1 + 2 pad) / data width` give the pad
        // below. The data width is the estimate of `iteration_ticks`.
        let data_width = f64::from(column.width()) - 110.0;
        let pad = (0.025 * n as f64)
            .max(0.8)
            .max(9.7 * (n as f64 - 1.0) / (data_width - 19.4).max(1.0));
        let exploration_end = history
            .phase
            .iter()
            .rposition(|phase| *phase == SsoPhase::Exploration)
            .map(|index| index + 1);
        let consolidation_start = match exploration_end {
            None => history
                .phase
                .contains(&SsoPhase::Consolidation)
                .then_some(0.5),
            Some(end) => (end < n).then_some(end as f64 + 0.5),
        };
        let scale = history.normalized_measure.as_ref().and_then(|normalized| {
            let ratios: Vec<f64> = normalized
                .iter()
                .zip(&history.measure_after_trim)
                .filter(|(v, a)| v.is_finite() && a.is_finite() && **a != 0.0)
                .map(|(v, a)| v / a)
                .collect();
            median(ratios).filter(|s| s.is_finite() && *s > 0.0)
        });
        let normalized_before = match &history.normalized_measure_before_trim {
            Some(values) => Some(finite_or_nan(values)),
            None => scale.map(|s| before.iter().map(|v| v * s).collect()),
        };
        Self {
            history,
            n,
            steps: (1..=n).map(|k| k as f64).collect(),
            before,
            after,
            purity,
            dense: n > DENSE_ITERATIONS,
            x_range: [1.0 - pad, n as f64 + pad],
            exploration_end,
            consolidation_start,
            region: match history.kind {
                SsoRunKind::Box => "box",
                SsoRunKind::Component => "total",
            },
            scale,
            normalized_before,
            width: f64::from(column.width()),
            text: FigureText::for_column(column),
            height_scale: column.height_scale(),
            data_areas: Vec::new(),
        }
    }

    /// Return the data height of a single-axes view.
    pub(crate) fn axes_height(&self) -> f64 {
        AXES_HEIGHT * self.height_scale
    }

    /// Return the integer ticks of the iteration axis for the data width of a view. The first
    /// iteration is 1, so no tick sits at 0 or below.
    ///
    /// About one tick per 70 pixels of data width, fewer while the labels do not fit 12 pixels
    /// apart. When fewer than three ticks remain at or after the first iteration, more ticks are
    /// tried (up to eight more) and the first that fits with three ticks is used, as in
    /// DesignOptPy.
    pub(crate) fn iteration_ticks(&self) -> Vec<(f64, String)> {
        let data_width = self.width - 110.0;
        // The ticks at or after the first iteration for a target count, and whether their
        // labels fit.
        let ticks_for = |count: usize| {
            let ticks = crate::frame::Ticks::new(
                crate::Axis {
                    low: self.x_range[0],
                    high: self.x_range[1],
                },
                count,
                true,
            );
            let spacing = data_width * ticks.step / (self.x_range[1] - self.x_range[0]);
            let all = crate::sso_frame::fixed_ticks(ticks);
            let widest = all
                .iter()
                .map(|(_, t)| text_width(t, self.text.axes))
                .fold(0.0, f64::max);
            let kept: Vec<(f64, String)> =
                all.into_iter().filter(|(value, _)| *value >= 1.0).collect();
            (kept, spacing >= widest + 12.0)
        };
        let mut count = ((data_width / 70.0).floor() as usize).clamp(2, 10);
        let (mut kept, mut fits) = ticks_for(count);
        while !fits && count > 2 {
            count -= 1;
            (kept, fits) = ticks_for(count);
        }
        if kept.len() < 3 {
            for more in count + 1..=count + 8 {
                let (denser, fits) = ticks_for(more);
                if fits && denser.len() >= 3 {
                    return denser;
                }
            }
        }
        kept
    }

    /// Return the iteration axis, labeled or not.
    pub(crate) fn iteration_axis(&self, labeled: bool) -> AxisSpec {
        let axis = AxisSpec::linear(
            self.x_range[0],
            self.x_range[1],
            if labeled { "iteration $k$" } else { "" },
        )
        .with_ticks(TickSpec::Fixed(self.iteration_ticks()));
        if labeled { axis } else { axis.unlabeled() }
    }

    /// Return the drawn width in pixels of a data line that the view states as `width` against
    /// the primary width [`LINE`].
    ///
    /// The primary line takes the data line width of the size table at the scale of the width
    /// class ([`FigureText::line_width`]). A secondary or dense line keeps its ratio to the
    /// primary line, as in DesignOptPy. Reference lines, shading edges, and glyph outlines keep
    /// their pixel widths.
    pub(crate) fn line_width(&self, width: f64) -> f64 {
        width / LINE * self.text.line_width()
    }

    /// Return the drawn radius in pixels of a marker that the view states as `radius` against
    /// the primary radius [`MARKER`]: the marker radius of the size table at the scale of the
    /// width class ([`FigureText::marker_radius`]) times that ratio.
    pub(crate) fn marker_radius(&self, radius: f64) -> f64 {
        radius / MARKER * self.text.marker_radius()
    }

    /// Return the marks of the consolidation shading: the band and its boundary line.
    pub(crate) fn shading(&self) -> Vec<Mark> {
        match self.consolidation_start {
            Some(start) => vec![
                Mark::Span {
                    x: [start, self.x_range[1]],
                    y: [0.0, 1.0],
                    fill: Fill::plain(PHASE_COLOR, PHASE_ALPHA),
                },
                Mark::VLine {
                    x: start,
                    stroke: Stroke::solid(PHASE_EDGE_COLOR, 0.8),
                },
            ],
            None => Vec::new(),
        }
    }

    /// Return the legend key of the consolidation shading with a label, when shaded.
    pub(crate) fn phase_key(&self, label: &str) -> Option<Key> {
        self.consolidation_start.map(|_| Key::Patch {
            text: label.into(),
            fill: Fill::plain(PHASE_COLOR, PHASE_ALPHA).edged(PHASE_EDGE_COLOR, 0.8),
        })
    }

    /// Return `(iteration, value)` points of a series.
    pub(crate) fn points(&self, values: &[f64]) -> Vec<[f64; 2]> {
        self.steps
            .iter()
            .zip(values)
            .map(|(&k, &v)| [k, v])
            .collect()
    }

    /// Return the cost axis: cumulative evaluations at the integer iteration ticks inside
    /// `[1, n]`, when the cumulative evaluations increase strictly over more than one iteration.
    pub(crate) fn cost_axis(&self) -> Option<TopAxis> {
        let spent = &self.history.cumulative_evaluations;
        if self.n < 2 || spent.windows(2).any(|pair| pair[1] <= pair[0]) {
            return None;
        }
        let ticks: Vec<f64> = self
            .iteration_ticks()
            .into_iter()
            .map(|(value, _)| value)
            .filter(|&v| v >= 1.0 && v <= self.n as f64 && v.fract() == 0.0)
            .collect();
        let mut labels: Vec<String> = ticks
            .iter()
            .map(|&k| thousands(spent[k as usize - 1] as f64))
            .collect();
        let used: f64 = labels.iter().map(|l| text_width(l, self.text.axes)).sum();
        if used > 0.5 * (self.width - 110.0) {
            let last = labels.len().saturating_sub(1);
            for (position, label) in labels.iter_mut().enumerate() {
                if !(last - position).is_multiple_of(2) {
                    label.clear();
                }
            }
        }
        Some(TopAxis {
            ticks: ticks.into_iter().zip(labels).collect(),
            label: "cumulative evaluations after iteration $k$".into(),
        })
    }
}

/// Return a shade of `color` that text in it keeps a 4.5:1 contrast ratio on white: the color
/// itself, or its channels scaled down in steps of 10 % until the Web Content Accessibility
/// Guidelines (WCAG) contrast ratio on white reaches 4.5.
fn text_color(color: [u8; 3]) -> [u8; 3] {
    let contrast_on_white = |rgb: [f64; 3]| {
        let linear = rgb.map(|c| {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        });
        1.05 / (0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2] + 0.05)
    };
    let mut rgb = color.map(|c| f64::from(c) / 255.0);
    while contrast_on_white(rgb) < 4.5 {
        rgb = rgb.map(|c| 0.9 * c);
    }
    // Rounding down keeps the ratio at or above 4.5.
    rgb.map(|c| (c * 255.0).floor() as u8)
}

/// Return a filled glyph paint with an outline for light colors.
pub(crate) fn filled(color: [u8; 3]) -> GlyphPaint {
    GlyphPaint {
        fill: Some(color),
        edge: is_light_color(color).then(|| (darker_color(color, 0.6), 0.8)),
        opacity: 1.0,
    }
}

/// Return an open glyph paint with an outline in `color` and a white face, so a line under the
/// marker does not tint it, as DesignOptPy draws open markers on lines (face color white).
pub(crate) fn open(color: [u8; 3]) -> GlyphPaint {
    GlyphPaint {
        fill: Some(crate::style::BACKGROUND_COLOR),
        edge: Some((
            if is_light_color(color) {
                darker_color(color, 0.6)
            } else {
                color
            },
            1.2,
        )),
        opacity: 1.0,
    }
}

/// Return a figure with no panels yet, `width` pixels wide with the sizes of `text`.
pub(crate) fn figure(width: f64, text: FigureText) -> FigureSpec {
    FigureSpec {
        width,
        title: String::new(),
        legend: Vec::new(),
        rows: Vec::new(),
        notes: Vec::new(),
        items: "records",
        plotted: 0,
        skipped: 0,
        fixed_height: None,
        text,
        options: Default::default(),
    }
}

/// Add the finite and nonfinite counts of values to a figure.
fn count_into(figure: &mut FigureSpec, values: &[f64]) {
    let (finite, nonfinite) = counts(values);
    figure.plotted += finite;
    figure.skipped += nonfinite;
}

/// Return the polygons of the band between `low` and `high` where `high >= low`, with the
/// crossing points interpolated, split at unavailable values.
pub(crate) fn band_where_above(x: &[f64], low: &[f64], high: &[f64]) -> Vec<Vec<[f64; 2]>> {
    let mut polygons = Vec::new();
    let mut lower: Vec<[f64; 2]> = Vec::new();
    let mut upper: Vec<[f64; 2]> = Vec::new();
    let close =
        |lower: &mut Vec<[f64; 2]>, upper: &mut Vec<[f64; 2]>, out: &mut Vec<Vec<[f64; 2]>>| {
            if lower.len() >= 2 {
                let mut polygon = lower.clone();
                polygon.extend(upper.iter().rev());
                out.push(polygon);
            }
            lower.clear();
            upper.clear();
        };
    for i in 0..x.len() {
        let valid = low[i].is_finite() && high[i].is_finite();
        let inside = valid && high[i] >= low[i];
        if i > 0 {
            let previous_valid = low[i - 1].is_finite() && high[i - 1].is_finite();
            let previous_inside = previous_valid && high[i - 1] >= low[i - 1];
            if previous_valid && valid && previous_inside != inside {
                // Linear crossing of the two lines between the iterations: it ends a polygon
                // when the band closes and starts one when it opens.
                let d0 = high[i - 1] - low[i - 1];
                let d1 = high[i] - low[i];
                let t = if d0 != d1 { d0 / (d0 - d1) } else { 0.5 };
                let cx = x[i - 1] + t * (x[i] - x[i - 1]);
                let cy = low[i - 1] + t * (low[i] - low[i - 1]);
                lower.push([cx, cy]);
                upper.push([cx, cy]);
                if previous_inside {
                    close(&mut lower, &mut upper, &mut polygons);
                }
            }
        }
        if inside {
            lower.push([x[i], low[i]]);
            upper.push([x[i], high[i]]);
        } else {
            close(&mut lower, &mut upper, &mut polygons);
        }
    }
    close(&mut lower, &mut upper, &mut polygons);
    polygons
}

/// Return the top of a linear axis that starts at zero: the largest finite value plus 5 %, or 1.
fn top_from(values: impl IntoIterator<Item = f64>) -> f64 {
    match finite_max(values) {
        Some(top) if top > 0.0 => top * 1.05,
        _ => 1.0,
    }
}

/// Grey level of the first and of the last segment of the size-purity path, as in DesignOptPy.
const PATH_LIGHTEST: f64 = 0.65;
const PATH_DARKEST: f64 = 0.15;

/// Return the top of the `TotalMeasure` axis when an early measure peak would squeeze the run.
///
/// An early peak far above every later measure would push the run to the floor of the axes:
/// when the largest finite measure before trimming exceeds five times the largest finite measure
/// after trimming (which is positive), the axis stops at 2.5 times that measure, and at least at
/// 1.08 times the reference measure. Output: the cap, or `None` when no cap applies.
pub(crate) fn measure_cap(run: &Run<'_>, reference: Option<f64>) -> Option<f64> {
    match (
        finite_max(run.after.iter().copied()),
        finite_max(run.before.iter().copied()),
    ) {
        (Some(a), Some(b)) if a > 0.0 && b > 5.0 * a => {
            Some(reference.map_or(2.5 * a, |r| (2.5 * a).max(1.08 * r)))
        }
        _ => None,
    }
}

/// Return the caption note that names the values beyond the top (or bottom) edge of a view.
///
/// Input: the `(iteration, value)` pairs of the off-scale values in iteration order (at least
/// one, finite values), the text before each value (`"+"` for a signed change, else `""`),
/// `below`: the values lie below the bottom edge, and `quantity`: the name of the series, such as
/// `"$V$ after trimming"`, because a view can draw several series on two scales. Output: up to
/// three values, each iteration with its value (`off scale, marked at the top: relative change at
/// $k = 2$: $+5.29$; $k = 3$: $+1.91$`); more values give their count, the first and last
/// iteration, and the largest value (the smallest below the axis). A label at each arrow stacks
/// illegibly at adjacent iterations, and a long label does not fit at one column; the caption
/// wraps at any width.
pub(crate) fn off_scale_note(
    values: &[(usize, f64)],
    sign: &str,
    below: bool,
    quantity: &str,
) -> String {
    let edge = if below { "bottom" } else { "top" };
    if values.len() <= 3 {
        let parts: Vec<String> = values
            .iter()
            .map(|(k, v)| format!("$k = {k}$: ${sign}{}$", math_number(*v)))
            .collect();
        return format!(
            "off scale, marked at the {edge}: {quantity} at {}",
            parts.join("; ")
        );
    }
    // The value farthest beyond the edge.
    let (extreme_k, extreme) = values.iter().copied().fold(values[0], |best, item| {
        if (item.1 < best.1) == below && item.1 != best.1 {
            item
        } else {
            best
        }
    });
    format!(
        "off scale, marked at the {edge}: {quantity} at {} iterations, $k = {}$ to ${}$; {} ${sign}{}$ at $k = {extreme_k}$",
        values.len(),
        values[0].0,
        values[values.len() - 1].0,
        if below { "smallest" } else { "largest" },
        math_number(extreme)
    )
}

/// Return one-based iterations (ascending, at least one) as short math text: `$k = 1$ to $6$`
/// for consecutive iterations, `$k = 2, 5$` for up to three others, and `7 iterations` for more.
fn iteration_span(steps: &[usize]) -> String {
    let (first, last) = (steps[0], steps[steps.len() - 1]);
    if steps.len() > 1 && last - first == steps.len() - 1 {
        return format!("$k = {first}$ to ${last}$");
    }
    if steps.len() <= 3 {
        let parts: Vec<String> = steps.iter().map(usize::to_string).collect();
        return format!("$k = {}$", parts.join(", "));
    }
    format!("{} iterations", steps.len())
}

/// Most off-scale values that get one arrow each; more get one bracket with one arrow.
const MAX_OFF_SCALE_ARROWS: usize = 5;

/// Return the marks of values above the top edge (below the bottom edge when `below`) at the
/// horizontal positions `xs` (ascending, such as one-based iterations): an arrow per value, or,
/// for more than [`MAX_OFF_SCALE_ARROWS`] values, one bracket over their positions with one
/// arrow, so the heads of adjacent arrows do not merge.
fn off_scale_marks(xs: &[f64], color: [u8; 3], below: bool) -> Vec<Mark> {
    match (xs.first(), xs.last()) {
        (Some(&first), Some(&last)) if xs.len() > MAX_OFF_SCALE_ARROWS => {
            let x = [first, last];
            vec![if below {
                Mark::BracketBelow { x, color }
            } else {
                Mark::Bracket { x, color }
            }]
        }
        _ => xs
            .iter()
            .map(|&x| {
                if below {
                    Mark::ArrowBelow { x, color }
                } else {
                    Mark::Arrow { x, color }
                }
            })
            .collect(),
    }
}

/// Return the short-dashed connectors of a line whose values at the zero-based indices `off` lie
/// beyond an edge at the height `edge`: each in-range neighbor of an off-scale value joins the
/// edge at the horizontal position of that value, so the line visibly continues off the axes
/// instead of seeming to start or end there. `x` holds the horizontal positions of the points,
/// `drawn` the line without its off-scale values, and `width` the width of the line in pixels.
/// Dotted lines are references in these views, so the connectors are short dashes of 2.5 and 2
/// line widths, as in DesignOptPy.
fn off_scale_connectors(
    x: &[f64],
    off: &[usize],
    drawn: &[f64],
    edge: f64,
    color: [u8; 3],
    width: f64,
) -> Vec<Mark> {
    let mut marks = Vec::new();
    for &k in off {
        for neighbor in [k.checked_sub(1), Some(k + 1)].into_iter().flatten() {
            if neighbor < drawn.len() && drawn[neighbor].is_finite() && x[neighbor].is_finite() {
                marks.push(Mark::Line {
                    points: vec![[x[neighbor], drawn[neighbor]], [x[k], edge]],
                    stroke: Stroke::solid(color, width).dashed(&[2.5 * width, 2.0 * width]),
                });
            }
        }
    }
    marks
}

/// Return the caption note that names the iterations where a recorded series that a view draws
/// is not finite, or `None` when every value is finite.
///
/// Input: pairs of a series name and its values, one per iteration. Output: such as
/// `not drawn (not finite): box measure before trimming at k = 3, 7`; more than four iterations
/// give their count and the first and last iteration. A value that is unavailable by design (the
/// growth rate of a consolidation iteration) is not passed, so it is not reported.
pub(crate) fn missing_note(series: &[(&str, &[f64])]) -> Option<String> {
    let parts: Vec<String> = series
        .iter()
        .filter_map(|(name, values)| {
            let ks: Vec<usize> = values
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_finite())
                .map(|(index, _)| index + 1)
                .collect();
            let (&first, &last) = (ks.first()?, ks.last()?);
            Some(if ks.len() <= 4 {
                let list: Vec<String> = ks.iter().map(ToString::to_string).collect();
                format!("{name} at $k = {}$", list.join(", "))
            } else {
                format!(
                    "{name} at {} iterations from $k = {first}$ to ${last}$",
                    ks.len()
                )
            })
        })
        .collect();
    (!parts.is_empty()).then(|| format!("not drawn (not finite): {}", parts.join("; ")))
}

/// Return, for each iteration, NaN when any column of a matrix is not finite there, else 0, so
/// [`missing_note`] can name the iterations of a per-item series.
fn any_missing(matrix: &ndarray::Array2<f64>) -> Vec<f64> {
    matrix
        .rows()
        .into_iter()
        .map(|row| {
            if row.iter().all(|v| v.is_finite()) {
                0.0
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Ticks of a fraction axis from 0 to 1: "0", "0.5", "1", as the tick rule of the module
/// documentation of `frame` writes them.
fn fraction_ticks() -> TickSpec {
    TickSpec::Fixed(vec![
        (0.0, "0".into()),
        (0.5, "0.5".into()),
        (1.0, "1".into()),
    ])
}

/// Return whether `TotalMeasure` draws a logarithmic measure axis: every finite measure is
/// positive, and the measure after trimming spans more than two decades (a factor of 100). On a
/// linear axis, such a run lies on the floor after its largest box, so its convergence is hidden.
pub(crate) fn measure_log_scale(run: &Run<'_>) -> bool {
    let after: Vec<f64> = run
        .after
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let positive = run
        .before
        .iter()
        .chain(&run.after)
        .filter(|v| v.is_finite())
        .all(|v| *v > 0.0);
    match (
        finite_min(after.iter().copied()),
        finite_max(after.iter().copied()),
    ) {
        (Some(low), Some(high)) => after.len() > 1 && positive && high > 100.0 * low,
        _ => false,
    }
}

/// Most decades that the logarithmic `TotalMeasure` axis spans.
const MEASURE_DECADES: i32 = 8;

/// The logarithmic range of `TotalMeasure`.
pub(crate) struct LogRange {
    /// Lower and upper limit; the upper limit is a power of ten.
    pub(crate) limits: [f64; 2],
    /// Decade ticks from the upper limit down, every decade up to four decades, else the decades
    /// with even exponents, each written as a power of ten.
    pub(crate) ticks: Vec<(f64, String)>,
    /// Decades between two ticks: 1 or 2.
    pub(crate) stride: i32,
    /// The lower limit when values lie below it (they are marked off scale), else `None`.
    pub(crate) floor: Option<f64>,
}

/// Return the logarithmic range of `TotalMeasure` for positive finite `values` (at least one).
///
/// The upper limit is the power of ten at or above the largest value. Tick exponents are
/// multiples of the stride, so the axis counts decades from a round anchor, as the point views
/// do. The range spans at most [`MEASURE_DECADES`] decades: the first iterations
/// of a run in many dimensions can lie twenty decades below the later boxes, and a range that
/// holds them leaves the collapse and the convergence a thin strip. Values below the floor are
/// marked off scale. A smaller range ends 5 % of its decades below the smallest value.
pub(crate) fn measure_log_range(values: &[f64]) -> LogRange {
    let largest = finite_max(values.iter().copied()).unwrap_or(1.0);
    let smallest = finite_min(values.iter().copied()).unwrap_or(largest);
    // A peak just below a power of ten keeps a small gap to the top edge.
    let top = (largest.log10() + 0.02).ceil() as i32;
    let floor = scale_by_power_of_ten(1.0, top - MEASURE_DECADES);
    let (low, floor) = if smallest < floor {
        (floor, Some(floor))
    } else {
        let decades = f64::from(top) - smallest.log10();
        (smallest / 10f64.powf(0.05 * decades), None)
    };
    let span = f64::from(top) - low.log10();
    let stride = if span <= 4.0 + 1e-9 { 1 } else { 2 };
    let ticks = (0..=MEASURE_DECADES)
        .map(|step| top - step)
        .filter(|k| k.rem_euclid(stride) == 0)
        .map(|k| (scale_by_power_of_ten(1.0, k), k))
        .filter(|(value, _)| *value >= low * (1.0 - 1e-9))
        .map(|(value, k)| (value, format!("10^{k}")))
        .collect();
    LogRange {
        limits: [low, scale_by_power_of_ten(1.0, top)],
        ticks,
        stride,
        floor,
    }
}

/// Return the decade ticks of a logarithmic axis from `low` to `high` (positive, ordered) whose
/// exponents are multiples of `stride`, each written as a power of ten. A right axis that scales
/// a [`LogRange`] uses the stride of that range, so both axes read the same.
pub(crate) fn decade_ticks(low: f64, high: f64, stride: i32) -> Vec<(f64, String)> {
    let first = low.log10().floor() as i32;
    let last = high.log10().ceil() as i32;
    (first..=last)
        .filter(|k| k.rem_euclid(stride.max(1)) == 0)
        .map(|k| (scale_by_power_of_ten(1.0, k), k))
        .filter(|(value, _)| *value >= low * (1.0 - 1e-9) && *value <= high * (1.0 + 1e-9))
        .map(|(value, k)| (value, format!("10^{k}")))
        .collect()
}

/// Return the power of ten that a linear axis from 0 to `top` moves into its label, or `None`
/// when its tick labels read plainly (`0.001 <= top < 10 000`).
fn axis_power(top: f64) -> Option<i32> {
    (top.is_finite() && top > 0.0 && !(1e-3..1e4).contains(&top))
        .then(|| top.log10().floor() as i32)
}

/// View 1, `TotalMeasure`: the measure before and after trimming, the band of the decrease by
/// each trim (not the removed volume when a box run weights its measures), the
/// normalized right axis, the reference line, the measure cap with off-scale marks (or a
/// logarithmic axis, see [`measure_log_scale`]), the final value, and the cost axis.
fn total_measure(run: &Run<'_>, reference: Option<f64>, reference_label: &str) -> FigureSpec {
    let mut figure = figure(run.width, run.text);
    let log = measure_log_scale(run);
    let cap = if log {
        None
    } else {
        measure_cap(run, reference)
    };
    let label = format!("{} measure $V$", run.region);
    // The returned measure has its own mark, so the axis holds it as well.
    let returned = run.history.final_measure.filter(|v| v.is_finite());
    let log_range = log.then(|| {
        let values: Vec<f64> = run
            .before
            .iter()
            .chain(&run.after)
            .copied()
            .chain(reference)
            .chain(returned)
            .collect();
        measure_log_range(&values)
    });
    // Values below the floor of a logarithmic axis leave their lines; marks on the bottom edge
    // and a caption note give them.
    let floor = log_range.as_ref().and_then(|range| range.floor);
    let below_floor = |values: &[f64]| -> Vec<f64> {
        values
            .iter()
            .map(|v| match floor {
                Some(f) if *v < f => f64::NAN,
                _ => *v,
            })
            .collect()
    };
    let (before, after) = (below_floor(&run.before), below_floor(&run.after));
    let y = if let Some(range) = &log_range {
        AxisSpec::log(range.limits[0], range.limits[1], &label)
            .with_ticks(TickSpec::Fixed(range.ticks.clone()))
    } else {
        let mut top = top_from(run.before.iter().chain(&run.after).copied());
        if let Some(r) = reference {
            top = top.max(1.08 * r);
        }
        if let Some(cap) = cap {
            top = cap;
        }
        if let Some(r) = returned {
            top = top.max(1.05 * r);
        }
        AxisSpec::linear(0.0, top, &label)
    };
    let (low, top) = (y.low, y.high);
    let mut panel = Panel::new(run.iteration_axis(true), y);
    panel.marks.extend(run.shading());
    for polygon in band_where_above(&run.steps, &after, &before) {
        panel.marks.push(Mark::Polygon {
            points: polygon,
            fill: Fill::plain(BLUE, 0.22),
        });
    }
    if let Some(r) = reference {
        panel.marks.push(Mark::HLine {
            y: r,
            x: [Pos::Frac(0.0), Pos::Frac(1.0)],
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.3).dashed(&DOTTED),
        });
    }
    let before_stroke = if run.dense {
        Stroke::solid(BLUE, run.line_width(0.8))
            .dashed(&[6.0, 2.0])
            .faded(0.7)
    } else {
        Stroke::solid(BLUE, run.line_width(1.4)).dashed(&DASHED)
    };
    panel.marks.push(Mark::Line {
        points: run.points(&before),
        stroke: before_stroke.clone(),
    });
    let after_width = run.line_width(if run.dense { 1.1 } else { 1.8 });
    panel.marks.push(Mark::Line {
        points: run.points(&after),
        stroke: Stroke::solid(BLUE, after_width),
    });
    if !run.dense {
        panel.marks.push(Mark::Glyphs {
            points: run.points(&before),
            shape: MarkerShape::Circle,
            radius: run.marker_radius(MARKER),
            paint: open(BLUE),
        });
        panel.marks.push(Mark::Glyphs {
            points: run.points(&after),
            shape: MarkerShape::Circle,
            radius: run.marker_radius(MARKER),
            paint: filled(BLUE),
        });
    }
    let dark_blue = darker_color(BLUE, 0.7);
    let mut off_scale = None;
    if let Some(cap) = cap {
        let above: Vec<(usize, f64)> = run
            .steps
            .iter()
            .zip(&run.before)
            .filter(|(_, value)| value.is_finite() && **value > cap)
            .map(|(k, value)| (*k as usize, *value))
            .collect();
        let ks: Vec<f64> = above.iter().map(|(k, _)| *k as f64).collect();
        panel.marks.extend(off_scale_marks(&ks, BLUE, false));
        if !above.is_empty() {
            off_scale = Some(off_scale_note(&above, "", false, "$V$ before trimming"));
        }
    }
    if let Some(floor) = floor {
        // The measure after trimming below the floor: marks on the bottom edge, and dotted
        // connectors from there to the first in-range values.
        let off: Vec<usize> = (0..run.n)
            .filter(|&k| run.after[k].is_finite() && run.after[k] < floor)
            .collect();
        let ks: Vec<f64> = off.iter().map(|&k| run.steps[k]).collect();
        panel.marks.extend(off_scale_marks(&ks, BLUE, true));
        panel.marks.extend(off_scale_connectors(
            &run.steps,
            &off,
            &after,
            floor,
            BLUE,
            after_width,
        ));
        let below: Vec<(usize, f64)> = off.iter().map(|&k| (k + 1, run.after[k])).collect();
        if !below.is_empty() {
            off_scale = Some(off_scale_note(&below, "", true, "$V$ after trimming"));
        }
    }
    if let Some(scale) = run.scale {
        let normalized = "normalized measure $V/V_{ds}$";
        panel.right = Some(if let Some(range) = &log_range {
            AxisSpec::log(low * scale, top * scale, normalized).with_ticks(TickSpec::Fixed(
                decade_ticks(low * scale, top * scale, range.stride),
            ))
        } else if let Some(power) = axis_power(top * scale) {
            // A power of ten in every tick label crowds the margin; the label names it once.
            AxisSpec::linear(
                0.0,
                top * scale / 10f64.powi(power),
                &format!("{normalized} (×10^{power})"),
            )
        } else {
            AxisSpec::linear(0.0, top * scale, normalized)
        });
    }
    // The last iteration has a ring, and a returned measure that differs from it (after the final
    // leanness, or without the useful-fraction weight) has a diamond: each mark has a legend key.
    let last = run.after[run.n - 1];
    let mut final_keys = Vec::new();
    // Only equal values are written once; unequal values take the digits that tell them apart.
    let returned_differs = last.is_finite() && returned.is_some_and(|r| r != last);
    if last.is_finite() {
        let differs = returned_differs;
        let final_value = if differs {
            returned.unwrap_or(last)
        } else {
            last
        };
        let (mut lines, ring_text) = match returned {
            Some(r) if differs => {
                let (last_text, returned_text) = distinct_math_numbers(last, r);
                (
                    vec![
                        format!("last iteration $V = {last_text}$"),
                        format!("returned $V = {returned_text}$"),
                    ],
                    "last iteration",
                )
            }
            Some(_) => (
                vec![format!(
                    "returned $V = {}$ (= last iteration)",
                    math_number(last)
                )],
                "last iteration = returned",
            ),
            None => (
                vec![format!("last iteration $V = {}$", math_number(last))],
                "last iteration",
            ),
        };
        if let Some(scale) = run.scale {
            let line = lines.last_mut().expect("one line exists");
            line.push_str(&format!(
                " ($V/V_{{ds}} = {}$)",
                math_number(final_value * scale)
            ));
        }
        panel.title_right = lines;
        panel.title_right_color = dark_blue;
        // Annotation text, not a title: the general text size, as in DesignOptPy.
        panel.title_right_size = Some(run.text.text);
        panel.marks.push(Mark::Ring {
            point: [run.n as f64, last],
            radius: RING_RADIUS,
            color: dark_blue,
        });
        final_keys.push(Key::Glyph {
            text: ring_text.into(),
            shape: MarkerShape::Circle,
            paint: open(dark_blue),
            radius: RING_RADIUS,
        });
        if differs {
            let radius = run.marker_radius(RETURNED_MARKER);
            panel.marks.push(Mark::Glyphs {
                points: vec![[run.n as f64, final_value]],
                shape: MarkerShape::Diamond,
                radius,
                paint: filled(dark_blue),
            });
            final_keys.push(Key::Glyph {
                text: "returned box".into(),
                shape: MarkerShape::Diamond,
                paint: filled(dark_blue),
                radius,
            });
        }
    }
    panel.top = run.cost_axis();
    figure.legend.push(Key::Line {
        casing: None,
        text: "before trimming".into(),
        stroke: before_stroke,
        glyph: (!run.dense).then_some((MarkerShape::Circle, open(BLUE), run.marker_radius(MARKER))),
    });
    figure.legend.push(Key::Line {
        casing: None,
        text: "after trimming".into(),
        stroke: Stroke::solid(BLUE, run.line_width(1.8)),
        glyph: (!run.dense).then_some((
            MarkerShape::Circle,
            filled(BLUE),
            run.marker_radius(MARKER),
        )),
    });
    // The marks of the last iteration and the returned box follow the series, as in DesignOptPy.
    figure.legend.extend(final_keys);
    // A box run weights V by a sampled useful fraction, so the band is the decrease in V by each
    // trim, not the removed volume.
    figure.legend.push(Key::Patch {
        text: "decrease in $V$ by trimming".into(),
        fill: Fill::plain(BLUE, 0.22),
    });
    if let Some(r) = reference {
        figure.legend.push(Key::Line {
            casing: None,
            text: format!("{reference_label}, $V = {}$", math_number(r)),
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.3).dashed(&DOTTED),
            glyph: None,
        });
    }
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    // The notes first say what V means, then define the symbols and count the values off the axis.
    // A box run gives the configured measure the useful fraction of the sample, so V can rise in a
    // trim. Component measures have no such weight.
    if run.history.kind == SsoRunKind::Box && run.history.is_using_requirement_spaces {
        figure.notes.push(
            "iteration $V$: weighted by the sampled useful fraction, so trimming can raise it"
                .into(),
        );
    }
    if returned_differs {
        figure.notes.push(match run.history.kind {
            SsoRunKind::Box => "returned $V$: unweighted measure of the returned box".into(),
            SsoRunKind::Component => "returned $V$: product of the returned region measures".into(),
        });
    }
    if returned.is_none() {
        figure.notes.push("returned $V$: not recorded".into());
    }
    if run.scale.is_some() {
        figure
            .notes
            .push("$V_{ds}$: measure of the design space".into());
    }
    figure.notes.extend(off_scale);
    let before_name = format!("{} measure before trimming", run.region);
    let after_name = format!("{} measure after trimming", run.region);
    figure.notes.extend(missing_note(&[
        (&before_name, &run.before),
        (&after_name, &run.after),
    ]));
    count_into(&mut figure, &run.before);
    count_into(&mut figure, &run.after);
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    figure
}

/// The item series of view 2: before and after matrices, labels, and the normalization flag.
struct ItemSeries<'a> {
    before: Option<&'a ndarray::Array2<f64>>,
    after: Option<&'a ndarray::Array2<f64>>,
    label: &'static str,
    normalized: bool,
    item_name: fn(usize) -> String,
}

/// View 2, `IntervalSizeNormalized` (box) or `ComponentMeasures` (component): one line per
/// variable or component, dashed before and solid after trimming. `None` when no item series is
/// recorded.
fn item_view(run: &Run<'_>) -> Option<FigureSpec> {
    let h = run.history;
    let series = match h.kind {
        SsoRunKind::Box => ItemSeries {
            before: h.normalized_interval_size_before_trim.as_ref(),
            after: h.normalized_interval_size_after_trim.as_ref(),
            label: "normalized interval width $w_j/w_{j,ds}$",
            normalized: true,
            item_name: |j| format!("$x_{{{}}}$", j + 1),
        },
        SsoRunKind::Component => {
            let normalized = h.normalized_component_measure_before_trim.is_some()
                || h.normalized_component_measure_after_trim.is_some();
            if normalized {
                ItemSeries {
                    before: h.normalized_component_measure_before_trim.as_ref(),
                    after: h.normalized_component_measure_after_trim.as_ref(),
                    label: "normalized component measure $V_j/V_{j,ds}$",
                    normalized: true,
                    item_name: |j| format!("component {}", j + 1),
                }
            } else {
                ItemSeries {
                    before: h.component_measure_before_trim.as_ref(),
                    after: h.component_measure_after_trim.as_ref(),
                    label: "component measure $V_j$",
                    normalized: false,
                    item_name: |j| format!("component {}", j + 1),
                }
            }
        }
    };
    let present: Vec<&ndarray::Array2<f64>> = [series.before, series.after]
        .into_iter()
        .flatten()
        .collect();
    if present.is_empty() {
        return None;
    }
    let mut figure = figure(run.width, run.text);
    let items = present.iter().map(|m| m.ncols()).max().unwrap_or(0);
    let column = |matrix: Option<&ndarray::Array2<f64>>, j: usize| -> Option<Vec<f64>> {
        matrix
            .filter(|m| j < m.ncols())
            .map(|m| finite_or_nan(&m.column(j).to_vec()))
    };
    let largest = finite_max(present.iter().flat_map(|m| m.iter().copied())).unwrap_or(0.0);
    // The axis fits the data: its top is the nice tick at or above the largest value, so narrow
    // intervals do not lie in the lowest part of a fixed range. A largest value on that tick gets
    // a little room above it for its marker: the axis then ends at 1.05 times the largest value,
    // between ticks, so no empty tick interval compresses the lines. A fraction near 1 keeps the
    // whole range of the design space.
    // The ticks of a fitted top are its four-interval steps at every figure width, as in
    // DesignOptPy (0.1 steps on [0, 0.42]).
    let (top, ticks) = if largest > 0.0 {
        let fitted = nice_top(largest);
        if series.normalized && fitted > 1.0 {
            (1.05 * largest.max(1.0), TickSpec::Auto)
        } else {
            (
                fitted.max(1.05 * largest),
                crate::sso_comparison::nice_ticks(0.0, fitted, 4),
            )
        }
    } else {
        (1.0, TickSpec::Auto)
    };
    // Many items split into stacked panels of a few items each, so a reader can follow each
    // line; the panels share the iteration and width scales.
    let groups = item_groups(items);
    let split = groups.len() > 1;
    // Whether a nested marker is drawn, so the caption explains it.
    let mut nested_any = false;
    // The scales of the nested-marker rule (see `push_nested_glyphs`), per panel: pixels per
    // iteration and data height in pixels. They come from a layout of the view
    // (`run.data_areas`); the first build estimates them from the figure width without the room
    // of the line-end names.
    let names_room = (0..items)
        .map(|j| text_width(&(series.item_name)(j), run.text.text))
        .fold(0.0, f64::max);
    let span = run.x_range[1] - run.x_range[0];
    let height = if split {
        SPLIT_PANEL_HEIGHT * run.height_scale
    } else {
        run.axes_height()
    };
    for (g, group) in groups.iter().enumerate() {
        let [pitch, data_height] = run.data_areas.get(g).map_or(
            [(run.width - 110.0 - names_room) / span, height],
            |[width, height]| [width / span, *height],
        );
        let last_panel = g + 1 == groups.len();
        // Stacked panels share one label at the middle of the stack: on the middle panel of an
        // odd stack, else on the gap between the two middle panels.
        let label_panel = (groups.len() - 1) / 2;
        let mut panel = Panel::new(
            run.iteration_axis(last_panel),
            AxisSpec::linear(
                0.0,
                top,
                if !split || g == label_panel {
                    series.label
                } else {
                    // Every panel keeps the room of the shared label, so the axes align.
                    " "
                },
            )
            .with_ticks(ticks.clone()),
        );
        if split && g == label_panel && groups.len().is_multiple_of(2) {
            panel.label_center = LabelCenter::GapBelow;
        }
        panel.marks.extend(run.shading());
        let mut ends: Vec<(f64, usize, f64)> = Vec::new();
        let mut keys: Vec<Key> = Vec::new();
        // The lines and markers after trimming lie above every line and marker before trimming,
        // as in DesignOptPy; between them lie the open markers drawn on top of a later item.
        let mut filled_layer: Vec<Mark> = Vec::new();
        let mut open_on_top: Vec<Mark> = Vec::new();
        let mut filled_on_top: Vec<Mark> = Vec::new();
        // Every drawn marker of the panel, for the space around enlarged markers.
        let mut panel_markers: Vec<MarkerRow> = Vec::new();
        if !run.dense {
            for j in group.clone() {
                let position = j - group.start;
                let shape = ITEM_MARKERS[position % ITEM_MARKERS.len()];
                for (after, matrix, radius, paint) in [
                    (
                        false,
                        series.before,
                        MARKER * 1.4,
                        open(item_color(position)),
                    ),
                    (true, series.after, MARKER, filled(item_color(position))),
                ] {
                    if let Some(values) = column(matrix, j) {
                        let outer = glyph_reach(shape, run.marker_radius(radius), 0.0)
                            + 0.5 * glyph_edge_width(&paint);
                        panel_markers.push(MarkerRow {
                            item: j,
                            after,
                            points: run.points(&values),
                            outer: values
                                .iter()
                                .map(|value| if value.is_finite() { outer } else { 0.0 })
                                .collect(),
                        });
                    }
                }
            }
        }
        for j in group.clone() {
            // Colors and markers follow the position in the panel: within a panel of up to four
            // items, every item has its own color and marker.
            let position = j - group.start;
            let color = item_color(position);
            let shape = ITEM_MARKERS[position % ITEM_MARKERS.len()];
            let light = is_light_color(color);
            let edge = if light {
                darker_color(color, 0.7)
            } else {
                color
            };
            let before = column(series.before, j);
            let after = column(series.after, j);
            if let Some(values) = &before {
                // Over many iterations the line before trimming is thin and light: the solid
                // line after trimming carries the item.
                let stroke = if run.dense {
                    Stroke::solid(edge, run.line_width(0.7))
                        .dashed(&DASHED)
                        .faded(0.45)
                } else if light {
                    // A light item keeps its own hue: a dark casing under a core in the exact
                    // item color, both with the same dashes, as the line after trimming.
                    let width = run.line_width(1.4);
                    panel.marks.push(Mark::Line {
                        points: run.points(values),
                        stroke: Stroke::solid(edge, width + run.line_width(0.5)).dashed(&DASHED),
                    });
                    Stroke::exact(color, width).dashed(&DASHED)
                } else {
                    Stroke::solid(edge, run.line_width(1.4)).dashed(&DASHED)
                };
                panel.marks.push(Mark::Line {
                    points: run.points(values),
                    stroke,
                });
                if !run.dense {
                    // A larger open marker than the filled one after trimming: where the two
                    // values coincide, the open marker stays a ring around the filled one.
                    let (nested, on_top) = push_nested_glyphs(
                        &mut panel.marks,
                        &mut panel_markers,
                        &(j + 1..group.end)
                            .filter_map(|k| {
                                let shape = ITEM_MARKERS[(k - group.start) % ITEM_MARKERS.len()];
                                let paint = open(item_color(k - group.start));
                                column(series.before, k).map(|values| (values, shape, paint))
                            })
                            .collect::<Vec<_>>(),
                        NestRule {
                            pixels_per_unit: data_height / top,
                            limit: 0.2,
                            pitch,
                            own: (j, false),
                            own_other: after.as_deref(),
                        },
                        shape,
                        run.marker_radius(MARKER * 1.4),
                        open(color),
                    );
                    nested_any |= nested;
                    open_on_top.extend(on_top);
                }
                count_into(&mut figure, values);
            }
            if let Some(values) = &after {
                let width = run.line_width(if run.dense { 1.0 } else { 1.8 });
                if light {
                    // A darker line 0.4 (long runs) or 0.5 pixels wider lies under a light line,
                    // so a dark edge outlines it on white and on the shading (as in DesignOptPy).
                    filled_layer.push(Mark::Line {
                        points: run.points(values),
                        stroke: Stroke::solid(
                            edge,
                            width + run.line_width(if run.dense { 0.4 } else { 0.5 }),
                        ),
                    });
                }
                // The core of a cased light line keeps the exact item color.
                filled_layer.push(Mark::Line {
                    points: run.points(values),
                    stroke: if light {
                        Stroke::exact(color, width)
                    } else {
                        Stroke::solid(color, width)
                    },
                });
                let points = run.points(values);
                if run.dense {
                    // About five markers per line, staggered between the items of the panel.
                    let spacing = (run.n / 5).max(1);
                    let offset = position * spacing / group.len().max(1);
                    filled_layer.push(Mark::Glyphs {
                        points: points.into_iter().skip(offset).step_by(spacing).collect(),
                        shape,
                        radius: run.marker_radius(MARKER * 0.8),
                        paint: filled(color),
                    });
                } else {
                    let (nested, on_top) = push_nested_glyphs(
                        &mut filled_layer,
                        &mut panel_markers,
                        &(j + 1..group.end)
                            .filter_map(|k| {
                                let shape = ITEM_MARKERS[(k - group.start) % ITEM_MARKERS.len()];
                                let paint = filled(item_color(k - group.start));
                                column(series.after, k).map(|values| (values, shape, paint))
                            })
                            .collect::<Vec<_>>(),
                        NestRule {
                            pixels_per_unit: data_height / top,
                            limit: 0.3,
                            pitch,
                            own: (j, true),
                            own_other: before.as_deref(),
                        },
                        shape,
                        run.marker_radius(MARKER),
                        filled(color),
                    );
                    nested_any |= nested;
                    filled_on_top.extend(on_top);
                }
                count_into(&mut figure, values);
            }
            // Direct label at the last recorded value: the after line first, else the before
            // line.
            for values in [&after, &before].into_iter().flatten() {
                if let Some(index) = values.iter().rposition(|v| v.is_finite()) {
                    ends.push((values[index], j, (index + 1) as f64));
                    break;
                }
            }
            let key_stroke = if after.is_some() {
                // The key shows the core color of the line, which a light item draws exactly.
                Stroke {
                    exact: light,
                    ..Stroke::solid(color, run.line_width(1.8))
                }
            } else {
                Stroke::solid(edge, run.line_width(1.4)).dashed(&DASHED)
            };
            keys.push(Key::Line {
                // A light line after trimming lies on a darker casing; its key shows the casing too.
                casing: (light && after.is_some())
                    .then(|| Stroke::solid(edge, run.line_width(1.8) + run.line_width(0.5))),
                text: (series.item_name)(j),
                stroke: key_stroke,
                glyph: Some((
                    shape,
                    if after.is_some() {
                        filled(color)
                    } else {
                        open(color)
                    },
                    run.marker_radius(if run.dense { MARKER * 0.8 } else { MARKER }),
                )),
            });
        }
        panel.marks.extend(open_on_top);
        panel.marks.extend(filled_layer);
        panel.marks.extend(filled_on_top);
        if split {
            // The key of the panel stands beside it, in place of line-end names.
            let [room, need] = crate::sso_frame::side_key_size(&keys, run.text);
            panel.right_room = room;
            panel.min_height = need;
            panel.side_key = keys;
        } else {
            figure.legend.extend(keys);
            name_line_ends(run, &mut panel, &mut ends, top, height, series.item_name);
        }
        figure.rows.push(PanelRow {
            gap: if g == 0 { 0.0 } else { 10.0 },
            ..PanelRow::single(height, panel)
        });
    }
    // With markers drawn, the texts name the open and filled markers, which tell the states apart
    // where the lines coincide; the keys have no marker, because marker shapes identify the
    // series.
    if series.before.is_some() {
        figure.legend.push(Key::Line {
            casing: None,
            text: if run.dense {
                "before trimming"
            } else {
                "before trimming (open markers)"
            }
            .into(),
            stroke: Stroke::solid(
                NEUTRAL_COLOR,
                run.line_width(if run.dense { 0.7 } else { 1.4 }),
            )
            .dashed(&DASHED)
            .faded(if run.dense { 0.45 } else { 1.0 }),
            glyph: None,
        });
    }
    if series.after.is_some() {
        figure.legend.push(Key::Line {
            casing: None,
            text: if run.dense {
                "after trimming"
            } else {
                "after trimming (filled markers)"
            }
            .into(),
            stroke: Stroke::solid(
                NEUTRAL_COLOR,
                run.line_width(if run.dense { 1.0 } else { 1.8 }),
            ),
            glyph: None,
        });
    }
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    let (before_name, after_name) = match h.kind {
        SsoRunKind::Box => (
            "interval width before trimming",
            "interval width after trimming",
        ),
        SsoRunKind::Component => (
            "component measure before trimming",
            "component measure after trimming",
        ),
    };
    let missing: Vec<(&str, Vec<f64>)> = [(before_name, series.before), (after_name, series.after)]
        .into_iter()
        .filter_map(|(name, matrix)| matrix.map(|m| (name, any_missing(m))))
        .collect();
    let missing: Vec<(&str, &[f64])> = missing.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    if nested_any {
        figure.notes.push(format!(
            "enlarged marker: two {} at about the same value",
            match h.kind {
                SsoRunKind::Box => "variables",
                SsoRunKind::Component => "components",
            }
        ));
    }
    figure.notes.extend(missing_note(&missing));
    Some(figure)
}

/// The drawn markers of one item in one state.
struct MarkerRow {
    /// Index of the item.
    item: usize,
    /// Whether the markers show the state after trimming (filled markers).
    after: bool,
    /// Marker centers: iteration and value.
    points: Vec<[f64; 2]>,
    /// Pixels from each center to the farthest outline point, with half the edge width. Zero
    /// where no marker is drawn; an enlarged marker updates its entry.
    outer: Vec<f64>,
}

/// When a marker of an item is enlarged: the inputs of [`push_nested_glyphs`] besides the marker.
struct NestRule<'a> {
    /// Pixels per value unit of the vertical axis.
    pixels_per_unit: f64,
    /// Largest center gap of a hidden marker, in sizes (diameters) of the later marker: 0.2 for
    /// open markers, whose larger ring shows its arcs early, and 0.3 for filled markers, whose
    /// visible cap does not read as their shape.
    limit: f64,
    /// Pixels per iteration of the horizontal axis.
    pitch: f64,
    /// The item and whether its markers show the state after trimming.
    own: (usize, bool),
    /// The values of the markers of the same item in the other state.
    own_other: Option<&'a [f64]>,
}

/// Push the markers of one item in one state (`rule.own`, a row of `panel_markers`); return whether a marker is enlarged, and the markers to draw on top of the
/// later items.
///
/// Coincident markers: the marker of a later item hides the marker of this item at about the
/// same value, as at the first iteration, where every component starts at one measure. This
/// marker is then drawn larger, around the later one (nested markers), in place of its normal
/// marker, so both items stay visible. Where an enlarged marker does not fit, the marker is drawn
/// on top of the later one at its normal size (the returned mark, which the caller draws above the
/// later items). Both centers stay at the recorded value. `later` holds the values, shapes, and
/// paints of the later items of the panel in the same state, and `radius` is the marker radius of
/// every item in this state.
///
/// A marker is hidden where a later center lies within `rule.limit` sizes. The enlarged marker
/// contains every later marker up to that gap, with a clear gap of 1 pixel inside its edge. It does
/// not fit where its outline comes within 1 pixel of the outline of a marker of the previous or
/// next iteration in `panel_markers`, enlarged or not, so runs of close values form no chain of
/// rings. Where the marker of
/// this item in the other state (`rule.own_other`) lies within 0.3 sizes, the point is already a
/// stack: the open marker rings the filled one and names the item. The markers there stay as
/// they are, because a further ring or a marker on top would only add weight.
fn push_nested_glyphs(
    marks: &mut Vec<Mark>,
    panel_markers: &mut [MarkerRow],
    later: &[(Vec<f64>, MarkerShape, GlyphPaint)],
    rule: NestRule<'_>,
    shape: MarkerShape,
    radius: f64,
    paint: GlyphPaint,
) -> (bool, Option<Mark>) {
    let own = panel_markers
        .iter()
        .position(|row| (row.item, row.after) == rule.own)
        .expect("the panel markers hold every drawn item and state");
    let points = panel_markers[own].points.clone();
    let size = 2.0 * radius;
    let reach = later
        .iter()
        .map(|(_, later_shape, later_paint)| {
            glyph_reach(*later_shape, radius, rule.limit * size)
                + 0.5 * glyph_edge_width(later_paint)
        })
        .fold(0.0, f64::max);
    let enlarged = (reach + 0.5 * glyph_edge_width(&paint) + 1.0) / glyph_inradius(shape);
    let enlarged_outer = glyph_reach(shape, enlarged, 0.0) + 0.5 * glyph_edge_width(&paint);
    let mut hidden = vec![false; points.len()];
    for (values, ..) in later {
        for (flag, (point, value)) in hidden.iter_mut().zip(points.iter().zip(values)) {
            let gap = (value - point[1]).abs() * rule.pixels_per_unit;
            *flag |= gap.is_finite() && gap < rule.limit * size;
        }
    }
    if let Some(values) = rule.own_other {
        for ((flag, point), value) in hidden.iter_mut().zip(&points).zip(values) {
            if (value - point[1]).abs() * rule.pixels_per_unit < 0.3 * size {
                *flag = false;
            }
        }
    }
    let mut nested = vec![false; points.len()];
    for k in 0..points.len() {
        if !hidden[k] {
            continue;
        }
        let fits = [k.wrapping_sub(1), k + 1].into_iter().all(|j| {
            panel_markers.iter().all(|row| {
                let Some((neighbor, outer)) = row.points.get(j).zip(row.outer.get(j)) else {
                    return true;
                };
                let run = (neighbor[0] - points[k][0]) * rule.pitch;
                let rise = (neighbor[1] - points[k][1]) * rule.pixels_per_unit;
                *outer == 0.0 || enlarged_outer + outer + 1.0 <= run.hypot(rise)
            })
        });
        if fits {
            nested[k] = true;
            panel_markers[own].outer[k] = enlarged_outer;
        }
    }
    let pick = |flags: &[bool], wanted: bool| -> Vec<[f64; 2]> {
        points
            .iter()
            .zip(flags)
            .filter(|(_, flag)| **flag == wanted)
            .map(|(point, _)| *point)
            .collect()
    };
    let inner = pick(&nested, true);
    let any_nested = !inner.is_empty();
    if any_nested {
        // White inside an open marker, the item color inside a filled one.
        marks.push(Mark::Glyphs {
            points: inner,
            shape,
            radius: enlarged,
            paint,
        });
    }
    marks.push(Mark::Glyphs {
        points: pick(&hidden, false),
        shape,
        radius,
        paint,
    });
    let on_top: Vec<bool> = hidden.iter().zip(&nested).map(|(h, n)| *h && !n).collect();
    let on_top = pick(&on_top, true);
    (
        any_nested,
        (!on_top.is_empty()).then_some(Mark::Glyphs {
            points: on_top,
            shape,
            radius,
            paint,
        }),
    )
}

/// Return the edge width of a glyph paint in pixels, zero without an edge.
fn glyph_edge_width(paint: &GlyphPaint) -> f64 {
    paint.edge.map_or(0.0, |(_, width)| width)
}

/// Return the largest distance from a point to the outline of a glyph of radius `radius` whose
/// center lies `offset` away along the vertical axis, without the edge width.
///
/// The circle and the square are exact; other shapes use their circumradius, an upper bound. The
/// shape factors follow the glyph geometry of `frame.rs`.
fn glyph_reach(shape: MarkerShape, radius: f64, offset: f64) -> f64 {
    match shape {
        MarkerShape::Circle => radius + offset,
        MarkerShape::Dot => 0.5 * radius + offset,
        MarkerShape::Square => {
            let half = 0.886 * radius;
            half.hypot(half + offset)
        }
        MarkerShape::Diamond => 1.253 * radius + offset,
        MarkerShape::ThinDiamond => 1.618 * radius + offset,
        MarkerShape::TriangleUp
        | MarkerShape::TriangleDown
        | MarkerShape::TriangleLeft
        | MarkerShape::TriangleRight => 1.555 * radius + offset,
        MarkerShape::Pentagon => 1.150 * radius + offset,
        MarkerShape::Hexagon => 1.100 * radius + offset,
        _ => 1.253 * radius + offset,
    }
}

/// Return the radius of the largest circle about the center inside a glyph of radius 1.
///
/// The shape factors follow the glyph geometry of `frame.rs`.
fn glyph_inradius(shape: MarkerShape) -> f64 {
    match shape {
        MarkerShape::Circle => 1.0,
        MarkerShape::Dot => 0.5,
        MarkerShape::Square | MarkerShape::Diamond => 0.886,
        MarkerShape::ThinDiamond => 0.833,
        MarkerShape::TriangleUp
        | MarkerShape::TriangleDown
        | MarkerShape::TriangleLeft
        | MarkerShape::TriangleRight => 0.778,
        MarkerShape::Pentagon => 0.930,
        MarkerShape::Hexagon => 0.953,
        _ => 0.396,
    }
}

/// Most items in one panel of the item view: the item colors that stay apart by color alone, so no
/// color repeats in a panel and the dashed line keeps its meaning (before trimming).
const ITEMS_PER_PANEL: usize = ITEMS_PER_LINE_STYLE;
/// Most panels of a split item view. More items than these panels hold stay in one panel, where
/// only the highest and lowest lines are named.
const MAX_ITEM_PANELS: usize = 4;
/// Natural data height of one panel of a split item view at full width, in pixels: three rows
/// take the square frame, and four rows the square root of two portrait frame.
const SPLIT_PANEL_HEIGHT: f64 = 170.0;

/// Return the zero-based item ranges of the panels of the item view: one panel for up to
/// [`ITEMS_PER_PANEL`] items or for more than [`MAX_ITEM_PANELS`] such panels hold, otherwise
/// the fewest panels that hold [`ITEMS_PER_PANEL`] items each, with sizes as equal as possible
/// (15 items: three panels of 5 each).
fn item_groups(items: usize) -> Vec<std::ops::Range<usize>> {
    if items <= ITEMS_PER_PANEL || items > ITEMS_PER_PANEL * MAX_ITEM_PANELS {
        return std::iter::once(0..items).collect();
    }
    let count = items.div_ceil(ITEMS_PER_PANEL);
    let (base, extra) = (items / count, items % count);
    let mut start = 0;
    (0..count)
        .map(|g| {
            let size = base + usize::from(g < extra);
            let range = start..start + size;
            start += size;
            range
        })
        .collect()
}

/// Name the item lines of `panel` right of its axes, at their last recorded values `ends`
/// (`(value, item, iteration)`), spread at least one text line apart inside a data area of
/// `height` pixels over `[0, top]`.
fn name_line_ends(
    run: &Run<'_>,
    panel: &mut Panel,
    ends: &mut Vec<(f64, usize, f64)>,
    top: f64,
    height: f64,
    item_name: fn(usize) -> String,
) {
    // The series names at the line ends: the legend size, as in DesignOptPy, with the
    // baseline `dy` below the anchor, one font size of text above the baseline and a quarter
    // font size below it.
    let per_pixel = top / height;
    let (size, dy) = (run.text.legend, 4.5);
    ends.sort_by(|a, b| a.0.total_cmp(&b.0));
    let extent = [size - dy, dy + 0.25 * size];
    // When the names do not fit beside the axes one line apart, only the lines that end highest
    // and lowest are named; the legend names every item.
    if ends.len() > 2 && label_stack_height(ends.len(), 14.0, extent) > height {
        let last = ends.len() - 1;
        *ends = vec![ends[0], ends[last]];
    }
    let values: Vec<f64> = ends.iter().map(|(value, _, _)| *value).collect();
    let placed = spread_labels(&values, &panel.y, height, 14.0, extent);
    // A fitted frame grows the row until the stack fits (see `shape_frame`).
    panel.min_height = label_stack_height(placed.len(), 14.0, extent);
    let mut room: f64 = 0.0;
    for ((value, j, end), position) in ends.iter().zip(&placed) {
        let color = item_color(*j);
        let text_color = text_color(color);
        let name = item_name(*j);
        room = room.max(text_width(&crate::label_markup(&name, TextInterpreter::Tex), size) + 12.0);
        if (position - value).abs() / per_pixel > 2.0 || *end < run.n as f64 {
            panel.marks.push(Mark::Line {
                points: vec![[*end, *value], [run.x_range[1], *position]],
                stroke: Stroke::solid(text_color, 0.6),
            });
        }
        panel.marks.push(Mark::Text {
            x: Pos::Frac(1.0),
            y: Pos::Data(*position),
            dx: 5.0,
            dy,
            text: name,
            anchor: Anchor::Start,
            color: text_color,
            size,
            clip: false,
        });
    }
    panel.right_room = room;
}

/// Most variables that `IntervalBounds` draws.
const MAX_BOUND_PANELS: usize = 6;
/// Opacity of the band that trimming removed in `IntervalBounds`; the interval after trimming
/// has 0.3.
const TRIMMED_ALPHA: f64 = 0.16;

/// View 3, `IntervalBounds` (box only): one panel per variable with the normalized interval
/// after trimming as a band and the bounds before trimming as dashed lines. `None` without bounds
/// or variables.
fn interval_bounds(run: &Run<'_>) -> Option<FigureSpec> {
    let bounds = run.history.box_bounds.as_ref()?;
    let variables = bounds.lower_after.ncols();
    if variables == 0 {
        return None;
    }
    let shown = variables.min(MAX_BOUND_PANELS);
    let mut figure = figure(run.width, run.text);
    // About 1.4 inches per panel at full width, as in DesignOptPy, so the bounds of one
    // variable are not flattened; the figure takes the nearest shape that holds the panels.
    let height = 140.0 * run.height_scale;
    let mut missing = vec![0.0; run.n];
    for j in 0..shown {
        let color = item_color(j);
        let column = |m: &ndarray::Array2<f64>| finite_or_nan(&m.column(j).to_vec());
        let (lower_before, upper_before) =
            (column(&bounds.lower_before), column(&bounds.upper_before));
        let (lower_after, upper_after) = (column(&bounds.lower_after), column(&bounds.upper_after));
        let last_panel = j + 1 == shown;
        let mut panel = Panel::new(
            run.iteration_axis(last_panel),
            AxisSpec::linear(
                -0.04,
                1.04,
                if j == shown / 2 {
                    "normalized position"
                } else {
                    ""
                },
            )
            .with_ticks(fraction_ticks()),
        );
        if j != shown / 2 {
            // Every panel keeps the room of the shared label, so the axes align.
            panel.y.label = " ".into();
        }
        panel.marks.extend(run.shading());
        for polygon in band_where_above(&run.steps, &lower_after, &upper_after) {
            panel.marks.push(Mark::Polygon {
                points: polygon,
                fill: Fill::plain(color, 0.3),
            });
        }
        // The part that trimming removed, between the bounds before and after trimming, in a
        // lighter tint of the same color.
        for polygon in band_where_above(&run.steps, &upper_after, &upper_before)
            .into_iter()
            .chain(band_where_above(&run.steps, &lower_before, &lower_after))
        {
            panel.marks.push(Mark::Polygon {
                points: polygon,
                fill: Fill::plain(color, TRIMMED_ALPHA),
            });
        }
        let line_color = if is_light_color(color) {
            darker_color(color, 0.7)
        } else {
            color
        };
        for values in [&lower_after, &upper_after] {
            panel.marks.push(Mark::Line {
                points: run.points(values),
                stroke: Stroke::solid(line_color, run.line_width(1.4)),
            });
            if !run.dense {
                panel.marks.push(Mark::Glyphs {
                    points: run.points(values),
                    shape: MarkerShape::Circle,
                    radius: run.marker_radius(2.2),
                    // Solid in the line color for every variable, as in DesignOptPy.
                    paint: GlyphPaint {
                        fill: Some(line_color),
                        edge: None,
                        opacity: 1.0,
                    },
                });
            }
        }
        for values in [&lower_before, &upper_before] {
            panel.marks.push(Mark::Line {
                points: run.points(values),
                stroke: Stroke::solid(line_color, run.line_width(0.8)).dashed(&DASHED),
            });
        }
        for values in [&lower_before, &upper_before, &lower_after, &upper_after] {
            count_into(&mut figure, values);
            for (m, v) in missing.iter_mut().zip(values) {
                if !v.is_finite() {
                    *m = f64::NAN;
                }
            }
        }
        panel.title_left = format!("$x_{{{}}}$", j + 1);
        let (low, high) = (lower_after[run.n - 1], upper_after[run.n - 1]);
        if low.is_finite() && high.is_finite() {
            panel.title_right = vec![format!("last iteration [{low:.2}, {high:.2}]")];
            // A result value, not a note: in the text color, as in DesignOptPy.
            panel.title_right_color = VALUE_COLOR;
            panel.title_right_size = Some(run.text.text);
        }
        figure.rows.push(PanelRow {
            height,
            panels: vec![panel],
            weights: Vec::new(),
            gap: if j == 0 { 0.0 } else { 2.0 },
            heading: String::new(),
        });
    }
    // One key per mark, with one adjoining swatch per distinct item color.
    let colors = shown.min(ITEM_COLORS.len());
    figure.legend.push(Key::Swatches {
        text: "interval after trimming".into(),
        fills: (0..colors)
            .map(|j| Fill::plain(item_color(j), 0.3))
            .collect(),
    });
    figure.legend.push(Key::Swatches {
        text: "trimmed away".into(),
        fills: (0..colors)
            .map(|j| Fill::plain(item_color(j), TRIMMED_ALPHA))
            .collect(),
    });
    figure.legend.push(Key::Line {
        casing: None,
        text: "bounds before trimming".into(),
        stroke: Stroke::solid(NEUTRAL_COLOR, run.line_width(0.8)).dashed(&DASHED),
        glyph: None,
    });
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    figure
        .notes
        .push("0 = lower, 1 = upper design-space bound".into());
    if variables > shown {
        figure
            .notes
            .push(format!("first {shown} of {variables} variables"));
    }
    figure
        .notes
        .extend(missing_note(&[("interval bounds", &missing)]));
    Some(figure)
}

/// Return the first nice tick at or above `largest` for four bins with the steps 1, 2, 2.5, 5,
/// and 10 times a power of ten (the Matplotlib `MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])`
/// rule from zero).
pub(crate) fn nice_top(largest: f64) -> f64 {
    let raw = largest / 4.0;
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .iter()
        .map(|m| m * magnitude)
        .find(|s| *s >= raw * (1.0 - 1e-12))
        .unwrap_or(10.0 * magnitude);
    ((largest / step) - 1e-9).ceil() * step
}

/// View 4, `GrowthRate`: the growth rate above the sample purity, the purity target and its
/// binomial band, and the notes on the adaptation rule.
fn growth_rate(run: &Run<'_>, target: Option<f64>) -> FigureSpec {
    let mut figure = figure(run.width, run.text);
    let rate = &run.history.growth_rate;
    let top = match finite_max(rate.iter().copied()) {
        Some(largest) if largest > 0.0 => 1.06 * nice_top(largest),
        _ => 1.0,
    };
    let mut upper = Panel::new(
        run.iteration_axis(false),
        AxisSpec::linear(0.0, top, "growth rate $g$"),
    );
    upper.marks.extend(run.shading());
    upper.marks.push(Mark::Line {
        points: run.points(rate),
        stroke: Stroke::solid(BLUE, run.line_width(if run.dense { 1.1 } else { 1.8 })),
    });
    if !run.dense {
        upper.marks.push(Mark::Glyphs {
            points: run.points(rate),
            shape: MarkerShape::Circle,
            radius: run.marker_radius(MARKER),
            paint: filled(BLUE),
        });
    }
    let mut lower = Panel::new(
        run.iteration_axis(true),
        AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction_ticks()),
    );
    lower.marks.extend(run.shading());
    let mut reference_keys = Vec::new();
    // The target line is drawn above the purity line, so the comparison stays visible.
    let mut target_marks = Vec::new();
    if let (Some(t), Some(end)) = (target, run.exploration_end) {
        let right = run.consolidation_start.unwrap_or(run.x_range[1]);
        let evaluations = &run.history.evaluations;
        if evaluations[..end].iter().all(|&e| e > 0) {
            let sizes: Vec<usize> = evaluations[..end].to_vec();
            let mut band = Vec::new();
            let mut top_edge = Vec::new();
            for (k, &size) in sizes.iter().enumerate() {
                let spread = 2.0 * (t * (1.0 - t) / size as f64).sqrt();
                let x = (k + 1) as f64;
                band.push([x - 0.5, t - spread]);
                band.push([x + 0.5, t - spread]);
                top_edge.push([x - 0.5, t + spread]);
                top_edge.push([x + 0.5, t + spread]);
            }
            // Steps centered on each iteration, as `fill_between(step="mid")` draws them; the
            // outer half steps are cut at the first and last iteration.
            if let Some(first) = band.first_mut() {
                first[0] = 1.0;
            }
            if let Some(first) = top_edge.first_mut() {
                first[0] = 1.0;
            }
            if let Some(last) = band.last_mut() {
                last[0] = end as f64;
            }
            if let Some(last) = top_edge.last_mut() {
                last[0] = end as f64;
            }
            // Thin edges keep the band visible where the purity line crosses it.
            let edge = Stroke::solid(PURPLE, 0.6).faded(0.6);
            lower.marks.push(Mark::Line {
                points: band.clone(),
                stroke: edge.clone(),
            });
            lower.marks.push(Mark::Line {
                points: top_edge.clone(),
                stroke: edge,
            });
            band.extend(top_edge.into_iter().rev());
            lower.marks.push(Mark::Polygon {
                points: band,
                fill: Fill::plain(PURPLE, BAND_ALPHA),
            });
            let first = sizes[0];
            let size_text = if sizes.iter().all(|&s| s == first) {
                format!("n = {first}")
            } else {
                "n per iteration".into()
            };
            reference_keys.push(Key::Patch {
                text: format!("binomial $±2σ$ around the target, ${size_text}$"),
                fill: Fill::plain(PURPLE, BAND_ALPHA).edged(PURPLE, 0.6),
            });
        }
        target_marks.push(Mark::HLine {
            y: t,
            x: [Pos::Data(0.5), Pos::Data(right)],
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.5).dashed(&DOTTED),
        });
        reference_keys.insert(
            0,
            Key::Line {
                casing: None,
                text: format!("target purity {}", general(t)),
                stroke: Stroke::solid(NEUTRAL_COLOR, 1.5).dashed(&DOTTED),
                glyph: None,
            },
        );
    }
    lower.marks.push(Mark::Line {
        points: run.points(&run.purity),
        stroke: Stroke::solid(PURPLE, run.line_width(if run.dense { 1.1 } else { 1.8 })),
    });
    if !run.dense {
        lower.marks.push(Mark::Glyphs {
            points: run.points(&run.purity),
            shape: MarkerShape::Diamond,
            radius: run.marker_radius(2.6),
            paint: filled(PURPLE),
        });
    }
    lower.marks.extend(target_marks);
    figure.notes.push(match run.history.kind {
        SsoRunKind::Box => "$g$: outward face move / design-space width".into(),
        SsoRunKind::Component => "$g$: outward boundary move / design-space width".into(),
    });
    // The update after iteration k uses the purity of iteration k. Where a purity of 1 left g
    // unchanged, the notes say so; they state facts of this run, not a rule.
    let mut adaptation = String::from("purity at $k$ sets $g_{k+1}$");
    let mut kept_note = None;
    if run.n > 1 {
        let full: Vec<bool> = (1..run.n)
            .map(|k| rate[k].is_finite() && rate[k - 1].is_finite() && run.purity[k - 1] >= 1.0)
            .collect();
        let kept: Vec<bool> = (1..run.n)
            .map(|k| full[k - 1] && (rate[k] - rate[k - 1]).abs() <= 1e-9 * rate[k - 1].abs())
            .collect();
        if full.iter().any(|&f| f) && kept == full {
            adaptation.push_str("; purity 1 at $k$: $g_{k+1} = g_k$");
        } else if kept.iter().any(|&k| k) {
            let iterations: Vec<String> = kept
                .iter()
                .enumerate()
                .filter(|(_, k)| **k)
                .map(|(index, _)| (index + 1).to_string())
                .collect();
            kept_note = Some(format!(
                "purity 1 at $k = {}$: $g_{{k+1}} = g_k$",
                iterations.join(", ")
            ));
        }
    }
    figure.notes.push(adaptation);
    figure.notes.extend(kept_note);
    figure.legend.extend(reference_keys);
    if let Some(key) = run.phase_key("consolidation (no growth)") {
        figure.legend.push(key);
    }
    // A consolidation iteration has no growth rate by design; only exploration rates count.
    let exploring_rate: Vec<f64> = rate
        .iter()
        .zip(&run.history.phase)
        .map(|(v, phase)| {
            if *phase == SsoPhase::Exploration {
                *v
            } else {
                0.0
            }
        })
        .collect();
    figure.notes.extend(missing_note(&[
        ("growth rate", &exploring_rate),
        ("sample purity", &run.purity),
    ]));
    count_into(&mut figure, rate);
    count_into(&mut figure, &run.purity);
    // Equal panels: the purity against its target is the message of the lower panel.
    let total = 360.0 * run.height_scale;
    figure.rows.push(PanelRow::single(total * 0.5, upper));
    figure.rows.push(PanelRow {
        gap: 4.0,
        ..PanelRow::single(total * 0.5, lower)
    });
    figure
}

/// Return the bar marks of one stacked layer: a bar 0.7 wide per iteration, or step areas one
/// iteration wide per iteration when the run is dense. An iteration with a nonfinite bottom or
/// height draws nothing: it ends a dense step area, so the fill leaves a gap where the value is
/// unavailable instead of bridging it.
pub(crate) fn columns(run: &Run<'_>, bottom: &[f64], height: &[f64], fill: Fill) -> Vec<Mark> {
    if run.dense {
        let finite: Vec<usize> = (0..run.n)
            .filter(|&k| bottom[k].is_finite() && (bottom[k] + height[k]).is_finite())
            .collect();
        // Each run of consecutive finite iterations is one step area.
        finite
            .chunk_by(|a, b| a + 1 == *b)
            .map(|piece| {
                let step = |k: usize, value: f64| {
                    let x = (k + 1) as f64;
                    [[x - 0.5, value], [x + 0.5, value]]
                };
                let mut points: Vec<[f64; 2]> =
                    piece.iter().flat_map(|&k| step(k, bottom[k])).collect();
                points.extend(
                    piece
                        .iter()
                        .rev()
                        .flat_map(|&k| step(k, bottom[k] + height[k]).into_iter().rev()),
                );
                Mark::Polygon {
                    points,
                    fill: Fill {
                        edge: None,
                        ..fill.clone()
                    },
                }
            })
            .collect()
    } else {
        (0..run.n)
            .filter(|&k| bottom[k].is_finite() && height[k].is_finite())
            .map(|k| {
                let x = (k + 1) as f64;
                Mark::Rect {
                    x: [x - 0.35, x + 0.35],
                    y: [bottom[k], bottom[k] + height[k]],
                    fill: fill.clone(),
                }
            })
            .collect()
    }
}

/// Headroom of a bar view above its tallest bar: the consolidation shading stays visible above
/// the bars, which cover it.
const BAR_HEADROOM: f64 = 1.08;

/// Return the phase boundary drawn again above the bars, which cover the one under the data.
fn phase_boundary(run: &Run<'_>) -> Vec<Mark> {
    run.consolidation_start
        .map(|start| Mark::VLine {
            x: start,
            stroke: Stroke::solid(PHASE_EDGE_COLOR, 0.8),
        })
        .into_iter()
        .collect()
}

/// View 5, `NumberLabelSamplePoints`: good and bad samples as stacked bars, or the evaluated
/// samples with the recorded label counts under requirement spaces.
fn sample_counts(run: &Run<'_>) -> FigureSpec {
    let mut figure = figure(run.width, run.text);
    let h = run.history;
    let evaluated: Vec<f64> = h.evaluations.iter().map(|&e| e as f64).collect();
    let largest = evaluated.iter().copied().fold(0.0, f64::max);
    let top = if largest > 0.0 {
        BAR_HEADROOM * largest
    } else {
        1.0
    };
    let mut panel = Panel::new(
        run.iteration_axis(true),
        AxisSpec::linear(0.0, top, "samples per iteration"),
    );
    panel.marks.extend(run.shading());
    let zeros = vec![0.0; run.n];
    match (&h.number_good_designs, h.is_using_requirement_spaces) {
        (Some(good), false) => {
            let good: Vec<f64> = good.iter().map(|&g| g as f64).collect();
            let bad: Vec<f64> = evaluated.iter().zip(&good).map(|(e, g)| e - g).collect();
            panel
                .marks
                .extend(columns(run, &zeros, &good, Fill::plain(GOOD_COLOR, 1.0)));
            let bad_fill = Fill::plain(BAD_COLOR, 1.0).hatched(Some(Hatch::Forward), [0xFF; 3]);
            panel
                .marks
                .extend(columns(run, &good, &bad, bad_fill.clone()));
            figure.legend.push(Key::Patch {
                text: "good samples".into(),
                fill: Fill::plain(GOOD_COLOR, 1.0),
            });
            figure.legend.push(Key::Patch {
                text: "bad samples".into(),
                fill: bad_fill,
            });
            figure
                .notes
                .push("good sample: meets every performance requirement".into());
            count_into(&mut figure, &good);
            count_into(&mut figure, &bad);
        }
        _ => {
            // Light grey bars: the evaluated count is the frame of the counts, so the lines stay
            // the strongest marks. A thin darker edge keeps the bars visible on the phase
            // shading.
            let fill = Fill::plain(EVALUATED_GREY, 0.55).edged(PHASE_EDGE_COLOR, 0.6);
            panel
                .marks
                .extend(columns(run, &zeros, &evaluated, fill.clone()));
            figure.legend.push(Key::Patch {
                text: "samples evaluated".into(),
                fill,
            });
            count_into(&mut figure, &evaluated);
            // Label, values, color, marker, marker paint, and marker radius. Useful samples get
            // open triangles and acceptable and useful samples small filled circles, drawn last:
            // where both counts are equal, the circle sits inside the triangle (in the size
            // proportion of DesignOptPy).
            type Series<'a> = (
                &'a str,
                &'a Vec<usize>,
                [u8; 3],
                MarkerShape,
                GlyphPaint,
                f64,
            );
            let mut recorded: Vec<Series> = Vec::new();
            if h.is_using_requirement_spaces {
                if let Some(values) = &h.number_acceptable_designs {
                    recorded.push((
                        "acceptable samples",
                        values,
                        BLUE,
                        MarkerShape::Square,
                        filled(BLUE),
                        run.marker_radius(MARKER),
                    ));
                }
                if let Some(values) = &h.number_useful_designs {
                    recorded.push((
                        "useful samples",
                        values,
                        PURPLE,
                        MarkerShape::TriangleUp,
                        open(PURPLE),
                        run.marker_radius(MARKER + 0.2),
                    ));
                }
            }
            if let Some(values) = &h.number_acceptable_and_useful_designs {
                recorded.push((
                    "acceptable and useful samples",
                    values,
                    GOOD_COLOR,
                    MarkerShape::Circle,
                    filled(GOOD_COLOR),
                    run.marker_radius(MARKER - 0.6),
                ));
            }
            let mut keys = Vec::new();
            for (label, values, color, shape, paint, radius) in recorded {
                let values: Vec<f64> = values.iter().map(|&v| v as f64).collect();
                panel.marks.push(Mark::Line {
                    points: run.points(&values),
                    stroke: Stroke::solid(color, run.line_width(if run.dense { 1.1 } else { 1.8 })),
                });
                if !run.dense {
                    panel.marks.push(Mark::Glyphs {
                        points: run.points(&values),
                        shape,
                        radius,
                        paint,
                    });
                }
                keys.push(Key::Line {
                    casing: None,
                    text: label.into(),
                    stroke: Stroke::solid(color, run.line_width(1.8)),
                    glyph: (!run.dense).then_some((shape, paint, radius)),
                });
                count_into(&mut figure, &values);
            }
            // The legend lists the two parts before the combined count, as drawn.
            figure.legend.extend(keys);
        }
    }
    panel.marks.extend(phase_boundary(run));
    panel.top = run.cost_axis();
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    figure
}

/// Derived series of view 6: the relative change, the kept fraction, and the vertical limits.
pub(crate) struct RelativeChange {
    /// `(after_k - after_{k-1}) / after_{k-1}`, NaN for `k = 1` or a nonpositive predecessor.
    pub(crate) change: Vec<f64>,
    /// `after_k / before_k` where `before_k > 0`, else NaN.
    pub(crate) kept: Vec<f64>,
    /// Lower and upper vertical limit.
    pub(crate) limits: [f64; 2],
}

/// Return the derived series of `TotalMeasureRelativeChange`.
pub(crate) fn relative_change_series(run: &Run<'_>) -> RelativeChange {
    let kept: Vec<f64> = run
        .after
        .iter()
        .zip(&run.before)
        .map(|(a, b)| if *b > 0.0 { a / b } else { f64::NAN })
        .collect();
    let change: Vec<f64> = std::iter::once(f64::NAN)
        .chain(run.after.windows(2).map(|w| {
            if w[0] > 0.0 {
                (w[1] - w[0]) / w[0]
            } else {
                f64::NAN
            }
        }))
        .take(run.n)
        .collect();
    let shown = change.iter().chain(&kept).chain(&run.purity).copied();
    let lowest = finite_min(shown.clone()).unwrap_or(0.0).min(0.0);
    let highest = finite_max(shown).unwrap_or(1.0).max(1.0);
    let top = highest.min(1.6) + 0.05;
    let bottom = if lowest < 0.0 {
        (lowest - 0.05).min(-0.28)
    } else {
        -0.05
    };
    RelativeChange {
        change,
        kept,
        limits: [bottom, top],
    }
}

/// One line of `TotalMeasureRelativeChange`: values, color, marker, dash (pixels), marker
/// radius, and legend text.
type LineSpec<'a> = (&'a [f64], [u8; 3], MarkerShape, Vec<f64>, f64, &'a str);

/// View 6, `TotalMeasureRelativeChange`: the relative change after trimming, the fraction kept
/// by trimming, and the purity, with references at 0 and 1 and off-scale marks above the axis.
fn relative_change(run: &Run<'_>) -> FigureSpec {
    let mut figure = figure(run.width, run.text);
    let series = relative_change_series(run);
    let [bottom, top] = series.limits;
    let quarter_ticks: Vec<(f64, String)> = {
        let first = (bottom / 0.25).ceil() as i64;
        let last = (top / 0.25).floor() as i64;
        (first..=last)
            .map(|i| (i as f64 * 0.25, crate::frame::signed(i as f64 * 0.25, 2)))
            .collect()
    };
    let mut panel = Panel::new(
        run.iteration_axis(true),
        AxisSpec::linear(bottom, top, "relative value").with_ticks(TickSpec::Fixed(quarter_ticks)),
    );
    panel.marks.extend(run.shading());
    for value in [0.0, 1.0] {
        panel.marks.push(Mark::HLine {
            y: value,
            x: [Pos::Frac(0.0), Pos::Frac(1.0)],
            stroke: Stroke::solid(NEUTRAL_COLOR, 1.2).dashed(&DOTTED),
        });
    }
    // A change above the top is removed from its line and marked on the top edge.
    let off_scale: Vec<usize> = (0..run.n)
        .filter(|&k| series.change[k].is_finite() && series.change[k] > top)
        .collect();
    let drawn: Vec<f64> = series
        .change
        .iter()
        .enumerate()
        .map(|(k, v)| if off_scale.contains(&k) { f64::NAN } else { *v })
        .collect();
    let olive = darker_color(YELLOW, 0.75);
    let width = run.line_width(if run.dense { 1.1 } else { 1.8 });
    let lines: [LineSpec<'_>; 3] = [
        (
            &drawn,
            BLUE,
            MarkerShape::Circle,
            Vec::new(),
            run.marker_radius(MARKER),
            "$(V_k - V_{k-1})/V_{k-1}$, after trimming",
        ),
        (
            &series.kept,
            olive,
            MarkerShape::TriangleUp,
            // Long dashes at every run length, so the pattern names one series: dash-dot names
            // the purity of a long run.
            vec![6.0 * width, 2.0 * width],
            run.marker_radius(MARKER),
            "kept by trimming, $V_{after}/V_{before}$",
        ),
        (
            &run.purity,
            PURPLE,
            MarkerShape::Diamond,
            // Without markers, a dash-dot pattern keeps the purity apart from the solid change
            // line, also where the two hues look alike to a color-blind reader.
            if run.dense {
                vec![4.0 * width, 1.5 * width, 1.0 * width, 1.5 * width]
            } else {
                Vec::new()
            },
            run.marker_radius(2.6),
            "sample purity",
        ),
    ];
    for (values, color, shape, dash, radius, label) in lines {
        let stroke = Stroke::solid(color, width).dashed(&dash);
        panel.marks.push(Mark::Line {
            points: run.points(values),
            stroke: stroke.clone(),
        });
        if !run.dense {
            panel.marks.push(Mark::Glyphs {
                points: run.points(values),
                shape,
                radius,
                paint: filled(color),
            });
        }
        figure.legend.push(Key::Line {
            casing: None,
            text: label.into(),
            stroke,
            glyph: (!run.dense).then_some((shape, filled(color), radius)),
        });
    }
    let ks: Vec<f64> = off_scale.iter().map(|&k| run.steps[k]).collect();
    panel.marks.extend(off_scale_marks(&ks, BLUE, false));
    panel.marks.extend(off_scale_connectors(
        &run.steps, &off_scale, &drawn, top, BLUE, width,
    ));
    figure.legend.push(Key::Line {
        casing: None,
        text: "references: change 0; kept fraction and purity 1".into(),
        stroke: Stroke::solid(NEUTRAL_COLOR, 1.2).dashed(&DOTTED),
        glyph: None,
    });
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    if !off_scale.is_empty() {
        let above: Vec<(usize, f64)> = off_scale
            .iter()
            .map(|&k| (k + 1, series.change[k]))
            .collect();
        figure
            .notes
            .push(off_scale_note(&above, "+", false, "relative change"));
    }
    let before_name = format!("{} measure before trimming", run.region);
    let after_name = format!("{} measure after trimming", run.region);
    figure.notes.extend(missing_note(&[
        (&before_name, &run.before),
        (&after_name, &run.after),
        ("sample purity", &run.purity),
    ]));
    count_into(&mut figure, &series.change[1..]);
    count_into(&mut figure, &series.kept);
    count_into(&mut figure, &run.purity);
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    figure
}

/// View 7, `NormalizedMeasureSample`: the path of (purity, normalized measure before trimming)
/// in iteration order, with the phases as marker shapes and named milestones. A logarithmic
/// measure axis follows the range rule of `TotalMeasure` ([`measure_log_range`]): smaller
/// measures are marked on the bottom edge at their purity and named in a caption note.
fn measure_sample(run: &Run<'_>) -> FigureSpec {
    let mut figure = figure(run.width, run.text);
    let (values, label) = match &run.normalized_before {
        Some(values) => (values.clone(), "$V/V_{ds}$ before trimming"),
        None => (run.before.clone(), "$V$ before trimming"),
    };
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let log = finite.len() > 1
        && finite.iter().all(|v| *v > 0.0)
        && finite_max(finite.iter().copied()).unwrap_or(0.0)
            > 100.0 * finite_min(finite.iter().copied()).unwrap_or(f64::INFINITY);
    let mut floor = None;
    let y = if log {
        let range = measure_log_range(&finite);
        floor = range.floor;
        AxisSpec::log(range.limits[0], range.limits[1], label)
            .with_ticks(TickSpec::Fixed(range.ticks))
    } else {
        let top = top_from(values.iter().copied());
        // A point near zero carries a milestone ring (radius 6.5 pixels): the axis starts 10
        // pixels below zero, so the ring stays whole above the axis line, as the detached axis
        // of DesignOptPy keeps it.
        let pad = 10.0 * top / run.axes_height();
        let low = if finite.iter().any(|v| *v < pad) {
            -pad
        } else {
            0.0
        };
        AxisSpec::linear(low, top, label)
    };
    // The purity axis fits the purities with 8 % of their range on each side, so the points
    // fill the width; a range under 0.1 is widened to 0.1 around its middle.
    let x = {
        let low = finite_min(run.purity.iter().copied()).unwrap_or(0.0);
        let high = finite_max(run.purity.iter().copied()).unwrap_or(1.0);
        let (low, high) = if high - low < 0.1 {
            let middle = 0.5 * (low + high);
            (middle - 0.05, middle + 0.05)
        } else {
            (low, high)
        };
        let margin = 0.08 * (high - low);
        AxisSpec::linear(low - margin, high + margin, "sample purity")
    };
    let mut panel = Panel::new(x, y);
    // Measures below the floor leave the path; they are marked on the bottom edge.
    let off: Vec<usize> = (0..run.n)
        .filter(|&k| floor.is_some_and(|f| values[k].is_finite() && values[k] < f))
        .collect();
    let drawn: Vec<f64> = values
        .iter()
        .enumerate()
        .map(|(k, v)| if off.contains(&k) { f64::NAN } else { *v })
        .collect();
    let points: Vec<[f64; 2]> = run
        .purity
        .iter()
        .zip(&drawn)
        .map(|(p, v)| [*p, *v])
        .collect();
    // Path segments from light grey (first) to dark grey (last).
    let segments = run.n.saturating_sub(1);
    let mut segment_colors = Vec::with_capacity(segments);
    let path_width = run.line_width(if run.dense { 0.6 } else { 1.4 });
    for k in 0..segments {
        let fraction = if segments > 1 {
            k as f64 / (segments - 1) as f64
        } else {
            1.0
        };
        let level = PATH_LIGHTEST + (PATH_DARKEST - PATH_LIGHTEST) * fraction;
        let grey = [(level * 255.0).round() as u8; 3];
        // Over many iterations the path is a thin grey line at half opacity: visible, but under
        // the points.
        // The greys are exact: a light early grey is not darkened, so the ramp keeps the range
        // of DesignOptPy and of its legend key.
        let stroke = if run.dense {
            Stroke::solid([0x80; 3], path_width).faded(0.5)
        } else {
            Stroke::exact(grey, path_width)
        };
        panel.marks.push(Mark::Line {
            points: vec![points[k], points[k + 1]],
            stroke,
        });
        // A head takes the grey of its segment at full opacity.
        segment_colors.push(if run.dense { [0x80; 3] } else { grey });
    }
    if let Some(floor) = floor {
        let mut xs: Vec<f64> = off
            .iter()
            .map(|&k| run.purity[k])
            .filter(|p| p.is_finite())
            .collect();
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        panel
            .marks
            .extend(off_scale_marks(&xs, NEUTRAL_COLOR, true));
        panel.marks.extend(off_scale_connectors(
            &run.purity,
            &off,
            &drawn,
            floor,
            [0x80; 3],
            path_width,
        ));
        // The horizontal axis is the purity, so a label beside the marks names their
        // iterations; the downward marks then do not read as a direction of the path. It stands
        // right of the marks, or left of them when they lie in the right part of the axes.
        if let (Some(&low), Some(&high)) = (xs.first(), xs.last()) {
            let right = panel.x.fraction(high).is_some_and(|f| f < 0.6);
            let steps: Vec<usize> = off.iter().map(|&k| k + 1).collect();
            panel.marks.push(Mark::Text {
                x: Pos::Data(if right { high } else { low }),
                y: Pos::Frac(0.0),
                dx: if right { 8.0 } else { -8.0 },
                dy: -3.0,
                text: format!("{} below the axis", iteration_span(&steps)),
                anchor: if right { Anchor::Start } else { Anchor::End },
                color: NEUTRAL_COLOR,
                size: run.text.text,
                clip: false,
            });
        }
    }
    let peak = values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index);
    let fractions: Vec<Option<[f64; 2]>> = points
        .iter()
        .map(|p| Some([panel.x.fraction(p[0])?, panel.y.fraction(p[1])?]))
        .collect();
    // Many iterations get smaller points, so the cloud does not merge into one blot: circles 6
    // pixels wide (4.3 points, as in DesignOptPy) and squares of the same area.
    let radius = run.marker_radius(if run.dense { 3.0 } else { MARKER + 0.4 });
    panel.marks.push(Mark::Heads {
        segments: direction_steps(&fractions, peak, run.exploration_end)
            .into_iter()
            .map(|k| ([points[k], points[k + 1]], segment_colors[k]))
            .collect(),
        avoid: points.clone(),
        // Half a head length, the marker radius, and 2 pixels of space.
        clear: 2.25 + radius + 2.0,
    });
    let consolidation_color = darker_color(BLUE, 0.7);
    // The consolidation squares of a short run, drawn after the loop in two passes.
    let mut squares: Vec<[f64; 2]> = Vec::new();
    for (k, point) in points.iter().enumerate() {
        let phase = run.history.phase[k];
        let fraction = if run.n > 1 {
            k as f64 / (run.n - 1) as f64
        } else {
            1.0
        };
        let color = if run.dense {
            crate::style::sequential_color(0.4 + 0.6 * fraction)
        } else if phase == SsoPhase::Exploration {
            BLUE
        } else {
            consolidation_color
        };
        let (shape, paint) = if run.dense {
            // Every marker of the iteration ramp has the same thin dark edge, so no lightness
            // threshold splits the ramp into groups that the key does not name.
            let paint = GlyphPaint {
                fill: Some(color),
                edge: Some((NEUTRAL_COLOR, 0.4)),
                opacity: 1.0,
            };
            if phase == SsoPhase::Exploration {
                (MarkerShape::Circle, paint)
            } else {
                (MarkerShape::Square, paint)
            }
        } else if phase == SsoPhase::Exploration {
            (MarkerShape::Circle, filled(color))
        } else {
            squares.push(*point);
            continue;
        };
        panel.marks.push(Mark::Glyphs {
            points: vec![*point],
            shape,
            radius,
            paint,
        });
    }
    // Two passes: first a white square under every consolidation point, then every fill. The
    // white edge separates the squares from the dark path, and overlapping squares merge into one
    // solid shape with one white outline, without stripes or path pieces in the narrow gaps
    // between them. The visible fill equals a square with a white edge of 0.8 pixels.
    if !squares.is_empty() {
        // Two squares side by side with a gap of less than one square width between their white
        // squares: a white band joins them, so no path piece shows in the gap. The pixel
        // positions are estimates before the layout, from the data width without the margins.
        let underlay = 0.886 * (radius + 0.8);
        let pixels: Vec<Option<[f64; 2]>> = squares
            .iter()
            .map(|p| {
                Some([
                    panel.x.fraction(p[0])? * (run.width - 110.0),
                    panel.y.fraction(p[1])? * run.axes_height(),
                ])
            })
            .collect();
        for (i, a) in pixels.iter().enumerate() {
            for (j, b) in pixels.iter().enumerate().skip(i + 1) {
                let (Some(a), Some(b)) = (a, b) else {
                    continue;
                };
                let (dx, dy) = ((a[0] - b[0]).abs(), (a[1] - b[1]).abs());
                let gap = dx.max(dy) - 2.0 * underlay;
                if dx.min(dy) < 2.0 * underlay && gap > 0.0 && gap < 2.0 * 0.886 * radius {
                    panel.marks.push(Mark::Line {
                        points: vec![squares[i], squares[j]],
                        stroke: Stroke::exact([0xFF; 3], 2.0 * underlay),
                    });
                }
            }
        }
        panel.marks.push(Mark::Glyphs {
            points: squares.clone(),
            shape: MarkerShape::Square,
            radius: radius + 0.8,
            paint: GlyphPaint {
                fill: Some([0xFF; 3]),
                edge: None,
                opacity: 1.0,
            },
        });
        panel.marks.push(Mark::Glyphs {
            points: squares,
            shape: MarkerShape::Square,
            radius: radius - 0.4,
            paint: filled(consolidation_color),
        });
    }
    // Milestones: one callout per point; the first named label wins. A point below the axis has
    // no callout: the caption note names it.
    let mut milestones: Vec<(usize, String)> = vec![(0, "first, $k = 1$".into())];
    if let Some(peak) = peak {
        milestones.push((peak, format!("largest measure, $k = {}$", peak + 1)));
    }
    if let Some(end) = run.exploration_end
        && end > 0
        && end < run.n
    {
        milestones.push((end - 1, format!("end of exploration, $k = {end}$")));
    }
    if run.n > 1 {
        milestones.push((run.n - 1, format!("last, $k = {}$", run.n)));
    }
    let mut callouts: Vec<(usize, String)> = Vec::new();
    for (index, text) in milestones {
        if callouts.iter().any(|(i, _)| *i == index) || !points[index].iter().all(|v| v.is_finite())
        {
            continue;
        }
        if !run.dense {
            // The marker of each callout point lies on top, with a white edge, so the ring shows
            // which of two overlapping markers it names. The visible fill keeps the size of the
            // other markers.
            let (shape, color, size) = if run.history.phase[index] == SsoPhase::Exploration {
                (MarkerShape::Circle, BLUE, radius + 0.4)
            } else {
                (MarkerShape::Square, consolidation_color, radius)
            };
            panel.marks.push(Mark::Glyphs {
                points: vec![points[index]],
                shape,
                radius: size,
                paint: GlyphPaint {
                    fill: Some(color),
                    edge: Some(([0xFF; 3], 0.8)),
                    opacity: 1.0,
                },
            });
        }
        panel.marks.push(Mark::Ring {
            point: points[index],
            radius: 6.5,
            color: NEUTRAL_COLOR,
        });
        // Iterations at exactly the point of a callout draw as one marker: the callout names
        // them all, so a reader sees that the run stayed there ("last, k = 35 to 40"; "(n
        // iterations here)" when they are not consecutive).
        let same: Vec<usize> = (0..points.len())
            .filter(|&k| points[k] == points[index])
            .collect();
        let text = match (same.first(), same.last()) {
            (Some(&low), Some(&high)) if same.len() > 1 && high - low == same.len() - 1 => text
                .replace(
                    &format!("$k = {}$", index + 1),
                    &format!("$k = {}$ to ${}$", low + 1, high + 1),
                ),
            _ if same.len() > 1 => format!("{text} ({} iterations here)", same.len()),
            _ => text,
        };
        callouts.push((index, text));
    }
    panel.marks.push(Mark::Callouts {
        items: callouts,
        path: points.clone(),
        ring: 6.5,
        marker: radius,
        size: run.text.text,
        // Result values, not notes: in the text color, as in DesignOptPy.
        color: VALUE_COLOR,
    });
    figure.legend.push(Key::Arrow {
        text: if run.dense {
            "path in iteration order".into()
        } else {
            "path, early → late".into()
        },
        // The key of the ramp: the first grey, then the last grey, as in DesignOptPy.
        stroke: if run.dense {
            Stroke::solid([0x80; 3], run.line_width(1.0)).faded(0.5)
        } else {
            Stroke::exact(
                [(PATH_LIGHTEST * 255.0).round() as u8; 3],
                run.line_width(1.4),
            )
        },
        late: (!run.dense).then_some([(PATH_DARKEST * 255.0).round() as u8; 3]),
    });
    let key_color = |color: [u8; 3]| if run.dense { NEUTRAL_COLOR } else { color };
    figure.legend.push(Key::Glyph {
        text: "exploration".into(),
        shape: MarkerShape::Circle,
        paint: filled(key_color(BLUE)),
        radius,
    });
    if run.history.phase.contains(&SsoPhase::Consolidation) {
        figure.legend.push(Key::Glyph {
            text: "consolidation".into(),
            shape: MarkerShape::Square,
            paint: filled(key_color(consolidation_color)),
            radius,
        });
    }
    if run.dense {
        figure
            .notes
            .push("marker color: iteration $k$, from light (first) to dark (last)".into());
    }
    if run.normalized_before.is_some() {
        // The symbol of the axis label is defined in the caption, as in `TotalMeasure`.
        figure
            .notes
            .push("$V_{ds}$ measures the design space.".into());
    }
    if !off.is_empty() {
        let below: Vec<(usize, f64)> = off.iter().map(|&k| (k + 1, values[k])).collect();
        figure.notes.push(off_scale_note(&below, "", true, label));
    }
    // Consolidation iterations often repeat a point, whose markers draw as one: the caption counts
    // them, so a reader sees how long the run stayed, as in DesignOptPy.
    let settled: Vec<[f64; 2]> = (0..run.n)
        .filter(|&k| {
            run.history.phase.get(k) == Some(&SsoPhase::Consolidation) && !off.contains(&k)
        })
        .map(|k| [run.purity[k], values[k]])
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .collect();
    let mut distinct: Vec<[f64; 2]> = Vec::new();
    for point in &settled {
        if !distinct.contains(point) {
            distinct.push(*point);
        }
    }
    if distinct.len() < settled.len() {
        figure.notes.push(format!(
            "Consolidation visits {} distinct {} in {} iterations.",
            distinct.len(),
            if distinct.len() == 1 {
                "point"
            } else {
                "points"
            },
            settled.len()
        ));
    }
    figure.notes.extend(missing_note(&[
        (label, &values),
        ("sample purity", &run.purity),
    ]));
    let pairs: Vec<f64> = run
        .purity
        .iter()
        .zip(&values)
        .map(|(p, v)| {
            if p.is_finite() && v.is_finite() && (!log || *v > 0.0) {
                0.0
            } else {
                f64::NAN
            }
        })
        .collect();
    count_into(&mut figure, &pairs);
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    path_details(&mut figure, run, &points);
    if figure.rows.len() > 1 {
        let candidate = match run.history.kind {
            SsoRunKind::Box => "candidate box",
            SsoRunKind::Component => "candidate space",
        };
        figure
            .notes
            .insert(0, format!("$V$ measures the {candidate} before trimming."));
    }
    figure
}

/// Separate the coordinates of crowded steps so even repeated points have their own iteration.
fn path_details(figure: &mut FigureSpec, run: &Run<'_>, points: &[[f64; 2]]) {
    let visible = |i: usize| points[i].iter().all(|v| v.is_finite());
    // A separation under 5% of both spans leaves little room for a step number.
    let threshold = |axis: usize| {
        let values = (0..run.n).filter(|&i| visible(i)).map(|i| points[i][axis]);
        0.05 * (finite_max(values.clone()).unwrap_or_default()
            - finite_min(values).unwrap_or_default())
    };
    let (dx, dy) = (threshold(0), threshold(1));
    let single = run.width == f64::from(FigureColumn::Single.width());
    // Reserve room for the widest iteration label and the gap to its neighbor.
    let capacity = (if single { 26 } else { 54 }) / (run.n.to_string().len() + 1);
    for phase in [SsoPhase::Exploration, SsoPhase::Consolidation] {
        let available = |i: usize| run.history.phase[i] == phase && visible(i);
        let Some(last) = (0..run.n).rfind(|&i| available(i)) else {
            continue;
        };
        let end = last + 1;
        let mut first = last;
        while first > end.saturating_sub(capacity) && available(first - 1) {
            first -= 1;
        }
        if points[first..end].iter().all(|p| *p == points[first]) {
            continue;
        }
        let crowded = (first..last).any(|i| {
            (i + 1..end).any(|j| {
                (points[i][0] - points[j][0]).abs() <= dx
                    && (points[i][1] - points[j][1]).abs() <= dy
            })
        });
        if !crowded {
            continue;
        }
        let (title, shape, color) = match phase {
            SsoPhase::Exploration => ("Exploration detail", MarkerShape::Circle, BLUE),
            SsoPhase::Consolidation => (
                "Consolidation detail",
                MarkerShape::Square,
                darker_color(BLUE, 0.7),
            ),
        };
        let measure = if run.normalized_before.is_some() {
            "$V/V_{ds}$"
        } else {
            "$V$"
        };
        for (axis, label) in [(0, "purity"), (1, measure)] {
            let values = points[first..end].iter().map(|p| p[axis]);
            let low = values.clone().fold(f64::INFINITY, f64::min);
            let high = values.fold(f64::NEG_INFINITY, f64::max);
            let pad = if high > low {
                0.15 * (high - low)
            } else {
                0.05 * low.abs()
            };
            let y = AxisSpec::linear(low - pad, high + pad, label);
            let margin = 0.045 * (last - first) as f64;
            let x = AxisSpec::linear(
                run.steps[first] - margin,
                run.steps[last] + margin,
                "iteration $k$",
            )
            .with_ticks(TickSpec::Fixed(
                (first..end)
                    .map(|i| (run.steps[i], (i + 1).to_string()))
                    .collect(),
            ));
            let mut strip = Panel::new(x, y);
            if axis == 0 {
                strip.title_left = title.into();
                strip.x.label.clear();
                strip.x.tick_labels = false;
            }
            let trace: Vec<_> = (first..end)
                .map(|i| [run.steps[i], points[i][axis]])
                .collect();
            strip.marks.push(Mark::Line {
                points: trace.clone(),
                stroke: Stroke::solid(color, run.line_width(1.5)),
            });
            strip.marks.push(Mark::Glyphs {
                points: trace,
                shape,
                radius: run.marker_radius(MARKER),
                paint: filled(color),
            });
            strip.min_height = if single { 70.0 } else { 90.0 };
            figure
                .rows
                .push(PanelRow::single(run.axes_height() / 3.0, strip));
        }
    }
}

/// Return the zero-based steps (from point `i` to point `i + 1`) of the size-purity path that get
/// a direction head ([`Mark::Heads`]).
///
/// Input: the axes fractions of the path points (`None` where a point has no place), the index of
/// the largest measure, and the one-based last exploration iteration. A step length is measured
/// in fractions of the extent of the points along each axis. The steps: the first step of at least
/// 10 % of that extent that does not start right after a point without a place (such as a value
/// below the axis, whose mark at the edge points the other way), the step from the last exploration to the first consolidation iteration,
/// the step into the largest measure (where the path turns back), and the longest step of the
/// later half of the exploration after that peak, where the path often loops over itself; each
/// of the last three only at 5 % of the extent or more.
fn direction_steps(
    fractions: &[Option<[f64; 2]>],
    peak: Option<usize>,
    exploration_end: Option<usize>,
) -> Vec<usize> {
    let finite: Vec<[f64; 2]> = fractions.iter().flatten().copied().collect();
    if finite.len() < 2 {
        return Vec::new();
    }
    let extent = |axis: usize| {
        let low = finite.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
        let high = finite
            .iter()
            .map(|p| p[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        if high > low { high - low } else { 1.0 }
    };
    let (width, height) = (extent(0), extent(1));
    let lengths: Vec<Option<f64>> = fractions
        .windows(2)
        .map(|pair| match (pair[0], pair[1]) {
            (Some(a), Some(b)) => Some(((b[0] - a[0]) / width).hypot((b[1] - a[1]) / height)),
            _ => None,
        })
        .collect();
    let long = |step: usize, least: f64| {
        lengths
            .get(step)
            .copied()
            .flatten()
            .is_some_and(|length| length >= least)
    };
    let mut chosen: Vec<usize> = Vec::new();
    // A step that leaves a point after a gap starts next to the off-scale mark of the gap.
    let after_gap = |step: usize| step > 0 && fractions[step - 1].is_none();
    if let Some(first) = (0..lengths.len()).find(|&step| long(step, 0.10) && !after_gap(step)) {
        chosen.push(first);
    }
    if let Some(end) = exploration_end
        && end > 0
        && end < fractions.len()
        && long(end - 1, 0.05)
        && !chosen.contains(&(end - 1))
    {
        chosen.push(end - 1);
    }
    if let Some(peak) = peak {
        if peak >= 1 && long(peak - 1, 0.05) && !chosen.contains(&(peak - 1)) {
            chosen.push(peak - 1);
        }
        if let Some(end) = exploration_end
            && end > peak
        {
            let last = end - 1;
            let late = (peak + (last - peak) / 2..last)
                .filter(|&step| long(step, 0.05) && !chosen.contains(&step))
                .fold(None, |best: Option<usize>, step| match best {
                    Some(b) if lengths[b] >= lengths[step] => Some(b),
                    _ => Some(step),
                });
            chosen.extend(late);
        }
    }
    chosen
}

/// View 8, `PaddingRatio` (component only): the padding share of each iteration. `None` without
/// a recorded padding share.
fn padding_ratio(run: &Run<'_>) -> Option<FigureSpec> {
    let padding = finite_or_nan(run.history.padding_ratio.as_ref()?);
    let mut figure = figure(run.width, run.text);
    let mut panel = Panel::new(
        run.iteration_axis(true),
        AxisSpec::linear(0.0, 1.05, "padding share").with_ticks(fraction_ticks()),
    );
    panel.marks.extend(run.shading());
    if run.dense {
        let zeros = vec![0.0; run.n];
        panel
            .marks
            .extend(columns(run, &zeros, &padding, Fill::plain(BLUE, 0.25)));
        let mut outline = Vec::new();
        for (k, value) in padding.iter().enumerate() {
            let x = (k + 1) as f64;
            outline.push([x - 0.5, *value]);
            outline.push([x + 0.5, *value]);
        }
        panel.marks.push(Mark::Line {
            points: outline,
            stroke: Stroke::solid(BLUE, run.line_width(0.7)),
        });
    } else {
        panel.marks.push(Mark::Line {
            points: run.points(&padding),
            stroke: Stroke::solid(BLUE, run.line_width(1.8)),
        });
        panel.marks.push(Mark::Glyphs {
            points: run.points(&padding),
            shape: MarkerShape::Circle,
            radius: run.marker_radius(MARKER),
            paint: filled(BLUE),
        });
    }
    figure
        .notes
        .push("padding share = padding rows / (evaluated samples + padding rows)".into());
    figure
        .notes
        .push("padding rows: extra trimming rows without new evaluations".into());
    if run.dense {
        figure
            .notes
            .push("gaps in the fill: iterations without padding (share 0)".into());
    }
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    count_into(&mut figure, &padding);
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    Some(figure)
}

/// The stacking rule of the timing views (views 9 to 11).
pub(crate) struct Timing {
    /// Recorded stages with at least one finite value, in table order: label and seconds.
    pub(crate) stage_series: Vec<(&'static str, Vec<f64>)>,
    /// The stage series with NaN as zero, when no stage value is infinite; else empty.
    pub(crate) aligned: Vec<(&'static str, Vec<f64>)>,
    /// The stage times stack into the iteration times.
    pub(crate) stacked: bool,
    /// Sum of the iteration times when stacked, else zero.
    pub(crate) run_time: f64,
    /// Stages of the aligned series by descending total.
    pub(crate) ranked: Vec<(&'static str, Vec<f64>)>,
    /// Number of major stages (total at least 2 % of the run time); the first entries of `ranked`.
    pub(crate) major: usize,
    /// Color slot of each major stage, in the order of `ranked` (see [`stage_slots`]).
    pub(crate) slots: Vec<usize>,
    /// Recorded time per iteration that no stage covers, when stacked; else zeros.
    pub(crate) unattributed: Vec<f64>,
    /// The unattributed time is reported: its sum exceeds a millionth of the run time (above the
    /// rounding of the time sums), so the stage times add up to the stated run time.
    pub(crate) show_unattributed: bool,
    /// The unattributed time is a layer (its sum is at least 2 % of the run time).
    pub(crate) layer_unattributed: bool,
    /// Legend text of the unattributed time.
    pub(crate) unattributed_label: String,
    /// Iteration times, when recorded.
    pub(crate) iteration: Option<Vec<f64>>,
}

impl Timing {
    /// Apply the stacking rule to the stage times of a validated history.
    pub(crate) fn new(history: &SsoRunHistory) -> Self {
        let table = history.kind.time_stages();
        let stage_series: Vec<(&'static str, Vec<f64>)> = table
            .iter()
            .filter_map(|stage| {
                history
                    .stage_times
                    .iter()
                    .find(|series| series.stage == *stage)
                    .filter(|series| series.seconds.iter().any(|v| v.is_finite()))
                    .map(|series| (stage.label(), series.seconds.clone()))
            })
            .collect();
        let complete = stage_series
            .iter()
            .all(|(_, values)| !values.iter().any(|v| v.is_infinite()));
        let aligned: Vec<(&'static str, Vec<f64>)> = if complete {
            stage_series
                .iter()
                .map(|(label, values)| {
                    (
                        *label,
                        values
                            .iter()
                            .map(|v| if v.is_nan() { 0.0 } else { *v })
                            .collect(),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let n = history.iterations();
        let attributed: Option<Vec<f64>> = (!aligned.is_empty()).then(|| {
            (0..n)
                .map(|k| aligned.iter().map(|(_, values)| values[k]).sum())
                .collect()
        });
        let iteration = history.time_elapsed_iteration.clone();
        let stacked = match (&attributed, &iteration) {
            (Some(attributed), Some(iteration)) => {
                iteration.iter().all(|v| v.is_finite())
                    && iteration.iter().sum::<f64>() > 0.0
                    && attributed
                        .iter()
                        .zip(iteration)
                        .all(|(a, t)| *a <= t * (1.0 + 1e-6) + 1e-12)
            }
            _ => false,
        };
        let run_time = if stacked {
            iteration.as_ref().map_or(0.0, |t| t.iter().sum())
        } else {
            0.0
        };
        let mut ranked = aligned.clone();
        // A stable sort keeps the table order of equal totals.
        ranked.sort_by(|a, b| {
            let (ta, tb): (f64, f64) = (a.1.iter().sum(), b.1.iter().sum());
            tb.total_cmp(&ta)
        });
        let major = ranked
            .iter()
            .filter(|(_, values)| values.iter().sum::<f64>() >= 0.02 * run_time)
            .count();
        let slots = stage_slots(&ranked[..major]);
        let unattributed: Vec<f64> = match (&attributed, &iteration) {
            (Some(attributed), Some(iteration)) if stacked => iteration
                .iter()
                .zip(attributed)
                .map(|(t, a)| (t - a).max(0.0))
                .collect(),
            _ => vec![0.0; n],
        };
        let unattributed_sum: f64 = unattributed.iter().sum();
        let show_unattributed = stacked && unattributed_sum > 1e-6 * run_time;
        let (factor, unit) = time_unit(unattributed_sum);
        let unattributed_label = if show_unattributed {
            format!(
                "not attributed to a stage, {} {unit} ({})",
                three_digits(unattributed_sum * factor),
                percent_text(100.0 * unattributed_sum / run_time)
            )
        } else {
            "not attributed to a stage".into()
        };
        Self {
            stage_series,
            aligned,
            stacked,
            run_time,
            ranked,
            major,
            slots,
            show_unattributed,
            layer_unattributed: show_unattributed && unattributed_sum >= 0.02 * run_time,
            unattributed,
            unattributed_label,
            iteration,
        }
    }

    /// Return the minor stages summed per iteration, when there is a minor stage.
    fn minor_sum(&self, n: usize) -> Option<Vec<f64>> {
        let minor = &self.ranked[self.major..];
        (!minor.is_empty()).then(|| {
            (0..n)
                .map(|k| minor.iter().map(|(_, values)| values[k]).sum())
                .collect()
        })
    }

    /// Return the legend text of the merged minor stages.
    fn minor_label(&self) -> String {
        format!(
            "{} minor stages (each < 2 % of the run)",
            self.ranked.len() - self.major
        )
    }
}

/// Fill of the merged minor stages.
fn minor_fill() -> Fill {
    Fill::plain(PHASE_COLOR, 1.0).edged(PHASE_EDGE_COLOR, 0.5)
}

/// Fill of the unattributed time.
fn unattributed_fill() -> Fill {
    Fill::plain(UNATTRIBUTED_COLOR, 1.0)
        .hatched(Some(Hatch::Dense), PHASE_EDGE_COLOR)
        .edged(PHASE_EDGE_COLOR, 0.4)
}

/// Stages whose color stays the same in every timing view and run, in item-color order.
const STAGE_COLOR_ORDER: [&str; 4] = ["evaluate", "trim", "label", "generate samples"];

/// Return the color slot of each major stage: the slot of the stage in [`STAGE_COLOR_ORDER`],
/// else the first slot that no other stage of the view takes. The color then follows the stage,
/// not its rank, so a stage keeps its color across runs whose stages rank differently.
pub(crate) fn stage_slots(major: &[(&'static str, Vec<f64>)]) -> Vec<usize> {
    let preferred: Vec<Option<usize>> = major
        .iter()
        .map(|(label, _)| STAGE_COLOR_ORDER.iter().position(|name| name == label))
        .collect();
    let mut taken: Vec<usize> = preferred.iter().flatten().copied().collect();
    preferred
        .iter()
        .map(|slot| {
            slot.unwrap_or_else(|| {
                let free = (0..)
                    .find(|s| !taken.contains(s))
                    .expect("a free slot exists");
                taken.push(free);
                free
            })
        })
        .collect()
}

/// Fill of a major stage by its color slot: the item color and the hatch of its cycle through the
/// item colors, so a repeated color gets another hatch.
fn stage_fill(slot: usize) -> Fill {
    Fill::plain(item_color(slot), 1.0)
        .hatched(Hatch::of_group(slot / ITEM_COLORS.len()), [0xFF; 3])
        .edged([0xFF; 3], 0.4)
}

/// Return `values` times `factor`.
fn scaled(values: &[f64], factor: f64) -> Vec<f64> {
    values.iter().map(|v| v * factor).collect()
}

/// View 9, `TimeElapsed`: stacked stage bars when the stage times stack into the iteration
/// times, else one line per stage and the iteration total. `None` without stage or iteration
/// times.
fn time_elapsed(run: &Run<'_>, timing: &Timing) -> Option<FigureSpec> {
    if timing.stage_series.is_empty() && timing.iteration.is_none() {
        return None;
    }
    let mut figure = figure(run.width, run.text);
    let mut marks = run.shading();
    let (factor, unit);
    let top;
    match (&timing.iteration, timing.stacked) {
        (Some(iteration), true) => {
            let longest = iteration.iter().copied().fold(0.0, f64::max);
            (factor, unit) = time_unit(longest);
            top = if longest > 0.0 {
                BAR_HEADROOM * longest * factor
            } else {
                1.0
            };
            let mut bottom = vec![0.0; run.n];
            for (index, (label, values)) in timing.ranked[..timing.major].iter().enumerate() {
                let fill = stage_fill(timing.slots[index]);
                marks.extend(columns(
                    run,
                    &scaled(&bottom, factor),
                    &scaled(values, factor),
                    fill.clone(),
                ));
                figure.legend.push(Key::Patch {
                    text: (*label).into(),
                    fill,
                });
                bottom.iter_mut().zip(values).for_each(|(b, v)| *b += v);
                count_into(&mut figure, values);
            }
            if let Some(other) = timing.minor_sum(run.n) {
                marks.extend(columns(
                    run,
                    &scaled(&bottom, factor),
                    &scaled(&other, factor),
                    minor_fill(),
                ));
                figure.legend.push(Key::Patch {
                    text: timing.minor_label(),
                    fill: minor_fill(),
                });
                bottom.iter_mut().zip(&other).for_each(|(b, v)| *b += v);
                for (_, values) in &timing.ranked[timing.major..] {
                    count_into(&mut figure, values);
                }
            }
            if timing.layer_unattributed {
                marks.extend(columns(
                    run,
                    &scaled(&bottom, factor),
                    &scaled(&timing.unattributed, factor),
                    unattributed_fill(),
                ));
                figure.legend.push(Key::Patch {
                    text: timing.unattributed_label.clone(),
                    fill: unattributed_fill(),
                });
            } else if timing.show_unattributed {
                figure
                    .notes
                    .push(format!("{}: too thin to draw", timing.unattributed_label));
            }
            marks.extend(phase_boundary(run));
        }
        _ => {
            let mut series: Vec<(&str, Vec<f64>)> = timing
                .stage_series
                .iter()
                .map(|(label, values)| (*label, values.clone()))
                .collect();
            if let Some(iteration) = &timing.iteration {
                series.push(("iteration total", iteration.clone()));
            }
            let longest =
                finite_max(series.iter().flat_map(|(_, v)| v.iter().copied())).unwrap_or(0.0);
            (factor, unit) = time_unit(longest);
            top = top_from(
                series
                    .iter()
                    .flat_map(|(_, v)| v.iter().map(|x| x * factor)),
            );
            const PATTERNS: [&[f64]; 4] = [&[], &DASHED, &[1.5, 2.5], &[6.0, 2.5, 1.5, 2.5]];
            for (index, (label, values)) in series.iter().enumerate() {
                let color = item_color(index);
                let shape = ITEM_MARKERS[index % ITEM_MARKERS.len()];
                let stroke =
                    Stroke::solid(color, run.line_width(if run.dense { 1.1 } else { 1.8 }))
                        .dashed(PATTERNS[(index / ITEMS_PER_LINE_STYLE) % 4]);
                let values = scaled(values, factor);
                marks.push(Mark::Line {
                    points: run.points(&values),
                    stroke: stroke.clone(),
                });
                if !run.dense {
                    marks.push(Mark::Glyphs {
                        points: run.points(&values),
                        shape,
                        radius: run.marker_radius(MARKER),
                        paint: filled(color),
                    });
                }
                figure.legend.push(Key::Line {
                    casing: None,
                    text: (*label).into(),
                    stroke,
                    glyph: (!run.dense).then_some((
                        shape,
                        filled(color),
                        run.marker_radius(MARKER),
                    )),
                });
                count_into(&mut figure, &values);
            }
        }
    }
    let mut panel = Panel::new(
        run.iteration_axis(true),
        AxisSpec::linear(0.0, top, &format!("time per iteration ({unit})")),
    );
    panel.marks = marks;
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    Some(figure)
}

/// View 10, `CumulativeTimeElapsed`: the cumulative run time, with the cumulative stage layers
/// below it when the stage times stack, and the mean time per iteration of each phase. `None`
/// without a finite cumulative time.
fn cumulative_time(run: &Run<'_>, timing: &Timing) -> Option<FigureSpec> {
    let cumulative: Vec<f64> = match (&timing.iteration, timing.stacked) {
        (Some(iteration), true) => iteration
            .iter()
            .scan(0.0, |sum, v| {
                *sum += v;
                Some(*sum)
            })
            .collect(),
        _ => finite_or_nan(&run.history.cumulative_time),
    };
    let largest = finite_max(cumulative.iter().copied())?;
    let mut figure = figure(run.width, run.text);
    let (factor, unit) = time_unit(largest);
    // Headroom above the curve holds the three-line phase notes with some space to the top
    // edge.
    let top = if largest > 0.0 {
        1.45 * largest * factor
    } else {
        1.0
    };
    let mut panel = Panel::new(
        run.iteration_axis(true),
        AxisSpec::linear(0.0, top, &format!("cumulative run time ({unit})")),
    );
    panel.marks.extend(run.shading());
    let mut layer_keys = Vec::new();
    if timing.stacked {
        let mut layers: Vec<(String, Vec<f64>, Fill)> = timing.ranked[..timing.major]
            .iter()
            .enumerate()
            .map(|(index, (label, values))| {
                (
                    (*label).to_string(),
                    values.clone(),
                    Fill::plain(item_color(timing.slots[index]), 1.0),
                )
            })
            .collect();
        if let Some(other) = timing.minor_sum(run.n) {
            layers.push((timing.minor_label(), other, minor_fill()));
        }
        if timing.layer_unattributed {
            layers.push((
                timing.unattributed_label.clone(),
                timing.unattributed.clone(),
                unattributed_fill(),
            ));
        } else if timing.show_unattributed {
            figure
                .notes
                .push(format!("{}: too thin to draw", timing.unattributed_label));
        }
        let mut floor = vec![0.0; run.n];
        for (label, values, fill) in layers {
            let mut sum = 0.0;
            let top_edge: Vec<f64> = floor
                .iter()
                .zip(&values)
                .map(|(f, v)| {
                    sum += v;
                    f + sum
                })
                .collect();
            let mut polygon: Vec<[f64; 2]> = run
                .steps
                .iter()
                .zip(&floor)
                .map(|(k, f)| [*k, f * factor])
                .collect();
            polygon.extend(
                run.steps
                    .iter()
                    .zip(&top_edge)
                    .rev()
                    .map(|(k, t)| [*k, t * factor]),
            );
            panel.marks.push(Mark::Polygon {
                points: polygon,
                fill: fill.clone(),
            });
            layer_keys.push(Key::Patch { text: label, fill });
            floor = top_edge;
        }
    }
    let last = cumulative[run.n - 1];
    let total_text = if last.is_finite() {
        format!(", {} {unit}", three_digits(last * factor))
    } else {
        String::new()
    };
    let curve = scaled(&cumulative, factor);
    panel.marks.push(Mark::Line {
        points: run.points(&curve),
        stroke: Stroke::solid(
            NEUTRAL_COLOR,
            run.line_width(if run.dense { 1.1 } else { 1.8 }),
        ),
    });
    if !run.dense {
        panel.marks.push(Mark::Glyphs {
            points: run.points(&curve),
            shape: MarkerShape::Circle,
            radius: run.marker_radius(2.5),
            paint: filled(NEUTRAL_COLOR),
        });
    }
    // The mean time per iteration of each phase, with a leader to the curve in its middle.
    let per_iteration: Vec<f64> = cumulative
        .iter()
        .enumerate()
        .map(|(k, c)| if k == 0 { *c } else { c - cumulative[k - 1] })
        .collect();
    let end = run.exploration_end.unwrap_or(0);
    for (phase, chosen) in [
        (
            "exploration",
            (0..run.n).filter(|&k| k < end).collect::<Vec<_>>(),
        ),
        ("consolidation", (0..run.n).filter(|&k| k >= end).collect()),
    ] {
        let values: Vec<f64> = chosen
            .iter()
            .map(|&k| per_iteration[k])
            .filter(|v| v.is_finite())
            .collect();
        if values.is_empty() || chosen.is_empty() {
            continue;
        }
        let position = chosen[chosen.len() / 2];
        if !cumulative[position].is_finite() {
            continue;
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let (phase_factor, phase_unit) = time_unit(mean);
        let text = format!(
            "{phase}:\nmean {} {phase_unit}\nper iteration",
            three_digits(mean * phase_factor)
        );
        let point = [(position + 1) as f64, cumulative[position] * factor];
        let span = run.x_range[1] - run.x_range[0];
        let at = if phase == "exploration" {
            [point[0] - 0.04 * span, point[1] + 0.1 * top]
        } else {
            let highest = finite_max(chosen.iter().map(|&k| cumulative[k])).unwrap_or(0.0);
            [run.x_range[1] - 0.01 * span, highest * factor + 0.04 * top]
        };
        let text_top = [at[0], at[1] + 3.0 * 14.0 * top / run.axes_height()];
        panel.marks.push(Mark::Line {
            points: vec![point, [at[0], at[1]]],
            stroke: Stroke::solid(NEUTRAL_COLOR, 0.6),
        });
        panel.marks.push(Mark::Text {
            x: Pos::Data(text_top[0]),
            y: Pos::Data(text_top[1].min(top)),
            dx: 0.0,
            dy: 10.0,
            text,
            anchor: Anchor::End,
            color: NEUTRAL_COLOR,
            size: run.text.text,
            clip: true,
        });
    }
    figure.legend.push(Key::Line {
        casing: None,
        text: format!("total run time{total_text}"),
        stroke: Stroke::solid(NEUTRAL_COLOR, run.line_width(1.8)),
        glyph: Some((
            MarkerShape::Circle,
            filled(NEUTRAL_COLOR),
            run.marker_radius(2.5),
        )),
    });
    figure.legend.extend(layer_keys);
    if let Some(key) = run.phase_key("consolidation phase") {
        figure.legend.push(key);
    }
    count_into(&mut figure, &cumulative);
    figure.rows.push(PanelRow::single(run.axes_height(), panel));
    Some(figure)
}

/// One row of `TotalTimeElapsed`: label, total seconds, and fill.
pub(crate) struct TimeRow {
    /// Row label; a line break starts a second line.
    pub(crate) label: String,
    /// Total seconds over the run.
    pub(crate) total: f64,
    /// Bar fill.
    fill: Fill,
}

/// The rows of `TotalTimeElapsed`: the top panel and the optional detail panel.
pub(crate) struct TimeRows {
    /// Rows of the top panel.
    pub(crate) top: Vec<TimeRow>,
    /// Rows of the lower panel, when the small rows get one.
    pub(crate) detail: Option<Vec<TimeRow>>,
    /// The unattributed row is among the small rows.
    pub(crate) small_unattributed: bool,
}

/// Row label of the time not attributed to a stage, in two lines, as in DesignOptPy.
const UNATTRIBUTED_ROW: &str = "time not attributed\nto a stage";

/// Return the grey row label of the summed small rows: "{s} minor stages" ("1 minor stage"),
/// with " and\ntime not attributed" when the unattributed row is among them ("time not
/// attributed\nto a stage" when it is the only one).
pub(crate) fn other_stages_label(others: usize, unattributed: bool) -> String {
    let stages = if unattributed { others - 1 } else { others };
    let name = match stages {
        0 => String::new(),
        1 => "1 minor stage".into(),
        s => format!("{s} minor stages"),
    };
    if !unattributed {
        name
    } else if name.is_empty() {
        UNATTRIBUTED_ROW.into()
    } else {
        format!("{name} and\ntime not attributed")
    }
}

/// Return the rows of `TotalTimeElapsed` under the 2 % grouping rule of the timing views.
pub(crate) fn time_rows(timing: &Timing) -> TimeRows {
    let row = |label: &str, values: &[f64], fill: Fill| TimeRow {
        label: label.into(),
        total: values.iter().sum(),
        fill,
    };
    let mut rows: Vec<TimeRow> = timing
        .ranked
        .iter()
        .enumerate()
        .map(|(index, (label, values))| {
            row(
                label,
                values,
                if index < timing.major {
                    Fill::plain(item_color(timing.slots[index]), 1.0)
                } else {
                    minor_fill()
                },
            )
        })
        .collect();
    let unattributed_major = timing.show_unattributed && timing.layer_unattributed;
    let unattributed = timing
        .show_unattributed
        .then(|| row(UNATTRIBUTED_ROW, &timing.unattributed, unattributed_fill()));
    let small_unattributed = timing.show_unattributed && !unattributed_major;
    let minor_rows: Vec<TimeRow> = rows.split_off(timing.major);
    let mut large = rows;
    let mut small = minor_rows;
    if let Some(u) = unattributed {
        if unattributed_major {
            large.push(u);
        } else {
            small.push(u);
        }
    }
    let small_sum: f64 = small.iter().map(|r| r.total).sum();
    if small.len() >= 2 && small_sum > 0.0 {
        large.push(TimeRow {
            label: other_stages_label(small.len(), small_unattributed),
            total: small_sum,
            fill: Fill::plain(PHASE_COLOR, 1.0).edged(PHASE_EDGE_COLOR, 0.5),
        });
        TimeRows {
            top: large,
            detail: Some(small),
            small_unattributed,
        }
    } else {
        large.extend(small);
        TimeRows {
            top: large,
            detail: None,
            small_unattributed,
        }
    }
}

/// Return the bar text of a total: its value in its own unit and its share of the run time.
pub(crate) fn time_text(total: f64, run_time: f64) -> String {
    let (factor, unit) = time_unit(total);
    format!(
        "{} {unit} ({})",
        three_digits(total * factor),
        percent_text(100.0 * total / run_time)
    )
}

/// Return the horizontal-bar panel of time rows on its own scale, for a data area about
/// `data_width` pixels wide.
///
/// The axis ends where the text of every bar fits beside its bar, so the bars take the whole
/// width that their texts leave, and no room is reserved twice.
fn time_panel(rows: &[TimeRow], run_time: f64, data_width: f64, sizes: FigureText) -> Panel {
    let largest = rows.iter().map(|r| r.total).fold(0.0, f64::max);
    let (factor, unit) = time_unit(largest);
    // A bar of value v with a text of w pixels (and 4 pixels before it) fits when
    // v + (w + 8) / data_width * top <= top.
    let needed = rows
        .iter()
        .map(|r| {
            let text = text_width(&crate::escape(&time_text(r.total, run_time)), sizes.text);
            let share = ((text + 8.0) / data_width.max(1.0)).min(0.8);
            r.total * factor / (1.0 - share)
        })
        .fold(0.0, f64::max);
    let top = if largest > 0.0 {
        needed.max(1.05 * largest * factor)
    } else {
        1.0
    };
    let count = rows.len();
    let ticks: Vec<(f64, String)> = rows
        .iter()
        .enumerate()
        .map(|(index, r)| ((count - 1 - index) as f64, r.label.clone()))
        .collect();
    let mut panel = Panel::new(
        AxisSpec::linear(0.0, top, &format!("total time over the run ({unit})")),
        // The stage names are categories: no tick marks.
        AxisSpec::linear(-0.6, count as f64 - 0.4, "")
            .with_ticks(TickSpec::Fixed(ticks))
            .without_tick_marks(),
    );
    panel.grid = false;
    for (index, row) in rows.iter().enumerate() {
        let y = (count - 1 - index) as f64;
        panel.marks.push(Mark::Rect {
            x: [0.0, row.total * factor],
            y: [y - 0.325, y + 0.325],
            fill: row.fill.clone(),
        });
        let text = time_text(row.total, run_time);
        panel.marks.push(Mark::Text {
            x: Pos::Data(row.total * factor),
            y: Pos::Data(y),
            dx: 4.0,
            dy: 4.5,
            text,
            anchor: Anchor::Start,
            color: VALUE_COLOR,
            size: sizes.text,
            clip: false,
        });
    }
    panel
}

/// Return the width in pixels of the widest line of the row labels of time rows.
fn label_width(rows: &[TimeRow], text: FigureText) -> f64 {
    rows.iter()
        .flat_map(|r| r.label.split('\n'))
        .map(|line| text_width(&crate::escape(line), text.axes))
        .fold(0.0, f64::max)
}

/// View 11, `TotalTimeElapsed`: the total time of each stage over the run, with a detail panel
/// for the minor stages. `None` when the stage times do not stack.
fn total_time(run: &Run<'_>, timing: &Timing) -> Option<FigureSpec> {
    if !timing.stacked || timing.aligned.is_empty() {
        return None;
    }
    let mut figure = figure(run.width, run.text);
    // The first panel title is the note of the minor stages, not a name of the figure.
    figure.options.description = "total time per stage over the run";
    let rows = time_rows(timing);
    let row_height = 30.0 * run.height_scale.max(0.8);
    let labels = label_width(&rows.top, run.text).max(
        rows.detail
            .as_deref()
            .map_or(0.0, |detail| label_width(detail, run.text)),
    );
    // The frame margins of a panel without a vertical axis label: tick labels, 23 pixels left
    // and 14 pixels right of the data area.
    let data_width = run.width - labels - 23.0 - 14.0;
    let mut top_panel = time_panel(&rows.top, timing.run_time, data_width, run.text);
    let (factor, unit) = time_unit(timing.run_time);
    top_panel.title_right = vec![format!(
        "run time {} {unit} over {} iterations",
        three_digits(timing.run_time * factor),
        run.n
    )];
    // A note, not a title: the general text size, in the neutral color.
    top_panel.title_right_size = Some(run.text.text);
    figure.rows.push(PanelRow::single(
        (rows.top.len() as f64 + 0.4) * row_height,
        top_panel,
    ));
    if let Some(detail) = &rows.detail {
        let mut panel = time_panel(detail, timing.run_time, data_width, run.text);
        panel.title_left = format!(
            "minor stages (each < 2 % of the run){}, summed in the grey bar above",
            if rows.small_unattributed {
                " and time not attributed"
            } else {
                ""
            }
        );
        // The title starts at the left edge of the axes, right of the row labels.
        let room =
            run.width - 50.0 - label_width(&rows.top, run.text).max(label_width(detail, run.text));
        // A note, not a title: the general text size, in the neutral color, below the weight
        // of the axis labels.
        let size = run.text.text;
        panel.title_left_size = Some(size);
        panel.title_left_color = Some(NEUTRAL_COLOR);
        // The note breaks after its comma first, so each clause stays whole, as in DesignOptPy.
        let lines = crate::sso_frame::clause_lines(&panel.title_left, room.max(120.0), size).0;
        panel.title_left = lines.join("\n");
        figure.rows.push(PanelRow {
            gap: 6.0,
            ..PanelRow::single((detail.len() as f64 + 0.4) * row_height, panel)
        });
    }
    for (_, values) in &timing.aligned {
        count_into(&mut figure, values);
    }
    Some(figure)
}

#[cfg(test)]
#[path = "../tests/private/sso_metric_series.rs"]
mod sso_metric_series;
