// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-panel figure frame of the SSO run-history, comparison, and region-evolution views.

use crate::fonts::text_width;
use crate::frame::{
    GlyphPaint, LegendGrid, Ticks, column_groups, dashed_key_span, glyph_svg, handle_center,
    line_color, scale_by_power_of_ten,
};
use crate::style::{
    AXIS, BACKGROUND, FONT_FAMILY, FigureColumn, FigureShape, GOLDEN_RATIO, GRID, GRID_PIXELS,
    LEGEND_COLUMN_GAP, LEGEND_HANDLE_GAP, LEGEND_HANDLE_LENGTH, LEGEND_LINE_STEP, MUTED_TEXT,
    MarkerShape, SPINE_PIXELS, TEXT, hex, nearest_shape_height,
};
use crate::{Axis, FigureText, Result, SvgPlot, TextInterpreter, invalid, label_markup};
use std::borrow::Cow;
use std::fmt::Write;

/// Text sizes of the frame in pixels, from the categories of a [`FigureText`]: tick labels take
/// the axes size (the size of the root group), legend entries and notes the legend size, panel
/// titles, row headings, and axis labels the label size, and the figure title the title size.
/// A panel title is never smaller than an axis label.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameText {
    /// Tick labels of every axis.
    ticks: f64,
    /// Legend entries.
    legend: f64,
    /// Height of one legend row (see [`FigureText::legend_row`]).
    legend_row: f64,
    /// Panel titles and row headings.
    caption: f64,
    /// Axis labels.
    label: f64,
    /// Figure title.
    title: f64,
    /// Caption notes and the count note.
    note: f64,
    /// Markup rule of the texts of the caller: titles, labels, legend entries, and notes.
    interpreter: TextInterpreter,
}

impl FrameText {
    /// Return the frame sizes for the text categories of `text`.
    pub(crate) fn of(text: FigureText) -> Self {
        Self {
            ticks: text.axes,
            legend: text.legend,
            legend_row: text.legend_row(),
            caption: text.label,
            label: text.label,
            title: text.title,
            note: text.legend,
            interpreter: text.interpreter,
        }
    }

    /// Escape a text of the caller and apply the markup of the interpreter (see [`label_markup`]).
    fn markup(self, text: &str) -> String {
        label_markup(text, self.interpreter)
    }
}

/// Escape a tick label and write its powers ("10^3") as superscripts. Tick labels are numbers
/// that the frame writes, so their markup does not depend on the interpreter.
pub(crate) fn tick_markup(text: &str) -> String {
    label_markup(text, TextInterpreter::Tex)
}

/// Tick rule of one axis.
#[derive(Clone, Debug, Default)]
pub(crate) enum TickSpec {
    /// About one tick per 70 (horizontal) or 45 (vertical) pixels at nice values.
    #[default]
    Auto,
    /// Nice integer ticks, for iterations.
    Integer,
    /// Ticks at the given values with the given labels.
    Fixed(Vec<(f64, String)>),
}

/// One axis of a panel.
#[derive(Clone, Debug)]
pub(crate) struct AxisSpec {
    /// Lower limit. A logarithmic axis needs a positive limit.
    pub(crate) low: f64,
    /// Upper limit, above `low`.
    pub(crate) high: f64,
    /// Map `log10` of the values linearly. A value that is not positive then has no place on the
    /// axis and breaks its line, as a NaN does.
    pub(crate) log: bool,
    /// Axis label, plain text; empty for none. A line break starts a second line.
    pub(crate) label: String,
    /// Tick rule.
    pub(crate) ticks: TickSpec,
    /// Write the tick labels (false for upper panels of a stack).
    pub(crate) tick_labels: bool,
    /// Draw the tick marks (false for category axes, such as the stage names of bar rows).
    pub(crate) tick_marks: bool,
}

impl AxisSpec {
    /// Return a linear axis with automatic ticks and labels.
    pub(crate) fn linear(low: f64, high: f64, label: &str) -> Self {
        let (low, high) = ordered(low, high);
        Self {
            low,
            high,
            log: false,
            label: label.into(),
            ticks: TickSpec::Auto,
            tick_labels: true,
            tick_marks: true,
        }
    }

    /// Return a logarithmic axis over positive limits.
    pub(crate) fn log(low: f64, high: f64, label: &str) -> Self {
        let low = if low.is_finite() && low > 0.0 {
            low
        } else {
            1e-3
        };
        let high = if high.is_finite() && high > low {
            high
        } else {
            low * 10.0
        };
        Self {
            low,
            high,
            log: true,
            label: label.into(),
            ticks: TickSpec::Auto,
            tick_labels: true,
            tick_marks: true,
        }
    }

    /// Return this axis with another tick rule.
    pub(crate) fn with_ticks(mut self, ticks: TickSpec) -> Self {
        self.ticks = ticks;
        self
    }

    /// Return this axis without tick labels.
    pub(crate) fn unlabeled(mut self) -> Self {
        self.tick_labels = false;
        self
    }

    /// Return this axis without tick marks; its tick labels stay.
    pub(crate) fn without_tick_marks(mut self) -> Self {
        self.tick_marks = false;
        self
    }

    /// Return the axis fraction of a value, or `None` when the value has no place on the axis
    /// (nonfinite, or not positive on a logarithmic axis).
    pub(crate) fn fraction(&self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        if self.log {
            (value > 0.0).then(|| {
                (value.log10() - self.low.log10()) / (self.high.log10() - self.low.log10())
            })
        } else {
            Some(
                Axis {
                    low: self.low,
                    high: self.high,
                }
                .fraction(value),
            )
        }
    }

    /// Return the tick values and labels of the axis for about `count` ticks.
    pub(crate) fn ticks(&self, count: usize) -> Vec<(f64, String)> {
        match &self.ticks {
            TickSpec::Fixed(ticks) => ticks
                .iter()
                .filter(|(value, _)| {
                    *value >= self.low - 1e-9 * (self.high - self.low).abs()
                        && *value <= self.high + 1e-9 * (self.high - self.low).abs()
                })
                .cloned()
                .collect(),
            _ if self.log => log_ticks(self.low, self.high, count),
            spec => {
                let axis = Axis {
                    low: self.low,
                    high: self.high,
                };
                let integer = matches!(spec, TickSpec::Integer);
                let mut ticks = Ticks::new(axis, count, integer);
                // At least three ticks: two ticks give a range, not a readable scale. A finer
                // step comes from a larger requested count.
                let mut wanted = count;
                while ticks.values.len() < 3 && wanted < count + 8 {
                    wanted += 1;
                    ticks = Ticks::new(axis, wanted, integer);
                }
                fixed_ticks(ticks)
            }
        }
    }
}

/// Return the values and labels of linear [`Ticks`] for a [`TickSpec::Fixed`] axis, whose labels
/// [`tick_markup`] converts as label text.
///
/// A shared power-of-ten factor is written into each label, so every panel of a stack reads
/// alone. The two end labels of the fallback of [`Ticks::new`] (no tick step fits) are SVG
/// markup for the frame; they are written again as plain number text, which the conversion
/// writes with a superscript power instead of escaping the markup.
pub(crate) fn fixed_ticks(ticks: Ticks) -> Vec<(f64, String)> {
    let factor = ticks.factor.is_some();
    // Only the fallback of `Ticks::new` has no label decimals.
    let fallback = ticks.decimals.is_none();
    ticks
        .values
        .into_iter()
        .zip(ticks.labels)
        .map(|(value, label)| {
            if factor {
                (value, crate::sso_text::math_number(value))
            } else if fallback {
                (value, crate::field::number_text(value))
            } else {
                (value, label)
            }
        })
        .collect()
}

/// Return `(low, high)` in increasing order with a positive span.
fn ordered(low: f64, high: f64) -> (f64, f64) {
    let (low, high) = if low.is_finite() && high.is_finite() {
        (low.min(high), low.max(high))
    } else {
        (0.0, 1.0)
    };
    if high > low {
        (low, high)
    } else {
        let margin = (low.abs() * 0.05).max(1.0);
        (low - margin, high + margin)
    }
}

/// Return the ticks of a logarithmic axis: the decades inside the range whose exponents are
/// multiples of a stride of 1, 2, or 5 times a power of ten, the smallest that keeps at most
/// `count` decades and at least two (as the point views), and the 2 and 5 multiples when fewer
/// than three decades fit. Labels write `10^k` (drawn as a superscript)
/// for decades outside `[0.001, 10 000)` and plain numbers otherwise.
fn log_ticks(low: f64, high: f64, count: usize) -> Vec<(f64, String)> {
    let first = low.log10().floor() as i32;
    let last = high.log10().ceil() as i32;
    let mut ticks = Vec::new();
    let decades = (first..=last)
        .filter(|&k| {
            let v = scale_by_power_of_ten(1.0, k);
            v >= low * (1.0 - 1e-9) && v <= high * (1.0 + 1e-9)
        })
        .count();
    // The smallest stride of 1, 2, or 5 times a power of ten that keeps at most `count` decades,
    // and at least two. Exponents at multiples of the stride give a round anchor: 10^0, 10^-2,
    // 10^-4, never 10^1, 10^-2, 10^-5.
    let kept = |stride: i32| {
        (first..=last)
            .filter(|&k| {
                let v = scale_by_power_of_ten(1.0, k);
                k.rem_euclid(stride) == 0 && v >= low * (1.0 - 1e-9) && v <= high * (1.0 + 1e-9)
            })
            .count()
    };
    let mut stride = 1;
    for candidate in (0..9).flat_map(|power| [2, 5, 10].map(|factor| factor * 10i32.pow(power))) {
        if kept(stride) <= count.max(2) || kept(candidate) < 2 {
            break;
        }
        stride = candidate;
    }
    for k in (first..=last).filter(|k| k.rem_euclid(stride) == 0) {
        let multiples: &[f64] = if decades < 3 {
            &[1.0, 2.0, 5.0]
        } else {
            &[1.0]
        };
        for &m in multiples {
            let value = scale_by_power_of_ten(m, k);
            if value >= low * (1.0 - 1e-9) && value <= high * (1.0 + 1e-9) {
                let text = if (-3..4).contains(&k) {
                    crate::sso_text::math_number(value)
                } else if m == 1.0 {
                    format!("10^{k}")
                } else {
                    format!("{m:.0}×10^{k}")
                };
                ticks.push((value, text));
            }
        }
    }
    if ticks.len() < 2 {
        ticks = vec![
            (low, crate::sso_text::math_number(low)),
            (high, crate::sso_text::math_number(high)),
        ];
    }
    ticks
}

/// Line paint: color, width in pixels, dash lengths in pixels (empty: solid), and opacity.
#[derive(Clone, Debug)]
pub(crate) struct Stroke {
    /// Line color.
    pub(crate) color: [u8; 3],
    /// Width in pixels.
    pub(crate) width: f64,
    /// Dash and gap lengths in pixels; empty draws a solid line.
    pub(crate) dash: Vec<f64>,
    /// Opacity in `[0, 1]`.
    pub(crate) opacity: f64,
    /// Draw the color exactly; otherwise a light color is drawn in a darker shade for contrast.
    pub(crate) exact: bool,
}

impl Stroke {
    /// Return a solid opaque line; a light color is drawn in a darker shade.
    pub(crate) fn solid(color: [u8; 3], width: f64) -> Self {
        Self {
            color,
            width,
            dash: Vec::new(),
            opacity: 1.0,
            exact: false,
        }
    }

    /// Return a solid opaque line in exactly this color, such as a white under-stroke.
    pub(crate) fn exact(color: [u8; 3], width: f64) -> Self {
        Self {
            exact: true,
            ..Self::solid(color, width)
        }
    }

    /// Return this line with a dash pattern in pixels.
    pub(crate) fn dashed(mut self, dash: &[f64]) -> Self {
        self.dash = dash.to_vec();
        self
    }

    /// Return this line with an opacity.
    pub(crate) fn faded(mut self, opacity: f64) -> Self {
        self.opacity = opacity;
        self
    }

    /// Return the SVG stroke attributes of the line.
    fn attributes(&self) -> String {
        let mut text = format!(
            " stroke=\"{}\" stroke-width=\"{:.2}\"",
            hex(if self.exact {
                self.color
            } else {
                line_color(self.color)
            }),
            self.width
        );
        if !self.dash.is_empty() {
            let dash: Vec<String> = self.dash.iter().map(|v| format!("{v:.2}")).collect();
            write!(text, " stroke-dasharray=\"{}\"", dash.join(" ")).unwrap();
        }
        if self.opacity < 1.0 {
            write!(text, " stroke-opacity=\"{:.2}\"", self.opacity).unwrap();
        }
        text
    }
}

/// Dash pattern of "before trimming" lines, in pixels.
pub(crate) const DASHED: [f64; 2] = [5.5, 3.0];
/// Dot pattern of reference lines, in pixels.
pub(crate) const DOTTED: [f64; 2] = [1.3, 2.6];

/// Hatch of a filled area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hatch {
    /// Forward diagonal lines ("//").
    Forward,
    /// Dots ("..").
    Dots,
    /// Crossed diagonal lines ("xx").
    Crossed,
    /// Dense forward diagonal lines ("////").
    Dense,
}

impl Hatch {
    /// Return the hatch of a stage by its color cycle (`slot / ITEM_COLORS.len()`): none, `//`,
    /// `..`, `xx`.
    pub(crate) fn of_group(group: usize) -> Option<Self> {
        [
            None,
            Some(Self::Forward),
            Some(Self::Dots),
            Some(Self::Crossed),
        ][group % 4]
    }

    /// Short identifier of the hatch in pattern ids.
    fn id(self) -> &'static str {
        match self {
            Self::Forward => "f",
            Self::Dots => "d",
            Self::Crossed => "x",
            Self::Dense => "n",
        }
    }
}

/// Area paint: fill color and opacity, optional hatch (in `hatch_color`), and optional edge.
#[derive(Clone, Debug)]
pub(crate) struct Fill {
    /// Fill color; `None` leaves the inside empty.
    pub(crate) color: Option<[u8; 3]>,
    /// Fill opacity in `[0, 1]`.
    pub(crate) opacity: f64,
    /// Optional hatch drawn over the fill.
    pub(crate) hatch: Option<Hatch>,
    /// Color of the hatch lines.
    pub(crate) hatch_color: [u8; 3],
    /// Optional edge line.
    pub(crate) edge: Option<Stroke>,
}

impl Fill {
    /// Return a plain fill without hatch or edge.
    pub(crate) fn plain(color: [u8; 3], opacity: f64) -> Self {
        Self {
            color: Some(color),
            opacity,
            hatch: None,
            hatch_color: BLACKISH,
            edge: None,
        }
    }

    /// Return this fill with an edge.
    pub(crate) fn edged(mut self, color: [u8; 3], width: f64) -> Self {
        self.edge = Some(Stroke::solid(color, width));
        self
    }

    /// Return this fill with a hatch in a color.
    pub(crate) fn hatched(mut self, hatch: Option<Hatch>, color: [u8; 3]) -> Self {
        self.hatch = hatch;
        self.hatch_color = color;
        self
    }
}

/// Dark grey of hatch lines on light fills.
const BLACKISH: [u8; 3] = [0x55, 0x55, 0x55];

/// A coordinate of a text or a strip: a data value or a fraction of the axes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Pos {
    /// Data coordinate.
    Data(f64),
    /// Fraction of the panel axis from its lower (left or bottom) end.
    Frac(f64),
}

/// Text anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Anchor {
    /// Text starts at the position.
    Start,
    /// Text is centered on the position.
    Middle,
    /// Text ends at the position.
    End,
}

impl Anchor {
    /// SVG name of the anchor.
    fn svg(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Middle => "middle",
            Self::End => "end",
        }
    }
}

/// One drawing primitive of a panel, in data coordinates.
#[derive(Clone, Debug)]
pub(crate) enum Mark {
    /// Connected line; a point without a place on the axes breaks it.
    Line {
        points: Vec<[f64; 2]>,
        stroke: Stroke,
    },
    /// One glyph per point with a place on the axes.
    Glyphs {
        points: Vec<[f64; 2]>,
        shape: MarkerShape,
        radius: f64,
        paint: GlyphPaint,
    },
    /// Closed polygon.
    Polygon { points: Vec<[f64; 2]>, fill: Fill },
    /// Rectangle between two data corners.
    Rect {
        x: [f64; 2],
        y: [f64; 2],
        fill: Fill,
    },
    /// Vertical band from `x[0]` to `x[1]` between two axes fractions of the height.
    Span {
        x: [f64; 2],
        y: [f64; 2],
        fill: Fill,
    },
    /// Horizontal line at `y` between two horizontal positions.
    HLine { y: f64, x: [Pos; 2], stroke: Stroke },
    /// Vertical line at `x` over the full height.
    VLine { x: f64, stroke: Stroke },
    /// Text; a line break starts a new line below. `dx` and `dy` shift it in pixels (right and
    /// down positive).
    Text {
        x: Pos,
        y: Pos,
        dx: f64,
        dy: f64,
        text: String,
        anchor: Anchor,
        color: [u8; 3],
        size: f64,
        clip: bool,
    },
    /// Upward arrow whose head touches the top edge at `x`, for a value above the axis.
    Arrow { x: f64, color: [u8; 3] },
    /// Bracket under the top edge from `x[0]` to `x[1]` with one upward arrow at its middle, for
    /// many values above the axis at neighboring positions.
    Bracket { x: [f64; 2], color: [u8; 3] },
    /// Downward arrow whose head touches the bottom edge at `x`, for a value below the axis.
    ArrowBelow { x: f64, color: [u8; 3] },
    /// Bracket over the bottom edge from `x[0]` to `x[1]` with one downward arrow at its middle,
    /// for many values below the axis at neighboring positions.
    BracketBelow { x: [f64; 2], color: [u8; 3] },
    /// Small open arrowheads that give the direction of path segments, each in its own color.
    /// A head starts at the middle of its segment and moves toward either end to avoid
    /// markers and other segments. A segment without room gets no head.
    Heads {
        segments: Vec<([[f64; 2]; 2], [u8; 3])>,
        avoid: Vec<[f64; 2]>,
        clear: f64,
    },
    /// Callouts: each text names one point of `path` (by its index) and stands away from it with
    /// a thin leader to a ring of radius `ring` pixels around the point. The placement runs after
    /// the layout, at the drawn size; see [`place_callouts`].
    Callouts {
        items: Vec<(usize, String)>,
        path: Vec<[f64; 2]>,
        ring: f64,
        marker: f64,
        size: f64,
        color: [u8; 3],
    },
    /// Open ring of a radius in pixels around a data point.
    Ring {
        point: [f64; 2],
        radius: f64,
        color: [u8; 3],
    },
    /// Triangles filled as one shape, so shared edges do not add opacity.
    Triangles {
        triangles: Vec<[[f64; 2]; 3]>,
        fill: Fill,
    },
    /// Separate straight segments in one stroke.
    Segments {
        segments: Vec<[[f64; 2]; 2]>,
        stroke: Stroke,
    },
    /// Draws nothing. The marks after it lie above the glyphs of the panel, which otherwise lie
    /// above every other mark, clipped to the data area: for example the centerline of a box
    /// outline that must stay continuous over dense markers. Use it after the last glyph mark.
    Raise,
}

/// Top axis with its own tick labels at horizontal data positions, such as a cost axis.
#[derive(Clone, Debug)]
pub(crate) struct TopAxis {
    /// Tick positions in horizontal data coordinates and their labels.
    pub(crate) ticks: Vec<(f64, String)>,
    /// Axis label above the tick labels.
    pub(crate) label: String,
}

/// One panel: axes and marks.
#[derive(Clone, Debug)]
pub(crate) struct Panel {
    /// Horizontal axis.
    pub(crate) x: AxisSpec,
    /// Vertical axis.
    pub(crate) y: AxisSpec,
    /// Optional right axis with its own range over the same height.
    pub(crate) right: Option<AxisSpec>,
    /// Optional top axis.
    pub(crate) top: Option<TopAxis>,
    /// Title at the left above the panel; empty for none.
    pub(crate) title_left: String,
    /// Text size of the left title in pixels; `None` keeps the panel caption size (see
    /// [`FrameText`]).
    pub(crate) title_left_size: Option<f64>,
    /// Color of the left title; `None` keeps the figure text color.
    pub(crate) title_left_color: Option<[u8; 3]>,
    /// Title at the right above the panel; one entry per line.
    pub(crate) title_right: Vec<String>,
    /// Color of the right title.
    pub(crate) title_right_color: [u8; 3],
    /// Text size of the right title in pixels; `None` keeps the panel caption size (see
    /// [`FrameText`]).
    pub(crate) title_right_size: Option<f64>,
    /// Drawing primitives in drawing order.
    pub(crate) marks: Vec<Mark>,
    /// Draw two diagonal strokes on the bottom edge (upper panel of an axis break).
    pub(crate) break_bottom: bool,
    /// Draw two diagonal strokes on the top edge (lower panel of an axis break).
    pub(crate) break_top: bool,
    /// Extra right margin in pixels, for direct labels or the side key beside the axes.
    pub(crate) right_room: f64,
    /// Legend entries in one column right of the axes, centered on its height, one legend row
    /// apart; empty for none. The view gives the panel the room for them in `right_room` and
    /// `min_height`.
    pub(crate) side_key: Vec<Key>,
    /// Draw horizontal grid lines at the vertical ticks.
    pub(crate) grid: bool,
    /// Draw vertical grid lines at the horizontal ticks.
    pub(crate) vertical_grid: bool,
    /// Keep the data area square: it shrinks to the largest square that fits its place and is
    /// centered there, so equal axis ranges get equal screen lengths.
    pub(crate) square: bool,
    /// Text size of the axis labels in pixels; `None` keeps the axis-label size of the figure
    /// text (see [`FrameText`]: 15/16 of the label size, 15 pixels by default).
    pub(crate) label_size: Option<f64>,
    /// Text color of the axis labels; `None` keeps the figure text color.
    pub(crate) label_color: Option<[u8; 3]>,
    /// Smallest data height in pixels that the content of the panel needs, such as its stack of
    /// line-end names ([`label_stack_height`]); 0 for none. [`render`] keeps the row of the panel
    /// at least this high: a fitted shape frame ([`shape_frame`]) scales all its rows, and takes
    /// a taller shape when the stack needs more room.
    pub(crate) min_height: f64,
    /// Where the vertical axis label is centered (see [`LabelCenter`]).
    pub(crate) label_center: LabelCenter,
    /// Color and width in pixels of a line on the top and right edges of the data area where no
    /// axis is drawn; `None` for none. A fill that reaches those edges, such as the band outside
    /// the design space, then has the outline of its legend key.
    pub(crate) edge: Option<([u8; 3], f64)>,
}

/// Where a panel centers its vertical axis label. A label that names more than one panel stands
/// at the middle of them, so the reader relates it to all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LabelCenter {
    /// The middle of the panel. This is the default.
    #[default]
    Own,
    /// The gap between this panel and the same-column panel of the next row: the shared label of
    /// an even stack of panels then sits at the middle of the stack.
    GapBelow,
    /// The middle of the union of this panel and the same-column panel of the row above: the
    /// label of a broken axis (an upper strip above this main panel) names both parts.
    WithRowAbove,
}

impl Panel {
    /// Return a panel over two axes without marks.
    pub(crate) fn new(x: AxisSpec, y: AxisSpec) -> Self {
        Self {
            x,
            y,
            right: None,
            top: None,
            title_left: String::new(),
            title_left_size: None,
            title_left_color: None,
            title_right: Vec::new(),
            title_right_color: crate::style::NEUTRAL_COLOR,
            title_right_size: None,
            marks: Vec::new(),
            break_bottom: false,
            break_top: false,
            right_room: 0.0,
            side_key: Vec::new(),
            grid: true,
            vertical_grid: true,
            square: false,
            label_size: None,
            label_color: None,
            min_height: 0.0,
            label_center: LabelCenter::Own,
            edge: None,
        }
    }

    /// Return the text size of the axis labels in pixels: the panel size, else the axis-label
    /// size of `text`.
    fn axis_label_size(&self, text: FrameText) -> f64 {
        self.label_size.unwrap_or(text.label)
    }

    /// Return the SVG attributes of an axis label: its size and, when set, its color.
    fn axis_label_attributes(&self, text: FrameText) -> String {
        let mut attributes = format!(" font-size=\"{}\"", size_text(self.axis_label_size(text)));
        if let Some(color) = self.label_color {
            write!(attributes, " fill=\"{}\"", hex(color)).unwrap();
        }
        attributes
    }
}

/// Return a text size for an SVG attribute: at most two decimals, without trailing zeros, so the
/// default sizes keep their text (15, not 15.00).
fn size_text(size: f64) -> String {
    let text = format!("{size:.2}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// One row of panels; the panels share the row width in proportion to `weights`.
#[derive(Clone, Debug)]
pub(crate) struct PanelRow {
    /// Data-area height in pixels.
    pub(crate) height: f64,
    /// Panels from left to right.
    pub(crate) panels: Vec<Panel>,
    /// Relative widths; empty gives equal widths.
    pub(crate) weights: Vec<f64>,
    /// Extra space above the row, in pixels.
    pub(crate) gap: f64,
    /// Text above the row, such as a method block title; empty for none.
    pub(crate) heading: String,
}

impl PanelRow {
    /// Return a row with one panel.
    pub(crate) fn single(height: f64, panel: Panel) -> Self {
        Self {
            height,
            panels: vec![panel],
            weights: Vec::new(),
            gap: 0.0,
            heading: String::new(),
        }
    }
}

/// One legend entry. Every handle is [`LEGEND_HANDLE_LENGTH`] legend sizes long, so the texts
/// of a legend column align. A glyph takes the radius of the glyphs that it keys in the panels,
/// so the key and the data look alike; a key draws one glyph (see [`handle_center`]).
#[derive(Clone, Debug)]
pub(crate) enum Key {
    /// A short line with an optional glyph at its middle: shape, paint, and radius in pixels. A
    /// `casing` is a wider line under it, for a light line that the plot draws on a darker one.
    Line {
        text: String,
        stroke: Stroke,
        casing: Option<Stroke>,
        glyph: Option<(MarkerShape, GlyphPaint, f64)>,
    },
    /// A glyph alone, of `radius` pixels.
    Glyph {
        text: String,
        shape: MarkerShape,
        paint: GlyphPaint,
        radius: f64,
    },
    /// A short line with a small open arrowhead at its middle, pointing right: the key of a path
    /// with [`Mark::Heads`]. With `late`, the line is two-tone, the stroke color left of the head
    /// and `late` right of it, and the head is a middle grey: the key of a path that darkens from
    /// early to late iterations.
    Arrow {
        text: String,
        stroke: Stroke,
        late: Option<[u8; 3]>,
    },
    /// A filled patch.
    Patch { text: String, fill: Fill },
    /// Adjoining patches that share the width of one patch, one per fill: one key for the same
    /// mark in several item colors.
    Swatches { text: String, fills: Vec<Fill> },
    /// Text alone, such as a group header.
    Header { text: String },
    /// Start a new legend row.
    Break,
}

impl Key {
    /// Return the escaped markup of the entry text with the markup rule of `text`, or `None` for
    /// a break.
    fn markup(&self, text: FrameText) -> Option<String> {
        match self {
            Self::Line { text: entry, .. }
            | Self::Arrow { text: entry, .. }
            | Self::Glyph { text: entry, .. }
            | Self::Patch { text: entry, .. }
            | Self::Swatches { text: entry, .. }
            | Self::Header { text: entry } => Some(text.markup(entry)),
            Self::Break => None,
        }
    }

    /// Return the width of the entry handle in pixels at the legend size of `text`: the legend
    /// handle length; a header has no handle and no gap before its text.
    fn handle_width(&self, text: FrameText) -> f64 {
        match self {
            Self::Header { .. } | Self::Break => -LEGEND_HANDLE_GAP * text.legend,
            _ => LEGEND_HANDLE_LENGTH * text.legend,
        }
    }

    /// Return the left edge of the entry text in pixels for a handle at `x`.
    fn text_left(&self, x: f64, text: FrameText) -> f64 {
        x + self.handle_width(text) + LEGEND_HANDLE_GAP * text.legend
    }
}

/// A complete figure as data: a legend above the panels, rows of panels, and caption notes below
/// them. Each [`Panel`] holds its axes, titles, and [`Mark`] primitives in data coordinates.
#[derive(Clone, Debug)]
pub(crate) struct FigureSpec {
    /// Figure width in pixels.
    pub(crate) width: f64,
    /// Title above the legend; empty for none.
    pub(crate) title: String,
    /// Legend entries above the panels.
    pub(crate) legend: Vec<Key>,
    /// Panel rows from top to bottom.
    pub(crate) rows: Vec<PanelRow>,
    /// Caption notes below the panels, plain text; each wraps at word boundaries.
    pub(crate) notes: Vec<String>,
    /// Plural noun of the counted records in the count note; empty for no count note line (the
    /// view then names its omitted values in its own notes). The counts stay in the result.
    pub(crate) items: &'static str,
    /// Finite records drawn.
    pub(crate) plotted: usize,
    /// Records omitted as nonfinite.
    pub(crate) skipped: usize,
    /// Total figure height in pixels; the data heights of the rows grow or shrink in proportion
    /// to their own heights to reach it, each to at least 60 pixels and at least the
    /// [`Panel::min_height`] of its panels (so a figure whose text leaves less room is taller than
    /// this height). `None` keeps the row heights.
    pub(crate) fixed_height: Option<f64>,
    /// Text sizes and interpreter of the figure. Views with [`crate::FigureOptions`] fill it from
    /// their options; the SSO run-history views use [`FigureText::STANDARD`].
    pub(crate) text: FigureText,
    /// Layout choices; the default keeps the legend above the panels and the count note.
    pub(crate) options: FrameOptions,
}

/// Layout choices of a [`FigureSpec`]. The default draws the legend as a centered grid above the
/// panels (see [`legend_grids`]) and caller texts with the markup of the interpreter only.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrameOptions {
    /// Draw the legend as one left-aligned column at the right of the panels, centered on them,
    /// instead of rows above them. The caller breaks long entry texts into lines, because the
    /// column is as wide as its widest entry.
    pub(crate) legend_beside: bool,
    /// Column count of each legend grid, whose columns are groups; a grid wider than the figure
    /// lists its groups one after the other (see [`legend_grids`]). `None` takes the most columns
    /// that fit the width.
    pub(crate) legend_columns: Option<usize>,
    /// Root `<title>` of the SVG for a figure without a title; empty takes the first panel title
    /// or the axis names. A view whose first panel title is a note sets it.
    pub(crate) description: &'static str,
}

impl FigureSpec {
    /// Return the width of the legend column of [`FrameOptions::legend_beside`] in pixels, 0
    /// for a legend above the panels or without entries.
    fn beside_width(&self, text: FrameText) -> f64 {
        if !self.options.legend_beside || self.legend.is_empty() {
            return 0.0;
        }
        // The widest entry and a margin on each side.
        let widest = self
            .legend
            .iter()
            .map(|key| key_width(key, text))
            .fold(0.0, f64::max);
        widest + 16.0
    }

    /// Return whether the count note is drawn: only when a record is omitted as nonfinite (see
    /// [`crate::frame::CountNote`]), and never for a figure without counted items.
    fn count_note_shown(&self) -> bool {
        !self.items.is_empty() && self.skipped > 0
    }

    /// Return the legend grids: one column for a legend beside the panels, else the grids of
    /// [`legend_grids`] at the figure width.
    fn legend_layout(&self, text: FrameText) -> Vec<LegendGrid> {
        let columns = if self.options.legend_beside {
            Some(1)
        } else {
            self.options.legend_columns
        };
        legend_grids(&self.legend, self.width - 32.0, columns, text)
    }
}

/// Screen rectangle of a panel data area.
#[derive(Clone, Copy, Debug)]
struct Rect {
    left: f64,
    top: f64,
    width: f64,
    height: f64,
}

/// Return the number of text lines of a label.
fn lines(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.split('\n').count()
    }
}

/// Return the widest tick label of an axis in pixels, at the tick-label size of `text`. A label
/// with line breaks counts its widest line.
fn tick_width(axis: &AxisSpec, count: usize, text: FrameText) -> f64 {
    if !axis.tick_labels {
        return 0.0;
    }
    axis.ticks(count)
        .iter()
        .flat_map(|(_, label)| label.split('\n'))
        .map(|line| text_width(&tick_markup(line), text.ticks))
        .fold(0.0, f64::max)
}

/// Return the vertical tick count (bins) of a data area of `height` pixels, by the rule of
/// Matplotlib's `AutoLocator`: one bin per two tick-label sizes of length, from 1 to 9.
fn vertical_count(height: f64, text: FrameText) -> usize {
    ((height / (2.0 * text.ticks)).floor() as usize).clamp(1, 9)
}

/// Return the horizontal tick count (bins) of a data area of `width` pixels, by the rule of
/// Matplotlib's `AutoLocator`: one bin per three tick-label sizes of length, from 1 to 9.
fn horizontal_count(width: f64, text: FrameText) -> usize {
    ((width / (3.0 * text.ticks)).floor() as usize).clamp(1, 9)
}

/// Return the left margin of a panel with the text sizes of `text`: tick labels and axis label.
pub(crate) fn left_margin(panel: &Panel, height: f64, text: FrameText) -> f64 {
    let ticks = tick_width(&panel.y, vertical_count(height, text), text);
    8.0 + if ticks > 0.0 { ticks + 9.0 } else { 0.0 }
        + lines(&panel.y.label) as f64 * (panel.axis_label_size(text) + 4.0)
        + 6.0
}

/// Return the right margin of a panel with the text sizes of `text`: right axis and room for
/// direct labels.
pub(crate) fn right_margin(panel: &Panel, height: f64, text: FrameText) -> f64 {
    let axis = panel.right.as_ref().map_or(0.0, |right| {
        tick_width(right, vertical_count(height, text), text)
            + 9.0
            + lines(&right.label) as f64 * (panel.axis_label_size(text) + 4.0)
            + 4.0
    });
    14.0 + axis + panel.right_room
}

/// Return the figure with each left panel title that is wider than its panel fitted to it, or
/// `None` when every title fits.
///
/// The room of a title is the data width of its panel (the side of a square panel) less the
/// right title. A title that is too wide first wraps onto two lines at a space (a mathematics
/// span stays whole); every title of the same panel column then wraps too, so the titles of
/// one column have one form. When the wrapped title is still too wide, it shrinks
/// until its widest line fits, to at least
/// [`MINIMUM_TEXT_SIZE`](crate::style::MINIMUM_TEXT_SIZE) points; a smaller title would not be
/// legible, so it then passes its panel. A title with its own line breaks or size keeps them.
fn fit_panel_titles(figure: &FigureSpec) -> Option<FigureSpec> {
    let text = FrameText::of(figure.text);
    let content = figure.width - figure.beside_width(text);
    let single = |row: &PanelRow| row.panels.len() == 1;
    let shared = |margin: fn(&Panel, f64, FrameText) -> f64| {
        figure
            .rows
            .iter()
            .filter(|row| single(row))
            .map(|row| margin(&row.panels[0], row.height, text))
            .fold(0.0, f64::max)
    };
    let (shared_left, shared_right) = (shared(left_margin), shared(right_margin));
    let smallest = crate::style::MINIMUM_TEXT_SIZE * crate::style::PIXELS_PER_POINT;
    let size = text.caption;
    let widest = |lines: &[String], size: f64| {
        lines
            .iter()
            .map(|line| text_width(&text.markup(line), size))
            .fold(0.0, f64::max)
    };
    // First pass: the room of every title that may wrap, and the columns with a title that is
    // too wide.
    let mut rooms: Vec<(usize, usize, f64)> = Vec::new();
    let mut wraps: Vec<bool> = Vec::new();
    for (row_index, row) in figure.rows.iter().enumerate() {
        let total = if row.weights.len() == row.panels.len() {
            row.weights.iter().sum::<f64>()
        } else {
            row.panels.len() as f64
        }
        .max(f64::MIN_POSITIVE);
        for (index, panel) in row.panels.iter().enumerate() {
            if panel.title_left.is_empty()
                || panel.title_left.contains('\n')
                || panel.title_left_size.is_some()
            {
                continue;
            }
            let weight = row.weights.get(index).copied().unwrap_or(1.0);
            let (left, right) = if single(row) {
                (shared_left, shared_right)
            } else {
                (
                    left_margin(panel, row.height, text),
                    right_margin(panel, row.height, text),
                )
            };
            // The title starts at the data area and leaves room for the right title. A square
            // panel is as wide as its side (see `draw`).
            let data = (content * weight / total - left - right).max(20.0);
            let side = if panel.square {
                data.min(row.height)
            } else {
                data
            };
            let right_title = panel
                .title_right
                .iter()
                .map(|line| text_width(&text.markup(line), size) + 8.0)
                .fold(0.0, f64::max);
            let room = side - right_title;
            if room <= 0.0 {
                continue;
            }
            if wraps.len() <= index {
                wraps.resize(index + 1, false);
            }
            wraps[index] |= widest(std::slice::from_ref(&panel.title_left), size) > room;
            rooms.push((row_index, index, room));
        }
    }
    let mut fitted = figure.clone();
    let mut changed = false;
    for (row_index, index, room) in rooms {
        if !wraps[index] {
            continue;
        }
        let panel = &fitted.rows[row_index].panels[index];
        let one = [panel.title_left.clone()];
        let greedy = wrap(&panel.title_left, room, size);
        // Two lines at the space nearest the middle of the title, so no single word stands
        // alone on the second line; the greedy lines when the balanced ones do not fit.
        let balanced = {
            let words: Vec<&str> = panel.title_left.split(' ').collect();
            let half = text_width(&text.markup(&panel.title_left), size) / 2.0;
            let split = (1..words.len())
                .filter(|&k| crate::math_delimiters(&words[..k].join(" ")).is_multiple_of(2))
                .min_by(|&a, &b| {
                    let gap = |k: usize| {
                        (text_width(&text.markup(&words[..k].join(" ")), size) - half).abs()
                    };
                    gap(a).total_cmp(&gap(b))
                });
            match split {
                Some(k) => vec![words[..k].join(" "), words[k..].join(" ")],
                None => one.to_vec(),
            }
        };
        let lines = if greedy.len() > 2 || widest(&balanced, size) <= room {
            balanced
        } else {
            greedy
        };
        let wide = widest(&lines, size);
        if lines.len() == 1 && wide <= room {
            continue;
        }
        let panel = &mut fitted.rows[row_index].panels[index];
        panel.title_left = lines.join("\n");
        if wide > room {
            panel.title_left_size = Some((size * room / wide).max(smallest.min(size)));
        }
        changed = true;
    }
    changed.then_some(fitted)
}

/// Return the band above a panel: titles and top axis.
fn top_band(panel: &Panel, text: FrameText) -> f64 {
    let left =
        lines(&panel.title_left) as f64 * (panel.title_left_size.unwrap_or(text.caption) + 3.0);
    let right =
        panel.title_right.len() as f64 * (panel.title_right_size.unwrap_or(text.caption) + 3.0);
    let titles = left.max(right);
    let top = panel.top.as_ref().map_or(0.0, |top| {
        8.0 + text.ticks + 4.0 + lines(&top.label) as f64 * (panel.axis_label_size(text) + 4.0)
    });
    // A text mark written above the top edge, such as the value of an arrow at that edge.
    let above = panel
        .marks
        .iter()
        .filter_map(|mark| match mark {
            Mark::Text {
                y: Pos::Frac(y),
                dy,
                size,
                clip: false,
                ..
            } if *y >= 1.0 && *dy <= 0.0 => Some(size - dy),
            _ => None,
        })
        .fold(0.0, f64::max);
    titles + top + above + if titles + top + above > 0.0 { 6.0 } else { 4.0 }
}

/// Return the band below a panel: tick labels and axis label.
fn bottom_band(panel: &Panel, text: FrameText) -> f64 {
    let ticks = if panel.x.tick_labels {
        8.0 + text.ticks + 4.0
    } else {
        6.0
    };
    ticks + lines(&panel.x.label) as f64 * (panel.axis_label_size(text) + 4.0) + 4.0
}

/// Return the lines of a caption note of a figure `width` pixels wide, at the note `size`.
///
/// A note with its own line breaks keeps them and wraps at spaces within `width - 16` pixels.
/// A note that fits in 90 % of the figure width stays one line, so no line is much wider than
/// the plot. Another note wraps within 85 % of the figure width. A line breaks after a "; " clause
/// separator when it can, so each clause stays whole; a clause too wide breaks after its
/// commas, and a part still too wide at spaces, but not after a short function word such as
/// "at" or "no" ([`SHORT_WORDS`]). A comma inside parentheses or a mathematics span is not a
/// break. Of the widths with the same line count and the same clause breaks, the narrowest one
/// is taken, so the lines have about one length.
pub(crate) fn note_lines(note: &str, width: f64, size: f64) -> Vec<String> {
    if note.contains('\n') {
        return wrap(note, width - 16.0, size);
    }
    if text_width(&label_markup(note, TextInterpreter::Tex), size)
        <= (width - 16.0).min(0.9 * width)
    {
        return vec![note.to_string()];
    }
    let limit = (width - 16.0).min(0.85 * width);
    let (lines, broken) = clause_lines(note, limit, size);
    if lines.len() < 2 {
        return lines;
    }
    // The narrowest width with the same line count that breaks no further clause, to half a
    // pixel.
    let same = |limit: f64| {
        let (narrower, more) = clause_lines(note, limit, size);
        narrower.len() == lines.len() && more == broken
    };
    let (mut low, mut high) = (limit / lines.len() as f64, limit);
    while high - low > 0.5 {
        let middle = 0.5 * (low + high);
        if same(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    clause_lines(note, high, size).0
}

/// Return `text` packed into lines of at most `limit` pixels, and the number of parts that broke
/// further: parts after each "; " first, a part too wide after each ", ", and a part still too
/// wide at spaces ([`wrap`]).
pub(crate) fn clause_lines(text: &str, limit: f64, size: f64) -> (Vec<String>, usize) {
    let fits = |line: &str| text_width(&label_markup(line, TextInterpreter::Tex), size) <= limit;
    let pack = |parts: Vec<String>, deeper: &dyn Fn(&str) -> (Vec<String>, usize)| {
        let mut lines: Vec<String> = Vec::new();
        let mut broken = 0;
        for part in parts {
            if let Some(last) = lines.last_mut()
                && fits(&format!("{last} {part}"))
            {
                last.push(' ');
                last.push_str(&part);
            } else if fits(&part) {
                lines.push(part);
            } else {
                let (inner, more) = deeper(&part);
                lines.extend(inner);
                broken += 1 + more;
            }
        }
        (lines, broken)
    };
    let words = |part: &str| {
        let lines = wrap(&glue_short_words(part), limit, size);
        (
            lines
                .into_iter()
                .map(|l| l.replace('\u{a0}', " "))
                .collect(),
            0,
        )
    };
    let commas = |part: &str| pack(split_clauses(part, ','), &words);
    pack(split_clauses(text, ';'), &commas)
}

/// Short function words that a note line does not end with: each stays with the next word.
const SHORT_WORDS: [&str; 12] = [
    "a", "an", "the", "at", "of", "to", "in", "on", "by", "no", "as", "per",
];

/// Return `text` with a no-break space after each word of [`SHORT_WORDS`] outside mathematics
/// spans, so [`wrap`] keeps it with the next word ("at least", "no more").
fn glue_short_words(text: &str) -> String {
    let words: Vec<&str> = text.split(' ').collect();
    let mut glued = String::with_capacity(text.len());
    let mut math = false;
    for (index, word) in words.iter().enumerate() {
        glued.push_str(word);
        let open_before = math;
        if crate::math_delimiters(word) % 2 == 1 {
            math = !math;
        }
        if index + 1 < words.len() {
            let short =
                !open_before && !math && SHORT_WORDS.contains(&word.to_lowercase().as_str());
            glued.push(if short { '\u{a0}' } else { ' ' });
        }
    }
    glued
}

/// Split `text` after each `mark` followed by a space, outside parentheses and mathematics
/// spans; each part keeps its mark.
fn split_clauses(text: &str, mark: char) -> Vec<String> {
    let mut parts = vec![String::new()];
    let (mut depth, mut math) = (0usize, false);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '$' => math = !math,
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        parts.last_mut().expect("a part").push(c);
        if c == mark && depth == 0 && !math && chars.peek() == Some(&' ') {
            chars.next();
            parts.push(String::new());
        }
    }
    parts
}

/// Split plain text into lines of at most `limit` pixels at spaces; line breaks stay. A space
/// inside a mathematics span (see [`label_markup`]) does not break a line.
pub(crate) fn wrap(text: &str, limit: f64, size: f64) -> Vec<String> {
    let mut result = Vec::new();
    for paragraph in text.split('\n') {
        // Words joined while a mathematics span is open.
        let mut words: Vec<String> = Vec::new();
        let mut open = false;
        for word in paragraph.split(' ') {
            if open {
                let last = words.last_mut().expect("an open span has a word");
                last.push(' ');
                last.push_str(word);
            } else {
                words.push(word.to_string());
            }
            if crate::math_delimiters(word) % 2 == 1 {
                open = !open;
            }
        }
        let mut line = String::new();
        for word in &words {
            let candidate = if line.is_empty() {
                word.to_string()
            } else {
                format!("{line} {word}")
            };
            if !line.is_empty()
                && text_width(&label_markup(&candidate, TextInterpreter::Tex), size) > limit
            {
                result.push(std::mem::take(&mut line));
                line = word.to_string();
            } else {
                line = candidate;
            }
        }
        result.push(line);
    }
    result
}

/// Return the width of a legend entry at the legend size of `text`: handle, gap, and text. An
/// entry text with line breaks is as wide as its widest line.
fn key_width(key: &Key, text: FrameText) -> f64 {
    let width = key.markup(text).map_or(0.0, |m| {
        m.split('\n')
            .map(|line| text_width(line, text.legend))
            .fold(0.0, f64::max)
    });
    key.handle_width(text) + LEGEND_HANDLE_GAP * text.legend + width
}

/// Return the room in pixels that a [`Panel::side_key`] of `keys` needs right of the axes, and its
/// height, with the text sizes `text`.
pub(crate) fn side_key_size(keys: &[Key], text: FigureText) -> [f64; 2] {
    let text = FrameText::of(text);
    let widest = keys
        .iter()
        .map(|key| key_width(key, text))
        .fold(0.0, f64::max);
    [10.0 + widest, keys.len() as f64 * text.legend_row]
}

/// Return the number of text lines of a legend entry: a line break in its text starts a line.
fn key_lines(key: &Key, text: FrameText) -> usize {
    key.markup(text).map_or(1, |m| m.split('\n').count())
}

/// Return the height of legend grids: the sum of their [`row_heights`].
fn legend_height(keys: &[Key], grids: &[LegendGrid], text: FrameText) -> f64 {
    row_heights(keys, grids, text).iter().sum()
}

/// Return the height in pixels of each legend row of `grids`, top to bottom. A row of one-line
/// entries is one legend row high (1.3 legend sizes); each further line of its entry with the most
/// lines adds [`LEGEND_LINE_STEP`] legend sizes. A row of a group header after other rows has half
/// a legend size more above it, so the header starts a visible block.
fn row_heights(keys: &[Key], grids: &[LegendGrid], text: FrameText) -> Vec<f64> {
    grids
        .iter()
        .flat_map(|grid| &grid.rows)
        .enumerate()
        .map(|(index, row)| {
            let lines = row
                .iter()
                .map(|&i| key_lines(&keys[i], text))
                .max()
                .unwrap_or(1);
            let header = index > 0 && row.iter().any(|&i| matches!(keys[i], Key::Header { .. }));
            text.legend_row
                + (lines - 1) as f64 * LEGEND_LINE_STEP * text.legend
                + if header { 0.5 * text.legend } else { 0.0 }
        })
        .collect()
}

/// Return the height in pixels of the legend of a figure `width` pixels wide with the entries
/// `keys` and the text sizes `text` (see [`FigureSpec::text`]), as [`render`] lays it out: the
/// grids of [`legend_grids`] with the heights of [`legend_height`]. No entry gives zero.
pub(crate) fn legend_rows_height(keys: &[Key], width: f64, text: FigureText) -> f64 {
    let text = FrameText::of(text);
    legend_height(keys, &legend_grids(keys, width - 32.0, None, text), text)
}

/// Arrange legend entries in regular grids, one grid per part between two [`Key::Break`]
/// entries: `columns` columns, or the most that fit `available` pixels for `None` (see
/// [`LegendGrid::new`]). The column gap is [`LEGEND_COLUMN_GAP`] legend sizes.
///
/// The columns of a grid of `columns` columns are groups. When that grid is wider than
/// `available` pixels, each group takes its own grid below the previous one, without the empty
/// headers that only hold a place (see [`column_groups`]).
fn legend_grids(
    keys: &[Key],
    available: f64,
    columns: Option<usize>,
    text: FrameText,
) -> Vec<LegendGrid> {
    let gap = LEGEND_COLUMN_GAP * text.legend;
    let filler = |index: usize| matches!(&keys[index], Key::Header { text } if text.is_empty());
    keys.split(|key| matches!(key, Key::Break))
        .scan(0, |start, part| {
            let items: Vec<(usize, f64)> = part
                .iter()
                .enumerate()
                .map(|(offset, key)| (*start + offset, key_width(key, text)))
                .collect();
            *start += part.len() + 1;
            Some(match columns {
                Some(count) => {
                    let grid = LegendGrid::with_columns(&items, count, gap);
                    if grid.width <= available {
                        vec![grid]
                    } else {
                        column_groups(&items, count, filler)
                            .iter()
                            .map(|group| LegendGrid::new(group, available, gap))
                            .collect()
                    }
                }
                None => vec![LegendGrid::new(&items, available, gap)],
            })
        })
        .flatten()
        .filter(|grid| !grid.rows.is_empty())
        .collect()
}

/// Draw the handle of a legend entry at `x`, centered on `middle`, at the legend size of `text`.
fn draw_key(svg: &mut String, key: &Key, x: f64, middle: f64, text: FrameText) {
    let length = LEGEND_HANDLE_LENGTH * text.legend;
    match key {
        Key::Line {
            stroke,
            casing,
            glyph,
            ..
        } => {
            // A dashed key ends on a whole dash and shows at least two dashes (see
            // `dashed_key_span`), so it reads as the line style that it keys. With a marker, the
            // pattern scales to three whole dashes over the handle, as in DesignOptPy: the middle
            // dash lies under the marker and a gap stays visible on each side of it.
            let mut stroke = stroke.clone();
            let (offset, drawn) = if stroke.dash.is_empty() {
                (0.0, length)
            } else if let (Some(_), [dash, gap]) = (glyph, stroke.dash.as_slice())
                && dash + gap > 0.0
            {
                let scale = length / (3.0 * dash + 2.0 * gap);
                stroke.dash = stroke.dash.iter().map(|v| v * scale).collect();
                (0.0, length)
            } else {
                let dash: Vec<String> = stroke.dash.iter().map(f64::to_string).collect();
                let (offset, drawn, pattern) = dashed_key_span(length, &dash.join(" "));
                stroke.dash = pattern.split(' ').filter_map(|v| v.parse().ok()).collect();
                (offset, drawn)
            };
            for line in casing.iter().chain([&stroke]) {
                let line = Stroke {
                    dash: stroke.dash.clone(),
                    ..line.clone()
                };
                write!(
                    svg,
                    "<path d=\"M{:.2},{middle:.2}h{drawn:.2}\" fill=\"none\"{}/>",
                    x + offset,
                    line.attributes()
                )
                .unwrap();
            }
            if let Some((shape, paint, radius)) = glyph {
                glyph_svg(
                    svg,
                    *shape,
                    handle_center(x, text.legend),
                    middle,
                    *radius,
                    *paint,
                );
            }
        }
        Key::Arrow { stroke, late, .. } => {
            let head = match late {
                Some(late) => {
                    let half = 0.5 * length;
                    let late_stroke = Stroke {
                        color: *late,
                        ..stroke.clone()
                    };
                    write!(
                        svg,
                        "<path d=\"M{x:.2},{middle:.2}h{half:.2}\" fill=\"none\"{}/><path d=\"M{:.2},{middle:.2}h{half:.2}\" fill=\"none\"{}/>",
                        stroke.attributes(),
                        x + half,
                        late_stroke.attributes()
                    )
                    .unwrap();
                    [0x80; 3]
                }
                None => {
                    write!(
                        svg,
                        "<path d=\"M{x:.2},{middle:.2}h{length:.2}\" fill=\"none\"{}/>",
                        stroke.attributes()
                    )
                    .unwrap();
                    stroke.color
                }
            };
            direction_head(svg, (x, middle), (x + length, middle), &[], 0.0, head);
        }
        Key::Glyph {
            shape,
            paint,
            radius,
            ..
        } => {
            glyph_svg(
                svg,
                *shape,
                handle_center(x, text.legend),
                middle,
                *radius,
                *paint,
            );
        }
        Key::Patch { fill, .. } => {
            let rect = Rect {
                left: x,
                top: middle - 6.0,
                width: length,
                height: 12.0,
            };
            fill_rect(svg, rect, fill);
        }
        Key::Swatches { fills, .. } => {
            let width = length / fills.len().max(1) as f64;
            for (index, fill) in fills.iter().enumerate() {
                let rect = Rect {
                    left: x + index as f64 * width,
                    top: middle - 6.0,
                    width,
                    height: 12.0,
                };
                fill_rect(svg, rect, fill);
            }
        }
        Key::Header { .. } | Key::Break => {}
    }
}

/// Return the pattern id of a hatch in a color.
fn pattern_id(hatch: Hatch, color: [u8; 3]) -> String {
    format!("hatch-{}-{}", hatch.id(), &hex(color)[1..])
}

/// Return the SVG definition of a hatch pattern in a color.
fn pattern_def(hatch: Hatch, color: [u8; 3]) -> String {
    let id = pattern_id(hatch, color);
    let stroke = hex(color);
    let (size, body) = match hatch {
        Hatch::Forward => (
            7.0,
            format!(
                "<path d=\"M0,7L7,0M-1,1L1,-1M6,8L8,6\" stroke=\"{stroke}\" stroke-width=\"0.8\"/>"
            ),
        ),
        Hatch::Dense => (
            3.5,
            format!(
                "<path d=\"M0,3.5L3.5,0M-1,1L1,-1M2.5,4.5L4.5,2.5\" stroke=\"{stroke}\" stroke-width=\"0.6\"/>"
            ),
        ),
        Hatch::Dots => (
            5.0,
            format!("<circle cx=\"2.5\" cy=\"2.5\" r=\"0.8\" fill=\"{stroke}\"/>"),
        ),
        Hatch::Crossed => (
            7.0,
            format!("<path d=\"M0,7L7,0M0,0L7,7\" stroke=\"{stroke}\" stroke-width=\"0.7\"/>"),
        ),
    };
    format!(
        "<pattern id=\"{id}\" patternUnits=\"userSpaceOnUse\" width=\"{size}\" height=\"{size}\">{body}</pattern>"
    )
}

/// Draw a screen rectangle with a fill.
fn fill_rect(svg: &mut String, rect: Rect, fill: &Fill) {
    let d = format!(
        "M{:.2},{:.2}h{:.2}v{:.2}h{:.2}Z",
        rect.left, rect.top, rect.width, rect.height, -rect.width
    );
    fill_path(svg, &d, fill);
}

/// Draw a closed path with a fill, its hatch, and its edge.
fn fill_path(svg: &mut String, d: &str, fill: &Fill) {
    if let Some(color) = fill.color {
        write!(
            svg,
            "<path d=\"{d}\" fill=\"{}\" fill-opacity=\"{:.2}\" stroke=\"none\"/>",
            hex(color),
            fill.opacity
        )
        .unwrap();
    }
    if let Some(hatch) = fill.hatch {
        write!(
            svg,
            "<path d=\"{d}\" fill=\"url(#{})\" stroke=\"none\"/>",
            pattern_id(hatch, fill.hatch_color)
        )
        .unwrap();
    }
    if let Some(edge) = &fill.edge {
        write!(svg, "<path d=\"{d}\" fill=\"none\"{}/>", edge.attributes()).unwrap();
    }
}

/// Draw text lines with a white halo; the text is escaped with the markup of `interpreter`, and
/// lines are split at line breaks.
#[allow(
    clippy::too_many_arguments,
    reason = "Position, anchor, size, color, halo, and markup are the distinct properties of one text."
)]
fn text_lines(
    svg: &mut String,
    x: f64,
    y: f64,
    text: &str,
    anchor: Anchor,
    size: f64,
    color: [u8; 3],
    halo: bool,
    interpreter: TextInterpreter,
) {
    for (index, line) in text.split('\n').enumerate() {
        write!(
            svg,
            "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"{}\" font-size=\"{size}\" fill=\"{}\"{}>{}</text>",
            y + index as f64 * (size + 2.0),
            anchor.svg(),
            hex(color),
            if halo {
                " stroke=\"#ffffff\" stroke-width=\"3\" stroke-linejoin=\"round\" paint-order=\"stroke\""
            } else {
                ""
            },
            label_markup(line, interpreter)
        )
        .unwrap();
    }
}

/// Return the vertical positions of line-end labels, in data units, spread apart and kept inside
/// their panel.
///
/// Inputs: the line-end values sorted upward, each inside the limits of `axis`; the vertical axis
/// of the panel; its drawn data height in pixels (positive); the smallest label distance `gap`
/// in pixels; and the label extent `[above, below]`, the pixels of text above and below the
/// anchor of a label. Output: one position per value, in the same order, each at least `gap`
/// pixels above the one before it.
///
/// Two passes place the labels. The upward pass puts each label at its value, at least `gap`
/// above the label below it, and the lowest label at least `below` pixels above the panel
/// bottom. The downward pass then keeps the highest label at least `above` pixels below the panel
/// top and moves each lower label down until it is at least `gap` below the label above it. The
/// distances stay, and each label stays as close to its value as the panel allows. The passes
/// use the larger of `height` and the stack height ([`label_stack_height`]), so the stack always
/// fits. A view sets the stack height as the [`Panel::min_height`] of the panel, and [`render`]
/// grows a lower row to it, so the drawn row has the height that the labels were placed for.
///
/// Theory: a pixel distance is a fixed distance in the drawn coordinate, which is the value on a
/// linear axis and `log10` of the value on a logarithmic axis, so both passes work in that
/// coordinate.
pub(crate) fn spread_labels(
    values: &[f64],
    axis: &AxisSpec,
    height: f64,
    gap: f64,
    [above, below]: [f64; 2],
) -> Vec<f64> {
    let drawn = |value: f64| if axis.log { value.log10() } else { value };
    let (low, high) = (drawn(axis.low), drawn(axis.high));
    // The height of the row that `render` draws: at least the stack height.
    let height = height.max(label_stack_height(values.len(), gap, [above, below]));
    let per_pixel = (high - low) / height;
    let mut placed: Vec<f64> = Vec::with_capacity(values.len());
    for &value in values {
        let floor = match placed.last() {
            Some(previous) => previous + gap * per_pixel,
            None => low + below * per_pixel,
        };
        placed.push(drawn(value).max(floor));
    }
    let mut ceiling = high - above * per_pixel;
    for position in placed.iter_mut().rev() {
        *position = position.min(ceiling);
        ceiling = *position - gap * per_pixel;
    }
    if axis.log {
        placed.iter_mut().for_each(|p| *p = 10f64.powf(*p));
    }
    placed
}

/// Return the data height in pixels that [`spread_labels`] needs to keep `count` labels inside
/// their panel: `above + below + (count - 1) * gap`, or 0 for no label.
///
/// Inputs: the label count, the smallest label distance `gap` in pixels, and the label extent
/// `[above, below]` of [`spread_labels`]. Output: the height from the top of the highest label to
/// the bottom of the lowest label when the labels stand `gap` apart. A view sets it as the
/// [`Panel::min_height`] of the panel that holds the labels.
pub(crate) fn label_stack_height(count: usize, gap: f64, [above, below]: [f64; 2]) -> f64 {
    if count == 0 {
        0.0
    } else {
        above + below + (count - 1) as f64 * gap
    }
}

/// Smallest data height of a row in a figure with a fixed height, in pixels.
const MIN_FIXED_ROW_HEIGHT: f64 = 60.0;

/// Return the shape frame of a run-history figure, or `None` for a figure without rows to scale.
///
/// Input: a figure description built at its natural row heights, the width class of its view,
/// and `content_height`: true when the row heights follow the content (one bar per stage, for
/// example) rather than a standard history panel. Output: `Some((height, factor))`. `height` is
/// a standard height at the figure width: [`FigureShape::GoldenLandscape`] for one or two rows of
/// one panel each without `content_height` (the history views), and otherwise the height of
/// [`nearest_shape_height`] for the natural height. At the [`FigureColumn::Single`] width the 2:1
/// landscape shape is not used. `factor` scales every row height so that the rows fill what the
/// title, legend, row bands, and notes leave of `height`. The factor keeps every row at 60 pixels
/// or more and at least the [`Panel::min_height`] of its panels (the height of a stack of
/// line-end names); when the shape leaves less room, the next taller shape is used, up to the
/// golden portrait shape, and above it the height grows to the scaled rows.
///
/// A view builds its figure again with the row heights times `factor` and sets
/// [`FigureSpec::fixed_height`] to `height`. Rebuilding, instead of only scaling the rows, keeps
/// labels that a view spreads by pixel distances (line-end names, annotations) apart at the drawn
/// height. The text bands do not depend on the row heights, so one rebuild reaches `height`.
pub(crate) fn shape_frame(
    figure: &FigureSpec,
    column: FigureColumn,
    content_height: bool,
) -> Option<(f64, f64)> {
    let data: f64 = figure.rows.iter().map(|row| row.height).sum();
    if figure.rows.is_empty() || !(data > 0.0 && figure.rows.iter().all(|row| row.height > 0.0)) {
        return None;
    }
    let bands = total_height(figure) - data;
    let width = figure.width.round() as u32;
    let history = !content_height
        && figure.rows.len() <= 2
        && figure.rows.iter().all(|row| row.panels.len() == 1);
    let preferred = if history {
        f64::from(width) / GOLDEN_RATIO
    } else {
        f64::from(nearest_shape_height(width, bands + data))
    };
    // The factor that gives every row its floor: 60 pixels, or what its panels need.
    let needed = figure
        .rows
        .iter()
        .map(|row| row_floor(row) / row.height)
        .fold(0.0, f64::max);
    let required = bands + needed * data;
    let lowest = if column == FigureColumn::Single {
        FigureShape::GoldenLandscape.ratio()
    } else {
        FigureShape::DoubleLandscape.ratio()
    };
    let height = FigureShape::ALL
        .into_iter()
        .map(FigureShape::ratio)
        .filter(|&ratio| ratio <= lowest && ratio >= 1.0 / GOLDEN_RATIO - 1e-12)
        .map(|ratio| (f64::from(width) / ratio).round())
        .find(|&candidate| candidate >= preferred.round() - 0.5 && candidate >= required)
        .unwrap_or_else(|| preferred.max(required).round());
    Some((height, (height - bands) / data))
}

/// Return the smallest data height of a row in a figure with a fixed height, in pixels: 60
/// pixels, or the [`panel_need`] of the row when that is more.
fn row_floor(row: &PanelRow) -> f64 {
    panel_need(row).max(MIN_FIXED_ROW_HEIGHT)
}

/// Return the largest [`Panel::min_height`] of the panels of a row in pixels, 0 for none.
fn panel_need(row: &PanelRow) -> f64 {
    row.panels
        .iter()
        .map(|panel| panel.min_height)
        .fold(0.0, f64::max)
}

/// Return the height in pixels that [`render`] gives a figure with its row heights.
pub(crate) fn total_height(figure: &FigureSpec) -> f64 {
    stacked_height(figure, true)
}

/// Return the height in pixels of a figure with its row heights; with `beside_legend` false, a
/// legend column of [`FrameOptions::legend_beside`] does not count, so only the stacked parts
/// (title, rows, and notes) set the height.
fn stacked_height(figure: &FigureSpec, beside_legend: bool) -> f64 {
    let text = FrameText::of(figure.text);
    let mut top = 8.0;
    if !figure.title.is_empty() {
        top += text.title + 8.0;
    }
    let rows = figure.legend_layout(text);
    let legend = legend_height(&figure.legend, &rows, text);
    let beside = figure.options.legend_beside;
    let legend_bottom = top + 2.0 + legend;
    if !beside {
        top += 2.0 + legend + 6.0;
    }
    for row in &figure.rows {
        top += row.gap;
        if !row.heading.is_empty() {
            top += text.caption + 4.0;
        }
        top += row
            .panels
            .iter()
            .map(|panel| top_band(panel, text))
            .fold(0.0, f64::max)
            + row.height
            + row
                .panels
                .iter()
                .map(|panel| bottom_band(panel, text))
                .fold(0.0, f64::max);
    }
    if beside && beside_legend {
        top = top.max(legend_bottom);
    }
    let notes: f64 = figure
        .notes
        .iter()
        .flat_map(|note| note_lines(note, figure.width, text.note))
        .map(|line| note_line_height(&line, text))
        .sum();
    (top + 4.0 + notes + count_band(figure, text)).round()
}

/// Return the height below the notes in pixels: the count note line; else a margin of 8 pixels
/// for a figure without counted items, or 10 pixels when the count note is left out.
fn count_band(figure: &FigureSpec, text: FrameText) -> f64 {
    if figure.count_note_shown() {
        text.note + 10.0
    } else if figure.items.is_empty() {
        8.0
    } else {
        10.0
    }
}

/// Return the height in pixels of one caption note line: the note size and 4 pixels, and 4 more
/// above a line with a superscript (a power of ten), which rises above the other text.
fn note_line_height(line: &str, text: FrameText) -> f64 {
    let raised = text.markup(line).contains("baseline-shift=\"super\"");
    text.note + 4.0 + if raised { 4.0 } else { 0.0 }
}

/// Return the accessible name of a figure without a title: the titles of all panels, or, without
/// panel titles, a name from the axis labels of all panels.
///
/// Panels that share one horizontal-axis label give "a, b, and c against x"; panels that share
/// one vertical-axis label give "a, b, and c against y", with the horizontal labels listed; other
/// panels list the name of each ([`crate::axes_name`]). So the name of a figure with several
/// panels states every panel, not only the first.
fn figure_description(figure: &FigureSpec) -> String {
    let panels: Vec<&Panel> = figure.rows.iter().flat_map(|row| &row.panels).collect();
    // The distinct texts of one panel field, in panel order.
    let distinct = |label: fn(&Panel) -> &str| {
        let mut labels: Vec<&str> = Vec::new();
        for panel in &panels {
            let text = label(panel).trim();
            if !labels.contains(&text) {
                labels.push(text);
            }
        }
        labels
    };
    let list = |items: Vec<&str>| {
        let items: Vec<&str> = items.into_iter().filter(|i| !i.is_empty()).collect();
        match items.as_slice() {
            [] => String::new(),
            [one] => (*one).to_string(),
            [first, second] => format!("{first} and {second}"),
            [rest @ .., last] => format!("{}, and {last}", rest.join(", ")),
        }
    };
    let (ys, xs) = (
        distinct(|p| p.y.label.as_str()),
        distinct(|p| p.x.label.as_str()),
    );
    let name = match (ys.len(), xs.len()) {
        (_, 1) => crate::axes_name(&list(ys), xs[0]),
        (1, _) => crate::axes_name(ys[0], &list(xs)),
        _ => {
            let names: Vec<String> = panels
                .iter()
                .map(|panel| crate::axes_name(&panel.y.label, &panel.x.label))
                .collect();
            list(names.iter().map(String::as_str).collect())
        }
    };
    let titles = list(distinct(|p| p.title_left.as_str()));
    if !titles.is_empty() {
        titles
    } else if panels.is_empty() || name.is_empty() {
        "Figure".into()
    } else {
        name
    }
}

/// Lay out and draw a figure on one SVG canvas.
///
/// The views draw several panels with different scales (an axis break, a stacked purity panel,
/// method blocks, small multiples). Separate composed plots would each need to pass the size
/// limits of a whole figure; one canvas with explicit panel rectangles needs no such limit and
/// keeps the legend and the count note once per figure. Stacked panels of one column share one
/// left margin, so their vertical axes align.
///
/// Input: a figure description; every axis has finite ordered limits (logarithmic ones positive).
/// Its `text` gives the text sizes (see [`FrameText`]) and the markup rule of the caller's texts.
/// Output: the SVG document with the counts of the description. The count note
/// `"{items} shown: N; omitted as nonfinite: M"` appears only when M is not zero.
///
/// Errors (`InvalidInput`, before any SVG is written): "figure is too small for its text sizes:
/// increase the width or reduce the text sizes" when the text bands and margins leave a data area
/// outside the figure width, or make the layout nonfinite or taller than 4294967295 pixels (the
/// largest [`crate::FigureOptions`] height). A data area keeps at least 20 pixels of width, so tick
/// and axis labels wider than their panel would otherwise push it past the right edge.
///
/// Every row gets at least the [`Panel::min_height`] of its panels, such as the height of a stack
/// of line-end names, and the figure grows by the difference. A figure with a
/// [`FigureSpec::fixed_height`] also keeps every row at 60 pixels or more.
///
/// A row whose panels are all [`Panel::square`] grows toward the fixed height only up to the
/// data width of its narrowest cell: a taller row would only add empty bands between the squares
/// and the legend. The drawing (title, legend, panels, and notes) is then centered vertically in
/// the fixed height. It can still shrink to fit.
pub(crate) fn render(figure: &FigureSpec) -> Result<SvgPlot> {
    let (figure, canvas) = fit_fixed_height(figure);
    draw(&figure, canvas)
}

/// Return the data width and height in pixels of the narrowest panel of each row, as [`render`]
/// lays the figure out.
pub(crate) fn data_areas(figure: &FigureSpec) -> Vec<[f64; 2]> {
    let (figure, _) = fit_fixed_height(figure);
    let figure = settled(&figure);
    let text = FrameText::of(figure.text);
    figure
        .rows
        .iter()
        .map(|row| [square_room(&figure, row, text), row.height])
        .collect()
}

/// Return the figure with its row heights scaled to [`FigureSpec::fixed_height`], and that height
/// as the canvas of [`draw`]; the figure itself and no canvas without a fixed height.
fn fit_fixed_height(figure: &FigureSpec) -> (Cow<'_, FigureSpec>, Option<f64>) {
    if let Some(total) = figure.fixed_height
        && !figure.rows.is_empty()
    {
        let mut adjusted = figure.clone();
        adjusted.fixed_height = None;
        let text = FrameText::of(figure.text);
        let rooms: Vec<f64> = figure
            .rows
            .iter()
            .map(|row| square_room(figure, row, text))
            .collect();
        // Each step scales the data heights in proportion to the height that the drawing misses.
        // A text band can depend on the data heights (a tick count, a panel title that wraps in a
        // narrower panel), so the steps measure the settled figure and repeat until it fits; a row stops at its minimum or keeps its squares. A
        // side legend taller than the rows does not count: the rows then still fill the fixed
        // height.
        for _ in 0..4 {
            let natural = stacked_height(&settled(&adjusted), false);
            if (natural - total).abs() < 0.5 {
                break;
            }
            let data = adjusted
                .rows
                .iter()
                .map(|row| row.height)
                .sum::<f64>()
                .max(f64::MIN_POSITIVE);
            for (row, &room) in adjusted.rows.iter_mut().zip(&rooms) {
                let floor = row_floor(row);
                let scaled = row.height + (total - natural) * row.height / data;
                let squares = row.panels.iter().all(|panel| panel.square);
                row.height = if squares {
                    scaled.min(row.height.max(room))
                } else {
                    scaled
                }
                .max(floor);
            }
        }
        return (Cow::Owned(adjusted), Some(total));
    }
    (Cow::Borrowed(figure), None)
}

/// Return the figure with every row at least as high as its panels need and every panel title
/// fitted to its panel (see [`fit_panel_titles`]).
fn settled(figure: &FigureSpec) -> Cow<'_, FigureSpec> {
    let mut figure = Cow::Borrowed(figure);
    loop {
        // A row that keeps its height still grows to what its panels need; a row that has the
        // room draws as before.
        if figure.rows.iter().any(|row| panel_need(row) > row.height) {
            let mut grown = figure.into_owned();
            for row in &mut grown.rows {
                row.height = row.height.max(panel_need(row));
            }
            figure = Cow::Owned(grown);
        } else if let Some(fitted) = fit_panel_titles(&figure) {
            figure = Cow::Owned(fitted);
        } else {
            return figure;
        }
    }
}

/// Return the data width of the narrowest cell of `row` in pixels, as [`draw`] lays it out: the
/// largest side that a square panel of the row can take.
fn square_room(figure: &FigureSpec, row: &PanelRow, text: FrameText) -> f64 {
    let content = figure.width - figure.beside_width(text);
    let single = |row: &PanelRow| row.panels.len() == 1;
    let singles = || figure.rows.iter().filter(|row| single(row));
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
            let (left, right) = if single(row) {
                (
                    singles()
                        .map(|r| left_margin(&r.panels[0], r.height, text))
                        .fold(0.0, f64::max),
                    singles()
                        .map(|r| right_margin(&r.panels[0], r.height, text))
                        .fold(0.0, f64::max),
                )
            } else {
                (
                    left_margin(panel, row.height, text),
                    right_margin(panel, row.height, text),
                )
            };
            (content * weight / total - left - right).max(20.0)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Draw a figure whose rows keep their heights (see [`render`]). With `canvas`, the root is that
/// many pixels high, or the drawing height when that is more, and the drawing is centered in it.
fn draw(figure: &FigureSpec, canvas: Option<f64>) -> Result<SvgPlot> {
    let figure = &*settled(figure);
    let text = FrameText::of(figure.text);
    let width = figure.width;
    // A legend beside the panels takes a column at the right; the panels share the rest.
    let beside = figure.beside_width(text);
    let content = width - beside;
    // Half the room that the drawing leaves in the canvas goes above it.
    let offset = canvas.map_or(0.0, |canvas| {
        (0.5 * (canvas - total_height(figure))).max(0.0)
    });
    let mut top = 8.0 + offset;
    let mut title_y = None;
    if !figure.title.is_empty() {
        top += text.title + 4.0;
        title_y = Some(top);
        top += 4.0;
    }
    let rows = figure.legend_layout(text);
    let legend_size = legend_height(&figure.legend, &rows, text);
    let mut legend_top = top + 2.0;
    if !figure.options.legend_beside {
        top = legend_top + legend_size + 6.0;
    }
    let rows_top = top;
    // One left and one right margin for every single-panel row, so stacked axes align.
    let single = |row: &PanelRow| row.panels.len() == 1;
    let shared_left = figure
        .rows
        .iter()
        .filter(|row| single(row))
        .map(|row| left_margin(&row.panels[0], row.height, text))
        .fold(0.0, f64::max);
    let shared_right = figure
        .rows
        .iter()
        .filter(|row| single(row))
        .map(|row| right_margin(&row.panels[0], row.height, text))
        .fold(0.0, f64::max);
    // Panel rectangles. With a legend beside the panels, a square narrower than its cell keeps
    // to the left of the cell, and the panels and the legend then move right together by half the
    // smallest spare width, so the legend stands next to the squares and the block is centered.
    let mut placed: Vec<(usize, usize, Rect)> = Vec::new();
    let mut spare = f64::INFINITY;
    let mut headings: Vec<(f64, &str)> = Vec::new();
    for (row_index, row) in figure.rows.iter().enumerate() {
        top += row.gap;
        if !row.heading.is_empty() {
            top += text.caption + 4.0;
            headings.push((top - 3.0, &row.heading));
        }
        let band_top = row
            .panels
            .iter()
            .map(|panel| top_band(panel, text))
            .fold(0.0, f64::max);
        let band_bottom = row
            .panels
            .iter()
            .map(|panel| bottom_band(panel, text))
            .fold(0.0, f64::max);
        let weights: Vec<f64> = if row.weights.len() == row.panels.len() {
            row.weights.clone()
        } else {
            vec![1.0; row.panels.len()]
        };
        let total: f64 = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        let mut cell_left = 0.0;
        for (panel_index, panel) in row.panels.iter().enumerate() {
            let cell_width = content * weights[panel_index] / total;
            let (left, right) = if single(row) {
                (shared_left, shared_right)
            } else {
                (
                    left_margin(panel, row.height, text),
                    right_margin(panel, row.height, text),
                )
            };
            let mut rect = Rect {
                left: cell_left + left,
                top: top + band_top,
                width: (cell_width - left - right).max(20.0),
                height: row.height,
            };
            if panel.square {
                let side = rect.width.min(rect.height);
                if figure.options.legend_beside {
                    spare = spare.min(rect.width - side);
                } else {
                    rect.left += 0.5 * (rect.width - side);
                }
                rect.top += 0.5 * (rect.height - side);
                rect.width = side;
                rect.height = side;
            } else {
                spare = 0.0;
            }
            placed.push((row_index, panel_index, rect));
            cell_left += cell_width;
        }
        top += band_top + row.height + band_bottom;
    }
    let spare = if figure.options.legend_beside && spare.is_finite() {
        spare
    } else {
        0.0
    };
    for (_, _, rect) in &mut placed {
        rect.left += 0.5 * spare;
    }
    // The panels and the legend column end here, before the centering shift.
    let content = content - spare;
    // The title stands over the data areas when the legend stands beside them, so the title names
    // the plot; otherwise over the panels and the legend above them. A title wider than the data
    // areas stays inside the figure.
    let title_half = 0.5 * text_width(&text.markup(&figure.title), text.title) + 4.0;
    let title_x = if figure.options.legend_beside && !placed.is_empty() {
        let left = placed
            .iter()
            .map(|(_, _, r)| r.left)
            .fold(f64::INFINITY, f64::min);
        let right = placed
            .iter()
            .map(|(_, _, r)| r.left + r.width)
            .fold(f64::NEG_INFINITY, f64::max);
        (0.5 * (left + right)).clamp(
            title_half.min(0.5 * width),
            (width - title_half).max(0.5 * width),
        )
    } else {
        content / 2.0 + 0.5 * spare
    };
    // The legend is one centered block whose grids start at its left edge, as the columns of a
    // Matplotlib legend do.
    let block_left = if figure.options.legend_beside {
        content + 8.0 + 0.5 * spare
    } else {
        let block = rows.iter().map(|grid| grid.width).fold(0.0, f64::max);
        ((width - block) / 2.0).max(4.0)
    };
    if figure.options.legend_beside {
        // A title that reaches over the legend column would read as the legend heading: the
        // legend then starts one legend row lower.
        if title_y.is_some() && title_x + title_half - 4.0 > block_left {
            legend_top += text.legend_row;
        }
        // The legend column is centered on the panels, and starts below the title when it is
        // taller than they are.
        let data_top = placed
            .iter()
            .map(|(_, _, rect)| rect.top)
            .fold(top, f64::min);
        let data_bottom = placed
            .iter()
            .map(|(_, _, rect)| rect.top + rect.height)
            .fold(rows_top, f64::max);
        legend_top = (0.5 * (data_top + data_bottom - legend_size)).max(legend_top);
        top = top.max(legend_top + legend_size);
    }
    let note_lines: Vec<String> = figure
        .notes
        .iter()
        .flat_map(|note| note_lines(note, width, text.note))
        .collect();
    let notes_top = top + 4.0;
    // The count note line: the note size and 10 pixels (see `count_band`).
    let note_heights: Vec<f64> = note_lines
        .iter()
        .map(|line| note_line_height(line, text))
        .collect();
    let drawn = (notes_top + note_heights.iter().sum::<f64>() + count_band(figure, text)).round();
    let height = canvas.map_or(drawn, |canvas| canvas.round().max(drawn));
    // The text sizes set the margins and bands. Margins wider than the figure leave a data area
    // outside it, and huge sizes give a nonfinite or unbounded layout: the text does not fit.
    let inside = |rect: &Rect| {
        rect.left >= 0.0
            && rect.left + rect.width <= width
            && rect.top.is_finite()
            && rect.height.is_finite()
    };
    let bounded = height.is_finite() && height <= f64::from(u32::MAX);
    if !bounded || !placed.iter().all(|(_, _, rect)| inside(rect)) {
        return Err(invalid(
            "figure is too small for its text sizes: increase the width or reduce the text sizes",
        ));
    }
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{height}\" viewBox=\"0 0 {w} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>",
        crate::figure_name(&figure.title, || {
            if figure.options.description.is_empty() {
                figure_description(figure)
            } else {
                figure.options.description.into()
            }
        }),
        w = width.round(),
    );
    // Hatch patterns of every fill.
    let mut patterns: Vec<(Hatch, [u8; 3])> = Vec::new();
    let mut note_pattern = |fill: &Fill| {
        if let Some(hatch) = fill.hatch
            && !patterns.contains(&(hatch, fill.hatch_color))
        {
            patterns.push((hatch, fill.hatch_color));
        }
    };
    for key in &figure.legend {
        match key {
            Key::Patch { fill, .. } => note_pattern(fill),
            Key::Swatches { fills, .. } => fills.iter().for_each(&mut note_pattern),
            _ => {}
        }
    }
    for row in &figure.rows {
        for panel in &row.panels {
            for mark in &panel.marks {
                match mark {
                    Mark::Polygon { fill, .. }
                    | Mark::Triangles { fill, .. }
                    | Mark::Rect { fill, .. }
                    | Mark::Span { fill, .. } => note_pattern(fill),
                    _ => {}
                }
            }
        }
    }
    svg.push_str("<defs>");
    for (hatch, color) in &patterns {
        svg.push_str(&pattern_def(*hatch, *color));
    }
    for (index, (_, _, rect)) in placed.iter().enumerate() {
        write!(
            svg,
            "<clipPath id=\"panel-{index}\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath>",
            rect.left, rect.top, rect.width, rect.height
        )
        .unwrap();
    }
    svg.push_str("</defs>");
    write!(
        svg,
        "<g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">",
        text.ticks
    )
    .unwrap();
    if let Some(baseline) = title_y {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            title_x,
            text.title,
            text.markup(&figure.title)
        )
        .unwrap();
    }
    let mut row_top = legend_top;
    let heights = row_heights(&figure.legend, &rows, text);
    let all_rows = rows
        .iter()
        .flat_map(|grid| grid.rows.iter().zip(&grid.lefts));
    for ((row, lefts), height) in all_rows.zip(heights) {
        // The extra space of a header row stands above its entries.
        let lines_height = |key: &Key| {
            text.legend_row + (key_lines(key, text) - 1) as f64 * LEGEND_LINE_STEP * text.legend
        };
        let top = row_top + height
            - row
                .iter()
                .map(|&i| lines_height(&figure.legend[i]))
                .fold(0.0, f64::max);
        for (&index, entry_left) in row.iter().zip(lefts) {
            let key = &figure.legend[index];
            let x = block_left + entry_left;
            // The handle sits at the middle of the entry's lines.
            draw_key(&mut svg, key, x, top + lines_height(key) / 2.0, text);
            let text_x = key.text_left(x, text);
            for (line_index, line) in key.markup(text).unwrap_or_default().split('\n').enumerate() {
                write!(
                    svg,
                    "<text x=\"{text_x:.2}\" y=\"{:.2}\" font-size=\"{}\">{line}</text>",
                    top + 0.5 * text.legend_row
                        + line_index as f64 * LEGEND_LINE_STEP * text.legend
                        + text.legend * 0.35,
                    size_text(text.legend),
                )
                .unwrap();
            }
        }
        row_top += height;
    }
    for (baseline, heading) in headings {
        write!(
            svg,
            "<text x=\"8\" y=\"{baseline:.2}\" font-size=\"{}\" font-weight=\"bold\">{}</text>",
            text.caption,
            text.markup(heading)
        )
        .unwrap();
    }
    for (clip, (row_index, panel_index, rect)) in placed.iter().enumerate() {
        let panel = &figure.rows[*row_index].panels[*panel_index];
        // The same-column panel of the row `offset` rows away, when there is one.
        let neighbor = |offset: isize| {
            placed
                .iter()
                .find(|(row, index, _)| {
                    *row as isize == *row_index as isize + offset && *index == *panel_index
                })
                .map(|(_, _, other)| *other)
        };
        let label_y = match (panel.label_center, neighbor(1), neighbor(-1)) {
            (LabelCenter::GapBelow, Some(next), _) => 0.5 * (rect.top + rect.height + next.top),
            (LabelCenter::WithRowAbove, _, Some(above)) => {
                0.5 * (above.top + rect.top + rect.height)
            }
            _ => rect.top + rect.height / 2.0,
        };
        draw_panel(&mut svg, panel, *rect, clip, text, label_y);
    }
    let mut baseline = notes_top;
    for (line, height) in note_lines.iter().zip(&note_heights) {
        baseline += height;
        write!(
            svg,
            "<text x=\"{:.2}\" y=\"{baseline:.2}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
            width / 2.0,
            text.note,
            text.markup(line)
        )
        .unwrap();
    }
    if figure.count_note_shown() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
            width / 2.0,
            drawn - 7.0,
            text.note,
            crate::frame::count_note(figure.items, figure.plotted, figure.skipped)
        )
        .unwrap();
    }
    svg.push_str("</g></svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted: figure.plotted,
        skipped: figure.skipped,
        hidden_back_faces: 0,
    })
}

/// Sizes of [`Mark::Callouts`] in pixels: the ring radius, the marker radius, and the text size.
#[derive(Clone, Copy, Debug)]
struct CalloutStyle {
    ring: f64,
    marker: f64,
    size: f64,
}

/// Horizontal anchor of a callout text at the end of its leader.
#[derive(Clone, Copy, Debug, PartialEq)]
enum CalloutSide {
    Left,
    Center,
    Right,
}

/// A placed callout in screen pixels: the leader from the ring edge `start` to the text anchor
/// `end`, the horizontal anchor, and the center and half sizes of the text box.
#[derive(Clone, Debug)]
struct PlacedCallout {
    text: String,
    start: (f64, f64),
    end: (f64, f64),
    side: CalloutSide,
    center: (f64, f64),
    half: (f64, f64),
}

/// A path segment in screen pixels: its index (from point `i` to point `i + 1`) and its ends.
type IndexedSegment = (usize, (f64, f64), (f64, f64));

/// Return the distance from `p` to the segment from `a` to `b`.
fn segment_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length = dx * dx + dy * dy;
    let t = if length > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (a.0 + t * dx - p.0).hypot(a.1 + t * dy - p.1)
}

/// Return whether the segment from `a` to `b` has a part inside the box with `center` and half
/// sizes `half` (the Liang-Barsky clipping test: the parameter interval on the inner side of all
/// four edges is not empty).
fn segment_crosses_box(a: (f64, f64), b: (f64, f64), center: (f64, f64), half: (f64, f64)) -> bool {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for (direction, distance) in [
        (-dx, a.0 - (center.0 - half.0)),
        (dx, center.0 + half.0 - a.0),
        (-dy, a.1 - (center.1 - half.1)),
        (dy, center.1 + half.1 - a.1),
    ] {
        if direction == 0.0 {
            if distance < 0.0 {
                return false;
            }
        } else if direction < 0.0 {
            low = low.max(distance / direction);
        } else {
            high = high.min(distance / direction);
        }
    }
    low <= high
}

/// Return whether the segments `a`-`b` and `c`-`d` cross: the ends of each lie on opposite sides
/// of the line through the other (the orientation test). Collinear touching counts as no crossing.
fn segments_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let side = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| {
        ((q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)).signum()
    };
    side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
}

/// Place callouts at the free positions around their points, in the order given.
///
/// Inputs: the callouts as (point index, text); the screen positions of the path points (`None`
/// for a point without a place on the axes, which also breaks the path); the data rectangle; the
/// screen positions of the vertical and horizontal grid lines; the sizes; and the text rule.
/// Output: the placed callouts, without the ones whose point has no place.
///
/// This is the placement of DesignOptPy (`_label_iterations`), in pixels. A callout tries sixteen
/// directions at six leader lengths from 36 to 152 pixels. Positions rank first by whether the
/// text box stays inside the axes, then by their weighted violations, then by their clearance.
/// Text on a path segment, on another callout or leader, or on a marker weighs 3, because it
/// hides words. A leader that crosses a segment not ending at its point, or another leader,
/// weighs 2, because it can point to the wrong place. A leader that passes through a marker
/// weighs 3 per marker, and one that only grazes a marker weighs 1 per marker, without a cap, so
/// a leader through a dense cluster costs more than a leader past one marker. Markers centered
/// inside the ring of the callout point do not count, and coincident markers count once. Text
/// that a horizontal major grid line crosses weighs 1. Among positions of equal weight, the
/// callout takes the one whose box lies farthest from the path and the placed callouts, with a
/// small preference for short leaders off the major grid lines and for text that no vertical
/// grid line crosses. A second pass, which DesignOptPy does not make, places each
/// callout again against all the others, so an early callout does not keep a place that a later
/// one can only reach by crossing its leader.
fn place_callouts(
    items: &[(usize, String)],
    path: &[Option<(f64, f64)>],
    rect: Rect,
    grid: &(Vec<f64>, Vec<f64>),
    style: CalloutStyle,
    text: FrameText,
) -> Vec<PlacedCallout> {
    let segments: Vec<IndexedSegment> = path
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| Some((i, pair[0]?, pair[1]?)))
        .collect();
    let clearance_to_path = |p: (f64, f64), skip: &[usize]| {
        segments
            .iter()
            .filter(|(i, _, _)| !skip.contains(i))
            .map(|(_, a, b)| segment_distance(p, *a, *b))
            .fold(f64::INFINITY, f64::min)
    };
    let marker = style.marker;
    // Sixteen directions (right and up positive) with their horizontal anchors and whether the
    // text sits above (1), beside (0), or below (-1) the leader end.
    let directions: [(f64, f64, &[CalloutSide], i32); 16] = [
        (1.0, 0.7, &[CalloutSide::Left], 1),
        (-1.0, 0.7, &[CalloutSide::Right], 1),
        (1.0, -0.7, &[CalloutSide::Left], -1),
        (-1.0, -0.7, &[CalloutSide::Right], -1),
        (1.2, 0.0, &[CalloutSide::Left], 0),
        (-1.2, 0.0, &[CalloutSide::Right], 0),
        (1.0, 0.35, &[CalloutSide::Left], 0),
        (-1.0, 0.35, &[CalloutSide::Right], 0),
        (1.0, -0.35, &[CalloutSide::Left], 0),
        (-1.0, -0.35, &[CalloutSide::Right], 0),
        (0.35, 1.0, &[CalloutSide::Left, CalloutSide::Center], 1),
        (-0.35, 1.0, &[CalloutSide::Right, CalloutSide::Center], 1),
        (0.35, -1.0, &[CalloutSide::Left, CalloutSide::Center], -1),
        (-0.35, -1.0, &[CalloutSide::Right, CalloutSide::Center], -1),
        (
            0.0,
            1.0,
            &[CalloutSide::Left, CalloutSide::Center, CalloutSide::Right],
            1,
        ),
        (
            0.0,
            -1.0,
            &[CalloutSide::Left, CalloutSide::Center, CalloutSide::Right],
            -1,
        ),
    ];
    // The best place of one callout against the callouts placed so far.
    let place = |index: &usize, label: &String, placed: &[PlacedCallout]| {
        let anchor = path.get(*index).copied().flatten()?;
        // The text box with 3 pixels of halo on each side.
        let half = (
            0.5 * text_width(&text.markup(label), style.size) + 3.0,
            0.55 * style.size + 1.0,
        );
        let adjacent: Vec<usize> = [index.checked_sub(1), Some(*index)]
            .into_iter()
            .flatten()
            .collect();
        let others: Vec<(f64, f64)> = path
            .iter()
            .enumerate()
            .filter(|(i, _)| i != index)
            .filter_map(|(_, p)| *p)
            .collect();
        // A leader starts at the ring edge; markers centered inside the ring do not count
        // against it. A marker centered outside the ring counts even when its disk overlaps the
        // ring: a leader that leaves the ring through it reads as a leader to that marker.
        // Coincident markers draw as one, so they count once.
        let mut outside_ring: Vec<(f64, f64)> = Vec::new();
        for p in others
            .iter()
            .copied()
            .filter(|p| (p.0 - anchor.0).hypot(p.1 - anchor.1) > style.ring)
        {
            if !outside_ring
                .iter()
                .any(|q| (p.0 - q.0).hypot(p.1 - q.1) < 0.5)
            {
                outside_ring.push(p);
            }
        }
        let mut best: Option<((bool, i32, f64), PlacedCallout)> = None;
        for reach in [36.0, 58.0, 80.0, 102.0, 125.0, 152.0] {
            for (step_x, step_y, sides, vertical) in directions {
                for &side in sides {
                    let (offset_x, offset_y) = (reach * step_x, -reach * step_y);
                    let end = (anchor.0 + offset_x, anchor.1 + offset_y);
                    let center = (
                        end.0
                            + match side {
                                CalloutSide::Left => half.0,
                                CalloutSide::Right => -half.0,
                                CalloutSide::Center => 0.0,
                            },
                        end.1 - f64::from(vertical) * half.1,
                    );
                    let mut violations = 0;
                    let box_gaps: Vec<f64> = placed
                        .iter()
                        .map(|other| {
                            ((center.0 - other.center.0).abs() - half.0 - other.half.0)
                                .max((center.1 - other.center.1).abs() - half.1 - other.half.1)
                        })
                        .collect();
                    let mut clearance = f64::INFINITY;
                    for sx in [-1.0, 0.0, 1.0] {
                        for sy in [-1.0, 0.0, 1.0] {
                            let sample = (center.0 + sx * half.0, center.1 + sy * half.1);
                            clearance = clearance.min(clearance_to_path(sample, &[]));
                        }
                    }
                    clearance = box_gaps.iter().copied().fold(clearance, f64::min);
                    if segments
                        .iter()
                        .any(|(_, a, b)| segment_crosses_box(*a, *b, center, half))
                    {
                        violations += 3;
                    }
                    if box_gaps.iter().any(|gap| *gap < 4.0) {
                        violations += 3;
                    }
                    if placed
                        .iter()
                        .any(|other| segment_crosses_box(other.start, other.end, center, half))
                    {
                        violations += 3;
                    }
                    let length = offset_x.hypot(offset_y);
                    let start = (
                        anchor.0 + style.ring * offset_x / length,
                        anchor.1 + style.ring * offset_y / length,
                    );
                    if placed
                        .iter()
                        .any(|other| segment_crosses_box(start, end, other.center, other.half))
                    {
                        violations += 3;
                    }
                    if placed
                        .iter()
                        .any(|other| segments_cross(start, end, other.start, other.end))
                    {
                        violations += 2;
                    }
                    if !others.is_empty() {
                        // The text box keeps clear of every other marker, not only of the lines.
                        let box_gap = others
                            .iter()
                            .map(|p| {
                                ((p.0 - center.0).abs() - half.0)
                                    .max((p.1 - center.1).abs() - half.1)
                            })
                            .fold(f64::INFINITY, f64::min);
                        clearance = clearance.min(box_gap - marker);
                        violations += if box_gap < 0.0 {
                            3
                        } else if box_gap < marker {
                            1
                        } else {
                            0
                        };
                    }
                    // The leader keeps clear of segments that do not end at its point and of
                    // markers outside the ring, or it would seem to point there.
                    let mut leader_clearance = f64::INFINITY;
                    for fraction in [0.0, 0.25, 0.5, 0.75, 1.0] {
                        let sample = (
                            start.0 + fraction * (end.0 - start.0),
                            start.1 + fraction * (end.1 - start.1),
                        );
                        leader_clearance =
                            leader_clearance.min(clearance_to_path(sample, &adjacent));
                        for p in &outside_ring {
                            leader_clearance = leader_clearance
                                .min((p.0 - sample.0).hypot(p.1 - sample.1) - marker);
                        }
                    }
                    let distances: Vec<f64> = outside_ring
                        .iter()
                        .map(|p| segment_distance(*p, start, end))
                        .collect();
                    let through = distances.iter().filter(|d| **d < marker).count() as i32;
                    let near = distances.iter().filter(|d| **d < marker + 2.8).count() as i32;
                    let touched = 3 * through + near - through;
                    let crosses = segments
                        .iter()
                        .filter(|(i, _, _)| !adjacent.contains(i))
                        .any(|(_, a, b)| segments_cross(start, end, *a, *b));
                    if crosses {
                        violations += 2;
                    } else if leader_clearance < 2.8 && touched == 0 {
                        violations += 1;
                    }
                    violations += touched;
                    clearance = clearance.min(leader_clearance).min(14.0) - 0.05 * (length - 36.0);
                    // A leader on a major grid line looks like a highlighted grid line.
                    let on_grid = (offset_x == 0.0
                        && grid.0.iter().any(|x| (x - anchor.0).abs() < 2.0))
                        || (offset_y == 0.0 && grid.1.iter().any(|y| (y - anchor.1).abs() < 2.0));
                    if on_grid {
                        clearance -= 7.0;
                    }
                    // A grid line through the text shows between the glyphs, past the halo, and
                    // reads as strokes of the text. A horizontal one runs along the text: a near
                    // miss. A vertical one crosses it only briefly: a small preference.
                    if grid.1.iter().any(|y| (y - center.1).abs() < half.1 - 2.0) {
                        violations += 1;
                    }
                    if grid.0.iter().any(|x| (x - center.0).abs() < half.0 - 2.0) {
                        clearance -= 7.0;
                    }
                    let inside = center.0 - half.0 >= rect.left
                        && center.0 + half.0 <= rect.left + rect.width
                        && center.1 - half.1 >= rect.top
                        && center.1 + half.1 <= rect.top + rect.height;
                    let score = (!inside, violations, -clearance);
                    let better = best.as_ref().is_none_or(|(current, _)| {
                        (score.0, score.1)
                            .cmp(&(current.0, current.1))
                            .then(score.2.total_cmp(&current.2))
                            .is_lt()
                    });
                    if better {
                        best = Some((
                            score,
                            PlacedCallout {
                                text: label.clone(),
                                start,
                                end,
                                side,
                                center,
                                half,
                            },
                        ));
                    }
                }
            }
        }
        best.map(|(_, callout)| callout)
    };
    let mut placed: Vec<PlacedCallout> = Vec::new();
    let mut placed_items = Vec::new();
    for (index, label) in items {
        if let Some(callout) = place(index, label, &placed) {
            placed.push(callout);
            placed_items.push((index, label));
        }
    }
    // A second pass places each callout again against all the others, so an early callout does
    // not keep a place that a later one can only reach by crossing its leader.
    for (number, (index, label)) in placed_items.into_iter().enumerate() {
        let others: Vec<PlacedCallout> = placed
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != number)
            .map(|(_, callout)| callout.clone())
            .collect();
        if let Some(callout) = place(index, label, &others) {
            placed[number] = callout;
        }
    }
    placed
}

/// Draw the leader of one placed callout: a thin line with a white edge, so a crossing that no
/// position avoids reads as one line over the other. [`draw_panel`] draws every leader below the
/// markers, so a leader never cuts a marker.
fn draw_leader(svg: &mut String, callout: &PlacedCallout) {
    let (start, end) = (callout.start, callout.end);
    let length = (end.0 - start.0).hypot(end.1 - start.1);
    // The leader stops 1.5 pixels short of the text.
    let stop = if length > 0.0 {
        (
            end.0 - 1.5 * (end.0 - start.0) / length,
            end.1 - 1.5 * (end.1 - start.1) / length,
        )
    } else {
        end
    };
    write!(
        svg,
        "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"#ffffff\" stroke-width=\"2.6\" fill=\"none\"/><path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"#555555\" stroke-width=\"1\" fill=\"none\"/>",
        start.0, start.1, stop.0, stop.1, start.0, start.1, stop.0, stop.1
    )
    .unwrap();
}

/// Draw the text of one placed callout with a white halo, above the markers.
fn draw_callout_text(
    svg: &mut String,
    callout: &PlacedCallout,
    size: f64,
    color: [u8; 3],
    text: FrameText,
) {
    let anchor = match callout.side {
        CalloutSide::Left => Anchor::Start,
        CalloutSide::Center => Anchor::Middle,
        CalloutSide::Right => Anchor::End,
    };
    // The leader end is a corner or an edge middle of the text box; the box holds the text
    // with its halo.
    let x = match callout.side {
        CalloutSide::Left => callout.center.0 - callout.half.0 + 3.0,
        CalloutSide::Center => callout.center.0,
        CalloutSide::Right => callout.center.0 + callout.half.0 - 3.0,
    };
    // An opaque white box under the text (inside its halo), so a gridline that no place avoids
    // does not show between the glyphs, as in DesignOptPy.
    write!(
        svg,
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"#ffffff\"/>",
        callout.center.0 - callout.half.0 + 1.5,
        callout.center.1 - callout.half.1 + 1.0,
        2.0 * callout.half.0 - 3.0,
        2.0 * callout.half.1 - 2.0,
    )
    .unwrap();
    text_lines(
        svg,
        x,
        callout.center.1 + 0.35 * size,
        &callout.text,
        anchor,
        size,
        color,
        true,
        text.interpreter,
    );
}

/// Draw the off-scale mark of an edge at the screen height `edge`: an arrow whose open head
/// touches the edge at `x[0]` when `x[0] == x[1]`, else a bracket from `x[0]` to `x[1]` with one
/// arrow at its middle. `toward` is 1 for the top edge (the arrow points up) and -1 for the
/// bottom edge.
fn edge_mark(svg: &mut String, x: [f64; 2], edge: f64, toward: f64, color: [u8; 3]) {
    // Screen height at `depth` pixels inside the axes from the edge.
    let inside = |depth: f64| edge + toward * depth;
    let middle = 0.5 * (x[0] + x[1]);
    let mut d = String::new();
    if x[0] != x[1] {
        // The bracket lies 12 pixels inside the edge, where a single arrow starts.
        write!(
            d,
            "M{:.2},{:.2}V{:.2}H{:.2}V{:.2}",
            x[0],
            inside(16.0),
            inside(12.0),
            x[1],
            inside(16.0)
        )
        .unwrap();
    }
    write!(
        d,
        "M{middle:.2},{:.2}V{edge:.2}M{:.2},{:.2}L{middle:.2},{edge:.2}L{:.2},{:.2}",
        inside(12.0),
        middle - 3.5,
        inside(4.5),
        middle + 3.5,
        inside(4.5)
    )
    .unwrap();
    write!(
        svg,
        "<path d=\"{d}\" stroke=\"{}\" stroke-width=\"1.4\" fill=\"none\"/>",
        hex(color)
    )
    .unwrap();
}

/// Draw one open arrowhead (4.5 pixels long, 6 wide) on the screen segment from `start` to
/// `end` at the first place of [`Mark::Heads`] that keeps `clear` pixels from the segment ends
/// and from every visible point of `avoid`, clear of crossings.
fn direction_head(
    svg: &mut String,
    start: (f64, f64),
    end: (f64, f64),
    avoid: &[Option<(f64, f64)>],
    clear: f64,
    color: [u8; 3],
) {
    let (dx, dy) = (end.0 - start.0, end.1 - start.1);
    let length = dx.hypot(dy);
    if length.is_nan() || length <= 0.0 {
        return;
    }
    let (ux, uy) = (dx / length, dy / length);
    for fraction in [0.5_f64, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.15, 0.85] {
        if fraction.min(1.0 - fraction) * length < clear {
            continue;
        }
        let (mx, my) = (start.0 + fraction * dx, start.1 + fraction * dy);
        if avoid
            .iter()
            .flatten()
            .any(|(x, y)| (x - mx).hypot(y - my) < clear)
        {
            continue;
        }
        // Keep both arms off nearby segments. A gap does not join its neighbors.
        if avoid.windows(2).any(|pair| {
            matches!(pair, [Some(a), Some(b)] if (*a, *b) != (start, end)
                && segment_distance((mx, my), *a, *b) < 5.0)
        }) {
            continue;
        }
        // The tip lies half a head length ahead of the place; the arms reach back from it.
        let (tx, ty) = (mx + 2.25 * ux, my + 2.25 * uy);
        let (bx, by) = (tx - 4.5 * ux, ty - 4.5 * uy);
        write!(
            svg,
            "<path d=\"M{:.2},{:.2}L{tx:.2},{ty:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"1.2\" fill=\"none\" stroke-linejoin=\"miter\"/>",
            bx - 3.0 * uy,
            by + 3.0 * ux,
            bx + 3.0 * uy,
            by - 3.0 * ux,
            hex(color)
        )
        .unwrap();
        return;
    }
}

/// Draw one panel: grid, marks, axes, ticks, labels, and titles, with the sizes of `text`. The
/// vertical axis label is centered at the screen height `label_y`.
fn draw_panel(
    svg: &mut String,
    panel: &Panel,
    rect: Rect,
    clip: usize,
    text: FrameText,
    label_y: f64,
) {
    let px = |value: f64| panel.x.fraction(value).map(|f| rect.left + rect.width * f);
    let py = |value: f64| {
        panel
            .y
            .fraction(value)
            .map(|f| rect.top + rect.height * (1.0 - f))
    };
    let point = |p: [f64; 2]| -> Option<(f64, f64)> { Some((px(p[0])?, py(p[1])?)) };
    let label_size = panel.axis_label_size(text);
    let label_attributes = panel.axis_label_attributes(text);
    let pos_x = |pos: Pos| match pos {
        Pos::Data(v) => px(v),
        Pos::Frac(f) => Some(rect.left + rect.width * f),
    };
    let pos_y = |pos: Pos| match pos {
        Pos::Data(v) => py(v),
        Pos::Frac(f) => Some(rect.top + rect.height * (1.0 - f)),
    };
    let x_count = horizontal_count(rect.width, text);
    let y_ticks = panel.y.ticks(vertical_count(rect.height, text));
    let mut x_ticks = panel.x.ticks(x_count);
    // Fewer ticks until the horizontal labels leave a gap of 12 pixels.
    if matches!(panel.x.ticks, TickSpec::Auto | TickSpec::Integer) && !panel.x.log {
        let mut count = x_count;
        while count > 2 {
            let widest = x_ticks
                .iter()
                .map(|(_, t)| text_width(&tick_markup(t), text.ticks))
                .fold(0.0, f64::max);
            let spacing = if x_ticks.len() > 1 {
                rect.width / (x_ticks.len() - 1) as f64
            } else {
                rect.width
            };
            if spacing >= widest + 12.0 {
                break;
            }
            count -= 1;
            x_ticks = panel.x.ticks(count);
        }
    }
    // Grid lines behind the data.
    let mut grid = String::new();
    if panel.vertical_grid {
        for (value, _) in &x_ticks {
            if let Some(x) = px(*value) {
                write!(grid, "M{x:.2},{:.2}v{:.2}", rect.top, rect.height).unwrap();
            }
        }
    }
    if panel.grid {
        for (value, _) in &y_ticks {
            if let Some(y) = py(*value) {
                write!(grid, "M{:.2},{y:.2}h{:.2}", rect.left, rect.width).unwrap();
            }
        }
    }
    write!(
        svg,
        "<path d=\"{grid}\" stroke=\"{GRID}\" stroke-width=\"{GRID_PIXELS:.2}\" fill=\"none\"/><g clip-path=\"url(#panel-{clip})\">"
    )
    .unwrap();
    let mut outside = String::new();
    // Rings mark single points and lie above the axis lines, so an axis never crosses a ring.
    let mut rings = String::new();
    // Glyphs centered inside the data area lie outside the clip path and above the axis lines, as
    // Matplotlib markers with `clip_on=False`: a design on a limit is a whole marker, not a half.
    // Glyphs centered outside the data area stay clipped.
    let mut markers = String::new();
    // A line inside the data area that runs along an axis (a share of zero, for example) lies
    // outside the clip path and above the axis lines, as a Matplotlib line with `clip_on=False`:
    // otherwise the axis line covers it.
    let mut edge_lines = String::new();
    // Callouts are placed before any mark is drawn. Their leaders lie below the markers, from
    // the first glyph mark on, so a leader never cuts a marker; their texts and rings lie above.
    let callout_grid = (
        x_ticks
            .iter()
            .filter_map(|(v, _)| px(*v))
            .collect::<Vec<f64>>(),
        y_ticks
            .iter()
            .filter_map(|(v, _)| py(*v))
            .collect::<Vec<f64>>(),
    );
    let mut placed_callouts: Vec<Vec<PlacedCallout>> = Vec::new();
    for mark in &panel.marks {
        if let Mark::Callouts {
            items,
            path,
            ring,
            marker,
            size,
            ..
        } = mark
        {
            let screen: Vec<Option<(f64, f64)>> = path.iter().map(|p| point(*p)).collect();
            let style = CalloutStyle {
                ring: *ring,
                marker: *marker,
                size: *size,
            };
            placed_callouts.push(place_callouts(
                items,
                &screen,
                rect,
                &callout_grid,
                style,
                text,
            ));
        }
    }
    let mut leaders = !placed_callouts.is_empty();
    let mut callout_index = 0;
    // Start of the marks after a `Mark::Raise` in the SVG text.
    let mut raised_from = None;
    for mark in &panel.marks {
        // The leaders keep the clipping of the callouts: they lie outside the clipped group.
        if leaders && matches!(mark, Mark::Glyphs { .. } | Mark::Callouts { .. }) {
            svg.push_str("</g>");
            for callout in placed_callouts.iter().flatten() {
                draw_leader(svg, callout);
            }
            write!(svg, "<g clip-path=\"url(#panel-{clip})\">").unwrap();
            leaders = false;
        }
        match mark {
            Mark::Raise => {
                raised_from.get_or_insert(svg.len());
            }
            Mark::Line { points, stroke } => {
                let mut d = String::new();
                let mut connected = false;
                let mut inside = true;
                let mut on_axis = false;
                let mut previous: Option<(f64, f64)> = None;
                for p in points {
                    match point(*p) {
                        Some((x, y)) => {
                            write!(d, "{}{x:.2},{y:.2}", if connected { 'L' } else { 'M' })
                                .unwrap();
                            inside &= (rect.left - 0.5..=rect.left + rect.width + 0.5).contains(&x)
                                && (rect.top - 0.5..=rect.top + rect.height + 0.5).contains(&y);
                            // A segment on the bottom or the left axis line.
                            if let Some((x0, y0)) = previous.filter(|_| connected) {
                                let base = rect.top + rect.height;
                                on_axis |= ((y0 - base).abs() < 0.5 && (y - base).abs() < 0.5)
                                    || ((x0 - rect.left).abs() < 0.5
                                        && (x - rect.left).abs() < 0.5);
                            }
                            previous = Some((x, y));
                            connected = true;
                        }
                        None => connected = false,
                    }
                }
                if !d.is_empty() {
                    let target = if inside && on_axis {
                        &mut edge_lines
                    } else {
                        &mut *svg
                    };
                    write!(
                        target,
                        "<path d=\"{d}\" fill=\"none\" stroke-linejoin=\"round\"{}/>",
                        stroke.attributes()
                    )
                    .unwrap();
                }
            }
            Mark::Glyphs {
                points,
                shape,
                radius,
                paint,
            } => {
                for p in points {
                    if let Some((x, y)) = point(*p) {
                        let inside = (rect.left - 0.5..=rect.left + rect.width + 0.5).contains(&x)
                            && (rect.top - 0.5..=rect.top + rect.height + 0.5).contains(&y);
                        // After `Mark::Raise`, a glyph lies above the other glyphs.
                        let target = if inside && raised_from.is_none() {
                            &mut markers
                        } else {
                            &mut *svg
                        };
                        glyph_svg(target, *shape, x, y, *radius, *paint);
                    }
                }
            }
            Mark::Polygon { points, fill } => {
                let screen: Vec<(f64, f64)> = points.iter().filter_map(|p| point(*p)).collect();
                if screen.len() >= 3 {
                    let mut d = String::new();
                    for (index, (x, y)) in screen.iter().enumerate() {
                        write!(d, "{}{x:.2},{y:.2}", if index == 0 { 'M' } else { 'L' }).unwrap();
                    }
                    d.push('Z');
                    fill_path(svg, &d, fill);
                }
            }
            Mark::Rect { x, y, fill } => {
                if let (Some(x0), Some(x1), Some(y0), Some(y1)) = (
                    px(x[0]),
                    px(x[1]),
                    py(y[0])
                        .or_else(|| (panel.y.log && y[0] <= 0.0).then_some(rect.top + rect.height)),
                    py(y[1]),
                ) {
                    fill_rect(
                        svg,
                        Rect {
                            left: x0.min(x1),
                            top: y0.min(y1),
                            width: (x1 - x0).abs(),
                            height: (y1 - y0).abs(),
                        },
                        fill,
                    );
                }
            }
            Mark::Span { x, y, fill } => {
                if let (Some(x0), Some(x1)) = (pos_x(Pos::Data(x[0])), pos_x(Pos::Data(x[1]))) {
                    let y0 = rect.top + rect.height * (1.0 - y[1]);
                    let y1 = rect.top + rect.height * (1.0 - y[0]);
                    fill_rect(
                        svg,
                        Rect {
                            left: x0.min(x1),
                            top: y0,
                            width: (x1 - x0).abs(),
                            height: y1 - y0,
                        },
                        fill,
                    );
                }
            }
            Mark::HLine { y, x, stroke } => {
                if let (Some(y), Some(x0), Some(x1)) = (py(*y), pos_x(x[0]), pos_x(x[1])) {
                    write!(
                        svg,
                        "<path d=\"M{x0:.2},{y:.2}H{x1:.2}\" fill=\"none\"{}/>",
                        stroke.attributes()
                    )
                    .unwrap();
                }
            }
            Mark::VLine { x, stroke } => {
                if let Some(x) = px(*x) {
                    write!(
                        svg,
                        "<path d=\"M{x:.2},{:.2}v{:.2}\" fill=\"none\"{}/>",
                        rect.top,
                        rect.height,
                        stroke.attributes()
                    )
                    .unwrap();
                }
            }
            Mark::Text {
                x,
                y,
                dx,
                dy,
                text: label,
                anchor,
                color,
                size,
                clip,
            } => {
                if let (Some(sx), Some(sy)) = (pos_x(*x), pos_y(*y)) {
                    let target = if *clip { &mut *svg } else { &mut outside };
                    text_lines(
                        target,
                        sx + dx,
                        sy + dy,
                        label,
                        *anchor,
                        *size,
                        *color,
                        true,
                        text.interpreter,
                    );
                }
            }
            Mark::Arrow { x, color } => {
                if let Some(sx) = px(*x) {
                    edge_mark(&mut outside, [sx, sx], rect.top, 1.0, *color);
                }
            }
            Mark::Bracket { x, color } => {
                if let (Some(x0), Some(x1)) = (px(x[0]), px(x[1])) {
                    edge_mark(&mut outside, [x0, x1], rect.top, 1.0, *color);
                }
            }
            Mark::ArrowBelow { x, color } => {
                if let Some(sx) = px(*x) {
                    edge_mark(&mut outside, [sx, sx], rect.top + rect.height, -1.0, *color);
                }
            }
            Mark::BracketBelow { x, color } => {
                if let (Some(x0), Some(x1)) = (px(x[0]), px(x[1])) {
                    edge_mark(&mut outside, [x0, x1], rect.top + rect.height, -1.0, *color);
                }
            }
            Mark::Heads {
                segments,
                avoid,
                clear,
            } => {
                let avoid: Vec<_> = avoid.iter().map(|p| point(*p)).collect();
                for ([a, b], color) in segments {
                    if let (Some(start), Some(end)) = (point(*a), point(*b)) {
                        direction_head(svg, start, end, &avoid, *clear, *color);
                    }
                }
            }
            Mark::Callouts { size, color, .. } => {
                for placed in &placed_callouts[callout_index] {
                    draw_callout_text(&mut outside, placed, *size, *color, text);
                }
                callout_index += 1;
            }
            Mark::Ring {
                point: p,
                radius,
                color,
            } => {
                if let Some((x, y)) = point(*p) {
                    write!(
                        rings,
                        "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{radius:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.2\"/>",
                        hex(*color)
                    )
                    .unwrap();
                }
            }
            Mark::Triangles { triangles, fill } => {
                let mut d = String::new();
                for triangle in triangles {
                    let corners: Vec<(f64, f64)> =
                        triangle.iter().filter_map(|p| point(*p)).collect();
                    if corners.len() == 3 {
                        for (index, (x, y)) in corners.iter().enumerate() {
                            write!(d, "{}{x:.2},{y:.2}", if index == 0 { 'M' } else { 'L' })
                                .unwrap();
                        }
                        d.push('Z');
                    }
                }
                if !d.is_empty() {
                    fill_path(svg, &d, fill);
                }
            }
            Mark::Segments { segments, stroke } => {
                let mut d = String::new();
                for [a, b] in segments {
                    if let (Some((x0, y0)), Some((x1, y1))) = (point(*a), point(*b)) {
                        write!(d, "M{x0:.2},{y0:.2}L{x1:.2},{y1:.2}").unwrap();
                    }
                }
                if !d.is_empty() {
                    write!(
                        svg,
                        "<path d=\"{d}\" fill=\"none\" stroke-linecap=\"round\"{}/>",
                        stroke.attributes()
                    )
                    .unwrap();
                }
            }
        }
    }
    let raised = raised_from.map_or_else(String::new, |at| svg.split_off(at));
    svg.push_str("</g>");
    svg.push_str(&outside);
    // Axis lines and ticks.
    let bottom = rect.top + rect.height;
    let right = rect.left + rect.width;
    let mut axes = format!(
        "M{:.2},{bottom:.2}H{right:.2}M{:.2},{:.2}V{bottom:.2}",
        rect.left, rect.left, rect.top
    );
    for (value, _) in &x_ticks {
        if let Some(x) = px(*value) {
            write!(axes, "M{x:.2},{bottom:.2}v5").unwrap();
        }
    }
    for (value, _) in y_ticks.iter().filter(|_| panel.y.tick_marks) {
        if let Some(y) = py(*value) {
            write!(axes, "M{:.2},{y:.2}h-5", rect.left).unwrap();
        }
    }
    let right_ticks = panel
        .right
        .as_ref()
        .map(|axis| axis.ticks(vertical_count(rect.height, text)))
        .unwrap_or_default();
    if let Some(axis) = &panel.right {
        write!(axes, "M{right:.2},{:.2}V{bottom:.2}", rect.top).unwrap();
        for (value, _) in &right_ticks {
            if let Some(f) = axis.fraction(*value) {
                write!(
                    axes,
                    "M{right:.2},{:.2}h5",
                    rect.top + rect.height * (1.0 - f)
                )
                .unwrap();
            }
        }
    }
    if let Some(axis) = &panel.top {
        write!(axes, "M{:.2},{:.2}H{right:.2}", rect.left, rect.top).unwrap();
        for (value, _) in &axis.ticks {
            if let Some(x) = px(*value) {
                write!(axes, "M{x:.2},{:.2}v-5", rect.top).unwrap();
            }
        }
    }
    if let Some((color, width)) = panel.edge {
        // Outside the clip path, so the line keeps its whole width.
        let mut d = String::new();
        if panel.top.is_none() {
            write!(d, "M{:.2},{:.2}H{right:.2}", rect.left, rect.top).unwrap();
        }
        if panel.right.is_none() {
            write!(d, "M{right:.2},{:.2}V{bottom:.2}", rect.top).unwrap();
        }
        if !d.is_empty() {
            write!(
                svg,
                "<path d=\"{d}\" stroke=\"{}\" stroke-width=\"{width:.2}\" fill=\"none\"/>",
                hex(color)
            )
            .unwrap();
        }
    }
    write!(
        svg,
        "<path d=\"{axes}\" stroke=\"{AXIS}\" stroke-width=\"{SPINE_PIXELS:.2}\" fill=\"none\"/>"
    )
    .unwrap();
    svg.push_str(&edge_lines);
    svg.push_str(&markers);
    if !raised.is_empty() {
        write!(svg, "<g clip-path=\"url(#panel-{clip})\">{raised}</g>").unwrap();
    }
    svg.push_str(&rings);
    // Break marks: two short diagonal strokes at each end of the broken edge.
    let mut breaks = String::new();
    for (flag, y) in [(panel.break_bottom, bottom), (panel.break_top, rect.top)] {
        if flag {
            for x in [rect.left, right] {
                write!(
                    breaks,
                    "M{:.2},{:.2}l8,-6M{:.2},{:.2}l8,-6",
                    x - 4.0,
                    y + 1.0,
                    x - 4.0,
                    y + 5.0
                )
                .unwrap();
            }
        }
    }
    if !breaks.is_empty() {
        write!(
            svg,
            "<path d=\"{breaks}\" stroke=\"{AXIS}\" stroke-width=\"1.1\" fill=\"none\"/>"
        )
        .unwrap();
    }
    if panel.x.tick_labels {
        for (value, label) in &x_ticks {
            if let Some(x) = px(*value) {
                write!(
                    svg,
                    "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"middle\">{}</text>",
                    bottom + 8.0 + text.ticks,
                    tick_markup(label)
                )
                .unwrap();
            }
        }
    }
    let y_width = tick_width(&panel.y, vertical_count(rect.height, text), text);
    if panel.y.tick_labels {
        for (value, label) in &y_ticks {
            if let Some(y) = py(*value) {
                // A category label with line breaks, such as a long row name, stands centered
                // on its tick, one line per text size.
                let lines: Vec<&str> = label.split('\n').collect();
                let first = y - 0.5 * (lines.len() - 1) as f64 * text.ticks;
                for (index, line) in lines.iter().enumerate() {
                    write!(
                        svg,
                        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\">{}</text>",
                        rect.left - 8.0,
                        first + index as f64 * text.ticks + text.ticks * 0.35,
                        tick_markup(line)
                    )
                    .unwrap();
                }
            }
        }
    }
    if let Some(axis) = &panel.right {
        let widest = tick_width(axis, vertical_count(rect.height, text), text);
        for (value, label) in &right_ticks {
            if let Some(f) = axis.fraction(*value) {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\">{}</text>",
                    right + 8.0,
                    rect.top + rect.height * (1.0 - f) + text.ticks * 0.35,
                    tick_markup(label)
                )
                .unwrap();
            }
        }
        for (index, line) in axis
            .label
            .split('\n')
            .enumerate()
            .filter(|_| !axis.label.is_empty())
        {
            write!(
                svg,
                "<text transform=\"translate({:.2},{:.2}) rotate(90)\" text-anchor=\"middle\"{}>{}</text>",
                right + 10.0 + widest + 4.0 + index as f64 * (label_size + 4.0),
                rect.top + rect.height / 2.0,
                label_attributes,
                text.markup(line)
            )
            .unwrap();
        }
    }
    if let Some(axis) = &panel.top {
        for (value, label) in &axis.ticks {
            if let Some(x) = px(*value) {
                write!(
                    svg,
                    "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"middle\">{}</text>",
                    rect.top - 9.0,
                    tick_markup(label)
                )
                .unwrap();
            }
        }
        write!(
            svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\"{}>{}</text>",
            rect.left + rect.width / 2.0,
            rect.top - 9.0 - text.ticks - 6.0,
            label_attributes,
            text.markup(&axis.label)
        )
        .unwrap();
    }
    if !panel.x.label.is_empty() {
        for (index, line) in panel.x.label.split('\n').enumerate() {
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\"{}>{}</text>",
                rect.left + rect.width / 2.0,
                bottom
                    + if panel.x.tick_labels {
                        8.0 + text.ticks + 4.0
                    } else {
                        6.0
                    }
                    + label_size
                    + index as f64 * (label_size + 4.0),
                label_attributes,
                text.markup(line)
            )
            .unwrap();
        }
    }
    if !panel.y.label.is_empty() {
        let label_lines: Vec<&str> = panel.y.label.split('\n').collect();
        let gap = if y_width > 0.0 { y_width + 9.0 } else { 0.0 };
        for (index, line) in label_lines.iter().enumerate() {
            let offset = (label_lines.len() - 1 - index) as f64 * (label_size + 4.0);
            write!(
                svg,
                "<text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\"{}>{}</text>",
                rect.left - 8.0 - gap - 4.0 - offset,
                label_y,
                label_attributes,
                text.markup(line)
            )
            .unwrap();
        }
    }
    let title_base = rect.top
        - 6.0
        - panel.top.as_ref().map_or(0.0, |top| {
            8.0 + text.ticks + 4.0 + lines(&top.label) as f64 * (label_size + 4.0)
        });
    if !panel.title_left.is_empty() {
        let count = lines(&panel.title_left);
        let left_size = panel.title_left_size.unwrap_or(text.caption);
        for (index, line) in panel.title_left.split('\n').enumerate() {
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{}\"{}>{}</text>",
                rect.left,
                title_base - (count - 1 - index) as f64 * (left_size + 3.0),
                size_text(left_size),
                panel
                    .title_left_color
                    .map_or(String::new(), |color| format!(" fill=\"{}\"", hex(color))),
                text.markup(line)
            )
            .unwrap();
        }
    }
    // The side key: one column of entries right of the axes, centered on the axes height.
    let key_top = rect.top + 0.5 * (rect.height - panel.side_key.len() as f64 * text.legend_row);
    for (index, key) in panel.side_key.iter().enumerate() {
        let middle = key_top + (index as f64 + 0.5) * text.legend_row;
        let x = right + 10.0;
        draw_key(svg, key, x, middle, text);
        write!(
            svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{}\">{}</text>",
            key.text_left(x, text),
            middle + text.legend * 0.35,
            size_text(text.legend),
            key.markup(text).unwrap_or_default()
        )
        .unwrap();
    }
    let count = panel.title_right.len();
    let right_size = panel.title_right_size.unwrap_or(text.caption);
    for (index, line) in panel.title_right.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{right:.2}\" y=\"{:.2}\" text-anchor=\"end\" font-size=\"{}\" fill=\"{}\">{}</text>",
            title_base - (count - 1 - index) as f64 * (right_size + 3.0),
            size_text(right_size),
            hex(panel.title_right_color),
            text.markup(line)
        )
        .unwrap();
    }
}

#[cfg(test)]
#[path = "../tests/private/sso_callout_density.rs"]
mod callout_density_tests;

#[cfg(test)]
#[path = "../tests/private/sso_note_lines.rs"]
mod note_lines_tests;
