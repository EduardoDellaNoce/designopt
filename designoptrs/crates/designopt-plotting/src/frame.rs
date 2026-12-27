// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Figure frame of every Cartesian plot: layout, axes, ticks, legend, color key, and markers.
//!
//! The frame places, from top to bottom, the title, an optional method note, the legend, the
//! data area, the tick labels, the horizontal-axis label, and the count note. The legend sits
//! above the data area, so it never covers data. An optional color key (colorbar) sits to the
//! right of the data area. Tick values are "nice" numbers (1, 2, 2.5, or 5 times a power of
//! ten), so a reader can interpolate between ticks. The tick density follows the rule of
//! Matplotlib's `AutoLocator`, which DesignOptPy uses: the axis length in tick-label heights sets
//! the number of bins, so ticks keep one spacing at one text size, and every tick is labeled.
//! The labels of one axis share one decimal count, the fewest that write every tick exactly, so
//! no label looks rounded beside another ("1.80" beside "1.75"); a whole number is exact as
//! written and has no decimals ("0", "0.5", "1"). Very large or very small values share one
//! power-of-ten factor written at the end of the axis, instead of an exponent on every label.
//!
//! Logarithmic axes ([`AxisScale::Log`]) put labeled ticks at the decades `10^k` inside the
//! range, written "10" with the exponent as a superscript. When the decades exceed the tick count
//! of the axis, only the exponents that are multiples of the smallest fitting stride stay. With
//! fewer than two decades the ticks are `1, 2, 5 × 10^k`, and with fewer than two of those the
//! linear rule applies. Symmetric logarithmic axes ([`AxisScale::SymmetricLog`]) put ticks at 0
//! and at `±10^k` beyond the threshold, thinned with one stride on both signs. Where neighboring
//! labeled decades of a logarithmic axis are one decade apart, unlabeled 3-pixel minor ticks
//! without grid lines mark `2, ..., 9 × 10^k`. A symmetric logarithmic axis has no minor ticks,
//! as in Matplotlib: its decades lie close together, so minor ticks would merge into a thick
//! line. A logarithmic axis has no shared power-of-ten factor.

use crate::fonts::text_width;
use crate::panels::{COUNT_LINE_GAP, count_lines, write_count_lines};
use crate::style::{
    AXIS, BACKGROUND, FONT_FAMILY, GRID, GRID_PIXELS, LEGEND_COLUMN_GAP, LEGEND_HANDLE_GAP,
    LEGEND_HANDLE_LENGTH, LEGEND_LINE_STEP, LEGEND_ROW_GAP, MUTED_TEXT, MarkerShape, SPINE_PIXELS,
    TEXT, hex, is_light_color,
};
use crate::{AxesOptions, Axis, AxisScale, FigureOptions, FigureText, Result, SvgPlot, invalid};
use std::fmt::Write;

// Text sizes come from `FigureOptions` through `FigureText`: tick labels and the root group take
// the axes size, axis labels and color-key titles the label size, the title the title size, and
// legend entries and the method and count notes the legend size. A legend row is 1.3 legend
// sizes high, and the legend metrics of `style` (handle length, gaps) are in legend sizes too.
// Layout bands grow with the text that they hold.

/// Marker shape. All shapes of one radius enclose the same area, so peers have equal weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Circle,
    Square,
    Diamond,
    /// A filled triangle pointing down, so it differs from the open upward triangle of [`Gap`].
    Triangle,
    /// An "x" cross. The crate uses it for the bad (red) category.
    Cross,
    /// An open triangle (white inside, colored outline) below the horizontal axis: the place of
    /// a missing value. No series of the generic history and curve figures uses it as a marker,
    /// so there it cannot be read as a data point. The SSO run-history, region-evolution, and
    /// projection views use an open upward triangle as a data marker; they draw no gap marks, and
    /// a missing value breaks their lines instead.
    Gap,
    /// A filled plus sign whose arms are one third as wide as they are long. The population
    /// stage views mark selected donor members, parents, and personal best positions with it.
    Plus,
    /// A filled five-pointed star (inner radius 0.382 of the outer radius). The population stage
    /// views mark donor vectors, offspring, and the global best position with it.
    Star,
    /// A filled diagonal cross: the [`Shape::Plus`] turned by 45 degrees. The progress views mark
    /// infeasible designs with it, with a darker edge, as DesignOptPy draws its "X" marker.
    FilledCross,
}

impl Shape {
    /// Return the shape of the series with a zero-based index: circle, square, diamond, downward
    /// triangle.
    pub(crate) fn of_series(index: usize) -> Self {
        [Self::Circle, Self::Square, Self::Diamond, Self::Triangle][index % 4]
    }

    /// Return the largest extent of the shape above or below its center, in radii, without the
    /// edge stroke: the half height of the shape that [`marker_svg`] draws for a radius of 1.
    pub(crate) fn reach(self) -> f64 {
        match self {
            Self::Circle => 1.0,
            Self::Square => 0.886,
            Self::Diamond => 1.253,
            // Two thirds of the height of a triangle of side 2.694.
            Self::Triangle | Self::Gap => 1.555,
            // The arm of 0.95 radii and the round cap of its stroke.
            Self::Cross => 1.225,
            Self::Plus => 1.189,
            Self::FilledCross => 1.121,
            Self::Star => 1.673,
        }
    }
}

/// One legend sample: what the reader matches with the data.
#[derive(Clone, Debug)]
pub(crate) enum Handle {
    /// A short line with an optional dash pattern and an optional marker at its middle; `open`
    /// draws the marker as an open outline, as [`open_marker_svg`] draws the markers of a line that
    /// covers another one.
    Line {
        color: [u8; 3],
        width: f64,
        dash: Option<&'static str>,
        marker: Option<Shape>,
        open: bool,
    },
    /// A marker alone.
    Marker { color: [u8; 3], shape: Shape },
    /// The SVG of one plotted mark drawn around the point (0, 0), placed at the handle center,
    /// so the key is the mark as the plot draws it: size, fill, and edge. `half_height` is the
    /// extent of the mark above and below (0, 0) in pixels, stroke included; a mark taller than
    /// the key limit ([`KEY_HALF_HEIGHT`]) is scaled down to it.
    Mark { markup: String, half_height: f64 },
    /// A marker with a darker outline of its own color, whatever its lightness.
    OutlinedMarker { color: [u8; 3], shape: Shape },
    /// A translucent marker: a face of `color` at `opacity` with a 1-pixel `edge`, for a marker
    /// that lets the marks under it show, such as the new design of a Bayesian frame.
    TintedMarker {
        color: [u8; 3],
        opacity: f64,
        edge: [u8; 3],
        shape: Shape,
    },
    /// An open marker: a colored outline of `width` pixels around an empty center, as
    /// [`open_marker_svg`] draws it. `radius` is the plotted radius in pixels, which the key
    /// copies up to the key limit ([`open_key_radius`]); `None` takes the table marker radius, for
    /// markers that the plot draws at several sizes.
    OpenMarker {
        color: [u8; 3],
        shape: Shape,
        width: f64,
        radius: Option<f64>,
    },
    /// An open circle `scale` times the legend-marker radius, for a ring that a plot draws
    /// around its data markers, such as the ring of a support vector.
    RingAround {
        color: [u8; 3],
        width: f64,
        scale: f64,
    },
    /// A short arrow with a filled head, as [`arrow_svg`] draws it.
    Arrow { color: [u8; 3] },
    /// An open arrowhead, as in a spatial truss.
    OpenArrow { color: [u8; 3] },
    /// An open circle with a vertical error bar over it, for values with an uncertainty interval.
    ErrorBar { color: [u8; 3] },
    /// A line in three tones of a color map, for lines colored by value, such as truss members,
    /// with an optional dash pattern.
    Ramp {
        map: ColorMap,
        width: f64,
        dash: Option<String>,
    },
    /// A near-black ring around an empty center, for samples marked by a ring.
    Ring,
    /// An unfilled rectangle outline, for box overlays, solid or dashed as drawn, with the
    /// stroke `width` in pixels of the plotted outline.
    Outline {
        color: [u8; 3],
        width: f64,
        dashed: bool,
    },
    /// A filled patch, for bands, regions, and boxes.
    Patch {
        fill: String,
        opacity: f64,
        stroke: Option<[u8; 3]>,
    },
    /// An open marker of an [`OpenShape`] (white inside, colored outline), for start and final
    /// designs, as [`open_shape_svg`] draws it. `radius` and `width` are the plotted radius and
    /// stroke width in pixels, which the key copies up to the key limit ([`open_key_radius`]);
    /// `dash` is the SVG dash array of the plotted outline (`None` is solid), scaled with the key.
    OpenShapeMarker {
        edge: [u8; 3],
        shape: OpenShape,
        dash: Option<&'static str>,
        radius: f64,
        width: f64,
    },
    /// A short arrow pointing right, for vector arrows such as gradients: a 20-pixel shaft with the
    /// SVG dash array `dash` (`None` is solid) and a filled 9-pixel head.
    VectorArrow {
        color: [u8; 3],
        dash: Option<&'static str>,
    },
    /// A support in the same orientation as at the joint.
    Support { filled: bool, sideways: bool },
    /// A filled patch with an optional outline of a given width and dash array, for overlay
    /// polygons ([`crate::overlay_svg`]): `fill_opacity` zero draws no fill, `outline` `None` no outline.
    Area {
        color: [u8; 3],
        fill_opacity: f64,
        outline: Option<(f64, Option<String>)>,
    },
    /// A line of a given width with an optional dash array of any lengths, for overlay polylines
    /// and histogram markers, whose dashes scale with the line width.
    PatternLine {
        color: [u8; 3],
        width: f64,
        dash: Option<String>,
    },
    /// A hollow line: an outline of [`HOLLOW_WIDTH_FACTOR`] times `width` pixels in `color`
    /// around a white core of [`HOLLOW_CORE_FACTOR`] times `width`, as the compression members of
    /// a truss diagram. `width` is the width of the solid line of the same member.
    HollowLine { color: [u8; 3], width: f64 },
    /// A [`Handle::PatternLine`] in exactly the given color: a light color is not darkened, for
    /// lines that the caller draws in that exact color, such as the contour layers of
    /// [`crate::contour_overlay_svg`].
    ExactLine {
        color: [u8; 3],
        width: f64,
        dash: Option<String>,
    },
    /// A [`MarkerShape`] glyph, as [`glyph_svg`] draws it, at the table marker radius
    /// ([`TABLE_KEY_RADIUS`] legend sizes).
    Glyph {
        shape: MarkerShape,
        paint: GlyphPaint,
    },
}

/// Shape of an open marker: white inside with a colored outline, drawn by [`open_shape_svg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenShape {
    /// An open circle, for start designs.
    Circle,
    /// An open diamond, for final designs.
    Diamond,
    /// An open triangle pointing up, for a value above the axis range.
    Up,
    /// An open triangle pointing down, for a value below the axis range.
    Down,
}

impl OpenShape {
    /// Return the largest extent of the shape above or below its center, in radii, without the
    /// stroke (as [`Shape::reach`]).
    pub(crate) fn reach(self) -> f64 {
        match self {
            Self::Circle => 1.0,
            Self::Diamond => 1.253,
            Self::Up | Self::Down => 1.555,
        }
    }
}

/// Draw one open marker of radius-equivalent `radius`: white fill and an outline of `width`
/// pixels in `edge`. The diamond has no white fill, so a marker inside it stays visible.
pub(crate) fn open_shape_svg(
    svg: &mut String,
    shape: OpenShape,
    x: f64,
    y: f64,
    radius: f64,
    edge: [u8; 3],
    width: f64,
) {
    let stroke = hex(edge);
    match shape {
        OpenShape::Circle => write!(
            svg,
            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{radius:.2}\" fill=\"#ffffff\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"/>"
        ),
        OpenShape::Diamond => {
            let half = radius * 1.253;
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{y:.2}L{x:.2},{:.2}L{:.2},{y:.2}Z\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"/>",
                y - half,
                x + half,
                y + half,
                x - half
            )
        }
        OpenShape::Up | OpenShape::Down => {
            let side = radius * 2.694;
            let h = side * 0.866;
            let sign = if shape == OpenShape::Up { 1.0 } else { -1.0 };
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"#ffffff\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"/>",
                y - sign * h * 2.0 / 3.0,
                x + side / 2.0,
                y + sign * h / 3.0,
                x - side / 2.0,
                y + sign * h / 3.0
            )
        }
    }
    .unwrap();
}

/// One legend entry. `text` is SVG text markup and must already be escaped.
#[derive(Clone, Debug)]
pub(crate) struct LegendEntry {
    pub(crate) text: String,
    pub(crate) handle: Handle,
}

/// Color map of a color key.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ColorMap {
    /// Light (low) to dark (high), see [`crate::style::sequential_color`].
    Sequential,
    /// Dark (low) to light (high), for ranks where the first front is the darkest. The light
    /// end stops at a quarter of the sequential ramp, so the last rank stays visible on white.
    Ranks,
    /// Blue (low), grey (center), ochre (high), see [`crate::style::diverging_color`].
    Diverging,
    /// Light (first) to dark (last) for an order, starting at a quarter of the sequential ramp so
    /// the first item stays visible on white.
    Order,
    /// White (low) to light slate grey (high): the shades of an objective field behind data
    /// ([`crate::style::FIELD_LOW`] to [`crate::style::FIELD_HIGH`]).
    Field,
}

impl ColorMap {
    /// Return the color of a fraction of the key range.
    pub(crate) fn color(self, fraction: f64) -> [u8; 3] {
        match self {
            Self::Sequential => crate::style::sequential_color(fraction),
            Self::Ranks => crate::style::sequential_color(1.0 - 0.75 * fraction.clamp(0.0, 1.0)),
            Self::Diverging => crate::style::diverging_color(fraction),
            Self::Order => crate::style::sequential_color(0.25 + 0.75 * fraction.clamp(0.0, 1.0)),
            Self::Field => {
                crate::style::blend(crate::style::FIELD_LOW, crate::style::FIELD_HIGH, fraction)
            }
        }
    }
}

/// A numerical color key to the right of the data area.
#[derive(Clone, Debug)]
pub(crate) struct Colorbar {
    pub(crate) axis: Axis,
    /// Escaped label text with units.
    pub(crate) label: String,
    pub(crate) map: ColorMap,
    /// Only integer ticks, for example for ranks.
    pub(crate) integer: bool,
    /// Finite minimum and maximum of the colored data. When the key extends beyond them, as a
    /// symmetric diverging key does, the key marks them ("min", "max") instead of its own ends.
    pub(crate) data: Option<(f64, f64)>,
    /// Edges of a banded key: at least two finite, strictly increasing values. `Some` draws one
    /// block of equal height per band between two edges, from the low end of `map` (first band)
    /// to its high end (last band), and labels the edges instead of nice ticks. Bands of unequal
    /// value steps, such as contour bands at quantile levels, then keep equal heights, and the
    /// labels state each edge value. `axis`, `integer`, and `data` are then not used.
    pub(crate) bands: Option<Vec<f64>>,
}

/// Return the finite minimum and maximum of `values`, or None when no value is finite.
pub(crate) fn data_range(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    values
        .filter(|v| v.is_finite())
        .fold(None, |range, v| match range {
            None => Some((v, v)),
            Some((low, high)) => Some((f64::min(low, v), f64::max(high, v))),
        })
}

/// Return the data extremes to mark on a continuous key: the data minimum ("min") and maximum
/// ("max") that lie inside the key or on its ends, at least `gap` key fraction away from them. A
/// symmetric diverging key extends beyond the data on one side; the marks show the used part.
/// Each item is the value and its name, "min" or "max".
fn data_marks(colorbar: &Colorbar, gap: f64) -> Vec<(f64, &'static str)> {
    let axis = colorbar.axis;
    let Some((low, high)) = colorbar.data else {
        return Vec::new();
    };
    let inside = |value: f64| {
        let f = axis.fraction(value);
        f >= gap && f <= 1.0 - gap
    };
    let mut marks = Vec::new();
    if inside(low) {
        marks.push((low, "min"));
    }
    if inside(high) {
        marks.push((high, "max"));
    }
    marks
}

/// Return the data extremes that get their own label on the left of the key bar: those whose
/// printed value differs from both printed key ends. A data extreme that prints like an end
/// labels that end instead ("max 0.884"), on the right of the bar. Each item is the value and
/// its label markup ("min −1.75").
fn inner_marks(colorbar: &Colorbar) -> Vec<(f64, String)> {
    let ends = [colorbar.axis.low, colorbar.axis.high];
    data_marks(colorbar, 0.0)
        .into_iter()
        .filter(|(value, _)| ends.iter().all(|end| !same_print(*value, *end)))
        .map(|(value, name)| (value, format!("{name} {}", number(value))))
        .collect()
}

/// Return the label markup of the key end `end`, written on the right of the bar with
/// [`key_end_number`] beside the tick labels `ticks`: "max 1.80" when a data extreme prints like
/// the end, otherwise the end value.
fn key_end_label(colorbar: &Colorbar, end: f64, ticks: &Ticks) -> String {
    match data_marks(colorbar, 0.0)
        .into_iter()
        .find(|(mark, _)| same_print(*mark, end))
    {
        Some((mark, name)) => format!("{name} {}", key_end_number(mark, ticks)),
        None => key_end_number(end, ticks),
    }
}

/// Return true when two values print alike, so a key labels them once.
fn same_print(a: f64, b: f64) -> bool {
    a == b || number(a) == number(b)
}

/// Return the color of `value` on a key with `map` and range `axis`. A diverging key whose range
/// contains zero maps zero to the grey center and each sign onto its own arm, so asymmetric
/// limits such as [-1, 3] keep zero grey and every positive value on the positive arm.
pub(crate) fn key_color(map: ColorMap, axis: Axis, value: f64) -> [u8; 3] {
    map.color(key_fraction(map, axis, value))
}

/// Return the color-map fraction of `value`; see [`key_color`].
fn key_fraction(map: ColorMap, axis: Axis, value: f64) -> f64 {
    match map {
        ColorMap::Diverging if axis.low < 0.0 && axis.high > 0.0 => {
            if value >= 0.0 {
                0.5 + 0.5 * (value / axis.high).min(1.0)
            } else {
                0.5 - 0.5 * (value / axis.low).min(1.0)
            }
        }
        _ => axis.fraction(value),
    }
}

/// Choose a color map and a key range for a scalar: a symmetric diverging map when the finite
/// values have both signs, otherwise a sequential map over the finite range.
/// Explicit limits keep their range; the map is diverging when they straddle zero.
pub(crate) fn scalar_key(
    values: impl Iterator<Item = f64> + Clone,
    limits: Option<(f64, f64)>,
) -> (Axis, ColorMap) {
    let axis = Axis::from_values(values.clone(), limits);
    if limits.is_some() {
        let map = if axis.low < 0.0 && axis.high > 0.0 {
            ColorMap::Diverging
        } else {
            ColorMap::Sequential
        };
        return (axis, map);
    }
    let finite = values.filter(|v| v.is_finite());
    let (mut negative, mut positive) = (false, false);
    for v in finite {
        negative |= v < 0.0;
        positive |= v > 0.0;
    }
    if negative && positive {
        let bound = axis.low.abs().max(axis.high.abs());
        (
            Axis {
                low: -bound,
                high: bound,
            },
            ColorMap::Diverging,
        )
    } else {
        (axis, ColorMap::Sequential)
    }
}

/// The count note of a canvas: where it goes and how many lines its band at the bottom holds.
///
/// A count note names how many items a figure shows and how many it omits because a required
/// value is not finite. It is a result signal: a figure writes it exactly when it omits an item,
/// so a nonzero omitted count is always visible, and a figure without omissions has no note.
/// A figure of several panels writes at most one count note ([`figure_count_note`]). Every note
/// wraps to the figure width ([`count_lines`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum CountNote {
    /// Reserve the wrapped lines of the longest note that the canvas can write, for a view that
    /// counts its omitted items only while it draws. That note has every count at
    /// `FigureOptions::max_points` and names the log-axis reason when an axis is logarithmic.
    /// [`Canvas::finish`] writes the note there when an item is omitted. The lines stay empty
    /// otherwise, so every frame of an animation keeps one size.
    #[default]
    Drawn,
    /// The escaped count note, known before the layout, or empty when nothing is omitted. The
    /// band holds its lines wrapped to the figure width ([`count_lines`]), so an empty note
    /// reserves no line. The view passes the same note to [`Canvas::finish_with_note`].
    Known(String),
    /// Reserve no line and write no note. The figure that composes this panel writes one count
    /// note for all its panels.
    InFigure,
}

impl CountNote {
    /// Return the number of note lines that the band of a figure `width` pixels wide holds at the
    /// legend size `size`. A [`CountNote::Drawn`] band holds the note of `items` with every count
    /// at `max_items`, with the log-axis reason when `scaled`.
    fn lines(&self, items: &str, max_items: usize, scaled: bool, width: f64, size: f64) -> usize {
        match self {
            Self::Drawn => {
                let note = if scaled {
                    scaled_count_note(items, max_items, max_items, max_items)
                } else {
                    count_note(items, max_items, max_items)
                };
                count_lines(&note, width, size).len()
            }
            Self::Known(note) if note.is_empty() => 0,
            Self::Known(note) => count_lines(note, width, size).len(),
            Self::InFigure => 0,
        }
    }
}

/// Return the height in pixels of a band at the bottom of a figure that holds `lines` count-note
/// lines of the legend size `size`, as [`write_count_lines`] writes them: one line step per line
/// and 2 pixels, or nothing without a line.
pub(crate) fn count_band(lines: usize, size: f64) -> f64 {
    if lines == 0 {
        0.0
    } else {
        lines as f64 * (size + COUNT_LINE_GAP) + 2.0
    }
}

/// Decorations and layout rules of one figure. Defaults suit a Cartesian data plot.
#[derive(Clone, Debug)]
pub(crate) struct Decor {
    /// Legend entries above the data area. Empty means no legend.
    pub(crate) legend: Vec<LegendEntry>,
    /// Optional color key right of the data area.
    pub(crate) colorbar: Option<Colorbar>,
    /// Color keys whose band the frame reserves right of the data area without drawing them. The
    /// band is as wide as the widest of these keys and `colorbar`. The panels of a grid that
    /// share one key, drawn beside one of them, reserve it, so every panel keeps the same data
    /// width; panels with keys of different widths reserve each other's keys.
    pub(crate) colorbar_room: Vec<Colorbar>,
    /// Equal screen scale on both axes, for geometry in one physical unit.
    pub(crate) equal_aspect: bool,
    /// Add 4 % of the span on each side of automatic axes, so edge markers stay whole.
    pub(crate) pad: bool,
    /// Smallest room in pixels between an end value of a padded automatic vertical axis and the
    /// data-area edge, for marks larger than the 4 % pad, such as the feasibility rings of a
    /// history. Zero keeps the 4 % pad.
    pub(crate) y_pad_pixels: f64,
    /// Draw ticks, tick labels, grid, axis lines, and axis labels. False for 3D scenes.
    pub(crate) axes: bool,
    /// Draw the vertical axis. False when the vertical coordinate carries no meaning.
    pub(crate) vertical_axis: bool,
    /// Integer ticks on the vertical axis, for example for variable indices.
    pub(crate) integer_y: bool,
    /// Integer ticks on the horizontal axis, for example for record or box numbers.
    pub(crate) integer_x: bool,
    /// Draw the horizontal tick labels. False for upper panels of a stack that share the
    /// horizontal axis of the bottom panel; the tick marks stay and the bottom band shrinks.
    pub(crate) x_tick_labels: bool,
    /// Draw the vertical tick labels. False for inner columns of a matrix that share the vertical
    /// axis of the first column; the tick marks stay.
    pub(crate) y_tick_labels: bool,
    /// Legend columns of a regular grid ([`LegendGrid`]), filled row by row; a grid wider than
    /// the figure takes the automatic layout (see [`legend_grid_or_rows`]). `None` takes the most
    /// columns that fit the figure width.
    pub(crate) legend_columns: Option<usize>,
    /// The columns of the `legend_columns` grid are groups, such as region keys and mark keys:
    /// the automatic layout then lists the groups one after the other (see [`column_groups`]),
    /// not the entries row by row.
    pub(crate) legend_column_groups: bool,
    /// Radius and opacity of the plotted scatter markers. Legend markers copy them exactly, one
    /// marker per key (see [`handle_center`]). `None` draws opaque legend markers of the table
    /// radius of the legend size.
    pub(crate) legend_marker: Option<(f64, f64)>,
    /// Bin count of both axes (see [`Ticks::new`]), instead of the automatic count of
    /// [`auto_bins`]. Matrix panels use it, so one variable has the same ticks as a row and as a
    /// column.
    pub(crate) tick_count: Option<usize>,
    /// Bin count of the horizontal axis only, in place of `tick_count` there.
    pub(crate) x_tick_count: Option<usize>,
    /// Smallest number of automatic ticks on a linear vertical axis, as the `min_n_ticks` of
    /// Matplotlib's `MaxNLocator`: while fewer ticks fit, the axis takes one bin more, up to 9
    /// bins. A flat history needs three, so the reader can read its start and final values.
    pub(crate) min_y_ticks: usize,
    /// Bin count of the vertical axis only, in place of `tick_count` there.
    pub(crate) y_tick_count: Option<usize>,
    /// Escaped method note below the title. Empty means no note. A note wider than the figure
    /// wraps at its "; " separators, and a "\n" always starts a new line.
    pub(crate) note: String,
    /// Escaped text that decides where the method note wraps, in place of the note itself. Each
    /// "\n" line of it decides for the same line of the note when the two lines have as many "; "
    /// parts; otherwise the note line decides. A rotation frame passes its note with the widest
    /// azimuth text, so every frame of a turn wraps alike.
    pub(crate) note_wrap_text: Option<String>,
    /// Draw the note as a heading of the legend: in the text color at the axis-label size, not
    /// muted at the legend size. For a note that names what the panel shows, such as one
    /// iteration of a line search.
    pub(crate) note_heading: bool,
    /// Upper bound of the data-area height in pixels; the figure becomes shorter. For views
    /// whose vertical extent carries little information, such as a few interval rows.
    pub(crate) max_data_height: Option<f64>,
    /// Give a figure that `max_data_height` makes lower the nearest figure shape. False keeps the
    /// capped data height exact, for panels that a caller stacks into one figure.
    pub(crate) snap_capped_height: bool,
    /// Fixed left margin in pixels, so that panels of a matrix align their axes.
    pub(crate) left_margin: Option<f64>,
    /// Smallest band above the data area in pixels. The panels of a scatter matrix share one band
    /// that holds the histogram captions, so the data areas of a matrix row align. `None` keeps
    /// the band of the title, note, and legend (26 pixels above axes without them).
    pub(crate) top_band: Option<f64>,
    /// Plural noun of the counted items in the count note, such as "samples" or "members".
    pub(crate) items: &'static str,
    /// Where the count note goes and how many lines its band holds. Default:
    /// [`CountNote::Drawn`].
    pub(crate) count_note: CountNote,
    /// Reserve the band of the horizontal-axis label also when the label is empty, so panels
    /// of one matrix row get the same data height.
    pub(crate) reserve_x_label: bool,
    /// Escaped widest text of a note that the view writes only after its layout, with
    /// [`Canvas::note_above_count`]. The figure reserves the lines that this text needs at the
    /// figure width above the count note. A scene with labels counts there the labels that it
    /// leaves out for overlap. `None` reserves nothing.
    pub(crate) reserved_note: Option<String>,
    /// Reserve the band of the title also when the title is empty, so the panels of one stack,
    /// of which only the first carries the title, get the same data height.
    pub(crate) reserve_title: bool,
    /// Put a narrow equal-aspect data area under the title, at the figure center as far as the
    /// margins allow, instead of centered between the margins. A panel of a figure grid with a
    /// color key then keeps its title over its axes.
    pub(crate) center_under_title: bool,
    /// Horizontal data value over which the title is centered, as far as the figure edges allow.
    /// A 3D scene passes the center of its projected content, so its title stays over the scene
    /// and not over the room of its axis names and color key, as a Matplotlib axes title does.
    /// `None` centers the title on the figure.
    pub(crate) title_center: Option<f64>,
    /// Center the title and the legend over the data area, as far as the figure edges allow,
    /// not over the figure. A panel with a wide left gutter then keeps its title and legend over
    /// its axes, as a Matplotlib axes title and an axes-centered legend do.
    pub(crate) center_over_data: bool,
    /// Upper bound of the color-key height in pixels; a shorter key is centered beside the data
    /// area. For 3D scenes, whose data area is much taller than the drawn structure.
    pub(crate) colorbar_max_height: Option<f64>,
    /// Draw the light grid lines behind the data at the tick values. False keeps the ticks and
    /// axis lines only, for views whose caller turns the grid off.
    pub(crate) grid: bool,
    /// Draw the axis scales of `AxesOptions::x_scale` and `y_scale`. The caller then passes its
    /// axes in scaled values and omits values without a position. False rejects a scale that is
    /// not linear, so a plot that draws linear axes only never ignores a scale silently.
    pub(crate) axis_scales: bool,
    /// Explicit horizontal tick values in data units, or `None` for automatic ticks. Each value
    /// with a position inside the horizontal range gets a tick, a grid line, and its whole-number
    /// label, without thinning; a value outside the range or without a position (zero on a
    /// logarithmic axis) is left out. The history views use it for a capped set of retained
    /// iteration numbers (as a Matplotlib `FixedLocator` does).
    pub(crate) x_ticks: Option<Vec<f64>>,
    /// Explicit vertical tick values on a linear axis, at least two and ascending, or `None` for
    /// automatic ticks. Their labels follow the automatic rule at the step of the smallest gap
    /// (as a Matplotlib `FixedLocator` does). The violation panel uses it for zero and the
    /// tolerance.
    pub(crate) y_ticks: Option<Vec<f64>>,
    /// Plain name of the root `<title>` of an untitled panel, such as "fold 2: predicted f₁
    /// against observed f₁". `None` takes [`crate::axes_name`] of the visible axis labels, which
    /// is incomplete when a shared axis hides a label.
    pub(crate) name: Option<String>,
    /// Narrow outer margins: 4 pixels left of the vertical-axis label, 6 pixels between that label
    /// and the tick labels, and [`COMPACT_RIGHT_MARGIN`] right of the data area. For the panels of
    /// a single-column grid, whose neighbor columns hold no text at these edges.
    pub(crate) compact: bool,
}

/// Right margin in pixels of a data area without a color key.
pub(crate) const RIGHT_MARGIN: f64 = 24.0;

/// Right margin in pixels of a data area without a color key under [`Decor::compact`]: room for
/// half of the last horizontal tick label.
pub(crate) const COMPACT_RIGHT_MARGIN: f64 = 12.0;

impl Default for Decor {
    fn default() -> Self {
        Self {
            legend: Vec::new(),
            colorbar: None,
            colorbar_room: Vec::new(),
            equal_aspect: false,
            pad: true,
            y_pad_pixels: 0.0,
            axes: true,
            vertical_axis: true,
            integer_y: false,
            integer_x: false,
            x_tick_labels: true,
            y_tick_labels: true,
            legend_columns: None,
            legend_column_groups: false,
            legend_marker: None,
            tick_count: None,
            x_tick_count: None,
            min_y_ticks: 2,
            y_tick_count: None,
            note: String::new(),
            note_wrap_text: None,
            note_heading: false,
            max_data_height: None,
            snap_capped_height: false,
            left_margin: None,
            top_band: None,
            items: "items",
            count_note: CountNote::Drawn,
            reserve_x_label: false,
            reserved_note: None,
            reserve_title: false,
            center_under_title: false,
            title_center: None,
            center_over_data: false,
            colorbar_max_height: None,
            grid: true,
            axis_scales: false,
            x_ticks: None,
            y_ticks: None,
            name: None,
            compact: false,
        }
    }
}

/// Smallest room in pixels for the data area of a [`Canvas`]: a lower room is an input error.
pub(crate) const MIN_DATA_ROOM: f64 = 60.0;

/// Smallest width in pixels of the data area of a [`Canvas`] beside its margins: a narrower
/// figure is an input error.
pub(crate) const MIN_DATA_WIDTH: f64 = 80.0;

/// An SVG document under construction with a clipped data group.
///
/// `x` and `y` hold the axis ranges in scaled values (see [`AxisScale`]); with linear scales,
/// these are data values. [`Canvas::point`] and [`Canvas::try_point`] map data values through
/// the scales; [`Canvas::screen`] maps scaled values.
pub(crate) struct Canvas {
    pub(crate) svg: String,
    pub(crate) x: Axis,
    pub(crate) y: Axis,
    /// Scale of the horizontal axis; `Linear` unless the plot honors axis scales.
    pub(crate) x_scale: AxisScale,
    /// Scale of the vertical axis; `Linear` unless the plot honors axis scales.
    pub(crate) y_scale: AxisScale,
    pub(crate) left: f64,
    pub(crate) top: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
    /// Height in pixels of the room for the data area: the figure height without the bands above
    /// and below the data area. The data area is at most this high. An equal-scale data area of
    /// wide content is lower and is centered in this room.
    pub(crate) room_height: f64,
    pub(crate) figure_width: f64,
    pub(crate) figure_height: f64,
    /// Text sizes and interpreter of the figure, from its [`FigureOptions`].
    pub(crate) text: FigureText,
    items: &'static str,
    /// The count note rule of [`Decor::count_note`].
    count_note: CountNote,
    /// Lines of the count-note band ([`CountNote::lines`]).
    count_lines: usize,
    /// Path data of the grid lines that [`Canvas::new`] drew; empty without a grid.
    grid: String,
}

/// Return whether both axis labels end with the same unit in parentheses, such as "(mm)".
/// Spatial views then use one screen scale, so shapes keep their proportions.
pub(crate) fn shared_unit(axes: &AxesOptions) -> bool {
    matches!((label_unit(&axes.x_label), label_unit(&axes.y_label)), (Some(a), Some(b)) if a == b)
}

/// Return the unit of a label that ends with a unit in parentheses, such as "mm" in
/// "position (mm)", or None.
pub(crate) fn label_unit(label: &str) -> Option<String> {
    let label = label.trim_end();
    let start = label.rfind('(')?;
    label
        .ends_with(')')
        .then(|| label[start + 1..label.len() - 1].trim().to_string())
        .filter(|unit| !unit.is_empty())
}

/// Return whether a spatial view uses one screen scale on both axes: the explicit
/// `axes.equal_aspect` when set, otherwise the shared-unit rule of [`shared_unit`].
pub(crate) fn spatial_equal_aspect(axes: &AxesOptions) -> bool {
    axes.equal_aspect.unwrap_or_else(|| shared_unit(axes))
}

/// Return the escaped color-key label `label`, with the markup of `figure.interpreter`, or
/// `default` when `label` is empty.
pub(crate) fn color_label(figure: &FigureOptions, label: &str, default: &str) -> String {
    if label.is_empty() {
        default.into()
    } else {
        figure.text().markup(label)
    }
}

/// Return the characters of escaped markup, with their byte offsets, that lie outside every tag,
/// open `<tspan>` element, and entity such as `&amp;`. Only these characters can end a word or a
/// clause, so each part of a split stays well-formed markup.
fn top_level_chars(markup: &str) -> Vec<(usize, char)> {
    let mut chars = Vec::new();
    let (mut depth, mut in_tag, mut in_entity) = (0usize, false, false);
    for (i, c) in markup.char_indices() {
        match c {
            '<' => {
                in_tag = true;
                if markup[i..].starts_with("</") {
                    depth = depth.saturating_sub(1);
                } else {
                    depth += 1;
                }
            }
            '>' => {
                in_tag = false;
                if markup[..i].ends_with('/') {
                    depth = depth.saturating_sub(1);
                }
            }
            '&' if !in_tag => in_entity = true,
            ';' if in_entity => in_entity = false,
            _ if !in_tag && !in_entity && depth == 0 => chars.push((i, c)),
            _ => {}
        }
    }
    chars
}

/// Split escaped markup at the spaces between its words, never inside a tag, an open `<tspan>`
/// element, or an entity, so each word is markup on its own.
pub(crate) fn markup_words(markup: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start = 0;
    for (i, c) in top_level_chars(markup) {
        if c == ' ' {
            words.push(&markup[start..i]);
            start = i + 1;
        }
    }
    words.push(&markup[start..]);
    words.retain(|word| !word.is_empty());
    words
}

/// Split escaped markup after each clause separator: one of the `separators` characters followed
/// by a space, such as ", " or "; ". The split never falls inside a tag, an open `<tspan>`
/// element, or an entity. Each clause keeps its separator and trailing space.
pub(crate) fn markup_clauses<'a>(markup: &'a str, separators: &[char]) -> Vec<&'a str> {
    let mut clauses = Vec::new();
    let mut start = 0;
    for (i, c) in top_level_chars(markup) {
        if separators.contains(&c) && markup[i + 1..].starts_with(' ') {
            clauses.push(&markup[start..i + 2]);
            start = i + 2;
        }
    }
    clauses.push(&markup[start..]);
    clauses.retain(|clause| !clause.is_empty());
    clauses
}

/// Return the count note of a figure: how many items are shown and how many were omitted
/// because a required value was not finite. A figure writes it only when it omits an item (see
/// [`CountNote`]).
pub(crate) fn count_note(items: &str, shown: usize, omitted: usize) -> String {
    format!("{items} shown: {shown}; omitted as nonfinite: {omitted}")
}

/// Why a figure omits a source item. When an item is omitted for both reasons, the later variant
/// ([`Omission::Nonfinite`]) names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Omission {
    /// A logarithmic axis cannot show a zero or negative value.
    Nonpositive,
    /// A required value is not finite.
    Nonfinite,
}

/// Counts of the distinct source items of one kind, such as the records of a history, in a figure
/// of several panels.
///
/// An item counts once, also when several panels draw it. It counts as omitted when at least one
/// panel omits it. These counts are the figure note only: `SvgPlot::plotted` and `skipped` keep
/// their sums of panel marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ItemCount {
    /// Plural noun of the items, such as "records".
    pub(crate) items: &'static str,
    /// Items that every panel draws.
    pub(crate) shown: usize,
    /// Items omitted because a required value is not finite.
    pub(crate) nonfinite: usize,
    /// Finite items omitted because a logarithmic axis cannot show a zero or negative value.
    pub(crate) nonpositive: usize,
    /// Several panels draw these items. The note then says "omitted from at least one panel".
    pub(crate) shared: bool,
}

impl ItemCount {
    /// Return the counts of `reasons`, one entry per source item: the reason why at least one
    /// panel omits the item, or `None` when every panel draws it.
    pub(crate) fn of(items: &'static str, reasons: &[Option<Omission>], shared: bool) -> Self {
        let count = |wanted: Omission| reasons.iter().filter(|r| **r == Some(wanted)).count();
        Self {
            items,
            shown: reasons.iter().filter(|r| r.is_none()).count(),
            nonfinite: count(Omission::Nonfinite),
            nonpositive: count(Omission::Nonpositive),
            shared,
        }
    }

    /// Return the counts with each number at the larger value of `self` and `other`. The note of
    /// the result is at least as long as the note of either, so it bounds the band of an
    /// animation.
    pub(crate) fn max(self, other: Self) -> Self {
        Self {
            shown: self.shown.max(other.shown),
            nonfinite: self.nonfinite.max(other.nonfinite),
            nonpositive: self.nonpositive.max(other.nonpositive),
            ..self
        }
    }
}

/// Note that a panel omits source item `index` for `reason`. When an earlier panel omitted it for
/// another reason, the later variant of [`Omission`] stays.
pub(crate) fn omit(reasons: &mut [Option<Omission>], index: usize, reason: Omission) {
    reasons[index] = reasons[index].max(Some(reason));
}

/// Return the one count note of a figure of several panels, or an empty note when no panel omits
/// an item (see [`CountNote`]).
///
/// Each kind of item with an omission gives one clause, such as "records shown: 2; omitted from at
/// least one panel as nonfinite: 1; as nonpositive on a log axis: 1". A reason with a zero count
/// is left out.
pub(crate) fn figure_count_note(counts: &[ItemCount]) -> String {
    let mut clauses = Vec::new();
    for count in counts {
        if count.nonfinite + count.nonpositive == 0 {
            continue;
        }
        let place = if count.shared {
            " from at least one panel"
        } else {
            ""
        };
        clauses.push(format!("{} shown: {}", count.items, count.shown));
        // The first reason says where the items are omitted; a second one only names itself.
        let mut lead = format!("omitted{place} ");
        for (number, reason) in [
            (count.nonfinite, "nonfinite"),
            (count.nonpositive, "nonpositive on a log axis"),
        ] {
            if number > 0 {
                clauses.push(format!("{lead}as {reason}: {number}"));
                lead.clear();
            }
        }
    }
    clauses.join("; ")
}

/// Return the count note of [`count_note`], followed by the count of items omitted because a
/// logarithmic axis cannot show their zero or negative value, when there are any:
/// "; omitted as nonpositive on a log axis: {nonpositive}". Without such items, the note is
/// exactly the note of [`count_note`].
pub(crate) fn scaled_count_note(
    items: &str,
    shown: usize,
    nonfinite: usize,
    nonpositive: usize,
) -> String {
    let mut note = count_note(items, shown, nonfinite);
    if nonpositive > 0 {
        write!(
            note,
            "; omitted as nonpositive on a log axis: {nonpositive}"
        )
        .unwrap();
    }
    note
}

/// Figure height in pixels that sets the lowest equal-scale data area of wide content: the data
/// area keeps at least the height that it has in a figure of this height, unless both ranges are
/// explicit.
const MIN_FIGURE_HEIGHT: f64 = 200.0;

/// Return the input error "this plot draws linear axes only: set x_scale and y_scale to linear"
/// unless `axes.x_scale` and `axes.y_scale` are both [`AxisScale::Linear`].
///
/// A plot that draws linear axes only calls it before it draws, so no scale of [`AxesOptions`] is
/// silently ignored. [`Canvas::new`] calls it without `Decor::axis_scales`; views that draw
/// through their own frame call it themselves. Input: the axes options. Output: `Ok(())` for
/// linear scales.
pub(crate) fn require_linear_scales(axes: &AxesOptions) -> Result<()> {
    if axes.x_scale == AxisScale::Linear && axes.y_scale == AxisScale::Linear {
        Ok(())
    } else {
        Err(invalid(
            "this plot draws linear axes only: set x_scale and y_scale to linear",
        ))
    }
}

/// Distance in pixels between the lines of a vertical-axis label with a line break.
fn label_line_step(text: FigureText) -> f64 {
    text.label + 2.0
}

/// Return a left margin that holds the vertical tick labels and the axis label of a panel.
///
/// Inputs: the vertical range `y` in scaled values of `scale`, whether the range is explicit
/// (otherwise it is padded by 4 %, as [`Canvas::new`] pads an automatic axis), the number of
/// lines of the vertical-axis label (0 without a label), and the text sizes of the panel (tick labels at the axes
/// size, the axis label at the label size). Output: the margin in pixels that [`Canvas::new`]
/// computes for the widest labels of every automatic bin count, 1 to 9. A finer step can need
/// fewer decimals (0.2 against 0.25), so no single count gives the widest labels. Stacked panels
/// that pass the largest margin of the stack as `Decor::left_margin` therefore align their data
/// areas and keep room for every tick label.
pub(crate) fn vertical_axis_margin(
    y: Axis,
    explicit: bool,
    scale: AxisScale,
    label_lines: usize,
    text: FigureText,
) -> f64 {
    let axis = if explicit { y } else { y.padded(0.04) };
    let label = if label_lines > 0 {
        text.label + 10.0 + (label_lines - 1) as f64 * label_line_step(text)
    } else {
        0.0
    };
    let ticks = (1..=9)
        .map(|count| Ticks::for_scale(scale, axis, count, false).max_width(text.axes))
        .fold(0.0, f64::max);
    14.0 + label + ticks + 10.0
}

impl Canvas {
    /// Lay out and draw the frame, then open the clipped data group.
    /// Return an input error when the title, legend, color key, and axes leave a data area
    /// smaller than 80 by 60 pixels.
    ///
    /// A figure with one screen scale on both axes (`equal_aspect`) keeps the requested
    /// `figure.width` and `figure.height`. Wide content gets a lower data area at the scale that
    /// fills the width, centered between the bands above and below the data area, with equal
    /// empty bands above and below it. Unless both ranges are explicit, the data area keeps at
    /// least the height that it has in a 200-pixel figure (and 110 pixels beside a color key),
    /// and the vertical range grows to fill it. Tall content gets a narrower data area, centered
    /// between the margins (or under the title with [`Decor::center_under_title`]), so text keeps
    /// one size in every figure of the same width. The tick
    /// labels and axis labels move with the data area; the title, method note, and legend stay at
    /// the top, and the count note at the bottom. `max_data_height` caps the data area and makes
    /// the figure lower than `figure.height`. With `snap_capped_height`, the lower figure then
    /// takes the nearest [`crate::style::FigureShape`] that is at most `figure.height` high and
    /// keeps a data area of at least 60 pixels; without such a shape, the cap stays exact.
    ///
    /// With `decor.axis_scales`, `x` and `y` are ranges of scaled values, and the ticks follow
    /// `axes.x_scale` and `axes.y_scale`. Without it, a scale that is not linear is the input
    /// error "this plot draws linear axes only: set x_scale and y_scale to linear".
    pub(crate) fn new(
        figure: &FigureOptions,
        axes: &AxesOptions,
        x: Axis,
        y: Axis,
        decor: &Decor,
    ) -> Result<Self> {
        let (x_scale, y_scale) = if decor.axis_scales {
            (axes.x_scale, axes.y_scale)
        } else {
            require_linear_scales(axes)?;
            (AxisScale::Linear, AxisScale::Linear)
        };
        let text = figure.text();
        let figure_width = figure.width as f64;
        let mut figure_height = figure.height as f64;
        // Vertical layout of the header.
        let mut top = 8.0;
        let mut title_y = None;
        if !figure.title.is_empty() || decor.reserve_title {
            top += text.title + 4.0;
            title_y = (!figure.title.is_empty()).then_some(top);
            top += 4.0;
        }
        // The method note wraps at its "; " separators into lines that fit the figure width; the
        // line break replaces the separator. A "\n" in the note always starts a new line, also an
        // empty one, so views whose note changes from frame to frame can keep one line count.
        // The widths come from the same line of `note_wrap_text` when given.
        let mut note_lines: Vec<(f64, String)> = Vec::new();
        let (note_size, note_color) = if decor.note_heading {
            (text.label, TEXT)
        } else {
            (text.legend, MUTED_TEXT)
        };
        if !decor.note.is_empty() {
            let wrap_lines: Vec<&str> = decor
                .note_wrap_text
                .as_deref()
                .map(|text| text.split('\n').collect())
                .unwrap_or_default();
            // The "; " clauses of escaped markup, without their separators.
            fn clauses(text: &str) -> Vec<&str> {
                markup_clauses(text, &[';'])
                    .into_iter()
                    .map(|clause| clause.strip_suffix("; ").unwrap_or(clause))
                    .collect()
            }
            for (index, paragraph) in decor.note.split('\n').enumerate() {
                let parts: Vec<&str> = clauses(paragraph);
                let measured: Vec<&str> = wrap_lines
                    .get(index)
                    .map(|text| clauses(text))
                    .filter(|measured| measured.len() == parts.len())
                    .unwrap_or_else(|| parts.clone());
                // Pieces with the separator before them: the clauses, and the words of a clause
                // that alone is wider than the figure.
                let limit = figure_width - 24.0;
                let mut pieces: Vec<(&str, &str, &str)> = Vec::new();
                for (k, (part, measure)) in parts.iter().zip(&measured).enumerate() {
                    let separator = if k == 0 { "" } else { "; " };
                    if part == measure && text_width(part, note_size) > limit {
                        for (w, word) in markup_words(part).into_iter().enumerate() {
                            pieces.push((if w == 0 { separator } else { " " }, word, word));
                        }
                    } else {
                        pieces.push((separator, part, measure));
                    }
                }
                let mut line = String::new();
                let mut line_measure = String::new();
                for (separator, piece, measure) in pieces {
                    let joined_measure = format!("{line_measure}{separator}{measure}");
                    if !line.is_empty() && text_width(&joined_measure, note_size) > limit {
                        top += note_size + 4.0;
                        note_lines.push((top, std::mem::take(&mut line)));
                        line = piece.to_string();
                        line_measure = measure.to_string();
                    } else {
                        line = format!("{line}{separator}{piece}");
                        line_measure = joined_measure;
                    }
                }
                top += note_size + 4.0;
                note_lines.push((top, line));
            }
        }
        let rows = match decor.legend_columns {
            Some(count) => legend_grid_or_rows(
                &decor.legend,
                count,
                decor.legend_column_groups,
                figure_width - 40.0,
                text.legend,
            ),
            None => legend_rows(&decor.legend, figure_width - 40.0, text.legend),
        };
        let legend_top = top + 6.0;
        let legend_bottom = legend_top + legend_height(&decor.legend, &rows.rows, text.legend);
        top = legend_bottom + if decor.axes { 12.0 } else { 6.0 };
        // The keys that set the layout: the drawn key and the reserved ones.
        let key_layouts: Vec<&Colorbar> =
            decor.colorbar.iter().chain(&decor.colorbar_room).collect();
        let has_key = !key_layouts.is_empty();
        // A continuous key with a factor writes the factor above its top end label, so the band
        // above the data area holds the factor text, one tick-label size high, and 4 pixels.
        // The drawn key chooses its bin count later, from 1 to 9; any of them can be drawn.
        let key_factor = key_layouts
            .iter()
            .filter(|c| c.bands.is_none())
            .find_map(|c| (1..=9).find_map(|count| Ticks::new(c.axis, count, c.integer).factor));
        if key_factor.is_some() {
            top = top.max(legend_bottom + 4.0 + key_factor_baseline(text.axes) + text.axes);
        }
        // A linear vertical axis with a factor writes it above the data area, on the line 4
        // pixels above it, so the band holds one tick-label size more, and the factor keeps 4
        // pixels below the legend. The tick count is chosen later; any count can give the factor.
        let y_factor = decor.axes
            && decor.vertical_axis
            && decor.y_tick_labels
            && y_scale == AxisScale::Linear
            && (1..=9).any(|count| Ticks::new(y, count, false).factor.is_some());
        if y_factor {
            top = top.max(legend_bottom + 8.0 + text.axes);
        }
        if let Some(band) = decor.top_band {
            top = top.max(band);
        }
        let has_x_label = decor.axes && !axes.x_label.is_empty();
        let has_y_label = decor.axes && decor.vertical_axis && !axes.y_label.is_empty();
        // A line break in the vertical-axis label stacks its lines toward the tick labels.
        let y_label_lines = axes.y_label.lines().count().max(1);
        // The count-note band: one line step per line ([`count_band`]).
        let scaled = x_scale == AxisScale::Log || y_scale == AxisScale::Log;
        let reserved_lines = decor.count_note.lines(
            decor.items,
            figure.max_points,
            scaled,
            figure_width,
            text.legend,
        );
        let count_band = count_band(reserved_lines, text.legend);
        let bottom = if decor.axes {
            let label_band = has_x_label || decor.reserve_x_label;
            let tick_band = if decor.x_tick_labels {
                8.0 + text.axes + 6.0
            } else {
                8.0
            };
            tick_band + if label_band { text.label + 10.0 } else { 0.0 } + count_band
        } else if has_key {
            // A color key as tall as the data area centers its lowest label on the lower edge.
            count_band + 6.0 + text.axes / 2.0
        } else {
            count_band + 6.0
        } + decor.reserved_note.as_ref().map_or(0.0, |note| {
            count_lines(note, figure_width, text.legend).len() as f64
                * (text.legend + COUNT_LINE_GAP)
        });
        // Horizontal layout: the color key on the right of the data area. Left of the bar, a mark
        // column holds the labels of the data extremes inside the key ("min −1.75"); right of
        // the bar, the label column holds the tick labels and the end labels.
        let key_columns = |c: &Colorbar| {
            if let Some(edges) = &c.bands {
                // A banded key labels its edges and has no data marks on its left.
                let width = level_labels(edges)
                    .iter()
                    .map(|label| text_width(label, text.axes))
                    .fold(0.0, f64::max);
                return (width, 0.0);
            }
            // The key height, and so its bin count, is known only after this layout. The label
            // column holds the tick labels and the end labels of every automatic bin count.
            let width = (1..=9)
                .map(|count| {
                    let ticks = Ticks::new(c.axis, count, c.integer);
                    [c.axis.low, c.axis.high]
                        .map(|end| text_width(&key_end_label(c, end, &ticks), text.axes))
                        .into_iter()
                        .fold(ticks.max_width(text.axes), f64::max)
                })
                // The factor text starts at the bar, 21 pixels left of the label column.
                .chain(key_factor.iter().map(|f| text_width(f, text.axes) - 21.0))
                .fold(0.0, f64::max);
            // The mark labels end 7 pixels left of the bar and share the 18-pixel gap between
            // the data area and the key, keeping 7 pixels clear of the data area.
            let marks = inner_marks(c)
                .iter()
                .map(|(_, label)| text_width(label, text.axes) - 4.0)
                .fold(0.0, f64::max);
            (width, marks)
        };
        // The widest columns of all layout keys.
        let colorbar_columns = has_key.then(|| {
            key_layouts
                .iter()
                .map(|c| key_columns(c))
                .fold((0.0, 0.0), |(w, m), (cw, cm)| {
                    (f64::max(w, cw), f64::max(m, cm))
                })
        });
        let right = match &colorbar_columns {
            Some((width, marks)) => {
                let lines = key_layouts
                    .iter()
                    .map(|c| key_title_lines(&c.label, 120.0, text.label).len())
                    .max()
                    .unwrap_or(1) as f64;
                18.0 + marks + 14.0 + 7.0 + width + 10.0 + lines * (text.label + 2.0) + 10.0
            }
            None if decor.compact => COMPACT_RIGHT_MARGIN,
            None => RIGHT_MARGIN,
        };
        let mut height = figure_height - top - bottom;
        if let Some(cap) = decor.max_data_height {
            let capped = height.min(cap.max(MIN_DATA_ROOM));
            // A lower figure takes the nearest figure shape that keeps the smallest data room and
            // the figure keeps at most the requested height. Without one, the cap stays exact.
            height = capped;
            if decor.snap_capped_height && capped < figure_height - top - bottom {
                let bands = top + bottom;
                let natural = (figure_width / (bands + capped)).ln();
                let nearest = crate::style::FigureShape::ALL
                    .into_iter()
                    .map(|shape| (figure_width / shape.ratio()).round())
                    .filter(|&shaped| shaped - bands >= MIN_DATA_ROOM && shaped <= figure_height)
                    .min_by(|a, b| {
                        ((figure_width / a).ln() - natural)
                            .abs()
                            .total_cmp(&((figure_width / b).ln() - natural).abs())
                    });
                if let Some(shaped) = nearest {
                    height = shaped - bands;
                }
            }
        }
        // The room for the data area. One screen scale can make the data area lower; the figure
        // keeps the room, and the data area is centered in it below.
        let room_height = height;
        if height < MIN_DATA_ROOM {
            return Err(invalid(
                "figure is too small for its title, legend, and axes: increase the height or use a figure grid",
            ));
        }
        let pad = |axis: Axis, explicit: bool, pixels: f64| {
            if decor.pad && !explicit {
                // A pad of `f` times the span on each side leaves f / (1 + 2 f) of the data
                // height, so `pixels` needs f = pixels / (height - 2 pixels).
                let room = height - 2.0 * pixels;
                let fraction = if pixels > 0.0 && room > 0.0 {
                    (pixels / room).max(0.04)
                } else {
                    0.04
                };
                axis.padded(fraction)
            } else {
                axis
            }
        };
        let base_x = pad(x, axes.x_limits.is_some(), 0.0);
        let base_y = pad(y, axes.y_limits.is_some(), decor.y_pad_pixels);
        let (mut x, mut y) = (base_x, base_y);
        // A first guess of the left margin; the passes below measure it. Compact margins start
        // lower, and no guess leaves less than the smallest data width, so a narrow panel is not
        // rejected before its margin is measured.
        let guess: f64 = if decor.compact { 50.0 } else { 70.0 };
        let mut left = guess.min(figure_width - right - MIN_DATA_WIDTH).max(0.0);
        let mut y_ticks = Ticks::for_scale(y_scale, y, 6, decor.integer_y);
        for pass in 0..5 {
            let width = figure_width - left - right;
            if width < MIN_DATA_WIDTH {
                return Err(invalid(
                    "figure is too narrow for its axes and color key: increase the width",
                ));
            }
            if decor.equal_aspect {
                // Once the margins have settled, shorten the data area to the content height.
                // With explicit ranges on both axes, no range can grow, so the data area
                // shrinks instead: shorter here, narrower below.
                let both = axes.x_limits.is_some() && axes.y_limits.is_some();
                if pass == 2 && (axes.y_limits.is_none() || both) {
                    let units_per_pixel = (base_x.high / width - base_x.low / width).abs();
                    let content = (base_y.high - base_y.low) / units_per_pixel;
                    // A color key needs some height to stay readable.
                    let key = if has_key { 110.0 } else { 60.0 };
                    let lowest = (MIN_FIGURE_HEIGHT - top - bottom).max(key);
                    // With both ranges given, no floor applies: a floor would break the scale.
                    if both && content.is_finite() && content < 1.0 {
                        return Err(invalid(
                            "equal scale with these axis limits leaves a data area under one pixel: widen a limit or set equal_aspect to false",
                        ));
                    }
                    let floor = if both { content } else { lowest };
                    if content.is_finite() && content < height {
                        height = content.max(floor).min(height);
                    }
                }
                (x, y) = equal_aspect(
                    base_x,
                    base_y,
                    width,
                    height,
                    axes.x_limits.is_some(),
                    axes.y_limits.is_some(),
                );
            }
            // Integer axes, such as variable indices, label every row when rows are 15 px apart.
            let count = if decor.integer_y {
                ((height / 15.0).floor() as usize).clamp(2, 40)
            } else {
                decor
                    .y_tick_count
                    .or(decor.tick_count)
                    .unwrap_or_else(|| auto_bins(height, 2.0 * text.axes))
            };
            y_ticks = match &decor.y_ticks {
                Some(values) if y_scale == AxisScale::Linear && values.len() >= 2 => {
                    let step = values
                        .windows(2)
                        .map(|pair| pair[1] - pair[0])
                        .fold(f64::INFINITY, f64::min);
                    Ticks::labeled(y, values.clone(), step, decor.integer_y)
                }
                _ => {
                    let mut ticks = Ticks::for_scale(y_scale, y, count, decor.integer_y);
                    if y_scale == AxisScale::Linear {
                        for more in count + 1..=9 {
                            if ticks.values.len() >= decor.min_y_ticks {
                                break;
                            }
                            ticks = Ticks::new(y, more, decor.integer_y);
                        }
                    }
                    ticks
                }
            };
            left = if let Some(margin) = decor.left_margin {
                margin
            } else if !decor.axes {
                // A 3D scene keeps this margin for its orientation triad.
                150.0
            } else if decor.vertical_axis {
                let (edge, label_gap) = if decor.compact {
                    (4.0, 6.0)
                } else {
                    (14.0, 10.0)
                };
                edge + if has_y_label {
                    text.label + label_gap + (y_label_lines - 1) as f64 * label_line_step(text)
                } else {
                    0.0
                } + y_ticks.max_width(text.axes)
                    + 10.0
            } else {
                24.0
            };
        }
        // Wide content under one screen scale: the figure keeps the room of the data area, and the
        // lower data area is centered in it, with equal empty bands above and below. The tick
        // labels and axis labels move with the data area; the title, method note, and legend stay
        // at the top, and the count note stays at the bottom. Only `max_data_height` makes the
        // figure lower than `figure.height`.
        figure_height = (top + room_height + bottom).round();
        top += (room_height - height) / 2.0;
        let mut width = figure_width - left - right;
        // Tall content under one screen scale: center the data area and drop the side bands.
        let both = axes.x_limits.is_some() && axes.y_limits.is_some();
        if decor.equal_aspect && (axes.x_limits.is_none() || both) {
            let units_per_pixel = (y.high / height - y.low / height).abs();
            let content = (base_x.high - base_x.low) / units_per_pixel;
            if content.is_finite() && content + 2.0 < width {
                // A data area narrower than 80 pixels widens the horizontal range instead, so
                // both axes keep one scale. An explicit horizontal range stays as given, and then
                // the data area keeps the exact width of one scale, without the 80-pixel floor.
                if both && content < 1.0 {
                    return Err(invalid(
                        "equal scale with these axis limits leaves a data area under one pixel: widen a limit or set equal_aspect to false",
                    ));
                }
                let narrowest = if both { content } else { 80.0 };
                let drawn = content.max(narrowest);
                left = if decor.center_under_title {
                    // Under the title, as far as the margins allow; otherwise at the margin on
                    // the side that limits it.
                    ((figure_width - drawn) / 2.0).clamp(left, left + width - drawn)
                } else {
                    left + (width - drawn) / 2.0
                };
                width = drawn;
                if !both {
                    x = base_x.around_center(units_per_pixel * width);
                }
            }
        }
        let mut x_bins = decor
            .x_tick_count
            .or(decor.tick_count)
            .unwrap_or_else(|| auto_bins(width, 3.0 * text.axes));
        let mut x_ticks = match &decor.x_ticks {
            Some(values) => explicit_ticks(x_scale, x, values),
            None => Ticks::for_scale(x_scale, x, x_bins, decor.integer_x),
        };
        // Reduce the bin count until the horizontal labels leave a gap of at least 16 pixels.
        // The density rule assumes labels at most three label heights wide; longer labels, such
        // as "−0.75", need this check. Several bin counts can give the same step, so the count
        // drops until the step grows or fewer ticks remain. On a logarithmic axis, fewer ticks
        // means a larger stride between labeled decades. Explicit ticks stay as given.
        'fit: while decor.x_ticks.is_none() && x_ticks.values.len() > 2 {
            let spacing = width / (x.high - x.low) * x_ticks.step;
            if spacing >= x_ticks.max_width(text.axes) + 16.0 {
                break;
            }
            loop {
                if x_bins <= 1 {
                    break 'fit;
                }
                x_bins -= 1;
                let next = Ticks::for_scale(x_scale, x, x_bins, decor.integer_x);
                if next.values.len() < x_ticks.values.len()
                    || next.step > x_ticks.step * (1.0 + 1e-9)
                {
                    x_ticks = next;
                    break;
                }
            }
        }
        // Equal screen scales share one tick step, so equal distances look equal on both axes.
        // The shared step starts at the finer automatic step of the two axes, as the DesignOptPy
        // geometry lessons choose it, so the axis with more room keeps its density. A step whose
        // horizontal labels leave less than 16 pixels moves up to the next nice step; a step that
        // leaves an axis fewer than two ticks moves down, as Matplotlib's `MaxNLocator` does.
        // Every tick is labeled. When no step meets both conditions, the vertical axis takes the
        // step of the horizontal axis, whose labels already fit. Explicit horizontal ticks keep
        // their values.
        if decor.equal_aspect && decor.axes && decor.x_ticks.is_none() {
            let pixels_per_unit = width / (x.high - x.low);
            let start = x_ticks.step.min(y_ticks.step);
            let steps = nice_steps(x_ticks.step.min(y_ticks.step) / 10.0, start * 10.0);
            let first = steps
                .iter()
                .position(|&step| step >= start * (1.0 - 1e-9))
                .unwrap_or(steps.len());
            let shared = steps[first..]
                .iter()
                .chain(steps[..first].iter().rev())
                .find_map(|&step| {
                    let xs = Ticks::with_step(x, step, false)?;
                    let ys = Ticks::with_step(y, step, false)?;
                    (pixels_per_unit * step >= xs.max_width(text.axes) + 16.0).then_some((xs, ys))
                });
            if let Some((xs, ys)) = shared {
                x_ticks = xs;
                y_ticks = ys;
            } else if let Some(ys) = Ticks::with_step(y, x_ticks.step, false) {
                y_ticks = ys;
            }
        }
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">",
            figure.width,
            figure_height,
            figure.width,
            figure_height,
            crate::figure_name(&figure.title, || {
                decor
                    .name
                    .clone()
                    .unwrap_or_else(|| crate::axes_name(&axes.y_label, &axes.x_label))
            }),
            text.axes,
        );
        if let Some(baseline) = title_y {
            let markup = text.markup(&figure.title);
            let center = match decor.title_center {
                Some(value) => {
                    let half = crate::fonts::text_width(&markup, text.title) / 2.0;
                    let edge = (crate::scene::TEXT_EDGE + half).min(figure_width / 2.0);
                    (left + width * x.fraction(value)).clamp(edge, figure_width - edge)
                }
                None if decor.center_over_data => {
                    let half = crate::fonts::text_width(&markup, text.title) / 2.0;
                    let edge = (crate::scene::TEXT_EDGE + half).min(figure_width / 2.0);
                    (left + width / 2.0).clamp(edge, figure_width - edge)
                }
                None => figure_width / 2.0,
            };
            write!(
                svg,
                "<text x=\"{center:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{}\">{markup}</text>",
                text.title,
            )
            .unwrap();
        }
        for (baseline, line) in &note_lines {
            write!(
                svg,
                "<text x=\"{:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{note_size}\" fill=\"{note_color}\">{line}</text>",
                figure_width / 2.0,
            )
            .unwrap();
        }
        // A legend over the data area moves by the offset of the data center from the figure
        // center, as far as the figure edges allow.
        let legend_shift = if decor.center_over_data {
            let room = ((figure_width - rows.width) / 2.0).max(0.0);
            (left + width / 2.0 - figure_width / 2.0).clamp(-room, room)
        } else {
            0.0
        };
        if legend_shift != 0.0 {
            write!(svg, "<g transform=\"translate({legend_shift:.2},0)\">").unwrap();
        }
        draw_legend(
            &mut svg,
            &decor.legend,
            &rows,
            figure_width,
            legend_top,
            decor.legend_marker,
            text.legend,
        );
        if legend_shift != 0.0 {
            svg.push_str("</g>");
        }
        write!(
            svg,
            "<defs><clipPath id=\"data\"><rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{width:.3}\" height=\"{height:.3}\"/></clipPath></defs>"
        )
        .unwrap();
        let canvas_x = |value: f64| left + width * x.fraction(value);
        let canvas_y = |value: f64| top + height * (1.0 - y.fraction(value));
        let mut grid_lines = String::new();
        if decor.axes {
            // Grid lines behind the data, then the two axis lines with outward ticks.
            let mut grid = String::new();
            for &value in &x_ticks.values {
                write!(grid, "M{:.2},{top:.2}v{height:.2}", canvas_x(value)).unwrap();
            }
            if decor.vertical_axis {
                for &value in &y_ticks.values {
                    write!(grid, "M{left:.2},{:.2}h{width:.2}", canvas_y(value)).unwrap();
                }
            }
            if decor.grid {
                write!(
                    svg,
                    "<path d=\"{grid}\" stroke=\"{GRID}\" stroke-width=\"{GRID_PIXELS:.2}\" fill=\"none\"/>"
                )
                .unwrap();
                grid_lines = grid;
            }
            let mut ticks = format!("M{left:.2},{:.2}h{width:.2}", top + height);
            for &value in &x_ticks.values {
                write!(ticks, "M{:.2},{:.2}v5", canvas_x(value), top + height).unwrap();
            }
            // Minor ticks of logarithmic axes: shorter, unlabeled, and without grid lines.
            for &value in &x_ticks.minor {
                write!(ticks, "M{:.2},{:.2}v3", canvas_x(value), top + height).unwrap();
            }
            if decor.vertical_axis {
                write!(ticks, "M{left:.2},{top:.2}v{height:.2}").unwrap();
                for &value in &y_ticks.values {
                    write!(ticks, "M{left:.2},{:.2}h-5", canvas_y(value)).unwrap();
                }
                for &value in &y_ticks.minor {
                    write!(ticks, "M{left:.2},{:.2}h-3", canvas_y(value)).unwrap();
                }
            }
            write!(
                svg,
                "<path d=\"{ticks}\" stroke=\"{AXIS}\" stroke-width=\"{SPINE_PIXELS:.2}\" fill=\"none\"/>"
            )
            .unwrap();
            for (value, label) in x_ticks
                .values
                .iter()
                .zip(&x_ticks.labels)
                .filter(|(_, label)| decor.x_tick_labels && !label.is_empty())
            {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\">{label}</text>",
                    canvas_x(*value),
                    top + height + 8.0 + text.axes
                )
                .unwrap();
            }
            if let Some(factor) = x_ticks.factor.as_ref().filter(|_| decor.x_tick_labels) {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\">{factor}</text>",
                    left + width,
                    top + height + 8.0 + 2.0 * text.axes + 4.0
                )
                .unwrap();
            }
            if decor.vertical_axis {
                for (value, label) in y_ticks
                    .values
                    .iter()
                    .zip(&y_ticks.labels)
                    .filter(|(_, label)| decor.y_tick_labels && !label.is_empty())
                {
                    write!(
                        svg,
                        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\">{label}</text>",
                        left - 9.0,
                        canvas_y(*value) + text.axes * 0.35
                    )
                    .unwrap();
                }
                if let Some(factor) = y_ticks.factor.as_ref().filter(|_| decor.y_tick_labels) {
                    write!(
                        svg,
                        "<text x=\"{left:.2}\" y=\"{:.2}\" text-anchor=\"start\">{factor}</text>",
                        top - 4.0
                    )
                    .unwrap();
                }
            }
            if has_x_label {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
                    left + width / 2.0,
                    top + height + 8.0 + text.axes + 8.0 + text.label,
                    text.label,
                    text.markup(&axes.x_label)
                )
                .unwrap();
            }
            if has_y_label {
                let last = left
                    - y_ticks.max_width(text.axes)
                    - if decor.compact { 15.0 } else { 19.0 }
                    - text.label * 0.2;
                for (line, label) in axes.y_label.lines().enumerate() {
                    write!(
                        svg,
                        "<text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
                        last - (y_label_lines - 1 - line) as f64 * label_line_step(text),
                        top + height / 2.0,
                        text.label,
                        text.markup(label)
                    )
                    .unwrap();
                }
            }
        }
        if let (Some(colorbar), Some((tick_width, marks))) = (&decor.colorbar, &colorbar_columns) {
            let key_height = decor
                .colorbar_max_height
                .map_or(height, |cap| height.min(cap));
            draw_colorbar(
                &mut svg,
                colorbar,
                *tick_width,
                left + width + 18.0 + marks,
                top + (height - key_height) / 2.0,
                key_height,
                text,
            );
        }
        svg.push_str("<g clip-path=\"url(#data)\">");
        Ok(Self {
            svg,
            x,
            y,
            x_scale,
            y_scale,
            left,
            top,
            width,
            height,
            room_height,
            figure_width,
            figure_height,
            text,
            items: decor.items,
            count_note: decor.count_note.clone(),
            count_lines: reserved_lines,
            grid: grid_lines,
        })
    }

    /// Write the grid lines of the frame again into `svg`, above an opaque background that a view
    /// painted over the data area, such as filled contour bands. A Matplotlib axes also draws its
    /// grid above filled contours, so the grid stays a reading aid in both implementations.
    /// Writes nothing for a frame without a grid.
    pub(crate) fn draw_grid_into(&self, svg: &mut String) {
        if !self.grid.is_empty() {
            write!(
                svg,
                "<path class=\"grid\" d=\"{}\" stroke=\"{GRID}\" stroke-width=\"{GRID_PIXELS:.2}\" fill=\"none\"/>",
                self.grid
            )
            .unwrap();
        }
    }

    /// Map one finite Cartesian pair of data values into SVG screen coordinates.
    ///
    /// Every value must have a position on its axis, which holds for every finite value on a
    /// linear or symmetric logarithmic axis. A value without a position (zero or negative on a
    /// logarithmic axis) maps far beyond the lower or left edge, outside the clip rectangle; the
    /// plots that honor axis scales omit such values with [`Canvas::try_point`] instead.
    pub(crate) fn point(&self, x: f64, y: f64) -> (f64, f64) {
        let fraction = |axis: Axis, scale: AxisScale, value: f64| {
            scale.scaled(value).map_or(-1.0e12, |s| axis.fraction(s))
        };
        (
            self.left + self.width * fraction(self.x, self.x_scale, x),
            self.top + self.height * (1.0 - fraction(self.y, self.y_scale, y)),
        )
    }

    /// Map a Cartesian pair of data values into SVG screen coordinates, or return `None` when a
    /// value is not finite or has no position on its axis (zero or negative on a logarithmic axis).
    pub(crate) fn try_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        Some((self.x_screen(x)?, self.y_screen(y)?))
    }

    /// Return the horizontal screen coordinate of a data value, or `None` as for [`Canvas::try_point`].
    pub(crate) fn x_screen(&self, x: f64) -> Option<f64> {
        let scaled = self.x_scale.scaled(x).filter(|s| s.is_finite())?;
        Some(self.screen(scaled, self.y.low).0)
    }

    /// Return the vertical screen coordinate of a data value, or `None` as for [`Canvas::try_point`].
    pub(crate) fn y_screen(&self, y: f64) -> Option<f64> {
        let scaled = self.y_scale.scaled(y).filter(|s| s.is_finite())?;
        Some(self.screen(self.x.low, scaled).1)
    }

    /// Map a pair of scaled values (the coordinates of `x` and `y`) into SVG screen coordinates.
    /// With linear scales this is [`Canvas::point`].
    pub(crate) fn screen(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.left + self.width * self.x.fraction(x),
            self.top + self.height * (1.0 - self.y.fraction(y)),
        )
    }

    /// Close the data group and the document. Write the count note of [`count_note`] when an
    /// item is omitted (`skipped > 0`), as the [`CountNote`] rule of the canvas allows.
    pub(crate) fn finish(self, plotted: usize, skipped: usize) -> SvgPlot {
        let note = if skipped > 0 {
            count_note(self.items, plotted, skipped)
        } else {
            String::new()
        };
        self.finish_with_note(&note, plotted, skipped)
    }

    /// Close the data group and the document as [`Canvas::finish`] does, with separate counts of
    /// nonfinite items and of items whose zero or negative value a logarithmic axis cannot show.
    /// `skipped` is their sum; the count note names the second count only when it is not zero
    /// (see [`scaled_count_note`]).
    pub(crate) fn finish_scaled(
        self,
        plotted: usize,
        nonfinite: usize,
        nonpositive: usize,
    ) -> SvgPlot {
        let note = if nonfinite + nonpositive > 0 {
            scaled_count_note(self.items, plotted, nonfinite, nonpositive)
        } else {
            String::new()
        };
        self.finish_with_note(&note, plotted, nonfinite + nonpositive)
    }

    /// Write an escaped note on the lines that [`Decor::reserved_note`] keeps above the count-note
    /// band: centered, at the legend size, and wrapped to the figure width. The note must not be
    /// wider than the reserved text, or its first lines leave the reserved band. The data group
    /// stays open.
    pub(crate) fn note_above_count(&mut self, note: &str) {
        let lines = count_lines(note, self.figure_width, self.text.legend);
        let below = self.count_lines;
        self.svg.push_str("</g>");
        // The last note line sits one line step above the count-note band.
        write_count_lines(
            &mut self.svg,
            &lines,
            self.figure_width,
            self.figure_height - below as f64 * (self.text.legend + COUNT_LINE_GAP),
            self.text.legend,
        );
        self.svg.push_str("<g>");
    }

    /// Close the data group and the document with a given count note (escaped markup). An empty
    /// note writes nothing. A [`CountNote::InFigure`] panel never writes the note: its figure
    /// writes one note for all panels. Otherwise the note wraps to the figure width.
    pub(crate) fn finish_with_note(
        mut self,
        note: &str,
        plotted: usize,
        skipped: usize,
    ) -> SvgPlot {
        self.svg.push_str("</g>");
        if !note.is_empty() && self.count_note != CountNote::InFigure {
            let lines = count_lines(note, self.figure_width, self.text.legend);
            write_count_lines(
                &mut self.svg,
                &lines,
                self.figure_width,
                self.figure_height,
                self.text.legend,
            );
        }
        self.svg.push_str("</g></svg>");
        SvgPlot {
            svg: crate::coordinate_band::bound_coordinates(self.svg),
            plotted,
            skipped,
            hidden_back_faces: 0,
        }
    }
}

/// Return the multiples of `step` inside `axis`, at most 41, or None when they are not distinct
/// finite numbers. Near very large magnitudes, `k` and `k + 1` can round to the same number; a
/// bounded integer counter keeps the loop finite in that case.
fn multiples(axis: Axis, step: f64) -> Option<Vec<f64>> {
    let first = (axis.low / step - 1e-9).ceil();
    let last = (axis.high / step + 1e-9).floor();
    if !first.is_finite() || !last.is_finite() || last < first || last - first > 40.0 {
        return None;
    }
    let count = (last - first) as usize + 1;
    let mut values = Vec::with_capacity(count);
    for i in 0..count {
        let value = (first + i as f64) * step;
        if !value.is_finite() || values.last().is_some_and(|&previous| value <= previous) {
            return None;
        }
        values.push(if value == 0.0 { 0.0 } else { value });
    }
    Some(values)
}

/// Mantissas of the nice tick steps, as in Matplotlib's `AutoLocator`: a step is one of these
/// times a power of ten.
const NICE_MANTISSAS: [f64; 4] = [1.0, 2.0, 2.5, 5.0];

/// Return the automatic bin count of an axis `length` pixels long, the density rule of
/// Matplotlib's `AutoLocator`: one bin per `room` pixels, from 1 to 9 bins. The room is about
/// three tick-label heights on a horizontal axis and two on a vertical one.
pub(crate) fn auto_bins(length: f64, room: f64) -> usize {
    let bins = (length / room).floor();
    if bins.is_finite() {
        (bins.max(1.0) as usize).min(9)
    } else {
        1
    }
}

/// Return at most 40 nice steps (1, 2, 2.5, or 5 times a power of ten) from `low` to `high`,
/// ascending. The bounds are clamped to the normal finite floating-point range, so a search
/// window that reaches past it still gives the representable steps inside. Bounds that are not
/// positive and ordered give no steps.
pub(crate) fn nice_steps(low: f64, high: f64) -> Vec<f64> {
    let mut steps = Vec::new();
    if !(low > 0.0 && high >= low) {
        return steps;
    }
    let (low, high) = (low.max(f64::MIN_POSITIVE), high.min(f64::MAX));
    // Each step is built from its decade exponent, so no running power leaves the range.
    for exponent in (low.log10().floor() as i32)..=f64::MAX_10_EXP {
        for m in NICE_MANTISSAS {
            let step = scale_by_power_of_ten(m, exponent);
            if !step.is_finite() || step > high * (1.0 + 1e-9) || steps.len() >= 40 {
                return steps;
            }
            if step.is_normal() && step >= low * (1.0 - 1e-9) {
                steps.push(step);
            }
        }
    }
    steps
}

/// Expand the automatic axis so that one data unit has the same screen length on both axes.
fn equal_aspect(
    x: Axis,
    y: Axis,
    width: f64,
    height: f64,
    x_explicit: bool,
    y_explicit: bool,
) -> (Axis, Axis) {
    let x_scale = (x.high / width - x.low / width).abs();
    let y_scale = (y.high / height - y.low / height).abs();
    if !x_scale.is_finite() || !y_scale.is_finite() || x_scale == 0.0 || y_scale == 0.0 {
        return (x, y);
    }
    if x_scale > y_scale && !y_explicit {
        (x, y.around_center(x_scale * height))
    } else if y_scale > x_scale && !x_explicit {
        (x.around_center(y_scale * width), y)
    } else {
        (x, y)
    }
}

/// Nice tick values, their labels, and an optional shared power-of-ten factor.
pub(crate) struct Ticks {
    /// Tick positions in the scaled values of the axis; data values on a linear axis.
    pub(crate) values: Vec<f64>,
    pub(crate) labels: Vec<String>,
    /// Smallest distance between neighboring ticks, in scaled values.
    pub(crate) step: f64,
    /// Markup such as "×10<sup>5</sup>" for very large or small values.
    pub(crate) factor: Option<String>,
    /// Unlabeled minor tick positions in scaled values, for logarithmic axes. Empty otherwise.
    pub(crate) minor: Vec<f64>,
    /// Decimals of the labels that are not whole numbers, for linear ticks at multiples of a
    /// step, in the units of the labels (after the factor). `None` for logarithmic and explicit
    /// ticks, and for the two-end fallback.
    pub(crate) decimals: Option<usize>,
    /// Power of ten of `factor`; 0 without a factor.
    pub(crate) exponent: i32,
}

impl Ticks {
    /// Choose the ticks of `scale` for `count` bins inside `axis`, whose ends are scaled values.
    ///
    /// `Linear` gives [`Ticks::new`]. `Log` gives the decades `10^k`, thinned to at most
    /// `count + 1` by the smallest stride of exponents of 1, 2, or 5 times a power of ten that
    /// fits (at least two ticks), at exponents that are multiples of the stride, with minor ticks at
    /// `2, ..., 9 × 10^k` for stride one; with fewer than two decades, the values `1, 2, 5 × 10^k`;
    /// with fewer than two of those, the linear rule on the data range. `SymmetricLog` gives 0
    /// and `±10^k` for `10^k` at or above the threshold, thinned with one stride on both signs,
    /// without minor ticks; with fewer than two such ticks, the linear rule on the data range. `integer` keeps only zero and values of magnitude at least 1.
    pub(crate) fn for_scale(scale: AxisScale, axis: Axis, count: usize, integer: bool) -> Self {
        match scale {
            AxisScale::Linear => Self::new(axis, count, integer),
            AxisScale::Log | AxisScale::SymmetricLog { .. } => {
                logarithmic_ticks(scale, axis, count.max(2), integer)
            }
        }
    }
    /// Choose the ticks of `count` bins inside `axis` by the rule of Matplotlib's `MaxNLocator`:
    /// the smallest step of 1, 2, 2.5, 5, or 10 times a power of ten that is at least the span
    /// divided by `count`, at all its multiples inside the axis. When fewer than two such ticks
    /// fit, the next smaller nice steps are tried in turn until two fit. `integer` keeps only
    /// integer steps. An axis whose span is not representable keeps its two end values, labeled
    /// with three significant digits.
    pub(crate) fn new(axis: Axis, count: usize, integer: bool) -> Self {
        let mut values = Vec::new();
        let mut step = f64::NAN;
        let bins = count.max(1) as f64;
        let raw = (axis.high / bins - axis.low / bins).abs();
        // A step of at most half the span always holds two ticks, and that step lies within one
        // decade below the raw step, so the candidates from a hundredth of it suffice.
        let steps: Vec<f64> = nice_steps(raw / 100.0, raw * 10.0)
            .into_iter()
            // An integer axis skips 2.5 but keeps 25 and 0.25 (which becomes 1 below).
            .filter(|s| !integer || *s < 1.0 || s.fract() == 0.0)
            .collect();
        if let Some(first) = steps.iter().position(|s| *s >= raw * (1.0 - 1e-9)) {
            // From the first step that is at least the raw step down to smaller ones, as
            // `MaxNLocator` walks back when its step leaves fewer than two ticks inside.
            for &candidate in steps[..=first].iter().rev() {
                step = if integer {
                    candidate.max(1.0).round()
                } else {
                    candidate
                };
                values = multiples(axis, step).unwrap_or_default();
                if values.len() >= 2 {
                    break;
                }
            }
        }
        // An integer axis with a single integer inside, such as one interval row, keeps it.
        if integer && values.len() < 2 {
            let only = axis.low.ceil();
            if only.is_finite() && only <= axis.high && (only + 1.0) > axis.high {
                return Self::labeled(axis, vec![only], 1.0, integer);
            }
        }
        if values.len() < 2 {
            let labels = vec![number(axis.low), number(axis.high)];
            return Self {
                values: vec![axis.low, axis.high],
                labels,
                step: (axis.high / 2.0 - axis.low / 2.0) * 2.0,
                factor: None,
                minor: Vec::new(),
                decimals: None,
                exponent: 0,
            };
        }
        Self::labeled(axis, values, step, integer)
    }

    /// Return the ticks at multiples of a given `step` inside `axis`, or None when fewer than
    /// two or more than 40 multiples fit.
    pub(crate) fn with_step(axis: Axis, step: f64, integer: bool) -> Option<Self> {
        let values = multiples(axis, step)?;
        (values.len() >= 2).then(|| Self::labeled(axis, values, step, integer))
    }

    /// Label tick values at multiples of `step` with the decimals of the step, which write every
    /// multiple exactly; a whole number has none (see the module documentation). Values with
    /// magnitude from 10^-3 to below 10^5 are written plainly; others share one ×10^k factor
    /// shown at the axis end.
    fn labeled(axis: Axis, values: Vec<f64>, step: f64, integer: bool) -> Self {
        let largest = axis.low.abs().max(axis.high.abs());
        let exponent = if largest > 0.0 && largest.is_finite() {
            largest.log10().floor() as i32
        } else {
            0
        };
        let (scale, factor) = if (exponent >= 5 || exponent <= -3) && !integer {
            (
                10f64.powi(exponent),
                Some(format!(
                    "×10<tspan baseline-shift=\"super\" font-size=\"75%\">{}</tspan>",
                    signed(exponent as f64, 0)
                )),
            )
        } else {
            (1.0, None)
        };
        let scaled_step = step / scale;
        // Enough decimals to write the step exactly: a step of 0.25 needs two, not one, or the
        // labels 0.25 and 0.75 would print as 0.2 and 0.8.
        let decimals = if scaled_step.is_finite() && scaled_step > 0.0 {
            let mut decimals = (-(scaled_step.log10() + 1e-9).floor()).clamp(0.0, 12.0) as usize;
            while decimals < 12 {
                let shifted = scaled_step * 10f64.powi(decimals as i32);
                if (shifted - shifted.round()).abs() <= 1e-6 * shifted.max(1.0) {
                    break;
                }
                decimals += 1;
            }
            decimals
        } else {
            3
        };
        let labels = values
            .iter()
            .map(|&value| {
                let scaled = value / scale;
                let whole = (scaled - scaled.round()).abs() <= 1e-6 * scaled_step;
                signed(scaled, if whole { 0 } else { decimals })
            })
            .collect();
        Self {
            values,
            labels,
            step,
            decimals: Some(decimals),
            exponent: if factor.is_some() { exponent } else { 0 },
            factor,
            minor: Vec::new(),
        }
    }

    /// Estimated width of the widest label at the tick-label size `size`, in pixels.
    pub(crate) fn max_width(&self, size: f64) -> f64 {
        self.labels
            .iter()
            .map(|label| text_width(label, size))
            .fold(0.0, f64::max)
    }
}

/// Return the ticks of a logarithmic or symmetric logarithmic axis; see [`Ticks::for_scale`].
///
/// Inputs: the scale, the axis range in scaled values, the largest wanted tick count (at least
/// two), and whether only zero and values of magnitude at least 1 may carry a tick.
/// Output: ticks at scaled positions, labeled with data values, and minor ticks.
fn logarithmic_ticks(scale: AxisScale, axis: Axis, count: usize, integer: bool) -> Ticks {
    // A tolerance of 1e-9 decades keeps a decade on the axis end despite rounding.
    let inside = |s: f64| s >= axis.low - 1e-9 && s <= axis.high + 1e-9;
    let allowed = |value: f64| !integer || value == 0.0 || value.abs() >= 1.0 - 1e-12;
    // Labeled decades: (scaled position, exponent, negative sign).
    let mut decades: Vec<(f64, i32, bool)> = Vec::new();
    let mut zero = false;
    // The exponent range of the decades that can lie on the axis, bounded by the f64 range.
    let (first, last) = match scale {
        AxisScale::SymmetricLog { linear_threshold } => {
            let largest = scale
                .unscaled(axis.low)
                .abs()
                .max(scale.unscaled(axis.high).abs())
                .min(f64::MAX);
            zero = inside(0.0);
            (
                (linear_threshold.log10() - 1e-9).ceil(),
                largest.log10().floor() + 1.0,
            )
        }
        _ => ((axis.low - 1e-9).ceil(), (axis.high + 1e-9).floor()),
    };
    let (first, last) = (
        first.clamp(-330.0, 330.0) as i32,
        last.clamp(-330.0, 330.0) as i32,
    );
    for k in first..=last {
        let value = 10f64.powi(k);
        if !value.is_finite() || !allowed(value) {
            continue;
        }
        if scale == AxisScale::Log {
            // The scaled value of 10^k is k exactly.
            if inside(f64::from(k)) {
                decades.push((f64::from(k), k, false));
            }
            continue;
        }
        for negative in [true, false] {
            let signed_value = if negative { -value } else { value };
            if let Some(s) = scale.scaled(signed_value).filter(|&s| inside(s)) {
                decades.push((s, k, negative));
            }
        }
    }
    let decade_count = decades.len() + usize::from(zero);
    if decade_count >= 2 {
        // The smallest stride of exponents, 1, 2, or 5 times a power of ten, that keeps at most
        // `count + 1` ticks (as the linear rule keeps at most `count + 1` for `count` bins), and
        // at least two. Exponents at multiples of the stride give a round anchor: 10^0, 10^-2,
        // 10^-4, never 10^1, 10^-2, 10^-5.
        let kept = |stride: i32| -> Vec<(f64, i32, bool)> {
            decades
                .iter()
                .copied()
                .filter(|(_, k, _)| k.rem_euclid(stride) == 0)
                .collect()
        };
        let mut stride = 1;
        let mut chosen = decades.clone();
        let strides = (0..9).flat_map(|power| [2, 5, 10].map(|factor| factor * 10i32.pow(power)));
        for candidate in strides.take_while(|&s| s <= (last - first + 1).max(1)) {
            if chosen.len() + usize::from(zero) <= count + 1 {
                break;
            }
            let next = kept(candidate);
            if next.len() + usize::from(zero) < 2 {
                break;
            }
            stride = candidate;
            chosen = next;
        }
        let mut ticks: Vec<(f64, String)> = chosen
            .iter()
            .map(|&(s, k, negative)| {
                let label = format!(
                    "{}10<tspan baseline-shift=\"super\" font-size=\"75%\">{}</tspan>",
                    if negative { "\u{2212}" } else { "" },
                    signed(f64::from(k), 0)
                );
                (s, label)
            })
            .collect();
        if zero {
            ticks.push((0.0, "0".into()));
        }
        // Minor ticks at 2..9 × 10^k of a logarithmic axis, when the labeled decades are one
        // decade apart.
        let mut minor = Vec::new();
        if stride == 1 && scale == AxisScale::Log {
            for k in (first - 1)..=last {
                for j in 2..=9 {
                    let value = f64::from(j) * 10f64.powi(k);
                    let position = f64::from(k) + f64::from(j).log10();
                    if value.is_finite() && allowed(value) && inside(position) {
                        minor.push(position);
                    }
                }
            }
        }
        return scaled_ticks(ticks, None, minor);
    }
    if scale == AxisScale::Log {
        // Fewer than two decades: the values 1, 2, 5 × 10^k, or 1, 5 × 10^k when those crowd.
        let mantissa_ticks = |mantissas: &[i32]| -> Vec<(f64, String)> {
            let mut ticks = Vec::new();
            for k in (first - 1)..=(last + 1) {
                for &j in mantissas {
                    let value = f64::from(j) * 10f64.powi(k);
                    let s = f64::from(k) + f64::from(j).log10();
                    if value.is_finite() && allowed(value) && inside(s) {
                        ticks.push((s, number(value)));
                    }
                }
            }
            ticks
        };
        let dense = mantissa_ticks(&[1, 2, 5]);
        let sparse = mantissa_ticks(&[1, 5]);
        if dense.len() >= 2 {
            let ticks = if dense.len() > count && sparse.len() >= 2 {
                sparse
            } else {
                dense
            };
            return scaled_ticks(ticks, None, Vec::new());
        }
    }
    // Fewer than two such ticks: the linear rule on the data range, with its labels.
    let data = Axis {
        low: scale.unscaled(axis.low).clamp(-f64::MAX, f64::MAX),
        high: scale.unscaled(axis.high).clamp(-f64::MAX, f64::MAX),
    };
    let linear = Ticks::new(data, count, integer);
    let ticks = linear
        .values
        .iter()
        .zip(linear.labels)
        .filter_map(|(&value, label)| {
            scale
                .scaled(value)
                .filter(|s| s.is_finite())
                .map(|s| (s, label))
        })
        .collect();
    scaled_ticks(ticks, linear.factor, Vec::new())
}

/// Return explicit ticks of an axis (see `Decor::x_ticks`).
///
/// Inputs: the axis scale, the axis range in scaled values, and tick values in data units.
/// Output: one tick per value with a position inside the range (with a tolerance of `1e-9` of the
/// span, so a tick at an end stays), at its scaled position, labeled with its whole number
/// (no decimals). A value without a position,
/// such as zero on a logarithmic axis, has no tick.
fn explicit_ticks(scale: AxisScale, axis: Axis, values: &[f64]) -> Ticks {
    let tolerance = 1e-9 * (axis.high - axis.low).abs();
    let ticks = values
        .iter()
        .filter_map(|&value| {
            let position = scale.scaled(value).filter(|s| s.is_finite())?;
            (position >= axis.low - tolerance && position <= axis.high + tolerance)
                .then(|| (position, signed(value, 0)))
        })
        .collect();
    scaled_ticks(ticks, None, Vec::new())
}

/// Sort ticks at scaled positions and give them the smallest distance between neighbors as
/// their step, for the label-spacing rules of the horizontal axis.
fn scaled_ticks(mut ticks: Vec<(f64, String)>, factor: Option<String>, minor: Vec<f64>) -> Ticks {
    ticks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let step = ticks
        .windows(2)
        .map(|pair| pair[1].0 - pair[0].0)
        .fold(f64::INFINITY, f64::min);
    let (values, labels) = ticks.into_iter().unzip();
    Ticks {
        values,
        labels,
        step: if step.is_finite() { step } else { 1.0 },
        factor,
        minor,
        decimals: None,
        exponent: 0,
    }
}

/// Format a number with fixed decimals and a typographic minus sign, without "-0".
pub(crate) fn signed(value: f64, decimals: usize) -> String {
    let text = format!("{value:.decimals$}");
    if text
        .trim_start_matches('-')
        .chars()
        .all(|c| c == '0' || c == '.')
    {
        return text.trim_start_matches('-').to_string();
    }
    text.replace('-', "−")
}

/// Format a value with three significant digits as SVG text markup, without trailing zeros.
/// The value is rounded first, and the rounded value decides the form: magnitudes from 0.001 to
/// below 100000 use plain decimals ("3610" for 3609.5); others use "a.bc×10^k" ("1×10^5" for
/// 99960). A nonfinite value gives "unavailable".
pub(crate) fn number(value: f64) -> String {
    number_form(value, power_markup)
}

/// Return the power-form markup "a.bc×10^k" of a mantissa text and an exponent text.
fn power_markup(mantissa: &str, exponent: &str) -> String {
    format!("{mantissa}×10<tspan baseline-shift=\"super\" font-size=\"75%\">{exponent}</tspan>")
}

/// Return the three-digit number text of [`number`], with `power` writing the power form from
/// the mantissa text and the exponent text, such as ("2.37", "−5").
pub(crate) fn number_form(value: f64, power: impl Fn(&str, &str) -> String) -> String {
    let Some(rounded) = crate::sso_text::rounded(value) else {
        return "unavailable".into();
    };
    if rounded == 0.0 {
        return "0".into();
    }
    let (mantissa, exponent) = crate::sso_text::mantissa_exponent(value);
    if (-3..5).contains(&exponent) {
        let text = signed(rounded, (2 - exponent).max(0) as usize);
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        }
    } else {
        let mantissa = mantissa.replace('-', "−");
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        power(mantissa, &signed(exponent as f64, 0))
    }
}

/// Return the label of a continuous key end in the form of the tick labels `ticks`: the
/// [`number`] text of the end in the units of the labels, padded with zeros to the decimals of
/// the tick labels. On a key with a factor, the end is a mantissa of that factor, as the ticks
/// are, so the key shows one factor: "1.80" beside the ticks "1.55" and "×10^−5". An end "1.8"
/// beside the ticks "1.75" would look rounded; "1.80" does not. The padding applies only to a
/// plain end that shows fewer decimals and is not a whole number, so an end such as 7.5 beside
/// whole ticks stays "7.5".
fn key_end_number(value: f64, ticks: &Ticks) -> String {
    let scaled = scale_by_power_of_ten(value, -ticks.exponent);
    let text = number(scaled);
    let Some(decimals) = ticks.decimals else {
        return text;
    };
    let shown = text
        .split_once('.')
        .map_or(0, |(_, fraction)| fraction.len());
    let whole = (scaled - scaled.round()).abs() <= 1e-9 * scaled.abs().max(1.0);
    if text.contains('×') || shown >= decimals || whole {
        return text;
    }
    signed(scaled, decimals)
}

/// Height from the top of a continuous color key up to the baseline of its factor text, for
/// tick labels of size `size`. The top end label is centered on the key top, so its digits reach
/// about 0.35 `size` above it; the factor text keeps 4 pixels more above them.
fn key_factor_baseline(size: f64) -> f64 {
    0.4 * size + 4.0
}

/// Multiply `value` by 10^`power` in two steps, so subnormal values and powers beyond the
/// floating-point range (up to about ±600) do not overflow or underflow on the way.
pub(crate) fn scale_by_power_of_ten(value: f64, power: i32) -> f64 {
    let half = power / 2;
    value * 10f64.powi(half) * 10f64.powi(power - half)
}

/// Legend layout: entry indices in rows, with the left edge of each entry.
///
/// The rows fill from left to right, so the entries keep their reading order. In a regular grid,
/// each column is as wide as its widest entry, so the handles and texts of one column align, as in
/// a Matplotlib legend with several columns. A grid of unequal entries can need more rows than
/// packing the entries at their own widths; [`LegendGrid::new`] then packs them, because every
/// legend row takes height from the data area.
#[derive(Clone, Debug, Default)]
pub(crate) struct LegendGrid {
    /// Entry indices of each row, from left to right.
    pub(crate) rows: Vec<Vec<usize>>,
    /// Left edge of each entry of `rows` in pixels, from the left edge of the legend.
    pub(crate) lefts: Vec<Vec<f64>>,
    /// Width of the legend in pixels: its widest row.
    pub(crate) width: f64,
}

impl LegendGrid {
    /// Arrange `items` (entry index and entry width in pixels: handle, gap, and text) in the
    /// regular grid with the most columns whose width fits `available` pixels, with `gap` pixels
    /// between columns. The rows are balanced: the column count is the smallest that keeps the
    /// row count, so the last row is not nearly empty. When packed rows of the same width need
    /// fewer rows, the entries are packed instead (see [`LegendGrid`]); the packed rows are also
    /// balanced. One entry per row is the narrowest layout; it can be wider than `available`.
    pub(crate) fn new(items: &[(usize, f64)], available: f64, gap: f64) -> Self {
        let mut grid = Self::default();
        for most in (1..=items.len()).rev() {
            let count = items.len().div_ceil(items.len().div_ceil(most));
            grid = Self::with_columns(items, count, gap);
            if count == 1 || grid.width <= available {
                break;
            }
        }
        let packed = Self::packed(items, available, gap);
        if packed.rows.len() < grid.rows.len() {
            packed
        } else {
            grid
        }
    }

    /// Arrange `items` (entry index and width in pixels) in a regular grid of `count` columns,
    /// filled row by row, with `gap` pixels between columns.
    pub(crate) fn with_columns(items: &[(usize, f64)], count: usize, gap: f64) -> Self {
        let count = count.max(1);
        let mut columns = vec![0.0f64; count.min(items.len())];
        for (position, &(_, width)) in items.iter().enumerate() {
            let column = &mut columns[position % count];
            *column = column.max(width);
        }
        let starts: Vec<f64> = columns
            .iter()
            .scan(0.0, |left, width| {
                let start = *left;
                *left += width + gap;
                Some(start)
            })
            .collect();
        let width = columns.iter().sum::<f64>() + gap * columns.len().saturating_sub(1) as f64;
        let rows: Vec<Vec<usize>> = items
            .chunks(count)
            .map(|row| row.iter().map(|&(index, _)| index).collect())
            .collect();
        let lefts = rows
            .iter()
            .map(|row| starts[..row.len()].to_vec())
            .collect();
        Self { rows, lefts, width }
    }

    /// Pack `items` in rows of at most `available` pixels at their own widths, with `gap` pixels
    /// between entries. When they need several rows, the limit narrows in steps of 10 pixels
    /// while the row count stays, so no entry stands alone below a full row.
    fn packed(items: &[(usize, f64)], available: f64, gap: f64) -> Self {
        let fill = |limit: f64| {
            let mut grid = Self::default();
            let mut used = f64::INFINITY;
            for &(index, width) in items {
                if used + gap + width > limit && used > 0.0 {
                    grid.rows.push(Vec::new());
                    grid.lefts.push(Vec::new());
                    used = -gap;
                }
                grid.rows.last_mut().expect("a row exists").push(index);
                grid.lefts
                    .last_mut()
                    .expect("a row exists")
                    .push(used + gap);
                used += gap + width;
                grid.width = grid.width.max(used);
            }
            grid
        };
        let first = fill(available);
        if first.rows.len() < 2 {
            return first;
        }
        let total: f64 = items.iter().map(|item| item.1 + gap).sum();
        let widest = items.iter().map(|item| item.1).fold(0.0, f64::max);
        let mut limit = (total / first.rows.len() as f64).max(widest);
        while limit < available {
            let balanced = fill(limit);
            if balanced.rows.len() <= first.rows.len() {
                return balanced;
            }
            limit += 10.0;
        }
        first
    }
}

/// Return the grid items of legend entries: entry index and entry width, for entry text of `size`
/// pixels.
fn legend_items(entries: &[LegendEntry], size: f64) -> Vec<(usize, f64)> {
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| (index, entry_width(entry, size)))
        .collect()
}

/// Arrange legend entries in a [`LegendGrid`] that fits `available` pixels, for entry text of
/// `size` pixels, with the column gap [`LEGEND_COLUMN_GAP`].
pub(crate) fn legend_rows(entries: &[LegendEntry], available: f64, size: f64) -> LegendGrid {
    LegendGrid::new(
        &legend_items(entries, size),
        available,
        LEGEND_COLUMN_GAP * size,
    )
}

/// Arrange legend entries in a [`LegendGrid`] of `count` columns, for entry text of `size`
/// pixels.
pub(crate) fn legend_columns(entries: &[LegendEntry], count: usize, size: f64) -> LegendGrid {
    LegendGrid::with_columns(
        &legend_items(entries, size),
        count,
        LEGEND_COLUMN_GAP * size,
    )
}

/// Arrange legend entries in a [`LegendGrid`] of `count` columns, filled row by row, for entry
/// text of `size` pixels. When that grid is wider than `available` pixels, the entries take the
/// grid of [`legend_rows`] without the entries of empty text that only hold a place: in their
/// given order, or column after column when the columns are `groups` (see [`column_groups`]).
fn legend_grid_or_rows(
    entries: &[LegendEntry],
    count: usize,
    groups: bool,
    available: f64,
    size: f64,
) -> LegendGrid {
    let grid = legend_columns(entries, count, size);
    if grid.width <= available {
        return grid;
    }
    let filler = |index: usize| entries[index].text.is_empty();
    let items = legend_items(entries, size);
    let items: Vec<(usize, f64)> = if groups {
        column_groups(&items, count, filler).concat()
    } else {
        items
            .into_iter()
            .filter(|&(index, _)| !filler(index))
            .collect()
    };
    LegendGrid::new(&items, available, LEGEND_COLUMN_GAP * size)
}

/// Return the columns of a grid of `count` columns, filled row by row, as groups: the items of
/// each column from top to bottom, without the place holders that `filler` names by entry index.
///
/// A legend whose columns are groups (region keys left, mark keys right; box runs left, component
/// runs right) does not fit a narrow figure as a grid: its entries would leave the figure. The
/// groups then follow one another, so each group keeps its entries together and in order.
pub(crate) fn column_groups(
    items: &[(usize, f64)],
    count: usize,
    filler: impl Fn(usize) -> bool,
) -> Vec<Vec<(usize, f64)>> {
    let count = count.max(1);
    (0..count)
        .map(|column| {
            items
                .iter()
                .skip(column)
                .step_by(count)
                .copied()
                .filter(|&(index, _)| !filler(index))
                .collect::<Vec<_>>()
        })
        .filter(|group| !group.is_empty())
        .collect()
}

/// Width of a legend handle for entry text of `size` pixels: the legend handle length
/// ([`LEGEND_HANDLE_LENGTH`] legend sizes) for every handle, as in Matplotlib, so the texts of a
/// legend column align whatever their handles.
pub(crate) fn handle_width(size: f64) -> f64 {
    LEGEND_HANDLE_LENGTH * size
}

/// Return the horizontal center of a legend handle at `x` for entry text of `size` pixels, where
/// a key draws its one marker glyph.
///
/// Every marker key shows one glyph, as one plotted marker is one item. A key with several glyphs
/// would suggest a count or a line style that the data do not have.
pub(crate) fn handle_center(x: f64, size: f64) -> f64 {
    x + handle_width(size) / 2.0
}

/// Return the start offset, the drawn length, and the SVG dash pattern of a dashed key line in a
/// handle of `length` pixels, for an SVG dash pattern `dash` ("6 3" or "1.3,2.6").
///
/// The drawn line holds whole dash periods and ends on a dash, centered in the handle, so the key
/// shows no short dash fragment that reads as another line style. A key shows at least two whole
/// dashes, so it reads as dashed and not as a short solid line: when two periods do not fit, the
/// pattern shrinks, with the same ratio of dash to gap, until two dashes fill the handle. A
/// pattern without a positive period keeps the full handle and the pattern.
pub(crate) fn dashed_key_span(length: f64, dash: &str) -> (f64, f64, String) {
    let mut values: Vec<f64> = dash
        .split([' ', ','])
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    // SVG repeats an odd list to make it even.
    if values.len() % 2 == 1 {
        values.extend(values.clone());
    }
    let period: f64 = values.iter().sum();
    let last_gap = values.last().copied().unwrap_or(0.0);
    // With every value finite and nonnegative, the period is finite and at least zero.
    if values.iter().any(|v| !v.is_finite() || *v < 0.0) || period <= 0.0 {
        return (0.0, length, dash.to_string());
    }
    let periods = ((length + last_gap) / period).floor();
    if periods < 2.0 {
        let scale = length / (2.0 * period - last_gap);
        let scaled: Vec<String> = values.iter().map(|v| format!("{:.2}", v * scale)).collect();
        return (0.0, length, scaled.join(" "));
    }
    let drawn = periods * period - last_gap;
    ((length - drawn) / 2.0, drawn, dash.to_string())
}

/// Return the attribute ` stroke-dasharray="pattern"`, or nothing for an empty pattern.
fn dash_attribute(pattern: &str) -> String {
    if pattern.is_empty() {
        String::new()
    } else {
        format!(" stroke-dasharray=\"{pattern}\"")
    }
}

/// Radius of a legend marker without plotted markers to copy, in legend sizes: the marker of the
/// full-width size table (4.5 points across) at its legend size (10 points).
pub(crate) const TABLE_KEY_RADIUS: f64 = 0.225;

/// Largest extent of a marker key above and below its row middle, in legend sizes: half of a text
/// line of 1.1 legend sizes. A key that copies a larger plotted marker is drawn at this size, so
/// no key is taller than its text line or reaches into the next row. The radius of a marker shape
/// is limited to this extent over 1.25, the largest extent of a shape of that radius (a diamond).
pub(crate) const KEY_HALF_HEIGHT: f64 = 0.55;

/// Return the radius of an open-marker key for text of `size` pixels: the plotted `radius` of a
/// shape of `reach` radii (see [`Shape::reach`]) with a stroke of `width` pixels, reduced so the
/// key reaches at most [`KEY_HALF_HEIGHT`] legend sizes above and below its row middle.
pub(crate) fn open_key_radius(radius: f64, reach: f64, width: f64, size: f64) -> f64 {
    radius.min((KEY_HALF_HEIGHT * size - width / 2.0) / reach)
}

/// Return the text lines of a legend entry: its markup split at line breaks. An abbreviated label
/// (its complete text in a `<title>` element) stays one line, so the element stays whole.
fn entry_lines(entry: &LegendEntry) -> Vec<&str> {
    if entry.text.contains("<title>") {
        vec![entry.text.as_str()]
    } else {
        entry.text.split('\n').collect()
    }
}

/// Width of one legend entry with text of `size` pixels: handle, the gap
/// [`LEGEND_HANDLE_GAP`] (in multiples of `size`), and the widest text line.
fn entry_width(entry: &LegendEntry, size: f64) -> f64 {
    let text = entry_lines(entry)
        .iter()
        .map(|line| text_width(line, size))
        .fold(0.0, f64::max);
    handle_width(size) + LEGEND_HANDLE_GAP * size + text
}

/// Return the height of legend rows for entry text of `size` pixels: a row of one-line entries is
/// one row height (`1 + LEGEND_ROW_GAP` times `size`) high, and each further line of its entry
/// with the most lines adds [`LEGEND_LINE_STEP`] times `size`.
pub(crate) fn legend_height(entries: &[LegendEntry], rows: &[Vec<usize>], size: f64) -> f64 {
    rows.iter()
        .map(|row| {
            let lines = row
                .iter()
                .map(|&i| entry_lines(&entries[i]).len())
                .max()
                .unwrap_or(1);
            entry_height(lines, size)
        })
        .sum()
}

/// Return the height in pixels of a legend entry of `lines` text lines of `size` pixels (see
/// [`legend_height`]).
fn entry_height(lines: usize, size: f64) -> f64 {
    (1.0 + LEGEND_ROW_GAP) * size + lines.saturating_sub(1) as f64 * LEGEND_LINE_STEP * size
}

/// Draw a legend grid centered in `figure_width` pixels from `top`, with entry text of `size`
/// pixels (the legend size of [`FigureOptions`]), written as an explicit `font-size`. The lines
/// of an entry with a line break in its text are [`LEGEND_LINE_STEP`] times `size` apart, with
/// its handle at the middle of its lines.
pub(crate) fn draw_legend(
    svg: &mut String,
    entries: &[LegendEntry],
    grid: &LegendGrid,
    figure_width: f64,
    top: f64,
    marker: Option<(f64, f64)>,
    size: f64,
) {
    let row_height = (1.0 + LEGEND_ROW_GAP) * size;
    let left = (figure_width - grid.width) / 2.0;
    let mut row_top = top;
    for (row, lefts) in grid.rows.iter().zip(&grid.lefts) {
        for (&index, entry_left) in row.iter().zip(lefts) {
            let x = left + entry_left;
            let entry = &entries[index];
            let lines = entry_lines(entry);
            let middle = row_top + entry_height(lines.len(), size) / 2.0;
            draw_handle(svg, &entry.handle, x, middle, marker, size);
            for (line_index, line) in lines.iter().enumerate() {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{size}\">{line}</text>",
                    x + handle_width(size) + LEGEND_HANDLE_GAP * size,
                    row_top
                        + 0.5 * row_height
                        + line_index as f64 * LEGEND_LINE_STEP * size
                        + size * 0.35,
                )
                .unwrap();
            }
        }
        row_top += legend_height(entries, std::slice::from_ref(row), size);
    }
}

/// Draw one legend handle of [`handle_width`] for entry text of `size` pixels, centered
/// vertically on `middle`. `marker` gives the radius and opacity of the plotted markers, which
/// marker handles copy.
fn draw_handle(
    svg: &mut String,
    handle: &Handle,
    x: f64,
    middle: f64,
    marker: Option<(f64, f64)>,
    size: f64,
) {
    // Every handle spans the legend handle length; a single marker sits at its middle. Keys copy
    // the plotted markers exactly; without plotted markers, a key takes the table marker of its
    // legend size.
    let length = handle_width(size);
    let center = handle_center(x, size);
    let table_radius = TABLE_KEY_RADIUS * size;
    let (radius, alpha) = marker.unwrap_or((table_radius, 1.0));
    let radius = radius.min(KEY_HALF_HEIGHT * size / 1.25);
    match handle {
        Handle::Line {
            color,
            width,
            dash,
            marker,
            open,
        } => {
            let (offset, drawn, pattern) =
                dash.map_or((0.0, length, String::new()), |d| dashed_key_span(length, d));
            write!(
                svg,
                "<path d=\"M{:.2},{middle:.2}h{drawn:.2}\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\"{}/>",
                x + offset,
                hex(line_color(*color)),
                dash_attribute(&pattern)
            )
            .unwrap();
            match marker {
                Some(shape) if *open => {
                    open_marker_svg(svg, *shape, center, middle, radius, *color, 1.2, None, 1.0)
                }
                Some(shape) => marker_svg(svg, *shape, center, middle, radius, *color, 1.0),
                None => {}
            }
        }
        Handle::Outline {
            color,
            width,
            dashed,
        } => {
            // A rectangle of the Matplotlib patch handle height (0.7 legend sizes), with the
            // stroke of the plotted outline.
            let height = 0.7 * size;
            write!(
                svg,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{height:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{width}\"{}/>",
                x + 1.0,
                middle - height / 2.0,
                length - 2.0,
                hex(*color),
                if *dashed {
                    " stroke-dasharray=\"5 3\""
                } else {
                    ""
                }
            )
            .unwrap();
        }
        Handle::Ramp { map, width, dash } => {
            let third = length / 3.0;
            let (offset, drawn, pattern) = dash
                .as_ref()
                .map_or((0.0, third, String::new()), |d| dashed_key_span(third, d));
            for (i, fraction) in [0.1, 0.5, 0.9].into_iter().enumerate() {
                write!(
                    svg,
                    "<path d=\"M{:.2},{middle:.2}h{:.2}\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\"{}/>",
                    x + third * i as f64 + offset,
                    drawn,
                    hex(map.color(fraction)),
                    dash_attribute(&pattern)
                )
                .unwrap();
            }
        }
        Handle::Marker { color, shape } => {
            marker_svg(svg, *shape, center, middle, radius, *color, alpha);
        }
        Handle::Mark {
            markup,
            half_height,
        } => {
            let limit = KEY_HALF_HEIGHT * size;
            let scale = if *half_height > limit {
                format!(" scale({:.3})", limit / half_height)
            } else {
                String::new()
            };
            write!(
                svg,
                "<g transform=\"translate({center:.2},{middle:.2}){scale}\">{markup}</g>"
            )
            .unwrap();
        }
        Handle::Ring => {
            write!(
                svg,
                "<circle cx=\"{:.2}\" cy=\"{middle:.2}\" r=\"5\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.1\"/>",
                center,
                hex(crate::style::darker_color(crate::style::NEUTRAL_COLOR, 0.5))
            )
            .unwrap();
        }
        Handle::OutlinedMarker { color, shape } => {
            let edge = Some(crate::style::darker_color(*color, 0.6));
            marker_with_edge(svg, *shape, center, middle, radius, *color, alpha, edge);
        }
        Handle::TintedMarker {
            color,
            opacity,
            edge,
            shape,
        } => {
            write!(
                svg,
                "<path d=\"{}\" fill=\"{}\" fill-opacity=\"{opacity:.2}\" stroke=\"{}\" stroke-width=\"1.0\"/>",
                polygon_path(*shape, center, middle, radius),
                hex(*color),
                hex(*edge)
            )
            .unwrap();
        }
        Handle::OpenMarker {
            color,
            shape,
            width,
            radius,
        } => {
            let radius = radius.map_or(table_radius, |r| {
                open_key_radius(r, shape.reach(), *width, size)
            });
            open_marker_svg(
                svg, *shape, center, middle, radius, *color, *width, None, 1.0,
            );
        }
        Handle::RingAround {
            color,
            width,
            scale,
        } => {
            open_marker_svg(
                svg,
                Shape::Circle,
                center,
                middle,
                (radius * scale).min(KEY_HALF_HEIGHT * size),
                *color,
                *width,
                None,
                1.0,
            );
        }
        Handle::OpenArrow { color } => {
            write!(
                svg,
                "<path d=\"M{x:.2},{middle:.2}h{length:.2}m-8,-3.5l8,3.5l-8,3.5\" stroke=\"{}\" stroke-width=\"1.8\" stroke-linejoin=\"round\" fill=\"none\"/>",
                hex(*color)
            )
            .unwrap();
        }
        Handle::Arrow { color } => {
            arrow_svg(
                svg,
                (x + 1.0, middle),
                (x + length - 1.0, middle),
                *color,
                1.8,
            );
        }
        Handle::ErrorBar { color } => {
            open_marker_svg(
                svg,
                Shape::Circle,
                center,
                middle,
                radius.min(4.0),
                *color,
                1.2,
                None,
                alpha,
            );
            write!(
                svg,
                "<path d=\"M{:.2},{:.2}v18\" stroke=\"{}\" stroke-width=\"1.1\"/>",
                center,
                middle - 9.0,
                hex(*color)
            )
            .unwrap();
        }
        Handle::Patch {
            fill,
            opacity,
            stroke,
        } => {
            write!(
                svg,
                "<rect x=\"{x:.2}\" y=\"{:.2}\" width=\"{length:.2}\" height=\"12\" fill=\"{fill}\" fill-opacity=\"{opacity}\"{}/>",
                middle - 6.0,
                stroke
                    .map(|c| format!(" stroke=\"{}\" stroke-width=\"1.2\"", hex(c)))
                    .unwrap_or_default()
            )
            .unwrap();
        }
        Handle::OpenShapeMarker {
            edge,
            shape,
            dash,
            radius,
            width,
        } => {
            let key_radius = open_key_radius(*radius, shape.reach(), *width, size);
            let mut key = String::new();
            open_shape_svg(&mut key, *shape, center, middle, key_radius, *edge, *width);
            // Each open shape is one element, so the dash array goes before its end. The dashes
            // shrink with the key, so the key shows as many dashes per turn as the plot.
            if let Some(dash) = dash {
                let scale = key_radius / radius;
                let dash: Vec<String> = dash
                    .split_whitespace()
                    .filter_map(|d| d.parse::<f64>().ok())
                    .map(|d| format!("{:.2}", d * scale))
                    .collect();
                key = key.replacen(
                    "/>",
                    &format!(" stroke-dasharray=\"{}\"/>", dash.join(" ")),
                    1,
                );
            }
            svg.push_str(&key);
        }
        Handle::VectorArrow { color, dash } => {
            let stroke = hex(*color);
            let dash = dash.map_or(String::new(), |d| format!(" stroke-dasharray=\"{d}\""));
            write!(
                svg,
                "<path d=\"M{x:.2},{middle:.2}h{:.2}\" stroke=\"{stroke}\" stroke-width=\"1.5\"{dash} fill=\"none\"/><path d=\"M{:.2},{middle:.2}l-9,-3.5v7Z\" fill=\"{stroke}\"/>",
                length - 10.0,
                x + length - 1.0
            )
            .unwrap();
        }
        Handle::Support { filled, sideways } => {
            let (x, y) = if *sideways {
                (center + SUPPORT_HEIGHT / 2.0, middle)
            } else {
                (center, middle - SUPPORT_HEIGHT / 2.0)
            };
            support_svg(svg, x, y, *filled, *sideways, false);
        }
        Handle::Area {
            color,
            fill_opacity,
            outline,
        } => {
            let fill = if *fill_opacity > 0.0 {
                format!("fill=\"{}\" fill-opacity=\"{fill_opacity}\"", hex(*color))
            } else {
                "fill=\"none\"".to_string()
            };
            let stroke = match outline {
                Some((width, dash)) => format!(
                    " stroke=\"{}\" stroke-width=\"{width}\"{}",
                    hex(line_color(*color)),
                    dash.as_ref()
                        .map(|d| format!(" stroke-dasharray=\"{d}\""))
                        .unwrap_or_default()
                ),
                None => String::new(),
            };
            write!(
                svg,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"12\" {fill}{stroke}/>",
                x + 1.0,
                middle - 6.0,
                length - 2.0
            )
            .unwrap();
        }
        Handle::PatternLine { color, width, dash } | Handle::ExactLine { color, width, dash } => {
            // A pattern line darkens a light color, as every line of the crate; an exact line
            // keeps the color of the line that it keys.
            let stroke = if matches!(handle, Handle::ExactLine { .. }) {
                *color
            } else {
                line_color(*color)
            };
            let (offset, drawn, pattern) = dash
                .as_ref()
                .map_or((0.0, length, String::new()), |d| dashed_key_span(length, d));
            write!(
                svg,
                "<path d=\"M{:.2},{middle:.2}h{drawn:.2}\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\"{}/>",
                x + offset,
                hex(stroke),
                dash_attribute(&pattern)
            )
            .unwrap();
        }
        Handle::HollowLine { color, width } => {
            for (stroke, line_width) in [
                (hex(line_color(*color)), HOLLOW_WIDTH_FACTOR * width),
                ("#ffffff".to_string(), HOLLOW_CORE_FACTOR * width),
            ] {
                write!(
                    svg,
                    "<path d=\"M{x:.2},{middle:.2}h{length:.2}\" stroke=\"{stroke}\" stroke-width=\"{line_width}\" fill=\"none\"/>",
                )
                .unwrap();
            }
        }
        Handle::Glyph { shape, paint } => {
            glyph_svg(svg, *shape, center, middle, table_radius, *paint)
        }
    }
}

/// Width of a hollow line (outline and core), as a multiple of the width of its solid line. A
/// hollow line marks a compression member of a truss diagram
/// ([`crate::CompressionStyle::Hollow`]).
pub(crate) const HOLLOW_WIDTH_FACTOR: f64 = 2.5;

/// Width of the white core of a hollow line, as a multiple of the width of its solid line. With
/// [`HOLLOW_WIDTH_FACTOR`], each outline edge is 0.725 solid widths wide: wide enough to show the
/// member color, and the core wide enough to read as white.
pub(crate) const HOLLOW_CORE_FACTOR: f64 = 1.05;

/// Height from the joint to the end of the ground hatching, in pixels.
pub(crate) const SUPPORT_HEIGHT: f64 = 12.5;
/// Width of the hatched ground, in pixels.
pub(crate) const SUPPORT_WIDTH: f64 = 15.0;

/// Pins on a supported left edge face outward so that the bars stay visible.
pub(crate) fn wall_pins(
    node_x: impl Iterator<Item = f64>,
    supports: impl Iterator<Item = (f64, bool)>,
) -> bool {
    let left = node_x.fold(f64::INFINITY, f64::min);
    let mut on_edge = 0;
    for (x, pinned) in supports {
        if x == left {
            on_edge += 1;
        } else if pinned {
            return false;
        }
    }
    on_edge >= 2
}

/// Draw the support in screen space with its apex at the joint. A roller sits on two wheels.
pub(crate) fn support_svg(
    svg: &mut String,
    x: f64,
    y: f64,
    filled: bool,
    sideways: bool,
    numbered: bool,
) {
    let edge = hex(crate::style::NEUTRAL_COLOR);
    let fill = if filled {
        hex(crate::style::PHASE_COLOR)
    } else {
        BACKGROUND.into()
    };
    let angle = if sideways { 90 } else { 0 };
    let scale = if numbered { 1.5 } else { 1.0 };
    let base = if filled { 9.5 } else { 6.0 };
    write!(
        svg,
        r#"<g transform="translate({x:.2} {y:.2}) rotate({angle}) scale({scale})"><path d="M0,0L-5.6,{base}H5.6Z" fill="{fill}" stroke="{edge}" stroke-width="1.4" stroke-linejoin="round"/><g stroke="{edge}" stroke-width="1.1" fill="{BACKGROUND}"><path d="M-7.5,9.5H7.5M-3.75,9.5l-2.5,3M0,9.5l-2.5,3M3.75,9.5l-2.5,3M7.5,9.5l-2.5,3"/>"#
    )
    .unwrap();
    if !filled {
        svg.push_str(r#"<circle cx="-3" cy="7.75" r="1.75"/><circle cx="3" cy="7.75" r="1.75"/>"#);
    }
    svg.push_str("</g></g>");
}

/// Draw a vertical color key with ticks and a rotated label, with the tick-label and label sizes
/// of `text`. An integer key with at most 24 classes is drawn as stepped blocks, one per integer.
/// Blocks are labeled at their centers; when blocks are lower than the tick-label size plus 2
/// pixels (16 pixels at 14), every k-th block is labeled, so labels do not collide.
///
/// A continuous key is a gradient with the automatic ticks of a vertical axis of its height (see
/// [`auto_bins`]). The two key ends are always labeled on the right of the bar, with at least
/// the decimals of the tick labels (see [`key_end_number`]); a data extreme that prints like an
/// end labels it ("max 0.884"). Other data extremes get a dark mark across the bar and a label
/// ("min −1.75") in the mark column on the left of the bar at `x`, which the layout reserves;
/// two such labels closer than a text line move apart with short leaders. Tick labels stay
/// evenly spaced: a tick that would touch an end label is left out with its label.
/// `label_width` is the width of the label column, which the layout sizes for every bin count.
fn draw_colorbar(
    svg: &mut String,
    colorbar: &Colorbar,
    label_width: f64,
    x: f64,
    top: f64,
    height: f64,
    text: FigureText,
) {
    let axis = colorbar.axis;
    let classes = axis.high - axis.low + 1.0;
    let mut path = String::new();
    if let Some(edges) = &colorbar.bands {
        draw_bands(
            svg,
            &mut path,
            colorbar.map,
            edges,
            x,
            top,
            height,
            text.axes,
        );
    } else if colorbar.integer
        && axis.low.fract() == 0.0
        && axis.high.fract() == 0.0
        && classes <= 24.0
    {
        let count = classes as usize;
        let block = height / count as f64;
        let every = ((text.axes + 2.0) / block).ceil().max(1.0) as usize;
        for i in 0..count {
            let value = axis.low + i as f64;
            let fraction = if count > 1 {
                i as f64 / (count - 1) as f64
            } else {
                0.5
            };
            let y = top + height - (i as f64 + 1.0) * block;
            write!(
                svg,
                "<rect x=\"{x:.2}\" y=\"{y:.2}\" width=\"14\" height=\"{block:.2}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
                hex(colorbar.map.color(fraction)),
                // Rank keys copy the darker outline of the rank markers; other keys separate
                // their blocks with white.
                if matches!(colorbar.map, ColorMap::Ranks) {
                    hex(crate::style::darker_color(colorbar.map.color(fraction), 0.6))
                } else {
                    BACKGROUND.to_string()
                }
            )
            .unwrap();
            let middle = y + block / 2.0;
            let labeled = i % every == 0 || (i == count - 1 && (count - 1) % every > every / 2);
            if !labeled {
                continue;
            }
            write!(path, "M{:.2},{middle:.2}h4", x + 14.0).unwrap();
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\">{}</text>",
                x + 21.0,
                middle + text.axes * 0.35,
                signed(value, 0)
            )
            .unwrap();
        }
    } else {
        write!(
            svg,
            "<defs><linearGradient id=\"key\" x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\">"
        )
        .unwrap();
        // Stops at evenly spaced key positions, each in the color of the value at that position.
        // A diverging key also gets a stop at every anchor of its map (zero and each bend of the
        // ramp, placed on its own arm), so the gradient between stops matches the member colors
        // exactly.
        // Each stop keeps its own value, so stops whose offsets coincide on an extreme range
        // keep their colors. Equal offsets are ordered by value, which gives a sharp step.
        let mut stops: Vec<(f64, f64)> = (0..=16)
            .map(|i| {
                let f = i as f64 / 16.0;
                (f, axis.tick(f))
            })
            .collect();
        if matches!(colorbar.map, ColorMap::Diverging) && axis.low < 0.0 && axis.high > 0.0 {
            // Each arm maps onto its own limit (see `key_fraction`), so the anchor at map fraction
            // p < 0.5 is the value low * (1 - 2p), and the one at p >= 0.5 is high * (2p - 1).
            stops.extend(crate::style::DIVERGING_ANCHORS.iter().map(|&(p, _)| {
                let value = if p < 0.5 {
                    axis.low * (1.0 - 2.0 * p)
                } else {
                    axis.high * (2.0 * p - 1.0)
                };
                (axis.fraction(value), value)
            }));
            stops.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            stops.dedup();
        }
        for (f, value) in stops {
            write!(
                svg,
                "<stop offset=\"{f:.4}\" stop-color=\"{}\"/>",
                hex(key_color(colorbar.map, axis, value))
            )
            .unwrap();
        }
        write!(
            svg,
            "</linearGradient></defs><rect x=\"{x:.2}\" y=\"{top:.2}\" width=\"14\" height=\"{height:.2}\" fill=\"url(#key)\" stroke=\"{AXIS}\" stroke-width=\"0.8\"/>"
        )
        .unwrap();
        // Labels: the key ends are always labeled on the right. A data extreme that prints like
        // an end labels that end ("max 0.884"). Other data extremes get a dark mark across the
        // bar and a label on its left, so they never displace a tick label: the tick labels stay
        // evenly spaced and leave out only those that would touch an end label.
        let close = text.axes + 6.0;
        let position = |value: f64| top + height * (1.0 - axis.fraction(value));
        let ticks = Ticks::new(axis, auto_bins(height, 2.0 * text.axes), colorbar.integer);
        let mut taken: Vec<f64> = Vec::new();
        for value in [axis.low, axis.high] {
            let y = position(value);
            write!(path, "M{:.2},{y:.2}h4", x + 14.0).unwrap();
            let label = key_end_label(colorbar, value, &ticks);
            taken.push(y);
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\">{label}</text>",
                x + 21.0,
                y + text.axes * 0.35
            )
            .unwrap();
        }
        // Inner data extremes: two labels closer than one text line move apart symmetrically.
        let inner = inner_marks(colorbar);
        let mut label_ys: Vec<f64> = inner.iter().map(|(value, _)| position(*value)).collect();
        if let [a, b] = label_ys[..]
            && (a - b).abs() < close
        {
            let middle = (a + b) / 2.0;
            let half = close / 2.0 * if a <= b { 1.0 } else { -1.0 };
            label_ys = vec![middle - half, middle + half];
        }
        for ((value, label), label_y) in inner.iter().zip(label_ys) {
            let y = position(*value);
            write!(path, "M{:.2},{y:.2}h18", x - 4.0).unwrap();
            if (label_y - y).abs() > 0.5 {
                write!(path, "M{:.2},{y:.2}L{:.2},{label_y:.2}", x - 4.0, x - 6.0).unwrap();
            }
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\">{label}</text>",
                x - 7.0,
                label_y + text.axes * 0.35
            )
            .unwrap();
        }
        // A tick label keeps about 1.7 text heights from an end label, so the ends stand apart,
        // and one text line from another tick label. Zero is placed first: on a diverging key it
        // marks the change of sign.
        let from_end = 1.7 * text.axes;
        let end_ys = taken.clone();
        let mut order: Vec<(f64, &String)> =
            ticks.values.iter().copied().zip(&ticks.labels).collect();
        order.sort_by_key(|(value, _)| *value != 0.0);
        let mut tick_ys: Vec<f64> = Vec::new();
        for (value, label) in order {
            let y = position(value);
            if end_ys.iter().any(|p| (p - y).abs() <= from_end)
                || tick_ys.iter().any(|p| (p - y).abs() <= close)
            {
                continue;
            }
            tick_ys.push(y);
            write!(path, "M{:.2},{y:.2}h4", x + 14.0).unwrap();
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\">{label}</text>",
                x + 21.0,
                y + text.axes * 0.35
            )
            .unwrap();
        }
        if let Some(factor) = &ticks.factor {
            write!(
                svg,
                "<text x=\"{x:.2}\" y=\"{:.2}\">{factor}</text>",
                top - key_factor_baseline(text.axes)
            )
            .unwrap();
        }
    }
    write!(
        svg,
        "<path d=\"{path}\" stroke=\"{AXIS}\" stroke-width=\"{SPINE_PIXELS:.2}\"/>"
    )
    .unwrap();
    // The title wraps when it is longer than the key; the margin reserved room for two lines.
    for (line_index, line) in key_title_lines(&colorbar.label, height.max(120.0), text.label)
        .iter()
        .enumerate()
    {
        write!(
            svg,
            "<text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{}\">{line}</text>",
            x + 21.0 + label_width + 10.0 + text.label * 0.8 + line_index as f64 * (text.label + 2.0),
            top + height / 2.0,
            text.label
        )
        .unwrap();
    }
}

/// Return the labels of the levels of a banded key with one decimal count.
///
/// Each label keeps the three significant digits of [`number`], and all labels take the largest
/// decimal count of them, so a key reads "−1.94, −2.80, −10.90" and not "−1.94, −2.8, −10.9".
/// A whole level has no decimals ("2" beside "2.25"), as on the tick labels. The extra digits
/// are those of the level value, so every label stays true. A key with a value that [`number`]
/// writes in power form, or a nonfinite value, keeps [`number`] for each label. If two different
/// levels would get the same label, all labels take more digits until they differ, so levels on
/// a large offset, such as 1000001 and 1000002, keep distinct labels. Levels that 16 decimals do
/// not tell apart take the power form with up to 17 significant digits.
fn level_labels(values: &[f64]) -> Vec<String> {
    let magnitudes: Vec<f64> = values
        .iter()
        .map(|v| format!("{v:.2e}").parse::<f64>().map_or(f64::NAN, f64::abs))
        .collect();
    if magnitudes.iter().any(|&m| !m.is_finite()) {
        return values.iter().map(|&v| number(v)).collect();
    }
    let distinct = |labels: &[String]| {
        labels
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    let levels = sorted.len();
    let power_form = magnitudes
        .iter()
        .any(|&m| m != 0.0 && !(1e-3..1e5).contains(&m));
    if !power_form {
        let fixed = |decimals: usize| -> Vec<String> {
            values
                .iter()
                .map(|&v| {
                    let text = signed(v, decimals);
                    let whole = text
                        .split_once('.')
                        .is_none_or(|(_, f)| f.trim_matches('0').is_empty());
                    if whole { signed(v, 0) } else { text }
                })
                .collect()
        };
        let mut decimals = magnitudes
            .iter()
            .filter(|&&m| m != 0.0)
            .map(|&m| (2 - m.log10().floor() as i32).max(0) as usize)
            .max()
            .unwrap_or(0);
        while decimals < 16 && distinct(&fixed(decimals)) < levels {
            decimals += 1;
        }
        let labels = fixed(decimals);
        if distinct(&labels) == levels {
            return labels;
        }
    }
    // Power form; 17 significant digits tell every two different finite floats apart.
    let power = |precision: usize| -> Vec<String> {
        values
            .iter()
            .map(|&v| {
                if v == 0.0 {
                    return "0".into();
                }
                let text = format!("{v:.precision$e}");
                let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
                let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
                let exponent = exponent.parse::<f64>().unwrap_or(0.0);
                power_markup(&mantissa.replace('-', "−"), &signed(exponent, 0))
            })
            .collect()
    };
    let mut precision = 2;
    while precision < 16 && distinct(&power(precision)) < levels {
        precision += 1;
    }
    if precision == 2 {
        return values.iter().map(|&v| number(v)).collect();
    }
    power(precision)
}

/// Draw the blocks, inner edge lines, and edge labels of a banded key (see [`Colorbar::bands`]).
///
/// Every band has the same height. Band `b` of `B` takes `map.color(b / max(B - 1, 1))`. Each
/// inner edge gets a thin line across the bar; a field key draws it in the contour-line color,
/// so the key shows the drawn contour lines. Edges are labeled from the lowest one: every edge
/// when the edges are one text line apart, otherwise every second edge or the smallest larger
/// stride that keeps one text line between labels. A text line is the tick-label size `size`
/// plus 4 pixels. The highest edge is always labeled; a strided label closer to it than one text
/// line is left out. The labels share one decimal count ([`level_labels`]). Tick marks go to
/// `path`.
#[allow(
    clippy::too_many_arguments,
    reason = "The output buffers, the map, the edges, the key rectangle, and the text size are distinct inputs of one key."
)]
fn draw_bands(
    svg: &mut String,
    path: &mut String,
    map: ColorMap,
    edges: &[f64],
    x: f64,
    top: f64,
    height: f64,
    size: f64,
) {
    let count = edges.len().saturating_sub(1).max(1);
    let block = height / count as f64;
    for band in 0..count {
        let fraction = if count > 1 {
            band as f64 / (count - 1) as f64
        } else {
            0.0
        };
        // Each block reaches 0.3 pixels into the block above, which closes anti-aliasing seams.
        write!(
            svg,
            "<rect x=\"{x:.2}\" y=\"{:.2}\" width=\"14\" height=\"{:.2}\" fill=\"{}\"/>",
            top + height - (band as f64 + 1.0) * block,
            block + 0.3,
            hex(map.color(fraction))
        )
        .unwrap();
    }
    let line = if matches!(map, ColorMap::Field) {
        crate::style::FIELD_LINE_COLOR
    } else {
        crate::style::BOUNDS_OUTLINE_COLOR
    };
    let mut inner = String::new();
    for edge in 1..count {
        write!(
            inner,
            "M{x:.2},{:.2}h14",
            top + height - edge as f64 * block
        )
        .unwrap();
    }
    if !inner.is_empty() {
        write!(
            svg,
            "<path d=\"{inner}\" stroke=\"{}\" stroke-width=\"0.8\" fill=\"none\"/>",
            hex(line)
        )
        .unwrap();
    }
    write!(
        svg,
        "<rect x=\"{x:.2}\" y=\"{top:.2}\" width=\"14\" height=\"{height:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.6\"/>",
        hex(crate::style::BOUNDS_OUTLINE_COLOR)
    )
    .unwrap();
    let spacing = size + 4.0;
    let stride = ((spacing / block).ceil() as usize).max(1);
    let last = edges.len().saturating_sub(1);
    let labeled: Vec<usize> = (0..edges.len())
        .filter(|&index| {
            index == last || (index % stride == 0 && (last - index) as f64 * block >= spacing)
        })
        .collect();
    let values: Vec<f64> = labeled.iter().map(|&index| edges[index]).collect();
    for (&index, label) in labeled.iter().zip(level_labels(&values)) {
        let y = top + height - index as f64 * block;
        write!(path, "M{:.2},{y:.2}h4", x + 14.0).unwrap();
        write!(
            svg,
            "<text x=\"{:.2}\" y=\"{:.2}\">{label}</text>",
            x + 21.0,
            y + size * 0.35
        )
        .unwrap();
    }
}

/// Split a color-key title of `size` pixels wider than `limit` pixels (the key height) into two
/// lines at the space outside markup tags nearest its middle, so a rotated title does not run past
/// its key. A shorter title, or one without a space, stays one line. The layout reserves room for
/// two lines for any title wider than 120 pixels.
pub(crate) fn key_title_lines(label: &str, limit: f64, size: f64) -> Vec<String> {
    if text_width(label, size) <= limit {
        return vec![label.to_string()];
    }
    let middle = label.len() / 2;
    let mut inside = false;
    let mut best: Option<usize> = None;
    for (index, c) in label.char_indices() {
        match c {
            '<' => inside = true,
            '>' => inside = false,
            ' ' if !inside => {
                let better = best.is_none_or(|b| index.abs_diff(middle) < b.abs_diff(middle));
                if better {
                    best = Some(index);
                }
            }
            _ => {}
        }
    }
    match best {
        Some(index) => vec![
            label[..index].trim_end().to_string(),
            label[index + 1..].trim_start().to_string(),
        ],
        None => vec![label.to_string()],
    }
}

/// Draw one marker of radius-equivalent `radius` (all shapes enclose the area of that circle).
/// Light colors get a darker outline so they stay visible on white. The cross is drawn as
/// two strokes, so it stays visible where filled markers overlap.
pub(crate) fn marker_svg(
    svg: &mut String,
    shape: Shape,
    x: f64,
    y: f64,
    radius: f64,
    color: [u8; 3],
    opacity: f64,
) {
    let edge = is_light_color(color).then(|| crate::style::darker_color(color, 0.6));
    marker_with_edge(svg, shape, x, y, radius, color, opacity, edge);
}

/// Draw one marker as [`marker_svg`] does, with an explicit outline color (`None`: no outline).
/// A figure whose markers form an ordered lightness scale outlines all of them alike, so the
/// outline does not change the perceived order.
#[allow(
    clippy::too_many_arguments,
    reason = "Position, size, fill, opacity, and outline are the distinct properties of one marker."
)]
pub(crate) fn marker_with_edge(
    svg: &mut String,
    shape: Shape,
    x: f64,
    y: f64,
    radius: f64,
    color: [u8; 3],
    opacity: f64,
    edge: Option<[u8; 3]>,
) {
    let fill = hex(color);
    let edge = edge
        .map(|edge| format!(" stroke=\"{}\" stroke-width=\"0.8\"", hex(edge)))
        .unwrap_or_default();
    let alpha = if opacity < 1.0 {
        format!(" opacity=\"{opacity:.2}\"")
    } else {
        String::new()
    };
    match shape {
        Shape::Circle => write!(
            svg,
            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{radius:.2}\" fill=\"{fill}\"{edge}{alpha}/>"
        ),
        Shape::Square => {
            let half = radius * 0.886;
            write!(
                svg,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{fill}\"{edge}{alpha}/>",
                x - half,
                y - half,
                2.0 * half,
                2.0 * half
            )
        }
        Shape::Diamond => {
            let half = radius * 1.253;
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{y:.2}L{x:.2},{:.2}L{:.2},{y:.2}Z\" fill=\"{fill}\"{edge}{alpha}/>",
                y - half,
                x + half,
                y + half,
                x - half
            )
        }
        Shape::Gap => {
            let side = radius * 2.694;
            let h = side * 0.866;
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"#ffffff\" stroke=\"{}\" stroke-width=\"1.5\"{alpha}/>",
                y - h * 2.0 / 3.0,
                x + side / 2.0,
                y + h / 3.0,
                x - side / 2.0,
                y + h / 3.0,
                hex(line_color(if is_light_color(color) {
                    crate::style::darker_color(color, 0.75)
                } else {
                    color
                }))
            )
        }
        Shape::Triangle => {
            let side = radius * 2.694;
            let h = side * 0.866;
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{fill}\"{edge}{alpha}/>",
                y + h * 2.0 / 3.0,
                x + side / 2.0,
                y - h / 3.0,
                x - side / 2.0,
                y - h / 3.0
            )
        }
        Shape::Plus | Shape::Star | Shape::FilledCross => write!(
            svg,
            "<path d=\"{}\" fill=\"{fill}\"{edge}{alpha}/>",
            polygon_path(shape, x, y, radius)
        ),
        Shape::Cross => {
            let arm = radius * 0.95;
            write!(
                svg,
                "<path d=\"M{:.2},{:.2}l{:.2},{:.2}M{:.2},{:.2}l{:.2},{:.2}\" stroke=\"{fill}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" fill=\"none\"{alpha}/>",
                x - arm,
                y - arm,
                2.0 * arm,
                2.0 * arm,
                x - arm,
                y + arm,
                2.0 * arm,
                -2.0 * arm,
                (radius * 0.55).max(1.2)
            )
        }
    }
    .unwrap();
}

/// Paint of one [`MarkerShape`] glyph: an optional fill, an optional outline, and an opacity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GlyphPaint {
    /// Fill color; `None` draws an open glyph with no face, so the marks below it stay visible
    /// through it, or nothing without a positive outline width. An open marker that must hide a
    /// line below it passes `Some(BACKGROUND_COLOR)`, a white face. Stroke glyphs ignore it.
    pub(crate) fill: Option<[u8; 3]>,
    /// Outline color and width in pixels; stroke glyphs (plus, cross) use it as their stroke, and
    /// a zero width draws no stroke glyph.
    pub(crate) edge: Option<([u8; 3], f64)>,
    /// Opacity in `[0, 1]`.
    pub(crate) opacity: f64,
}

/// Draw one [`MarkerShape`] glyph centered at `(x, y)` whose filled area equals that of a circle
/// of radius `radius`, so peers of different shapes have equal weight ("equal-area rule").
///
/// Geometry, with `r = radius`: square half side `0.886 r`; diamond half diagonal `1.253 r`; thin
/// diamond half height `1.618 r` and half width `0.6` of it; equilateral triangles of side
/// `2.694 r` centered on their centroid; pentagon circumradius `1.150 r`; hexagon circumradius
/// `1.100 r`; filled plus and cross arms of half length `1.189 r` and half width `0.396 r`. The dot
/// is half the circle radius. The plus and cross strokes reach `0.95 r` from the center.
/// An open glyph (no fill) has a colored outline and no face, as Matplotlib draws a marker with
/// face color `none`: two close open glyphs both show their outlines.
///
/// A glyph without visible paint draws nothing: an open glyph whose outline is absent or has zero
/// width, and a stroke glyph (plus, cross) of zero width. Matplotlib draws such a mark (no face
/// color, zero line width) as nothing, also in its legend.
pub(crate) fn glyph_svg(
    svg: &mut String,
    shape: MarkerShape,
    x: f64,
    y: f64,
    radius: f64,
    paint: GlyphPaint,
) {
    let r = radius;
    let alpha = if paint.opacity < 1.0 {
        format!(" opacity=\"{:.2}\"", paint.opacity)
    } else {
        String::new()
    };
    if shape.is_stroke() {
        let (color, width) = paint
            .edge
            .unwrap_or((paint.fill.unwrap_or(crate::style::NEUTRAL_COLOR), 1.4));
        if width <= 0.0 {
            return;
        }
        let arm = r * 0.95;
        let d = if shape == MarkerShape::Plus {
            format!(
                "M{:.2},{y:.2}h{:.2}M{x:.2},{:.2}v{:.2}",
                x - arm,
                2.0 * arm,
                y - arm,
                2.0 * arm
            )
        } else {
            let a = arm * 0.85;
            format!(
                "M{:.2},{:.2}l{:.2},{:.2}M{:.2},{:.2}l{:.2},{:.2}",
                x - a,
                y - a,
                2.0 * a,
                2.0 * a,
                x - a,
                y + a,
                2.0 * a,
                -2.0 * a
            )
        };
        write!(
            svg,
            "<path d=\"{d}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\" fill=\"none\"{alpha}/>",
            hex(color)
        )
        .unwrap();
        return;
    }
    if paint.fill.is_none() && paint.edge.is_none_or(|(_, width)| width <= 0.0) {
        return;
    }
    let fill = paint.fill.map_or_else(|| "none".to_string(), hex);
    let edge = paint
        .edge
        .map(|(color, width)| format!(" stroke=\"{}\" stroke-width=\"{width:.2}\"", hex(color)))
        .unwrap_or_default();
    let polygon = |points: &[(f64, f64)]| -> String {
        let mut d = String::new();
        for (index, (px, py)) in points.iter().enumerate() {
            write!(
                d,
                "{}{:.2},{:.2}",
                if index == 0 { 'M' } else { 'L' },
                x + px,
                y + py
            )
            .unwrap();
        }
        d.push('Z');
        d
    };
    let regular = |sides: usize, circumradius: f64, rotation: f64| -> String {
        let points: Vec<(f64, f64)> = (0..sides)
            .map(|k| {
                let angle = rotation + std::f64::consts::TAU * k as f64 / sides as f64;
                (circumradius * angle.sin(), -circumradius * angle.cos())
            })
            .collect();
        polygon(&points)
    };
    let side = r * 2.694;
    let height = side * 0.866;
    let (apex, base) = (height * 2.0 / 3.0, height / 3.0);
    let path = match shape {
        MarkerShape::Circle | MarkerShape::Dot => {
            let radius = if shape == MarkerShape::Dot {
                0.5 * r
            } else {
                r
            };
            write!(
                svg,
                "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{radius:.2}\" fill=\"{fill}\"{edge}{alpha}/>"
            )
            .unwrap();
            return;
        }
        MarkerShape::Square => {
            let h = r * 0.886;
            polygon(&[(-h, -h), (h, -h), (h, h), (-h, h)])
        }
        MarkerShape::Diamond => {
            let h = r * 1.253;
            polygon(&[(0.0, -h), (h, 0.0), (0.0, h), (-h, 0.0)])
        }
        MarkerShape::ThinDiamond => {
            let h = r * 1.618;
            let w = 0.6 * h;
            polygon(&[(0.0, -h), (w, 0.0), (0.0, h), (-w, 0.0)])
        }
        MarkerShape::TriangleUp => {
            polygon(&[(0.0, -apex), (side / 2.0, base), (-side / 2.0, base)])
        }
        MarkerShape::TriangleDown => {
            polygon(&[(0.0, apex), (side / 2.0, -base), (-side / 2.0, -base)])
        }
        MarkerShape::TriangleLeft => {
            polygon(&[(-apex, 0.0), (base, side / 2.0), (base, -side / 2.0)])
        }
        MarkerShape::TriangleRight => {
            polygon(&[(apex, 0.0), (-base, side / 2.0), (-base, -side / 2.0)])
        }
        MarkerShape::Pentagon => regular(5, r * 1.150, 0.0),
        MarkerShape::Hexagon => regular(6, r * 1.100, 0.0),
        MarkerShape::FilledPlus | MarkerShape::FilledCross => {
            let (l, t) = (r * 1.189, r * 0.396);
            let arms = [
                (-t, -l),
                (t, -l),
                (t, -t),
                (l, -t),
                (l, t),
                (t, t),
                (t, l),
                (-t, l),
                (-t, t),
                (-l, t),
                (-l, -t),
                (-t, -t),
            ];
            if shape == MarkerShape::FilledPlus {
                polygon(&arms)
            } else {
                let c = std::f64::consts::FRAC_1_SQRT_2;
                let rotated: Vec<(f64, f64)> = arms
                    .iter()
                    .map(|&(px, py)| (c * (px - py), c * (px + py)))
                    .collect();
                polygon(&rotated)
            }
        }
        // Drawn as strokes above.
        MarkerShape::Plus | MarkerShape::Cross => return,
    };
    write!(svg, "<path d=\"{path}\" fill=\"{fill}\"{edge}{alpha}/>").unwrap();
}

/// Return the SVG path of a polygon marker of radius-equivalent `radius` centered at `(x, y)`.
///
/// Inputs: a polygon shape (square, diamond, downward triangle, plus, or star; a circle, cross,
/// or gap returns the square) and finite screen coordinates. Output: a closed path whose area
/// equals that of a circle of `radius`, as for every marker of the crate. The plus has arms of
/// half-length `1.189 r` and half-width a third of that (area `20/9 L^2`); the star has outer
/// radius `1.673 r` and inner radius `0.382` of it (area `1.123 R^2`).
pub(crate) fn polygon_path(shape: Shape, x: f64, y: f64, radius: f64) -> String {
    let mut path = String::new();
    let mut corner = |index: usize, px: f64, py: f64| {
        write!(
            path,
            "{}{px:.2},{py:.2}",
            if index == 0 { "M" } else { "L" }
        )
        .unwrap();
    };
    match shape {
        Shape::Diamond => {
            let half = radius * 1.253;
            for (i, (dx, dy)) in [(0.0, -half), (half, 0.0), (0.0, half), (-half, 0.0)]
                .into_iter()
                .enumerate()
            {
                corner(i, x + dx, y + dy);
            }
        }
        Shape::Triangle => {
            let side = radius * 2.694;
            let h = side * 0.866;
            for (i, (dx, dy)) in [
                (0.0, h * 2.0 / 3.0),
                (side / 2.0, -h / 3.0),
                (-side / 2.0, -h / 3.0),
            ]
            .into_iter()
            .enumerate()
            {
                corner(i, x + dx, y + dy);
            }
        }
        Shape::Plus | Shape::FilledCross => {
            let long = radius * 1.189;
            let half = long / 3.0;
            let outline = [
                (-half, -long),
                (half, -long),
                (half, -half),
                (long, -half),
                (long, half),
                (half, half),
                (half, long),
                (-half, long),
                (-half, half),
                (-long, half),
                (-long, -half),
                (-half, -half),
            ];
            // The cross turns each corner by 45 degrees.
            let c = std::f64::consts::FRAC_1_SQRT_2;
            for (i, (dx, dy)) in outline.into_iter().enumerate() {
                let (dx, dy) = if shape == Shape::FilledCross {
                    (c * (dx - dy), c * (dx + dy))
                } else {
                    (dx, dy)
                };
                corner(i, x + dx, y + dy);
            }
        }
        Shape::Star => {
            let outer = radius * 1.673;
            for i in 0..10 {
                let angle = -std::f64::consts::FRAC_PI_2 + i as f64 * std::f64::consts::PI / 5.0;
                let r = if i % 2 == 0 { outer } else { 0.381_966 * outer };
                corner(i, x + r * angle.cos(), y + r * angle.sin());
            }
        }
        Shape::Square | Shape::Circle | Shape::Cross | Shape::Gap => {
            let half = radius * 0.886;
            for (i, (dx, dy)) in [(-half, -half), (half, -half), (half, half), (-half, half)]
                .into_iter()
                .enumerate()
            {
                corner(i, x + dx, y + dy);
            }
        }
    }
    path.push('Z');
    path
}

/// Draw one open marker: the outline of `shape` without fill, for open circles of population
/// members, red open markers of discarded designs, and highlight rings. Open markers also mark
/// designs that must not hide what lies under them, such as the final design on a path, or
/// population members that are not drawn as filled data.
///
/// Inputs: the shape and radius-equivalent `radius` as for [`marker_svg`], the outline `color`,
/// the outline `width` in pixels, an optional SVG dash array (`"4 2"`), and an opacity in
/// `[0, 1]`. A cross or gap shape draws as [`marker_svg`] does, because those shapes are outlines
/// already. Output: one SVG element appended to `svg`.
#[allow(
    clippy::too_many_arguments,
    reason = "Position, size, outline color, width, dash, and opacity are the distinct properties of one open marker."
)]
pub(crate) fn open_marker_svg(
    svg: &mut String,
    shape: Shape,
    x: f64,
    y: f64,
    radius: f64,
    color: [u8; 3],
    width: f64,
    dash: Option<&str>,
    opacity: f64,
) {
    let stroke = format!(
        " fill=\"none\" stroke=\"{}\" stroke-width=\"{width:.2}\"{}{}",
        hex(color),
        dash.map(|d| format!(" stroke-dasharray=\"{d}\""))
            .unwrap_or_default(),
        if opacity < 1.0 {
            format!(" opacity=\"{opacity:.2}\"")
        } else {
            String::new()
        }
    );
    match shape {
        Shape::Circle => write!(
            svg,
            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{radius:.2}\"{stroke}/>"
        )
        .unwrap(),
        Shape::Cross | Shape::Gap => marker_svg(svg, shape, x, y, radius, color, opacity),
        _ => write!(
            svg,
            "<path d=\"{}\" stroke-linejoin=\"miter\"{stroke}/>",
            polygon_path(shape, x, y, radius)
        )
        .unwrap(),
    }
}

/// Draw a straight arrow from `start` to `end` (screen pixels): a shaft of `width` pixels and a
/// filled triangular head whose tip is at `end`.
///
/// The head is 10 pixels long and 7 pixels wide; an arrow shorter than about 17 pixels takes a
/// head of 60 % of its length, so the shaft stays visible. An arrow shorter than half a pixel, or
/// with a nonfinite end, draws nothing, because it has no visible direction.
pub(crate) fn arrow_svg(
    svg: &mut String,
    start: (f64, f64),
    end: (f64, f64),
    color: [u8; 3],
    width: f64,
) {
    let (dx, dy) = (end.0 - start.0, end.1 - start.1);
    let length = dx.hypot(dy);
    if !length.is_finite() || length < 0.5 {
        return;
    }
    let (ux, uy) = (dx / length, dy / length);
    let head = 10.0_f64.min(0.6 * length);
    let half = head * 0.35;
    let (bx, by) = (end.0 - ux * head, end.1 - uy * head);
    let color = hex(color);
    write!(
        svg,
        "<path d=\"M{:.2},{:.2}L{bx:.2},{by:.2}\" stroke=\"{color}\" stroke-width=\"{width:.2}\" fill=\"none\"/><path d=\"M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{color}\"/>",
        start.0,
        start.1,
        end.0,
        end.1,
        bx - uy * half,
        by + ux * half,
        bx + uy * half,
        by - ux * half
    )
    .unwrap();
}

/// Return the stroke color of a line in `color`: light colors (cyan, yellow, light grey) are
/// darkened to 80 %, which raises their contrast on white while keeping their hue. Marker fills
/// keep the original color and get a darker outline instead.
pub(crate) fn line_color(color: [u8; 3]) -> [u8; 3] {
    if is_light_color(color) {
        crate::style::darker_color(color, 0.8)
    } else {
        color
    }
}

/// Marker radius and opacity for a scatter of `count` points in a figure with the sizes of `text`.
///
/// Up to 40 points take the table marker ([`FigureText::marker_radius`]) opaque. Denser data take
/// smaller, translucent markers, so overlapping points remain readable: 0.8 of the radius at
/// opacity 0.9 up to 200 points, 0.6 at 0.7 up to 1000, and 0.53 at 0.6 above.
pub(crate) fn scatter_marker(count: usize, text: FigureText) -> (f64, f64) {
    let radius = text.marker_radius();
    if count > 1000 {
        (0.53 * radius, 0.6)
    } else if count > 200 {
        (0.6 * radius, 0.7)
    } else if count > 40 {
        (0.8 * radius, 0.9)
    } else {
        (radius, 1.0)
    }
}

#[cfg(test)]
#[path = "../tests/private/frame_numbers.rs"]
mod frame_numbers;

#[cfg(test)]
#[path = "../tests/private/legend_layout.rs"]
mod legend_layout;
