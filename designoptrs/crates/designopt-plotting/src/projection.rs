// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Styled two-coordinate projection of sampled designs with their requirement labels.

use crate::fonts::text_width;
use crate::frame::GlyphPaint;
use crate::sso_frame::{
    AxisSpec, FigureSpec, Fill, FrameOptions, Key, Mark, Panel, PanelRow, Pos, Stroke, TickSpec,
    tick_markup, wrap,
};
use crate::style::{
    BAD_COLOR, BLUE, GOOD_COLOR, GUIDE_COLOR, INFEASIBLE_RING_COLOR, MarkerShape, NEUTRAL_COLOR,
    darker_color,
};
use crate::{AxesOptions, FigureOptions, Result, SvgPlot, invalid};
use ndarray::ArrayView2;

/// Overrides of one marker layer; `None` keeps the layer default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MarkerOptions {
    /// Marker color.
    pub color: Option<[u8; 3]>,
    /// Marker shape.
    pub shape: Option<MarkerShape>,
    /// `Some(false)` draws an open shape (an outline with no face, so close marks stay visible),
    /// `Some(true)` a filled one. A stroke shape (plus, cross) has no face area: with
    /// `Some(false)` it draws nothing, in the plot and in the legend key, whatever the other fields
    /// hold; otherwise it draws its strokes in the layer color. The legend text and the row counts
    /// stay.
    pub filled: Option<bool>,
    /// Outline of a fillable shape. `Some(false)` draws no outline for any `edge_width`, so an open
    /// shape then draws nothing. `Some(true)` draws an outline in the layer color, of `edge_width`
    /// or the layer default width, also around a filled shape. `None` keeps the layer rule: an
    /// open shape has an outline, and a filled shape has one only with `edge_width`. Stroke shapes
    /// ignore this field, because their strokes are the mark.
    pub outline: Option<bool>,
    /// Area factor relative to the layer area (the default area or `area`), finite and positive.
    pub size: Option<f64>,
    /// Marker area in square points (the Matplotlib scatter size `s`), finite and positive. A mark
    /// of area `s` has the area of a circle of diameter `sqrt(s)` points. It replaces the
    /// density-scaled default area of the layer, so it does not shrink above 400 rows.
    pub area: Option<f64>,
    /// Outline width in points, finite and nonnegative. It replaces the layer width without the
    /// 0.6-pixel minimum of the default outline, and it is the stroke width of a plus or cross. A
    /// filled shape then draws an outline of this width in its own color, unless `outline` is
    /// `Some(false)`. Zero draws no outline, so an open shape or a stroke shape of zero width draws
    /// nothing, in the plot and in the legend key. The legend text and the row counts stay.
    pub edge_width: Option<f64>,
    /// Opacity of the marks and of their legend key, in `[0, 1]`.
    pub opacity: Option<f64>,
    /// Outline color of a fillable shape as a share of the layer color, in `[0, 1]`: each color
    /// channel times this share, so 0.55 draws a darker edge of the same hue, which keeps touching
    /// marks of one class apart. `None` draws the outline in the layer color. Stroke shapes ignore
    /// it.
    pub edge_shade: Option<f64>,
    /// Legend label of the layer. `None` keeps the default label of the layer; `Some("")` draws
    /// the marks without a legend entry.
    pub label: Option<String>,
}

/// Overrides of one line style; `None` keeps the line default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineOptions {
    /// Line color.
    pub color: Option<[u8; 3]>,
    /// Line width in points, finite and positive.
    pub width: Option<f64>,
    /// Dash and gap lengths in multiples of the width, finite and nonnegative with a positive sum;
    /// `Some(vec![])` is solid.
    pub dash: Option<Vec<f64>>,
    /// Opacity of the lines and of their legend key, in `[0, 1]`.
    pub opacity: Option<f64>,
}

/// Text overrides of the axis labels; `None` keeps the default of the figure text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextOptions {
    /// Font size in points, finite and positive. `None` keeps the axis-label size of the frame,
    /// 15/16 of [`FigureOptions::label_font_size`] (15 pixels by default).
    pub font_size: Option<f64>,
    /// Text color. `None` keeps the figure text color.
    pub color: Option<[u8; 3]>,
}

/// Text overrides of the legend entries; `None` keeps the default of the figure text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LegendOptions {
    /// Font size of the entry texts in points, finite and positive. It replaces
    /// [`FigureOptions::legend_font_size`]. A legend row is 1.3 times that size high, and the
    /// entry handles are 1.6 times that size long. `None` keeps `FigureOptions::legend_font_size`.
    pub font_size: Option<f64>,
}

/// Appearance of a projection figure of [`projection_svg`].
///
/// Every size is in typographic points (1/72 inch). The figure draws 100 pixels per inch, so one
/// point is 100/72 pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionStyle {
    /// Horizontal and vertical axis labels. Default: `None`, which uses `AxesOptions::x_label` and
    /// `y_label`.
    pub axes_labels: Option<[String; 2]>,
    /// Color of each violated requirement by zero-based index; a later requirement takes the last
    /// color. At least one color. Default: `[BAD_COLOR]`.
    pub requirement_colors: Vec<[u8; 3]>,
    /// Legend label of each violated requirement. A missing label reads "violates requirement
    /// {k}" with a one-based `k`, and an empty label draws the marks without a legend entry.
    /// Default: empty.
    pub requirement_labels: Vec<String>,
    /// Color of model-rejected rows. Default: `NEUTRAL_COLOR`.
    pub rejected_color: [u8; 3],
    /// Draw dashed guides at the solution-box bounds. Default: `true`.
    pub plot_intervals: bool,
    /// Draw the solution box. Default: `true`.
    pub plot_solution_box: bool,
    /// Overrides of the valid layer (green dots with a 0.5-point edge in their color; an
    /// `edge_width` or `outline` replaces that edge). Default: no override.
    pub valid_options: MarkerOptions,
    /// Overrides of every requirement layer and of the rejected layer: a color replaces every
    /// requirement color and the rejected color; a shape replaces the requirement shapes and the
    /// plus sign. Default: no override.
    pub bad_options: MarkerOptions,
    /// Overrides of the physically infeasible layer (open rings). Default: no override.
    pub infeasible_options: MarkerOptions,
    /// Overrides of the interval guides. Default: no override, which draws dashed `#888888` lines
    /// of width 1.2 points.
    pub interval_options: LineOptions,
    /// Style of the solution box. Default: all `None`, which draws `darker_color(BLUE, 0.7)` at
    /// width 1.8 points on a white under-stroke of width 3.6 points. Any field set replaces that
    /// whole style: blue, width 2 points, solid, and no under-stroke for the fields left `None`.
    pub box_options: LineOptions,
    /// Size and color of the two axis labels. Default: the axis-label text of the frame.
    pub axis_label_options: TextOptions,
    /// Size of the legend entries. Default: the legend text of `FigureOptions`.
    pub legend_options: LegendOptions,
    /// Marker shape of each violated requirement by zero-based index; a later requirement takes
    /// the shapes again from the first. Default: empty, which uses a cross, then a triangle,
    /// square, diamond, and downward triangle. `bad_options.shape` replaces these shapes.
    pub requirement_shapes: Vec<MarkerShape>,
    /// Write tick labels with an International System of Units (SI) prefix, such as `250k` and
    /// `1M`, on an axis whose larger limit magnitude is at least 10 000. Default: `false`, which
    /// writes a power of ten, such as `2.50 × 10^5`.
    pub engineering_ticks: bool,
    /// Fill color of the part of the axes outside the design space, which shows where no row can
    /// lie when the axis limits extend past the design-space bounds. Default: `None` (no fill).
    pub outside_color: Option<[u8; 3]>,
    /// Legend text of the interval guides. Default: `"box intervals"`.
    pub interval_label: String,
    /// Legend text of the solution box. Default: `"solution box"`.
    pub box_label: String,
    /// Plural noun of the rows in the count note below the plot, such as `"samples"`. The note
    /// appears only when a row is omitted as nonfinite. Default: `"rows"`.
    pub items: &'static str,
    /// Caption notes below the plot, one paragraph each, with the markup of the figure
    /// interpreter. Default: empty.
    pub notes: Vec<String>,
    /// Legend text of the band of `outside_color`. Default: `"outside the design space"`. An
    /// empty text draws the band without a legend entry.
    pub outside_label: String,
    /// Place the legend in a left-aligned column at the right of a square data area, so equal
    /// axis spans get equal lengths and the legend does not take height from the plot. A legend
    /// text breaks into lines of at most 28 characters, as in DesignOptPy, never inside a value
    /// range such as `0 to 320 m/s^2` or before a count. Default: `false`,
    /// which draws the legend in a centered grid above a data area of the full width.
    pub legend_beside: bool,
    /// Draw vertical grid lines at the horizontal ticks. Default: `true`.
    pub grid: bool,
    /// Header of a list, after the legend entries, of the share of each class among the rows
    /// inside the solution box in the two plotted coordinates. The header takes the row count,
    /// such as "inside the solution box: 1,589 rows", and each class entry its share, such as
    /// "valid design: 19 %". A share never rounds a partial share to 0 or 100 %. A row with
    /// several marks counts in each of its classes, so the shares can add up to more than 100 %.
    /// The overlapping marks of a dense projection hide these numbers, so with shares the box
    /// outline lies above the marks (see [`projection_svg`]). `None` lists no shares, and a box
    /// without rows lists none either. Default: `None`.
    pub box_shares: Option<String>,
}

impl Default for ProjectionStyle {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            axes_labels: None,
            requirement_colors: vec![BAD_COLOR],
            requirement_labels: Vec::new(),
            rejected_color: NEUTRAL_COLOR,
            plot_intervals: true,
            plot_solution_box: true,
            valid_options: MarkerOptions::default(),
            bad_options: MarkerOptions::default(),
            infeasible_options: MarkerOptions::default(),
            interval_options: LineOptions::default(),
            box_options: LineOptions::default(),
            axis_label_options: TextOptions::default(),
            legend_options: LegendOptions::default(),
            requirement_shapes: Vec::new(),
            engineering_ticks: false,
            outside_color: None,
            interval_label: "box intervals".into(),
            box_label: "solution box".into(),
            items: "rows",
            notes: Vec::new(),
            outside_label: "outside the design space".into(),
            legend_beside: false,
            grid: true,
            box_shares: None,
        }
    }
}

/// Plain data of one projection pair.
#[derive(Clone, Debug)]
pub struct ProjectionData<'a> {
    /// Projected coordinates, `n` rows by 2 columns.
    pub points: ArrayView2<'a, f64>,
    /// Good performance of each row.
    pub is_good: &'a [bool],
    /// Physical feasibility of each row.
    pub is_physically_feasible: &'a [bool],
    /// Model rejection of each row.
    pub model_rejected: &'a [bool],
    /// Zero-based violated requirement of each bad row, `None` otherwise.
    pub violated_requirement: &'a [Option<usize>],
    /// Lower design-space bounds of the two coordinates.
    pub design_lower: [f64; 2],
    /// Upper design-space bounds of the two coordinates.
    pub design_upper: [f64; 2],
    /// Lower solution-box bounds of the two coordinates.
    pub box_lower: [f64; 2],
    /// Upper solution-box bounds of the two coordinates.
    pub box_upper: [f64; 2],
    /// The problem has physical feasibility requirements: the valid layer reads "valid design",
    /// else "good design".
    pub physical_feasibility_required: bool,
}

/// Shapes of the requirement layers, by zero-based requirement index modulo 5.
const REQUIREMENT_SHAPES: [MarkerShape; 5] = [
    MarkerShape::Cross,
    MarkerShape::TriangleUp,
    MarkerShape::Square,
    MarkerShape::Diamond,
    MarkerShape::TriangleDown,
];

/// Smallest larger limit magnitude of an axis with prefixed tick labels (see
/// [`ProjectionStyle::engineering_ticks`]). Small values keep plain labels, because the prefix
/// `m` (milli) could be read as the unit metre.
const PREFIX_MAGNITUDE: f64 = 1e4;

/// Return `value` rounded to `digits` significant digits (at least 1), with an International
/// System of Units (SI) prefix (k, M, G, T) from 1000 on: `250k`, `1M`, or `151.6k`. Smaller
/// magnitudes keep plain digits, such as `2446` or `0.06543`. A negative value starts with a minus
/// sign (U+2212); a nonfinite value reads as Rust writes it.
fn engineering_number(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    if value == 0.0 {
        return "0".into();
    }
    let digits = digits.max(1) as i32;
    // Round first, so 999 950 with 4 digits reads 1M and not 1000k.
    let exponent = value.abs().log10().floor() as i32;
    let step = 10f64.powi(exponent - digits + 1);
    let rounded = ((value / step).round() * step).abs();
    let (scale, prefix) = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")]
        .into_iter()
        .find(|(scale, _)| rounded >= *scale * (1.0 - 1e-12))
        .unwrap_or((1.0, ""));
    let mantissa = rounded / scale;
    // Digits after the point that keep `digits` significant digits of the mantissa.
    let decimals = (digits - 1 - mantissa.log10().floor() as i32).max(0) as usize;
    let mut text = format!("{mantissa:.decimals$}");
    if text.contains('.') {
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    let sign = if value < 0.0 { "\u{2212}" } else { "" };
    format!("{sign}{text}{prefix}")
}

/// Edge color of the legend key of the band outside the design space.
const OUTSIDE_EDGE: [u8; 3] = [0xB3, 0xB3, 0xB3];

/// Pixels per typographic point at 100 pixels per inch.
const PIXELS_PER_POINT: f64 = 100.0 / 72.0;

/// One drawn layer: rows, label, shape, color, open flag, whether the caller removed the face
/// (`MarkerOptions::filled` is `Some(false)`), the caller outline switch, the radius of the marks
/// and of the legend key, default edge width, the caller edge width (both in pixels), and opacity.
struct Layer {
    rows: Vec<usize>,
    label: String,
    shape: MarkerShape,
    color: [u8; 3],
    open: bool,
    faceless: bool,
    outline: Option<bool>,
    radius: f64,
    key_radius: f64,
    width: f64,
    edge_width: Option<f64>,
    edge_shade: Option<f64>,
    opacity: f64,
}

/// Smallest density factor of the default marker areas, as the smallest automatic marker scale of
/// DesignOptPy.
const DENSITY_FLOOR: f64 = 0.45;

/// Share of the axis span within which a failure outside a box without failures counts as touching
/// the box outline: about one marker radius in a projection figure.
const OUTLINE_MARGIN: f64 = 0.03;

/// Width, in points, of the solution-box centerline above the marks. The full stroke of the box
/// lies below the marks.
const BOX_CENTERLINE: f64 = 0.6;

/// Characters per line of a legend text beside the plot: the DesignOptPy `_LEGEND_CHARACTERS`.
const LEGEND_CHARACTERS: usize = 28;

/// Largest number of drawing layers of a projection, and the smallest average number of marks per
/// layer: the DesignOptPy `_DRAW_LAYERS` and `_LAYER_SAMPLES`.
const DRAW_LAYERS: usize = 16;
const LAYER_SAMPLES: usize = 100;

/// Break `text` at spaces into lines of at most `limit` drawn characters, as the DesignOptPy
/// `wrap_text_to_limit` does. A word longer than `limit` stands alone on its line. Math markup
/// (`$`, `_`, `^`, braces) does not count. A no-break space (U+00A0) joins two words. Input: one
/// legend text. Output: the lines joined by `\n`.
fn wrap_characters(text: &str, limit: usize) -> String {
    let drawn = |word: &str| word.chars().filter(|c| !"$_^{}".contains(*c)).count();
    let mut lines: Vec<String> = Vec::new();
    for word in text.split(' ') {
        match lines.last_mut() {
            Some(line) if drawn(line) + 1 + drawn(word) <= limit => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.push(word.to_string()),
        }
    }
    lines.join("\n")
}

/// Return `text` with no-break spaces that keep a value range together: after a number (before its
/// unit or `to`) and after a `to` that precedes a number. A wrapped legend line then breaks before
/// a range such as `0 to 320 m/s^2`, not inside it. Input: one legend text. Output: the same text
/// with these spaces replaced by U+00A0.
fn unbroken_values(text: &str) -> String {
    let words: Vec<&str> = text.split(' ').collect();
    let numeric = |word: &str| {
        word.trim_start_matches(['-', '+', '('])
            .starts_with(|c: char| c.is_ascii_digit())
    };
    let mut joined = String::with_capacity(text.len());
    for (index, word) in words.iter().enumerate() {
        joined.push_str(word);
        if let Some(next) = words.get(index + 1) {
            let keep = numeric(word) || (*word == "to" && numeric(next));
            joined.push(if keep { '\u{a0}' } else { ' ' });
        }
    }
    joined
}

/// Return the radius in pixels of a marker of area `s` square points (the Matplotlib scatter size).
fn radius_of(area: f64) -> f64 {
    0.5 * area.sqrt() * PIXELS_PER_POINT
}

/// Return the area factor that draws a glyph at the size of the Matplotlib marker of the same
/// scatter size.
///
/// A glyph of the frame has the area of the circle of its scatter size. A Matplotlib marker
/// instead spans the scatter size: a cross reaches across the full size, a triangle has the size
/// as base and height, and a square has the size as side. Without this factor, a Rust cross is
/// smaller and a Rust triangle larger than the DesignOptPy mark of the same default size.
pub(crate) fn matplotlib_area_factor(shape: MarkerShape) -> f64 {
    match shape {
        // Span 0.81 of the size.
        MarkerShape::Cross => 1.54,
        // Span 0.95 of the size.
        MarkerShape::Plus => 1.11,
        // Area 0.785 of the squared size, against 0.5 for the Matplotlib triangle.
        MarkerShape::TriangleUp
        | MarkerShape::TriangleDown
        | MarkerShape::TriangleLeft
        | MarkerShape::TriangleRight => 0.64,
        // Side and diagonal 0.886 of the Matplotlib square and diamond.
        MarkerShape::Square | MarkerShape::Diamond => 1.27,
        _ => 1.0,
    }
}

/// Draw one projection pair as layered markers with interval guides and the solution box.
///
/// The rows form independent layers: physically infeasible rows (open rings), one layer per
/// violated performance requirement (a cross, then an open triangle, square, diamond, and downward
/// triangle, repeated), model-rejected rows (plus signs), and valid rows (green dots). Inside one
/// drawing layer, the rings are drawn first, then the valid dots, then the requirement and
/// rejection marks. With 200 or more drawn marks, each class is dealt over interleaved drawing
/// layers (row `i` of a class to layer `i mod n`, at most 16 layers with about 100 marks or more
/// each), as in DesignOptPy, so in a crowded region each class shows about in proportion to its
/// count and no class covers all others. Dashed guides
/// extend the solution-box bounds across the plot below the marks. The solution box is a full
/// stroke below the marks, so a mark on the outline keeps its shape, and a 0.6-point centerline
/// above them, so the outline stays continuous among the marks. With
/// [`ProjectionStyle::box_shares`] (a dense projection, whose overlapping marks the legend counts),
/// the full stroke lies above the marks instead, as in DesignOptPy. When no failure lies inside the
/// box, the failure marks outside it within 3 % of the axis span are drawn again above the
/// centerline, so they keep their shape. The layers are separate diagnostics, not the acceptance
/// set of a requirement space. Physical feasibility and performance are labeled independently, so
/// a physically infeasible row that also violates a requirement shows both marks. A rejected row
/// has an unavailable model response (a positive-infinity deficit), which is not a finite
/// requirement violation, so it draws no requirement mark. Default markers shrink above 400 rows (density factor
/// `max(0.45, min(1, 400 / n))`), so a dense projection stays readable; the legend keys keep the
/// area without this factor. Default markers have the
/// size of the DesignOptPy marks. The dashed interval guides lie below the marks.
/// [`ProjectionData::grid_svg`] draws several pairs below one legend.
///
/// `figure` gives the title, the size, the text sizes, the text interpreter, and the row limit
/// `max_points`. `axes` gives the axis labels when `style.axes_labels` is `None` and the axis
/// limits (default: the design-space bounds). The legend above the axes names each drawn layer
/// with its row count: the valid layer first, then the other layers in the layer order
/// infeasible, requirements, rejected, such as "valid design (12)". The valid layer always has an
/// entry, "valid design (0)" when no row is valid, so the legend shows that the class is missing.
/// The solution box, the band outside the design space, and the box intervals follow when drawn,
/// then the class shares inside the box of [`ProjectionStyle::box_shares`]. Without entries, no
/// legend is drawn. `plotted` counts each row with finite coordinates once, also when it carries
/// several marks; `skipped` counts the rows with a nonfinite coordinate.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when:
/// - `points` does not have two columns, or a label slice does not have one entry per row;
/// - the rows exceed `figure.max_points`;
/// - a design or box bound is not finite, or a lower bound exceeds its upper bound;
/// - `style.requirement_colors` is empty;
/// - a label is too long or holds characters that XML forbids;
/// - a marker size or area, a line width, or a text size is not finite and positive;
/// - a marker edge width is not finite and nonnegative, or an opacity is outside `[0, 1]`;
/// - dash entries are not finite and nonnegative with a positive sum;
/// - `figure` fails [`FigureOptions::validate`], `axes` fails [`AxesOptions::validate`], or
///   `axes.x_scale` or `axes.y_scale` is not linear;
/// - the text sizes leave no data area inside the figure width, or make the figure taller than
///   4294967295 pixels.
pub fn projection_svg(
    data: &ProjectionData<'_>,
    style: &ProjectionStyle,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    crate::frame::require_linear_scales(axes)?;
    validate_style(style)?;
    let (x_label, y_label) = match &style.axes_labels {
        Some([x, y]) => (x.clone(), y.clone()),
        None => (axes.x_label.clone(), axes.y_label.clone()),
    };
    let limits = [
        axes.x_limits
            .unwrap_or((data.design_lower[0], data.design_upper[0])),
        axes.y_limits
            .unwrap_or((data.design_lower[1], data.design_upper[1])),
    ];
    let mut drawn = projection_panel(data, style, [&x_label, &y_label], limits, figure)?;
    // The valid layer first, then the other layers in layer order (a stable sort by grid place).
    drawn.keys.sort_by_key(|key| key.order);
    let mut legend: Vec<Key> = drawn.keys.iter().map(|key| key.counted()).collect();
    legend.extend(drawn.guides.iter().cloned());
    if let Some(header) = &style.box_shares
        && drawn.inside > 0
    {
        legend.push(Key::Header {
            text: format!(
                "{header}: {} {}",
                crate::sso_text::thousands(drawn.inside as f64),
                style.items
            ),
        });
        for key in &drawn.keys {
            if let Key::Glyph {
                shape,
                paint,
                radius,
                ..
            } = &key.key
            {
                legend.push(Key::Glyph {
                    text: format!("{}: {}", key.label, share_text(key.inside, drawn.inside)),
                    shape: *shape,
                    paint: *paint,
                    radius: *radius,
                });
            }
        }
    }
    let text = legend_text(style, figure);
    // The frame keeps 14 pixels right of the panel, but the last x tick label is centered on the
    // right end of the axis. Room for half the widest label of any tick count keeps a wide label,
    // such as 1.00 × 10^6, inside the figure.
    let widest = (2..=10)
        .flat_map(|count| drawn.panel.x.ticks(count))
        .map(|(_, label)| text_width(&tick_markup(&label), text.axes))
        .fold(0.0, f64::max);
    drawn.panel.right_room = (widest / 2.0 + 2.0 - 14.0).max(0.0);
    if style.legend_beside {
        // An entry text longer than LEGEND_CHARACTERS breaks into lines, as in DesignOptPy, so
        // the legend column leaves the plot most of the width. A block header stays on one line,
        // as the legend title of DesignOptPy.
        for key in &mut legend {
            if let Key::Line { text: entry, .. }
            | Key::Glyph { text: entry, .. }
            | Key::Patch { text: entry, .. } = key
            {
                // The count, such as "(566)", or the share, such as ": 17 %", stays on the line
                // of the word before it, so a value never stands alone on a line, and a value
                // range stays in one piece.
                let value = entry.rfind(" (").or_else(|| {
                    entry
                        .rfind(": ")
                        .filter(|&at| entry[at + 2..].starts_with(|c: char| c.is_ascii_digit()))
                        .map(|at| at + 1)
                });
                let joined = match value {
                    Some(at) => format!("{}\u{a0}{}", &entry[..at], &entry[at + 1..]),
                    None => entry.clone(),
                };
                let joined = unbroken_values(&joined);
                *entry = wrap_characters(&joined, LEGEND_CHARACTERS).replace('\u{a0}', " ");
            }
        }
    }
    let mut spec = FigureSpec {
        width: f64::from(figure.width),
        title: figure.title.clone(),
        legend,
        rows: vec![PanelRow::single(200.0, drawn.panel)],
        notes: balanced_notes(&style.notes, f64::from(figure.width), &text),
        items: style.items,
        plotted: drawn.plotted,
        skipped: drawn.skipped,
        fixed_height: Some(f64::from(figure.height)),
        text,
        options: FrameOptions {
            legend_beside: style.legend_beside,
            legend_columns: None,
            ..FrameOptions::default()
        },
    };
    if style.legend_beside {
        // The frame grows the row toward the fixed height in one proportional step from the
        // natural height. A legend column taller than the panel sets that natural height, so the
        // step would see less free height than the panel has. The row therefore starts at least
        // as tall as the legend column; then the panel sets the natural height and fills the
        // figure. The bands of the row do not depend on its height, so two layouts measure them.
        let mut free = spec.clone();
        free.fixed_height = None;
        let natural = crate::sso_frame::total_height(&free);
        let tall = f64::from(figure.height);
        free.rows[0].height = tall;
        let bands = crate::sso_frame::total_height(&free) - tall;
        spec.rows[0].height = spec.rows[0].height.max(natural - bands);
    }
    crate::sso_frame::render(&spec)
}

impl ProjectionData<'_> {
    /// Draw several projection pairs as one figure: rows of `columns` square panels below one
    /// legend and one header note, with at most one count note.
    ///
    /// Each panel is drawn as [`projection_svg`] draws it over the design-space bounds of its
    /// pair, in a square data area, so two variables with equal ranges get one screen scale. The
    /// legend above the grid names every layer that any panel draws, and always the valid layer,
    /// without row counts and without the box shares of `style.box_shares` (they differ between
    /// panels), in the order valid, physically infeasible, requirements, rejected,
    /// then "solution box", the band outside the design space, and "box intervals", the order of
    /// [`projection_svg`]. `header` comes first, one legend line per line of it, such as "1000
    /// samples per panel; other variables sampled inside the solution box"; an empty header draws
    /// none. A last row with fewer panels than `columns` spreads its panels over the figure width.
    ///
    /// Inputs: `panels`, one to 64 pairs; `labels`, one pair of axis labels per panel; `columns`,
    /// in `1..=panels.len()`; `style`, the style of every panel (its `axes_labels` must be `None`,
    /// because `labels` names the axes); `figure`, whose `width` is the figure width and whose
    /// `height` is the largest figure height: squares that fill the width at a lower height make
    /// the figure as low as its drawing, so no empty band lies above or below the panels. Output: the figure; `plotted` counts the rows with finite coordinates of all
    /// panels and `skipped` the others.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) for the errors of
    /// [`projection_svg`] for any panel, a panel count outside 1 to 64, a column count outside
    /// `1..=panels.len()`, a label count other than the panel count, `style.axes_labels` that is
    /// not `None`, an invalid header text, and more rows in all panels than `figure.max_points`.
    pub fn grid_svg(
        panels: &[ProjectionData<'_>],
        labels: &[[String; 2]],
        columns: usize,
        header: &str,
        style: &ProjectionStyle,
        figure: &FigureOptions,
    ) -> Result<SvgPlot> {
        figure.validate()?;
        validate_style(style)?;
        crate::diagnostic::label_check(header)?;
        if panels.is_empty() || panels.len() > 64 || columns == 0 || columns > panels.len() {
            return Err(invalid(
                "a projection grid needs one to 64 panels and a column count in 1..=panels",
            ));
        }
        if labels.len() != panels.len() {
            return Err(invalid("a projection grid needs one label pair per panel"));
        }
        if style.axes_labels.is_some() {
            return Err(invalid(
                "a projection grid takes its axis labels from labels, not from style.axes_labels",
            ));
        }
        let rows: usize = panels.iter().map(|data| data.points.nrows()).sum();
        if rows > figure.max_points {
            return Err(invalid("projection rows exceed max_points"));
        }
        let mut keys: Vec<LayerKey> = Vec::new();
        let mut guides: Vec<Key> = Vec::new();
        let mut plotted = 0;
        let mut skipped = 0;
        let mut panel_rows = Vec::new();
        for (index, chunk) in panels.chunks(columns).enumerate() {
            let mut specs = Vec::new();
            for (offset, data) in chunk.iter().enumerate() {
                let [x_label, y_label] = &labels[index * columns + offset];
                let limits = [
                    (data.design_lower[0], data.design_upper[0]),
                    (data.design_lower[1], data.design_upper[1]),
                ];
                let mut drawn = projection_panel(data, style, [x_label, y_label], limits, figure)?;
                drawn.panel.square = true;
                // Light grid lines, as the DesignOptPy selective projection draws them.
                drawn.panel.grid = true;
                // About four tick steps on both axes, as the DesignOptPy selective projection
                // draws them, so equal ranges get equal ticks.
                for axis in [&mut drawn.panel.x, &mut drawn.panel.y] {
                    let ticks = crate::frame::Ticks::new(
                        crate::Axis {
                            low: axis.low,
                            high: axis.high,
                        },
                        4,
                        false,
                    );
                    // Labels with a shared power-of-ten factor keep the automatic rule.
                    if ticks.factor.is_none() {
                        axis.ticks =
                            TickSpec::Fixed(ticks.values.into_iter().zip(ticks.labels).collect());
                    }
                }
                // The last tick label of the last panel of a row is centered on the right end of
                // its axis; room for half of it keeps the label inside the figure.
                if offset + 1 == chunk.len()
                    && let TickSpec::Fixed(ticks) = &drawn.panel.x.ticks
                {
                    let text = legend_text(style, figure);
                    let widest = ticks
                        .iter()
                        .map(|(_, label)| text_width(&tick_markup(label), text.axes))
                        .fold(0.0, f64::max);
                    drawn.panel.right_room = (widest / 2.0 + 2.0 - 14.0).max(0.0);
                }
                plotted += drawn.plotted;
                skipped += drawn.skipped;
                for key in drawn.keys {
                    if !keys.iter().any(|known| known.label == key.label) {
                        keys.push(key);
                    }
                }
                if guides.is_empty() {
                    guides = drawn.guides;
                }
                specs.push(drawn.panel);
            }
            panel_rows.push(PanelRow {
                height: 200.0,
                panels: specs,
                weights: Vec::new(),
                gap: if index == 0 { 0.0 } else { 6.0 },
                heading: String::new(),
            });
        }
        // The valid designs come first, as in the other figures, then the bad classes in layer order.
        keys.sort_by_key(|key| key.order);
        let mut legend: Vec<Key> = Vec::new();
        if !header.is_empty() {
            for line in crate::sso_frame::wrap(
                header,
                f64::from(figure.width) - 40.0,
                legend_text(style, figure).legend,
            ) {
                legend.push(Key::Header { text: line });
                legend.push(Key::Break);
            }
        }
        legend.extend(keys.iter().map(|key| key.key.clone()));
        legend.extend(guides);
        let spec = FigureSpec {
            width: f64::from(figure.width),
            title: figure.title.clone(),
            legend,
            rows: panel_rows,
            notes: balanced_notes(
                &style.notes,
                f64::from(figure.width),
                &legend_text(style, figure),
            ),
            items: "samples",
            plotted,
            skipped,
            fixed_height: Some(f64::from(figure.height)),
            text: legend_text(style, figure),
            options: FrameOptions {
                legend_beside: false,
                legend_columns: None,
                ..FrameOptions::default()
            },
        };
        render_square_grid(&spec, true)
    }
}

/// Render a figure of square panels at its fixed height without empty bands between its parts.
///
/// The frame centers a square data area inside its row, so a row taller than its squares leaves
/// empty bands between the legend, the panels, and the count note. This function gives every row
/// the height of the largest square that fits the width of all panels. The frame keeps these rows
/// and centers the drawing in `spec.fixed_height`, or shrinks the squares when the drawing is
/// taller (see [`crate::sso_frame::render`]). The legend then stays directly above the panels.
/// With `lower`, a drawing lower than `spec.fixed_height` sets the figure height instead, so the
/// figure has no empty band above or below the drawing.
/// A row of several panels without weights of its own gets the cells of [`balanced_weights`], so
/// the gaps between its squares are equal also when only the first panel has tick labels. A
/// figure that has a panel that is not square renders as [`crate::sso_frame::render`] renders it.
pub(crate) fn render_square_grid(spec: &FigureSpec, lower: bool) -> Result<SvgPlot> {
    let Some(height) = spec.fixed_height else {
        return crate::sso_frame::render(spec);
    };
    if spec.rows.is_empty()
        || !spec
            .rows
            .iter()
            .all(|row| row.panels.iter().all(|p| p.square))
    {
        return crate::sso_frame::render(spec);
    }
    let text = crate::sso_frame::FrameText::of(spec.text);
    let mut natural = spec.clone();
    // The margins depend on the row height (the tick count), so the weights follow each height.
    let balanced: Vec<bool> = spec
        .rows
        .iter()
        .map(|row| row.panels.len() > 1 && row.weights.is_empty())
        .collect();
    let balance = |rows: &mut [crate::sso_frame::PanelRow]| {
        for (row, &balanced) in rows.iter_mut().zip(&balanced) {
            if balanced {
                row.weights = balanced_weights(row, spec.width, text);
            }
        }
    };
    // Two passes: the margins depend on the tick count, which depends on the row height.
    for _ in 0..2 {
        balance(&mut natural.rows);
        let side = natural
            .rows
            .iter()
            .flat_map(|row| {
                let weights: Vec<f64> = if row.weights.len() == row.panels.len() {
                    row.weights.clone()
                } else {
                    vec![1.0; row.panels.len()]
                };
                let total: f64 = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
                row.panels.iter().zip(weights).map(move |(panel, weight)| {
                    spec.width * weight / total
                        - crate::sso_frame::left_margin(panel, row.height, text)
                        - crate::sso_frame::right_margin(panel, row.height, text)
                })
            })
            .fold(f64::INFINITY, f64::min)
            .floor();
        for row in &mut natural.rows {
            row.height = side.max(60.0);
        }
    }
    balance(&mut natural.rows);
    natural.fixed_height = Some(if lower {
        height.min(crate::sso_frame::total_height(&natural))
    } else {
        height
    });
    crate::sso_frame::render(&natural)
}

/// Return the cell weights of a row of square panels: the left and right margin of each panel
/// plus one equal share of the remaining width.
///
/// Equal weights give equal cells. With shared axes, the first panel has tick labels and an axis
/// label, so its square has a smaller place than the inner squares, and the centered squares
/// leave a narrow gap after the first panel and a wide gap after the others. With these weights
/// every panel has the same place for its square: the squares have one side and equal gaps.
fn balanced_weights(
    row: &crate::sso_frame::PanelRow,
    width: f64,
    text: crate::sso_frame::FrameText,
) -> Vec<f64> {
    let margins: Vec<f64> = row
        .panels
        .iter()
        .map(|panel| {
            crate::sso_frame::left_margin(panel, row.height, text)
                + crate::sso_frame::right_margin(panel, row.height, text)
        })
        .collect();
    let share = ((width - margins.iter().sum::<f64>()) / margins.len() as f64).max(1.0);
    margins.iter().map(|margin| margin + share).collect()
}

/// One legend key of a drawn layer: its key without a count, its label, its row count, its row
/// count inside the solution box, and its place in the grid legend (0 valid, 1 infeasible, 2 + k
/// requirement k, then rejected).
struct LayerKey {
    key: Key,
    label: String,
    count: usize,
    inside: usize,
    order: usize,
}

impl LayerKey {
    /// Return the key with the row count after its label, as a single projection names it.
    fn counted(&self) -> Key {
        match &self.key {
            Key::Glyph {
                shape,
                paint,
                radius,
                ..
            } => Key::Glyph {
                text: format!(
                    "{} ({})",
                    self.label,
                    crate::sso_text::thousands(self.count as f64)
                ),
                shape: *shape,
                paint: *paint,
                radius: *radius,
            },
            other => other.clone(),
        }
    }
}

/// A drawn projection panel with its layer keys in layer order, its guide keys, its counts, and
/// its count of rows inside the solution box.
struct DrawnPanel {
    panel: Panel,
    keys: Vec<LayerKey>,
    guides: Vec<Key>,
    plotted: usize,
    skipped: usize,
    inside: usize,
}

/// Return a percent share that never rounds a partial share to 0 or 100 %: whole percents from 1
/// to 99 %; up to 0.5 %, one decimal rounded up; from 99.5 %, one decimal rounded down. Input:
/// counts with `part <= whole` and `whole > 0`.
fn share_text(part: usize, whole: usize) -> String {
    if part == whole {
        return "100 %".into();
    }
    if part == 0 {
        return "0 %".into();
    }
    let share = 100.0 * part as f64 / whole as f64;
    if share <= 0.5 {
        format!("{:.1} %", (share * 10.0).ceil() / 10.0)
    } else if share >= 99.5 {
        format!("{:.1} %", ((share * 10.0).floor() / 10.0).min(99.9))
    } else {
        format!("{share:.0} %")
    }
}

/// Return the notes of a figure `width` pixels wide with their line breaks chosen: each note keeps
/// the line count of a greedy wrap at the note width of the frame, but takes the narrowest width
/// with that count, so its lines have about one length and the last line is not a single word.
/// A one-letter word or "the" stays on the line of the word after it, and a no-break space (U+00A0)
/// of the caller keeps its two words on one line; the drawn note has a plain space there. A note
/// with its own line breaks keeps them.
fn balanced_notes(notes: &[String], width: f64, text: &crate::FigureText) -> Vec<String> {
    // The frame wraps notes at this width; see `sso_frame::render`.
    let limit = width - 16.0;
    notes
        .iter()
        .map(|note| {
            if note.contains('\n') {
                return note.replace('\u{a0}', " ");
            }
            let glued = note
                .split(' ')
                .map(|word| {
                    if word.chars().count() == 1 || word.eq_ignore_ascii_case("the") {
                        format!("{word}\u{a0}")
                    } else {
                        format!("{word} ")
                    }
                })
                .collect::<String>();
            let glued = glued.trim_end().replace("\u{a0} ", " ");
            let count = wrap(&glued, limit, text.legend).len();
            if count < 2 {
                return note.replace('\u{a0}', " ");
            }
            // The narrowest width with the same line count, to half a pixel.
            let (mut low, mut high) = (limit / count as f64, limit);
            while high - low > 0.5 {
                let middle = 0.5 * (low + high);
                if wrap(&glued, middle, text.legend).len() == count {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            wrap(&glued, high, text.legend)
                .join("\n")
                .replace('\u{a0}', " ")
        })
        .collect()
}

/// Return the figure text of a projection: the text of `figure`, with the legend size of the style
/// when it sets one; the legend rows keep their height of 1.5 entry sizes.
fn legend_text(style: &ProjectionStyle, figure: &FigureOptions) -> crate::FigureText {
    let mut text = figure.text();
    if let Some(points) = style.legend_options.font_size {
        text.legend = points * PIXELS_PER_POINT;
    }
    text
}

/// Check the style rules of [`projection_svg`].
fn validate_style(style: &ProjectionStyle) -> Result<()> {
    if style.requirement_colors.is_empty() {
        return Err(invalid(
            "requirement_colors must contain at least one color",
        ));
    }
    for label in style
        .requirement_labels
        .iter()
        .chain(
            [
                &style.valid_options,
                &style.bad_options,
                &style.infeasible_options,
            ]
            .into_iter()
            .filter_map(|o| o.label.as_ref()),
        )
        .chain(style.axes_labels.iter().flatten())
        .chain([
            &style.interval_label,
            &style.box_label,
            &style.outside_label,
        ])
        .chain(&style.notes)
        .chain(style.box_shares.iter())
    {
        crate::diagnostic::label_check(label)?;
    }
    for marker in [
        &style.valid_options,
        &style.bad_options,
        &style.infeasible_options,
    ] {
        if marker.size.is_some_and(|s| !(s.is_finite() && s > 0.0)) {
            return Err(invalid("marker size must be finite and positive"));
        }
        if marker.area.is_some_and(|s| !(s.is_finite() && s > 0.0)) {
            return Err(invalid("marker area must be finite and positive"));
        }
        if marker
            .edge_width
            .is_some_and(|w| !(w.is_finite() && w >= 0.0))
        {
            return Err(invalid("marker edge width must be finite and nonnegative"));
        }
        if marker.opacity.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
            return Err(invalid("marker opacity must lie in [0, 1]"));
        }
        if marker.edge_shade.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
            return Err(invalid("marker edge shade must lie in [0, 1]"));
        }
    }
    for line in [&style.interval_options, &style.box_options] {
        if line.width.is_some_and(|w| !(w.is_finite() && w > 0.0)) {
            return Err(invalid("line width must be finite and positive"));
        }
        if line.opacity.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
            return Err(invalid("line opacity must lie in [0, 1]"));
        }
        if let Some(dash) = &line.dash
            && !dash.is_empty()
            && (dash.iter().any(|v| !v.is_finite() || *v < 0.0) || dash.iter().sum::<f64>() <= 0.0)
        {
            return Err(invalid(
                "line dash must hold nonnegative finite lengths with a positive sum",
            ));
        }
    }
    if [
        style.axis_label_options.font_size,
        style.legend_options.font_size,
    ]
    .into_iter()
    .flatten()
    .any(|size| !(size.is_finite() && size > 0.0))
    {
        return Err(invalid("font sizes must be finite and positive"));
    }
    Ok(())
}

/// Draw the layers, guides, and box of one projection pair into a panel over `limits` with the axis
/// labels `labels`. Errors: the data errors of [`projection_svg`].
fn projection_panel(
    data: &ProjectionData<'_>,
    style: &ProjectionStyle,
    labels: [&String; 2],
    limits: [(f64, f64); 2],
    figure: &FigureOptions,
) -> Result<DrawnPanel> {
    let [(x0, x1), (y0, y1)] = limits;
    let n = data.points.nrows();
    if data.points.ncols() != 2
        || data.is_good.len() != n
        || data.is_physically_feasible.len() != n
        || data.model_rejected.len() != n
        || data.violated_requirement.len() != n
    {
        return Err(invalid(
            "projection data needs two point columns and one label of each kind per row",
        ));
    }
    if n > figure.max_points {
        return Err(invalid("projection rows exceed max_points"));
    }
    let ordered = |low: [f64; 2], high: [f64; 2]| {
        low.iter()
            .zip(&high)
            .all(|(l, h)| l.is_finite() && h.is_finite() && l <= h)
    };
    if !ordered(data.design_lower, data.design_upper) || !ordered(data.box_lower, data.box_upper) {
        return Err(invalid("design and box bounds must be finite and ordered"));
    }
    // The density factor of the default marker areas. Its floor is the smallest DesignOptPy Auto
    // factor at which the shapes can still be read, so a dense projection keeps the shape cue of
    // each class; overlapping marks are then counted by the class shares of `box_shares`.
    let d = (400.0 / n.max(1) as f64).clamp(DENSITY_FLOOR, 1.0);
    let finite: Vec<bool> = (0..n)
        .map(|r| data.points[[r, 0]].is_finite() && data.points[[r, 1]].is_finite())
        .collect();
    let layer = |rows: Vec<usize>,
                 options: &MarkerOptions,
                 defaults: (MarkerShape, [u8; 3], bool, f64, f64, String)| {
        let (shape, color, open, area, width, label) = defaults;
        let shape = options.shape.unwrap_or(shape);
        Layer {
            rows,
            label: options.label.clone().unwrap_or(label),
            shape,
            color: options.color.unwrap_or(color),
            open: options.filled.map_or(open, |filled| !filled),
            faceless: options.filled == Some(false),
            outline: options.outline,
            radius: radius_of(
                options.area.unwrap_or(area * matplotlib_area_factor(shape))
                    * options.size.unwrap_or(1.0),
            ),
            // The legend key keeps the area without the density factor, as the fixed legend
            // marker area of DesignOptPy, so its shape stays readable in a dense projection.
            key_radius: radius_of(
                options
                    .area
                    .unwrap_or(area / d * matplotlib_area_factor(shape))
                    * options.size.unwrap_or(1.0),
            ),
            width: width * PIXELS_PER_POINT,
            edge_width: options.edge_width.map(|w| w * PIXELS_PER_POINT),
            edge_shade: options.edge_shade,
            opacity: options.opacity.unwrap_or(1.0),
        }
    };
    let select =
        |test: &dyn Fn(usize) -> bool| -> Vec<usize> { (0..n).filter(|&r| test(r)).collect() };
    // Layers in the reference order: infeasible, requirements, rejected, valid. The second entry
    // is the place of the layer in a grid legend.
    let mut layers: Vec<(Layer, usize)> = Vec::new();
    layers.push((
        layer(
            select(&|r| !data.is_physically_feasible[r]),
            &style.infeasible_options,
            (
                MarkerShape::Circle,
                INFEASIBLE_RING_COLOR,
                true,
                // About 1.5 times the diameter of a requirement mark, so a ring leaves a gap
                // around the mark inside it.
                40.0 * d,
                0.5 + 0.4 * d,
                "physically infeasible".into(),
            ),
        ),
        1,
    ));
    let highest = (0..n)
        .filter(|&r| !data.model_rejected[r])
        .filter_map(|r| data.violated_requirement[r])
        .max();
    if let Some(highest) = highest {
        for k in 0..=highest {
            let shape = if style.requirement_shapes.is_empty() {
                REQUIREMENT_SHAPES[k % REQUIREMENT_SHAPES.len()]
            } else {
                style.requirement_shapes[k % style.requirement_shapes.len()]
            };
            let color = style.requirement_colors[k.min(style.requirement_colors.len() - 1)];
            let label = style
                .requirement_labels
                .get(k)
                .cloned()
                .unwrap_or_else(|| format!("violates requirement {}", k + 1));
            let cross = shape == MarkerShape::Cross;
            layers.push((
                layer(
                    select(&|r| !data.model_rejected[r] && data.violated_requirement[r] == Some(k)),
                    &style.bad_options,
                    (
                        shape,
                        color,
                        !cross,
                        if cross { 18.0 * d } else { 20.0 * d },
                        0.4 + 0.4 * d,
                        label,
                    ),
                ),
                2 + k,
            ));
        }
    }
    if data.model_rejected.iter().any(|&r| r) {
        layers.push((
            layer(
                select(&|r| data.model_rejected[r]),
                &style.bad_options,
                (
                    MarkerShape::Plus,
                    style.rejected_color,
                    false,
                    18.0 * d,
                    0.4 + 0.4 * d,
                    "model rejected".into(),
                ),
            ),
            usize::MAX,
        ));
    }
    layers.push((
        layer(
            select(&|r| {
                data.is_good[r] && data.is_physically_feasible[r] && !data.model_rejected[r]
            }),
            &style.valid_options,
            (
                MarkerShape::Dot,
                GOOD_COLOR,
                false,
                // The Matplotlib point marker draws half the diameter of a circle of the same
                // size; the dot glyph halves the radius itself.
                30.0 * d,
                0.0,
                if data.physical_feasibility_required {
                    "valid design".into()
                } else {
                    "good design".into()
                },
            ),
        ),
        0,
    ));
    // A thin edge in the dot color, as DesignOptPy draws its dots, so the dots of both
    // implementations have one size.
    if let Some((valid, _)) = layers.last_mut()
        && style.valid_options.edge_width.is_none()
        && style.valid_options.outline.is_none()
    {
        valid.edge_width = Some(0.5 * PIXELS_PER_POINT);
    }
    let mut panel = Panel::new(
        AxisSpec::linear(limits[0].0, limits[0].1, labels[0]),
        AxisSpec::linear(limits[1].0, limits[1].1, labels[1]),
    );
    panel.grid = false;
    panel.vertical_grid = style.grid;
    panel.square = style.legend_beside;
    panel.label_size = style
        .axis_label_options
        .font_size
        .map(|points| points * PIXELS_PER_POINT);
    panel.label_color = style.axis_label_options.color;
    if style.engineering_ticks {
        // About one tick per 70 horizontal or 45 vertical pixels of the data area, as the
        // automatic rule of the frame; the labels then take the prefixes of the X-Ray sliders.
        let mut x_count = ((f64::from(figure.width) - 100.0) / 70.0).clamp(2.0, 10.0) as usize;
        let mut y_count = ((f64::from(figure.height) - 200.0) / 45.0).clamp(3.0, 8.0) as usize;
        if panel.square {
            // Both axes of a square panel have one length, so they take one count, and equal
            // ranges get one tick step.
            x_count = x_count.min(y_count);
            y_count = x_count;
        }
        for (axis, count, lower, upper) in [
            (
                &mut panel.x,
                x_count,
                data.design_lower[0],
                data.design_upper[0],
            ),
            (
                &mut panel.y,
                y_count,
                data.design_lower[1],
                data.design_upper[1],
            ),
        ] {
            if lower.abs().max(upper.abs()) >= PREFIX_MAGNITUDE {
                let ticks = axis
                    .ticks(count)
                    .into_iter()
                    .map(|(value, _)| (value, engineering_number(value, 3)))
                    .collect();
                axis.ticks = TickSpec::Fixed(ticks);
            }
        }
    }
    let mut outside_drawn = false;
    if let Some(color) = style.outside_color {
        // Bands between the axis limits and the design space, below every mark.
        let (low, high) = (data.design_lower, data.design_upper);
        let outside = [
            ([x0, low[0]], [y0, y1]),
            ([high[0], x1], [y0, y1]),
            ([low[0], high[0]], [y0, low[1]]),
            ([low[0], high[0]], [high[1], y1]),
        ];
        for (x, y) in outside {
            if x[1] > x[0] && y[1] > y[0] {
                outside_drawn = true;
                panel.marks.push(Mark::Rect {
                    x,
                    y,
                    fill: Fill::plain(color, 1.0),
                });
            }
        }
        // The top and right edges outline the band as its legend key is outlined, as in
        // DesignOptPy.
        if outside_drawn {
            panel.edge = Some((OUTSIDE_EDGE, 1.0));
        }
    }
    let mut keys = Vec::new();
    let mut marks: Vec<Mark> = Vec::new();
    // The valid layer is the last layer.
    let valid_layer = layers.len() - 1;
    // In a box without failures, a failure mark that touches the outline from outside is drawn
    // again above the outline, so it keeps its whole shape and reads as outside. Such a box holds
    // only valid marks, so these marks cannot hide a failure inside it. "Touches" means within
    // OUTLINE_MARGIN of the axis span, about one marker radius.
    let inside_box = |point: [f64; 2]| {
        (0..2).all(|c| point[c] >= data.box_lower[c] && point[c] <= data.box_upper[c])
    };
    let margin = [OUTLINE_MARGIN * (x1 - x0), OUTLINE_MARGIN * (y1 - y0)];
    let near_box = |point: [f64; 2]| {
        (0..2).all(|c| {
            point[c] >= data.box_lower[c] - margin[c] && point[c] <= data.box_upper[c] + margin[c]
        }) && !inside_box(point)
    };
    let clean_box = layers[..valid_layer].iter().all(|(layer, _)| {
        !layer
            .rows
            .iter()
            .any(|&r| finite[r] && inside_box([data.points[[r, 0]], data.points[[r, 1]]]))
    });
    let mut outline_marks = Vec::new();
    for (layer_index, (layer, order)) in layers.iter().enumerate() {
        let points: Vec<[f64; 2]> = layer
            .rows
            .iter()
            .filter(|&&r| finite[r])
            .map(|&r| [data.points[[r, 0]], data.points[[r, 1]]])
            .collect();
        // The caller width, else the layer default width with a 0.6 pixel minimum.
        let outline_width = layer.edge_width.unwrap_or(layer.width.max(0.6));
        let paint = if layer.shape.is_stroke() {
            // A stroke shape (cross, plus) has no face area. Matplotlib draws its strokes in the
            // face color and ignores the edge color, so a caller face of `none` draws nothing; a
            // zero width also draws nothing. Otherwise the strokes take the layer color.
            GlyphPaint {
                fill: None,
                edge: Some((
                    layer.color,
                    if layer.faceless { 0.0 } else { outline_width },
                )),
                opacity: layer.opacity,
            }
        } else {
            // An open shape has an outline, and a filled shape has one only with a caller edge
            // width, in its own color. A caller outline switch replaces that rule.
            let edge = match layer.outline {
                Some(false) => None,
                Some(true) => Some(outline_width),
                None if layer.open => Some(outline_width),
                None => layer.edge_width,
            };
            let edge_color = layer
                .edge_shade
                .map_or(layer.color, |shade| darker_color(layer.color, shade));
            GlyphPaint {
                fill: (!layer.open).then_some(layer.color),
                edge: edge
                    .filter(|width| *width > 0.0)
                    .map(|width| (edge_color, width)),
                opacity: layer.opacity,
            }
        };
        // The legend rule: a layer without a label names nothing, so it gets no key. The valid
        // layer has a key also without rows, so the legend shows that the class is missing.
        if (!layer.rows.is_empty() || layer_index == valid_layer) && !layer.label.is_empty() {
            // The key outline is at least one pixel wide, so a thin outline stays visible. A zero
            // width stays zero: a mark that draws nothing has an empty key, and the text stays.
            keys.push(LayerKey {
                key: Key::Glyph {
                    text: layer.label.clone(),
                    shape: layer.shape,
                    paint: GlyphPaint {
                        edge: paint.edge.map(|(color, width)| {
                            (color, if width > 0.0 { width.max(1.0) } else { 0.0 })
                        }),
                        ..paint
                    },
                    radius: layer.key_radius,
                },
                label: layer.label.clone(),
                count: points.len(),
                inside: points.iter().filter(|&&p| inside_box(p)).count(),
                order: *order,
            });
        }
        if clean_box && layer_index != valid_layer {
            let near: Vec<[f64; 2]> = points.iter().copied().filter(|&p| near_box(p)).collect();
            if !near.is_empty() {
                outline_marks.push(Mark::Glyphs {
                    points: near,
                    shape: layer.shape,
                    radius: layer.radius,
                    paint,
                });
            }
        }
        marks.push(Mark::Glyphs {
            points,
            shape: layer.shape,
            radius: layer.radius,
            paint,
        });
    }
    // Drawing order inside one layer: the rings, then the valid dots, then the requirement and
    // rejection marks.
    let valid = marks.pop().expect("the valid layer exists");
    marks.insert(1, valid);
    // Marks drawn later cover marks drawn earlier. If each class were drawn in one piece, the
    // class drawn last would cover a crowded region and look more frequent than it is. Row i of a
    // class therefore goes to layer i mod `count`, as in DesignOptPy, so each class shows about in
    // proportion to its count. Each layer holds at least LAYER_SAMPLES marks on average.
    let total: usize = marks
        .iter()
        .map(|mark| match mark {
            Mark::Glyphs { points, .. } => points.len(),
            _ => 0,
        })
        .sum();
    let count = (total / LAYER_SAMPLES).clamp(1, DRAW_LAYERS);
    if count > 1 {
        let classes = std::mem::take(&mut marks);
        for layer in 0..count {
            for mark in &classes {
                if let Mark::Glyphs {
                    points,
                    shape,
                    radius,
                    paint,
                } = mark
                {
                    let part: Vec<[f64; 2]> =
                        points.iter().copied().skip(layer).step_by(count).collect();
                    if !part.is_empty() {
                        marks.push(Mark::Glyphs {
                            points: part,
                            shape: *shape,
                            radius: *radius,
                            paint: *paint,
                        });
                    }
                }
            }
        }
    }
    let mut guides = Vec::new();
    // The interval key comes last, after the box and the band.
    let mut guide_key = None;
    if style.plot_intervals {
        let line = &style.interval_options;
        let width = line.width.unwrap_or(1.2) * PIXELS_PER_POINT;
        let dash = line.dash.clone().unwrap_or_else(|| vec![3.7, 1.6]);
        let stroke = Stroke::solid(line.color.unwrap_or(GUIDE_COLOR), width)
            .dashed(&dash.iter().map(|v| v * width).collect::<Vec<_>>())
            .faded(line.opacity.unwrap_or(1.0));
        // The interval lines lie below the marks, as in DesignOptPy, so they never cut a mark.
        for x in [data.box_lower[0], data.box_upper[0]] {
            panel.marks.push(Mark::VLine {
                x,
                stroke: stroke.clone(),
            });
        }
        for y in [data.box_lower[1], data.box_upper[1]] {
            panel.marks.push(Mark::HLine {
                y,
                x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                stroke: stroke.clone(),
            });
        }
        // The legend rule of the layers: an empty label names nothing, so it gets no key.
        if !style.interval_label.is_empty() {
            guide_key = Some(Key::Line {
                casing: None,
                text: style.interval_label.clone(),
                stroke,
                glyph: None,
            });
        }
    }
    if style.plot_solution_box {
        let line = &style.box_options;
        let default_style = *line == LineOptions::default();
        let width = line.width.unwrap_or(if default_style { 1.8 } else { 2.0 }) * PIXELS_PER_POINT;
        let color = line.color.unwrap_or(if default_style {
            darker_color(BLUE, 0.7)
        } else {
            BLUE
        });
        let dash: Vec<f64> = line
            .dash
            .clone()
            .unwrap_or_default()
            .iter()
            .map(|v| v * width)
            .collect();
        let corners = vec![
            [data.box_lower[0], data.box_lower[1]],
            [data.box_upper[0], data.box_lower[1]],
            [data.box_upper[0], data.box_upper[1]],
            [data.box_lower[0], data.box_upper[1]],
        ];
        let outline_of = |width: f64| Fill {
            color: None,
            opacity: 0.0,
            hatch: None,
            hatch_color: color,
            edge: Some(
                Stroke::solid(color, width)
                    .dashed(&dash)
                    .faded(line.opacity.unwrap_or(1.0)),
            ),
        };
        let outline = outline_of(width);
        if style.box_shares.is_some() {
            // A dense projection: the marks overlap, the legend counts the classes inside the
            // box, and the full stroke above the marks shows where the box is.
            panel.marks.extend(marks);
            panel.marks.push(Mark::Raise);
            panel.marks.push(Mark::Polygon {
                points: corners,
                fill: outline.clone(),
            });
        } else {
            // The full stroke lies below the marks, so a mark on the outline keeps its shape. A
            // thin centerline above the marks keeps the outline continuous among the marks.
            panel.marks.push(Mark::Polygon {
                points: corners.clone(),
                fill: outline.clone(),
            });
            panel.marks.extend(marks);
            panel.marks.push(Mark::Raise);
            panel.marks.push(Mark::Polygon {
                points: corners,
                fill: outline_of(width.min(BOX_CENTERLINE * PIXELS_PER_POINT)),
            });
        }
        panel.marks.extend(outline_marks);
        // The legend rule of the layers: an empty label names nothing, so it gets no key.
        if !style.box_label.is_empty() {
            // A line key in the stroke of the outline, as DesignOptPy draws it.
            guides.push(Key::Line {
                casing: None,
                text: style.box_label.clone(),
                stroke: outline.edge.clone().expect("the outline has an edge"),
                glyph: None,
            });
        }
    } else {
        panel.marks.extend(marks);
    }
    if let Some(color) = style.outside_color
        && outside_drawn
        && !style.outside_label.is_empty()
    {
        guides.push(Key::Patch {
            text: style.outside_label.clone(),
            fill: Fill::plain(color, 1.0).edged(OUTSIDE_EDGE, 1.0),
        });
    }
    guides.extend(guide_key);
    let plotted = finite.iter().filter(|&&f| f).count();
    let inside = (0..n)
        .filter(|&r| finite[r] && inside_box([data.points[[r, 0]], data.points[[r, 1]]]))
        .count();
    Ok(DrawnPanel {
        panel,
        keys,
        guides,
        plotted,
        skipped: n - plotted,
        inside,
    })
}
