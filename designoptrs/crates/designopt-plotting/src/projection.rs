// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Styled two-coordinate projection of sampled designs with their requirement labels.

use crate::frame::GlyphPaint;
use crate::sso_frame::{
    AxisSpec, FigureSpec, Fill, Key, Mark, Panel, PanelRow, Pos, Stroke, TickSpec,
};
use crate::style::{
    BAD_COLOR, BLUE, GOOD_COLOR, GUIDE_COLOR, MarkerShape, NEUTRAL_COLOR, darker_color,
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
    /// `Some(false)` draws an open shape (white inside), `Some(true)` a filled one. A stroke shape
    /// (plus, cross) has no face area: with `Some(false)` it draws nothing, in the plot and in the
    /// legend key, whatever the other fields hold; otherwise it draws its strokes in the layer
    /// color. The legend text and the row counts stay.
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
    /// [`FigureOptions::legend_font_size`], and a legend row is 1.5 times that size high. The entry
    /// handles keep their size. `None` keeps `FigureOptions::legend_font_size` (14 pixels by
    /// default).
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

/// Pixels per typographic point at 100 pixels per inch.
const PIXELS_PER_POINT: f64 = 100.0 / 72.0;

/// One drawn layer: rows, label, shape, color, open flag, whether the caller removed the face
/// (`MarkerOptions::filled` is `Some(false)`), the caller outline switch, radius, default edge
/// width, the caller edge width (both in pixels), and opacity.
struct Layer {
    rows: Vec<usize>,
    label: String,
    shape: MarkerShape,
    color: [u8; 3],
    open: bool,
    faceless: bool,
    outline: Option<bool>,
    radius: f64,
    width: f64,
    edge_width: Option<f64>,
    opacity: f64,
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
/// triangle, repeated), model-rejected rows (plus signs), and valid rows (green dots). The rings
/// are drawn first, then the valid dots, then the requirement and rejection marks, so a bad
/// sample is never hidden under a good one, for example inside the solution box. Dashed guides
/// extend the solution-box bounds across the plot, and the solution box is drawn on top. The
/// layers are separate diagnostics, not the acceptance set of a requirement space. Physical
/// feasibility and performance are labeled independently, so a physically infeasible row that
/// also violates a requirement shows both marks. A rejected row has an unavailable model response
/// (a positive-infinity deficit), which is not a finite requirement violation, so it draws no
/// requirement mark. Default markers shrink above 400 rows (density factor
/// `max(0.15, min(1, 400 / n))`), so a dense projection stays readable. Default markers have the
/// size of the DesignOptPy marks, and the dashed guides have a white under-stroke.
/// [`ProjectionData::grid_svg`] draws several pairs below one legend.
///
/// `figure` gives the title, the size, the text sizes, the text interpreter, and the row limit
/// `max_points`. `axes` gives the axis labels when `style.axes_labels` is `None` and the axis
/// limits (default: the design-space bounds). The legend above the axes names each drawn layer
/// with its row count, in the layer order infeasible, requirements, rejected, valid, such as
/// "valid design (12)", then "box intervals" and "solution box" when drawn. Without entries, no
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
    let drawn = projection_panel(data, style, [&x_label, &y_label], limits, figure.max_points)?;
    let mut legend: Vec<Key> = drawn.keys.iter().map(|key| key.counted()).collect();
    legend.extend(drawn.guides.iter().cloned());
    let spec = FigureSpec {
        width: f64::from(figure.width),
        title: figure.title.clone(),
        legend,
        rows: vec![PanelRow::single(200.0, drawn.panel)],
        notes: Vec::new(),
        items: "rows",
        plotted: drawn.plotted,
        skipped: drawn.skipped,
        fixed_height: Some(f64::from(figure.height)),
        text: legend_text(style, figure),
    };
    crate::sso_frame::render(&spec)
}

impl ProjectionData<'_> {
    /// Draw several projection pairs as one figure: rows of `columns` square panels below one
    /// legend and one header note, with one count note.
    ///
    /// Each panel is drawn as [`projection_svg`] draws it over the design-space bounds of its
    /// pair, in a square data area, so two variables with equal ranges get one screen scale. The
    /// legend above the grid names every layer that any panel draws, without row counts (they
    /// differ between panels), in the order valid, physically infeasible, requirements, rejected,
    /// then "box intervals" and "solution box", as the DesignOptPy selective projection names
    /// them. `header` comes first, one legend line per line of it, such as "1000 samples per panel;
    /// other variables sampled inside the solution box"; an empty header draws none. A last row
    /// with fewer panels than `columns` spreads its panels over the figure width.
    ///
    /// Inputs: `panels`, one to 64 pairs; `labels`, one pair of axis labels per panel; `columns`,
    /// in `1..=panels.len()`; `style`, the style of every panel (its `axes_labels` must be `None`,
    /// because `labels` names the axes); `figure`, whose `width` and `height` are the size of the
    /// whole figure. Output: the figure; `plotted` counts the rows with finite coordinates of all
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
                let mut drawn =
                    projection_panel(data, style, [x_label, y_label], limits, figure.max_points)?;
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
            notes: Vec::new(),
            items: "samples",
            plotted,
            skipped,
            fixed_height: Some(f64::from(figure.height)),
            text: legend_text(style, figure),
        };
        render_square_grid(&spec)
    }
}

/// Render a figure of square panels at its fixed height without empty bands between its parts.
///
/// The frame centers a square data area inside its row, so a row taller than its squares leaves
/// empty bands between the legend, the panels, and the count note. This function gives every row
/// the height of the largest square that fits all panels, renders the figure at that natural
/// height, and centers the drawing vertically in `spec.fixed_height`. The legend then stays
/// directly above the panels. When that drawing is taller than the fixed height, the squares
/// shrink until it fits, and each square stays centered in its cell. A row of several panels
/// without weights of its own gets the cells of [`balanced_weights`], so the gaps between its
/// squares are equal also when only the first panel has tick labels. A figure whose squares
/// cannot fit, or that has a panel that is not square, renders as [`crate::sso_frame::render`]
/// renders it.
pub(crate) fn render_square_grid(spec: &FigureSpec) -> Result<SvgPlot> {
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
    natural.fixed_height = None;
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
    let mut plot = crate::sso_frame::render(&natural)?;
    let mut drawn = svg_height(&plot.svg);
    // A drawing taller than the fixed height takes the excess from its rows, at most twice:
    // the margins can change with the row height.
    for _ in 0..2 {
        let Some(excess) = drawn
            .map(|drawn| drawn - height)
            .filter(|&excess| excess > 0.0)
        else {
            break;
        };
        let rows = natural.rows.len() as f64;
        let side = natural.rows[0].height - (excess / rows).ceil();
        if side < 60.0 {
            break;
        }
        for row in &mut natural.rows {
            row.height = side;
        }
        balance(&mut natural.rows);
        plot = crate::sso_frame::render(&natural)?;
        drawn = svg_height(&plot.svg);
    }
    match drawn
        .filter(|&drawn| drawn <= height)
        .and_then(|drawn| padded(&plot.svg, drawn, height))
    {
        Some(svg) => Ok(SvgPlot { svg, ..plot }),
        None => crate::sso_frame::render(spec),
    }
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

/// Return the height attribute of the root element of an SVG document of the frame.
fn svg_height(svg: &str) -> Option<f64> {
    let start = svg.find(" height=\"")? + 9;
    let end = start + svg[start..].find('"')?;
    svg[start..end].parse().ok()
}

/// Return an SVG document of the frame with the height `height` and its drawing (all elements
/// after the background) moved down by half the added height; `None` for a document in another
/// form.
fn padded(svg: &str, drawn: f64, height: f64) -> Option<String> {
    let width_start = svg.find(" width=\"")? + 8;
    let width = &svg[width_start..width_start + svg[width_start..].find('"')?];
    let old = format!(" height=\"{drawn}\" viewBox=\"0 0 {width} {drawn}\"");
    if !svg.contains(&old) {
        return None;
    }
    let new = format!(" height=\"{height}\" viewBox=\"0 0 {width} {height}\"");
    let mut result = svg.replacen(&old, &new, 1);
    let start = result.find("<rect width=\"100%\" height=\"100%\"")?;
    let at = start + result[start..].find("/>")? + 2;
    let close = result.rfind("</svg>")?;
    result.insert_str(close, "</g>");
    result.insert_str(
        at,
        &format!(
            "<g transform=\"translate(0 {:.2})\">",
            0.5 * (height - drawn)
        ),
    );
    Some(result)
}

/// One legend key of a drawn layer: its key without a count, its label, its row count, and its
/// place in the grid legend (0 valid, 1 infeasible, 2 + k requirement k, then rejected).
struct LayerKey {
    key: Key,
    label: String,
    count: usize,
    order: usize,
}

impl LayerKey {
    /// Return the key with the row count after its label, as a single projection names it.
    fn counted(&self) -> Key {
        match &self.key {
            Key::Glyph { shape, paint, .. } => Key::Glyph {
                text: format!("{} ({})", self.label, self.count),
                shape: *shape,
                paint: *paint,
            },
            other => other.clone(),
        }
    }
}

/// A drawn projection panel with its layer keys in layer order, its guide keys, and its counts.
struct DrawnPanel {
    panel: Panel,
    keys: Vec<LayerKey>,
    guides: Vec<Key>,
    plotted: usize,
    skipped: usize,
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
    max_points: usize,
) -> Result<DrawnPanel> {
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
    if n > max_points {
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
    let d = (400.0 / n.max(1) as f64).clamp(0.15, 1.0);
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
            width: width * PIXELS_PER_POINT,
            edge_width: options.edge_width.map(|w| w * PIXELS_PER_POINT),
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
                darker_color(BAD_COLOR, 0.75),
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
            let shape = REQUIREMENT_SHAPES[k % REQUIREMENT_SHAPES.len()];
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
    panel.label_size = style
        .axis_label_options
        .font_size
        .map(|points| points * PIXELS_PER_POINT);
    panel.label_color = style.axis_label_options.color;
    let mut keys = Vec::new();
    let mut marks: Vec<Mark> = Vec::new();
    for (layer, order) in &layers {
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
            GlyphPaint {
                fill: (!layer.open).then_some(layer.color),
                edge: edge
                    .filter(|width| *width > 0.0)
                    .map(|width| (layer.color, width)),
                opacity: layer.opacity,
            }
        };
        // The legend rule: a layer without a label names nothing, so it gets no key.
        if !layer.rows.is_empty() && !layer.label.is_empty() {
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
                },
                label: layer.label.clone(),
                count: points.len(),
                order: *order,
            });
        }
        marks.push(Mark::Glyphs {
            points,
            shape: layer.shape,
            radius: layer.radius,
            paint,
        });
    }
    // Drawing order: the rings, then the valid dots, then the requirement and rejection marks,
    // so a bad sample is never hidden under a good one.
    let valid = marks.pop().expect("the valid layer exists");
    marks.insert(1, valid);
    panel.marks.extend(marks);
    let mut guides = Vec::new();
    if style.plot_intervals {
        let line = &style.interval_options;
        let width = line.width.unwrap_or(1.2) * PIXELS_PER_POINT;
        let dash = line.dash.clone().unwrap_or_else(|| vec![3.7, 1.6]);
        let stroke = Stroke::solid(line.color.unwrap_or(GUIDE_COLOR), width)
            .dashed(&dash.iter().map(|v| v * width).collect::<Vec<_>>())
            .faded(line.opacity.unwrap_or(1.0));
        // A narrow white under-stroke of the same dashes keeps the grey dashes apart from dense
        // grey or red marks.
        let backing = Stroke::exact([0xFF; 3], width + 1.6).dashed(&stroke.dash);
        for line in [backing, stroke.clone()] {
            for x in [data.box_lower[0], data.box_upper[0]] {
                panel.marks.push(Mark::VLine {
                    x,
                    stroke: line.clone(),
                });
            }
            for y in [data.box_lower[1], data.box_upper[1]] {
                panel.marks.push(Mark::HLine {
                    y,
                    x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                    stroke: line.clone(),
                });
            }
        }
        guides.push(Key::Line {
            text: "box intervals".into(),
            stroke,
            glyph: None,
        });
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
        if default_style {
            // A white under-stroke keeps the box apart from dense samples.
            panel.marks.push(Mark::Polygon {
                points: corners.clone(),
                fill: Fill {
                    color: None,
                    opacity: 0.0,
                    hatch: None,
                    hatch_color: color,
                    edge: Some(Stroke::exact([0xFF; 3], 3.6 * PIXELS_PER_POINT)),
                },
            });
        }
        let stroke = Stroke::solid(color, width)
            .dashed(&dash)
            .faded(line.opacity.unwrap_or(1.0));
        let outline = Fill {
            color: None,
            opacity: 0.0,
            hatch: None,
            hatch_color: color,
            edge: Some(stroke),
        };
        panel.marks.push(Mark::Polygon {
            points: corners,
            fill: outline.clone(),
        });
        // A rectangle key, as the box is drawn.
        guides.push(Key::Patch {
            text: "solution box".into(),
            fill: outline,
        });
    }
    let plotted = finite.iter().filter(|&&f| f).count();
    Ok(DrawnPanel {
        panel,
        keys,
        guides,
        plotted,
        skipped: n - plotted,
    })
}
