// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Styled two-coordinate projection of sampled designs with their requirement labels.
//!
//! Behavior: [`projection_svg`] draws the rows of one projection pair as independent layers, in
//! this order: physically infeasible rows (open rings), one layer per violated performance
//! requirement (a cross, then an open triangle, square, diamond, and downward triangle, repeated),
//! model-rejected rows (plus signs), and valid rows (green dots). A row can carry several marks.
//! Dashed guides extend the solution-box bounds across the plot, and the solution box is drawn on
//! top. [`ProjectionStyle`] sets every marker, color, label, line, text size, and switch. Every
//! size of the style is in typographic points (1/72 inch), as in Matplotlib; the figure draws 100
//! pixels per inch, so one point is 100/72 pixels.
//!
//! Theory: the layers are separate diagnostics, not the acceptance set of a requirement space.
//! Physical feasibility and performance are labeled independently, so a physically infeasible row
//! that also violates a requirement shows both marks. A rejected row has an unavailable model
//! response (a positive-infinity deficit); rejection is not a finite requirement violation, so it
//! draws no requirement mark. Markers shrink above 400 rows (density factor
//! `d = max(0.3, min(1, 400 / n))`), so a dense projection stays readable.

use crate::frame::GlyphPaint;
use crate::sso_frame::{AxisSpec, FigureSpec, Fill, Key, Mark, Panel, PanelRow, Pos, Stroke};
use crate::style::{
    BAD_COLOR, BLUE, GOOD_COLOR, GUIDE_COLOR, MarkerShape, NEUTRAL_COLOR, darker_color,
};
use crate::{PlotOptions, Result, SvgPlot, invalid};
use ndarray::ArrayView2;

/// Overrides of one marker layer; `None` keeps the layer default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MarkerOptions {
    /// Marker color.
    pub color: Option<[u8; 3]>,
    /// Marker shape.
    pub shape: Option<MarkerShape>,
    /// `Some(false)` draws an open shape (white inside), `Some(true)` a filled one. A stroke shape
    /// (plus, cross) has no face area, and Matplotlib draws its strokes in the face color only:
    /// with `Some(false)` (the Matplotlib `facecolors="none"`) it draws nothing, in the plot and in
    /// the legend key, whatever the other fields hold. Otherwise it draws its strokes in the layer
    /// color. The legend text and the row counts stay.
    pub filled: Option<bool>,
    /// Outline of a fillable shape. `Some(false)` draws no outline, for any `edge_width`, as the
    /// Matplotlib `edgecolors="none"`; an open shape then draws nothing. `Some(true)` draws an
    /// outline in the layer color, of `edge_width` or the layer default width, also around a
    /// filled shape, as Matplotlib draws an edge in the face color. `None` keeps the layer rule: an
    /// open shape has an outline, and a filled shape has one only with `edge_width`. Stroke shapes
    /// ignore it, because their strokes are the mark.
    pub outline: Option<bool>,
    /// Area factor relative to the layer area (the default area or `area`), finite and positive.
    pub size: Option<f64>,
    /// Marker area in square points, the Matplotlib scatter size `s`, finite and positive. It
    /// replaces the density-scaled default area of the layer, so it does not shrink above 400
    /// rows. A mark of area `s` has the area of a circle of diameter `sqrt(s)` points.
    pub area: Option<f64>,
    /// Outline width in points, the Matplotlib scatter `linewidths`, finite and nonnegative. It
    /// replaces the layer width without the 0.6 pixel minimum of the default outline, and it is
    /// the stroke width of a plus or cross. A filled shape then draws an outline of this width in
    /// its own color, as Matplotlib draws the edge color `"face"`, unless `outline` is
    /// `Some(false)`; zero draws no outline. An open shape or a stroke shape (plus, cross) of zero
    /// width draws nothing, in the plot and in the legend key, as Matplotlib draws a mark without
    /// face color and line width. The legend text and the row counts stay.
    pub edge_width: Option<f64>,
    /// Opacity of the marks and of their legend key, the Matplotlib `alpha`, in `[0, 1]`.
    pub opacity: Option<f64>,
    /// Legend label of the layer. `None` keeps the default label of the layer; `Some("")` draws
    /// the marks without a legend entry (the legend rule of DesignOptPy `legend_valid`).
    pub label: Option<String>,
}

/// Overrides of one line style; `None` keeps the line default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineOptions {
    /// Line color.
    pub color: Option<[u8; 3]>,
    /// Line width in points, the Matplotlib `linewidth`, finite and positive. The figure draws
    /// `width * 100/72` pixels.
    pub width: Option<f64>,
    /// Dash and gap lengths in multiples of the width; `Some(vec![])` is solid.
    pub dash: Option<Vec<f64>>,
    /// Opacity of the lines and of their legend key, the Matplotlib `alpha`, in `[0, 1]`.
    pub opacity: Option<f64>,
}

/// Text overrides of the axis labels; `None` keeps the default of the figure text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextOptions {
    /// Font size in points, the Matplotlib `fontsize`, finite and positive. The figure draws
    /// `font_size * 100/72` pixels. `None` keeps the axis-label size of the frame, 15/16 of
    /// [`PlotOptions::label_font_size`] (15 pixels by default).
    pub font_size: Option<f64>,
    /// Text color. `None` keeps the figure text color.
    pub color: Option<[u8; 3]>,
}

/// Text overrides of the legend entries; `None` keeps the default of the figure text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LegendOptions {
    /// Font size of the entry texts in points, the Matplotlib legend `fontsize`, finite and
    /// positive. The figure draws `font_size * 100/72` pixels in place of
    /// [`PlotOptions::legend_font_size`], and a legend row is 1.5 times that size high. The entry
    /// handles keep their size. `None` keeps `PlotOptions::legend_font_size` (14 pixels by
    /// default).
    pub font_size: Option<f64>,
}

/// Appearance of a projection figure. The field names equal the DesignOptPy `plot_projection`
/// keywords, except `legend_options`, which is the X-Ray display option of the legend.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionStyle {
    /// Horizontal and vertical axis labels; `None` uses `PlotOptions::x_label` and `y_label`.
    pub axes_labels: Option<[String; 2]>,
    /// Color of each violated requirement (zero-based index); a later requirement takes the
    /// last color. At least one color. Default `[BAD_COLOR]`.
    pub requirement_colors: Vec<[u8; 3]>,
    /// Legend label of each violated requirement; a missing label reads "violates requirement
    /// {k}" with a one-based `k`, and an empty label draws the marks without a legend entry.
    /// Default empty.
    pub requirement_labels: Vec<String>,
    /// Color of model-rejected rows. Default `NEUTRAL_COLOR`.
    pub rejected_color: [u8; 3],
    /// Draw dashed guides at the solution-box bounds. Default true.
    pub plot_intervals: bool,
    /// Draw the solution box. Default true.
    pub plot_solution_box: bool,
    /// Overrides of the valid layer (green dots).
    pub valid_options: MarkerOptions,
    /// Overrides of every requirement layer and of the rejected layer: a color replaces every
    /// requirement color and the rejected color; a shape replaces the requirement shapes and the
    /// plus sign.
    pub bad_options: MarkerOptions,
    /// Overrides of the physically infeasible layer (open rings).
    pub infeasible_options: MarkerOptions,
    /// Overrides of the interval guides: dashed `#888888`, width 1.2 points.
    pub interval_options: LineOptions,
    /// Style of the solution box. All `None` draws `darker_color(BLUE, 0.7)` at width 1.8 points
    /// on a white under-stroke of width 3.6 points; any field set replaces that whole style (blue,
    /// width 2 points, solid, without the under-stroke, for the fields left `None`).
    pub box_options: LineOptions,
    /// Size and color of the two axis labels, the DesignOptPy `axis_label_options`.
    pub axis_label_options: TextOptions,
    /// Size of the legend entries.
    pub legend_options: LegendOptions,
}

impl Default for ProjectionStyle {
    /// The DesignOptPy `plot_projection` defaults.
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

/// Draw one projection pair as layered markers with interval guides and the solution box.
///
/// Inputs: `data`, the projected rows with their labels and the design-space and solution-box
/// bounds; `style`, the appearance (see [`ProjectionStyle`]); `options`, the title, the axis labels
/// when `style.axes_labels` is `None`, the size, explicit axis limits (default: the design-space
/// bounds), and the row limit `max_points`.
///
/// Output: the SVG with a legend above the axes that names each drawn layer with its count of
/// rows ("valid design (12)"), then "box intervals" and "solution box" when drawn; a layer with an
/// empty label gets no legend entry, and without entries no legend is drawn. The text sizes and
/// the interpreter of `options` apply (see [`PlotOptions`]). `plotted`
/// counts the rows with finite coordinates once, also when a row carries several marks;
/// `skipped` counts the rows with a nonfinite coordinate. A plus or cross layer whose caller face
/// is `none` (`filled: Some(false)`) draws no mark and an empty legend key; its text and count
/// stay. Line widths, marker sizes, and text sizes of the style are points, drawn at 100/72
/// pixels per point. The default guides are 1.2 points (1.67 pixels) wide, and the default box is
/// 1.8 points (2.5 pixels) on a white 3.6-point under-stroke. The text options replace the
/// axis-label size and the legend size of `options`; unset, the axis labels keep 15/16 of
/// `options.label_font_size` and the legend entries `options.legend_font_size` (15 and 14
/// pixels by default).
///
/// Errors (`InvalidInput`): per-row slices whose lengths differ from `points.nrows()`, points
/// without two columns, nonfinite or reversed design or box bounds, more rows than `max_points`,
/// `requirement_colors must contain at least one color`, a label that fails the label check, a
/// marker size or area that is not finite and positive, a marker edge width that is not finite and
/// nonnegative, an opacity outside `[0, 1]`, a line width that is not finite and positive, dash
/// entries that are not finite and nonnegative with a positive sum, and a text size that is not
/// finite and positive (`font sizes must be finite and positive`); the
/// `PlotOptions::validate` errors; an `options.x_scale` or `options.y_scale` that is not
/// linear ("this plot draws linear axes only: set x_scale and y_scale to linear"); and text sizes
/// whose margins leave no data area inside the figure width or make the figure taller than
/// 4294967295 pixels ("figure is too small for its text sizes: increase the width or reduce the
/// text sizes").
pub fn projection_svg(
    data: &ProjectionData<'_>,
    style: &ProjectionStyle,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    crate::frame::require_linear_scales(options)?;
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
    if n > options.max_points {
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
    let d = (400.0 / n.max(1) as f64).clamp(0.3, 1.0);
    let finite: Vec<bool> = (0..n)
        .map(|r| data.points[[r, 0]].is_finite() && data.points[[r, 1]].is_finite())
        .collect();
    let layer = |rows: Vec<usize>,
                 options: &MarkerOptions,
                 defaults: (MarkerShape, [u8; 3], bool, f64, f64, String)| {
        let (shape, color, open, area, width, label) = defaults;
        Layer {
            rows,
            label: options.label.clone().unwrap_or(label),
            shape: options.shape.unwrap_or(shape),
            color: options.color.unwrap_or(color),
            open: options.filled.map_or(open, |filled| !filled),
            faceless: options.filled == Some(false),
            outline: options.outline,
            radius: radius_of(options.area.unwrap_or(area) * options.size.unwrap_or(1.0)),
            width: width * PIXELS_PER_POINT,
            edge_width: options.edge_width.map(|w| w * PIXELS_PER_POINT),
            opacity: options.opacity.unwrap_or(1.0),
        }
    };
    let select =
        |test: &dyn Fn(usize) -> bool| -> Vec<usize> { (0..n).filter(|&r| test(r)).collect() };
    let mut layers = Vec::new();
    layers.push(layer(
        select(&|r| !data.is_physically_feasible[r]),
        &style.infeasible_options,
        (
            MarkerShape::Circle,
            darker_color(BAD_COLOR, 0.75),
            true,
            22.0 * d,
            0.5 + 0.4 * d,
            "physically infeasible".into(),
        ),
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
            layers.push(layer(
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
            ));
        }
    }
    if data.model_rejected.iter().any(|&r| r) {
        layers.push(layer(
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
        ));
    }
    layers.push(layer(
        select(&|r| data.is_good[r] && data.is_physically_feasible[r] && !data.model_rejected[r]),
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
    ));
    let (x_label, y_label) = match &style.axes_labels {
        Some([x, y]) => (x.clone(), y.clone()),
        None => (options.x_label.clone(), options.y_label.clone()),
    };
    let (x0, x1) = options
        .x_limits
        .unwrap_or((data.design_lower[0], data.design_upper[0]));
    let (y0, y1) = options
        .y_limits
        .unwrap_or((data.design_lower[1], data.design_upper[1]));
    let mut panel = Panel::new(
        AxisSpec::linear(x0, x1, &x_label),
        AxisSpec::linear(y0, y1, &y_label),
    );
    panel.grid = false;
    panel.label_size = style
        .axis_label_options
        .font_size
        .map(|points| points * PIXELS_PER_POINT);
    panel.label_color = style.axis_label_options.color;
    let mut legend = Vec::new();
    for layer in &layers {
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
            legend.push(Key::Glyph {
                text: format!("{} ({})", layer.label, points.len()),
                shape: layer.shape,
                paint: GlyphPaint {
                    edge: paint.edge.map(|(color, width)| {
                        (color, if width > 0.0 { width.max(1.0) } else { 0.0 })
                    }),
                    ..paint
                },
            });
        }
        panel.marks.push(Mark::Glyphs {
            points,
            shape: layer.shape,
            radius: layer.radius,
            paint,
        });
    }
    if style.plot_intervals {
        let line = &style.interval_options;
        let width = line.width.unwrap_or(1.2) * PIXELS_PER_POINT;
        let dash = line.dash.clone().unwrap_or_else(|| vec![3.7, 1.6]);
        let stroke = Stroke::solid(line.color.unwrap_or(GUIDE_COLOR), width)
            .dashed(&dash.iter().map(|v| v * width).collect::<Vec<_>>())
            .faded(line.opacity.unwrap_or(1.0));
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
        legend.push(Key::Line {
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
        panel.marks.push(Mark::Polygon {
            points: corners,
            fill: Fill {
                color: None,
                opacity: 0.0,
                hatch: None,
                hatch_color: color,
                edge: Some(stroke.clone()),
            },
        });
        legend.push(Key::Line {
            text: "solution box".into(),
            stroke,
            glyph: None,
        });
    }
    let plotted = finite.iter().filter(|&&f| f).count();
    // A legend size of the style replaces the legend size of the options; the legend rows keep
    // their height of 1.5 entry sizes.
    let mut text = options.text();
    if let Some(points) = style.legend_options.font_size {
        text.legend = points * PIXELS_PER_POINT;
    }
    let figure = FigureSpec {
        width: f64::from(options.width),
        title: options.title.clone(),
        legend,
        rows: vec![PanelRow::single(200.0, panel)],
        notes: Vec::new(),
        items: "rows",
        plotted,
        skipped: n - plotted,
        fixed_height: Some(f64::from(options.height)),
        text,
    };
    crate::sso_frame::render(&figure)
}
