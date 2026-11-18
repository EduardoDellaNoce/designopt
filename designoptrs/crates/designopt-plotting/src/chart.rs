//! Generic scatter, interval, history, and sampled-grid plots.

use crate::frame::{ColorMap, Colorbar, Handle, LegendEntry, Shape, marker_svg, scatter_marker};
use crate::style::{
    BACKGROUND, BAD_COLOR, BLUE, GOOD_COLOR, MUTED_TEXT, NEUTRAL_COLOR, PHASE_COLOR, hex,
    sequential_color,
};
use crate::{Axis, Canvas, Decor, PlotOptions, Result, SvgPlot, escape, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// A finite closed rectangle overlaid on a scatter plot, without asserting that its samples are good.
#[derive(Clone, Debug)]
pub struct BoxOverlay {
    /// Finite horizontal and vertical lower bounds.
    pub lower: [f64; 2],
    /// Finite upper bounds, each greater than or equal to its lower bound.
    pub upper: [f64; 2],
    /// Red, green, and blue stroke components. The interior remains transparent.
    pub color: [u8; 3],
}

/// Draw two-column sample rows using one explicit RGB color per row.
/// Nonfinite samples are omitted and counted. Colors retain caller-defined category meanings.
/// Rows colored with [`crate::style::BAD_COLOR`] are drawn as crosses; all other rows as circles.
pub fn scatter_svg_colored(
    points: ArrayView2<'_, f64>,
    colors: &[[u8; 3]],
    options: &PlotOptions,
) -> Result<SvgPlot> {
    scatter_svg_colored_with_boxes(points, colors, &[], options)
}

/// Draw colored two-column samples and closed rectangle overlays with shared linear axes.
/// Colors match the input row count. Overlay bounds must be finite and ordered.
/// Automatic axes include finite samples and overlays, with 4 % margins. Explicit limits clip the data group.
/// Rows colored with [`crate::style::BAD_COLOR`] are drawn as crosses, so the bad category also
/// survives grayscale printing. Dense samples use smaller, translucent markers.
/// Up to 200 samples are drawn above the rectangles, so samples on an edge stay whole; denser
/// samples are drawn below them. Rectangle outlines have a white halo.
/// Returned counts describe samples only. Overlays do not alter sample labels or counts.
pub fn scatter_svg_colored_with_boxes(
    points: ArrayView2<'_, f64>,
    colors: &[[u8; 3]],
    boxes: &[BoxOverlay],
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if points.ncols() != 2
        || points.nrows() > options.max_points
        || colors.len() != points.nrows()
        || boxes.len() > options.max_points
    {
        return Err(invalid(
            "colored scatter requires two columns, one color per row, and bounded item counts",
        ));
    }
    for bounds in boxes {
        if bounds
            .lower
            .iter()
            .chain(&bounds.upper)
            .any(|v| !v.is_finite())
            || (0..2).any(|i| bounds.lower[i] > bounds.upper[i])
        {
            return Err(invalid("scatter overlays require finite ordered bounds"));
        }
    }
    let finite: Vec<_> = points
        .rows()
        .into_iter()
        .enumerate()
        .filter(|(_, row)| row.iter().all(|v| v.is_finite()))
        .map(|(i, row)| (i, row[0], row[1]))
        .collect();
    let x = Axis::from_values(
        finite
            .iter()
            .map(|v| v.1)
            .chain(boxes.iter().flat_map(|b| [b.lower[0], b.upper[0]])),
        options.x_limits,
    );
    let y = Axis::from_values(
        finite
            .iter()
            .map(|v| v.2)
            .chain(boxes.iter().flat_map(|b| [b.lower[1], b.upper[1]])),
        options.y_limits,
    );
    // Rectangles in one physical unit on both axes keep their shape.
    let decor = Decor {
        items: "samples",
        equal_aspect: crate::frame::shared_unit(options),
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(finite.len());
    let mut samples = String::new();
    for &(index, x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        let color = colors[index];
        // The bad (red) category keeps a second cue, a cross, so it survives grayscale.
        let shape = if color == BAD_COLOR {
            Shape::Cross
        } else {
            Shape::Circle
        };
        marker_svg(&mut samples, shape, px, py, radius, color, opacity);
    }
    // Up to 200 samples lie above the rectangles, so samples on an edge stay whole. Denser
    // samples lie below them, so the rectangles stay visible.
    let samples_on_top = finite.len() <= 200;
    if !samples_on_top {
        canvas.svg.push_str(&samples);
    }
    for bounds in boxes {
        let (left, bottom) = canvas.point(bounds.lower[0], bounds.lower[1]);
        let (right, top) = canvas.point(bounds.upper[0], bounds.upper[1]);
        if left == right && top == bottom {
            marker_svg(
                &mut canvas.svg,
                Shape::Diamond,
                left,
                top,
                4.5,
                bounds.color,
                1.0,
            );
        } else {
            let outline = format!("M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z");
            write!(
                canvas.svg,
                "<path d=\"{outline}\" fill=\"none\" stroke=\"{BACKGROUND}\" stroke-width=\"4.5\" stroke-opacity=\"0.8\"/><path d=\"{outline}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2.2\"/>",
                hex(bounds.color)
            )
            .unwrap();
        }
    }
    if samples_on_top {
        canvas.svg.push_str(&samples);
    }
    Ok(canvas.finish(finite.len(), points.nrows() - finite.len()))
}

/// Draw finite two-column sample rows as points, with optional Boolean labels.
/// `true` marks good, accepted, or feasible samples: green circles. `false` marks bad, rejected,
/// or infeasible samples: red crosses. Without labels, all samples are blue circles.
/// The legend above the axes gives the count of finite samples per label.
/// Reject mismatched dimensions and excessive input counts.
/// Omit and count rows with nonfinite coordinates. Samples do not imply a continuous region.
pub fn scatter_svg(
    points: ArrayView2<'_, f64>,
    labels: Option<&[bool]>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if points.ncols() != 2
        || points.nrows() > options.max_points
        || labels.is_some_and(|values| values.len() != points.nrows())
    {
        return Err(invalid(
            "scatter requires two columns, matching labels, and a bounded row count",
        ));
    }
    let finite: Vec<_> = points
        .rows()
        .into_iter()
        .enumerate()
        .filter(|(_, row)| row.iter().all(|v| v.is_finite()))
        .map(|(i, row)| (i, row[0], row[1]))
        .collect();
    let x = Axis::from_values(finite.iter().map(|v| v.1), options.x_limits);
    let y = Axis::from_values(finite.iter().map(|v| v.2), options.y_limits);
    // Coordinates in one physical unit keep the shape of the sampled region.
    let mut decor = Decor {
        items: "samples",
        equal_aspect: crate::frame::shared_unit(options),
        ..Decor::default()
    };
    if let Some(values) = labels {
        let accepted = finite.iter().filter(|point| values[point.0]).count();
        decor.legend = vec![
            LegendEntry {
                text: format!("good (true): {accepted}"),
                handle: Handle::Marker {
                    color: GOOD_COLOR,
                    shape: Shape::Circle,
                },
            },
            LegendEntry {
                text: format!("bad (false): {}", finite.len() - accepted),
                handle: Handle::Marker {
                    color: BAD_COLOR,
                    shape: Shape::Cross,
                },
            },
        ];
    }
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(finite.len());
    for &(index, x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        let (color, shape) = match labels {
            None => (BLUE, Shape::Circle),
            Some(values) if values[index] => (GOOD_COLOR, Shape::Circle),
            Some(_) => (BAD_COLOR, Shape::Cross),
        };
        marker_svg(&mut canvas.svg, shape, px, py, radius, color, opacity);
    }
    Ok(canvas.finish(finite.len(), points.nrows() - finite.len()))
}

/// Draw one unlabeled scatter panel of a matrix with a fixed left margin, so panels align.
/// Behaves as `scatter_svg` without labels otherwise.
pub(crate) fn scatter_panel(
    points: ArrayView2<'_, f64>,
    options: &PlotOptions,
    left_margin: f64,
) -> Result<SvgPlot> {
    options.validate()?;
    let finite: Vec<_> = points
        .rows()
        .into_iter()
        .filter(|row| row.iter().all(|v| v.is_finite()))
        .map(|row| (row[0], row[1]))
        .collect();
    let x = Axis::from_values(finite.iter().map(|v| v.0), options.x_limits);
    let y = Axis::from_values(finite.iter().map(|v| v.1), options.y_limits);
    let decor = Decor {
        left_margin: Some(left_margin),
        items: "samples",
        reserve_x_label: true,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(finite.len());
    for &(x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        marker_svg(
            &mut canvas.svg,
            Shape::Circle,
            px,
            py,
            radius,
            BLUE,
            opacity,
        );
    }
    Ok(canvas.finish(finite.len(), points.nrows() - finite.len()))
}

/// Ordering rule for finite explicit history coordinates, including records with missing objective values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistoryOrder {
    /// Require each finite coordinate to exceed the preceding finite coordinate. This is the default.
    #[default]
    StrictlyIncreasing,
    /// Allow equal adjacent finite coordinates, such as repeated evaluation counts or rounded elapsed times.
    Nondecreasing,
}

/// Draw history values against supplied iteration, evaluation-count, time, or other numerical coordinates.
/// `coordinates` and `values` must have matching lengths within `options.max_points`.
/// `order` checks the complete finite coordinate subsequence, including records with nonfinite values.
/// Nonfinite coordinates or values omit and count their record, and break the connecting line.
/// Automatic horizontal bounds retain all finite coordinates, including records with missing values.
/// Coordinates remain in their supplied units and spacing. No sorting, renumbering, or filling occurs.
/// Up to 40 finite records get a marker each; denser histories show a thinner line only.
/// Set `options.x_label` to identify the chosen coordinate. The plot does not certify solver convergence.
pub fn history_xy_svg(
    coordinates: &[f64],
    values: &[f64],
    order: HistoryOrder,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if coordinates.len() != values.len() || coordinates.len() > options.max_points {
        return Err(invalid(
            "explicit history requires matching bounded coordinate and value lengths",
        ));
    }
    let mut previous = None;
    for &coordinate in coordinates
        .iter()
        .filter(|coordinate| coordinate.is_finite())
    {
        if let Some(prior) = previous {
            let invalid_order = match order {
                HistoryOrder::StrictlyIncreasing => coordinate <= prior,
                HistoryOrder::Nondecreasing => coordinate < prior,
            };
            if invalid_order {
                return Err(invalid(
                    "finite history coordinates violate the selected ordering rule",
                ));
            }
        }
        previous = Some(coordinate);
    }
    let x = Axis::from_values(coordinates.iter().copied(), options.x_limits);
    let y = Axis::from_values(
        coordinates
            .iter()
            .zip(values)
            .filter(|(coordinate, _)| coordinate.is_finite())
            .map(|(_, &value)| value),
        options.y_limits,
    );
    let canvas = Canvas::new(
        options,
        x,
        y,
        &history_decor(coordinates.iter().copied(), values),
    )?;
    Ok(draw_history(canvas, coordinates.iter().copied(), values))
}

/// Draw a sampled scalar heatmap and a labeled numerical color key using the same finite extrema.
/// Cell values use `[y,x]` indexing between strictly increasing edges, as in `heatmap_svg`.
/// `scalar_label` identifies the scalar and its units. Missing cells are omitted and counted.
/// An all-missing field has no numerical color key. Constant finite fields use a padded display range.
pub fn heatmap_with_colorbar_svg(
    x_edges: &[f64],
    y_edges: &[f64],
    values: ArrayView2<'_, f64>,
    scalar_label: &str,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    crate::diagnostic::label_check(scalar_label)?;
    heatmap(x_edges, y_edges, values, &escape(scalar_label), options)
}

/// Draw values at equally spaced record indices, starting at zero.
/// Nonfinite values are omitted and break the connecting line. No gap is bridged.
/// Up to 40 finite records get a marker each; denser histories show a thinner line only.
/// This graph displays supplied history; it does not certify convergence or best-so-far monotonicity.
pub fn history_svg(values: &[f64], options: &PlotOptions) -> Result<SvgPlot> {
    options.validate()?;
    if values.len() > options.max_points {
        return Err(invalid("history exceeds its item limit"));
    }
    let x = Axis::from_values((0..values.len()).map(|i| i as f64), options.x_limits);
    let y = Axis::from_values(values.iter().copied(), options.y_limits);
    let indices = || (0..values.len()).map(|index| index as f64);
    let canvas = Canvas::new(options, x, y, &history_decor(indices(), values))?;
    Ok(draw_history(canvas, indices(), values))
}

/// Draw finite closed intervals, one per input index, as horizontal lines with endpoint marks.
/// Lower and upper arrays must have equal lengths. Finite reversed bounds are rejected.
/// Nonfinite endpoint pairs are omitted and counted. Fixed intervals remain visible as diamonds.
/// The vertical axis shows integer indices with half a row of space at both ends; every row is
/// labeled when rows are at least 15 pixels apart. A figure with few rows becomes shorter (at most
/// 40 pixels per row). A row without finite bounds shows the text "interval unavailable".
pub fn intervals_svg(lower: &[f64], upper: &[f64], options: &PlotOptions) -> Result<SvgPlot> {
    options.validate()?;
    if lower.len() != upper.len() || lower.len() > options.max_points {
        return Err(invalid("interval arrays require matching bounded lengths"));
    }
    for (&low, &high) in lower.iter().zip(upper) {
        if low.is_finite() && high.is_finite() && low > high {
            return Err(invalid("interval lower bound exceeds upper bound"));
        }
    }
    let valid: Vec<_> = lower
        .iter()
        .zip(upper)
        .enumerate()
        .filter(|&(_, (&low, &high))| low.is_finite() && high.is_finite())
        .map(|(i, (&low, &high))| (i, low, high))
        .collect();
    let x = Axis::from_values(valid.iter().flat_map(|v| [v.1, v.2]), options.x_limits);
    let x = if options.x_limits.is_none() {
        x.padded(0.04)
    } else {
        x
    };
    // Each interval owns one index row; half a row of space keeps the outer rows whole.
    let y = options.y_limits.map_or(
        Axis {
            low: -0.6,
            high: lower.len().max(1) as f64 - 0.4,
        },
        |(low, high)| Axis { low, high },
    );
    let fixed = valid.iter().filter(|v| v.1 == v.2).count();
    let mut legend = Vec::new();
    if fixed > 0 {
        legend.push(LegendEntry {
            text: format!("fixed value, zero width ({fixed})"),
            handle: Handle::Marker {
                color: BLUE,
                shape: Shape::Diamond,
            },
        });
    }
    let decor = Decor {
        legend,
        pad: false,
        integer_y: true,
        // A few rows need little height; at most 40 pixels per row.
        max_data_height: Some(40.0 * (y.high - y.low)),
        items: "intervals",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let row_height = canvas.height / (y.high - y.low);
    let (width, cap) = if valid.len() > 40 {
        (1.4, (row_height * 0.3).clamp(1.5, 5.0))
    } else {
        (2.2, (row_height * 0.3).clamp(2.0, 6.0))
    };
    let stroke = hex(BLUE);
    for &(index, low, high) in &valid {
        let (x1, y) = canvas.point(low, index as f64);
        let (x2, _) = canvas.point(high, index as f64);
        if low == high {
            // A fixed coordinate stays visible as a marker.
            marker_svg(&mut canvas.svg, Shape::Diamond, x1, y, 4.5, BLUE, 1.0);
        } else {
            write!(
                canvas.svg,
                "<path d=\"M{x1:.3},{y:.3}H{x2:.3}M{x1:.3},{:.3}v{:.3}M{x2:.3},{:.3}v{:.3}\" stroke=\"{stroke}\" stroke-width=\"{width}\" fill=\"none\"/>",
                y - cap,
                2.0 * cap,
                y - cap,
                2.0 * cap
            )
            .unwrap();
        }
    }
    // A row without finite bounds says so at its place, so the reader can find it.
    let middle = canvas.left + canvas.width / 2.0;
    for (index, (&low, &high)) in lower.iter().zip(upper).enumerate() {
        if !(low.is_finite() && high.is_finite()) {
            let (_, y) = canvas.point(x.low, index as f64);
            write!(
                canvas.svg,
                "<text x=\"{middle:.3}\" y=\"{:.3}\" text-anchor=\"middle\" font-size=\"12\" font-style=\"italic\" fill=\"{MUTED_TEXT}\">interval unavailable</text>",
                y + 4.0
            )
            .unwrap();
        }
    }
    Ok(canvas.finish(valid.len(), lower.len() - valid.len()))
}

/// Draw projected two-dimensional boxes, one lower/upper row pair per box.
/// Both matrices must have two columns and identical shapes. Ordered finite bounds are required.
/// Nonfinite boxes are omitted and counted. A fixed coordinate becomes a visible line or point.
/// Up to four boxes are blue. More boxes take their input row as color, from light (first row)
/// to dark (last row), with a key, so a sequence such as one box per iteration shows its order.
/// More than ten boxes use thinner outlines and a fainter fill, so overlaps stay readable.
pub fn boxes_svg(
    lower: ArrayView2<'_, f64>,
    upper: ArrayView2<'_, f64>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if lower.dim() != upper.dim() || lower.ncols() != 2 || lower.nrows() > options.max_points {
        return Err(invalid(
            "boxes require matching bounded two-column matrices",
        ));
    }
    let mut valid = Vec::new();
    for (row, (low, high)) in lower.rows().into_iter().zip(upper.rows()).enumerate() {
        if !low.iter().chain(high.iter()).all(|v| v.is_finite()) {
            continue;
        }
        if low[0] > high[0] || low[1] > high[1] {
            return Err(invalid("box lower bound exceeds upper bound"));
        }
        valid.push((row, low[0], low[1], high[0], high[1]));
    }
    let x = Axis::from_values(valid.iter().flat_map(|v| [v.1, v.3]), options.x_limits);
    let y = Axis::from_values(valid.iter().flat_map(|v| [v.2, v.4]), options.y_limits);
    // More than four boxes take their input order as color, light (first) to dark (last).
    let ordered = valid.len() > 4;
    let rows = Axis {
        low: 0.0,
        high: (lower.nrows().max(2) - 1) as f64,
    };
    let mut decor = Decor {
        items: "boxes",
        equal_aspect: crate::frame::shared_unit(options),
        ..Decor::default()
    };
    if ordered {
        decor.colorbar = Some(Colorbar {
            axis: rows,
            label: "box (input row)".into(),
            map: ColorMap::Order,
            integer: true,
        });
    }
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (width, fill_opacity) = if valid.len() > 10 {
        (1.2, 0.03)
    } else {
        (1.8, 0.1)
    };
    for &(row, x1, y1, x2, y2) in &valid {
        let color = if ordered {
            ColorMap::Order.color(rows.fraction(row as f64))
        } else {
            BLUE
        };
        let stroke = hex(color);
        let (left, bottom) = canvas.point(x1, y1);
        let (right, top) = canvas.point(x2, y2);
        if left == right && top == bottom {
            marker_svg(&mut canvas.svg, Shape::Diamond, left, top, 4.5, color, 1.0);
        } else if left == right || top == bottom {
            write!(
                canvas.svg,
                "<path d=\"M{left:.3},{bottom:.3}L{right:.3},{top:.3}\" stroke=\"{stroke}\" stroke-width=\"2\"/>"
            )
            .unwrap();
        } else {
            write!(
                canvas.svg,
                "<rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{stroke}\" fill-opacity=\"{fill_opacity}\" stroke=\"{stroke}\" stroke-width=\"{width}\"/>",
                right - left,
                bottom - top
            )
            .unwrap();
        }
    }
    Ok(canvas.finish(valid.len(), lower.nrows() - valid.len()))
}

/// Draw one colored rectangular cell per finite sampled scalar, with a color key "cell value".
/// `x_edges` and `y_edges` are finite, strictly increasing cell boundaries.
/// `values` has `y_edges.len()-1` rows and `x_edges.len()-1` columns.
/// Nonfinite cells get a grey hatch and are counted. Colors map the finite extrema to a light-to-dark
/// blue ramp. Use `heatmap_with_colorbar_svg` to name the scalar and its units.
/// Cells show supplied samples, with no interpolation or guarantee between samples.
pub fn heatmap_svg(
    x_edges: &[f64],
    y_edges: &[f64],
    values: ArrayView2<'_, f64>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    heatmap(x_edges, y_edges, values, "cell value", options)
}

/// Draw sampled cells with a color key named by the escaped `key_label`.
fn heatmap(
    x_edges: &[f64],
    y_edges: &[f64],
    values: ArrayView2<'_, f64>,
    key_label: &str,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if x_edges.len() < 2
        || y_edges.len() < 2
        || values.dim() != (y_edges.len() - 1, x_edges.len() - 1)
        || values.len() > options.max_points
    {
        return Err(invalid(
            "heatmap requires matching edge and cell dimensions within its limit",
        ));
    }
    for edges in [x_edges, y_edges] {
        if edges.iter().any(|v| !v.is_finite()) || edges.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "heatmap edges must be finite and strictly increasing",
            ));
        }
    }
    let x = Axis::from_values(x_edges.iter().copied(), options.x_limits);
    let y = Axis::from_values(y_edges.iter().copied(), options.y_limits);
    let z = Axis::from_values(values.iter().copied(), None);
    let finite = values.iter().filter(|v| v.is_finite()).count();
    let missing = values.len() - finite;
    // Cells in one physical unit on both axes keep their shape.
    let mut decor = Decor {
        pad: false,
        equal_aspect: crate::frame::shared_unit(options),
        items: "cells",
        ..Decor::default()
    };
    if finite > 0 {
        decor.colorbar = Some(Colorbar {
            axis: z,
            label: key_label.into(),
            map: ColorMap::Sequential,
            integer: false,
        });
    }
    if missing > 0 {
        decor.legend.push(LegendEntry {
            text: format!(
                "no finite value ({missing} {})",
                if missing == 1 { "cell" } else { "cells" }
            ),
            handle: Handle::Patch {
                fill: "url(#missing)".into(),
                opacity: 1.0,
                stroke: Some(PHASE_COLOR),
            },
        });
    }
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    // Missing cells get a grey hatch, so they read neither as low values nor as background.
    missing_pattern(&mut canvas.svg);
    for ((row, col), &value) in values.indexed_iter() {
        let (left, bottom) = canvas.point(x_edges[col], y_edges[row]);
        let (right, top) = canvas.point(x_edges[col + 1], y_edges[row + 1]);
        let (fill, seam) = if value.is_finite() {
            let fill = hex(sequential_color(z.fraction(value)));
            // A thin stroke in the cell color closes the hairline seams between cells.
            let seam = format!(" stroke=\"{fill}\" stroke-width=\"0.5\"");
            (fill, seam)
        } else {
            ("url(#missing)".to_string(), String::new())
        };
        write!(
            canvas.svg,
            "<rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{fill}\"{seam}><title>{value}</title></rect>",
            right - left,
            bottom - top
        )
        .unwrap();
    }
    Ok(canvas.finish(finite, missing))
}

/// Return the frame decorations of a history: a legend entry for unavailable values, if any.
/// A record with a finite coordinate and a nonfinite value is unavailable; it is marked with a
/// grey triangle on the horizontal axis, outside the data area, so the reader sees where the
/// line breaks and cannot read the marker as a value.
fn history_decor(coordinates: impl Iterator<Item = f64>, values: &[f64]) -> Decor {
    let unavailable = coordinates
        .zip(values)
        .filter(|(c, v)| c.is_finite() && !v.is_finite())
        .count();
    let mut decor = Decor {
        items: "records",
        ..Decor::default()
    };
    if unavailable > 0 {
        decor.legend.push(LegendEntry {
            text: format!("value unavailable ({unavailable})"),
            handle: Handle::Marker {
                color: NEUTRAL_COLOR,
                shape: Shape::Triangle,
            },
        });
    }
    decor
}

/// Define the grey hatch pattern `missing` of cells without a finite value.
pub(crate) fn missing_pattern(svg: &mut String) {
    write!(
        svg,
        "<defs><pattern id=\"missing\" width=\"6\" height=\"6\" patternUnits=\"userSpaceOnUse\" patternTransform=\"rotate(45)\"><rect width=\"6\" height=\"6\" fill=\"#f2f2f2\"/><path d=\"M0,0v6\" stroke=\"{}\" stroke-width=\"1.6\"/></pattern></defs>",
        hex(PHASE_COLOR)
    )
    .unwrap();
}

/// Draw one history line, with markers for sparse records, and close the canvas.
/// Nonfinite coordinates or values omit their record and break the line. A record with a finite
/// coordinate and a nonfinite value gets a grey triangle on the horizontal axis.
fn draw_history(
    mut canvas: Canvas,
    coordinates: impl Iterator<Item = f64>,
    values: &[f64],
) -> SvgPlot {
    let records: Vec<_> = coordinates.zip(values.iter().copied()).collect();
    let finite = records
        .iter()
        .filter(|(c, v)| c.is_finite() && v.is_finite())
        .count();
    // Dense histories drop the per-record markers and use a thinner line.
    let (line_width, markers) = if finite > 40 {
        (1.1, false)
    } else {
        (1.8, true)
    };
    let mut active = false;
    let mut path = String::new();
    let mut points = Vec::new();
    let mut unavailable = Vec::new();
    // A finite record between two breaks has no line segment; it always gets a marker.
    let mut run: Vec<(f64, f64)> = Vec::new();
    let mut isolated = Vec::new();
    for (coordinate, value) in records {
        if !coordinate.is_finite() || !value.is_finite() {
            if run.len() == 1 {
                isolated.push(run[0]);
            }
            run.clear();
            let px = canvas.point(coordinate, canvas.y.low).0;
            if coordinate.is_finite()
                && px >= canvas.left - 0.5
                && px <= canvas.left + canvas.width + 0.5
            {
                unavailable.push(px);
            }
            active = false;
            continue;
        }
        let (px, py) = canvas.point(coordinate, value);
        write!(path, "{}{px:.3},{py:.3} ", if active { "L" } else { "M" }).unwrap();
        points.push((px, py));
        run.push((px, py));
        active = true;
    }
    if run.len() == 1 {
        isolated.push(run[0]);
    }
    write!(
        canvas.svg,
        "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{line_width}\" stroke-linejoin=\"round\"/>",
        hex(BLUE)
    )
    .unwrap();
    if markers {
        for (px, py) in points {
            marker_svg(&mut canvas.svg, Shape::Circle, px, py, 3.6, BLUE, 1.0);
        }
    } else {
        for (px, py) in isolated {
            marker_svg(&mut canvas.svg, Shape::Circle, px, py, 2.4, BLUE, 1.0);
        }
    }
    // The markers sit on the axis, outside the clipped data group.
    if !unavailable.is_empty() {
        canvas.svg.push_str("</g>");
        let axis_y = canvas.top + canvas.height + 5.0;
        for px in unavailable {
            marker_svg(
                &mut canvas.svg,
                Shape::Triangle,
                px,
                axis_y,
                4.5,
                NEUTRAL_COLOR,
                1.0,
            );
        }
        canvas.svg.push_str("<g>");
    }
    canvas.finish(finite, values.len() - finite)
}
