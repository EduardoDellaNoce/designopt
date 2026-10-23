//! Generic scatter, interval, history, and sampled-grid plots.

use crate::{Axis, Canvas, PlotOptions, Result, SvgPlot, color, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// A finite closed rectangle overlaid on a scatter plot, without asserting sample feasibility.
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
pub fn scatter_svg_colored(
    points: ArrayView2<'_, f64>,
    colors: &[[u8; 3]],
    options: &PlotOptions,
) -> Result<SvgPlot> {
    scatter_svg_colored_with_boxes(points, colors, &[], options)
}

/// Draw colored two-column samples and closed rectangle overlays with shared linear axes.
/// Colors match the input row count. Overlay bounds must be finite and ordered.
/// Automatic axes include finite samples and overlays. Explicit limits clip the data group.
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
    let mut canvas = Canvas::new(options, x, y);
    for &(index, x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        let [r, g, b] = colors[index];
        write!(canvas.svg,"<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"#{r:02x}{g:02x}{b:02x}\" fill-opacity=\"0.8\"/>").unwrap();
    }
    for bounds in boxes {
        let (left, bottom) = canvas.point(bounds.lower[0], bounds.lower[1]);
        let (right, top) = canvas.point(bounds.upper[0], bounds.upper[1]);
        let [r, g, b] = bounds.color;
        if left == right && top == bottom {
            write!(
                canvas.svg,
                "<circle cx=\"{left:.3}\" cy=\"{top:.3}\" r=\"3\" fill=\"#{r:02x}{g:02x}{b:02x}\"/>"
            )
            .unwrap();
        } else {
            write!(canvas.svg,"<path d=\"M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z\" fill=\"none\" stroke=\"#{r:02x}{g:02x}{b:02x}\" stroke-width=\"2\"/>").unwrap();
        }
    }
    Ok(canvas.finish(finite.len(), points.nrows() - finite.len()))
}

/// Draw finite two-column sample rows as points, with optional Boolean feasibility labels.
/// `true` is green and `false` is orange. Reject mismatched dimensions and excessive input counts.
/// Omit and count rows with nonfinite coordinates. Samples do not imply continuous feasibility.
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
    let mut canvas = Canvas::new(options, x, y);
    for &(index, x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        let fill = labels.map_or(
            "#60a5fa",
            |values| if values[index] { "#34d399" } else { "#fb923c" },
        );
        write!(
            canvas.svg,
            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"{fill}\" fill-opacity=\"0.8\"/>"
        )
        .unwrap();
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
    let mut canvas = Canvas::new(options, x, y);
    let mut active = false;
    let mut path = String::new();
    let mut plotted = 0;
    for (&coordinate, &value) in coordinates.iter().zip(values) {
        if !coordinate.is_finite() || !value.is_finite() {
            active = false;
            continue;
        }
        let (px, py) = canvas.point(coordinate, value);
        write!(path, "{}{px:.3},{py:.3} ", if active { "L" } else { "M" }).unwrap();
        write!(
            canvas.svg,
            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"2.5\" fill=\"#60a5fa\"/>"
        )
        .unwrap();
        active = true;
        plotted += 1;
    }
    write!(
        canvas.svg,
        "<path d=\"{path}\" fill=\"none\" stroke=\"#60a5fa\" stroke-width=\"1.5\"/>"
    )
    .unwrap();
    Ok(canvas.finish(plotted, values.len() - plotted))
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
    let mut plot = heatmap_svg(x_edges, y_edges, values, options)?;
    if values.iter().any(|v| v.is_finite()) {
        let axis = Axis::from_values(values.iter().copied(), None);
        crate::truss_diagnostic::append_colorbar(&mut plot, axis, scalar_label, options);
    }
    Ok(plot)
}

/// Draw values at equally spaced record indices, starting at zero.
/// Nonfinite values are omitted and break the connecting line. No gap is bridged.
/// This graph displays supplied history; it does not certify convergence or best-so-far monotonicity.
pub fn history_svg(values: &[f64], options: &PlotOptions) -> Result<SvgPlot> {
    options.validate()?;
    if values.len() > options.max_points {
        return Err(invalid("history exceeds its item limit"));
    }
    let x = Axis::from_values((0..values.len()).map(|i| i as f64), options.x_limits);
    let y = Axis::from_values(values.iter().copied(), options.y_limits);
    let mut canvas = Canvas::new(options, x, y);
    let mut active = false;
    let mut path = String::new();
    let mut plotted = 0;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            active = false;
            continue;
        }
        let (px, py) = canvas.point(index as f64, value);
        write!(path, "{}{px:.3},{py:.3} ", if active { "L" } else { "M" }).unwrap();
        write!(
            canvas.svg,
            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"2.5\" fill=\"#60a5fa\"/>"
        )
        .unwrap();
        active = true;
        plotted += 1;
    }
    write!(
        canvas.svg,
        "<path d=\"{path}\" fill=\"none\" stroke=\"#60a5fa\" stroke-width=\"1.5\"/>"
    )
    .unwrap();
    Ok(canvas.finish(plotted, values.len() - plotted))
}

/// Draw finite closed intervals, one per input index, as horizontal lines with endpoint marks.
/// Lower and upper arrays must have equal lengths. Finite reversed bounds are rejected.
/// Nonfinite endpoint pairs are omitted and counted. Fixed intervals remain visible.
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
    let y = Axis::from_values((0..lower.len()).map(|i| i as f64), options.y_limits);
    let mut canvas = Canvas::new(options, x, y);
    for &(index, low, high) in &valid {
        let (x1, y) = canvas.point(low, index as f64);
        let (x2, _) = canvas.point(high, index as f64);
        write!(canvas.svg,"<path d=\"M{x1:.3},{y:.3}H{x2:.3}M{x1:.3},{:.3}v10M{x2:.3},{:.3}v10\" stroke=\"#34d399\" stroke-width=\"2\" fill=\"none\"/>",y-5.0,y-5.0).unwrap();
    }
    Ok(canvas.finish(valid.len(), lower.len() - valid.len()))
}

/// Draw projected two-dimensional boxes, one lower/upper row pair per box.
/// Both matrices must have two columns and identical shapes. Ordered finite bounds are required.
/// Nonfinite boxes are omitted and counted. A fixed coordinate becomes a visible line or point.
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
    for (low, high) in lower.rows().into_iter().zip(upper.rows()) {
        if !low.iter().chain(high.iter()).all(|v| v.is_finite()) {
            continue;
        }
        if low[0] > high[0] || low[1] > high[1] {
            return Err(invalid("box lower bound exceeds upper bound"));
        }
        valid.push((low[0], low[1], high[0], high[1]));
    }
    let x = Axis::from_values(valid.iter().flat_map(|v| [v.0, v.2]), options.x_limits);
    let y = Axis::from_values(valid.iter().flat_map(|v| [v.1, v.3]), options.y_limits);
    let mut canvas = Canvas::new(options, x, y);
    for &(x1, y1, x2, y2) in &valid {
        let (left, bottom) = canvas.point(x1, y1);
        let (right, top) = canvas.point(x2, y2);
        if left == right && top == bottom {
            write!(
                canvas.svg,
                "<circle cx=\"{left:.3}\" cy=\"{top:.3}\" r=\"3\" fill=\"#34d399\"/>"
            )
            .unwrap();
        } else if left == right || top == bottom {
            write!(canvas.svg,"<path d=\"M{left:.3},{bottom:.3}L{right:.3},{top:.3}\" stroke=\"#34d399\" stroke-width=\"2\"/>").unwrap();
        } else {
            write!(canvas.svg,"<rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"#34d399\" fill-opacity=\"0.12\" stroke=\"#34d399\" stroke-width=\"1.5\"/>",right-left,bottom-top).unwrap();
        }
    }
    Ok(canvas.finish(valid.len(), lower.nrows() - valid.len()))
}

/// Draw one colored rectangular cell per finite sampled scalar.
/// `x_edges` and `y_edges` are finite, strictly increasing cell boundaries.
/// `values` has `y_edges.len()-1` rows and `x_edges.len()-1` columns.
/// Nonfinite cells remain blank and are counted. Color maps finite sample extrema to blue and orange.
/// Cells show supplied samples, with no interpolation or guarantee between samples.
pub fn heatmap_svg(
    x_edges: &[f64],
    y_edges: &[f64],
    values: ArrayView2<'_, f64>,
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
    let mut canvas = Canvas::new(options, x, y);
    let mut plotted = 0;
    for ((row, col), &value) in values.indexed_iter() {
        if !value.is_finite() {
            continue;
        }
        let (left, bottom) = canvas.point(x_edges[col], y_edges[row]);
        let (right, top) = canvas.point(x_edges[col + 1], y_edges[row + 1]);
        write!(canvas.svg,"<rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{}\"><title>{value}</title></rect>",right-left,bottom-top,color(z.fraction(value))).unwrap();
        plotted += 1;
    }
    Ok(canvas.finish(plotted, values.len() - plotted))
}
