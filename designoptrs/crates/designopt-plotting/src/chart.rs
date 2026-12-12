//! Generic scatter, interval, history, and sampled-grid plots.

use crate::frame::{ColorMap, Colorbar, Handle, LegendEntry, Shape, marker_svg, scatter_marker};
use crate::style::{BAD_COLOR, BLUE, GOOD_COLOR, MUTED_TEXT, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::{
    AxesOptions, Axis, AxisScale, Canvas, Decor, FigureOptions, Result, SvgPlot, escape, invalid,
};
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
    /// Legend text, such as "solution box". Empty text gives no legend entry.
    pub label: String,
    /// Draw the outline dashed, for an alternative or reference box; solid shows the main box.
    pub dashed: bool,
}

/// The name of one caller-defined sample color, for the legend of a colored scatter.
#[derive(Clone, Debug)]
pub struct ColorCategory {
    /// Red, green, and blue components, equal to the row colors of this category.
    pub color: [u8; 3],
    /// Legend text, such as "good design". The legend adds the count of finite samples. An
    /// empty label draws no legend entry: the samples keep their color and marker, but the
    /// legend has no key without text.
    pub label: String,
}

/// Draw two-column sample rows with one explicit RGB color per row.
///
/// Nonfinite samples are omitted and counted. Colors keep caller-defined category meanings.
/// [`scatter_svg_colored_with_boxes`] states the rules of `categories`, markers, the legend, and
/// the errors.
pub fn scatter_svg_colored(
    points: ArrayView2<'_, f64>,
    colors: &[[u8; 3]],
    categories: &[ColorCategory],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    scatter_svg_colored_with_boxes(points, colors, categories, &[], figure, axes)
}

/// Draw colored two-column samples and closed rectangle overlays with shared linear axes.
///
/// `points` has two columns; `colors` has one RGB color per row. `categories` names the colors:
/// when it is not empty, the legend above the axes shows each label with its count of finite
/// samples; a category with an empty label gets no legend entry, and without labeled entries no
/// legend is drawn. Category `i` draws marker shape `i mod 4` (circle, square, diamond,
/// triangle), a second cue beside the color. Without categories, there is no sample legend and
/// all markers are circles. Rows colored with [`crate::style::BAD_COLOR`] are always crosses, so
/// the bad category also survives grayscale printing. A labeled overlay gets a legend entry.
///
/// Automatic axes include finite samples and overlays, with 4 % margins. Explicit limits clip
/// the data group. Dense samples use smaller, translucent markers. Samples are drawn above the
/// rectangle outlines, so no sample is hidden; outlines are wider under more than 200 samples.
/// The returned counts describe samples only.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`; `points` without two
/// columns, `colors` without one color per row, or more rows or overlays than `figure.max_points`;
/// more than 64 categories, two categories with one color, or a row color that no category lists
/// (when categories are given); a category or overlay label over 4096 bytes or with a character
/// that XML 1.0 forbids; and overlay bounds that are not finite and ordered.
pub fn scatter_svg_colored_with_boxes(
    points: ArrayView2<'_, f64>,
    colors: &[[u8; 3]],
    categories: &[ColorCategory],
    boxes: &[BoxOverlay],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if points.ncols() != 2
        || points.nrows() > figure.max_points
        || colors.len() != points.nrows()
        || boxes.len() > figure.max_points
    {
        return Err(invalid(
            "colored scatter requires two columns, one color per row, and bounded item counts",
        ));
    }
    if categories.len() > 64 {
        return Err(invalid("colored scatter accepts at most 64 categories"));
    }
    for (index, category) in categories.iter().enumerate() {
        crate::diagnostic::label_check(&category.label)?;
        if categories[..index]
            .iter()
            .any(|c| c.color == category.color)
        {
            return Err(invalid("scatter categories must have distinct colors"));
        }
    }
    let category_of = |color: [u8; 3]| categories.iter().position(|c| c.color == color);
    if !categories.is_empty() && colors.iter().any(|&color| category_of(color).is_none()) {
        return Err(invalid(
            "every row color must belong to a named category when categories are given",
        ));
    }
    for overlay in boxes {
        crate::diagnostic::label_check(&overlay.label)?;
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
        axes.x_limits,
    );
    let y = Axis::from_values(
        finite
            .iter()
            .map(|v| v.2)
            .chain(boxes.iter().flat_map(|b| [b.lower[1], b.upper[1]])),
        axes.y_limits,
    );
    // The bad (red) category keeps a second cue, a cross, so it survives grayscale. Named
    // categories also differ by marker shape.
    let shape_of = |color: [u8; 3]| {
        if color == BAD_COLOR {
            Shape::Cross
        } else {
            category_of(color).map_or(Shape::Circle, Shape::of_series)
        }
    };
    let mut legend: Vec<LegendEntry> = categories
        .iter()
        .filter(|category| !category.label.is_empty())
        .map(|category| LegendEntry {
            text: format!(
                "{} ({})",
                figure.text().markup(&category.label),
                finite
                    .iter()
                    .filter(|point| colors[point.0] == category.color)
                    .count()
            ),
            handle: Handle::Marker {
                color: category.color,
                shape: shape_of(category.color),
            },
        })
        .collect();
    // Dense samples are small and translucent, so a wide outline stays visible between them.
    let outline_width = if finite.len() > 200 { 2.6 } else { 2.2 };
    for overlay in boxes.iter().filter(|b| !b.label.is_empty()) {
        legend.push(LegendEntry {
            text: figure.text().markup(&overlay.label),
            handle: Handle::Outline {
                color: overlay.color,
                width: outline_width,
                dashed: overlay.dashed,
            },
        });
    }
    // Rectangles in one physical unit on both axes keep their shape.
    let decor = Decor {
        legend,
        items: "samples",
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
        ..Decor::default()
    };
    // The legend markers copy the size and opacity of the plotted markers.
    let decor = Decor {
        legend_marker: Some(scatter_marker(finite.len(), figure.text())),
        ..decor
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(finite.len(), figure.text());
    let mut samples = String::new();
    for &(index, x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        let color = colors[index];
        marker_svg(
            &mut samples,
            shape_of(color),
            px,
            py,
            radius,
            color,
            opacity,
        );
    }
    // The rectangles lie under the samples, so no sample is hidden by an outline.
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
                "<path d=\"{outline}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{outline_width}\"{}/>",
                hex(bounds.color),
                if bounds.dashed {
                    " stroke-dasharray=\"8 5\""
                } else {
                    ""
                }
            )
            .unwrap();
        }
    }
    canvas.svg.push_str(&samples);
    Ok(canvas.finish(finite.len(), points.nrows() - finite.len()))
}

/// Draw finite two-column sample rows as points, with optional Boolean labels.
///
/// `true` marks good, accepted, or feasible samples: green circles. `false` marks bad, rejected,
/// or infeasible samples: red crosses. Without labels, all samples are blue circles. The legend
/// above the axes reads "good design (n)" and "bad design (m)", with the counts of finite
/// samples. Rows with nonfinite coordinates are omitted and counted. Samples do not imply a
/// continuous region.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, `points` without two
/// columns, `labels` without one label per row, or more rows than `figure.max_points`.
///
/// # Examples
///
/// ```
/// use designopt_plotting::{AxesOptions, FigureOptions, scatter_svg};
/// use ndarray::array;
///
/// let points = array![[0.0, 1.0], [1.0, 2.0], [f64::NAN, 3.0]];
/// let labels = [true, false, false];
/// let plot = scatter_svg(
///     points.view(),
///     Some(&labels),
///     &FigureOptions::default(),
///     &AxesOptions::default(),
/// )?;
/// assert_eq!((plot.plotted, plot.skipped), (2, 1));
/// # Ok::<(), designopt_plotting::DesignOptError>(())
/// ```
pub fn scatter_svg(
    points: ArrayView2<'_, f64>,
    labels: Option<&[bool]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if points.ncols() != 2
        || points.nrows() > figure.max_points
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
    let x = Axis::from_values(finite.iter().map(|v| v.1), axes.x_limits);
    let y = Axis::from_values(finite.iter().map(|v| v.2), axes.y_limits);
    // Coordinates in one physical unit keep the shape of the sampled region.
    let mut decor = Decor {
        items: "samples",
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
        ..Decor::default()
    };
    if let Some(values) = labels {
        let accepted = finite.iter().filter(|point| values[point.0]).count();
        decor.legend = vec![
            LegendEntry {
                text: format!("good design ({accepted})"),
                handle: Handle::Marker {
                    color: GOOD_COLOR,
                    shape: Shape::Circle,
                },
            },
            LegendEntry {
                text: format!("bad design ({})", finite.len() - accepted),
                handle: Handle::Marker {
                    color: BAD_COLOR,
                    shape: Shape::Cross,
                },
            },
        ];
    }
    // The legend markers copy the size and opacity of the plotted markers.
    let decor = Decor {
        legend_marker: Some(scatter_marker(finite.len(), figure.text())),
        ..decor
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(finite.len(), figure.text());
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

/// Return the marker radius in pixels and the opacity of the scatter-matrix markers for `count`
/// samples, by the rule of the DesignOptPy matrix: up to 40 samples, the shared marker size at
/// opacity 0.9; up to 200, half that marker area at 0.6; above, a quarter at 0.5. Partly
/// transparent markers add up to a darker tone where samples overlap, so dense regions show their
/// density. The rule depends on the sample count only, so every panel of a matrix and its legend
/// draw one marker.
pub(crate) fn matrix_marker(count: usize, text: crate::FigureText) -> (f64, f64) {
    let radius = text.marker_radius();
    if count <= 40 {
        (radius, 0.9)
    } else if count <= 200 {
        (radius / std::f64::consts::SQRT_2, 0.6)
    } else {
        (0.5 * radius, 0.5)
    }
}

/// Bin count of both axes of every scatter-matrix panel and histogram (see `Decor::tick_count`):
/// one variable keeps its ticks as a matrix row and as a matrix column.
pub(crate) const MATRIX_TICKS: usize = 4;

/// Draw one scatter panel of a matrix with a fixed left margin and band above the data area, so
/// panels align. `margins` holds the left margin and the band above the data area in pixels.
/// `good` labels the rows as in `scatter_svg` (green circles, red crosses); without it, all
/// samples are blue circles. `inside` marks the rows inside the box in all variables; each gets a
/// near-black ring, drawn above all markers. `rect` is an optional box `[lower, upper]` drawn as a
/// blue outline above the samples. `tick_labels` switches the horizontal and the vertical tick
/// labels: the matrix labels each shared axis once, at the bottom panel of a column and at the
/// leftmost scatter panel of a row. A panel without horizontal tick labels reserves no label band.
/// `tinted` lays a light blue-grey tint over the data area and its grid: the matrix marks the
/// panels of a measure against a design variable with it. The matrix validates `figure` and `axes`
/// once; a panel may be narrower than the 240-pixel figure minimum.
#[allow(
    clippy::too_many_arguments,
    reason = "Samples, classes, box membership, box, options, margins, tick labels, and tint are distinct panel inputs."
)]
pub(crate) fn scatter_panel(
    points: ArrayView2<'_, f64>,
    good: Option<&[bool]>,
    inside: Option<&[bool]>,
    rect: Option<[[f64; 2]; 2]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
    margins: [f64; 2],
    tick_labels: [bool; 2],
    tinted: bool,
) -> Result<SvgPlot> {
    let finite: Vec<_> = points
        .rows()
        .into_iter()
        .enumerate()
        .filter(|(_, row)| row.iter().all(|v| v.is_finite()))
        .map(|(i, row)| (i, row[0], row[1]))
        .collect();
    let x = Axis::from_values(finite.iter().map(|v| v.1), axes.x_limits);
    let y = Axis::from_values(finite.iter().map(|v| v.2), axes.y_limits);
    let decor = Decor {
        left_margin: Some(margins[0]),
        top_band: Some(margins[1]),
        items: "samples",
        x_tick_labels: tick_labels[0],
        y_tick_labels: tick_labels[1],
        tick_count: Some(MATRIX_TICKS),
        ..Decor::default()
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    if tinted {
        // #7193BC at 12 % opacity gives #EEF2F7 on white, the tint of the DesignOptPy matrix,
        // and keeps the grid lines visible under it.
        write!(
            canvas.svg,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"#7193BC\" fill-opacity=\"0.12\"/>",
            canvas.left, canvas.top, canvas.width, canvas.height
        )
        .unwrap();
    }
    let (radius, opacity) = matrix_marker(points.nrows(), figure.text());
    for &(index, x, y) in &finite {
        let (px, py) = canvas.point(x, y);
        let (color, shape) = match good {
            None => (BLUE, Shape::Circle),
            Some(values) if values[index] => (GOOD_COLOR, Shape::Circle),
            Some(_) => (BAD_COLOR, Shape::Cross),
        };
        marker_svg(&mut canvas.svg, shape, px, py, radius, color, opacity);
    }
    // Rings lie above all markers, so the few samples inside the whole box stay visible.
    if let Some(rows) = inside {
        for &(_, x, y) in finite.iter().filter(|(index, _, _)| rows[*index]) {
            let (px, py) = canvas.point(x, y);
            write!(
                canvas.svg,
                "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.1\"/>",
                radius + 1.8,
                hex(crate::style::darker_color(NEUTRAL_COLOR, 0.5))
            )
            .unwrap();
        }
    }
    // The box outline lies above the samples: in a small panel, dense samples would hide it.
    if let Some([low, high]) = rect {
        let (left, bottom) = canvas.point(low[0], low[1]);
        let (right, top) = canvas.point(high[0], high[1]);
        write!(
            canvas.svg,
            "<path d=\"M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z\" fill=\"none\" stroke=\"{blue}\" stroke-width=\"2\"/>",
            blue = hex(BLUE)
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

/// How a history joins consecutive finite records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistoryLine {
    /// Straight segments between records, for values that change between records, such as the
    /// current objective. This is the default.
    #[default]
    Straight,
    /// A horizontal segment to the next coordinate, then a vertical jump to the next value. Use it
    /// for values that hold until the next record changes them, such as the best value so far: a
    /// straight segment would show values that the history never had.
    Step,
    /// A vertical line (a stem) from zero to each finite value, with a marker at the value, and a
    /// horizontal baseline at zero from the first to the last drawn coordinate. No line joins two
    /// records, so the figure shows no value between records. The automatic vertical range
    /// includes zero, so a stem needs a vertical axis that contains zero: a logarithmic vertical
    /// axis is an input error.
    Stem,
}

impl HistoryLine {
    /// Return the shared name: `"line"` (`Straight`), `"stairs"` (`Step`), or `"stem"` (`Stem`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Straight => "line",
            Self::Step => "stairs",
            Self::Stem => "stem",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [Self::Straight, Self::Step, Self::Stem];

    /// Return the variant that a name selects under the rule of [`designopt_core::choice_names`],
    /// or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|line| designopt_core::choice_names::choice_name_matches(name, line.as_str()))
    }
}
designopt_core::assert_choice_names!(HistoryLine);

/// A history renderer: how a history joins its records, and which axes are logarithmic.
///
/// `Line`, `Stairs`, and `Stem` join records with [`HistoryLine::Straight`], [`HistoryLine::Step`],
/// and [`HistoryLine::Stem`] on linear axes. `SemilogX`, `SemilogY`, and `LogLog` are straight
/// lines on base-10 logarithmic axes: the horizontal axis, the vertical axis, or both. A caller
/// with a renderer passes `renderer.line()` to [`history_xy_svg`] and sets
/// [`crate::AxesOptions::x_scale`] and [`crate::AxesOptions::y_scale`] from `x_scale()` and
/// `y_scale()`. A view that applies the wide-range rule to `Line` and `Stairs` calls
/// [`AxisScale::log_if_wide`] itself. In Matplotlib, `semilogx`, `semilogy`, and `loglog` are
/// plotting functions that combine a straight line with logarithmic axes. Here the line shape and
/// the axis scales are separate choices, so each renderer is a pair of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistoryRenderer {
    /// Straight segments on linear axes. This is the default.
    #[default]
    Line,
    /// Steps on linear axes.
    Stairs,
    /// Stems from zero on linear axes.
    Stem,
    /// Straight segments with a logarithmic horizontal axis.
    SemilogX,
    /// Straight segments with a logarithmic vertical axis.
    SemilogY,
    /// Straight segments with logarithmic horizontal and vertical axes.
    LogLog,
}

impl HistoryRenderer {
    /// Every renderer, in declaration order.
    pub const ALL: [HistoryRenderer; 6] = [
        Self::Line,
        Self::Stairs,
        Self::Stem,
        Self::SemilogX,
        Self::SemilogY,
        Self::LogLog,
    ];

    /// Return the shared name: `"line"`, `"stairs"`, `"stem"`, `"semilogx"`, `"semilogy"`, or
    /// `"loglog"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Stairs => "stairs",
            Self::Stem => "stem",
            Self::SemilogX => "semilogx",
            Self::SemilogY => "semilogy",
            Self::LogLog => "loglog",
        }
    }

    /// Return the renderer that a name selects under the rule of [`designopt_core::choice_names`],
    /// or `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|renderer| {
            designopt_core::choice_names::choice_name_matches(name, renderer.as_str())
        })
    }

    /// Return the joining rule: `Stairs` gives `Step`, `Stem` gives `Stem`, and every other
    /// renderer gives `Straight`.
    pub const fn line(self) -> HistoryLine {
        match self {
            Self::Stairs => HistoryLine::Step,
            Self::Stem => HistoryLine::Stem,
            Self::Line | Self::SemilogX | Self::SemilogY | Self::LogLog => HistoryLine::Straight,
        }
    }

    /// Return the horizontal scale: `Log` for `SemilogX` and `LogLog`, else `Linear`.
    pub const fn x_scale(self) -> AxisScale {
        match self {
            Self::SemilogX | Self::LogLog => AxisScale::Log,
            _ => AxisScale::Linear,
        }
    }

    /// Return the vertical scale: `Log` for `SemilogY` and `LogLog`, else `Linear`.
    pub const fn y_scale(self) -> AxisScale {
        match self {
            Self::SemilogY | Self::LogLog => AxisScale::Log,
            _ => AxisScale::Linear,
        }
    }
}
designopt_core::assert_choice_names!(HistoryRenderer);

/// Draw history values against supplied iteration, evaluation-count, time, or other numerical
/// coordinates.
///
/// `order` checks the complete finite coordinate subsequence, including records with nonfinite
/// values. `line` joins consecutive finite records with straight segments or with steps, or
/// draws one stem from zero per record; a step history names its rule in a note below the title.
/// Nonfinite coordinates or values omit and count their record and break the line. Automatic
/// horizontal bounds keep all finite coordinates, including records with missing values.
/// Coordinates keep their supplied units and spacing; no sorting, renumbering, or filling occurs.
/// Up to 40 finite records get a marker each; denser histories show a thinner line only. Set
/// `axes.x_label` to name the chosen coordinate. The plot does not certify solver convergence.
///
/// `axes.x_scale` and `axes.y_scale` select the [`AxisScale`]. On a logarithmic axis, a
/// record whose coordinate or value is zero or negative has no position: it is omitted as a
/// nonfinite record is (it breaks the line and gets no marker, stem, or gap mark), counted in
/// `skipped`, and named in the count note ("omitted as nonpositive on a log axis"). A record
/// counts once: as nonfinite when a value is not finite, else as nonpositive. Automatic vertical
/// bounds use only records whose coordinate the horizontal axis can show. Each symmetric
/// logarithmic axis gets the note "horizontal scale: linear up to t, logarithmic above" or the
/// same for the vertical axis.
///
/// A stem history ([`HistoryLine::Stem`]) draws each stem in the history color and line width, a
/// marker at each value up to 40 drawn records, and a grey baseline at zero from the smallest to
/// the largest drawn coordinate. The automatic vertical range includes zero; explicit `y_limits`
/// stay as given and clip the stems.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`
/// ([`FigureOptions::validate`], [`AxesOptions::validate`]),
/// `coordinates` and `values` of different lengths or longer than `figure.max_points`,
/// coordinates that violate `order`, and [`HistoryLine::Stem`] with a logarithmic vertical axis.
pub fn history_xy_svg(
    coordinates: &[f64],
    values: &[f64],
    order: HistoryOrder,
    line: HistoryLine,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if coordinates.len() != values.len() || coordinates.len() > figure.max_points {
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
    if line == HistoryLine::Stem && axes.y_scale == AxisScale::Log {
        return Err(invalid(
            "stem lines need a vertical axis that contains zero: use a linear or symmetric logarithmic vertical axis",
        ));
    }
    let x = Axis::from_scaled_values(coordinates.iter().copied(), axes.x_limits, axes.x_scale);
    // Vertical bounds use the records whose coordinate the horizontal axis can show. A stem
    // starts at zero, so its automatic range includes zero, as the baseline does in Matplotlib.
    let shown = coordinates
        .iter()
        .zip(values)
        .filter(|(coordinate, _)| has_position(axes.x_scale, **coordinate))
        .map(|(_, &value)| value);
    let zero = (line == HistoryLine::Stem).then_some(0.0);
    let y = Axis::from_scaled_values(shown.chain(zero), axes.y_limits, axes.y_scale);
    let mut decor = history_decor(coordinates.iter().copied(), values, axes.x_scale);
    let mut notes = Vec::new();
    if line == HistoryLine::Step {
        notes.push("step line: each value holds until the next record".to_string());
    }
    notes.extend(axes.scale_notes());
    decor.note = notes.join("; ");
    let canvas = Canvas::new(figure, axes, x, y, &decor)?;
    Ok(draw_history(
        canvas,
        coordinates.iter().copied(),
        values,
        line,
    ))
}

/// Draw values at equally spaced record indices, starting at zero.
///
/// Nonfinite values are omitted and break the line; no gap is bridged. Up to 40 finite records get
/// a marker each; denser histories show a thinner line only. The figure shows the supplied
/// history; it does not certify convergence or best-so-far monotonicity. The axis scales follow
/// the rules of [`history_xy_svg`]. On a logarithmic horizontal axis, record 0 has no position and
/// is omitted and counted, and the integer ticks keep only values of at least 1.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`
/// ([`FigureOptions::validate`], [`AxesOptions::validate`]) or
/// a history longer than `figure.max_points`.
pub fn history_svg(values: &[f64], figure: &FigureOptions, axes: &AxesOptions) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if values.len() > figure.max_points {
        return Err(invalid("history exceeds its item limit"));
    }
    let x = Axis::from_scaled_values(
        (0..values.len()).map(|i| i as f64),
        axes.x_limits,
        axes.x_scale,
    );
    let indices = || (0..values.len()).map(|index| index as f64);
    let shown = indices()
        .zip(values)
        .filter(|(index, _)| has_position(axes.x_scale, *index))
        .map(|(_, &value)| value);
    let y = Axis::from_scaled_values(shown, axes.y_limits, axes.y_scale);
    // Record numbers are integers.
    let decor = Decor {
        integer_x: true,
        note: axes.scale_notes().join("; "),
        ..history_decor(indices(), values, axes.x_scale)
    };
    let canvas = Canvas::new(figure, axes, x, y, &decor)?;
    Ok(draw_history(
        canvas,
        indices(),
        values,
        HistoryLine::Straight,
    ))
}

/// Return whether a finite value has a position on an axis of `scale`: every finite value on a
/// linear or symmetric logarithmic axis, and a positive one on a logarithmic axis. A nonfinite
/// value has no position.
pub(crate) fn has_position(scale: AxisScale, value: f64) -> bool {
    value.is_finite() && scale.scaled(value).is_some()
}

/// Draw finite closed intervals, one per input index, as horizontal lines with endpoint marks.
///
/// Nonfinite endpoint pairs are omitted and counted. Fixed intervals remain visible as diamonds.
/// Input index `i` occupies row `i + 1`, so rows carry one-based variable numbers, with half a row
/// of space at both ends; every row is labeled when rows are at least 15 pixels apart. A figure
/// with few rows becomes shorter: at most 40 pixels per row, then the nearest figure shape, which
/// spreads the rows. A row without finite bounds shows the text "interval unavailable".
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, `lower` and `upper` of
/// different lengths or longer than `figure.max_points`, or a finite lower bound above its
/// finite upper bound.
pub fn intervals_svg(
    lower: &[f64],
    upper: &[f64],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if lower.len() != upper.len() || lower.len() > figure.max_points {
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
    let x = Axis::from_values(valid.iter().flat_map(|v| [v.1, v.2]), axes.x_limits);
    let x = if axes.x_limits.is_none() {
        x.padded(0.04)
    } else {
        x
    };
    // Interval i owns the one-based row i + 1; half a row of space keeps the outer rows whole.
    let y = axes.y_limits.map_or(
        Axis {
            low: 0.4,
            high: lower.len().max(1) as f64 + 0.6,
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
        snap_capped_height: true,
        items: "intervals",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let row_height = canvas.height / (y.high - y.low);
    let (width, cap) = if valid.len() > 40 {
        (1.4, (row_height * 0.3).clamp(1.5, 5.0))
    } else {
        (2.2, (row_height * 0.3).clamp(2.0, 6.0))
    };
    let stroke = hex(BLUE);
    for &(index, low, high) in &valid {
        let (x1, y) = canvas.point(low, index as f64 + 1.0);
        let (x2, _) = canvas.point(high, index as f64 + 1.0);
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
            let (_, y) = canvas.point(x.low, index as f64 + 1.0);
            write!(
                canvas.svg,
                "<text x=\"{middle:.3}\" y=\"{:.3}\" text-anchor=\"middle\" font-size=\"{}\" font-style=\"italic\" fill=\"{MUTED_TEXT}\">interval unavailable</text>",
                y + canvas.text.text / 3.0,
                canvas.text.text
            )
            .unwrap();
        }
    }
    Ok(canvas.finish(valid.len(), lower.len() - valid.len()))
}

/// Draw projected two-dimensional boxes, one lower/upper row pair per box.
///
/// Boxes with a nonfinite bound are omitted and counted. Up to four boxes are blue with a light
/// fill. More boxes form a sequence, such as one box per iteration: each takes its one-based input
/// row number as color, from light (first) to dark (last), with a stepped or continuous key, and
/// only outlines are drawn, so overlaps do not stack into a dark center. The last finite box of a
/// sequence, often the result, has a wider outline and a light blue fill (the color of computed
/// results) and is named in the legend. More than ten boxes use thinner outlines. A box with one
/// zero-width side is drawn as a line, a box with two as a diamond; the legend names these cases,
/// so they do not read as guide lines.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, matrices of different
/// shapes or without two columns, more rows than `figure.max_points`, or a finite box whose lower
/// bound exceeds its upper bound.
pub fn boxes_svg(
    lower: ArrayView2<'_, f64>,
    upper: ArrayView2<'_, f64>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if lower.dim() != upper.dim() || lower.ncols() != 2 || lower.nrows() > figure.max_points {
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
    let x = Axis::from_values(valid.iter().flat_map(|v| [v.1, v.3]), axes.x_limits);
    let y = Axis::from_values(valid.iter().flat_map(|v| [v.2, v.4]), axes.y_limits);
    // More than four boxes take their one-based input row as color, light (first) to dark (last).
    let ordered = valid.len() > 4;
    let rows = Axis {
        low: 1.0,
        high: lower.nrows().max(2) as f64,
    };
    let last = valid.last().map(|v| v.0);
    let lines = valid
        .iter()
        .filter(|v| (v.1 == v.3) != (v.2 == v.4))
        .count();
    let points = valid.iter().filter(|v| v.1 == v.3 && v.2 == v.4).count();
    let mut decor = Decor {
        items: "boxes",
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
        ..Decor::default()
    };
    if ordered {
        decor.colorbar = Some(Colorbar {
            axis: rows,
            label: "box number (input order)".into(),
            map: ColorMap::Order,
            integer: true,
            data: None,
            bands: None,
        });
        if let Some(row) = last {
            let color = ColorMap::Order.color(rows.fraction(row as f64 + 1.0));
            decor.legend.push(LegendEntry {
                text: format!("last box (number {})", row + 1),
                handle: Handle::Patch {
                    fill: hex(BLUE),
                    opacity: 0.18,
                    stroke: Some(color),
                },
            });
        }
    }
    let neutral = if ordered { NEUTRAL_COLOR } else { BLUE };
    if lines > 0 {
        decor.legend.push(LegendEntry {
            text: format!("box with a zero-width side, drawn as a line ({lines})"),
            handle: Handle::Line {
                color: neutral,
                width: 2.4,
                dash: None,
                marker: None,
                open: false,
            },
        });
    }
    if points > 0 {
        decor.legend.push(LegendEntry {
            text: format!("box of zero width and height, drawn as a point ({points})"),
            handle: Handle::Marker {
                color: neutral,
                shape: Shape::Diamond,
            },
        });
    }
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let width = if valid.len() > 10 { 1.2 } else { 1.6 };
    for &(row, x1, y1, x2, y2) in &valid {
        let color = if ordered {
            ColorMap::Order.color(rows.fraction(row as f64 + 1.0))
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
                "<path d=\"M{left:.3},{bottom:.3}L{right:.3},{top:.3}\" stroke=\"{stroke}\" stroke-width=\"2.4\" stroke-linecap=\"round\"/>"
            )
            .unwrap();
        } else {
            // A few boxes and the last box of a sequence get a light fill; a sequence otherwise
            // shows outlines only.
            let emphasized = ordered && Some(row) == last;
            // The last box of a sequence is the result: a blue fill, as computed results have.
            let (fill_opacity, outline) = if !ordered {
                (0.18, 1.8)
            } else if emphasized {
                (0.18, 2.6)
            } else {
                (0.0, width)
            };
            let fill = if emphasized {
                hex(BLUE)
            } else {
                stroke.clone()
            };
            write!(
                canvas.svg,
                "<rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{fill}\" fill-opacity=\"{fill_opacity}\" stroke=\"{stroke}\" stroke-width=\"{outline}\"/>",
                right - left,
                bottom - top
            )
            .unwrap();
        }
    }
    Ok(canvas.finish(valid.len(), lower.nrows() - valid.len()))
}

/// Draw one colored rectangular cell per finite sampled scalar, with a numerical color key.
///
/// `x_edges` and `y_edges` are cell boundaries; `values` has `y_edges.len() - 1` rows and
/// `x_edges.len() - 1` columns (`[y, x]` indexing). `color_label` names the scalar and its units on
/// the key, such as "axial force (kN)"; empty text gives "cell value". Finite values of one sign
/// use a light-to-dark blue ramp over their range. Values of both signs use a diverging map (blue
/// negative, grey zero, ochre positive) with zero at the grey center, so the sign stays readable.
/// Nonfinite cells get a grey hatch, are named in the legend, and are counted. An all-missing field
/// has no key. A constant finite field uses a padded key range. Cells show supplied samples, with
/// no interpolation or guarantee between samples.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, a `color_label` over
/// 4096 bytes or with a character that XML 1.0 forbids, fewer than two edges on an axis, `values`
/// of another shape, more cells than `figure.max_points`, or edges that are not
/// finite and strictly increasing.
pub fn heatmap_svg(
    x_edges: &[f64],
    y_edges: &[f64],
    values: ArrayView2<'_, f64>,
    color_label: &str,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    crate::validate_label(color_label)?;
    if x_edges.len() < 2
        || y_edges.len() < 2
        || values.dim() != (y_edges.len() - 1, x_edges.len() - 1)
        || values.len() > figure.max_points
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
    let x = Axis::from_values(x_edges.iter().copied(), axes.x_limits);
    let y = Axis::from_values(y_edges.iter().copied(), axes.y_limits);
    let (z, map) = crate::frame::scalar_key(values.iter().copied(), None);
    let finite = values.iter().filter(|v| v.is_finite()).count();
    let missing = values.len() - finite;
    // Cells in one physical unit on both axes keep their shape.
    let mut decor = Decor {
        pad: false,
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
        items: "cells",
        ..Decor::default()
    };
    if finite > 0 {
        decor.colorbar = Some(Colorbar {
            axis: z,
            label: crate::frame::color_label(figure, color_label, "cell value"),
            map,
            integer: false,
            data: crate::frame::data_range(values.iter().copied()),
            bands: None,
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
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    // Missing cells get a grey hatch, so they read neither as low values nor as background.
    missing_pattern(&mut canvas.svg);
    for ((row, col), &value) in values.indexed_iter() {
        let (left, bottom) = canvas.point(x_edges[col], y_edges[row]);
        let (right, top) = canvas.point(x_edges[col + 1], y_edges[row + 1]);
        // A finite cell reaches 0.6 pixels into its right and upper neighbors, which are drawn
        // later. This closes the hairline seams that anti-aliasing leaves between abutting cells,
        // without the grid pattern that a stroke would draw.
        let (fill, overlap) = if value.is_finite() {
            (hex(crate::frame::key_color(map, z, value)), 0.6)
        } else {
            ("url(#missing)".to_string(), 0.0)
        };
        write!(
            canvas.svg,
            "<rect x=\"{left:.3}\" y=\"{:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{fill}\"><title>{}</title></rect>",
            top - overlap,
            right - left + overlap,
            bottom - top + overlap,
            escape(&crate::field::number_text(value))
        )
        .unwrap();
    }
    Ok(canvas.finish(finite, missing))
}

/// Return the frame decorations of a history: a legend entry for unavailable values, if any, and
/// the axis scale of the horizontal axis.
/// A record with a finite coordinate and a nonfinite value is unavailable; it is marked with a
/// open grey triangle on the horizontal axis, outside the data area, so the reader sees where the
/// line breaks and cannot read the marker as a value. A coordinate that the horizontal axis of
/// `x_scale` cannot show gets no mark.
fn history_decor(
    coordinates: impl Iterator<Item = f64>,
    values: &[f64],
    x_scale: AxisScale,
) -> Decor {
    let unavailable = coordinates
        .zip(values)
        .filter(|(c, v)| has_position(x_scale, *c) && !v.is_finite())
        .count();
    let mut decor = Decor {
        items: "records",
        axis_scales: true,
        ..Decor::default()
    };
    if unavailable > 0 {
        decor.legend.push(LegendEntry {
            text: format!("value unavailable ({unavailable})"),
            handle: Handle::Marker {
                color: NEUTRAL_COLOR,
                shape: Shape::Gap,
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
        hex(crate::style::darker_color(PHASE_COLOR, 0.75))
    )
    .unwrap();
}

/// Define the red hatch pattern `infeasible` of an infeasible region: a faint red fill under
/// diagonal red lines 6 pixels apart across the lines (about 0.085 inch along a horizontal). The
/// fine hatch reads as a texture, so it stays apart from contour lines when color is lost. The
/// fill opacity (0.08), line opacity (0.6), and line width (1 point) are those of DesignOptPy,
/// so the region stays visible in print.
pub(crate) fn infeasible_pattern(svg: &mut String) {
    write!(
        svg,
        "<defs><pattern id=\"infeasible\" width=\"6\" height=\"6\" patternUnits=\"userSpaceOnUse\" patternTransform=\"rotate(45)\"><rect width=\"6\" height=\"6\" fill=\"{red}\" fill-opacity=\"0.08\"/><path d=\"M0,0v6\" stroke=\"{red}\" stroke-opacity=\"0.6\" stroke-width=\"1.4\"/></pattern></defs>",
        red = hex(crate::style::BAD_COLOR)
    )
    .unwrap();
}

/// Draw one history line, with markers for sparse records, and close the canvas.
/// Nonfinite coordinates or values omit their record and break the line. A record with a finite
/// coordinate and a nonfinite value gets an open grey triangle on the horizontal axis.
/// A record that a logarithmic axis cannot show (a zero or negative value there) is omitted in the
/// same way, without a triangle, and counted separately.
/// `line` joins two records by a straight segment, or by a horizontal segment and a vertical jump
/// at the later coordinate, or draws each record as a stem from zero over a baseline at zero.
fn draw_history(
    mut canvas: Canvas,
    coordinates: impl Iterator<Item = f64>,
    values: &[f64],
    line: HistoryLine,
) -> SvgPlot {
    let records: Vec<_> = coordinates.zip(values.iter().copied()).collect();
    // Screen position of each record that both axes can show.
    let positions: Vec<Option<(f64, f64)>> = records
        .iter()
        .map(|&(c, v)| canvas.try_point(c, v))
        .collect();
    let nonfinite = records
        .iter()
        .filter(|(c, v)| !c.is_finite() || !v.is_finite())
        .count();
    let shown = positions.iter().flatten().count();
    let nonpositive = records.len() - nonfinite - shown;
    // Dense histories drop the per-record markers and use a thinner line.
    let (line_width, markers) = if shown > 40 {
        (canvas.text.dense_line_width(), false)
    } else {
        (canvas.text.line_width(), true)
    };
    let mut active = false;
    let mut path = String::new();
    let mut points = Vec::new();
    let mut unavailable = Vec::new();
    // A finite record between two breaks has no line segment; it always gets a marker.
    let mut run: Vec<(f64, f64)> = Vec::new();
    let mut isolated = Vec::new();
    for (&(coordinate, value), position) in records.iter().zip(&positions) {
        let Some((px, py)) = *position else {
            if run.len() == 1 {
                isolated.push(run[0]);
            }
            run.clear();
            // A value is unavailable at a coordinate that the horizontal axis can show.
            if !value.is_finite()
                && let Some(px) = canvas.x_screen(coordinate)
                && px >= canvas.left - 0.5
                && px <= canvas.left + canvas.width + 0.5
            {
                unavailable.push(px);
            }
            active = false;
            continue;
        };
        if active && line == HistoryLine::Step {
            write!(path, "H{px:.3}V{py:.3} ").unwrap();
        } else {
            write!(path, "{}{px:.3},{py:.3} ", if active { "L" } else { "M" }).unwrap();
        }
        points.push((px, py));
        run.push((px, py));
        active = true;
    }
    if run.len() == 1 {
        isolated.push(run[0]);
    }
    if line == HistoryLine::Stem {
        // Each stem stands alone, so no record is isolated.
        isolated.clear();
        draw_stems(&mut canvas, &points, line_width, BLUE, None);
    } else {
        write!(
            canvas.svg,
            "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{line_width}\" stroke-linejoin=\"round\"/>",
            hex(BLUE)
        )
        .unwrap();
    }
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
                Shape::Gap,
                px,
                axis_y,
                4.5,
                NEUTRAL_COLOR,
                1.0,
            );
        }
        canvas.svg.push_str("<g>");
    }
    canvas.finish_scaled(shown, nonfinite, nonpositive)
}

/// Draw the stems of a history: a grey baseline at zero from the smallest to the largest drawn
/// coordinate, then one vertical segment from zero to each drawn value, as one path in `color`
/// and `line_width` pixels, solid or with the dash pattern `dash`. Nothing is drawn without a
/// drawn record or when the vertical axis has no position for zero; the stem views keep a linear
/// vertical axis, which contains zero.
///
/// Input: the screen points of the drawn records.
pub(crate) fn draw_stems(
    canvas: &mut Canvas,
    points: &[(f64, f64)],
    line_width: f64,
    color: [u8; 3],
    dash: Option<&str>,
) {
    let Some(zero) = canvas.y_screen(0.0).filter(|_| !points.is_empty()) else {
        return;
    };
    let (first, last) = points.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(low, high), &(px, _)| (low.min(px), high.max(px)),
    );
    write!(
        canvas.svg,
        "<path d=\"M{first:.3},{zero:.3}H{last:.3}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1\"/>",
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    let mut stems = String::new();
    for &(px, py) in points {
        write!(stems, "M{px:.3},{zero:.3}V{py:.3}").unwrap();
    }
    write!(
        canvas.svg,
        "<path d=\"{stems}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{line_width}\"{}/>",
        hex(color),
        dash.map(|d| format!(" stroke-dasharray=\"{d}\""))
            .unwrap_or_default()
    )
    .unwrap();
}
