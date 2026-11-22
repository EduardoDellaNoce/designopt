//! Surrogate-model figures that query the model through a prediction closure.
//!
//! Behavior: [`surrogate_sections_svg`] draws one-variable sections of a fitted model through the
//! mean of its training designs, as a grid with one panel per selected measure and design
//! variable. The function takes the training arrays and a closure that predicts query rows, so
//! this crate needs no surrogate types. The caller converts its model into these plain inputs.
//!
//! Theory: a section holds every design variable except one at a reference point and varies the
//! remaining variable over a range. It is a one-dimensional cut through the response surface of
//! the model, so it shows the response along one coordinate direction only. It does not show how
//! the response changes away from the reference point, where variables can interact.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::diagnostic::{label_check, rgb};
use crate::frame::{
    Handle, LegendEntry, Shape, Ticks, count_note, draw_legend, legend_rows, marker_svg, number,
    scatter_marker, text_width,
};
use crate::panels::nest;
use crate::style::{BACKGROUND, BLUE, FONT_FAMILY, MUTED_TEXT, NEUTRAL_COLOR, TEXT};
use crate::{
    Axis, Canvas, Decor, DesignOptError, FigureText, PlotOptions, Result, SvgPlot, invalid,
};
use ndarray::{Array1, Array2, ArrayView2};
use std::collections::BTreeSet;
use std::fmt::Write;

/// Mean prediction and optional standard deviations of the query rows of one section.
#[derive(Clone, Debug)]
pub struct SectionPrediction {
    /// Predicted means: one row per query row and one column per measure, all finite.
    pub mean: Array2<f64>,
    /// Predicted standard deviations with the shape of `mean`, finite and nonnegative, or `None`
    /// when the model reports no uncertainty. `None` is not a zero deviation. The figure reads
    /// this field only when [`SectionPlotOptions::show_uncertainty`] is true.
    pub standard_deviation: Option<Array2<f64>>,
    /// Kind of the deviation: `Some(true)` includes observation noise (response uncertainty),
    /// `Some(false)` excludes it (latent uncertainty), and `None` does not state it. The figure
    /// reads this field only for a section that draws a band.
    pub includes_observation_noise: Option<bool>,
}

/// Point count, names, band, selection, and size of a section figure.
#[derive(Clone, Debug)]
pub struct SectionPlotOptions {
    /// Number of equally spaced coordinates in each section, from the training minimum to the
    /// training maximum of its variable; at least 2. It sets the display resolution and the rows of
    /// each prediction call, not the model. Default 100.
    pub interpolation_points: usize,
    /// Display names of the design variables, one per column of the training designs, also for
    /// unselected columns. `None` gives "x1", "x2", and so on. DesignOptPy writes math text instead.
    pub design_variable_names: Option<Vec<String>>,
    /// Display names of the measures, one per column of the training measures, also for unselected
    /// columns. `None` gives "f1", "f2", and so on.
    pub measure_names: Option<Vec<String>>,
    /// Draw the band of two predicted standard deviations around a section whose prediction has
    /// deviations. False draws the means only and ignores returned deviations. Default true.
    pub show_uncertainty: bool,
    /// Zero-based design-variable columns to vary. `None` selects every column. The panels follow
    /// the column order; the order and repeats of the selection do not change them. Unselected
    /// variables stay at the training mean. Default `None`.
    pub variable_indices: Option<Vec<usize>>,
    /// Zero-based measure columns to draw. `None` selects every column. The panels follow the
    /// column order. Default `None`.
    pub measure_indices: Option<Vec<usize>>,
    /// Width in pixels of a first-column panel, which holds the vertical tick labels and the axis
    /// label; at least 240. Panels of the other columns leave out that margin, so every data area
    /// has the same width. Default 360.
    pub panel_width: u32,
    /// Height in pixels of a bottom-row panel, which holds the horizontal tick labels and the axis
    /// label; at least 200. Panels of the other rows leave out that band, so every data area has
    /// the same height. Default 300.
    pub panel_height: u32,
    /// Maximum number of training points over all panels: the training rows times the panel
    /// count; positive. A larger figure is an input error. No silent subsampling occurs.
    /// Default 100000.
    pub max_points: usize,
}

impl Default for SectionPlotOptions {
    /// Return the DesignOptPy defaults: 100 points per section, the uncertainty band, every column,
    /// and default names; with 360 by 300 pixel panels and a 100000-point limit.
    fn default() -> Self {
        Self {
            interpolation_points: 100,
            design_variable_names: None,
            measure_names: None,
            show_uncertainty: true,
            variable_indices: None,
            measure_indices: None,
            panel_width: 360,
            panel_height: 300,
            max_points: 100_000,
        }
    }
}

impl SectionPlotOptions {
    /// Validate the point count, the panel size, the point limit, and the name texts.
    ///
    /// Errors: `InvalidInput` for fewer than two interpolation points, a panel narrower than 240 or
    /// lower than 200 pixels, a zero point limit, or a name longer than 4096 bytes or with a
    /// character that XML forbids. The checks that need the column counts run in
    /// [`surrogate_sections_svg`].
    pub fn validate(&self) -> Result<()> {
        if self.interpolation_points < 2 {
            return Err(invalid(
                "interpolation_points must be an integer of at least two",
            ));
        }
        if self.panel_width < 240 || self.panel_height < 200 {
            return Err(invalid(
                "panel_width must be at least 240 and panel_height at least 200",
            ));
        }
        if self.max_points == 0 {
            return Err(invalid("max_points must be positive"));
        }
        for name in self
            .design_variable_names
            .iter()
            .chain(&self.measure_names)
            .flatten()
        {
            label_check(name)?;
        }
        Ok(())
    }
}

/// Pixels above the data area of a panel without title, note, or legend, as `Canvas::new` lays it out.
const TOP_BAND: u32 = 26;
/// Pixels below the data area of a bottom-row panel: tick labels (28), the reserved axis-label band
/// (26), and the count-note line (18).
const BOTTOM_BAND: u32 = 72;
/// Pixels below the data area of an upper-row panel: the tick marks (8) and the count-note line (18).
const INNER_BAND: u32 = 26;
/// Height of the count-note line at the bottom of every panel. The grid crops it.
const NOTE_LINE: f64 = 18.0;
/// Left margin of a panel that is not in the first column: the tick marks only.
const INNER_LEFT: f64 = 16.0;
/// Right margin of every panel, as `Canvas::new` lays it out without a color key.
const RIGHT_MARGIN: f64 = 24.0;
/// Approximate tick count of both axes of every panel.
const TICKS: usize = 5;

/// One predicted section: the varied variable, its coordinates, and the prediction.
struct Section {
    /// Zero-based column of the varied design variable.
    variable: usize,
    /// Equally spaced coordinates of the variable, from its training minimum to its maximum.
    coordinates: Vec<f64>,
    /// Predicted means, one row per coordinate and one column per measure.
    mean: Array2<f64>,
    /// Predicted standard deviations of the band, or `None` when the section draws no band.
    deviation: Option<Array2<f64>>,
    /// Uncertainty kind of the deviations (see [`SectionPrediction`]).
    includes_observation_noise: Option<bool>,
}

/// One drawn panel and its place in the grid, before the grid adds its header offset.
struct PlacedPanel {
    /// Panel document content without its root element and without its count note.
    content: String,
    /// Left edge in the grid, in pixels.
    left: f64,
    /// Top edge in the grid, in pixels.
    top: f64,
    /// Drawn width in pixels.
    width: u32,
    /// Drawn height in pixels, without the cropped count-note line.
    height: u32,
}

/// Draw one-variable sections of a model through the mean of its training designs.
///
/// Inputs: `training_designs` holds finite training designs, one row per sample and one column per
/// design variable. `training_measures` holds finite training measures with the same rows, one
/// column per measure. `predict` receives finite query rows with the columns of
/// `training_designs` and returns a [`SectionPrediction`] for them. `options` selects the
/// variables and measures and sets the point count, the names, the band, and the panel size.
///
/// Queries: the center is the column mean of the training designs. For each selected design
/// variable `j`, in column order, the function calls `predict` exactly once with
/// `interpolation_points` rows: the center repeated, with column `j` replaced by equally spaced
/// values from the training minimum to the training maximum of column `j`, both ends included.
/// The figure thus costs one call and `interpolation_points` predicted rows per selected variable.
///
/// Output: an [`SvgPlot`] with one panel per selected measure (rows) and selected design variable
/// (columns), in column order. Panels of a row share the vertical range; panels of a column share
/// the horizontal range. The bottom row labels the horizontal axes; the first column labels the
/// vertical axes. Each panel draws, from back to front: the band of the mean ±2 standard deviations
/// (a light fill with thin edges) when `show_uncertainty` is true and the section has deviations;
/// the training data projected onto the variable and the measure as small grey points; and the
/// predicted mean as a line in the first item color. A legend above the grid names
/// `prediction, other variables at the training mean` (`prediction` with one design variable),
/// `prediction ±2 standard deviations` when the first section draws a band, and
/// `training data (other variables vary)` (`training data` with one design variable).
///
/// Notes: when the first section draws a band, a note states the largest band half-width (two
/// standard deviations) of each selected measure, for example `maximum band half-width: 0.2 (f1)`.
/// One panel shows it above the panel, more panels under the grid. The note ends with
/// `; band includes observation noise` or `; band excludes observation noise`, from the
/// `includes_observation_noise` of the last section that draws a band; `None` there gives no
/// clause. A band whose full width is below 2 % of the vertical range of its row loses its edge
/// lines, because they would look like a doubled line, and a second note line names its measures:
/// `band narrower than 2 % of the axis range, hardly visible: f1`. Bands of later sections are
/// drawn also when the first section has none; then no band note appears.
///
/// Result signals: `plotted` counts the training points over all panels (the training rows times
/// the panel count); the points of the prediction lines and bands do not count. `skipped` is zero,
/// because the training data must be finite. The figure ends with the count note
/// `training points shown: N; omitted as nonfinite: 0`.
///
/// Errors: `InvalidInput` before the first call for invalid options (see
/// [`SectionPlotOptions::validate`]); empty, nonfinite, or row-misaligned training arrays
/// (`training designs and measures must be finite with equal nonzero row counts`) or arrays
/// without columns; a name count other than the column count
/// (`design variable names must match the number of columns`, and the same for measures); an empty
/// selection (`variable_indices must select at least one column`) or an index at or above the
/// column count `d` (`variable_indices must lie below the column count d`), and the same for
/// `measure_indices`; more than 64 panels; or more training points over all panels than
/// `max_points`. `Numerical` when the mean of a design column overflows `f64`. `Evaluation` when a
/// prediction does not have one finite row per query row and one column per measure
/// (`section predictions must be finite, with one row per query design and one column per measure`),
/// or when a read deviation is negative. `Numerical` also when a band edge, the mean ±2 standard
/// deviations, overflows `f64`. An error of `predict` returns unchanged. A panel too narrow for its
/// tick labels returns an input error from the layout.
///
/// Theory: the training mean is the mean training coordinate in each column. A section through it
/// varies one coordinate and fixes all others, so it can pass through combinations of variables
/// that the training data do not contain. The projected training points show one coordinate and
/// one measure and leave out the other coordinates. A projected point can therefore lie far from a
/// correct section, because its other coordinates differ from the mean; this distance is not a
/// prediction error. With one design variable, the points are the training data themselves. For a
/// Gaussian marginal prediction, the band holds the response with a probability of about 95 %.
/// More interpolation points change the display resolution, not the model.
///
/// Text: the figure draws the default text sizes of [`PlotOptions`] (12-pixel notes, 14-pixel tick
/// labels and legend entries, 16-pixel axis labels) and the [`crate::TextInterpreter::Tex`] markup
/// of axis labels; [`SectionPlotOptions`] has no text-size fields.
///
/// `show_uncertainty` false ignores the returned deviations. A caller that does not need the band
/// can then return `standard_deviation: None` and skip the variance work, as DesignOptPy does with
/// its mean-only prediction. DesignOptPy has the same function as `plot_surrogate_sections`.
///
/// Conversion from a `designopt_surrogate` model (`designopt-plotting` does not depend on it):
///
/// ```text
/// use designopt_surrogate::{PredictionModel, SurrogateModel, UncertaintyKind};
///
/// let data = model
///     .training_data()
///     .ok_or(DesignOptError::InvalidInput("the surrogate has not been fitted".into()))?;
/// let plot = surrogate_sections_svg(
///     data.samples.view(),
///     data.measures.view(),
///     &mut |query| {
///         let prediction = model.predict(query)?;
///         Ok(SectionPrediction {
///             mean: prediction.mean,
///             standard_deviation: prediction.standard_deviation,
///             includes_observation_noise: prediction
///                 .uncertainty_kind
///                 .map(|kind| kind == UncertaintyKind::Response),
///         })
///     },
///     &SectionPlotOptions::default(),
/// )?;
/// ```
pub fn surrogate_sections_svg<F>(
    training_designs: ArrayView2<'_, f64>,
    training_measures: ArrayView2<'_, f64>,
    predict: &mut F,
    options: &SectionPlotOptions,
) -> Result<SvgPlot>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<SectionPrediction> + ?Sized,
{
    // 1. Validate every input before the first prediction call.
    options.validate()?;
    let (rows, dimension) = training_designs.dim();
    let measure_count = training_measures.ncols();
    if rows == 0
        || training_measures.nrows() != rows
        || training_designs
            .iter()
            .chain(training_measures.iter())
            .any(|value| !value.is_finite())
    {
        return Err(invalid(
            "training designs and measures must be finite with equal nonzero row counts",
        ));
    }
    if dimension == 0 || measure_count == 0 {
        return Err(invalid(
            "training designs and measures must have at least one column",
        ));
    }
    let x_names = column_names(
        options.design_variable_names.as_deref(),
        dimension,
        "x",
        "design variable",
    )?;
    let y_names = column_names(
        options.measure_names.as_deref(),
        measure_count,
        "f",
        "measure",
    )?;
    let variables = column_selection(
        options.variable_indices.as_deref(),
        dimension,
        "variable_indices",
    )?;
    let measures = column_selection(
        options.measure_indices.as_deref(),
        measure_count,
        "measure_indices",
    )?;
    let panels = variables.len().saturating_mul(measures.len());
    if panels > 64 {
        return Err(invalid(
            "section figures hold at most 64 panels; select fewer variables or measures",
        ));
    }
    if rows
        .checked_mul(panels)
        .is_none_or(|points| points > options.max_points)
    {
        return Err(invalid(
            "training points over all section panels exceed max_points",
        ));
    }
    let points = options.interpolation_points;
    if points
        .checked_mul(dimension)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(invalid("section queries exceed addressable memory"));
    }

    // 2. The center of every section is the mean training design.
    let center = training_designs
        .mean_axis(ndarray::Axis(0))
        .expect("the training designs have rows");
    if center.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "the training mean of a design variable overflows f64; scale the design variables"
                .into(),
        ));
    }

    // 3. One prediction call per selected variable, with the center in every other column.
    let mut sections = Vec::with_capacity(variables.len());
    for &variable in &variables {
        let column = training_designs.column(variable);
        let low = column.iter().copied().fold(f64::INFINITY, f64::min);
        let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // The convex form keeps every coordinate finite also when `high - low` overflows, and
        // it returns both ends exactly.
        let last = (points - 1) as f64;
        let coordinates: Vec<f64> = (0..points)
            .map(|index| {
                let fraction = index as f64 / last;
                low * (1.0 - fraction) + high * fraction
            })
            .collect();
        let mut query = Array2::from_shape_fn((points, dimension), |(_, j)| center[j]);
        query
            .column_mut(variable)
            .assign(&Array1::from(coordinates.clone()));
        let prediction = predict(query.view())?;
        check_section_prediction(&prediction, points, measure_count, options.show_uncertainty)?;
        sections.push(Section {
            variable,
            coordinates,
            mean: prediction.mean,
            deviation: prediction
                .standard_deviation
                .filter(|_| options.show_uncertainty),
            includes_observation_noise: prediction.includes_observation_noise,
        });
    }

    // 4. Draw the grid of panels with one legend, the band note, and one count note.
    section_grid(
        &sections,
        &measures,
        training_designs,
        training_measures,
        &x_names,
        &y_names,
        options,
    )
}

/// Draw the panels of the predicted sections as one grid figure.
///
/// Inputs: the predicted sections in column order, the selected zero-based measure columns, the
/// validated finite training arrays, the display names of all design and measure columns, and the
/// validated options. Output: the figure described in [`surrogate_sections_svg`], with `plotted`
/// equal to the training rows times the panel count and `skipped` zero.
fn section_grid(
    sections: &[Section],
    measures: &[usize],
    training_designs: ArrayView2<'_, f64>,
    training_measures: ArrayView2<'_, f64>,
    x_names: &[String],
    y_names: &[String],
    options: &SectionPlotOptions,
) -> Result<SvgPlot> {
    let rows = training_designs.nrows();
    // With one design variable, the training points are the data themselves. With more, they are
    // projections of designs whose other coordinates differ from the mean.
    let projected = training_designs.ncols() > 1;

    // Band evidence. The band legend entry and the band note follow the first section, as in
    // DesignOptPy. The uncertainty kind follows the last section that draws a band.
    let first_band = sections[0].deviation.is_some();
    let kind = sections
        .iter()
        .rfind(|section| section.deviation.is_some())
        .and_then(|section| section.includes_observation_noise);
    // Largest band half-width (two standard deviations) of each selected measure.
    let widest: Vec<f64> = measures
        .iter()
        .map(|&measure| {
            sections
                .iter()
                .filter_map(|section| section.deviation.as_ref())
                .map(|deviation| {
                    deviation
                        .column(measure)
                        .fold(0.0_f64, |widest, &value| widest.max(2.0 * value))
                })
                .fold(0.0, f64::max)
        })
        .collect();

    // Shared ranges: one vertical range per row (prediction, band, and training measures) and
    // one horizontal range per column (the section coordinates span the training range).
    let row_axes: Vec<Axis> = measures
        .iter()
        .map(|&measure| {
            let mut values: Vec<f64> = training_measures.column(measure).to_vec();
            for section in sections {
                let mean = section.mean.column(measure);
                values.extend(mean.iter());
                if let Some(deviation) = &section.deviation {
                    for (m, s) in mean.iter().zip(deviation.column(measure)) {
                        values.extend([m - 2.0 * s, m + 2.0 * s]);
                    }
                }
            }
            Axis::from_values(values.into_iter(), None).padded(0.04)
        })
        .collect();
    let column_axes: Vec<Axis> = sections
        .iter()
        .map(|section| Axis::from_values(section.coordinates.iter().copied(), None).padded(0.04))
        .collect();
    // A band whose full width is below 2 % of its row's vertical range is very narrow at this
    // scale: its edge lines would look like a doubled prediction line, so the panels draw it
    // without them. The test uses data units, not the rendered line width. It compares halves:
    // the half-width with 2 % of half the span. The ends are halved before the subtraction, so
    // the span of finite ends cannot overflow to infinity and mark a wide band as narrow.
    let narrow: Vec<bool> = widest
        .iter()
        .zip(&row_axes)
        .map(|(half_width, axis)| *half_width < 0.02 * (0.5 * axis.high - 0.5 * axis.low))
        .collect();

    // The view draws the default text sizes of `PlotOptions`; its panels use the same defaults.
    let text = FigureText::STANDARD;
    // Layout: the first column holds the vertical tick labels and axis label, the bottom row the
    // horizontal ones. Other panels leave these bands out, so every data area has one size.
    let gutter = (row_axes
        .iter()
        .map(|&axis| Ticks::new(axis, TICKS, false).max_width(text.axes))
        .fold(0.0, f64::max)
        + 14.0
        + (text.label + 10.0)
        + 10.0)
        .ceil();
    let data_width = f64::from(options.panel_width) - gutter - RIGHT_MARGIN;
    let inner_width = (data_width + INNER_LEFT + RIGHT_MARGIN).max(0.0) as u32;
    let data_height = options.panel_height - TOP_BAND - BOTTOM_BAND;

    // Training points: smaller than in a full scatter (a fifth, as in the scatter matrix).
    // Projected points are context, not data on the section, so they stay quieter than the line.
    let (radius, opacity) = scatter_marker(rows);
    let radius = radius * 0.8;
    let opacity = if projected {
        opacity * 0.7
    } else {
        opacity.max(0.9)
    };

    // Draw each panel as a document of its own, then place it in the grid.
    let mut placed: Vec<PlacedPanel> = Vec::new();
    let mut top = 0.0;
    for (row, &measure) in measures.iter().enumerate() {
        let bottom = row + 1 == measures.len();
        let mut row_height: f64 = 0.0;
        let mut left_edge = 0.0;
        for (column, section) in sections.iter().enumerate() {
            let first_column = column == 0;
            let panel = PlotOptions {
                title: String::new(),
                x_label: if bottom {
                    x_names[section.variable].clone()
                } else {
                    String::new()
                },
                y_label: if first_column {
                    y_names[measure].clone()
                } else {
                    String::new()
                },
                width: if first_column {
                    options.panel_width
                } else {
                    inner_width
                },
                height: data_height + TOP_BAND + if bottom { BOTTOM_BAND } else { INNER_BAND },
                x_limits: Some((column_axes[column].low, column_axes[column].high)),
                y_limits: Some((row_axes[row].low, row_axes[row].high)),
                max_points: options.max_points,
                ..PlotOptions::default()
            };
            let decor = Decor {
                left_margin: Some(if first_column { gutter } else { INNER_LEFT }),
                x_tick_labels: bottom,
                y_tick_labels: first_column,
                reserve_x_label: bottom,
                tick_count: Some(TICKS),
                items: "training points",
                ..Decor::default()
            };
            let mut canvas = Canvas::new(&panel, column_axes[column], row_axes[row], &decor)?;
            let blue = rgb(BLUE);
            let mean = section.mean.column(measure);
            // Band: the lower edge forward, then the upper edge backward.
            if let Some(deviation) = &section.deviation {
                let deviation = deviation.column(measure);
                let mut path = String::new();
                for (index, &x) in section.coordinates.iter().enumerate() {
                    let (px, py) = canvas.point(x, mean[index] - 2.0 * deviation[index]);
                    write!(
                        path,
                        "{}{px:.3},{py:.3}",
                        if index == 0 { 'M' } else { 'L' }
                    )
                    .unwrap();
                }
                for (index, &x) in section.coordinates.iter().enumerate().rev() {
                    let (px, py) = canvas.point(x, mean[index] + 2.0 * deviation[index]);
                    write!(path, "L{px:.3},{py:.3}").unwrap();
                }
                let edges = if narrow[row] {
                    String::new()
                } else {
                    format!(" stroke=\"{blue}\" stroke-opacity=\"0.6\" stroke-width=\"0.6\"")
                };
                write!(
                    canvas.svg,
                    "<path d=\"{path}Z\" fill=\"{blue}\" fill-opacity=\"0.2\"{edges}/>"
                )
                .unwrap();
            }
            // Training data projected onto this variable and measure.
            for (x, y) in training_designs
                .column(section.variable)
                .iter()
                .zip(training_measures.column(measure))
            {
                let (px, py) = canvas.point(*x, *y);
                marker_svg(
                    &mut canvas.svg,
                    Shape::Circle,
                    px,
                    py,
                    radius,
                    NEUTRAL_COLOR,
                    opacity,
                );
            }
            // Prediction line on top.
            let mut path = String::new();
            for (index, &x) in section.coordinates.iter().enumerate() {
                let (px, py) = canvas.point(x, mean[index]);
                write!(
                    path,
                    "{}{px:.3},{py:.3}",
                    if index == 0 { 'M' } else { 'L' }
                )
                .unwrap();
            }
            write!(
                canvas.svg,
                "<path d=\"{path}\" fill=\"none\" stroke=\"{blue}\" stroke-width=\"1.8\" stroke-linejoin=\"round\"/>"
            )
            .unwrap();
            // The grid crops the count-note line of each panel; one note counts all panels.
            let shown = canvas.figure_height - NOTE_LINE;
            let plot = canvas.finish(rows, 0);
            let body = plot
                .svg
                .replace(&count_note("training points", rows, 0), "");
            let start = body.find('>').expect("a canvas document has a root") + 1;
            placed.push(PlacedPanel {
                content: body[start..body.len() - 6].to_string(),
                left: left_edge,
                top,
                width: panel.width,
                height: shown as u32,
            });
            left_edge += f64::from(panel.width);
            row_height = row_height.max(shown);
        }
        top += row_height;
    }
    let grid_width = placed
        .iter()
        .map(|panel| panel.left + f64::from(panel.width))
        .fold(0.0, f64::max);
    let grid_height = top;

    // Legend above the grid, in the order line, band, training data.
    let line_text = if projected {
        "prediction, other variables at the training mean"
    } else {
        "prediction"
    };
    let mut legend = vec![LegendEntry {
        text: line_text.into(),
        handle: Handle::Line {
            color: BLUE,
            width: 1.8,
            dash: None,
            marker: None,
        },
    }];
    if first_band {
        legend.push(LegendEntry {
            text: "prediction ±2 standard deviations".into(),
            handle: Handle::Patch {
                fill: rgb(BLUE),
                opacity: 0.2,
                stroke: Some(BLUE),
            },
        });
    }
    legend.push(LegendEntry {
        text: if projected {
            "training data (other variables vary)"
        } else {
            "training data"
        }
        .into(),
        handle: Handle::Marker {
            color: NEUTRAL_COLOR,
            shape: Shape::Circle,
        },
    });
    // One note counts the training points of all panels. The figure is wide enough for it and
    // for the longest legend entry, also with one narrow panel.
    let plotted = rows * placed.len();
    let counts = count_note("training points", plotted, 0);
    let widest_text = legend
        .iter()
        .map(|entry| text_width(&entry.text, text.legend) + 30.0 + 6.0 + 40.0)
        .fold(text_width(&counts, text.text) + 16.0, f64::max);
    let width = grid_width.max(widest_text).ceil();
    let grid_left = ((width - grid_width) / 2.0).floor();
    let legend_layout = legend_rows(&legend, width - 40.0, text.legend);

    // Band note: the largest half-width per measure, the uncertainty kind, and the narrow bands.
    let mut note_lines = Vec::new();
    if first_band {
        let widths: Vec<String> = measures
            .iter()
            .zip(&widest)
            .map(|(&measure, &half_width)| {
                format!(
                    "{} ({})",
                    number(half_width),
                    text.markup(&y_names[measure])
                )
            })
            .collect();
        let clause = match kind {
            Some(true) => "; band includes observation noise",
            Some(false) => "; band excludes observation noise",
            None => "",
        };
        let note = format!("maximum band half-width: {}{clause}", widths.join(", "));
        note_lines.extend(wrap_note(&note, width - 24.0, text.text));
        let thin: Vec<String> = measures
            .iter()
            .zip(&narrow)
            .filter(|(_, narrow)| **narrow)
            .map(|(&measure, _)| text.markup(&y_names[measure]))
            .collect();
        if !thin.is_empty() {
            let note = format!(
                "band narrower than 2 % of the axis range, hardly visible: {}",
                thin.join(", ")
            );
            note_lines.extend(wrap_note(&note, width - 24.0, text.text));
        }
    }
    // One panel shows the note above the panel, as its title; more panels under the grid.
    let note_height = note_lines.len() as f64 * (text.text + 4.0);
    let single = placed.len() == 1;
    let legend_top = 8.0;
    let header = legend_top
        + legend_layout.len() as f64 * text.legend_row()
        + 6.0
        + if single { note_height } else { 0.0 };
    let footer = if single { 0.0 } else { note_height } + 22.0;
    let height = (header + grid_height + footer).ceil();

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>Model sections through the training mean</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">"
    );
    write!(svg, "<g font-size=\"{}\">", text.axes).unwrap();
    draw_legend(
        &mut svg,
        &legend,
        &legend_layout,
        width,
        legend_top,
        Some((radius, opacity)),
        text.legend,
    );
    svg.push_str("</g>");
    let note_top = if single {
        header - note_height
    } else {
        header + grid_height
    };
    for (index, line) in note_lines.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{line}</text>",
            width / 2.0,
            note_top + (index + 1) as f64 * (text.text + 4.0) - 4.0,
            text.text
        )
        .unwrap();
    }
    for (index, panel) in placed.iter().enumerate() {
        let size = (panel.width, panel.height);
        nest(
            &mut svg,
            &panel.content,
            index,
            grid_left + panel.left,
            header + panel.top,
            size,
            size,
        );
    }
    write!(
        svg,
        "<text x=\"8\" y=\"{:.1}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{counts}</text></g></svg>",
        height - 7.0,
        text.text,
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted,
        skipped: 0,
    })
}

/// Return the display names of `count` columns: the supplied names, or `symbol` followed by the
/// one-based column number ("x1", "x2", ...).
///
/// Errors: `InvalidInput` (`<kind> names must match the number of columns`) when the supplied
/// names do not number `count`.
fn column_names(
    names: Option<&[String]>,
    count: usize,
    symbol: &str,
    kind: &str,
) -> Result<Vec<String>> {
    match names {
        None => Ok((1..=count)
            .map(|number| format!("{symbol}{number}"))
            .collect()),
        Some(names) if names.len() == count => Ok(names.to_vec()),
        Some(_) => Err(DesignOptError::InvalidInput(format!(
            "{kind} names must match the number of columns"
        ))),
    }
}

/// Return the distinct selected zero-based columns in increasing order. `None` selects every one
/// of the `count` columns.
///
/// Errors: `InvalidInput` (`<name> must select at least one column`) for an empty selection, and
/// (`<name> must lie below the column count <count>`) for an index at or above `count`.
fn column_selection(indices: Option<&[usize]>, count: usize, name: &str) -> Result<Vec<usize>> {
    let Some(indices) = indices else {
        return Ok((0..count).collect());
    };
    let chosen: BTreeSet<usize> = indices.iter().copied().collect();
    match chosen.last() {
        None => Err(DesignOptError::InvalidInput(format!(
            "{name} must select at least one column"
        ))),
        Some(&last) if last >= count => Err(DesignOptError::InvalidInput(format!(
            "{name} must lie below the column count {count}"
        ))),
        Some(_) => Ok(chosen.into_iter().collect()),
    }
}

/// Check one section prediction: finite means with `rows` rows and `measures` columns and, when
/// `with_deviation` is true, supplied deviations of the same shape that are finite and nonnegative.
///
/// Errors: `Evaluation` (`section predictions must be finite, with one row per query design and one
/// column per measure`) for a wrong shape or a nonfinite value, and (`section standard deviations
/// must be nonnegative`) for a negative deviation. `Numerical` when a band edge, the mean ±2
/// standard deviations, overflows `f64`. Unread deviations are not checked.
fn check_section_prediction(
    prediction: &SectionPrediction,
    rows: usize,
    measures: usize,
    with_deviation: bool,
) -> Result<()> {
    let malformed = || {
        DesignOptError::Evaluation(
            "section predictions must be finite, with one row per query design and one column per measure"
                .into(),
        )
    };
    if prediction.mean.dim() != (rows, measures)
        || prediction.mean.iter().any(|value| !value.is_finite())
    {
        return Err(malformed());
    }
    if let Some(deviation) = prediction
        .standard_deviation
        .as_ref()
        .filter(|_| with_deviation)
    {
        if deviation.dim() != (rows, measures) || deviation.iter().any(|value| !value.is_finite()) {
            return Err(malformed());
        }
        if deviation.iter().any(|&value| value < 0.0) {
            return Err(DesignOptError::Evaluation(
                "section standard deviations must be nonnegative".into(),
            ));
        }
        if prediction
            .mean
            .iter()
            .zip(deviation)
            .any(|(mean, deviation)| {
                !(mean - 2.0 * deviation).is_finite() || !(mean + 2.0 * deviation).is_finite()
            })
        {
            return Err(DesignOptError::Numerical(
                "the section band, mean ±2 standard deviations, overflows f64".into(),
            ));
        }
    }
    Ok(())
}

/// Split a note into lines that fit `available` pixels at the note text size `size`. A line breaks
/// only after a ", " or "; " separator, so a part wider than the line stays whole. `note` is
/// escaped markup; the separators stay at the line ends without their trailing space.
fn wrap_note(note: &str, available: f64, size: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for part in note
        .split_inclusive("; ")
        .flat_map(|part| part.split_inclusive(", "))
    {
        let joined = format!("{line}{part}");
        if !line.is_empty() && text_width(joined.trim_end(), size) > available {
            lines.push(line.trim_end().to_string());
            line = part.to_string();
        } else {
            line = joined;
        }
    }
    lines.push(line.trim_end().to_string());
    lines
}
