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
//!
//! The module also draws two figures of supplied surrogate results. [`cross_validation_svg`]
//! compares held-out predictions with observations, pooled over the folds or with one panel per
//! fold and measure. [`classifier_training_svg`] and [`classifier_training_scene`] split classifier
//! training designs into the group of one class (the positive class) and all other rows, and mark
//! the support vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::diagnostic::{label_check, rgb};
use crate::frame::{
    Handle, LEGEND_ROW, LegendEntry, Shape, Ticks, count_note, draw_legend, legend_rows,
    marker_svg, number, scatter_marker, text_width,
};
use crate::panels::nest;
use crate::style::{BACKGROUND, BLUE, FONT_FAMILY, MUTED_TEXT, NEUTRAL_COLOR, TEXT};
use crate::{
    Axis, Canvas, Decor, DesignOptError, PlotOptions, Result, SvgPlot, invalid, label_markup,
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
/// Text size of the note lines, in pixels.
const NOTE_SIZE: f64 = 12.0;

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

    // Layout: the first column holds the vertical tick labels and axis label, the bottom row the
    // horizontal ones. Other panels leave these bands out, so every data area has one size.
    let gutter = (row_axes
        .iter()
        .map(|&axis| Ticks::new(axis, TICKS, false).max_width())
        .fold(0.0, f64::max)
        + 14.0
        + 26.0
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
        .map(|entry| text_width(&entry.text, 14.0) + 30.0 + 6.0 + 40.0)
        .fold(text_width(&counts, NOTE_SIZE) + 16.0, f64::max);
    let width = grid_width.max(widest_text).ceil();
    let grid_left = ((width - grid_width) / 2.0).floor();
    let legend_layout = legend_rows(&legend, width - 40.0);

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
                    label_markup(&y_names[measure])
                )
            })
            .collect();
        let clause = match kind {
            Some(true) => "; band includes observation noise",
            Some(false) => "; band excludes observation noise",
            None => "",
        };
        let note = format!("maximum band half-width: {}{clause}", widths.join(", "));
        note_lines.extend(wrap_note(&note, width - 24.0));
        let thin: Vec<String> = measures
            .iter()
            .zip(&narrow)
            .filter(|(_, narrow)| **narrow)
            .map(|(&measure, _)| label_markup(&y_names[measure]))
            .collect();
        if !thin.is_empty() {
            let note = format!(
                "band narrower than 2 % of the axis range, hardly visible: {}",
                thin.join(", ")
            );
            note_lines.extend(wrap_note(&note, width - 24.0));
        }
    }
    // One panel shows the note above the panel, as its title; more panels under the grid.
    let note_height = note_lines.len() as f64 * (NOTE_SIZE + 4.0);
    let single = placed.len() == 1;
    let legend_top = 8.0;
    let header = legend_top
        + legend_layout.len() as f64 * LEGEND_ROW
        + 6.0
        + if single { note_height } else { 0.0 };
    let footer = if single { 0.0 } else { note_height } + 22.0;
    let height = (header + grid_height + footer).ceil();

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>Model sections through the training mean</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">"
    );
    svg.push_str("<g font-size=\"14\">");
    draw_legend(
        &mut svg,
        &legend,
        &legend_layout,
        width,
        legend_top,
        Some((radius, opacity)),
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
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{NOTE_SIZE}\" fill=\"{MUTED_TEXT}\">{line}</text>",
            width / 2.0,
            note_top + (index + 1) as f64 * (NOTE_SIZE + 4.0) - 4.0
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
        "<text x=\"8\" y=\"{:.1}\" font-size=\"{NOTE_SIZE}\" fill=\"{MUTED_TEXT}\">{counts}</text></g></svg>",
        height - 7.0,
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
pub(crate) fn column_names(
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
pub(crate) fn column_selection(
    indices: Option<&[usize]>,
    count: usize,
    name: &str,
) -> Result<Vec<usize>> {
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

/// Split a note into lines that fit `available` pixels at the note text size. A line breaks only
/// after a ", " or "; " separator, so a part wider than the line stays whole. `note` is escaped
/// markup; the separators stay at the line ends without their trailing space.
pub(crate) fn wrap_note(note: &str, available: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for part in note
        .split_inclusive("; ")
        .flat_map(|part| part.split_inclusive(", "))
    {
        let joined = format!("{line}{part}");
        if !line.is_empty() && text_width(joined.trim_end(), NOTE_SIZE) > available {
            lines.push(line.trim_end().to_string());
            line = part.to_string();
        } else {
            line = joined;
        }
    }
    lines.push(line.trim_end().to_string());
    lines
}

// Figures of supplied surrogate results. These items use the imports at the top of the module and
// the names below.

use crate::frame::{open_marker_svg, require_linear_scales, spatial_equal_aspect};
use crate::style::{BAD_COLOR, DENSE_SUPPORT_RING_COLOR, GOOD_COLOR};
use crate::{Point3d, Scene3d, SceneLegendEntry, SceneSymbol, escape};
use ndarray::ArrayView1;

/// Training labels of a classifier and the class that the training figures draw as the accepted
/// group.
///
/// Behavior: the rows whose label equals the positive class form the accepted group; all other rows
/// form the rejected group. Equality is `==`, so the numeric labels `-0.0` and `0.0` are one class.
/// The default positive class (`positive_class: None`) is `true` for Boolean labels, the largest
/// label for numeric labels, and the last distinct label in code-point (byte) order for text
/// labels. Numeric or text labels without rows select no class. Both Boolean values are valid
/// classes, also when the labels hold only one of them; a numeric or text class must equal one of
/// the labels.
///
/// Theory: a binary classifier, such as a support-vector machine, predicts one class against all
/// others. A positive decision score predicts the accepted group; for sorted classes this is the
/// larger class, as the default selects. DesignOptPy takes the same rule from the `labels` and
/// `positive_class` arguments of `plot_classifier_training_data_2d` and `_3d`.
#[derive(Clone, Copy, Debug)]
pub enum ClassLabels<'a> {
    /// Boolean labels. `None` selects `true`.
    Boolean {
        /// One label per training row.
        labels: &'a [bool],
        /// Class of the accepted group; `None` selects `true`.
        positive_class: Option<bool>,
    },
    /// Numeric labels, such as `-1` and `1`. `None` selects the largest label. A NaN label is an
    /// input error; infinite labels are classes.
    Numeric {
        /// One label per training row, without NaN.
        labels: &'a [f64],
        /// Class of the accepted group, equal to one of the labels; `None` selects the largest.
        positive_class: Option<f64>,
    },
    /// Text labels, such as `"bad"` and `"good"`. `None` selects the last distinct label in
    /// code-point order.
    Text {
        /// One label per training row.
        labels: &'a [&'a str],
        /// Class of the accepted group, equal to one of the labels; `None` selects the last
        /// distinct label in code-point order.
        positive_class: Option<&'a str>,
    },
}

/// The accepted group of classifier training rows and the legend texts of both groups.
struct TrainingGroups {
    /// True for a row whose label equals the positive class, one entry per training row.
    accepted: Vec<bool>,
    /// Plain legend text of the accepted group.
    accepted_text: String,
    /// Plain legend text of the rejected group.
    rejected_text: String,
}

/// Split classifier training rows into the accepted and the rejected group.
///
/// Inputs: the labels and the number of training rows. Output: the accepted mask and the plain
/// legend texts. The accepted text is `accepted (label: <p>)` for the positive class `p`. The
/// rejected text is `rejected (label: <o>)` with exactly one other distinct label `o` (Boolean
/// labels always name the complementary value), `rejected (other labels)` with two or more, and
/// `rejected (no other label)` with none. Numeric or text labels without rows select no class and
/// give `accepted (no label)` and `rejected (no other label)`. A label reads `true` or `false`, a
/// number as [`number_label`] writes it, and text as itself. Distinct labels are counted with `==`.
///
/// Errors: `InvalidInput` for a label count other than `rows`
/// (`labels must contain one entry per training sample`), a NaN numeric label
/// (`labels must not contain NaN`), and a numeric or text positive class that equals no label
/// (`positive_class must equal one of the training labels`).
fn training_groups(labels: ClassLabels<'_>, rows: usize) -> Result<TrainingGroups> {
    let count = match labels {
        ClassLabels::Boolean { labels, .. } => labels.len(),
        ClassLabels::Numeric { labels, .. } => labels.len(),
        ClassLabels::Text { labels, .. } => labels.len(),
    };
    if count != rows {
        return Err(invalid("labels must contain one entry per training sample"));
    }
    let unknown = || invalid("positive_class must equal one of the training labels");
    // Without rows, numeric and text labels have no class to select.
    let no_class = || TrainingGroups {
        accepted: Vec::new(),
        accepted_text: "accepted (no label)".into(),
        rejected_text: "rejected (no other label)".into(),
    };
    // The rejected group is named by its distinct labels: the one other label, or how many exist.
    let rejected = |others: &[String]| match others {
        [] => "rejected (no other label)".to_string(),
        [other] => format!("rejected (label: {other})"),
        _ => "rejected (other labels)".to_string(),
    };
    let (accepted, positive, rejected_text) = match labels {
        ClassLabels::Boolean {
            labels,
            positive_class,
        } => {
            let chosen = positive_class.unwrap_or(true);
            (
                labels.iter().map(|&label| label == chosen).collect(),
                chosen.to_string(),
                format!("rejected (label: {})", !chosen),
            )
        }
        ClassLabels::Numeric {
            labels,
            positive_class,
        } => {
            if labels.iter().any(|label| label.is_nan()) {
                return Err(invalid("labels must not contain NaN"));
            }
            let chosen = match positive_class {
                Some(class) if labels.contains(&class) => class,
                Some(_) => return Err(unknown()),
                None => match labels.iter().copied().reduce(f64::max) {
                    Some(largest) => largest,
                    None => return Ok(no_class()),
                },
            };
            // Distinct other labels under `==`: sorted with `total_cmp`, then equal neighbors are
            // merged, so `-0.0` and `0.0` count once, as NumPy `unique` counts them.
            let mut others: Vec<f64> = labels
                .iter()
                .copied()
                .filter(|&label| label != chosen)
                .collect();
            others.sort_by(f64::total_cmp);
            others.dedup_by(|a, b| a == b);
            let texts: Vec<String> = others.into_iter().map(number_label).collect();
            (
                labels.iter().map(|&label| label == chosen).collect(),
                number_label(chosen),
                rejected(&texts),
            )
        }
        ClassLabels::Text {
            labels,
            positive_class,
        } => {
            let chosen = match positive_class {
                Some(class) if labels.contains(&class) => class,
                Some(_) => return Err(unknown()),
                // The byte order of UTF-8 text is its code-point order.
                None => match labels.iter().copied().max() {
                    Some(last) => last,
                    None => return Ok(no_class()),
                },
            };
            let others: BTreeSet<&str> = labels
                .iter()
                .copied()
                .filter(|&label| label != chosen)
                .collect();
            let texts: Vec<String> = others.into_iter().map(str::to_string).collect();
            (
                labels.iter().map(|&label| label == chosen).collect(),
                chosen.to_string(),
                rejected(&texts),
            )
        }
    };
    Ok(TrainingGroups {
        accepted,
        accepted_text: format!("accepted (label: {positive})"),
        rejected_text,
    })
}

/// Return the legend text of a numeric class label.
///
/// Input: any non-NaN value. Output: an integral value of magnitude below `1e15` as an integer
/// (`-1`, `2`, and `0` for `-0.0`); any other value as its shortest text that reads back to the same
/// `f64` (`0.5`, `inf`). DesignOptPy writes the same texts for integers and plain decimals; its
/// exponent form can differ (`1e-07` against `1e-7`).
fn number_label(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        // The magnitude is below 1e15, so the conversion is exact.
        format!("{}", value as i64)
    } else {
        format!("{value:?}")
    }
}

/// Check classifier training samples: finite values in exactly `columns` columns.
///
/// Errors: `InvalidInput` (`training samples must be finite with <columns> columns`) otherwise. A
/// matrix without rows is valid.
fn check_training_samples(samples: ArrayView2<'_, f64>, columns: usize) -> Result<()> {
    if samples.ncols() != columns || samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(format!(
            "training samples must be finite with {columns} columns"
        )));
    }
    Ok(())
}

/// Return the support vectors to draw: `None` for none or for a matrix without rows, otherwise the
/// checked rows.
///
/// Errors: `InvalidInput` for rows with another column count than `columns`
/// (`support vectors must have <columns> columns`) and for a nonfinite value
/// (`support vectors must be finite`).
fn support_rows(
    vectors: Option<ArrayView2<'_, f64>>,
    columns: usize,
) -> Result<Option<ArrayView2<'_, f64>>> {
    let Some(vectors) = vectors.filter(|vectors| vectors.nrows() > 0) else {
        return Ok(None);
    };
    if vectors.ncols() != columns {
        return Err(DesignOptError::InvalidInput(format!(
            "support vectors must have {columns} columns"
        )));
    }
    if vectors.iter().any(|value| !value.is_finite()) {
        return Err(invalid("support vectors must be finite"));
    }
    Ok(Some(vectors))
}

/// Draw two-column classifier training designs as the accepted group, the rejected group, and
/// optional support-vector rings.
///
/// Inputs: `samples` holds finite training designs with two columns, one row per sample. `labels`
/// holds one label per row and the positive class (see [`ClassLabels`]). `support_vectors` holds
/// optional finite support vectors with two columns, in the coordinates of `samples`; a matrix
/// without rows counts as none. `options` sets `title`, `x_label`, `y_label`, `width`, `height`,
/// `x_limits`, `y_limits`, `max_points`, and `equal_aspect`, as for [`crate::scatter_svg`].
///
/// Output: an [`SvgPlot`]. The accepted group is drawn as green filled circles, the rejected group
/// as red crosses, and each support vector as a dark grey open ring about 1.8 times the
/// class-marker radius, drawn last. Above 40 samples, the markers and rings are smaller and the
/// rings are lighter, so dense regions stay readable. The legend above the axes names
/// `accepted (label: <p>)`, the rejected text of [`ClassLabels`] (`rejected (label: <o>)`,
/// `rejected (other labels)`, or `rejected (no other label)`), and, when at least one support
/// vector is supplied, `support vector`. Automatic axes include the support vectors. One screen
/// scale on both axes follows `options.equal_aspect`, or, when that is `None`, both axis labels
/// ending with the same unit in parentheses.
///
/// Result signals: `plotted` counts the training rows; `skipped` is zero, because the samples must
/// be finite. The figure ends with the note `training samples shown: N; omitted as nonfinite: 0`.
///
/// Errors: `InvalidInput` for invalid options; an axis scale that is not linear
/// (`this plot draws linear axes only: set x_scale and y_scale to linear`); samples that are not
/// finite with two columns (`training samples must be finite with 2 columns`); the label and
/// positive-class errors (`labels must contain one entry per training sample`,
/// `labels must not contain NaN`, `positive_class must equal one of the training labels`); support
/// vectors with another column count or a nonfinite value (`support vectors must be finite`); more
/// training rows plus support vectors than `max_points`; and a label text that XML cannot hold.
///
/// Theory: the figure shows the data that a classifier learned from; it does not evaluate the
/// accuracy of the classifier. Support vectors are the training rows that define the boundary of a
/// fitted support-vector machine. DesignOptPy draws the same figure with
/// `plot_classifier_training_data_2d`.
///
/// Conversion from a `designopt_surrogate` support-vector classifier (`designopt-plotting` does not
/// depend on it):
///
/// ```text
/// let support = classifier.support_vectors();
/// let plot = classifier_training_svg(
///     samples.view(),
///     ClassLabels::Boolean { labels: &labels, positive_class: None },
///     support.map(|vectors| vectors.view()),
///     &PlotOptions::default(),
/// )?;
/// ```
pub fn classifier_training_svg(
    samples: ArrayView2<'_, f64>,
    labels: ClassLabels<'_>,
    support_vectors: Option<ArrayView2<'_, f64>>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    require_linear_scales(options)?;
    check_training_samples(samples, 2)?;
    let rows = samples.nrows();
    let groups = training_groups(labels, rows)?;
    let support = support_rows(support_vectors, 2)?;
    let support_count = support.map_or(0, |vectors| vectors.nrows());
    if rows
        .checked_add(support_count)
        .is_none_or(|count| count > options.max_points)
    {
        return Err(invalid(
            "training samples and support vectors exceed max_points",
        ));
    }
    label_check(&groups.accepted_text)?;
    label_check(&groups.rejected_text)?;
    // Automatic axes cover the samples and the support vectors.
    let values = |column: usize| {
        let mut values = samples.column(column).to_vec();
        if let Some(vectors) = support {
            values.extend(vectors.column(column));
        }
        values
    };
    let x = Axis::from_values(values(0).into_iter(), options.x_limits);
    let y = Axis::from_values(values(1).into_iter(), options.y_limits);
    let (radius, opacity) = scatter_marker(rows);
    // Dense data get lighter, thinner rings, which scale with the smaller class markers.
    let (ring_color, ring_width) = if rows > 40 {
        (DENSE_SUPPORT_RING_COLOR, 1.0)
    } else {
        (NEUTRAL_COLOR, 1.25)
    };
    let mut legend = vec![
        LegendEntry {
            text: escape(&groups.accepted_text),
            handle: Handle::Marker {
                color: GOOD_COLOR,
                shape: Shape::Circle,
            },
        },
        LegendEntry {
            text: escape(&groups.rejected_text),
            handle: Handle::Marker {
                color: BAD_COLOR,
                shape: Shape::Cross,
            },
        },
    ];
    if support.is_some() {
        legend.push(LegendEntry {
            text: "support vector".into(),
            handle: Handle::OpenMarker {
                color: ring_color,
                shape: Shape::Circle,
                width: ring_width,
            },
        });
    }
    let decor = Decor {
        legend,
        legend_marker: Some((radius, opacity)),
        equal_aspect: spatial_equal_aspect(options),
        items: "training samples",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    // The accepted group first, then the rejected group, then the rings above both.
    for group in [true, false] {
        let (color, shape) = if group {
            (GOOD_COLOR, Shape::Circle)
        } else {
            (BAD_COLOR, Shape::Cross)
        };
        for (row, _) in samples
            .rows()
            .into_iter()
            .zip(&groups.accepted)
            .filter(|(_, accepted)| **accepted == group)
        {
            let (px, py) = canvas.point(row[0], row[1]);
            marker_svg(&mut canvas.svg, shape, px, py, radius, color, opacity);
        }
    }
    if let Some(vectors) = support {
        for row in vectors.rows() {
            let (px, py) = canvas.point(row[0], row[1]);
            open_marker_svg(
                &mut canvas.svg,
                Shape::Circle,
                px,
                py,
                1.8 * radius,
                ring_color,
                ring_width,
                None,
                1.0,
            );
        }
    }
    Ok(canvas.finish(rows, 0))
}

/// Return three-column classifier training designs as scene points: the accepted group, the
/// rejected group, and optional support-vector markers, for composition with a decision-boundary
/// scene.
///
/// Inputs: `samples` holds finite training designs with three columns, one row per sample.
/// `labels` holds one label per row and the positive class (see [`ClassLabels`]).
/// `support_vectors` holds optional finite support vectors with three columns; a matrix without
/// rows counts as none.
///
/// Output: a [`Scene3d`] without title, axis limits, lines, or triangles. Its points are, in this
/// order: one larger grey ([`NEUTRAL_COLOR`]) point per support vector (1.8 times the class-marker
/// radius), the accepted rows as green ([`GOOD_COLOR`]) points, and the rejected rows as red
/// ([`BAD_COLOR`]) points, which [`crate::scene3d_svg`] draws as crosses. Scene points have no
/// open-ring shape: a support point at a training row sorts at the same depth and comes first, so
/// it is drawn below the class marker and shows as a grey ring around it. `Scene3d::legend` holds
/// the accepted and the rejected text of [`ClassLabels`] and, when at least one support vector is
/// supplied, `support vector`, each as a [`SceneSymbol::Point`] entry; the renderer appends the
/// point count of each color.
///
/// Composition: extend the vectors of one scene, for example the triangles of
/// [`crate::candidate_slice_scene`] or [`crate::isosurface_scene`], with these points and legend
/// entries, and render the result with [`crate::scene3d_svg`] and a caller [`crate::Camera3d`].
///
/// Errors: `InvalidInput` for samples that are not finite with three columns
/// (`training samples must be finite with 3 columns`), the label and positive-class errors of
/// [`classifier_training_svg`], support vectors with another column count or a nonfinite value,
/// and a label text that XML cannot hold.
///
/// Theory: see [`classifier_training_svg`]. DesignOptPy draws the same groups with
/// `plot_classifier_training_data_3d`.
pub fn classifier_training_scene(
    samples: ArrayView2<'_, f64>,
    labels: ClassLabels<'_>,
    support_vectors: Option<ArrayView2<'_, f64>>,
) -> Result<Scene3d> {
    check_training_samples(samples, 3)?;
    let groups = training_groups(labels, samples.nrows())?;
    let support = support_rows(support_vectors, 3)?;
    label_check(&groups.accepted_text)?;
    label_check(&groups.rejected_text)?;
    let (radius, _) = scatter_marker(samples.nrows());
    let position = |row: ArrayView1<'_, f64>| [row[0], row[1], row[2]];
    let mut scene = Scene3d::default();
    // Support points come first, so a class point of equal depth is drawn above them.
    if let Some(vectors) = support {
        scene
            .points
            .extend(vectors.rows().into_iter().map(|row| Point3d {
                position: position(row),
                color: NEUTRAL_COLOR,
                radius: 1.8 * radius,
            }));
    }
    for (group, color) in [(true, GOOD_COLOR), (false, BAD_COLOR)] {
        scene.points.extend(
            samples
                .rows()
                .into_iter()
                .zip(&groups.accepted)
                .filter(|(_, accepted)| **accepted == group)
                .map(|(row, _)| Point3d {
                    position: position(row),
                    color,
                    radius,
                }),
        );
    }
    scene.legend.push(SceneLegendEntry {
        label: groups.accepted_text,
        color: GOOD_COLOR,
        symbol: SceneSymbol::Point,
    });
    scene.legend.push(SceneLegendEntry {
        label: groups.rejected_text,
        color: BAD_COLOR,
        symbol: SceneSymbol::Point,
    });
    if support.is_some() {
        scene.legend.push(SceneLegendEntry {
            label: "support vector".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::Point,
        });
    }
    Ok(scene)
}
