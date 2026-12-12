//! SVG plots of supplied data, sampled contours and isosurfaces, and candidate region slices.

use super::scalars::checked_extract;
use super::{BooleanArray1, PyDesignBox, RealArray1, RealArray2, RealArrayDyn, native_error};
use designopt_plotting::*;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::PathBuf;

/// Parse the `figure` dict into [`FigureOptions`]: title, width class, size, text sizes, and work
/// limit.
///
/// An omitted key keeps its default. `column` (`"full"` or `"single"`) selects the width class:
/// `"single"` starts from the golden landscape figure of one column, with its size table (see
/// [`FigureOptions::with_shape`]); the other keys then replace its values. `figure_size` (`[width, height]`, two finite positive values)
/// and `figure_size_units` (`"px"`, `"pt"`, `"in"`, `"cm"`, `"mm"`; default `"px"`) set `width`
/// and `height` at 100 pixels per inch. `figure_size` with `width` or `height` is an error, and so
/// is `figure_size_units` without `figure_size`. Errors are `ValueError` for values and an unknown
/// key, and `TypeError` for kinds.
pub(super) fn figure_options(figure: Option<&Bound<'_, PyDict>>) -> PyResult<FigureOptions> {
    let Some(figure) = figure else {
        return Ok(FigureOptions::default());
    };
    let mut result = match figure.get_item("column")? {
        Some(value) => FigureOptions::with_shape(
            style::FigureShape::GoldenLandscape,
            super::plotting_sso::figure_column(&value)?,
        ),
        None => FigureOptions::default(),
    };
    let mut figure_size: Option<[f64; 2]> = None;
    let mut figure_units: Option<LengthUnit> = None;
    let mut pixel_size_given = false;
    for (key, value) in figure {
        match key.extract::<String>()?.as_str() {
            "column" => {}
            "title" => result.title = value.extract()?,
            "width" => {
                result.width = checked_extract(&value)?;
                pixel_size_given = true;
            }
            "height" => {
                result.height = checked_extract(&value)?;
                pixel_size_given = true;
            }
            "max_points" => result.max_points = checked_extract(&value)?,
            "text_font_size" => result.text_font_size = checked_extract(&value)?,
            "axes_font_size" => result.axes_font_size = checked_extract(&value)?,
            "label_font_size" => result.label_font_size = checked_extract(&value)?,
            "title_font_size" => result.title_font_size = checked_extract(&value)?,
            "legend_font_size" => result.legend_font_size = checked_extract(&value)?,
            "interpreter" => {
                let name: String = checked_extract(&value)?;
                result.interpreter = TextInterpreter::from_name(&name)
                    .ok_or_else(|| PyValueError::new_err("interpreter must be tex or none"))?;
            }
            "figure_size" => figure_size = Some(checked_extract(&value)?),
            "figure_size_units" => {
                let name: String = checked_extract(&value)?;
                figure_units = Some(LengthUnit::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err("figure_size_units must be px, pt, in, cm, or mm")
                })?);
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown figure option: {name}"
                )));
            }
        }
    }
    match (figure_size, figure_units) {
        (Some(_), _) if pixel_size_given => {
            return Err(PyValueError::new_err(
                "figure_size cannot be combined with width or height",
            ));
        }
        (Some(size), units) => result
            .set_figure_size(size, units.unwrap_or_default())
            .map_err(native_error)?,
        (None, Some(_)) => {
            return Err(PyValueError::new_err("figure_size_units needs figure_size"));
        }
        (None, None) => {}
    }
    Ok(result)
}

/// Parse the `axes` dict into [`AxesOptions`]: labels, limits, aspect, scales, and legend columns.
///
/// An omitted key keeps its default. `legend_columns` (a positive integer or None) sets the
/// legend columns of `diagnostic_svg`. `x_scale` and `y_scale` take `"linear"`, `"log"`, or
/// `"symlog"`. A `"symlog"` axis needs its finite positive threshold in `x_linear_threshold` or
/// `y_linear_threshold` (the Matplotlib `linthresh`). A threshold with another scale is an error,
/// so no key is silently ignored. Errors are `ValueError` for values and an unknown key, and
/// `TypeError` for kinds.
pub(super) fn axes_options(axes: Option<&Bound<'_, PyDict>>) -> PyResult<AxesOptions> {
    let mut result = AxesOptions::default();
    let Some(axes) = axes else {
        return Ok(result);
    };
    let mut scales: [Option<String>; 2] = [None, None];
    let mut thresholds: [Option<f64>; 2] = [None, None];
    for (key, value) in axes {
        match key.extract::<String>()?.as_str() {
            "x_label" => result.x_label = value.extract()?,
            "y_label" => result.y_label = value.extract()?,
            "x_limits" => result.x_limits = checked_extract(&value)?,
            "y_limits" => result.y_limits = checked_extract(&value)?,
            "equal_aspect" => result.equal_aspect = value.extract()?,
            "legend_columns" => result.legend_columns = checked_extract(&value)?,
            "x_scale" => scales[0] = Some(checked_extract(&value)?),
            "y_scale" => scales[1] = Some(checked_extract(&value)?),
            "x_linear_threshold" => thresholds[0] = Some(checked_extract(&value)?),
            "y_linear_threshold" => thresholds[1] = Some(checked_extract(&value)?),
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown axes option: {name}"
                )));
            }
        }
    }
    let [x_scale, y_scale] = scales;
    result.x_scale = axis_scale("x", x_scale.as_deref(), thresholds[0])?;
    result.y_scale = axis_scale("y", y_scale.as_deref(), thresholds[1])?;
    Ok(result)
}

/// Combine the scale name and the optional threshold of one axis (`axis` is "x" or "y").
///
/// Inputs: the `{axis}_scale` text (`None` is linear) and the `{axis}_linear_threshold` value.
/// Output: `Linear`, `Log`, or `SymmetricLog` with the threshold. A `"symlog"` scale without a
/// threshold, a threshold with another scale, and an unknown name raise `ValueError`.
fn axis_scale(axis: &str, scale: Option<&str>, threshold: Option<f64>) -> PyResult<AxisScale> {
    match (scale, threshold) {
        (None | Some("linear"), None) => Ok(AxisScale::Linear),
        (Some("log"), None) => Ok(AxisScale::Log),
        (Some("symlog"), Some(linear_threshold)) => {
            Ok(AxisScale::SymmetricLog { linear_threshold })
        }
        (Some("symlog"), None) => Err(PyValueError::new_err(format!(
            "{axis}_scale symlog needs {axis}_linear_threshold"
        ))),
        (None | Some("linear" | "log"), Some(_)) => Err(PyValueError::new_err(format!(
            "{axis}_linear_threshold needs {axis}_scale symlog"
        ))),
        (Some(_), _) => Err(PyValueError::new_err(format!(
            "{axis}_scale must be linear, log, or symlog"
        ))),
    }
}

/// Parse the sampled-field `limits`: `max_nodes`, `max_cell_levels`, and `max_primitives`, each 1000000 by
/// default.
pub(super) fn field_limits(options: Option<&Bound<'_, PyDict>>) -> PyResult<FieldLimits> {
    let mut result = FieldLimits::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "max_nodes" => result.max_nodes = checked_extract(&value)?,
                "max_cell_levels" => result.max_cell_levels = checked_extract(&value)?,
                "max_primitives" => result.max_primitives = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown field limit: {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}

/// Raise `ValueError` for a record key outside `allowed`, before any plotting work.
pub(super) fn check_keys(record: &Bound<'_, PyDict>, allowed: &[&str]) -> PyResult<()> {
    for key in record.keys() {
        let key: String = key.extract()?;
        if !allowed.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown plotting field: {key}"
            )));
        }
    }
    Ok(())
}
/// Return a required record value; a missing key raises `ValueError`.
pub(super) fn required<'py>(record: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    record
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing plotting field: {key}")))
}
/// Parse a coordinate order: "as-provided", "strictly-increasing", or "nondecreasing".
///
/// No plot sorts the coordinates.
fn coordinate_order(value: &str) -> PyResult<CoordinateOrder> {
    match designopt_core::choice!(
        value,
        ["as-provided", "strictly-increasing", "nondecreasing"]
    ) {
        Some("as-provided") => Ok(CoordinateOrder::AsProvided),
        Some("strictly-increasing") => Ok(CoordinateOrder::StrictlyIncreasing),
        Some("nondecreasing") => Ok(CoordinateOrder::Nondecreasing),
        _ => Err(PyValueError::new_err(
            "order must be as-provided, strictly-increasing, or nondecreasing",
        )),
    }
}
/// Copy a matrix of `N` columns into point records; a nonfinite value stays as a missing value.
fn matrix_rows<const N: usize>(array: RealArray2) -> PyResult<Vec<[f64; N]>> {
    if array.0.ncols() != N {
        return Err(PyValueError::new_err(format!(
            "expected {N} matrix columns"
        )));
    }
    Ok(array
        .0
        .rows()
        .into_iter()
        .map(|row| std::array::from_fn(|index| row[index]))
        .collect())
}

/// An SVG document with the counts of drawn and omitted items.
#[pyclass(name = "SvgPlot", frozen, module = "designoptrs")]
pub(super) struct PySvgPlot {
    pub(super) inner: SvgPlot,
}
#[pymethods]
impl PySvgPlot {
    /// Return the self-contained SVG text.
    #[getter]
    fn svg(&self) -> &str {
        &self.inner.svg
    }
    /// Return the number of finite items drawn.
    ///
    /// Explicit axis clipping can hide a drawn item. The count includes every finite surface triangle,
    /// written or culled: the culled back faces of `hidden_back_faces` belong to drawn surfaces.
    #[getter]
    fn plotted(&self) -> usize {
        self.inner.plotted
    }
    /// Return the number of omitted items.
    ///
    /// An item is omitted when a required value is nonfinite, or zero or negative on a logarithmic axis.
    /// A figure can still draw such an item as reference geometry without the missing value, as
    /// `truss_diagnostic_svg` does. The count infers no convergence or feasibility.
    #[getter]
    fn skipped(&self) -> usize {
        self.inner.skipped
    }
    /// Return the number of surface triangles that `plotted` counts but the document does not write.
    ///
    /// These are the back faces of closed translucent surfaces, which nearer front faces of the same surface
    /// always cover (back-face culling). The count is zero for a figure without such surfaces.
    #[getter]
    fn hidden_back_faces(&self) -> usize {
        self.inner.hidden_back_faces
    }
    /// Write the SVG text to `path`; the parent folder must exist, and a failure raises `OSError`.
    fn write(&self, path: PathBuf) -> PyResult<()> {
        self.inner.write(path).map_err(native_error)
    }
    /// Return a copy whose SVG embeds the CMU Serif glyphs that its text uses.
    ///
    /// A figure names its fonts only, so a viewer without CMU Serif shows a fallback font. The copy holds one
    /// `@font-face` rule per used face (Roman, Italic) with only the used glyphs, so every viewer shows CMU Serif.
    /// A typical figure grows by about 20 to 40 kB. The counts stay the same. Raises `ValueError` for a text that
    /// does not start with an `<svg` element.
    fn with_embedded_font(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.with_embedded_font().map_err(native_error)?,
        })
    }
    /// Return a copy with an accessible name and description that state what the figure shows.
    ///
    /// A figure names itself from its title or axis labels, which state the topic but not the result. A
    /// non-empty `title` replaces the name, the root `<title>`. A non-empty `description` becomes a `<desc>`
    /// element that a screen reader reads with the name. Both are plain text on one line. The drawing and the
    /// counts stay the same. Raises `ValueError` for a line break or a character that XML 1.0 forbids, for a
    /// figure that already has a description, and for a text that is not a generated SVG document.
    #[pyo3(signature = (title="", description=""))]
    fn with_description(&self, title: &str, description: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .with_description(title, description)
                .map_err(native_error)?,
        })
    }
}

/// Draw a scatter plot of two-column point rows, with optional Boolean labels.
///
/// A nonfinite row is skipped and counted.
#[pyfunction(name="scatter_svg",signature=(points,*,labels=None,figure=None,axes=None))]
fn py_scatter(
    points: RealArray2,
    labels: Option<BooleanArray1>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let labels = labels.map(|v| v.0.to_vec());
    Ok(PySvgPlot {
        inner: scatter_svg(
            points.as_array(),
            labels.as_deref(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw a scatter plot of two-column point rows with one `[r, g, b]` integer color per row.
///
/// Optional `categories` records `{"color": [r, g, b], "label": str}` name the row colors in a legend.
#[pyfunction(name="scatter_svg_colored",signature=(points,colors,*,categories=None,figure=None,axes=None))]
fn py_colored(
    points: RealArray2,
    colors: &Bound<'_, PyAny>,
    categories: Option<Vec<Bound<'_, PyDict>>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut named = Vec::new();
    for record in categories.unwrap_or_default() {
        check_keys(&record, &["color", "label"])?;
        named.push(ColorCategory {
            color: checked_extract(&required(&record, "color")?)?,
            label: required(&record, "label")?.extract()?,
        });
    }
    Ok(PySvgPlot {
        inner: scatter_svg_colored(
            points.as_array(),
            &checked_extract::<Vec<[u8; 3]>>(colors)?,
            &named,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw a history line of one value per zero-based index; a missing value breaks the line.
#[pyfunction(name="history_svg",signature=(values,*,figure=None,axes=None))]
fn py_history(
    values: RealArray1,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: history_svg(
            &values.0.to_vec(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw values against their coordinates, in the given order.
///
/// `order` is "strictly-increasing" (default), "nondecreasing", or "as-provided".
/// `line` is "line" (straight segments, default), "stairs" (each value holds
/// until the next record), or "stem" (a stem from zero to each value). With a logarithmic axis of
/// `axes`, a zero or negative value has no position: it is omitted and counted in `skipped`.
#[pyfunction(name="history_xy_svg",signature=(coordinates,values,*,order="strictly-increasing",line="line",figure=None,axes=None))]
fn py_history_xy(
    coordinates: RealArray1,
    values: RealArray1,
    order: &str,
    line: &str,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let order = match designopt_core::choice!(order, ["strictly-increasing", "nondecreasing"]) {
        Some("strictly-increasing") => HistoryOrder::StrictlyIncreasing,
        Some("nondecreasing") => HistoryOrder::Nondecreasing,
        _ => {
            return Err(PyValueError::new_err(
                "history order must be strictly-increasing or nondecreasing",
            ));
        }
    };
    let line = HistoryLine::from_name(line)
        .ok_or_else(|| PyValueError::new_err("history line must be line, stairs, or stem"))?;
    Ok(PySvgPlot {
        inner: history_xy_svg(
            &coordinates.0.to_vec(),
            &values.0.to_vec(),
            order,
            line,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw one closed interval per index from `lower` and `upper`.
///
/// An interval with a missing bound is skipped and counted.
#[pyfunction(name="intervals_svg",signature=(lower,upper,*,figure=None,axes=None))]
fn py_intervals(
    lower: RealArray1,
    upper: RealArray1,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: intervals_svg(
            &lower.0.to_vec(),
            &upper.0.to_vec(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw two-dimensional boxes, one per row of `lower` and `upper`.
#[pyfunction(name="boxes_svg",signature=(lower,upper,*,figure=None,axes=None))]
fn py_boxes(
    lower: RealArray2,
    upper: RealArray2,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: boxes_svg(
            lower.as_array(),
            upper.as_array(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw sampled cells shaped y-by-x with a numerical color key.
///
/// `color_label` names the scalar and its units.
#[pyfunction(name="heatmap_svg",signature=(x_edges,y_edges,values,*,color_label="",figure=None,axes=None))]
fn py_heatmap(
    x_edges: RealArray1,
    y_edges: RealArray1,
    values: RealArray2,
    color_label: &str,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: heatmap_svg(
            &x_edges.0.to_vec(),
            &y_edges.0.to_vec(),
            values.as_array(),
            color_label,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}

/// Draw a diagnostic plot of labeled series, bands, and reference lines.
///
/// Each `series` dict holds `points` (two columns), `label`, `color` ([r, g, b]), `style` ("line" by default,
/// "scatter", "line-and-markers", or "bar", a line 4 points wide with flat ends), `order` (default "as-provided"), `dashed`, and `marker`, a marker shape
/// name such as "cross" for a "scatter" series (default: the shape of the series index). Each `bands` dict holds
/// `values` (`[x, lower, upper]` rows), `label`, `color`, and `order`. Each `references` dict holds `axis`
/// ("x" or "y"), `value`, `label`, and `color`. `note` (markup, at most 4096 bytes) is drawn
/// centered below the plot; an empty note draws nothing. An unknown key raises `ValueError`.
#[pyfunction(name="diagnostic_svg",signature=(series,*,bands=None,references=None,figure=None,axes=None,note=""))]
fn py_diagnostic(
    series: Vec<Bound<'_, PyDict>>,
    bands: Option<Vec<Bound<'_, PyDict>>>,
    references: Option<Vec<Bound<'_, PyDict>>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
    note: &str,
) -> PyResult<PySvgPlot> {
    let mut native_series = Vec::new();
    let mut native_bands = Vec::new();
    let mut native_references = Vec::new();
    for (index, record) in series.into_iter().enumerate() {
        check_keys(
            &record,
            &[
                "label", "points", "color", "style", "order", "dashed", "marker",
            ],
        )?;
        let label = record
            .get_item("label")?
            .map(|v| v.extract::<String>())
            .transpose()?
            .unwrap_or_default();
        let color = record
            .get_item("color")?
            .map(|v| checked_extract(&v))
            .transpose()?
            .unwrap_or_else(|| style::item_color(index));
        let dashed = record
            .get_item("dashed")?
            .map(|v| v.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        let order = coordinate_order(
            &record
                .get_item("order")?
                .map(|v| v.extract::<String>())
                .transpose()?
                .unwrap_or_else(|| "as-provided".into()),
        )?;
        let style = match record
            .get_item("style")?
            .map(|v| v.extract::<String>())
            .transpose()?
            .as_deref()
            .unwrap_or("line")
        {
            "line" => SeriesStyle::Line(order),
            "scatter" => SeriesStyle::Scatter,
            "line-and-markers" => SeriesStyle::LineAndMarkers(order),
            "bar" => SeriesStyle::Bar,
            _ => {
                return Err(PyValueError::new_err(
                    "style must be line, scatter, line-and-markers, or bar",
                ));
            }
        };
        let style = match record
            .get_item("marker")?
            .map(|v| v.extract::<String>())
            .transpose()?
        {
            None => style,
            Some(name) => match (style, style::MarkerShape::from_name(&name)) {
                (SeriesStyle::Scatter, Some(shape)) => SeriesStyle::ScatterShape(shape),
                (SeriesStyle::Scatter, None) => {
                    return Err(PyValueError::new_err(format!(
                        "unknown marker shape {name:?}"
                    )));
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "marker applies only to a scatter series",
                    ));
                }
            },
        };
        native_series.push(Series2d {
            label,
            color,
            style,
            points: matrix_rows(required(&record, "points")?.extract()?)?,
            dashed,
        });
    }
    for record in bands.unwrap_or_default() {
        check_keys(&record, &["label", "values", "color", "order"])?;
        native_bands.push(Band2d {
            label: record
                .get_item("label")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default(),
            color: record
                .get_item("color")?
                .map(|v| checked_extract(&v))
                .transpose()?
                .unwrap_or(style::BLUE),
            order: coordinate_order(
                &record
                    .get_item("order")?
                    .map(|v| v.extract::<String>())
                    .transpose()?
                    .unwrap_or_else(|| "as-provided".into()),
            )?,
            values: matrix_rows(required(&record, "values")?.extract()?)?,
        });
    }
    for record in references.unwrap_or_default() {
        check_keys(&record, &["axis", "value", "label", "color"])?;
        let value = checked_extract(&required(&record, "value")?)?;
        let label = record
            .get_item("label")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or_default();
        let color = record
            .get_item("color")?
            .map(|v| checked_extract(&v))
            .transpose()?
            .unwrap_or(style::NEUTRAL_COLOR);
        native_references.push(
            match designopt_core::choice!(
                required(&record, "axis")?.extract::<String>()?.as_str(),
                ["x", "y"]
            ) {
                Some("x") => ReferenceLine::Vertical {
                    value,
                    label,
                    color,
                },
                Some("y") => ReferenceLine::Horizontal {
                    value,
                    label,
                    color,
                },
                _ => return Err(PyValueError::new_err("reference axis must be x or y")),
            },
        );
    }
    Ok(PySvgPlot {
        inner: diagnostic_svg_with_note(
            &native_series,
            &native_bands,
            &native_references,
            &figure_options(figure)?,
            &axes_options(axes)?,
            note,
        )
        .map_err(native_error)?,
    })
}

/// Contour segments of sampled level sets.
///
/// They describe a piecewise-linear interpolant, not an exact model boundary.
#[pyclass(name = "ContourData", frozen, module = "designoptrs")]
pub(super) struct PyContourData {
    pub(super) inner: ContourData,
}
#[pymethods]
impl PyContourData {
    /// Return a new list of segment dicts, with the level and the two endpoints, in generation order.
    #[getter]
    fn segments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let output = PyList::empty(py);
        for segment in &self.inner.segments {
            let item = PyDict::new(py);
            item.set_item("level", segment.level)?;
            item.set_item("points", segment.points)?;
            output.append(item)?;
        }
        Ok(output)
    }
    /// Return the number of grid cells omitted because a sampled corner was nonfinite.
    #[getter]
    fn skipped_cells(&self) -> usize {
        self.inner.skipped_cells
    }
    /// Draw the contours as an `SvgPlot`.
    #[pyo3(signature=(*,color_label="",figure=None,axes=None))]
    fn svg(
        &self,
        color_label: &str,
        figure: Option<&Bound<'_, PyDict>>,
        axes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PySvgPlot> {
        Ok(PySvgPlot {
            inner: contour_svg(
                &self.inner,
                color_label,
                &figure_options(figure)?,
                &axes_options(axes)?,
            )
            .map_err(native_error)?,
        })
    }
}
/// Isosurface triangles of sampled level sets; they describe an interpolant, not exact model normals.
#[pyclass(name = "IsosurfaceData", frozen, module = "designoptrs")]
pub(super) struct PyIsosurfaceData {
    pub(super) inner: IsosurfaceData,
}
#[pymethods]
impl PyIsosurfaceData {
    /// Return a new list of triangle dicts, with the level and three finite vertices.
    #[getter]
    fn triangles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let output = PyList::empty(py);
        for triangle in &self.inner.triangles {
            let item = PyDict::new(py);
            item.set_item("level", triangle.level)?;
            item.set_item("points", triangle.points)?;
            output.append(item)?;
        }
        Ok(output)
    }
    /// Return the number of voxels omitted because a corner sample was nonfinite.
    #[getter]
    fn skipped_cells(&self) -> usize {
        self.inner.skipped_cells
    }
}
/// Return the coordinates where sampled `values` cross `level` along increasing `x`.
///
/// No crossing spans a missing value. `limits` takes the `contours_2d` field limits.
#[pyfunction(name="level_crossings_1d",signature=(x,values,level,*,limits=None))]
fn py_crossings(
    x: RealArray1,
    values: RealArray1,
    #[pyo3(from_py_with=checked_extract)] level: f64,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<f64>> {
    level_crossings_1d(
        &x.0.to_vec(),
        &values.0.to_vec(),
        level,
        &field_limits(limits)?,
    )
    .map_err(native_error)
}
/// Return the `ContourData` of a y-by-x grid of values at the given levels.
///
/// Each cell has a fixed triangulation. `limits` (the field limits) holds `max_nodes` (supplied values),
/// `max_cell_levels` (cells times levels), and `max_primitives` (generated segments, triangles, or crossings),
/// each at least 1 and 1000000 by default. An unknown key raises `ValueError`.
#[pyfunction(name="contours_2d",signature=(x,y,values,levels,*,limits=None))]
fn py_contours(
    x: RealArray1,
    y: RealArray1,
    values: RealArray2,
    levels: RealArray1,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyContourData> {
    Ok(PyContourData {
        inner: contours_2d(
            &x.0.to_vec(),
            &y.0.to_vec(),
            values.as_array(),
            &levels.0.to_vec(),
            &field_limits(limits)?,
        )
        .map_err(native_error)?,
    })
}
/// Return the `IsosurfaceData` of a z-by-y-by-x grid of values at the given levels.
///
/// Voxels with a missing value are omitted and counted. `limits` takes the `contours_2d` field limits.
#[pyfunction(name="isosurfaces_3d",signature=(x,y,z,values,levels,*,limits=None))]
fn py_isosurfaces(
    x: RealArray1,
    y: RealArray1,
    z: RealArray1,
    values: RealArrayDyn,
    levels: RealArray1,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyIsosurfaceData> {
    let values = values
        .0
        .into_dimensionality::<ndarray::Ix3>()
        .map_err(|_| PyValueError::new_err("values must have shape [z,y,x]"))?;
    Ok(PyIsosurfaceData {
        inner: isosurfaces_3d(
            &x.0.to_vec(),
            &y.0.to_vec(),
            &z.0.to_vec(),
            values.view(),
            &levels.0.to_vec(),
            &field_limits(limits)?,
        )
        .map_err(native_error)?,
    })
}
/// Combine plots into one SVG grid with `columns` columns.
#[pyfunction(name="svg_grid",signature=(plots,columns))]
fn py_grid(
    plots: Vec<PyRef<'_, PySvgPlot>>,
    #[pyo3(from_py_with=checked_extract)] columns: usize,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: svg_grid(
            &plots
                .iter()
                .map(|plot| plot.inner.clone())
                .collect::<Vec<_>>(),
            columns,
        )
        .map_err(native_error)?,
    })
}
/// Draw a scatter matrix: one panel per pair of variables, under one shared item limit.
///
/// `pairs` is "full" (every pair, both orders, with diagonal histograms), "lower-triangle" (each
/// pair once, with diagonal histograms), or "measure-variable" (each measure against each design
/// variable). `measure_count` trailing columns are measures, at least 1 for "measure-variable";
/// the square layouts tint the panels of a measure against a design variable. Optional `good`
/// labels the samples; optional `box_lower` and `box_upper` draw a projected box.
#[pyfunction(name="scatter_matrix_svg",signature=(samples,labels,*,pairs="full",measure_count=0,good=None,box_lower=None,box_upper=None,figure=None,axes=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Samples, names, classes, box bounds, layout, and options are distinct Python inputs."
)]
fn py_scatter_matrix(
    samples: RealArray2,
    labels: Vec<String>,
    pairs: &str,
    #[pyo3(from_py_with=checked_extract)] measure_count: usize,
    good: Option<BooleanArray1>,
    box_lower: Option<RealArray1>,
    box_upper: Option<RealArray1>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let pairs = match designopt_core::choice!(pairs, ["full", "lower-triangle", "measure-variable"])
    {
        Some("full") => MatrixPairs::Full,
        Some("lower-triangle") => MatrixPairs::LowerTriangle,
        Some("measure-variable") => MatrixPairs::MeasureVariable,
        _ => {
            return Err(PyValueError::new_err(
                "pairs must be full, lower-triangle, or measure-variable",
            ));
        }
    };
    let good = good.map(|values| values.0.to_vec());
    let bounds = match (box_lower, box_upper) {
        (Some(low), Some(high)) => Some((low.0.to_vec(), high.0.to_vec())),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "box_lower and box_upper must be given together",
            ));
        }
    };
    Ok(PySvgPlot {
        inner: scatter_matrix_svg(
            samples.as_array(),
            &labels,
            good.as_deref(),
            bounds
                .as_ref()
                .map(|(low, high)| (low.as_slice(), high.as_slice())),
            &MatrixLayout {
                pairs,
                measure_count,
            },
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw a finite ellipse as a polygon of `segments` chords (default 64).
///
/// The count sets only the display resolution.
#[pyfunction(name="ellipse_svg",signature=(center,radii,*,rotation_degrees=0.0,segments=64,figure=None,axes=None))]
fn py_ellipse(
    center: &Bound<'_, PyAny>,
    radii: &Bound<'_, PyAny>,
    #[pyo3(from_py_with=checked_extract)] rotation_degrees: f64,
    #[pyo3(from_py_with=checked_extract)] segments: usize,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: ellipse_svg(
            checked_extract(center)?,
            checked_extract(radii)?,
            rotation_degrees,
            segments,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw two objective columns of a population, with optional integer ranks.
///
/// The plot computes no dominance or feasibility.
#[pyfunction(name="population_svg",signature=(objectives,x_objective,y_objective,*,ranks=None,figure=None,axes=None))]
fn py_population(
    objectives: RealArray2,
    #[pyo3(from_py_with=checked_extract)] x_objective: usize,
    #[pyo3(from_py_with=checked_extract)] y_objective: usize,
    ranks: Option<&Bound<'_, PyAny>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let ranks = ranks.map(checked_extract::<Vec<usize>>).transpose()?;
    Ok(PySvgPlot {
        inner: population_svg(
            objectives.as_array(),
            x_objective,
            y_objective,
            ranks.as_deref(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw predicted against observed values, with optional standard deviations as error bars.
#[pyfunction(name="surrogate_svg",signature=(observed,predicted,*,standard_deviation=None,figure=None,axes=None))]
fn py_surrogate(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: Option<RealArray1>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let deviations = standard_deviation.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: surrogate_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            deviations.as_deref(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw the residual (prediction minus observation) against the observation, with optional deviations.
#[pyfunction(name="surrogate_residual_svg",signature=(observed,predicted,*,standard_deviation=None,figure=None,axes=None))]
fn py_surrogate_residual(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: Option<RealArray1>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let deviations = standard_deviation.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: surrogate_residual_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            deviations.as_deref(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}
/// Return the two entries of an optional pair of option mappings; None gives two None entries.
fn option_pair<'py>(
    entries: Option<Vec<Option<Bound<'py, PyDict>>>>,
    name: &str,
) -> PyResult<[Option<Bound<'py, PyDict>>; 2]> {
    entries
        .unwrap_or_else(|| vec![None, None])
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must hold two entries")))
}
/// Draw the identity view and the residual view of a surrogate side by side, under `title`.
///
/// The statistics of the `surrogate_svg` note appear once, below both panels. The standard deviations are
/// drawn in the residual view only. `panels` holds the figure options of the left and the right panel, with
/// their panel titles, and `axes` their axes options; each is None or a sequence of two entries, and a None
/// entry keeps the defaults. The unit of the note is that of the left vertical-axis label.
#[pyfunction(name="surrogate_validation_svg",signature=(observed,predicted,*,standard_deviation=None,title="",panels=None,axes=None))]
fn py_surrogate_validation(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: Option<RealArray1>,
    title: &str,
    panels: Option<Vec<Option<Bound<'_, PyDict>>>>,
    axes: Option<Vec<Option<Bound<'_, PyDict>>>>,
) -> PyResult<PySvgPlot> {
    let deviations = standard_deviation.map(|values| values.0.to_vec());
    let [left, right] = option_pair(panels, "panels")?;
    let panels = [
        figure_options(left.as_ref())?,
        figure_options(right.as_ref())?,
    ];
    let [left, right] = option_pair(axes, "axes")?;
    let axes = [axes_options(left.as_ref())?, axes_options(right.as_ref())?];
    Ok(PySvgPlot {
        inner: surrogate_validation_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            deviations.as_deref(),
            title,
            [&panels[0], &panels[1]],
            [&axes[0], &axes[1]],
        )
        .map_err(native_error)?,
    })
}
/// Draw the coverage calibration curve of Gaussian predictions: observed against nominal coverage.
#[pyfunction(name="surrogate_calibration_svg",signature=(observed,predicted,standard_deviation,*,figure=None))]
fn py_surrogate_calibration(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: RealArray1,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: surrogate_calibration_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            &standard_deviation.0.to_vec(),
            &figure_options(figure)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw the lower and upper bound of each variable of a box sequence in stacked panels.
#[pyfunction(name="box_history_svg",signature=(lower,upper,names,*,coordinates=None,coordinate_label=None,coordinate_limits=None,figure=None))]
fn py_box_history(
    lower: RealArray2,
    upper: RealArray2,
    names: Vec<String>,
    coordinates: Option<RealArray1>,
    coordinate_label: Option<String>,
    #[pyo3(from_py_with = checked_extract)] coordinate_limits: Option<(f64, f64)>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let coordinates = coordinates.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: box_history_svg(
            lower.as_array(),
            upper.as_array(),
            &names,
            coordinates.as_deref(),
            coordinate_label.as_deref(),
            coordinate_limits,
            &figure_options(figure)?,
        )
        .map_err(native_error)?,
    })
}

/// Register the plotting bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCandidateSliceData>()?;
    module.add_function(wrap_pyfunction!(py_candidate_slice, module)?)?;
    module.add_class::<PySvgPlot>()?;
    module.add_class::<PyContourData>()?;
    module.add_class::<PyIsosurfaceData>()?;
    module.add_function(wrap_pyfunction!(py_scatter, module)?)?;
    module.add_function(wrap_pyfunction!(py_colored, module)?)?;
    module.add_function(wrap_pyfunction!(py_history, module)?)?;
    module.add_function(wrap_pyfunction!(py_history_xy, module)?)?;
    module.add_function(wrap_pyfunction!(py_intervals, module)?)?;
    module.add_function(wrap_pyfunction!(py_boxes, module)?)?;
    module.add_function(wrap_pyfunction!(py_heatmap, module)?)?;
    module.add_function(wrap_pyfunction!(py_diagnostic, module)?)?;
    module.add_function(wrap_pyfunction!(py_crossings, module)?)?;
    module.add_function(wrap_pyfunction!(py_contours, module)?)?;
    module.add_function(wrap_pyfunction!(py_isosurfaces, module)?)?;
    module.add_function(wrap_pyfunction!(py_grid, module)?)?;
    module.add_function(wrap_pyfunction!(py_scatter_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(py_ellipse, module)?)?;
    module.add_function(wrap_pyfunction!(py_population, module)?)?;
    module.add_function(wrap_pyfunction!(py_surrogate, module)?)?;
    module.add_function(wrap_pyfunction!(py_surrogate_residual, module)?)?;
    module.add_function(wrap_pyfunction!(py_surrogate_validation, module)?)?;
    module.add_function(wrap_pyfunction!(py_surrogate_calibration, module)?)?;
    module.add_function(wrap_pyfunction!(py_box_history, module)?)?;
    module.add_function(wrap_pyfunction!(py_component_boxes, module)?)?;
    module.add_function(wrap_pyfunction!(py_component_regions, module)?)?;
    Ok(())
}

/// Parse the `style` mapping of the component figures into `ComponentPlotOptions`.
///
/// Keys: `overlay` (bool, default False: one panel per component), `columns` (panels per row of
/// the tiles, or None for `ceil(sqrt(n))`), `titles` (one title per component, or empty), and
/// `camera` (a camera mapping of three-coordinate panels, or None). Unknown keys raise
/// `ValueError("unknown component plot option: {name}")`. The native figure checks the layout:
/// `columns` or `titles` with an overlay, and a camera without a three-coordinate component, are
/// input errors.
fn component_plot_options(style: Option<&Bound<'_, PyDict>>) -> PyResult<ComponentPlotOptions> {
    let mut result = ComponentPlotOptions::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "overlay" => result.overlay = checked_extract(&value)?,
            "columns" => result.columns = checked_extract(&value)?,
            "titles" => result.titles = checked_extract(&value)?,
            "camera" => {
                result.camera = if value.is_none() {
                    None
                } else {
                    Some(super::plotting_scene::camera_options(Some(
                        value.cast::<PyDict>()?,
                    ))?)
                }
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown component plot option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Draw the box of each component in that component's own coordinates.
///
/// Inputs: `lower` and `upper` (finite ordered bounds of the full design), `component_indices`
/// (one to three distinct zero-based design-variable indices per component, for example
/// `ComponentLayout.indices`), optional `variable_names` (one name per design variable), `style`
/// (see `component_plot_options`), and `figure` and `axes` (each panel, or the overlay). A component
/// solution space is a Cartesian product of component regions, so each component box can be
/// drawn without a slice through the other components. Output: tiles sum the panel counts; an
/// overlay counts boxes. `skipped` is 0. Errors (`ValueError`): the native input and layout
/// errors, such as an index outside the bounds.
#[pyfunction(name="component_boxes_svg",signature=(lower,upper,component_indices,*,variable_names=None,style=None,figure=None,axes=None))]
fn py_component_boxes(
    lower: RealArray1,
    upper: RealArray1,
    #[pyo3(from_py_with = checked_extract)] component_indices: Vec<Vec<usize>>,
    variable_names: Option<Vec<String>>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: component_boxes_svg(
            &lower.0.to_vec(),
            &upper.0.to_vec(),
            &component_indices,
            &variable_names.unwrap_or_default(),
            &component_plot_options(style)?,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}

/// Draw the candidate region of each component in that component's own coordinates.
///
/// Inputs: `slices` (one `CandidateSliceData` per component, from `candidate_slice` with one to
/// three displayed coordinates; no model query happens here), optional `variable_names` (one list
/// per slice, each empty or one name per design coordinate of that slice), `style` (see
/// `component_plot_options`), `figure`, and `axes`. Output: tiles sum the panel counts; an overlay counts
/// region triangles. Errors (`ValueError`): the native input and layout errors.
#[pyfunction(name="component_regions_svg",signature=(slices,*,variable_names=None,style=None,figure=None,axes=None))]
fn py_component_regions(
    slices: Vec<PyRef<'_, PyCandidateSliceData>>,
    variable_names: Option<Vec<Vec<String>>>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let slices: Vec<CandidateSliceData> = slices.iter().map(|slice| slice.inner.clone()).collect();
    Ok(PySvgPlot {
        inner: component_regions_svg(
            &slices,
            &variable_names.unwrap_or_default(),
            &component_plot_options(style)?,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}

/// The sampled candidate region on a slice of one to three displayed coordinates, from `candidate_slice`.
#[pyclass(name = "CandidateSliceData", frozen, module = "designoptrs")]
pub(super) struct PyCandidateSliceData {
    pub(super) inner: CandidateSliceData,
}

#[pymethods]
impl PyCandidateSliceData {
    /// Return the displayed zero-based design coordinates, in axis order.
    #[getter]
    fn dimensions(&self) -> Vec<usize> {
        self.inner.dimensions.clone()
    }
    /// Return the number of grid nodes that the classifier labeled.
    #[getter]
    fn query_count(&self) -> usize {
        self.inner.query_count
    }
    /// Return the number of classifier calls.
    #[getter]
    fn classification_batches(&self) -> usize {
        self.inner.classification_batches
    }
    /// Return the closed inside intervals of a 1D slice, or an empty list for a 2D or 3D slice.
    #[getter]
    fn intervals(&self) -> Vec<[f64; 2]> {
        self.inner.intervals.clone()
    }
    /// Return the fill triangles of a 2D slice.
    ///
    /// Their interior is the sampled interpolant, not a membership proof.
    #[getter]
    fn filled_triangles(&self) -> Vec<[[f64; 2]; 3]> {
        self.inner.filled_triangles.clone()
    }
    /// Return the distinct surface vertices of a 3D slice.
    #[getter]
    fn vertices(&self) -> Vec<[f64; 3]> {
        self.inner.vertices.clone()
    }
    /// Return the zero-based vertex indices of each surface triangle.
    #[getter]
    fn faces(&self) -> Vec<[usize; 3]> {
        self.inner.faces.clone()
    }
    /// Return True when the 3D faces form a closed surface with outward winding.
    ///
    /// A closed surface has every edge in exactly two faces, which traverse it in opposite directions. The
    /// slice checks the returned faces exactly. The value is False for 1D and 2D slices, an empty surface, an
    /// open sheet, and a surface that rounding leaves open. `svg` skips the back faces of a closed surface.
    #[getter]
    fn closed_surface(&self) -> bool {
        self.inner.closed_surface
    }
    /// Draw the slice without another classifier call; `camera` applies only to a 3D slice.
    ///
    /// The optional `variable_names` (one per design coordinate, such as "x3 (mm)") name the fixed values in
    /// the notes of a 1D or 2D slice.
    #[pyo3(signature = (*, figure=None, axes=None, camera=None, variable_names=None))]
    fn svg(
        &self,
        figure: Option<&Bound<'_, PyDict>>,
        axes: Option<&Bound<'_, PyDict>>,
        camera: Option<&Bound<'_, PyDict>>,
        variable_names: Option<Vec<String>>,
    ) -> PyResult<PySvgPlot> {
        let mut figure = figure_options(figure)?;
        let axes = axes_options(axes)?;
        let inner = if self.inner.dimensions.len() == 3 {
            let scene = candidate_slice_scene(&self.inner, 0.25).map_err(native_error)?;
            figure.max_points = usize::MAX;
            scene3d_svg(
                &scene,
                &super::plotting_scene::camera_options(camera)?,
                &figure,
                &axes,
            )
            .map_err(native_error)?
        } else {
            candidate_slice_svg(
                &self.inner,
                &variable_names.unwrap_or_default(),
                &figure,
                &axes,
            )
            .map_err(native_error)?
        };
        Ok(PySvgPlot { inner })
    }
}

/// Sample the candidate region on a grid of a slice and return a `CandidateSliceData`.
///
/// The grid covers `plot_envelope` in the `dimensions` coordinates. `classifier(points)` returns `(labels,
/// scores)` (Boolean labels and real signed scores), or a mapping or record with `is_inside` and `score`
/// fields, with one value per row; a score matrix gives its first column. The labels decide membership, and
/// the scores place the boundary by interpolation. A score of exactly zero can shift a 2D or 3D crossing by
/// up to one grid step. The triangle interiors and thin features that the grid does not resolve are not
/// certified. The other coordinates take the finite `fixed_variables` values inside `bounds`. `step_size` is
/// the grid spacing as a fraction of the envelope span, in (0, 1] (default None: 0.001 in 1D and 2D, 0.01 in
/// 3D). A grid larger than `maximum_grid_points` (default 2000000; None removes the cap) raises `ValueError`
/// before any allocation or call. `membership_batch_size` (default 10000; None: one call) caps the rows of
/// one call. `coarse_grid_stride=None` (default) classifies every grid node. A positive stride classifies a
/// coarse grid first and refines only the cells next to a label change; features smaller than a coarse cell
/// can be missed.
#[pyfunction(name = "candidate_slice", signature = (bounds, plot_envelope, dimensions, fixed_variables, classifier, *, step_size=None, maximum_grid_points=Some(2_000_000), membership_batch_size=Some(10_000), coarse_grid_stride=None), text_signature = "(bounds, plot_envelope, dimensions, fixed_variables, classifier, *, step_size=None, maximum_grid_points=2000000, membership_batch_size=10000, coarse_grid_stride=None)")]
#[allow(
    clippy::too_many_arguments,
    reason = "Slice geometry, callback evidence, and independent work controls remain explicit."
)]
fn py_candidate_slice(
    py: Python<'_>,
    bounds: &PyDesignBox,
    plot_envelope: &PyDesignBox,
    #[pyo3(from_py_with = checked_extract)] dimensions: Vec<usize>,
    fixed_variables: RealArray1,
    classifier: Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_extract)] step_size: Option<f64>,
    #[pyo3(from_py_with = checked_extract)] maximum_grid_points: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] membership_batch_size: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] coarse_grid_stride: Option<usize>,
) -> PyResult<PyCandidateSliceData> {
    if !classifier.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "candidate classifier must be callable",
        ));
    }
    let mut failure = None;
    let mut classify =
        |samples: ndarray::ArrayView2<'_, f64>| -> designopt_core::Result<(Vec<bool>, Vec<f64>)> {
            let response = (|| -> PyResult<(Vec<bool>, Vec<f64>)> {
                let result = classifier.call1((samples.to_owned().into_pyarray(py),))?;
                let (labels, scores) = if let Ok(mapping) = result.cast::<PyDict>() {
                    (required(mapping, "is_inside")?, required(mapping, "score")?)
                } else {
                    match result.getattr("is_inside") {
                        Ok(labels) => (labels, result.getattr("score")?),
                        Err(error)
                            if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) =>
                        {
                            (result.get_item(0)?, result.get_item(1)?)
                        }
                        Err(error) => return Err(error),
                    }
                };
                let labels = labels.extract::<BooleanArray1>()?;
                let scores = scores.extract::<RealArrayDyn>()?.0;
                let values = if scores.ndim() == 1 {
                    scores.iter().copied().collect()
                } else if scores.ndim() == 2 && scores.shape()[1] > 0 {
                    scores
                        .outer_iter()
                        .map(|row| row.iter().next().copied().expect("positive columns"))
                        .collect()
                } else {
                    return Err(PyValueError::new_err(
                        "candidate scores require a vector or a matrix with at least one column",
                    ));
                };
                Ok((labels.0.to_vec(), values))
            })();
            response.map_err(|error| {
                failure = Some(error);
                designopt_core::DesignOptError::Evaluation(
                    "candidate membership callback failed".into(),
                )
            })
        };
    let options = CandidatePlotOptions {
        step_size,
        maximum_grid_points,
        membership_batch_size,
        coarse_grid_stride,
    };
    let result = candidate_slice(
        &bounds.inner,
        &plot_envelope.inner,
        &dimensions,
        &fixed_variables.0.to_vec(),
        &mut classify,
        &options,
    );
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(PyCandidateSliceData {
        inner: result.map_err(native_error)?,
    })
}
