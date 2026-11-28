//! Render supplied numerical evidence with native SVG primitives and explicit missing-data counts.

use super::scalars::checked_extract;
use super::{BooleanArray1, PyDesignBox, RealArray1, RealArray2, RealArrayDyn, native_error};
use designopt_plotting::*;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::PathBuf;

/// Parse native image appearance, text sizes, axis scales, and work limits; omitted keys retain
/// the native defaults.
///
/// Axis scales: `x_scale` and `y_scale` take `"linear"`, `"log"`, or `"symlog"`. A `"symlog"` axis
/// needs its finite positive threshold in `x_linear_threshold` or `y_linear_threshold` (the
/// Matplotlib `linthresh`); a threshold with another scale is an error, so no key is silently
/// ignored. The native `PlotOptions::validate` checks the threshold value itself.
///
/// Figure size: `figure_size` (`[width, height]`, two finite positive values) and
/// `figure_size_units` (`"px"`, `"pt"`, `"in"`, `"cm"`, `"mm"`; native default `"px"`) set
/// `width` and `height` through `PlotOptions::set_figure_size` at 96 pixels per inch, after the
/// other keys. `figure_size` with `width` or `height` is an error, and so is `figure_size_units`
/// without `figure_size`. Errors are `ValueError` for values and `TypeError` for kinds.
pub(super) fn plot_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<PlotOptions> {
    let mut result = PlotOptions::default();
    let Some(options) = options else {
        return Ok(result);
    };
    let mut scales: [Option<String>; 2] = [None, None];
    let mut thresholds: [Option<f64>; 2] = [None, None];
    let mut figure_size: Option<[f64; 2]> = None;
    let mut figure_units: Option<LengthUnit> = None;
    let mut pixel_size_given = false;
    for (key, value) in options {
        match key.extract::<String>()?.as_str() {
            "title" => result.title = value.extract()?,
            "x_label" => result.x_label = value.extract()?,
            "y_label" => result.y_label = value.extract()?,
            "width" => {
                result.width = checked_extract(&value)?;
                pixel_size_given = true;
            }
            "height" => {
                result.height = checked_extract(&value)?;
                pixel_size_given = true;
            }
            "x_limits" => result.x_limits = checked_extract(&value)?,
            "y_limits" => result.y_limits = checked_extract(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            "color_label" => result.color_label = value.extract()?,
            "equal_aspect" => result.equal_aspect = value.extract()?,
            "x_scale" => scales[0] = Some(checked_extract(&value)?),
            "y_scale" => scales[1] = Some(checked_extract(&value)?),
            "x_linear_threshold" => thresholds[0] = Some(checked_extract(&value)?),
            "y_linear_threshold" => thresholds[1] = Some(checked_extract(&value)?),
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
                    "unknown plot option: {name}"
                )));
            }
        }
    }
    let [x_scale, y_scale] = scales;
    result.x_scale = axis_scale("x", x_scale.as_deref(), thresholds[0])?;
    result.y_scale = axis_scale("y", y_scale.as_deref(), thresholds[1])?;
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

/// Parse native sampled-field allocation and generated-primitive limits with strict integer boundaries.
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

/// Reject unknown record keys before any native plotting work occurs.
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
/// Return a required record value with a clear missing-field error.
pub(super) fn required<'py>(record: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    record
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing plotting field: {key}")))
}
/// Parse an explicit curve ordering policy; no route sorts supplied coordinates.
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
/// Copy a matrix into fixed-width point records while retaining nonfinite missing values.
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

/// An immutable native SVG document with actual emitted and omitted item counts.
#[pyclass(name = "SvgPlot", frozen, module = "designoptrs")]
pub(super) struct PySvgPlot {
    pub(super) inner: SvgPlot,
}
#[pymethods]
impl PySvgPlot {
    /// Return the self-contained XML document; reading it opens no window.
    #[getter]
    fn svg(&self) -> &str {
        &self.inner.svg
    }
    /// Return the number of finite items drawn; explicit axis clipping can hide a drawn item.
    /// It counts every finite surface triangle, written or culled: the culled back faces of
    /// `hidden_back_faces` belong to drawn surfaces.
    #[getter]
    fn plotted(&self) -> usize {
        self.inner.plotted
    }
    /// Return the number of omitted items: a required value was nonfinite, or zero or negative on
    /// a logarithmic axis. The count infers no convergence or feasibility.
    #[getter]
    fn skipped(&self) -> usize {
        self.inner.skipped
    }
    /// Return the number of surface triangles that `plotted` counts but the document does not
    /// write: back faces of closed translucent surfaces, which nearer front faces of the same
    /// surface always cover (back-face culling). Zero for a figure without such surfaces.
    #[getter]
    fn hidden_back_faces(&self) -> usize {
        self.inner.hidden_back_faces
    }
    /// Write the SVG text to a caller-owned path whose parent directory exists.
    fn write(&self, path: PathBuf) -> PyResult<()> {
        self.inner.write(path).map_err(native_error)
    }
}

/// Draw two-column point rows with optional actual Boolean labels and truthful missing-row counts.
#[pyfunction(name="scatter_svg",signature=(points,*,labels=None,options=None))]
fn py_scatter(
    points: RealArray2,
    labels: Option<BooleanArray1>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let labels = labels.map(|v| v.0.to_vec());
    Ok(PySvgPlot {
        inner: scatter_svg(
            points.as_array(),
            labels.as_deref(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw two-column point rows with one strict RGB integer triple per input row.
/// Optional `categories` records `{"color": [r, g, b], "label": str}` name the row colors in a legend.
#[pyfunction(name="scatter_svg_colored",signature=(points,colors,*,categories=None,options=None))]
fn py_colored(
    points: RealArray2,
    colors: &Bound<'_, PyAny>,
    categories: Option<Vec<Bound<'_, PyDict>>>,
    options: Option<&Bound<'_, PyDict>>,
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
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw one value per native zero-based history coordinate, breaking lines across missing observations.
#[pyfunction(name="history_svg",signature=(values,*,options=None))]
fn py_history(values: RealArray1, options: Option<&Bound<'_, PyDict>>) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: history_svg(&values.0.to_vec(), &plot_options(options)?).map_err(native_error)?,
    })
}
/// Draw aligned values against supplied increasing or nondecreasing physical coordinates without renumbering.
/// `line` takes the native `HistoryLine` names: "line" (straight segments), "stairs" (each value holds
/// until the next record), or "stem" (a stem from zero to each value). With a logarithmic axis of
/// `options`, a zero or negative value has no position: it is omitted and counted in `skipped`.
#[pyfunction(name="history_xy_svg",signature=(coordinates,values,*,order="strictly-increasing",line="line",options=None))]
fn py_history_xy(
    coordinates: RealArray1,
    values: RealArray1,
    order: &str,
    line: &str,
    options: Option<&Bound<'_, PyDict>>,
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
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw aligned closed scalar intervals; missing bounds are omitted and counted.
#[pyfunction(name="intervals_svg",signature=(lower,upper,*,options=None))]
fn py_intervals(
    lower: RealArray1,
    upper: RealArray1,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: intervals_svg(
            &lower.0.to_vec(),
            &upper.0.to_vec(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw projected two-dimensional boxes with aligned lower/upper rows and no sample-feasibility claim.
#[pyfunction(name="boxes_svg",signature=(lower,upper,*,options=None))]
fn py_boxes(
    lower: RealArray2,
    upper: RealArray2,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: boxes_svg(lower.as_array(), upper.as_array(), &plot_options(options)?)
            .map_err(native_error)?,
    })
}
/// Draw sampled cells shaped y-by-x with a numerical color key; `options["color_label"]` names the scalar and its units.
#[pyfunction(name="heatmap_svg",signature=(x_edges,y_edges,values,*,options=None))]
fn py_heatmap(
    x_edges: RealArray1,
    y_edges: RealArray1,
    values: RealArray2,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: heatmap_svg(
            &x_edges.0.to_vec(),
            &y_edges.0.to_vec(),
            values.as_array(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Render labeled native lines/scatter, envelopes, and reference lines from explicit checked record dictionaries.
#[pyfunction(name="diagnostic_svg",signature=(series,*,bands=None,references=None,options=None))]
fn py_diagnostic(
    series: Vec<Bound<'_, PyDict>>,
    bands: Option<Vec<Bound<'_, PyDict>>>,
    references: Option<Vec<Bound<'_, PyDict>>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut native_series = Vec::new();
    let mut native_bands = Vec::new();
    let mut native_references = Vec::new();
    for (index, record) in series.into_iter().enumerate() {
        check_keys(
            &record,
            &["label", "points", "color", "style", "order", "dashed"],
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
            _ => {
                return Err(PyValueError::new_err(
                    "style must be line, scatter, or line-and-markers",
                ));
            }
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
        inner: diagnostic_svg(
            &native_series,
            &native_bands,
            &native_references,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Immutable sampled level segments; they describe a piecewise-linear interpolant, not an exact model boundary.
#[pyclass(name = "ContourData", frozen, module = "designoptrs")]
pub(super) struct PyContourData {
    pub(super) inner: ContourData,
}
#[pymethods]
impl PyContourData {
    /// Return detached level/endpoint dictionaries in native generation order.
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
    /// Draw the retained native sampled contours with explicit plot resource bounds.
    #[pyo3(signature=(*,options=None))]
    fn svg(&self, options: Option<&Bound<'_, PyDict>>) -> PyResult<PySvgPlot> {
        Ok(PySvgPlot {
            inner: contour_svg(&self.inner, &plot_options(options)?).map_err(native_error)?,
        })
    }
}
/// Immutable sampled level triangles, retaining missing-voxel evidence without claiming exact model normals.
#[pyclass(name = "IsosurfaceData", frozen, module = "designoptrs")]
pub(super) struct PyIsosurfaceData {
    pub(super) inner: IsosurfaceData,
}
#[pymethods]
impl PyIsosurfaceData {
    /// Return detached dictionaries of scalar levels and three finite spatial vertices.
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
    /// Return the number of omitted voxels with at least one nonfinite corner sample.
    #[getter]
    fn skipped_cells(&self) -> usize {
        self.inner.skipped_cells
    }
}
/// Locate a finite scalar level in increasing one-dimensional coordinates without crossing missing observations.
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
/// Extract bounded native contours from a y-by-x scalar grid using the documented fixed triangulation.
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
/// Extract bounded native isosurfaces from a z-by-y-by-x scalar grid; missing voxels remain explicitly counted.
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
/// Combine checked native SVG documents into an explicit column grid without opening any display.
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
/// Draw numerical scatter panels for each selected variable pair under a shared primitive limit.
/// Optional `good` labels the samples; optional `box_lower` and `box_upper` draw a projected box.
#[pyfunction(name="scatter_matrix_svg",signature=(samples,labels,*,lower_triangle_only=false,good=None,box_lower=None,box_upper=None,options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Samples, names, classes, box bounds, layout, and options are distinct Python inputs."
)]
fn py_scatter_matrix(
    samples: RealArray2,
    labels: Vec<String>,
    #[pyo3(from_py_with=checked_extract)] lower_triangle_only: bool,
    good: Option<BooleanArray1>,
    box_lower: Option<RealArray1>,
    box_upper: Option<RealArray1>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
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
            lower_triangle_only,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Render a finite ellipse as native polygon chords; segment count controls display resolution only.
#[pyfunction(name="ellipse_svg",signature=(center,radii,*,rotation_degrees=0.0,segments=64,options=None))]
fn py_ellipse(
    center: &Bound<'_, PyAny>,
    radii: &Bound<'_, PyAny>,
    #[pyo3(from_py_with=checked_extract)] rotation_degrees: f64,
    #[pyo3(from_py_with=checked_extract)] segments: usize,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: ellipse_svg(
            checked_extract(center)?,
            checked_extract(radii)?,
            rotation_degrees,
            segments,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Plot supplied objective columns and optional strict integer ranks without calculating dominance or feasibility.
#[pyfunction(name="population_svg",signature=(objectives,x_objective,y_objective,*,ranks=None,options=None))]
fn py_population(
    objectives: RealArray2,
    #[pyo3(from_py_with=checked_extract)] x_objective: usize,
    #[pyo3(from_py_with=checked_extract)] y_objective: usize,
    ranks: Option<&Bound<'_, PyAny>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let ranks = ranks.map(checked_extract::<Vec<usize>>).transpose()?;
    Ok(PySvgPlot {
        inner: population_svg(
            objectives.as_array(),
            x_objective,
            y_objective,
            ranks.as_deref(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Compare aligned observed/predicted vectors and optional deviations without asserting uncertainty calibration.
#[pyfunction(name="surrogate_svg",signature=(observed,predicted,*,standard_deviation=None,options=None))]
fn py_surrogate(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: Option<RealArray1>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let deviations = standard_deviation.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: surrogate_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            deviations.as_deref(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw the residual (prediction minus observation) against the observation, with optional deviations.
#[pyfunction(name="surrogate_residual_svg",signature=(observed,predicted,*,standard_deviation=None,options=None))]
fn py_surrogate_residual(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: Option<RealArray1>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let deviations = standard_deviation.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: surrogate_residual_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            deviations.as_deref(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw the coverage calibration curve of Gaussian predictions: observed against nominal coverage.
#[pyfunction(name="surrogate_calibration_svg",signature=(observed,predicted,standard_deviation,*,options=None))]
fn py_surrogate_calibration(
    observed: RealArray1,
    predicted: RealArray1,
    standard_deviation: RealArray1,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: surrogate_calibration_svg(
            &observed.0.to_vec(),
            &predicted.0.to_vec(),
            &standard_deviation.0.to_vec(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}
/// Draw the lower and upper bound of each variable of a box sequence in stacked panels.
#[pyfunction(name="box_history_svg",signature=(lower,upper,names,*,coordinates=None,options=None))]
fn py_box_history(
    lower: RealArray2,
    upper: RealArray2,
    names: Vec<String>,
    coordinates: Option<RealArray1>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let coordinates = coordinates.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: box_history_svg(
            lower.as_array(),
            upper.as_array(),
            &names,
            coordinates.as_deref(),
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Register native numerical rendering and inspectable sampled-boundary results.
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
/// (see `component_plot_options`), and `options` (each panel, or the overlay figure). A component
/// solution space is a Cartesian product of component regions, so each component box can be
/// drawn without a slice through the other components. Output: tiles sum the panel counts; an
/// overlay counts boxes. `skipped` is 0. Errors (`ValueError`): the native input and layout
/// errors, such as an index outside the bounds.
#[pyfunction(name="component_boxes_svg",signature=(lower,upper,component_indices,*,variable_names=None,style=None,options=None))]
fn py_component_boxes(
    lower: RealArray1,
    upper: RealArray1,
    #[pyo3(from_py_with = checked_extract)] component_indices: Vec<Vec<usize>>,
    variable_names: Option<Vec<String>>,
    style: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: component_boxes_svg(
            &lower.0.to_vec(),
            &upper.0.to_vec(),
            &component_indices,
            &variable_names.unwrap_or_default(),
            &component_plot_options(style)?,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Draw the candidate region of each component in that component's own coordinates.
///
/// Inputs: `slices` (one `CandidateSliceData` per component, from `candidate_slice` with one to
/// three displayed coordinates; no model query happens here), optional `variable_names` (one list
/// per slice, each empty or one name per design coordinate of that slice), `style` (see
/// `component_plot_options`), and `options`. Output: tiles sum the panel counts; an overlay counts
/// region triangles. Errors (`ValueError`): the native input and layout errors.
#[pyfunction(name="component_regions_svg",signature=(slices,*,variable_names=None,style=None,options=None))]
fn py_component_regions(
    slices: Vec<PyRef<'_, PyCandidateSliceData>>,
    variable_names: Option<Vec<Vec<String>>>,
    style: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let slices: Vec<CandidateSliceData> = slices.iter().map(|slice| slice.inner.clone()).collect();
    Ok(PySvgPlot {
        inner: component_regions_svg(
            &slices,
            &variable_names.unwrap_or_default(),
            &component_plot_options(style)?,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Detached candidate geometry. Grid sampling is complete before this record is returned.
#[pyclass(name = "CandidateSliceData", frozen, module = "designoptrs")]
pub(super) struct PyCandidateSliceData {
    pub(super) inner: CandidateSliceData,
}

#[pymethods]
impl PyCandidateSliceData {
    /// Return displayed original coordinates in axis order.
    #[getter]
    fn dimensions(&self) -> Vec<usize> {
        self.inner.dimensions.clone()
    }
    /// Return the exact number of grid nodes submitted to membership classification.
    #[getter]
    fn query_count(&self) -> usize {
        self.inner.query_count
    }
    /// Return the actual number of membership callback calls.
    #[getter]
    fn classification_batches(&self) -> usize {
        self.inner.classification_batches
    }
    /// Return closed inside intervals, or an empty list for another displayed dimension.
    #[getter]
    fn intervals(&self) -> Vec<[f64; 2]> {
        self.inner.intervals.clone()
    }
    /// Return physical 2D fill triangles. Their interior is the sampled interpolant, not a membership proof.
    #[getter]
    fn filled_triangles(&self) -> Vec<[[f64; 2]; 3]> {
        self.inner.filled_triangles.clone()
    }
    /// Return distinct physical 3D vertices.
    #[getter]
    fn vertices(&self) -> Vec<[f64; 3]> {
        self.inner.vertices.clone()
    }
    /// Return zero-based triangle vertex indices.
    #[getter]
    fn faces(&self) -> Vec<[usize; 3]> {
        self.inner.faces.clone()
    }
    /// Return True when the 3D faces form a closed surface with outward winding: every edge
    /// belongs to exactly two faces, which traverse it in opposite directions. The slice checks
    /// the returned faces exactly. False for 1D and 2D slices, an empty surface, an open sheet,
    /// and a surface that rounding leaves open. `svg` skips the back faces of a closed surface.
    #[getter]
    fn closed_surface(&self) -> bool {
        self.inner.closed_surface
    }
    /// Render retained geometry without another membership query. Camera applies only to a 3D slice.
    /// Optional `variable_names` (one per design coordinate, such as "x3 (mm)") name fixed values in 1D/2D notes.
    #[pyo3(signature = (*, options=None, camera=None, variable_names=None))]
    fn svg(
        &self,
        options: Option<&Bound<'_, PyDict>>,
        camera: Option<&Bound<'_, PyDict>>,
        variable_names: Option<Vec<String>>,
    ) -> PyResult<PySvgPlot> {
        let mut options = plot_options(options)?;
        let inner = if self.inner.dimensions.len() == 3 {
            let scene = candidate_slice_scene(&self.inner, 0.25).map_err(native_error)?;
            options.max_points = usize::MAX;
            scene3d_svg(
                &scene,
                &super::plotting_scene::camera_options(camera)?,
                &options,
            )
            .map_err(native_error)?
        } else {
            candidate_slice_svg(&self.inner, &variable_names.unwrap_or_default(), &options)
                .map_err(native_error)?
        };
        Ok(PySvgPlot { inner })
    }
}

/// Sample an explicit candidate plot envelope with authoritative labels and signed interpolation scores.
/// The callback returns (Boolean labels, real scores), or a mapping/record with is_inside and score fields.
/// Each has one value per row. A score matrix contributes its first column.
/// The grid cap rejects before allocation and callbacks. Fixed omitted coordinates must be finite and inside bounds.
/// Exact zero scores can shift 2D/3D crossings by up to one grid step. Triangle interiors and unresolved thin features are not certified.
/// `coarse_grid_stride=None` (the default) classifies every grid node. A positive stride classifies a coarse
/// grid first and refines only the cells next to a label change; features smaller than a coarse cell can be missed.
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
