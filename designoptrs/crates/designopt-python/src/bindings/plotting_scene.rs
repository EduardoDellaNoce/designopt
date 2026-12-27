//! Three-dimensional scenes, convex hull figures, azimuth rotations, and truss figures.

use super::plotting::{
    PyIsosurfaceData, PySvgPlot, axes_options, check_keys, field_limits, figure_options, required,
};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_plotting::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Parse the camera mapping: the view angles, the flag that normalizes each axis on its own, the
/// axis labels, and `z_axis_left`, which puts the vertical axis on the left box edge.
pub(super) fn camera_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<Camera3d> {
    let mut result = Camera3d::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "azimuth" => result.azimuth = checked_extract(&value)?,
                "elevation" => result.elevation = checked_extract(&value)?,
                "normalize_axes" => result.normalize_axes = checked_extract(&value)?,
                "axis_labels" => result.axis_labels = checked_extract(&value)?,
                "z_axis_left" => result.z_axis_left = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown camera option: {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}

/// Parse one line pattern name: "solid", "dashed", or "dotted".
pub(super) fn line_pattern(value: &Bound<'_, PyAny>) -> PyResult<LinePattern> {
    let name: String = checked_extract(value)?;
    LinePattern::from_name(&name)
        .ok_or_else(|| PyValueError::new_err("line pattern must be solid, dashed, or dotted"))
}

/// Parse an optional name key of `item` with `parse`; a missing key gives `default`.
fn named<T>(
    item: &Bound<'_, PyDict>,
    key: &str,
    default: T,
    parse: impl Fn(&str) -> Option<T>,
    expected: &str,
) -> PyResult<T> {
    match item.get_item(key)? {
        None => Ok(default),
        Some(value) => {
            let name: String = checked_extract(&value)?;
            parse(&name).ok_or_else(|| PyValueError::new_err(format!("{key} must be {expected}")))
        }
    }
}

/// Parse an optional number key of `item`; a missing key gives `default`.
fn number(item: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    item.get_item(key)?
        .map(|v| checked_extract(&v))
        .transpose()
        .map(|v| v.unwrap_or(default))
}

/// A three-dimensional scene of points, lines, triangles, and labels for orthographic rendering.
#[pyclass(name = "Scene3d", frozen, module = "designoptrs")]
pub(super) struct PyScene3d {
    pub(super) inner: Scene3d,
}
#[pymethods]
impl PyScene3d {
    /// Create a scene from point, line, triangle, label, and legend dictionaries.
    ///
    /// `svg` checks the work limits and the appearance.
    ///
    /// A point has `position`, optional `color` (default blue), `radius` (default 3), `opacity` in
    /// `[0, 1]` (default 1), `marker`: "disc" (default), "ring", or "cross", and `role`: "design"
    /// (default) or "mark". The count note counts the design points only; a mark (such as a support
    /// vector ring) repeats or annotates a design. A line has `points`, optional `color`, optional
    /// `width`, `pattern`: "solid" (default), "dashed", or "dotted", `opacity` (default 1), and `layer`:
    /// "data" (default), "reference", or "reference-shape". Reference lines are drawn below the data, and
    /// "reference" lines behind the box center at 40 % of their opacity; "reference-shape" lines keep one tone. A legend entry has `label`, optional `color` (default blue),
    /// `symbol`: "surface" (default), "point", "line", "dashed-line", "dotted-line", or "hollow-line" (the
    /// key of hollow truss compression members), and `count`
    /// (default False): with True, a point entry adds the count of finite points of its color. Optional
    /// `axis_limits` holds one finite ordered `[low, high]` range per coordinate; the box axes then span
    /// these ranges and every finite primitive. `None` fits the box to the primitives. A nonempty `title` is
    /// drawn as the plot title, so `figure["title"]` must then be empty when the scene is rendered.
    #[new]
    #[pyo3(signature=(*,points=None,lines=None,triangles=None,labels=None,legend=None,axis_limits=None,title=String::new()), text_signature="(*, points=None, lines=None, triangles=None, labels=None, legend=None, axis_limits=None, title='')")]
    #[allow(
        clippy::too_many_arguments,
        reason = "Each primitive list, the axis ranges, and the title are distinct optional scene inputs."
    )]
    fn new(
        points: Option<Vec<Bound<'_, PyDict>>>,
        lines: Option<Vec<Bound<'_, PyDict>>>,
        triangles: Option<Vec<Bound<'_, PyDict>>>,
        labels: Option<Vec<Bound<'_, PyDict>>>,
        legend: Option<Vec<Bound<'_, PyDict>>>,
        #[pyo3(from_py_with = checked_extract)] axis_limits: Option<[[f64; 2]; 3]>,
        title: String,
    ) -> PyResult<Self> {
        let mut result = Scene3d {
            axis_limits,
            title,
            ..Scene3d::default()
        };
        for item in points.unwrap_or_default() {
            check_keys(
                &item,
                &["position", "color", "radius", "opacity", "marker", "role"],
            )?;
            result.points.push(Point3d {
                position: checked_extract(&required(&item, "position")?)?,
                color: item
                    .get_item("color")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(designopt_plotting::style::BLUE),
                radius: number(&item, "radius", 3.0)?,
                opacity: number(&item, "opacity", 1.0)?,
                marker: named(
                    &item,
                    "marker",
                    SceneMarker::Disc,
                    SceneMarker::from_name,
                    "disc, ring, or cross",
                )?,
                role: named(
                    &item,
                    "role",
                    PointRole::Design,
                    PointRole::from_name,
                    "design or mark",
                )?,
            });
        }
        for item in lines.unwrap_or_default() {
            check_keys(
                &item,
                &["points", "color", "width", "pattern", "opacity", "layer"],
            )?;
            result.lines.push(Line3d {
                points: checked_extract(&required(&item, "points")?)?,
                color: item
                    .get_item("color")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(designopt_plotting::style::BLUE),
                width: number(&item, "width", 1.5)?,
                pattern: item
                    .get_item("pattern")?
                    .map(|v| line_pattern(&v))
                    .transpose()?
                    .unwrap_or(LinePattern::Solid),
                opacity: number(&item, "opacity", 1.0)?,
                layer: named(
                    &item,
                    "layer",
                    LineLayer::Data,
                    LineLayer::from_name,
                    "data or reference",
                )?,
            });
        }
        for item in triangles.unwrap_or_default() {
            check_keys(&item, &["points", "color", "opacity"])?;
            result.triangles.push(Triangle3d {
                points: checked_extract(&required(&item, "points")?)?,
                color: item
                    .get_item("color")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(designopt_plotting::style::BLUE),
                opacity: item
                    .get_item("opacity")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(0.6),
                // Caller triangles have no known winding, so both sides are drawn.
                closed_surface: false,
            });
        }
        for item in labels.unwrap_or_default() {
            check_keys(&item, &["position", "text"])?;
            result.labels.push(Label3d {
                position: checked_extract(&required(&item, "position")?)?,
                text: required(&item, "text")?.extract()?,
            });
        }
        for item in legend.unwrap_or_default() {
            check_keys(&item, &["label", "color", "symbol", "count"])?;
            let symbol = match item
                .get_item("symbol")?
                .map(|v| v.extract::<String>())
                .transpose()?
                .as_deref()
                .unwrap_or("surface")
            {
                "surface" => SceneSymbol::Surface,
                "point" => SceneSymbol::Point,
                "line" => SceneSymbol::Line,
                "dashed-line" => SceneSymbol::DashedLine,
                "dotted-line" => SceneSymbol::DottedLine,
                "hollow-line" => SceneSymbol::HollowLine,
                _ => {
                    return Err(PyValueError::new_err(
                        "legend symbol must be surface, point, line, dashed-line, dotted-line, or hollow-line",
                    ));
                }
            };
            result.legend.push(SceneLegendEntry {
                label: required(&item, "label")?.extract()?,
                color: item
                    .get_item("color")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(designopt_plotting::style::BLUE),
                symbol,
                count: item
                    .get_item("count")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(false),
            });
        }
        Ok(Self { inner: result })
    }
    /// Return a new dict of the primitives; changing it does not change the scene.
    ///
    /// Colors are lists of three integers from 0 to 255, so the dict can be written as JSON.
    #[getter]
    fn definition<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        let points = PyList::empty(py);
        let lines = PyList::empty(py);
        let triangles = PyList::empty(py);
        let labels = PyList::empty(py);
        for v in &self.inner.points {
            let item = PyDict::new(py);
            item.set_item("position", v.position)?;
            item.set_item("color", v.color.map(u16::from))?;
            item.set_item("radius", v.radius)?;
            item.set_item("opacity", v.opacity)?;
            item.set_item("marker", v.marker.as_str())?;
            item.set_item("role", v.role.as_str())?;
            points.append(item)?;
        }
        for v in &self.inner.lines {
            let item = PyDict::new(py);
            item.set_item("points", v.points)?;
            item.set_item("color", v.color.map(u16::from))?;
            item.set_item("width", v.width)?;
            item.set_item("pattern", v.pattern.as_str())?;
            item.set_item("opacity", v.opacity)?;
            item.set_item("layer", v.layer.as_str())?;
            lines.append(item)?;
        }
        for v in &self.inner.triangles {
            let item = PyDict::new(py);
            item.set_item("points", v.points)?;
            item.set_item("color", v.color.map(u16::from))?;
            item.set_item("opacity", v.opacity)?;
            triangles.append(item)?;
        }
        for v in &self.inner.labels {
            let item = PyDict::new(py);
            item.set_item("position", v.position)?;
            item.set_item("text", &v.text)?;
            labels.append(item)?;
        }
        let legend = PyList::empty(py);
        for v in &self.inner.legend {
            let item = PyDict::new(py);
            item.set_item("label", &v.label)?;
            item.set_item("color", v.color.map(u16::from))?;
            item.set_item(
                "symbol",
                match v.symbol {
                    SceneSymbol::Surface => "surface",
                    SceneSymbol::Point => "point",
                    SceneSymbol::Line => "line",
                    SceneSymbol::DashedLine => "dashed-line",
                    SceneSymbol::DottedLine => "dotted-line",
                    SceneSymbol::HollowLine => "hollow-line",
                },
            )?;
            item.set_item("count", v.count)?;
            legend.append(item)?;
        }
        output.set_item("points", points)?;
        output.set_item("lines", lines)?;
        output.set_item("triangles", triangles)?;
        output.set_item("labels", labels)?;
        output.set_item("legend", legend)?;
        output.set_item("axis_limits", self.inner.axis_limits)?;
        output.set_item("title", &self.inner.title)?;
        Ok(output)
    }
    /// Draw the scene with parallel viewing rays and depth sorting.
    ///
    /// The visibility is a display approximation, not a geometric proof.
    #[pyo3(signature=(*,camera=None,figure=None,axes=None))]
    fn svg(
        &self,
        camera: Option<&Bound<'_, PyDict>>,
        figure: Option<&Bound<'_, PyDict>>,
        axes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PySvgPlot> {
        Ok(PySvgPlot {
            inner: scene3d_svg(
                &self.inner,
                &camera_options(camera)?,
                &figure_options(figure)?,
                &axes_options(axes)?,
            )
            .map_err(native_error)?,
        })
    }
}

/// Return a `Scene3d` of the triangles of an `IsosurfaceData`, with the given `opacity` (default 0.6).
#[pyfunction(name="isosurface_scene",signature=(data,*,opacity=0.6))]
fn py_surface(
    data: &PyIsosurfaceData,
    #[pyo3(from_py_with=checked_extract)] opacity: f64,
) -> PyResult<PyScene3d> {
    Ok(PyScene3d {
        inner: isosurface_scene(&data.inner, opacity).map_err(native_error)?,
    })
}
/// Return a `Scene3d` of a polygonal ellipsoid from a finite center and three semi-axis vectors.
///
/// `latitude` (default 16) and `longitude` (default 32) set the polygon resolution; `limits` takes the
/// `contours_2d` field limits.
#[pyfunction(name="ellipsoid_scene",signature=(center,semi_axis_vectors,*,latitude=16,longitude=32,limits=None))]
fn py_ellipsoid(
    center: &Bound<'_, PyAny>,
    semi_axis_vectors: &Bound<'_, PyAny>,
    #[pyo3(from_py_with=checked_extract)] latitude: usize,
    #[pyo3(from_py_with=checked_extract)] longitude: usize,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyScene3d> {
    Ok(PyScene3d {
        inner: ellipsoid_scene(
            checked_extract(center)?,
            checked_extract(semi_axis_vectors)?,
            latitude,
            longitude,
            &field_limits(limits)?,
        )
        .map_err(native_error)?,
    })
}

/// Copy zero-based facet rows into an index matrix with one column per coordinate.
///
/// Input: a sequence of integer rows (a list or a NumPy integer array). Output: the rows as a
/// matrix. Rows of different lengths raise `ValueError`; Boolean and fractional entries raise
/// `TypeError`. The figure checks the width, the indices, and the facet count.
fn facet_matrix(value: &Bound<'_, PyAny>) -> PyResult<ndarray::Array2<usize>> {
    let rows: Vec<Vec<usize>> = checked_extract(value)?;
    let width = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != width) {
        return Err(PyValueError::new_err(
            "hull facet rows must all have the same number of indices",
        ));
    }
    ndarray::Array2::from_shape_vec((rows.len(), width), rows.concat())
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Draw the supplied facets of a one- or two-coordinate convex hull.
///
/// The facets come from the caller, for example from `compute_convex_hull`; the figure does not compute,
/// check, or repair a hull.
///
/// Inputs: `points` (finite, one point per row, one or two columns) and `facet_indices` (at least
/// one facet row of zero-based point rows, one per coordinate). One coordinate draws a horizontal
/// segment at `y = 0` between the extreme indexed values; two coordinates draw each edge as one
/// solid segment on equal axis scales. Output: `plotted` is the facet count and `skipped` is zero.
/// Errors (`ValueError`): three or more coordinates (use `convex_hull_scene`), nonfinite points, no
/// facet, a wrong facet width, an index outside the points, and more than `max_points / 2` facets.
#[pyfunction(name="convex_hull_svg",signature=(points,facet_indices,*,figure=None,axes=None))]
fn py_convex_hull_svg(
    points: RealArray2,
    facet_indices: &Bound<'_, PyAny>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let facets = facet_matrix(facet_indices)?;
    Ok(PySvgPlot {
        inner: convex_hull_svg(
            points.as_array(),
            facets.view(),
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}

/// Convert the supplied triangular facets of a three-coordinate convex hull to a `Scene3d`.
///
/// The scene has one translucent triangle (opacity 0.15) per facet. Render it with `Scene3d.svg`.
///
/// Inputs: `points` (finite, three columns) and `facet_indices` (at least one row of three
/// zero-based point rows). Errors (`ValueError`): another coordinate count (use `convex_hull_svg`),
/// nonfinite points, no facet, a facet width other than three, and an index outside the points.
#[pyfunction(name="convex_hull_scene",signature=(points,facet_indices))]
fn py_convex_hull_scene(
    points: RealArray2,
    facet_indices: &Bound<'_, PyAny>,
) -> PyResult<PyScene3d> {
    let facets = facet_matrix(facet_indices)?;
    Ok(PyScene3d {
        inner: convex_hull_scene(points.as_array(), facets.view()).map_err(native_error)?,
    })
}

/// Parse the azimuth turn mapping, with the keys that `azimuth_rotation_frame_count` lists.
///
/// Omitted keys keep the defaults; the default turn starts at the supplied camera. Unknown keys raise
/// `ValueError("unknown rotation option: {name}")`; `frame_count` checks the values.
fn rotation_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<AzimuthRotationOptions> {
    let mut result = AzimuthRotationOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "initial_azimuth" => result.initial_azimuth = checked_extract(&value)?,
            "elevation" => result.elevation = checked_extract(&value)?,
            "camera_position" => result.camera_position = checked_extract(&value)?,
            "duration" => result.duration = checked_extract(&value)?,
            "frames_per_second" => result.frames_per_second = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown rotation option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Return the number of frames of one azimuth turn.
///
/// The count is `round(duration * frames_per_second)` with ties to even, in `[1, 2**53)`. `rotation`
/// takes `initial_azimuth` (degrees or None, the azimuth of the supplied camera),
/// `elevation` (degrees in [-90, 90] or None), `camera_position` (`[x, y, z]` viewing direction or
/// None; not with the two angles), `duration` (seconds, default 5), and `frames_per_second`
/// (default 30). Invalid values raise `ValueError`.
#[pyfunction(name="azimuth_rotation_frame_count",signature=(rotation=None))]
fn py_azimuth_rotation_frame_count(rotation: Option<&Bound<'_, PyDict>>) -> PyResult<usize> {
    rotation_options(rotation)?
        .frame_count()
        .map_err(native_error)
}

/// Render frame `frame` (zero-based) of one full azimuth turn of a scene.
///
/// Inputs: the scene, the start `camera` (keys of `Scene3d.svg`; None is the default camera),
/// the frame index below `azimuth_rotation_frame_count(rotation)`, the turn `rotation` (keys of
/// `azimuth_rotation_frame_count`), `figure`, and the `axes` limits. The azimuth of frame `k` of `n` is
/// `start + 360 * k / n`, wrapped into [0, 360); the last frame stops one step before the start
/// view. Every frame of one turn has the same scale and the same SVG size. Output:
/// `{"index": k, "camera": {...}, "plot": SvgPlot}`. Errors (`ValueError`): invalid rotation,
/// plot, or camera values, and a frame outside the turn.
#[pyfunction(name="azimuth_rotation_frame",signature=(scene,camera,frame,*,rotation=None,figure=None,axes=None))]
fn py_azimuth_rotation_frame<'py>(
    py: Python<'py>,
    scene: &PyScene3d,
    camera: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] frame: usize,
    rotation: Option<&Bound<'py, PyDict>>,
    figure: Option<&Bound<'py, PyDict>>,
    axes: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let view = azimuth_rotation_frame(
        &scene.inner,
        &camera_options(camera)?,
        &rotation_options(rotation)?,
        &figure_options(figure)?,
        &axes_options(axes)?,
        frame,
    )
    .map_err(native_error)?;
    let camera = PyDict::new(py);
    camera.set_item("azimuth", view.camera.azimuth)?;
    camera.set_item("elevation", view.camera.elevation)?;
    camera.set_item("normalize_axes", view.camera.normalize_axes)?;
    camera.set_item("axis_labels", view.camera.axis_labels.to_vec())?;
    camera.set_item("z_axis_left", view.camera.z_axis_left)?;
    let output = PyDict::new(py);
    output.set_item("index", view.index)?;
    output.set_item("camera", camera)?;
    output.set_item("plot", PySvgPlot { inner: view.plot })?;
    Ok(output)
}

/// Parse the GIF options of `azimuth_rotation_gif`, with the keys that it lists.
///
/// Unknown keys raise `ValueError("unknown GIF option: {name}")`, and `workers=0` raises
/// `ValueError("workers must be at least one")`.
fn rotation_gif_options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<designopt_plotting::animation::GifOptions> {
    let mut result = designopt_plotting::animation::GifOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "loop" => result.loop_count = checked_extract(&value)?,
            "duration" => result.frame_delay_milliseconds = checked_extract(&value)?,
            "comment" => result.comment = value.extract()?,
            "scale" => result.scale = checked_extract(&value)?,
            "quantization_speed" => result.quantization_speed = checked_extract(&value)?,
            "workers" => {
                if let Some(workers) = checked_extract::<Option<usize>>(&value)? {
                    result.workers = super::distance::worker_count(workers)?;
                }
            }
            name => {
                return Err(PyValueError::new_err(format!("unknown GIF option: {name}")));
            }
        }
    }
    Ok(result)
}

/// Write one full azimuth turn of a scene as a looping GIF file.
///
/// Inputs: the scene, the start `camera`, and the target `path` (its folder must exist), and the `rotation`
/// `figure`, and `axes` of `azimuth_rotation_frame`. `gif_options` takes `loop` (repeats after the first play; 0
/// repeats forever), `duration` (delay of every frame in milliseconds, or None for `round(1000 /
/// frames_per_second)`), `comment`, and the `scale`, `quantization_speed`, and `workers` keys of `write_gif`
/// (`workers` is the thread count, at least one; None or an omitted key uses every available thread).
///
/// Returns the `write_gif` summary with `azimuth_rotation_frame_count(rotation)` frames. The `workers`
/// threads render frames in small batches, which are written in frame order, so the file does not depend on
/// the thread count and memory does not grow with the frame count. Raises `ValueError` for invalid values
/// before any file work (`workers=0` included), and `OSError` when the file cannot be written; a failed
/// export keeps an existing file at `path`.
#[pyfunction(name="azimuth_rotation_gif",signature=(scene,camera,path,*,rotation=None,figure=None,axes=None,gif_options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The scene, the camera, the path, and each option record are distinct Python inputs."
)]
fn py_azimuth_rotation_gif<'py>(
    py: Python<'py>,
    scene: &PyScene3d,
    camera: Option<&Bound<'py, PyDict>>,
    path: std::path::PathBuf,
    rotation: Option<&Bound<'py, PyDict>>,
    figure: Option<&Bound<'py, PyDict>>,
    axes: Option<&Bound<'py, PyDict>>,
    gif_options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary = azimuth_rotation_gif(
        &scene.inner,
        &camera_options(camera)?,
        &rotation_options(rotation)?,
        &figure_options(figure)?,
        &axes_options(axes)?,
        Some(&rotation_gif_options(gif_options)?),
        path,
    )
    .map_err(native_error)?;
    super::plotting_animation::gif_summary(py, &summary)
}

/// Parse one truss layer style mapping.
///
/// The keys are `color` ([r, g, b] or None), `linewidth` (float or None), and `linestyle` ("solid",
/// "dashed", "dotted", or None). An omitted or None field keeps the field of the shared style or the layer
/// default. Unknown keys raise `ValueError("unknown truss line option: {name}")`.
pub(super) fn truss_line_style(value: &Bound<'_, PyAny>) -> PyResult<TrussLineStyle> {
    truss_line_style_over(TrussLineStyle::default(), value)
}

/// Parse a truss layer style mapping over `base`.
///
/// Each given key replaces the field of `base`, and an omitted key keeps it. The keys and errors are those
/// of `truss_line_style`.
fn truss_line_style_over(
    base: TrussLineStyle,
    value: &Bound<'_, PyAny>,
) -> PyResult<TrussLineStyle> {
    let mut result = base;
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "color" => result.color = checked_extract(&value)?,
            "linewidth" => result.linewidth = checked_extract(&value)?,
            "linestyle" => {
                result.linestyle = if value.is_none() {
                    None
                } else {
                    Some(line_pattern(&value)?)
                }
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown truss line option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Parse the member-number text style mapping.
///
/// The keys are `fontsize` (float or None), `color` ([r, g, b] or None), and `bbox` (bool, default True:
/// the white chip behind the text). Unknown keys raise `ValueError("unknown truss label option: {name}")`.
pub(super) fn truss_text_style(value: &Bound<'_, PyAny>) -> PyResult<TrussTextStyle> {
    let mut result = TrussTextStyle::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "fontsize" => result.fontsize = checked_extract(&value)?,
            "color" => result.color = checked_extract(&value)?,
            "bbox" => result.bbox = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown truss label option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Parse the options of one truss of the structure figure over `base`, the defaults of its kind.
///
/// Keys: the `TrussDeformationOptions` fields `deformation_scale`, `minimum_linewidth`,
/// `maximum_linewidth`, `truss_options`, `undeformed_options`, `deformed_options`,
/// `show_bar_numbers`, `show_node_numbers`, `bar_number_options`, and `node_markers`. A given key replaces the default
/// field; `truss_options` is merged key by key over the default shared style, so the light grey
/// color of the initial truss stays unless the caller sets `color`. Unknown keys raise
/// `ValueError("unknown truss deformation option: {name}")`.
fn truss_deformation_options(
    base: TrussDeformationOptions,
    value: &Bound<'_, PyAny>,
) -> PyResult<TrussDeformationOptions> {
    let mut result = base;
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "deformation_scale" => result.deformation_scale = checked_extract(&value)?,
            "minimum_linewidth" => result.minimum_linewidth = checked_extract(&value)?,
            "maximum_linewidth" => result.maximum_linewidth = checked_extract(&value)?,
            "truss_options" => {
                result.truss_options = truss_line_style_over(result.truss_options, &value)?
            }
            "undeformed_options" => result.undeformed_options = truss_line_style(&value)?,
            "deformed_options" => result.deformed_options = truss_line_style(&value)?,
            "show_bar_numbers" => result.show_bar_numbers = checked_extract(&value)?,
            "show_node_numbers" => result.show_node_numbers = checked_extract(&value)?,
            "bar_number_options" => result.bar_number_options = truss_text_style(&value)?,
            "node_markers" => result.node_markers = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown truss deformation option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Parse the `style` mapping of `truss_structure_svg` into `TrussStructureOptions`.
///
/// The keys are those that `truss_structure_svg` lists; omitted keys keep the defaults. Unknown keys raise
/// `ValueError("unknown truss structure option: {name}")`.
fn truss_structure_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<TrussStructureOptions> {
    let mut result = TrussStructureOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "initial_options" => {
                result.initial_options = truss_deformation_options(result.initial_options, &value)?
            }
            "optimized_options" => {
                result.optimized_options =
                    truss_deformation_options(result.optimized_options, &value)?
            }
            "sample_options" => {
                result.sample_options = truss_deformation_options(result.sample_options, &value)?
            }
            "sample_colors" => result.sample_colors = checked_extract(&value)?,
            "show_wall" => result.show_wall = checked_extract(&value)?,
            "wall_position" => result.wall_position = checked_extract(&value)?,
            "wall_margin_fraction" => result.wall_margin_fraction = checked_extract(&value)?,
            "show_loads" => result.show_loads = checked_extract(&value)?,
            "load_length" => result.load_length = checked_extract(&value)?,
            "show_supports" => result.show_supports = checked_extract(&value)?,
            "show_axes" => result.show_axes = checked_extract(&value)?,
            "show_legend" => result.show_legend = checked_extract(&value)?,
            "camera" => {
                result.camera = if value.is_none() {
                    None
                } else {
                    Some(camera_options(Some(value.cast::<PyDict>()?))?)
                }
            }
            "fit_height" => result.fit_height = checked_extract(&value)?,
            "key_room" => result.key_room = checked_extract(&value)?,
            "show_node_movement" => result.show_node_movement = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown truss structure option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Draw the structure figure of a movable-node truss.
///
/// The figure shows the initial, optimized, and sampled trusses with the support wall, the load arrows, the
/// supports, and a legend.
///
/// Inputs: the base `node_positions` (two or three columns; NaN marks a movable coordinate that a
/// design fills, in row-major order) and `connectivity` (zero-based member endpoints), and the
/// optional `node_forces` (one row per node), `prescribed_displacements` (finite at a supported
/// coordinate, NaN at a free one), `cross_section_areas` (one per member), `initial_design`,
/// `optimized_design` (one value per movable coordinate), `sample_designs` (one design per row),
/// and the displacements of each drawn truss (`initial_displacements` and
/// `optimized_displacements` of the node shape; `sample_displacements` of shape
/// `(n_samples, n_nodes, n_dimensions)`). `style` holds `initial_options`, `optimized_options`, and
/// `sample_options` (the line styles and deformation choices of each truss: `deformation_scale`,
/// `minimum_linewidth`, `maximum_linewidth`, `truss_options`, `undeformed_options`, `deformed_options`,
/// `show_bar_numbers`, `show_node_numbers`, `bar_number_options`, and `node_markers`), `sample_colors` (empty
/// or one `[r, g, b]` per sample), `show_wall`, `wall_position`, `wall_margin_fraction`,
/// `show_loads`, `load_length`, `show_supports`, `show_axes`, `show_legend`, `camera`,
/// `fit_height` (lower a 2D figure to its drawing), `key_room` (`((low, high), label)` pairs of
/// color keys whose room a panel keeps), and `show_node_movement` (lines from each initial node
/// to its optimized position). Output:
/// `plotted` counts the member segments of the displayed layers; `skipped` is 0. The figure runs no
/// structural analysis. Errors (`ValueError`): invalid input, such as nothing to draw or a design
/// of the wrong length, and an unknown key.
#[pyfunction(name="truss_structure_svg",signature=(node_positions,connectivity,*,node_forces=None,prescribed_displacements=None,cross_section_areas=None,initial_design=None,initial_displacements=None,optimized_design=None,optimized_displacements=None,sample_designs=None,sample_displacements=None,style=None,figure=None,axes=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The base structure, each optional design and displacement set, the style, and the options are distinct native fields."
)]
fn py_truss_structure(
    node_positions: RealArray2,
    connectivity: &Bound<'_, PyAny>,
    node_forces: Option<RealArray2>,
    prescribed_displacements: Option<RealArray2>,
    cross_section_areas: Option<RealArray1>,
    initial_design: Option<RealArray1>,
    initial_displacements: Option<RealArray2>,
    optimized_design: Option<RealArray1>,
    optimized_displacements: Option<RealArray2>,
    sample_designs: Option<RealArray2>,
    sample_displacements: Option<super::RealArrayDyn>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let connectivity = checked_extract::<Vec<[usize; 2]>>(connectivity)?;
    let sample_displacements = sample_displacements
        .map(|values| {
            values.0.into_dimensionality::<ndarray::Ix3>().map_err(|_| {
                PyValueError::new_err(
                    "sample_displacements must have shape (n_samples, n_nodes, n_dimensions)",
                )
            })
        })
        .transpose()?;
    let areas = cross_section_areas.map(|values| values.0.to_vec());
    let initial = initial_design.map(|values| values.0.to_vec());
    let optimized = optimized_design.map(|values| values.0.to_vec());
    let data = TrussStructureData {
        node_forces: node_forces.as_ref().map(|values| values.as_array()),
        prescribed_displacements: prescribed_displacements
            .as_ref()
            .map(|values| values.as_array()),
        cross_section_areas: areas.as_deref(),
        initial_design: initial.as_deref(),
        initial_displacements: initial_displacements
            .as_ref()
            .map(|values| values.as_array()),
        optimized_design: optimized.as_deref(),
        optimized_displacements: optimized_displacements
            .as_ref()
            .map(|values| values.as_array()),
        sample_designs: sample_designs.as_ref().map(|values| values.as_array()),
        sample_displacements: sample_displacements.as_ref().map(|values| values.view()),
        ..TrussStructureData::new(node_positions.as_array(), &connectivity)
    };
    Ok(PySvgPlot {
        inner: truss_structure_svg(
            &data,
            &truss_structure_options(style)?,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}

/// Parse the `style` mapping of `truss_diagnostic_svg` into `TrussPlotOptions`.
///
/// The keys are those that `truss_diagnostic_svg` lists.
fn truss_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<TrussPlotOptions> {
    let mut result = TrussPlotOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "deformation_scale" => result.deformation_scale = checked_extract(&value)?,
                "minimum_linewidth" => result.minimum_linewidth = checked_extract(&value)?,
                "maximum_linewidth" => result.maximum_linewidth = checked_extract(&value)?,
                "show_bar_numbers" => result.show_bar_numbers = checked_extract(&value)?,
                "show_node_numbers" => result.show_node_numbers = checked_extract(&value)?,
                "node_markers" => result.node_markers = checked_extract(&value)?,
                "response_label" => result.response_label = value.extract()?,
                "area_label" => result.area_label = value.extract()?,
                "response_limits" => result.response_limits = checked_extract(&value)?,
                "camera" => {
                    result.camera = if value.is_none() {
                        None
                    } else {
                        Some(camera_options(Some(value.cast::<PyDict>()?))?)
                    }
                }
                "truss_options" => result.truss_options = truss_line_style(&value)?,
                "undeformed_options" => result.undeformed_options = truss_line_style(&value)?,
                "deformed_options" => result.deformed_options = truss_line_style(&value)?,
                "bar_number_options" => result.bar_number_options = truss_text_style(&value)?,
                "key_room" => result.key_room = checked_extract(&value)?,
                "compression_style" => {
                    let name = value.extract::<String>()?;
                    result.compression_style =
                        CompressionStyle::from_name(&name).ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "compression_style must be hollow, dashed, or solid, not {name:?}"
                            ))
                        })?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown truss plot option: {name}"
                    )));
                }
            }
        }
    }
    Ok(result)
}
/// Draw a truss with its displacements, areas, and member responses, with a color key of the response.
///
/// The figure draws the supplied finite-element results; it does not compute them. The keywords are
/// `node_positions` (two or three columns), `connectivity` (zero-based member endpoints), and the optional
/// `cross_section_areas`, `element_response` (one value per member; a member with a nonfinite value is drawn
/// as a dotted grey line and counted in `skipped`), and `node_displacements` (one row per node).
///
/// `style` keys: `deformation_scale`, `minimum_linewidth`, `maximum_linewidth`, `show_bar_numbers`, `show_node_numbers`,
/// `node_markers`, `response_label`, `area_label`, `response_limits`, `camera`, `truss_options` (the line
/// style shared by the undeformed and the deformed layer: `color`, `linewidth`, and `linestyle`),
/// `undeformed_options` and `deformed_options` (they replace the shared fields per layer),
/// `bar_number_options` (`fontsize`, `color`, and `bbox`), `key_room` (`((low, high), label)`
/// pairs of color keys whose room a 3D scene keeps without drawing them), and `compression_style`
/// ("hollow" (default), "dashed", or "solid": the line style of the members with a negative response).
#[pyfunction(name="truss_diagnostic_svg",signature=(node_positions,connectivity,*,cross_section_areas=None,element_response=None,node_displacements=None,style=None,figure=None,axes=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Independent optional native structural evidence stays explicit at the public boundary."
)]
fn py_truss(
    node_positions: RealArray2,
    connectivity: &Bound<'_, PyAny>,
    cross_section_areas: Option<RealArray1>,
    element_response: Option<RealArray1>,
    node_displacements: Option<RealArray2>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let connectivity = checked_extract::<Vec<[usize; 2]>>(connectivity)?;
    let cross_section_areas = cross_section_areas.map(|v| v.0.to_vec());
    let element_response = element_response.map(|v| v.0.to_vec());
    let data = TrussData {
        node_positions: node_positions.as_array(),
        connectivity: &connectivity,
        cross_section_areas: cross_section_areas.as_deref(),
        element_response: element_response.as_deref(),
        node_displacements: node_displacements.as_ref().map(|v| v.as_array()),
    };
    Ok(PySvgPlot {
        inner: truss_diagnostic_svg(
            &data,
            &truss_options(style)?,
            &figure_options(figure)?,
            &axes_options(axes)?,
        )
        .map_err(native_error)?,
    })
}

/// Register the scene, rotation, convex hull, and truss figure bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScene3d>()?;
    module.add_function(wrap_pyfunction!(py_surface, module)?)?;
    module.add_function(wrap_pyfunction!(py_ellipsoid, module)?)?;
    module.add_function(wrap_pyfunction!(py_truss, module)?)?;
    module.add_function(wrap_pyfunction!(py_truss_structure, module)?)?;
    module.add_function(wrap_pyfunction!(py_convex_hull_svg, module)?)?;
    module.add_function(wrap_pyfunction!(py_convex_hull_scene, module)?)?;
    module.add_function(wrap_pyfunction!(py_azimuth_rotation_frame_count, module)?)?;
    module.add_function(wrap_pyfunction!(py_azimuth_rotation_frame, module)?)?;
    module.add_function(wrap_pyfunction!(py_azimuth_rotation_gif, module)?)?;
    Ok(())
}
