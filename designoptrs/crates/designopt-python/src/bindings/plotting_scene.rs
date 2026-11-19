//! Bind inspectable native spatial scenes and structural diagrams without opening a GUI.

use super::plotting::{
    PyIsosurfaceData, PySvgPlot, check_keys, field_limits, plot_options, required,
};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_plotting::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Parse camera controls with strict angles and an explicit independent-axis normalization flag.
pub(super) fn camera_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<Camera3d> {
    let mut result = Camera3d::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "azimuth" => result.azimuth = checked_extract(&value)?,
                "elevation" => result.elevation = checked_extract(&value)?,
                "normalize_axes" => result.normalize_axes = checked_extract(&value)?,
                "axis_labels" => result.axis_labels = checked_extract(&value)?,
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

/// Immutable owned geometry for native orthographic rendering; numerical fields remain inspectable.
#[pyclass(name = "Scene3d", frozen, module = "designoptrs")]
struct PyScene3d {
    inner: Scene3d,
}
#[pymethods]
impl PyScene3d {
    /// Copy point, line, triangle, label, and legend dictionaries; rendering applies native work and appearance validation.
    /// A legend entry has `label`, optional `color` (default blue), and optional `symbol`:
    /// "surface" (default), "point", "line", "dashed-line", or "dotted-line".
    /// A line has `points`, optional `color`, optional `width`, and optional `pattern`:
    /// "solid" (default), "dashed", or "dotted".
    #[new]
    #[pyo3(signature=(*,points=None,lines=None,triangles=None,labels=None,legend=None))]
    fn new(
        points: Option<Vec<Bound<'_, PyDict>>>,
        lines: Option<Vec<Bound<'_, PyDict>>>,
        triangles: Option<Vec<Bound<'_, PyDict>>>,
        labels: Option<Vec<Bound<'_, PyDict>>>,
        legend: Option<Vec<Bound<'_, PyDict>>>,
    ) -> PyResult<Self> {
        let mut result = Scene3d::default();
        for item in points.unwrap_or_default() {
            check_keys(&item, &["position", "color", "radius"])?;
            result.points.push(Point3d {
                position: checked_extract(&required(&item, "position")?)?,
                color: item
                    .get_item("color")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(designopt_plotting::style::BLUE),
                radius: item
                    .get_item("radius")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(3.0),
            });
        }
        for item in lines.unwrap_or_default() {
            check_keys(&item, &["points", "color", "width", "pattern"])?;
            result.lines.push(Line3d {
                points: checked_extract(&required(&item, "points")?)?,
                color: item
                    .get_item("color")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(designopt_plotting::style::BLUE),
                width: item
                    .get_item("width")?
                    .map(|v| checked_extract(&v))
                    .transpose()?
                    .unwrap_or(1.5),
                pattern: match item
                    .get_item("pattern")?
                    .map(|v| v.extract::<String>())
                    .transpose()?
                    .as_deref()
                    .unwrap_or("solid")
                {
                    "solid" => LinePattern::Solid,
                    "dashed" => LinePattern::Dashed,
                    "dotted" => LinePattern::Dotted,
                    _ => {
                        return Err(PyValueError::new_err(
                            "line pattern must be solid, dashed, or dotted",
                        ));
                    }
                },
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
            check_keys(&item, &["label", "color", "symbol"])?;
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
                _ => {
                    return Err(PyValueError::new_err(
                        "legend symbol must be surface, point, line, dashed-line, or dotted-line",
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
            });
        }
        Ok(Self { inner: result })
    }
    /// Return detached plain numerical primitives; changing these records does not change the saved scene.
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
            item.set_item("color", v.color)?;
            item.set_item("radius", v.radius)?;
            points.append(item)?;
        }
        for v in &self.inner.lines {
            let item = PyDict::new(py);
            item.set_item("points", v.points)?;
            item.set_item("color", v.color)?;
            item.set_item("width", v.width)?;
            item.set_item(
                "pattern",
                match v.pattern {
                    LinePattern::Solid => "solid",
                    LinePattern::Dashed => "dashed",
                    LinePattern::Dotted => "dotted",
                },
            )?;
            lines.append(item)?;
        }
        for v in &self.inner.triangles {
            let item = PyDict::new(py);
            item.set_item("points", v.points)?;
            item.set_item("color", v.color)?;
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
            item.set_item("color", v.color)?;
            item.set_item(
                "symbol",
                match v.symbol {
                    SceneSymbol::Surface => "surface",
                    SceneSymbol::Point => "point",
                    SceneSymbol::Line => "line",
                    SceneSymbol::DashedLine => "dashed-line",
                    SceneSymbol::DottedLine => "dotted-line",
                },
            )?;
            legend.append(item)?;
        }
        output.set_item("points", points)?;
        output.set_item("lines", lines)?;
        output.set_item("triangles", triangles)?;
        output.set_item("labels", labels)?;
        output.set_item("legend", legend)?;
        Ok(output)
    }
    /// Render parallel viewing rays and native depth sorting; this display approximation has no geometric visibility certificate.
    #[pyo3(signature=(*,camera=None,options=None))]
    fn svg(
        &self,
        camera: Option<&Bound<'_, PyDict>>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PySvgPlot> {
        Ok(PySvgPlot {
            inner: scene3d_svg(
                &self.inner,
                &camera_options(camera)?,
                &plot_options(options)?,
            )
            .map_err(native_error)?,
        })
    }
}

/// Convert retained native sampled level triangles into a copied scene with explicit bounded opacity.
#[pyfunction(name="isosurface_scene",signature=(data,*,opacity=0.6))]
fn py_surface(
    data: &PyIsosurfaceData,
    #[pyo3(from_py_with=checked_extract)] opacity: f64,
) -> PyResult<PyScene3d> {
    Ok(PyScene3d {
        inner: isosurface_scene(&data.inner, opacity).map_err(native_error)?,
    })
}
/// Generate native polygonal ellipsoid geometry from finite center and three semi-axis vectors under field work limits.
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

/// Parse structural display choices; supplied finite-element results are never recomputed by plotting.
fn truss_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<TrussPlotOptions> {
    let mut result = TrussPlotOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            match key.extract::<String>()?.as_str() {
                "deformation_scale" => result.deformation_scale = checked_extract(&value)?,
                "min_line_width" => result.min_line_width = checked_extract(&value)?,
                "max_line_width" => result.max_line_width = checked_extract(&value)?,
                "member_numbers" => result.member_numbers = checked_extract(&value)?,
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
/// Render owned supplied structural geometry, displacements, areas, and responses with a numerical response color key.
#[pyfunction(name="truss_diagnostic_svg",signature=(nodes,members,*,areas=None,responses=None,displacement=None,style=None,options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Independent optional native structural evidence stays explicit at the public boundary."
)]
fn py_truss(
    nodes: RealArray2,
    members: &Bound<'_, PyAny>,
    areas: Option<RealArray1>,
    responses: Option<RealArray1>,
    displacement: Option<RealArray2>,
    style: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let members = checked_extract::<Vec<[usize; 2]>>(members)?;
    let areas = areas.map(|v| v.0.to_vec());
    let responses = responses.map(|v| v.0.to_vec());
    let data = TrussData {
        nodes: nodes.as_array(),
        members: &members,
        areas: areas.as_deref(),
        responses: responses.as_deref(),
        displacement: displacement.as_ref().map(|v| v.as_array()),
    };
    Ok(PySvgPlot {
        inner: truss_diagnostic_svg(&data, &truss_options(style)?, &plot_options(options)?)
            .map_err(native_error)?,
    })
}

/// Register complete inspectable spatial geometry and native structural rendering workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScene3d>()?;
    module.add_function(wrap_pyfunction!(py_surface, module)?)?;
    module.add_function(wrap_pyfunction!(py_ellipsoid, module)?)?;
    module.add_function(wrap_pyfunction!(py_truss, module)?)?;
    Ok(())
}
