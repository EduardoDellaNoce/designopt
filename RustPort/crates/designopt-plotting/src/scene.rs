// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native orthographic three-dimensional numerical scenes.
//!
//! Orthographic projection uses parallel viewing rays. Depth sorting is a display approximation.

use crate::diagnostic::{label_check, rgb};
use crate::field::{IsosurfaceData, palette};
use crate::{Axis, Canvas, PlotOptions, Result, SvgPlot, escape, invalid};
use std::fmt::Write;

/// Camera orientation and axis scaling for a three-dimensional scene.
#[derive(Clone, Debug)]
pub struct Camera3d {
    /// Rotation around the vertical z axis, in finite degrees.
    pub azimuth: f64,
    /// Viewing elevation in finite degrees, within [-90,90].
    pub elevation: f64,
    /// Normalize each axis range independently. False preserves relative physical lengths.
    pub normalize_axes: bool,
    /// Labels for the original three coordinate axes.
    pub axis_labels: [String; 3],
}

impl Default for Camera3d {
    /// View from azimuth 35 degrees and elevation 25 degrees, preserving relative physical lengths.
    fn default() -> Self {
        Self {
            azimuth: 35.0,
            elevation: 25.0,
            normalize_axes: false,
            axis_labels: ["x".into(), "y".into(), "z".into()],
        }
    }
}

/// One three-dimensional colored marker.
#[derive(Clone, Debug)]
pub struct Point3d {
    /// Finite position, or a missing record counted by the renderer.
    pub position: [f64; 3],
    /// Marker color.
    pub color: [u8; 3],
    /// Radius in pixels, finite within (0,32].
    pub radius: f64,
}

/// One three-dimensional segment, including engineering members and trajectory steps.
#[derive(Clone, Debug)]
pub struct Line3d {
    /// Segment endpoints. Nonfinite endpoints omit the segment.
    pub points: [[f64; 3]; 2],
    /// Stroke color.
    pub color: [u8; 3],
    /// Stroke width in pixels, finite within (0,32].
    pub width: f64,
    /// Dashed strokes distinguish reference or undeformed geometry.
    pub dashed: bool,
}

/// One triangle with a constant face color.
#[derive(Clone, Debug)]
pub struct Triangle3d {
    /// Triangle vertices. Nonfinite vertices omit the triangle.
    pub points: [[f64; 3]; 3],
    /// Fill and outline color.
    pub color: [u8; 3],
    /// Fill opacity within `[0,1]`.
    pub opacity: f64,
}

/// A text label anchored in the original three-dimensional coordinate system.
#[derive(Clone, Debug)]
pub struct Label3d {
    /// Finite position, or a missing label counted by the renderer.
    pub position: [f64; 3],
    /// Escaped, bounded XML text.
    pub text: String,
}

/// Inspectable scene geometry. The scene contains no model callbacks or window handles.
#[derive(Clone, Debug, Default)]
pub struct Scene3d {
    /// Independent category markers.
    pub points: Vec<Point3d>,
    /// Independent segments. Omit steps around missing records when constructing a trajectory.
    pub lines: Vec<Line3d>,
    /// Filled triangles, such as a hull or sampled isosurface.
    pub triangles: Vec<Triangle3d>,
    /// Optional engineering labels.
    pub labels: Vec<Label3d>,
}

/// Convert sampled level triangles to an inspectable scene, assigning a color per distinct level.
/// Accept at most one million triangles and 64 distinct levels. Geometry remains unchanged.
/// Source missing-cell evidence stays in `IsosurfaceData`.
pub fn isosurface_scene(data: &IsosurfaceData, opacity: f64) -> Result<Scene3d> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) || data.triangles.len() > 1_000_000 {
        return Err(invalid(
            "surface opacity must be within [0,1] and triangle count within one million",
        ));
    }
    let mut levels = Vec::new();
    let mut scene = Scene3d::default();
    for triangle in &data.triangles {
        if !triangle.level.is_finite() || triangle.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("isosurface geometry must be finite"));
        }
        let found = levels.iter().position(|v| *v == triangle.level);
        if found.is_none() && levels.len() >= 64 {
            return Err(invalid("surface scene exceeds 64 levels"));
        }
        let index = found.unwrap_or_else(|| {
            levels.push(triangle.level);
            levels.len() - 1
        });
        scene.triangles.push(Triangle3d {
            points: triangle.points,
            color: palette(index),
            opacity,
        });
    }
    Ok(scene)
}

/// Draw bounded three-dimensional primitives with a parallel-ray camera and depth-sorted SVG elements.
/// `max_points` bounds the combined primitive count, including labels. Missing primitives are counted once.
/// Camera axis labels and an orientation triad identify the original coordinates.
/// Projected axes use dimensionless camera coordinates; camera normalization is stated in the SVG.
/// Painter sorting uses primitive mean depth. Intersecting triangles can have imperfect occlusion.
/// No perspective, hidden-surface proof, or inferred numerical feasibility is claimed.
pub fn scene3d_svg(scene: &Scene3d, camera: &Camera3d, options: &PlotOptions) -> Result<SvgPlot> {
    options.validate()?;
    if !camera.azimuth.is_finite() || !camera.elevation.is_finite() || camera.elevation.abs() > 90.0
    {
        return Err(invalid(
            "camera angles must be finite and elevation within [-90,90]",
        ));
    }
    for label in &camera.axis_labels {
        label_check(label)?;
    }
    let count = scene
        .points
        .len()
        .checked_add(scene.lines.len())
        .and_then(|n| n.checked_add(scene.triangles.len()))
        .and_then(|n| n.checked_add(scene.labels.len()))
        .ok_or_else(|| invalid("scene primitive count overflow"))?;
    if count > options.max_points {
        return Err(invalid("scene exceeds primitive limit"));
    }
    for p in &scene.points {
        if !p.radius.is_finite() || p.radius <= 0.0 || p.radius > 32.0 {
            return Err(invalid("marker radius must be within (0,32]"));
        }
    }
    for line in &scene.lines {
        if !line.width.is_finite() || line.width <= 0.0 || line.width > 32.0 {
            return Err(invalid("line width must be within (0,32]"));
        }
    }
    for t in &scene.triangles {
        if !t.opacity.is_finite() || !(0.0..=1.0).contains(&t.opacity) {
            return Err(invalid("triangle opacity must be within [0,1]"));
        }
    }
    for label in &scene.labels {
        label_check(&label.text)?;
    }
    let vertices: Vec<_> = scene
        .points
        .iter()
        .filter(|p| finite(&p.position))
        .map(|p| p.position)
        .chain(
            scene
                .lines
                .iter()
                .filter(|l| l.points.iter().all(finite))
                .flat_map(|l| l.points),
        )
        .chain(
            scene
                .triangles
                .iter()
                .filter(|t| t.points.iter().all(finite))
                .flat_map(|t| t.points),
        )
        .chain(
            scene
                .labels
                .iter()
                .filter(|l| finite(&l.position))
                .map(|l| l.position),
        )
        .collect();
    let axes: [Axis; 3] = std::array::from_fn(|i| extent(vertices.iter().map(|p| p[i])));
    let scale = axes
        .iter()
        .flat_map(|a| [a.low.abs(), a.high.abs()])
        .fold(f64::MIN_POSITIVE, f64::max);
    let center = axes.map(|a| a.low / scale * 0.5 + a.high / scale * 0.5);
    let rotation = rotation(camera);
    let project = |p: [f64; 3]| {
        let scaled = std::array::from_fn(|i| {
            if camera.normalize_axes {
                if axes[i].low == axes[i].high {
                    0.0
                } else {
                    axes[i].fraction(p[i]) - 0.5
                }
            } else {
                p[i] / scale - center[i]
            }
        });
        transform(scaled, rotation)
    };
    let projected: Vec<_> = vertices.into_iter().map(project).collect();
    let mut x = options
        .x_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| extent(projected.iter().map(|p| p[0])));
    let mut y = options
        .y_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| extent(projected.iter().map(|p| p[1])));
    let span = (x.high - x.low).max(y.high - y.low);
    let margin = if span > 0.0 { span * 0.05 } else { 1.0 };
    if x.low == x.high {
        x = Axis {
            low: x.low - margin,
            high: x.high + margin,
        };
    }
    if y.low == y.high {
        y = Axis {
            low: y.low - margin,
            high: y.high + margin,
        };
    }
    let mut view = options.clone();
    // Keep one screen scale in both directions. This preserves angles and physical shape.
    let cx = x.tick(0.5);
    let cy = y.tick(0.5);
    let xrange = x.high - x.low;
    let yrange = y.high - y.low;
    let ratio = (options.width as f64 - 125.0) / (options.height as f64 - 130.0);
    let (x, y) = if options.x_limits.is_none() && options.y_limits.is_none() {
        if xrange / yrange < ratio {
            let half = yrange * ratio / 2.0;
            (
                Axis {
                    low: cx - half,
                    high: cx + half,
                },
                y,
            )
        } else {
            let half = xrange / ratio / 2.0;
            (
                x,
                Axis {
                    low: cy - half,
                    high: cy + half,
                },
            )
        }
    } else {
        (x, y)
    };
    view.x_label = "camera horizontal (scaled)".into();
    view.y_label = "camera vertical (scaled)".into();
    let mut canvas = Canvas::new(&view, x, y);
    let mut draw = Vec::with_capacity(count);
    for p in &scene.points {
        if finite(&p.position) {
            let q = project(p.position);
            draw.push((q[2], Primitive::Point(q, p)));
        }
    }
    for l in &scene.lines {
        if l.points.iter().all(finite) {
            let q = l.points.map(project);
            draw.push(((q[0][2] + q[1][2]) / 2.0, Primitive::Line(q, l)));
        }
    }
    for t in &scene.triangles {
        if t.points.iter().all(finite) {
            let q = t.points.map(project);
            draw.push((
                (q[0][2] + q[1][2] + q[2][2]) / 3.0,
                Primitive::Triangle(q, t),
            ));
        }
    }
    for label in &scene.labels {
        if finite(&label.position) {
            let q = project(label.position);
            draw.push((q[2], Primitive::Label(q, label)));
        }
    }
    draw.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, primitive) in &draw {
        match primitive {
            Primitive::Point(p, style) => {
                let (px, py) = canvas.point(p[0], p[1]);
                write!(
                    canvas.svg,
                    "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"{}\" fill=\"{}\"/>",
                    style.radius,
                    rgb(style.color)
                )
                .unwrap();
            }
            Primitive::Line(p, style) => {
                let (a, b) = (
                    canvas.point(p[0][0], p[0][1]),
                    canvas.point(p[1][0], p[1][1]),
                );
                write!(canvas.svg,"<path d=\"M{:.3},{:.3}L{:.3},{:.3}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"{}/>",a.0,a.1,b.0,b.1,rgb(style.color),style.width,if style.dashed {" stroke-dasharray=\"5 4\""}else{""}).unwrap();
            }
            Primitive::Triangle(p, style) => {
                let q = p.map(|q| canvas.point(q[0], q[1]));
                write!(canvas.svg,"<path d=\"M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z\" fill=\"{}\" fill-opacity=\"{}\" stroke=\"{}\" stroke-width=\"0.4\"/>",q[0].0,q[0].1,q[1].0,q[1].1,q[2].0,q[2].1,rgb(style.color),style.opacity,rgb(style.color)).unwrap();
            }
            Primitive::Label(p, label) => {
                let (px, py) = canvas.point(p[0], p[1]);
                write!(
                    canvas.svg,
                    "<text x=\"{px:.3}\" y=\"{py:.3}\">{}</text>",
                    escape(&label.text)
                )
                .unwrap();
            }
        }
    }
    canvas.svg.push_str("</g><g>");
    for i in 0..3 {
        let mut unit = [0.0; 3];
        unit[i] = 1.0;
        let q = transform(unit, rotation);
        let (px, py) = (125.0 + q[0] * 30.0, 110.0 - q[1] * 30.0);
        write!(canvas.svg,"<path d=\"M125,110L{px:.3},{py:.3}\" stroke=\"{}\"/><text x=\"{px:.3}\" y=\"{:.3}\" font-size=\"11\">{}</text>",rgb(palette(i)),py-4.0,escape(&camera.axis_labels[i])).unwrap();
    }
    write!(canvas.svg,"<text x=\"175\" y=\"75\" font-size=\"11\">orthographic; {}; azimuth {}°; elevation {}°</text>",if camera.normalize_axes {"independent axis normalization"} else {"relative physical lengths retained"},camera.azimuth,camera.elevation).unwrap();
    Ok(canvas.finish(draw.len(), count - draw.len()))
}

/// Borrow drawing styles while retaining projected finite coordinates for painter sorting.
enum Primitive<'a> {
    Point([f64; 3], &'a Point3d),
    Line([[f64; 3]; 2], &'a Line3d),
    Triangle([[f64; 3]; 3], &'a Triangle3d),
    Label([f64; 3], &'a Label3d),
}

/// Test all coordinates of one spatial point.
fn finite(p: &[f64; 3]) -> bool {
    p.iter().all(|v| v.is_finite())
}

/// Retain exact finite bounds, including a fixed coordinate, without adding an artificial axis span.
fn extent(values: impl Iterator<Item = f64>) -> Axis {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for value in values {
        low = low.min(value);
        high = high.max(value);
    }
    if low.is_finite() {
        Axis { low, high }
    } else {
        Axis {
            low: 0.0,
            high: 0.0,
        }
    }
}

/// Compute bounded trigonometric camera coefficients in degrees.
fn rotation(camera: &Camera3d) -> [f64; 4] {
    let a = camera.azimuth.rem_euclid(360.0).to_radians();
    let e = camera.elevation.to_radians();
    [a.cos(), a.sin(), e.cos(), e.sin()]
}

/// Rotate coordinates into horizontal, vertical, and viewer-depth components.
fn transform([x, y, z]: [f64; 3], [ca, sa, ce, se]: [f64; 4]) -> [f64; 3] {
    [
        -sa * x + ca * y,
        -se * (ca * x + sa * y) + ce * z,
        ce * (ca * x + sa * y) + se * z,
    ]
}
