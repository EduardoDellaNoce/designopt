// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native orthographic three-dimensional numerical scenes.
//!
//! Orthographic projection uses parallel viewing rays. Depth sorting is a display approximation.

use crate::diagnostic::{label_check, rgb};
use crate::field::{IsosurfaceData, level_color};
use crate::frame::{Colorbar, Handle, LegendEntry, Shape, marker_svg};
use crate::style::{AXIS, BAD_COLOR, darker_color};
use crate::{Axis, Canvas, Decor, PlotOptions, Result, SvgPlot, escape, invalid};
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
    /// Optional legend entries, drawn above the scene. `isosurface_scene` names its levels here.
    pub legend: Vec<SceneLegendEntry>,
}

/// The symbol of one scene legend entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneSymbol {
    /// A filled patch, for surfaces.
    Surface,
    /// A marker, for points. The bad color ([`crate::style::BAD_COLOR`]) shows a cross.
    Point,
    /// A solid line.
    Line,
    /// A dashed line, for reference geometry.
    DashedLine,
}

/// One legend entry of a scene: a label, its color, and the symbol of its primitives.
#[derive(Clone, Debug)]
pub struct SceneLegendEntry {
    /// Plain text, escaped when drawn.
    pub label: String,
    /// Red, green, and blue components.
    pub color: [u8; 3],
    /// Symbol that matches the primitives the entry names.
    pub symbol: SceneSymbol,
}

/// Convert sampled level triangles to an inspectable scene, with one color per distinct level.
/// Levels are ordered quantities, so their colors follow a light-to-dark blue ramp from the
/// lowest to the highest level. The scene legend names each level. Accept at most one million triangles and 64 distinct levels.
/// Geometry remains unchanged. Source missing-cell evidence stays in `IsosurfaceData`.
pub fn isosurface_scene(data: &IsosurfaceData, opacity: f64) -> Result<Scene3d> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) || data.triangles.len() > 1_000_000 {
        return Err(invalid(
            "surface opacity must be within [0,1] and triangle count within one million",
        ));
    }
    let mut levels = Vec::<f64>::new();
    for triangle in &data.triangles {
        if !triangle.level.is_finite() || triangle.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("isosurface geometry must be finite"));
        }
        if !levels.contains(&triangle.level) {
            if levels.len() >= 64 {
                return Err(invalid("surface scene exceeds 64 levels"));
            }
            levels.push(triangle.level);
        }
    }
    levels.sort_by(f64::total_cmp);
    let mut scene = Scene3d::default();
    for (index, &level) in levels.iter().enumerate() {
        scene.legend.push(SceneLegendEntry {
            label: format!("level {}", crate::field::number_text(level)),
            color: level_color(index, levels.len()),
            symbol: SceneSymbol::Surface,
        });
    }
    for triangle in &data.triangles {
        let index = levels
            .iter()
            .position(|&level| level == triangle.level)
            .expect("every triangle level is listed");
        scene.triangles.push(Triangle3d {
            points: triangle.points,
            color: level_color(index, levels.len()),
            opacity,
        });
    }
    Ok(scene)
}

/// Draw bounded three-dimensional primitives with a parallel-ray camera and depth-sorted SVG elements.
/// `max_points` bounds the combined primitive count, including labels. Missing primitives are counted once.
/// An orientation triad left of the scene names the original coordinate axes; a note below the
/// title states the camera. Screen coordinates are dimensionless, so the scene has no tick labels.
/// Triangles are shaded by their angle to the viewing direction, so curved surfaces read as 3D.
/// Points in [`crate::style::BAD_COLOR`] are drawn as crosses. Labels get a white halo and are
/// drawn last; a label that would overlap an earlier one is left out, and a note counts these.
/// `scene.legend` entries appear above the scene, at most 64.
/// Painter sorting uses the mean depth of a triangle and the farther endpoint of a segment, so
/// a marker at a segment end stays visible. Dashed segments are references and come first.
/// Intersecting triangles can have imperfect occlusion.
/// No perspective, hidden-surface proof, or inferred numerical feasibility is claimed.
pub fn scene3d_svg(scene: &Scene3d, camera: &Camera3d, options: &PlotOptions) -> Result<SvgPlot> {
    render_scene(scene, camera, options, Vec::new(), None, "")
}

/// Draw a scene with extra legend entries, an optional color key, and an optional escaped note
/// that follows the camera note. See [`scene3d_svg`] for the drawing rules.
pub(crate) fn render_scene(
    scene: &Scene3d,
    camera: &Camera3d,
    options: &PlotOptions,
    legend: Vec<LegendEntry>,
    colorbar: Option<Colorbar>,
    extra_note: &str,
) -> Result<SvgPlot> {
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
    if scene.legend.len() > 64 {
        return Err(invalid("scene legend exceeds 64 entries"));
    }
    let mut legend = legend;
    for entry in &scene.legend {
        label_check(&entry.label)?;
        let handle = match entry.symbol {
            SceneSymbol::Surface => Handle::Patch {
                fill: rgb(entry.color),
                opacity: 0.6,
                stroke: None,
            },
            SceneSymbol::Point => Handle::Marker {
                color: entry.color,
                shape: if entry.color == BAD_COLOR {
                    Shape::Cross
                } else {
                    Shape::Circle
                },
            },
            SceneSymbol::Line | SceneSymbol::DashedLine => Handle::Line {
                color: entry.color,
                width: 2.0,
                dash: (entry.symbol == SceneSymbol::DashedLine).then_some("6 4"),
                marker: None,
            },
        };
        legend.push(LegendEntry {
            text: escape(&entry.label),
            handle,
        });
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
    let mut note = format!(
        "orthographic view, azimuth {}°, elevation {}°; {}",
        crate::frame::number(camera.azimuth),
        crate::frame::number(camera.elevation),
        if camera.normalize_axes {
            "each axis normalized separately"
        } else {
            "relative physical lengths kept"
        }
    );
    if !extra_note.is_empty() {
        note.push_str("; ");
        note.push_str(extra_note);
    }
    // One screen scale in both directions preserves angles and the projected shape.
    let decor = Decor {
        legend,
        colorbar,
        equal_aspect: true,
        axes: false,
        note,
        items: "primitives",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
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
            // A segment sorts by its farther endpoint, so markers at its ends are drawn after it.
            draw.push((q[0][2].min(q[1][2]), Primitive::Line(q, l)));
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
    let mut placed: Vec<(f64, f64, f64)> = Vec::new();
    let mut hidden = 0usize;
    // Dashed reference segments come first, below all data; labels come last, above every
    // line and face, so no member crosses its number.
    draw.sort_by_key(|(_, primitive)| match primitive {
        Primitive::Line(_, line) if line.dashed => 0,
        Primitive::Label(..) => 2,
        _ => 1,
    });
    for (_, primitive) in &draw {
        match primitive {
            Primitive::Point(p, style) => {
                let (px, py) = canvas.point(p[0], p[1]);
                let shape = if style.color == BAD_COLOR {
                    Shape::Cross
                } else {
                    Shape::Circle
                };
                marker_svg(
                    &mut canvas.svg,
                    shape,
                    px,
                    py,
                    style.radius,
                    style.color,
                    1.0,
                );
            }
            Primitive::Line(p, style) => {
                let (a, b) = (
                    canvas.point(p[0][0], p[0][1]),
                    canvas.point(p[1][0], p[1][1]),
                );
                write!(
                    canvas.svg,
                    "<path d=\"M{:.3},{:.3}L{:.3},{:.3}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"round\"{}/>",
                    a.0,
                    a.1,
                    b.0,
                    b.1,
                    rgb(style.color),
                    style.width,
                    if style.dashed {
                        " stroke-dasharray=\"6 4\""
                    } else {
                        ""
                    }
                )
                .unwrap();
            }
            Primitive::Triangle(p, style) => {
                let q = p.map(|q| canvas.point(q[0], q[1]));
                let color = rgb(shade(style.color, p));
                // Opaque faces get a thin edge in their own color, which closes anti-aliasing
                // seams. Translucent faces get none, because overlapping edges would draw a mesh.
                let edge = if style.opacity >= 1.0 {
                    format!(" stroke=\"{color}\" stroke-width=\"0.4\" stroke-linejoin=\"round\"")
                } else {
                    String::new()
                };
                write!(
                    canvas.svg,
                    "<path d=\"M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z\" fill=\"{color}\" fill-opacity=\"{}\"{edge}/>",
                    q[0].0,
                    q[0].1,
                    q[1].0,
                    q[1].1,
                    q[2].0,
                    q[2].1,
                    style.opacity
                )
                .unwrap();
            }
            Primitive::Label(p, label) => {
                let (px, py) = canvas.point(p[0], p[1]);
                // A label that would overlap an earlier label is left out and counted.
                let half = crate::frame::text_width(&escape(&label.text), 11.0) / 2.0 + 2.0;
                if placed.iter().any(|&(x, y, w): &(f64, f64, f64)| {
                    (x - px).abs() < w + half && (y - py).abs() < 13.0
                }) {
                    hidden += 1;
                    continue;
                }
                placed.push((px, py, half));
                write!(
                    canvas.svg,
                    "<text x=\"{px:.3}\" y=\"{:.3}\" font-size=\"11\" text-anchor=\"middle\" stroke=\"#ffffff\" stroke-width=\"3\" stroke-linejoin=\"round\" paint-order=\"stroke\">{}</text>",
                    py + 4.0,
                    escape(&label.text)
                )
                .unwrap();
            }
        }
    }
    if hidden > 0 {
        write!(
            canvas.svg,
            "</g><text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" text-anchor=\"end\" fill=\"{}\">{hidden} overlapping labels not shown</text><g>",
            canvas.left + canvas.width,
            canvas.top + canvas.height + 16.0,
            crate::style::MUTED_TEXT
        )
        .unwrap();
    }
    // The orientation triad sits left of the scene, outside the data group.
    canvas.svg.push_str("</g><g>");
    let (origin_x, origin_y) = (80.0, canvas.top + canvas.height - 50.0);
    for i in 0..3 {
        let mut unit = [0.0; 3];
        unit[i] = 1.0;
        let q = transform(unit, rotation);
        let (px, py) = (origin_x + q[0] * 32.0, origin_y - q[1] * 32.0);
        let length = (q[0] * q[0] + q[1] * q[1]).sqrt();
        // An axis that points at the viewer has no screen direction; its label goes below left.
        let (dx, dy) = if length > 0.15 {
            (q[0] / length, -q[1] / length)
        } else {
            (-0.7, 0.9)
        };
        let anchor = if dx > 0.3 {
            "start"
        } else if dx < -0.3 {
            "end"
        } else {
            "middle"
        };
        write!(
            canvas.svg,
            "<path d=\"M{origin_x},{origin_y:.3}L{px:.3},{py:.3}\" stroke=\"{AXIS}\" stroke-width=\"1.4\" stroke-linecap=\"round\"/><text x=\"{:.3}\" y=\"{:.3}\" font-size=\"12\" text-anchor=\"{anchor}\">{}</text>",
            px + dx * 5.0,
            py + dy * 8.0 + 4.0,
            escape(&camera.axis_labels[i])
        )
        .unwrap();
    }
    write!(
        canvas.svg,
        "<circle cx=\"{origin_x}\" cy=\"{origin_y:.3}\" r=\"2\" fill=\"{AXIS}\"/>"
    )
    .unwrap();
    // Left-out labels are not shown, so they do not count as plotted; the note above counts them.
    Ok(canvas.finish(draw.len() - hidden, count - draw.len()))
}

/// Shade a face color by the angle between the face and the viewing direction.
/// A face seen head-on keeps its color; an edge-on face is darkened to 50 %.
/// This is Lambert shading with the light at the viewer; it only aids depth perception.
fn shade(color: [u8; 3], p: &[[f64; 3]; 3]) -> [u8; 3] {
    let u = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let v = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let facing = if length > 0.0 && length.is_finite() {
        (n[2] / length).abs()
    } else {
        1.0
    };
    darker_color(color, 0.5 + 0.5 * facing)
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
