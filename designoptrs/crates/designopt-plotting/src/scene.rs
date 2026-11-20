// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native orthographic three-dimensional numerical scenes.
//!
//! Orthographic projection uses parallel viewing rays. Depth sorting is a display approximation.

use crate::diagnostic::{label_check, rgb};
use crate::field::IsosurfaceData;
use crate::frame::{Colorbar, Handle, LegendEntry, Shape, Ticks, marker_svg, text_width};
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
    /// Solid for data; dashed for reference geometry, such as an undeformed shape, drawn below all
    /// data; dotted for data without a value, such as a member without a response.
    pub pattern: LinePattern,
}

/// The stroke pattern of a scene segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinePattern {
    /// A continuous line, for data. This is the default.
    #[default]
    Solid,
    /// Long dashes, for reference geometry such as an undeformed shape or a queried envelope.
    Dashed,
    /// Dots, for data without a value, such as a member without a response. Dotted segments sort
    /// with the data, so other members do not hide them.
    Dotted,
}

impl LinePattern {
    /// Return the SVG dash array of the pattern, or None for a solid line.
    pub(crate) fn dash_array(self) -> Option<&'static str> {
        match self {
            Self::Solid => None,
            Self::Dashed => Some("6 4"),
            Self::Dotted => Some("1.5 3"),
        }
    }

    /// Return the interface name of the pattern: `"solid"`, `"dashed"`, or `"dotted"`.
    ///
    /// Input: the pattern. Output: its exact name, which DesignOptPy and the bindings share.
    /// [`LinePattern::from_name`] reads the name back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solid => "solid",
            Self::Dashed => "dashed",
            Self::Dotted => "dotted",
        }
    }

    /// Return the pattern of an exact interface name.
    ///
    /// Input: `"solid"`, `"dashed"`, or `"dotted"`. Output: the pattern, or `None` for any other
    /// text. The match is exact: it does no case folding and accepts no alias such as `"--"`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "solid" => Some(Self::Solid),
            "dashed" => Some(Self::Dashed),
            "dotted" => Some(Self::Dotted),
            _ => None,
        }
    }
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
    /// A dotted line, for a second kind of reference geometry.
    DottedLine,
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
/// Levels are ordered quantities, so their colors follow a light-to-medium blue ramp from the
/// lowest to the highest level; the ramp stops short of navy, because stacked translucent
/// surfaces darken toward grey. The scene legend names each level, and with several levels each
/// surface also carries a direct label ("level 0.6") at its highest vertex, so nested surfaces
/// can be told apart where translucency mixes their colors. Shells whose bounding boxes nest are
/// also named by place, "level 0.25 (inner)" and "level 0.6 (outer)", and take the ramp from
/// inner (dark) to outer (light): an inner shell is seen through the outer ones, so its apparent
/// tone then agrees with its darker key. Accept at most one million triangles
/// and 64 distinct levels.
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
    // Nested shells: when the bounding boxes of the levels contain each other in a chain, each
    // level is named by its place ("inner", "outer"), because translucency mixes the colors of
    // shells seen through each other and the key colors alone cannot identify them.
    let mut bounds: Vec<Option<([f64; 3], [f64; 3])>> = vec![None; levels.len()];
    for triangle in &data.triangles {
        let index = levels
            .iter()
            .position(|&level| level == triangle.level)
            .expect("every triangle level is listed");
        for point in triangle.points {
            let entry = bounds[index].get_or_insert((point, point));
            for (k, &value) in point.iter().enumerate() {
                entry.0[k] = entry.0[k].min(value);
                entry.1[k] = entry.1[k].max(value);
            }
        }
    }
    let ranks = nesting_ranks(&bounds);
    let places: Vec<Option<String>> = (0..levels.len())
        .map(|index| {
            ranks
                .as_ref()
                .map(|ranks| match (ranks[index], levels.len()) {
                    (0, _) => "inner".to_string(),
                    (r, n) if r == n - 1 => "outer".to_string(),
                    (1, 3) => "middle".to_string(),
                    (r, _) => format!("shell {} from inside", r + 1),
                })
        })
        .collect();
    // Nested shells take the ramp from inner (dark) to outer (light): an inner shell is seen
    // through the outer ones, which darkens it, so its apparent tone then matches the key order.
    let color_of = |index: usize| match &ranks {
        Some(ranks) => surface_color(levels.len() - 1 - ranks[index], levels.len()),
        None => surface_color(index, levels.len()),
    };
    let mut scene = Scene3d::default();
    for (index, &level) in levels.iter().enumerate() {
        scene.legend.push(SceneLegendEntry {
            label: format!(
                "level {}{}",
                crate::field::number_text(level),
                places[index]
                    .as_ref()
                    .map(|p| format!(" ({p})"))
                    .unwrap_or_default()
            ),
            color: color_of(index),
            symbol: SceneSymbol::Surface,
        });
    }
    let mut top: Vec<Option<[f64; 3]>> = vec![None; levels.len()];
    for triangle in &data.triangles {
        let index = levels
            .iter()
            .position(|&level| level == triangle.level)
            .expect("every triangle level is listed");
        scene.triangles.push(Triangle3d {
            points: triangle.points,
            color: color_of(index),
            opacity,
        });
        for point in triangle.points {
            if top[index].is_none_or(|best| point[2] > best[2]) {
                top[index] = Some(point);
            }
        }
    }
    if levels.len() > 1 {
        for (index, position) in top.into_iter().enumerate() {
            if let Some(position) = position {
                scene.labels.push(Label3d {
                    position,
                    text: format!(
                        "level {}{}",
                        crate::field::number_text(levels[index]),
                        places[index]
                            .as_ref()
                            .map(|p| format!(", {p}"))
                            .unwrap_or_default()
                    ),
                });
            }
        }
    }
    Ok(scene)
}

/// Draw bounded three-dimensional primitives with a parallel-ray camera and depth-sorted SVG elements.
/// `max_points` bounds the combined primitive count, including labels. Missing primitives are counted once.
/// The bounding box of the data is drawn as thin grey edges under the data. Each axis with a
/// nonzero extent carries nice tick values and its name from `camera.axis_labels` on one box
/// edge (the lowest edge for an axis that runs mostly horizontally on the screen, the leftmost
/// edge otherwise), so the reader can read coordinates. A note below the title states the camera.
/// Triangles are shaded by their angle to the viewing direction, so curved surfaces read as 3D.
/// Points in [`crate::style::BAD_COLOR`] are drawn as crosses. Labels sit on white chips and are
/// drawn last; a label that would overlap an earlier one is left out, and a note at the lower
/// right counts these. `scene.legend` entries appear above the scene, at most 64; a surface key
/// takes the mean opacity of the triangles in its color.
/// Painter sorting uses the mean depth of a triangle and the midpoint of a segment; a marker at a
/// segment end sorts just after the nearest segment it joins, so a node lies on its members. Dashed
/// segments are references: they come first, and those behind the center of the data box are
/// drawn at 40 % opacity. Dotted segments are data (for example a member without a response) and
/// sort and draw like solid segments.
/// Intersecting triangles can have imperfect occlusion.
/// No perspective, hidden-surface proof, or inferred numerical feasibility is claimed.
pub fn scene3d_svg(scene: &Scene3d, camera: &Camera3d, options: &PlotOptions) -> Result<SvgPlot> {
    render_scene(scene, camera, options, SceneRenderExtras::default())
}

/// Crate-private additions to a scene figure that [`scene3d_svg`] leaves at their defaults.
///
/// Figure functions that build a scene, such as `truss_diagnostic_svg`, use these fields to add
/// their own legend, color key, notes, and label style. The defaults draw the plain scene.
pub(crate) struct SceneRenderExtras {
    /// Legend entries drawn before the entries of `Scene3d::legend`. Default: none.
    pub(crate) legend: Vec<LegendEntry>,
    /// Optional color key beside the scene. Default: none.
    pub(crate) colorbar: Option<Colorbar>,
    /// Escaped note that follows the camera note. Default: empty, which adds nothing.
    pub(crate) extra_note: String,
    /// Count note that replaces the note of the scene primitives. Default: none, which keeps it.
    pub(crate) count_note: Option<String>,
    /// Font size of the scene labels in pixels, finite within (0,64]. The label overlap test
    /// uses it. Default: [`crate::diagnostic::LABEL_FONT_SIZE`] (12 pixels).
    pub(crate) label_font_size: f64,
    /// Text color of the scene labels. A light color is drawn with its channels scaled by 0.6.
    /// Default: [`crate::style::NEUTRAL_COLOR`].
    pub(crate) label_color: [u8; 3],
    /// Draw a white chip (rounded box, opacity 0.92) behind each label. Without the chip, the
    /// text has no box and no halo. Default: true.
    pub(crate) label_chip: bool,
}

impl Default for SceneRenderExtras {
    /// Add no legend, color key, or note, and draw 12-pixel neutral grey labels on white chips.
    fn default() -> Self {
        Self {
            legend: Vec::new(),
            colorbar: None,
            extra_note: String::new(),
            count_note: None,
            label_font_size: crate::diagnostic::LABEL_FONT_SIZE,
            label_color: crate::style::NEUTRAL_COLOR,
            label_chip: true,
        }
    }
}

/// Draw a scene with the additions of `extras`: extra legend entries, an optional color key, an
/// optional escaped note that follows the camera note, an optional count note that replaces the
/// note of the scene primitives, and the label text style. See [`scene3d_svg`] for the drawing
/// rules.
pub(crate) fn render_scene(
    scene: &Scene3d,
    camera: &Camera3d,
    options: &PlotOptions,
    extras: SceneRenderExtras,
) -> Result<SvgPlot> {
    let SceneRenderExtras {
        legend,
        colorbar,
        extra_note,
        count_note,
        label_font_size,
        label_color,
        label_chip,
    } = extras;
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
            // A surface key copies the mean opacity of the triangles in its color, so it
            // looks like the drawn surface; 0.6 when no triangle has that color.
            SceneSymbol::Surface => {
                let opacities: Vec<f64> = scene
                    .triangles
                    .iter()
                    .filter(|t| t.color == entry.color)
                    .map(|t| t.opacity)
                    .collect();
                // The fill is the mid tone of the shading and the outline the edge tone, as the
                // surface shows them.
                Handle::Patch {
                    fill: rgb(darker_color(entry.color, 0.8)),
                    opacity: if opacities.is_empty() {
                        0.6
                    } else {
                        opacities.iter().sum::<f64>() / opacities.len() as f64
                    },
                    stroke: Some(darker_color(entry.color, 0.6)),
                }
            }
            SceneSymbol::Point => Handle::Marker {
                color: entry.color,
                shape: if entry.color == BAD_COLOR {
                    Shape::Cross
                } else {
                    Shape::Circle
                },
            },
            SceneSymbol::Line | SceneSymbol::DashedLine | SceneSymbol::DottedLine => Handle::Line {
                color: entry.color,
                width: 2.0,
                dash: match entry.symbol {
                    SceneSymbol::DashedLine => LinePattern::Dashed.dash_array(),
                    SceneSymbol::DottedLine => LinePattern::Dotted.dash_array(),
                    _ => None,
                },
                marker: None,
            },
        };
        // A point entry counts the finite points of its color, as the 2D legends do.
        let text = if entry.symbol == SceneSymbol::Point {
            let count = scene
                .points
                .iter()
                .filter(|p| p.color == entry.color && finite(&p.position))
                .count();
            format!("{} ({count})", escape(&entry.label))
        } else {
            escape(&entry.label)
        };
        legend.push(LegendEntry { text, handle });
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
    // The bounding box of the data carries the numerical scale: its corners belong to the view.
    let corners: Vec<[f64; 3]> = if vertices.is_empty() {
        Vec::new()
    } else {
        (0..8)
            .map(|c| {
                std::array::from_fn(|i| {
                    if c >> i & 1 == 1 {
                        axes[i].high
                    } else {
                        axes[i].low
                    }
                })
            })
            .collect()
    };
    let projected: Vec<_> = vertices
        .into_iter()
        .chain(corners.iter().copied())
        .map(project)
        .collect();
    let mut x = options
        .x_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| extent(projected.iter().map(|p| p[0])));
    let mut y = options
        .y_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| extent(projected.iter().map(|p| p[1])));
    let span = (x.high - x.low).max(y.high - y.low);
    // Room for the tick labels and axis names of the box. Labels sit below the box and beside
    // it, so the bottom and the sides get about 58 pixels and the top 16 pixels.
    if span > 0.0 {
        let available_width =
            options.width as f64 - 80.0 - if colorbar.is_some() { 110.0 } else { 0.0 };
        let available_height = (options.height as f64 - 160.0).max(100.0);
        let per_pixel = ((x.high - x.low) / (available_width - 116.0).max(80.0))
            .max((y.high - y.low) / (available_height - 74.0).max(60.0));
        let (room, top_room) = (58.0 * per_pixel, 16.0 * per_pixel);
        if options.x_limits.is_none() {
            x = Axis {
                low: x.low - room,
                high: x.high + room,
            };
        }
        if options.y_limits.is_none() {
            y = Axis {
                low: y.low - room,
                high: y.high + top_room,
            };
        }
    }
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
    // A view straight down or up the z axis is a plan view; its angles add nothing for a reader.
    let view = if camera.elevation.abs() == 90.0 {
        "plan view along the z axis".to_string()
    } else {
        format!(
            "orthographic view, azimuth {}°, elevation {}°",
            crate::frame::number(camera.azimuth),
            crate::frame::number(camera.elevation)
        )
    };
    let mut note = format!(
        "{view}; {}",
        if camera.normalize_axes {
            "each axis normalized separately"
        } else {
            "relative physical lengths kept"
        }
    );
    if !extra_note.is_empty() {
        note.push_str("; ");
        note.push_str(&extra_note);
    }
    // One screen scale in both directions preserves angles and the projected shape.
    // Point keys copy the drawn point size (the median radius of the finite points); scene
    // points are opaque.
    let mut radii: Vec<f64> = scene
        .points
        .iter()
        .filter(|p| finite(&p.position))
        .map(|p| p.radius)
        .collect();
    radii.sort_by(f64::total_cmp);
    let legend_marker = radii.get(radii.len() / 2).map(|&radius| (radius, 1.0));
    let decor = Decor {
        legend,
        colorbar,
        legend_marker,
        equal_aspect: true,
        axes: false,
        note,
        pad: false,
        colorbar_max_height: Some(320.0),
        left_margin: Some(24.0),
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    // The box axes lie under the data, outside the clipped data group, so labels stay whole.
    canvas.svg.push_str("</g>");
    draw_box_axes(&mut canvas, &axes, camera, &project);
    canvas.svg.push_str("<g clip-path=\"url(#data)\">");
    let mut draw = Vec::with_capacity(count);
    for p in &scene.points {
        if finite(&p.position) {
            let q = project(p.position);
            // A marker at a segment end sorts just after the nearest segment that it joins, so
            // a node always lies on top of its own members.
            let joined = scene
                .lines
                .iter()
                .filter(|l| l.points.iter().all(finite) && l.points.contains(&p.position))
                .map(|l| {
                    let [a, b] = l.points.map(project);
                    (a[2] + b[2]) / 2.0
                })
                .fold(f64::NEG_INFINITY, f64::max);
            draw.push((q[2].max(joined + 1e-9), Primitive::Point(q, p)));
        }
    }
    for l in &scene.lines {
        if l.points.iter().all(finite) {
            let q = l.points.map(project);
            // A segment sorts by its midpoint, so a marker at its near end is drawn after it and a
            // marker behind it is drawn before it.
            draw.push(((q[0][2] + q[1][2]) / 2.0, Primitive::Line(q, l)));
        }
    }
    // Opaque triangles sort one by one. Translucent triangles of one color and opacity form one
    // surface, drawn as a whole at the depth of its nearest point; see `Primitive::Surface`.
    let projected: Vec<Option<[[f64; 3]; 3]>> = scene
        .triangles
        .iter()
        .map(|t| t.points.iter().all(finite).then(|| t.points.map(project)))
        .collect();
    let facing = smooth_facing(&projected);
    let mut surfaces: Vec<(SurfaceKey, Vec<usize>)> = Vec::new();
    for (index, t) in scene.triangles.iter().enumerate() {
        let Some(q) = projected[index] else { continue };
        if t.opacity >= 1.0 {
            draw.push((
                (q[0][2] + q[1][2] + q[2][2]) / 3.0,
                Primitive::Triangle(q, t.color, facing[index]),
            ));
        } else {
            let key = (t.color, t.opacity.to_bits());
            match surfaces.iter_mut().find(|(k, _)| *k == key) {
                Some((_, members)) => members.push(index),
                None => surfaces.push((key, vec![index])),
            }
        }
    }
    for ((color, opacity), members) in surfaces {
        let nearest = members
            .iter()
            .flat_map(|&i| projected[i].expect("finite member").map(|v| v[2]))
            .fold(f64::NEG_INFINITY, f64::max);
        let mut faces: Vec<([[f64; 3]; 3], f64)> = members
            .iter()
            .map(|&i| (projected[i].expect("finite member"), facing[i]))
            .collect();
        faces.sort_by(|a, b| {
            let depth = |q: &[[f64; 3]; 3]| q[0][2] + q[1][2] + q[2][2];
            depth(&a.0).total_cmp(&depth(&b.0))
        });
        draw.push((
            nearest,
            Primitive::Surface(faces, color, f64::from_bits(opacity)),
        ));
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
    // Screen samples along every segment, so labels can avoid lines.
    let line_samples: Vec<(f64, f64)> = scene
        .lines
        .iter()
        .filter(|l| l.points.iter().all(finite))
        .flat_map(|l| {
            let [a, b] = l.points.map(|p| {
                let q = project(p);
                canvas.point(q[0], q[1])
            });
            (0..=8).map(move |k| {
                let t = k as f64 / 8.0;
                (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
            })
        })
        .collect();
    // Dashed reference segments come first, below all data; labels come last, above every
    // line and face, so no member crosses its number.
    draw.sort_by_key(|(_, primitive)| match primitive {
        Primitive::Line(_, line) if line.pattern == LinePattern::Dashed => 0,
        Primitive::Label(..) => 2,
        _ => 1,
    });
    // Depth of the center of the data box: reference segments behind it are drawn lighter, so a
    // dashed box frame reads as one solid in front of its hidden edges (no reversible cube).
    let center_depth = if corners.is_empty() {
        0.0
    } else {
        corners.iter().map(|&c| project(c)[2]).sum::<f64>() / corners.len() as f64
    };
    for (depth, primitive) in &draw {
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
                    "<path d=\"M{:.3},{:.3}L{:.3},{:.3}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"round\"{}{}/>",
                    a.0,
                    a.1,
                    b.0,
                    b.1,
                    rgb(crate::frame::line_color(style.color)),
                    style.width,
                    style
                        .pattern
                        .dash_array()
                        .map(|dash| format!(" stroke-dasharray=\"{dash}\""))
                        .unwrap_or_default(),
                    if style.pattern == LinePattern::Dashed && *depth < center_depth {
                        " stroke-opacity=\"0.4\""
                    } else {
                        ""
                    }
                )
                .unwrap();
            }
            Primitive::Triangle(p, color, facing) => {
                face_svg(&mut canvas, p, *color, *facing);
            }
            Primitive::Surface(faces, color, opacity) => {
                // The faces are opaque inside one translucent group, so shared edges leave no
                // seams and overlapping faces of the same surface do not darken each other.
                write!(canvas.svg, "<g opacity=\"{opacity:.3}\">").unwrap();
                for (p, facing) in faces {
                    face_svg(&mut canvas, p, *color, *facing);
                }
                canvas.svg.push_str("</g>");
            }
            Primitive::Label(p, label) => {
                let (mut px, mut py) = canvas.point(p[0], p[1]);
                let half =
                    crate::frame::text_width(&escape(&label.text), label_font_size) / 2.0 + 4.0;
                // A label at a point marker moves beside it, so it does not cover it: to the
                // diagonal place (upper right, upper left, lower right, lower left) that the
                // fewest segment samples cross.
                if scene
                    .points
                    .iter()
                    .any(|point| point.position == label.position)
                {
                    let crossings = |cx: f64, cy: f64| {
                        line_samples
                            .iter()
                            .filter(|(sx, sy)| (sx - cx).abs() < half && (sy - cy).abs() < 9.0)
                            .count()
                    };
                    let (dx, dy) = [(1.0, -1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                        .into_iter()
                        .min_by_key(|(sx, sy)| crossings(px + sx * (half + 5.0), py + sy * 12.0))
                        .expect("four places");
                    px += dx * (half + 5.0);
                    py += dy * 12.0;
                }
                // A label that would overlap an earlier label is left out and counted. The test
                // uses the label font size: a label box is about one font size high.
                if placed.iter().any(|&(x, y, w): &(f64, f64, f64)| {
                    (x - px).abs() < w + half && (y - py).abs() < label_font_size + 1.0
                }) {
                    hidden += 1;
                    continue;
                }
                placed.push((px, py, half));
                if label_chip {
                    crate::diagnostic::label_chip(
                        &mut canvas.svg,
                        px,
                        py,
                        &escape(&label.text),
                        label_color,
                        label_font_size,
                    );
                } else {
                    crate::diagnostic::centered_label(
                        &mut canvas.svg,
                        px,
                        py,
                        &escape(&label.text),
                        label_color,
                        label_font_size,
                    );
                }
            }
        }
    }
    // Left-out labels are not shown, so they do not count as plotted. A note on the line of the
    // count note, at the right edge, counts them.
    if hidden > 0 {
        write!(
            canvas.svg,
            "</g><text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12\" text-anchor=\"end\" fill=\"{}\">labels left out because they overlap: {hidden}</text><g>",
            options.width as f64 - 8.0,
            canvas.figure_height - 7.0,
            crate::style::MUTED_TEXT
        )
        .unwrap();
    }
    // A surface group holds many triangles, so the count uses the finite primitives, not the
    // entries of the drawing list.
    let finite_count = scene.points.iter().filter(|p| finite(&p.position)).count()
        + scene
            .lines
            .iter()
            .filter(|l| l.points.iter().all(finite))
            .count()
        + projected.iter().flatten().count()
        + scene.labels.iter().filter(|l| finite(&l.position)).count();
    let note = count_note.unwrap_or_else(|| {
        let kinds = [
            (
                scene.points.iter().filter(|p| finite(&p.position)).count(),
                "points",
            ),
            (
                scene
                    .lines
                    .iter()
                    .filter(|l| l.points.iter().all(finite))
                    .count(),
                "segments",
            ),
            (projected.iter().flatten().count(), "surface triangles"),
            (
                scene.labels.iter().filter(|l| finite(&l.position)).count() - hidden,
                "labels",
            ),
        ];
        let shown: Vec<String> = kinds
            .iter()
            .filter(|(n, _)| *n > 0)
            .map(|(n, kind)| format!("{n} {kind}"))
            .collect();
        format!(
            "shown: {}; omitted as nonfinite: {}",
            if shown.is_empty() {
                "nothing".to_string()
            } else {
                shown.join(", ")
            },
            count - finite_count
        )
    });
    Ok(canvas.finish_with_note(&note, finite_count - hidden, count - finite_count))
}

/// The identity of a translucent surface: its color and the bits of its opacity.
type SurfaceKey = ([u8; 3], u64);

/// One box edge: the corner index of its low end and the screen points of both ends.
type BoxEdge = (usize, (f64, f64), (f64, f64));

/// Draw the numerical scale of a scene on its bounding box (the box of the data extents).
///
/// Each box edge is a thin grey line. For each original axis with a nonzero extent whose screen
/// length is at least 40 pixels, one of the four box edges along that axis carries ticks with
/// nice values and the axis name. Each axis takes the finest nice step (at least three ticks)
/// whose labels do not touch each other. When physical lengths are kept, all axes then take the
/// finest shared step of the 1, 2, 2.5, 5 sequence that gives every axis three non-touching
/// labels; without one, each axis keeps its own step. Labels inside the edges are placed first;
/// a box corner shared by two labeled edges gets at most one label, from the axis with fewer
/// labels; zero is placed first. Only labeled ticks get a tick mark. The labeled edge is the
/// lowest edge on the screen for an axis that runs mostly horizontally, the leftmost edge
/// for an axis that runs mostly vertically. Tick labels sit outside the box, along the direction
/// from the box center to that edge. With
/// `normalize_axes`, the ticks keep the original units, so they show the unequal scales.
fn draw_box_axes(
    canvas: &mut Canvas,
    axes: &[Axis; 3],
    camera: &Camera3d,
    project: &dyn Fn([f64; 3]) -> [f64; 3],
) {
    if axes.iter().all(|a| a.low == a.high) {
        return;
    }
    let corner = |c: usize| -> [f64; 3] {
        std::array::from_fn(|i| {
            if c >> i & 1 == 1 {
                axes[i].high
            } else {
                axes[i].low
            }
        })
    };
    let screen = |p: [f64; 3]| {
        let q = project(p);
        canvas.point(q[0], q[1])
    };
    // All twelve edges: corner pairs that differ in one coordinate.
    let mut out = String::new();
    let mut frame = String::new();
    for a in 0..8usize {
        for (i, axis) in axes.iter().enumerate() {
            let b = a | 1 << i;
            if b != a && axis.low < axis.high {
                let (p, q) = (screen(corner(a)), screen(corner(b)));
                write!(frame, "M{:.2},{:.2}L{:.2},{:.2}", p.0, p.1, q.0, q.1).unwrap();
            }
        }
    }
    write!(
        out,
        "<path d=\"{frame}\" stroke=\"{}\" stroke-width=\"0.8\" fill=\"none\"/>",
        crate::style::GRID_DARK
    )
    .unwrap();
    let center = {
        let points: Vec<_> = (0..8).map(|c| screen(corner(c))).collect();
        (
            points.iter().map(|p| p.0).sum::<f64>() / 8.0,
            points.iter().map(|p| p.1).sum::<f64>() / 8.0,
        )
    };
    let mut ticks_path = String::new();
    let mut text = String::new();
    // First choose the labeled edge of every axis, then draw: a tick label at a box corner that
    // another labeled edge also uses would sit beside that edge's label, so it is left out.
    struct Chosen {
        axis: usize,
        edge: BoxEdge,
        middle: (f64, f64),
        out: (f64, f64),
        anchor: &'static str,
        length: f64,
    }
    let mut chosen_edges: Vec<Chosen> = Vec::new();
    for (i, axis) in axes.iter().enumerate() {
        if axis.low >= axis.high {
            continue;
        }
        // The four edges along axis i, named by the corner with the low end of axis i.
        let edges: Vec<BoxEdge> = (0..8usize)
            .filter(|c| c >> i & 1 == 0)
            .map(|c| (c, screen(corner(c)), screen(corner(c | 1 << i))))
            .collect();
        let (_, a, b) = edges[0];
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = (dx * dx + dy * dy).sqrt();
        if length < 40.0 {
            continue;
        }
        let horizontal = dx.abs() >= dy.abs();
        let midpoint = |e: &BoxEdge| ((e.1.0 + e.2.0) / 2.0, (e.1.1 + e.2.1) / 2.0);
        // Lowest edge on the screen (largest screen y), or leftmost edge (smallest screen x).
        let edge = *edges
            .iter()
            .max_by(|e, f| {
                let (m, n) = (midpoint(e), midpoint(f));
                if horizontal {
                    m.1.total_cmp(&n.1)
                } else {
                    n.0.total_cmp(&m.0)
                }
            })
            .expect("four edges");
        let middle = midpoint(&edge);
        let (mut ox, mut oy) = (middle.0 - center.0, middle.1 - center.1);
        let norm = (ox * ox + oy * oy).sqrt();
        if norm > 1e-9 {
            (ox, oy) = (ox / norm, oy / norm);
        } else {
            (ox, oy) = (0.0, 1.0);
        }
        let anchor = if ox > 0.35 {
            "start"
        } else if ox < -0.35 {
            "end"
        } else {
            "middle"
        };
        chosen_edges.push(Chosen {
            axis: i,
            edge,
            middle,
            out: (ox, oy),
            anchor,
            length,
        });
    }
    // Tick labels of all axes. Each axis takes the finest nice step whose own labels do not
    // touch each other (at least three ticks, about one per 55 pixels); a shared step follows
    // below when one fits every axis. Labels inside the edges are placed first; a box corner
    // shared by two labeled edges gets at most one label, from the axis with fewer labels, and
    // only where it touches no label placed before.
    struct TickLabel {
        axis: usize,
        x: f64,
        y: f64,
        center: f64,
        half: f64,
        text: String,
        corner: Option<(f64, f64)>,
        tick: (f64, f64),
        out: (f64, f64),
        zero: bool,
    }
    let touches = |a: &TickLabel, b: &TickLabel| {
        (a.center - b.center).abs() < a.half + b.half + 6.0 && (a.y - b.y).abs() < 16.0
    };
    let labels_of = |chosen: &Chosen, ticks: &Ticks| -> Vec<TickLabel> {
        let i = chosen.axis;
        let (ox, oy) = chosen.out;
        let shared: Vec<(f64, f64)> = chosen_edges
            .iter()
            .filter(|other| other.axis != i)
            .flat_map(|other| [other.edge.1, other.edge.2])
            .collect();
        ticks
            .values
            .iter()
            .zip(&ticks.labels)
            .map(|(value, label)| {
                let mut p = corner(chosen.edge.0);
                p[i] = *value;
                let (px, py) = screen(p);
                let (x, y) = (px + ox * 9.0, py + oy * 9.0 + 4.0 + oy.max(0.0) * 4.0);
                let half = text_width(label, 14.0) / 2.0 + 2.0;
                let center = match chosen.anchor {
                    "start" => x + half,
                    "end" => x - half,
                    _ => x,
                };
                let corner = shared
                    .iter()
                    .find(|q| (q.0 - px).abs() < 6.0 && (q.1 - py).abs() < 6.0)
                    .copied();
                TickLabel {
                    axis: i,
                    x,
                    y,
                    center,
                    half,
                    text: label.clone(),
                    corner,
                    tick: (px, py),
                    out: (ox, oy),
                    zero: *value == 0.0,
                }
            })
            .collect()
    };
    let self_touching = |labels: &[TickLabel]| {
        labels
            .iter()
            .enumerate()
            .any(|(k, a)| labels[k + 1..].iter().any(|b| touches(a, b)))
    };
    // The finest step per axis whose labels stay apart.
    let mut tick_sets: Vec<Ticks> = Vec::new();
    for chosen in &chosen_edges {
        let axis = axes[chosen.axis];
        let mut count = ((chosen.length / 55.0).floor() as usize).clamp(3, 7);
        let mut ticks = Ticks::new(axis, count, false);
        while ticks.values.len() < 3 && count < 12 {
            count += 1;
            ticks = Ticks::new(axis, count, false);
        }
        while count > 2 && self_touching(&labels_of(chosen, &ticks)) {
            count -= 1;
            let coarser = Ticks::new(axis, count, false);
            if coarser.values.len() < 2 {
                break;
            }
            ticks = coarser;
        }
        tick_sets.push(ticks);
    }
    // One step for all axes when physical lengths are kept: the finest shared step whose
    // labels do not touch on any axis and give every axis at least three ticks. Without such a
    // step, each axis keeps its own, so no axis loses labels for the sake of a shared step.
    if !camera.normalize_axes && tick_sets.len() > 1 {
        let finest = tick_sets
            .iter()
            .map(|t| t.step)
            .fold(f64::INFINITY, f64::min);
        let coarsest = tick_sets.iter().map(|t| t.step).fold(0.0, f64::max);
        let shared_with = |step: f64, least: usize| -> Option<Vec<Ticks>> {
            chosen_edges
                .iter()
                .map(|chosen| {
                    Ticks::with_step(axes[chosen.axis], step, false).filter(|t| {
                        t.values.len() >= least && !self_touching(&labels_of(chosen, t))
                    })
                })
                .collect()
        };
        // The 1-2-5 sequence plus 2.5 (0.25, 2.5, …), which often fits a short axis.
        let mut steps = crate::frame::nice_steps(finest / 2.0, coarsest * 2.0);
        steps.extend(
            steps
                .iter()
                .filter(|&&step| {
                    let mantissa = step / 10f64.powf(step.log10().floor());
                    (mantissa - 2.0).abs() < 1e-9
                })
                .map(|&step| step * 1.25)
                .collect::<Vec<f64>>(),
        );
        steps.sort_by(f64::total_cmp);
        let shared = steps.iter().find_map(|&step| shared_with(step, 3));
        if let Some(shared) = shared {
            tick_sets = shared;
        }
    }
    let mut candidates: Vec<TickLabel> = Vec::new();
    let mut factors: Vec<Option<String>> = vec![None; 3];
    for (chosen, ticks) in chosen_edges.iter().zip(&tick_sets) {
        candidates.extend(labels_of(chosen, ticks));
        factors[chosen.axis] = ticks.factor.clone();
    }
    let mut widest = [0.0f64; 3];
    let mut count = [0usize; 3];
    let mut drawn: Vec<&TickLabel> = Vec::new();
    let mut used_corners: Vec<(f64, f64)> = Vec::new();
    // Zero comes first among the labels inside the edges, so a thinned axis keeps it.
    let mut interior: Vec<&TickLabel> = candidates.iter().filter(|c| c.corner.is_none()).collect();
    interior.sort_by_key(|c| !c.zero);
    let mut corners: Vec<&TickLabel> = candidates.iter().filter(|c| c.corner.is_some()).collect();
    for label in interior {
        if drawn.iter().any(|other| touches(label, other)) {
            continue;
        }
        count[label.axis] += 1;
        drawn.push(label);
    }
    // At a shared corner, the axis with fewer labels so far gets the label.
    corners.sort_by_key(|c| count[c.axis]);
    for label in corners {
        let at = label.corner.expect("corner labels have a corner");
        if used_corners
            .iter()
            .any(|q| (q.0 - at.0).abs() < 6.0 && (q.1 - at.1).abs() < 6.0)
            || drawn.iter().any(|other| touches(label, other))
        {
            continue;
        }
        used_corners.push(at);
        count[label.axis] += 1;
        drawn.push(label);
    }
    // Only labeled ticks get a tick mark, so no tick looks labeled without a label.
    for label in drawn {
        write!(
            ticks_path,
            "M{:.2},{:.2}l{:.2},{:.2}",
            label.tick.0,
            label.tick.1,
            label.out.0 * 5.0,
            label.out.1 * 5.0
        )
        .unwrap();
        let anchor = chosen_edges
            .iter()
            .find(|c| c.axis == label.axis)
            .map_or("middle", |c| c.anchor);
        write!(
            text,
            "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"{anchor}\">{}</text>",
            label.x, label.y, label.text
        )
        .unwrap();
        widest[label.axis] = widest[label.axis].max(text_width(&label.text, 14.0));
    }
    for chosen in &chosen_edges {
        let i = chosen.axis;
        let (ox, oy) = chosen.out;
        let anchor = chosen.anchor;
        let mut name = crate::label_markup(&camera.axis_labels[i]);
        if let Some(factor) = &factors[i] {
            name = format!("{name} {factor}");
        }
        // The axis name sits beyond the tick labels: further out for labels beside the edge.
        let reach = 28.0
            + if anchor == "middle" {
                4.0
            } else {
                widest[i] * ox.abs()
            };
        write!(
            text,
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"16\" text-anchor=\"{anchor}\">{name}</text>",
            chosen.middle.0 + ox * reach,
            chosen.middle.1 + oy * reach + 5.0 + oy.max(0.0) * 6.0
        )
        .unwrap();
        let (p, q) = (chosen.edge.1, chosen.edge.2);
        write!(ticks_path, "M{:.2},{:.2}L{:.2},{:.2}", p.0, p.1, q.0, q.1).unwrap();
    }
    write!(
        out,
        "<path d=\"{ticks_path}\" stroke=\"{AXIS}\" stroke-width=\"1\" fill=\"none\"/>{text}"
    )
    .unwrap();
    canvas.svg.push_str(&out);
}

/// Draw one projected face with a thin edge in its own color, which closes anti-aliasing seams.
/// The color is darkened by the angle to the viewing direction: a face seen head-on keeps its
/// color (`facing` of one); an edge-on face is darkened to 50 % (`facing` of zero). This is
/// Lambert shading with the light at the viewer; it only aids depth perception.
fn face_svg(canvas: &mut Canvas, p: &[[f64; 3]; 3], color: [u8; 3], facing: f64) {
    let q = p.map(|q| canvas.point(q[0], q[1]));
    let color = rgb(darker_color(color, 0.5 + 0.5 * facing));
    write!(
        canvas.svg,
        "<path d=\"M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z\" fill=\"{color}\" stroke=\"{color}\" stroke-width=\"0.4\" stroke-linejoin=\"round\"/>",
        q[0].0, q[0].1, q[1].0, q[1].1, q[2].0, q[2].1
    )
    .unwrap();
}

/// Return the unit normal of a projected face, turned toward the viewer (nonnegative depth
/// component), or None for a degenerate face.
fn facing_normal(p: &[[f64; 3]; 3]) -> Option<[f64; 3]> {
    let u = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let v = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    (length > 0.0 && length.is_finite()).then(|| {
        let sign = if n[2] < 0.0 { -1.0 } else { 1.0 };
        n.map(|c| sign * c / length)
    })
}

/// Return, for each projected face, how directly it faces the viewer, from 0 (edge-on) to 1
/// (head-on), with smooth shading across shared vertices.
///
/// Each face averages, over its three vertices, the normals of all faces at that vertex that
/// differ from its own normal by less than 60 degrees. Faces of a curved surface then change
/// tone gradually instead of in facets, while a sharp edge (a crease) keeps its contrast. Normals
/// are turned toward the viewer first, because sampled surfaces have no consistent winding.
/// A degenerate or missing face gets 1.
fn smooth_facing(faces: &[Option<[[f64; 3]; 3]>]) -> Vec<f64> {
    let key = |p: [f64; 3]| p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
    let normals: Vec<Option<[f64; 3]>> = faces
        .iter()
        .map(|f| f.as_ref().and_then(facing_normal))
        .collect();
    let mut at_vertex: std::collections::BTreeMap<[u64; 3], Vec<usize>> = Default::default();
    for (index, face) in faces.iter().enumerate() {
        if let (Some(face), Some(_)) = (face, normals[index]) {
            for &p in face {
                at_vertex.entry(key(p)).or_default().push(index);
            }
        }
    }
    faces
        .iter()
        .enumerate()
        .map(|(index, face)| {
            let (Some(face), Some(own)) = (face, normals[index]) else {
                return 1.0;
            };
            let mut sum = [0.0; 3];
            for &p in face {
                for &other in &at_vertex[&key(p)] {
                    let n = normals[other].expect("listed faces have normals");
                    if n[0] * own[0] + n[1] * own[1] + n[2] * own[2] > 0.5 {
                        for (total, component) in sum.iter_mut().zip(n) {
                            *total += component;
                        }
                    }
                }
            }
            let length = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
            if length > 0.0 && length.is_finite() {
                sum[2] / length
            } else {
                own[2]
            }
        })
        .collect()
}

/// Return the place of each level in a chain of nested shells, from 0 (innermost), when the
/// bounding boxes, ordered by volume, each contain the next smaller one; otherwise None.
fn nesting_ranks(bounds: &[Option<([f64; 3], [f64; 3])>]) -> Option<Vec<usize>> {
    let n = bounds.len();
    if n < 2 || bounds.iter().any(Option::is_none) {
        return None;
    }
    let boxes: Vec<([f64; 3], [f64; 3])> = bounds.iter().map(|b| b.expect("checked")).collect();
    let volume = |b: &([f64; 3], [f64; 3])| (0..3).map(|k| b.1[k] - b.0[k]).product::<f64>();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| volume(&boxes[a]).total_cmp(&volume(&boxes[b])));
    let contains = |outer: &([f64; 3], [f64; 3]), inner: &([f64; 3], [f64; 3])| {
        (0..3).all(|k| outer.0[k] < inner.0[k] && inner.1[k] < outer.1[k])
    };
    if !order
        .windows(2)
        .all(|w| contains(&boxes[w[1]], &boxes[w[0]]))
    {
        return None;
    }
    let mut ranks = vec![0; n];
    for (rank, &index) in order.iter().enumerate() {
        ranks[index] = rank;
    }
    Some(ranks)
}

/// Return the color of surface level `index` of `count` ascending levels: blue for one level,
/// otherwise the sequential ramp from 30 % to 75 %, which keeps a blue hue under translucency.
fn surface_color(index: usize, count: usize) -> [u8; 3] {
    if count <= 1 {
        crate::style::BLUE
    } else {
        crate::style::sequential_color(0.3 + 0.45 * index as f64 / (count - 1) as f64)
    }
}

/// Borrow drawing styles while retaining projected finite coordinates for painter sorting.
enum Primitive<'a> {
    Point([f64; 3], &'a Point3d),
    Line([[f64; 3]; 2], &'a Line3d),
    /// An opaque face: projected vertices, color, and facing (see [`smooth_facing`]).
    Triangle([[f64; 3]; 3], [u8; 3], f64),
    /// The translucent faces of one color and opacity, sorted far to near, drawn as one group.
    /// Its depth is that of its nearest point, so a nested inner surface is drawn before the
    /// outer surface that encloses it.
    Surface(Vec<([[f64; 3]; 3], f64)>, [u8; 3], f64),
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
