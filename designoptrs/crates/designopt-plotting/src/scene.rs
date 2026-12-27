// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Orthographic three-dimensional scenes and their camera turns.

use crate::diagnostic::{label_check, rgb};
use crate::field::IsosurfaceData;
use crate::fonts::text_width;
use crate::frame::{
    Colorbar, HOLLOW_CORE_FACTOR, HOLLOW_WIDTH_FACTOR, Handle, LegendEntry, Shape, Ticks,
    marker_svg, open_marker_svg,
};
use crate::style::{AXIS, darker_color, hex};
use crate::{
    AxesOptions, Axis, Canvas, Decor, FigureOptions, FigureText, Result, SvgPlot, invalid,
};
use std::fmt::Write;

/// Camera orientation and axis scaling for a three-dimensional scene.
#[derive(Clone, Debug)]
pub struct Camera3d {
    /// Viewing angle around the vertical z axis in degrees, finite. Default: `35`.
    pub azimuth: f64,
    /// Viewing angle above the horizontal plane in degrees, finite and within `[-90, 90]`.
    /// Default: `25`.
    pub elevation: f64,
    /// Scale each axis range to one length (`true`), or keep the relative physical lengths
    /// (`false`). Default: `false`.
    pub normalize_axes: bool,
    /// Names of the three original coordinate axes. Default: `"x"`, `"y"`, and `"z"`.
    pub axis_labels: [String; 3],
    /// Put the ticks and the name of the vertical z axis on the left vertical edge of the box
    /// outline (`true`), as Matplotlib's `zaxis.set_ticks_position("lower")` does, so a color key
    /// at the right of the scene stays clear of them; `false` takes the edge of the Matplotlib
    /// default, which lies on either side, depending on the azimuth. Default: `false`.
    pub z_axis_left: bool,
}

impl Default for Camera3d {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            azimuth: 35.0,
            elevation: 25.0,
            normalize_axes: false,
            axis_labels: ["x".into(), "y".into(), "z".into()],
            z_axis_left: false,
        }
    }
}

/// One three-dimensional marker.
#[derive(Clone, Debug)]
pub struct Point3d {
    /// Position; a nonfinite coordinate omits the marker and counts it as skipped.
    pub position: [f64; 3],
    /// Marker color: the fill of a disc, the stroke of a ring or a cross.
    pub color: [u8; 3],
    /// Radius in pixels, within `(0, 32]`.
    pub radius: f64,
    /// Opacity within `[0, 1]`.
    pub opacity: f64,
    /// Glyph of the marker.
    pub marker: SceneMarker,
    /// What the marker stands for. The count note of [`scene3d_svg`] counts only
    /// [`PointRole::Design`] points.
    pub role: PointRole,
}

/// The glyph of a scene marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SceneMarker {
    /// A filled circle. A light color gets a darker outline. This is the default.
    #[default]
    Disc,
    /// An open circle: a 1.2-pixel stroke around an empty center, so it hides nothing behind it.
    /// For marks around other markers, such as support vectors and zero-force members.
    Ring,
    /// An "x" cross, for bad designs (see [`crate::style::BAD_COLOR`]), so the category also
    /// survives grayscale printing.
    Cross,
}

impl SceneMarker {
    /// Return the interface name of the marker: `"disc"`, `"ring"`, or `"cross"`.
    /// [`SceneMarker::from_name`] reads the name back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disc => "disc",
            Self::Ring => "ring",
            Self::Cross => "cross",
        }
    }

    /// Return the marker that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["disc", "ring", "cross"]) {
            Some("disc") => Some(Self::Disc),
            Some("ring") => Some(Self::Ring),
            Some("cross") => Some(Self::Cross),
            _ => None,
        }
    }
}

/// What a scene marker stands for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointRole {
    /// One design, such as a training sample, a start design, or an incumbent. This is the
    /// default.
    #[default]
    Design,
    /// A mark on the drawing that is not one more design, such as a support-vector ring around a
    /// design, a truss node, or a zero-force mark.
    Mark,
}

impl PointRole {
    /// Return the interface name of the role: `"design"` or `"mark"`. [`PointRole::from_name`]
    /// reads the name back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Design => "design",
            Self::Mark => "mark",
        }
    }

    /// Return the role that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["design", "mark"]) {
            Some("design") => Some(Self::Design),
            Some("mark") => Some(Self::Mark),
            _ => None,
        }
    }
}

/// One three-dimensional segment, including engineering members and trajectory steps.
#[derive(Clone, Debug)]
pub struct Line3d {
    /// Segment endpoints. A nonfinite endpoint omits the segment and counts it as skipped.
    pub points: [[f64; 3]; 2],
    /// Stroke color.
    pub color: [u8; 3],
    /// Stroke width in pixels, within `(0, 32]`.
    pub width: f64,
    /// Stroke pattern. It sets only the look; `layer` sets the drawing order.
    pub pattern: LinePattern,
    /// Stroke opacity within `[0, 1]`.
    pub opacity: f64,
    /// Drawing layer.
    pub layer: LineLayer,
}

/// The drawing layer of a scene segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LineLayer {
    /// Data, such as members, trajectory steps, and compression members: the segment sorts by
    /// depth with the markers and faces. This is the default.
    #[default]
    Data,
    /// Reference geometry, such as a box frame or a queried envelope. Reference segments are
    /// drawn below all data. Those behind the center of the data box take 40 % of their opacity,
    /// so a box frame reads as one solid in front of its hidden edges (no reversible cube).
    Reference,
    /// Reference geometry in one tone, such as an undeformed truss under a deformed one: drawn
    /// below all data as [`LineLayer::Reference`] is, without the lighter tone behind the box
    /// center. A legend key gives such a shape one style, so two tones would read as two classes.
    ReferenceShape,
}

impl LineLayer {
    /// Return the interface name of the layer: `"data"`, `"reference"`, or `"reference-shape"`.
    /// [`LineLayer::from_name`]
    /// reads the name back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Data => "data",
            Self::Reference => "reference",
            Self::ReferenceShape => "reference-shape",
        }
    }

    /// Return whether the layer is drawn below all data segments, markers, and faces.
    pub const fn is_reference(self) -> bool {
        matches!(self, Self::Reference | Self::ReferenceShape)
    }

    /// Return the layer that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["data", "reference", "reference-shape"]) {
            Some("data") => Some(Self::Data),
            Some("reference") => Some(Self::Reference),
            Some("reference-shape") => Some(Self::ReferenceShape),
            _ => None,
        }
    }
}

/// The stroke pattern of a scene segment.
///
/// The dashes and dots scale with the line width, so a wide line keeps visible gaps. Patterned
/// strokes have flat (butt) ends; solid strokes have round ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinePattern {
    /// A continuous line. This is the default.
    #[default]
    Solid,
    /// Dashes three line widths long, two widths apart.
    Dashed,
    /// Square dots one line width long, two widths apart.
    Dotted,
}

impl LinePattern {
    /// Return the SVG dash array of the pattern for a line of `width` pixels, or None for a solid
    /// line.
    pub(crate) fn dash_array(self, width: f64) -> Option<String> {
        // Two decimals, or four significant digits in exponent form below 0.01, so a thin line
        // keeps positive dash lengths (SVG reads "3.000e-3").
        let length = |v: f64| {
            if v >= 0.01 {
                format!("{v:.2}")
            } else {
                format!("{v:.3e}")
            }
        };
        match self {
            Self::Solid => None,
            Self::Dashed => Some(format!("{} {}", length(3.0 * width), length(2.0 * width))),
            Self::Dotted => Some(format!("{} {}", length(width), length(2.0 * width))),
        }
    }

    /// Return the SVG stroke attributes of the pattern for a line of `width` pixels, with a
    /// leading space: the dash array and flat ends of a patterned line, or the round ends of a
    /// solid line.
    pub(crate) fn stroke(self, width: f64) -> String {
        match self.dash_array(width) {
            Some(dash) => format!(" stroke-dasharray=\"{dash}\" stroke-linecap=\"butt\""),
            None => " stroke-linecap=\"round\"".into(),
        }
    }

    /// Return the interface name of the pattern: `"solid"`, `"dashed"`, or `"dotted"`.
    /// [`LinePattern::from_name`] reads the name back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solid => "solid",
            Self::Dashed => "dashed",
            Self::Dotted => "dotted",
        }
    }

    /// Return the pattern that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    ///
    /// The names are `"solid"`, `"dashed"`, and `"dotted"`. No alias such as `"--"` applies.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["solid", "dashed", "dotted"]) {
            Some("solid") => Some(Self::Solid),
            Some("dashed") => Some(Self::Dashed),
            Some("dotted") => Some(Self::Dotted),
            _ => None,
        }
    }
}

/// One triangle with a constant face color.
#[derive(Clone, Debug)]
pub struct Triangle3d {
    /// Triangle vertices. A nonfinite vertex omits the triangle and counts it as skipped.
    pub points: [[f64; 3]; 3],
    /// Fill and outline color.
    pub color: [u8; 3],
    /// Fill opacity within `[0, 1]`.
    pub opacity: f64,
    /// `true` marks a face of a closed surface with outward winding: the normal
    /// `(points[1] - points[0]) × (points[2] - points[0])` points out of the enclosed volume. Set it
    /// only for such faces, as [`crate::candidate_slice_scene`] does from
    /// [`crate::CandidateSliceData::closed_surface`]. A translucent marked face that turns away
    /// from the viewer is then not written (back-face culling, see [`scene3d_svg`]). `false` draws
    /// both sides: open surfaces, sheets, and faces of unknown winding.
    pub closed_surface: bool,
}

/// A text label anchored in the original three-dimensional coordinate system.
#[derive(Clone, Debug)]
pub struct Label3d {
    /// Position; a nonfinite coordinate omits the label and counts it as skipped.
    pub position: [f64; 3],
    /// Text with the markup of [`crate::TextInterpreter::Tex`], such as `"$d$"`. It must not be
    /// too long or hold characters that XML forbids.
    pub text: String,
}

/// Inspectable scene geometry. The scene contains no model callbacks or window handles.
#[derive(Clone, Debug, Default)]
pub struct Scene3d {
    /// Independent markers.
    pub points: Vec<Point3d>,
    /// Independent segments. For a trajectory, omit the steps around missing records.
    pub lines: Vec<Line3d>,
    /// Filled triangles, such as a hull or a sampled isosurface.
    pub triangles: Vec<Triangle3d>,
    /// Text labels, such as member numbers.
    pub labels: Vec<Label3d>,
    /// Legend entries drawn above the scene, at most 64. [`isosurface_scene`] names its levels
    /// here.
    pub legend: Vec<SceneLegendEntry>,
    /// Optional finite, ordered range `[low, high]` of each coordinate that the box axes cover,
    /// such as the design-space ranges of the drawn variables. The box then spans these ranges
    /// and every finite primitive, so figures of one design space share one frame while their
    /// geometry changes. `None` fits the box to the finite primitives.
    pub axis_limits: Option<[[f64; 2]; 3]>,
    /// Optional title of the scene, such as the panel title of an evolution figure; empty draws
    /// none. [`scene3d_svg`] writes it as the plot title, so `FigureOptions::title` must then be
    /// empty.
    pub title: String,
}

/// The symbol of one scene legend entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneSymbol {
    /// A filled patch, for surfaces.
    Surface,
    /// A marker, for points: the glyph of the first point in the entry color, or a disc when no
    /// point has that color.
    Point,
    /// A solid line.
    Line,
    /// A dashed line.
    DashedLine,
    /// A dotted line.
    DottedLine,
    /// A hollow line: an outline in the entry color around a white core, the key of the
    /// compression members of [`truss_diagnostic_svg`](crate::truss_diagnostic_svg).
    HollowLine,
}

/// One legend entry of a scene: a label, its color, and the symbol of its primitives.
#[derive(Clone, Debug)]
pub struct SceneLegendEntry {
    /// Entry text, escaped and drawn with the markup of `FigureOptions::interpreter`. An empty
    /// label draws no legend entry, but the primitives of its color stay drawn. A scene whose
    /// entries all have empty labels draws no legend.
    pub label: String,
    /// Red, green, and blue components.
    pub color: [u8; 3],
    /// Symbol that matches the primitives the entry names.
    pub symbol: SceneSymbol,
    /// Append the number of finite points in the entry color to the label, such as
    /// "accepted (38)". Set it for a group of several points; a single design needs no count.
    /// Used only with [`SceneSymbol::Point`].
    pub count: bool,
}

/// Convert sampled level triangles to a scene, with one color and one translucent surface per
/// distinct level.
///
/// Levels are ordered quantities, so their colors follow a light-to-medium blue ramp from the
/// lowest to the highest level. The ramp stops short of navy, because stacked translucent
/// surfaces darken toward grey. The scene legend names each level. With several levels, each
/// surface also carries a direct label ("level 0.6") at its highest vertex, so nested surfaces
/// stay apart where translucency mixes their colors. Shells whose bounding boxes nest are named by
/// place, such as "level 0.25 (inner)", and take the ramp from inner (dark) to outer (light): an
/// inner shell is seen through the outer ones, so its apparent tone then agrees with its darker
/// key. The geometry is copied unchanged; the missing-cell counts stay in `data`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when `opacity` is
/// outside `[0, 1]`, when there are more than one million triangles or 64 distinct levels, or when
/// a level or a vertex coordinate is not finite.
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
            count: false,
        });
    }
    let mut top: Vec<Option<[f64; 3]>> = vec![None; levels.len()];
    for triangle in &data.triangles {
        let index = levels
            .iter()
            .position(|&level| level == triangle.level)
            .expect("every triangle level is listed");
        // A level surface can end at the grid border, so it is not marked closed.
        scene.triangles.push(Triangle3d {
            points: triangle.points,
            color: color_of(index),
            opacity,
            closed_surface: false,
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

/// Draw a three-dimensional scene with an orthographic camera.
///
/// An orthographic projection maps points along parallel viewing rays onto the screen plane, so it
/// has no perspective and one screen scale in both directions. The renderer paints the primitives
/// far to near (painter sorting): a triangle sorts by its mean depth, a segment by its midpoint,
/// and a marker at a segment end just after the nearest segment it joins, so a node lies on its
/// members. Markers, data segments, and faces share one depth order; only reference segments
/// ([`LineLayer::is_reference`]) go below all of them, and labels above. Painter sorting is a display
/// approximation: intersecting triangles can occlude imperfectly, and the figure proves no
/// hidden-surface order or numerical feasibility.
///
/// The figure is always `figure.width` by `figure.height` pixels, and the projected scene is
/// centered in the room that the title, notes, and legend leave. The bounding box of the data,
/// extended to [`Scene3d::axis_limits`] when given, is drawn as an open box, as Matplotlib draws
/// 3D axes: the three faces that turn away from the viewer are light grey panes with grid lines at
/// the labeled tick values, and no edge of the three near faces is drawn, so no box line crosses
/// the data. Each axis whose box edge projects to at least 40 pixels carries tick values and its
/// name from `camera.axis_labels` on one box edge, chosen as Matplotlib chooses it: the x axis on
/// the edge at the near y side and the far z side, the y axis at the near x and far z sides, and
/// the z axis at the near x and far y sides. So the vertical axis can be on either side, depending on
/// the azimuth, unless [`Camera3d::z_axis_left`] puts it on the left. An axis name moves outward until it clears the tick labels and the other names.
/// The room for this text comes from the data area that the title, notes, legend, and color key
/// leave. When the box text does not fit in the figure, the view is laid out again, up to three
/// times: names break on two lines, a vertical axis name turns to read upward, and the box
/// shrinks. The box never grows. Explicit `axes.x_limits` or `axes.y_limits` keep the first
/// layout. A note below the title says "each axis normalized separately" when
/// `camera.normalize_axes` is set, because the box then does not show physical proportions.
///
/// Triangles are shaded by their angle to the viewing direction (Lambert shading with the light at
/// the viewer), so curved surfaces read as 3D. Points take the glyph of [`Point3d::marker`].
/// Labels sit on white chips and are drawn last; a label that would overlap an earlier one is left
/// out, and a note on its own line above the count note counts these. A scene with a label keeps
/// that line free, so its data area is one note line lower. A surface key of `scene.legend` takes
/// the mean opacity of the triangles in its color. Labels take `figure.text_font_size`, notes
/// `legend_font_size`, tick numbers `axes_font_size`, axis names `label_font_size`, and the title
/// `title_font_size`;
/// `figure.interpreter` sets the markup of the axis names. The plot title is [`Scene3d::title`] or
/// `figure.title`. It is centered over the projected scene, not over the room of the axis names and
/// the color key, as a Matplotlib axes title is.
///
/// # Translucent surfaces and back-face culling
///
/// The translucent triangles of one color and opacity form one surface. The faces of a surface
/// share an SVG group that carries the opacity. Inside a group the faces are opaque and drawn far
/// to near, so only the nearest face shows at each pixel. A surface splits into several groups
/// only where the depth order needs it. A mark (a point, a segment, an opaque face, or a face of
/// another surface) is compared with each face that it overlaps on screen, by an exact test of
/// their convex footprints (a marker is a disc, a segment the rectangle of its stroke). The mark is
/// painted after the face when it lies in front of the face plane over the whole overlap, and
/// before the face when it lies behind it. A mark that crosses the plane has no one correct order.
/// Faces of the surface that overlap each other stay in one group. Without split faces, no paint
/// order is right for every scene: overlaps can form a depth cycle, and one mark of a cycle is then
/// painted too early. Each written face strokes its edges with a thin seam in its own color, which
/// closes the anti-aliasing cracks between neighboring faces. On an edge that two groups of one
/// surface share, only the group painted first strokes it, so the seam does not show the opacity
/// twice; a faint line can remain.
///
/// A viewing ray that meets a closed surface enters it through a front face before it can reach a
/// back face, so a back face never shows. A translucent face with [`Triangle3d::closed_surface`]
/// whose outward normal points away from the viewer is therefore not written. This about halves
/// the size of a closed surface. Its written faces take a wider seam stroke, which grows the
/// silhouette by 0.2 pixel. Faces of open surfaces and opaque faces are always written.
///
/// # Counts
///
/// `plotted` counts every finite primitive, written or culled; [`SvgPlot::hidden_back_faces`]
/// counts the culled faces. Each nonfinite primitive is counted once as skipped. A count note at
/// the bottom appears only when a primitive is not finite. It counts designs, the points with
/// [`PointRole::Design`]: "designs shown: 150; omitted as nonfinite: 2". Marks, segments, faces,
/// and labels are drawing details, not designs, so the note leaves them out. When a primitive
/// other than a design is not finite, the note adds "other items omitted as nonfinite: N". The
/// note wraps to the figure width, and the scene reserves exactly its lines.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when:
/// - both `scene.title` and `figure.title` are set, or `figure` or `axes` fail
///   [`FigureOptions::validate`] or [`AxesOptions::validate`];
/// - a camera angle is not finite, or the elevation is outside `[-90, 90]`;
/// - an axis name, label text, or legend label is too long or holds characters that XML forbids;
/// - the points, segments, triangles, and labels together exceed `figure.max_points`;
/// - a marker radius or line width is outside `(0, 32]`, or a point, line, or triangle opacity is
///   outside `[0, 1]`;
/// - `scene.legend` has more than 64 entries;
/// - `scene.axis_limits` are not finite and ordered.
pub fn scene3d_svg(
    scene: &Scene3d,
    camera: &Camera3d,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    render_scene(scene, camera, figure, axes, SceneRenderExtras::default())
}

/// One full turn of the camera around the vertical z axis at a constant elevation.
///
/// Azimuth is the viewing angle around the vertical axis; elevation is the viewing angle above
/// the horizontal plane. Both are in degrees, as in [`Camera3d`].
///
/// The turn has `n = round(duration × frames_per_second)` frames, rounded half to even (2.5 gives
/// 2 frames and 3.5 gives 4). Frame `k`, zero-based, views the scene from azimuth
/// `start + 360 × k / n` at the constant elevation. The last frame stops one step before the start
/// view, so a looping animation does not show the start view twice. `camera_position` sets both
/// start angles. Without it, `initial_azimuth` and `elevation` replace the angles of the camera
/// that [`azimuth_rotation_frame`] receives, and `None` keeps them.
#[derive(Clone, Debug, PartialEq)]
pub struct AzimuthRotationOptions {
    /// Azimuth of the first frame in degrees, finite. Default: `None`, which keeps the azimuth of
    /// the supplied camera.
    pub initial_azimuth: Option<f64>,
    /// Constant elevation in degrees, finite and within `[-90, 90]`. Default: `None`, which keeps
    /// the elevation of the supplied camera.
    pub elevation: Option<f64>,
    /// Viewing direction `[x, y, z]` from the center of the scene: finite, not all zero. It sets
    /// the azimuth `atan2(y, x)` and the elevation `atan2(z, hypot(x, y))`, in degrees. The view
    /// is orthographic, so only the direction counts, not the distance. It excludes
    /// `initial_azimuth` and `elevation`. Default: `None`.
    pub camera_position: Option<[f64; 3]>,
    /// Animation length in seconds, finite and positive. Default: `5`.
    pub duration: f64,
    /// Frame rate in frames per second, finite and positive. Default: `30`.
    pub frames_per_second: f64,
}

impl Default for AzimuthRotationOptions {
    /// Return a 5-second turn at 30 frames per second (150 frames) that starts at the supplied
    /// camera.
    fn default() -> Self {
        Self {
            initial_azimuth: None,
            elevation: None,
            camera_position: None,
            duration: 5.0,
            frames_per_second: 30.0,
        }
    }
}

impl AzimuthRotationOptions {
    /// Check every field, their combination, and the frame count.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput), in this order, when:
    /// - `duration` or `frames_per_second` is not finite and positive, or their product is not
    ///   finite;
    /// - the rounded frame count is below one, or not below 2^53 (the range of exact integers in
    ///   `f64`), or above the index range of the platform;
    /// - `initial_azimuth` is not finite, or `elevation` is not finite or lies outside `[-90, 90]`;
    /// - `camera_position` has a nonfinite coordinate or is all zero, or is set together with
    ///   `initial_azimuth` or `elevation`.
    pub fn validate(&self) -> Result<()> {
        self.frame_count().map(|_| ())
    }

    /// Return the number of frames of the turn, `round(duration × frames_per_second)` with ties
    /// to even: a count in `[1, 2^53)`.
    ///
    /// # Errors
    ///
    /// The errors of [`AzimuthRotationOptions::validate`].
    pub fn frame_count(&self) -> Result<usize> {
        if !(self.duration.is_finite() && self.duration > 0.0) {
            return Err(invalid("duration must be finite and positive"));
        }
        if !(self.frames_per_second.is_finite() && self.frames_per_second > 0.0) {
            return Err(invalid("frames_per_second must be finite and positive"));
        }
        let requested = self.duration * self.frames_per_second;
        if !requested.is_finite() {
            return Err(invalid("frame count must be finite"));
        }
        // Python `round` rounds half to even; `f64::round` would give 3 frames for 2.5.
        let rounded = requested.round_ties_even();
        if rounded < 1.0 {
            return Err(invalid("rounded frame count must be at least one"));
        }
        // 2^53 is the first integer above which `f64` skips integers, so smaller counts and
        // their frame indices convert exactly.
        if rounded >= 9_007_199_254_740_992.0 {
            return Err(invalid("rounded frame count must be below 2^53"));
        }
        let count = usize::try_from(rounded as u64)
            .map_err(|_| invalid("rounded frame count exceeds the index range of this platform"))?;
        if self
            .initial_azimuth
            .is_some_and(|azimuth| !azimuth.is_finite())
        {
            return Err(invalid("initial_azimuth must be finite"));
        }
        if self
            .elevation
            .is_some_and(|elevation| !valid_elevation(elevation))
        {
            return Err(invalid("elevation must be finite and within [-90, 90]"));
        }
        if let Some(position) = self.camera_position {
            if !position.iter().all(|v| v.is_finite()) || position.iter().all(|&v| v == 0.0) {
                return Err(invalid(
                    "camera_position must contain three finite coordinates that are not all zero",
                ));
            }
            if self.initial_azimuth.is_some() || self.elevation.is_some() {
                return Err(invalid(
                    "camera_position cannot be combined with initial_azimuth or elevation",
                ));
            }
        }
        Ok(count)
    }
}

/// Return whether an elevation is finite and within [-90, 90] degrees, the domain of the renderer.
fn valid_elevation(elevation: f64) -> bool {
    elevation.is_finite() && elevation.abs() <= 90.0
}

/// One rendered view of an azimuth turn.
#[derive(Clone, Debug)]
pub struct AzimuthRotationFrame {
    /// Zero-based frame index.
    pub index: usize,
    /// Camera of this frame: the azimuth of the schedule wrapped into [0, 360), the elevation of
    /// the turn, and the other fields of the supplied camera.
    pub camera: Camera3d,
    /// The rendered SVG view with its plotted and skipped counts.
    pub plot: SvgPlot,
}

/// Render frame `frame` of one full azimuth turn of a scene, with the scale and size that every
/// frame of the turn shares.
///
/// The frame is drawn as [`scene3d_svg`] draws one view. `camera` starts the turn unless `rotation`
/// replaces its angles, and every frame keeps its `normalize_axes` and `axis_labels`. The frame
/// camera has the azimuth of the schedule of [`AzimuthRotationOptions`], wrapped into `[0, 360)`. A
/// whole turn is a loop over `0..rotation.frame_count()?`, or a frame writer that calls
/// `|k| Ok(azimuth_rotation_frame(&scene, &camera, &rotation, &figure, &axes, k)?.plot)` once per
/// frame. The function keeps nothing between calls, so memory does not depend on the frame count,
/// and the borrowed scene and camera stay unchanged.
///
/// Every frame uses one fixed projected window, `[-R, R]` on both screen axes, where `R` is the
/// radius of the sphere through the corners of the data box. An orthographic projection never
/// lengthens a distance, and the renderer centers the data box at the origin, so this window holds
/// the whole scene in every view direction. So every frame of one turn has the same width and
/// height, as a GIF or a frame slider needs. A frame is not laid out again for the box text, because the scale would then change
/// between frames, so a long axis name beside the box can pass the figure edge. Explicit
/// `axes.x_limits` and `axes.y_limits` replace the window in every frame. An empty scene
/// gives frames with the empty-scene axes of [`scene3d_svg`].
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput), before rendering, in this
/// order: the errors of [`AzimuthRotationOptions::validate`] and of [`FigureOptions::validate`] or
/// [`AxesOptions::validate`]; a start azimuth from `camera` that is not finite, or a start
/// elevation outside `[-90, 90]`; and `frame` not below the frame count. The errors of
/// [`scene3d_svg`] follow.
pub fn azimuth_rotation_frame(
    scene: &Scene3d,
    camera: &Camera3d,
    rotation: &AzimuthRotationOptions,
    figure: &FigureOptions,
    axes: &AxesOptions,
    frame: usize,
) -> Result<AzimuthRotationFrame> {
    let count = rotation.frame_count()?;
    figure.validate()?;
    axes.validate()?;
    let (start, elevation) = match rotation.camera_position {
        Some([x, y, z]) => (y.atan2(x).to_degrees(), z.atan2(x.hypot(y)).to_degrees()),
        None => (
            rotation.initial_azimuth.unwrap_or(camera.azimuth),
            rotation.elevation.unwrap_or(camera.elevation),
        ),
    };
    if !start.is_finite() {
        return Err(invalid(
            "camera angles must be finite and elevation within [-90,90]",
        ));
    }
    if !valid_elevation(elevation) {
        return Err(invalid("elevation must be finite and within [-90, 90]"));
    }
    if frame >= count {
        return Err(invalid(&format!(
            "frame {frame} is outside the {count} frames of this rotation"
        )));
    }
    // `360 * frame` is exact, then one correctly rounded division, so the angles agree to the
    // last bit with the schedule `start + 360 k / n` before wrapping. `rem_euclid` can return
    // exactly 360 for a tiny negative sum; that is the start view, 0.
    let turned = (start + 360.0 * frame as f64 / count as f64).rem_euclid(360.0);
    let frame_camera = Camera3d {
        azimuth: if turned == 360.0 { 0.0 } else { turned },
        elevation,
        ..camera.clone()
    };
    let plot = render_scene(
        scene,
        &frame_camera,
        figure,
        axes,
        SceneRenderExtras {
            turn_frame: true,
            ..SceneRenderExtras::default()
        },
    )?;
    Ok(AzimuthRotationFrame {
        index: frame,
        camera: frame_camera,
        plot,
    })
}

/// Write one full azimuth turn of a scene as a looping GIF file, in batches of frames.
///
/// Needs the Cargo feature `gif-export`. The frames of [`azimuth_rotation_frame`] go through
/// [`crate::animation::write_gif`]: `gif.workers` threads (default: every available thread)
/// build, rasterize, and quantize the frames of one batch to at most 256 colors, and the calling
/// thread writes them in frame order. The file is byte-identical for every thread count, and
/// `WorkerCount::ONE` renders and writes one frame at a time. Memory holds at most a batch of 4
/// quantized frames per thread (one byte per pixel) and one frame in work per thread, so it does
/// not grow with the frame count. A long turn still takes a long time and makes a large file.
///
/// `gif` gives the GIF options, or `None` for [`crate::animation::GifOptions::default`]. The
/// function writes exactly to `path`, whose parent folder must exist, and does not change the
/// suffix. It returns the [`crate::animation::GifSummary`] of the published file, with
/// `rotation.frame_count()` frames.
///
/// Every frame has the delay `gif.frame_delay_milliseconds`, or else
/// `round(1000 / frames_per_second)` milliseconds with ties to even, stored as `floor(delay / 10)`
/// hundredths of a second: 30 frames per second give 3 hundredths and 60 give 1, so the playback
/// rate follows `rotation.frames_per_second`.
/// `gif.loop_count` 0 (the default) repeats forever, and `n > 0` repeats `n` times after the first
/// play.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput), before any file work, in
/// this order: the errors of [`AzimuthRotationOptions::validate`], [`FigureOptions::validate`],
/// [`AxesOptions::validate`], and [`crate::animation::GifOptions::validate`]; a resolved delay
/// above 655350 milliseconds (the 16-bit GIF field, reached below about 0.0015 frames per second);
/// and a missing parent folder.
/// Then the errors of [`azimuth_rotation_frame`] and the raster, size, and file errors of the GIF
/// writer follow. A failed export keeps the previous file at `path` and removes its temporary
/// file.
///
/// # Examples
///
/// ```no_run
/// use designopt_plotting::animation::GifOptions;
/// use designopt_plotting::{
///     AxesOptions, AzimuthRotationOptions, Camera3d, FigureOptions, Line3d, LineLayer, LinePattern,
///     Scene3d, azimuth_rotation_gif,
/// };
///
/// let scene = Scene3d {
///     lines: vec![Line3d {
///         points: [[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]],
///         color: designopt_plotting::style::BLUE,
///         width: 1.8,
///         pattern: LinePattern::Solid,
///         opacity: 1.0,
///         layer: LineLayer::Data,
///     }],
///     ..Scene3d::default()
/// };
/// let rotation = AzimuthRotationOptions { duration: 2.0, frames_per_second: 12.0, ..Default::default() };
/// let gif = GifOptions { scale: Some(0.5), ..GifOptions::default() };
/// let summary = azimuth_rotation_gif(
///     &scene,
///     &Camera3d::default(),
///     &rotation,
///     &FigureOptions::default(),
///     &AxesOptions::default(),
///     Some(&gif),
///     "rotation.gif",
/// )?;
/// assert_eq!(summary.frame_count, 24);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
#[cfg(feature = "gif-export")]
pub fn azimuth_rotation_gif(
    scene: &Scene3d,
    camera: &Camera3d,
    rotation: &AzimuthRotationOptions,
    figure: &FigureOptions,
    axes: &AxesOptions,
    gif: Option<&crate::animation::GifOptions>,
    path: impl AsRef<std::path::Path>,
) -> Result<crate::animation::GifSummary> {
    // The writer checks the GIF options and the resolved delay before it opens its temporary file;
    // these two checks would otherwise run only in the first frame, after that file exists.
    let frame_count = rotation.frame_count()?;
    figure.validate()?;
    axes.validate()?;
    let defaults;
    let gif = match gif {
        Some(gif) => gif,
        None => {
            defaults = crate::animation::GifOptions::default();
            &defaults
        }
    };
    crate::animation::write_gif(
        path,
        frame_count,
        rotation.frames_per_second,
        gif,
        |frame| Ok(azimuth_rotation_frame(scene, camera, rotation, figure, axes, frame)?.plot),
    )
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
    /// Color keys whose room the scene keeps beside it without drawing them; the widest of these
    /// and `colorbar` sets the room (see [`crate::frame::Decor::colorbar_room`]). Default: none.
    pub(crate) colorbar_room: Vec<Colorbar>,
    /// Escaped note below the title, after the axis-scaling note of a normalized camera. Default:
    /// empty, which adds nothing.
    pub(crate) extra_note: String,
    /// Write the axis-scaling note of a normalized camera below the title. A figure of several
    /// scenes with one camera sets it to false and writes the note once. Default: true.
    pub(crate) camera_note: bool,
    /// Escaped count note that replaces the design count of the scene. The caller follows the
    /// rule of [`crate::frame::CountNote`]: the note is empty unless an item is omitted, and empty
    /// in a panel whose figure writes one count note for all panels. Default: none, which keeps
    /// the design count, written only when a design or another primitive is not finite.
    pub(crate) count_note: Option<String>,
    /// Font size of the scene labels in pixels, finite within (0,64]. The label overlap test
    /// uses it. Default: `None`, which is [`FigureOptions::text_font_size`], the size of annotation
    /// chips.
    pub(crate) label_font_size: Option<f64>,
    /// Text color of the scene labels. A light color is drawn with its channels scaled by 0.6.
    /// Default: [`crate::style::NEUTRAL_COLOR`].
    pub(crate) label_color: [u8; 3],
    /// Draw a white chip (rounded box, opacity 0.92) behind each label. Without the chip, the
    /// text has no box and no halo. Default: true.
    pub(crate) label_chip: bool,
    /// Draw one frame of an azimuth turn: the fixed window `[-R, R]` of [`azimuth_rotation_frame`]
    /// replaces the fitted extent of the view, so every frame of the turn has one size. Default:
    /// false.
    pub(crate) turn_frame: bool,
    /// Support triangles at supported nodes, drawn in screen space with
    /// [`crate::frame::support_svg`] (apex at the node). They are depth-sorted with the scene
    /// points: like a point marker, a support at a segment end sorts just after the nearest
    /// segment it joins, and it is drawn before a point marker at the same node, so the marker
    /// stays on top. The box covers their positions. Default: none, which draws nothing.
    pub(crate) supports: Vec<SceneSupport>,
    /// Draw the bounding-box axes with their panes, ticks, and axis names. False leaves them out,
    /// for figures that hide their axes, and the scene then fills the data area with a margin of
    /// at least [`BOXLESS_MARGIN`] on every side, wider where a label chip needs room. Default:
    /// true.
    pub(crate) box_axes: bool,
    /// Draw the box axes as an open wire box: all twelve box edges as thin light-grey lines, with
    /// no panes and no grid lines. The ticks and axis names stay. For a small panel, where the
    /// panes and grids crowd the surface. Default: false.
    pub(crate) wire_box: bool,
    /// Text style of each scene label, in the order of `Scene3d::labels`, so labels of several
    /// sources (such as the member numbers of several trusses) keep their own styles. A label
    /// without an entry uses `label_font_size`, `label_color`, and `label_chip`. The overlap test
    /// of two labels uses the mean of their font sizes as the box height, which is the shared
    /// size when both sizes are equal. Default: empty, so every label uses the shared style.
    pub(crate) label_styles: Vec<SceneLabelStyle>,
    /// SVG dash array that replaces the pattern of each scene line, in the order of
    /// `Scene3d::lines`, such as the short dashes of a gradient-arrow shaft. The dash applies
    /// after projection, with butt caps, so its dashes and gaps keep their screen length. A line
    /// without an entry, or with `None`, keeps its pattern. Default: empty.
    pub(crate) line_dashes: Vec<Option<&'static str>>,
    /// Draw each scene line with a `true` entry, in the order of `Scene3d::lines`, as a hollow
    /// line: an outline in its color, [`HOLLOW_WIDTH_FACTOR`] times its width, around a white
    /// core, [`HOLLOW_CORE_FACTOR`] times its width, both with flat (butt) ends. The outline and the
    /// core are one primitive of the depth sort, so no other primitive comes between them. The
    /// compression members of a truss diagram use it. A hollow line replaces the pattern and
    /// the dash of `line_dashes`. Default: empty.
    pub(crate) hollow_lines: Vec<bool>,
    /// Outline the discs of a truss response so joints stand out against hollow bars.
    pub(crate) outline_joints: bool,
    /// Upper bound of the color-key height in pixels, finite and positive; a key never exceeds
    /// the data area. Default: 320.
    pub(crate) key_max_height: f64,
}

/// Text style of one scene label, for [`SceneRenderExtras::label_styles`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SceneLabelStyle {
    /// Font size in pixels, finite within (0,64].
    pub(crate) font_size: f64,
    /// Text color. A light color is drawn with its channels scaled by 0.6.
    pub(crate) color: [u8; 3],
    /// Draw a white chip (rounded box, opacity 0.92) behind the label.
    pub(crate) chip: bool,
    /// Center the label on its joint in a dark circle.
    pub(crate) node_number: bool,
}

impl SceneLabelStyle {
    /// The number replaces the joint marker so that its position stays unambiguous.
    pub(crate) fn node(font_size: f64) -> Self {
        Self {
            font_size,
            color: crate::style::NEUTRAL_COLOR,
            chip: false,
            node_number: true,
        }
    }
}

/// Draw a joint number with a high-contrast background over its incident bars.
pub(crate) fn node_number(svg: &mut String, x: f64, y: f64, text: &str, size: f64) {
    let radius = (size * 0.62).max(text_width(text, size) * 0.5 + 2.0);
    let color = hex(crate::style::NEUTRAL_COLOR);
    write!(svg, r##"<circle cx="{x:.2}" cy="{y:.2}" r="{radius:.2}" fill="{color}"/><text x="{x:.2}" y="{:.2}" font-size="{size}" text-anchor="middle" fill="#ffffff">{text}</text>"##, y + size * 0.33).unwrap();
}

/// One support triangle of a scene, for [`SceneRenderExtras::supports`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SceneSupport {
    /// Finite node position. A nonfinite position draws nothing.
    pub(crate) position: [f64; 3],
    /// True for a pinned support (filled triangle), false for a roller support (open triangle).
    pub(crate) filled: bool,
    /// Place the base to the left of the node.
    pub(crate) sideways: bool,
    /// Keep a larger base visible behind the node number.
    pub(crate) numbered: bool,
}

impl Default for SceneRenderExtras {
    /// Add no legend, color key, note, or supports, draw every label as neutral grey text of the
    /// general text size on a white chip, draw the box axes, and fit the window to the view.
    fn default() -> Self {
        Self {
            legend: Vec::new(),
            colorbar: None,
            colorbar_room: Vec::new(),
            extra_note: String::new(),
            camera_note: true,
            count_note: None,
            label_font_size: None,
            label_color: crate::style::NEUTRAL_COLOR,
            label_chip: true,
            turn_frame: false,
            supports: Vec::new(),
            box_axes: true,
            wire_box: false,
            label_styles: Vec::new(),
            line_dashes: Vec::new(),
            hollow_lines: Vec::new(),
            outline_joints: false,
            key_max_height: 320.0,
        }
    }
}

/// Draw a scene with the additions of `extras`: extra legend entries, an optional color key, an
/// optional escaped note below the title, an optional count note that replaces the design count,
/// the shared and the per-label text styles, the frame rule of an azimuth turn, support
/// triangles, and the switch of the box axes. See [`scene3d_svg`] for the drawing rules, the
/// back-face culling, and the counts.
/// Support triangles do not enter the counts or the primitive limit; the caller counts them.
pub(crate) fn render_scene(
    scene: &Scene3d,
    camera: &Camera3d,
    figure: &FigureOptions,
    axes: &AxesOptions,
    extras: SceneRenderExtras,
) -> Result<SvgPlot> {
    let SceneRenderExtras {
        legend,
        colorbar,
        colorbar_room,
        extra_note,
        camera_note,
        count_note,
        label_font_size,
        label_color,
        label_chip,
        turn_frame,
        supports,
        box_axes,
        wire_box,
        label_styles,
        line_dashes,
        hollow_lines,
        outline_joints,
        key_max_height,
    } = extras;
    // The scene title is the plot title. A figure has one title line, so only one of the two
    // titles may be set.
    if !scene.title.is_empty() && !figure.title.is_empty() {
        return Err(invalid(
            "set the plot title in Scene3d::title or in FigureOptions::title, not both",
        ));
    }
    let titled;
    let figure = if scene.title.is_empty() {
        figure
    } else {
        titled = FigureOptions {
            title: scene.title.clone(),
            ..figure.clone()
        };
        &titled
    };
    figure.validate()?;
    axes.validate()?;
    let label_font_size = label_font_size.unwrap_or(figure.text_font_size);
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
    if count > figure.max_points {
        return Err(invalid("scene exceeds primitive limit"));
    }
    let unit = |value: f64| value.is_finite() && (0.0..=1.0).contains(&value);
    for p in &scene.points {
        if !p.radius.is_finite() || p.radius <= 0.0 || p.radius > 32.0 {
            return Err(invalid("marker radius must be within (0,32]"));
        }
        if !unit(p.opacity) {
            return Err(invalid("marker opacity must be within [0,1]"));
        }
    }
    for line in &scene.lines {
        if !line.width.is_finite() || line.width <= 0.0 || line.width > 32.0 {
            return Err(invalid("line width must be within (0,32]"));
        }
        if !unit(line.opacity) {
            return Err(invalid("line opacity must be within [0,1]"));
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
    if scene
        .axis_limits
        .iter()
        .flatten()
        .any(|[low, high]| !(low.is_finite() && high.is_finite() && low <= high))
    {
        return Err(invalid("scene axis limits must be finite and ordered"));
    }
    let mut legend = legend;
    for entry in &scene.legend {
        label_check(&entry.label)?;
        // The legend rule: an entry without text names nothing, so it gets no key.
        if entry.label.is_empty() {
            continue;
        }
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
            // A point key copies the glyph of the points in its color.
            SceneSymbol::Point => {
                match scene
                    .points
                    .iter()
                    .find(|p| p.color == entry.color)
                    .map_or(SceneMarker::Disc, |p| p.marker)
                {
                    SceneMarker::Ring => Handle::OpenMarker {
                        color: entry.color,
                        shape: Shape::Circle,
                        width: RING_WIDTH,
                        radius: None,
                    },
                    SceneMarker::Disc => Handle::Marker {
                        color: entry.color,
                        shape: Shape::Circle,
                    },
                    SceneMarker::Cross => Handle::Marker {
                        color: entry.color,
                        shape: Shape::Cross,
                    },
                }
            }
            SceneSymbol::Line | SceneSymbol::DashedLine | SceneSymbol::DottedLine => {
                let pattern = match entry.symbol {
                    SceneSymbol::DashedLine => LinePattern::Dashed,
                    SceneSymbol::DottedLine => LinePattern::Dotted,
                    _ => LinePattern::Solid,
                };
                Handle::PatternLine {
                    color: entry.color,
                    width: 2.0,
                    dash: pattern.dash_array(2.0),
                }
            }
            SceneSymbol::HollowLine => Handle::HollowLine {
                color: entry.color,
                width: 2.0,
            },
        };
        // An entry that asks for it counts the finite points of its color.
        let text = if entry.count && entry.symbol == SceneSymbol::Point {
            let count = scene
                .points
                .iter()
                .filter(|p| p.color == entry.color && finite(&p.position))
                .count();
            format!("{} ({count})", figure.text().markup(&entry.label))
        } else {
            figure.text().markup(&entry.label)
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
        .chain(
            supports
                .iter()
                .filter(|s| finite(&s.position))
                .map(|s| s.position),
        )
        .collect();
    // The box covers the supplied axis limits and the data.
    let cube_axes: [Axis; 3] = std::array::from_fn(|i| {
        extent(
            vertices
                .iter()
                .map(|p| p[i])
                .chain(scene.axis_limits.iter().flat_map(|limits| limits[i])),
        )
    });
    let scale = cube_axes
        .iter()
        .flat_map(|a| [a.low.abs(), a.high.abs()])
        .fold(f64::MIN_POSITIVE, f64::max);
    let center = cube_axes.map(|a| a.low / scale * 0.5 + a.high / scale * 0.5);
    let rotation = rotation(camera);
    let project = |p: [f64; 3]| {
        let scaled = std::array::from_fn(|i| {
            if camera.normalize_axes {
                if cube_axes[i].low == cube_axes[i].high {
                    0.0
                } else {
                    cube_axes[i].fraction(p[i]) - 0.5
                }
            } else {
                p[i] / scale - center[i]
            }
        });
        transform(scaled, rotation)
    };
    // The bounding box of the data carries the numerical scale: its corners belong to the view.
    let corners: Vec<[f64; 3]> = if vertices.is_empty() && scene.axis_limits.is_none() {
        Vec::new()
    } else {
        (0..8)
            .map(|c| {
                std::array::from_fn(|i| {
                    if c >> i & 1 == 1 {
                        cube_axes[i].high
                    } else {
                        cube_axes[i].low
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
    // A turn frame fits the sphere through the box corners instead of this view: in the projected
    // coordinates the box is centered at the origin, so its corners lie at the distance `radius`
    // from the center in every view, and no projected point leaves `[-radius, radius]`.
    let fitted = |coordinate: usize| {
        if turn_frame {
            let radius = cube_axes
                .iter()
                .map(|a| {
                    let half = if camera.normalize_axes {
                        if a.low == a.high { 0.0 } else { 0.5 }
                    } else {
                        (a.high / scale - a.low / scale) / 2.0
                    };
                    half * half
                })
                .sum::<f64>()
                .sqrt();
            Axis {
                low: -radius,
                high: radius,
            }
        } else {
            extent(projected.iter().map(|p| p[coordinate]))
        }
    };
    // The title is centered over the projected content, not over the room of the box text and
    // the color key.
    let content_x = fitted(0);
    let title_center = Some((content_x.low + content_x.high) / 2.0);
    let mut x = axes
        .x_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or(content_x);
    let mut y = axes
        .y_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| fitted(1));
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
    // A surface group holds many triangles, so the count uses the finite primitives, not the
    // entries of the drawing list.
    let finite_count = scene.points.iter().filter(|p| finite(&p.position)).count()
        + scene
            .lines
            .iter()
            .filter(|l| l.points.iter().all(finite))
            .count()
        + scene
            .triangles
            .iter()
            .filter(|t| t.points.iter().all(finite))
            .count()
        + scene.labels.iter().filter(|l| finite(&l.position)).count();
    // The count note counts designs; marks, segments, faces, and labels are drawing details. A
    // nonfinite primitive of another kind is still reported, so no omission goes unnoticed. The
    // note is known before the layout, so the figure reserves exactly its wrapped lines.
    let count_text = count_note.unwrap_or_else(|| {
        let designs = scene.points.iter().filter(|p| p.role == PointRole::Design);
        let shown = designs.clone().filter(|p| finite(&p.position)).count();
        let omitted = designs.count() - shown;
        let others = count - finite_count - omitted;
        if omitted + others == 0 {
            return String::new();
        }
        let mut parts = Vec::new();
        if shown + omitted > 0 {
            parts.push(crate::frame::count_note("designs", shown, omitted));
        }
        if others > 0 {
            parts.push(format!("other items omitted as nonfinite: {others}"));
        }
        parts.join("; ")
    });
    // Only a normalized view changes how the box reads: its proportions are then not physical.
    // An extra note that starts with a line break begins a new line instead of a "; " part.
    let mut note = if camera.normalize_axes && camera_note {
        "each axis normalized separately".to_string()
    } else {
        String::new()
    };
    if !extra_note.is_empty() {
        if note.is_empty() {
            note.push_str(extra_note.trim_start_matches('\n'));
        } else {
            if !extra_note.starts_with('\n') {
                note.push_str("; ");
            }
            note.push_str(&extra_note);
        }
    }
    // One screen scale in both directions preserves angles and the projected shape.
    // Point keys copy the drawn size and opacity of the designs (the median radius and opacity of
    // the finite design points, or of all finite points without designs).
    let designs_only = scene.points.iter().any(|p| p.role == PointRole::Design);
    let keyed = || {
        scene
            .points
            .iter()
            .filter(move |p| finite(&p.position) && (!designs_only || p.role == PointRole::Design))
    };
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied()
    };
    let legend_marker = median(keyed().map(|p| p.radius).collect())
        .zip(median(keyed().map(|p| p.opacity).collect()));
    let decor = Decor {
        legend,
        colorbar,
        colorbar_room,
        legend_marker,
        equal_aspect: true,
        axes: false,
        note,
        pad: false,
        title_center,
        colorbar_max_height: Some(key_max_height),
        left_margin: Some(SCENE_MARGIN),
        // The overlap of labels is known only after the layout, so a scene with a label keeps
        // the lines of the left-out label note. At most every finite label is left out.
        reserved_note: match scene.labels.iter().filter(|l| finite(&l.position)).count() {
            0 => None,
            labels => Some(left_out_note(labels)),
        },
        count_note: crate::frame::CountNote::Known(count_text.clone()),
        name: Some(format!(
            "{} over {} and {} (3D view)",
            camera.axis_labels[2], camera.axis_labels[0], camera.axis_labels[1]
        )),
        ..Decor::default()
    };
    let shared_label = SceneLabelStyle {
        font_size: label_font_size,
        color: label_color,
        chip: label_chip,
        node_number: false,
    };
    let label_style = |index: usize| label_styles.get(index).copied().unwrap_or(shared_label);
    // Room for the tick labels and axis names of the box, in pixels. Labels sit below the box and
    // beside it, so the bottom and the sides get a tick label, an axis name, and 28 pixels of gaps
    // (58 pixels at the default sizes), and the top one axis name (16 pixels). These are text
    // heights: beside the box the tick labels are horizontal and can need more room, which the
    // layout checks after it draws the box (see `fit_box_text` below). A scene without box axes
    // keeps at least `BOXLESS_MARGIN` on every side, so it is centered in its data area, and
    // reserves room for its labels below.
    let (side, top) = if box_axes {
        (
            figure.axes_font_size + figure.label_font_size + 28.0,
            figure.label_font_size,
        )
    } else {
        (BOXLESS_MARGIN, BOXLESS_MARGIN)
    };
    // Rooms on the left, right, bottom, and top of the projected scene, in pixels.
    let mut room = [side, side, side, top];
    if span > 0.0 && (axes.x_limits.is_none() || axes.y_limits.is_none()) {
        // The scale comes from the data area that the title, notes, legend, and color key leave:
        // a first canvas measures it. The widest and tallest data areas are those of
        // `fit_box_text` below.
        let probe = Canvas::new(figure, axes, x, y, &decor)?;
        let widest = probe.width + 2.0 * (probe.left - SCENE_MARGIN);
        // Projected units per pixel that fit the scene with the rooms `[left, right, bottom, top]`.
        let per_pixel_for = |[left, right, bottom, top]: [f64; 4]| {
            ((x.high - x.low) / (widest - left - right).max(80.0))
                .max((y.high - y.low) / (probe.room_height - bottom - top).max(60.0))
        };
        if !box_axes {
            // A label chip reaches `[dx, dy]` pixels from its projected anchor `[u, v]`: half its
            // width and height, and one label more where the label moves beside a point marker
            // (see the label placement below). A side gets the room that its labels pass the
            // scene by. That room is measured at the scale of the largest rooms, which has more
            // units per pixel than the final scale, so each label keeps its room at the final
            // scale.
            let reach: Vec<([f64; 2], [f64; 2])> = scene
                .labels
                .iter()
                .enumerate()
                .filter(|(_, label)| finite(&label.position))
                .map(|(index, label)| {
                    let q = project(label.position);
                    let size = label_style(index).font_size;
                    let half = crate::fonts::text_width(
                        &crate::label_markup(&label.text, crate::TextInterpreter::Tex),
                        size,
                    ) / 2.0
                        + 4.0;
                    let beside = scene.points.iter().any(|p| p.position == label.position);
                    let chip = (size + 3.0) / 2.0;
                    let dx = if beside { 2.0 * half + 5.0 } else { half };
                    let dy = if beside { size + chip } else { chip };
                    ([q[0], q[1]], [dx, dy])
                })
                .collect();
            let largest = |k: usize| reach.iter().map(|r| r.1[k]).fold(side, f64::max);
            let coarse = per_pixel_for([largest(0), largest(0), largest(1), largest(1)]);
            for ([u, v], [dx, dy]) in reach {
                let passing = [
                    dx - (u - x.low) / coarse,
                    dx - (x.high - u) / coarse,
                    dy - (v - y.low) / coarse,
                    dy - (y.high - v) / coarse,
                ];
                room = std::array::from_fn(|k| room[k].max(passing[k]));
            }
        }
        let per_pixel = per_pixel_for(room);
        if axes.x_limits.is_none() {
            x = Axis {
                low: x.low - room[0] * per_pixel,
                high: x.high + room[1] * per_pixel,
            };
        }
        if axes.y_limits.is_none() {
            y = Axis {
                low: y.low - room[2] * per_pixel,
                high: y.high + room[3] * per_pixel,
            };
        }
    }
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    // The box axes lie under the data, outside the clipped data group, so labels stay whole.
    if box_axes {
        // `names` is the form of the axis names (see `NameForm`).
        let box_axes_on = |canvas: &Canvas, names: NameForm| {
            draw_box_axes(
                canvas.text,
                &cube_axes,
                camera,
                names,
                wire_box,
                &|p: [f64; 3]| {
                    let q = project(p);
                    canvas.point(q[0], q[1])
                },
            )
        };
        let mut names = NameForm::OneLine;
        let mut drawn = box_axes_on(&canvas, names);
        // Beside the box, the tick labels and the x and y names are horizontal text, so the room
        // that they need there is their width. The first layout takes its room from text heights,
        // so a long axis name can pass the figure edge. `fit_box_text` checks the drawn text and
        // returns the ranges of a new layout and the form of its names when the text does not fit;
        // a view whose text fits keeps its layout. The text of each new layout is measured and
        // checked again at its final scale, with the edges that it draws; after three new layouts
        // the last one stays. Explicit limits and the shared scale of a turn frame keep the first
        // layout.
        if !turn_frame && axes.x_limits.is_none() && axes.y_limits.is_none() {
            let key = decor.colorbar.is_some() || !decor.colorbar_room.is_empty();
            // The data height of the first layout. A new layout keeps it, so the data area and
            // the color key keep the size that they have without the new layout.
            let first_height = canvas.height;
            let fit_box_text = |canvas: &Canvas, drawn: &BoxText| {
                // The widest data area: the canvas centers a narrower one between its margins.
                let widest = canvas.width + 2.0 * (canvas.left - SCENE_MARGIN);
                let right_margin = figure.width as f64 - SCENE_MARGIN - widest;
                // The text fits when it keeps `TEXT_EDGE` pixels inside the left and right
                // figure edges, stays inside the data area on the side of a color key, lies
                // between the top and the bottom of the figure, and no axis name crosses a tick
                // label or another axis name. The 1e-6-pixel tolerance absorbs the rounding of a
                // new layout that puts the text exactly at a limit.
                let right_limit = if key {
                    canvas.left + canvas.width
                } else {
                    figure.width as f64 - TEXT_EDGE
                };
                let inside = drawn.bounds.is_none_or(|[left, right, top, bottom]| {
                    left >= TEXT_EDGE - 1e-6
                        && right <= right_limit + 1e-6
                        && top >= -1e-6
                        && bottom <= canvas.figure_height + 1e-6
                });
                if (inside && !drawn.crossing) || corners.is_empty() {
                    return None;
                }
                // How far the text may pass the widest data area on each side.
                let reserve_left = SCENE_MARGIN - TEXT_EDGE;
                let reserve_right = if key { 0.0 } else { right_margin - TEXT_EDGE };
                // The tallest data area: the room of the data area, the figure height without
                // the bands above and below the data area. Half a pixel stays spare for the
                // rounding of the figure height to whole pixels.
                let tallest_area = canvas.room_height - 0.5;
                // The projected box, and the box text at `scale` pixels per projected unit with
                // the names in the form `names`. The box text layout depends only on screen
                // distances, so a plain scaled map measures it; its y axis points down.
                let box_x = extent(corners.iter().map(|&c| project(c)[0]));
                let box_y = extent(corners.iter().map(|&c| project(c)[1]));
                let (box_width, box_height) = (box_x.high - box_x.low, box_y.high - box_y.low);
                let measure = |scale: f64, names: NameForm| {
                    draw_box_axes(
                        canvas.text,
                        &cube_axes,
                        camera,
                        names,
                        wire_box,
                        &|p: [f64; 3]| {
                            let q = project(p);
                            (q[0] * scale, -q[1] * scale)
                        },
                    )
                };
                // The new scale never exceeds the current one, so the box never grows and no
                // edge that is shorter than 40 pixels now (and so has no ticks and name) gets
                // them. An edge that has them now keeps them: the four edges along axis i
                // project to one length, and `draw_box_axes` labels them while that length is at
                // least 40 pixels, so the scale stays at or above 40 pixels over the length of
                // every labeled axis (`keep`).
                let current = canvas.width / (canvas.x.high - canvas.x.low);
                let keep = (0..3)
                    .filter_map(|i| {
                        let (p, q) = (project(corners[0]), project(corners[1 << i]));
                        let length = (q[0] - p[0]).hypot(q[1] - p[1]);
                        (length * current >= 40.0).then(|| 40.0 / length * (1.0 + 1e-9))
                    })
                    .fold(0.0, f64::max);
                // Four stages, each narrower than the one before: one-line names with a box of at
                // least 80 pixels of width; two-line names with that box; two-line names and
                // turned names of the axes that run mostly vertically, with that box; the same
                // names with the smallest box that keeps every labeled axis. A box that is
                // narrower already keeps its width. A stage fits when its text fits beside the
                // box, its box and the rooms below and above fit the tallest data area, and no
                // name crosses a tick label or another name. The first stage that fits gives the
                // layout; when none fits, the last one does.
                let stages = [
                    (NameForm::OneLine, 80.0),
                    (NameForm::TwoLines, 80.0),
                    (NameForm::TwoLinesTurned, 80.0),
                    (NameForm::TwoLinesTurned, 0.0),
                ];
                let last = stages.len() - 1;
                for (stage, (names, smallest_box)) in stages.into_iter().enumerate() {
                    let floor = (smallest_box / box_width).max(keep);
                    // The first layout's rooms below and above the box, with one name line more
                    // below for two-line names.
                    let least_bottom = side
                        + if names == NameForm::OneLine {
                            0.0
                        } else {
                            NAME_LINE_STEP * canvas.text.label
                        };
                    // The box gets the width that the widest data area keeps after the room for
                    // the text on both sides, down to `floor`, and the height that the tallest
                    // data area keeps after the room for the text below and above it (at least
                    // the first layout's rooms). A smaller box moves names at edge midpoints
                    // closer to the box ends, so the text is measured again at each new scale
                    // until the scale stays (a fixed-point iteration from above).
                    let mut scale = current;
                    let (mut left, mut right, mut above, mut below) = (0.0, 0.0, top, least_bottom);
                    let mut crossing = false;
                    for _ in 0..8 {
                        let text = measure(scale, names);
                        crossing = text.crossing;
                        let (box_left, box_right) = (box_x.low * scale, box_x.high * scale);
                        let (box_top, box_bottom) = (-box_y.high * scale, -box_y.low * scale);
                        let [low, high, up, down] = text
                            .bounds
                            .unwrap_or([box_left, box_right, box_top, box_bottom]);
                        left = (box_left - low - reserve_left).max(0.0);
                        right = (high - box_right - reserve_right).max(0.0);
                        above = top.max(box_top - up);
                        below = least_bottom.max(down - box_bottom);
                        let fitted = scale
                            .min(((widest - left - right) / box_width).max(floor))
                            .min((tallest_area - above - below).max(60.0) / box_height);
                        if fitted == scale {
                            break;
                        }
                        scale = fitted;
                    }
                    let fits = !crossing
                        && box_width * scale + left + right <= widest + 1e-6
                        && box_height * scale + above + below <= tallest_area + 1e-6;
                    if !fits && stage < last {
                        continue;
                    }
                    // Ranges that the canvas draws at `scale` exactly. The x range fills the
                    // widest data area: the box and the `free` pixels beside it. Each side gets
                    // its text room and half of the rest; when the text does not fit even at the
                    // last stage, each side gives up half of the shortfall, and the text passes
                    // its limit by that much. The y range holds the box and the rooms below and
                    // above it, within the tallest data area. With one screen scale, the canvas
                    // takes the smaller of the two scales that the ranges allow, so the width
                    // sets it, and the drawn text is the measured text.
                    let free = (widest - box_width * scale).max(0.0);
                    let room_left = (left + (free - left - right) / 2.0).clamp(0.0, free);
                    // A y range shorter than the data area of the first layout would give a lower
                    // data area and a shorter color key than the same view without the new
                    // layout. The y range therefore grows to the data height of the first layout,
                    // and each side gets its room and half of the rest (`spare`): the box and its
                    // text stay centered. A range that is taller already keeps its height.
                    let spare =
                        ((first_height - box_height * scale - above - below) / 2.0).max(0.0);
                    return Some((
                        Axis {
                            low: box_x.low - room_left / scale,
                            high: box_x.high + (free - room_left) / scale,
                        },
                        Axis {
                            low: box_y.low - (below + spare) / scale,
                            high: box_y.high + (above + spare) / scale,
                        },
                        names,
                    ));
                }
                unreachable!("the last stage returns")
            };
            for _ in 0..3 {
                let Some((x, y, form)) = fit_box_text(&canvas, &drawn) else {
                    break;
                };
                canvas = Canvas::new(figure, axes, x, y, &decor)?;
                names = form;
                drawn = box_axes_on(&canvas, names);
            }
        }
        canvas.svg.push_str("</g>");
        canvas.svg.push_str(&drawn.svg);
        canvas.svg.push_str("<g clip-path=\"url(#data)\">");
    }
    let mut draw = Vec::with_capacity(count + supports.len());
    // A marker at a segment end sorts just after the nearest segment that it joins, so a node
    // always lies on top of its own members.
    let joined_depth = |position: &[f64; 3]| {
        scene
            .lines
            .iter()
            .filter(|l| l.points.iter().all(finite) && l.points.contains(position))
            .map(|l| {
                let [a, b] = l.points.map(project);
                (a[2] + b[2]) / 2.0
            })
            .fold(f64::NEG_INFINITY, f64::max)
    };
    // Supports enter the list before the points; the stable sort keeps that order at equal
    // depth, so the marker of a supported node is drawn on top of its support triangle.
    for support in &supports {
        if finite(&support.position) {
            let q = project(support.position);
            let depth = q[2].max(joined_depth(&support.position) + 1e-9);
            draw.push((depth, Primitive::Support(q, support)));
        }
    }
    for p in &scene.points {
        if finite(&p.position) {
            let q = project(p.position);
            draw.push((
                q[2].max(joined_depth(&p.position) + 1e-9),
                Primitive::Point(q, p),
            ));
        }
    }
    for (index, l) in scene.lines.iter().enumerate() {
        if l.points.iter().all(finite) {
            let q = l.points.map(project);
            let look = if hollow_lines.get(index).copied().unwrap_or(false) {
                LineLook::Hollow
            } else {
                match line_dashes.get(index).copied().flatten() {
                    Some(dash) => LineLook::Dash(dash),
                    None => LineLook::Pattern,
                }
            };
            // A segment sorts by its midpoint, so a marker at its near end is drawn after it and a
            // marker behind it is drawn before it.
            draw.push(((q[0][2] + q[1][2]) / 2.0, Primitive::Line(q, l, look)));
        }
    }
    // Every triangle sorts by its mean depth. A translucent face enters as a surface of one face;
    // `group_surfaces` below joins the faces of one color and opacity into surface groups.
    let projected: Vec<Option<[[f64; 3]; 3]>> = scene
        .triangles
        .iter()
        .map(|t| t.points.iter().all(finite).then(|| t.points.map(project)))
        .collect();
    let facing = smooth_facing(&projected);
    // Back-face culling (see `scene3d_svg`): a face of a closed surface whose outward normal
    // points away from the viewer is covered by a nearer front face of the same surface, so it is
    // counted but not written.
    let mut hidden_back_faces = 0usize;
    for (index, t) in scene.triangles.iter().enumerate() {
        let Some(q) = projected[index] else { continue };
        let depth = (q[0][2] + q[1][2] + q[2][2]) / 3.0;
        if t.opacity >= 1.0 {
            draw.push((depth, Primitive::Triangle(q, t.color, facing[index])));
        } else if t.closed_surface && toward_viewer(&q) < 0.0 {
            hidden_back_faces += 1;
        } else {
            draw.push((
                depth,
                Primitive::Surface(
                    vec![SurfaceFace {
                        points: q,
                        facing: facing[index],
                        closed: t.closed_surface,
                        seams: [true; 3],
                    }],
                    t.color,
                    t.opacity,
                ),
            ));
        }
    }
    for (index, label) in scene.labels.iter().enumerate() {
        if finite(&label.position) {
            let q = project(label.position);
            draw.push((q[2], Primitive::Label(q, label, label_style(index))));
        }
    }
    draw.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Screen center, half width, and font size of each placed label.
    let mut placed: Vec<(f64, f64, f64, f64)> = Vec::new();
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
    // Reference segments come first, below all data; labels come last, above every line and
    // face, so no member crosses its number. Markers, data segments, and faces keep their depth
    // order (the sort is stable).
    draw.sort_by_key(|(_, primitive)| match primitive {
        Primitive::Line(_, line, _) if line.layer.is_reference() => 0,
        Primitive::Label(..) => 2,
        _ => 1,
    });
    // Depth of the center of the data box: reference segments behind it are drawn lighter (see
    // `LineLayer::Reference`).
    let center_depth = if corners.is_empty() {
        0.0
    } else {
        corners.iter().map(|&c| project(c)[2]).sum::<f64>() / corners.len() as f64
    };
    let mut draw = group_surfaces(&canvas, draw);
    share_seams(&mut draw);
    for (depth, primitive) in &draw {
        match primitive {
            Primitive::Support(p, support) => {
                let (px, py) = canvas.point(p[0], p[1]);
                crate::frame::support_svg(
                    &mut canvas.svg,
                    px,
                    py,
                    support.filled,
                    support.sideways,
                    support.numbered,
                );
            }
            Primitive::Point(p, style) => {
                let (px, py) = canvas.point(p[0], p[1]);
                match style.marker {
                    SceneMarker::Ring => open_marker_svg(
                        &mut canvas.svg,
                        Shape::Circle,
                        px,
                        py,
                        style.radius,
                        style.color,
                        RING_WIDTH,
                        None,
                        style.opacity,
                    ),
                    SceneMarker::Disc if outline_joints => crate::frame::marker_with_edge(
                        &mut canvas.svg,
                        Shape::Circle,
                        px,
                        py,
                        style.radius,
                        style.color,
                        style.opacity,
                        Some([255; 3]),
                    ),
                    SceneMarker::Disc | SceneMarker::Cross => marker_svg(
                        &mut canvas.svg,
                        if style.marker == SceneMarker::Cross {
                            Shape::Cross
                        } else {
                            Shape::Circle
                        },
                        px,
                        py,
                        style.radius,
                        style.color,
                        style.opacity,
                    ),
                }
            }
            Primitive::Line(p, style, look) => {
                let (a, b) = (
                    canvas.point(p[0][0], p[0][1]),
                    canvas.point(p[1][0], p[1][1]),
                );
                let opacity = if style.layer == LineLayer::Reference && *depth < center_depth {
                    0.4 * style.opacity
                } else {
                    style.opacity
                };
                // A replaced dash keeps flat ends: round caps would fill its short gaps.
                let stroke = match look {
                    LineLook::Dash(dash) => {
                        format!(" stroke-dasharray=\"{dash}\" stroke-linecap=\"butt\"")
                    }
                    LineLook::Pattern => style.pattern.stroke(style.width),
                    LineLook::Hollow => " stroke-linecap=\"butt\"".into(),
                };
                let opacity = if opacity < 1.0 {
                    format!(" stroke-opacity=\"{opacity:.2}\"")
                } else {
                    String::new()
                };
                let width = if *look == LineLook::Hollow {
                    HOLLOW_WIDTH_FACTOR * style.width
                } else {
                    style.width
                };
                let d = format!("M{:.3},{:.3}L{:.3},{:.3}", a.0, a.1, b.0, b.1);
                write!(
                    canvas.svg,
                    "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{width}\"{stroke}{opacity}/>",
                    rgb(crate::frame::line_color(style.color)),
                )
                .unwrap();
                if *look == LineLook::Hollow {
                    // The white core is written unchanged: the light-color rule would turn it grey.
                    write!(
                        canvas.svg,
                        "<path d=\"{d}\" fill=\"none\" stroke=\"#ffffff\" stroke-width=\"{}\"{stroke}{opacity}/>",
                        HOLLOW_CORE_FACTOR * style.width,
                    )
                    .unwrap();
                }
            }
            Primitive::Triangle(p, color, facing) => {
                face_svg(&mut canvas, p, *color, *facing);
            }
            Primitive::Surface(faces, color, opacity) => {
                // The faces are opaque inside one translucent group, so shared edges leave no
                // seams and overlapping faces of the same surface do not darken each other. The
                // group carries the shared style; `currentColor` takes the `color` of each face.
                // Faces of closed surfaces take the wider seam, because their back faces are
                // culled; when the group mixes both kinds, those faces state their own width.
                let group_seam = if faces.iter().all(|face| face.closed) {
                    CULLED_SEAM_WIDTH
                } else {
                    SEAM_WIDTH
                };
                write!(
                    canvas.svg,
                    "<g opacity=\"{opacity:.3}\" fill=\"currentColor\" stroke=\"currentColor\" stroke-width=\"{group_seam}\" stroke-linejoin=\"round\">"
                )
                .unwrap();
                for face in faces {
                    let d = face_path(&canvas, &face.points);
                    let color = shade(*color, face.facing);
                    let seam = if face.closed {
                        CULLED_SEAM_WIDTH
                    } else {
                        SEAM_WIDTH
                    };
                    let width = if seam == group_seam {
                        String::new()
                    } else {
                        format!(" stroke-width=\"{seam}\"")
                    };
                    if face.seams == [true; 3] {
                        write!(canvas.svg, "<path color=\"{color}\" d=\"{d}\"{width}/>").unwrap();
                        continue;
                    }
                    // An edge that an earlier group of this surface strokes stays unstroked here
                    // (see `share_seams`); the other edges take an open path with round ends.
                    write!(
                        canvas.svg,
                        "<path color=\"{color}\" d=\"{d}\" stroke=\"none\"/>"
                    )
                    .unwrap();
                    if face.seams.contains(&true) {
                        write!(
                            canvas.svg,
                            "<path color=\"{color}\" d=\"{}\" fill=\"none\" stroke-linecap=\"round\"{width}/>",
                            seam_path(&canvas, &face.points, face.seams)
                        )
                        .unwrap();
                    }
                }
                canvas.svg.push_str("</g>");
            }
            Primitive::Label(p, label, style) => {
                let (mut px, mut py) = canvas.point(p[0], p[1]);
                let size = style.font_size;
                let half = crate::fonts::text_width(
                    &crate::label_markup(&label.text, crate::TextInterpreter::Tex),
                    size,
                ) / 2.0
                    + 4.0;
                // A label at a point marker moves beside it, so it does not cover it: to the
                // diagonal place (upper right, upper left, lower right, lower left) that the
                // fewest segment samples cross, one label size above or below the marker.
                if !style.node_number
                    && scene
                        .points
                        .iter()
                        .any(|point| point.position == label.position)
                {
                    let crossings = |cx: f64, cy: f64| {
                        line_samples
                            .iter()
                            .filter(|(sx, sy)| {
                                (sx - cx).abs() < half && (sy - cy).abs() < 0.75 * size
                            })
                            .count()
                    };
                    let (dx, dy) = [(1.0, -1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                        .into_iter()
                        .min_by_key(|(sx, sy)| crossings(px + sx * (half + 5.0), py + sy * size))
                        .expect("four places");
                    px += dx * (half + 5.0);
                    py += dy * size;
                }
                // A label that would overlap an earlier label is left out and counted. The test
                // uses the label font sizes: a label box is about one font size high, so two
                // centers closer than the mean of their sizes (plus one pixel) overlap.
                if placed.iter().any(|&(x, y, w, h)| {
                    (x - px).abs() < w + half && (y - py).abs() < (h + size) / 2.0 + 1.0
                }) {
                    hidden += 1;
                    continue;
                }
                placed.push((px, py, half, size));
                if style.node_number {
                    node_number(&mut canvas.svg, px, py, &label.text, size);
                } else if style.chip {
                    crate::diagnostic::label_chip(
                        &mut canvas.svg,
                        px,
                        py,
                        &crate::label_markup(&label.text, crate::TextInterpreter::Tex),
                        style.color,
                        size,
                    );
                } else {
                    crate::diagnostic::centered_label(
                        &mut canvas.svg,
                        px,
                        py,
                        &crate::label_markup(&label.text, crate::TextInterpreter::Tex),
                        style.color,
                        size,
                    );
                }
            }
        }
    }
    // Left-out labels are not shown, so they do not count as plotted. A note on the line above
    // the count note counts them.
    if hidden > 0 {
        canvas.note_above_count(&left_out_note(hidden));
    }
    let mut plot =
        canvas.finish_with_note(&count_text, finite_count - hidden, count - finite_count);
    plot.hidden_back_faces = hidden_back_faces;
    Ok(plot)
}

/// The identity of a translucent surface: its color and the bits of its opacity.
type SurfaceKey = ([u8; 3], u64);

/// Margin of a scene view between the left figure edge and its widest data area, in pixels.
/// Without a color key, the canvas keeps the same margin on the right.
const SCENE_MARGIN: f64 = 24.0;

/// Least margin between the projected scene and each side of its data area when the scene has no
/// box axes, in pixels: room for half of a large marker or a support triangle at the edge.
const BOXLESS_MARGIN: f64 = 16.0;

/// Stroke width of a [`SceneMarker::Ring`] in pixels.
const RING_WIDTH: f64 = 1.2;

/// Fill of the back pane at the far end of the x, y, and z axis: the default pane colors of
/// Matplotlib (grey 0.95, 0.90, and 0.925 at opacity 0.5) over white. The three tones tell the
/// panes apart.
const PANE_FILLS: [&str; 3] = ["#f9f9f9", "#f2f2f2", "#f5f5f5"];

/// Color of the edges of a wire box ([`SceneRenderExtras::wire_box`]).
const WIRE_COLOR: [u8; 3] = [0xBB, 0xBB, 0xBB];

/// Stroke width of the grid lines on the back panes and of the wire-box edges, in pixels.
const GRID_WIDTH: f64 = 0.6;

/// Least distance between the figure edge and the box tick labels, axis names, and title of a
/// scene view, in pixels.
pub(crate) const TEXT_EDGE: f64 = 8.0;

/// Distance between the two lines of an axis name that a scene view breaks at its last space, in
/// label font sizes (19.2 pixels at the default 16-pixel label size).
const NAME_LINE_STEP: f64 = 1.2;

/// The form in which [`draw_box_axes`] writes the axis names of a scene box. A view whose text
/// does not fit beside the box tries the forms in this order; each needs less width than the one
/// before.
///
/// In every form, the name of the z axis turns to read upward along its edge when the edge runs
/// mostly vertically on the screen, as in DesignOptPy and as the label of a vertical 2D axis. It
/// is on one line, and its width on the screen is one label size instead of its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NameForm {
    /// Each other name on one horizontal line (the first layout).
    OneLine,
    /// Each other name that contains a space on two horizontal lines, broken at the space that
    /// keeps the wider line narrowest (see [`two_line_name`]); the second line sits
    /// [`NAME_LINE_STEP`] label sizes below the first, and a power-of-ten factor ends it. Other
    /// names keep one line.
    TwoLines,
    /// As `TwoLines`, but the name of every axis that runs mostly vertically on the screen turns
    /// as the z name does.
    TwoLinesTurned,
}

/// Draw the numerical scale of a scene on its bounding box (the box of the data extents).
///
/// The box is open, as Matplotlib draws 3D axes. For each axis, the face of the box at its far
/// end (the end farther from the viewer) is a back face; the three back faces are panes in three
/// light greys, outlined by thin grey edges. The edges of the three near faces are not drawn. A
/// face of a flat box has no area and is not drawn. The far ends follow the rules of
/// [`far_ends`].
///
/// For each original axis with a nonzero extent whose screen length is at least 40 pixels, one
/// box edge carries ticks with nice values and the axis name, chosen as Matplotlib chooses it
/// with z as the vertical axis: the x axis on the edge at the near y end and the far z end, the y
/// axis at the near x and far z ends, and the z axis at the near x and far y ends. These edges lie
/// on the outline of the projected box. Each axis takes the finest nice step (at least three
/// ticks) whose labels do not touch each other. When physical lengths are kept, all axes then take
/// the finest shared step of the 1, 2, 2.5, 5 sequence that gives every axis three non-touching
/// labels; without one, each axis keeps its own step. Tick labels sit outside the box, along the
/// direction from the box center to the labeled edge. The end ticks and zero of each axis are
/// placed first, so every labeled axis keeps at least two labels: a kept label that touches one
/// placed before moves outward in 2-pixel steps, at most 40 pixels, until it is clear. The other
/// labels follow and are left out where they touch a placed label. Each axis then writes its
/// labels with the fewest decimals that write all of them exactly; a whole number has none. Only
/// labeled ticks get a tick mark and a grid line; the grid line of a tick runs across the two
/// panes along its axis, as in Matplotlib. With `normalize_axes`, the ticks keep the original units, so they show the unequal
/// scales. Each axis name sits beyond its tick labels in the form `names`; a name whose text box
/// (see [`text_box`]) would cross a tick label of any axis or a name placed before moves outward
/// in 2-pixel steps, at most 200 pixels, until it keeps 4 pixels clear of them.
///
/// Inputs: the text sizes and interpreter `sizes` (tick numbers take `sizes.axes`, the root group
/// size, and axis names `sizes.label`); the box `axes`; the `camera` (view angles, axis names, and
/// `normalize_axes`, and `z_axis_left`); `names`, the form of the axis names (see [`NameForm`]);
/// `wire`, the wire box switch; and `screen`, the
/// map from a point of the original coordinates to its screen position in pixels. The layout
/// uses only distances between screen positions, so any map with one scale in both directions
/// and the screen y axis pointing down gives the same placement, shifted.
/// Output: the [`BoxText`]: the SVG markup of the box, the extent of the text boxes of the tick
/// labels and axis names in screen pixels (`None` when no text is written), and whether a name
/// found no place that crosses nothing.
fn draw_box_axes(
    sizes: FigureText,
    axes: &[Axis; 3],
    camera: &Camera3d,
    names: NameForm,
    wire: bool,
    screen: &dyn Fn([f64; 3]) -> (f64, f64),
) -> BoxText {
    if axes.iter().all(|a| a.low == a.high) {
        return BoxText {
            svg: String::new(),
            bounds: None,
            crossing: false,
        };
    }
    let far_high = far_ends(camera);
    let far: [f64; 3] = std::array::from_fn(|i| {
        if far_high[i] {
            axes[i].high
        } else {
            axes[i].low
        }
    });
    let near: [f64; 3] = std::array::from_fn(|i| {
        if far_high[i] {
            axes[i].low
        } else {
            axes[i].high
        }
    });
    let path = |points: &[[f64; 3]]| -> String {
        let mut d = String::new();
        for (k, &p) in points.iter().enumerate() {
            let (x, y) = screen(p);
            write!(d, "{}{x:.2},{y:.2}", if k == 0 { "M" } else { "L" }).unwrap();
        }
        d
    };
    let mut out = String::new();
    // A wire box: the twelve edges, each joining two corners that differ in one axis.
    if wire {
        let corner = |c: usize| -> [f64; 3] {
            std::array::from_fn(|i| {
                if c >> i & 1 == 1 {
                    axes[i].high
                } else {
                    axes[i].low
                }
            })
        };
        let mut d = String::new();
        for c in 0..8usize {
            for (i, axis) in axes.iter().enumerate() {
                if c >> i & 1 == 0 && axis.low < axis.high {
                    d.push_str(&path(&[corner(c), corner(c | 1 << i)]));
                }
            }
        }
        write!(
            out,
            "<path d=\"{d}\" stroke=\"{}\" stroke-width=\"{GRID_WIDTH}\" fill=\"none\"/>",
            hex(WIRE_COLOR)
        )
        .unwrap();
    }
    // The back panes: the face at the far end of axis i spans the other two axes.
    for (i, fill) in PANE_FILLS.iter().enumerate().filter(|_| !wire) {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        if axes[j].low == axes[j].high || axes[k].low == axes[k].high {
            continue;
        }
        let at = |a: f64, b: f64| {
            let mut p = far;
            p[j] = a;
            p[k] = b;
            p
        };
        let (j0, j1, k0, k1) = (axes[j].low, axes[j].high, axes[k].low, axes[k].high);
        write!(
            out,
            "<path d=\"{}Z\" fill=\"{fill}\" stroke=\"{}\" stroke-width=\"0.8\" stroke-linejoin=\"round\"/>",
            path(&[at(j0, k0), at(j1, k0), at(j1, k1), at(j0, k1)]),
            crate::style::GRID_DARK
        )
        .unwrap();
    }
    let center = {
        let points: Vec<_> = (0..8usize)
            .map(|c| {
                screen(std::array::from_fn(|i| {
                    if c >> i & 1 == 1 {
                        axes[i].high
                    } else {
                        axes[i].low
                    }
                }))
            })
            .collect();
        (
            points.iter().map(|p| p.0).sum::<f64>() / 8.0,
            points.iter().map(|p| p.1).sum::<f64>() / 8.0,
        )
    };
    let mut ticks_path = String::new();
    let mut grid_path = String::new();
    let mut text = String::new();
    // The labeled edge of every axis, chosen before the labels are placed.
    struct Chosen {
        axis: usize,
        /// The low end of the edge in the original coordinates.
        start: [f64; 3],
        /// The screen points of the low and the high end of the edge.
        edge: ((f64, f64), (f64, f64)),
        middle: (f64, f64),
        out: (f64, f64),
        anchor: &'static str,
        length: f64,
        horizontal: bool,
    }
    let mut chosen_edges: Vec<Chosen> = Vec::new();
    for (i, axis) in axes.iter().enumerate() {
        if axis.low >= axis.high {
            continue;
        }
        // The edge of Matplotlib with z vertical: x at (near y, far z), y at (near x, far z), and
        // z at (near x, far y). With `camera.z_axis_left`, z takes the other vertical outline
        // edge, (far x, near y), when it lies further left on the screen.
        let start = match i {
            0 => [axis.low, near[1], far[2]],
            1 => [near[0], axis.low, far[2]],
            _ => {
                let rule = [near[0], far[1], axis.low];
                let other = [far[0], near[1], axis.low];
                if camera.z_axis_left && screen(other).0 < screen(rule).0 {
                    other
                } else {
                    rule
                }
            }
        };
        let mut end = start;
        end[i] = axis.high;
        let (a, b) = (screen(start), screen(end));
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = (dx * dx + dy * dy).sqrt();
        if length < 40.0 {
            continue;
        }
        // An edge at 45 degrees on the screen counts as horizontal. The 1e-6-pixel tolerance
        // keeps that rule when rounding makes one side of an exact 45-degree edge longer.
        let horizontal = dx.abs() >= dy.abs() - 1e-6;
        let middle = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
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
            start,
            edge: (a, b),
            middle,
            out: (ox, oy),
            anchor,
            length,
            horizontal,
        });
    }
    // Tick labels of all axes. Each axis takes the finest nice step whose own labels do not
    // touch each other (at least three ticks, about one per 55 pixels); a shared step follows
    // below when one fits every axis.
    struct TickLabel {
        axis: usize,
        value: f64,
        x: f64,
        y: f64,
        center: f64,
        half: f64,
        text: String,
        tick: (f64, f64),
        out: (f64, f64),
        /// An end tick or zero, which the placement keeps.
        kept: bool,
    }
    // Labels of two axes keep half a text line more apart, so a corner label never reads as one
    // more label of the column above or below it.
    let touches = |a: &TickLabel, b: &TickLabel| {
        let lines = if a.axis == b.axis { 1.0 } else { 1.5 };
        (a.center - b.center).abs() < a.half + b.half + 6.0
            && (a.y - b.y).abs() < lines * sizes.axes + 2.0
    };
    let labels_of = |chosen: &Chosen, ticks: &Ticks| -> Vec<TickLabel> {
        let i = chosen.axis;
        let (ox, oy) = chosen.out;
        let last = ticks.values.len().saturating_sub(1);
        ticks
            .values
            .iter()
            .zip(&ticks.labels)
            .enumerate()
            .map(|(k, (value, label))| {
                let mut p = chosen.start;
                p[i] = *value;
                let (px, py) = screen(p);
                let (x, y) = (px + ox * 9.0, py + oy * 9.0 + 4.0 + oy.max(0.0) * 4.0);
                let half = text_width(label, sizes.axes) / 2.0 + 2.0;
                let center = match chosen.anchor {
                    "start" => x + half,
                    "end" => x - half,
                    _ => x,
                };
                TickLabel {
                    axis: i,
                    value: *value,
                    x,
                    y,
                    center,
                    half,
                    text: label.clone(),
                    tick: (px, py),
                    out: (ox, oy),
                    kept: k == 0 || k == last || *value == 0.0,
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
        // The nice steps include 2.5 (0.25, 2.5, …), which often fits a short axis.
        let steps = crate::frame::nice_steps(finest / 2.0, coarsest * 2.0);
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
    // Left and right ends of the drawn tick labels of each axis, for a turned name.
    let mut leftmost = [f64::INFINITY; 3];
    let mut rightmost = [f64::NEG_INFINITY; 3];
    // The screen boxes of the written tick labels and of each line of each axis name (see
    // `text_box`), for the extent of the text and the crossing test.
    let mut tick_boxes: Vec<[f64; 4]> = Vec::new();
    let mut name_boxes: Vec<(usize, [f64; 4])> = Vec::new();
    // The end ticks and zero of every axis come first, so each labeled axis keeps at least two
    // labels and its zero, also at a box corner that two labeled edges share. The labels of a
    // steep edge (a column, as the z labels) are placed before those of a flat edge, so a corner
    // label of a flat edge gives way and the column stays aligned. A kept label that
    // touches a placed one moves outward along its own direction until it is clear, at most 40
    // pixels; one that is still not clear stays at its first place. The other labels follow and
    // are left out where they touch a placed label.
    let moved = |label: &TickLabel, shift: f64| TickLabel {
        x: label.x + label.out.0 * shift,
        y: label.y + label.out.1 * shift,
        center: label.center + label.out.0 * shift,
        text: label.text.clone(),
        ..*label
    };
    let (mut kept, others): (Vec<TickLabel>, Vec<TickLabel>) =
        candidates.into_iter().partition(|label| label.kept);
    let flat = |label: &TickLabel| {
        chosen_edges
            .iter()
            .find(|c| c.axis == label.axis)
            .is_none_or(|c| c.horizontal)
    };
    kept.sort_by_key(flat);
    let mut drawn: Vec<TickLabel> = Vec::new();
    for label in kept {
        let shift = (0..=20)
            .map(|step| 2.0 * f64::from(step))
            .find(|&shift| {
                let at = moved(&label, shift);
                !drawn.iter().any(|other| touches(&at, other))
            })
            .unwrap_or(0.0);
        drawn.push(moved(&label, shift));
    }
    for label in others {
        if !drawn.iter().any(|other| touches(&label, other)) {
            drawn.push(label);
        }
    }
    // One decimal rule per axis: the fewest decimals that write every drawn label exactly, and
    // none for a whole number, as on the flat axes ("−5, −2.5, 0").
    for axis in 0..3 {
        let decimals = drawn
            .iter()
            .filter(|label| label.axis == axis)
            .map(|label| exact_decimals(&label.text))
            .max();
        if let Some(decimals) = decimals {
            for label in drawn.iter_mut().filter(|label| label.axis == axis) {
                label.text = with_decimals(&label.text, decimals);
            }
        }
    }
    for label in &drawn {
        // Only labeled ticks get a tick mark and a grid line, so no tick looks labeled without
        // a label. The grid line runs from the near edge of one pane through the edge where the
        // two panes along the axis meet to the near edge of the other pane, as in Matplotlib.
        write!(
            ticks_path,
            "M{:.2},{:.2}l{:.2},{:.2}",
            label.tick.0,
            label.tick.1,
            label.out.0 * 5.0,
            label.out.1 * 5.0
        )
        .unwrap();
        let i = label.axis;
        let mut meet = far;
        meet[i] = label.value;
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let mut grid = Vec::new();
        if axes[j].low < axes[j].high {
            let mut end = meet;
            end[j] = near[j];
            grid.push(end);
        }
        grid.push(meet);
        if axes[k].low < axes[k].high {
            let mut end = meet;
            end[k] = near[k];
            grid.push(end);
        }
        if grid.len() > 1 {
            grid_path.push_str(&path(&grid));
        }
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
        let width = text_width(&label.text, sizes.axes);
        widest[label.axis] = widest[label.axis].max(width);
        leftmost[label.axis] = leftmost[label.axis].min(label.center - label.half);
        rightmost[label.axis] = rightmost[label.axis].max(label.center + label.half);
        tick_boxes.push(text_box(label.x, label.y, width, sizes.axes, anchor));
    }
    if !grid_path.is_empty() && !wire {
        write!(
            out,
            "<path d=\"{grid_path}\" stroke=\"{}\" stroke-width=\"{GRID_WIDTH}\" fill=\"none\"/>",
            crate::style::GRID_DARK
        )
        .unwrap();
    }
    // Axis names. Each name keeps off the tick labels of all axes and the names placed before
    // it: when one of its line boxes (see `text_box`) would cross one, the name moves outward
    // along its direction in steps of 2 pixels, at most 200 pixels, until it keeps 4 pixels
    // clear of them, so a moved name does not end touching the text that it cleared (pushed
    // placement). A name that crosses nothing keeps its first place. A name that finds no free
    // place stays at its first place and marks the text as crossing.
    let mut crossing = false;
    for chosen in &chosen_edges {
        let i = chosen.axis;
        let (ox, oy) = chosen.out;
        let anchor = chosen.anchor;
        let label = &camera.axis_labels[i];
        // A power-of-ten factor ends the name, and the last line of a name on two lines.
        let factor = factors[i]
            .as_ref()
            .map(|factor| format!(" {factor}"))
            .unwrap_or_default();
        // The axis name sits beyond the tick labels: further out for labels beside the edge. A
        // name beside a steep edge (a column of labels, as the z labels) keeps 6 pixels from the
        // labels, which start 9 pixels out from the edge, as the name of a vertical 2D axis does.
        let beside = if chosen.horizontal {
            14.0 + sizes.axes + widest[i] * ox.abs()
        } else {
            9.0 + widest[i] + 6.0
        };
        let reach = if anchor == "middle" {
            14.0 + sizes.axes + 4.0
        } else {
            beside
        };
        // The z name turns in every form (see `NameForm`).
        let turned = !chosen.horizontal && (i == 2 || names == NameForm::TwoLinesTurned);
        // The lines of the name, the anchor point of its first line, and its outward direction.
        let (lines, x, y, direction) = if turned {
            // A turned name reads upward along its edge, as the label of a vertical 2D axis: it
            // is centered on the height of its edge and stands on the outward side of the edge,
            // beyond the tick labels of its axis, as the label of a left or right 2D axis does.
            // On the left, its right side (the descenders, a quarter of the label size below
            // the baseline) keeps 6 pixels left of the edge and the tick labels, and it moves to
            // the left. On the right, its left side (the ascenders, three quarters of the label
            // size above the baseline) keeps 6 pixels right of them, and it moves to the right.
            let name = format!("{}{factor}", sizes.markup(label));
            let (edge_left, edge_right) = (
                chosen.edge.0.0.min(chosen.edge.1.0),
                chosen.edge.0.0.max(chosen.edge.1.0),
            );
            if ox > 0.0 {
                let left = rightmost[i].max(edge_right) + 6.0;
                (
                    vec![name],
                    left + 0.75 * sizes.label,
                    chosen.middle.1,
                    (1.0, 0.0),
                )
            } else {
                let right = leftmost[i].min(edge_left) - 6.0;
                (
                    vec![name],
                    right - 0.25 * sizes.label,
                    chosen.middle.1,
                    (-1.0, 0.0),
                )
            }
        } else {
            let lines = match (names != NameForm::OneLine)
                .then(|| two_line_name(label, &factor, sizes))
                .flatten()
            {
                Some((first, second)) => vec![first, second],
                None => vec![format!("{}{factor}", sizes.markup(label))],
            };
            (
                lines,
                chosen.middle.0 + ox * reach,
                chosen.middle.1 + oy * reach + 5.0 + oy.max(0.0) * 6.0,
                (ox, oy),
            )
        };
        let widths: Vec<f64> = lines
            .iter()
            .map(|line| text_width(line, sizes.label))
            .collect();
        // The line boxes of the name moved `shift` pixels outward. A turned line has the box of
        // `text_box` turned with the text: its letters lie left of the baseline.
        let boxes_at = |shift: f64| -> Vec<[f64; 4]> {
            let (sx, sy) = (x + direction.0 * shift, y + direction.1 * shift);
            widths
                .iter()
                .enumerate()
                .map(|(k, &width)| {
                    if turned {
                        [
                            sx - 0.75 * sizes.label,
                            sx + 0.25 * sizes.label,
                            sy - width / 2.0,
                            sy + width / 2.0,
                        ]
                    } else {
                        let line_y = sy + k as f64 * NAME_LINE_STEP * sizes.label;
                        text_box(sx, line_y, width, sizes.label, anchor)
                    }
                })
                .collect()
        };
        let free = |shift: f64| {
            let clear = if shift > 0.0 { 4.0 } else { 0.0 };
            boxes_at(shift).iter().all(|line| {
                let line = [
                    line[0] - clear,
                    line[1] + clear,
                    line[2] - clear,
                    line[3] + clear,
                ];
                !tick_boxes.iter().any(|tick| boxes_cross(&line, tick))
                    && !name_boxes.iter().any(|(_, name)| boxes_cross(&line, name))
            })
        };
        let shift = (0..=100)
            .map(|step| 2.0 * f64::from(step))
            .find(|&shift| free(shift));
        crossing |= shift.is_none();
        let shift = shift.unwrap_or(0.0);
        let (sx, sy) = (x + direction.0 * shift, y + direction.1 * shift);
        for (k, line) in lines.iter().enumerate() {
            if turned {
                write!(
                    text,
                    "<text x=\"{sx:.2}\" y=\"{sy:.2}\" font-size=\"{}\" text-anchor=\"middle\" transform=\"rotate(-90 {sx:.2} {sy:.2})\">{line}</text>",
                    sizes.label
                )
                .unwrap();
            } else {
                write!(
                    text,
                    "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{}\" text-anchor=\"{anchor}\">{line}</text>",
                    sx,
                    sy + k as f64 * NAME_LINE_STEP * sizes.label,
                    sizes.label
                )
                .unwrap();
            }
        }
        name_boxes.extend(boxes_at(shift).into_iter().map(|line| (i, line)));
        let (p, q) = chosen.edge;
        write!(ticks_path, "M{:.2},{:.2}L{:.2},{:.2}", p.0, p.1, q.0, q.1).unwrap();
    }
    write!(
        out,
        "<path d=\"{ticks_path}\" stroke=\"{AXIS}\" stroke-width=\"1\" fill=\"none\"/>{text}"
    )
    .unwrap();
    let bounds = tick_boxes
        .iter()
        .chain(name_boxes.iter().map(|(_, b)| b))
        .copied()
        .reduce(|a, b| {
            [
                a[0].min(b[0]),
                a[1].max(b[1]),
                a[2].min(b[2]),
                a[3].max(b[3]),
            ]
        });
    BoxText {
        svg: out,
        bounds,
        crossing,
    }
}

/// The box text of a scene view, written by [`draw_box_axes`], and what the layout checks.
struct BoxText {
    /// SVG markup of the box edges, the ticks, the tick labels, and the axis names.
    svg: String,
    /// Screen extent `[left, right, top, bottom]` of the boxes of the tick labels and of the
    /// axis names (see [`text_box`]), in pixels; `None` when no text is written.
    bounds: Option<[f64; 4]>,
    /// Whether an axis name found no place within its 200 pixels of movement where its boxes
    /// overlap neither a tick label of any axis nor a line of another axis name.
    crossing: bool,
}

/// Return, for each original axis, whether its high end is the far end of the box, the end
/// farther from the viewer.
///
/// Input: the camera; only its angles count, because each axis is scaled by a positive factor.
/// Output: `true` when the depth toward the viewer falls along the axis. An axis across the
/// viewing direction (a zero depth component within 1e-12) has its low end far. When the viewing
/// direction lies along one axis, the two other axes have no near or far end, and the rules of
/// Matplotlib apply: looking along z, the high x and y ends are far; looking along y, the high x
/// and the low z ends; looking along x, the low y and z ends. So the box keeps its usual panes and
/// labeled edges in plan and side views.
fn far_ends(camera: &Camera3d) -> [bool; 3] {
    let [ca, sa, ce, se] = rotation(camera);
    // The depth components of the three unit axis vectors, as in `transform`.
    let depth = [ce * ca, ce * sa, se];
    let across = depth.map(|d| d.abs() <= 1e-12);
    let far_high = depth.map(|d| d < -1e-12);
    match across {
        [true, true, false] => [true, true, far_high[2]],
        [true, false, true] => [true, far_high[1], false],
        [false, true, true] => [far_high[0], false, false],
        _ => far_high,
    }
}

/// Return the fewest decimals that write the tick label `text` exactly: the digits after its
/// decimal point without trailing zeros. A label without a decimal point needs none.
fn exact_decimals(text: &str) -> usize {
    text.split_once('.')
        .map_or(0, |(_, fraction)| fraction.trim_end_matches('0').len())
}

/// Return the tick label `text` with `decimals` decimals, where `decimals` is at least
/// [`exact_decimals`] of `text`: trailing zeros are removed or added. A whole number, and any
/// label with `decimals` 0, loses its decimal point.
fn with_decimals(text: &str, decimals: usize) -> String {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let fraction = fraction.trim_end_matches('0');
    if decimals == 0 || fraction.is_empty() {
        return whole.to_string();
    }
    format!("{whole}.{fraction:0<decimals$}")
}

/// Return the screen box `[left, right, top, bottom]` of one line of text in pixels.
///
/// Inputs: the anchor point `(x, y)` on the baseline; the line `width` from [`text_width`]; the
/// font `size`; and the SVG `anchor` ("start": the text begins at `x`; "end": it ends there;
/// otherwise it is centered on `x`). Output: the em box of the line, one font size high, three
/// quarters of it above the baseline and one quarter below, where the letters and descenders of
/// the serif fonts of the figures lie.
fn text_box(x: f64, y: f64, width: f64, size: f64, anchor: &str) -> [f64; 4] {
    let left = match anchor {
        "start" => x,
        "end" => x - width,
        _ => x - width / 2.0,
    };
    [left, left + width, y - 0.75 * size, y + 0.25 * size]
}

/// Return whether two screen boxes `[left, right, top, bottom]` overlap with a positive area;
/// boxes that only touch do not.
fn boxes_cross(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] < b[1] && b[0] < a[1] && a[2] < b[3] && b[2] < a[3]
}

/// Split an axis name into two lines at the space that keeps the wider line narrowest.
///
/// Inputs: the plain `label`; the power-of-ten `factor` markup (with its leading space, or
/// empty), which ends the second line; and the text `sizes`. Output: the markup of the two
/// lines, or `None` when the label has no space with text on both sides. A later space wins a
/// tie. Theory: a break near the middle of the text halves the width of a long name, where a
/// break at its last space only removes the last word, such as the unit.
fn two_line_name(label: &str, factor: &str, sizes: FigureText) -> Option<(String, String)> {
    label
        .match_indices(' ')
        .filter_map(|(at, _)| {
            let (first, second) = (label[..at].trim_end(), label[at + 1..].trim_start());
            (!first.is_empty() && !second.is_empty()).then(|| {
                let lines = (
                    sizes.markup(first),
                    format!("{}{factor}", sizes.markup(second)),
                );
                let wider =
                    text_width(&lines.0, sizes.label).max(text_width(&lines.1, sizes.label));
                (wider, lines)
            })
        })
        .reduce(|best, next| if next.0 <= best.0 { next } else { best })
        .map(|(_, lines)| lines)
}

/// Seam stroke of a written face in pixels: a thin edge in the face color that closes the
/// anti-aliasing seams between neighboring faces.
const SEAM_WIDTH: f64 = 0.4;

/// Seam stroke of a face of a closed surface whose back faces are culled, in pixels. Without the
/// back faces behind them, the seams stay open, so the stroke reaches 0.4 pixel past each edge
/// instead of 0.2.
/// Of the tested widths 0.6, 0.8, 1.0, and 1.2 pixels, 0.8 changed the fewest pixels against the
/// drawing with back faces.
const CULLED_SEAM_WIDTH: f64 = 0.8;

/// One written translucent face of a surface group.
#[derive(Clone, Copy)]
struct SurfaceFace {
    /// Projected vertices.
    points: [[f64; 3]; 3],
    /// How directly the face looks at the viewer; see [`smooth_facing`].
    facing: f64,
    /// Whether the face belongs to a closed surface whose back faces are culled.
    closed: bool,
    /// Whether the face strokes its edge `k`, from vertex `k` to vertex `k + 1` (see
    /// [`share_seams`]).
    seams: [bool; 3],
}

/// How a translucent face must be painted against a mark of the paint order.
#[derive(Clone, Copy, PartialEq)]
enum FaceOrder {
    /// The face lies behind the mark: it is painted first.
    Before,
    /// The face lies in front of the mark: it is painted after it.
    After,
}

/// Smallest overlap of two polygon parts, in square pixels, that orders them (see [`overlap`]).
/// Faces that share an edge meet with zero area, and rounding can give them a tiny area. An
/// overlap this small changes no pixel by more than one percent of the color difference.
const MIN_OVERLAP: f64 = 0.01;

/// The depth of a footprint part over the screen: the depth `at[2]` at the screen point
/// `[at[0], at[1]]`, and the change of depth per projected unit along x and y.
#[derive(Clone, Copy)]
struct Depth {
    at: [f64; 3],
    slope: [f64; 2],
}

impl Depth {
    /// Return the depth at the screen point `[x, y]`.
    fn at(&self, [x, y]: [f64; 2]) -> f64 {
        self.at[2] + self.slope[0] * (x - self.at[0]) + self.slope[1] * (y - self.at[1])
    }
}

/// What a footprint part covers on the screen, in projected units.
enum Cover {
    /// A disc: its center and radius.
    Disc([f64; 2], f64),
    /// A convex polygon with counterclockwise corners.
    Polygon(Vec<[f64; 2]>),
}

/// One convex piece of the screen footprint of a primitive: what it covers, its screen box
/// `[left, right, low, high]`, and its depth (affine over the piece).
struct Part {
    cover: Cover,
    bounds: [f64; 4],
    depth: Depth,
    /// Whether the part is a polygon too narrow to overlap any polygon part of the scene (see
    /// [`too_thin`]). [`group_surfaces`] sets it.
    needle: bool,
}

impl Part {
    /// Return the part with its screen box.
    fn new(cover: Cover, depth: Depth) -> Self {
        let bounds = match &cover {
            Cover::Disc([x, y], r) => [x - r, x + r, y - r, y + r],
            Cover::Polygon(corners) => corners.iter().fold(EMPTY_BOX, |b, p| {
                [
                    b[0].min(p[0]),
                    b[1].max(p[0]),
                    b[2].min(p[1]),
                    b[3].max(p[1]),
                ]
            }),
        };
        Part {
            cover,
            bounds,
            depth,
            needle: false,
        }
    }
}

/// The empty screen box, which grows to any box it is joined with.
const EMPTY_BOX: [f64; 4] = [
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

/// A translucent face that [`group_surfaces`] places: its depth key, the face, and its footprint.
type FaceToPlace = (f64, SurfaceFace, Vec<Part>);

/// A mark of the paint order: a primitive, its footprint (see [`footprint`]), and the screen box
/// around the footprint.
struct Mark<'a> {
    depth: f64,
    primitive: Primitive<'a>,
    parts: Vec<Part>,
    hull: [f64; 4],
}

/// Place the one-face surfaces of a drawing list into surface groups, and return the paint order.
///
/// Reference segments stay below and labels above every face, as the layer sort put them. The
/// other primitives that are not translucent faces are the marks. Each primitive has a screen
/// footprint of convex parts (see [`footprint`]), and an exact test finds where two parts
/// overlap (see [`overlap`]). Marks keep the order of the depth sort where they overlap; marks
/// that do not overlap can move past each other. Surfaces are placed one at a time, the surface
/// whose nearest face is farthest first, and each placed group becomes a mark for the surfaces
/// after it.
///
/// The faces of a surface whose footprints overlap join one unit, which is placed as a whole: in
/// its group, the nearest face covers the faces behind it, so the surface keeps one layer. A mark
/// is compared with each face that it overlaps, unless a nearer face of the surface hides that
/// face at the center of the overlap. The face is painted before a mark that lies in front of it
/// over the whole overlap, and after a mark that lies behind it. A mark that crosses the face, as
/// a ball as deep as its screen reach, has no order with it, and a mark that lies in front of one
/// face of a unit and behind another has no order with the unit. The placement is then a
/// topological sort in rounds:
///
/// 1. Paint, in order, each mark that waits for no face and that no earlier waiting mark holds
///    back. A waiting mark holds back a later mark that overlaps it and does not lie wholly behind
///    it (see [`holds_back`]).
/// 2. When no more mark can be painted, paint every face that waits for no mark as one group, far
///    to near.
///
/// Marks are painted as early as possible, so a surface splits only where a mark must lie between
/// two of its units. When no mark and no face can be painted (a depth cycle, such as a steep face
/// between two overlapping marks), the first waiting mark is painted.
///
/// Without split faces, no paint order is right for every scene, because overlaps can form a
/// depth cycle; one mark of a cycle is painted too early. Outside cycles, these limits remain: two
/// marks that are not held back keep the order of the depth sort (a face by its mean depth, a
/// segment by its midpoint), not the order of their depths in the overlap; and a face that a
/// nearer face of its surface hides at the center of the overlap is not compared.
///
/// Memory is O(primitives + overlapping pairs): the order table holds one entry for each pair of a
/// mark and a unit that overlap, which is the size of the constraint set. Finding the pairs and
/// the units costs, for each part, the faces listed in the grid cells under its box (see
/// [`FaceBins`]). These shortcuts skip work and keep the paint order: two faces of one unit skip
/// the overlap test; a unit and a mark with overlaps on both sides skip their other faces; a face
/// that agrees with the recorded order of its unit skips the search for a nearer face; a needle,
/// such as the seam of a face of rounding size, skips the overlap test (see [`too_thin`]); and a
/// mark part and a face part whose depths lie within the reach of the mark over the whole box
/// of their possible overlap skip it (see [`gaps_within`]). The last two are bounds that hold for
/// the rounded results of [`overlap`], so they skip only tests that would order nothing. In a
/// surface of sub-pixel faces, every face box meets every other, so the units and the pairs still
/// cost time quadratic in the face count. Each round compares every unpainted mark with the
/// earlier marks that still wait, so a surface with w waiting marks costs O(rounds × marks × w)
/// mark overlap tests. Each surface repeats this for every mark placed before it, so many small
/// overlapping surfaces cost time quadratic in their count.
fn group_surfaces<'a>(
    canvas: &Canvas,
    draw: Vec<(f64, Primitive<'a>)>,
) -> Vec<(f64, Primitive<'a>)> {
    let unit = (canvas.x.high - canvas.x.low) / canvas.width;
    let min_area = MIN_OVERLAP * unit * unit;
    let mut buffers = ClipBuffers::default();
    let (mut below, mut above) = (Vec::new(), Vec::new());
    // Every mark stays at its place in `marks`; `order` holds the paint order of their indices.
    let mut marks: Vec<Mark<'a>> = Vec::with_capacity(draw.len());
    let mut surfaces: Vec<(SurfaceKey, Vec<FaceToPlace>)> = Vec::new();
    for (depth, primitive) in draw {
        match &primitive {
            Primitive::Line(_, line, _) if line.layer.is_reference() => {
                below.push((depth, primitive));
            }
            Primitive::Label(..) => above.push((depth, primitive)),
            Primitive::Surface(faces, color, opacity) => {
                let key = (*color, opacity.to_bits());
                let face = (depth, faces[0], footprint(&primitive, unit));
                match surfaces.iter_mut().find(|(other, _)| *other == key) {
                    Some((_, faces)) => faces.push(face),
                    None => surfaces.push((key, vec![face])),
                }
            }
            _ => {
                let parts = footprint(&primitive, unit);
                marks.push(Mark {
                    depth,
                    hull: join_boxes(&parts),
                    primitive,
                    parts,
                });
            }
        }
    }
    // Mark the needles: polygon parts too narrow to overlap any polygon part in the box of all
    // footprints. The overlap tests below skip them.
    let scene_box = marks
        .iter()
        .map(|mark| mark.hull)
        .chain(
            surfaces
                .iter()
                .flat_map(|(_, faces)| faces.iter().map(|f| join_boxes(&f.2))),
        )
        .fold(EMPTY_BOX, |a, b| join_box(&a, &b));
    let parts = marks.iter_mut().flat_map(|mark| mark.parts.iter_mut());
    for part in parts.chain(
        surfaces
            .iter_mut()
            .flat_map(|(_, faces)| faces.iter_mut().flat_map(|f| f.2.iter_mut())),
    ) {
        part.needle = too_thin(part, &scene_box, min_area);
    }
    let mut order: Vec<usize> = (0..marks.len()).collect();
    // The faces are in paint order, so the last face of a surface is its nearest one.
    surfaces.sort_by(|a, b| a.1[a.1.len() - 1].0.total_cmp(&b.1[b.1.len() - 1].0));
    for ((color, opacity), faces) in surfaces {
        let points: Vec<[[f64; 3]; 3]> = faces.iter().map(|(_, face, _)| face.points).collect();
        let boxes: Vec<[f64; 4]> = faces.iter().map(|(.., parts)| join_boxes(parts)).collect();
        let bins = FaceBins::new(&boxes);
        // Two faces whose footprints overlap on screen join one unit (a union-find forest). The
        // faces of a unit are placed together, so that inside their group the nearest face
        // covers the others and the surface keeps one layer.
        let mut root: Vec<usize> = (0..points.len()).collect();
        let find = |root: &mut [usize], mut f: usize| {
            while root[f] != f {
                root[f] = root[root[f]];
                f = root[f];
            }
            f
        };
        // `met[g]` holds the last face compared with face `g`, so that each pair is tested once.
        let mut met = vec![usize::MAX; faces.len()];
        // A face of needles overlaps no other face.
        let needles: Vec<bool> = faces
            .iter()
            .map(|(.., parts)| parts.iter().all(|p| p.needle))
            .collect();
        for f in (0..faces.len()).filter(|&f| !needles[f]) {
            for g in bins.listed(&boxes[f]) {
                if g <= f || needles[g] || std::mem::replace(&mut met[g], f) == f {
                    continue;
                }
                // Faces of one unit need no test: their overlap cannot change the units.
                let (a, b) = (find(&mut root, f), find(&mut root, g));
                if a == b {
                    continue;
                }
                let overlapping = faces[f].2.iter().any(|a| {
                    faces[g].2.iter().any(|b| {
                        boxes_meet(&a.bounds, &b.bounds)
                            && !needle_pair(a, b)
                            && overlap(a, b, min_area, &mut buffers).is_some()
                    })
                });
                if overlapping {
                    root[a] = b;
                }
            }
        }
        let units: Vec<usize> = (0..points.len()).map(|f| find(&mut root, f)).collect();
        // The order of each (unit, mark) pair that overlaps; None marks a pair whose overlaps lie
        // on both sides, such as a segment that pierces the surface.
        let mut pairs: std::collections::HashMap<(usize, usize), Option<FaceOrder>> =
            Default::default();
        let hull = boxes.iter().fold(EMPTY_BOX, |h, b| join_box(&h, b));
        // `seen[f]` holds the last mark part that met face `f`, so that a face listed in several
        // grid cells is compared once.
        let mut seen = vec![usize::MAX; faces.len()];
        let mut visit = 0usize;
        for (k, &m) in order.iter().enumerate() {
            let mark = &marks[m];
            if !boxes_meet(&mark.hull, &hull) {
                continue;
            }
            let reach = reach(&mark.primitive) * unit;
            for part in mark.parts.iter().filter(|p| boxes_meet(&p.bounds, &hull)) {
                visit += 1;
                let clip_depths = clip_depths(part);
                for f in bins.listed(&part.bounds) {
                    // A pair with overlaps on both sides has no order, and more overlaps keep it so.
                    if std::mem::replace(&mut seen[f], visit) == visit
                        || pairs.get(&(units[f], k)) == Some(&None)
                    {
                        continue;
                    }
                    for face_part in &faces[f].2 {
                        // Two shortcuts skip pairs that the overlap test cannot order.
                        if !boxes_meet(&part.bounds, &face_part.bounds)
                            || needle_pair(part, face_part)
                            || clip_depths
                                .is_some_and(|depths| gaps_within(depths, face_part, reach))
                        {
                            continue;
                        }
                        let Some((center, corners)) =
                            overlap(part, face_part, min_area, &mut buffers)
                        else {
                            continue;
                        };
                        // How far the face lies in front of the mark at each corner of the overlap.
                        let gaps = || {
                            corners
                                .iter()
                                .map(|&p| face_part.depth.at(p) - part.depth.at(p))
                        };
                        let side = if gaps().all(|gap| gap < -reach) {
                            FaceOrder::Before
                        } else if gaps().all(|gap| gap > reach) {
                            FaceOrder::After
                        } else {
                            continue;
                        };
                        // A face that agrees with the recorded order cannot change it. A face that
                        // a nearer face of the surface hides at the overlap is not compared; the
                        // nearer face is.
                        let key = (units[f], k);
                        if pairs.get(&key) == Some(&Some(side))
                            || bins
                                .nearest_over(&points, center[0], center[1])
                                .is_some_and(|(_, d)| d > face_part.depth.at(center) + unit)
                        {
                            continue;
                        }
                        pairs
                            .entry(key)
                            .and_modify(|old| *old = None)
                            .or_insert(Some(side));
                    }
                }
            }
        }
        // Each unit waits for the marks that it must follow, and each mark for the units that it
        // must follow. The lists name what to release when a unit or a mark is painted. A unit is
        // named by its root face, and a mark by its place `k` in `order`.
        let mut unit_waits = vec![0usize; faces.len()];
        let mut mark_waits = vec![0usize; order.len()];
        let mut units_after_mark: Vec<Vec<usize>> = vec![Vec::new(); order.len()];
        let mut marks_after_unit: Vec<Vec<usize>> = vec![Vec::new(); faces.len()];
        for ((u, k), side) in pairs {
            match side {
                Some(FaceOrder::After) => {
                    unit_waits[u] += 1;
                    units_after_mark[k].push(u);
                }
                Some(FaceOrder::Before) => {
                    mark_waits[k] += 1;
                    marks_after_unit[u].push(k);
                }
                None => {}
            }
        }
        let mut painted = vec![false; order.len()];
        let mut faces: Vec<Option<FaceToPlace>> = faces.into_iter().map(Some).collect();
        let mut placed: Vec<usize> = Vec::with_capacity(order.len() + 1);
        loop {
            // 1. Paint each mark that waits for no face and that no earlier waiting mark holds
            //    back.
            let mut waiting: Vec<usize> = Vec::new();
            for k in 0..order.len() {
                if painted[k] {
                    continue;
                }
                let blocked = waiting.iter().any(|&w| {
                    holds_back(
                        &marks[order[w]],
                        &marks[order[k]],
                        unit,
                        min_area,
                        &mut buffers,
                    )
                });
                if mark_waits[k] > 0 || blocked {
                    waiting.push(k);
                    continue;
                }
                for &u in &units_after_mark[k] {
                    unit_waits[u] -= 1;
                }
                painted[k] = true;
                placed.push(order[k]);
            }
            // 2. Paint every face whose unit waits for no mark as one group.
            let ready: Vec<usize> = (0..faces.len())
                .filter(|&f| faces[f].is_some() && unit_waits[units[f]] == 0)
                .collect();
            if ready.is_empty() {
                // A depth cycle: the first waiting mark stops waiting and is painted next round.
                match waiting.first() {
                    Some(&k) => mark_waits[k] = 0,
                    None => break,
                }
                continue;
            }
            let mut group = Mark {
                depth: faces[ready[0]]
                    .as_ref()
                    .expect("ready faces are unpainted")
                    .0,
                primitive: Primitive::Surface(Vec::new(), color, f64::from_bits(opacity)),
                parts: Vec::new(),
                hull: EMPTY_BOX,
            };
            for f in ready {
                let (_, face, parts) = faces[f].take().expect("ready faces are unpainted");
                if units[f] == f {
                    for &k in &marks_after_unit[f] {
                        mark_waits[k] = mark_waits[k].saturating_sub(1);
                    }
                }
                if let Primitive::Surface(faces, ..) = &mut group.primitive {
                    faces.push(face);
                }
                group.hull = join_box(&group.hull, &join_boxes(&parts));
                group.parts.extend(parts);
            }
            marks.push(group);
            placed.push(marks.len() - 1);
        }
        order = placed;
    }
    let mut marks: Vec<Option<Mark<'a>>> = marks.into_iter().map(Some).collect();
    let painted = order.into_iter().map(|m| {
        let mark = marks[m].take().expect("each mark is in the order once");
        (mark.depth, mark.primitive)
    });
    below.into_iter().chain(painted).chain(above).collect()
}

/// Return whether a waiting mark holds back a later mark of the order: whether a part of the
/// later mark overlaps a part of the waiting mark (see [`overlap`]) and does not lie wholly behind
/// it there. Each mark is taken as deep as its screen reach (see [`reach`]); `unit` is the
/// projected length of one pixel.
fn holds_back(
    waiting: &Mark,
    later: &Mark,
    unit: f64,
    min_area: f64,
    buffers: &mut ClipBuffers,
) -> bool {
    let reach = (reach(&waiting.primitive) + reach(&later.primitive)) * unit;
    let behind = |x: &Part, y: &Part, corners: &[[f64; 2]]| {
        corners
            .iter()
            .all(|&p| x.depth.at(p) - y.depth.at(p) > reach)
    };
    boxes_meet(&waiting.hull, &later.hull)
        && waiting.parts.iter().any(|x| {
            boxes_meet(&x.bounds, &later.hull)
                && later.parts.iter().any(|y| {
                    boxes_meet(&x.bounds, &y.bounds)
                        && !needle_pair(x, y)
                        && overlap(x, y, min_area, buffers)
                            .is_some_and(|(_, corners)| !behind(x, y, corners))
                })
        })
}

/// Return whether two screen boxes `[left, right, low, high]` meet.
fn boxes_meet(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[1] && b[0] <= a[1] && a[2] <= b[3] && b[2] <= a[3]
}

/// Return the screen box that holds two boxes.
fn join_box(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].max(b[3]),
    ]
}

/// Return the screen box that holds all given parts, or [`EMPTY_BOX`] for no parts.
fn join_boxes(parts: &[Part]) -> [f64; 4] {
    parts.iter().fold(EMPTY_BOX, |h, p| join_box(&h, &p.bounds))
}

/// Return the screen footprint of a primitive: the convex parts that it paints, in projected
/// units. `unit` is the projected length of one pixel.
///
/// The footprint is what the primitive paints, without the antialiasing pixel of [`reach`]. A
/// marker or a support is the disc around its glyph, at the depth of its node. A segment is the
/// rectangle of its stroke, and its depth runs linearly along it. A segment seen end-on paints
/// nothing when it is patterned, hollow, or has a replaced dash (butt caps); a solid one paints
/// its round cap, the disc of the stroke at the mean depth of its ends. A face is its triangle with
/// the depth of its plane. Its seam stroke is left out, so faces that share an edge do not
/// overlap. A face narrower than its seam stroke, such as a face seen edge-on, paints mostly its
/// stroke: it is its three edges, as segments of the seam width. A label has no footprint.
fn footprint(primitive: &Primitive, unit: f64) -> Vec<Part> {
    let disc = |p: &[f64; 3]| {
        let flat = Depth {
            at: *p,
            slope: [0.0, 0.0],
        };
        vec![Part::new(
            Cover::Disc([p[0], p[1]], (reach(primitive) - 1.0) * unit),
            flat,
        )]
    };
    let face = |p: &[[f64; 3]; 3], seam: f64, parts: &mut Vec<Part>| {
        let area = toward_viewer(p);
        let longest = (0..3)
            .map(|k| (p[(k + 1) % 3][0] - p[k][0]).hypot(p[(k + 1) % 3][1] - p[k][1]))
            .fold(0.0, f64::max);
        // The width of the face across its longest edge is `area / longest`.
        if area.abs() <= seam * unit * longest {
            let half = seam / 2.0 * unit;
            parts.extend((0..3).filter_map(|k| segment_part(p[k], p[(k + 1) % 3], half)));
            return;
        }
        let d = |i: usize, c: usize| p[i][c] - p[0][c];
        let slope = [
            (d(1, 2) * d(2, 1) - d(2, 2) * d(1, 1)) / area,
            (d(1, 0) * d(2, 2) - d(2, 0) * d(1, 2)) / area,
        ];
        let corners = if area > 0.0 {
            vec![p[0], p[1], p[2]]
        } else {
            vec![p[0], p[2], p[1]]
        };
        parts.push(Part::new(
            Cover::Polygon(corners.iter().map(|v| [v[0], v[1]]).collect()),
            Depth { at: p[0], slope },
        ));
    };
    let mut parts = Vec::new();
    match primitive {
        Primitive::Point(p, _) | Primitive::Support(p, _) => return disc(p),
        Primitive::Line([a, b], line, look) => {
            let half = (reach(primitive) - 1.0) * unit;
            let round = match look {
                LineLook::Pattern => line.pattern == LinePattern::Solid,
                LineLook::Dash(_) | LineLook::Hollow => false,
            };
            match segment_part(*a, *b, half) {
                Some(part) => parts.push(part),
                None if round => {
                    let mean = |c: usize| (a[c] + b[c]) / 2.0;
                    parts.push(Part::new(
                        Cover::Disc([a[0], a[1]], half),
                        Depth {
                            at: [mean(0), mean(1), mean(2)],
                            slope: [0.0, 0.0],
                        },
                    ));
                }
                None => {}
            }
        }
        Primitive::Triangle(p, ..) => face(p, SEAM_WIDTH, &mut parts),
        Primitive::Surface(faces, ..) => {
            for f in faces {
                let seam = if f.closed {
                    CULLED_SEAM_WIDTH
                } else {
                    SEAM_WIDTH
                };
                face(&f.points, seam, &mut parts);
            }
        }
        Primitive::Label(..) => {}
    }
    parts
}

/// Return the stroke rectangle of the projected segment from `a` to `b` with half width `half`,
/// with its depth linear from `a` to `b`, or None for a segment of zero screen length.
fn segment_part(a: [f64; 3], b: [f64; 3], half: f64) -> Option<Part> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let square = dx * dx + dy * dy;
    if square == 0.0 {
        return None;
    }
    // The normal to the left of `a -> b`, so that the corners run counterclockwise.
    let scale = half / square.sqrt();
    let (nx, ny) = (-dy * scale, dx * scale);
    let rise = (b[2] - a[2]) / square;
    Some(Part::new(
        Cover::Polygon(vec![
            [a[0] - nx, a[1] - ny],
            [b[0] - nx, b[1] - ny],
            [b[0] + nx, b[1] + ny],
            [a[0] + nx, a[1] + ny],
        ]),
        Depth {
            at: a,
            slope: [dx * rise, dy * rise],
        },
    ))
}

/// Return where two footprint parts overlap on screen, or None when they do not overlap: a point
/// inside the overlap, and the points at which to compare the depths of the parts.
///
/// This is an exact test of convex shapes. Two polygons overlap when their intersection has an
/// area of more than `min_area`. The intersection is one polygon clipped by each edge of the
/// other (Sutherland-Hodgman clipping); the point inside is its centroid, and the depths are
/// compared at its corners. The depth difference of two polygon parts is affine, so it keeps one
/// sign over the overlap exactly when it has that sign at every corner. A disc overlaps a polygon
/// when its center lies closer to the polygon than its radius; both points are the point of the
/// polygon nearest to the center. Two discs overlap when their centers lie closer than the sum of
/// their radii; both points are the center of `a`.
fn overlap<'b>(
    a: &Part,
    b: &Part,
    min_area: f64,
    buffers: &'b mut ClipBuffers,
) -> Option<([f64; 2], &'b [[f64; 2]])> {
    let point = |buffers: &'b mut ClipBuffers, p: [f64; 2]| {
        buffers.kept.clear();
        buffers.kept.push(p);
        (p, buffers.kept.as_slice())
    };
    match (&a.cover, &b.cover) {
        (Cover::Disc(c, r), Cover::Disc(d, s)) => {
            ((c[0] - d[0]).hypot(c[1] - d[1]) < r + s).then(|| point(buffers, *c))
        }
        (Cover::Disc(c, r), Cover::Polygon(corners))
        | (Cover::Polygon(corners), Cover::Disc(c, r)) => {
            let q = nearest_in_polygon(corners, *c);
            ((q[0] - c[0]).hypot(q[1] - c[1]) < *r).then(|| point(buffers, q))
        }
        (Cover::Polygon(subject), Cover::Polygon(window)) => {
            let common = clip(subject, window, buffers);
            let &origin = common.first()?;
            // Shoelace sums relative to the first corner, which keeps far coordinates accurate.
            let (mut twice_area, mut x, mut y) = (0.0, 0.0, 0.0);
            for k in 0..common.len() {
                let p = [common[k][0] - origin[0], common[k][1] - origin[1]];
                let n = common[(k + 1) % common.len()];
                let q = [n[0] - origin[0], n[1] - origin[1]];
                let cross = p[0] * q[1] - q[0] * p[1];
                twice_area += cross;
                x += (p[0] + q[0]) * cross;
                y += (p[1] + q[1]) * cross;
            }
            (twice_area / 2.0 > min_area).then(|| {
                let center = [
                    origin[0] + x / (3.0 * twice_area),
                    origin[1] + y / (3.0 * twice_area),
                ];
                (center, common)
            })
        }
    }
}

/// Two corner lists that [`clip`] reuses, so that the many overlap tests of the paint order do
/// not allocate memory for each test.
#[derive(Default)]
struct ClipBuffers {
    kept: Vec<[f64; 2]>,
    input: Vec<[f64; 2]>,
}

/// Return the part of the convex polygon `subject` inside the counterclockwise convex polygon
/// `window` (Sutherland-Hodgman clipping): the subject is cut by the half plane left of each
/// window edge in turn. An empty result means no common area. The result lives in `buffers`.
fn clip<'b>(
    subject: &[[f64; 2]],
    window: &[[f64; 2]],
    buffers: &'b mut ClipBuffers,
) -> &'b [[f64; 2]] {
    let ClipBuffers { kept, input } = buffers;
    kept.clear();
    kept.extend_from_slice(subject);
    for k in 0..window.len() {
        let (a, b) = (window[k], window[(k + 1) % window.len()]);
        let left = |p: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        std::mem::swap(kept, input);
        kept.clear();
        for i in 0..input.len() {
            let (p, q) = (input[i], input[(i + 1) % input.len()]);
            let (sp, sq) = (left(p), left(q));
            if sp >= 0.0 {
                kept.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                let t = sp / (sp - sq);
                kept.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        if kept.is_empty() {
            break;
        }
    }
    kept
}

#[cfg(test)]
thread_local! {
    /// Turns off the shortcuts [`too_thin`] and [`gaps_within`], so that a test can compare the
    /// paint order with the plain overlap tests.
    static PLAIN_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Return whether one part is a needle (see [`too_thin`]) and the other a polygon, so that
/// [`overlap`] finds no overlap of the two in either order.
fn needle_pair(a: &Part, b: &Part) -> bool {
    let polygon = |p: &Part| matches!(p.cover, Cover::Polygon(_));
    (a.needle && polygon(b)) || (b.needle && polygon(a))
}

/// Return whether [`overlap`] finds no overlap of the four-corner polygon part `thin` with any
/// polygon part of at most four corners inside the screen box `region`, in either order, because
/// `thin` is too narrow to hold an area of `min_area`. The answer holds for the floating-point
/// result of [`overlap`], not only for exact arithmetic. False means unknown.
///
/// A degenerate face, whose corners lie within a few rounding steps of each other, has three
/// such needles as its footprint: seam rectangles of almost zero length.
///
/// Notes: edges `j` and `j + 2` of `thin` bound a strip. Every corner of a clip with `thin` as
/// subject or window lies in this strip, widened by the rounding of the side tests and
/// interpolations of [`clip`]. It also lies in `region`, widened as [`clip_corner_box`] shows.
/// A closed polygon of `n` corners inside a convex set has a shoelace area of at most `n` times
/// the area of the set. The rounding of the shoelace sum adds at most `n (n + 4) u d²`, for the
/// diameter `d` of the widened region and the unit roundoff `u`.
///
/// The rounding model is the IEEE one with gradual underflow: a rounded product or quotient errs
/// by at most `u` times its value plus [`UNDERFLOW`], and a rounded sum or difference by at most
/// `u` times its value. The absolute part matters when a side test falls below the normal range:
/// it can then round to zero and keep a corner outside the strip. The bound adds that part as a
/// multiple of [`UNDERFLOW`] in side-test units, which widens the strip by that multiple divided
/// by the edge length. A part whose side tests can underflow therefore gets a wide strip and is
/// not a needle. The bound has a margin of two on each rounding term and of one percent on the
/// whole.
fn too_thin(thin: &Part, region: &[f64; 4], min_area: f64) -> bool {
    #[cfg(test)]
    if PLAIN_ORDER.get() {
        return false;
    }
    let Cover::Polygon(c) = &thin.cover else {
        return false;
    };
    // Below this area, the bound could underflow.
    if c.len() != 4 || min_area.is_nan() || min_area < 1e-200 {
        return false;
    }
    let Some(b) = clip_corner_box(&join_box(region, &thin.bounds), 4) else {
        return false;
    };
    let d = (b[1] - b[0]).hypot(b[3] - b[2]);
    let m = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // A clip of two polygons of at most four corners has at most 4 × 2⁴ corners.
    let n = 64.0;
    // How far the clip can move a corner across the line of an edge, divided by the edge length:
    // the relative rounding of the side tests and interpolations, and the absolute rounding of
    // the interpolated coordinates.
    let drift = 32.0 * f64::EPSILON * (d + m) + 4.0 * UNDERFLOW;
    let cross = |u: [f64; 2], v: [f64; 2]| u[0] * v[1] - u[1] * v[0];
    let sub = |u: [f64; 2], v: [f64; 2]| [u[0] - v[0], u[1] - v[1]];
    (0..2).any(|j| {
        let (a, e) = (c[j], sub(c[j + 1], c[j]));
        let (a2, e2) = (c[j + 2], sub(c[(j + 3) % 4], c[j + 2]));
        let (length, length2) = (e[0].hypot(e[1]), e2[0].hypot(e2[1]));
        if length.is_nan() || length <= 0.0 {
            return false;
        }
        // The side-test values of the corners of `thin` that lie right of each edge line.
        let right = c.iter().map(|&p| cross(e, sub(p, a))).fold(0.0, f64::min);
        let right2 = c.iter().map(|&p| cross(e2, sub(p, a2))).fold(0.0, f64::min);
        // The edges run almost opposite; `turn` bounds the length of `e + e2`.
        let turn = (e[0] + e2[0]).hypot(e[1] + e2[1])
            + 8.0 * f64::EPSILON * (length + length2)
            + UNDERFLOW;
        // `32 UNDERFLOW` holds the absolute rounding of the side tests of `clip` on both edges,
        // and of `right`, `right2`, and the cross product here.
        let width = (cross(e, sub(a2, a)).abs() - right - right2
            + (length + length2) * drift
            + turn * d
            + 32.0 * UNDERFLOW)
            / length;
        // `n UNDERFLOW` holds the absolute rounding of the shoelace products.
        let bound = n * width * d + n * (n + 4.0) * f64::EPSILON * d * d + n * UNDERFLOW;
        1.01 * bound <= min_area
    })
}

/// The smallest positive subnormal number, 2⁻¹⁰⁷⁴. It bounds the absolute error of a rounded
/// product or quotient whose value lies below the normal range (gradual underflow).
const UNDERFLOW: f64 = f64::from_bits(1);

/// Return a box `[left, right, low, high]` that holds every corner that [`clip`] can compute for
/// a subject inside the box `bounds` and a window of at most `steps` edges, or None for
/// coordinates beyond 1e100, where the side tests of [`clip`] could overflow.
///
/// Notes: a clip step computes a new corner as `p + t (q - p)`. The rounded `t` lies in [0, 1],
/// and rounding is monotone, also in the subnormal range. So the rounded `t (q - p)` lies between
/// zero and the rounded `q - p`, which errs by at most `u |q - p|` (a difference has no absolute
/// underflow error). The new corner therefore lies at most `u |q - p|` outside the range of `p`
/// and `q`, for the unit roundoff `u`. Each step widens the box by `2 EPSILON` (four times `u`)
/// times its width, and then by one representable number outward, which also covers a margin
/// that underflows to zero.
fn clip_corner_box(bounds: &[f64; 4], steps: usize) -> Option<[f64; 4]> {
    let mut b = *bounds;
    for _ in 0..steps {
        for axis in [0, 2] {
            let slack = 2.0 * f64::EPSILON * (b[axis + 1] - b[axis]);
            b[axis] = (b[axis] - slack).next_down();
            b[axis + 1] = (b[axis + 1] + slack).next_up();
        }
    }
    b.iter().all(|v| v.abs() <= 1e100).then_some(b)
}

/// Return the box that holds every corner of a clip of the polygon part `subject` by a footprint
/// part (see [`clip_corner_box`]), and the range of the depth of `subject` over that box, or None
/// for a disc or an unbounded depth. [`gaps_within`] uses it.
fn clip_depths(subject: &Part) -> Option<([f64; 4], [f64; 2])> {
    let Cover::Polygon(_) = subject.cover else {
        return None;
    };
    // Footprint polygons have at most four corners.
    let b = clip_corner_box(&subject.bounds, 4)?;
    Some((b, depth_range(&subject.depth, &b)?))
}

/// Return the smallest and the largest value of [`Depth::at`] over the box `b`, or None when a
/// value is not finite.
///
/// Notes: [`Depth::at`] chains rounded steps that are each monotone in x and in y, so its rounded
/// value over a box lies between its values at the box corners. Rounding is monotone also in the
/// subnormal range, so underflow keeps this true.
fn depth_range(depth: &Depth, b: &[f64; 4]) -> Option<[f64; 2]> {
    let values = [[b[0], b[2]], [b[0], b[3]], [b[1], b[2]], [b[1], b[3]]].map(|p| depth.at(p));
    values.iter().all(|v| v.is_finite()).then(|| {
        values
            .iter()
            .fold([f64::INFINITY, f64::NEG_INFINITY], |r, &v| {
                [r[0].min(v), r[1].max(v)]
            })
    })
}

/// Return whether the depth gap of the polygon part `window` over the subject of `clip_depths`
/// (see [`clip_depths`]) lies within `[-reach, reach]` at every corner where [`group_surfaces`]
/// compares their depths after [`overlap`]. The pair then has no order, whatever the overlap.
/// The answer holds for the floating-point results. False means unknown.
///
/// Notes: the depth gap is the rounded difference of two depths, which is monotone in each
/// depth, so its bounds follow from the depth ranges over the box of the clip corners. The
/// argument uses only the monotony of rounding (see [`clip_corner_box`] and [`depth_range`]),
/// so underflow cannot break it. Window coordinates beyond 1e100 give unknown, so that no side
/// test of [`clip`] overflows.
fn gaps_within((b, behind): ([f64; 4], [f64; 2]), window: &Part, reach: f64) -> bool {
    #[cfg(test)]
    if PLAIN_ORDER.get() {
        return false;
    }
    let Cover::Polygon(_) = window.cover else {
        return false;
    };
    if window.bounds.iter().any(|v| v.abs() > 1e100) {
        return false;
    }
    depth_range(&window.depth, &b)
        .is_some_and(|front| front[0] - behind[1] >= -reach && front[1] - behind[0] <= reach)
}

/// Return the point of a counterclockwise convex polygon nearest to `c`: `c` itself when it lies
/// inside, otherwise the nearest point of an edge.
fn nearest_in_polygon(corners: &[[f64; 2]], c: [f64; 2]) -> [f64; 2] {
    let edges = || (0..corners.len()).map(|k| (corners[k], corners[(k + 1) % corners.len()]));
    let inside =
        edges().all(|(a, b)| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) >= 0.0);
    if inside {
        return c;
    }
    edges()
        .map(|(a, b)| {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let square = dx * dx + dy * dy;
            let t = if square > 0.0 {
                (((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / square).clamp(0.0, 1.0)
            } else {
                0.0
            };
            [a[0] + t * dx, a[1] + t * dy]
        })
        .min_by(|p, q| {
            let distance = |r: &[f64; 2]| (r[0] - c[0]).hypot(r[1] - c[1]);
            distance(p).total_cmp(&distance(q))
        })
        .unwrap_or(c)
}

/// The faces of one surface binned by their screen boxes, to find the faces over a point or near
/// a box.
///
/// The cell side is the root mean square of the longer side of the face boxes, but at least the
/// box of all faces divided into about twice the root of the face count in each direction. A box
/// with longer side L meets at most (L / side + 2)² ≤ 2 (L / side)² + 8 cells, and the mean of
/// (L / side)² is at most one, so the cells hold at most ten entries per face on average, also
/// for long thin faces. The cell count is at most about four times the face count.
struct FaceBins {
    left: f64,
    low: f64,
    /// The side of a cell, in projected units.
    size: f64,
    columns: usize,
    rows: usize,
    /// The faces whose screen box meets each cell, row by row.
    cells: Vec<Vec<usize>>,
}

impl FaceBins {
    /// Bin faces by their screen boxes `[left, right, low, high]`. A face with an empty box
    /// (see [`EMPTY_BOX`]) is not binned.
    fn new(boxes: &[[f64; 4]]) -> Self {
        let all = boxes.iter().fold(EMPTY_BOX, |a, b| join_box(&a, b));
        let all = if all[0] <= all[1] { all } else { [0.0; 4] };
        let count = boxes.len().max(1) as f64;
        let mean_square = boxes
            .iter()
            .filter(|b| b[0] <= b[1])
            .map(|b| (b[1] - b[0]).max(b[3] - b[2]).powi(2))
            .sum::<f64>()
            / count;
        let widest = (all[1] - all[0]).max(all[3] - all[2]);
        let size = mean_square
            .sqrt()
            .max(widest / (2.0 * count.sqrt()).ceil())
            .max(f64::MIN_POSITIVE);
        let columns = ((all[1] - all[0]) / size) as usize + 1;
        let rows = ((all[3] - all[2]) / size) as usize + 1;
        let mut bins = FaceBins {
            left: all[0],
            low: all[2],
            size,
            columns,
            rows,
            cells: vec![Vec::new(); columns * rows],
        };
        for (f, b) in boxes.iter().enumerate().filter(|(_, b)| b[0] <= b[1]) {
            for cell in bins.cells_under(b) {
                bins.cells[cell].push(f);
            }
        }
        bins
    }

    /// Return the column and row of the cell that holds `(x, y)`, clamped to the grid.
    fn cell(&self, x: f64, y: f64) -> (usize, usize) {
        let index =
            |offset: f64, count: usize| ((offset / self.size).max(0.0) as usize).min(count - 1);
        (
            index(x - self.left, self.columns),
            index(y - self.low, self.rows),
        )
    }

    /// Return the indices into `cells` of the cells that a screen box meets, clamped to the grid.
    fn cells_under(&self, b: &[f64; 4]) -> impl Iterator<Item = usize> + use<> {
        let ((c0, r0), (c1, r1)) = (self.cell(b[0], b[2]), self.cell(b[1], b[3]));
        let columns = self.columns;
        (r0..=r1).flat_map(move |row| (c0..=c1).map(move |column| row * columns + column))
    }

    /// Return the faces listed in the cells that a screen box meets; a face can repeat.
    fn listed(&self, b: &[f64; 4]) -> impl Iterator<Item = usize> + '_ {
        self.cells_under(b)
            .flat_map(|cell| self.cells[cell].iter().copied())
    }

    /// Return the nearest face over `(x, y)`, the face that shows there, with its depth there
    /// (see [`depth_under`]), or None when no face lies over the point.
    fn nearest_over(&self, faces: &[[[f64; 3]; 3]], x: f64, y: f64) -> Option<(usize, f64)> {
        let (column, row) = self.cell(x, y);
        self.cells[row * self.columns + column]
            .iter()
            .filter_map(|&f| Some((f, depth_under(&faces[f], x, y)?)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// Return the depth of a projected face at `(x, y)` when the point lies inside the face on screen,
/// by barycentric interpolation of the vertex depths. None outside the face and for a face seen
/// edge-on.
fn depth_under(face: &[[f64; 3]; 3], x: f64, y: f64) -> Option<f64> {
    let (left, right) = (
        face.iter().map(|v| v[0]).fold(f64::INFINITY, f64::min),
        face.iter().map(|v| v[0]).fold(f64::NEG_INFINITY, f64::max),
    );
    let (low, high) = (
        face.iter().map(|v| v[1]).fold(f64::INFINITY, f64::min),
        face.iter().map(|v| v[1]).fold(f64::NEG_INFINITY, f64::max),
    );
    if x < left || x > right || y < low || y > high {
        return None;
    }
    let area = toward_viewer(face);
    if area == 0.0 {
        return None;
    }
    let weight =
        |a: &[f64; 3], b: &[f64; 3]| ((a[0] - x) * (b[1] - y) - (a[1] - y) * (b[0] - x)) / area;
    let w = [
        weight(&face[1], &face[2]),
        weight(&face[2], &face[0]),
        weight(&face[0], &face[1]),
    ];
    w.iter()
        .all(|&v| v >= 0.0)
        .then(|| w[0] * face[0][2] + w[1] * face[1][2] + w[2] * face[2][2])
}

/// Leave one seam stroke on each edge that two groups of one surface share.
///
/// Two groups of one surface are blended separately. Where both stroke a shared edge, the strokes
/// overlap and the surface shows twice its opacity along a thin line. Each such edge therefore
/// keeps the stroke of the group painted first; the face of a later group leaves that edge
/// unstroked. A faint line can remain where the kept stroke reaches past the edge. Edges are
/// matched by their projected end points, which faces that share a vertex share exactly.
fn share_seams(draw: &mut [(f64, Primitive)]) {
    let point = |v: &[f64; 3]| [v[0], v[1]].map(|c| if c == 0.0 { 0 } else { c.to_bits() });
    let mut first_group: std::collections::HashMap<(SurfaceKey, [[u64; 2]; 2]), usize> =
        Default::default();
    for (index, (_, primitive)) in draw.iter_mut().enumerate() {
        let Primitive::Surface(faces, color, opacity) = primitive else {
            continue;
        };
        let surface = (*color, opacity.to_bits());
        for face in faces.iter_mut() {
            for k in 0..3 {
                let (a, b) = (point(&face.points[k]), point(&face.points[(k + 1) % 3]));
                let edge = if a <= b { [a, b] } else { [b, a] };
                face.seams[k] = *first_group.entry((surface, edge)).or_insert(index) == index;
            }
        }
    }
}

/// Return how far a primitive paints past its projected points, in pixels, with one pixel for
/// antialiasing. A label reaches everywhere, because labels are painted last.
fn reach(primitive: &Primitive) -> f64 {
    match primitive {
        // A cross reaches 1.23 radii with its stroke, a ring one radius plus its stroke.
        Primitive::Point(_, style) => 1.25 * style.radius + RING_WIDTH + 1.0,
        Primitive::Line(_, style, LineLook::Hollow) => {
            HOLLOW_WIDTH_FACTOR * style.width / 2.0 + 1.0
        }
        Primitive::Line(_, style, _) => style.width / 2.0 + 1.0,
        Primitive::Triangle(..) => SEAM_WIDTH / 2.0 + 1.0,
        Primitive::Surface(..) => CULLED_SEAM_WIDTH / 2.0 + 1.0,
        // The support triangle hangs below its apex at the node.
        Primitive::Support(_, support) => {
            let scale = if support.numbered { 1.5 } else { 1.0 };
            scale * crate::frame::SUPPORT_WIDTH.max(crate::frame::SUPPORT_HEIGHT) + 2.0
        }
        Primitive::Label(..) => f64::INFINITY,
    }
}

/// Draw one opaque projected face with its full style and the seam stroke in its own color.
fn face_svg(canvas: &mut Canvas, p: &[[f64; 3]; 3], color: [u8; 3], facing: f64) {
    let d = face_path(canvas, p);
    let color = shade(color, facing);
    write!(
        canvas.svg,
        "<path d=\"{d}\" fill=\"{color}\" stroke=\"{color}\" stroke-width=\"{SEAM_WIDTH}\" stroke-linejoin=\"round\"/>"
    )
    .unwrap();
}

/// Return the shaded face color as `#rrggbb`.
///
/// The color is darkened by the angle to the viewing direction: a face seen head-on keeps its
/// color (`facing` of one); an edge-on face is darkened to 50 % (`facing` of zero). This is
/// Lambert shading with the light at the viewer; it only aids depth perception.
fn shade(color: [u8; 3], facing: f64) -> String {
    rgb(darker_color(color, 0.5 + 0.5 * facing))
}

/// Return the SVG path data of one projected face, such as `M1255.7,860.9l-1.8,-1.3 0.1,0.7z`.
///
/// Input: the projected vertices. Output: one absolute move to the first vertex and two steps
/// relative to the previous vertex, in canvas pixels on a 0.1-pixel grid. Each vertex is rounded
/// to the grid first and the steps are differences of rounded positions, so a vertex moves by at
/// most 0.05 pixel and a vertex shared by two faces stays at one position (no gap opens). The
/// numbers use the shortest text of the rounded value, for example `1255.7`, `12`, or `-1.8`.
fn face_path(canvas: &Canvas, p: &[[f64; 3]; 3]) -> String {
    // Integer positions in tenths of a pixel; adding 0.0 turns a negative zero into zero.
    let q = p.map(|v| {
        let (x, y) = canvas.point(v[0], v[1]);
        [(x * 10.0).round(), (y * 10.0).round()]
    });
    let t = |tenths: f64| tenths / 10.0 + 0.0;
    format!(
        "M{},{}l{},{} {},{}z",
        t(q[0][0]),
        t(q[0][1]),
        t(q[1][0] - q[0][0]),
        t(q[1][1] - q[0][1]),
        t(q[2][0] - q[1][0]),
        t(q[2][1] - q[1][1])
    )
}

/// Return the SVG path data of the stroked edges of one projected face, such as
/// `M1255.7,860.9L1253.9,859.6`: one subpath for each edge `k` with `seams[k]` set, from vertex
/// `k` to vertex `k + 1`, on the 0.1-pixel grid of [`face_path`].
fn seam_path(canvas: &Canvas, p: &[[f64; 3]; 3], seams: [bool; 3]) -> String {
    let grid = |v: &[f64; 3]| {
        let (x, y) = canvas.point(v[0], v[1]);
        [x, y].map(|c| (c * 10.0).round() / 10.0 + 0.0)
    };
    let mut d = String::new();
    for k in (0..3).filter(|&k| seams[k]) {
        let (a, b) = (grid(&p[k]), grid(&p[(k + 1) % 3]));
        write!(d, "M{},{}L{},{}", a[0], a[1], b[0], b[1]).unwrap();
    }
    d
}

/// Return the component of the face normal toward the viewer, `(q1 - q0) × (q2 - q0)` along the
/// depth axis of the projected vertices, unnormalized.
///
/// Input: projected vertices (screen right, screen up, depth toward the viewer). Output: positive
/// when the vertex order turns counterclockwise on the screen (the normal points toward the
/// viewer), negative when it points away, zero for a face seen edge-on or a degenerate face. The
/// projection is a rotation after a positive scaling of each axis, so a face with outward winding
/// is a back face exactly when this value is negative.
fn toward_viewer(q: &[[f64; 3]; 3]) -> f64 {
    (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0])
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

/// How a scene segment is stroked.
#[derive(Clone, Copy, PartialEq)]
enum LineLook {
    /// The pattern of the line.
    Pattern,
    /// The dash of `SceneRenderExtras::line_dashes`, with butt caps.
    Dash(&'static str),
    /// A hollow line (see `SceneRenderExtras::hollow_lines`).
    Hollow,
}

/// Borrow drawing styles while retaining projected finite coordinates for painter sorting.
enum Primitive<'a> {
    Point([f64; 3], &'a Point3d),
    /// A segment: projected ends, style, and how it is stroked.
    Line([[f64; 3]; 2], &'a Line3d, LineLook),
    /// An opaque face: projected vertices, color, and facing (see [`smooth_facing`]).
    Triangle([[f64; 3]; 3], [u8; 3], f64),
    /// Written translucent faces of one color and opacity, far to near, drawn as one group (culled
    /// back faces are left out). It enters the depth sort with one face at its mean depth;
    /// [`group_surfaces`] joins the faces and [`share_seams`] sets their seams.
    Surface(Vec<SurfaceFace>, [u8; 3], f64),
    /// A label at its projected position, with its resolved text style.
    Label([f64; 3], &'a Label3d, SceneLabelStyle),
    /// A support and its projected node.
    Support([f64; 3], &'a SceneSupport),
}

/// Return the note that counts the `hidden` labels a scene leaves out for overlap.
fn left_out_note(hidden: usize) -> String {
    format!("labels left out because they overlap: {hidden}")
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

#[cfg(test)]
#[path = "../tests/private/scene_axis_name_room.rs"]
mod scene_axis_name_room;

#[cfg(test)]
#[path = "../tests/private/paint_order_shortcuts.rs"]
mod paint_order_shortcuts;
