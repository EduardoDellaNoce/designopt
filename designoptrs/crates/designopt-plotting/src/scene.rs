// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native orthographic three-dimensional numerical scenes.
//!
//! Orthographic projection uses parallel viewing rays. Depth sorting is a display approximation.

use crate::diagnostic::{label_check, rgb};
use crate::field::IsosurfaceData;
use crate::frame::{Colorbar, Handle, LegendEntry, Shape, Ticks, marker_svg, text_width};
use crate::style::{AXIS, BAD_COLOR, darker_color};
use crate::{Axis, Canvas, Decor, FigureText, PlotOptions, Result, SvgPlot, escape, invalid};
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

    /// Return the pattern that a name selects under the choice-name rule of `designopt_core::choice_names`.
    ///
    /// Input: `"solid"`, `"dashed"`, or `"dotted"`. Output: the pattern, or `None` for any other
    /// text. No alias such as `"--"` applies.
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
    /// Triangle vertices. Nonfinite vertices omit the triangle.
    pub points: [[f64; 3]; 3],
    /// Fill and outline color.
    pub color: [u8; 3],
    /// Fill opacity within `[0,1]`.
    pub opacity: f64,
    /// True when the triangle is a face of a closed surface with outward winding: the normal
    /// `(points[1] - points[0]) × (points[2] - points[0])` points out of the enclosed volume. Set it
    /// only for such faces, as [`crate::candidate_slice_scene`] does from
    /// [`crate::CandidateSliceData::closed_surface`]. A translucent marked face that turns away
    /// from the viewer is then not written (back-face culling, see [`scene3d_svg`]). False draws
    /// both sides: open surfaces, sheets, and faces of unknown winding.
    pub closed_surface: bool,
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
    /// Optional finite, ordered range `[low, high]` of each coordinate that the box axes cover,
    /// such as the design-space ranges of the drawn variables. The box then spans these ranges
    /// and every finite primitive, so figures of one design space share one frame while their
    /// geometry changes. `None` fits the box to the finite primitives.
    pub axis_limits: Option<[[f64; 2]; 3]>,
    /// Optional title of the scene, such as the panel title of an evolution figure; empty draws
    /// none. [`scene3d_svg`] writes it as the plot title, so `PlotOptions::title` must then be
    /// empty.
    pub title: String,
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
    /// Plain text, escaped when drawn. An empty label draws no legend entry, so the legend has no
    /// key without text; the primitives of its color stay drawn. A scene whose entries all have
    /// empty labels draws no legend (the legend rule of DesignOptPy `legend_valid`).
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

/// Draw bounded three-dimensional primitives with a parallel-ray camera and depth-sorted SVG elements.
/// `max_points` bounds the combined primitive count, including labels. Missing primitives are counted once.
/// The bounding box of the data is drawn as thin grey edges under the data; with
/// [`Scene3d::axis_limits`], the box also covers those ranges (limits that are not finite and
/// ordered are an input error). Each axis with a
/// nonzero extent carries nice tick values and its name from `camera.axis_labels` on one box
/// edge (the lowest edge for an axis that runs mostly horizontally on the screen, the leftmost
/// edge otherwise), so the reader can read coordinates. A note below the title states the camera.
/// Triangles are shaded by their angle to the viewing direction, so curved surfaces read as 3D.
/// Points in [`crate::style::BAD_COLOR`] are drawn as crosses. Labels sit on white chips and are
/// drawn last; a label that would overlap an earlier one is left out, and a note at the lower
/// right counts these. `scene.legend` entries appear above the scene, at most 64; an entry with
/// an empty label is not drawn, and a surface key takes the mean opacity of the triangles in its
/// color. Text sizes come from `options`: labels and notes take `text_font_size`, box tick
/// numbers `axes_font_size`, axis names `label_font_size`, and the title `title_font_size`;
/// `options.interpreter` governs the markup of the axis names. The plot title is
/// [`Scene3d::title`] or `options.title`; a figure has one title line, so setting both is an
/// input error.
///
/// Figure size: the figure is always `options.width` by `options.height` pixels, also in every
/// frame of a camera turn. The projection has one screen scale in both directions. A projected
/// scene that is wide for the room of the data area (the figure without the title, note, legend,
/// and count-note bands) fills its width and is centered between the bands, with equal empty
/// bands above and below it; a tall one fills its height and is centered, with empty bands left
/// and right.
///
/// Box text: each line of a tick label or an axis name has a text box, the width from the text
/// width estimate of the crate and the height of one font size (three quarters above the
/// baseline), turned with a turned name. An axis name whose box would cross a tick label of any
/// axis or an axis name placed before moves outward, away from the box, until it keeps 4 pixels
/// clear of them (see `draw_box_axes`); a name that crosses nothing keeps its place.
///
/// Room for the box text: the first layout reserves room from the text heights, below and beside
/// the box a tick label, an axis name, and 28 pixels of gaps (58 pixels at the default sizes), and
/// above it one axis name (16 pixels). The box text fits when it keeps 8 pixels inside the left
/// and right figure edges, stays inside the data area on the side of a color key, lies between
/// the top and the bottom of the figure, and no axis name crosses a tick label or another name.
/// Beside the box the text is horizontal, so it needs its width, which the first layout can
/// miss. When the text does not fit, the view is laid out again, in the first of four stages
/// whose text fits: (1) one-line names and a box of at least 80 pixels of width; (2) each name
/// that contains a space on two lines, broken at the space that keeps the wider line narrowest;
/// (3) also the name of an axis that runs mostly vertically on the screen turned to read upward
/// along its edge, as the label of a vertical 2D axis, so it is one label size wide; (4) the
/// names of stage 3 with a box below 80 pixels, down to the width at which an axis would lose its
/// ticks and name (an edge under 40 pixels). In each stage, the box shrinks to the width that the
/// widest data area keeps after the text on both sides, and to the height that the tallest data
/// area keeps after the text below and above it: the rooms below and above the box hold the
/// measured text, at least 58 (77 with two-line names) and 16 pixels at the default sizes. When
/// no stage fits, stage 4 stays and the text passes its limits. The new layout is drawn at exactly
/// the scale chosen from the measured text, never at a larger scale than the first layout, so the
/// box never grows, and an edge too short for ticks and a name does not get them back; its text
/// is measured and checked again, up to three new layouts. A new layout keeps the data area of
/// the first layout: its data area keeps the height of the first data area, and the box with the
/// rooms for its text is centered in it. Only when the text needs more height than the first data
/// area (wide content gives a first data area lower than its room) does the data area grow, at
/// most to its room. With names such as `Mass of all four propellers [g]` and the default
/// text sizes, the 480 x 480, 420 x 460, 420 x 360, and 640 x 396 figures fit at the tested
/// camera angles, with and without a color key. A view whose text fits keeps the first layout.
/// Explicit `options.x_limits` or `options.y_limits` keep the first layout too. Which edge
/// carries a name depends on the camera azimuth, so a long name can sit on either side. Edges
/// whose screen places differ by less than 1e-6 pixel tie, and the one nearest the viewer wins,
/// so the choice does not depend on rounding and the floor axes of a side view keep their names
/// on opposite sides (see `draw_box_axes`).
/// Painter sorting uses the mean depth of a triangle and the midpoint of a segment; a marker at a
/// segment end sorts just after the nearest segment it joins, so a node lies on its members. Dashed
/// segments are references: they come first, and those behind the center of the data box are
/// drawn at 40 % opacity. Dotted segments are data (for example a member without a response) and
/// sort and draw like solid segments.
/// Intersecting triangles can have imperfect occlusion.
/// No perspective, hidden-surface proof, or inferred numerical feasibility is claimed.
///
/// Translucent surfaces: the translucent triangles of one color and opacity form one surface. It
/// is written as one group that carries the opacity, the shared stroke, and `fill` and `stroke`
/// set to `currentColor`; each face writes only its shaded `color` and its vertices, rounded to
/// 0.1 pixel and written as one move and two relative steps. Inside the group the faces are
/// opaque and drawn far to near, with a stroke in the face color (0.4 pixel) that closes the
/// anti-aliasing seams between neighbors. Opaque triangles are written one by one with the same
/// path form and their full style.
///
/// Back-face culling: a translucent face with [`Triangle3d::closed_surface`] whose outward normal
/// points away from the viewer (a back face) is not written, and the written faces of a closed
/// surface take a 0.8-pixel seam stroke. Theory: a viewing ray that meets a closed surface enters it through a front face
/// before it can reach a back face, and inside the group only the nearest face shows at each
/// pixel, so a back face never shows. The back faces also filled the anti-aliasing seams of the
/// front faces; the wider stroke closes them again and grows the silhouette by 0.2 pixel. About
/// half of the faces of a closed surface are back faces, so culling about halves the size of its
/// group.
/// Faces of open surfaces and opaque faces are always written.
///
/// Counts: `plotted` counts every finite primitive, written or culled, and
/// [`SvgPlot::hidden_back_faces`] counts the culled faces. The count note names the kinds, such as
/// "shown: 64 points, 163 segments, 119880 surface triangles (53759 hidden back faces not drawn);
/// omitted as nonfinite: 0"; without culled faces the parenthesis is left out.
pub fn scene3d_svg(scene: &Scene3d, camera: &Camera3d, options: &PlotOptions) -> Result<SvgPlot> {
    render_scene(scene, camera, options, SceneRenderExtras::default())
}

/// One full turn of the camera around the vertical z axis at a constant elevation.
///
/// Azimuth is the viewing angle around the vertical axis; elevation is the viewing angle above
/// the horizontal plane. Both are in degrees, as in [`Camera3d`].
///
/// Frame schedule: the turn has `n = round(duration × frames_per_second)` frames, rounded half to
/// even (the rule of Python `round`, so 2.5 gives 2 frames and 3.5 gives 4). Frame `k`, zero-based,
/// views the scene from azimuth `start + 360 × k / n` at the constant elevation. The last frame
/// stops one step before the start view, so a looping animation does not show the start view
/// twice. DesignOptPy `save_gif_video_3d_azimuth_rotation` uses the same inputs, defaults, and
/// schedule.
///
/// Start view: `camera_position` sets both angles. Without it, `initial_azimuth` and `elevation`
/// replace the angles of the camera that [`azimuth_rotation_frame`] receives; `None` keeps them.
#[derive(Clone, Debug, PartialEq)]
pub struct AzimuthRotationOptions {
    /// Azimuth of the first frame in degrees, finite. `None`: the azimuth of the supplied camera.
    pub initial_azimuth: Option<f64>,
    /// Constant elevation in degrees, finite and within [-90, 90]. `None`: the elevation of the
    /// supplied camera.
    pub elevation: Option<f64>,
    /// Viewing direction `[x, y, z]` from the center of the scene: finite, not all zero. It sets
    /// the azimuth `atan2(y, x)` and the elevation `atan2(z, hypot(x, y))`, in degrees. The view
    /// is orthographic, so only the direction counts, not the distance. It cannot be combined with
    /// `initial_azimuth` or `elevation`, which would then have no effect.
    pub camera_position: Option<[f64; 3]>,
    /// Animation length in seconds, finite and positive. Default 5.
    pub duration: f64,
    /// Frame rate in frames per second, finite and positive. Default 30.
    /// Frames = round(duration × frames_per_second), ties to even.
    pub frames_per_second: f64,
}

impl Default for AzimuthRotationOptions {
    /// A 5-second turn at 30 frames per second (150 frames) that starts at the supplied camera,
    /// the DesignOptPy defaults.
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
    /// Errors (`InvalidInput`), in this order: a duration or frame rate that is not finite and
    /// positive; a product `duration × frames_per_second` that is not finite; a rounded frame
    /// count below one or not below 2^53 (the range of exact integers in `f64`); a nonfinite
    /// `initial_azimuth`; an `elevation` that is not finite or outside [-90, 90]; a
    /// `camera_position` with a nonfinite coordinate or all coordinates zero; and a
    /// `camera_position` together with `initial_azimuth` or `elevation`.
    pub fn validate(&self) -> Result<()> {
        self.frame_count().map(|_| ())
    }

    /// Return the number of frames of the turn, `round(duration × frames_per_second)` with ties
    /// to even, after the checks of [`AzimuthRotationOptions::validate`].
    ///
    /// Output: a count in `[1, 2^53)`. Errors: the input errors of `validate`.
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
/// Inputs: the `scene`; the supplied `camera`, whose angles start the turn unless `rotation`
/// replaces them and whose `normalize_axes` and `axis_labels` every frame keeps; the turn
/// `rotation` (see [`AzimuthRotationOptions`] for the schedule); the figure `options`; and the
/// zero-based `frame`, below `rotation.frame_count()`.
/// Output: the frame index, its camera, and its SVG view, drawn as [`scene3d_svg`] draws one view.
/// The camera azimuth is `start + 360 × frame / n`, wrapped into [0, 360) so the camera note reads
/// "azimuth 0°" instead of "azimuth 360°"; a turn by 360 degrees gives the same view.
///
/// Constant scale and size: every frame of the turn uses one fixed projected window instead of
/// the fitted extent of its own view. The window is the range `[-R, R]` on both screen axes, with
/// the first room for the box tick labels that `scene3d_svg` adds. A frame does not lay the view
/// out again for text beside the box, as the scale would then change from frame to frame, so a
/// long axis name beside the box can pass the figure edge. `R` is the radius of the sphere
/// through the corners of the data bounding box (its circumscribed sphere), in the coordinates
/// that the renderer projects. The camera note wraps as if its azimuth had its widest text. So
/// every frame of one turn has the same root width and height, as a GIF or a frame slider needs.
/// Explicit `options.x_limits` and `options.y_limits` replace the window in every frame. An empty
/// scene gives frames with the empty-scene axes of the renderer.
///
/// A whole turn is a loop over `0..rotation.frame_count()?`, or a frame writer that calls
/// `|k| Ok(azimuth_rotation_frame(&scene, &camera, &rotation, &options, k)?.plot)` once per frame.
/// The function keeps nothing between calls: memory does not depend on the frame count, and the
/// borrowed scene and camera stay unchanged.
///
/// Errors (`InvalidInput`), all before rendering, in this order: the errors of
/// [`AzimuthRotationOptions::validate`]; the errors of [`PlotOptions::validate`]; a start azimuth
/// that is not finite or a start elevation outside [-90, 90] taken from `camera`
/// ("elevation must be finite and within [-90, 90]"); and `frame` at or beyond the frame count
/// ("frame {frame} is outside the {n} frames of this rotation"). The scene errors of
/// [`scene3d_svg`] follow.
///
/// Theory: an orthographic projection maps 3D points along parallel viewing rays onto the screen
/// plane, so it never lengthens a distance. The renderer centers the data box at the origin, so
/// every point of the box lies within `R` of the center in every view direction, and the window
/// `[-R, R]` holds the whole scene in every frame of the turn.
pub fn azimuth_rotation_frame(
    scene: &Scene3d,
    camera: &Camera3d,
    rotation: &AzimuthRotationOptions,
    options: &PlotOptions,
    frame: usize,
) -> Result<AzimuthRotationFrame> {
    let count = rotation.frame_count()?;
    options.validate()?;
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
    // `360 * frame` is exact, then one correctly rounded division, as in DesignOptPy, so the
    // angles agree to the last bit before wrapping. `rem_euclid` can return exactly 360 for a
    // tiny negative sum; that is the start view, 0.
    let turned = (start + 360.0 * frame as f64 / count as f64).rem_euclid(360.0);
    let frame_camera = Camera3d {
        azimuth: if turned == 360.0 { 0.0 } else { turned },
        elevation,
        ..camera.clone()
    };
    let plot = render_scene(
        scene,
        &frame_camera,
        options,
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
/// Needs the Cargo feature `gif-export`. The function renders the frames of
/// [`azimuth_rotation_frame`] through [`crate::animation::write_gif`]: `gif.workers` threads
/// (default: every available thread) build, rasterize, and quantize the frames of one batch to at
/// most 256 colors, and the calling thread writes them in frame order before the next batch
/// starts. The file is byte-identical for every thread count; `WorkerCount::ONE` renders and
/// writes one frame at a time.
///
/// Inputs: `scene`, `camera`, `rotation`, and `options` as for [`azimuth_rotation_frame`]; `gif`,
/// the GIF options, or `None` for [`crate::animation::GifOptions::default`]; and `path`, the file
/// to write, whose parent folder must exist. The function writes exactly to `path`: it does not
/// change the suffix, as [`SvgPlot::write`] does not.
/// Output: the [`crate::animation::GifSummary`] of the published file, with
/// `rotation.frame_count()` frames.
///
/// Timing: the playback rate is `rotation.frames_per_second`. Every frame has the delay
/// `gif.frame_delay_milliseconds`, or else `round(1000 / frames_per_second)` milliseconds with ties
/// to even, stored as `floor(delay / 10)` hundredths of a second: 30 frames per second give 3
/// hundredths and 60 give 1. This is the DesignOptPy rule, where `gif_options["duration"]`
/// replaces the rate-based delay. Loop: `gif.loop_count` 0 (default) repeats forever, as
/// DesignOptPy `gif_options["loop"]` 0 does; `n > 0` repeats `n` times after the first play.
///
/// Memory: the writer holds at most one batch of 4 quantized frames per thread (one byte per
/// pixel) and one frame in work per thread, and each frame call keeps nothing, so memory does not
/// grow with the frame count and the frame count has no limit. With one thread, it holds one
/// raster frame. A long turn takes a long time and makes a large file.
///
/// Errors (`InvalidInput`), before any file work, in this order: the errors of
/// [`AzimuthRotationOptions::validate`]; the errors of [`PlotOptions::validate`]; the errors of
/// [`crate::animation::GifOptions::validate`]; a resolved delay above 655350 milliseconds, the
/// 16-bit GIF field ("GIF delay must be positive, finite, and at most 655350 milliseconds", the
/// DesignOptPy message), which a rate below about 0.0015 frames per second gives; and a missing
/// parent folder. Then the frame errors of [`azimuth_rotation_frame`] and the raster, size, and
/// file errors of the GIF writer. A failed export keeps the previous file at `path` and removes
/// its temporary file.
///
/// ```no_run
/// use designopt_plotting::animation::GifOptions;
/// use designopt_plotting::{
///     AzimuthRotationOptions, Camera3d, Line3d, LinePattern, PlotOptions, Scene3d,
///     azimuth_rotation_gif,
/// };
///
/// let scene = Scene3d {
///     lines: vec![Line3d {
///         points: [[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]],
///         color: designopt_plotting::style::BLUE,
///         width: 1.8,
///         pattern: LinePattern::Solid,
///     }],
///     ..Scene3d::default()
/// };
/// let rotation = AzimuthRotationOptions { duration: 2.0, frames_per_second: 12.0, ..Default::default() };
/// let gif = GifOptions { scale: 0.5, ..GifOptions::default() };
/// let summary = azimuth_rotation_gif(
///     &scene,
///     &Camera3d::default(),
///     &rotation,
///     &PlotOptions::default(),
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
    options: &PlotOptions,
    gif: Option<&crate::animation::GifOptions>,
    path: impl AsRef<std::path::Path>,
) -> Result<crate::animation::GifSummary> {
    // The writer checks the GIF options and the resolved delay before it opens its temporary file;
    // these two checks would otherwise run only in the first frame, after that file exists.
    let frame_count = rotation.frame_count()?;
    options.validate()?;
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
        |frame| Ok(azimuth_rotation_frame(scene, camera, rotation, options, frame)?.plot),
    )
}

/// Widest camera-note text of an azimuth in [0, 360): three significant digits and a three-digit
/// exponent, such as 1.11×10⁻¹⁰⁰. Every other azimuth text of [`crate::frame::number`] is shorter.
const WIDEST_AZIMUTH: f64 = 1.11e-100;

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
    /// Count note that replaces the note of the scene primitives. When back faces are culled, the
    /// renderer appends "; hidden back faces not drawn: N" to it. Default: none, which keeps the
    /// note of the scene primitives.
    pub(crate) count_note: Option<String>,
    /// Font size of the scene labels in pixels, finite within (0,64]. The label overlap test
    /// uses it. Default: `None`, which is [`PlotOptions::text_font_size`], the size of annotation
    /// chips (12 pixels by default).
    pub(crate) label_font_size: Option<f64>,
    /// Text color of the scene labels. A light color is drawn with its channels scaled by 0.6.
    /// Default: [`crate::style::NEUTRAL_COLOR`].
    pub(crate) label_color: [u8; 3],
    /// Draw a white chip (rounded box, opacity 0.92) behind each label. Without the chip, the
    /// text has no box and no halo. Default: true.
    pub(crate) label_chip: bool,
    /// Draw one frame of an azimuth turn: the fixed window `[-R, R]` of [`azimuth_rotation_frame`]
    /// replaces the fitted extent of the view, and the camera note wraps as if its azimuth had its
    /// widest text, so every frame of the turn has one size. Default: false.
    pub(crate) turn_frame: bool,
    /// Support triangles at supported nodes, drawn in screen space with
    /// [`crate::frame::support_svg`] (apex at the node). They are depth-sorted with the scene
    /// points: like a point marker, a support at a segment end sorts just after the nearest
    /// segment it joins, and it is drawn before a point marker at the same node, so the marker
    /// stays on top. The box covers their positions. Default: none, which draws nothing.
    pub(crate) supports: Vec<SceneSupport>,
    /// Draw the bounding-box axes with their ticks and axis names. False leaves them out, for
    /// figures that hide their axes; the camera note stays. Default: true.
    pub(crate) box_axes: bool,
    /// Text style of each scene label, in the order of `Scene3d::labels`, so labels of several
    /// sources (such as the member numbers of several trusses) keep their own styles. A label
    /// without an entry uses `label_font_size`, `label_color`, and `label_chip`. The overlap test
    /// of two labels uses the mean of their font sizes as the box height, which is the shared
    /// size when both sizes are equal. Default: empty, so every label uses the shared style.
    pub(crate) label_styles: Vec<SceneLabelStyle>,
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
}

/// One support triangle of a scene, for [`SceneRenderExtras::supports`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SceneSupport {
    /// Finite node position. A nonfinite position draws nothing.
    pub(crate) position: [f64; 3],
    /// True for a pinned support (filled triangle), false for a roller support (open triangle).
    pub(crate) filled: bool,
}

impl Default for SceneRenderExtras {
    /// Add no legend, color key, note, or supports, draw every label as neutral grey text of the
    /// general text size on a white chip, draw the box axes, and fit the window to the view.
    fn default() -> Self {
        Self {
            legend: Vec::new(),
            colorbar: None,
            extra_note: String::new(),
            count_note: None,
            label_font_size: None,
            label_color: crate::style::NEUTRAL_COLOR,
            label_chip: true,
            turn_frame: false,
            supports: Vec::new(),
            box_axes: true,
            label_styles: Vec::new(),
        }
    }
}

/// Draw a scene with the additions of `extras`: extra legend entries, an optional color key, an
/// optional escaped note that follows the camera note, an optional count note that replaces the
/// note of the scene primitives, the shared and the per-label text styles, the frame rule of an
/// azimuth turn, support triangles, and the switch of the box axes. See [`scene3d_svg`] for the
/// drawing rules, the back-face culling, and the counts.
/// Support triangles do not enter the counts or the primitive limit; the caller counts them.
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
        turn_frame,
        supports,
        box_axes,
        label_styles,
    } = extras;
    // The scene title is the plot title. A figure has one title line, so only one of the two
    // titles may be set.
    if !scene.title.is_empty() && !options.title.is_empty() {
        return Err(invalid(
            "set the plot title in Scene3d::title or in PlotOptions::title, not both",
        ));
    }
    let titled;
    let options = if scene.title.is_empty() {
        options
    } else {
        titled = PlotOptions {
            title: scene.title.clone(),
            ..options.clone()
        };
        &titled
    };
    options.validate()?;
    let label_font_size = label_font_size.unwrap_or(options.text_font_size);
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
        .chain(
            supports
                .iter()
                .filter(|s| finite(&s.position))
                .map(|s| s.position),
        )
        .collect();
    // The box covers the supplied axis limits and the data.
    let axes: [Axis; 3] = std::array::from_fn(|i| {
        extent(
            vertices
                .iter()
                .map(|p| p[i])
                .chain(scene.axis_limits.iter().flat_map(|limits| limits[i])),
        )
    });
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
    let corners: Vec<[f64; 3]> = if vertices.is_empty() && scene.axis_limits.is_none() {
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
    // A turn frame fits the sphere through the box corners instead of this view: in the projected
    // coordinates the box is centered at the origin, so its corners lie at the distance `radius`
    // from the center in every view, and no projected point leaves `[-radius, radius]`.
    let fitted = |coordinate: usize| {
        if turn_frame {
            let radius = axes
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
    let mut x = options
        .x_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| fitted(0));
    let mut y = options
        .y_limits
        .map(|(low, high)| Axis { low, high })
        .unwrap_or_else(|| fitted(1));
    let span = (x.high - x.low).max(y.high - y.low);
    // Room for the tick labels and axis names of the box, in pixels. Labels sit below the box
    // and beside it, so the bottom and the sides get a tick label, an axis name, and 28 pixels of
    // gaps (58 pixels at the default sizes), and the top one axis name (16 pixels). These are
    // text heights: beside the box the text is horizontal and can need more room, which the
    // layout checks after it draws the box (see `fit_box_text` below).
    let side = options.axes_font_size + options.label_font_size + 28.0;
    let top = options.label_font_size;
    if span > 0.0 {
        let available_width =
            options.width as f64 - 80.0 - if colorbar.is_some() { 110.0 } else { 0.0 };
        let available_height = (options.height as f64 - 160.0).max(100.0);
        let per_pixel = ((x.high - x.low) / (available_width - 2.0 * side).max(80.0))
            .max((y.high - y.low) / (available_height - (side + top)).max(60.0));
        let (room, top_room) = (side * per_pixel, top * per_pixel);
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
    let camera_note = |azimuth: f64| {
        let view = if camera.elevation.abs() == 90.0 {
            "plan view along the z axis".to_string()
        } else {
            format!(
                "orthographic view, azimuth {}°, elevation {}°",
                crate::frame::number(azimuth),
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
        // An extra note that starts with a line break begins a new line instead of a "; " part.
        if !extra_note.is_empty() {
            if !extra_note.starts_with('\n') {
                note.push_str("; ");
            }
            note.push_str(&extra_note);
        }
        note
    };
    let note = camera_note(camera.azimuth);
    let note_wrap_text = turn_frame.then(|| camera_note(WIDEST_AZIMUTH));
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
        note_wrap_text,
        pad: false,
        colorbar_max_height: Some(320.0),
        left_margin: Some(SCENE_MARGIN),
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    // The box axes lie under the data, outside the clipped data group, so labels stay whole.
    if box_axes {
        // `names` is the form of the axis names (see `NameForm`).
        let box_axes_on = |canvas: &Canvas, names: NameForm| {
            draw_box_axes(
                canvas.text,
                &axes,
                camera,
                names,
                &|p: [f64; 3]| {
                    let q = project(p);
                    canvas.point(q[0], q[1])
                },
                &|p: [f64; 3]| project(p)[2],
            )
        };
        let mut names = NameForm::OneLine;
        let mut drawn = box_axes_on(&canvas, names);
        // Beside the box, the tick labels and axis names are horizontal text, so the room that
        // they need there is their width. The first layout takes its room from text heights, so
        // a long axis name can pass the figure edge. `fit_box_text` checks the drawn text and
        // returns the ranges of a new layout and the form of its names when the text does not
        // fit; a view whose text fits keeps its layout. The text of each new layout is measured
        // and checked again at its final scale, with the edges that it draws; after three new
        // layouts the last one stays. Explicit limits and the shared scale of a turn frame keep
        // the first layout.
        if !turn_frame && options.x_limits.is_none() && options.y_limits.is_none() {
            let key = decor.colorbar.is_some();
            // The data height of the first layout. A new layout keeps it, so the data area and
            // the color key keep the size that they have without the new layout.
            let first_height = canvas.height;
            let fit_box_text = |canvas: &Canvas, drawn: &BoxText| {
                // The widest data area: the canvas centers a narrower one between its margins.
                let widest = canvas.width + 2.0 * (canvas.left - SCENE_MARGIN);
                let right_margin = options.width as f64 - SCENE_MARGIN - widest;
                // The text fits when it keeps `TEXT_EDGE` pixels inside the left and right
                // figure edges, stays inside the data area on the side of a color key, lies
                // between the top and the bottom of the figure, and no axis name crosses a tick
                // label or another axis name. The 1e-6-pixel tolerance absorbs the rounding of a
                // new layout that puts the text exactly at a limit.
                let right_limit = if key {
                    canvas.left + canvas.width
                } else {
                    options.width as f64 - TEXT_EDGE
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
                        &axes,
                        camera,
                        names,
                        &|p: [f64; 3]| {
                            let q = project(p);
                            (q[0] * scale, -q[1] * scale)
                        },
                        &|p: [f64; 3]| project(p)[2],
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
                canvas = Canvas::new(options, x, y, &decor)?;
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
            draw.push((depth, Primitive::Support(q, support.filled)));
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
    // Back-face culling (see `scene3d_svg`): a face of a closed surface whose outward normal
    // points away from the viewer is covered by a nearer front face of the same surface, so it is
    // counted but not written. The depth of a group still uses all its faces.
    let mut hidden_back_faces = 0usize;
    for ((color, opacity), members) in surfaces {
        let nearest = members
            .iter()
            .flat_map(|&i| projected[i].expect("finite member").map(|v| v[2]))
            .fold(f64::NEG_INFINITY, f64::max);
        let mut faces: Vec<SurfaceFace> = Vec::with_capacity(members.len());
        for &i in &members {
            let q = projected[i].expect("finite member");
            let closed = scene.triangles[i].closed_surface;
            if closed && toward_viewer(&q) < 0.0 {
                hidden_back_faces += 1;
            } else {
                faces.push((q, facing[i], closed));
            }
        }
        faces.sort_by(|a, b| {
            let depth = |q: &[[f64; 3]; 3]| q[0][2] + q[1][2] + q[2][2];
            depth(&a.0).total_cmp(&depth(&b.0))
        });
        if !faces.is_empty() {
            draw.push((
                nearest,
                Primitive::Surface(faces, color, f64::from_bits(opacity)),
            ));
        }
    }
    let shared_label = SceneLabelStyle {
        font_size: label_font_size,
        color: label_color,
        chip: label_chip,
    };
    for (index, label) in scene.labels.iter().enumerate() {
        if finite(&label.position) {
            let q = project(label.position);
            let style = label_styles.get(index).copied().unwrap_or(shared_label);
            draw.push((q[2], Primitive::Label(q, label, style)));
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
            Primitive::Support(p, filled) => {
                let (px, py) = canvas.point(p[0], p[1]);
                crate::frame::support_svg(&mut canvas.svg, px, py, *filled);
            }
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
                // seams and overlapping faces of the same surface do not darken each other. The
                // group carries the shared style; `currentColor` takes the `color` of each face.
                // Faces of closed surfaces take the wider seam, because their back faces are
                // culled; when the group mixes both kinds, those faces state their own width.
                let group_seam = if faces.iter().all(|face| face.2) {
                    CULLED_SEAM_WIDTH
                } else {
                    SEAM_WIDTH
                };
                write!(
                    canvas.svg,
                    "<g opacity=\"{opacity:.3}\" fill=\"currentColor\" stroke=\"currentColor\" stroke-width=\"{group_seam}\" stroke-linejoin=\"round\">"
                )
                .unwrap();
                for (p, facing, closed) in faces {
                    let d = face_path(&canvas, p);
                    let seam = if *closed {
                        CULLED_SEAM_WIDTH
                    } else {
                        SEAM_WIDTH
                    };
                    let width = if seam == group_seam {
                        String::new()
                    } else {
                        format!(" stroke-width=\"{seam}\"")
                    };
                    write!(
                        canvas.svg,
                        "<path color=\"{}\" d=\"{d}\"{width}/>",
                        shade(*color, *facing)
                    )
                    .unwrap();
                }
                canvas.svg.push_str("</g>");
            }
            Primitive::Label(p, label, style) => {
                let (mut px, mut py) = canvas.point(p[0], p[1]);
                let size = style.font_size;
                let half = crate::frame::text_width(&escape(&label.text), size) / 2.0 + 4.0;
                // A label at a point marker moves beside it, so it does not cover it: to the
                // diagonal place (upper right, upper left, lower right, lower left) that the
                // fewest segment samples cross, one label size above or below the marker.
                if scene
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
                if style.chip {
                    crate::diagnostic::label_chip(
                        &mut canvas.svg,
                        px,
                        py,
                        &escape(&label.text),
                        style.color,
                        size,
                    );
                } else {
                    crate::diagnostic::centered_label(
                        &mut canvas.svg,
                        px,
                        py,
                        &escape(&label.text),
                        style.color,
                        size,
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
            "</g><text x=\"{:.1}\" y=\"{:.1}\" font-size=\"{}\" text-anchor=\"end\" fill=\"{}\">labels left out because they overlap: {hidden}</text><g>",
            options.width as f64 - 8.0,
            canvas.figure_height - 7.0,
            options.text_font_size,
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
    // Culled back faces are counted as drawn surface triangles; the note adds how many of them
    // the file leaves out.
    let note = match count_note {
        Some(note) if hidden_back_faces > 0 => {
            format!("{note}; hidden back faces not drawn: {hidden_back_faces}")
        }
        Some(note) => note,
        None => {
            let triangles = projected.iter().flatten().count();
            let kinds = [
                (
                    scene.points.iter().filter(|p| finite(&p.position)).count(),
                    "points".to_string(),
                ),
                (
                    scene
                        .lines
                        .iter()
                        .filter(|l| l.points.iter().all(finite))
                        .count(),
                    "segments".to_string(),
                ),
                (
                    triangles,
                    if hidden_back_faces > 0 {
                        format!(
                            "surface triangles ({hidden_back_faces} hidden back faces not drawn)"
                        )
                    } else {
                        "surface triangles".to_string()
                    },
                ),
                (
                    scene.labels.iter().filter(|l| finite(&l.position)).count() - hidden,
                    "labels".to_string(),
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
        }
    };
    let mut plot = canvas.finish_with_note(&note, finite_count - hidden, count - finite_count);
    plot.hidden_back_faces = hidden_back_faces;
    Ok(plot)
}

/// The identity of a translucent surface: its color and the bits of its opacity.
type SurfaceKey = ([u8; 3], u64);

/// One box edge: the corner index of its low end and the screen points of both ends.
type BoxEdge = (usize, (f64, f64), (f64, f64));

/// Margin of a scene view between the left figure edge and its widest data area, in pixels.
/// Without a color key, the canvas keeps the same margin on the right.
const SCENE_MARGIN: f64 = 24.0;

/// Least distance between the figure edge and the box tick labels and axis names of a scene
/// view, in pixels. The count note also starts 8 pixels from the left figure edge.
const TEXT_EDGE: f64 = 8.0;

/// Distance between the two lines of an axis name that a scene view breaks at its last space, in
/// label font sizes (19.2 pixels at the default 16-pixel label size).
const NAME_LINE_STEP: f64 = 1.2;

/// The form in which [`draw_box_axes`] writes the axis names of a scene box. A view whose text
/// does not fit beside the box tries the forms in this order; each needs less width than the one
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NameForm {
    /// Each name on one horizontal line (the first layout).
    OneLine,
    /// Each name that contains a space on two horizontal lines, broken at the space that keeps
    /// the wider line narrowest (see [`two_line_name`]); the second line sits
    /// [`NAME_LINE_STEP`] label sizes below the first, and a power-of-ten factor ends it. Other
    /// names keep one line.
    TwoLines,
    /// As `TwoLines`, but the name of an axis that runs mostly vertically on the screen turns to
    /// read upward along its edge, on one line, as the label of a vertical 2D axis does. Its
    /// width on the screen is then one label size instead of its length.
    TwoLinesTurned,
}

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
/// for an axis that runs mostly vertically; of edges that tie within 1e-6 pixel, the one nearest
/// the viewer. Tick labels sit outside the box, along the direction from the box center to that
/// edge. With `normalize_axes`, the ticks keep the original units, so they show the unequal
/// scales. Each axis name sits beyond its tick labels in the form `names`; a name whose text box
/// (see [`text_box`]) would cross a tick label of any axis or a name placed before moves outward
/// in 2-pixel steps, at most 200 pixels, until it keeps 4 pixels clear of them.
///
/// Inputs: the text sizes and interpreter `sizes` (tick numbers take `sizes.axes`, the root group
/// size, and axis names `sizes.label`); the box `axes`; the `camera` (axis names and
/// `normalize_axes`); `names`, the form of the axis names (see [`NameForm`]); `screen`, the map
/// from a point of the original coordinates to its screen position in pixels; and `depth`, its
/// distance toward the viewer (larger is nearer), which breaks ties between edges. The layout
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
    screen: &dyn Fn([f64; 3]) -> (f64, f64),
    depth: &dyn Fn([f64; 3]) -> f64,
) -> BoxText {
    if axes.iter().all(|a| a.low == a.high) {
        return BoxText {
            svg: String::new(),
            bounds: None,
            crossing: false,
        };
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
        horizontal: bool,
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
        // An edge at 45 degrees on the screen counts as horizontal. The 1e-6-pixel tolerance
        // keeps that rule when rounding makes one side of an exact 45-degree edge longer.
        let horizontal = dx.abs() >= dy.abs() - 1e-6;
        let midpoint = |e: &BoxEdge| ((e.1.0 + e.2.0) / 2.0, (e.1.1 + e.2.1) / 2.0);
        // Lowest edge on the screen (largest screen y), or leftmost edge (smallest screen x).
        // Edges within 1e-6 pixel of the extreme tie: edges that lie on one screen line, such
        // as two edges of a face seen edge-on, differ only by rounding, in either direction. Of
        // tied edges, the one nearest the viewer wins, the edge that a slightly higher camera
        // (or a slightly turned one) would show lowest or leftmost. In a side view (elevation 0)
        // the lowest edges of both floor axes then meet at the front corner and point to
        // opposite sides, so their names do not sit on each other.
        let place = |e: &BoxEdge| {
            let m = midpoint(e);
            if horizontal { m.1 } else { -m.0 }
        };
        let near = |e: &&BoxEdge| depth(corner(e.0)) + depth(corner(e.0 | 1 << i));
        let extreme = edges.iter().map(place).fold(f64::NEG_INFINITY, f64::max);
        let edge = *edges
            .iter()
            .filter(|e| place(e) >= extreme - 1e-6)
            .max_by(|e, f| near(e).total_cmp(&near(f)))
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
            horizontal,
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
        (a.center - b.center).abs() < a.half + b.half + 6.0 && (a.y - b.y).abs() < sizes.axes + 2.0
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
                let half = text_width(label, sizes.axes) / 2.0 + 2.0;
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
    // Left end of the drawn tick labels of each axis, for a turned name.
    let mut leftmost = [f64::INFINITY; 3];
    // The screen boxes of the written tick labels and of each line of each axis name (see
    // `text_box`), for the extent of the text and the crossing test.
    let mut tick_boxes: Vec<[f64; 4]> = Vec::new();
    let mut name_boxes: Vec<(usize, [f64; 4])> = Vec::new();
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
        let width = text_width(&label.text, sizes.axes);
        widest[label.axis] = widest[label.axis].max(width);
        leftmost[label.axis] = leftmost[label.axis].min(label.center - label.half);
        tick_boxes.push(text_box(label.x, label.y, width, sizes.axes, anchor));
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
        // The axis name sits beyond the tick labels: further out for labels beside the edge.
        let beside = 14.0 + sizes.axes + widest[i] * ox.abs();
        let reach = if anchor == "middle" {
            14.0 + sizes.axes + 4.0
        } else {
            beside
        };
        let turned = names == NameForm::TwoLinesTurned && !chosen.horizontal;
        // The lines of the name, the anchor point of its first line, and its outward direction.
        let (lines, x, y, direction) = if turned {
            // A turned name reads upward along its edge, as the label of a vertical 2D axis: it
            // is centered on the height of its edge, and its right side (the descenders, a
            // quarter of the label size below the baseline) keeps 6 pixels left of its edge and
            // of the tick labels of its axis. It moves to the left.
            let right = leftmost[i].min(chosen.edge.1.0).min(chosen.edge.2.0) - 6.0;
            let name = format!("{}{factor}", sizes.markup(label));
            (
                vec![name],
                right - 0.25 * sizes.label,
                chosen.middle.1,
                (-1.0, 0.0),
            )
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
        let (p, q) = (chosen.edge.1, chosen.edge.2);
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

/// Seam stroke of a face of a closed surface whose back faces are culled, in pixels. The back
/// faces no longer fill the seams, so the stroke reaches 0.4 pixel past each edge instead of 0.2.
/// Of the tested widths 0.6, 0.8, 1.0, and 1.2 pixels, 0.8 changed the fewest pixels against the
/// drawing with back faces.
const CULLED_SEAM_WIDTH: f64 = 0.8;

/// One translucent face of a surface group: projected vertices, facing (see [`smooth_facing`]),
/// and whether it belongs to a closed surface whose back faces are culled.
type SurfaceFace = ([[f64; 3]; 3], f64, bool);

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

/// Borrow drawing styles while retaining projected finite coordinates for painter sorting.
enum Primitive<'a> {
    Point([f64; 3], &'a Point3d),
    Line([[f64; 3]; 2], &'a Line3d),
    /// An opaque face: projected vertices, color, and facing (see [`smooth_facing`]).
    Triangle([[f64; 3]; 3], [u8; 3], f64),
    /// The written translucent faces of one color and opacity, sorted far to near, drawn as one
    /// group (culled back faces are left out). Its depth is that of its nearest point, so a nested
    /// inner surface is drawn before the outer surface that encloses it.
    Surface(Vec<SurfaceFace>, [u8; 3], f64),
    /// A label at its projected position, with its resolved text style.
    Label([f64; 3], &'a Label3d, SceneLabelStyle),
    /// A support triangle in screen space: the projected node and whether it is filled (pinned).
    Support([f64; 3], bool),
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
