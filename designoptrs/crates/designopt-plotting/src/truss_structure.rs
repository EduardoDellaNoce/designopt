//! Truss structure figure: initial, optimized, and sampled trusses with a support wall, load
//! arrows, support triangles, and a legend, from supplied geometry and displacements.
//!
//! Behavior: [`truss_structure_svg`] fills the movable node coordinates of each design into the
//! base geometry, draws every truss with its magnified deformed copy, and adds the illustrative
//! support wall, the support triangles, and the load arrows at one reference geometry. Two-column
//! nodes give a figure on Cartesian axes with one screen scale; three-column nodes give a 3D scene.
//!
//! Theory: a movable-node design fills the NaN coordinates of the base geometry in row-major order
//! (node rows first, then coordinate columns), the rule of `designopt_truss::movable_node_positions`
//! and DesignOptPy `movable_node_positions`. A deformed copy shows `geometry + s * displacement`
//! with the deformation scale `s` of its truss; this display magnification makes small
//! displacements visible and does not change the solved response. One common scale gives the
//! largest load arrow a fixed length, so the arrows keep the ratios of the loads. The figure solves
//! nothing: displacements are inputs. DesignOptPy `plot_truss_structure` draws the same figure on
//! Matplotlib axes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::diagnostic::{LABEL_FONT_SIZE, centered_label, label_chip};
use crate::frame::{
    Handle, LegendEntry, Shape, line_color, marker_svg, number, require_linear_scales, support_svg,
};
use crate::scene::{SceneLabelStyle, SceneRenderExtras, SceneSupport, render_scene};
use crate::style::{BLUE, ITEM_COLORS, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::truss_diagnostic::dash_attribute;
use crate::{
    Axis, Camera3d, Canvas, Decor, Label3d, Line3d, LinePattern, PlotOptions, Point3d, Result,
    Scene3d, SvgPlot, Triangle3d, TrussLineStyle, TrussTextStyle, invalid,
};
use ndarray::{Array2, Array3, ArrayView2, ArrayView3, Axis as ArrayAxis};
use std::fmt::Write;

/// Member count above which the reference layer is solid instead of dashed and node markers are
/// off, so dense trusses stay legible (short dashes of many bars break up into speckle).
const DENSE_MEMBER_COUNT: usize = 60;
/// Width factor of the undeformed reference layer: half the area-scaled widths.
const REFERENCE_WIDTH_FACTOR: f64 = 0.5;
/// Node-marker radius, in pixels, of the displayed (result) layer of a truss.
const RESULT_MARKER_RADIUS: f64 = 2.8;
/// Node-marker radius, in pixels, of the undeformed reference layer.
const REFERENCE_MARKER_RADIUS: f64 = 2.0;
/// Share of the largest coordinate span added on each side of the automatic 2D ranges. The same
/// length in both directions keeps thick bars at the outer nodes clear of the frame.
const FRAME_MARGIN_FRACTION: f64 = 0.03;
/// Default 2D wall margin beyond the covered nodes, as a share of their coordinate range.
const WALL_MARGIN_FRACTION: f64 = 0.1;
/// Default 3D wall margin beyond the covered nodes, as a share of each coordinate range; wider
/// than in 2D, so the wall reads as a plane and not as a patch behind the supports.
const WALL_MARGIN_FRACTION_3D: f64 = 0.5;
/// Width, in pixels, of the 2D wall line.
const WALL_WIDTH: f64 = 11.0;
/// Width, in pixels, of the 2D wall key in the legend.
const WALL_KEY_WIDTH: f64 = 6.0;
/// Opacity of the face of the 3D wall, so the trusses behind it stay visible.
const WALL_FACE_OPACITY: f64 = 0.4;
/// Width, in pixels, of the edges of the 3D wall.
const WALL_EDGE_WIDTH: f64 = 1.4;
/// Default length of the largest load arrow in 2D, as a share of the largest coordinate span.
const LOAD_LENGTH_FRACTION: f64 = 0.08;
/// Default length of the largest load arrow in 3D, as a share of the largest coordinate span:
/// twice the 2D length, because a node marker can cover a short arrowhead in a 3D view.
const LOAD_LENGTH_FRACTION_3D: f64 = 0.16;
/// Angle, in degrees, under which a pushing load arrow counts as lying along a bar of its node.
const LOAD_BAR_ANGLE: f64 = 15.0;
/// Share of its length by which a 3D load arrow stops short of its node, so the node marker does
/// not cover the arrowhead.
const LOAD_TIP_GAP_3D: f64 = 0.1;
/// Length of the two 3D arrowhead segments, as a share of the drawn arrow vector.
const ARROW_HEAD_RATIO_3D: f64 = 0.25;
/// Angle, in degrees, between a 3D arrowhead segment and the arrow shaft.
const ARROW_HEAD_ANGLE_3D: f64 = 15.0;
/// Shaft width, in pixels, of a load arrow (2D and 3D).
const LOAD_WIDTH: f64 = 1.7;
/// Length, in pixels, of the filled head of a 2D load arrow.
const LOAD_HEAD_LENGTH: f64 = 7.0;
/// Width, in pixels, of the filled head of a 2D load arrow.
const LOAD_HEAD_WIDTH: f64 = 6.0;
/// Gap, in pixels, between a 2D load arrow and the center of its node, so the arrow stops at the
/// edge of the node marker.
const LOAD_NODE_GAP: f64 = 3.0;

/// Borrowed truss structure, loads, supports, and designs of a structure figure.
///
/// The field names are the DesignOptPy names of `TrussApplicationDefinition` and of the keywords of
/// `plot_truss_structure`. Build it with [`TrussStructureData::new`] and the struct update syntax.
#[derive(Clone, Copy, Debug)]
pub struct TrussStructureData<'a> {
    /// Base node rows with two or three columns, at least one row. NaN marks a movable coordinate
    /// that a design fills; every other entry is finite.
    pub node_positions: ArrayView2<'a, f64>,
    /// Zero-based distinct endpoint indices of each member, at least one member.
    pub connectivity: &'a [[usize; 2]],
    /// Optional finite applied loads, one row per node and one column per coordinate. Nodes with
    /// a nonzero row get a load arrow when `TrussStructureOptions::show_loads` is set.
    pub node_forces: Option<ArrayView2<'a, f64>>,
    /// Optional prescribed displacements with the shape of `node_positions`: a finite entry marks a
    /// prescribed (supported) coordinate, NaN a free one. Infinity is an input error. A node with
    /// any prescribed coordinate is supported: pinned when all are prescribed, else a roller.
    pub prescribed_displacements: Option<ArrayView2<'a, f64>>,
    /// Optional positive finite cross-section areas, one per member. They set the line widths of
    /// every truss. `None` draws equal widths.
    pub cross_section_areas: Option<&'a [f64]>,
    /// Optional design of the initial truss: one finite value per NaN coordinate of
    /// `node_positions`, in row-major order. Without it, a base without NaN is the initial truss.
    pub initial_design: Option<&'a [f64]>,
    /// Optional finite displacements of the drawn initial truss, with the shape of
    /// `node_positions`. They are an input error when no initial truss is drawn.
    pub initial_displacements: Option<ArrayView2<'a, f64>>,
    /// Optional design of the optimized truss, as `initial_design`. The optimized truss is drawn
    /// only with this design.
    pub optimized_design: Option<&'a [f64]>,
    /// Optional finite displacements of the optimized truss, as `initial_displacements`.
    pub optimized_displacements: Option<ArrayView2<'a, f64>>,
    /// Optional designs of the sampled trusses: one design per row, one column per NaN coordinate.
    /// Zero rows draw no sampled truss.
    pub sample_designs: Option<ArrayView2<'a, f64>>,
    /// Optional finite displacements of the sampled trusses, shape `(n_samples, n_nodes,
    /// n_dimensions)`. A flattened row `[ux1, uy1, ux2, ...]` is one sample of shape
    /// `(n_nodes, n_dimensions)`. They are an input error without drawn sampled trusses.
    pub sample_displacements: Option<ArrayView3<'a, f64>>,
}

impl<'a> TrussStructureData<'a> {
    /// Return the base structure with every optional field `None`, so callers write
    /// `TrussStructureData { optimized_design: Some(&design), ..TrussStructureData::new(nodes.view(), &members) }`.
    ///
    /// Inputs: the base node rows (NaN at the movable coordinates) and the zero-based member
    /// endpoints. Output: the borrowed data; [`truss_structure_svg`] validates it.
    pub fn new(node_positions: ArrayView2<'a, f64>, connectivity: &'a [[usize; 2]]) -> Self {
        Self {
            node_positions,
            connectivity,
            node_forces: None,
            prescribed_displacements: None,
            cross_section_areas: None,
            initial_design: None,
            initial_displacements: None,
            optimized_design: None,
            optimized_displacements: None,
            sample_designs: None,
            sample_displacements: None,
        }
    }
}

/// Drawing choices of one truss (initial, optimized, or sampled) of the structure figure.
///
/// The fields have the names and the meaning of the DesignOptPy `TrussDeformationOptions` keys.
/// `Default` holds the defaults of the structure figure (deformation scale 25, largest width
/// 4.2 pixels), not the defaults of [`crate::TrussPlotOptions`].
///
/// Layers: without displacements, a truss is one displayed layer (`BLUE`, area-scaled widths,
/// solid). With displacements, the undeformed layer becomes the reference (`PHASE_COLOR`, half the
/// area-scaled widths, dashed for at most 60 members and solid for more), and the deformed layer
/// is the displayed result (`BLUE`, area-scaled widths, solid). For each [`TrussLineStyle`] field,
/// the layer option (`undeformed_options` or `deformed_options`) wins over `truss_options`, which
/// wins over the layer default, as in [`crate::truss_diagnostic_svg`].
#[derive(Clone, Debug, PartialEq)]
pub struct TrussDeformationOptions {
    /// Finite displacement magnification. Default 25: truss displacements are often a small
    /// fraction of the bar lengths, and 25 makes them visible without hiding the undeformed shape.
    /// Used only with displacements.
    pub deformation_scale: f64,
    /// Width in pixels of the smallest area, within `(0, maximum_linewidth]`. `None` (default)
    /// maps area zero to width zero and the largest area to `maximum_linewidth`. Used only with
    /// unequal `cross_section_areas`: equal areas use `maximum_linewidth`.
    pub minimum_linewidth: Option<f64>,
    /// Width in pixels of the largest area, within `(0, 32]`. Default 4.2 (3 points at the
    /// 1.4-pixel-per-point scale of the default figure).
    pub maximum_linewidth: f64,
    /// Line style shared by both layers. Default: every field `None`.
    pub truss_options: TrussLineStyle,
    /// Line style of the undeformed layer, over `truss_options`. Default: every field `None`.
    pub undeformed_options: TrussLineStyle,
    /// Line style of the deformed layer, over `truss_options`. Default: every field `None`. Used
    /// and checked only with displacements.
    pub deformed_options: TrussLineStyle,
    /// Write the one-based member numbers at the midpoints of the displayed geometry (the deformed
    /// geometry with displacements). Default false.
    pub show_bar_numbers: bool,
    /// Text style of the member numbers of this truss, in 2D and in 3D. Default:
    /// `TrussTextStyle::default()`. Used and checked only with `show_bar_numbers`.
    pub bar_number_options: TrussTextStyle,
    /// Draw node markers in the layer color: radius 2.8 pixels on the displayed layer and 2.0
    /// pixels on the reference. Default true. Markers are drawn only for at most 60 members.
    pub node_markers: bool,
}

impl Default for TrussDeformationOptions {
    /// Use the structure-figure defaults: deformation scale 25, widths from zero area up to
    /// 4.2 pixels, the default layer and member-number styles, no member numbers, node markers.
    fn default() -> Self {
        Self {
            deformation_scale: 25.0,
            minimum_linewidth: None,
            maximum_linewidth: 4.2,
            truss_options: TrussLineStyle::default(),
            undeformed_options: TrussLineStyle::default(),
            deformed_options: TrussLineStyle::default(),
            show_bar_numbers: false,
            bar_number_options: TrussTextStyle::default(),
            node_markers: true,
        }
    }
}

/// Layers, switches, and camera of the structure figure.
///
/// The fields have the names and defaults of the DesignOptPy `plot_truss_structure` keywords.
#[derive(Clone, Debug)]
pub struct TrussStructureOptions {
    /// Options of the initial truss. Default: `TrussDeformationOptions::default()` with
    /// `truss_options.color = Some(PHASE_COLOR)`, so the initial truss is a light grey reference.
    /// Used only when the initial truss is drawn.
    pub initial_options: TrussDeformationOptions,
    /// Options of the optimized truss. Default: `TrussDeformationOptions::default()`. Used only
    /// when the optimized truss is drawn.
    pub optimized_options: TrussDeformationOptions,
    /// Options of every sampled truss. Default: `TrussDeformationOptions::default()`. Used only
    /// when sampled trusses are drawn.
    pub sample_options: TrussDeformationOptions,
    /// Empty (default) or one color per sampled truss. Sample `i` takes `sample_colors[i]`; with
    /// an empty list, every sample takes `sample_options.truss_options.color` when it is set, else
    /// the cycle cyan, yellow, purple (`ITEM_COLORS[1 + i % 3]`). The cycle leaves out blue, the
    /// color of the optimized truss, and contains no red or green, which mean bad and good
    /// designs. The sample color takes the place of `sample_options.truss_options.color` for that
    /// sample only; `sample_options.undeformed_options.color` and `deformed_options.color` still
    /// win over it in their layer.
    pub sample_colors: Vec<[u8; 3]>,
    /// Draw the illustrative support wall in the plane x = `wall_position`. Default true.
    pub show_wall: bool,
    /// Finite x coordinate of the wall plane. Default 0. Checked always; used only with
    /// `show_wall`.
    pub wall_position: f64,
    /// Finite nonnegative wall margin beyond the covered nodes, as a share of their coordinate
    /// range. `None` (default) uses 0.1 in 2D and 0.5 in 3D. Checked always; used only with
    /// `show_wall`.
    pub wall_margin_fraction: Option<f64>,
    /// Draw the nonzero loads of `TrussStructureData::node_forces` as arrows. Default true.
    pub show_loads: bool,
    /// Positive finite length, in coordinate units, of the arrow of the largest load. `None`
    /// (default) uses 0.08 (2D) or 0.16 (3D) times the largest coordinate span of the reference
    /// geometry. Checked always; used only with `show_loads`.
    pub load_length: Option<f64>,
    /// Draw a support triangle at every supported node. Default false.
    pub show_supports: bool,
    /// Keep the axes: in 2D the axis lines, ticks, grid, and labels; in 3D the bounding-box tick
    /// axes. Default false.
    pub show_axes: bool,
    /// Draw a legend of the drawn groups above the data area. Default false.
    pub show_legend: bool,
    /// Camera of a three-column truss. `None` (default) uses `Camera3d::default()`. A camera
    /// with two-column nodes is an input error: a plane truss is drawn on 2D axes, because the
    /// wall, support, and load rules of a plane truss in a 3D view are not defined. This differs
    /// from [`crate::TrussPlotOptions::camera`], which accepts plane trusses.
    pub camera: Option<Camera3d>,
}

impl Default for TrussStructureOptions {
    /// Use the structure-figure defaults: a light grey initial truss, default optimized and sampled
    /// trusses, the sample color cycle, the wall at x = 0, load arrows, no supports, hidden axes,
    /// no legend, and the default camera.
    fn default() -> Self {
        let mut initial_options = TrussDeformationOptions::default();
        initial_options.truss_options.color = Some(PHASE_COLOR);
        Self {
            initial_options,
            optimized_options: TrussDeformationOptions::default(),
            sample_options: TrussDeformationOptions::default(),
            sample_colors: Vec::new(),
            show_wall: true,
            wall_position: 0.0,
            wall_margin_fraction: None,
            show_loads: true,
            load_length: None,
            show_supports: false,
            show_axes: false,
            show_legend: false,
            camera: None,
        }
    }
}

/// Draw the structure figure: initial, optimized, and sampled trusses with wall, loads, supports,
/// and legend.
///
/// The figure shows a truss with movable nodes as a reader of a design study needs it: the initial
/// structure, the optimized structure, how a load deforms them (magnified), where the structure is
/// supported, where the load acts, and how much sampled designs vary. It is the port of DesignOptPy
/// `plot_truss_structure`; `plot_truss_samples` is this figure with only `sample_designs`,
/// `show_wall: false`, and `show_loads: false`, and `plot_truss_wall` is its wall.
///
/// Inputs: `data`, the base structure, loads, supports, areas, designs, and displacements; `style`,
/// the layers, switches, and camera; `options`, the shared figure options. Output: one SVG figure.
///
/// Trusses: sampled trusses, one per row of `sample_designs`; the initial truss, drawn with
/// `initial_design` or, without it, when the base has no NaN (then the base is the initial truss);
/// the optimized truss, drawn only with `optimized_design`. Each design fills the NaN coordinates
/// of the base in row-major order. Each truss gets its reference and deformed layers when its
/// displacements are given (see [`TrussDeformationOptions`]). Line widths follow the areas: equal
/// areas use `maximum_linewidth`; otherwise widths map linearly from area zero at width zero (or
/// from the smallest area at `minimum_linewidth`) to the largest area at `maximum_linewidth`,
/// without a display floor. In 2D every stroke color is drawn through the light-color rule of the
/// native lines (a light color has its channels scaled by 0.8); node marker fills keep the color.
///
/// Reference geometry: the wall, the supports, and the loads sit at the optimized geometry, else
/// the initial geometry, else the first sampled geometry, each undeformed.
///
/// Wall (`show_wall`): an illustration of where the structure is fixed, not a support model. For
/// each axis parallel to the wall (y in 2D; y and z in 3D), the covered nodes (the supported nodes,
/// or all nodes when none is supported) span `[lo, hi]` with range `r = hi - lo`; a zero range uses
/// the largest coordinate span of the reference geometry, or 1 when that is zero too. The wall
/// spans `[lo - f r, hi + f r]` with the margin fraction `f`; `f = 0` adds exactly zero. 2D: an
/// 11-pixel `NEUTRAL_COLOR` line with butt caps, below every truss. 3D: a rectangle of two
/// `PHASE_COLOR` triangles at opacity 0.4 with four 1.4-pixel `NEUTRAL_COLOR` edges.
///
/// Supports (`show_supports`): a triangle with its apex at the node, 7.7 pixels high and 9.2 pixels
/// wide, with a 1.4-pixel `NEUTRAL_COLOR` outline; filled for a pinned node (every coordinate
/// prescribed) and white for a roller node (some coordinates prescribed). In 3D the triangles are
/// depth-sorted with the node markers.
///
/// Loads (`show_loads`): the loads are divided by their largest absolute component and normed
/// with `hypot`, so huge values cannot overflow and a tiny load keeps its arrow. The largest load
/// gets the length `load_length`; the other arrows are proportional, so they keep the load ratios.
/// A pushing arrow runs from `node - v` to the node. When its shaft would lie within 15 degrees of
/// a bar of the node (bars of zero length are left out), the arrow pulls instead and runs from the
/// node to `node + v`, so the bar does not hide it. Both forms show the same force direction. The
/// arrows are `NEUTRAL_COLOR`, because a load is an input of the analysis. 2D: a 1.7-pixel shaft
/// and a filled head 7 pixels long and 6 pixels wide; the arrow stops 3 pixels from the node
/// center. 3D (the Matplotlib `quiver` geometry): the drawn vector is `d = 0.9 v`, a push arrow runs
/// from `node - v` to `node - 0.1 v`, a pull arrow from `node + 0.1 v` to `node + v`, and the head
/// is two segments from the tip to `tip - 0.25 (d cos 15° ± (k × d) sin 15°)` with the unit axis
/// `k = (d_y, -d_x, 0) / hypot(d_x, d_y)`, or `(0, 1, 0)` for a vertical arrow; all 1.7 pixels.
///
/// Figure: 2D (two columns) uses Cartesian axes with one screen scale for every
/// `options.equal_aspect`, as the other truss figures do. The automatic ranges include every drawn
/// coordinate (both layers of each truss, the wall ends, the arrow ends) plus 3 % of the largest
/// coordinate span on each side; explicit `options.x_limits` and `y_limits` replace them. The paint
/// order is: wall; the reference layers of the samples, the initial truss, and the optimized truss;
/// supports; loads; the result layers (with their node markers) of the samples, the initial
/// truss, and the optimized truss; member numbers. So supports and arrows never hide a result
/// bar, and the light reference lines do not cross the arrowheads. 3D (three columns) is a scene
/// with `style.camera`; the scene renderer draws the dashed references first and depth-sorts the
/// rest. Each truss writes its member numbers with its own `bar_number_options`, in 2D and in 3D.
/// `show_axes: false` hides the axes in 2D and the box axes in 3D.
///
/// Legend (`show_legend`), only drawn groups, in this order: "initial truss", "initial truss,
/// deformed, displacement × s", "optimized truss", "optimized truss, deformed, displacement × s",
/// "sampled trusses (n)", "sampled trusses, deformed, displacement × s", "support wall", "pinned
/// support", "roller support", "applied load". `s` is the deformation scale of that truss, written
/// with the number rule of the native figures, and `n` the sample count. The keys copy the
/// effective color, the width of the first member, and the dash of each layer.
///
/// Counts: `plotted` counts the member segments of the displayed layers of all drawn trusses
/// (references, wall, arrows, supports, markers, and labels excluded); `skipped` is 0. The count
/// note reads "trusses shown: k; members per truss: m".
///
/// Errors (`InvalidInput`), all before drawing: invalid `options`; a scale that is not linear
/// ("this plot draws linear axes only: set x_scale and y_scale to linear"); node rows without two
/// or three columns, without a row, or with an infinite entry; a camera with two-column nodes
/// ("camera needs three-column node_positions; two-column trusses use 2D axes"); no member or a
/// member with equal or out-of-range endpoints; loads that are not finite or do not match;
/// prescribed displacements that do not match or are infinite; areas that are not positive and
/// finite with one value per member; a design without one finite value per movable coordinate
/// ("initial_design must supply one finite value per movable node coordinate", and the same for
/// `optimized_design` and `sample_designs`); displacements of a truss that is not drawn
/// ("initial_displacements need a drawn initial truss"), of another shape, or not finite;
/// `sample_colors` that is neither empty nor one color per sample; for a drawn truss, a
/// nonfinite `deformation_scale`, `maximum_linewidth` outside (0,32], `minimum_linewidth` outside
/// (0, `maximum_linewidth`], a used style width outside (0,32] ("truss line width must lie in
/// (0,32]"; `deformed_options` is used only with displacements), or with `show_bar_numbers` a
/// member-number font size outside (0,64] ("truss label font size must lie in (0,64]");
/// nothing to draw ("nothing to draw: supply initial_design, optimized_design, or sample_designs,
/// or a base geometry without movable coordinates"); a nonfinite `wall_position`; a negative or
/// nonfinite `wall_margin_fraction`; a `load_length` that is not positive and finite; more drawn
/// primitives than `options.max_points` ("truss structure exceeds max_points"); deformed
/// coordinates outside the floating-point range ("deformation_scale and node_displacements exceed
/// the display range"); with `show_wall`, a wall extent outside the floating-point range ("the
/// wall extent exceeds the floating-point range"); with `show_loads` and a nonzero load, a default
/// arrow length that is not positive and finite because all nodes coincide ("load_length must be
/// positive and finite; a single node needs one").
///
/// Limits: the wall is an illustration, and the figure runs no structural analysis.
pub fn truss_structure_svg(
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    require_linear_scales(options)?;
    let plan = StructurePlan::new(data, style, options)?;
    if plan.dimension == 2 {
        draw_plane(&plan, data, style, options)
    } else {
        draw_spatial(&plan, data, style, options)
    }
}

/// The kind of a drawn truss; it selects the legend text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrussKind {
    /// A sampled truss.
    Sample,
    /// The initial truss.
    Initial,
    /// The optimized truss.
    Optimized,
}

/// One validated truss of the figure: its geometry, deformed geometry, options, and shared style.
struct DrawnTruss<'s> {
    /// Kind of the truss.
    kind: TrussKind,
    /// Finite node coordinates, one row per node.
    geometry: Array2<f64>,
    /// Finite deformed coordinates `geometry + s * displacement`, or `None` without displacements.
    displaced: Option<Array2<f64>>,
    /// Options of the truss kind.
    options: &'s TrussDeformationOptions,
    /// Shared line style: `options.truss_options`, with the sample color in place of its color for
    /// a sampled truss.
    shared: TrussLineStyle,
}

/// One drawn line layer of a truss, with its effective style.
struct Layer<'g> {
    /// Node coordinates of the layer.
    coordinates: &'g Array2<f64>,
    /// Stroke width of each member, in pixels.
    widths: Vec<f64>,
    /// Stroke color before the light-color rule.
    color: [u8; 3],
    /// Stroke pattern.
    pattern: LinePattern,
    /// Node-marker radius in pixels, or `None` without markers.
    marker_radius: Option<f64>,
}

/// The validated content of a figure, shared by the 2D and the 3D drawing.
struct StructurePlan<'s> {
    /// Number of coordinate columns, two or three.
    dimension: usize,
    /// Drawn trusses in draw order: samples, initial, optimized.
    trusses: Vec<DrawnTruss<'s>>,
    /// Supported node indices with their kind (true for pinned) when supports are drawn.
    supports: Vec<(usize, bool)>,
    /// Extent of the wall along each wall-parallel axis when the wall is drawn.
    wall: Option<Vec<[f64; 2]>>,
    /// Load arrows before the drawing adjustments when loads are drawn; it can be empty.
    arrows: LoadArrows,
    /// Node indices that are an endpoint of a member; they carry node markers.
    marked_nodes: Vec<usize>,
}

impl<'s> StructurePlan<'s> {
    /// Validate every input in the documented order and build the drawn content.
    ///
    /// Inputs: the figure inputs of [`truss_structure_svg`]. Output: the plan, or the first input
    /// error. No drawing happens here.
    fn new(
        data: &TrussStructureData<'_>,
        style: &'s TrussStructureOptions,
        options: &PlotOptions,
    ) -> Result<Self> {
        let base = data.node_positions;
        let (nodes, dimension) = base.dim();
        if nodes == 0 || !(2..=3).contains(&dimension) || base.iter().any(|v| v.is_infinite()) {
            return Err(invalid(
                "node_positions must hold at least one row of two or three finite or NaN coordinates",
            ));
        }
        if style.camera.is_some() && dimension != 3 {
            return Err(invalid(
                "camera needs three-column node_positions; two-column trusses use 2D axes",
            ));
        }
        let members = data.connectivity.len();
        if members == 0
            || data
                .connectivity
                .iter()
                .any(|&[a, b]| a == b || a >= nodes || b >= nodes)
        {
            return Err(invalid(
                "connectivity must hold at least one member with distinct in-range endpoints",
            ));
        }
        if data
            .node_forces
            .is_some_and(|f| f.dim() != base.dim() || f.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(
                "node_forces must be finite and match node_positions",
            ));
        }
        if data
            .prescribed_displacements
            .is_some_and(|p| p.dim() != base.dim() || p.iter().any(|v| v.is_infinite()))
        {
            return Err(invalid(
                "prescribed_displacements must match node_positions with finite or NaN values",
            ));
        }
        if data
            .cross_section_areas
            .is_some_and(|a| a.len() != members || a.iter().any(|v| !v.is_finite() || *v <= 0.0))
        {
            return Err(invalid(
                "cross_section_areas must hold one positive finite value per member",
            ));
        }
        let movable = base.iter().filter(|v| v.is_nan()).count();
        let design_check = |design: Option<&[f64]>, name: &str| -> Result<()> {
            if design.is_some_and(|d| d.len() != movable || d.iter().any(|v| !v.is_finite())) {
                return Err(invalid(&format!(
                    "{name} must supply one finite value per movable node coordinate"
                )));
            }
            Ok(())
        };
        design_check(data.initial_design, "initial_design")?;
        design_check(data.optimized_design, "optimized_design")?;
        if data
            .sample_designs
            .is_some_and(|d| d.ncols() != movable || d.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(
                "sample_designs must supply one finite value per movable node coordinate",
            ));
        }
        // Without an initial design, a base without movable coordinates is the initial truss.
        let initial_drawn = data.initial_design.is_some() || movable == 0;
        let optimized_drawn = data.optimized_design.is_some();
        let samples = data.sample_designs.map_or(0, |d| d.nrows());
        let displacement_check = |values: Option<ArrayView2<'_, f64>>,
                                  drawn: bool,
                                  name: &str,
                                  truss: &str|
         -> Result<()> {
            let Some(values) = values else {
                return Ok(());
            };
            if !drawn {
                return Err(invalid(&format!("{name} need a drawn {truss}")));
            }
            if values.dim() != base.dim() {
                return Err(invalid(&format!(
                    "{name} must have shape (n_nodes, n_dimensions)"
                )));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid(&format!("{name} must contain only finite values")));
            }
            Ok(())
        };
        displacement_check(
            data.initial_displacements,
            initial_drawn,
            "initial_displacements",
            "initial truss",
        )?;
        displacement_check(
            data.optimized_displacements,
            optimized_drawn,
            "optimized_displacements",
            "optimized truss",
        )?;
        if let Some(values) = data.sample_displacements {
            if samples == 0 {
                return Err(invalid("sample_displacements need drawn sampled trusses"));
            }
            if values.dim() != (samples, nodes, dimension) {
                return Err(invalid(
                    "sample_displacements must have shape (n_samples, n_nodes, n_dimensions)",
                ));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "sample_displacements must contain only finite values",
                ));
            }
        }
        if !style.sample_colors.is_empty() && style.sample_colors.len() != samples {
            return Err(invalid(
                "sample_colors must be empty or hold one color per sample",
            ));
        }
        // Only the options of a drawn truss are used, so only those are checked.
        for (drawn, displaced, truss_options) in [
            (
                samples > 0,
                data.sample_displacements.is_some(),
                &style.sample_options,
            ),
            (
                initial_drawn,
                data.initial_displacements.is_some(),
                &style.initial_options,
            ),
            (
                optimized_drawn,
                data.optimized_displacements.is_some(),
                &style.optimized_options,
            ),
        ] {
            if drawn {
                validate_deformation_options(truss_options, displaced)?;
            }
        }
        if !initial_drawn && !optimized_drawn && samples == 0 {
            return Err(invalid(
                "nothing to draw: supply initial_design, optimized_design, or sample_designs, or a base geometry without movable coordinates",
            ));
        }
        if !style.wall_position.is_finite() {
            return Err(invalid("wall_position must be finite"));
        }
        if style
            .wall_margin_fraction
            .is_some_and(|f| !(f.is_finite() && f >= 0.0))
        {
            return Err(invalid(
                "wall_margin_fraction must be finite and nonnegative",
            ));
        }
        if style
            .load_length
            .is_some_and(|l| !(l.is_finite() && l > 0.0))
        {
            return Err(invalid("load_length must be positive and finite"));
        }
        // Supported nodes: any finite prescribed coordinate; pinned when every one is finite.
        let supports: Vec<(usize, bool)> =
            match (style.show_supports, data.prescribed_displacements) {
                (true, Some(prescribed)) => prescribed
                    .rows()
                    .into_iter()
                    .enumerate()
                    .filter(|(_, row)| row.iter().any(|v| v.is_finite()))
                    .map(|(node, row)| (node, row.iter().all(|v| v.is_finite())))
                    .collect(),
                _ => Vec::new(),
            };
        let loaded = match (style.show_loads, data.node_forces) {
            (true, Some(forces)) => forces
                .rows()
                .into_iter()
                .filter(|row| row.iter().any(|&v| v != 0.0))
                .count(),
            _ => 0,
        };
        let mut marked_nodes: Vec<usize> = data.connectivity.iter().flatten().copied().collect();
        marked_nodes.sort_unstable();
        marked_nodes.dedup();
        // Every drawn primitive counts against `max_points`, before any geometry is built.
        let truss_primitives =
            |count: usize, displaced: bool, truss_options: &TrussDeformationOptions| {
                let layers = if displaced { 2 } else { 1 };
                let markers = if truss_options.node_markers && members <= DENSE_MEMBER_COUNT {
                    marked_nodes.len()
                } else {
                    0
                };
                let numbers = if truss_options.show_bar_numbers {
                    members
                } else {
                    0
                };
                members
                    .checked_add(markers)
                    .and_then(|n| n.checked_mul(layers))
                    .and_then(|n| n.checked_add(numbers))
                    .and_then(|n| n.checked_mul(count))
            };
        let wall_primitives = match (style.show_wall, dimension) {
            (false, _) => 0,
            (true, 2) => 1,
            // Two triangles and four edges.
            (true, _) => 6,
        };
        let arrow_primitives = if dimension == 2 { 1 } else { 3 };
        let total = [
            truss_primitives(
                samples,
                data.sample_displacements.is_some(),
                &style.sample_options,
            ),
            truss_primitives(
                usize::from(initial_drawn),
                data.initial_displacements.is_some(),
                &style.initial_options,
            ),
            truss_primitives(
                usize::from(optimized_drawn),
                data.optimized_displacements.is_some(),
                &style.optimized_options,
            ),
            Some(wall_primitives),
            Some(supports.len()),
            loaded.checked_mul(arrow_primitives),
        ]
        .into_iter()
        .try_fold(0usize, |sum, n| sum.checked_add(n?));
        if total.is_none_or(|n| n > options.max_points) {
            return Err(invalid("truss structure exceeds max_points"));
        }
        // Geometries: each design fills the movable coordinates of the base.
        let single = |design: &[f64]| {
            let row = ArrayView2::from_shape((1, design.len()), design)
                .expect("a slice is one row of its length");
            fill_designs(base, row).index_axis_move(ArrayAxis(0), 0)
        };
        let mut trusses = Vec::new();
        let displaced = |geometry: &Array2<f64>,
                         displacement: Option<ArrayView2<'_, f64>>,
                         scale: f64|
         -> Result<Option<Array2<f64>>> {
            let Some(displacement) = displacement else {
                return Ok(None);
            };
            let moved = geometry + &(&displacement * scale);
            if moved.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "deformation_scale and node_displacements exceed the display range",
                ));
            }
            Ok(Some(moved))
        };
        if let Some(designs) = data.sample_designs {
            let geometries = fill_designs(base, designs);
            for (index, geometry) in geometries.outer_iter().enumerate() {
                let geometry = geometry.to_owned();
                let motion = data
                    .sample_displacements
                    .map(|d| d.index_axis_move(ArrayAxis(0), index));
                let moved = displaced(&geometry, motion, style.sample_options.deformation_scale)?;
                let color = style
                    .sample_colors
                    .get(index)
                    .copied()
                    .or(style.sample_options.truss_options.color)
                    .unwrap_or(ITEM_COLORS[1 + index % 3]);
                trusses.push(DrawnTruss {
                    kind: TrussKind::Sample,
                    geometry,
                    displaced: moved,
                    options: &style.sample_options,
                    shared: TrussLineStyle {
                        color: Some(color),
                        ..style.sample_options.truss_options.clone()
                    },
                });
            }
        }
        if initial_drawn {
            let geometry = data.initial_design.map_or_else(|| base.to_owned(), single);
            let moved = displaced(
                &geometry,
                data.initial_displacements,
                style.initial_options.deformation_scale,
            )?;
            trusses.push(DrawnTruss {
                kind: TrussKind::Initial,
                geometry,
                displaced: moved,
                options: &style.initial_options,
                shared: style.initial_options.truss_options.clone(),
            });
        }
        if let Some(design) = data.optimized_design {
            let geometry = single(design);
            let moved = displaced(
                &geometry,
                data.optimized_displacements,
                style.optimized_options.deformation_scale,
            )?;
            trusses.push(DrawnTruss {
                kind: TrussKind::Optimized,
                geometry,
                displaced: moved,
                options: &style.optimized_options,
                shared: style.optimized_options.truss_options.clone(),
            });
        }
        // Reference geometry: the optimized truss, else the initial truss, else the first sample.
        let reference = trusses
            .iter()
            .rev()
            .find(|t| t.kind != TrussKind::Sample)
            .or(trusses.first())
            .map(|t| t.geometry.view())
            .expect("a drawn truss exists");
        let wall = if style.show_wall {
            let supported: Option<Vec<bool>> = data.prescribed_displacements.map(|prescribed| {
                prescribed
                    .rows()
                    .into_iter()
                    .map(|row| row.iter().any(|v| v.is_finite()))
                    .collect()
            });
            Some(wall_extent(
                reference,
                supported.as_deref(),
                style.wall_margin_fraction,
            )?)
        } else {
            None
        };
        let arrows = match (style.show_loads, data.node_forces) {
            (true, Some(forces)) => load_arrows(
                reference,
                forces,
                data.connectivity,
                style.load_length,
                dimension == 3,
            )?,
            _ => LoadArrows::default(),
        };
        Ok(Self {
            dimension,
            trusses,
            supports,
            wall,
            arrows,
            marked_nodes,
        })
    }

    /// Return the reference geometry: the optimized truss, else the initial truss, else the first
    /// sampled truss, undeformed.
    fn reference(&self) -> &Array2<f64> {
        &self
            .trusses
            .iter()
            .rev()
            .find(|t| t.kind != TrussKind::Sample)
            .or(self.trusses.first())
            .expect("a drawn truss exists")
            .geometry
    }
}

/// Check the options of one drawn truss that the drawing uses.
///
/// Inputs: the options and whether the truss has displacements. Output: `Ok(())`, or the input
/// error of the first used field outside its domain: a nonfinite `deformation_scale`,
/// `maximum_linewidth` outside (0,32], `minimum_linewidth` outside (0, `maximum_linewidth`], a
/// width of `truss_options`, `undeformed_options`, or (only with displacements)
/// `deformed_options` outside (0,32], or (only with `show_bar_numbers`) a member-number font
/// size outside (0,64]. The last two messages are those of [`crate::truss_diagnostic_svg`].
/// Unused style fields are not checked, as in DesignOptPy, so they add no input error.
fn validate_deformation_options(options: &TrussDeformationOptions, displaced: bool) -> Result<()> {
    if !options.deformation_scale.is_finite() {
        return Err(invalid("deformation_scale must be finite"));
    }
    let maximum = options.maximum_linewidth;
    if !(maximum.is_finite() && maximum > 0.0 && maximum <= 32.0) {
        return Err(invalid("maximum_linewidth must lie in (0,32]"));
    }
    if options
        .minimum_linewidth
        .is_some_and(|m| !(m.is_finite() && m > 0.0 && m <= maximum))
    {
        return Err(invalid(
            "minimum_linewidth must lie in (0,maximum_linewidth]",
        ));
    }
    let used_layers = [
        Some(&options.truss_options),
        Some(&options.undeformed_options),
        displaced.then_some(&options.deformed_options),
    ];
    if used_layers.iter().flatten().any(|layer| {
        layer
            .linewidth
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 32.0)
    }) {
        return Err(invalid("truss line width must lie in (0,32]"));
    }
    if options.show_bar_numbers
        && options
            .bar_number_options
            .fontsize
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 64.0)
    {
        return Err(invalid("truss label font size must lie in (0,64]"));
    }
    Ok(())
}

/// Return the reference layer (only with displacements) and the displayed layer of one truss.
///
/// Inputs: the truss, the optional areas, and the member count. Output: the effective styles of
/// the layers. For each field, the layer option wins over the shared style, which wins over the
/// layer default (see [`TrussDeformationOptions`]). An explicit width replaces every area-scaled
/// width of its layer.
fn truss_layers<'g>(
    truss: &'g DrawnTruss<'_>,
    areas: Option<&[f64]>,
    members: usize,
) -> (Option<Layer<'g>>, Layer<'g>) {
    let options = truss.options;
    let widths = line_widths(
        areas,
        members,
        options.minimum_linewidth,
        options.maximum_linewidth,
    );
    let undeformed = options.undeformed_options.over_shared(&truss.shared);
    let deformed = options.deformed_options.over_shared(&truss.shared);
    let markers = options.node_markers && members <= DENSE_MEMBER_COUNT;
    let explicit = |style: &TrussLineStyle, widths: Vec<f64>| {
        style.linewidth.map_or(widths, |width| vec![width; members])
    };
    match &truss.displaced {
        None => (
            None,
            Layer {
                coordinates: &truss.geometry,
                widths: explicit(&undeformed, widths),
                color: undeformed.color.unwrap_or(BLUE),
                pattern: undeformed.linestyle.unwrap_or(LinePattern::Solid),
                marker_radius: markers.then_some(RESULT_MARKER_RADIUS),
            },
        ),
        Some(moved) => {
            let reference_widths = widths.iter().map(|w| REFERENCE_WIDTH_FACTOR * w).collect();
            (
                Some(Layer {
                    coordinates: &truss.geometry,
                    widths: explicit(&undeformed, reference_widths),
                    color: undeformed.color.unwrap_or(PHASE_COLOR),
                    pattern: undeformed
                        .linestyle
                        .unwrap_or(if members > DENSE_MEMBER_COUNT {
                            LinePattern::Solid
                        } else {
                            LinePattern::Dashed
                        }),
                    marker_radius: markers.then_some(REFERENCE_MARKER_RADIUS),
                }),
                Layer {
                    coordinates: moved,
                    widths: explicit(&deformed, widths),
                    color: deformed.color.unwrap_or(BLUE),
                    pattern: deformed.linestyle.unwrap_or(LinePattern::Solid),
                    marker_radius: markers.then_some(RESULT_MARKER_RADIUS),
                },
            )
        }
    }
}

/// Return the legend entries of the drawn groups, in the documented order.
///
/// Inputs: the plan, the figure inputs, and the key of the wall (a line in 2D, a patch in 3D).
/// Output: the entries of the initial, the optimized, and the first sampled truss, then the wall,
/// the support kinds, and the loads, each only when drawn.
fn legend_entries(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    wall_handle: Handle,
) -> Vec<LegendEntry> {
    let members = data.connectivity.len();
    let samples = plan
        .trusses
        .iter()
        .filter(|t| t.kind == TrussKind::Sample)
        .count();
    let mut legend = Vec::new();
    for kind in [TrussKind::Initial, TrussKind::Optimized, TrussKind::Sample] {
        let Some(truss) = plan.trusses.iter().find(|t| t.kind == kind) else {
            continue;
        };
        let (label, name) = match kind {
            TrussKind::Initial => ("initial truss".to_string(), "initial truss"),
            TrussKind::Optimized => ("optimized truss".to_string(), "optimized truss"),
            TrussKind::Sample => (format!("sampled trusses ({samples})"), "sampled trusses"),
        };
        let (reference, displayed) = truss_layers(truss, data.cross_section_areas, members);
        let key = |layer: &Layer<'_>| Handle::Line {
            color: layer.color,
            width: layer.widths[0],
            dash: layer.pattern.dash_array(),
            marker: None,
        };
        match reference {
            None => legend.push(LegendEntry {
                text: label,
                handle: key(&displayed),
            }),
            Some(reference) => {
                legend.push(LegendEntry {
                    text: label,
                    handle: key(&reference),
                });
                legend.push(LegendEntry {
                    text: format!(
                        "{name}, deformed, displacement × {}",
                        number(truss.options.deformation_scale)
                    ),
                    handle: key(&displayed),
                });
            }
        }
    }
    if plan.wall.is_some() {
        legend.push(LegendEntry {
            text: "support wall".into(),
            handle: wall_handle,
        });
    }
    for (filled, text) in [(true, "pinned support"), (false, "roller support")] {
        if plan.supports.iter().any(|&(_, pinned)| pinned == filled) {
            legend.push(LegendEntry {
                text: text.into(),
                handle: Handle::Support { filled },
            });
        }
    }
    if !plan.arrows.loaded.is_empty() {
        legend.push(LegendEntry {
            text: "applied load".into(),
            handle: Handle::Arrow {
                color: NEUTRAL_COLOR,
            },
        });
    }
    legend
}

/// Return the count note and the count of displayed member segments.
fn structure_counts(plan: &StructurePlan<'_>, members: usize) -> (String, usize) {
    let trusses = plan.trusses.len();
    (
        format!("trusses shown: {trusses}; members per truss: {members}"),
        trusses * members,
    )
}

/// Draw the 2D structure figure on Cartesian axes with one screen scale.
///
/// Inputs: the validated plan and the figure inputs. Output: the SVG figure in the paint order of
/// [`truss_structure_svg`].
fn draw_plane(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    let members = data.connectivity.len();
    let layers: Vec<(Option<Layer<'_>>, Layer<'_>)> = plan
        .trusses
        .iter()
        .map(|t| truss_layers(t, data.cross_section_areas, members))
        .collect();
    let reference = plan.reference();
    // Every drawn coordinate enters the automatic ranges.
    let mut points: Vec<[f64; 2]> = Vec::new();
    for (back, front) in &layers {
        for layer in back.iter().chain([front]) {
            points.extend(layer.coordinates.rows().into_iter().map(|r| [r[0], r[1]]));
        }
    }
    if let Some(extent) = &plan.wall {
        points.push([style.wall_position, extent[0][0]]);
        points.push([style.wall_position, extent[0][1]]);
    }
    for row in plan
        .arrows
        .starts
        .rows()
        .into_iter()
        .chain(plan.arrows.ends.rows())
    {
        points.push([row[0], row[1]]);
    }
    let (x, y) = frame_ranges(&points, options);
    let legend = if style.show_legend {
        legend_entries(
            plan,
            data,
            Handle::Line {
                color: NEUTRAL_COLOR,
                width: WALL_KEY_WIDTH,
                dash: None,
                marker: None,
            },
        )
    } else {
        Vec::new()
    };
    let decor = Decor {
        legend,
        equal_aspect: true,
        pad: false,
        axes: style.show_axes,
        // Without axes, no tick labels need a left band.
        left_margin: (!style.show_axes).then_some(24.0),
        items: "members",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    if let Some(extent) = &plan.wall {
        let (wx, y1) = canvas.point(style.wall_position, extent[0][0]);
        let (_, y2) = canvas.point(style.wall_position, extent[0][1]);
        write!(
            canvas.svg,
            "<path d=\"M{wx:.3},{y1:.3}L{wx:.3},{y2:.3}\" stroke=\"{}\" stroke-width=\"{WALL_WIDTH}\" stroke-linecap=\"butt\" fill=\"none\"/>",
            hex(line_color(NEUTRAL_COLOR))
        )
        .unwrap();
    }
    for layer in layers.iter().filter_map(|(back, _)| back.as_ref()) {
        draw_plane_layer(
            &mut canvas,
            layer,
            data.connectivity,
            &plan.marked_nodes,
            false,
        );
    }
    for &(node, filled) in &plan.supports {
        let (px, py) = canvas.point(reference[[node, 0]], reference[[node, 1]]);
        support_svg(&mut canvas.svg, px, py, filled);
    }
    for (index, &pull) in plan.arrows.pulls.iter().enumerate() {
        let start = plan.arrows.starts.row(index);
        let end = plan.arrows.ends.row(index);
        let start = canvas.point(start[0], start[1]);
        let end = canvas.point(end[0], end[1]);
        load_arrow_svg(&mut canvas.svg, start, end, pull);
    }
    for (_, front) in &layers {
        draw_plane_layer(
            &mut canvas,
            front,
            data.connectivity,
            &plan.marked_nodes,
            true,
        );
    }
    for (truss, (_, front)) in plan.trusses.iter().zip(&layers) {
        if !truss.options.show_bar_numbers {
            continue;
        }
        let text_style = &truss.options.bar_number_options;
        let size = text_style.fontsize.unwrap_or(LABEL_FONT_SIZE);
        let color = text_style.color.unwrap_or(NEUTRAL_COLOR);
        for (i, &[a, b]) in data.connectivity.iter().enumerate() {
            let c = front.coordinates;
            let (x1, y1) = canvas.point(c[[a, 0]], c[[a, 1]]);
            let (x2, y2) = canvas.point(c[[b, 0]], c[[b, 1]]);
            let (mx, my, text) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (i + 1).to_string());
            if text_style.bbox {
                label_chip(&mut canvas.svg, mx, my, &text, color, size);
            } else {
                centered_label(&mut canvas.svg, mx, my, &text, color, size);
            }
        }
    }
    let (note, plotted) = structure_counts(plan, members);
    Ok(canvas.finish_with_note(&note, plotted, 0))
}

/// Return the automatic or explicit 2D ranges of the drawn points.
///
/// Inputs: the finite drawn points and the figure options. Output: the horizontal and vertical
/// ranges. An automatic range spans the points plus 3 % of the largest coordinate span on each
/// side; a margin that leaves the floating-point range is left out. Explicit limits replace it.
fn frame_ranges(points: &[[f64; 2]], options: &PlotOptions) -> (Axis, Axis) {
    let bounds = |axis: usize| {
        points
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| {
                (low.min(p[axis]), high.max(p[axis]))
            })
    };
    let (x_low, x_high) = bounds(0);
    let (y_low, y_high) = bounds(1);
    let margin = FRAME_MARGIN_FRACTION * (x_high - x_low).max(y_high - y_low);
    let padded = |low: f64, high: f64| {
        let (lower, upper) = (low - margin, high + margin);
        if lower.is_finite() && upper.is_finite() {
            [lower, upper]
        } else {
            [low, high]
        }
    };
    (
        Axis::from_values(padded(x_low, x_high).into_iter(), options.x_limits),
        Axis::from_values(padded(y_low, y_high).into_iter(), options.y_limits),
    )
}

/// Draw one 2D line layer with its node markers.
///
/// Inputs: the canvas, the layer, the members, the marked nodes, and whether the layer is the
/// displayed result (round line caps) or the reference. Every stroke color goes through the
/// light-color rule; the marker fill keeps the layer color.
fn draw_plane_layer(
    canvas: &mut Canvas,
    layer: &Layer<'_>,
    connectivity: &[[usize; 2]],
    marked_nodes: &[usize],
    result: bool,
) {
    let stroke = hex(line_color(layer.color));
    let dash = dash_attribute(layer.pattern);
    let cap = if result {
        " stroke-linecap=\"round\""
    } else {
        ""
    };
    let c = layer.coordinates;
    for (&[a, b], width) in connectivity.iter().zip(&layer.widths) {
        let (x1, y1) = canvas.point(c[[a, 0]], c[[a, 1]]);
        let (x2, y2) = canvas.point(c[[b, 0]], c[[b, 1]]);
        write!(
            canvas.svg,
            "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"{dash}{cap} fill=\"none\"/>"
        )
        .unwrap();
    }
    if let Some(radius) = layer.marker_radius {
        for &node in marked_nodes {
            let (px, py) = canvas.point(c[[node, 0]], c[[node, 1]]);
            marker_svg(
                &mut canvas.svg,
                Shape::Circle,
                px,
                py,
                radius,
                layer.color,
                1.0,
            );
        }
    }
}

/// Draw one 2D load arrow between two screen points: a 1.7-pixel shaft and a filled head at `end`.
///
/// The arrow stops 3 pixels from the node center at its node end: `end` for a pushing arrow,
/// `start` for a pulling one (`pull`). A head longer than the remaining arrow shrinks with it. An
/// arrow that leaves less than half a pixel after the gap, or has a nonfinite end, draws nothing,
/// because it has no visible direction.
fn load_arrow_svg(svg: &mut String, start: (f64, f64), end: (f64, f64), pull: bool) {
    let (dx, dy) = (end.0 - start.0, end.1 - start.1);
    let length = dx.hypot(dy);
    if !length.is_finite() || length - LOAD_NODE_GAP < 0.5 {
        return;
    }
    let (ux, uy) = (dx / length, dy / length);
    let (start, end) = if pull {
        (
            (start.0 + ux * LOAD_NODE_GAP, start.1 + uy * LOAD_NODE_GAP),
            end,
        )
    } else {
        (
            start,
            (end.0 - ux * LOAD_NODE_GAP, end.1 - uy * LOAD_NODE_GAP),
        )
    };
    let head = LOAD_HEAD_LENGTH.min(length - LOAD_NODE_GAP);
    let half = LOAD_HEAD_WIDTH / 2.0 * head / LOAD_HEAD_LENGTH;
    let (bx, by) = (end.0 - ux * head, end.1 - uy * head);
    let color = hex(NEUTRAL_COLOR);
    write!(
        svg,
        "<path d=\"M{:.2},{:.2}L{bx:.2},{by:.2}\" stroke=\"{color}\" stroke-width=\"{LOAD_WIDTH}\" fill=\"none\"/><path d=\"M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{color}\"/>",
        start.0,
        start.1,
        end.0,
        end.1,
        bx - uy * half,
        by + ux * half,
        bx + uy * half,
        by - ux * half
    )
    .unwrap();
}

/// Draw the 3D structure figure as a scene.
///
/// Inputs: the validated plan and the figure inputs. Output: the SVG figure of the scene renderer
/// with the counts of [`truss_structure_svg`].
fn draw_spatial(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    let members = data.connectivity.len();
    let point = |c: &Array2<f64>, node: usize| [c[[node, 0]], c[[node, 1]], c[[node, 2]]];
    let mut scene = Scene3d::default();
    // One text style per scene label, so each truss keeps its own member-number style.
    let mut label_styles = Vec::new();
    for truss in &plan.trusses {
        let (back, front) = truss_layers(truss, data.cross_section_areas, members);
        for layer in back.iter().chain([&front]) {
            for (&[a, b], &width) in data.connectivity.iter().zip(&layer.widths) {
                scene.lines.push(Line3d {
                    points: [point(layer.coordinates, a), point(layer.coordinates, b)],
                    color: layer.color,
                    width,
                    pattern: layer.pattern,
                });
            }
            if let Some(radius) = layer.marker_radius {
                scene
                    .points
                    .extend(plan.marked_nodes.iter().map(|&node| Point3d {
                        position: point(layer.coordinates, node),
                        color: layer.color,
                        radius,
                    }));
            }
        }
        if truss.options.show_bar_numbers {
            let text_style = &truss.options.bar_number_options;
            let label_style = SceneLabelStyle {
                font_size: text_style.fontsize.unwrap_or(LABEL_FONT_SIZE),
                color: text_style.color.unwrap_or(NEUTRAL_COLOR),
                chip: text_style.bbox,
            };
            for (i, &[a, b]) in data.connectivity.iter().enumerate() {
                let (p, q) = (point(front.coordinates, a), point(front.coordinates, b));
                scene.labels.push(Label3d {
                    position: std::array::from_fn(|j| p[j] * 0.5 + q[j] * 0.5),
                    text: (i + 1).to_string(),
                });
                label_styles.push(label_style);
            }
        }
    }
    if let Some(extent) = &plan.wall {
        let wall = style.wall_position;
        let [[y0, y1], [z0, z1]] = [extent[0], extent[1]];
        let corners = [
            [wall, y0, z0],
            [wall, y1, z0],
            [wall, y1, z1],
            [wall, y0, z1],
        ];
        for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
            scene.triangles.push(Triangle3d {
                points: [corners[a], corners[b], corners[c]],
                color: PHASE_COLOR,
                opacity: WALL_FACE_OPACITY,
            });
        }
        for edge in 0..4 {
            scene.lines.push(Line3d {
                points: [corners[edge], corners[(edge + 1) % 4]],
                color: NEUTRAL_COLOR,
                width: WALL_EDGE_WIDTH,
                pattern: LinePattern::Solid,
            });
        }
    }
    for (index, &pull) in plan.arrows.pulls.iter().enumerate() {
        let start = plan.arrows.starts.row(index);
        let end = plan.arrows.ends.row(index);
        let vector: [f64; 3] = std::array::from_fn(|j| end[j] - start[j]);
        for [a, b] in arrow_segments_3d(std::array::from_fn(|j| start[j]), vector, pull) {
            scene.lines.push(Line3d {
                points: [a, b],
                color: NEUTRAL_COLOR,
                width: LOAD_WIDTH,
                pattern: LinePattern::Solid,
            });
        }
    }
    let reference = plan.reference();
    let supports = plan
        .supports
        .iter()
        .map(|&(node, filled)| SceneSupport {
            position: point(reference, node),
            filled,
        })
        .collect();
    let legend = if style.show_legend {
        legend_entries(
            plan,
            data,
            Handle::Patch {
                fill: hex(PHASE_COLOR),
                opacity: WALL_FACE_OPACITY,
                stroke: Some(NEUTRAL_COLOR),
            },
        )
    } else {
        Vec::new()
    };
    let (note, plotted) = structure_counts(plan, members);
    let camera = style.camera.clone().unwrap_or_default();
    let mut plot = render_scene(
        &scene,
        &camera,
        options,
        SceneRenderExtras {
            legend,
            count_note: Some(note),
            supports,
            box_axes: style.show_axes,
            label_styles,
            ..SceneRenderExtras::default()
        },
    )?;
    plot.plotted = plotted;
    plot.skipped = 0;
    Ok(plot)
}

/// Return the shaft and the two head segments of one 3D load arrow.
///
/// Inputs: the arrow start and its vector `v` before the drawing adjustments, and whether it pulls.
/// Output: three segments. The drawn vector is `d = 0.9 v`, which leaves the 10 % tip gap at the
/// node: a pushing arrow runs from its start (`node - v`) to `node - 0.1 v`, a pulling arrow from
/// `node + 0.1 v` to `node + v`. Each head segment runs from the tip to
/// `tip - 0.25 (d cos 15° ± (k × d) sin 15°)`, with the unit axis `k = (d_y, -d_x, 0) /
/// hypot(d_x, d_y)`, or `(0, 1, 0)` when `d_x = d_y = 0`. This is the rotation of `d` by ±15
/// degrees around `k`, the arrowhead of the Matplotlib 3D `quiver` that DesignOptPy draws.
fn arrow_segments_3d(start: [f64; 3], vector: [f64; 3], pull: bool) -> [[[f64; 3]; 2]; 3] {
    let gap = vector.map(|v| LOAD_TIP_GAP_3D * v);
    let tail: [f64; 3] = std::array::from_fn(|j| if pull { start[j] + gap[j] } else { start[j] });
    let d: [f64; 3] = std::array::from_fn(|j| vector[j] - gap[j]);
    let tip: [f64; 3] = std::array::from_fn(|j| tail[j] + d[j]);
    let horizontal = d[0].hypot(d[1]);
    let k = if horizontal == 0.0 {
        [0.0, 1.0, 0.0]
    } else {
        [d[1] / horizontal, -d[0] / horizontal, 0.0]
    };
    let cross = [
        k[1] * d[2] - k[2] * d[1],
        k[2] * d[0] - k[0] * d[2],
        k[0] * d[1] - k[1] * d[0],
    ];
    let (sin, cos) = ARROW_HEAD_ANGLE_3D.to_radians().sin_cos();
    let head = |sign: f64| -> [f64; 3] {
        std::array::from_fn(|j| tip[j] - ARROW_HEAD_RATIO_3D * (d[j] * cos + sign * cross[j] * sin))
    };
    [[tail, tip], [tip, head(1.0)], [tip, head(-1.0)]]
}

/// Load arrows of the figure before the drawing adjustments (the 3D tip gap and the 2D gap at the
/// node marker).
#[derive(Debug, Default)]
struct LoadArrows {
    /// Zero-based indices of the nodes with a nonzero load, in increasing order.
    loaded: Vec<usize>,
    /// Tail of each arrow, one row per loaded node.
    starts: Array2<f64>,
    /// Head of each arrow; `ends - starts` is parallel to the load.
    ends: Array2<f64>,
    /// True where the arrow pulls on its node (starts at the node) instead of pushing (ends there).
    pulls: Vec<bool>,
}

/// Return the geometry of the load arrows: which nodes, where each arrow starts and ends, and
/// whether it pulls. A port of DesignOptPy `_load_arrows` of `designoptpy.truss.plotting`.
///
/// Inputs: finite node coordinates (two or three columns), finite loads of the same shape, the
/// zero-based members, the optional positive finite length of the largest arrow, and whether the
/// view is 3D (it selects the default length). Output: the arrows. The loads are divided by their
/// largest absolute component, so huge values cannot overflow, and their norms use `hypot`, so a
/// tiny load next to a large one keeps its arrow. The largest load gets `load_length`, or 0.08
/// (2D) or 0.16 (3D) times the largest coordinate span (the largest `max - min` of a column); the
/// other arrows are proportional. A pushing arrow runs from `node - v` to the node; it pulls
/// instead (from the node to `node + v`) when its shaft would lie along a bar of the node (see
/// [`arrows_along_bars`]).
///
/// Errors (`InvalidInput`): a given `load_length` that is not positive and finite, also without
/// loads; a default length that is not positive and finite while a load exists, for example when
/// all nodes coincide ("load_length must be positive and finite; a single node needs one").
fn load_arrows(
    positions: ArrayView2<'_, f64>,
    forces: ArrayView2<'_, f64>,
    connectivity: &[[usize; 2]],
    load_length: Option<f64>,
    three_dimensional: bool,
) -> Result<LoadArrows> {
    let dimension = positions.ncols();
    let scale = forces.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let unit = if scale > 0.0 {
        forces.mapv(|v| v / scale)
    } else {
        forces.to_owned()
    };
    let magnitudes: Vec<f64> = unit
        .rows()
        .into_iter()
        .map(|row| row.iter().fold(0.0_f64, |norm, &v| norm.hypot(v)))
        .collect();
    let loaded: Vec<usize> = (0..magnitudes.len())
        .filter(|&i| magnitudes[i] > 0.0)
        .collect();
    if load_length.is_some_and(|l| !(l.is_finite() && l > 0.0)) {
        return Err(invalid("load_length must be positive and finite"));
    }
    let mut vectors = Array2::zeros((loaded.len(), dimension));
    if !loaded.is_empty() {
        let span = largest_span(positions);
        let fraction = if three_dimensional {
            LOAD_LENGTH_FRACTION_3D
        } else {
            LOAD_LENGTH_FRACTION
        };
        let length = load_length.unwrap_or(fraction * span);
        if !(length.is_finite() && length > 0.0) {
            return Err(invalid(
                "load_length must be positive and finite; a single node needs one",
            ));
        }
        let largest = magnitudes.iter().fold(0.0_f64, |m, &v| m.max(v));
        for (row, &node) in loaded.iter().enumerate() {
            for j in 0..dimension {
                vectors[[row, j]] = length * (unit[[node, j]] / largest);
            }
        }
    }
    let pulls = arrows_along_bars(positions, connectivity, &loaded, vectors.view());
    let mut starts = Array2::zeros((loaded.len(), dimension));
    for (row, &node) in loaded.iter().enumerate() {
        for j in 0..dimension {
            // A pushing arrow runs from its tail to the node; a pulling arrow runs from the node.
            starts[[row, j]] = if pulls[row] {
                positions[[node, j]]
            } else {
                positions[[node, j]] - vectors[[row, j]]
            };
        }
    }
    let ends = &starts + &vectors;
    Ok(LoadArrows {
        loaded,
        starts,
        ends,
        pulls,
    })
}

/// Return which pushing load arrows would lie along a bar of their node. A port of DesignOptPy
/// `_arrows_along_bars`.
///
/// Inputs: node coordinates, the members, the loaded nodes, and their arrow vectors (parallel to
/// the loads). Output: one flag per loaded node, true where the shaft of the pushing arrow, which
/// leaves the node in the direction `-v`, has a cosine above `cos(15°)` with the unit direction from
/// the node to another node of one of its bars. Bars of zero length are left out. The vector is
/// first scaled by its largest absolute component and then normed with `hypot`, so a tiny arrow
/// keeps its direction (no underflow to a zero norm).
fn arrows_along_bars(
    positions: ArrayView2<'_, f64>,
    connectivity: &[[usize; 2]],
    loaded: &[usize],
    vectors: ArrayView2<'_, f64>,
) -> Vec<bool> {
    let threshold = LOAD_BAR_ANGLE.to_radians().cos();
    loaded
        .iter()
        .zip(vectors.rows())
        .map(|(&node, vector)| {
            let largest = vector.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let direction = vector.mapv(|v| v / largest);
            let norm = direction.iter().fold(0.0_f64, |n, &v| n.hypot(v));
            let shaft = direction.mapv(|v| -v / norm);
            connectivity
                .iter()
                .filter_map(|&[a, b]| {
                    if a == node {
                        Some(b)
                    } else if b == node {
                        Some(a)
                    } else {
                        None
                    }
                })
                .any(|other| {
                    let bar: Vec<f64> = (0..positions.ncols())
                        .map(|j| positions[[other, j]] - positions[[node, j]])
                        .collect();
                    let length = bar.iter().map(|v| v * v).sum::<f64>().sqrt();
                    length > 0.0
                        && bar
                            .iter()
                            .zip(&shaft)
                            .map(|(b, s)| b / length * s)
                            .sum::<f64>()
                            > threshold
                })
        })
        .collect()
}

/// Return the largest coordinate span of a node set: the largest `max - min` over the columns.
/// The difference of two finite values can overflow to infinity; the callers check the result.
fn largest_span(positions: ArrayView2<'_, f64>) -> f64 {
    positions
        .columns()
        .into_iter()
        .map(|column| {
            let (low, high) = column
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
                    (l.min(v), h.max(v))
                });
            high - low
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Return the extent of the support wall along each axis parallel to the wall plane. A port of
/// DesignOptPy `_wall_extent`.
///
/// Inputs: finite node coordinates (at least one node, two or three columns), the optional mask of
/// the nodes the wall must cover (`None`, or a mask without `true`, covers all nodes), and the
/// optional finite nonnegative margin fraction (`None` uses 0.1 in 2D and 0.5 in 3D). Output: one
/// `[lower, upper]` pair per wall-parallel axis: y in 2D; y, then z in 3D.
///
/// For each axis, the covered nodes span `[lo, hi]` with the range `r = hi - lo`. A zero range, for
/// example of one supported node, uses the largest coordinate span of all nodes, or 1 when all
/// nodes coincide, so the wall never collapses to a point. The extent is `[lo - f r, hi + f r]`.
/// A zero fraction adds exactly zero, also when the range overflows to infinity.
///
/// Errors (`InvalidInput`): an extent outside the floating-point range ("the wall extent exceeds
/// the floating-point range").
fn wall_extent(
    positions: ArrayView2<'_, f64>,
    supported: Option<&[bool]>,
    margin_fraction: Option<f64>,
) -> Result<Vec<[f64; 2]>> {
    let dimension = positions.ncols();
    let fraction = margin_fraction.unwrap_or(if dimension == 2 {
        WALL_MARGIN_FRACTION
    } else {
        WALL_MARGIN_FRACTION_3D
    });
    let any_supported = supported.is_some_and(|mask| mask.iter().any(|&s| s));
    let covered = |node: usize| !any_supported || supported.is_some_and(|mask| mask[node]);
    let largest = largest_span(positions);
    let mut extent = Vec::with_capacity(dimension - 1);
    for axis in 1..dimension {
        let (lower, upper) = (0..positions.nrows())
            .filter(|&node| covered(node))
            .map(|node| positions[[node, axis]])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                (l.min(v), h.max(v))
            });
        let mut span = upper - lower;
        if span == 0.0 {
            span = if largest > 0.0 { largest } else { 1.0 };
        }
        let margin = if fraction > 0.0 { fraction * span } else { 0.0 };
        let bounds = [lower - margin, upper + margin];
        if !bounds.iter().all(|b| b.is_finite()) {
            return Err(invalid("the wall extent exceeds the floating-point range"));
        }
        extent.push(bounds);
    }
    Ok(extent)
}

/// Fill the movable coordinates of the base geometry with each design row.
///
/// Inputs: the base node rows (NaN at the movable coordinates) and one design per row with one
/// value per NaN entry. Output: shape `(n_samples, n_nodes, n_dimensions)`; row `i` is the base
/// with its NaN entries replaced by `designs[i]` in row-major order (node rows first, then
/// coordinate columns). This is a private copy of `designopt_truss::movable_node_positions`,
/// because the plotting crate does not depend on `designopt-truss`; the caller checks the shapes.
fn fill_designs(base: ArrayView2<'_, f64>, designs: ArrayView2<'_, f64>) -> Array3<f64> {
    let movable: Vec<(usize, usize)> = base
        .indexed_iter()
        .filter_map(|(index, value)| value.is_nan().then_some(index))
        .collect();
    let (nodes, dimension) = base.dim();
    let mut positions = Array3::zeros((designs.nrows(), nodes, dimension));
    for (mut geometry, design) in positions.outer_iter_mut().zip(designs.rows()) {
        geometry.assign(&base);
        for (column, &index) in movable.iter().enumerate() {
            geometry[index] = design[column];
        }
    }
    positions
}

/// Map the member areas linearly to display line widths, the DesignOptPy `_line_widths` rule.
///
/// Inputs: optional positive areas (one per member; `None` gives equal areas), the member count,
/// the optional width of the smallest area, and the width of the largest area, both in pixels.
/// Output: one width per member. With `minimum` `None`, the map passes through area zero at width
/// zero and the largest area at `maximum`; a minimum maps the smallest area to that width instead.
/// Equal areas use `maximum`, which avoids a division by a zero area range. Unlike
/// [`crate::truss_diagnostic_svg`], the rule has no display floor.
fn line_widths(
    areas: Option<&[f64]>,
    members: usize,
    minimum: Option<f64>,
    maximum: f64,
) -> Vec<f64> {
    let Some(areas) = areas else {
        return vec![maximum; members];
    };
    let (low_width, low_area) = match minimum {
        None => (0.0, 0.0),
        Some(width) => (width, areas.iter().copied().fold(f64::INFINITY, f64::min)),
    };
    let range = areas.iter().copied().fold(f64::NEG_INFINITY, f64::max) - low_area;
    if range == 0.0 {
        return vec![maximum; members];
    }
    areas
        .iter()
        .map(|area| low_width + (maximum - low_width) * (area - low_area) / range)
        .collect()
}

#[cfg(test)]
#[path = "../tests/private/truss_structure_geometry.rs"]
mod truss_structure_geometry;
