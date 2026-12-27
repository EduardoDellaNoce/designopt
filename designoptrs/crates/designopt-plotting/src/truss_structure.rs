//! Truss structure figure with wall, loads, supports, and solution space layers; the theory is on
//! [`truss_structure_svg`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::diagnostic::{centered_label, label_check, label_chip};
use crate::frame::{
    Handle, LegendEntry, Shape, draw_legend, legend_columns, legend_height, legend_rows,
    line_color, marker_svg, number, require_linear_scales, support_svg,
};
use crate::scene::{SceneLabelStyle, SceneRenderExtras, SceneSupport, render_scene};
use crate::style::{
    BACKGROUND, BAD_COLOR, BLUE, FONT_FAMILY, GOOD_COLOR, ITEM_COLORS, NEUTRAL_COLOR, PHASE_COLOR,
    TEXT, hex,
};
use crate::{
    AxesOptions, Axis, Camera3d, CandidateSliceData, Canvas, Decor, FigureOptions, Label3d, Line3d,
    LineLayer, LinePattern, Point3d, PointRole, Result, Scene3d, SceneLegendEntry, SceneMarker,
    SceneSymbol, SvgPlot, Triangle3d, TrussLineStyle, TrussTextStyle, escape, invalid,
};
use ndarray::{Array2, Array3, ArrayView2, ArrayView3, Axis as ArrayAxis};
use std::fmt::Write;

/// Member count above which the reference layer is solid instead of dotted and node markers are
/// off, so dense trusses stay legible (short dots of many bars break up into speckle).
const DENSE_MEMBER_COUNT: usize = 60;
/// Width factor of the undeformed reference layer: three quarters of the area-scaled widths, so
/// the dots stay visible next to the deformed bars. The other truss figures use the same factor.
pub(crate) const REFERENCE_WIDTH_FACTOR: f64 = 0.75;
/// Default width, in pixels, of the largest area of the initial truss (2 points at 1.4 pixels per
/// point): thinner than the optimized and sampled trusses (3 points), so line width tells the
/// initial truss apart also when the colors look alike (grayscale, color vision deficiency).
const INITIAL_MAXIMUM_LINEWIDTH: f64 = 2.8;
/// Node-marker radius, in pixels, of the displayed (result) layer of a truss: a 5-point disc, so
/// a node stands out on a 3-point bar like the DesignOptPy marker (4 points plus a 1-point edge).
const RESULT_MARKER_RADIUS: f64 = 3.5;
/// Node-marker radius, in pixels, of the undeformed reference layer: 0.7 of the result radius,
/// the factor of DesignOptPy.
const REFERENCE_MARKER_RADIUS: f64 = 2.5;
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
/// Width, in pixels, of the outline of a region-layer box (2 points at 1.4 pixels per point), in
/// 2D and in 3D.
const REGION_BOX_WIDTH: f64 = 2.8;
/// Width, in pixels, of the same-color stroke around the triangles of a 2D region slice. It closes
/// the anti-aliasing seams between neighboring triangles; it is not an edge in another color.
const REGION_SEAM_WIDTH: f64 = 0.3;
/// Width, in pixels, of a node-movement line ([`TrussStructureOptions::show_node_movement`]): a
/// quarter of the default member width, so it never reads as a member.
const MOVEMENT_WIDTH: f64 = 1.05;
/// Width, in pixels, of the white casing on each side of a 2D node-movement line, so the line stays
/// apart from a bar that it runs beside or crosses.
const MOVEMENT_CASING: f64 = 1.0;
/// Distance, as a fraction of the largest coordinate span, below which optimized nodes count as
/// one point: their markers cover each other, so a label states their number.
const COINCIDENT_FRACTION: f64 = 1e-3;

/// One solution space layer of a truss structure figure, drawn in the coordinates of the movable
/// nodes.
///
/// A component solution space is a Cartesian product of one region per movable node, and a box
/// solution space is a product of intervals. So the part of a layer that belongs to node `j` lies
/// in the coordinates of node `j` and is drawn at that node. A layer is plain data: its slices are
/// precomputed (for example with [`candidate_slice`](crate::candidate_slice)), so drawing it
/// queries no model and no region.
///
/// Every layer has the same style; only the color differs. Slices are filled in the layer color
/// and opacity, without edge lines: an edge on every small triangle of a marching-tetrahedra
/// surface makes it look opaque and hides the truss. Only boxes have outlines: a closed 2.8-pixel
/// outline in 2D, and twelve solid 2.8-pixel edges in 3D.
#[derive(Clone, Debug)]
pub struct TrussRegionLayer {
    /// Plain legend text, escaped when drawn: at most 4096 bytes, without characters that XML
    /// forbids. Empty text adds no legend entry.
    pub label: String,
    /// Stroke and fill color: an item or a neutral color. `GOOD_COLOR` and `BAD_COLOR` are an
    /// input error, because they mean good and bad designs.
    pub color: [u8; 3],
    /// Fill opacity of the region slices, finite in `[0, 1]`. Box outlines are opaque.
    pub opacity: f64,
    /// Empty, or one box per movable node in node-row order: `[lower, upper]` with one finite
    /// entry per figure coordinate (two or three) and `lower <= upper`.
    pub boxes: Vec<[Vec<f64>; 2]>,
    /// Empty, or one slice per movable node in node-row order that displays every coordinate of
    /// that node (`dimensions == [0, .., d - 1]`): finite `filled_triangles` in 2D, finite
    /// `vertices` with in-range `faces` in 3D.
    pub slices: Vec<CandidateSliceData>,
}

/// Borrowed truss structure, loads, supports, and designs of a structure figure.
///
/// Build it with [`TrussStructureData::new`] and the struct update syntax (see the example of
/// [`truss_structure_svg`]).
#[derive(Clone, Copy, Debug)]
pub struct TrussStructureData<'a> {
    /// Base node rows with two or three columns, at least one row. NaN marks a movable coordinate
    /// that a design fills; every other entry is finite.
    pub node_positions: ArrayView2<'a, f64>,
    /// Zero-based node indices of the two ends of each member: distinct and in range. At least
    /// one member.
    pub connectivity: &'a [[usize; 2]],
    /// Applied loads, finite, one row per node and one column per coordinate. A node with a
    /// nonzero row gets a load arrow when [`TrussStructureOptions::show_loads`] is set.
    pub node_forces: Option<ArrayView2<'a, f64>>,
    /// Prescribed displacements, with the shape of `node_positions`: a finite entry marks a
    /// prescribed (supported) coordinate, and NaN marks a free one. Infinity is an input error. A
    /// node with any prescribed coordinate is supported: pinned when all its coordinates are
    /// prescribed, else a roller.
    pub prescribed_displacements: Option<ArrayView2<'a, f64>>,
    /// Cross-section areas, one positive finite value per member. They set the line widths of
    /// every truss. `None` draws equal widths.
    pub cross_section_areas: Option<&'a [f64]>,
    /// Design of the initial truss: one finite value per NaN coordinate of `node_positions`, in
    /// row-major order. Without it, a base without NaN is the initial truss.
    pub initial_design: Option<&'a [f64]>,
    /// Displacements of the initial truss: finite, with the shape of `node_positions`. They are an
    /// input error when no initial truss is drawn.
    pub initial_displacements: Option<ArrayView2<'a, f64>>,
    /// Design of the optimized truss, as `initial_design`. The optimized truss is drawn only with
    /// this design.
    pub optimized_design: Option<&'a [f64]>,
    /// Displacements of the optimized truss, as `initial_displacements`.
    pub optimized_displacements: Option<ArrayView2<'a, f64>>,
    /// Designs of the sampled trusses: one finite design per row, one column per NaN coordinate.
    /// Zero rows draw no sampled truss.
    pub sample_designs: Option<ArrayView2<'a, f64>>,
    /// Displacements of the sampled trusses: finite, with shape `(n_samples, n_nodes,
    /// n_dimensions)`. A flattened row `[ux1, uy1, ux2, ...]` is one sample of shape
    /// `(n_nodes, n_dimensions)`. They are an input error without drawn sampled trusses.
    pub sample_displacements: Option<ArrayView3<'a, f64>>,
}

impl<'a> TrussStructureData<'a> {
    /// Return the base structure with every optional field `None`.
    ///
    /// Inputs: the base node rows (NaN at the movable coordinates) and the zero-based member
    /// ends. The figure functions validate the data, not this constructor.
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
/// The defaults suit the structure figure and differ from those of [`crate::TrussPlotOptions`].
///
/// Without displacements, a truss is one displayed layer (`BLUE`, area-scaled widths, solid).
/// With displacements, the undeformed layer becomes the reference (`PHASE_COLOR`, three quarters
/// of the area-scaled widths, dotted for at most 60 members and solid for more, because short dots
/// of many bars break up into speckle). Dotted marks every undeformed reference of the truss
/// figures; dashed marks a negative member response in [`crate::truss_diagnostic_svg`]. The
/// deformed layer is then the displayed truss (`NEUTRAL_COLOR`, area-scaled widths, solid); it is
/// dark grey, not blue, because blue means a negative response (compression) in the signed
/// response panels of [`crate::truss_diagnostic_svg`]. [`TrussLineStyle`] states how the layer,
/// shared, and default values combine.
#[derive(Clone, Debug, PartialEq)]
pub struct TrussDeformationOptions {
    /// Finite display magnification `s` of the displacements: the deformed layer shows
    /// `geometry + s * displacement`. Used only with displacements. Default: `25.0`, because
    /// truss displacements are often a small fraction of the bar lengths, and 25 makes them
    /// visible without hiding the undeformed shape.
    pub deformation_scale: f64,
    /// Width, in pixels, of the smallest area, in (0, `maximum_linewidth`]. The widths then grow
    /// linearly with the area up to `maximum_linewidth`. `None` maps area zero to width zero and
    /// the largest area to `maximum_linewidth`, without a display floor. Used only with unequal
    /// `cross_section_areas`; equal areas use `maximum_linewidth`. Default: `None`.
    pub minimum_linewidth: Option<f64>,
    /// Width, in pixels, of the largest area, finite, in (0, 32]. Default: `4.2` (3 points at
    /// 1.4 pixels per point).
    pub maximum_linewidth: f64,
    /// Line style shared by both layers. Default: every field `None`.
    pub truss_options: TrussLineStyle,
    /// Line style of the undeformed layer, over `truss_options`. Default: every field `None`.
    pub undeformed_options: TrussLineStyle,
    /// Line style of the deformed layer, over `truss_options`. Used and checked only with
    /// displacements. Default: every field `None`.
    pub deformed_options: TrussLineStyle,
    /// Write the one-based member numbers at the midpoints of the displayed geometry (the deformed
    /// geometry with displacements). Default: `false`.
    pub show_bar_numbers: bool,
    /// Number each joint by its zero-based row in the node array. Use for small trusses. Default: `false`.
    pub show_node_numbers: bool,
    /// Text style of the member numbers of this truss, in 2D and in 3D. Used and checked only with
    /// `show_bar_numbers`. Default: [`TrussTextStyle::default()`].
    pub bar_number_options: TrussTextStyle,
    /// Draw node markers in the layer color: radius 3.5 pixels on the displayed layer and 2.5
    /// pixels on the reference. A truss with more than 60 members gets no markers. Default:
    /// `true`.
    pub node_markers: bool,
}

impl Default for TrussDeformationOptions {
    /// Use the defaults stated on each field.
    fn default() -> Self {
        Self {
            deformation_scale: 25.0,
            minimum_linewidth: None,
            maximum_linewidth: 4.2,
            truss_options: TrussLineStyle::default(),
            undeformed_options: TrussLineStyle::default(),
            deformed_options: TrussLineStyle::default(),
            show_bar_numbers: false,
            show_node_numbers: false,
            bar_number_options: TrussTextStyle::default(),
            node_markers: true,
        }
    }
}

/// Layers, switches, and camera of the structure figure.
#[derive(Clone, Debug)]
pub struct TrussStructureOptions {
    /// Options of the initial truss. Used only when the initial truss is drawn. Default:
    /// [`TrussDeformationOptions::default()`] with `truss_options.color = Some(PHASE_COLOR)` and
    /// `maximum_linewidth = 2.8`, so the initial truss is a light grey, thinner reference.
    pub initial_options: TrussDeformationOptions,
    /// Options of the optimized truss. Used only when the optimized truss is drawn. Default:
    /// [`TrussDeformationOptions::default()`] with `truss_options.color = Some(BLUE)`, so its
    /// undeformed reference is blue too and differs from the reference of the initial truss.
    pub optimized_options: TrussDeformationOptions,
    /// Options of every sampled truss. Used only when sampled trusses are drawn. Default:
    /// [`TrussDeformationOptions::default()`].
    pub sample_options: TrussDeformationOptions,
    /// Empty, or one color per sampled truss. Sample `i` takes `sample_colors[i]`. With an empty
    /// list, every sample takes `sample_options.truss_options.color` when it is set, else the cycle
    /// cyan, yellow, purple (`ITEM_COLORS[1 + i % 3]`). The cycle leaves out blue, the color of
    /// the optimized truss, and holds no red or green, which mean bad and good designs. The sample
    /// color replaces `sample_options.truss_options.color` for that sample only;
    /// `sample_options.undeformed_options.color` and `deformed_options.color` still win over it in
    /// their layer. Default: empty.
    pub sample_colors: Vec<[u8; 3]>,
    /// Draw the illustrative support wall in the plane x = `wall_position`. Default: `true`.
    pub show_wall: bool,
    /// Finite x coordinate of the wall plane. Checked always; used only with `show_wall`.
    /// Default: `0.0`.
    pub wall_position: f64,
    /// Finite nonnegative wall margin beyond the covered nodes, as a share of their coordinate
    /// range. `None` uses 0.1 in 2D and 0.5 in 3D, where the wider wall reads as a plane. Checked
    /// always; used only with `show_wall`. Default: `None`.
    pub wall_margin_fraction: Option<f64>,
    /// Draw the nonzero loads of [`TrussStructureData::node_forces`] as arrows. Default: `true`.
    pub show_loads: bool,
    /// Positive finite length, in coordinate units, of the arrow of the largest load. `None` uses
    /// 0.08 (2D) or 0.16 (3D) times the largest coordinate span of the reference geometry; the 3D
    /// arrow is longer because a node marker can cover a short arrowhead. Checked always; used
    /// only with `show_loads`. Default: `None`.
    pub load_length: Option<f64>,
    /// Draw a support triangle at every supported node. Default: `false`.
    pub show_supports: bool,
    /// Keep the axes: in 2D, the axis lines, ticks, grid, and labels; in 3D, the bounding-box tick
    /// axes. Default: `false`.
    pub show_axes: bool,
    /// Draw a legend of the drawn groups above the data area. Default: `false`.
    pub show_legend: bool,
    /// Keys appended to the legend: `(text, color, symbol)`. They name the styles of response
    /// panels that share the figure, such as the tension and compression lines of
    /// [`truss_diagnostic_svg`](crate::truss_diagnostic_svg) panels. Each text is at most 4096
    /// bytes without a character that XML forbids. Used only with `show_legend` or `legend_only`.
    /// Default: empty.
    pub extra_legend: Vec<(String, [u8; 3], TrussKeySymbol)>,
    /// Draw only the legend, centered in the figure, without trusses, axes, or count note: the
    /// key cell of a figure grid whose other panels draw the trusses. The rows hold two entries
    /// each, so related keys (such as tension and compression) share a row when they are passed
    /// in pairs. The data and options are
    /// still checked as for a full figure. Default: `false`.
    pub legend_only: bool,
    /// Camera of a three-column truss. `None` uses `Camera3d::default()`. A camera with
    /// two-column nodes is an input error: a plane truss is drawn on 2D axes, because the wall,
    /// support, and load rules of a plane truss in a 3D view are not defined. This differs from
    /// [`crate::TrussPlotOptions::camera`], which accepts plane trusses. Default: `None`.
    pub camera: Option<Camera3d>,
    /// Coordinate ranges `[x, y, z]`, each finite and ordered `[low, high]`, that the box of a 3D
    /// scene covers besides the drawn primitives. Panels that pass the same ranges, each covering
    /// its own primitives, get one box and so one scale, such as the deformation and response
    /// panels of one truss. Not used on 2D axes. Default: `None`, which fits the box to the drawn
    /// primitives.
    pub scene_limits: Option<[[f64; 2]; 3]>,
    /// On 2D axes, lower the figure height to the drawing: one screen scale on both axes leaves a
    /// wide truss a lower data area, and the blank bands above and below it go. The width stays.
    /// Use it for a figure that stands alone; a panel of a figure grid keeps its size. Not used
    /// in 3D. Default: `false`.
    pub fit_height: bool,
    /// Response ranges `(low, high)` and labels of color keys whose room a panel keeps right of
    /// the truss without drawing them: the keys of
    /// [`truss_diagnostic_svg`](crate::truss_diagnostic_svg) panels with these response extremes.
    /// The room is that of the widest key. A figure grid sets the keys of its response panels on
    /// its structure panel, so the drawings align in their cells. Default: empty.
    pub key_room: Vec<((f64, f64), String)>,
    /// With an initial and an optimized truss, join each node of the initial truss to the same
    /// node of the optimized truss by a thin dark gray line, drawn above the initial truss and
    /// below the optimized truss, so a reader can trace where each node moved. No truss uses the
    /// gray, so a line never reads as a bar; in 2D, a white casing keeps it apart from the bars,
    /// the line stops at the node markers at its ends, and a label such as "3 node markers
    /// overlap" above the drawing, with a dotted leader, marks optimized nodes whose markers
    /// cover each other. The vertical range grows until the label fits above the drawing, and the
    /// label moves inward until its whole text lies inside the plot. Nodes
    /// that do not move get no line. Without both trusses, nothing is added. Default: `false`.
    pub show_node_movement: bool,
}

impl Default for TrussStructureOptions {
    /// Use the defaults stated on each field.
    fn default() -> Self {
        let mut initial_options = TrussDeformationOptions::default();
        initial_options.truss_options.color = Some(PHASE_COLOR);
        initial_options.maximum_linewidth = INITIAL_MAXIMUM_LINEWIDTH;
        let mut optimized_options = TrussDeformationOptions::default();
        optimized_options.truss_options.color = Some(BLUE);
        Self {
            initial_options,
            optimized_options,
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
            extra_legend: Vec::new(),
            legend_only: false,
            camera: None,
            scene_limits: None,
            fit_height: false,
            key_room: Vec::new(),
            show_node_movement: false,
        }
    }
}

/// Draw the structure figure: initial, optimized, and sampled trusses with support wall, loads,
/// supports, and legend.
///
/// The figure shows a design study of a truss with movable nodes: the initial and the optimized
/// structure, how the loads deform them, where the structure is supported, where the loads act,
/// and how much sampled designs vary. It solves nothing: displacements are inputs. It equals
/// [`truss_structure_with_regions_svg`] without region layers.
///
/// # Theory
///
/// A *movable-node design* holds the coordinates that the base geometry marks with NaN. It fills
/// them in row-major order (node rows first, then coordinate columns), the order of
/// `designopt_truss::movable_node_positions`. A deformed copy shows `geometry + s * displacement`
/// with the deformation scale `s` of its truss. This display magnification makes small
/// displacements visible and does not change the solved response. One common scale gives the
/// largest load a fixed arrow length, so the arrows keep the ratios of the loads. The support wall
/// illustrates where the structure is fixed; it is not a support model.
///
/// # Trusses
///
/// - Sampled trusses: one per row of `sample_designs`.
/// - Initial truss: drawn with `initial_design`, or without it when the base has no NaN (the base
///   is then the initial truss).
/// - Optimized truss: drawn only with `optimized_design`.
///
/// A truss with displacements gets a reference layer and a deformed layer (see
/// [`TrussDeformationOptions`]). The widths follow the areas linearly, without a display floor
/// (see [`TrussDeformationOptions::minimum_linewidth`]). In 2D, a light stroke color
/// ([`crate::style::is_light_color`]) is drawn with its channels scaled by 0.8; node-marker fills
/// keep the color.
///
/// The wall, the supports, and the loads sit at one *reference geometry*: the undeformed optimized
/// truss, else the initial truss, else the first sampled truss.
///
/// # Wall, supports, and loads
///
/// - Wall (`show_wall`): for each axis parallel to the wall (y in 2D; y and z in 3D), the covered
///   nodes (the supported nodes, or all nodes when none is supported) span `[lo, hi]` with the
///   range `r = hi - lo`. A zero range uses the largest coordinate span of the reference geometry,
///   or 1 when that is zero too. The wall spans `[lo - f r, hi + f r]` with the margin fraction
///   `f`; `f = 0` adds exactly zero. 2D: an 11-pixel `NEUTRAL_COLOR` line below every truss. 3D:
///   a `PHASE_COLOR` rectangle at opacity 0.4 with `NEUTRAL_COLOR` edges.
/// - Supports (`show_supports`): a grey pin on hatched ground or a white roller on two wheels.
///   The symbol shows the support type. The prescribed coordinates determine the constrained directions.
///   Symbols sit below the joint. Pins face left when all pins lie at the smallest x and at least
///   two supported nodes lie there. In 3D, the symbols are depth-sorted with the node markers.
/// - Loads (`show_loads`): the largest load gets the arrow length `load_length`, and the other
///   arrows are proportional. The loads are divided by their largest absolute component before
///   the norm, so huge loads cannot overflow and a tiny load keeps its arrow. A pushing arrow ends
///   at its node. When its shaft would lie within 15 degrees of a bar of the node (bars of zero
///   length are left out), the arrow pulls instead and starts at the node, so the bar does not
///   hide it. Both forms show the same force direction. The arrows are `NEUTRAL_COLOR`, because a
///   load is an input of the analysis. A 2D arrow stops 3 pixels from the node center; a 3D arrow
///   stops 10 % of its length short of the node, so the node marker does not cover its head.
///
/// # Figure
///
/// Two-column nodes give Cartesian axes with one screen scale for every `axes.equal_aspect`.
/// The automatic ranges include every drawn coordinate (both layers of each truss, the wall ends,
/// the arrow ends) plus 3 % of the largest coordinate span on each side, or 12 % with supports. `axes.x_limits` and
/// `y_limits` replace them. The paint order is: wall; the reference layers of the samples, the
/// initial truss, and the optimized truss; supports; loads; the displayed layers with their node
/// markers, in the same truss order; member numbers. So supports and arrows never hide a displayed
/// bar, and the light reference lines do not cross the arrowheads. Three-column nodes give a 3D
/// scene with `style.camera`, drawn as by [`scene3d_svg`](crate::scene3d_svg). Each truss writes
/// its member numbers with its own `bar_number_options`. `show_axes: false` hides the axes in 2D
/// and the box axes in 3D.
///
/// # Legend and counts
///
/// The legend (`show_legend`) lists only the drawn groups, in this order: "initial truss",
/// "initial truss, deformed, displacement × s", "optimized truss", "optimized truss, deformed,
/// displacement × s", "sampled trusses (n)", "sampled trusses, deformed, displacement × s",
/// "support wall", "pinned support", "roller support", "applied load", "node movement" (with
/// `show_node_movement`), then the entries of `extra_legend`. Here `s` is the deformation scale of that truss, and `n` is the sample count;
/// one sample reads "sampled truss". When only one truss is drawn, no second truss needs a name:
/// its entries read "undeformed" and "deformed, displacement × s", or "truss" without
/// displacements. The keys copy the effective color, the width of the first member, and the
/// pattern of each layer. A 2D legend fills rows of two entries, so the shape and the deformed
/// shape of one truss share a row; a legend wider than the figure takes as many columns as fit.
/// With `legend_only`, the figure holds the legend alone (see
/// [`TrussStructureOptions::legend_only`]). Line widths and node markers take the width-class
/// factor of `figure.column`, as the text does.
///
/// In the returned [`SvgPlot`], `plotted` counts the member segments of the displayed layers of
/// all drawn trusses, and `skipped` is 0. References, wall, arrows, supports, markers, and labels
/// are not counted. The figure omits nothing, so it has no count note. A legend-only figure
/// counts nothing.
///
/// # Errors
///
/// Returns `InvalidInput`, and no figure, for:
/// - invalid `figure` or `axes`, or an axis scale that is not linear;
/// - `data` outside the domains of [`TrussStructureData`]: node rows without two or three
///   columns, without a row, or with an infinite entry; no member, or a member with equal or
///   out-of-range ends; loads, prescribed displacements, or areas of another shape or outside
///   their domains; a design without one finite value per movable coordinate; displacements of a
///   truss that is not drawn, of another shape, or with nonfinite values;
/// - a camera with two-column nodes;
/// - `sample_colors` that is neither empty nor one color per sample;
/// - for a drawn truss, a [`TrussDeformationOptions`] value outside its domain, including a used
///   [`TrussLineStyle`] width outside (0, 32] and, with `show_bar_numbers`, a member-number font
///   size outside (0, 64];
/// - nothing to draw: no design, and a base with movable coordinates;
/// - a nonfinite `wall_position`, a negative or nonfinite `wall_margin_fraction`, or a
///   `load_length` that is not positive and finite;
/// - more drawn primitives than `figure.max_points`;
/// - in a 3D figure, `scene_limits` that are not finite and ordered;
/// - deformed coordinates, or (with `show_wall`) a wall extent, outside the floating-point range;
/// - with `show_loads` and a nonzero load, a default arrow length of zero because all nodes
///   coincide (set `load_length`).
///
/// # Examples
///
/// ```
/// use designopt_plotting::{
///     AxesOptions, FigureOptions, TrussStructureData, TrussStructureOptions, truss_structure_svg,
/// };
/// use ndarray::array;
///
/// // Nodes 0 and 1 are fixed at the wall x = 0; node 2 is movable (NaN coordinates).
/// let base = array![[0.0, 0.0], [0.0, 1.0], [f64::NAN, f64::NAN]];
/// let members = [[0, 2], [1, 2]];
/// let loads = array![[0.0, 0.0], [0.0, 0.0], [0.0, -1.0]];
/// let fixed = array![[0.0, 0.0], [0.0, 0.0], [f64::NAN, f64::NAN]];
/// let initial: &[f64] = &[1.0, 0.5];
/// let optimized: &[f64] = &[1.2, 0.2];
/// let data = TrussStructureData {
///     node_forces: Some(loads.view()),
///     prescribed_displacements: Some(fixed.view()),
///     initial_design: Some(initial),
///     optimized_design: Some(optimized),
///     ..TrussStructureData::new(base.view(), &members)
/// };
/// let style = TrussStructureOptions {
///     show_supports: true,
///     show_legend: true,
///     ..TrussStructureOptions::default()
/// };
/// let (figure, axes) = (FigureOptions::default(), AxesOptions::default());
/// let plot = truss_structure_svg(&data, &style, &figure, &axes)?;
/// assert_eq!(plot.plotted, 4); // two trusses of two members each
/// # Ok::<(), designopt_plotting::DesignOptError>(())
/// ```
pub fn truss_structure_svg(
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    truss_structure_with_regions_svg(data, style, &[], figure, axes)
}

/// Draw the structure figure of [`truss_structure_svg`] with solution space layers at the movable
/// nodes.
///
/// `layers` holds the region layers in drawing order (see [`TrussRegionLayer`]). With an empty
/// `layers`, the output equals that of [`truss_structure_svg`]. The movable nodes are the node rows
/// of `data.node_positions` with NaN coordinates, in row order. Box `j` and slice `j` of a layer
/// belong to movable node `j` and lie in the coordinates of that node. The slices are sampled
/// displays of a region; they certify no design between the grid nodes of the slice.
///
/// # Drawing
///
/// In 2D, the wall comes first. Then each layer draws its slices and its box outlines. Then the
/// trusses, supports, and loads follow in the order of [`truss_structure_svg`], so the layers lie
/// below every bar and arrow. Each slice is one path of its triangles, filled opaque inside one
/// group with the layer opacity, with a 0.3-pixel stroke of the same color, so shared triangle
/// edges leave no seams. A box outline is drawn with the light-color rule of the strokes. The
/// automatic ranges also include every box corner and slice triangle.
///
/// In 3D, the scene of [`truss_structure_svg`] gets one [`Triangle3d`] per slice face (layer color
/// and opacity) and twelve [`Line3d`] edges per box. The renderer depth-sorts them with the
/// trusses.
///
/// # Legend and counts
///
/// With `style.show_legend`, the legend holds the entries of [`truss_structure_svg`], then one
/// entry per layer with a nonempty label, in layer order: a patch in the layer color and opacity
/// for a layer with slices (in 3D, in the tones of the scene surface key), and an outlined
/// rectangle in the layer color for a layer with boxes only. `plotted` adds one per slice triangle (2D) or slice face (3D) and one per box to the
/// count of [`truss_structure_svg`].
///
/// # Errors
///
/// Returns `InvalidInput`, and no figure, for every error of [`truss_structure_svg`]. There, the
/// primitive limit `figure.max_points` also counts the slice triangles (2D) or faces (3D), and
/// the box outlines (2D) or the twelve box edges (3D). With at least one layer, it also returns
/// `InvalidInput` for:
/// - a movable node row with both fixed and NaN coordinates;
/// - a layer outside the domains of [`TrussRegionLayer`]: a label longer than 4096 bytes or with
///   a character that XML forbids; `GOOD_COLOR` or `BAD_COLOR`; an opacity that is not finite or
///   lies outside [0, 1]; `boxes` or `slices` neither empty nor one per movable node; a box
///   without one finite value per figure coordinate in both bounds, or with `lower > upper`; a
///   slice whose `dimensions` are not `[0, .., d - 1]`, or with nonfinite geometry or a face index
///   outside its vertices.
pub fn truss_structure_with_regions_svg(
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    layers: &[TrussRegionLayer],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    require_linear_scales(axes)?;
    let dimension = data.node_positions.ncols();
    let plan = StructurePlan::new(
        data,
        style,
        Some(figure.max_points),
        region_primitives(layers, dimension),
    )?;
    validate_layers(layers, data.node_positions)?;
    for (text, _, _) in &style.extra_legend {
        crate::validate_label(text)?;
    }
    if style.legend_only {
        let wall = if plan.dimension == 2 {
            Handle::Line {
                color: NEUTRAL_COLOR,
                width: WALL_KEY_WIDTH,
                dash: None,
                marker: None,
                open: false,
            }
        } else {
            wall_patch(style.camera.as_ref())
        };
        let mut legend = legend_entries(
            &plan,
            data,
            style,
            wall,
            figure.column.scale(),
            LegendText::Markup,
        );
        legend.extend(region_legend_entries(layers, plan.dimension == 3));
        return Ok(legend_panel(&legend, figure));
    }
    if plan.dimension == 2 {
        draw_plane(&plan, data, style, layers, figure, axes)
    } else {
        draw_spatial(&plan, data, style, layers, figure, axes)
    }
}

/// Return the 3D scene of a three-column structure figure with its region layers, for views from
/// other cameras, such as the frames of [`azimuth_rotation_frame`](crate::azimuth_rotation_frame).
///
/// `data` and `style` are as for [`truss_structure_svg`], with three-column node rows; `layers` is
/// as for [`truss_structure_with_regions_svg`]. The [`Scene3d`] holds exactly the primitives of the
/// 3D view of [`truss_structure_with_regions_svg`]: the member segments and node markers of every
/// drawn truss layer (references included), the requested member and node numbers, the wall triangles and edges, the load-arrow segments, and the layer
/// triangles and box edges. With `style.show_legend`, [`Scene3d::legend`] names the drawn groups:
/// the truss entries of [`truss_structure_svg`] (a solid layer as [`SceneSymbol::Line`], a dashed
/// reference as [`SceneSymbol::DashedLine`], a dotted layer as [`SceneSymbol::DottedLine`]), the
/// wall as [`SceneSymbol::Surface`], the loads as [`SceneSymbol::Line`], then one entry per labeled
/// layer ([`SceneSymbol::Surface`] with slices, [`SceneSymbol::Line`] with boxes only).
///
/// The public scene renderers ([`scene3d_svg`](crate::scene3d_svg) and
/// [`azimuth_rotation_frame`](crate::azimuth_rotation_frame)) draw this scene differently from the
/// figure. They draw the bounding-box tick axes, which `show_axes: false` hides in the figure.
/// They draw member and node numbers with the shared scene label style.
/// Their legend keys have the fixed widths and patterns of [`SceneSymbol`], not the widths of the
/// trusses.
///
/// # Errors
///
/// Returns `InvalidInput` for:
/// - every input error of [`truss_structure_with_regions_svg`] except the primitive limit, which
///   the scene renderer checks against its own options;
/// - two-column node rows;
/// - `style.show_supports`, because the figure draws the support triangles in screen space, not
///   as scene primitives.
pub fn truss_structure_scene(
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    layers: &[TrussRegionLayer],
) -> Result<Scene3d> {
    if data.node_positions.ncols() != 3 {
        return Err(invalid(
            "truss_structure_scene needs three-column node_positions; two-column trusses use 2D axes",
        ));
    }
    if style.show_supports {
        return Err(invalid(
            "truss_structure_scene draws no supports; use truss_structure_with_regions_svg",
        ));
    }
    let plan = StructurePlan::new(data, style, None, 0)?;
    validate_layers(layers, data.node_positions)?;
    let (mut scene, _) = spatial_scene(&plan, data, style, layers, &FigureOptions::default());
    if style.show_legend {
        let mut legend: Vec<SceneLegendEntry> = legend_entries(
            &plan,
            data,
            style,
            wall_patch(style.camera.as_ref()),
            1.0,
            LegendText::Plain,
        )
        .into_iter()
        .filter_map(|entry| scene_legend_entry(&entry))
        .collect();
        legend.append(&mut scene.legend);
        scene.legend = legend;
    } else {
        scene.legend.clear();
    }
    Ok(scene)
}

/// Return the number of drawn primitives of the region layers: one per slice triangle (2D) or
/// face (3D), and one outline (2D) or twelve edges (3D) per box. The count saturates, so a huge
/// layer fails the primitive limit instead of overflowing.
fn region_primitives(layers: &[TrussRegionLayer], dimension: usize) -> usize {
    let per_box = if dimension == 2 { 1 } else { 12 };
    layers.iter().fold(0usize, |sum, layer| {
        let triangles = layer
            .slices
            .iter()
            .map(|slice| {
                if dimension == 2 {
                    slice.filled_triangles.len()
                } else {
                    slice.faces.len()
                }
            })
            .fold(0usize, usize::saturating_add);
        sum.saturating_add(triangles)
            .saturating_add(layer.boxes.len().saturating_mul(per_box))
    })
}

/// Check the region layers of a figure against its base geometry.
///
/// Inputs: the layers and the base node rows (NaN at the movable coordinates). Output: `Ok(())`,
/// or the first input error of the layer rules of [`truss_structure_with_regions_svg`]. An empty
/// layer list is always valid.
fn validate_layers(layers: &[TrussRegionLayer], base: ArrayView2<'_, f64>) -> Result<()> {
    if layers.is_empty() {
        return Ok(());
    }
    let dimension = base.ncols();
    let mut movable_nodes = 0;
    for row in base.rows() {
        let free = row.iter().filter(|v| v.is_nan()).count();
        if free > 0 && free < dimension {
            return Err(invalid(
                "region layers need complete movable coordinate rows",
            ));
        }
        movable_nodes += usize::from(free > 0);
    }
    let displayed: Vec<usize> = (0..dimension).collect();
    for layer in layers {
        label_check(&layer.label)?;
        if layer.color == GOOD_COLOR || layer.color == BAD_COLOR {
            return Err(invalid("region layers use item or neutral colors"));
        }
        if !(layer.opacity.is_finite() && (0.0..=1.0).contains(&layer.opacity)) {
            return Err(invalid(
                "region layer opacity must be finite and within [0,1]",
            ));
        }
        if !layer.boxes.is_empty() && layer.boxes.len() != movable_nodes {
            return Err(invalid(
                "region layer boxes must be empty or hold one box per movable node",
            ));
        }
        let valid_box = |[lower, upper]: &[Vec<f64>; 2]| {
            lower.len() == dimension
                && upper.len() == dimension
                && lower
                    .iter()
                    .zip(upper)
                    .all(|(l, u)| l.is_finite() && u.is_finite() && l <= u)
        };
        if !layer.boxes.iter().all(valid_box) {
            return Err(invalid(
                "region layer boxes need finite lower and upper bounds with one value per figure coordinate and lower at most upper",
            ));
        }
        if !layer.slices.is_empty() && layer.slices.len() != movable_nodes {
            return Err(invalid(
                "region layer slices must be empty or hold one slice per movable node",
            ));
        }
        for slice in &layer.slices {
            if slice.dimensions != displayed {
                return Err(invalid(
                    "region layer slices must display every coordinate of their node",
                ));
            }
            let finite = if dimension == 2 {
                slice
                    .filled_triangles
                    .iter()
                    .flatten()
                    .flatten()
                    .all(|v| v.is_finite())
            } else {
                slice.vertices.iter().flatten().all(|v| v.is_finite())
                    && slice
                        .faces
                        .iter()
                        .flatten()
                        .all(|&index| index < slice.vertices.len())
            };
            if !finite {
                return Err(invalid(
                    "region layer slices need finite geometry with face indices inside their vertices",
                ));
            }
        }
    }
    Ok(())
}

/// The symbol of a key of [`TrussStructureOptions::extra_legend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrussKeySymbol {
    /// A 3-pixel line with the pattern.
    Line(LinePattern),
    /// A hollow line of 3-pixel solid width, the compression members of
    /// [`truss_diagnostic_svg`](crate::truss_diagnostic_svg) with
    /// [`CompressionStyle::Hollow`](crate::CompressionStyle::Hollow).
    HollowLine,
    /// An open ring, the zero-response mark of [`crate::TrussPlotOptions::mark_zero`].
    Ring,
}

/// Return the twelve edges of a 3D box `[lower, upper]`: for each of the eight corners, the edges
/// toward the corners that differ in one coordinate from lower to upper.
fn box_edges_3d(lower: &[f64], upper: &[f64]) -> Vec<[[f64; 3]; 2]> {
    let corner = |c: usize| -> [f64; 3] {
        std::array::from_fn(|i| if c >> i & 1 == 1 { upper[i] } else { lower[i] })
    };
    let mut edges = Vec::with_capacity(12);
    for c in 0..8usize {
        for i in 0..3 {
            if c >> i & 1 == 0 {
                edges.push([corner(c), corner(c | 1 << i)]);
            }
        }
    }
    edges
}

/// Return the legend key of the 3D wall: a light grey patch with its edge color.
///
/// The scene shades a face by how directly it faces the viewer (see
/// [`scene3d_svg`](crate::scene3d_svg)). The wall lies in a plane x = constant, so it faces the
/// viewer by `|cos(elevation) cos(azimuth)|`, and the key takes the same shade as the drawn wall.
fn wall_patch(camera: Option<&Camera3d>) -> Handle {
    let camera = camera.cloned().unwrap_or_default();
    let facing = (camera.elevation.to_radians().cos() * camera.azimuth.to_radians().cos()).abs();
    Handle::Patch {
        fill: hex(crate::style::darker_color(PHASE_COLOR, 0.5 + 0.5 * facing)),
        opacity: WALL_FACE_OPACITY,
        stroke: Some(NEUTRAL_COLOR),
    }
}

/// Map one plain-text legend entry of the structure figure ([`LegendText::Plain`]) to a scene
/// legend entry, for [`truss_structure_scene`]: a line key keeps its color and becomes a solid, dashed, or dotted
/// line by its dash, a hollow key a hollow line; the wall patch becomes a surface in `PHASE_COLOR`; the load arrow and a box
/// outline become a line. A support key has no scene symbol and gives `None` (the scene holds no supports).
fn scene_legend_entry(entry: &LegendEntry) -> Option<SceneLegendEntry> {
    let (color, symbol) = match &entry.handle {
        Handle::PatternLine { color, width, dash } => (
            *color,
            if dash.is_some() && *dash == LinePattern::Dashed.dash_array(*width) {
                SceneSymbol::DashedLine
            } else if dash.is_some() && *dash == LinePattern::Dotted.dash_array(*width) {
                SceneSymbol::DottedLine
            } else {
                SceneSymbol::Line
            },
        ),
        Handle::Line { color, .. } => (*color, SceneSymbol::Line),
        Handle::HollowLine { color, .. } => (*color, SceneSymbol::HollowLine),
        Handle::Patch { .. } => (PHASE_COLOR, SceneSymbol::Surface),
        Handle::Arrow { color } | Handle::OpenArrow { color } | Handle::Outline { color, .. } => {
            (*color, SceneSymbol::Line)
        }
        _ => return None,
    };
    Some(SceneLegendEntry {
        label: entry.text.clone(),
        color,
        symbol,
        count: false,
    })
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
    /// The plot and its key both draw the pinned supports against the left edge.
    wall_pins: bool,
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
    /// Inputs: the figure inputs of [`truss_structure_svg`], the primitive limit (`None` skips the
    /// limit, for a scene that its renderer checks later), and the primitive count of the region
    /// layers, which the limit also covers. Output: the plan, or the first input error. No drawing
    /// happens here.
    fn new(
        data: &TrussStructureData<'_>,
        style: &'s TrussStructureOptions,
        max_points: Option<usize>,
        extra_primitives: usize,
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
                let nodes = if truss_options.show_node_numbers {
                    marked_nodes.len()
                } else {
                    0
                };
                members
                    .checked_add(markers)
                    .and_then(|n| n.checked_mul(layers))
                    .and_then(|n| n.checked_add(numbers))
                    .and_then(|n| n.checked_add(nodes))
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
            Some(extra_primitives),
        ]
        .into_iter()
        .try_fold(0usize, |sum, n| sum.checked_add(n?));
        if let Some(limit) = max_points
            && total.is_none_or(|n| n > limit)
        {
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
        let wall_pins = crate::frame::wall_pins(
            reference.column(0).iter().copied(),
            supports
                .iter()
                .map(|&(i, pinned)| (reference[[i, 0]], pinned)),
        );
        Ok(Self {
            dimension,
            trusses,
            supports,
            wall_pins,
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
/// Unused style fields are not checked, so they add no input error.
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
/// Inputs: the truss, the optional areas, the member count, and the width-class factor
/// ([`crate::style::FigureColumn::scale`]). Output: the effective styles of the layers. For each
/// field, the layer option wins over the shared style, which wins over the layer default (see
/// [`TrussDeformationOptions`]). An explicit width replaces every area-scaled width of its layer.
/// The area-scaled widths and the node markers take the width-class factor, as the text does, so
/// a single-column figure keeps the weight of its lines against its text.
fn truss_layers<'g>(
    truss: &'g DrawnTruss<'_>,
    areas: Option<&[f64]>,
    members: usize,
    scale: f64,
) -> (Option<Layer<'g>>, Layer<'g>) {
    let options = truss.options;
    let widths: Vec<f64> = line_widths(
        areas,
        members,
        options.minimum_linewidth,
        options.maximum_linewidth,
    )
    .into_iter()
    .map(|width| width * scale)
    .collect();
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
                marker_radius: markers.then_some(RESULT_MARKER_RADIUS * scale),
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
                            LinePattern::Dotted
                        }),
                    marker_radius: markers.then_some(REFERENCE_MARKER_RADIUS * scale),
                }),
                Layer {
                    coordinates: moved,
                    widths: explicit(&deformed, widths),
                    color: deformed.color.unwrap_or(NEUTRAL_COLOR),
                    pattern: deformed.linestyle.unwrap_or(LinePattern::Solid),
                    marker_radius: markers.then_some(RESULT_MARKER_RADIUS * scale),
                },
            )
        }
    }
}

/// The text form of the legend entries of [`legend_entries`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegendText {
    /// Escaped SVG markup, for the legend of a figure.
    Markup,
    /// Plain text, for a scene legend, which escapes the text and applies the markup of
    /// `FigureOptions::interpreter` when drawn.
    Plain,
}

/// Return the legend entries of the drawn groups, in the documented order.
///
/// Inputs: the plan, the figure inputs, the key of the wall (a line in 2D, a patch in 3D), the
/// width-class factor of the line widths, and the text form of the entries. Output: the entries
/// of the initial, the optimized, and the first sampled truss, then the wall, the support kinds,
/// and the loads, each only when drawn, then the `extra_legend` keys.
fn legend_entries(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    wall_handle: Handle,
    scale: f64,
    form: LegendText,
) -> Vec<LegendEntry> {
    let members = data.connectivity.len();
    let samples = plan
        .trusses
        .iter()
        .filter(|t| t.kind == TrussKind::Sample)
        .count();
    // One truss: a name such as "initial" would compare it with nothing.
    let single = plan.trusses.len() == 1;
    let mut legend = Vec::new();
    for kind in [TrussKind::Initial, TrussKind::Optimized, TrussKind::Sample] {
        let Some(truss) = plan.trusses.iter().find(|t| t.kind == kind) else {
            continue;
        };
        let (reference, displayed) = truss_layers(truss, data.cross_section_areas, members, scale);
        let (label, name) = match kind {
            _ if single && reference.is_some() => ("undeformed".to_string(), ""),
            _ if single => ("truss".to_string(), ""),
            TrussKind::Initial => ("initial truss".to_string(), "initial truss, "),
            TrussKind::Optimized => ("optimized truss".to_string(), "optimized truss, "),
            TrussKind::Sample if samples == 1 => ("sampled truss".to_string(), "sampled truss, "),
            TrussKind::Sample => (format!("sampled trusses ({samples})"), "sampled trusses, "),
        };
        let key = |layer: &Layer<'_>| Handle::PatternLine {
            color: layer.color,
            width: layer.widths[0],
            dash: layer.pattern.dash_array(layer.widths[0]),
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
                        "{name}deformed, displacement × {}",
                        match form {
                            LegendText::Markup => number(truss.options.deformation_scale),
                            LegendText::Plain => {
                                crate::field::number_text(truss.options.deformation_scale)
                            }
                        }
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
                handle: Handle::Support {
                    filled,
                    sideways: filled && plan.wall_pins,
                },
            });
        }
    }
    if !plan.arrows.loaded.is_empty() {
        legend.push(LegendEntry {
            text: "applied load".into(),
            handle: if plan.dimension == 3 {
                Handle::OpenArrow {
                    color: NEUTRAL_COLOR,
                }
            } else {
                Handle::Arrow {
                    color: NEUTRAL_COLOR,
                }
            },
        });
    }
    if let Some((_, color)) = node_movements(plan, style) {
        legend.push(LegendEntry {
            text: "node movement".into(),
            handle: Handle::PatternLine {
                color,
                width: MOVEMENT_WIDTH * scale,
                dash: None,
            },
        });
    }
    legend.extend(
        style
            .extra_legend
            .iter()
            .map(|(text, color, symbol)| LegendEntry {
                text: match form {
                    LegendText::Markup => escape(text),
                    LegendText::Plain => text.clone(),
                },
                handle: match symbol {
                    TrussKeySymbol::Line(pattern) => Handle::PatternLine {
                        color: *color,
                        width: 3.0,
                        dash: pattern.dash_array(3.0),
                    },
                    TrussKeySymbol::HollowLine => Handle::HollowLine {
                        color: *color,
                        width: 3.0,
                    },
                    TrussKeySymbol::Ring => Handle::OpenMarker {
                        color: *color,
                        shape: Shape::Circle,
                        width: 1.2,
                        radius: None,
                    },
                },
            }),
    );
    legend
}

/// Draw the legend of a structure figure alone, centered in a figure of `figure.width` by
/// `figure.height` pixels: the key cell of a figure grid (see
/// [`TrussStructureOptions::legend_only`]). The legend is a grid of two columns, so the pairs
/// of a case key share a row: undeformed and deformed, support and load, tension and compression.
/// When two columns do not fit the width less 40 pixels, the grid takes as many columns as fit, as
/// above a full figure.
fn legend_panel(legend: &[LegendEntry], figure: &FigureOptions) -> SvgPlot {
    let text = figure.text();
    let (width, height) = (f64::from(figure.width), f64::from(figure.height));
    let available = width - 40.0;
    let paired = legend_columns(legend, 2, text.legend);
    let grid = if paired.width <= available {
        paired
    } else {
        legend_rows(legend, available, text.legend)
    };
    let total = legend_height(legend, &grid.rows, text.legend);
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">",
        figure.width,
        figure.height,
        figure.width,
        figure.height,
        escape(&figure.title),
        text.axes,
    );
    draw_legend(
        &mut svg,
        legend,
        &grid,
        width,
        ((height - total) / 2.0).max(0.0),
        None,
        text.legend,
    );
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: 0,
        skipped: 0,
        hidden_back_faces: 0,
    }
}

/// Return the count of displayed items: the member segments of the displayed layers, plus one per
/// region triangle (2D) or face (3D) and one per box outline.
fn structure_count(plan: &StructurePlan<'_>, members: usize, layers: &[TrussRegionLayer]) -> usize {
    let mut plotted = plan.trusses.len() * members;
    if !layers.is_empty() {
        for layer in layers {
            let triangles: usize = layer
                .slices
                .iter()
                .map(|slice| {
                    if plan.dimension == 2 {
                        slice.filled_triangles.len()
                    } else {
                        slice.faces.len()
                    }
                })
                .sum();
            plotted += triangles + layer.boxes.len();
        }
    }
    plotted
}

/// Return the legend entries of the labeled region layers, in layer order: a patch in the layer
/// color and opacity for a layer with slices, an outlined rectangle for a layer with boxes only,
/// because the layer draws box edges. In a 3D view (`spatial`), the patch takes the mid tone and
/// edge tone of the shaded surface, as the scene legend draws a surface key.
fn region_legend_entries(layers: &[TrussRegionLayer], spatial: bool) -> Vec<LegendEntry> {
    layers
        .iter()
        .filter(|layer| !layer.label.is_empty())
        .map(|layer| LegendEntry {
            text: escape(&layer.label),
            handle: if layer.slices.is_empty() {
                Handle::Outline {
                    color: layer.color,
                    width: 2.0,
                    dashed: false,
                }
            } else if spatial {
                Handle::Patch {
                    fill: hex(crate::style::darker_color(layer.color, 0.8)),
                    opacity: layer.opacity,
                    stroke: Some(crate::style::darker_color(layer.color, 0.6)),
                }
            } else {
                Handle::Patch {
                    fill: hex(layer.color),
                    opacity: layer.opacity,
                    stroke: None,
                }
            },
        })
        .collect()
}

/// Draw the 2D structure figure on Cartesian axes with one screen scale.
///
/// Inputs: the validated plan, the figure inputs, and the validated region layers. Output: the SVG
/// figure in the paint order of [`truss_structure_with_regions_svg`].
/// One node movement: the node coordinates in the initial and in the optimized truss.
type NodeMovement = (Vec<f64>, Vec<f64>);

/// Return the node movements of [`TrussStructureOptions::show_node_movement`] with their color.
///
/// Output: one `(initial, optimized)` coordinate pair per marked node that moves by more than
/// 1e-9 of the largest coordinate span, and the neutral color, which no truss uses, so a movement
/// line never reads as a bar; `None` without the option, without an initial and an optimized
/// truss, or when no node moves.
fn node_movements(
    plan: &StructurePlan<'_>,
    style: &TrussStructureOptions,
) -> Option<(Vec<NodeMovement>, [u8; 3])> {
    if !style.show_node_movement {
        return None;
    }
    let find = |kind: TrussKind| plan.trusses.iter().find(|t| t.kind == kind);
    let (initial, optimized) = (find(TrussKind::Initial)?, find(TrussKind::Optimized)?);
    let tolerance = 1e-9 * largest_span(optimized.geometry.view());
    let pairs: Vec<NodeMovement> = plan
        .marked_nodes
        .iter()
        .map(|&node| {
            (
                initial.geometry.row(node).to_vec(),
                optimized.geometry.row(node).to_vec(),
            )
        })
        .filter(|(from, to)| {
            from.iter()
                .zip(to)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
                > tolerance
        })
        .collect();
    (!pairs.is_empty()).then_some((pairs, NEUTRAL_COLOR))
}

/// Return the groups of optimized nodes that lie at one point of a node-movement figure.
///
/// Output: for each group of two or more marked nodes of the optimized truss closer than
/// [`COINCIDENT_FRACTION`] of the largest coordinate span to the first node of the group, the
/// position of that node and the group size, in node order. Empty without node movements.
fn coincident_nodes(
    plan: &StructurePlan<'_>,
    style: &TrussStructureOptions,
) -> Vec<(Vec<f64>, usize)> {
    if node_movements(plan, style).is_none() {
        return Vec::new();
    }
    let Some(optimized) = plan.trusses.iter().find(|t| t.kind == TrussKind::Optimized) else {
        return Vec::new();
    };
    let tolerance = COINCIDENT_FRACTION * largest_span(optimized.geometry.view());
    let mut groups: Vec<(Vec<f64>, usize)> = Vec::new();
    for &node in &plan.marked_nodes {
        let point = optimized.geometry.row(node).to_vec();
        let near = |other: &Vec<f64>| {
            other
                .iter()
                .zip(&point)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
                < tolerance
        };
        match groups.iter_mut().find(|(first, _)| near(first)) {
            Some((_, count)) => *count += 1,
            None => groups.push((point, 1)),
        }
    }
    groups.retain(|(_, count)| *count > 1);
    groups
}

fn draw_plane(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    regions: &[TrussRegionLayer],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    let members = data.connectivity.len();
    let layers: Vec<(Option<Layer<'_>>, Layer<'_>)> = plan
        .trusses
        .iter()
        .map(|t| truss_layers(t, data.cross_section_areas, members, figure.column.scale()))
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
    // The region layers enter the ranges too: every box corner and slice triangle.
    for region in regions {
        for [lower, upper] in &region.boxes {
            points.push([lower[0], lower[1]]);
            points.push([upper[0], upper[1]]);
        }
        for slice in &region.slices {
            points.extend(slice.filled_triangles.iter().flatten().copied());
        }
    }
    let (x, y) = frame_ranges(&points, axes, !plan.supports.is_empty());
    let legend = if style.show_legend {
        let mut legend = legend_entries(
            plan,
            data,
            style,
            Handle::Line {
                color: NEUTRAL_COLOR,
                width: WALL_KEY_WIDTH,
                dash: None,
                marker: None,
                open: false,
            },
            figure.column.scale(),
            LegendText::Markup,
        );
        legend.extend(region_legend_entries(regions, false));
        legend
    } else {
        Vec::new()
    };
    let decor = Decor {
        legend,
        // Rows of two, so each truss has one row (undeformed, deformed), as in DesignOptPy.
        legend_columns: Some(2),
        colorbar_room: crate::truss_diagnostic::room_keys(&style.key_room, figure),
        equal_aspect: true,
        center_under_title: true,
        pad: false,
        axes: style.show_axes,
        // Without axes, no tick labels need a left band.
        left_margin: (!style.show_axes).then_some(24.0),
        items: "members",
        ..Decor::default()
    };
    let build = |y: Axis| -> Result<Canvas> {
        let canvas = Canvas::new(figure, axes, x, y, &decor)?;
        // The data area of a wide truss is lower than its room; a fitted figure drops the
        // difference.
        let blank = (canvas.room_height - canvas.height).floor();
        if style.fit_height && blank >= 1.0 {
            let fitted = FigureOptions {
                height: figure.height - blank as u32,
                ..figure.clone()
            };
            return Canvas::new(&fitted, axes, x, y, &decor);
        }
        Ok(canvas)
    };
    let mut canvas = build(y)?;
    // Optimized nodes at one point draw one marker. A label above the drawing states that their
    // markers overlap, and a dotted leader joins it to that marker, so the label names that one
    // marker and covers no bar or movement line.
    let groups = coincident_nodes(plan, style);
    // The pixel height of the label line above the highest node: half the widest bar, a gap of 3
    // pixels, and the text.
    let label_room = {
        let half_bar = layers
            .iter()
            .flat_map(|(back, front)| back.iter().chain([front]))
            .flat_map(|layer| layer.widths.iter().copied())
            .fold(0.0, f64::max)
            / 2.0;
        half_bar + 3.0 * figure.column.scale() + figure.legend_font_size
    };
    let top_node = layers
        .iter()
        .flat_map(|(back, front)| back.iter().chain([front]))
        .flat_map(|layer| layer.coordinates.column(1).to_vec())
        .fold(f64::NEG_INFINITY, f64::max);
    if !groups.is_empty() && axes.y_limits.is_none() {
        // The label lies inside the clipped data area, so the vertical range grows until the
        // label fits below its top. A larger range shrinks the scale, so a few passes converge.
        let mut y = y;
        for _ in 0..4 {
            let short = canvas.top - (canvas.point(0.0, top_node).1 - label_room);
            if short <= 0.0 {
                break;
            }
            y.high += (short + 1.0) * (y.high - y.low) / canvas.height;
            canvas = build(y)?;
        }
    }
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
    // The region layers lie below every truss: per layer, the slices, then the box outlines.
    for region in regions {
        let color = hex(region.color);
        for slice in &region.slices {
            if slice.filled_triangles.is_empty() {
                continue;
            }
            // One path with all triangles of the slice, opaque inside one translucent group, so
            // shared triangle edges leave no seams and overlaps do not darken.
            let mut path = String::new();
            for triangle in &slice.filled_triangles {
                let [a, b, c] = triangle.map(|point| canvas.point(point[0], point[1]));
                write!(
                    path,
                    "M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z",
                    a.0, a.1, b.0, b.1, c.0, c.1
                )
                .unwrap();
            }
            write!(
                canvas.svg,
                "<g opacity=\"{}\"><path d=\"{path}\" fill=\"{color}\" fill-rule=\"nonzero\" stroke=\"{color}\" stroke-width=\"{REGION_SEAM_WIDTH}\" stroke-linejoin=\"round\"/></g>",
                region.opacity
            )
            .unwrap();
        }
        let stroke = hex(line_color(region.color));
        for [lower, upper] in &region.boxes {
            let (x1, y1) = canvas.point(lower[0], lower[1]);
            let (x2, y2) = canvas.point(upper[0], upper[1]);
            write!(
                canvas.svg,
                "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y1:.3}L{x2:.3},{y2:.3}L{x1:.3},{y2:.3}Z\" stroke=\"{stroke}\" stroke-width=\"{REGION_BOX_WIDTH}\" stroke-linejoin=\"miter\" fill=\"none\"/>"
            )
            .unwrap();
        }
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
    let numbered = plan
        .trusses
        .iter()
        .any(|truss| truss.options.show_node_numbers);
    for &(node, filled) in &plan.supports {
        let (px, py) = canvas.point(reference[[node, 0]], reference[[node, 1]]);
        support_svg(
            &mut canvas.svg,
            px,
            py,
            filled,
            filled && plan.wall_pins,
            numbered,
        );
    }
    for (index, &pull) in plan.arrows.pulls.iter().enumerate() {
        let start = plan.arrows.starts.row(index);
        let end = plan.arrows.ends.row(index);
        let start = canvas.point(start[0], start[1]);
        let end = canvas.point(end[0], end[1]);
        load_arrow_svg(&mut canvas.svg, start, end, pull);
    }
    let movements = node_movements(plan, style);
    // Node-marker radius of the displayed layer of the initial and of the optimized truss.
    let marker_of = |kind: TrussKind| {
        plan.trusses
            .iter()
            .zip(&layers)
            .find(|(truss, _)| truss.kind == kind)
            .and_then(|(_, (_, front))| front.marker_radius)
            .unwrap_or(0.0)
    };
    for (truss, (_, front)) in plan.trusses.iter().zip(&layers) {
        // The movement lines lie above the initial truss and below the optimized truss. Each line
        // stops at the edge of the node markers at its ends, so its casing cuts no marker: the
        // whole markers give the line its direction, from the initial to the optimized node.
        if truss.kind == TrussKind::Optimized
            && let Some((pairs, color)) = &movements
        {
            let width = MOVEMENT_WIDTH * figure.column.scale();
            let casing = width + 2.0 * MOVEMENT_CASING * figure.column.scale();
            let ends = [
                marker_of(TrussKind::Initial) + casing / 2.0,
                marker_of(TrussKind::Optimized) + casing / 2.0,
            ];
            for (from, to) in pairs {
                let (x1, y1) = canvas.point(from[0], from[1]);
                let (x2, y2) = canvas.point(to[0], to[1]);
                let length = (x2 - x1).hypot(y2 - y1);
                if length <= ends[0] + ends[1] {
                    continue;
                }
                let (ux, uy) = ((x2 - x1) / length, (y2 - y1) / length);
                let (x1, y1) = (x1 + ux * ends[0], y1 + uy * ends[0]);
                let (x2, y2) = (x2 - ux * ends[1], y2 - uy * ends[1]);
                write!(
                    canvas.svg,
                    "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"#ffffff\" stroke-width=\"{casing:.2}\" fill=\"none\"/><path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{}\" stroke-width=\"{width:.2}\" fill=\"none\"/>",
                    hex(*color)
                )
                .unwrap();
            }
        }
        draw_plane_layer(
            &mut canvas,
            front,
            data.connectivity,
            &plan.marked_nodes,
            true,
        );
    }
    if !groups.is_empty() {
        let size = figure.legend_font_size;
        let scale = figure.column.scale();
        let label_y = canvas.point(0.0, top_node).1 - label_room + 0.5 * size;
        let radius = marker_of(TrussKind::Optimized);
        // Dots of one line width with gaps of two, so the leader does not read as a solid
        // movement line of the same width.
        let width = MOVEMENT_WIDTH * scale;
        for (point, count) in groups {
            let (x, y) = canvas.point(point[0], point[1]);
            write!(
                canvas.svg,
                "<path d=\"M{x:.3},{:.3}L{x:.3},{:.3}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-dasharray=\"{width:.2},{:.2}\" fill=\"none\"/>",
                label_y + 0.5 * size,
                y - radius - 1.0 * scale,
                hex(NEUTRAL_COLOR),
                2.0 * width
            )
            .unwrap();
            // The label keeps its whole text inside the data area: near a side of the plot it
            // moves inward, and the leader still meets it, because the node lies below the text.
            // A label wider than the data area stays inside the figure. It is drawn outside the
            // clipped data group, so no part of it is cut.
            let text = format!("{count} node markers overlap");
            let half = crate::fonts::text_width(&text, size) / 2.0;
            let (low, high) = (canvas.left + half, canvas.left + canvas.width - half);
            let center = if low <= high {
                x.clamp(low, high)
            } else {
                x.clamp(half, (canvas.figure_width - half).max(half))
            };
            canvas.svg.push_str("</g>");
            centered_label(&mut canvas.svg, center, label_y, &text, NEUTRAL_COLOR, size);
            canvas.svg.push_str("<g clip-path=\"url(#data)\">");
        }
    }
    for (truss, (_, front)) in plan.trusses.iter().zip(&layers) {
        if truss.options.show_node_numbers {
            for &node in &plan.marked_nodes {
                let c = front.coordinates;
                let (x, y) = canvas.point(c[[node, 0]], c[[node, 1]]);
                crate::scene::node_number(
                    &mut canvas.svg,
                    x,
                    y,
                    &node.to_string(),
                    figure.text_font_size,
                );
            }
        }
        if !truss.options.show_bar_numbers {
            continue;
        }
        let text_style = &truss.options.bar_number_options;
        let size = text_style.fontsize.unwrap_or(figure.text_font_size);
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
    // A structure figure omits nothing, so it writes no count note.
    Ok(canvas.finish(structure_count(plan, members, regions), 0))
}

/// Return the automatic or explicit 2D ranges of the drawn points.
///
/// A support needs more room than a node marker. Explicit limits replace the margin.
fn frame_ranges(points: &[[f64; 2]], axes: &AxesOptions, supports: bool) -> (Axis, Axis) {
    let bounds = |axis: usize| {
        points
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| {
                (low.min(p[axis]), high.max(p[axis]))
            })
    };
    let (x_low, x_high) = bounds(0);
    let (y_low, y_high) = bounds(1);
    let fraction = if supports {
        0.12
    } else {
        FRAME_MARGIN_FRACTION
    };
    let margin = fraction * (x_high - x_low).max(y_high - y_low);
    let padded = |low: f64, high: f64| {
        let (lower, upper) = (low - margin, high + margin);
        if lower.is_finite() && upper.is_finite() {
            [lower, upper]
        } else {
            [low, high]
        }
    };
    (
        Axis::from_values(padded(x_low, x_high).into_iter(), axes.x_limits),
        Axis::from_values(padded(y_low, y_high).into_iter(), axes.y_limits),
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
    // A patterned line has flat ends, so its gaps stay open; a solid result line has round ends.
    let pattern = |width: f64| match layer.pattern.dash_array(width) {
        Some(dash) => format!(" stroke-dasharray=\"{dash}\""),
        None if result => " stroke-linecap=\"round\"".to_string(),
        None => String::new(),
    };
    let c = layer.coordinates;
    for (&[a, b], &width) in connectivity.iter().zip(&layer.widths) {
        let (x1, y1) = canvas.point(c[[a, 0]], c[[a, 1]]);
        let (x2, y2) = canvas.point(c[[b, 0]], c[[b, 1]]);
        write!(
            canvas.svg,
            "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"{} fill=\"none\"/>",
            pattern(width)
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
pub(crate) fn load_arrow_svg(svg: &mut String, start: (f64, f64), end: (f64, f64), pull: bool) {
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

/// Build the 3D scene of the structure figure: the truss layers, member numbers, wall, load
/// arrows, and region layers.
///
/// Inputs: the validated plan, the figure inputs, the validated region layers, and the figure
/// options (their text size styles the member numbers). Output: the scene, whose legend holds the
/// entries of the labeled region layers only, and one label style per scene label.
fn spatial_scene(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    regions: &[TrussRegionLayer],
    figure: &FigureOptions,
) -> (Scene3d, Vec<SceneLabelStyle>) {
    let members = data.connectivity.len();
    let point = |c: &Array2<f64>, node: usize| [c[[node, 0]], c[[node, 1]], c[[node, 2]]];
    let mut scene = Scene3d {
        axis_limits: style.scene_limits,
        ..Scene3d::default()
    };
    // One text style per scene label, so each truss keeps its own member-number style.
    let mut label_styles = Vec::new();
    for truss in &plan.trusses {
        let (back, front) = truss_layers(
            truss,
            data.cross_section_areas,
            members,
            figure.column.scale(),
        );
        // The undeformed truss under a deformed one is reference geometry.
        let layers = back
            .iter()
            .map(|layer| (layer, LineLayer::ReferenceShape))
            .chain([(&front, LineLayer::Data)]);
        for (layer, line_layer) in layers {
            for (&[a, b], &width) in data.connectivity.iter().zip(&layer.widths) {
                scene.lines.push(Line3d {
                    points: [point(layer.coordinates, a), point(layer.coordinates, b)],
                    color: layer.color,
                    width,
                    pattern: layer.pattern,
                    opacity: 1.0,
                    layer: line_layer,
                });
            }
            if let Some(radius) = layer.marker_radius {
                scene
                    .points
                    .extend(plan.marked_nodes.iter().map(|&node| Point3d {
                        position: point(layer.coordinates, node),
                        color: layer.color,
                        radius,
                        opacity: 1.0,
                        marker: SceneMarker::Disc,
                        role: PointRole::Mark,
                    }));
            }
        }
        if truss.options.show_node_numbers {
            for &node in &plan.marked_nodes {
                scene.labels.push(Label3d {
                    position: point(front.coordinates, node),
                    text: node.to_string(),
                });
                label_styles.push(SceneLabelStyle::node(figure.text_font_size));
            }
        }
        if truss.options.show_bar_numbers {
            let text_style = &truss.options.bar_number_options;
            let label_style = SceneLabelStyle {
                font_size: text_style.fontsize.unwrap_or(figure.text_font_size),
                color: text_style.color.unwrap_or(NEUTRAL_COLOR),
                chip: text_style.bbox,
                node_number: false,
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
    if let Some((pairs, color)) = node_movements(plan, style) {
        let width = MOVEMENT_WIDTH * figure.column.scale();
        for (from, to) in pairs {
            scene.lines.push(Line3d {
                points: [[from[0], from[1], from[2]], [to[0], to[1], to[2]]],
                color,
                width,
                pattern: LinePattern::Solid,
                opacity: 1.0,
                layer: LineLayer::Data,
            });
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
                closed_surface: false,
            });
        }
        for edge in 0..4 {
            scene.lines.push(Line3d {
                points: [corners[edge], corners[(edge + 1) % 4]],
                color: NEUTRAL_COLOR,
                width: WALL_EDGE_WIDTH,
                pattern: LinePattern::Solid,
                opacity: 1.0,
                layer: LineLayer::Data,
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
                opacity: 1.0,
                layer: LineLayer::Data,
            });
        }
    }
    // The region layers: slice faces without edge lines, and twelve edges per box. A closed
    // slice surface keeps its mark, so the renderer skips its back faces.
    for region in regions {
        for slice in &region.slices {
            scene
                .triangles
                .extend(slice.faces.iter().map(|face| Triangle3d {
                    points: face.map(|vertex| slice.vertices[vertex]),
                    color: region.color,
                    opacity: region.opacity,
                    closed_surface: slice.closed_surface,
                }));
        }
        for [lower, upper] in &region.boxes {
            scene
                .lines
                .extend(box_edges_3d(lower, upper).into_iter().map(|points| Line3d {
                    points,
                    color: region.color,
                    width: REGION_BOX_WIDTH,
                    pattern: LinePattern::Solid,
                    opacity: 1.0,
                    layer: LineLayer::Data,
                }));
        }
        if !region.label.is_empty() {
            scene.legend.push(SceneLegendEntry {
                label: region.label.clone(),
                color: region.color,
                symbol: if region.slices.is_empty() {
                    SceneSymbol::Line
                } else {
                    SceneSymbol::Surface
                },
                count: false,
            });
        }
    }
    (scene, label_styles)
}

/// Draw the 3D structure figure as a scene.
///
/// Inputs: the validated plan, the figure inputs, and the validated region layers. Output: the
/// SVG figure of the scene renderer with the counts of [`truss_structure_with_regions_svg`].
fn draw_spatial(
    plan: &StructurePlan<'_>,
    data: &TrussStructureData<'_>,
    style: &TrussStructureOptions,
    regions: &[TrussRegionLayer],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    let members = data.connectivity.len();
    let (mut scene, label_styles) = spatial_scene(plan, data, style, regions, figure);
    let reference = plan.reference();
    let numbered = plan
        .trusses
        .iter()
        .any(|truss| truss.options.show_node_numbers);
    let supports = plan
        .supports
        .iter()
        .map(|&(node, filled)| SceneSupport {
            position: [
                reference[[node, 0]],
                reference[[node, 1]],
                reference[[node, 2]],
            ],
            filled,
            sideways: filled && plan.wall_pins,
            numbered,
        })
        .collect();
    // The truss and region entries keep the keys of the figure: a box layer is an outline, which no
    // scene symbol draws, so the region entries replace those of the scene legend.
    scene.legend.clear();
    let legend = if style.show_legend {
        let mut legend = legend_entries(
            plan,
            data,
            style,
            wall_patch(style.camera.as_ref()),
            figure.column.scale(),
            LegendText::Markup,
        );
        legend.extend(region_legend_entries(regions, true));
        legend
    } else {
        Vec::new()
    };
    let plotted = structure_count(plan, members, regions);
    let camera = style.camera.clone().unwrap_or_default();
    let mut plot = render_scene(
        &scene,
        &camera,
        figure,
        axes,
        SceneRenderExtras {
            legend,
            colorbar_room: crate::truss_diagnostic::room_keys(&style.key_room, figure),
            // A structure figure omits nothing, so it writes no count note.
            count_note: Some(String::new()),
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
/// degrees around `k`, the arrowhead geometry of the Matplotlib 3D `quiver`.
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
pub(crate) struct LoadArrows {
    /// Zero-based indices of the nodes with a nonzero load, in increasing order.
    pub(crate) loaded: Vec<usize>,
    /// Tail of each arrow, one row per loaded node.
    pub(crate) starts: Array2<f64>,
    /// Head of each arrow; `ends - starts` is parallel to the load.
    pub(crate) ends: Array2<f64>,
    /// True where the arrow pulls on its node (starts at the node) instead of pushing (ends there).
    pub(crate) pulls: Vec<bool>,
}

/// Return the geometry of the load arrows: which nodes, where each arrow starts and ends, and
/// whether it pulls.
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
pub(crate) fn load_arrows(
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

/// Return which pushing load arrows would lie along a bar of their node.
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

/// Return the extent of the support wall along each axis parallel to the wall plane.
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

/// Map the member areas linearly to display line widths.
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
