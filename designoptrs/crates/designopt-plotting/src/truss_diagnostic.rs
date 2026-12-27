// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Truss diagram of supplied geometry and finite-element results; the theory is on [`truss_diagnostic_svg`].

use crate::diagnostic::label_check;
use crate::frame::{
    Colorbar, HOLLOW_CORE_FACTOR, HOLLOW_WIDTH_FACTOR, Handle, LegendEntry, line_color, number,
    scalar_key,
};
use crate::scene::{SceneRenderExtras, render_scene};
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::{
    AxesOptions, Axis, Camera3d, FigureOptions, Label3d, Line3d, LineLayer, LinePattern, Point3d,
    PointRole, Result, Scene3d, SceneMarker, SvgPlot, escape, invalid,
};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Radius, in pixels, of the open circle that [`TrussPlotOptions::mark_zero`] draws.
const ZERO_MARKER_RADIUS: f64 = 3.5;

/// Share of the figure height that the color key of a 3D truss scene takes at most.
const KEY_SHARE_3D: f64 = 0.6;

/// Return the count note of a truss diagram, or an empty note when every member has a response.
/// Members without a finite response are drawn as dotted lines, so the note counts them as
/// "response unavailable", not as omitted.
fn member_note(members: usize, unavailable: usize) -> String {
    if unavailable == 0 {
        return String::new();
    }
    format!("bars shown: {members}; response unavailable: {unavailable}")
}

/// Share of the largest finite response magnitude up to which a response counts as zero: rounding
/// noise of a zero-force member, which gets no compression cue.
const ZERO_RESPONSE_TOLERANCE: f64 = 1e-6;

/// Line style of the members with a negative response, which is compression for axial forces
/// with tension positive ([`TrussPlotOptions::compression_style`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompressionStyle {
    /// An outline in the member color around a white core. The line is 2.5 times as wide as the
    /// solid line of the same member, and its core 1.05 times. This is the default.
    #[default]
    Hollow,
    /// Dashes three line widths long, two widths apart, as [`LinePattern::Dashed`].
    Dashed,
    /// A solid line, as for the other members: no cue.
    Solid,
}

impl CompressionStyle {
    /// Return the interface name of the style: `"hollow"`, `"dashed"`, or `"solid"`.
    /// [`CompressionStyle::from_name`] reads the name back.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hollow => "hollow",
            Self::Dashed => "dashed",
            Self::Solid => "solid",
        }
    }

    /// Return the style that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["hollow", "dashed", "solid"]) {
            Some("hollow") => Some(Self::Hollow),
            Some("dashed") => Some(Self::Dashed),
            Some("solid") => Some(Self::Solid),
            _ => None,
        }
    }
}

/// Borrowed geometry and supplied results of a truss diagram.
pub struct TrussData<'a> {
    /// Node coordinates: one finite row per node, with two or three columns. At most
    /// [`FigureOptions::max_points`] rows.
    pub node_positions: ArrayView2<'a, f64>,
    /// Zero-based node indices of the two ends of each member. The ends are distinct and in
    /// range. At most [`FigureOptions::max_points`] members.
    pub connectivity: &'a [[usize; 2]],
    /// Cross-section areas, one positive finite value per member. They set the stroke widths (see
    /// [`TrussPlotOptions::minimum_linewidth`]). `None` draws every member at
    /// [`TrussPlotOptions::maximum_linewidth`].
    pub cross_section_areas: Option<&'a [f64]>,
    /// Member responses, one value per member, such as axial stresses. They set the member colors.
    /// A NaN or infinite value marks a member without a response: it is drawn as a dotted grey
    /// line and counted in [`SvgPlot::skipped`]. `None` draws every member in the style color.
    pub element_response: Option<&'a [f64]>,
    /// Node displacements: finite, with the shape of `node_positions`. `Some` draws the deformed
    /// truss over the undeformed reference.
    pub node_displacements: Option<ArrayView2<'a, f64>>,
}

/// Line style of one truss layer. A `None` field keeps the default of the layer.
///
/// A truss has a displayed layer and, with displacements, an undeformed reference layer. The
/// options hold one shared style (`truss_options`) and one style per layer (`undeformed_options`,
/// `deformed_options`). For each field, the layer value wins over the shared value, and the
/// shared value wins over the layer default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrussLineStyle {
    /// Stroke color. A light color ([`crate::style::is_light_color`]) is drawn with its channels
    /// scaled by 0.8, in the member lines, the legend lines, and the scene lines. With member
    /// responses, a member with a finite response keeps its response color, so this color then
    /// applies only to the undeformed reference.
    pub color: Option<[u8; 3]>,
    /// Stroke width in pixels, finite, in (0, 32]. It replaces the area-scaled widths of the
    /// layer. On the displayed layer, it also removes the "smallest area" and "largest area"
    /// legend keys, because the widths no longer show areas.
    pub linewidth: Option<f64>,
    /// Stroke pattern: solid, dashed ("6 4"), or dotted ("1.5 3"). In a 3D scene, the pattern
    /// also sets the draw order of the layer: a dashed segment is a reference and is drawn below
    /// the data (see [`LinePattern::Dashed`]).
    pub linestyle: Option<LinePattern>,
}

impl TrussLineStyle {
    /// Return this style with each `None` field taken from `shared`.
    ///
    /// A field that both styles leave `None` stays `None`, so the caller applies the layer
    /// default.
    pub(crate) fn over_shared(&self, shared: &Self) -> Self {
        Self {
            color: self.color.or(shared.color),
            linewidth: self.linewidth.or(shared.linewidth),
            linestyle: self.linestyle.or(shared.linestyle),
        }
    }
}

/// Text style of the member numbers ("bar numbers") of a truss diagram.
#[derive(Clone, Debug, PartialEq)]
pub struct TrussTextStyle {
    /// Font size in pixels, finite, in (0, 64]. In a 3D scene, the test that leaves out
    /// overlapping labels uses this size. Default: `None`, which uses
    /// [`FigureOptions::text_font_size`].
    pub fontsize: Option<f64>,
    /// Text color. A light color ([`crate::style::is_light_color`]) is drawn with its channels
    /// scaled by 0.6, with and without the chip. Default: `None`, which uses
    /// [`NEUTRAL_COLOR`](crate::style::NEUTRAL_COLOR).
    pub color: Option<[u8; 3]>,
    /// Draw a white chip (rounded box, opacity 0.92) behind the text, so the member line does not
    /// cross the number. Without the chip, the text has no box and no halo. Default: `true`.
    pub bbox: bool,
}

impl Default for TrussTextStyle {
    /// Use the defaults stated on each field.
    fn default() -> Self {
        Self {
            fontsize: None,
            color: None,
            bbox: true,
        }
    }
}

/// Drawing choices of [`truss_diagnostic_svg`]. They change the display, never the supplied
/// results.
#[derive(Clone, Debug)]
pub struct TrussPlotOptions {
    /// Finite display magnification `s` of the displacements: the deformed truss shows
    /// `node_positions + s * node_displacements`. Zero shows the undeformed shape. Default: `1.0`.
    pub deformation_scale: f64,
    /// Stroke width, in pixels, of the smallest area, in (0, `maximum_linewidth`]. The widths then
    /// grow linearly with the area up to `maximum_linewidth`. `None` makes the widths
    /// proportional to the area, with the largest area at `maximum_linewidth` and a display floor
    /// of 1.5 pixels (or `maximum_linewidth`, when smaller). Used only with unequal areas.
    /// Default: `None`.
    pub minimum_linewidth: Option<f64>,
    /// Stroke width, in pixels, of the largest area, finite, in (0, 32]. Equal areas, and a truss
    /// without areas, use this width for every member. Default: `6.0`.
    pub maximum_linewidth: f64,
    /// Write one-based member numbers at the midpoints of the displayed members, also of a member
    /// without a finite response. Default: `false`.
    pub show_bar_numbers: bool,
    /// Number each joint by its zero-based row in the node array. Use for small trusses. Default: `false`.
    pub show_node_numbers: bool,
    /// Draw a marker at each displayed node: radius 2.8 pixels in 2D, and
    /// `max(maximum_linewidth / 2 + 1, 3.2)` pixels in 3D, so a node stays visible at its member
    /// ends. Default: `true`.
    pub node_markers: bool,
    /// Label of the response color key: the response name and its units. Default:
    /// `"member response"`.
    pub response_label: String,
    /// Label of the member areas with units, such as "area (mm^2)". With unequal areas, the two
    /// width keys read "smallest area (mm²): 1.07" and "largest area (mm²): 3.81". Default:
    /// `"area"`.
    pub area_label: String,
    /// Color-key limits `(low, high)`, finite, with `low < high`. Responses outside the limits
    /// take the end colors (they saturate), and a note says so. `None` uses the range of the
    /// finite responses. Default: `None`.
    pub response_limits: Option<(f64, f64)>,
    /// Camera of a 3D view. `None` draws two-column nodes on 2D Cartesian axes named by
    /// [`AxesOptions::x_label`] and `y_label`, and three-column nodes as a 3D scene with the
    /// default camera. `Some` draws a 3D scene with this camera, also for a plane truss (for
    /// example an oblique view). Default: `None`.
    pub camera: Option<Camera3d>,
    /// Coordinate ranges `[x, y, z]`, each finite and ordered `[low, high]`, that the box of a 3D
    /// scene covers besides the drawn primitives. Panels that pass the same ranges, each covering
    /// its own primitives, get one box and so one scale, such as the deformation and response
    /// panels of one truss. Not used on 2D axes. Default: `None`, which fits the box to the drawn
    /// primitives.
    pub scene_limits: Option<[[f64; 2]; 3]>,
    /// Line style shared by the undeformed and the deformed layer. A field of
    /// `undeformed_options` or `deformed_options` wins over the same field here. Default: every
    /// field `None`.
    pub truss_options: TrussLineStyle,
    /// Line style of the undeformed layer, over `truss_options`. This layer is the displayed truss
    /// without displacements, and the reference with displacements (see [`truss_diagnostic_svg`]
    /// for the layer defaults). Default: every field `None`.
    pub undeformed_options: TrussLineStyle,
    /// Line style of the deformed layer, over `truss_options`. Used only with displacements, where
    /// this layer is the displayed truss. Default: every field `None`.
    pub deformed_options: TrussLineStyle,
    /// Text style of the member numbers, in 2D and in 3D. Used only with `show_bar_numbers`.
    /// Default: [`TrussTextStyle::default()`].
    pub bar_number_options: TrussTextStyle,
    /// Line style of the displayed members with a negative response, which is compression for
    /// axial forces with tension positive. The style is a second cue for the sign, because both
    /// ends of the diverging map are dark and look alike in grayscale. A hollow member is 2.5
    /// times as wide as a solid member of the same area, so compare widths only between members
    /// of one sign; the area keys show solid widths. In a 3D scene, the outline and the core of a
    /// hollow member are one primitive of the depth sort. A response within 1e-6 times the
    /// largest finite magnitude counts as zero and keeps the pattern of the displayed layer. An
    /// explicit `linestyle` of the displayed layer replaces this choice. Default:
    /// [`CompressionStyle::Hollow`].
    pub compression_style: CompressionStyle,
    /// Draw an open circle with a dark grey outline at the midpoint of each displayed member
    /// whose response counts as zero (within 1e-6 times the largest finite magnitude), such as a
    /// zero-force bar: white inside on 2D axes, and a ring without fill in a 3D scene, so it hides
    /// no member behind it. The diverging map is grey near zero, so a small response and a zero
    /// response look alike; the circle marks the zeros. Use it for forces and stresses, not for a
    /// quantity whose small values matter, such as the geometric strain. Default: `false`.
    pub mark_zero: bool,
    /// Add two legend keys that name the line styles of the signs: "tension" (solid) and
    /// "compression" (`compression_style`), in the end colors of the color key. They are drawn
    /// only when some member has the compression cue. Set `false` when a shared figure key names
    /// the styles. Default: `true`.
    pub sign_key: bool,
    /// Response ranges `(low, high)` and labels of color keys whose room the figure keeps right of
    /// the truss without drawing them. The room is that of the widest of these keys and the drawn
    /// key. The panels of a figure grid with different keys pass each other's keys, so their
    /// drawings take one offset in their cells. Default: empty.
    pub key_room: Vec<((f64, f64), String)>,
}

/// Return the color keys of `rooms`, each a response range and a label, for a reserved key room
/// ([`TrussPlotOptions::key_room`], [`crate::TrussStructureOptions::key_room`]).
pub(crate) fn room_keys(rooms: &[((f64, f64), String)], figure: &FigureOptions) -> Vec<Colorbar> {
    rooms
        .iter()
        .map(|((low, high), label)| {
            let (axis, map) = scalar_key([*low, *high].into_iter(), None);
            Colorbar {
                axis,
                label: figure.text().markup(label),
                map,
                integer: false,
                data: None,
                bands: None,
            }
        })
        .collect()
}

impl Default for TrussPlotOptions {
    /// Use the defaults stated on each field.
    fn default() -> Self {
        Self {
            deformation_scale: 1.0,
            minimum_linewidth: None,
            maximum_linewidth: 6.0,
            show_bar_numbers: false,
            show_node_numbers: false,
            node_markers: true,
            response_label: "member response".into(),
            area_label: "area".into(),
            response_limits: None,
            camera: None,
            scene_limits: None,
            truss_options: TrussLineStyle::default(),
            undeformed_options: TrussLineStyle::default(),
            deformed_options: TrussLineStyle::default(),
            bar_number_options: TrussTextStyle::default(),
            compression_style: CompressionStyle::Hollow,
            mark_zero: false,
            sign_key: true,
            key_room: Vec::new(),
        }
    }
}

/// Draw a truss diagram: member responses as colors, areas as widths, and the deformed shape over
/// the undeformed reference.
///
/// The diagram displays supplied finite-element results; it performs no structural analysis.
/// Stroke widths show the cross-section areas. Member colors show the responses on a color key:
/// responses with both signs, such as tension and compression, use a diverging map centered at
/// zero (blue negative, grey zero, ochre positive); one-signed responses use a light-to-dark blue
/// ramp. The deformed shape is magnified by `style.deformation_scale`, so small displacements
/// become visible; the magnification does not change the supplied results. A plane truss
/// (two-column nodes, no camera) is drawn on Cartesian axes with one screen scale, so its axes,
/// ticks, and color key match [`truss_svg`](crate::truss_svg). Every other truss is a 3D scene,
/// drawn as by [`scene3d_svg`](crate::scene3d_svg).
///
/// # Layers
///
/// Without displacements, the undeformed layer is the displayed truss. With displacements, the
/// deformed layer is the displayed truss, and the undeformed layer is the reference. The layer
/// defaults are area-scaled widths and solid lines for the displayed truss, in `BLUE` without
/// displacements and in `NEUTRAL_COLOR` with them (blue would read as a negative response), and
/// `PHASE_COLOR`, 0.75 times the widest displayed member, and dotted lines for the reference;
/// dotted, because dashes can mark compression. [`TrussLineStyle`] fields
/// replace these defaults. With responses, a member with a finite response keeps its response
/// color, so a style color applies only to the reference. A member without a finite response is
/// a dotted grey line: 1.2 pixels in 2D, and 2.2 pixels in 3D, where it sorts with the data so
/// other members do not hide it. Members with a negative response are hollow by default
/// ([`TrussPlotOptions::compression_style`]). Dashes of a member grow with its width (dash three
/// widths, gap two widths, square ends), so wide members keep visible gaps.
///
/// # Legend and counts
///
/// With displacements, the legend names the reference ("undeformed") and the displayed truss
/// ("deformed, displacement × s"). These keys copy the effective styles; the key of the displayed
/// truss is 3 pixels wide when no width is set. "tension" and "compression" keys name the sign
/// styles (see [`TrussPlotOptions::sign_key`]). With unequal areas and no explicit width of the displayed truss, two keys
/// show the widths of the smallest and the largest area. A "response unavailable (k)" key counts
/// the members without a finite response. In the returned [`SvgPlot`], `plotted` counts the
/// members with a finite response (every member without responses), and `skipped` counts the
/// members without one. Reference segments, markers, and member numbers are not counted.
///
/// # Errors
///
/// Returns `InvalidInput`, and no figure, when:
/// - `figure` or `axes` is invalid;
/// - `style.response_label` or `style.area_label` is longer than 4096 bytes or holds a
///   character that XML forbids;
/// - a line width of a used style (`deformed_options` only with displacements) is not finite or
///   lies outside (0, 32];
/// - with `show_bar_numbers`, the member-number font size is not finite or lies outside (0, 64];
/// - `data` does not satisfy the domains of [`TrussData`], `deformation_scale` is not finite,
///   `maximum_linewidth` lies outside (0, 32], or `minimum_linewidth` lies outside
///   (0, `maximum_linewidth`];
/// - `style.response_limits` are not finite and strictly increasing;
/// - in a 3D scene, `style.scene_limits` that are not finite and ordered;
/// - the magnified deformed coordinates overflow;
/// - the figure does not fit `figure`, or a 3D scene holds more than `figure.max_points`
///   primitives (members, references, markers, and member numbers).
///
/// # Examples
///
/// ```
/// use designopt_plotting::{
///     AxesOptions, FigureOptions, TrussData, TrussPlotOptions, truss_diagnostic_svg,
/// };
/// use ndarray::array;
///
/// // A triangle of three members; the third member has no response.
/// let nodes = array![[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]];
/// let members = [[0, 1], [1, 2], [2, 0]];
/// let stresses = [12.0, -8.0, f64::NAN];
/// let data = TrussData {
///     node_positions: nodes.view(),
///     connectivity: &members,
///     cross_section_areas: None,
///     element_response: Some(&stresses),
///     node_displacements: None,
/// };
/// let style = TrussPlotOptions::default();
/// let (figure, axes) = (FigureOptions::default(), AxesOptions::default());
/// let plot = truss_diagnostic_svg(&data, &style, &figure, &axes)?;
/// assert_eq!((plot.plotted, plot.skipped), (2, 1));
/// # Ok::<(), designopt_plotting::DesignOptError>(())
/// ```
pub fn truss_diagnostic_svg(
    data: &TrussData<'_>,
    style: &TrussPlotOptions,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    label_check(&style.response_label)?;
    label_check(&style.area_label)?;
    // Only the styles of drawn layers and labels are checked, as in `truss_structure_svg`.
    let used_layers = [
        Some(&style.truss_options),
        Some(&style.undeformed_options),
        data.node_displacements
            .is_some()
            .then_some(&style.deformed_options),
    ];
    if used_layers.iter().flatten().any(|layer| {
        layer
            .linewidth
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 32.0)
    }) {
        return Err(invalid("truss line width must lie in (0,32]"));
    }
    if style.show_bar_numbers
        && style
            .bar_number_options
            .fontsize
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 64.0)
    {
        return Err(invalid("truss label font size must lie in (0,64]"));
    }
    if !(2..=3).contains(&data.node_positions.ncols())
        || data.node_positions.nrows() > figure.max_points
        || data.connectivity.len() > figure.max_points
        || data.node_positions.iter().any(|v| !v.is_finite())
        || !style.deformation_scale.is_finite()
        || !style.maximum_linewidth.is_finite()
        || style.maximum_linewidth <= 0.0
        || style.maximum_linewidth > 32.0
        || style
            .minimum_linewidth
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > style.maximum_linewidth)
        || data.cross_section_areas.is_some_and(|v| {
            v.len() != data.connectivity.len() || v.iter().any(|v| !v.is_finite() || *v <= 0.0)
        })
        || data
            .element_response
            .is_some_and(|v| v.len() != data.connectivity.len())
        || data.node_displacements.is_some_and(|d| {
            d.dim() != data.node_positions.dim() || d.iter().any(|v| !v.is_finite())
        })
        || data
            .connectivity
            .iter()
            .any(|m| m[0] == m[1] || m.iter().any(|&i| i >= data.node_positions.nrows()))
    {
        return Err(invalid(
            "truss diagram requires bounded matching finite geometry, valid members, positive areas, and valid stroke widths",
        ));
    }
    if style
        .response_limits
        .is_some_and(|(a, b)| !a.is_finite() || !b.is_finite() || a >= b)
    {
        return Err(invalid(
            "response limits must be finite and strictly increasing",
        ));
    }
    let original: Vec<[f64; 3]> = data
        .node_positions
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], if r.len() == 3 { r[2] } else { 0.0 }])
        .collect();
    let mut deformed = original.clone();
    if let Some(d) = data.node_displacements {
        for (i, p) in deformed.iter_mut().enumerate() {
            for j in 0..d.ncols() {
                p[j] += style.deformation_scale * d[[i, j]];
            }
        }
    }
    if deformed.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("scaled deformed truss coordinates overflowed"));
    }
    let areas = Axis::from_values(
        data.cross_section_areas
            .into_iter()
            .flat_map(|v| v.iter().copied()),
        None,
    );
    let area_max = data
        .cross_section_areas
        .and_then(|v| v.iter().copied().reduce(f64::max))
        .unwrap_or(1.0);
    let all_equal = data
        .cross_section_areas
        .is_none_or(|v| v.first().is_none_or(|first| v.iter().all(|a| a == first)));
    let response_values = data.element_response.unwrap_or(&[]);
    let (responses, map) = scalar_key(response_values.iter().copied(), style.response_limits);
    // Stroke width of each member: equal areas use the maximum width; otherwise widths follow the
    // areas, linearly from `minimum_linewidth`, or in proportion to the largest area.
    let width_of = |i: usize| -> f64 {
        if all_equal {
            style.maximum_linewidth
        } else if let Some(min) = style.minimum_linewidth {
            min + (style.maximum_linewidth - min)
                * areas.fraction(
                    data.cross_section_areas
                        .expect("areas exist for unequal areas")[i],
                )
        } else {
            (style.maximum_linewidth
                * (data
                    .cross_section_areas
                    .expect("areas exist for unequal areas")[i]
                    / area_max))
                .max(style.maximum_linewidth.min(1.5))
                .min(style.maximum_linewidth)
        }
    };
    // Effective layer styles: a layer field wins over the shared field, which wins over the
    // layer default. With a displacement, the deformed layer is the displayed truss and the
    // undeformed layer is the reference; without one, the undeformed layer is displayed.
    let undeformed_style = style.undeformed_options.over_shared(&style.truss_options);
    let deformed_style = style.deformed_options.over_shared(&style.truss_options);
    let (displayed, displayed_color) = if data.node_displacements.is_some() {
        (&deformed_style, NEUTRAL_COLOR)
    } else {
        (&undeformed_style, BLUE)
    };
    // The undeformed reference, drawn only with a displacement.
    let reference_color = undeformed_style.color.unwrap_or(PHASE_COLOR);
    let reference_width = undeformed_style.linewidth.unwrap_or(
        crate::truss_structure::REFERENCE_WIDTH_FACTOR
            * displayed.linewidth.unwrap_or(style.maximum_linewidth),
    );
    let reference_pattern = undeformed_style.linestyle.unwrap_or(LinePattern::Dotted);
    let displayed_pattern = displayed.linestyle.unwrap_or(LinePattern::Solid);
    // Negative responses beyond the zero tolerance take `compression_style`, unless the displayed
    // layer sets its own pattern.
    let zero_limit = ZERO_RESPONSE_TOLERANCE
        * data
            .element_response
            .unwrap_or(&[])
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    let compressed = |response: f64| {
        displayed.linestyle.is_none()
            && style.compression_style != CompressionStyle::Solid
            && response < -zero_limit
    };
    let hollow =
        |response: f64| compressed(response) && style.compression_style == CompressionStyle::Hollow;
    // Pattern of each displayed member; a hollow member draws its own look.
    let member_pattern = |response: f64| {
        if compressed(response) && style.compression_style == CompressionStyle::Dashed {
            LinePattern::Dashed
        } else {
            displayed_pattern
        }
    };
    // An explicit width replaces the area-scaled widths of the displayed truss.
    let member_width = |i: usize| displayed.linewidth.unwrap_or_else(|| width_of(i));
    let number_size = style
        .bar_number_options
        .fontsize
        .unwrap_or(figure.text_font_size);
    let number_color = style.bar_number_options.color.unwrap_or(NEUTRAL_COLOR);
    let response_of = |i: usize| data.element_response.map_or(0.0, |v| v[i]);
    let omitted = (0..data.connectivity.len())
        .filter(|&i| !response_of(i).is_finite())
        .count();
    // Response colors win over the style color, so the color key stays true for every member.
    let color_of = |i: usize| {
        if data.element_response.is_some() {
            crate::frame::key_color(map, responses, response_of(i))
        } else {
            displayed.color.unwrap_or(displayed_color)
        }
    };
    let mut legend = Vec::new();
    if data.node_displacements.is_some() {
        // The keys copy the effective styles. Without an explicit width the displayed truss
        // keeps a 3-pixel key.
        legend.push(LegendEntry {
            text: "undeformed".into(),
            handle: Handle::PatternLine {
                color: reference_color,
                width: reference_width,
                dash: reference_pattern.dash_array(reference_width),
            },
        });
        let width = displayed.linewidth.unwrap_or(3.0);
        let dash = displayed_pattern.dash_array(width);
        legend.push(LegendEntry {
            text: format!(
                "deformed, displacement × {}",
                number(style.deformation_scale)
            ),
            // The key copies the member colors: a ramp for response colors, else the line color.
            handle: if data.element_response.is_some() {
                Handle::Ramp { map, width, dash }
            } else {
                Handle::PatternLine {
                    color: displayed.color.unwrap_or(displayed_color),
                    width,
                    dash,
                }
            },
        });
    }
    // Unequal areas: two keys give the widths of the smallest and the largest area. An explicit
    // width of the displayed truss replaces the area widths, so the keys are left out.
    if let Some(values) = data
        .cross_section_areas
        .filter(|_| !all_equal && displayed.linewidth.is_none())
    {
        for (text, index) in [
            (
                "smallest",
                values.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)),
            ),
            (
                "largest",
                values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)),
            ),
        ]
        .into_iter()
        .filter_map(|(text, found)| found.map(|(i, _)| (text, i)))
        {
            legend.push(LegendEntry {
                text: format!(
                    "{text} {}: {}",
                    figure.text().markup(&style.area_label),
                    number(values[index])
                ),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: width_of(index),
                    dash: None,
                    marker: None,
                    open: false,
                },
            });
        }
    }
    // A member without a finite response stays visible as a thin dotted line, named in the legend.
    if omitted > 0 {
        legend.push(LegendEntry {
            text: format!("response unavailable ({omitted})"),
            handle: Handle::PatternLine {
                color: NEUTRAL_COLOR,
                width: 1.4,
                dash: LinePattern::Dotted.dash_array(1.4),
            },
        });
    }
    // Sign keys: compressed members take `compression_style`.
    let plane = data.node_positions.ncols() == 2 && style.camera.is_none();
    let cue_drawn = data.element_response.is_some()
        && (0..data.connectivity.len()).any(|i| compressed(response_of(i)));
    if style.sign_key && cue_drawn {
        legend.push(LegendEntry {
            text: "tension".into(),
            handle: Handle::PatternLine {
                color: map.color(1.0),
                width: 3.0,
                dash: displayed_pattern.dash_array(3.0),
            },
        });
        let (color, width) = (map.color(0.0), 3.0);
        legend.push(LegendEntry {
            text: "compression".into(),
            handle: if style.compression_style == CompressionStyle::Hollow {
                Handle::HollowLine { color, width }
            } else {
                Handle::PatternLine {
                    color,
                    width,
                    dash: LinePattern::Dashed.dash_array(width),
                }
            },
        });
    }
    let zero_of = |i: usize| response_of(i).abs() <= zero_limit;
    let mut note = String::new();
    if style.response_limits.is_some() {
        note.push_str("colors saturate outside the key range");
    }
    let colorbar = data
        .element_response
        .is_some_and(|values| values.iter().any(|v| v.is_finite()))
        .then(|| Colorbar {
            axis: responses,
            label: figure.text().markup(&style.response_label),
            map,
            integer: false,
            // A symmetric key states its ends; the members show where the data lie.
            data: None,
            bands: None,
        });
    let plotted = data.connectivity.len() - omitted;
    let mut numbered = Vec::new();
    if style.show_node_numbers {
        numbered.extend(data.connectivity.iter().flatten().copied());
        numbered.sort_unstable();
        numbered.dedup();
    }
    // Two-column nodes without a camera are a plane truss: draw it on Cartesian axes, as
    // `truss_svg` does, so axes, ticks, and the color key match the other 2D figures.
    if plane {
        let shown = || {
            deformed.iter().chain(if data.node_displacements.is_some() {
                original.iter()
            } else {
                [].iter()
            })
        };
        let x = Axis::from_values(shown().map(|p| p[0]), axes.x_limits);
        let y = Axis::from_values(shown().map(|p| p[1]), axes.y_limits);
        let decor = crate::Decor {
            legend,
            colorbar,
            colorbar_room: room_keys(&style.key_room, figure),
            note: escape(&note),
            equal_aspect: true,
            center_under_title: true,
            items: "bars",
            ..crate::Decor::default()
        };
        let mut canvas = crate::Canvas::new(figure, axes, x, y, &decor)?;
        let segment = |canvas: &crate::Canvas, a: [f64; 3], b: [f64; 3]| {
            let (x1, y1) = canvas.point(a[0], a[1]);
            let (x2, y2) = canvas.point(b[0], b[1]);
            format!("M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}")
        };
        if data.node_displacements.is_some() {
            let reference: String = data
                .connectivity
                .iter()
                .map(|&[a, b]| segment(&canvas, original[a], original[b]))
                .collect();
            write!(
                canvas.svg,
                "<path d=\"{reference}\" stroke=\"{}\" stroke-width=\"{reference_width}\"{} fill=\"none\"/>",
                hex(line_color(reference_color)),
                reference_pattern.stroke(reference_width)
            )
            .unwrap();
        }
        for (i, &[a, b]) in data.connectivity.iter().enumerate() {
            let path = segment(&canvas, deformed[a], deformed[b]);
            if response_of(i).is_finite() {
                // Response colors and the default blue are written unchanged; only a style
                // color follows the light-color rule of the native lines.
                let color = if data.element_response.is_none() && displayed.color.is_some() {
                    line_color(color_of(i))
                } else {
                    color_of(i)
                };
                let width = member_width(i);
                let title = format!(
                    "<title>member {}: {}</title>",
                    i + 1,
                    crate::field::number_text(response_of(i))
                );
                if hollow(response_of(i)) {
                    // A hollow member: the outline, then the white core over it, both with flat
                    // ends, as in a 3D scene; the node markers cover the ends.
                    write!(
                        canvas.svg,
                        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"butt\">{title}</path><path d=\"{path}\" stroke=\"#ffffff\" stroke-width=\"{:.2}\" stroke-linecap=\"butt\"/>",
                        hex(color),
                        HOLLOW_WIDTH_FACTOR * width,
                        HOLLOW_CORE_FACTOR * width,
                    )
                    .unwrap();
                } else {
                    write!(
                        canvas.svg,
                        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{width:.2}\"{}>{title}</path>",
                        hex(color),
                        member_pattern(response_of(i)).stroke(width),
                    )
                    .unwrap();
                }
            } else {
                write!(
                    canvas.svg,
                    "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"1.2\"{}/>",
                    hex(NEUTRAL_COLOR),
                    LinePattern::Dotted.stroke(1.2)
                )
                .unwrap();
            }
        }
        if style.mark_zero && data.element_response.is_some() {
            for (i, &[a, b]) in data.connectivity.iter().enumerate() {
                if zero_of(i) {
                    let (x1, y1) = canvas.point(deformed[a][0], deformed[a][1]);
                    let (x2, y2) = canvas.point(deformed[b][0], deformed[b][1]);
                    write!(
                        canvas.svg,
                        "<circle cx=\"{:.3}\" cy=\"{:.3}\" r=\"{ZERO_MARKER_RADIUS}\" fill=\"#ffffff\" stroke=\"{}\" stroke-width=\"1.2\"/>",
                        (x1 + x2) / 2.0,
                        (y1 + y2) / 2.0,
                        hex(NEUTRAL_COLOR)
                    )
                    .unwrap();
                }
            }
        }
        if style.node_markers {
            for p in &deformed {
                let (px, py) = canvas.point(p[0], p[1]);
                write!(
                    canvas.svg,
                    "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"2.8\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"1\"/>",
                    hex(NEUTRAL_COLOR)
                )
                .unwrap();
            }
        }
        for &node in &numbered {
            let (x, y) = canvas.point(deformed[node][0], deformed[node][1]);
            crate::scene::node_number(
                &mut canvas.svg,
                x,
                y,
                &node.to_string(),
                figure.text_font_size,
            );
        }
        if style.show_bar_numbers {
            for (i, &[a, b]) in data.connectivity.iter().enumerate() {
                let (x1, y1) = canvas.point(deformed[a][0], deformed[a][1]);
                let (x2, y2) = canvas.point(deformed[b][0], deformed[b][1]);
                let (x, y, text) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (i + 1).to_string());
                if style.bar_number_options.bbox {
                    crate::diagnostic::label_chip(
                        &mut canvas.svg,
                        x,
                        y,
                        &text,
                        number_color,
                        number_size,
                    );
                } else {
                    crate::diagnostic::centered_label(
                        &mut canvas.svg,
                        x,
                        y,
                        &text,
                        number_color,
                        number_size,
                    );
                }
            }
        }
        let count = member_note(data.connectivity.len(), omitted);
        return Ok(canvas.finish_with_note(&count, plotted, omitted));
    }
    let mut scene = Scene3d {
        axis_limits: style.scene_limits,
        ..Scene3d::default()
    };
    // One entry per scene line: whether it is a hollow member (see `SceneRenderExtras`).
    let mut hollow_lines = Vec::new();
    let mut label_styles = Vec::new();
    for node in numbered {
        scene.labels.push(Label3d {
            position: deformed[node],
            text: node.to_string(),
        });
        label_styles.push(crate::scene::SceneLabelStyle::node(figure.text_font_size));
    }
    for (i, &[a, b]) in data.connectivity.iter().enumerate() {
        if data.node_displacements.is_some() {
            scene.lines.push(Line3d {
                points: [original[a], original[b]],
                color: reference_color,
                width: reference_width,
                pattern: reference_pattern,
                opacity: 1.0,
                layer: LineLayer::ReferenceShape,
            });
            hollow_lines.push(false);
        }
        // Every drawn member gets its number, also a member without a response, as in 2D.
        if style.show_bar_numbers {
            scene.labels.push(Label3d {
                position: std::array::from_fn(|j| deformed[a][j] * 0.5 + deformed[b][j] * 0.5),
                text: (i + 1).to_string(),
            });
        }
        if !response_of(i).is_finite() {
            // A dotted line marks the member without a response, as on 2D axes. It is heavier
            // than in 2D and is data, so other members do not hide it.
            scene.lines.push(Line3d {
                points: [deformed[a], deformed[b]],
                color: NEUTRAL_COLOR,
                width: 2.2,
                pattern: LinePattern::Dotted,
                opacity: 1.0,
                layer: LineLayer::Data,
            });
            hollow_lines.push(false);
            continue;
        }
        if style.mark_zero && data.element_response.is_some() && zero_of(i) {
            // Two halves meet at the midpoint, so the ring there is a member end and the
            // renderer draws it above both halves.
            let middle: [f64; 3] =
                std::array::from_fn(|j| deformed[a][j] * 0.5 + deformed[b][j] * 0.5);
            for half in [[deformed[a], middle], [middle, deformed[b]]] {
                scene.lines.push(Line3d {
                    points: half,
                    color: color_of(i),
                    width: member_width(i),
                    pattern: member_pattern(response_of(i)),
                    opacity: 1.0,
                    layer: LineLayer::Data,
                });
                hollow_lines.push(false);
            }
            scene.points.push(Point3d {
                position: middle,
                color: NEUTRAL_COLOR,
                radius: ZERO_MARKER_RADIUS,
                opacity: 1.0,
                marker: SceneMarker::Ring,
                role: PointRole::Mark,
            });
            continue;
        }
        // A compression member is a data line: it sorts by depth with the others.
        scene.lines.push(Line3d {
            points: [deformed[a], deformed[b]],
            color: color_of(i),
            width: member_width(i),
            pattern: member_pattern(response_of(i)),
            opacity: 1.0,
            layer: LineLayer::Data,
        });
        hollow_lines.push(hollow(response_of(i)));
    }
    if style.node_markers {
        // Nodes are at least as wide as the members, so they stay visible at member ends.
        let radius = (style.maximum_linewidth / 2.0 + 1.0).max(3.2);
        scene
            .points
            .extend(deformed.iter().map(|&position| Point3d {
                position,
                color: NEUTRAL_COLOR,
                radius,
                opacity: 1.0,
                marker: SceneMarker::Disc,
                role: PointRole::Mark,
            }));
    }
    let camera = style.camera.clone().unwrap_or_default();
    let count = member_note(data.connectivity.len(), omitted);
    let mut plot = render_scene(
        &scene,
        &camera,
        figure,
        axes,
        SceneRenderExtras {
            legend,
            colorbar,
            colorbar_room: room_keys(&style.key_room, figure),
            extra_note: escape(&note),
            count_note: Some(count),
            label_font_size: Some(number_size),
            label_styles,
            label_color: number_color,
            label_chip: style.bar_number_options.bbox,
            // The scene box is much taller than a flat truss, so the key keeps to 0.6 of the
            // figure height and stays about as long as the drawn truss, as the DesignOptPy key
            // (`shrink=0.6`) does.
            key_max_height: KEY_SHARE_3D * f64::from(figure.height),
            hollow_lines,
            outline_joints: true,
            ..SceneRenderExtras::default()
        },
    )?;
    plot.plotted = plotted;
    plot.skipped = omitted;
    Ok(plot)
}
