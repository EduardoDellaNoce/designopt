// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structural diagrams from supplied geometry and finite-element results, without solving a truss.

use crate::diagnostic::label_check;
use crate::frame::{Colorbar, Handle, LegendEntry, line_color, number, scalar_key};
use crate::scene::{SceneRenderExtras, render_scene};
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::{
    Axis, Camera3d, Label3d, Line3d, LinePattern, PlotOptions, Point3d, Result, Scene3d, SvgPlot,
    escape, invalid,
};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Width, in pixels, of the undeformed reference lines when no style sets one.
const REFERENCE_WIDTH: f64 = 1.2;

/// Return the count note of a truss diagram: every member is drawn, and members without a finite
/// response are drawn as reference lines, so the note counts them separately instead of calling
/// them omitted.
fn member_note(members: usize, unavailable: usize) -> String {
    format!("members shown: {members}; response unavailable: {unavailable}")
}

/// Borrowed structural geometry and optional numerical evidence.
pub struct TrussData<'a> {
    /// Finite node rows, with two or three coordinate columns.
    pub node_positions: ArrayView2<'a, f64>,
    /// Zero-based distinct endpoint indices for each member.
    pub connectivity: &'a [[usize; 2]],
    /// Optional positive finite cross-sectional areas, one per member.
    pub cross_section_areas: Option<&'a [f64]>,
    /// Optional response scalars. Missing responses omit their members and are counted.
    pub element_response: Option<&'a [f64]>,
    /// Optional finite displacement rows, matching the undeformed node matrix.
    pub node_displacements: Option<ArrayView2<'a, f64>>,
}

/// Drawing style of one truss layer. `None` keeps the default of the layer.
///
/// [`TrussPlotOptions`] holds one shared style (`truss_options`) and one style per layer
/// (`undeformed_options`, `deformed_options`). For each field, the layer value replaces the
/// shared value, and the shared value replaces the layer default. DesignOptPy uses the same
/// option names and the same precedence.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrussLineStyle {
    /// Stroke color. It is drawn through the light-color rule of the native lines: a light color
    /// ([`crate::style::is_light_color`]) has its channels scaled by 0.8, as the 2D reference
    /// path, the legend lines, and the scene lines are drawn. The default `BLUE` is not light.
    /// With responses, members with a finite response keep their response color, so this color
    /// then applies only to the undeformed reference. `None` keeps the layer default.
    pub color: Option<[u8; 3]>,
    /// Stroke width in pixels, finite within (0,32]. It replaces the area-scaled widths of the
    /// layer. On the displayed layer it also removes the "smallest area" and "largest area"
    /// legend keys, because the widths no longer show areas. `None` keeps the layer default.
    pub linewidth: Option<f64>,
    /// Stroke pattern: solid, dashed ("6 4"), or dotted ("1.5 3"). `None` keeps the layer
    /// default. In a 3D scene the pattern also gives the segment its role (see `scene3d_svg`):
    /// a `Dashed` segment is a reference, drawn before all data and at 40 % opacity when it
    /// lies behind the center of the data box; a `Solid` or `Dotted` segment sorts with the
    /// data. A layer pattern therefore also sets the 3D draw order of that layer.
    pub linestyle: Option<LinePattern>,
}

impl TrussLineStyle {
    /// Return this style with each `None` field replaced by the field of `shared`.
    ///
    /// Inputs: a layer style (`self`) and the shared style. Output: the merged style, where a
    /// layer field wins over a shared field. A field that both leave `None` stays `None`, so the
    /// caller applies the layer default. The truss structure figure uses the same rule.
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
    /// Font size in pixels, finite within (0,64]. `None` is [`PlotOptions::text_font_size`], the
    /// size of annotation chips (12 pixels by default). In a 3D scene, the test that leaves out
    /// overlapping labels uses this size.
    pub fontsize: Option<f64>,
    /// Text color. `None` is `NEUTRAL_COLOR`. A light color ([`crate::style::is_light_color`])
    /// is drawn with its channels scaled by 0.6, with and without the chip.
    pub color: Option<[u8; 3]>,
    /// Draw the white chip (rounded box, opacity 0.92) behind the text, which hides the member
    /// line under the number. Without the chip, the text has no box and no halo. Default `true`.
    pub bbox: bool,
}

impl Default for TrussTextStyle {
    /// Use `NEUTRAL_COLOR` text of [`PlotOptions::text_font_size`] (12 pixels by default) on a
    /// white chip.
    fn default() -> Self {
        Self {
            fontsize: None,
            color: None,
            bbox: true,
        }
    }
}

/// Structural drawing choices. They do not change or recompute supplied numerical results.
#[derive(Clone, Debug)]
pub struct TrussPlotOptions {
    /// Finite displacement multiplier. Zero retains the undeformed shape.
    pub deformation_scale: f64,
    /// Minimum stroke width in (0,32]. None scales areas from zero to their maximum.
    pub minimum_linewidth: Option<f64>,
    /// Maximum stroke width in (0,32]. Equal member areas all use this width.
    pub maximum_linewidth: f64,
    /// Include one-based member numbers at displayed member midpoints.
    pub show_bar_numbers: bool,
    /// Include markers at displayed node positions.
    pub node_markers: bool,
    /// Scalar label and units displayed beside the response color scale.
    pub response_label: String,
    /// Label of the member areas with units, such as "area (mm^2)". With unequal areas, the two
    /// width keys read "smallest area (mm²): 1.07" and "largest area (mm²): 3.81".
    pub area_label: String,
    /// Optional response color limits. Finite increasing limits saturate outside values.
    pub response_limits: Option<(f64, f64)>,
    /// Optional spatial camera. `None` draws two-column nodes on Cartesian axes named by
    /// `PlotOptions::x_label` and `y_label`, as `truss_svg` does, and three-column nodes as a 3D
    /// scene with the default camera. `Some` draws a 3D scene with this camera, for example an
    /// oblique view of a plane truss.
    pub camera: Option<Camera3d>,
    /// Line style shared by the undeformed and the deformed layer. Default: every field `None`,
    /// which keeps the layer defaults. A field of `undeformed_options` or `deformed_options`
    /// replaces the same field here; a field here replaces the layer default.
    pub truss_options: TrussLineStyle,
    /// Line style of the undeformed layer, over `truss_options`. Default: every field `None`.
    /// Without a displacement, the undeformed layer is the displayed truss, with the default
    /// color `BLUE` (or the response colors), area-scaled widths, and solid lines. With a
    /// displacement, it is the reference, with the default color `PHASE_COLOR`, 1.2 pixels, and
    /// dashed lines.
    pub undeformed_options: TrussLineStyle,
    /// Line style of the deformed layer, over `truss_options`, used only with a displacement.
    /// Default: every field `None`. The deformed layer is then the displayed truss, with the
    /// default color `BLUE` (or the response colors), area-scaled widths, and solid lines.
    pub deformed_options: TrussLineStyle,
    /// Text style of the member numbers, used only with `show_bar_numbers`, in 2D and in 3D.
    /// Default: `TrussTextStyle::default()`, `NEUTRAL_COLOR` text of [`PlotOptions::text_font_size`]
    /// (12 pixels by default) on a white chip.
    pub bar_number_options: TrussTextStyle,
}

impl Default for TrussPlotOptions {
    /// Use unit deformation scale, widths up to six pixels, node markers, automatic response
    /// limits, and the default layer and member-number styles.
    fn default() -> Self {
        Self {
            deformation_scale: 1.0,
            minimum_linewidth: None,
            maximum_linewidth: 6.0,
            show_bar_numbers: false,
            node_markers: true,
            response_label: "member response".into(),
            area_label: "area".into(),
            response_limits: None,
            camera: None,
            truss_options: TrussLineStyle::default(),
            undeformed_options: TrussLineStyle::default(),
            deformed_options: TrussLineStyle::default(),
            bar_number_options: TrussTextStyle::default(),
        }
    }
}

/// Draw undeformed/deformed overlays, area-dependent widths, response colors, and member labels.
/// Node rows and member counts are bounded by `max_points`. Generated primitives share the same bound.
/// Finite positive areas determine widths; with unequal areas, two legend keys show the widths of
/// the smallest and the largest area. Supplied response limits determine color saturation.
/// A member with a missing response is drawn as a dotted grey line and counted in the legend
/// ("response unavailable"); in 3D it is heavier and sorts with the data. The undeformed dashed
/// reference stays visible.
/// Returned counts describe members, excluding reference segments, markers, and text labels.
/// Responses with both signs, such as tension and compression, use a diverging map centered at
/// zero (blue negative, grey zero, ochre positive); one-signed responses use a light-to-dark blue
/// ramp. A color key reports the numerical range. By default, the undeformed geometry is a dashed
/// grey line, named in the legend with the deformation scale, and member numbers sit on white
/// chips. A plane truss (two-column nodes, no camera) uses Cartesian axes with one screen scale, so
/// its axes, ticks, and color key match `truss_svg`; other trusses are 3D scenes (see
/// `scene3d_svg`). This function performs no structural analysis.
///
/// Inputs: `data`, the geometry and the supplied results; `style`, the drawing choices of the
/// truss diagram; and `options`, the shared figure options. Output: the SVG figure. `plotted`
/// counts the members with a finite response (every member without responses), and `skipped`
/// counts the members without one.
///
/// Layer styles: the displayed truss is the deformed layer with a displacement, else the
/// undeformed layer; with a displacement, the undeformed layer is the reference. For each
/// [`TrussLineStyle`] field (color, width, pattern), the layer option (`undeformed_options` or
/// `deformed_options`) wins over `truss_options`, which wins over the layer default. The
/// defaults are `BLUE`, area-scaled widths, and solid lines for the displayed truss, and
/// `PHASE_COLOR`, 1.2 pixels, and dashed lines for the reference. Exception: with responses, a
/// member with a finite response keeps its response color, and a member without one stays the
/// dotted grey line; the style color then applies only to the reference. An explicit width of
/// the displayed truss removes the two area keys. The legend keys copy the effective styles;
/// without an explicit width, they keep 1.6 pixels (reference) and 3 pixels (displayed truss).
/// `bar_number_options` sets the font size, the color, and the chip of the member numbers.
///
/// Errors: `InvalidInput` for invalid geometry, areas, responses, or displacements; for a style
/// line width outside (0,32] ("truss line width must lie in (0,32]"); and for a member-number
/// font size outside (0,64] ("truss label font size must lie in (0,64]"). Every check runs
/// before drawing.
pub fn truss_diagnostic_svg(
    data: &TrussData<'_>,
    style: &TrussPlotOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    label_check(&style.response_label)?;
    label_check(&style.area_label)?;
    if [
        &style.truss_options,
        &style.undeformed_options,
        &style.deformed_options,
    ]
    .iter()
    .any(|layer| {
        layer
            .linewidth
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 32.0)
    }) {
        return Err(invalid("truss line width must lie in (0,32]"));
    }
    if style
        .bar_number_options
        .fontsize
        .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 64.0)
    {
        return Err(invalid("truss label font size must lie in (0,64]"));
    }
    if !(2..=3).contains(&data.node_positions.ncols())
        || data.node_positions.nrows() > options.max_points
        || data.connectivity.len() > options.max_points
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
    let displayed = if data.node_displacements.is_some() {
        &deformed_style
    } else {
        &undeformed_style
    };
    // The undeformed reference, drawn only with a displacement.
    let reference_color = undeformed_style.color.unwrap_or(PHASE_COLOR);
    let reference_width = undeformed_style.linewidth.unwrap_or(REFERENCE_WIDTH);
    let reference_pattern = undeformed_style.linestyle.unwrap_or(LinePattern::Dashed);
    let displayed_pattern = displayed.linestyle.unwrap_or(LinePattern::Solid);
    // An explicit width replaces the area-scaled widths of the displayed truss.
    let member_width = |i: usize| displayed.linewidth.unwrap_or_else(|| width_of(i));
    let number_size = style
        .bar_number_options
        .fontsize
        .unwrap_or(options.text_font_size);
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
            displayed.color.unwrap_or(BLUE)
        }
    };
    let mut legend = Vec::new();
    if data.node_displacements.is_some() {
        // The keys copy the effective styles. Without an explicit width they keep their own
        // widths, 1.6 pixels for the reference and 3 pixels for the displayed truss.
        legend.push(LegendEntry {
            text: "undeformed".into(),
            handle: Handle::Line {
                color: reference_color,
                width: undeformed_style.linewidth.unwrap_or(1.6),
                dash: reference_pattern.dash_array(),
                marker: None,
            },
        });
        let width = displayed.linewidth.unwrap_or(3.0);
        let dash = displayed_pattern.dash_array();
        legend.push(LegendEntry {
            text: format!(
                "deformed, displacement × {}",
                number(style.deformation_scale)
            ),
            // The key copies the member colors: a ramp for response colors, else the line color.
            handle: if data.element_response.is_some() {
                Handle::Ramp { map, width, dash }
            } else {
                Handle::Line {
                    color: displayed.color.unwrap_or(BLUE),
                    width,
                    dash,
                    marker: None,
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
                    options.text().markup(&style.area_label),
                    number(values[index])
                ),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: width_of(index),
                    dash: None,
                    marker: None,
                },
            });
        }
    }
    // A member without a finite response stays visible as a thin dotted line, named in the legend.
    if omitted > 0 {
        legend.push(LegendEntry {
            text: format!("response unavailable ({omitted})"),
            handle: Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.4,
                dash: LinePattern::Dotted.dash_array(),
                marker: None,
            },
        });
    }
    let mut note = String::new();
    if style.response_limits.is_some() {
        note.push_str("colors saturate outside the key range");
    }
    let colorbar = data
        .element_response
        .is_some_and(|values| values.iter().any(|v| v.is_finite()))
        .then(|| Colorbar {
            axis: responses,
            label: options.text().markup(&style.response_label),
            map,
            integer: false,
            data: crate::frame::data_range(response_values.iter().copied()),
            bands: None,
        });
    let plotted = data.connectivity.len() - omitted;
    // Two-column nodes without a camera are a plane truss: draw it on Cartesian axes, as
    // `truss_svg` does, so axes, ticks, and the color key match the other 2D figures.
    if data.node_positions.ncols() == 2 && style.camera.is_none() {
        let shown = || {
            deformed.iter().chain(if data.node_displacements.is_some() {
                original.iter()
            } else {
                [].iter()
            })
        };
        let x = Axis::from_values(shown().map(|p| p[0]), options.x_limits);
        let y = Axis::from_values(shown().map(|p| p[1]), options.y_limits);
        let decor = crate::Decor {
            legend,
            colorbar,
            note: escape(&note),
            equal_aspect: true,
            items: "members",
            ..crate::Decor::default()
        };
        let mut canvas = crate::Canvas::new(options, x, y, &decor)?;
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
                dash_attribute(reference_pattern)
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
                write!(
                    canvas.svg,
                    "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{:.2}\"{} stroke-linecap=\"round\"><title>member {}: {}</title></path>",
                    hex(color),
                    member_width(i),
                    dash_attribute(displayed_pattern),
                    i + 1,
                    crate::field::number_text(response_of(i))
                )
                .unwrap();
            } else {
                write!(
                    canvas.svg,
                    "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"1.5 3\" stroke-linecap=\"round\"/>",
                    hex(NEUTRAL_COLOR)
                )
                .unwrap();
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
    let mut scene = Scene3d::default();
    for (i, &[a, b]) in data.connectivity.iter().enumerate() {
        if data.node_displacements.is_some() {
            scene.lines.push(Line3d {
                points: [original[a], original[b]],
                color: reference_color,
                width: reference_width,
                pattern: reference_pattern,
            });
        }
        if !response_of(i).is_finite() {
            // A dotted line marks the member without a response, as on 2D axes. It is heavier
            // than in 2D and sorts with the data, so other members do not hide it.
            scene.lines.push(Line3d {
                points: [deformed[a], deformed[b]],
                color: NEUTRAL_COLOR,
                width: 2.2,
                pattern: LinePattern::Dotted,
            });
            continue;
        }
        scene.lines.push(Line3d {
            points: [deformed[a], deformed[b]],
            color: color_of(i),
            width: member_width(i),
            pattern: displayed_pattern,
        });
        if style.show_bar_numbers {
            scene.labels.push(Label3d {
                position: std::array::from_fn(|j| deformed[a][j] * 0.5 + deformed[b][j] * 0.5),
                text: (i + 1).to_string(),
            });
        }
    }
    if style.node_markers {
        // Nodes are at least as wide as the members, so they stay visible at member ends.
        let radius = (style.maximum_linewidth / 2.0 + 1.0).max(2.5);
        scene
            .points
            .extend(deformed.iter().map(|&position| Point3d {
                position,
                color: NEUTRAL_COLOR,
                radius,
            }));
    }
    let camera = style.camera.clone().unwrap_or_default();
    let count = member_note(data.connectivity.len(), omitted);
    let mut plot = render_scene(
        &scene,
        &camera,
        options,
        SceneRenderExtras {
            legend,
            colorbar,
            extra_note: escape(&note),
            count_note: Some(count),
            label_font_size: Some(number_size),
            label_color: number_color,
            label_chip: style.bar_number_options.bbox,
            ..SceneRenderExtras::default()
        },
    )?;
    plot.plotted = plotted;
    plot.skipped = omitted;
    Ok(plot)
}

/// Return the SVG dash attribute of a stroke pattern, with a leading space, or an empty string
/// for a solid line.
pub(crate) fn dash_attribute(pattern: LinePattern) -> String {
    pattern
        .dash_array()
        .map(|dash| format!(" stroke-dasharray=\"{dash}\""))
        .unwrap_or_default()
}
