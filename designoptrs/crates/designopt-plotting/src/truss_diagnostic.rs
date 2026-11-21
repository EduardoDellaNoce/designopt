// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structural diagrams from supplied geometry and finite-element results, without solving a truss.

use crate::diagnostic::label_check;
use crate::frame::{Colorbar, Handle, LegendEntry, number, scalar_key};
use crate::scene::render_scene;
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::{
    Axis, Camera3d, Label3d, Line3d, LinePattern, PlotOptions, Point3d, Result, Scene3d, SvgPlot,
    escape, invalid,
};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Return the count note of a truss diagram: every member is drawn, and members without a finite
/// response are drawn as reference lines, so the note counts them separately instead of calling
/// them omitted.
fn member_note(members: usize, unavailable: usize) -> String {
    format!("members shown: {members}; response unavailable: {unavailable}")
}

/// Borrowed structural geometry and optional numerical evidence.
pub struct TrussData<'a> {
    /// Finite node rows, with two or three coordinate columns.
    pub nodes: ArrayView2<'a, f64>,
    /// Zero-based distinct endpoint indices for each member.
    pub members: &'a [[usize; 2]],
    /// Optional positive finite cross-sectional areas, one per member.
    pub areas: Option<&'a [f64]>,
    /// Optional response scalars. Missing responses omit their members and are counted.
    pub responses: Option<&'a [f64]>,
    /// Optional finite displacement rows, matching the undeformed node matrix.
    pub displacement: Option<ArrayView2<'a, f64>>,
}

/// Structural drawing choices. They do not change or recompute supplied numerical results.
#[derive(Clone, Debug)]
pub struct TrussPlotOptions {
    /// Finite displacement multiplier. Zero retains the undeformed shape.
    pub deformation_scale: f64,
    /// Minimum stroke width in (0,32]. None scales areas from zero to their maximum.
    pub min_line_width: Option<f64>,
    /// Maximum stroke width in (0,32]. Equal member areas all use this width.
    pub max_line_width: f64,
    /// Include one-based member numbers at displayed member midpoints.
    pub member_numbers: bool,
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
}

impl Default for TrussPlotOptions {
    /// Use unit deformation scale, widths up to six pixels, node markers, and automatic response limits.
    fn default() -> Self {
        Self {
            deformation_scale: 1.0,
            min_line_width: None,
            max_line_width: 6.0,
            member_numbers: false,
            node_markers: true,
            response_label: "member response".into(),
            area_label: "area".into(),
            response_limits: None,
            camera: None,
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
/// ramp. A color key reports the numerical range. The undeformed geometry is a dashed grey
/// line, named in the legend with the deformation scale. Member numbers sit on white chips.
/// A plane truss (two-column nodes, no camera) uses Cartesian axes with one screen scale, so its
/// axes, ticks, and color key match `truss_svg`; other trusses are 3D scenes (see `scene3d_svg`).
/// This function performs no structural analysis.
pub fn truss_diagnostic_svg(
    data: &TrussData<'_>,
    style: &TrussPlotOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    label_check(&style.response_label)?;
    label_check(&style.area_label)?;
    if !(2..=3).contains(&data.nodes.ncols())
        || data.nodes.nrows() > options.max_points
        || data.members.len() > options.max_points
        || data.nodes.iter().any(|v| !v.is_finite())
        || !style.deformation_scale.is_finite()
        || !style.max_line_width.is_finite()
        || style.max_line_width <= 0.0
        || style.max_line_width > 32.0
        || style
            .min_line_width
            .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > style.max_line_width)
        || data.areas.is_some_and(|v| {
            v.len() != data.members.len() || v.iter().any(|v| !v.is_finite() || *v <= 0.0)
        })
        || data
            .responses
            .is_some_and(|v| v.len() != data.members.len())
        || data
            .displacement
            .is_some_and(|d| d.dim() != data.nodes.dim() || d.iter().any(|v| !v.is_finite()))
        || data
            .members
            .iter()
            .any(|m| m[0] == m[1] || m.iter().any(|&i| i >= data.nodes.nrows()))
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
        .nodes
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], if r.len() == 3 { r[2] } else { 0.0 }])
        .collect();
    let mut deformed = original.clone();
    if let Some(d) = data.displacement {
        for (i, p) in deformed.iter_mut().enumerate() {
            for j in 0..d.ncols() {
                p[j] += style.deformation_scale * d[[i, j]];
            }
        }
    }
    if deformed.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("scaled deformed truss coordinates overflowed"));
    }
    let areas = Axis::from_values(data.areas.into_iter().flat_map(|v| v.iter().copied()), None);
    let area_max = data
        .areas
        .and_then(|v| v.iter().copied().reduce(f64::max))
        .unwrap_or(1.0);
    let all_equal = data
        .areas
        .is_none_or(|v| v.first().is_none_or(|first| v.iter().all(|a| a == first)));
    let response_values = data.responses.unwrap_or(&[]);
    let (responses, map) = scalar_key(response_values.iter().copied(), style.response_limits);
    // Stroke width of each member: equal areas use the maximum width; otherwise widths follow the
    // areas, linearly from `min_line_width`, or in proportion to the largest area.
    let width_of = |i: usize| -> f64 {
        if all_equal {
            style.max_line_width
        } else if let Some(min) = style.min_line_width {
            min + (style.max_line_width - min)
                * areas.fraction(data.areas.expect("areas exist for unequal areas")[i])
        } else {
            (style.max_line_width
                * (data.areas.expect("areas exist for unequal areas")[i] / area_max))
                .max(style.max_line_width.min(1.5))
                .min(style.max_line_width)
        }
    };
    let response_of = |i: usize| data.responses.map_or(0.0, |v| v[i]);
    let omitted = (0..data.members.len())
        .filter(|&i| !response_of(i).is_finite())
        .count();
    let color_of = |i: usize| {
        if data.responses.is_some() {
            crate::frame::key_color(map, responses, response_of(i))
        } else {
            BLUE
        }
    };
    let mut legend = Vec::new();
    if data.displacement.is_some() {
        legend.push(LegendEntry {
            text: "undeformed".into(),
            handle: Handle::Line {
                color: PHASE_COLOR,
                width: 1.6,
                dash: Some("6 4"),
                marker: None,
            },
        });
        legend.push(LegendEntry {
            text: format!(
                "deformed, displacement × {}",
                number(style.deformation_scale)
            ),
            // The key copies the member colors: a ramp for response colors, else blue.
            handle: if data.responses.is_some() {
                Handle::Ramp { map, width: 3.0 }
            } else {
                Handle::Line {
                    color: BLUE,
                    width: 3.0,
                    dash: None,
                    marker: None,
                }
            },
        });
    }
    // Unequal areas: two keys give the widths of the smallest and the largest area.
    if let Some(values) = data.areas.filter(|_| !all_equal) {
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
                    crate::label_markup(&style.area_label),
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
        .responses
        .is_some_and(|values| values.iter().any(|v| v.is_finite()))
        .then(|| Colorbar {
            axis: responses,
            label: crate::label_markup(&style.response_label),
            map,
            integer: false,
            data: crate::frame::data_range(response_values.iter().copied()),
            bands: None,
        });
    let plotted = data.members.len() - omitted;
    // Two-column nodes without a camera are a plane truss: draw it on Cartesian axes, as
    // `truss_svg` does, so axes, ticks, and the color key match the other 2D figures.
    if data.nodes.ncols() == 2 && style.camera.is_none() {
        let shown = || {
            deformed.iter().chain(if data.displacement.is_some() {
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
        if data.displacement.is_some() {
            let reference: String = data
                .members
                .iter()
                .map(|&[a, b]| segment(&canvas, original[a], original[b]))
                .collect();
            write!(
                canvas.svg,
                "<path d=\"{reference}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"6 4\" fill=\"none\"/>",
                hex(crate::frame::line_color(PHASE_COLOR))
            )
            .unwrap();
        }
        for (i, &[a, b]) in data.members.iter().enumerate() {
            let path = segment(&canvas, deformed[a], deformed[b]);
            if response_of(i).is_finite() {
                write!(
                    canvas.svg,
                    "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\"><title>member {}: {}</title></path>",
                    hex(color_of(i)),
                    width_of(i),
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
        if style.member_numbers {
            for (i, &[a, b]) in data.members.iter().enumerate() {
                let (x1, y1) = canvas.point(deformed[a][0], deformed[a][1]);
                let (x2, y2) = canvas.point(deformed[b][0], deformed[b][1]);
                crate::diagnostic::label_chip(
                    &mut canvas.svg,
                    (x1 + x2) / 2.0,
                    (y1 + y2) / 2.0,
                    &(i + 1).to_string(),
                    NEUTRAL_COLOR,
                    12.0,
                );
            }
        }
        let count = member_note(data.members.len(), omitted);
        return Ok(canvas.finish_with_note(&count, plotted, omitted));
    }
    let mut scene = Scene3d::default();
    for (i, &[a, b]) in data.members.iter().enumerate() {
        if data.displacement.is_some() {
            scene.lines.push(Line3d {
                points: [original[a], original[b]],
                color: PHASE_COLOR,
                width: 1.2,
                pattern: LinePattern::Dashed,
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
            width: width_of(i),
            pattern: LinePattern::Solid,
        });
        if style.member_numbers {
            scene.labels.push(Label3d {
                position: std::array::from_fn(|j| deformed[a][j] * 0.5 + deformed[b][j] * 0.5),
                text: (i + 1).to_string(),
            });
        }
    }
    if style.node_markers {
        // Nodes are at least as wide as the members, so they stay visible at member ends.
        let radius = (style.max_line_width / 2.0 + 1.0).max(2.5);
        scene
            .points
            .extend(deformed.iter().map(|&position| Point3d {
                position,
                color: NEUTRAL_COLOR,
                radius,
            }));
    }
    let camera = style.camera.clone().unwrap_or_default();
    let count = member_note(data.members.len(), omitted);
    let mut plot = render_scene(
        &scene,
        &camera,
        options,
        legend,
        colorbar,
        &escape(&note),
        Some(count),
        false,
    )?;
    plot.plotted = plotted;
    plot.skipped = omitted;
    Ok(plot)
}
