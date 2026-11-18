// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structural diagrams from supplied geometry and finite-element results, without solving a truss.

use crate::diagnostic::label_check;
use crate::frame::{Colorbar, Handle, LegendEntry, number, scalar_key};
use crate::scene::render_scene;
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR};
use crate::{
    Axis, Camera3d, Label3d, Line3d, PlotOptions, Point3d, Result, Scene3d, SvgPlot, escape,
    invalid,
};
use ndarray::ArrayView2;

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
    /// Optional response color limits. Finite increasing limits saturate outside values.
    pub response_limits: Option<(f64, f64)>,
    /// Optional spatial camera. None selects a plan view for 2D and the default camera for 3D.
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
            response_limits: None,
            camera: None,
        }
    }
}

/// Draw undeformed/deformed overlays, area-dependent widths, response colors, and member labels.
/// Node rows and member counts are bounded by `max_points`. Generated primitives share the same bound.
/// Finite positive areas determine widths. Supplied response limits determine color saturation.
/// Missing responses omit the corresponding displayed members; the undeformed dashed reference stays visible.
/// Returned counts describe members, excluding reference segments, markers, and text labels.
/// Responses with both signs, such as tension and compression, use a diverging map centered at
/// zero (blue negative, grey zero, ochre positive); one-signed responses use a light-to-dark blue
/// ramp. A color key reports the numerical range. The undeformed geometry is a dashed light grey
/// line, named in the legend with the deformation scale. Member numbers get a white halo.
/// This function performs no structural analysis.
pub fn truss_diagnostic_svg(
    data: &TrussData<'_>,
    style: &TrussPlotOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    label_check(&style.response_label)?;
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
    let mut scene = Scene3d::default();
    let mut omitted = 0;
    for (i, &[a, b]) in data.members.iter().enumerate() {
        if data.displacement.is_some() {
            scene.lines.push(Line3d {
                points: [original[a], original[b]],
                color: PHASE_COLOR,
                width: 1.2,
                dashed: true,
            });
        }
        let response = data.responses.map_or(0.0, |v| v[i]);
        if !response.is_finite() {
            omitted += 1;
            continue;
        }
        let width = if all_equal {
            style.max_line_width
        } else if let Some(min) = style.min_line_width {
            min + (style.max_line_width - min)
                * areas.fraction(data.areas.expect("areas exist for unequal areas")[i])
        } else {
            (style.max_line_width
                * (data.areas.expect("areas exist for unequal areas")[i] / area_max))
                .max(style.max_line_width.min(1.5))
                .min(style.max_line_width)
        };
        let rgb_color = if data.responses.is_some() {
            crate::frame::key_color(map, responses, response)
        } else {
            BLUE
        };
        scene.lines.push(Line3d {
            points: [deformed[a], deformed[b]],
            color: rgb_color,
            width,
            dashed: false,
        });
        if style.member_numbers {
            scene.labels.push(Label3d {
                position: std::array::from_fn(|j| deformed[a][j] * 0.5 + deformed[b][j] * 0.5),
                text: (i + 1).to_string(),
            });
        }
    }
    if style.node_markers {
        scene
            .points
            .extend(deformed.iter().map(|&position| Point3d {
                position,
                color: NEUTRAL_COLOR,
                radius: 2.5,
            }));
    }
    let camera = style.camera.clone().unwrap_or_else(|| {
        if data.nodes.ncols() == 2 {
            Camera3d {
                azimuth: -90.0,
                elevation: 90.0,
                ..Camera3d::default()
            }
        } else {
            Camera3d::default()
        }
    });
    let mut legend = Vec::new();
    let mut note = String::new();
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
            handle: Handle::Line {
                color: if data.responses.is_some() {
                    NEUTRAL_COLOR
                } else {
                    BLUE
                },
                width: 3.0,
                dash: None,
                marker: None,
            },
        });
    }
    if data.areas.is_some() && !all_equal {
        note = "line width proportional to member area".into();
    }
    if style.response_limits.is_some() {
        if !note.is_empty() {
            note.push_str("; ");
        }
        note.push_str("colors saturate outside the key range");
    }
    let colorbar = data
        .responses
        .is_some_and(|values| values.iter().any(|v| v.is_finite()))
        .then(|| Colorbar {
            axis: responses,
            label: escape(&style.response_label),
            map,
            integer: false,
        });
    let mut plot = render_scene(&scene, &camera, options, legend, colorbar, &note)?;
    let note = crate::frame::count_note("primitives", plot.plotted, plot.skipped);
    plot.plotted = data.members.len() - omitted;
    plot.skipped = omitted;
    plot.svg = plot.svg.replace(
        &note,
        &crate::frame::count_note("members", plot.plotted, plot.skipped),
    );
    Ok(plot)
}
