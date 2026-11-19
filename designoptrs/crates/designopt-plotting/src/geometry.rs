// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sampled curve and surface primitives for numerical geometry displays.

use crate::diagnostic::{DiagnosticExtras, diagnostic_layout};
use crate::style::BLUE;
use crate::{
    CoordinateOrder, FieldLimits, PlotOptions, Result, Scene3d, Series2d, SeriesStyle, SvgPlot,
    Triangle3d, invalid,
};

/// Draw a rotated ellipse, including a circle when both radii are equal.
/// Center and rotation are finite; radii are finite and nonnegative. At least eight segments are required.
/// Polygon chords approximate the curve. Segment count controls display resolution, without a model error guarantee.
/// Both screen axes use one scale, so a circle looks round.
pub fn ellipse_svg(
    center: [f64; 2],
    radii: [f64; 2],
    rotation_degrees: f64,
    segments: usize,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if center.iter().any(|v| !v.is_finite())
        || radii.iter().any(|v| !v.is_finite() || *v < 0.0)
        || !rotation_degrees.is_finite()
        || segments < 8
        || segments >= options.max_points
    {
        return Err(invalid(
            "ellipse needs finite geometry and eight to max_points-1 segments",
        ));
    }
    let angle = rotation_degrees.rem_euclid(360.0).to_radians();
    let (c, s) = (angle.cos(), angle.sin());
    let mut points = Vec::with_capacity(segments + 1);
    for i in 0..segments {
        let t = std::f64::consts::TAU * i as f64 / segments as f64;
        let (x, y) = (radii[0] * t.cos(), radii[1] * t.sin());
        let p = [center[0] + c * x - s * y, center[1] + s * x + c * y];
        if p.iter().any(|v| !v.is_finite()) {
            return Err(invalid("ellipse coordinates overflowed"));
        }
        points.push(p);
    }
    points.push(points[0]);
    diagnostic_layout(
        &[Series2d {
            label: String::new(),
            points,
            color: BLUE,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        }],
        &[],
        &[],
        options,
        &DiagnosticExtras {
            equal_aspect: true,
            // One closed curve, however many chords: a full-weight line.
            line_width: Some(1.8),
            items: "vertices",
            gap_marks: false,
            ..DiagnosticExtras::default()
        },
    )
}

/// Build a triangulated ellipsoid from a center and three supplied semi-axis vectors.
/// A point is `center + axes[0]*u + axes[1]*v + axes[2]*w` for a unit-sphere `[u,v,w]`.
/// Equal orthogonal axes produce a sphere. Arbitrary finite axes allow rotation and degenerate surfaces.
/// Latitude/longitude subdivision counts are at least 2/3. Work and output obey `FieldLimits`.
/// Triangles approximate the surface. No hull, volume, or feasibility calculation is inferred.
pub fn ellipsoid_scene(
    center: [f64; 3],
    axes: [[f64; 3]; 3],
    latitude: usize,
    longitude: usize,
    limits: &FieldLimits,
) -> Result<Scene3d> {
    let nodes = latitude
        .checked_add(1)
        .and_then(|n| n.checked_mul(longitude));
    let triangles = latitude
        .checked_sub(1)
        .and_then(|n| n.checked_mul(longitude))
        .and_then(|n| n.checked_mul(2));
    if center
        .iter()
        .chain(axes.iter().flatten())
        .any(|v| !v.is_finite())
        || latitude < 2
        || longitude < 3
        || limits.max_nodes == 0
        || limits.max_primitives == 0
        || limits.max_cell_levels == 0
        || nodes.is_none_or(|n| n > limits.max_nodes)
        || triangles.is_none_or(|n| n > limits.max_primitives)
        || latitude
            .checked_mul(longitude)
            .is_none_or(|n| n > limits.max_cell_levels)
    {
        return Err(invalid(
            "ellipsoid geometry or subdivision bounds are invalid",
        ));
    }
    let mut points = Vec::with_capacity(nodes.unwrap_or(0));
    for i in 0..=latitude {
        let t = std::f64::consts::PI * i as f64 / latitude as f64;
        for j in 0..longitude {
            let a = std::f64::consts::TAU * j as f64 / longitude as f64;
            let unit = if i == 0 {
                [0.0, 0.0, 1.0]
            } else if i == latitude {
                [0.0, 0.0, -1.0]
            } else {
                [t.sin() * a.cos(), t.sin() * a.sin(), t.cos()]
            };
            let p = std::array::from_fn(|k| {
                center[k] + axes[0][k] * unit[0] + axes[1][k] * unit[1] + axes[2][k] * unit[2]
            });
            if p.iter().any(|v| !v.is_finite()) {
                return Err(invalid("ellipsoid coordinates overflowed"));
            }
            points.push(p);
        }
    }
    let mut scene = Scene3d::default();
    for i in 0..latitude {
        for j in 0..longitude {
            let a = i * longitude + j;
            let b = i * longitude + (j + 1) % longitude;
            let c = (i + 1) * longitude + (j + 1) % longitude;
            let d = (i + 1) * longitude + j;
            if i > 0 {
                scene.triangles.push(Triangle3d {
                    points: [points[a], points[b], points[d]],
                    color: BLUE,
                    opacity: 0.45,
                });
            }
            if i + 1 < latitude {
                scene.triangles.push(Triangle3d {
                    points: [points[b], points[c], points[d]],
                    color: BLUE,
                    opacity: 0.45,
                });
            }
        }
    }
    Ok(scene)
}
