// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sampled curve and surface primitives and supplied convex hull facets for numerical geometry displays.

use crate::diagnostic::{DiagnosticExtras, diagnostic_layout};
use crate::style::BLUE;
use crate::{
    CoordinateOrder, FieldLimits, Line3d, LinePattern, PlotOptions, Result, Scene3d, Series2d,
    SeriesStyle, SvgPlot, Triangle3d, invalid,
};
use ndarray::ArrayView2;

/// Color, face opacity, and edge width of a three-dimensional box drawn by [`box_scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoxSceneStyle {
    /// Edge and face color.
    pub color: [u8; 3],
    /// Face opacity in `[0, 1]`. Zero draws the twelve edges only.
    pub alpha: f64,
    /// Edge width in pixels, finite within `(0, 32]` (the limit of [`Line3d`]).
    pub line_width: f64,
}

impl Default for BoxSceneStyle {
    /// Blue edges ([`crate::style::BLUE`]) of width 2 and transparent faces, the DesignOptPy
    /// `plot_box` defaults.
    fn default() -> Self {
        Self {
            color: BLUE,
            alpha: 0.0,
            line_width: 2.0,
        }
    }
}

/// The six faces of a box as corner indices. Corner `k` takes the upper bound of the first,
/// second, and third displayed coordinate when bit 2, 1, and 0 of `k` is set (product order
/// `(x, y, z)`), the order of the DesignOptPy `plot_box` faces.
const BOX_FACES: [[usize; 4]; 6] = [
    [0, 1, 3, 2],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 3, 7, 5],
];

/// Build the scene of a three-dimensional box: its twelve edges and, with an opacity above zero,
/// its six faces.
///
/// Inputs: `lower` and `upper` bounds of equal length, at least three, finite, with
/// `lower[i] <= upper[i]`; `dimensions` selects three distinct zero-based coordinates to display
/// (`None` selects `[0, 1, 2]`); `style` gives the color, the face opacity, and the edge width.
/// Equal bounds are allowed: they give zero-length edges and flat faces, which are kept.
///
/// Output: a scene with 12 solid [`Line3d`] edges in `style.color` and width `style.line_width`
/// and, when `style.alpha > 0`, 12 [`Triangle3d`] (two per face) in `style.color` at opacity
/// `style.alpha`. A fully transparent face draws nothing, so no triangle is added for it. The
/// corners are `lower + (upper - lower) * unit corner` in product order of the displayed
/// coordinates. The scene has no labels and no legend; the caller adds a
/// [`crate::SceneLegendEntry`], renders it with [`crate::scene3d_svg`], or appends its primitives to
/// another scene, such as a candidate slice scene.
///
/// One and two coordinates: [`crate::intervals_svg`] draws boxes as interval rows,
/// [`crate::boxes_svg`] as rectangles, and [`crate::BoxOverlay`] adds a box to a scatter.
///
/// Errors (`InvalidInput`): fewer than three coordinates or bounds of unequal length; nonfinite or
/// reversed bounds; repeated or out-of-range `dimensions`; `alpha` outside `[0, 1]`; `line_width`
/// not finite or outside `(0, 32]`.
pub fn box_scene(
    lower: &[f64],
    upper: &[f64],
    dimensions: Option<[usize; 3]>,
    style: &BoxSceneStyle,
) -> Result<Scene3d> {
    if lower.len() != upper.len() || lower.len() < 3 {
        return Err(invalid("box_scene needs at least three coordinates"));
    }
    if lower
        .iter()
        .zip(upper)
        .any(|(low, high)| !low.is_finite() || !high.is_finite() || low > high)
    {
        return Err(invalid(
            "box must contain finite ordered lower and upper bounds",
        ));
    }
    let selected = dimensions.unwrap_or([0, 1, 2]);
    if selected.iter().any(|&index| index >= lower.len())
        || selected[0] == selected[1]
        || selected[0] == selected[2]
        || selected[1] == selected[2]
    {
        return Err(invalid("dimensions must contain unique valid box indices"));
    }
    if !style.alpha.is_finite() || !(0.0..=1.0).contains(&style.alpha) {
        return Err(invalid("alpha must be between zero and one"));
    }
    if !style.line_width.is_finite() || style.line_width <= 0.0 || style.line_width > 32.0 {
        return Err(invalid("line_width must be finite and within (0, 32]"));
    }
    // Corner k takes the upper bound of displayed coordinate j when bit (2 - j) of k is set.
    let corners: Vec<[f64; 3]> = (0..8)
        .map(|k| {
            std::array::from_fn(|j| {
                let index = selected[j];
                if (k >> (2 - j)) & 1 == 1 {
                    upper[index]
                } else {
                    lower[index]
                }
            })
        })
        .collect();
    let mut scene = Scene3d::default();
    // Each edge joins two corners that differ in exactly one coordinate bit.
    for k in 0..8usize {
        for bit in [4usize, 2, 1] {
            if k & bit == 0 {
                scene.lines.push(Line3d {
                    points: [corners[k], corners[k | bit]],
                    color: style.color,
                    width: style.line_width,
                    pattern: LinePattern::Solid,
                });
            }
        }
    }
    if style.alpha > 0.0 {
        for [a, b, c, d] in BOX_FACES {
            for triangle in [[a, b, c], [a, c, d]] {
                scene.triangles.push(Triangle3d {
                    points: triangle.map(|corner| corners[corner]),
                    color: style.color,
                    opacity: style.alpha,
                });
            }
        }
    }
    Ok(scene)
}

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

/// Check the inputs of a hull figure: finite points of `coordinates` columns and nonempty facets of that width
/// whose indices select point rows. Return the facet count. The figure draws supplied geometry only, so this
/// check does not test whether the facets form a hull.
fn hull_facet_count(
    points: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
) -> Result<usize> {
    if points.iter().any(|value| !value.is_finite()) {
        return Err(invalid("hull points must be finite"));
    }
    if facet_indices.nrows() == 0 || facet_indices.ncols() != points.ncols() {
        return Err(invalid(
            "hull facets need at least one facet with one point index per coordinate",
        ));
    }
    if facet_indices.iter().any(|&index| index >= points.nrows()) {
        return Err(invalid("a hull facet index lies outside the point rows"));
    }
    Ok(facet_indices.nrows())
}

/// Draw the supplied facets of a convex hull in one or two coordinates.
///
/// Inputs: `points` with one finite point per row and one or two columns; `facet_indices` with one facet per row,
/// one zero-based point row per coordinate, and at least one facet, such as the facets of
/// `designopt_regions::compute_convex_hull`; and the plot options. Output: an SVG whose `plotted` count is the
/// number of facet rows and whose `skipped` count is zero.
/// The figure draws the supplied geometry. It does not compute, check, or repair a hull.
///
/// One coordinate: a horizontal segment at `y = 0` from the smallest to the largest indexed value, with a
/// marker at each end. The vertical axis carries no data, so it spans `[-1, 1]` unless `y_limits` is given, and
/// the two axes keep their own scales. Two coordinates: each facet (an edge) is one separate solid segment, so the
/// facet order cannot create diagonal chords. Both axes use one scale, as for every geometry view, and
/// `PlotOptions::equal_aspect` does not apply. The line is 1.8 pixels wide in `style::BLUE`, the first item
/// color, which carries no good or bad meaning; no legend entry is drawn. The count note names the facets.
/// Errors: invalid options, nonfinite points, no facet, a facet width other than the coordinate count, an index
/// outside the points, more than `max_points / 2` facets, or three or more coordinates (use
/// [`convex_hull_scene`]).
pub fn convex_hull_svg(
    points: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if points.ncols() >= 3 {
        return Err(invalid(
            "convex_hull_svg draws one or two coordinates; use convex_hull_scene for three",
        ));
    }
    let facets = hull_facet_count(points, facet_indices)?;
    if facets > options.max_points / 2 {
        return Err(invalid("hull facets exceed the plot point limit"));
    }
    let mut expanded = options.clone();
    let mut extras = DiagnosticExtras {
        line_width: Some(1.8),
        items: "records",
        gap_marks: false,
        ..DiagnosticExtras::default()
    };
    let series = if points.ncols() == 1 {
        let (low, high) = facet_indices
            .iter()
            .map(|&index| points[[index, 0]])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                (low.min(value), high.max(value))
            });
        // The vertical axis carries no data unit, so it keeps a fixed range and its own scale.
        expanded.y_limits = options.y_limits.or(Some((-1.0, 1.0)));
        Series2d {
            label: String::new(),
            points: vec![[low, 0.0], [high, 0.0]],
            color: BLUE,
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided),
            dashed: false,
        }
    } else {
        // One record per endpoint and one `[NaN, NaN]` separator per facet, so each edge is a separate segment.
        // Separators are rendering control records, so the point limit grows by one record per facet.
        let mut records = Vec::with_capacity(3 * facets);
        for facet in facet_indices.rows() {
            for &index in facet {
                records.push([points[[index, 0]], points[[index, 1]]]);
            }
            records.push([f64::NAN, f64::NAN]);
        }
        expanded.max_points = options
            .max_points
            .checked_add(facets)
            .ok_or_else(|| invalid("hull size overflow"))?;
        extras.equal_aspect = true;
        Series2d {
            label: String::new(),
            points: records,
            color: BLUE,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        }
    };
    let mut plot = diagnostic_layout(&[series], &[], &[], &expanded, &extras)?;
    // The layout counts endpoint records and separators. The figure reports facets instead.
    plot.svg = plot.svg.replace(
        &crate::frame::count_note("records", plot.plotted, plot.skipped),
        &crate::frame::count_note("facets", facets, 0),
    );
    plot.plotted = facets;
    plot.skipped = 0;
    Ok(plot)
}

/// Convert the supplied triangular facets of a three-dimensional convex hull to a scene.
///
/// Inputs: `points` with one finite point per row and three columns, and `facet_indices` with one facet per row,
/// three zero-based point rows per facet, and at least one facet, such as the facets of
/// `designopt_regions::compute_convex_hull`. Output: a scene with one [`Triangle3d`] per facet, in
/// `style::BLUE` at opacity 0.15, and no lines. Front and back faces overlap, so the view shows about twice that
/// opacity, and points inside the hull stay visible. Render it with [`crate::scene3d_svg`].
/// The scene holds the supplied geometry. It does not compute, check, or repair a hull.
/// Errors: points that are not finite or not three columns, no facet, a facet width other than three, or an
/// index outside the points.
pub fn convex_hull_scene(
    points: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
) -> Result<Scene3d> {
    if points.ncols() != 3 {
        return Err(invalid(
            "convex_hull_scene draws three coordinates; use convex_hull_svg for one or two",
        ));
    }
    hull_facet_count(points, facet_indices)?;
    let mut scene = Scene3d::default();
    for facet in facet_indices.rows() {
        let vertex = |k: usize| std::array::from_fn(|j| points[[facet[k], j]]);
        scene.triangles.push(Triangle3d {
            points: [vertex(0), vertex(1), vertex(2)],
            color: BLUE,
            opacity: 0.15,
        });
    }
    Ok(scene)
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
