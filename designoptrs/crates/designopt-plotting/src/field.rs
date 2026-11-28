// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Piecewise-linear level boundaries from caller-supplied sampled scalar fields.
//!
//! These boundaries approximate the sampled interpolant. They do not certify the underlying model.

use crate::diagnostic::{
    CoordinateOrder, DiagnosticExtras, Series2d, SeriesStyle, check_order, diagnostic_layout,
};
use crate::{PlotOptions, Result, SvgPlot, invalid};
use ndarray::{ArrayView2, ArrayView3};
use std::collections::BTreeSet;

/// Bounds on sampled-field work and generated boundary primitives.
#[derive(Clone, Debug)]
pub struct FieldLimits {
    /// Maximum supplied scalar nodes.
    pub max_nodes: usize,
    /// Maximum cells multiplied by requested level count. A voxel contains six tetrahedra.
    pub max_cell_levels: usize,
    /// Maximum generated segments, triangles, or crossing coordinates.
    pub max_primitives: usize,
}

impl Default for FieldLimits {
    /// Permit one million nodes, one million cell-level pairs, and one million output primitives.
    fn default() -> Self {
        Self {
            max_nodes: 1_000_000,
            max_cell_levels: 1_000_000,
            max_primitives: 1_000_000,
        }
    }
}

/// An inspectable two-dimensional level segment.
#[derive(Clone, Debug)]
pub struct ContourSegment {
    /// Requested scalar level.
    pub level: f64,
    /// Two finite `[x,y]` endpoints.
    pub points: [[f64; 2]; 2],
}

/// Sampled contour geometry and missing-cell evidence.
#[derive(Clone, Debug, Default)]
pub struct ContourData {
    /// Distinct segments from a fixed lower-left to upper-right cell triangulation.
    pub segments: Vec<ContourSegment>,
    /// Rectangular cells omitted because at least one scalar corner is nonfinite.
    pub skipped_cells: usize,
    /// The omitted cells as `[lower-left, upper-right]` corners, in row order. `contour_svg`
    /// hatches them, so line breaks at missing data do not read as dashed lines.
    pub omitted_cells: Vec<[[f64; 2]; 2]>,
}

/// An inspectable three-dimensional level triangle.
#[derive(Clone, Debug)]
pub struct LevelTriangle {
    /// Requested scalar level.
    pub level: f64,
    /// Three finite `[x,y,z]` vertices. The vertex order sets the normal
    /// `(points[1] - points[0]) × (points[2] - points[0])`, which points toward the sampled values
    /// above the level (see [`isosurfaces_3d`]). This is the outward normal of the region below
    /// the level in the sampled interpolant, not a normal of the original model.
    pub points: [[f64; 3]; 3],
}

/// Piecewise-linear isosurface geometry. An isosurface is the boundary of a scalar level in three dimensions.
#[derive(Clone, Debug, Default)]
pub struct IsosurfaceData {
    /// Triangles from six conforming tetrahedra per rectangular voxel.
    pub triangles: Vec<LevelTriangle>,
    /// Voxels omitted because at least one scalar corner is nonfinite.
    pub skipped_cells: usize,
}

/// Find a finite level in a sampled one-dimensional piecewise-linear field.
/// Coordinates are finite and strictly increasing, with one scalar value per coordinate.
/// Exact level nodes appear once. Constant on-level stretches return their supplied nodes.
/// Nonfinite scalar values break intervals. No crossing is inferred across missing values.
pub fn level_crossings_1d(
    x: &[f64],
    values: &[f64],
    level: f64,
    limits: &FieldLimits,
) -> Result<Vec<f64>> {
    if x.len() != values.len() {
        return Err(invalid("one-dimensional field lengths do not match"));
    }
    validate_grid(
        &[x],
        values.len(),
        x.len().saturating_sub(1),
        &[level],
        limits,
    )?;
    let mut result = Vec::new();
    for i in 0..x.len() {
        if values[i] == level {
            push_bounded(&mut result, x[i], limits)?;
        }
        if i + 1 < x.len()
            && values[i].is_finite()
            && values[i + 1].is_finite()
            && values[i] != level
            && values[i + 1] != level
            && ((values[i] < level) != (values[i + 1] < level))
        {
            push_bounded(
                &mut result,
                interpolate([x[i]], [x[i + 1]], values[i], values[i + 1], level)?[0],
                limits,
            )?;
        }
    }
    Ok(result)
}

/// Extract bounded contour segments from scalar rows indexed `[y,x]`.
/// Coordinate nodes are finite and strictly increasing. Levels are finite, distinct, and at most 64.
/// Split each cell along its lower-left/upper-right diagonal and interpolate linearly in each triangle.
/// This deterministic rule resolves saddle ambiguity and can differ from bilinear contour placement.
/// Nonfinite corners omit the whole cell. Plateau interiors have no unique curve and emit no interior segments.
pub fn contours_2d(
    x: &[f64],
    y: &[f64],
    values: ArrayView2<'_, f64>,
    levels: &[f64],
    limits: &FieldLimits,
) -> Result<ContourData> {
    if values.dim() != (y.len(), x.len()) {
        return Err(invalid("contour values must have shape [y,x]"));
    }
    validate_grid(
        &[x, y],
        values.len(),
        x.len()
            .saturating_sub(1)
            .checked_mul(y.len().saturating_sub(1))
            .ok_or_else(|| invalid("grid size overflow"))?,
        levels,
        limits,
    )?;
    let mut output = ContourData::default();
    let mut seen = BTreeSet::new();
    for j in 0..y.len().saturating_sub(1) {
        for i in 0..x.len().saturating_sub(1) {
            let p = [
                [x[i], y[j]],
                [x[i + 1], y[j]],
                [x[i + 1], y[j + 1]],
                [x[i], y[j + 1]],
            ];
            let v = [
                values[[j, i]],
                values[[j, i + 1]],
                values[[j + 1, i + 1]],
                values[[j + 1, i]],
            ];
            if v.iter().any(|v| !v.is_finite()) {
                output.skipped_cells += 1;
                output.omitted_cells.push([p[0], p[2]]);
                continue;
            }
            for (k, &level) in levels.iter().enumerate() {
                for triangle in [[0, 1, 2], [0, 2, 3]] {
                    let mut points = Vec::new();
                    for [a, b] in [
                        [triangle[0], triangle[1]],
                        [triangle[1], triangle[2]],
                        [triangle[2], triangle[0]],
                    ] {
                        if (v[a] < level) != (v[b] < level) {
                            points.push(interpolate(p[a], p[b], v[a], v[b], level)?);
                        }
                    }
                    if points.len() == 2 && points[0] != points[1] {
                        let mut keys = [point_key(points[0]), point_key(points[1])];
                        keys.sort();
                        if seen.insert((k, keys)) {
                            push_bounded(
                                &mut output.segments,
                                ContourSegment {
                                    level,
                                    points: [points[0], points[1]],
                                },
                                limits,
                            )?;
                        }
                    }
                }
            }
        }
    }
    Ok(output)
}

/// Render supplied contours with one labeled color per requested level.
/// Levels are ordered quantities. Levels of one sign follow a light-to-dark blue ramp from the
/// lowest to the highest level. Levels of both signs follow the diverging map of the signed
/// heatmaps (blue negative, grey zero, ochre positive), and negative levels are dashed, so the
/// sign survives grayscale printing. The legend lists the levels in ascending order with three
/// significant digits. Each connected curve of a level (segments that share endpoints) of at
/// least three segments carries an inline label at its middle segment, at most eight per level;
/// a label closer than 6 % of the axis spans to an earlier label is left out.
/// `PlotOptions::color_label`, when not empty, names the contoured quantity in a note.
/// One screen scale on both axes follows `PlotOptions::equal_aspect`, or, when that is `None`,
/// both axis labels ending with the same unit in parentheses, such as "(mm)".
/// Omitted source cells (`data.omitted_cells`) get a grey hatch, named in the legend.
/// Returns segment counts. Missing source-cell counts remain available in `ContourData`.
pub fn contour_svg(data: &ContourData, options: &PlotOptions) -> Result<SvgPlot> {
    if data.segments.len() > options.max_points / 2 {
        return Err(invalid("contour endpoints exceed plot point limit"));
    }
    if data.omitted_cells.len() > options.max_points
        || data.omitted_cells.iter().any(|[low, high]| {
            low.iter().chain(high).any(|v| !v.is_finite()) || low[0] > high[0] || low[1] > high[1]
        })
    {
        return Err(invalid(
            "omitted contour cells must be finite ordered rectangles within the point limit",
        ));
    }
    let mut levels = Vec::<f64>::new();
    for segment in &data.segments {
        if !segment.level.is_finite() || segment.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("contour geometry must be finite"));
        }
        if !levels.contains(&segment.level) {
            if levels.len() >= 64 {
                return Err(invalid("contour display exceeds 64 levels"));
            }
            levels.push(segment.level);
        }
    }
    levels.sort_by(f64::total_cmp);
    let signed = levels.first().is_some_and(|&low| low < 0.0)
        && levels.last().is_some_and(|&high| high > 0.0);
    let mut series: Vec<Series2d> = levels
        .iter()
        .enumerate()
        .map(|(index, &level)| Series2d {
            label: format!("level {}", number_text(level)),
            points: Vec::new(),
            color: contour_color(index, &levels),
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: signed && level < 0.0,
        })
        .collect();
    // The axis spans set the tolerance for shared endpoints and the spacing of labels.
    let span = |axis: usize| {
        let (low, high) = data
            .segments
            .iter()
            .flat_map(|seg| seg.points)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), point| {
                (a.min(point[axis]), b.max(point[axis]))
            });
        (high - low).abs().max(f64::MIN_POSITIVE)
    };
    let (x_span, y_span) = (span(0), span(1));
    // Each level is drawn as polylines: segments that share endpoints are joined, so a dash
    // pattern runs along a whole curve instead of restarting on every short segment. Each
    // polyline of at least four points gets an inline label at its middle point, in the level
    // color, at most eight per level; a label too close to an earlier label is left out.
    let mut labels: Vec<([f64; 2], String, [u8; 3])> = Vec::new();
    let mut separators = 0usize;
    for (index, &level) in levels.iter().enumerate() {
        let segments: Vec<&ContourSegment> = data
            .segments
            .iter()
            .filter(|seg| seg.level == level)
            .collect();
        let mut placed = 0;
        for chain in polylines(&segments, [x_span, y_span]) {
            if chain.len() >= 4 && placed < 8 {
                let point = chain[chain.len() / 2];
                let crowded = labels.iter().any(|(other, _, _)| {
                    ((other[0] - point[0]) / x_span).abs() < 0.06
                        && ((other[1] - point[1]) / y_span).abs() < 0.06
                });
                if !crowded {
                    labels.push((point, number_text(level), contour_color(index, &levels)));
                    placed += 1;
                }
            }
            series[index].points.extend(chain);
            series[index].points.push([f64::NAN, f64::NAN]);
            separators += 1;
        }
    }
    // Separator records are rendering control records, not missing numerical samples. A polyline
    // repeats no endpoint, so it has at most one point more than its segments.
    let mut expanded = options.clone();
    expanded.max_points = options
        .max_points
        .checked_add(2 * separators)
        .ok_or_else(|| invalid("contour size overflow"))?;
    // `color_label` names the contoured quantity in a note, since the levels have no key.
    if !options.color_label.is_empty() {
        expanded.color_label = String::new();
    }
    let extras = DiagnosticExtras {
        layers: Vec::new(),
        note: if options.color_label.is_empty() {
            String::new()
        } else {
            format!(
                "contour levels of {}",
                options.text().markup(&options.color_label)
            )
        },
        equal_aspect: crate::frame::spatial_equal_aspect(options),
        line_width: Some(1.5),
        labels,
        items: "records",
        gap_marks: false,
        gap_legend: false,
        missing_cells: data.omitted_cells.clone(),
        left_margin: None,
        max_data_height: None,
        integer_x: false,
        x_tick_labels: true,
        // Contours draw linear axes only; a scale that is not linear is an input error.
        axis_scales: false,
    };
    let mut plot = diagnostic_layout(&series, &[], &[], &expanded, &extras)?;
    plot.svg = plot.svg.replace(
        &crate::frame::count_note("records", plot.plotted, plot.skipped),
        &format!(
            "segments shown: {}; source cells omitted as nonfinite: {}",
            data.segments.len(),
            data.skipped_cells
        ),
    );
    plot.plotted = data.segments.len();
    plot.skipped = data.skipped_cells;
    Ok(plot)
}

/// Extract finite scalar levels from a grid indexed `[z,y,x]`, using marching tetrahedra.
/// Each voxel is split into six tetrahedra around the 000-to-111 body diagonal.
/// A voxel with all eight corners on one side of a level has no crossing and is skipped for that level.
/// Linear edge intersections form one triangle or a consistently split quadrilateral per tetrahedron.
/// Missing corners omit the whole voxel. Flat on-level volumes do not define a unique surface.
/// Returned triangles describe the sampled interpolant, without an error bound for the original model.
///
/// Winding: every triangle is ordered so that its normal `(p1 - p0) × (p2 - p0)` points toward the
/// corners above the level, which is outward for the region below the level. A field that is
/// below the level inside a region and above it on every grid border, such as the padded
/// classification of a candidate slice, therefore gives a closed surface with outward normals, and
/// a renderer can skip its back faces. Theory: the interpolant is linear in one tetrahedron, so its
/// level set there is a plane that separates the corners below the level from the corners above.
/// The vector from the mean of the corners below to the mean of the corners above crosses that
/// plane from the low side to the high side, so the sign of its dot product with the normal
/// decides the order. A sliver triangle with an almost zero normal can still get either order
/// from rounding; it covers almost no area.
///
/// The winding test uses local voxel coordinates, in which each corner is 0 or 1 on each axis, so
/// its products stay near 1 and cannot overflow or underflow for any finite axes. Theory: the
/// axes increase strictly, so the voxel in physical coordinates is the local unit cube scaled by
/// the positive cell width of each axis and shifted. Such a map multiplies `(u × v) · w` by the
/// positive product of the widths, so it keeps every sign: the order found in local coordinates
/// is the order in physical coordinates.
///
/// Shared vertices: the crossing on an edge is always computed from its corner below the level
/// toward its corner above, so every tetrahedron that shares the edge gets the same coordinate
/// bits, and a caller can join the faces at equal vertices.
pub fn isosurfaces_3d(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    values: ArrayView3<'_, f64>,
    levels: &[f64],
    limits: &FieldLimits,
) -> Result<IsosurfaceData> {
    if values.dim() != (z.len(), y.len(), x.len()) {
        return Err(invalid("isosurface values must have shape [z,y,x]"));
    }
    let cells = x
        .len()
        .saturating_sub(1)
        .checked_mul(y.len().saturating_sub(1))
        .and_then(|n| n.checked_mul(z.len().saturating_sub(1)))
        .ok_or_else(|| invalid("grid size overflow"))?;
    validate_grid(&[x, y, z], values.len(), cells, levels, limits)?;
    let mut output = IsosurfaceData::default();
    let mut seen = BTreeSet::new();
    for k in 0..z.len().saturating_sub(1) {
        for j in 0..y.len().saturating_sub(1) {
            for i in 0..x.len().saturating_sub(1) {
                let indices = [
                    [0, 0, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [1, 0, 1],
                    [1, 1, 1],
                    [0, 1, 1],
                ];
                let p = indices.map(|[a, b, c]| [x[i + a], y[j + b], z[k + c]]);
                let v = indices.map(|[a, b, c]| values[[k + c, j + b, i + a]]);
                if v.iter().any(|v| !v.is_finite()) {
                    output.skipped_cells += 1;
                    continue;
                }
                for (level_index, &level) in levels.iter().enumerate() {
                    // The level surface crosses a voxel only when its corners lie on both sides.
                    // Otherwise every tetrahedron has zero or four corners below and emits nothing.
                    let below_voxel = v.iter().filter(|&&value| value < level).count();
                    if below_voxel == 0 || below_voxel == 8 {
                        continue;
                    }
                    for t in [
                        [0, 1, 2, 6],
                        [0, 2, 3, 6],
                        [0, 3, 7, 6],
                        [0, 7, 4, 6],
                        [0, 4, 5, 6],
                        [0, 5, 1, 6],
                    ] {
                        // Split the four corners by side, in tetrahedron order. Fixed arrays avoid heap use.
                        let mut below = [0usize; 4];
                        let mut above = [0usize; 4];
                        let (mut below_count, mut above_count) = (0, 0);
                        for a in t {
                            if v[a] < level {
                                below[below_count] = a;
                                below_count += 1;
                            } else {
                                above[above_count] = a;
                                above_count += 1;
                            }
                        }
                        // Each triangle vertex is the level crossing on one tetrahedron edge,
                        // stored as the corner pair (corner below, corner above).
                        let mut triangles = [[(0usize, 0usize); 3]; 2];
                        let mut triangle_count = 0;
                        if below_count == 1 {
                            let a = below[0];
                            triangles[0] = [(a, above[0]), (a, above[1]), (a, above[2])];
                            triangle_count = 1;
                        } else if above_count == 1 {
                            let a = above[0];
                            triangles[0] = [(below[0], a), (below[1], a), (below[2], a)];
                            triangle_count = 1;
                        } else if below_count == 2 {
                            let [a, b] = [below[0], below[1]];
                            let [c, d] = [above[0], above[1]];
                            triangles = [[(a, c), (a, d), (b, d)], [(a, c), (b, d), (b, c)]];
                            triangle_count = 2;
                        }
                        if triangle_count == 0 {
                            continue;
                        }
                        // Outward winding: the normal of each triangle points from the corners
                        // below the level toward the corners above it. The test uses local voxel
                        // coordinates (see the function documentation).
                        let local = |corner: usize| indices[corner].map(|offset| offset as f64);
                        let mean = |corners: &[usize], axis: usize| {
                            corners.iter().map(|&c| local(c)[axis]).sum::<f64>()
                                / corners.len() as f64
                        };
                        let toward: [f64; 3] = std::array::from_fn(|axis| {
                            mean(&above[..above_count], axis) - mean(&below[..below_count], axis)
                        });
                        for edges in &mut triangles[..triangle_count] {
                            let [q0, q1, q2] = edges
                                .map(|(a, b)| interpolate(local(a), local(b), v[a], v[b], level));
                            let normal = triangle_normal(&[q0?, q1?, q2?]);
                            let side: f64 = (0..3).map(|i| normal[i] * toward[i]).sum();
                            if side < 0.0 {
                                edges.swap(1, 2);
                            }
                        }
                        for edges in &triangles[..triangle_count] {
                            let [p0, p1, p2] =
                                edges.map(|(a, b)| interpolate(p[a], p[b], v[a], v[b], level));
                            let points = [p0?, p1?, p2?];
                            if points[0] == points[1]
                                || points[1] == points[2]
                                || points[0] == points[2]
                            {
                                continue;
                            }
                            let mut keys = points.map(point_key);
                            keys.sort();
                            if seen.insert((level_index, keys)) {
                                push_bounded(
                                    &mut output.triangles,
                                    LevelTriangle { level, points },
                                    limits,
                                )?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(output)
}

/// Check finite ordered nodes, nonzero limits, unique levels, and bounded node/cell work.
fn validate_grid(
    axes: &[&[f64]],
    nodes: usize,
    cells: usize,
    levels: &[f64],
    limits: &FieldLimits,
) -> Result<()> {
    if limits.max_nodes == 0
        || limits.max_cell_levels == 0
        || limits.max_primitives == 0
        || nodes > limits.max_nodes
        || levels.is_empty()
        || levels.len() > 64
        || levels.iter().any(|v| !v.is_finite())
        || cells
            .checked_mul(levels.len())
            .is_none_or(|n| n > limits.max_cell_levels)
    {
        return Err(invalid(
            "sampled field exceeds bounds or has invalid levels/limits",
        ));
    }
    let mut seen = BTreeSet::new();
    for &level in levels {
        if !seen.insert(if level == 0.0 { 0 } else { level.to_bits() }) {
            return Err(invalid("sampled field levels must be distinct"));
        }
    }
    for axis in axes {
        if axis.len() > limits.max_nodes || axis.iter().any(|v| !v.is_finite()) {
            return Err(invalid("grid coordinates must be bounded and finite"));
        }
        check_order(axis.iter().copied(), CoordinateOrder::StrictlyIncreasing)?;
    }
    Ok(())
}

/// Intersect an edge with a finite scalar level using scaled scalar differences.
fn interpolate<const N: usize>(
    a: [f64; N],
    b: [f64; N],
    va: f64,
    vb: f64,
    level: f64,
) -> Result<[f64; N]> {
    let axis = crate::Axis {
        low: va.min(vb),
        high: va.max(vb),
    };
    let fraction = axis.fraction(level).clamp(0.0, 1.0);
    let t = if va < vb { fraction } else { 1.0 - fraction };
    let point = std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t);
    if point.iter().any(|v| !v.is_finite()) {
        return Err(invalid("level intersection coordinate overflow"));
    }
    Ok(point)
}

/// Return the normal `(p1 - p0) × (p2 - p0)` of a triangle, unnormalized.
///
/// Input: three finite vertices. Output: a vector whose direction follows the vertex order by the
/// right-hand rule and whose length is twice the triangle area; zero for a degenerate triangle.
fn triangle_normal(p: &[[f64; 3]; 3]) -> [f64; 3] {
    let u: [f64; 3] = std::array::from_fn(|i| p[1][i] - p[0][i]);
    let v: [f64; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

/// Bound retained boundary geometry before adding the next primitive.
fn push_bounded<T>(items: &mut Vec<T>, value: T, limits: &FieldLimits) -> Result<()> {
    if items.len() >= limits.max_primitives {
        return Err(invalid("sampled boundary exceeds output primitive limit"));
    }
    items.push(value);
    Ok(())
}

/// Create stable exact endpoint keys, treating signed zero as the same coordinate.
fn point_key<const N: usize>(point: [f64; N]) -> [u64; N] {
    point.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

/// Join the segments of one level into polylines: segments that share an endpoint follow each
/// other. Endpoints count as shared when they agree to 10^-6 of the axis spans `spans`, because
/// neighbor cells compute a shared edge crossing in different operation orders. An open curve
/// starts at an endpoint used by one segment; a closed curve returns to its first point. Where
/// more than two segments meet, the walk continues on one of them and the others start new
/// polylines. Every segment is used once.
pub(crate) fn polylines(segments: &[&ContourSegment], spans: [f64; 2]) -> Vec<Vec<[f64; 2]>> {
    // Keys are positions relative to a common origin in millionths of the span, so large
    // coordinate offsets do not saturate the integer conversion.
    let origin = segments.first().map_or([0.0, 0.0], |s| s.points[0]);
    let key = |p: [f64; 2]| -> [i64; 2] {
        [0, 1].map(|i| ((p[i] - origin[i]) / spans[i] * 1e6).round() as i64)
    };
    let mut at: std::collections::BTreeMap<[i64; 2], Vec<usize>> = Default::default();
    for (index, segment) in segments.iter().enumerate() {
        for point in segment.points {
            at.entry(key(point)).or_default().push(index);
        }
    }
    let mut used = vec![false; segments.len()];
    let mut chains = Vec::new();
    // Open curves first (their ends have one segment), then the closed curves that remain.
    let mut starts: Vec<usize> = (0..segments.len())
        .filter(|&i| segments[i].points.iter().any(|&p| at[&key(p)].len() == 1))
        .collect();
    starts.extend(0..segments.len());
    for first in starts {
        if used[first] {
            continue;
        }
        used[first] = true;
        let [a, b] = segments[first].points;
        // Begin at the end of the first segment that no other segment continues, if any.
        let (begin, mut tip) = if at[&key(a)].len() == 1 {
            (a, b)
        } else {
            (b, a)
        };
        let mut chain = vec![begin, tip];
        while let Some(&next) = at[&key(tip)].iter().find(|&&i| !used[i]) {
            used[next] = true;
            let [c, d] = segments[next].points;
            tip = if key(c) == key(tip) { d } else { c };
            chain.push(tip);
        }
        chains.push(chain);
    }
    chains
}

/// Return the color of contour level `index` of the ascending `levels`: the diverging map when
/// the levels have both signs (zero grey, the extremes kept away from near-black), otherwise the
/// sequential ramp of [`level_color`].
pub(crate) fn contour_color(index: usize, levels: &[f64]) -> [u8; 3] {
    let (low, high) = (levels[0], levels[levels.len() - 1]);
    if low < 0.0 && high > 0.0 {
        let level = levels[index];
        let fraction = if level >= 0.0 {
            0.5 + 0.42 * level / high
        } else {
            0.5 - 0.42 * level / low
        };
        crate::style::diverging_color(fraction)
    } else {
        level_color(index, levels.len())
    }
}

/// Return the color of level `index` of `count` ascending levels on the sequential blue ramp.
/// The ramp starts at 0.35, not 0, so the lowest level keeps contrast on white.
pub(crate) fn level_color(index: usize, count: usize) -> [u8; 3] {
    if count <= 1 {
        return crate::style::BLUE;
    }
    crate::style::sequential_color(0.35 + 0.65 * index as f64 / (count - 1) as f64)
}

/// Format a value with three significant digits as plain text, for labels escaped later.
/// Values from 0.001 to below 100000 use decimals; others use "a.bc×10^k".
pub(crate) fn number_text(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return crate::frame::number(value);
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-3..5).contains(&exponent) {
        crate::frame::number(value)
    } else {
        let mantissa =
            crate::frame::signed(crate::frame::scale_by_power_of_ten(value, -exponent), 2);
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        format!("{mantissa}×10^{}", crate::frame::signed(exponent as f64, 0))
    }
}
