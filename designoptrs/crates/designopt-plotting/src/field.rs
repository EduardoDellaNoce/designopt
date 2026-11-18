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
    /// Three finite `[x,y,z]` vertices. Winding does not claim an outward model normal.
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
/// Levels are ordered quantities, so their colors follow a light-to-dark blue ramp from the lowest
/// to the highest level, and the legend lists them in ascending order with three significant digits.
/// Each level also carries one inline label at a middle segment. When both axis labels end with
/// the same unit in parentheses, such as "(mm)", both axes use one screen scale.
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
    let mut series: Vec<Series2d> = levels
        .iter()
        .enumerate()
        .map(|(index, &level)| Series2d {
            label: format!("level {}", number_text(level)),
            points: Vec::new(),
            color: level_color(index, levels.len()),
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        })
        .collect();
    for segment in &data.segments {
        let index = levels
            .iter()
            .position(|&level| level == segment.level)
            .expect("every segment level is listed");
        series[index]
            .points
            .extend([segment.points[0], segment.points[1], [f64::NAN, f64::NAN]]);
    }
    // Separator records are rendering control records, not missing numerical samples.
    let mut expanded = options.clone();
    expanded.max_points = options
        .max_points
        .checked_add(data.segments.len())
        .ok_or_else(|| invalid("contour size overflow"))?;
    // Each level gets one inline label at the middle segment of its list, in the level color.
    let labels = levels
        .iter()
        .enumerate()
        .filter_map(|(index, &level)| {
            let segments: Vec<_> = data.segments.iter().filter(|s| s.level == level).collect();
            let middle = segments.get(segments.len() / 2)?;
            let point = [
                middle.points[0][0] * 0.5 + middle.points[1][0] * 0.5,
                middle.points[0][1] * 0.5 + middle.points[1][1] * 0.5,
            ];
            Some((point, number_text(level), level_color(index, levels.len())))
        })
        .collect();
    let extras = DiagnosticExtras {
        equal_aspect: crate::frame::shared_unit(options),
        line_width: Some(1.5),
        labels,
        items: "records",
        gap_marks: false,
        missing_cells: data.omitted_cells.clone(),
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
                        let mut triangles = [[[0.0; 3]; 3]; 2];
                        let mut triangle_count = 0;
                        if below_count == 1 || above_count == 1 {
                            let (single, other) = if below_count == 1 {
                                (&below, &above)
                            } else {
                                (&above, &below)
                            };
                            let a = single[0];
                            triangles[0] = [
                                interpolate(p[a], p[other[0]], v[a], v[other[0]], level)?,
                                interpolate(p[a], p[other[1]], v[a], v[other[1]], level)?,
                                interpolate(p[a], p[other[2]], v[a], v[other[2]], level)?,
                            ];
                            triangle_count = 1;
                        } else if below_count == 2 {
                            let [a, b] = [below[0], below[1]];
                            let [c, d] = [above[0], above[1]];
                            let ac = interpolate(p[a], p[c], v[a], v[c], level)?;
                            let ad = interpolate(p[a], p[d], v[a], v[d], level)?;
                            let bc = interpolate(p[b], p[c], v[b], v[c], level)?;
                            let bd = interpolate(p[b], p[d], v[b], v[d], level)?;
                            triangles = [[ac, ad, bd], [ac, bd, bc]];
                            triangle_count = 2;
                        }
                        for &points in &triangles[..triangle_count] {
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
