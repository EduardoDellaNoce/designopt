// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Piecewise-linear level boundaries from caller-supplied sampled scalar fields.

use crate::diagnostic::{
    CoordinateOrder, DiagnosticExtras, Series2d, SeriesStyle, check_order, diagnostic_layout,
};
use crate::{AxesOptions, FigureOptions, Result, SvgPlot, invalid};
use ndarray::{ArrayView2, ArrayView3};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

/// Bounds on sampled-field work and generated boundary primitives.
#[derive(Clone, Debug)]
pub struct FieldLimits {
    /// Maximum supplied scalar nodes, at least 1. Default: 1 000 000.
    pub max_nodes: usize,
    /// Maximum cells (2D cells or 3D voxels) times the requested level count, at least 1.
    /// Default: 1 000 000.
    pub max_cell_levels: usize,
    /// Maximum generated segments, triangles, or crossing coordinates, at least 1. Default:
    /// 1 000 000.
    pub max_primitives: usize,
}

impl Default for FieldLimits {
    /// Return the defaults that the field docs state.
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

/// Find the crossings of a finite level in a sampled one-dimensional piecewise-linear field.
///
/// `x` holds finite, strictly increasing coordinates, with one value per coordinate. The result
/// holds the crossing coordinates in increasing order. Exact level nodes appear once; constant
/// on-level stretches return their supplied nodes. Nonfinite values break intervals: no crossing
/// is inferred across missing values.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for `x` and `values` of different lengths, a
/// nonfinite `level`, coordinates that are not finite and strictly increasing, a zero limit, more
/// nodes or cells than `limits` admit, or more crossings than `limits.max_primitives`.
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

/// Extract contour segments from scalar rows indexed `[y, x]`.
///
/// `x` and `y` hold finite, strictly increasing nodes; `levels` are finite, distinct, and at most
/// 64. Each cell is split along its lower-left/upper-right diagonal, and the field is
/// interpolated linearly in each triangle. This deterministic rule resolves saddle ambiguity and
/// can differ from bilinear contour placement. Nonfinite corners omit the whole cell. Plateau
/// interiors have no unique curve and emit no interior segments. The segments approximate the
/// sampled interpolant; they do not certify the underlying model.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for `values` of another shape than `[y.len(),
/// x.len()]`, levels outside their domain, nodes that are not finite and strictly increasing, a
/// zero limit, or more nodes, cell-level pairs, or segments than `limits` admit.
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

/// Draw supplied contours with one labeled color per level.
///
/// Levels of one sign follow a light-to-dark blue ramp from the lowest to the highest level. Levels
/// of both signs follow the diverging map of the signed heatmaps (blue negative, grey zero, ochre
/// positive), and negative levels are dashed, so the sign survives grayscale printing. The legend
/// lists the levels in ascending order with three significant digits. Each connected curve of a
/// level (segments that share endpoints) of at least three segments carries an inline label at its
/// middle segment, at most eight per level; a label closer than 6 % of the axis spans to an earlier
/// label is left out. `color_label`, when not empty, names the contoured quantity with its units in
/// a note, such as "contour levels of pressure (kPa)". The screen scale follows the spatial-view
/// rule of [`AxesOptions::equal_aspect`]. Omitted source cells (`data.omitted_cells`) get a grey
/// hatch, named in the legend. `plotted` and `skipped` count segments; the omitted cells stay in
/// [`ContourData`].
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, a scale that is not
/// linear, a `color_label` over 4096 bytes or with a character that XML 1.0 forbids, more segment
/// endpoints or omitted cells than `figure.max_points`, an omitted cell that is not
/// a finite ordered rectangle, nonfinite geometry, or more than 64 levels.
pub fn contour_svg(
    data: &ContourData,
    color_label: &str,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    crate::validate_label(color_label)?;
    if data.segments.len() > figure.max_points / 2 {
        return Err(invalid("contour endpoints exceed plot point limit"));
    }
    if data.omitted_cells.len() > figure.max_points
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
    let expanded = FigureOptions {
        max_points: figure
            .max_points
            .checked_add(2 * separators)
            .ok_or_else(|| invalid("contour size overflow"))?,
        ..figure.clone()
    };
    // `color_label` names the contoured quantity in a note, since the levels have no key.
    let extras = DiagnosticExtras {
        layers: Vec::new(),
        note: if color_label.is_empty() {
            String::new()
        } else {
            format!("contour levels of {}", figure.text().markup(color_label))
        },
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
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
    let mut plot = diagnostic_layout(&series, &[], &[], &expanded, axes, &extras)?;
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

/// Extract level surfaces from a grid indexed `[z, y, x]` with marching tetrahedra.
///
/// The axes and `levels` have the domains of [`contours_2d`]. Each voxel is split into six
/// tetrahedra around the 000-to-111 body diagonal. A voxel with all eight corners on one side of
/// a level has no crossing and is skipped for that level. Linear edge intersections form one
/// triangle or a consistently split quadrilateral per tetrahedron. Missing corners omit the whole
/// voxel. Flat on-level volumes do not define a unique surface. The triangles describe the
/// sampled interpolant, without an error bound for the original model.
///
/// Every triangle is ordered so that its normal `(p1 - p0) × (p2 - p0)` points toward the
/// corners above the level, which is outward for the region below the level. A field that is
/// below the level inside a region and above it on every grid border, such as the padded
/// classification of a candidate slice, therefore gives a closed surface with outward normals, and
/// a renderer can skip its back faces. The order is decided exactly, without crossing coordinates:
/// list the corners of the tetrahedron below the level first and the corners above second, each
/// group in tetrahedron order, and take the sign of the determinant of their offsets in the voxel
/// (0 or 1 on each axis, so the arithmetic is exact). A positive sign keeps the order in which the
/// triangle vertices are built, and a negative sign swaps two vertices. This is the case
/// orientation of marching tetrahedra.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for `values` of another shape than the axes, the
/// input errors of [`contours_2d`], or more triangles than `limits.max_primitives`.
///
/// # Notes
///
/// For the standard tetrahedron `(0,0,0), (1,0,0), (0,1,0), (0,0,1)` in this listing, the
/// built triangles of every case (one, two, or three corners below) point toward the corners
/// above. An affine map with the determinant `D` sends each crossing to the crossing with the same
/// fraction along the image edge and multiplies `normal · direction` by `D`, so the built order of
/// any tetrahedron points toward the corners above exactly when its determinant is positive. The
/// axes increase strictly, so the map from voxel offsets to physical coordinates scales each axis
/// by a positive width and keeps the sign. The rule therefore holds for any finite axes and any
/// crossing fractions, also when a crossing rounds onto a corner. The crossing coordinates are
/// rounded afterwards, so a sliver triangle at the rounding scale can still appear turned; it
/// covers almost no area.
pub fn isosurfaces_3d(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    values: ArrayView3<'_, f64>,
    levels: &[f64],
    limits: &FieldLimits,
) -> Result<IsosurfaceData> {
    marching_tetrahedra(x, y, z, values, levels, limits, None)
}

/// The grid edge of a crossing vertex: the sorted flat indices of its two grid nodes, with the
/// node `[k, j, i]` of a `[z, y, x]` grid at `(k * ny + j) * nx + i`.
pub(crate) type GridEdge = [usize; 2];

/// The crossing triangles of an extraction in grid-edge identity, for an exact closedness check.
#[derive(Debug, Default)]
pub(crate) struct CrossingFaces {
    /// The grid edges of the vertices of every crossing triangle, in winding order: the returned
    /// triangles and also the triangles that the extraction drops (repeated vertices or a
    /// repeated vertex set). Two vertices on one grid edge are the same crossing of the sampled
    /// interpolant, even when two tetrahedra compute its coordinates with different last bits.
    pub(crate) faces: Vec<[GridEdge; 3]>,
    /// True when a dropped triangle with a repeated vertex set has area ([`has_area`]) and winds
    /// against the returned triangle with the same vertices, so the returned triangles miss one
    /// side of that face.
    pub(crate) dropped_opposite: bool,
}

/// Extract level triangles as [`isosurfaces_3d`] does, and record their crossings in grid-edge
/// identity.
///
/// Inputs and output: those of [`isosurfaces_3d`], with the same triangles, plus `crossings`
/// (see [`CrossingFaces`]), which this call fills.
pub(crate) fn isosurfaces_3d_with_edges(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    values: ArrayView3<'_, f64>,
    levels: &[f64],
    limits: &FieldLimits,
    crossings: &mut CrossingFaces,
) -> Result<IsosurfaceData> {
    marching_tetrahedra(x, y, z, values, levels, limits, Some(crossings))
}

/// Run marching tetrahedra for [`isosurfaces_3d`] and, when `crossings` is given, record every
/// crossing triangle in grid-edge identity (see [`isosurfaces_3d_with_edges`]).
fn marching_tetrahedra(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    values: ArrayView3<'_, f64>,
    levels: &[f64],
    limits: &FieldLimits,
    mut crossings: Option<&mut CrossingFaces>,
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
    let mut seen = BTreeMap::new();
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
                let node = indices.map(|[a, b, c]| ((k + c) * y.len() + j + b) * x.len() + i + a);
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
                        // Each vertex is the crossing on one tetrahedron edge; `corners` keeps the
                        // two corners of that edge for the grid-edge identity.
                        let mut triangles = [[[0.0; 3]; 3]; 2];
                        let mut corners = [[[0usize; 2]; 3]; 2];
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
                            corners[0] = [[a, other[0]], [a, other[1]], [a, other[2]]];
                            triangle_count = 1;
                        } else if below_count == 2 {
                            let [a, b] = [below[0], below[1]];
                            let [c, d] = [above[0], above[1]];
                            let ac = interpolate(p[a], p[c], v[a], v[c], level)?;
                            let ad = interpolate(p[a], p[d], v[a], v[d], level)?;
                            let bc = interpolate(p[b], p[c], v[b], v[c], level)?;
                            let bd = interpolate(p[b], p[d], v[b], v[d], level)?;
                            triangles = [[ac, ad, bd], [ac, bd, bc]];
                            corners = [[[a, c], [a, d], [b, d]], [[a, c], [b, d], [b, c]]];
                            triangle_count = 2;
                        }
                        if triangle_count == 0 {
                            continue;
                        }
                        // Outward winding from the exact case orientation (see the function
                        // documentation): the corners below first, then the corners above.
                        let mut listed = [0usize; 4];
                        listed[..below_count].copy_from_slice(&below[..below_count]);
                        listed[below_count..].copy_from_slice(&above[..above_count]);
                        let offsets = listed.map(|corner| indices[corner].map(|o| o as f64));
                        if orientation(&offsets) < 0.0 {
                            for (points, pair) in triangles.iter_mut().zip(&mut corners) {
                                points.swap(1, 2);
                                pair.swap(1, 2);
                            }
                        }
                        for (&points, pair) in triangles.iter().zip(&corners).take(triangle_count) {
                            if let Some(crossings) = crossings.as_deref_mut() {
                                crossings.faces.push(pair.map(|[a, b]| {
                                    let (a, b) = (node[a], node[b]);
                                    [a.min(b), a.max(b)]
                                }));
                            }
                            if points[0] == points[1]
                                || points[1] == points[2]
                                || points[0] == points[2]
                            {
                                continue;
                            }
                            let keys = points.map(point_key);
                            let mut sorted = keys;
                            sorted.sort();
                            // The first triangle with a vertex set is kept; its winding parity
                            // tells whether a repeat winds the other way.
                            match seen.entry((level_index, sorted)) {
                                Entry::Vacant(entry) => {
                                    entry.insert(odd_order(&keys));
                                    push_bounded(
                                        &mut output.triangles,
                                        LevelTriangle { level, points },
                                        limits,
                                    )?;
                                }
                                Entry::Occupied(entry) => {
                                    if let Some(crossings) = crossings.as_deref_mut() {
                                        crossings.dropped_opposite |=
                                            *entry.get() != odd_order(&keys) && has_area(&points);
                                    }
                                }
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

/// Return the orientation of a tetrahedron: the determinant of `q1 - q0`, `q2 - q0`, and `q3 - q0`.
///
/// Input: four corners. Output: six times the signed volume; positive for a right-handed corner
/// order such as `(0,0,0), (1,0,0), (0,1,0), (0,0,1)`, negative for a left-handed order, and zero
/// for flat corners. For the voxel offsets 0 and 1 of marching tetrahedra the products are small
/// integers, so the value is exact.
fn orientation(q: &[[f64; 3]; 4]) -> f64 {
    let e: [[f64; 3]; 3] = std::array::from_fn(|n| std::array::from_fn(|i| q[n + 1][i] - q[0][i]));
    e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
        - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
        + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])
}

/// Return the parity of a vertex order: true when sorting the three distinct keys takes an odd
/// number of swaps.
///
/// Two triangles with the same three vertices wind the same way exactly when their parities agree,
/// because the cyclic orders of three items are the even permutations of one of them.
pub(crate) fn odd_order<T: Ord>(keys: &[T; 3]) -> bool {
    let inversions =
        u8::from(keys[0] > keys[1]) + u8::from(keys[0] > keys[2]) + u8::from(keys[1] > keys[2]);
    inversions % 2 == 1
}

/// Return true unless the triangle is certainly flat: false only when its three vertices share two
/// coordinates exactly, so that they lie on one line parallel to an axis.
///
/// Input: three distinct finite vertices. The test only compares coordinates and computes no
/// product, so no rounding, overflow, or underflow at any coordinate scale can report a triangle
/// with area as flat. It is conservative: other collinear vertices also count as area. The flat
/// faces that matter are those that the clamp of a candidate slice folds onto one edge of its
/// envelope: their vertices share the two exact coordinates of that edge.
pub(crate) fn has_area(p: &[[f64; 3]; 3]) -> bool {
    let shared = (0..3)
        .filter(|&axis| p[0][axis] == p[1][axis] && p[1][axis] == p[2][axis])
        .count();
    shared < 2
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
