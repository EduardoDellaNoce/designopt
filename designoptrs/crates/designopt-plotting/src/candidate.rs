//! Draw candidate-region slices from authoritative membership labels and signed scores.
//!
//! A slice fixes omitted coordinates. Scores locate boundaries between differently labeled grid nodes.
//! Thin features can be missed. This sampled display does not certify unqueried designs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    Axis, Canvas, FieldLimits, PlotOptions, Result, Scene3d, SvgPlot, Triangle3d, invalid,
    isosurfaces_3d,
};
use designopt_core::DesignBox;
use ndarray::{Array2, Array3, ArrayView2};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// Fractional grid spacing, queried-node admission, and membership query batching.
#[derive(Debug, Clone)]
pub struct CandidatePlotOptions {
    /// Finite fraction in (0,1]. None selects 0.001 in 1D/2D and 0.01 in 3D.
    pub step_size: Option<f64>,
    /// Cap on queried grid nodes only. None removes this cap. Synthetic outside nodes do not count.
    pub maximum_grid_points: Option<usize>,
    /// Positive rows per classification call. None queries every grid node in one call.
    pub membership_batch_size: Option<usize>,
}

impl Default for CandidatePlotOptions {
    /// Admit two million queried nodes and classify at most ten thousand designs per call.
    fn default() -> Self {
        Self {
            step_size: None,
            maximum_grid_points: Some(2_000_000),
            membership_batch_size: Some(10_000),
        }
    }
}

/// Exact grid counts before any envelope coordinate, sample, or membership array is allocated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateGridPlan {
    pub segments_per_axis: usize,
    pub nodes_per_axis: usize,
    pub node_count: usize,
    pub displayed_dimensions: usize,
}

impl CandidatePlotOptions {
    /// Count and admit the queried grid for one, two, or three displayed coordinates.
    /// Each axis has ceil(1/step_size) equal segments and includes both envelope endpoints.
    /// Reject invalid options and unrepresentable counts before allocating any grid array.
    pub fn plan(&self, displayed_dimensions: usize) -> Result<CandidateGridPlan> {
        if !(1..=3).contains(&displayed_dimensions) {
            return Err(invalid(
                "candidate slices require one to three displayed dimensions",
            ));
        }
        let step = self.step_size.unwrap_or(if displayed_dimensions == 3 {
            0.01
        } else {
            0.001
        });
        if !step.is_finite() || !(0.0 < step && step <= 1.0) {
            return Err(invalid("step_size must lie in (0,1]"));
        }
        if self.maximum_grid_points == Some(0) || self.membership_batch_size == Some(0) {
            return Err(invalid(
                "maximum_grid_points and membership_batch_size must be positive or None",
            ));
        }
        let segments = (1.0 / step).ceil();
        if !segments.is_finite() || segments >= usize::MAX as f64 {
            return Err(invalid("candidate grid node count is not representable"));
        }
        let segments_per_axis = segments as usize;
        let nodes_per_axis = segments_per_axis
            .checked_add(1)
            .ok_or_else(|| invalid("candidate grid node count overflows"))?;
        let node_count = nodes_per_axis
            .checked_pow(displayed_dimensions as u32)
            .ok_or_else(|| invalid("candidate grid node count overflows"))?;
        if self.maximum_grid_points.is_some_and(|cap| node_count > cap) {
            return Err(invalid(
                "candidate grid exceeds maximum_grid_points; increase step_size",
            ));
        }
        Ok(CandidateGridPlan {
            segments_per_axis,
            nodes_per_axis,
            node_count,
            displayed_dimensions,
        })
    }
}

/// Detached candidate slice geometry and exact classification counts.
/// Exactly one geometry group is used: intervals in 1D, filled triangles in 2D, indexed triangles in 3D.
#[derive(Debug, Clone, Default)]
pub struct CandidateSliceData {
    pub dimensions: Vec<usize>,
    pub query_count: usize,
    pub classification_batches: usize,
    pub intervals: Vec<[f64; 2]>,
    pub filled_triangles: Vec<[[f64; 2]; 3]>,
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
}

/// Classify and draw one candidate-region slice without opening a figure.
///
/// Inputs are finite ordered design bounds, a finite plot envelope of the same dimension,
/// one to three distinct displayed coordinates, and one fixed value per original coordinate.
/// Displayed entries in fixed_variables are replaced. Other entries must be finite and inside bounds.
/// The classifier returns one authoritative label and one signed score per row. NaN and infinite scores are permitted.
/// Return detached geometry plus actual queried-node and classification-batch counts. A callback error returns no partial result.
///
/// 1D joins inside runs and interpolates endpoints only from finite sign-consistent neighbor scores.
/// 2D fills a marching-squares interpolant. Saddle connectivity uses the sign of the mean corner score.
/// Consecutive cells with four accepted corners in one grid row become one rectangle of two triangles.
/// 3D reuses native marching tetrahedra on a unit grid, clips an outside layer, then maps the vertices to physical coordinates.
/// Affine scores are exact where preprocessing preserves their values. In 2D/3D an accepted exact zero becomes -spacing(border).
/// Its crossing toward a positive score s moves by e/(e+s) of the edge, where e=spacing(border).
/// This displacement can approach one grid step for scores much smaller than one.
/// Each 3D vertex stays within one grid step per coordinate of a membership change. Triangle interiors are not certified.
/// A planar 3D envelope gives one sheet. A line or point envelope gives no triangles and is never widened.
pub fn candidate_slice<F>(
    bounds: &DesignBox,
    plot_envelope: &DesignBox,
    dimensions: &[usize],
    fixed_variables: &[f64],
    classifier: &mut F,
    options: &CandidatePlotOptions,
) -> Result<CandidateSliceData>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<(Vec<bool>, Vec<f64>)> + ?Sized,
{
    let plan = options.plan(dimensions.len())?;
    if bounds.dimension() != plot_envelope.dimension()
        || fixed_variables.len() != bounds.dimension()
        || dimensions.iter().any(|&axis| axis >= bounds.dimension())
        || dimensions.iter().copied().collect::<BTreeSet<_>>().len() != dimensions.len()
    {
        return Err(invalid(
            "candidate slice bounds, dimensions, and fixed coordinates must align",
        ));
    }
    for (axis, &value) in fixed_variables.iter().enumerate() {
        if !dimensions.contains(&axis)
            && (!value.is_finite() || value < bounds.lower()[axis] || value > bounds.upper()[axis])
        {
            return Err(invalid(
                "fixed candidate coordinates must be finite and inside the design bounds",
            ));
        }
    }
    let n = plan.nodes_per_axis;
    let count = plan.node_count;
    let k = dimensions.len();
    let lower =
        ndarray::Array1::from_iter(dimensions.iter().map(|&axis| plot_envelope.lower()[axis]));
    let upper =
        ndarray::Array1::from_iter(dimensions.iter().map(|&axis| plot_envelope.upper()[axis]));
    let envelope = DesignBox::new(lower, upper)?;
    let fractions = Array2::from_shape_fn((n, k), |(row, _)| {
        row as f64 / plan.segments_per_axis as f64
    });
    let coordinates = envelope.interpolate(fractions.view())?;
    let mut inside = Vec::with_capacity(count);
    let mut score = Vec::with_capacity(count);
    let mut batches = 0;
    let batch_rows = options.membership_batch_size.unwrap_or(count);
    for start in (0..count).step_by(batch_rows) {
        let rows = batch_rows.min(count - start);
        let mut designs = Array2::from_shape_fn((rows, bounds.dimension()), |(_, axis)| {
            fixed_variables[axis]
        });
        for row in 0..rows {
            for (displayed, &axis) in dimensions.iter().enumerate() {
                let divisor = if k == 3 {
                    n.pow((k - displayed - 1) as u32)
                } else {
                    n.pow(displayed as u32)
                };
                designs[(row, axis)] = coordinates[((start + row) / divisor % n, displayed)];
            }
        }
        let (labels, scores) = classifier(designs.view())?;
        if labels.len() != rows || scores.len() != rows {
            return Err(invalid(
                "candidate classification must return one label and score per queried row",
            ));
        }
        inside.extend(labels);
        score.extend(scores);
        batches += 1;
    }
    let mut result = CandidateSliceData {
        dimensions: dimensions.to_vec(),
        query_count: count,
        classification_batches: batches,
        ..Default::default()
    };
    if k == 1 {
        result.intervals = intervals(&coordinates.column(0).to_vec(), &inside, &score);
    } else if k == 2 {
        result.filled_triangles = filled_region(&coordinates, &inside, &score);
    } else {
        (result.vertices, result.faces) = closed_surface(&envelope, n, &inside, &score)?;
    }
    Ok(result)
}

/// Locate each connected inside run, using only finite scores whose signs agree with the authoritative labels.
fn intervals(coordinates: &[f64], inside: &[bool], scores: &[f64]) -> Vec<[f64; 2]> {
    let usable = |index: usize| {
        scores[index].is_finite()
            && if inside[index] {
                scores[index] <= 0.0
            } else {
                scores[index] > 0.0
            }
    };
    let crossing = |outside: usize, accepted: usize| {
        let scale = scores[outside].abs().max(scores[accepted].abs());
        let a = scores[outside] / scale;
        let b = scores[accepted] / scale;
        let fraction = a / (a - b);
        coordinates[outside] * (1.0 - fraction) + coordinates[accepted] * fraction
    };
    let mut result = Vec::new();
    let mut index = 0;
    while index < inside.len() {
        if !inside[index] {
            index += 1;
            continue;
        }
        let start = index;
        while index + 1 < inside.len() && inside[index + 1] {
            index += 1;
        }
        let stop = index;
        let lower = if start > 0 && usable(start - 1) && usable(start) {
            crossing(start - 1, start)
        } else {
            coordinates[start]
        };
        let upper = if stop + 1 < inside.len() && usable(stop + 1) && usable(stop) {
            crossing(stop + 1, stop)
        } else {
            coordinates[stop]
        };
        result.push([lower, upper]);
        index += 1;
    }
    result
}

/// Make finite scores agree with authoritative labels and give accepted zero nodes an interior side.
/// The border is max(1,max(abs(finite scores))). Its next representable spacing is the tiny replacement magnitude.
fn contour_scores(inside: &[bool], scores: &[f64]) -> (Vec<f64>, f64) {
    let border = scores
        .iter()
        .filter(|value| value.is_finite())
        .fold(1.0f64, |a, b| a.max(b.abs()));
    let next = f64::from_bits(border.to_bits() + 1);
    // At f64::MAX the next value is infinity. The lower adjacent spacing is the finite same-binade spacing.
    let tiny = if next.is_finite() {
        next - border
    } else {
        border - f64::from_bits(border.to_bits() - 1)
    };
    let prepared = inside
        .iter()
        .zip(scores)
        .map(|(&accepted, &score)| {
            let consistent = if accepted { score <= 0.0 } else { score > 0.0 };
            let value = if consistent {
                score
            } else if accepted {
                -tiny
            } else {
                tiny
            };
            if value == f64::INFINITY {
                border
            } else if value == f64::NEG_INFINITY {
                -border
            } else if value == 0.0 {
                -tiny
            } else {
                value
            }
        })
        .collect();
    (prepared, border)
}

/// Interpolate one finite zero crossing with scaled magnitudes to avoid overflow.
fn zero_crossing<const K: usize>(a: [f64; K], b: [f64; K], va: f64, vb: f64) -> [f64; K] {
    let scale = va.abs().max(vb.abs());
    let ra = va.abs() / scale;
    let rb = vb.abs() / scale;
    let fraction = ra / (ra + rb);
    std::array::from_fn(|axis| a[axis] * (1.0 - fraction) + b[axis] * fraction)
}

/// Fill each marching-squares cell. The repeated outside-layer coordinates close the envelope without widening it.
///
/// A cell with four accepted corners lies wholly inside the interpolated region.
/// Consecutive such cells in one grid row form a run. Each run gives one rectangle of two triangles.
/// The rectangle has the same union as the cell triangles, so the filled area does not change.
/// Cells with a crossing keep the per-cell marching-squares rule.
fn filled_region(coordinates: &Array2<f64>, inside: &[bool], scores: &[f64]) -> Vec<[[f64; 2]; 3]> {
    if !inside.iter().any(|&accepted| accepted) {
        return Vec::new();
    }
    let n = coordinates.nrows();
    let (prepared, border) = contour_scores(inside, scores);
    let index = |coordinate: usize| coordinate.saturating_sub(1).min(n - 1);
    let point = |x: usize, y: usize| [coordinates[(index(x), 0)], coordinates[(index(y), 1)]];
    let value = |x: usize, y: usize| {
        if x == 0 || y == 0 || x == n + 1 || y == n + 1 {
            border
        } else {
            prepared[(y - 1) * n + x - 1]
        }
    };
    let mut result = Vec::new();
    for y in 0..n + 1 {
        // First cell of the current run of fully accepted cells in this row.
        let mut run_start = None;
        for x in 0..n + 1 {
            let xy = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]];
            let points = xy.map(|[a, b]| point(a, b));
            let values = xy.map(|[a, b]| value(a, b));
            let accepted = values.map(|score| score <= 0.0);
            let count = accepted.iter().filter(|&&label| label).count();
            if count == 4 {
                run_start.get_or_insert(x);
                continue;
            }
            if let Some(first) = run_start.take() {
                emit_run(&mut result, point, first, x, y);
            }
            if count == 0 {
                continue;
            }
            let scale = values.iter().fold(1.0f64, |a, b| a.max(b.abs()));
            let saddle_outside = count == 2
                && accepted[0] == accepted[2]
                && values.iter().map(|score| score / scale).sum::<f64>() > 0.0;
            if saddle_outside {
                for corner in 0..4 {
                    if accepted[corner] {
                        emit_polygon(
                            &mut result,
                            &[
                                points[corner],
                                zero_crossing(
                                    points[corner],
                                    points[(corner + 1) % 4],
                                    values[corner],
                                    values[(corner + 1) % 4],
                                ),
                                zero_crossing(
                                    points[(corner + 3) % 4],
                                    points[corner],
                                    values[(corner + 3) % 4],
                                    values[corner],
                                ),
                            ],
                        );
                    }
                }
            } else {
                // Each corner adds at most itself and one edge crossing, so eight points suffice.
                let mut polygon = [[0.0; 2]; 8];
                let mut length = 0;
                for corner in 0..4 {
                    let next = (corner + 1) % 4;
                    if accepted[corner] {
                        polygon[length] = points[corner];
                        length += 1;
                    }
                    if accepted[corner] != accepted[next] {
                        polygon[length] = zero_crossing(
                            points[corner],
                            points[next],
                            values[corner],
                            values[next],
                        );
                        length += 1;
                    }
                }
                emit_polygon(&mut result, &polygon[..length]);
            }
        }
        if let Some(first) = run_start {
            emit_run(&mut result, point, first, n + 1, y);
        }
    }
    result
}

/// Fill the fully accepted cells `first..end` of grid row `y` as one rectangle.
/// `point(x, y)` returns the physical coordinates of padded grid node `(x, y)`.
/// The corner order matches one cell, so the two triangles keep the cell orientation.
fn emit_run(
    output: &mut Vec<[[f64; 2]; 3]>,
    point: impl Fn(usize, usize) -> [f64; 2],
    first: usize,
    end: usize,
    y: usize,
) {
    emit_polygon(
        output,
        &[
            point(first, y),
            point(end, y),
            point(end, y + 1),
            point(first, y + 1),
        ],
    );
}

/// Triangulate one convex clipped square or row rectangle and omit collapsed triangles from fixed envelope intervals.
fn emit_polygon(output: &mut Vec<[[f64; 2]; 3]>, polygon: &[[f64; 2]]) {
    for index in 1..polygon.len().saturating_sub(1) {
        let triangle = [polygon[0], polygon[index], polygon[index + 1]];
        let a = triangle[1];
        let b = triangle[0];
        let c = triangle[2];
        let sx = triangle
            .iter()
            .fold(f64::MIN_POSITIVE, |x, point| x.max(point[0].abs()));
        let sy = triangle
            .iter()
            .fold(f64::MIN_POSITIVE, |x, point| x.max(point[1].abs()));
        let area = (a[0] / sx - b[0] / sx) * (c[1] / sy - b[1] / sy)
            - (a[1] / sy - b[1] / sy) * (c[0] / sx - b[0] / sx);
        if area != 0.0 {
            output.push(triangle);
        }
    }
}

/// Physical surface vertices and triangle faces containing zero-based vertex indices.
type IndexedSurfaceMesh = (Vec<[f64; 3]>, Vec<[usize; 3]>);

/// Extract a closed surface on a noncollapsed unit grid, clip the outside layer, and map to the physical envelope.
fn closed_surface(
    envelope: &DesignBox,
    n: usize,
    inside: &[bool],
    scores: &[f64],
) -> Result<IndexedSurfaceMesh> {
    let fixed: Vec<usize> = (0..3)
        .filter(|&axis| envelope.lower()[axis] == envelope.upper()[axis])
        .collect();
    if fixed.len() > 1 || !inside.iter().any(|&accepted| accepted) {
        return Ok((Vec::new(), Vec::new()));
    }
    let (prepared, border) = contour_scores(inside, scores);
    let padded = n
        .checked_add(2)
        .ok_or_else(|| invalid("padded candidate grid overflows"))?;
    padded
        .checked_pow(3)
        .ok_or_else(|| invalid("padded candidate grid overflows"))?;
    let step = 1.0 / (n - 1) as f64;
    let axis: Vec<f64> = (0..padded)
        .map(|index| {
            if index == 0 {
                -step
            } else if index == padded - 1 {
                1.0 + step
            } else {
                (index - 1) as f64 / (n - 1) as f64
            }
        })
        .collect();
    let values = Array3::from_shape_fn((padded, padded, padded), |(z, y, x)| {
        if [x, y, z]
            .iter()
            .any(|&index| index == 0 || index == padded - 1)
        {
            border
        } else {
            prepared[((x - 1) * n + y - 1) * n + z - 1]
        }
    });
    let limits = FieldLimits {
        max_nodes: usize::MAX,
        max_cell_levels: usize::MAX,
        max_primitives: usize::MAX,
    };
    let surface = isosurfaces_3d(&axis, &axis, &axis, values.view(), &[0.0], &limits)?;
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut vertex_indices = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut unit_triangles = Vec::new();
    for triangle in surface.triangles {
        let unit = triangle
            .points
            .map(|point| point.map(|value| value.clamp(0.0, 1.0)));
        if fixed
            .first()
            .is_some_and(|&axis| !unit.iter().all(|point| point[axis] == 0.0))
        {
            continue;
        }
        unit_triangles.push(unit);
    }
    // Map all vertices together. This keeps the stable box interpolation without per-triangle allocations.
    let rows = unit_triangles
        .len()
        .checked_mul(3)
        .ok_or_else(|| invalid("candidate vertex count overflows"))?;
    let unit_array = Array2::from_shape_fn((rows, 3), |(row, axis)| {
        unit_triangles[row / 3][row % 3][axis]
    });
    let physical = envelope.interpolate(unit_array.view())?;
    for triangle in 0..unit_triangles.len() {
        let mut face = [0usize; 3];
        for (row, vertex_index) in face.iter_mut().enumerate() {
            let index = triangle * 3 + row;
            let point = [
                physical[(index, 0)],
                physical[(index, 1)],
                physical[(index, 2)],
            ];
            let key = point.map(|value| if value == 0.0 { 0 } else { value.to_bits() });
            *vertex_index = *vertex_indices.entry(key).or_insert_with(|| {
                let index = vertices.len();
                vertices.push(point);
                index
            });
        }
        if face[0] == face[1] || face[0] == face[2] || face[1] == face[2] {
            continue;
        }
        let mut key = face;
        key.sort();
        if seen.insert(key) {
            faces.push(face);
        }
    }
    Ok((vertices, faces))
}

/// Render detached 1D or 2D candidate geometry with native scalable vector graphics (SVG).
/// Intervals share y=0. Filled triangles use their original physical coordinates. No model query occurs.
/// Appearance comes from PlotOptions. Its generic max_points field does not add a candidate-output admission rule.
pub fn candidate_slice_svg(data: &CandidateSliceData, options: &PlotOptions) -> Result<SvgPlot> {
    options.validate()?;
    let k = data.dimensions.len();
    if !(1..=2).contains(&k) {
        return Err(invalid(
            "candidate_slice_svg requires one or two displayed dimensions",
        ));
    }
    let count = if k == 1 {
        data.intervals.len()
    } else {
        data.filled_triangles.len()
    };
    let coordinates: Vec<[f64; 2]> = if k == 1 {
        data.intervals
            .iter()
            .flat_map(|pair| [[pair[0], 0.0], [pair[1], 0.0]])
            .collect()
    } else {
        data.filled_triangles.iter().flatten().copied().collect()
    };
    if coordinates.iter().flatten().any(|value| !value.is_finite()) {
        return Err(invalid("candidate slice geometry must be finite"));
    }
    let x = Axis::from_values(coordinates.iter().map(|point| point[0]), options.x_limits);
    let y = Axis::from_values(coordinates.iter().map(|point| point[1]), options.y_limits);
    let mut canvas = Canvas::new(options, x, y);
    if k == 1 {
        for &[lower, upper] in &data.intervals {
            let (a, y) = canvas.point(lower, 0.0);
            let (b, _) = canvas.point(upper, 0.0);
            write!(
                canvas.svg,
                "<path d=\"M{a:.3},{y:.3}H{b:.3}\" stroke=\"#60a5fa\" stroke-width=\"2\"/>"
            )
            .unwrap();
        }
    } else {
        for triangle in &data.filled_triangles {
            let [a, b, c] = triangle.map(|point| canvas.point(point[0], point[1]));
            write!(canvas.svg, "<path d=\"M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z\" fill=\"#60a5fa\" fill-opacity=\"0.25\"/>", a.0,a.1,b.0,b.1,c.0,c.1).unwrap();
        }
    }
    Ok(canvas.finish(count, 0))
}

/// Copy a detached 3D slice into a native scene without a model query or a hidden triangle-count cap.
/// Require valid face indices, finite vertices, and opacity in `[0,1]`. Rendering retains its separate explicit PlotOptions.
pub fn candidate_slice_scene(data: &CandidateSliceData, opacity: f64) -> Result<Scene3d> {
    if data.dimensions.len() != 3
        || !opacity.is_finite()
        || !(0.0..=1.0).contains(&opacity)
        || data
            .vertices
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        || data
            .faces
            .iter()
            .flatten()
            .any(|&index| index >= data.vertices.len())
    {
        return Err(invalid(
            "candidate surface requires finite indexed 3D geometry and opacity in [0,1]",
        ));
    }
    Ok(Scene3d {
        triangles: data
            .faces
            .iter()
            .map(|face| Triangle3d {
                points: face.map(|index| data.vertices[index]),
                color: [96, 165, 250],
                opacity,
            })
            .collect(),
        ..Default::default()
    })
}
