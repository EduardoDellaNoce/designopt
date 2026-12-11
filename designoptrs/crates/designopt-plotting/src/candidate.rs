//! Candidate-region slices from authoritative membership labels and signed scores.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::field::{CrossingFaces, has_area, isosurfaces_3d_with_edges, odd_order};
use crate::frame::number;
use crate::frame::{GlyphPaint, Handle, LegendEntry, glyph_svg, line_color};
use crate::overlay::scaled_dash;
use crate::style::{BLUE, MarkerShape, NEUTRAL_COLOR, darker_color, hex, is_light_color};
use crate::{
    AxesOptions, Axis, Canvas, Decor, FieldLimits, FigureOptions, Line3d, LineLayer, LinePattern,
    OverlayGeometry, OverlayLayer, Result, Scene3d, SceneLegendEntry, SceneSymbol, SvgPlot,
    Triangle3d, invalid,
};
use designopt_core::DesignBox;
use ndarray::{Array2, Array3, ArrayView2};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// Fractional grid spacing, queried-node admission, membership query batching, and optional
/// coarse-to-fine classification.
#[derive(Debug, Clone)]
pub struct CandidatePlotOptions {
    /// Grid spacing as a fraction of the envelope span, finite in (0, 1]. Default: `None`, which
    /// selects 0.001 in 1D and 2D and 0.01 in 3D.
    pub step_size: Option<f64>,
    /// Cap on the nodes of the full grid; `None` removes the cap. Synthetic outside nodes do not
    /// count. The cap applies to the full grid also with `coarse_grid_stride`, because every node
    /// keeps a label. Default: `Some(2_000_000)`.
    pub maximum_grid_points: Option<usize>,
    /// Positive rows per classification call; `None` queries every grid node in one call.
    /// Batching changes only memory and timing, provided that each row's label does not depend on
    /// the other rows of its batch. Default: `Some(10_000)`.
    pub membership_batch_size: Option<usize>,
    /// Coarse-to-fine classification with this positive node stride. Default: `None`, which
    /// classifies every node of the full grid.
    ///
    /// With `Some(s)`, the classifier first labels the coarse grid: every `s`-th node along each
    /// axis and the last node. A coarse cell whose corners disagree contains a label change.
    /// Each such cell and its neighbor cells (one cell of margin) are classified at every node.
    /// Every other node takes the common label of its coarse cell and a multilinear interpolant of
    /// its corner scores. Tradeoff: a hole, an island, or a thin feature that lies inside cells with
    /// equal corner labels is missed, so the geometry can differ from the full grid. The query count
    /// falls from `n^k` to about `(n/s)^k` plus the nodes of the boundary cells.
    pub coarse_grid_stride: Option<usize>,
}

impl Default for CandidatePlotOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            step_size: None,
            maximum_grid_points: Some(2_000_000),
            membership_batch_size: Some(10_000),
            coarse_grid_stride: None,
        }
    }
}

/// Exact grid counts, known before any envelope coordinate, sample, or membership array is
/// allocated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateGridPlan {
    /// Equal segments per displayed axis: `ceil(1 / step_size)`.
    pub segments_per_axis: usize,
    /// Nodes per displayed axis, both envelope endpoints included: `segments_per_axis + 1`.
    pub nodes_per_axis: usize,
    /// Nodes of the full grid: `nodes_per_axis ^ displayed_dimensions`.
    pub node_count: usize,
    /// Number of displayed coordinates, 1 to 3.
    pub displayed_dimensions: usize,
}

impl CandidatePlotOptions {
    /// Count and admit the queried grid for one, two, or three displayed coordinates.
    ///
    /// # Errors
    ///
    /// [`crate::DesignOptError::InvalidInput`], before any grid array is allocated, for
    /// `displayed_dimensions` outside 1 to 3, an option outside its domain, a node count that is
    /// not representable, or a node count above `maximum_grid_points`.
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
        if self.coarse_grid_stride == Some(0) {
            return Err(invalid("coarse_grid_stride must be positive or None"));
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
///
/// Exactly one geometry group is filled: `intervals` in 1D, `filled_triangles` in 2D, and
/// `vertices` with `faces` in 3D. The others are empty.
#[derive(Debug, Clone, Default)]
pub struct CandidateSliceData {
    /// Zero-based design coordinates on the display axes, in display order.
    pub dimensions: Vec<usize>,
    /// Queried plot envelope of each displayed coordinate as `[lower, upper]`, in display order.
    /// Rendering uses it as the default axis range and draws it as a dashed frame.
    pub envelope: Vec<[f64; 2]>,
    /// The full design row of the slice: displayed entries hold the envelope center, all other
    /// entries hold the fixed values of the slice. Rendering states the fixed values in a note.
    pub fixed_variables: Vec<f64>,
    /// Grid nodes that the classifier labeled. With coarse-to-fine classification it can be less
    /// than the full node count.
    pub query_count: usize,
    /// Classifier calls.
    pub classification_batches: usize,
    /// 1D: accepted intervals `[low, high]` on the displayed coordinate, in increasing order.
    pub intervals: Vec<[f64; 2]>,
    /// 2D: triangles of the accepted region, in physical coordinates.
    pub filled_triangles: Vec<[[f64; 2]; 3]>,
    /// 3D: surface vertices in physical coordinates.
    pub vertices: Vec<[f64; 3]>,
    /// 3D: triangle faces as zero-based indices into `vertices`.
    pub faces: Vec<[usize; 3]>,
    /// True when `vertices` and `faces` form a closed surface with outward winding: every edge of a
    /// face belongs to exactly two faces, which traverse it in opposite directions, and the normal
    /// `(v1 - v0) × (v2 - v0)` of each face points out of the accepted region. The 3D extraction of
    /// [`candidate_slice`] checks the returned faces after the map to physical coordinates with
    /// exact identities: its crossings in grid-edge identity form a closed surface, and no dropped
    /// duplicate face winds against its kept twin. False for 1D and 2D slices, for an empty
    /// surface, for the open sheet of a planar envelope, and for a surface that rounding in the
    /// physical map leaves open (such as a region one grid layer thin whose two sides round to
    /// one plane).
    /// [`candidate_slice_scene`] copies it to [`crate::Triangle3d::closed_surface`], so the
    /// renderer can skip the back faces.
    pub closed_surface: bool,
}

/// Classify one candidate-region slice on a grid and return its geometry, without opening a
/// figure.
///
/// A candidate region is the set of designs that a classifier accepts. A slice fixes the omitted
/// coordinates and varies one to three displayed coordinates over the plot envelope. `bounds` are
/// finite ordered design bounds; `plot_envelope` is a finite box of the same dimension, which can
/// be smaller than the bounds. `dimensions` names one to three distinct displayed coordinates.
/// `fixed_variables` holds one value per design coordinate; displayed entries are replaced, and
/// the other entries must be finite and inside `bounds`. `classifier` receives design rows and
/// returns one authoritative label (true inside) and one signed score per row; NaN and infinite
/// scores are permitted. Draw the result with [`candidate_slice_svg`] (1D, 2D) or
/// [`candidate_slice_scene`] (3D).
///
/// 1D joins inside runs into intervals and interpolates their endpoints only from finite,
/// sign-consistent neighbor scores. 2D fills a marching-squares interpolant; saddle connectivity
/// uses the sign of the mean corner score, and consecutive cells with four accepted corners in one
/// grid row become one rectangle of two triangles. 3D runs marching tetrahedra on a unit grid,
/// clips an outside layer, and maps the vertices to physical coordinates. Each 3D vertex stays
/// within one grid step per coordinate of a membership change. Triangle interiors are not
/// certified, thin features between grid nodes can be missed, and the slice does not certify
/// unqueried designs. A planar 3D envelope gives one open sheet; a line or point envelope gives no
/// triangles and is never widened.
///
/// # Errors
///
/// - [`crate::DesignOptError::InvalidInput`] for options that [`CandidatePlotOptions::plan`]
///   rejects, misaligned bounds, envelope, dimensions, or fixed values, a fixed value that is not
///   finite or lies outside `bounds`, a classifier result without one label and one score per
///   row, or an overflowing 3D vertex count.
/// - The error of `classifier`, unchanged. No partial result is returned.
///
/// # Notes
///
/// Labels decide membership; scores only place a crossing on a grid edge whose end labels differ.
/// Before 2D and 3D contouring, every score is made to agree with its label: an inside node keeps a
/// nonpositive score and an outside node a positive one. A wrong-sign score or NaN becomes a tiny
/// value with the label's sign, and signed infinity becomes the finite border
/// `max(1, max|finite scores|)`. Linear interpolation is then exact for affine scores wherever
/// this preprocessing kept the values. An accepted exact zero becomes `-e`, with
/// `e = spacing(border)`; its crossing toward a positive score `s` moves by `e / (e + s)` of the
/// edge, which can approach one grid step for scores much smaller than one. An outside node layer
/// closes the boundary at the envelope without widening it, so the 3D surface is closed and its
/// faces wind outward ([`CandidateSliceData::closed_surface`] states when that survives the
/// physical map).
///
/// Coarse-to-fine classification ([`CandidatePlotOptions::coarse_grid_stride`]) relies on one
/// fact: two adjacent coarse cells whose corners all share one label share that label, and
/// interpolated scores there never exceed the corner magnitudes, so the contour does not change.
/// Only features inside such cells are lost, which is why the option is off by default.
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
    let grid = NodeGrid::new(n, k);
    let batch_rows = options.membership_batch_size.unwrap_or(count);
    // Classify the listed nodes, in list order, with the fixed coordinates of the slice.
    let mut classify = |total: usize, node: &dyn Fn(usize) -> usize| {
        classify_nodes(
            total,
            node,
            &grid,
            &coordinates,
            dimensions,
            fixed_variables,
            batch_rows,
            classifier,
        )
    };
    let (inside, score, query_count, batches) = match options.coarse_grid_stride {
        None => {
            let (inside, score, batches) = classify(count, &|position| position)?;
            (inside, score, count, batches)
        }
        Some(stride) => coarse_to_fine(&grid, stride, &mut classify)?,
    };
    let mut slice = fixed_variables.to_vec();
    for (displayed, &axis) in dimensions.iter().enumerate() {
        slice[axis] = envelope.lower()[displayed] * 0.5 + envelope.upper()[displayed] * 0.5;
    }
    let mut result = CandidateSliceData {
        dimensions: dimensions.to_vec(),
        envelope: envelope
            .lower()
            .iter()
            .zip(envelope.upper())
            .map(|(&low, &high)| [low, high])
            .collect(),
        fixed_variables: slice,
        query_count,
        classification_batches: batches,
        ..Default::default()
    };
    if k == 1 {
        result.intervals = intervals(&coordinates.column(0).to_vec(), &inside, &score);
    } else if k == 2 {
        result.filled_triangles = filled_region(&coordinates, &inside, &score);
    } else {
        (result.vertices, result.faces, result.closed_surface) =
            closed_surface(&envelope, n, &inside, &score)?;
    }
    Ok(result)
}

/// The node layout of a full candidate grid: `n` nodes per axis and `k` displayed axes.
///
/// A node has one linear index in `0..n^k`. In 1D and 2D the first displayed axis varies
/// fastest. In 3D the last displayed axis varies fastest, as `closed_surface` expects.
/// `factors[d]` is the index step of one position along displayed axis `d`.
struct NodeGrid {
    n: usize,
    k: usize,
    factors: [usize; 3],
}

impl NodeGrid {
    /// Describe the grid of `n` nodes per axis and `k` (one to three) displayed axes.
    fn new(n: usize, k: usize) -> Self {
        let mut factors = [0; 3];
        for (displayed, factor) in factors.iter_mut().enumerate().take(k) {
            *factor = if k == 3 {
                n.pow((k - displayed - 1) as u32)
            } else {
                n.pow(displayed as u32)
            };
        }
        Self { n, k, factors }
    }

    /// Return the grid position of node `index` along displayed axis `displayed`, in `0..n`.
    fn position(&self, index: usize, displayed: usize) -> usize {
        index / self.factors[displayed] % self.n
    }

    /// Return the linear index of the node with one grid position per displayed axis.
    fn index(&self, positions: &[usize]) -> usize {
        positions
            .iter()
            .zip(&self.factors)
            .map(|(position, factor)| position * factor)
            .sum()
    }
}

/// The labels and scores of a list of classified nodes, in list order, and the number of classifier calls.
type NodeLabels = (Vec<bool>, Vec<f64>, usize);

/// A classifier of listed grid nodes: `classify(total, node)` classifies `node(0), ..., node(total - 1)`.
type NodeClassifier<'a> = dyn FnMut(usize, &dyn Fn(usize) -> usize) -> Result<NodeLabels> + 'a;

/// Classify the grid nodes `node(0), ..., node(total - 1)`, in this order, in batches of `batch_rows`.
///
/// Each design row holds `fixed_variables` with every displayed coordinate replaced by the grid
/// coordinate of its node. Return one label and one score per listed node, in list order, and the
/// number of classifier calls. A wrong label or score count, or a classifier error, returns an error.
#[allow(
    clippy::too_many_arguments,
    reason = "The grid, the slice coordinates, and the classifier are distinct inputs of one query."
)]
fn classify_nodes<F>(
    total: usize,
    node: &dyn Fn(usize) -> usize,
    grid: &NodeGrid,
    coordinates: &Array2<f64>,
    dimensions: &[usize],
    fixed_variables: &[f64],
    batch_rows: usize,
    classifier: &mut F,
) -> Result<NodeLabels>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<(Vec<bool>, Vec<f64>)> + ?Sized,
{
    let mut inside = Vec::with_capacity(total);
    let mut score = Vec::with_capacity(total);
    let mut batches = 0;
    for start in (0..total).step_by(batch_rows.max(1)) {
        let rows = batch_rows.min(total - start);
        let mut designs = Array2::from_shape_fn((rows, fixed_variables.len()), |(_, axis)| {
            fixed_variables[axis]
        });
        for row in 0..rows {
            let index = node(start + row);
            for (displayed, &axis) in dimensions.iter().enumerate() {
                designs[(row, axis)] = coordinates[(grid.position(index, displayed), displayed)];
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
    Ok((inside, score, batches))
}

/// The coarse grid of coarse-to-fine classification: every `stride`-th node position along each
/// displayed axis and the last position. Consecutive coarse positions bound the coarse cells.
/// A cell is named by the coarse index of its lower corner on each displayed axis; unused axes hold zero.
struct CoarseGrid {
    positions: Vec<usize>,
    cells_per_axis: usize,
    k: usize,
}

impl CoarseGrid {
    /// Build the coarse grid of `n >= 2` nodes per axis and `k` displayed axes with a positive stride.
    fn new(n: usize, k: usize, stride: usize) -> Self {
        let mut positions: Vec<usize> = (0..n).step_by(stride).collect();
        if positions.last() != Some(&(n - 1)) {
            positions.push(n - 1);
        }
        Self {
            cells_per_axis: positions.len() - 1,
            positions,
            k,
        }
    }

    /// Return the number of coarse cells.
    fn cell_count(&self) -> usize {
        self.cells_per_axis.pow(self.k as u32)
    }

    /// Return the cell with linear identity `id`; the first axis varies fastest.
    fn cell(&self, id: usize) -> [usize; 3] {
        let mut cell = [0; 3];
        let mut rest = id;
        for value in cell.iter_mut().take(self.k) {
            *value = rest % self.cells_per_axis;
            rest /= self.cells_per_axis;
        }
        cell
    }

    /// Return the linear identity of `cell`.
    fn id(&self, cell: [usize; 3]) -> usize {
        (0..self.k)
            .rev()
            .fold(0, |id, axis| id * self.cells_per_axis + cell[axis])
    }

    /// Return the node index of corner `corner` of `cell`. Bit `axis` of `corner` selects the
    /// upper coarse position on that axis.
    fn corner(&self, grid: &NodeGrid, cell: [usize; 3], corner: usize) -> usize {
        let mut positions = [0; 3];
        for axis in 0..self.k {
            positions[axis] = self.positions[cell[axis] + (corner >> axis & 1)];
        }
        grid.index(&positions[..self.k])
    }

    /// Call `visit(node, fractions)` for every node of `cell`, its faces included, where
    /// `fractions` gives the position of the node inside the cell on each axis, in `[0, 1]`.
    /// A node on a cell face has a fraction of exactly zero or one on that axis.
    fn for_each_node(
        &self,
        grid: &NodeGrid,
        cell: [usize; 3],
        mut visit: impl FnMut(usize, [f64; 3]),
    ) {
        let mut lower = [0; 3];
        let mut sizes = [1; 3];
        for axis in 0..self.k {
            lower[axis] = self.positions[cell[axis]];
            sizes[axis] = self.positions[cell[axis] + 1] - lower[axis] + 1;
        }
        let mut positions = [0; 3];
        let mut fractions = [0.0; 3];
        for local in 0..sizes.iter().product::<usize>() {
            let mut rest = local;
            for axis in 0..self.k {
                let offset = rest % sizes[axis];
                rest /= sizes[axis];
                positions[axis] = lower[axis] + offset;
                fractions[axis] = offset as f64 / (sizes[axis] - 1) as f64;
            }
            visit(grid.index(&positions[..self.k]), fractions);
        }
    }
}

/// Label every node of the full grid by coarse-to-fine classification with node stride `stride`.
///
/// `classify(total, node)` classifies the listed nodes as `classify_nodes` does.
/// Return the labels and scores of all `n^k` nodes in linear order, the number of classified
/// nodes, and the number of classifier calls.
///
/// The algorithm has four steps:
/// 1. Coarse grid: classify each node whose position on every axis is a coarse position.
/// 2. Boundary cells: a cell whose corner labels differ contains a label change. Mark it and
///    its neighbor cells (one cell of margin in every direction, also diagonal).
/// 3. Refinement: classify every other node that lies in a marked cell, its faces included.
/// 4. Fill: every remaining node lies only in unmarked cells. Such a cell has equal corner
///    labels, and two adjacent unmarked cells share a corner, so the node takes that label.
///    Its score is the multilinear interpolant of its cell corner scores. A corner weight of
///    exactly zero adds nothing, so an infinite corner score does not give NaN there.
///
/// The classifier sees the coarse nodes first and then the refined nodes, each list in ascending
/// node order. The interpolated scores never exceed the largest corner magnitude, so the contour
/// border of `contour_scores` stays that of the classified scores. A feature that changes no coarse
/// corner label and lies outside the marked cells is missed. This is the tradeoff of the option.
fn coarse_to_fine(
    grid: &NodeGrid,
    stride: usize,
    classify: &mut NodeClassifier<'_>,
) -> Result<(Vec<bool>, Vec<f64>, usize, usize)> {
    let (n, k) = (grid.n, grid.k);
    let count = n.pow(k as u32);
    let coarse = CoarseGrid::new(n, k, stride);
    let corners = 1usize << k;
    let mut inside = vec![false; count];
    let mut score = vec![f64::NAN; count];
    let mut known = vec![false; count];
    let mut queried = 0;
    let mut batches = 0;
    let mut classify_list = |list: &[usize],
                             inside: &mut [bool],
                             score: &mut [f64],
                             known: &mut [bool]|
     -> Result<()> {
        let (labels, scores, calls) = classify(list.len(), &|position| list[position])?;
        for ((&index, label), value) in list.iter().zip(labels).zip(scores) {
            inside[index] = label;
            score[index] = value;
            known[index] = true;
        }
        queried += list.len();
        batches += calls;
        Ok(())
    };
    // Step 1: the coarse grid, in linear node order.
    let mut is_coarse = vec![false; n];
    for &position in &coarse.positions {
        is_coarse[position] = true;
    }
    let coarse_nodes: Vec<usize> = (0..count)
        .filter(|&index| (0..k).all(|axis| is_coarse[grid.position(index, axis)]))
        .collect();
    classify_list(&coarse_nodes, &mut inside, &mut score, &mut known)?;
    // Step 2: the cells with a label change, then one cell of margin around them.
    let mut marked = vec![false; coarse.cell_count()];
    for id in 0..coarse.cell_count() {
        let cell = coarse.cell(id);
        let first = inside[coarse.corner(grid, cell, 0)];
        if (1..corners).all(|corner| inside[coarse.corner(grid, cell, corner)] == first) {
            continue;
        }
        for offset in 0..3usize.pow(k as u32) {
            let mut neighbor = [0; 3];
            let mut valid = true;
            for axis in 0..k {
                let shifted = (cell[axis] + offset / 3usize.pow(axis as u32) % 3).checked_sub(1);
                match shifted.filter(|&value| value < coarse.cells_per_axis) {
                    Some(value) => neighbor[axis] = value,
                    None => valid = false,
                }
            }
            if valid {
                marked[coarse.id(neighbor)] = true;
            }
        }
    }
    // Step 3: every node of a marked cell that the coarse grid did not classify.
    let mut refine = vec![false; count];
    for id in (0..coarse.cell_count()).filter(|&id| marked[id]) {
        coarse.for_each_node(grid, coarse.cell(id), |node, _| refine[node] = true);
    }
    let fine_nodes: Vec<usize> = (0..count)
        .filter(|&index| refine[index] && !known[index])
        .collect();
    classify_list(&fine_nodes, &mut inside, &mut score, &mut known)?;
    // Step 4: fill the nodes of unmarked cells from their coarse corners.
    for id in (0..coarse.cell_count()).filter(|&id| !marked[id]) {
        let cell = coarse.cell(id);
        let mut corner_scores = [0.0; 8];
        for (corner, value) in corner_scores.iter_mut().enumerate().take(corners) {
            *value = score[coarse.corner(grid, cell, corner)];
        }
        let label = inside[coarse.corner(grid, cell, 0)];
        coarse.for_each_node(grid, cell, |node, fractions| {
            if known[node] {
                return;
            }
            let mut value = 0.0;
            for (corner, &corner_score) in corner_scores.iter().enumerate().take(corners) {
                let weight: f64 = (0..k)
                    .map(|axis| {
                        if corner >> axis & 1 == 1 {
                            fractions[axis]
                        } else {
                            1.0 - fractions[axis]
                        }
                    })
                    .product();
                if weight != 0.0 {
                    value += weight * corner_score;
                }
            }
            inside[node] = label;
            score[node] = value;
            known[node] = true;
        });
    }
    Ok((inside, score, queried, batches))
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
/// At least one value is nonzero. A zero value gives its own endpoint exactly, also next to a subnormal value.
fn zero_crossing<const K: usize>(a: [f64; K], b: [f64; K], va: f64, vb: f64) -> [f64; K] {
    let scale = va.abs().max(vb.abs());
    let ra = va.abs() / scale;
    let rb = vb.abs() / scale;
    let fraction = ra / (ra + rb);
    std::array::from_fn(|axis| a[axis] * (1.0 - fraction) + b[axis] * fraction)
}

/// Fill the accepted region of a 2D candidate grid with marching squares.
///
/// Inputs: `coordinates` holds the `n` finite, strictly increasing node coordinates of a square
/// grid, the first axis in column 0 and the second axis in column 1. `inside` and `scores` hold
/// one entry per node in row order (`index = j * n + i` for node `i` of the first axis and node
/// `j` of the second); a score is negative or zero inside and positive outside, and a score whose
/// sign disagrees with `inside` is replaced by a tiny value of the right sign (see
/// [`contour_scores`]). Output: the triangles of the region inside, in data coordinates; empty
/// when no node is inside.
pub(crate) fn filled_region(
    coordinates: &Array2<f64>,
    inside: &[bool],
    scores: &[f64],
) -> Vec<[[f64; 2]; 3]> {
    if !inside.iter().any(|&accepted| accepted) {
        return Vec::new();
    }
    let (prepared, border) = contour_scores(inside, scores);
    // The prepared scores hold no zero, so their negative nodes are exactly the nodes inside.
    filled_negative_cells(coordinates, &prepared, border)
}

/// Fill the region where a signed distance from a limit is negative: the predicted limit
/// violation of a learning-progress map.
///
/// A node whose distance is exactly zero lies on the limit. It is outside the region, and every
/// crossing on its edges is the node itself, whatever the magnitude of its neighbors. The fill
/// boundary therefore meets the limit contour at that node. [`filled_region`] cannot keep this
/// rule: its candidate labels give an accepted zero node an interior side, so it replaces each
/// zero by a tiny score scaled to the largest score.
///
/// Inputs: `coordinates` as for [`filled_region`], and one distance per node in the same row
/// order; negative inside the violation, zero on the limit, positive outside. Domain: no NaN
/// distance. An infinite distance (a difference that overflows) becomes `±border`, with
/// `border = max(1, largest finite magnitude)`, the rule of [`filled_region`]. Output: the
/// triangles of the region with a negative distance, in data coordinates; empty when no distance
/// is negative.
pub(crate) fn filled_negative_region(
    coordinates: &Array2<f64>,
    distances: &[f64],
) -> Vec<[[f64; 2]; 3]> {
    if !distances.iter().any(|&distance| distance < 0.0) {
        return Vec::new();
    }
    let border = distances
        .iter()
        .filter(|value| value.is_finite())
        .fold(1.0f64, |a, b| a.max(b.abs()));
    let values: Vec<f64> = distances
        .iter()
        .map(|&distance| distance.clamp(-border, border))
        .collect();
    filled_negative_cells(coordinates, &values, border)
}

/// Fill each marching-squares cell. The repeated outside-layer coordinates close the envelope without widening it.
///
/// A node is accepted when its value is negative. A zero value lies on the boundary: it is not
/// accepted, and [`zero_crossing`] places every crossing on its edges at the node itself.
/// A cell with four accepted corners lies wholly inside the interpolated region.
/// Consecutive such cells in one grid row form a run. Each run gives one rectangle of two triangles.
/// The rectangle has the same union as the cell triangles, so the filled area does not change.
/// Cells with a crossing keep the per-cell marching-squares rule.
///
/// Inputs: `coordinates` as for [`filled_region`]; `prepared` holds one finite value per node in
/// the same row order; `border` is the positive value of the added outside layer, at least the
/// largest magnitude of `prepared`. Output: the triangles of the region with a negative value, in
/// data coordinates.
fn filled_negative_cells(
    coordinates: &Array2<f64>,
    prepared: &[f64],
    border: f64,
) -> Vec<[[f64; 2]; 3]> {
    let n = coordinates.nrows();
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
            let accepted = values.map(|score| score < 0.0);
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

/// Physical surface vertices, triangle faces containing zero-based vertex indices, and the
/// closed-surface mark (`CandidateSliceData::closed_surface`).
type IndexedSurfaceMesh = (Vec<[f64; 3]>, Vec<[usize; 3]>, bool);

/// Extract a closed surface on a noncollapsed unit grid, clip the outside layer, and map to the physical envelope.
///
/// Inputs: the plot envelope of the three displayed axes, the node count `n` per axis, and the
/// membership and score of each node (last axis fastest). Output: the physical vertices, the
/// faces, and the closed-surface mark. Errors: `InvalidInput` when the padded grid or the vertex
/// count overflows.
///
/// Behavior: the faces are joined at vertices with equal physical coordinates, and a face with a
/// repeated vertex or with the vertex set of an earlier face is dropped. The mark is decided on
/// the returned faces with exact identities. It is true when three conditions hold: no envelope
/// axis is fixed and there is a face; every crossing triangle of the extraction, in grid-edge
/// identity (see [`crate::field::isosurfaces_3d_with_edges`]), forms a closed surface with one
/// consistent winding ([`is_closed_surface`]); and no dropped face with area winds against the
/// kept face with the same vertices. A planar envelope (one fixed axis) keeps only the faces in
/// the plane, an open sheet, so its mark is false.
///
/// Theory: the outside layer has a positive score, so every accepted node lies strictly inside
/// the level-0 surface of the padded grid, and that surface has no boundary. Marching tetrahedra
/// orders each face so that its normal points toward positive scores, which is outward here,
/// because accepted nodes have negative scores. In grid-edge identity (the sorted pair of grid
/// nodes of each crossing), the crossing triangles therefore form a closed surface; the check
/// confirms it exactly, also where two tetrahedra compute one crossing with different last bits.
/// The returned faces are these triangles, clamped onto the envelope and mapped to physical
/// coordinates, minus two kinds of dropped faces. A face with a repeated vertex has no area. A
/// face with the vertex set of a kept face covers the same points; when it winds the same way, it
/// also faces the viewer the same way. So the returned faces cover what the closed surface covers,
/// with the same front faces, unless a dropped face with area winds the other way. That happens
/// when rounding joins the two sides of a region one grid layer thin into one plane: the returned
/// faces are then one sheet with one winding, so the mark stays false and every face is drawn.
/// Faces that the clamp folds onto an envelope edge have no area: their vertices share the two
/// exact coordinates of that edge, which the test compares without arithmetic, so it holds at
/// any coordinate scale ([`has_area`]). Such faces do not count. A
/// closed surface with one consistent winding has no hole: a viewing line that meets it enters the
/// enclosed volume as often as it leaves it, so it meets at least one front face, and the renderer
/// can skip the back faces.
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
        return Ok((Vec::new(), Vec::new(), false));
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
    let mut crossings = CrossingFaces::default();
    let surface = isosurfaces_3d_with_edges(
        &axis,
        &axis,
        &axis,
        values.view(),
        &[0.0],
        &limits,
        &mut crossings,
    )?;
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut vertex_indices = BTreeMap::new();
    let mut seen = BTreeMap::new();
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
    let mut dropped_opposite = crossings.dropped_opposite;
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
        // The first face with a vertex set is kept; its winding parity tells whether a repeat
        // winds the other way.
        match seen.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(odd_order(&face));
                faces.push(face);
            }
            Entry::Occupied(entry) => {
                dropped_opposite |=
                    *entry.get() != odd_order(&face) && has_area(&face.map(|v| vertices[v]));
            }
        }
    }
    let closed = fixed.is_empty()
        && !faces.is_empty()
        && !dropped_opposite
        && is_closed_surface(&crossings.faces);
    Ok((vertices, faces, closed))
}

/// Return true when triangle faces form a closed surface with one consistent winding.
///
/// Input: faces of vertex identities, each with three distinct vertices (here grid edges). Output:
/// true when there is at least one face and each directed edge `(a, b)` of a face occurs once and
/// its reverse `(b, a)` occurs once. Then every edge belongs to exactly two faces, which traverse it
/// in opposite directions: the surface has no boundary edge (it is closed), no edge shared by more
/// than two faces, and no face turned against its neighbors. The test is exact: it compares
/// identities, not coordinates.
fn is_closed_surface<T: Ord + Copy>(faces: &[[T; 3]]) -> bool {
    let mut directed = BTreeSet::new();
    for face in faces {
        for k in 0..3 {
            if !directed.insert((face[k], face[(k + 1) % 3])) {
                return false;
            }
        }
    }
    !faces.is_empty() && directed.iter().all(|&(a, b)| directed.contains(&(b, a)))
}

/// Draw detached 1D or 2D candidate geometry as an SVG figure, without a model query.
///
/// The candidate region is blue, as in the DesignOptPy candidate-space plots (green marks good
/// designs), and named in the legend. The queried envelope (`data.envelope`) sets the default axes
/// and is drawn as a dashed frame, so rejected parts of the slice stay visible. A note names the
/// fixed coordinates of the slice with `variable_names` (one name per design coordinate, such as
/// "x3 (mm)", giving "x3 = 1.2 mm"), or one-based as "x3 = 1.2" for the zero-based index 2 when
/// `variable_names` is empty. In 1D, intervals are thick blue bars on one line, with end marks; the
/// vertical axis carries no meaning and is not drawn. In 2D, filled triangles use their physical
/// coordinates with one opaque light-blue fill, so shared triangle edges leave no seams, and the
/// region has a dark-blue boundary. [`AxesOptions::equal_aspect`] states the screen-scale rule.
/// [`CandidateSliceData::layered_svg`] draws the same region with samples and reference lines on
/// top.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, `variable_names` that
/// is not empty and does not name every design coordinate, a name over 4096 bytes or with a
/// character that XML 1.0 forbids, a slice that does not have one or two displayed coordinates,
/// more intervals (1D) or filled triangles (2D) than `figure.max_points`, or geometry that is not
/// finite.
pub fn candidate_slice_svg(
    data: &CandidateSliceData,
    variable_names: &[String],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    slice_svg(
        data,
        variable_names,
        figure,
        axes,
        "classifier-accepted region (interpolated boundary)",
        &[],
    )
}

impl CandidateSliceData {
    /// Draw a 1D or 2D slice of a whole region with overlay layers on top, such as the definition
    /// samples of the region and an analytic reference.
    ///
    /// The region is drawn as [`candidate_slice_svg`] draws it, named `region_label` in the legend,
    /// and the layers follow in input order with the drawing and legend rules of
    /// [`crate::overlay_svg`]. In 1D the vertical axis carries no meaning and is not drawn: the
    /// region bar lies at height 0 of the range -1 to 1 over the full figure height, and a layer
    /// places its marks at the heights of its points, such as a row of samples at 0.5. The default axes cover the queried
    /// envelope, or the region and the layers when the slice has no envelope; explicit limits
    /// clip. The count note counts the drawn layer points and markers.
    ///
    /// # Errors
    ///
    /// The errors of [`candidate_slice_svg`] without variable names, an invalid `region_label`,
    /// and the layer errors of [`crate::overlay_svg`]: a fill opacity outside `[0, 1]`, a line
    /// width or marker size outside `(0, 32]`, an invalid label, and more layer points than
    /// `figure.max_points`.
    pub fn layered_svg(
        &self,
        region_label: &str,
        layers: &[OverlayLayer],
        figure: &FigureOptions,
        axes: &AxesOptions,
    ) -> Result<SvgPlot> {
        crate::diagnostic::label_check(region_label)?;
        slice_svg(self, &[], figure, axes, region_label, layers)
    }
}

impl CandidateSliceData {
    /// Draw several 1D or 2D slices with overlay layers as one row of square panels below one
    /// legend, such as the component regions of a component solution space.
    ///
    /// Each panel draws its slice as a region and its layers on top in input order. A 2D region
    /// is a light blue fill (the blue at opacity 0.25) with a dark-blue outline, as the DesignOptPy
    /// candidate-space plots draw it. A 1D region is a blue bar at height 0 of the vertical
    /// range -1 to 1, 0.07 of that range high, and `row_names` name the rows of every 1D panel at their
    /// heights, such as `(0.0, "region")` and `(0.5, "samples")`. Markers keep their pixel
    /// diameter `size`; lines keep their pattern and width. One legend above the row names the
    /// region (`region_label`) and every labeled layer once, in input order. Every panel is
    /// square and the panels share one baseline. The count note counts the drawn markers, such as
    /// samples, and not the vertices of the region or of reference lines.
    ///
    /// Inputs: `panels`, one to eight `(slice, layers, title, axes)` entries, where `axes` gives
    /// the axis labels and limits (default: the queried envelope of the slice, else its region
    /// and layers); `figure`, the size and text of the whole figure. Output: the figure.
    ///
    /// # Errors
    ///
    /// [`crate::DesignOptError::InvalidInput`] for a panel count outside 1 to 8, a slice that
    /// does not have one or two displayed coordinates, nonfinite region geometry, invalid
    /// labels, the layer errors of [`crate::overlay_svg`], invalid `figure` or `axes`, an axis
    /// scale that is not linear, and more region pieces or layer points (nonfinite ones included)
    /// in all panels than `figure.max_points`.
    pub fn layered_row_svg(
        panels: &[(&CandidateSliceData, &[OverlayLayer], &str, &AxesOptions)],
        row_names: &[(f64, String)],
        region_label: &str,
        figure: &FigureOptions,
    ) -> Result<SvgPlot> {
        use crate::sso_frame::{
            AxisSpec, FigureSpec, Fill, Key, Mark, Panel, PanelRow, Stroke, TickSpec,
        };
        figure.validate()?;
        crate::diagnostic::label_check(region_label)?;
        for (_, name) in row_names {
            crate::diagnostic::label_check(name)?;
        }
        if panels.is_empty() || panels.len() > 8 {
            return Err(invalid("a layered row needs one to eight panels"));
        }
        let points_per_pixel = 72.0 / 100.0;
        let region_fill = Fill::plain(BLUE, 0.25);
        let region_stroke = Stroke::exact(region_edge(), 1.0 / points_per_pixel);
        let mut legend = vec![Key::Patch {
            text: region_label.into(),
            fill: Fill {
                edge: Some(region_stroke.clone()),
                ..region_fill.clone()
            },
        }];
        let mut labels: Vec<String> = Vec::new();
        let mut specs = Vec::new();
        let mut total = 0usize;
        let mut plotted = 0usize;
        let mut skipped = 0usize;
        for (data, layers, title, axes) in panels {
            axes.validate()?;
            crate::frame::require_linear_scales(axes)?;
            crate::diagnostic::label_check(title)?;
            let k = data.dimensions.len();
            if !(1..=2).contains(&k) {
                return Err(invalid(
                    "layered_row_svg requires one or two displayed dimensions",
                ));
            }
            let (layer_points, layer_count) = check_layers(layers, figure)?;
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
            total = total
                .saturating_add(coordinates.len())
                .saturating_add(layer_count);
            let range = |displayed: usize, limits: Option<(f64, f64)>| -> (f64, f64) {
                if let Some(limits) = limits {
                    return limits;
                }
                let axis = if data.envelope.len() == k {
                    Axis::from_values(data.envelope[displayed].into_iter(), None)
                } else {
                    Axis::from_values(
                        coordinates
                            .iter()
                            .chain(layer_points.iter())
                            .map(|point| point[displayed]),
                        None,
                    )
                };
                (axis.low, axis.high)
            };
            let x = range(0, axes.x_limits);
            let y = if k == 1 {
                (-1.0, 1.0)
            } else {
                range(1, axes.y_limits)
            };
            let mut spec = Panel::new(
                AxisSpec::linear(x.0, x.1, &axes.x_label),
                AxisSpec::linear(y.0, y.1, if k == 1 { "" } else { &axes.y_label }),
            );
            spec.title_left = (*title).to_string();
            spec.square = true;
            // About six tick steps on each axis of a 2D panel, so equal ranges get equal ticks.
            for axis in [&mut spec.x, &mut spec.y].into_iter().take(k) {
                let ticks = crate::frame::Ticks::new(
                    Axis {
                        low: axis.low,
                        high: axis.high,
                    },
                    6,
                    false,
                );
                if ticks.factor.is_none() {
                    axis.ticks =
                        TickSpec::Fixed(ticks.values.into_iter().zip(ticks.labels).collect());
                }
            }
            if k == 1 {
                spec.grid = false;
                spec.y.ticks = TickSpec::Fixed(row_names.to_vec());
                // A rectangle, not a wide stroke, so the bar ends exactly at the interval ends. It
                // is 0.07 of the vertical range high, about 8 points in a square panel.
                for &[lower, upper] in &data.intervals {
                    spec.marks.push(Mark::Rect {
                        x: [lower, upper],
                        y: [-0.035, 0.035],
                        fill: Fill::plain(BLUE, 1.0),
                    });
                }
            } else {
                spec.marks.push(Mark::Triangles {
                    triangles: data.filled_triangles.clone(),
                    fill: region_fill.clone(),
                });
                for points in crate::evolution::outline_paths(
                    &crate::evolution::boundary_edges(&data.filled_triangles),
                    [x.1 - x.0, y.1 - y.0],
                ) {
                    spec.marks.push(Mark::Line {
                        points,
                        stroke: region_stroke.clone(),
                    });
                }
            }
            let finite = |p: &[f64; 2]| p.iter().all(|v| v.is_finite());
            for layer in layers.iter() {
                let dash = |pattern: LinePattern, width: f64| -> Vec<f64> {
                    scaled_dash(pattern, width)
                        .map(|text| {
                            text.split(' ')
                                .filter_map(|value| value.parse().ok())
                                .collect()
                        })
                        .unwrap_or_default()
                };
                let key = match &layer.geometry {
                    OverlayGeometry::Polygon {
                        vertices,
                        fill_opacity,
                        outline,
                        line_width,
                    } => {
                        let fill = Fill {
                            color: (*fill_opacity > 0.0).then_some(layer.color),
                            opacity: *fill_opacity,
                            hatch: None,
                            hatch_color: layer.color,
                            edge: outline.map(|pattern| {
                                Stroke::exact(line_color(layer.color), *line_width)
                                    .dashed(&dash(pattern, *line_width))
                            }),
                        };
                        if vertices.iter().all(finite) && vertices.len() >= 3 {
                            spec.marks.push(Mark::Polygon {
                                points: vertices.clone(),
                                fill: fill.clone(),
                            });
                        }
                        Key::Patch {
                            text: layer.label.clone(),
                            fill,
                        }
                    }
                    OverlayGeometry::Polyline {
                        points,
                        pattern,
                        line_width,
                    } => {
                        let stroke = Stroke::exact(line_color(layer.color), *line_width)
                            .dashed(&dash(*pattern, *line_width));
                        spec.marks.push(Mark::Line {
                            points: points.clone(),
                            stroke: stroke.clone(),
                        });
                        Key::Line {
                            casing: None,
                            text: layer.label.clone(),
                            stroke,
                            glyph: None,
                        }
                    }
                    OverlayGeometry::Markers {
                        points,
                        shape,
                        size,
                    } => {
                        let mut paint = layer_paint(*shape, layer.color);
                        // Sample crosses and plus signs over a region fill take the 1.3-pixel
                        // stroke of the evolution crosses (0.95 points in DesignOptPy), not the
                        // 2-pixel stroke of a standalone overlay.
                        if shape.is_stroke() {
                            paint.edge = paint.edge.map(|(color, _)| (color, 1.3));
                        }
                        let shown: Vec<[f64; 2]> = points.iter().copied().filter(finite).collect();
                        plotted += shown.len();
                        skipped += points.len() - shown.len();
                        spec.marks.push(Mark::Glyphs {
                            points: shown,
                            shape: *shape,
                            radius: size / 2.0,
                            paint,
                        });
                        Key::Glyph {
                            text: layer.label.clone(),
                            shape: *shape,
                            paint,
                            radius: size / 2.0,
                        }
                    }
                };
                if !layer.label.is_empty() && !labels.contains(&layer.label) {
                    labels.push(layer.label.clone());
                    legend.push(key);
                }
            }
            specs.push(spec);
        }
        if total > figure.max_points {
            return Err(invalid("layered row geometry exceeds max_points"));
        }
        let spec = FigureSpec {
            width: f64::from(figure.width),
            title: figure.title.clone(),
            legend,
            rows: vec![PanelRow {
                height: 200.0,
                panels: specs,
                weights: Vec::new(),
                gap: 0.0,
                heading: String::new(),
            }],
            notes: Vec::new(),
            items: "samples",
            plotted,
            skipped,
            fixed_height: Some(f64::from(figure.height)),
            text: figure.text(),
            options: Default::default(),
        };
        crate::projection::render_square_grid(&spec, false)
    }
}

/// Draw a slice with its region label and overlay layers; see [`candidate_slice_svg`] and
/// [`CandidateSliceData::layered_svg`].
fn slice_svg(
    data: &CandidateSliceData,
    variable_names: &[String],
    figure: &FigureOptions,
    axes: &AxesOptions,
    region_label: &str,
    layers: &[OverlayLayer],
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if !variable_names.is_empty() && variable_names.len() != data.fixed_variables.len() {
        return Err(invalid(
            "candidate variable names must be empty or name every design coordinate",
        ));
    }
    for name in variable_names {
        crate::diagnostic::label_check(name)?;
    }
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
    if count > figure.max_points {
        return Err(invalid("candidate slice geometry exceeds max_points"));
    }
    let (layer_points, _) = check_layers(layers, figure)?;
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
    // The queried envelope is the default axis range, so rejected parts of the slice stay visible.
    let envelope: Option<Vec<[f64; 2]>> = (data.envelope.len() == k
        && data
            .envelope
            .iter()
            .all(|[low, high]| low.is_finite() && high.is_finite() && low <= high))
    .then(|| data.envelope.clone());
    let range = |displayed: usize, limits: Option<(f64, f64)>| match (limits, &envelope) {
        (Some((low, high)), _) => Axis { low, high },
        (None, Some(bounds)) => Axis::from_values(bounds[displayed].into_iter(), None),
        (None, None) => Axis::from_values(
            coordinates
                .iter()
                .chain(layer_points.iter())
                .map(|point| point[displayed]),
            None,
        ),
    };
    let x = range(0, axes.x_limits);
    let y = if k == 1 {
        axes.y_limits.map_or(
            Axis {
                low: -1.0,
                high: 1.0,
            },
            |(low, high)| Axis { low, high },
        )
    } else {
        range(1, axes.y_limits)
    };
    let fill = hex(region_fill());
    let mut legend = vec![LegendEntry {
        text: figure.text().markup(region_label),
        handle: if k == 1 {
            Handle::Line {
                color: region_edge(),
                width: 6.0,
                dash: None,
                marker: None,
                open: false,
            }
        } else {
            Handle::Patch {
                fill: fill.clone(),
                opacity: 1.0,
                stroke: Some(region_edge()),
            }
        },
    }];
    if envelope.is_some() {
        legend.push(LegendEntry {
            text: "queried envelope".into(),
            handle: Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.2,
                dash: Some("6 4"),
                marker: None,
                open: false,
            },
        });
    }
    // Name the fixed coordinates of a slice through a higher-dimensional design space.
    let fixed: Vec<String> = data
        .fixed_variables
        .iter()
        .enumerate()
        .filter(|(axis, _)| !data.dimensions.contains(axis))
        .map(|(axis, &value)| match variable_names.get(axis) {
            // "x3 (mm)" gives "x3 = 1.3 mm": the name, the value, and the unit.
            Some(name) => {
                let unit = crate::frame::label_unit(name);
                let bare = match &unit {
                    Some(_) => name[..name.rfind('(').unwrap_or(name.len())].trim_end(),
                    None => name.as_str(),
                };
                format!(
                    "{} = {}{}",
                    figure.text().markup(bare),
                    number(value),
                    unit.map(|u| format!(" {}", figure.text().markup(&u)))
                        .unwrap_or_default()
                )
            }
            None => format!(
                "{} = {}",
                figure.text().markup(&crate::default_name("x", axis + 1)),
                number(value)
            ),
        })
        .collect();
    legend.extend(layer_legend(layers, figure));
    let grid = format!("{} grid points classified", data.query_count);
    let note = if !layers.is_empty() {
        String::new()
    } else if fixed.is_empty() {
        grid
    } else if fixed.len() <= 6 {
        format!("{grid}; slice with fixed {}", fixed.join(", "))
    } else {
        format!("{grid}; slice with {} fixed coordinates", fixed.len())
    };
    let decor = Decor {
        legend,
        note,
        vertical_axis: k == 2,
        // A one-dimensional slice needs only a strip; layers keep the full height for their rows.
        max_data_height: (k == 1 && layers.is_empty()).then_some(70.0),
        snap_capped_height: true,
        // Coordinates in one physical unit keep the shape of the region.
        equal_aspect: k == 2 && crate::frame::spatial_equal_aspect(axes),
        items: if !layers.is_empty() {
            "points"
        } else if k == 1 {
            "intervals"
        } else {
            "triangles"
        },
        ..Decor::default()
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    if let Some(bounds) = &envelope {
        let (left, bottom) = canvas.point(bounds[0][0], if k == 2 { bounds[1][0] } else { -0.6 });
        let (right, top) = canvas.point(bounds[0][1], if k == 2 { bounds[1][1] } else { 0.6 });
        write!(
            canvas.svg,
            "<path d=\"M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"6 4\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    if k == 1 {
        let good = hex(region_edge());
        for &[lower, upper] in &data.intervals {
            let (a, y) = canvas.point(lower, 0.0);
            let (b, _) = canvas.point(upper, 0.0);
            write!(
                canvas.svg,
                "<path d=\"M{a:.3},{y:.3}H{b:.3}\" stroke=\"{good}\" stroke-width=\"10\"/><path d=\"M{a:.3},{:.3}v24M{b:.3},{:.3}v24\" stroke=\"{good}\" stroke-width=\"1.6\"/>",
                y - 12.0,
                y - 12.0
            )
            .unwrap();
        }
    } else {
        // One path with all triangles avoids the seams of separately anti-aliased shapes.
        let mut path = String::new();
        for triangle in &data.filled_triangles {
            let [a, b, c] = triangle.map(|point| canvas.point(point[0], point[1]));
            write!(
                path,
                "M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z",
                a.0, a.1, b.0, b.1, c.0, c.1
            )
            .unwrap();
        }
        // A wide dark-blue stroke under the opaque fill leaves only its outer half visible: the
        // boundary of the region, without the inner triangle edges.
        write!(
            canvas.svg,
            "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"3\" stroke-linejoin=\"round\"/><path d=\"{path}\" fill=\"{fill}\" fill-rule=\"nonzero\" stroke=\"{fill}\" stroke-width=\"0.3\"/>",
            hex(region_edge())
        )
        .unwrap();
    }
    if layers.is_empty() {
        return Ok(canvas.finish(count, 0));
    }
    let (plotted, skipped) = draw_layers(&mut canvas, layers);
    Ok(canvas.finish(plotted, skipped))
}

/// Check overlay layers with the rules of [`crate::overlay_svg`] and return their finite points
/// and the count of all their points, nonfinite ones included.
fn check_layers(layers: &[OverlayLayer], figure: &FigureOptions) -> Result<(Vec<[f64; 2]>, usize)> {
    let mut total = 0usize;
    let mut points = Vec::new();
    for layer in layers {
        crate::diagnostic::label_check(&layer.label)?;
        let (coordinates, width) = match &layer.geometry {
            OverlayGeometry::Polygon {
                vertices,
                fill_opacity,
                line_width,
                ..
            } => {
                if !fill_opacity.is_finite() || !(0.0..=1.0).contains(fill_opacity) {
                    return Err(invalid("overlay fill opacity must be within [0, 1]"));
                }
                (vertices, *line_width)
            }
            OverlayGeometry::Polyline {
                points, line_width, ..
            } => (points, *line_width),
            OverlayGeometry::Markers { points, size, .. } => (points, *size),
        };
        if !width.is_finite() || width <= 0.0 || width > 32.0 {
            return Err(invalid(
                "overlay line widths and marker sizes must be finite within (0, 32]",
            ));
        }
        total = total.saturating_add(coordinates.len());
        points.extend(
            coordinates
                .iter()
                .filter(|p| p.iter().all(|v| v.is_finite())),
        );
    }
    if total > figure.max_points {
        return Err(invalid("overlay points exceed max_points"));
    }
    Ok((points, total))
}

/// Return the paint of an overlay marker: filled glyphs with a darker outline for light colors,
/// stroke glyphs as 2-pixel strokes, as [`crate::overlay_svg`] draws them.
fn layer_paint(shape: MarkerShape, color: [u8; 3]) -> GlyphPaint {
    if shape.is_stroke() {
        GlyphPaint {
            fill: Some(color),
            edge: Some((line_color(color), 2.0)),
            opacity: 1.0,
        }
    } else {
        GlyphPaint {
            fill: Some(color),
            edge: is_light_color(color).then(|| (darker_color(color, 0.6), 0.8)),
            opacity: 1.0,
        }
    }
}

/// Return the legend entries of the labeled overlay layers, in input order.
fn layer_legend(layers: &[OverlayLayer], figure: &FigureOptions) -> Vec<LegendEntry> {
    layers
        .iter()
        .filter(|layer| !layer.label.is_empty())
        .map(|layer| LegendEntry {
            text: figure.text().markup(&layer.label),
            handle: match &layer.geometry {
                OverlayGeometry::Polygon {
                    fill_opacity,
                    outline,
                    line_width,
                    ..
                } => Handle::Area {
                    color: layer.color,
                    fill_opacity: *fill_opacity,
                    outline: outline
                        .map(|pattern| (*line_width, scaled_dash(pattern, *line_width))),
                },
                OverlayGeometry::Polyline {
                    pattern,
                    line_width,
                    ..
                } => Handle::PatternLine {
                    color: layer.color,
                    width: *line_width,
                    dash: scaled_dash(*pattern, *line_width),
                },
                OverlayGeometry::Markers { shape, .. } => Handle::Glyph {
                    shape: *shape,
                    paint: layer_paint(*shape, layer.color),
                },
            },
        })
        .collect()
}

/// Draw overlay layers on a canvas in input order and return the drawn and the omitted points.
/// A polygon with a nonfinite vertex is omitted whole; a nonfinite polyline point breaks the line.
fn draw_layers(canvas: &mut Canvas, layers: &[OverlayLayer]) -> (usize, usize) {
    let finite = |p: &[f64; 2]| p.iter().all(|v| v.is_finite());
    let stroke = |color: [u8; 3], width: f64, pattern: LinePattern| {
        format!(
            "stroke=\"{}\" stroke-width=\"{width}\"{}",
            hex(line_color(color)),
            scaled_dash(pattern, width)
                .map(|dash| format!(" stroke-dasharray=\"{dash}\""))
                .unwrap_or_default()
        )
    };
    let mut plotted = 0usize;
    let mut skipped = 0usize;
    for layer in layers {
        match &layer.geometry {
            OverlayGeometry::Polygon {
                vertices,
                fill_opacity,
                outline,
                line_width,
            } => {
                if !vertices.iter().all(finite) {
                    skipped += vertices.len();
                    continue;
                }
                plotted += vertices.len();
                if vertices.len() < 3 {
                    continue;
                }
                let mut path = String::new();
                for (index, p) in vertices.iter().enumerate() {
                    let (x, y) = canvas.point(p[0], p[1]);
                    write!(path, "{}{x:.3},{y:.3}", if index == 0 { 'M' } else { 'L' }).unwrap();
                }
                path.push('Z');
                let fill = if *fill_opacity > 0.0 {
                    format!(
                        "fill=\"{}\" fill-opacity=\"{fill_opacity}\"",
                        hex(layer.color)
                    )
                } else {
                    "fill=\"none\"".to_string()
                };
                let line = outline
                    .map(|pattern| {
                        format!(
                            " {} stroke-linejoin=\"round\"",
                            stroke(layer.color, *line_width, pattern)
                        )
                    })
                    .unwrap_or_default();
                write!(canvas.svg, "<path d=\"{path}\" {fill}{line}/>").unwrap();
            }
            OverlayGeometry::Polyline {
                points,
                pattern,
                line_width,
            } => {
                let mut path = String::new();
                let mut connected = false;
                for p in points {
                    if finite(p) {
                        plotted += 1;
                        let (x, y) = canvas.point(p[0], p[1]);
                        write!(path, "{}{x:.3},{y:.3}", if connected { 'L' } else { 'M' }).unwrap();
                        connected = true;
                    } else {
                        skipped += 1;
                        connected = false;
                    }
                }
                if !path.is_empty() {
                    write!(
                        canvas.svg,
                        "<path d=\"{path}\" fill=\"none\" {} stroke-linejoin=\"round\"/>",
                        stroke(layer.color, *line_width, *pattern)
                    )
                    .unwrap();
                }
            }
            OverlayGeometry::Markers {
                points,
                shape,
                size,
            } => {
                let paint = layer_paint(*shape, layer.color);
                for p in points {
                    if finite(p) {
                        plotted += 1;
                        let (x, y) = canvas.point(p[0], p[1]);
                        glyph_svg(&mut canvas.svg, *shape, x, y, size / 2.0, paint);
                    } else {
                        skipped += 1;
                    }
                }
            }
        }
    }
    (plotted, skipped)
}

/// Light opaque tint of the region color for filled candidate regions: 40 % blue, 60 % white.
/// The region overlay of `component_regions_svg` uses the same fill.
pub(crate) fn region_fill() -> [u8; 3] {
    BLUE.map(|channel| (channel as f64 * 0.4 + 255.0 * 0.6).round() as u8)
}

/// Boundary color of candidate regions: the region blue, darkened to 70 %.
fn region_edge() -> [u8; 3] {
    darker_color(BLUE, 0.7)
}

/// Copy a detached 3D slice into a native scene, without a model query or a hidden triangle cap.
///
/// The triangles take the region color (blue) of [`candidate_slice_svg`], as in the DesignOptPy
/// candidate-space plots; green marks good designs. Each triangle copies `data.closed_surface` into [`Triangle3d::closed_surface`], so a
/// translucent closed region skips its back faces when it is drawn. A valid queried envelope
/// (`data.envelope`, three finite ordered intervals) adds its twelve box edges as dashed grey
/// reference lines, named "queried envelope" in the legend, so the axes span the queried domain.
/// `opacity` is in `[0, 1]`. Draw the scene with [`crate::scene3d_svg`].
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for a slice without three displayed coordinates, a
/// nonfinite vertex, a face index out of range, or an opacity outside `[0, 1]`.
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
    let mut scene = Scene3d {
        triangles: data
            .faces
            .iter()
            .map(|face| Triangle3d {
                points: face.map(|index| data.vertices[index]),
                color: BLUE,
                opacity,
                closed_surface: data.closed_surface,
            })
            .collect(),
        legend: vec![SceneLegendEntry {
            label: "classifier-accepted region (interpolated boundary)".into(),
            color: BLUE,
            symbol: SceneSymbol::Surface,
            count: false,
        }],
        ..Default::default()
    };
    let envelope = &data.envelope;
    if envelope.len() == 3
        && envelope
            .iter()
            .all(|[low, high]| low.is_finite() && high.is_finite() && low <= high)
    {
        let corner = |c: usize| -> [f64; 3] { std::array::from_fn(|i| envelope[i][c >> i & 1]) };
        for a in 0..8usize {
            for i in 0..3 {
                if a >> i & 1 == 0 {
                    scene.lines.push(Line3d {
                        points: [corner(a), corner(a | 1 << i)],
                        color: NEUTRAL_COLOR,
                        width: 1.0,
                        pattern: LinePattern::Dashed,
                        opacity: 1.0,
                        layer: LineLayer::Reference,
                    });
                }
            }
        }
        scene.legend.push(SceneLegendEntry {
            label: "queried envelope".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::DashedLine,
            count: false,
        });
    }
    Ok(scene)
}
