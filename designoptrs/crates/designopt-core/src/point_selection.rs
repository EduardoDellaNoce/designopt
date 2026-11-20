//! Greedy distance selection and path ordering retain fixed statistical geometry and deterministic ties.
//! The `_with` variants take a caller-defined distance function instead of a named metric.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::distance::self_distances_stable;
use crate::distance::{ColumnDecisions, DistanceWorkspace};
use crate::region_distances::{
    checked_matrix_size, function_distances, nearest_distances, normalize_points, pooled_points,
    validate_points,
};
use crate::{
    DesignBox, DesignOptError, DistanceFunction, DistanceMetric, PointDistanceOptions, Result,
    prepare_distance_metric,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use serde::Serialize;
use std::time::Instant;

/// Farthest-first query indices and the actual geometry and work used to select them.
#[derive(Debug, Clone, Serialize)]
pub struct SelectMaxDistanceResult {
    /// Distinct zero-based query indices in selection order. Ties select the lower original index.
    pub indices: Array1<usize>,
    /// Nearest distance when each row was selected. The first is positive infinity only when no references exist.
    pub nearest_distances: Array1<f64>,
    /// Number of completed checked pair distances, including comparisons with earlier selected rows.
    pub distance_evaluations: usize,
    /// Effective fixed metric, or None when the requested selection is empty and preparation is skipped.
    /// Always None for [`select_max_distance_with`], because a distance function has no prepared parameters.
    pub effective_metric: Option<DistanceMetric>,
    /// Pooled physical bounding box when coordinates were normalized.
    pub normalization: Option<DesignBox>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Select query rows farthest from their nearest reference or earlier selected row.
///
/// Inputs are finite equally wide point matrices. References may have no rows.
/// `count` defaults to all query rows and cannot exceed their number. Zero returns without preparing a metric.
/// Optional pooled-box normalization precedes supplied or pooled metric preparation exactly once.
/// Return distinct indices, their selection distances, fixed geometry, and actual comparison counts.
/// With no references the first row is query zero; its initial infinite distance represents the absent reference set.
/// Every computed metric distance must remain finite and nonnegative. Ties retain the lower query index.
/// This greedy rule does not guarantee globally optimal separation. Normalization changes cosine and correlation domains.
pub fn select_max_distance(
    reference: ArrayView2<'_, f64>,
    query: ArrayView2<'_, f64>,
    count: Option<usize>,
    options: &PointDistanceOptions,
) -> Result<SelectMaxDistanceResult> {
    let started = Instant::now();
    validate_points(reference)?;
    validate_points(query)?;
    let count = count.unwrap_or(query.nrows());
    if reference.ncols() != query.ncols() || count > query.nrows() {
        return Err(DesignOptError::InvalidInput(
            "selection widths must match and count cannot exceed query rows".into(),
        ));
    }
    if count == 0 {
        return Ok(SelectMaxDistanceResult {
            indices: Array1::zeros(0),
            nearest_distances: Array1::zeros(0),
            distance_evaluations: 0,
            effective_metric: None,
            normalization: None,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    let pooled = pooled_points(reference, query)?;
    let (points, normalization) = normalize_points(pooled.view(), options.normalize_dimensions)?;
    let metric = prepare_distance_metric(points.view(), &options.distance)?;
    let references = points.slice_axis(Axis(0), Slice::from(..reference.nrows()));
    let queries = points.slice_axis(Axis(0), Slice::from(reference.nrows()..));
    let mut work = 0;
    let mut nearest = if references.nrows() == 0 {
        Array1::from_elem(query.nrows(), f64::INFINITY)
    } else {
        nearest_distances(queries, references, &metric, &mut work)?
    };
    // Population preparation validated every query with this same fixed metric.
    let mut workspace = DistanceWorkspace::new(&metric);
    // Check the query set once; each step then refreshes one column of decision estimates.
    let mut column = ColumnDecisions::new(queries, &metric);
    let mut available = vec![true; query.nrows()];
    let mut indices = Vec::with_capacity(count);
    let mut distances = Vec::with_capacity(count);
    for selected in 0..count {
        let chosen = farthest_available_row(&nearest, &available);
        indices.push(chosen);
        distances.push(nearest[chosen]);
        available[chosen] = false;
        if selected + 1 == count {
            break;
        }
        // Keep selected-query updates inside the same extra-matrix storage limit.
        // Large populations retain the original streaming scalar update.
        if queries.nrows() > 1_000_000 {
            for (index, point) in queries.rows().into_iter().enumerate() {
                nearest[index] = nearest[index].min(metric.distance_prevalidated(
                    point,
                    queries.row(chosen),
                    &mut workspace,
                )?);
                work = work.checked_add(1).ok_or_else(|| {
                    DesignOptError::Numerical("selection distance-work counter overflowed".into())
                })?;
            }
            continue;
        }
        column.fill(chosen)?;
        for index in 0..queries.nrows() {
            if let Some(value) = column.competitive(index, nearest[index], &mut workspace)? {
                nearest[index] = nearest[index].min(value);
            }
            work = work.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("selection distance-work counter overflowed".into())
            })?;
        }
    }
    Ok(SelectMaxDistanceResult {
        indices: Array1::from_vec(indices),
        nearest_distances: Array1::from_vec(distances),
        distance_evaluations: work,
        effective_metric: Some(metric.metric().clone()),
        normalization,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Return the available row with the largest nearest distance; equal distances keep the lower row index.
/// The caller guarantees at least one available row.
fn farthest_available_row(nearest: &Array1<f64>, available: &[bool]) -> usize {
    let mut chosen: Option<usize> = None;
    for index in 0..nearest.len() {
        if available[index] && chosen.is_none_or(|earlier| nearest[index] > nearest[earlier]) {
            chosen = Some(index);
        }
    }
    chosen.expect("count does not exceed available queries")
}

/// Select query rows farthest from their nearest reference or earlier selected row, with a distance function.
///
/// Inputs, validation, optional pooled-box normalization, the selection rule, and ties follow
/// [`select_max_distance`]; `distance` replaces the prepared metric, so no statistic is estimated and
/// `normalize_dimensions` is passed directly. The function receives the coordinates after normalization:
/// blocks of query rows as `first` against all reference rows as `second`, in blocks of at most one million
/// pairs (one query row per block when the references exceed that), then all query rows as `first` against the
/// chosen row as `second` after each selection except the last. A `count` of zero calls no function.
/// Output: [`SelectMaxDistanceResult`] with `effective_metric` None and `distance_evaluations` the sum of the
/// requested block sizes, `n_query * n_reference + (count - 1) * n_query`.
/// Errors: those of [`select_max_distance`] for the inputs; `InvalidInput` for a returned block of another
/// shape; `Numerical` for a NaN, infinite, or negative distance; and the errors of `distance`, unchanged.
/// This greedy rule does not guarantee globally optimal separation.
pub fn select_max_distance_with(
    reference: ArrayView2<'_, f64>,
    query: ArrayView2<'_, f64>,
    count: Option<usize>,
    normalize_dimensions: bool,
    distance: &mut dyn DistanceFunction,
) -> Result<SelectMaxDistanceResult> {
    let started = Instant::now();
    validate_points(reference)?;
    validate_points(query)?;
    let count = count.unwrap_or(query.nrows());
    if reference.ncols() != query.ncols() || count > query.nrows() {
        return Err(DesignOptError::InvalidInput(
            "selection widths must match and count cannot exceed query rows".into(),
        ));
    }
    if count == 0 {
        return Ok(SelectMaxDistanceResult {
            indices: Array1::zeros(0),
            nearest_distances: Array1::zeros(0),
            distance_evaluations: 0,
            effective_metric: None,
            normalization: None,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    let pooled = pooled_points(reference, query)?;
    let (points, normalization) = normalize_points(pooled.view(), normalize_dimensions)?;
    let references = points.slice_axis(Axis(0), Slice::from(..reference.nrows()));
    let queries = points.slice_axis(Axis(0), Slice::from(reference.nrows()..));
    let mut work = 0;
    let mut nearest = Array1::from_elem(query.nrows(), f64::INFINITY);
    if references.nrows() > 0 {
        // Keep each requested block at one million pairs or fewer.
        let block_rows = (1_000_000 / references.nrows()).max(1);
        for block_start in (0..queries.nrows()).step_by(block_rows) {
            let block_end = (block_start + block_rows).min(queries.nrows());
            let block = queries.slice_axis(Axis(0), Slice::from(block_start..block_end));
            let distances = function_distances(distance, block, references, &mut work)?;
            for (row, values) in distances.rows().into_iter().enumerate() {
                let incumbent = &mut nearest[block_start + row];
                *incumbent = values.iter().copied().fold(*incumbent, f64::min);
            }
        }
    }
    let mut available = vec![true; query.nrows()];
    let mut indices = Vec::with_capacity(count);
    let mut distances = Vec::with_capacity(count);
    for selected in 0..count {
        let chosen = farthest_available_row(&nearest, &available);
        indices.push(chosen);
        distances.push(nearest[chosen]);
        available[chosen] = false;
        if selected + 1 == count {
            break;
        }
        // One column: the distance from every query row to the chosen row.
        let chosen_row = queries.slice_axis(Axis(0), Slice::from(chosen..chosen + 1));
        let column = function_distances(distance, queries, chosen_row, &mut work)?;
        for (index, value) in column.column(0).iter().enumerate() {
            nearest[index] = nearest[index].min(*value);
        }
    }
    Ok(SelectMaxDistanceResult {
        indices: Array1::from_vec(indices),
        nearest_distances: Array1::from_vec(distances),
        distance_evaluations: work,
        effective_metric: None,
        normalization,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Best tested nearest-neighbor path, its segment distances, and actual search work.
#[derive(Debug, Clone, Serialize)]
pub struct DistancePathResult {
    /// Zero-based row indices in the retained path.
    pub order: Array1<usize>,
    /// Distance from the preceding row, with zero at the start.
    pub path_distance: Array1<f64>,
    /// Number of nontrivial starting-row traversals tested. Empty and singleton inputs need none.
    pub starts_tested: usize,
    /// Number of checked distances in the retained pairwise matrix, including its diagonal.
    pub distance_evaluations: usize,
    /// Effective prepared metric, absent for empty or singleton inputs.
    /// Always None for [`sort_min_distance_with`], because a distance function has no prepared parameters.
    pub effective_metric: Option<DistanceMetric>,
    /// Pooled physical bounding box when normalization was used.
    pub normalization: Option<DesignBox>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Order finite sample rows along the best tested greedy nearest-neighbor path.
///
/// `initial_starts` defaults to every row and is clipped to `[1, row_count]` for nontrivial inputs.
/// Each tested leading row starts a complete path. Each step visits the nearest unused row; equal distances choose lower indices.
/// Keep the path with the smallest longest segment. Equal longest segments retain the earlier starting row.
/// Return the path, finite nonnegative segment distances, metric evidence, and actual tested-start and pair counts.
/// Empty and singleton inputs return directly without metric preparation or comparisons.
/// Coordinate normalization and pooled statistics are fixed before constructing the full quadratic-memory pairwise matrix.
/// Fewer starts reduce work and may worsen path quality. This heuristic does not solve a globally optimal path problem.
/// Stable pairwise arithmetic preserves original edge comparisons and rounding-sensitive ties.
/// Every start is tested, but a start stops early once one of its segments reaches the best longest segment,
/// because that path can no longer be strictly better. Each step scans only the unvisited rows.
pub fn sort_min_distance(
    query: ArrayView2<'_, f64>,
    initial_starts: Option<usize>,
    options: &PointDistanceOptions,
) -> Result<DistancePathResult> {
    let started = Instant::now();
    validate_points(query)?;
    let count = query.nrows();
    if count < 2 {
        return Ok(DistancePathResult {
            order: Array1::zeros(count),
            path_distance: Array1::zeros(count),
            starts_tested: 0,
            distance_evaluations: 0,
            effective_metric: None,
            normalization: None,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    let starts = initial_starts.unwrap_or(count).clamp(1, count);
    let work = checked_matrix_size(count, count)?;
    let (points, normalization) = normalize_points(query, options.normalize_dimensions)?;
    let metric = prepare_distance_metric(points.view(), &options.distance)?;
    let distances: Array2<f64> = self_distances_stable(points.view(), &metric)?;
    let (best_order, best_path) = best_greedy_path(&distances, starts);
    Ok(DistancePathResult {
        order: Array1::from_vec(best_order),
        path_distance: Array1::from_vec(best_path),
        starts_tested: starts,
        distance_evaluations: work,
        effective_metric: Some(metric.metric().clone()),
        normalization,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Order finite sample rows along the best tested greedy nearest-neighbor path, with a distance function.
///
/// Inputs, validation, optional pooled-box normalization, start clipping, the path rule, and ties follow
/// [`sort_min_distance`]; `distance` replaces the prepared metric, so no statistic is estimated and
/// `normalize_dimensions` is passed directly. The function receives all rows twice, in one `(n, n)` call
/// `distance(points, points)` in the coordinates after normalization. Each step reads row `current` of that
/// matrix, so the segment from row `a` to row `b` is entry `(a, b)`; the matrix is used as returned, without
/// symmetrization, so an asymmetric function gives the same path as DesignOptPy. Empty and singleton inputs
/// call no function.
/// Output: [`DistancePathResult`] with `effective_metric` None and `distance_evaluations` `n * n`.
/// Errors: those of [`sort_min_distance`] for the inputs; `InvalidInput` for a returned matrix of another
/// shape; `Numerical` for a NaN, infinite, or negative distance; and the errors of `distance`, unchanged.
/// The full matrix uses memory quadratic in the row count. This heuristic does not find a globally optimal path.
pub fn sort_min_distance_with(
    query: ArrayView2<'_, f64>,
    initial_starts: Option<usize>,
    normalize_dimensions: bool,
    distance: &mut dyn DistanceFunction,
) -> Result<DistancePathResult> {
    let started = Instant::now();
    validate_points(query)?;
    let count = query.nrows();
    if count < 2 {
        return Ok(DistancePathResult {
            order: Array1::zeros(count),
            path_distance: Array1::zeros(count),
            starts_tested: 0,
            distance_evaluations: 0,
            effective_metric: None,
            normalization: None,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    let starts = initial_starts.unwrap_or(count).clamp(1, count);
    let (points, normalization) = normalize_points(query, normalize_dimensions)?;
    let mut work = 0;
    let distances = function_distances(distance, points.view(), points.view(), &mut work)?;
    // A caller can return any memory layout; the path search reads contiguous rows.
    let distances = if distances.is_standard_layout() {
        distances
    } else {
        distances.as_standard_layout().into_owned()
    };
    let (best_order, best_path) = best_greedy_path(&distances, starts);
    Ok(DistancePathResult {
        order: Array1::from_vec(best_order),
        path_distance: Array1::from_vec(best_path),
        starts_tested: starts,
        distance_evaluations: work,
        effective_metric: None,
        normalization,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Return the order and the segment distances of the best greedy nearest-neighbor path of the leading starts.
///
/// Inputs: a standard-layout `(n, n)` matrix of finite nonnegative distances with `n >= 2`, where entry
/// `(a, b)` is the segment from row `a` to row `b`, and `starts` in `[1, n]`. Each tested start builds a path that
/// moves to the nearest unvisited row; equal distances choose the lower row index. The path with the strictly
/// smallest longest segment wins, so equal longest segments keep the earlier start. Output: the zero-based row
/// order and the segment distances, with zero at the start.
fn best_greedy_path(distances: &Array2<f64>, starts: usize) -> (Vec<usize>, Vec<f64>) {
    let count = distances.nrows();
    let mut best_maximum = f64::INFINITY;
    let mut best_order = Vec::new();
    let mut best_path = Vec::new();
    let mut unvisited = Vec::with_capacity(count);
    'starts: for start in 0..starts {
        // Keep the unvisited rows in a compact list, in increasing row order.
        unvisited.clear();
        unvisited.extend((0..count).filter(|&row| row != start));
        let mut order = vec![start];
        let mut path = vec![0.0];
        let mut current = start;
        while !unvisited.is_empty() {
            let row = distances.row(current);
            let row = row
                .as_slice()
                .expect("the pairwise matrix has standard layout");
            // Choose the nearest unvisited row. The list stays in increasing row order,
            // so the strict comparison keeps the lower row index for equal distances.
            let mut chosen = 0;
            let mut segment = row[unvisited[0]];
            for (position, &candidate) in unvisited.iter().enumerate().skip(1) {
                let value = row[candidate];
                if value < segment {
                    chosen = position;
                    segment = value;
                }
            }
            let next = unvisited.remove(chosen);
            // A path is kept only if its longest segment is strictly shorter than the best one.
            // A segment that already reaches the best longest segment means this start cannot win.
            if segment >= best_maximum {
                continue 'starts;
            }
            path.push(segment);
            order.push(next);
            current = next;
        }
        let maximum = path.iter().copied().fold(0.0, f64::max);
        if maximum < best_maximum {
            best_maximum = maximum;
            best_order = order;
            best_path = path;
        }
    }
    (best_order, best_path)
}
