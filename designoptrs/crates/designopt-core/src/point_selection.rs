//! Greedy distance selection and path ordering retain fixed statistical geometry and deterministic ties.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::distance::pairwise_distances_stable;
use crate::distance::{DecisionDistances, DistanceWorkspace};
use crate::region_distances::{
    checked_matrix_size, nearest_distances, normalize_points, pooled_points, validate_points,
};
use crate::{
    DesignBox, DesignOptError, DistanceMetric, PointDistanceOptions, Result,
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
    let mut available = vec![true; query.nrows()];
    let mut indices = Vec::with_capacity(count);
    let mut distances = Vec::with_capacity(count);
    for selected in 0..count {
        let mut chosen: Option<usize> = None;
        for index in 0..query.nrows() {
            if available[index] && chosen.is_none_or(|earlier| nearest[index] > nearest[earlier]) {
                chosen = Some(index);
            }
        }
        let chosen = chosen.expect("count does not exceed available queries");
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
        let selected_query = queries.slice_axis(Axis(0), Slice::from(chosen..chosen + 1));
        let distances = DecisionDistances::new(queries, selected_query, &metric)?;
        for index in 0..queries.nrows() {
            if let Some(value) = distances.competitive(index, 0, nearest[index], &mut workspace)? {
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
    let distances: Array2<f64> = pairwise_distances_stable(points.view(), points.view(), &metric)?;
    let mut best_maximum = f64::INFINITY;
    let mut best_order = Vec::new();
    let mut best_path = Vec::new();
    for start in 0..starts {
        let mut available = vec![true; count];
        available[start] = false;
        let mut order = vec![start];
        let mut path = vec![0.0];
        let mut current = start;
        for _ in 1..count {
            let mut next: Option<usize> = None;
            for candidate in 0..count {
                if available[candidate]
                    && next.is_none_or(|earlier| {
                        distances[(current, candidate)] < distances[(current, earlier)]
                    })
                {
                    next = Some(candidate);
                }
            }
            let next = next.expect("unvisited rows remain before path completion");
            path.push(distances[(current, next)]);
            order.push(next);
            available[next] = false;
            current = next;
        }
        let maximum = path.iter().copied().fold(0.0, f64::max);
        if maximum < best_maximum {
            best_maximum = maximum;
            best_order = order;
            best_path = path;
        }
    }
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
