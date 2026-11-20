//! Nearest opposite-label selections combine fixed metrics without block-dependent statistical geometry.
//! The `_with` variants take caller-defined distance functions instead of, or beside, the named metrics.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::distance::{DecisionDistances, DistanceWorkspace};
use crate::region_distances::{checked_matrix_size, function_distances, validate_labels};
use crate::{
    DesignOptError, DistanceFunction, DistanceMetric, DistanceMetricSource, RegionDistanceOptions,
    Result, StatisticalDistance, prepare_distance_metric,
};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Metric union and memory controls for a nearest-opposite-label boundary estimate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundarySelectionOptions {
    /// Metrics whose masks are combined. An empty list gives an all-false mask without comparisons.
    pub metrics: Vec<DistanceMetricSource>,
    /// Positive maximum pairwise matrix entries per block. None permits a complete opposite-class matrix.
    pub maximum_pairwise_distances: Option<usize>,
}

impl Default for BoundarySelectionOptions {
    /// Combine Euclidean, pooled standardized Euclidean, Manhattan, Chebyshev, and pooled Mahalanobis metrics.
    /// Reject invalid statistics and store at most one million pair distances per block.
    fn default() -> Self {
        Self {
            metrics: vec![
                DistanceMetricSource::Supplied(DistanceMetric::Euclidean),
                DistanceMetricSource::Pooled(StatisticalDistance::StandardizedEuclidean),
                DistanceMetricSource::Supplied(DistanceMetric::Manhattan),
                DistanceMetricSource::Supplied(DistanceMetric::Chebyshev),
                DistanceMetricSource::Pooled(StatisticalDistance::Mahalanobis),
            ],
            maximum_pairwise_distances: Some(1_000_000),
        }
    }
}

/// Boundary-selection mask with actual distance work and effective metric evidence.
#[derive(Debug, Clone, Serialize)]
pub struct BoundarySelectionResult {
    /// True for rows nearest to at least one opposite-class row under any participating metric.
    pub selected: Array1<bool>,
    /// Number of completed pair distances over all participating metrics.
    pub pairwise_evaluations: usize,
    /// Number of pairwise matrix blocks calculated.
    pub distance_blocks: usize,
    /// Effective named metrics in input order. Single-class inputs skip preparation and leave this empty.
    /// A distance function adds no entry, because it has no prepared parameters.
    pub effective_metrics: Vec<DistanceMetric>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Validate boundary inputs and return whether opposite-label distance geometry is required.
///
/// Samples contain finite coordinate rows. Labels contain exactly one Boolean per sample row.
/// A supplied matrix-entry limit must be positive, including for empty or single-class inputs.
/// Validate samples, label count, and block limit in that order. Return true only when both classes exist.
/// No statistic is prepared and no pairwise distance is evaluated. A missing class needs no distance geometry.
/// Bindings can use this result before converting metric-specific numerical arrays.
pub fn validate_boundary_inputs(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    maximum_pairwise_distances: Option<usize>,
) -> Result<bool> {
    validate_labels(samples, labels)?;
    if maximum_pairwise_distances == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "boundary pairwise block limit must be positive or absent".into(),
        ));
    }
    let mut positive = false;
    let mut negative = false;
    for &label in labels {
        positive |= label;
        negative |= !label;
        if positive && negative {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Select finite rows that are nearest to at least one row with the opposite Boolean label.
///
/// Labels contain exactly one Boolean per sample. A positive block limit bounds stored pairwise distance entries.
/// None permits one complete opposite-class matrix. Zero is invalid even for empty or single-class data.
/// Prepare supplied or pooled distance parameters once from all rows before processing blocks.
/// Return an all-false selection without preparing a metric when either class is absent.
/// Running nearest distances and strict improvements retain the lower original index on ties, independently of block size.
/// All computed distances must satisfy the prepared metric's checked finite nonnegative domain.
/// Stable norm arithmetic preserves existing nearest-neighbor decisions, including rounding-sensitive ties.
pub fn closest_points_with_different_labels(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    distance: &RegionDistanceOptions,
    maximum_pairwise_distances: Option<usize>,
) -> Result<BoundarySelectionResult> {
    let started = Instant::now();
    let distance_required = validate_boundary_inputs(samples, labels, maximum_pairwise_distances)?;
    let positive: Vec<_> = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| label.then_some(index))
        .collect();
    let negative: Vec<_> = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| (!label).then_some(index))
        .collect();
    let mut selected = Array1::from_elem(samples.nrows(), false);
    if !distance_required {
        return Ok(BoundarySelectionResult {
            selected,
            pairwise_evaluations: 0,
            distance_blocks: 0,
            effective_metrics: Vec::new(),
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    // Match the source population order before preparing one shared statistical geometry.
    let population_order: Vec<_> = negative.iter().chain(&positive).copied().collect();
    let population = samples.select(Axis(0), &population_order);
    let metric = prepare_distance_metric(population.view(), distance)?;
    let maximum = match maximum_pairwise_distances {
        Some(limit) => limit,
        None => checked_matrix_size(negative.len(), positive.len())?,
    };
    let negative_block = negative.len().min(maximum);
    let positive_block = positive.len().min((maximum / negative_block).max(1));
    checked_matrix_size(negative_block, positive_block)?;
    let mut nearest_positive = vec![0; negative.len()];
    let mut nearest_negative = vec![0; positive.len()];
    let mut positive_distance = vec![f64::INFINITY; negative.len()];
    let mut negative_distance = vec![f64::INFINITY; positive.len()];
    let mut work = 0usize;
    let mut blocks = 0;
    let mut workspace = DistanceWorkspace::new(&metric);
    for negative_start in (0..negative.len()).step_by(negative_block) {
        let negative_end = negative
            .len()
            .min(negative_start.saturating_add(negative_block));
        let negative_points = samples.select(Axis(0), &negative[negative_start..negative_end]);
        for positive_start in (0..positive.len()).step_by(positive_block) {
            let positive_end = positive
                .len()
                .min(positive_start.saturating_add(positive_block));
            let positive_points = samples.select(Axis(0), &positive[positive_start..positive_end]);
            let distances =
                DecisionDistances::new(negative_points.view(), positive_points.view(), &metric)?;
            // Estimate both sets of minima before refining their possible scalar winners.
            // This avoids refining every temporary record-breaker in an ordinary batch.
            let minima = distances.estimated_minima();
            for row in 0..negative_points.nrows() {
                for column in 0..positive_points.nrows() {
                    let negative_index = negative_start + row;
                    let positive_index = positive_start + column;
                    let incumbent =
                        positive_distance[negative_index].max(negative_distance[positive_index]);
                    let candidate = if let Some((rows, columns)) = &minima {
                        distances.competitive_to_minima(
                            row,
                            column,
                            rows[row].max(columns[column]),
                            &mut workspace,
                        )?
                    } else {
                        distances.competitive(row, column, incumbent, &mut workspace)?
                    };
                    if let Some(value) = candidate {
                        if value < positive_distance[negative_index] {
                            positive_distance[negative_index] = value;
                            nearest_positive[negative_index] = positive_index;
                        }
                        if value < negative_distance[positive_index] {
                            negative_distance[positive_index] = value;
                            nearest_negative[positive_index] = negative_index;
                        }
                    }
                }
            }
            work = work.checked_add(distances.len()).ok_or_else(|| {
                DesignOptError::Numerical("boundary distance-work counter overflowed".into())
            })?;
            blocks += 1;
        }
    }
    for index in nearest_positive {
        selected[positive[index]] = true;
    }
    for index in nearest_negative {
        selected[negative[index]] = true;
    }
    Ok(BoundarySelectionResult {
        selected,
        pairwise_evaluations: work,
        distance_blocks: blocks,
        effective_metrics: vec![metric.metric().clone()],
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Select rows nearest to at least one opposite-label row, with a caller-defined distance function.
///
/// Inputs, validation, blocks, and selection rules follow [`closest_points_with_different_labels`]; `distance`
/// replaces the prepared metric, so no statistic is estimated. Each block call passes the negative rows of the
/// block as `first` and the positive rows as `second`, in their original row order, so entry `(i, j)` is the
/// distance from negative row `i` to positive row `j`. A row is marked when it is the nearest opposite-label row
/// of some row; ties keep the lower original index, independently of the block size.
/// Output: [`BoundarySelectionResult`] with `pairwise_evaluations` the sum of the requested block sizes
/// (`n_negative * n_positive`) and an empty `effective_metrics`. A single-class input calls no function.
/// Errors: those of [`closest_points_with_different_labels`] for the inputs; `InvalidInput` for a returned block
/// of another shape; `Numerical` for a NaN, infinite, or negative distance; and the errors of `distance`, unchanged.
pub fn closest_points_with_different_labels_with(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    distance: &mut dyn DistanceFunction,
    maximum_pairwise_distances: Option<usize>,
) -> Result<BoundarySelectionResult> {
    let started = Instant::now();
    let distance_required = validate_boundary_inputs(samples, labels, maximum_pairwise_distances)?;
    let positive: Vec<_> = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| label.then_some(index))
        .collect();
    let negative: Vec<_> = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| (!label).then_some(index))
        .collect();
    let mut selected = Array1::from_elem(samples.nrows(), false);
    if !distance_required {
        return Ok(BoundarySelectionResult {
            selected,
            pairwise_evaluations: 0,
            distance_blocks: 0,
            effective_metrics: Vec::new(),
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    let maximum = match maximum_pairwise_distances {
        Some(limit) => limit,
        None => checked_matrix_size(negative.len(), positive.len())?,
    };
    let negative_block = negative.len().min(maximum);
    let positive_block = positive.len().min((maximum / negative_block).max(1));
    let mut nearest_positive = vec![0; negative.len()];
    let mut nearest_negative = vec![0; positive.len()];
    let mut positive_distance = vec![f64::INFINITY; negative.len()];
    let mut negative_distance = vec![f64::INFINITY; positive.len()];
    let mut work = 0usize;
    let mut blocks = 0;
    for negative_start in (0..negative.len()).step_by(negative_block) {
        let negative_end = negative
            .len()
            .min(negative_start.saturating_add(negative_block));
        let negative_points = samples.select(Axis(0), &negative[negative_start..negative_end]);
        for positive_start in (0..positive.len()).step_by(positive_block) {
            let positive_end = positive
                .len()
                .min(positive_start.saturating_add(positive_block));
            let positive_points = samples.select(Axis(0), &positive[positive_start..positive_end]);
            let distances = function_distances(
                distance,
                negative_points.view(),
                positive_points.view(),
                &mut work,
            )?;
            // Row-major strict updates keep the lower index of each class on equal distances.
            for ((row, column), &value) in distances.indexed_iter() {
                let negative_index = negative_start + row;
                let positive_index = positive_start + column;
                if value < positive_distance[negative_index] {
                    positive_distance[negative_index] = value;
                    nearest_positive[negative_index] = positive_index;
                }
                if value < negative_distance[positive_index] {
                    negative_distance[positive_index] = value;
                    nearest_negative[positive_index] = negative_index;
                }
            }
            blocks += 1;
        }
    }
    for index in nearest_positive {
        selected[positive[index]] = true;
    }
    for index in nearest_negative {
        selected[negative[index]] = true;
    }
    Ok(BoundarySelectionResult {
        selected,
        pairwise_evaluations: work,
        distance_blocks: blocks,
        effective_metrics: Vec::new(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Add one nearest-opposite-label selection to a boundary union: its mask, its work, and its metric evidence.
fn add_to_union(
    union: &mut BoundarySelectionResult,
    current: BoundarySelectionResult,
) -> Result<()> {
    for (selected, current) in union.selected.iter_mut().zip(current.selected) {
        *selected |= current;
    }
    union.pairwise_evaluations = union
        .pairwise_evaluations
        .checked_add(current.pairwise_evaluations)
        .ok_or_else(|| {
            DesignOptError::Numerical("combined boundary work counter overflowed".into())
        })?;
    union.distance_blocks = union
        .distance_blocks
        .checked_add(current.distance_blocks)
        .ok_or_else(|| {
            DesignOptError::Numerical("combined boundary block counter overflowed".into())
        })?;
    union.effective_metrics.extend(current.effective_metrics);
    Ok(())
}

/// Combine nearest-opposite-label masks under the selected fixed distance geometries.
///
/// Inputs follow `closest_points_with_different_labels`. The default five metrics expose different notions of proximity.
/// Prepare each metric once from the complete input population. Return their mask union and actual aggregated work.
/// Empty metric lists and single-class inputs produce no selected rows. This data-derived estimate does not certify a physical boundary.
pub fn boundary_samples(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    options: &BoundarySelectionOptions,
) -> Result<BoundarySelectionResult> {
    let started = Instant::now();
    validate_labels(samples, labels)?;
    let mut result = BoundarySelectionResult {
        selected: Array1::from_elem(samples.nrows(), false),
        pairwise_evaluations: 0,
        distance_blocks: 0,
        effective_metrics: Vec::new(),
        elapsed_seconds: 0.0,
    };
    for source in &options.metrics {
        let current = closest_points_with_different_labels(
            samples,
            labels,
            &RegionDistanceOptions {
                metric: source.clone(),
            },
            options.maximum_pairwise_distances,
        )?;
        add_to_union(&mut result, current)?;
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Combine nearest-opposite-label masks of named metrics and of caller-defined distance functions.
///
/// Inputs follow [`boundary_samples`]; `distances` adds one selection per distance function, computed by
/// [`closest_points_with_different_labels_with`] with `options.maximum_pairwise_distances`. The union first takes
/// every metric of `options.metrics`, in order, then every function, in order. A distance function adds its
/// own selection to the union, as a named metric does, and adds no entry to `effective_metrics`.
/// Output: the union mask, the summed pair and block counts, and the effective named metrics.
/// Empty lists and single-class inputs select no row. This data-derived estimate does not certify a physical
/// boundary. Errors: those of [`boundary_samples`] and of [`closest_points_with_different_labels_with`].
pub fn boundary_samples_with(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    options: &BoundarySelectionOptions,
    distances: &mut [&mut dyn DistanceFunction],
) -> Result<BoundarySelectionResult> {
    let started = Instant::now();
    let mut result = boundary_samples(samples, labels, options)?;
    for distance in distances.iter_mut() {
        let current = closest_points_with_different_labels_with(
            samples,
            labels,
            &mut **distance,
            options.maximum_pairwise_distances,
        )?;
        add_to_union(&mut result, current)?;
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}
