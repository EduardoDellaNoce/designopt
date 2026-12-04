//! Selection of labeled samples near the boundary between two classes.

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

/// Options of [`boundary_samples`]: the metrics to combine and the block size.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundarySelectionOptions {
    /// Metrics whose selections are combined. An empty list selects no row and computes no distance.
    /// Default: Euclidean, pooled standardized Euclidean, Manhattan, Chebyshev, and pooled Mahalanobis.
    pub metrics: Vec<DistanceMetricSource>,
    /// Largest number of stored pair distances per block, at least 1. It bounds memory, not the result.
    /// `None` computes the complete matrix between the two classes at once. Default: `Some(1_000_000)`.
    pub maximum_pairwise_distances: Option<usize>,
}

impl Default for BoundarySelectionOptions {
    /// Five metrics and blocks of at most one million pair distances.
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

/// Result of a boundary selection: the selected rows, the distance work, and the metrics used.
#[derive(Debug, Clone, Serialize)]
pub struct BoundarySelectionResult {
    /// True for a row that is the nearest opposite-label row of at least one row, under any metric.
    pub selected: Array1<bool>,
    /// Number of pair distances computed, over all metrics.
    pub pairwise_evaluations: usize,
    /// Number of distance blocks computed.
    pub distance_blocks: usize,
    /// The prepared named metrics, in input order. Empty for single-class input, which prepares no metric.
    /// A distance function adds no entry, because it has no prepared parameters.
    pub effective_metrics: Vec<DistanceMetric>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Check the inputs of a boundary selection and return true when both classes are present.
///
/// The function prepares no statistic and computes no distance. A caller can use it to skip the conversion of
/// metric data when one class is missing, because the selection then needs no distance.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`], checked in this order: a nonfinite sample, a label count other than the row
/// count, or `Some(0)` as the block limit (also for empty or single-class input).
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

/// Select every row that is the nearest opposite-label row of at least one row, under one metric.
///
/// The metric is prepared once from all rows before the blocks run, so the result does not depend on the block
/// size. A tie keeps the row with the lower index. With one class missing, no row is selected and no metric is
/// prepared. `maximum_pairwise_distances` is the block limit of
/// [`BoundarySelectionOptions::maximum_pairwise_distances`].
///
/// # Errors
///
/// - The errors of [`validate_boundary_inputs`] and of the metric preparation.
/// - [`DesignOptError::Numerical`] when a distance is not finite and nonnegative.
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
/// Inputs, blocks, and selection rules are those of [`closest_points_with_different_labels`]; `distance`
/// replaces the prepared metric, so no statistic is estimated. Each block call passes the negative rows of the
/// block as `first` and the positive rows as `second`, in their original row order, so entry `(i, j)` is the
/// distance from negative row `i` to positive row `j`. `pairwise_evaluations` is `n_negative * n_positive`, and
/// `effective_metrics` is empty. A single-class input calls no function.
///
/// # Errors
///
/// - The errors of [`validate_boundary_inputs`].
/// - [`DesignOptError::InvalidInput`] for a returned block of another shape.
/// - [`DesignOptError::Numerical`] for a NaN, infinite, or negative distance.
/// - Errors of `distance` propagate unchanged.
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

/// Add one selection to a union: its mask, its work, and its metrics.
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

/// Select labeled samples near the class boundary: the union of nearest opposite-label selections over metrics.
///
/// For each row, the nearest row with the other label lies near the boundary between the two classes. The
/// function marks every such candidate under each metric of `options.metrics`, by
/// [`closest_points_with_different_labels`], and returns the union. Different metrics express different notions
/// of proximity, so the union covers more of the boundary than one metric. Each metric is prepared once from all
/// rows. The selection estimates the boundary from the samples only; it does not certify where the boundary lies.
/// An empty metric list or single-class input selects no row.
///
/// # Errors
///
/// The errors of [`closest_points_with_different_labels`].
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

/// Run [`boundary_samples`], then add one selection per caller-defined distance function to the union.
///
/// Each function runs through [`closest_points_with_different_labels_with`] with
/// `options.maximum_pairwise_distances`, after the named metrics, in order. A function adds no entry to
/// `effective_metrics`. Empty lists and single-class input select no row.
///
/// # Errors
///
/// The errors of [`boundary_samples`] and of [`closest_points_with_different_labels_with`].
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
