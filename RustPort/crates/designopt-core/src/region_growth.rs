//! Positive-label growth uses unit-box radial moves and separately checked nearest-positive relabeling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::region_distances::{
    checked_matrix_size, nearest_distances, pooled_points, validate_labels,
};
use crate::{
    DesignBox, DesignOptError, DistanceMetric, RegionDistanceOptions, Result,
    prepare_distance_metric, region_limit_line_search,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::{cmp::Ordering, time::Instant};

/// Unique radial samples and the geometry used to relabel them against original positive points.
#[derive(Debug, Clone, Serialize)]
pub struct RegionGrowthResult {
    /// Physical original, outward, and inward points after unique unit-coordinate lexicographic sorting.
    pub samples: Array2<f64>,
    /// True when nearest original-positive distance in normalized coordinates is at most the growth rate.
    pub labels: Array1<bool>,
    /// Positive-sample centroid in unit-box coordinates, rounded to nearest f64 with ties to even.
    pub positive_centroid: Array1<f64>,
    /// Actual outward step for each original row; box boundaries can shorten it.
    pub outward_steps: Array1<f64>,
    /// Actual inward step for each original row; box boundaries can shorten it.
    pub inward_steps: Array1<f64>,
    /// Nearest original-positive labeling distances for every returned row.
    pub nearest_positive_distances: Array1<f64>,
    /// Operation-fixed effective distance parameters in normalized coordinates.
    pub effective_metric: DistanceMetric,
    /// Number of completed checked labeling distances.
    pub distance_evaluations: usize,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Grow and shrink in-box samples radially about the positive-sample centroid, then relabel the unique results.
///
/// Finite points must match the box and lie inside it. Boolean labels have one entry per row and include a positive sample.
/// `growth_rate` is finite and nonnegative. It bounds each unit-coordinate move's Manhattan, or L1, length.
/// Normalize centroid offsets by the sum of absolute coordinates; centroid points retain zero direction.
/// Sum the binary unit coordinates exactly. Test each offset through `n * point - positive_sum`, where `n` counts positives.
/// This common count cancels during normalization. Exact centroid points stay stationary, including nonconstant populations.
/// Round only the returned centroid and normalized directions. No numerical tolerance discards small real directions.
/// Return a numerical error if a nonzero direction component is unrepresentable.
/// This prevents unavailable geometry from becoming false zero directions.
/// Bound both ray moves by the unit box, concatenate originals and moved rows, then sort and remove identical unit rows.
/// Fixed physical coordinates stay exact. Map the unique unit rows back to physical coordinates.
///
/// Separately prepare a fixed supplied or pooled metric from the unique unit rows and original unit-positive rows.
/// Label each result by whether its nearest original-positive distance is at most the same growth rate.
/// The labeling metric changes labels, not the L1-normalized radial directions. It need not preserve original negative labels.
/// Return samples, labels, actual moves, fixed geometry, and actual distance work. This transformation does not certify a physical feasible region.
pub fn grow_positive_label_region(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    design_space: &DesignBox,
    growth_rate: f64,
    distance: &RegionDistanceOptions,
) -> Result<RegionGrowthResult> {
    let started = Instant::now();
    validate_labels(samples, labels)?;
    if samples.ncols() != design_space.dimension()
        || !growth_rate.is_finite()
        || growth_rate < 0.0
        || design_space.contains(samples)?.iter().any(|inside| !inside)
        || !labels.iter().any(|positive| *positive)
    {
        return Err(DesignOptError::InvalidInput("positive-label growth requires finite in-box points, a positive label, and a finite nonnegative growth rate".into()));
    }
    let rows = samples.nrows().checked_mul(3).ok_or_else(|| {
        DesignOptError::InvalidInput("expanded region row count overflowed".into())
    })?;
    checked_matrix_size(rows, samples.ncols())?;
    let unit = design_space.unit_coordinates(samples)?;
    let positive_indices: Vec<_> = labels
        .iter()
        .enumerate()
        .filter_map(|(index, label)| label.then_some(index))
        .collect();
    let positive = unit.select(Axis(0), &positive_indices);
    let mut center = Array1::zeros(samples.ncols());
    let mut positive_sums = Vec::with_capacity(samples.ncols());
    for (index, column) in positive.columns().into_iter().enumerate() {
        // An expansion stores every rounding remainder as another f64 term.
        // Unit coordinates and addressable row counts cannot overflow this sum.
        let mut sum = Vec::new();
        for value in column {
            add_exact_term(&mut sum, *value);
        }
        center[index] = rounded_positive_mean(&sum, positive.nrows());
        positive_sums.push(sum);
    }
    let mut directions = Array2::zeros(unit.dim());
    for (point, mut direction) in unit.rows().into_iter().zip(directions.rows_mut()) {
        let mut offsets = Vec::with_capacity(samples.ncols());
        let mut row_exponent = None;
        for column in 0..samples.ncols() {
            let offset =
                centroid_numerator(&positive_sums[column], point[column], positive.nrows());
            if let Some(leading) = offset.last() {
                let exponent = binary_exponent(*leading);
                row_exponent = Some(row_exponent.map_or(exponent, |old: i32| old.max(exponent)));
            }
            offsets.push(offset);
        }
        let Some(row_exponent) = row_exponent else {
            // All exact numerators are zero. Never normalize averaging noise.
            continue;
        };
        let mut norm = 0.0;
        for (column, offset) in offsets.iter().enumerate() {
            if offset.is_empty() {
                continue;
            }
            // Scale exact numerators before rounding them to f64. In particular,
            // subnormal differences can become ordinary unit directions.
            let scaled: f64 = offset
                .iter()
                .map(|term| scale_binary(*term, -row_exponent))
                .sum();
            if scaled == 0.0 {
                return Err(DesignOptError::Numerical(
                    "a nonzero growth direction component underflowed during row scaling".into(),
                ));
            }
            direction[column] = scaled;
            norm += scaled.abs();
        }
        for value in &mut direction {
            let normalized = *value / norm;
            if *value != 0.0 && normalized == 0.0 {
                return Err(DesignOptError::Numerical(
                    "a nonzero growth direction component underflowed during L1 normalization"
                        .into(),
                ));
            }
            *value = normalized;
        }
    }
    let free = Array1::from_iter(
        design_space
            .lower()
            .iter()
            .zip(design_space.upper())
            .map(|(lower, upper)| if lower < upper { 1.0 } else { 0.0 }),
    );
    let unit_space = DesignBox::new(Array1::zeros(samples.ncols()), free)?;
    let outward = region_limit_line_search(
        None,
        unit.view(),
        directions.view(),
        &unit_space,
        &Default::default(),
    )?;
    let inward = region_limit_line_search(
        None,
        unit.view(),
        (-&directions).view(),
        &unit_space,
        &Default::default(),
    )?;
    let outward_steps = outward.maximum_step.mapv(|step| step.min(growth_rate));
    let inward_steps = inward.maximum_step.mapv(|step| step.min(growth_rate));
    let mut combined = Vec::with_capacity(rows);
    for row in unit.rows() {
        combined.push(row.to_vec());
    }
    for (steps, sign) in [(&outward_steps, 1.0), (&inward_steps, -1.0)] {
        for row in 0..samples.nrows() {
            combined.push(
                (0..samples.ncols())
                    .map(|column| {
                        (sign * steps[row])
                            .mul_add(directions[(row, column)], unit[(row, column)])
                            .clamp(0.0, unit_space.upper()[column])
                    })
                    .collect(),
            );
        }
    }
    combined.sort_by(|first, second| {
        for (a, b) in first.iter().zip(second) {
            if a != b {
                return a
                    .partial_cmp(b)
                    .expect("normalized growth points are finite");
            }
        }
        Ordering::Equal
    });
    combined.dedup();
    let normalized = Array2::from_shape_vec(
        (combined.len(), samples.ncols()),
        combined.into_iter().flatten().collect(),
    )
    .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
    let expanded = design_space.interpolate(normalized.view())?;
    let population = pooled_points(normalized.view(), positive.view())?;
    let metric = prepare_distance_metric(population.view(), distance)?;
    let mut work = 0;
    let nearest = nearest_distances(normalized.view(), positive.view(), &metric, &mut work)?;
    let expanded_labels = nearest.mapv(|value| value <= growth_rate);
    Ok(RegionGrowthResult {
        samples: expanded,
        labels: expanded_labels,
        positive_centroid: center,
        outward_steps,
        inward_steps,
        nearest_positive_distances: nearest,
        effective_metric: metric.metric().clone(),
        distance_evaluations: work,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Add a finite term exactly to an increasing-magnitude floating-point expansion.
///
/// Terms and all partial sums here have magnitude at most twice the addressable positive-row count.
/// The error-free two-sum identity retains each rounding remainder. Zero terms are removed.
/// The last retained term therefore gives the exact sum's sign; an empty expansion means exact zero.
fn add_exact_term(expansion: &mut Vec<f64>, term: f64) {
    let mut carry = term;
    let mut written = 0;
    for index in 0..expansion.len() {
        let value = expansion[index];
        let sum = carry + value;
        let virtual_value = sum - carry;
        let virtual_carry = sum - virtual_value;
        let remainder = (carry - virtual_carry) + (value - virtual_value);
        if remainder != 0.0 {
            expansion[written] = remainder;
            written += 1;
        }
        carry = sum;
    }
    expansion.truncate(written);
    if carry != 0.0 {
        expansion.push(carry);
    }
}

/// Return the exact signed numerator `count * point - sum` as a zero-eliminating expansion.
///
/// `point` lies in [0, 1]. `sum` is the exact sum of `count` positive unit coordinates; `count` is nonzero.
/// Binary decomposition of the integer count uses only exact power-of-two products, including for subnormal points.
/// This avoids rounding either the count to f64 or the centroid before deciding an offset's sign and zero state.
fn centroid_numerator(sum: &[f64], point: f64, count: usize) -> Vec<f64> {
    let mut numerator: Vec<_> = sum.iter().map(|term| -term).collect();
    let mut remaining = count;
    let mut term = point;
    while remaining != 0 {
        if remaining & 1 != 0 {
            add_exact_term(&mut numerator, term);
        }
        remaining >>= 1;
        if remaining != 0 {
            term *= 2.0;
        }
    }
    numerator
}

/// Round the exact mean of nonnegative unit coordinates to nearest f64, with ties to even.
///
/// `sum` is an exact increasing-magnitude expansion for `count` coordinates in [0, 1], with positive `count`.
/// Start from an ordinary estimate. Exact numerator comparisons bracket the mean between adjacent f64 values.
/// Compare their midpoint without rounding it: add both exact numerators, then choose the nearer endpoint.
fn rounded_positive_mean(sum: &[f64], count: usize) -> f64 {
    let mut value = sum.iter().copied().sum::<f64>() / count as f64;
    let mut numerator = centroid_numerator(sum, value, count);
    let Some(leading) = numerator.last() else {
        return value;
    };
    let increasing = *leading < 0.0;
    loop {
        let next = if increasing {
            value.next_up()
        } else {
            value.next_down()
        };
        let mut next_numerator = centroid_numerator(sum, next, count);
        let Some(next_leading) = next_numerator.last() else {
            return next;
        };
        if (*next_leading < 0.0) == increasing {
            value = next;
            numerator = next_numerator;
            continue;
        }
        // n * (value + next) - 2 * sum gives the exact midpoint side.
        for term in numerator {
            add_exact_term(&mut next_numerator, term);
        }
        return match next_numerator.last() {
            Some(leading) if *leading < 0.0 => value.max(next),
            Some(_) => value.min(next),
            None if value.to_bits() & 1 == 0 => value,
            None => next,
        };
    }
}

/// Return floor(log2(abs(value))) for a finite nonzero expansion term, including subnormals.
///
/// Decode the stored exponent and leading fraction bit directly. No logarithm rounding changes the chosen binary scale.
fn binary_exponent(value: f64) -> i32 {
    let bits = value.abs().to_bits();
    let exponent = (bits >> 52) as i32;
    if exponent == 0 {
        63 - bits.leading_zeros() as i32 - 1074
    } else {
        exponent - 1023
    }
}

/// Multiply a finite expansion term by an exact power of two before rounding the scaled offset.
///
/// The selected row scale makes the largest term have magnitude in [1, 2).
/// Apply bounded exponent chunks so a large positive scale never needs an infinite f64 multiplier.
/// A complete nonzero offset that rounds to zero is rejected by the caller.
fn scale_binary(mut value: f64, mut exponent: i32) -> f64 {
    while exponent != 0 {
        let part = exponent.clamp(-512, 512);
        value *= 2.0_f64.powi(part);
        exponent -= part;
    }
    value
}
