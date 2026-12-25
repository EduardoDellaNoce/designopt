//! Adaptive geometry estimation on the first finite feasible Pareto front.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use nalgebra::{DMatrix, DVector};
use ndarray::Array1;

use super::input_error;

/// Assign AGE-MOEA scores in population order. Invalid observations stay at zero.
pub(super) fn score(
    values: &[Option<&Array1<f64>>],
    ranks: &[usize],
) -> Result<(Vec<f64>, Option<f64>)> {
    let mut scores = vec![0.0; values.len()];
    let first: Vec<_> = (0..values.len())
        .filter(|&i| ranks[i] == 0 && values[i].is_some())
        .collect();
    if first.is_empty() {
        return Ok((scores, None));
    }
    let mut rows: Vec<_> = values
        .iter()
        .map(|value| value.map_or_else(Vec::new, |row| row.to_vec()))
        .collect();
    let mut extreme = vec![false; values.len()];
    let estimate = normalize(&mut rows, &first, &mut extreme)?;
    let exponent = estimate.unwrap_or(1.0);
    let mut proximity = vec![0.0; values.len()];
    let mut neighbors = Vec::new();
    let mut remaining = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        proximity[i] = lp_length(row.iter().copied(), exponent)?;
        if ranks[i] > 0 {
            scores[i] = 1.0 / proximity[i];
        } else if extreme[i] || proximity[i] == 0.0 {
            // A positive tolerance can put the ideal point and nearby rows in the same front.
            scores[i] = f64::MAX;
            neighbors.push(i);
        } else {
            remaining.push(i);
        }
    }

    // Only each new neighbor can improve either minimum. This visits each pair
    // of interior members once and avoids storing a full distance matrix.
    let mut nearest = vec![f64::INFINITY; rows.len()];
    let mut second = vec![f64::INFINITY; rows.len()];
    while !remaining.is_empty() {
        let mut best = 0;
        let mut best_score = -1.0;
        for (position, &i) in remaining.iter().enumerate() {
            for &j in &neighbors {
                let difference = rows[i].iter().zip(&rows[j]).map(|(x, y)| x - y);
                let distance = lp_length(difference, exponent)?;
                second[i] = second[i].min(nearest[i].max(distance));
                nearest[i] = nearest[i].min(distance);
            }
            // With a positive tolerance one member can be extreme on every axis.
            let diversity = if first.len() - remaining.len() == 1 {
                nearest[i]
            } else {
                nearest[i] + second[i]
            };
            let candidate = diversity / proximity[i];
            if candidate > best_score {
                best = position;
                best_score = candidate;
            }
        }
        let chosen = remaining.remove(best);
        scores[chosen] = best_score;
        neighbors.clear();
        neighbors.push(chosen);
    }
    if scores.iter().any(|value| !value.is_finite()) {
        return input_error("adaptive geometry scores exceed the finite f64 range");
    }
    Ok((scores, estimate))
}

/// Normalize all finite rows by the first front and estimate the exponent at its center.
fn normalize(rows: &mut [Vec<f64>], first: &[usize], extreme: &mut [bool]) -> Result<Option<f64>> {
    let mut varying = Vec::new();
    let mut axes = Vec::new();
    for j in 0..rows[first[0]].len() {
        let mut ideal = rows[first[0]][j];
        let mut high = ideal;
        for &i in first {
            ideal = ideal.min(rows[i][j]);
            high = high.max(rows[i][j]);
        }
        let front_span = high - ideal;
        let mut span = front_span;
        if span == 0.0 {
            // A constant first-front coordinate can still distinguish later fronts.
            for row in rows.iter().filter(|row| !row.is_empty()) {
                span = span.max(row[j] - ideal);
            }
        }
        if !span.is_finite() {
            return input_error("objective spans exceed the finite f64 range");
        }
        for row in rows.iter_mut().filter(|row| !row.is_empty()) {
            let shifted = row[j] - ideal;
            row[j] = if span > 0.0 { shifted / span } else { 0.0 };
            if !row[j].is_finite() || (shifted != 0.0 && row[j] == 0.0) {
                return input_error("normalized objectives exceed the finite f64 range");
            }
        }
        if front_span > 0.0 {
            // The first tied maximum in normalized coordinates represents this axis.
            let axis = *first.iter().find(|&&i| rows[i][j] == 1.0).unwrap();
            varying.push(j);
            axes.push(axis);
            extreme[axis] = true;
        }
    }

    let m = varying.len();
    if m < 2 {
        return Ok(None);
    }
    if extreme.iter().filter(|&&e| e).count() == m
        && let Some(coefficients) = fit_plane(rows, &axes, &varying)
    {
        for row in rows.iter_mut().filter(|row| !row.is_empty()) {
            for (&j, &coefficient) in varying.iter().zip(&coefficients) {
                let scaled = row[j] * coefficient;
                if !scaled.is_finite() || (row[j] != 0.0 && scaled == 0.0) {
                    return input_error("normalized objectives exceed the finite f64 range");
                }
                row[j] = scaled;
            }
        }
    }

    // Every coordinate of the orthogonal projection onto the diagonal equals the mean.
    let mut closest = f64::INFINITY;
    let mut center = first[0];
    let mut coordinate = 0.0;
    for &i in first {
        let mean = varying.iter().map(|&j| rows[i][j]).sum::<f64>() / m as f64;
        let distance = varying
            .iter()
            .fold(0.0_f64, |norm, &j| norm.hypot(rows[i][j] - mean));
        if distance < closest {
            closest = distance;
            center = i;
            coordinate = mean;
        }
    }
    if extreme[center] || coordinate <= 0.0 || coordinate >= 1.0 {
        return Ok(None);
    }
    Ok(Some(-(m as f64).ln() / coordinate.ln()))
}

/// Fit reciprocal intercepts in units of column spans for a scale-independent rank test.
fn fit_plane(rows: &[Vec<f64>], axes: &[usize], varying: &[usize]) -> Option<DVector<f64>> {
    let m = axes.len();
    let extremes = DMatrix::from_fn(m, m, |i, j| rows[axes[i]][varying[j]]);
    let fit = extremes.try_svd(true, true, f64::EPSILON, 1000)?;
    let cutoff = fit.singular_values.max() * m as f64 * f64::EPSILON;
    if fit.rank(cutoff) != m {
        return None;
    }
    let coefficients = fit.solve(&DVector::from_element(m, 1.0), cutoff).ok()?;
    coefficients
        .iter()
        .all(|&x| x.is_finite() && x > 0.0)
        .then_some(coefficients)
}

/// Scale by the largest coordinate before exponentiation to preserve large exponents.
fn lp_length(row: impl Iterator<Item = f64> + Clone, exponent: f64) -> Result<f64> {
    let scale = row.clone().map(f64::abs).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let total = row.map(|x| (x.abs() / scale).powf(exponent)).sum::<f64>();
    let mut length = scale * total.powf(1.0 / exponent);
    if length.is_infinite() {
        // A tiny scale can cancel the overflow from a small exponent.
        length = (scale.ln() + total.ln() / exponent).exp();
    }
    if !length.is_finite() {
        return input_error("adaptive geometry distances exceed the finite f64 range");
    }
    Ok(length)
}
