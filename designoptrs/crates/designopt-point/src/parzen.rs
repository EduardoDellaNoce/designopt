//! Bounded Gaussian mixtures for the tree-structured Parzen estimator.
//!
//! Each observation contributes a product of Gaussian kernels. One broad
//! kernel at the box center gives every region some probability. All components
//! have equal weight. Each coordinate uses the larger gap to a neighboring
//! center as its bandwidth. Ties share the same gaps. A lower limit on
//! bandwidth prevents isolated spikes as the sample grows.
//!
//! The joint mixture selects one component for the entire design. This keeps
//! associations between coordinates. The independent mixture selects a
//! component for each coordinate, so it can combine unrelated observations.
//!
//! Each kernel is conditioned on its bounds. For integers these bounds extend
//! half a unit past the end integers. Rounding then gives each integer the
//! probability in its unit bin. A fixed coordinate has unit probability at
//! its only value.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2};
use rand::Rng;

use crate::bayesian::standard_normal_cdf;

fn log_density(z: f64) -> f64 {
    -0.5 * (std::f64::consts::TAU.ln() + z * z)
}

fn log_cdf(z: f64) -> f64 {
    if z >= -35.0 {
        return standard_normal_cdf(z).ln();
    }
    // The Gaussian tail eventually underflows. Repeated integration by parts
    // gives Phi(-x) / density(x) = (1 - 1/x² + 3/x⁴ - ...)/x for large x.
    // At x >= 35 the next omitted term is smaller than machine precision.
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=7 {
        term *= -f64::from(2 * k - 1) / (z * z);
        sum += term;
    }
    log_density(z) - (-z).ln() + sum.ln()
}

/// Invert the smaller tail in log space to keep Newton steps finite near the endpoints.
fn normal_quantile(probability: f64) -> f64 {
    let tail = probability.min(1.0 - probability);
    let target = tail.ln();
    // Phi(-x) <= exp(-x² / 2) / 2 for x >= 0 gives an upper starting value.
    let mut x = (-2.0 * (2.0 * tail).ln()).sqrt();
    for _ in 0..8 {
        let log_tail = log_cdf(-x);
        let step = (log_tail - target) * (log_tail - log_density(x)).exp();
        x += step;
        if step.abs() <= f64::EPSILON * x.max(1.0) {
            break;
        }
    }
    if probability < 0.5 { -x } else { x }
}

fn log_bin_mass(distance: f64, step: f64) -> f64 {
    // When the endpoints nearly coincide, the midpoint rule avoids
    // cancellation with a relative error of order step² at fixed distance.
    if step < 1e-7 {
        return step.ln() + log_density(distance);
    }
    // Reflect to avoid subtracting probabilities close to one. Subtract
    // in log space because tiny tails can dominate a high-dimensional mixture.
    let center = -distance.abs();
    let high = log_cdf(center + 0.5 * step);
    let low = log_cdf(center - 0.5 * step);
    high + (-(low - high).exp_m1()).ln()
}

fn log_mean_exp(scores: &[f64]) -> f64 {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum = scores.iter().map(|x| (x - largest).exp()).sum::<f64>();
    largest + sum.ln() - (scores.len() as f64).ln()
}

#[derive(Clone, Copy)]
struct Coordinate {
    lower: f64,
    upper: f64,
    integer: bool,
    width: f64,
}

pub(crate) struct ParzenBounds(Vec<Coordinate>);

/// Find admissible limits and widths including the integer end bins.
/// Reject empty intervals, nonfinite widths and integers without exact half-unit edges.
pub(crate) fn validate_parzen_bounds(
    bounds: &DesignBox,
    integer_variables: &[usize],
) -> Result<ParzenBounds> {
    let mut integer = vec![false; bounds.dimension()];
    for &column in integer_variables {
        if column >= integer.len() || integer[column] {
            return Err(DesignOptError::InvalidInput(
                "integer_variables must contain distinct in-range zero-based indices".into(),
            ));
        }
        integer[column] = true;
    }
    let mut coordinates = Vec::with_capacity(bounds.dimension());
    for (column, integer) in integer.into_iter().enumerate() {
        let mut lower = bounds.lower()[column];
        let mut upper = bounds.upper()[column];
        if integer {
            lower = lower.ceil();
            upper = upper.floor();
            if lower.abs().max(upper.abs()) >= 2.0_f64.powi(52) {
                return Err(DesignOptError::InvalidInput(
                    "Integer bin edges require integer magnitudes below 2**52.".into(),
                ));
            }
        }
        let width = upper - lower + if integer { 1.0 } else { 0.0 };
        if upper < lower || !width.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "Parzen kernels require nonempty bounds with finite widths.".into(),
            ));
        }
        coordinates.push(Coordinate {
            lower,
            upper,
            integer,
            width,
        });
    }
    Ok(ParzenBounds(coordinates))
}

struct Kernel {
    center: f64,
    /// Standard deviation as a fraction of the full coordinate width.
    bandwidth: f64,
    lower_probability: f64,
    mass: f64,
    /// Log of the truncation mass and, for continuous coordinates, the scale.
    log_normalizer: f64,
}

pub(crate) struct Parzen {
    columns: Vec<(Coordinate, Vec<Kernel>)>,
    components: usize,
    multivariate: bool,
}

/// Fit adaptive kernels at admissible designs. An empty sample gives the broad prior alone.
pub(crate) fn fit_parzen(
    points: ArrayView2<'_, f64>,
    bounds: &ParzenBounds,
    multivariate: bool,
) -> Parzen {
    let components = points.nrows() + 1;
    let minimum = 1.0 / (components + 1).min(100) as f64;
    let mut columns = Vec::with_capacity(bounds.0.len());
    for (column, &axis) in bounds.0.iter().enumerate() {
        let mut kernels = Vec::with_capacity(components);
        if axis.lower != axis.upper {
            let mut centers = points.column(column).to_vec();
            centers.push(axis.lower + (axis.upper - axis.lower) / 2.0);
            let mut unique = centers.clone();
            unique.sort_by(f64::total_cmp);
            unique.dedup();
            let gaps: Vec<_> = unique
                .windows(2)
                .map(|p| (p[1] - p[0]) / axis.width)
                .collect();
            for (i, center) in centers.into_iter().enumerate() {
                let bandwidth = if i == points.nrows() {
                    1.0
                } else {
                    let rank = unique.partition_point(|&x| x < center);
                    let left = if rank > 0 { gaps[rank - 1] } else { 0.0 };
                    let right = gaps.get(rank).copied().unwrap_or(0.0);
                    minimum.max(left).max(right)
                };
                // Normalize separately so a boundary kernel retains its full weight.
                let half = if axis.integer { 0.5 } else { 0.0 };
                let left = (axis.lower - center - half) / axis.width;
                let right = (axis.upper - center + half) / axis.width;
                let lower_probability = standard_normal_cdf(left / bandwidth);
                let mass = standard_normal_cdf(right / bandwidth) - lower_probability;
                let mut log_normalizer = mass.ln();
                if !axis.integer {
                    // The product can underflow on a very narrow interval.
                    log_normalizer += axis.width.ln() + bandwidth.ln();
                }
                kernels.push(Kernel {
                    center,
                    bandwidth,
                    lower_probability,
                    mass,
                    log_normalizer,
                });
            }
        }
        columns.push((axis, kernels));
    }
    Parzen {
        columns,
        components,
        multivariate,
    }
}

impl Parzen {
    /// Draw designs by inverting Gaussian probabilities within each selected kernel.
    pub(crate) fn sample(&self, count: usize, rng: &mut impl Rng) -> Array2<f64> {
        let mut points = Array2::zeros((count, self.columns.len()));
        for mut row in points.rows_mut() {
            let joint = self
                .multivariate
                .then(|| rng.random_range(0..self.components));
            for (j, (axis, kernels)) in self.columns.iter().enumerate() {
                if axis.lower == axis.upper {
                    row[j] = axis.lower;
                    continue;
                }
                let index = joint.unwrap_or_else(|| rng.random_range(0..self.components));
                let kernel = &kernels[index];
                let probability = kernel.lower_probability + rng.random::<f64>() * kernel.mass;
                // Rounding to an endpoint would give an infinite quantile.
                let z = normal_quantile(probability.clamp(f64::MIN_POSITIVE, 1.0_f64.next_down()));
                let shift = kernel.bandwidth * z * axis.width;
                let center = kernel.center;
                let point = if axis.integer {
                    // Adding the large integer part first can create half-integer ties.
                    center.trunc() + (center.fract() + shift).round_ties_even()
                } else {
                    center + shift
                };
                row[j] = point.clamp(axis.lower, axis.upper);
            }
        }
        points
    }

    /// Return log densities with integer masses, or -inf outside the admissible domain.
    pub(crate) fn log_probability(&self, points: ArrayView2<'_, f64>) -> Array1<f64> {
        let mut scores = vec![0.0; self.components];
        let mut results = Array1::from_elem(points.nrows(), f64::NEG_INFINITY);
        'query: for (i, point) in points.outer_iter().enumerate() {
            scores.fill(0.0);
            let mut independent = 0.0;
            for (&x, (axis, kernels)) in point.iter().zip(&self.columns) {
                if !(axis.lower..=axis.upper).contains(&x) || (axis.integer && x.fract() != 0.0) {
                    continue 'query;
                }
                if axis.lower == axis.upper {
                    continue;
                }
                for (score, kernel) in scores.iter_mut().zip(kernels) {
                    let distance = (x - kernel.center) / axis.width / kernel.bandwidth;
                    let log_kernel = if axis.integer {
                        log_bin_mass(distance, 1.0 / axis.width / kernel.bandwidth)
                    } else {
                        log_density(distance)
                    };
                    *score += log_kernel - kernel.log_normalizer;
                }
                if !self.multivariate {
                    independent += log_mean_exp(&scores);
                    scores.fill(0.0);
                }
            }
            results[i] = if self.multivariate {
                log_mean_exp(&scores)
            } else {
                independent
            };
        }
        results
    }
}

#[cfg(test)]
#[path = "../tests/unit/parzen.rs"]
mod tests;
