//! Expected hypervolume improvement for independent Gaussian predictions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::TAU;

use crate::bayesian::{normal_improvement, normal_tail, standard_normal_cdf};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::Rng;

/// Choose binary units independently per trial and objective. A distant trial
/// must not erase a small deviation in any other row.
struct Trial {
    mean: Array1<f64>,
    deviation: Array1<f64>,
    reference: Array1<f64>,
    powers: Vec<i32>,
    volume_power: i32,
}

impl Trial {
    fn new(
        mean: ArrayView1<'_, f64>,
        deviation: ArrayView1<'_, f64>,
        reference: &Array1<f64>,
        bounds: &Array1<f64>,
    ) -> Result<Self> {
        let powers: Vec<_> = (0..mean.len())
            .map(|j| libm::frexp(bounds[j].max(mean[j].abs()).max(deviation[j])).1)
            .collect();
        let scale = |row: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            let mut scaled = row.to_owned();
            for (value, &power) in scaled.iter_mut().zip(&powers) {
                *value = rescale(*value, power)?;
            }
            Ok(scaled)
        };
        Ok(Self {
            mean: scale(mean)?,
            deviation: scale(deviation)?,
            reference: scale(reference.view())?,
            volume_power: powers.iter().sum(),
            powers,
        })
    }
}

fn rescale(value: f64, power: i32) -> Result<f64> {
    let scaled = libm::ldexp(value, -power);
    // Even an exact shift to a subnormal can erase the next product
    // with a normal density or a posterior draw.
    if scaled.is_subnormal() || libm::ldexp(scaled, power) != value {
        return Err(DesignOptError::Numerical(
            "Objective scaling lost precision.".into(),
        ));
    }
    Ok(scaled)
}

/// Integrate the uncovered part of the reference box for each predictive distribution.
pub(super) fn expected_gain(
    means: &Array2<f64>,
    deviations: &Array2<f64>,
    front: &Array2<f64>,
    reference: &Array1<f64>,
    samples: Option<usize>,
    rng: &mut impl Rng,
) -> Result<Array1<f64>> {
    let mut inside: Vec<_> = (0..front.nrows())
        .filter(|&i| {
            front
                .row(i)
                .iter()
                .zip(reference)
                .all(|(value, limit)| value < limit)
        })
        .collect();
    if samples.is_none() {
        inside.sort_by(|&a, &b| front[[a, 0]].total_cmp(&front[[b, 0]]));
    }
    let inside = front.select(Axis(0), &inside);
    let mut bounds = reference.mapv(f64::abs);
    for row in inside.rows() {
        for (limit, value) in bounds.iter_mut().zip(row) {
            *limit = limit.max(value.abs());
        }
    }
    let trials = (0..means.nrows())
        .map(|i| Trial::new(means.row(i), deviations.row(i), reference, &bounds))
        .collect::<Result<Vec<_>>>()?;
    let scores = if let Some(count) = samples {
        sampled_gain(&trials, &inside, count, rng)?
    } else {
        let mut positive = false;
        let mut scores = Array1::zeros(trials.len());
        for (score, trial) in scores.iter_mut().zip(trials) {
            let log_area = planar_log_area(&trial, &inside)?;
            positive |= log_area.is_finite();
            *score = (log_area / std::f64::consts::LN_2 + f64::from(trial.volume_power)).exp2();
        }
        if positive && scores.iter().all(|&score| score == 0.0) {
            return Err(DesignOptError::Numerical(
                "All positive expected areas underflowed.".into(),
            ));
        }
        scores
    };
    if scores.iter().any(|score| !score.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Expected volume exceeds the supported range.".into(),
        ));
    }
    Ok(scores)
}

fn log_length(gain: f64, deviation: f64) -> f64 {
    if deviation > 0.0 && gain < -6.0 * deviation {
        deviation.ln() + normal_tail(-gain / deviation).1
    } else {
        normal_improvement(gain, deviation).ln()
    }
}

/// The average inclusion probability over a narrow strip is its midpoint
/// probability up to second order. This avoids subtracting nearly equal integrals.
fn log_inclusion(gain: f64, deviation: f64) -> f64 {
    if deviation == 0.0 {
        return if gain > 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    let z = gain / deviation;
    if z < -6.0 {
        normal_tail(-z).0
    } else {
        standard_normal_cdf(z).ln()
    }
}

fn planar_log_area(trial: &Trial, front: &Array2<f64>) -> Result<f64> {
    let mut ceiling = trial.reference[1];
    let mut left = f64::NEG_INFINITY;
    let mut previous = f64::NEG_INFINITY;
    let mut area = f64::NEG_INFINITY;
    // The first strip extends to minus infinity. Each front row sets the
    // right edge of one strip and the ceiling of the next.
    for i in 0..=front.nrows() {
        let right = if i == front.nrows() {
            trial.reference[0]
        } else {
            rescale(front[[i, 0]], trial.powers[0])?
        };
        let gain = right - trial.mean[0];
        let length = log_length(gain, trial.deviation[0]);
        if right > left && length.is_finite() {
            let delta = length - previous;
            let width = if delta < 1e-7 {
                let span = right - left;
                span.ln() + log_inclusion(gain - 0.5 * span, trial.deviation[0])
            } else {
                length + (-(-delta).exp_m1()).ln()
            };
            let height = log_length(ceiling - trial.mean[1], trial.deviation[1]);
            let strip = width + height;
            // Keep the area in log units until both sides and their units contribute.
            if strip.is_finite() {
                area = area.max(strip) + (-(area - strip).abs()).exp().ln_1p();
            }
        }
        previous = length;
        left = right;
        if i < front.nrows() {
            ceiling = rescale(front[[i, 1]], trial.powers[1])?;
        }
    }
    Ok(area)
}

/// A running sum in binary units avoids rounding each tiny volume to zero
/// or overflowing a partial product whose remaining factors are small.
#[derive(Clone, Copy, Default)]
struct VolumeSum {
    total: f64,
    power: i32,
}

impl VolumeSum {
    fn add_box(&mut self, widths: &[f64]) {
        let mut fraction = 1.0;
        let mut power = 0;
        for &width in widths {
            let (factor, exponent) = libm::frexp(width);
            let (mantissa, shift) = libm::frexp(fraction * factor);
            fraction = mantissa;
            power += exponent + shift;
        }
        if self.total == 0.0 || power > self.power {
            self.total = libm::ldexp(self.total, self.power - power);
            self.power = power;
        }
        self.total += libm::ldexp(fraction, power - self.power);
    }
}

fn sampled_gain(
    trials: &[Trial],
    front: &Array2<f64>,
    count: usize,
    rng: &mut impl Rng,
) -> Result<Array1<f64>> {
    let width = front.ncols();
    let mut sums = vec![VolumeSum::default(); trials.len()];
    let mut widths = vec![0.0; width];
    let mut distances = vec![0.0; width];
    let mut reach = Array2::zeros(front.dim());
    for start in (0..count).step_by(128) {
        // Each trial sees the same posterior draws and uniform probes.
        let draws = Array2::from_shape_fn(((count - start).min(128), width), |_| {
            let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
            (
                radius * (TAU * rng.random::<f64>()).cos(),
                rng.random::<f64>(),
            )
        });
        for (trial, sum) in trials.iter().zip(&mut sums) {
            for ((i, j), limit) in reach.indexed_iter_mut() {
                *limit = trial.reference[j] - rescale(front[[i, j]], trial.powers[j])?;
            }
            'draw: for row in draws.rows() {
                for (j, &(normal, uniform)) in row.iter().enumerate() {
                    // Draw distances from the reference. Adding noise to a large
                    // translated mean could erase a small deviation.
                    widths[j] = (trial.reference[j] - trial.mean[j]) - trial.deviation[j] * normal;
                    if widths[j] <= 0.0 {
                        continue 'draw;
                    }
                    distances[j] = widths[j] * uniform;
                }
                if !reach.rows().into_iter().any(|limits| {
                    distances
                        .iter()
                        .zip(limits)
                        .all(|(probe, edge)| probe <= edge)
                }) {
                    sum.add_box(&widths);
                }
            }
        }
    }
    let scores =
        Array1::from_iter(trials.iter().zip(&sums).map(|(trial, sum)| {
            libm::ldexp(sum.total / count as f64, sum.power + trial.volume_power)
        }));
    if scores.iter().all(|&score| score == 0.0) && sums.iter().any(|sum| sum.total > 0.0) {
        return Err(DesignOptError::Numerical(
            "All positive sampled gains underflowed.".into(),
        ));
    }
    Ok(scores)
}
