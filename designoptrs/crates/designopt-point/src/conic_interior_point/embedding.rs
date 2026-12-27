//! Newton equations and a common fraction-to-boundary step on all cone blocks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::scaling::{Scaling, blocks, identity, margin};
use super::{Array2, Model, Vector, array, bunch_kaufman, vector};

/// Embedding state. A Newton direction stores slack and multiplier steps in scaled units.
pub(super) struct Variables {
    pub x: Vector,
    pub y: Vector,
    pub z: Vector,
    pub slack: Vector,
    pub tau: f64,
    pub kappa: f64,
}

impl Variables {
    pub fn initial(model: &Model<'_>) -> Self {
        let slack = identity(model.cones);
        Self {
            x: Vector::zeros(model.c.len()),
            y: Vector::zeros(model.b.len()),
            z: slack.clone(),
            slack,
            tau: 1.0,
            kappa: 1.0,
        }
    }

    pub fn mean_product(&self, degree: f64) -> f64 {
        (self.slack.dot(&self.z) + self.tau * self.kappa) / degree
    }
}

/// Reuse the scaled symmetric system for the predictor and corrector.
pub(super) fn predict_correct(
    model: &Model<'_>,
    state: &Variables,
    degree: f64,
    fraction: f64,
) -> Option<(Variables, f64, f64)> {
    let Variables {
        x,
        y,
        z,
        slack,
        tau,
        kappa,
    } = state;
    let (tau, kappa) = (*tau, *kappa);
    let (n, m, k) = (x.len(), y.len(), z.len());
    let dim = n + m + k;
    let mu = state.mean_product(degree);
    let scaling = Scaling::new(model.cones, slack, z)?;
    let w = &scaling.center;
    let inverse_t = scaling.dual.transpose();
    let cone_rows = &inverse_t * &model.g;
    let cone_rhs = &inverse_t * &model.h;
    let dual = &model.c * tau + model.a.transpose() * y + model.g.transpose() * z;
    let equalities = &model.a * x - &model.b * tau;
    let primal = &inverse_t * (&model.g * x + slack - &model.h * tau);
    let gap = model.c.dot(x) + model.b.dot(y) + model.h.dot(z) + kappa;

    // Eliminating the scaled slack gives a negative identity only on cone rows.
    let mut system = Array2::zeros((dim, dim));
    for i in 0..m + k {
        for j in 0..n {
            let value = if i < m {
                model.a[(i, j)]
            } else {
                cone_rows[(i - m, j)]
            };
            system[(n + i, j)] = value;
            system[(j, n + i)] = value;
        }
        if i >= m {
            system[(n + i, n + i)] = -1.0;
        }
    }
    let mut factors = bunch_kaufman(system.view()).ok()?;
    let mut shift = 0.0;
    if factors.inertia() != (n, m + k, 0) {
        // Dependent equalities or unconstrained directions can make the system singular.
        shift = f64::EPSILON.sqrt();
        for i in 0..dim {
            system[(i, i)] += if i < n { shift } else { -shift };
        }
        factors = bunch_kaufman(system.view()).ok()?;
    }
    let gap_gradient = Vector::from_iterator(
        dim,
        model
            .c
            .iter()
            .chain(model.b.iter())
            .chain(cone_rhs.iter())
            .copied(),
    );
    let mut coupling = gap_gradient.clone();
    coupling.rows_mut(0, n).copy_from(&(-&model.c));
    let response = vector(&factors.solve(array(&coupling).view()).ok()?);
    // Substituting the response equations cancels the cross terms.
    // Summing squares avoids losing the small negative denominator to roundoff.
    let denominator =
        -(response.rows(n + m, k).norm_squared() + shift * response.norm_squared() + kappa / tau);
    if !denominator.is_finite() || denominator >= 0.0 {
        return None;
    }

    let direction = |sigma: f64, predictor: Option<&Variables>| -> Option<Variables> {
        let mut product = sigma * mu - tau * kappa;
        let total = if let Some(affine) = predictor {
            product -= affine.tau * affine.kappa;
            scaling.corrected_sum(model.cones, sigma * mu, &affine.slack, &affine.z)?
        } else {
            -w
        };
        let residual = sigma - 1.0;
        let mut right = residual
            * Vector::from_iterator(
                dim,
                dual.iter()
                    .chain(equalities.iter())
                    .chain(primal.iter())
                    .copied(),
            );
        for i in 0..k {
            right[n + m + i] -= total[i];
        }
        let base = vector(&factors.solve(array(&right).view()).ok()?);
        let dtau = (residual * gap - product / tau - gap_gradient.dot(&base)) / denominator;
        let step = base + &response * dtau;
        let dz = step.rows(n + m, k).into_owned();
        let dkappa = (product - kappa * dtau) / tau;
        if !dtau.is_finite() || !dkappa.is_finite() || !step.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Variables {
            x: step.rows(0, n).into_owned(),
            y: step.rows(n, m).into_owned(),
            slack: total - &dz,
            z: dz,
            tau: dtau,
            kappa: dkappa,
        })
    };

    let length = |step: &Variables, safety: f64| -> Option<f64> {
        let slope = (step.tau / tau)
            .min(step.kappa / kappa)
            .min(scaling.limiting_slope(model.cones, &step.slack)?)
            .min(scaling.limiting_slope(model.cones, &step.z)?);
        Some(if slope < -safety {
            -safety / slope
        } else {
            1.0
        })
    };

    let affine = direction(0.0, None)?;
    let alpha = length(&affine, 1.0)?;
    let predicted = (w + alpha * &affine.slack).dot(&(w + alpha * &affine.z))
        + (tau + alpha * affine.tau) * (kappa + alpha * affine.kappa);
    let sigma = (predicted / (degree * mu)).clamp(0.0, 1.0).powi(3);
    let combined = direction(sigma, Some(&affine))?;
    let alpha = length(&combined, fraction)?;
    let updated = Variables {
        x: x + alpha * combined.x,
        y: y + alpha * combined.y,
        z: z + alpha * (&scaling.dual * combined.z),
        slack: slack + alpha * (&scaling.slack * combined.slack),
        tau: tau + alpha * combined.tau,
        kappa: kappa + alpha * combined.kappa,
    };
    if updated.tau <= 0.0
        || updated.kappa <= 0.0
        || alpha <= 0.0
        || !updated.mean_product(degree).is_finite()
    {
        return None;
    }
    for (cone, start, size) in blocks(model.cones) {
        for values in [&updated.slack, &updated.z] {
            if margin(cone, &values.rows(start, size).into_owned())? <= 0.0 {
                return None;
            }
        }
    }
    Some((updated, sigma, alpha))
}
