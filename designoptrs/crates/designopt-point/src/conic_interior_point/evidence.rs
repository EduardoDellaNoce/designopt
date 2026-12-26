//! Candidate screening and recovery in caller units.
//!
//! The embedding gives numerical estimates. Only the independent rational
//! witness check can certify an optimum, even after a regularized step.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::scaling::{blocks, eigen, margin, pack, radius, unpack};
use super::{Cone, Matrix, Model, Scales, Variables, Vector, certificate};

/// Correct small primal errors using supporting planes of near-active cone faces.
///
/// A supporting plane is a linear inequality valid throughout the cone. The
/// least-squares correction targets a small interior margin on each tight
/// plane. Curvature can still block the step. The caller checks the resulting
/// point independently, including membership in the original cones.
pub(super) fn repair_point(model: &Model<'_>, point: &Vector) -> Option<Vector> {
    let slack = &model.h - &model.g * point;
    let mut rows: Vec<Vector> = model.a.row_iter().map(|row| row.transpose()).collect();
    let mut targets = (&model.b - &model.a * point).as_slice().to_vec();
    let margin = 64.0 * f64::EPSILON;
    for (cone, start, size) in blocks(model.cones) {
        let s = slack.rows(start, size).into_owned();
        let g = model.g.rows(start, size);
        match cone {
            Cone::Nonnegative(_) => {
                for (i, &value) in s.iter().enumerate() {
                    if value < margin {
                        rows.push(g.row(i).transpose());
                        targets.push(value - margin);
                    }
                }
            }
            Cone::SecondOrder(_) => {
                let r = radius(&s);
                if s[0] - r < margin {
                    let mut normal = if r > 0.0 {
                        -&s / r
                    } else {
                        Vector::zeros(size)
                    };
                    normal[0] = 1.0;
                    rows.push(g.transpose() * normal);
                    targets.push(s[0] - r - margin);
                }
            }
            Cone::PositiveSemidefinite(block) => {
                let (values, vectors) = eigen(unpack(block, &s)?)?;
                for (&value, v) in values.iter().zip(vectors.column_iter()) {
                    if value < margin {
                        // Each unit vector v requires vᵀ S v >= 0.
                        rows.push(g.transpose() * pack(block, &(v * v.transpose()))?);
                        targets.push(value - margin);
                    }
                }
            }
        }
    }
    if rows.is_empty() {
        return Some(point.clone());
    }
    let matrix = Matrix::from_columns(&rows).transpose();
    if !matrix.iter().chain(targets.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let dimension = matrix.nrows().max(matrix.ncols());
    let svd = matrix.try_svd(true, true, f64::EPSILON, 100 * dimension)?;
    let threshold = dimension as f64 * f64::EPSILON * svd.singular_values.amax();
    let change = svd.solve(&Vector::from_vec(targets), threshold).ok()?;
    Some(point + change)
}

/// Largest violation across all cone blocks, in the supplied units.
fn violation(cones: &[Cone], values: &Vector) -> Option<f64> {
    let mut violation = 0.0_f64;
    for (cone, start, size) in blocks(cones) {
        violation = violation.max(-margin(cone, &values.rows(start, size).into_owned())?);
    }
    Some(violation)
}

#[derive(Clone)]
pub(super) struct Candidate {
    pub point: Vector,
    pub objective: f64,
    pub y: Vector,
    pub z: Vector,
    pub slack: Vector,
    pub primal: f64,
    pub dual: f64,
    pub feasible: bool,
    pub lower: Option<f64>,
    pub gap: Option<f64>,
    near_optimum: bool,
}

impl Candidate {
    pub fn initial(model: &Model<'_>, scales: &Scales, tolerance: f64) -> Self {
        let point = Vector::zeros(model.c.len());
        let y = Vector::zeros(model.b.len());
        let z = Vector::zeros(model.h.len());
        Self::check(
            model,
            scales,
            point.clone(),
            y.clone(),
            z.clone(),
            tolerance,
        )
        .unwrap_or_else(|| Self {
            point,
            objective: 0.0,
            y,
            z,
            slack: model.h.clone(),
            primal: f64::INFINITY,
            dual: model.c.amax(),
            feasible: false,
            lower: None,
            gap: None,
            near_optimum: false,
        })
    }

    /// Check the original coefficients, including complementarity of the actual slack.
    fn check(
        model: &Model<'_>,
        scales: &Scales,
        point: Vector,
        y: Vector,
        z: Vector,
        tolerance: f64,
    ) -> Option<Self> {
        let objective = model.c.dot(&point);
        let slack = &model.h - &model.g * &point;
        let error = (&model.a * &point - &model.b).abs();
        let primal = error.amax().max(violation(model.cones, &slack)?);
        let feasible = error
            .iter()
            .zip(scales.equality.iter())
            .all(|(&e, &scale)| e <= tolerance * scale)
            && violation(model.cones, &slack.component_div(&scales.cone))? <= tolerance;
        let balance = (&model.c + model.a.transpose() * &y + model.g.transpose() * &z).abs();
        // An uncancelled term on a free coordinate can hide a descent direction.
        let terms = model.c.abs()
            + model.a.abs().transpose() * y.abs()
            + model.g.abs().transpose() * z.abs();
        let dual = balance.amax();
        let lower = -(model.b.dot(&y) + model.h.dot(&z));
        let gap = objective - lower;
        let complementarity = slack.dot(&z);
        if ![objective, primal, dual, lower, gap, complementarity]
            .iter()
            .chain(point.iter())
            .chain(y.iter())
            .chain(z.iter())
            .chain(terms.iter())
            .chain(error.iter())
            .chain(balance.iter())
            .all(|v| v.is_finite())
        {
            return None;
        }
        let limit = tolerance * scales.cost.max(objective.abs());
        let near_optimum = feasible
            && violation(model.cones, &z)? == 0.0
            && balance
                .iter()
                .zip(terms.iter())
                .all(|(&v, &size)| v <= tolerance * size)
            && dual <= tolerance * scales.cost
            && gap.abs() <= limit
            && complementarity.abs() <= limit;
        Some(Self {
            point,
            objective,
            y,
            z,
            slack,
            primal,
            dual,
            feasible,
            lower: None,
            gap: None,
            near_optimum,
        })
    }

    pub fn recover(
        model: &Model<'_>,
        normalized: &Model<'_>,
        scales: &Scales,
        state: &Variables,
        tolerance: f64,
    ) -> Option<Self> {
        let mut candidate = Self::check(
            model,
            scales,
            &state.x / state.tau,
            (&state.y / state.tau * scales.cost).component_div(&scales.equality),
            (&state.z / state.tau * scales.cost).component_div(&scales.cone),
            tolerance,
        )?;
        if state.kappa > tolerance * state.tau {
            return Some(candidate);
        }
        if !candidate.near_optimum {
            // Inactive constraints retain positive multipliers along the interior path.
            // Test a second candidate without them.
            let zero_cost = model.c.amax() == 0.0;
            let trim = |value: f64, scaled: f64| {
                if zero_cost || scaled.abs() <= tolerance * state.tau {
                    0.0
                } else {
                    value
                }
            };
            let trimmed = Self::check(
                model,
                scales,
                candidate.point.clone(),
                candidate.y.zip_map(&state.y, trim),
                candidate.z.zip_map(&state.z, trim),
                tolerance,
            )?;
            if trimmed.near_optimum {
                candidate = trimmed;
            }
        }
        if candidate.near_optimum
            && let Some(bounds) = certificate::verify(
                model,
                normalized,
                &candidate.point,
                &candidate.y,
                &candidate.z,
            )
            && bounds.gap <= tolerance * scales.cost.max(bounds.upper.abs())
        {
            let mut rounded =
                Self::check(model, scales, bounds.point, bounds.y, bounds.z, tolerance)?;
            if rounded.feasible && rounded.dual <= tolerance * scales.cost {
                rounded.objective = bounds.upper;
                rounded.lower = Some(bounds.lower);
                rounded.gap = Some(bounds.gap);
                return Some(rounded);
            }
        }
        Some(candidate)
    }
}
