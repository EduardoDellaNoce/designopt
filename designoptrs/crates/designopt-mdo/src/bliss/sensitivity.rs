//! Post-optimality analysis of a constrained local minimum.
//!
//! Differentiate the Karush–Kuhn–Tucker (KKT) equations with the same
//! constraints active throughout a neighborhood. This requires independent
//! active gradients, strict complementarity and positive curvature along
//! the free directions. Finite differences can fail near a switch of active
//! constraints. Callbacks must be smooth over the probe region.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::coordination::Values;

/// Derivatives of a regular local solution with respect to the parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimalSensitivity {
    /// Design components by parameter components.
    pub dx_dp: Array2<f64>,
    /// Derivative of the minimized objective.
    pub df_dp: Array1<f64>,
    /// Active residual labels, ordered as equalities, inequalities, lower and upper limits.
    pub active: Vec<String>,
    /// Lagrange multipliers in active order. Inequality residuals must be nonpositive.
    pub multipliers: Array1<f64>,
    /// Two-norm condition number of the bordered system.
    pub condition_number: f64,
    /// Number of callback evaluations, including the original point.
    pub evaluations: usize,
}

fn numerical(message: &str) -> DesignOptError {
    DesignOptError::Numerical(message.into())
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

fn resolved(singular: &DVector<f64>) -> Result<f64> {
    let smallest = singular.min();
    let largest = singular.max();
    if !singular.iter().all(|v| v.is_finite()) || smallest <= f64::EPSILON.sqrt() * largest.max(1.)
    {
        return Err(numerical(
            "Unresolved sensitivity system. Check the scales.",
        ));
    }
    Ok(largest / smallest)
}

// Offsets and weights for the first and second derivative at the base point.
struct Stencil(Vec<(f64, f64, f64)>);

fn stencil(z: f64, lo: f64, hi: f64, step: f64) -> Result<Stencil> {
    if !z.is_finite() || !(lo..=hi).contains(&z) || lo >= hi {
        return Err(invalid(
            "Expected a finite coordinate in bounds of positive width.",
        ));
    }
    let scale = z.abs().max(1.);
    let mut h = step * scale;
    let weights = if z - h >= lo && z + h <= hi {
        vec![(-1., -0.5, 1.), (0., 0., -2.), (1., 0.5, 1.)]
    } else {
        h = if hi - z >= z - lo {
            h.min((hi - z) / 4.)
        } else {
            -h.min((z - lo) / 4.)
        };
        vec![(0., -1.5, 2.), (1., 2., -5.), (2., -0.5, 4.), (3., 0., -1.)]
    };
    if h.abs() <= f64::EPSILON * scale || !(h * h).is_finite() {
        return Err(numerical("Unresolved finite difference step."));
    }
    let mut probes = Vec::new();
    for (offset, first, second) in weights {
        let v = z + offset * h;
        if !v.is_finite() || !(lo..=hi).contains(&v) {
            return Err(numerical("Invalid finite difference probe."));
        }
        probes.push((offset * h, first / h, second / (h * h)));
    }
    Ok(Stencil(probes))
}

/// Differentiate a constrained local optimum under a fixed active set.
///
/// Supply nonempty, finite design and parameter vectors. The callback returns
/// a finite cost and finite residuals, even at infeasible probes. A feasible
/// design has nonpositive inequalities and zero equalities. Each design
/// bound has one entry per coordinate. Intervals have positive width and can
/// be unbounded. Parameter probes are two-sided. The positive finite tolerance
/// tests activity, feasibility, stationarity and strict complementarity.
/// The positive finite relative step scales each probe by max(1, |coordinate|).
///
/// # Errors
/// Returns an error for invalid inputs or probes, failed callbacks, or an
/// unresolved active set, stationarity test, curvature or bordered solve.
pub fn optimal_sensitivity(
    mut evaluate: impl FnMut(&Array1<f64>, &Array1<f64>) -> Result<Values>,
    optimum: &Array1<f64>,
    parameters: &Array1<f64>,
    bounds: (&Array1<f64>, &Array1<f64>),
    tolerance: f64,
    step: f64,
) -> Result<OptimalSensitivity> {
    let (n, m) = (optimum.len(), parameters.len());
    let (lo, hi) = bounds;
    if n == 0
        || m == 0
        || lo.len() != n
        || hi.len() != n
        || ![step, tolerance].iter().all(|v| v.is_finite() && *v > 0.)
    {
        return Err(invalid(
            "Invalid sensitivity dimensions, relative step or tolerance.",
        ));
    }
    let z: Vec<_> = optimum.iter().chain(parameters).copied().collect();
    let stencils: Vec<_> = z
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if i < n {
                stencil(v, lo[i], hi[i], step)
            } else {
                stencil(v, f64::NEG_INFINITY, f64::INFINITY, step)
            }
        })
        .collect::<Result<_>>()?;

    let initial = evaluate(optimum, parameters)?;
    if initial.violation() > tolerance {
        return Err(numerical("The supplied optimum is infeasible."));
    }
    let ng = initial.inequalities.len();
    let nh = initial.equalities.len();
    let active_g: Vec<_> = (0..ng)
        .filter(|&j| initial.inequalities[j] >= -tolerance)
        .collect();
    let lower: Vec<_> = (0..n)
        .filter(|&j| optimum[j] - lo[j] <= tolerance)
        .collect();
    let upper: Vec<_> = (0..n)
        .filter(|&j| hi[j] - optimum[j] <= tolerance)
        .collect();
    let active: Vec<_> = (0..nh)
        .map(|i| format!("equality[{i}]"))
        .chain(active_g.iter().map(|i| format!("inequality[{i}]")))
        .chain(lower.iter().map(|i| format!("lower[{i}]")))
        .chain(upper.iter().map(|i| format!("upper[{i}]")))
        .collect();
    let k = active.len();
    if k > n {
        return Err(numerical(
            "Too many active constraints for independent gradients.",
        ));
    }
    let pack = |x: &Array1<f64>, value: Values| -> Result<DVector<f64>> {
        if value.inequalities.len() != ng
            || value.equalities.len() != nh
            || !value.cost.is_finite()
            || !value
                .inequalities
                .iter()
                .chain(&value.equalities)
                .all(|a| a.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "Invalid local sensitivity response.".into(),
            ));
        }
        Ok(DVector::from_iterator(
            k + 1,
            std::iter::once(value.cost)
                .chain(value.equalities.iter().copied())
                .chain(active_g.iter().map(|&i| value.inequalities[i]))
                .chain(lower.iter().map(|&i| lo[i] - x[i]))
                .chain(upper.iter().map(|&i| x[i] - hi[i])),
        ))
    };
    let base = pack(optimum, initial)?;
    let key = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut probes = BTreeMap::from([(key(&z), DVector::zeros(k + 1))]);
    let mut difference = |i: usize, di: f64, j: usize, dj: f64| -> Result<DVector<f64>> {
        let mut v = z.clone();
        v[i] += di;
        v[j] += dj;
        let bits = key(&v);
        if let Some(value) = probes.get(&bits) {
            return Ok(value.clone());
        }
        let x = Array1::from_vec(v[..n].to_vec());
        let delta = pack(&x, evaluate(&x, &Array1::from_vec(v[n..].to_vec()))?)? - &base;
        probes.insert(bits, delta.clone());
        Ok(delta)
    };

    let mut jac = DMatrix::zeros(k + 1, n + m);
    for (i, s) in stencils.iter().enumerate() {
        for &(d, w, _) in &s.0 {
            jac.column_mut(i).axpy(w, &difference(i, d, 0, 0.)?, 1.);
        }
    }
    if !jac.iter().all(|x| x.is_finite()) {
        return Err(numerical("Nonfinite local derivatives."));
    }
    // Recover the multipliers before computing the curvature of the Lagrangian.
    let a = jac.view((1, 0), (k, n));
    let mut weights = DVector::from_element(k + 1, 1.);
    if k > 0 {
        let svd = a.transpose().svd(true, true);
        resolved(&svd.singular_values)?;
        let lambda = svd
            .solve(&(-jac.view((0, 0), (1, n)).transpose()), 0.)
            .map_err(numerical)?;
        if lambda.iter().skip(nh).any(|&v| v <= tolerance) {
            return Err(numerical(
                "Weak or negative multiplier at the local optimum.",
            ));
        }
        weights.rows_mut(1, k).copy_from(&lambda);
    }
    let gradient = jac.transpose() * &weights;
    if !gradient.iter().all(|x| x.is_finite()) || gradient.rows(0, n).amax() > tolerance {
        return Err(numerical(
            "The supplied point does not satisfy stationarity.",
        ));
    }
    let mut curvature = DMatrix::zeros(n, n + m);
    for (i, s) in stencils.iter().take(n).enumerate() {
        for &(d, _, w) in &s.0 {
            curvature[(i, i)] += w * difference(i, d, 0, 0.)?.dot(&weights);
        }
        for (j, t) in stencils.iter().enumerate().skip(i + 1) {
            let mut mixed = 0.;
            for &(di, wi, _) in &s.0 {
                for &(dj, wj, _) in &t.0 {
                    if wi != 0. && wj != 0. {
                        mixed += wi * wj * difference(i, di, j, dj)?.dot(&weights);
                    }
                }
            }
            curvature[(i, j)] = mixed;
            if j < n {
                curvature[(j, i)] = mixed;
            }
        }
    }
    if !curvature.iter().all(|x| x.is_finite()) {
        return Err(numerical("Nonfinite Lagrangian curvature."));
    }
    let hessian = curvature.columns(0, n);
    if k < n {
        // The last n-k columns of Q span the null space of the active gradients.
        let mut qt = DMatrix::identity(n, n);
        if k > 0 {
            a.transpose().qr().q_tr_mul(&mut qt);
        }
        let tangent = qt.rows(k, n - k);
        let reduced = tangent * hessian * tangent.transpose();
        if !reduced.iter().all(|x| x.is_finite())
            || reduced
                .symmetric_eigen()
                .eigenvalues
                .iter()
                .any(|&x| !x.is_finite() || x <= f64::EPSILON.sqrt())
        {
            return Err(numerical(
                "No resolved positive curvature along the free directions.",
            ));
        }
    }
    let mut bordered = DMatrix::zeros(n + k, n + k);
    bordered.view_mut((0, 0), (n, n)).copy_from(&hessian);
    bordered.view_mut((0, n), (n, k)).copy_from(&a.transpose());
    bordered.view_mut((n, 0), (k, n)).copy_from(&a);
    let mut rhs = DMatrix::zeros(n + k, m);
    rhs.rows_mut(0, n).copy_from(&curvature.columns(n, m));
    rhs.rows_mut(n, k).copy_from(&jac.view((1, n), (k, m)));
    let condition_number = resolved(&bordered.clone().svd(false, false).singular_values)?;
    let solution = bordered
        .lu()
        .solve(&(-rhs))
        .ok_or_else(|| numerical("Singular bordered system."))?;
    if !solution.iter().all(|v| v.is_finite()) {
        return Err(numerical("Nonfinite optimal sensitivity."));
    }
    Ok(OptimalSensitivity {
        dx_dp: Array2::from_shape_fn((n, m), |(i, j)| solution[(i, j)]),
        df_dp: Array1::from_iter(gradient.iter().skip(n).copied()),
        active,
        multipliers: Array1::from_iter(weights.iter().skip(1).copied()),
        condition_number,
        evaluations: probes.len(),
    })
}
