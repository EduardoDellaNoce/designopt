//! Bilevel integrated system synthesis (BLISS) with local linear programs.
//!
//! Linearize cost and requirements at an equilibrium. Each discipline
//! minimizes the linear cost at fixed shared variables. At an isolated
//! vertex the binding equations A u + B z = b relate local steps u and
//! shared steps z. Differentiating gives A (du/dz) = -B. The system uses
//! that sensitivity inside the same local validity region, including move
//! bounds. See Martins and Lambe, "Multidisciplinary Design Optimization:
//! A Survey of Architectures", Algorithm 5.
//!
//! The derivative needs a nonsingular active basis with positive inequality
//! multipliers. A tied basis may occur at a constrained stationary point.
//! An optional stationarity check tests the original constraints before
//! solving the next local programs. Neither a small feasible step nor
//! first-order stationarity proves a global minimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod sensitivity;
pub use sensitivity::*;

use crate::coordination::{Session, Vector};
use designopt_core::{DesignOptError, Result};
use designopt_point::linear_least_squares::bounded_least_squares;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, simplex,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array2, Axis, Slice, concatenate};
use serde::{Deserialize, Serialize};

/// Bilevel integrated system synthesis with shared and local design components.
///
/// Assign all cost terms to the system. Remove fixed design components.
/// Choose a feedback tolerance that resolves the changes between probes.
/// The active row indices refer to inequalities, equalities, upper bounds
/// and lower bounds, in that order. The final stationarity fit, if retained,
/// appears in the pending decisions.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Bliss {
    /// Maximum step per scaled coordinate. Must exceed the step tolerance. Default 1.
    pub move_limit: f64,
    /// Positive relative step for coupled differences. Default 1e-5.
    pub difference_step: f64,
    /// Positive tolerance for activity and multiplier checks. Default 1e-7.
    pub active_tolerance: f64,
    /// Optional positive tolerance for stationarity and complementarity in
    /// scaled coordinates at a verified design. When enabled, BLISS also
    /// verifies and records the initial equilibrium. Disabled by default.
    pub stationarity_tolerance: Option<f64>,
}

impl Default for Bliss {
    fn default() -> Self {
        Self {
            move_limit: 1.,
            difference_step: 1e-5,
            active_tolerance: 1e-7,
            stationarity_tolerance: None,
        }
    }
}

// Columns of the Jacobian are derivatives with respect to scaled designs.
fn linearize(
    s: &mut Session<'_>,
    x: &Vector,
    y: &Vector,
    step: f64,
) -> Result<(Vector, Array2<f64>)> {
    let values = |s: &Session<'_>, x: &Vector, y: &Vector| -> Result<Vector> {
        let r = s.all_terms(x, y)?;
        Ok(concatenate![
            Axis(0),
            ndarray::arr1(&[r.cost]),
            r.inequalities,
            r.equalities
        ])
    };
    let p = s.p;
    let base = values(s, x, y)?;
    let mut jac = Array2::zeros((base.len(), x.len()));
    for j in 0..x.len() {
        let h = step * p.design_scales[j].max(x[j].abs());
        let left = (x[j] - h).max(p.lower[j]);
        let right = (x[j] + h).min(p.upper[j]);
        let width = (right - left) / p.design_scales[j];
        if !width.is_finite() || width <= 0. {
            return Err(s.fail("unresolved_derivative"));
        }
        let mut probe = |a: f64| -> Result<Vector> {
            if a == x[j] {
                return Ok(base.clone());
            }
            let mut design = x.clone();
            design[j] = a;
            let response = s.analyze(&design, y)?;
            values(s, &design, &response)
        };
        let derivative = (probe(right)? - probe(left)?) / width;
        if !derivative.iter().all(|d| d.is_finite()) {
            return Err(s.fail("unresolved_derivative"));
        }
        jac.column_mut(j).assign(&derivative);
    }
    Ok((base, jac))
}

struct Rows {
    matrix: Array2<f64>,
    rhs: Vector,
    equality: Vec<bool>,
}

impl Rows {
    fn solve(
        &self,
        s: &mut Session<'_>,
        name: &str,
        cost: &Vector,
        scales: &Vector,
    ) -> Result<Vector> {
        let (eq, ine): (Vec<_>, Vec<_>) = (0..self.rhs.len()).partition(|&i| self.equality[i]);
        if !self
            .matrix
            .iter()
            .chain(&self.rhs)
            .chain(cost)
            .all(|x| x.is_finite())
        {
            return Err(s.fail("linear_program_failed"));
        }
        let mut lp = LinearProgram::new(cost.clone(), ProgramBounds::unbounded(cost.len())?)?;
        lp.constraints = LinearConstraints::new(
            self.matrix.select(Axis(0), &ine),
            self.rhs.select(Axis(0), &ine),
            self.matrix.select(Axis(0), &eq),
            self.rhs.select(Axis(0), &eq),
        )?;
        let controls = SimplexOptions {
            retain_tableau: false,
            retain_history: false,
            ..Default::default()
        };
        let result = simplex(&lp, &controls)?;
        s.note(&format!("{name} simplex {}", result.status.as_str()), &[]);
        if !result.success {
            return Err(s.fail("linear_program_failed"));
        }
        let delta = result.point;
        let residual = self.matrix.dot(&delta) - &self.rhs;
        let physical_step = &delta * scales;
        let gradient = cost / scales;
        if residual
            .iter()
            .chain(&physical_step)
            .chain(&gradient)
            .any(|x| !x.is_finite())
        {
            return Err(s.fail("numerical_failure"));
        }
        s.note(&format!("{name} physical step"), &physical_step.to_vec());
        s.note(&format!("{name} gradient"), &gradient.to_vec());
        s.note(&format!("{name} residuals"), &residual.to_vec());
        if residual
            .iter()
            .enumerate()
            .any(|(i, &r)| r > s.tolerance || self.equality[i] && r < -s.tolerance)
        {
            return Err(s.fail("linear_program_failed"));
        }
        Ok(delta)
    }

    fn stationary(
        &self,
        s: &mut Session<'_>,
        gradient: &Vector,
        active_tol: f64,
        tol: f64,
    ) -> Result<bool> {
        if self
            .rhs
            .iter()
            .enumerate()
            .any(|(i, &b)| b.is_nan() || b < -s.tolerance || self.equality[i] && b > s.tolerance)
        {
            return Ok(false);
        }
        let active: Vec<_> = (0..self.rhs.len())
            .filter(|&i| self.equality[i] || self.rhs[i].abs() <= active_tol)
            .collect();
        let a = self.matrix.select(Axis(0), &active);
        let mut multipliers = Vector::zeros(active.len());
        if !active.is_empty() {
            let lower = Vector::from_iter(active.iter().map(|&i| {
                if self.equality[i] {
                    f64::NEG_INFINITY
                } else {
                    0.
                }
            }));
            let upper = Vector::from_elem(active.len(), f64::INFINITY);
            let fit = bounded_least_squares(
                a.t(),
                (-gradient).view(),
                lower.view(),
                upper.view(),
                &Default::default(),
                None,
            )?;
            if !fit.success {
                return Ok(false);
            }
            multipliers = fit.point;
        }
        let mut products = Vec::new();
        for (i, &j) in active.iter().enumerate() {
            if !self.equality[j] {
                if multipliers[i] < 0. {
                    return Ok(false);
                }
                products.push(multipliers[i] * self.rhs[j]);
            }
        }
        let residual = gradient + &a.t().dot(&multipliers);
        if !residual.iter().chain(&products).all(|r| r.is_finite()) {
            return Ok(false);
        }
        s.note("stationarity active rows", &indices(&active));
        s.note("multipliers", &multipliers.to_vec());
        s.note("stationarity", &residual.to_vec());
        s.note("complementarity", &products);
        Ok(residual.iter().chain(&products).all(|v| v.abs() <= tol))
    }
}

fn indices(v: &[usize]) -> Vec<f64> {
    v.iter().map(|&i| i as f64).collect()
}

fn local_sensitivity(
    rows: &Rows,
    cost: &Vector,
    shared: &Array2<f64>,
    active: &[usize],
    tol: f64,
) -> Option<Array2<f64>> {
    let n = cost.len();
    let m = shared.ncols();
    if active.len() != n {
        return None;
    }
    let basis = DMatrix::from_fn(n, n, |i, j| rows.matrix[(active[i], j)]);
    let singular = basis.clone().svd(false, false).singular_values;
    if singular.iter().any(|v| !v.is_finite())
        || singular.min() <= n as f64 * f64::EPSILON * singular.max()
    {
        return None;
    }
    let multipliers = basis
        .transpose()
        .lu()
        .solve(&DVector::from_iterator(n, cost.iter().map(|&c| -c)))?;
    if multipliers
        .iter()
        .enumerate()
        .any(|(i, &l)| !l.is_finite() || !rows.equality[active[i]] && l <= tol)
    {
        return None;
    }
    let slopes = basis
        .lu()
        .solve(&DMatrix::from_fn(n, m, |i, j| -shared[(active[i], j)]))?;
    if !slopes.iter().all(|x| x.is_finite()) {
        return None;
    }
    Some(Array2::from_shape_fn((n, m), |(i, j)| slopes[(i, j)]))
}

pub(crate) fn run(s: &mut Session<'_>, options: &Bliss) -> Result<()> {
    let p = s.p;
    let n = s.x.len();
    let shared = s.shared.clone();
    if shared.is_empty()
        || shared.len() == n
        || s.owners.objectives.iter().any(Option::is_some)
        || p.objectives.is_empty()
    {
        return Err(DesignOptError::InvalidInput(
            "BLISS requires shared and local designs with a system objective.".into(),
        ));
    }
    if p.lower.iter().zip(&p.upper).any(|(l, h)| l == h) {
        return Err(DesignOptError::InvalidInput(
            "Remove fixed designs before applying BLISS.".into(),
        ));
    }
    if options.move_limit <= s.options.step_tolerance
        || [
            options.move_limit,
            options.difference_step,
            options.active_tolerance,
        ]
        .into_iter()
        .chain(options.stationarity_tolerance)
        .any(|v| !v.is_finite() || v <= 0.)
    {
        return Err(DesignOptError::InvalidInput(
            "Invalid BLISS difference step, move limit or tolerance.".into(),
        ));
    }
    // Original inequality and equality rows, followed by upper and lower bounds.
    let mut owners = Vec::new();
    let mut equality = Vec::new();
    for (terms, assignment, equal) in [
        (&p.inequalities, &s.owners.inequalities, false),
        (&p.equalities, &s.owners.equalities, true),
    ] {
        for (t, &owner) in terms.iter().zip(assignment) {
            owners.extend(std::iter::repeat_n(owner, t.width));
            equality.extend(std::iter::repeat_n(equal, t.width));
        }
    }
    let bound_start = owners.len();
    owners.extend(&s.owners.designs);
    owners.extend(&s.owners.designs);
    equality.resize(owners.len(), false);
    let identity = Array2::<f64>::eye(n);
    let scales = &p.design_scales;
    let shared_scales = scales.select(Axis(0), &shared);
    let mut x = s.x.clone();
    let mut y = s.analyze(&x, &s.y.clone())?;
    let mut verified = options.stationarity_tolerance.is_some() && s.check(&x, &y, 0., 0.)?;
    for _ in 0..s.options.max_iterations {
        let (values, jac) = linearize(s, &x, &y, options.difference_step)?;
        let gradient = jac.row(0).to_owned();
        let mut rows = Rows {
            matrix: concatenate![
                Axis(0),
                jac.slice_axis(Axis(0), Slice::from(1..)),
                identity,
                -&identity
            ],
            rhs: concatenate![
                Axis(0),
                -values.slice_axis(Axis(0), Slice::from(1..)).to_owned(),
                (&p.upper - &x) / scales,
                (&x - &p.lower) / scales
            ],
            equality: equality.clone(),
        };
        if verified
            && let Some(tol) = options.stationarity_tolerance
            && rows.stationary(s, &gradient, options.active_tolerance, tol)?
        {
            return s.stop("converged");
        }
        rows.rhs
            .slice_axis_mut(Axis(0), Slice::from(bound_start..))
            .mapv_inplace(|v| v.min(options.move_limit));

        // Combine the local optima into one affine step map, u + R z.
        let mut offset = Vector::zeros(n);
        let mut response = identity.select(Axis(1), &shared);
        let mut validity = Vec::new();
        let mut room = Vec::new();
        for (d, discipline) in p.disciplines.iter().enumerate() {
            let local = s.local(d);
            if local.is_empty() {
                continue;
            }
            let used: Vec<_> = (0..owners.len())
                .filter(|&i| {
                    (owners[i].is_none() || owners[i] == Some(d))
                        && local.iter().any(|&j| rows.matrix[(i, j)] != 0.)
                })
                .collect();
            let block = rows.matrix.select(Axis(0), &used);
            let b = block.select(Axis(1), &shared);
            let a = Rows {
                matrix: block.select(Axis(1), &local),
                rhs: rows.rhs.select(Axis(0), &used),
                equality: used.iter().map(|&i| equality[i]).collect(),
            };
            let cost = gradient.select(Axis(0), &local);
            let u = a.solve(s, discipline.name(), &cost, &scales.select(Axis(0), &local))?;
            let slack = &a.rhs - &a.matrix.dot(&u);
            let (active, free): (Vec<_>, Vec<_>) = (0..used.len())
                .partition(|&i| a.equality[i] || slack[i].abs() <= options.active_tolerance);
            s.note(
                &format!("{} active rows", discipline.name()),
                &active.iter().map(|&i| used[i] as f64).collect::<Vec<_>>(),
            );
            let Some(slope) = local_sensitivity(&a, &cost, &b, &active, options.active_tolerance)
            else {
                return s.stop("sensitivity_unavailable");
            };
            for (i, &j) in local.iter().enumerate() {
                offset[j] = u[i];
                response.row_mut(j).assign(&slope.row(i));
            }
            // Keep each local model within its own validity region.
            // Cancellation between local moves can hide a violation in the system model.
            let region = a.matrix.dot(&slope) + b;
            for i in free {
                validity.extend(region.row(i).iter().copied());
                room.push(slack[i]);
            }
        }
        let optimized = response.t().dot(&gradient);
        let region = Array2::from_shape_vec((room.len(), shared.len()), validity)
            .expect("one row per inactive constraint");
        let slack = Vector::from(room);
        let mut kinds = equality.clone();
        kinds.resize(kinds.len() + slack.len(), false);
        let system = Rows {
            matrix: concatenate![Axis(0), rows.matrix.dot(&response), region],
            rhs: concatenate![Axis(0), rows.rhs - rows.matrix.dot(&offset), slack],
            equality: kinds,
        };
        let z = system.solve(s, "system", &optimized, &shared_scales)?;
        let step = offset + response.dot(&z);
        let mut candidate = &x + &(&step * scales);
        for (i, v) in candidate.iter_mut().enumerate() {
            if !v.is_finite() {
                return s.stop("numerical_failure");
            }
            *v = v.clamp(p.lower[i], p.upper[i]);
        }
        let norm = ((&candidate - &x) / scales)
            .iter()
            .map(|v| v.abs())
            .fold(0., f64::max);
        let boundary = (slack - region.dot(&z))
            .iter()
            .any(|&v| v <= options.active_tolerance);
        let sensitivity = &response * &scales.view().insert_axis(Axis(1)) / &shared_scales;
        let partial = gradient.select(Axis(0), &shared) / &shared_scales;
        let total = optimized / &shared_scales;
        if sensitivity
            .iter()
            .chain(&partial)
            .chain(&total)
            .any(|v| !v.is_finite())
        {
            return s.stop("sensitivity_unavailable");
        }
        s.note(
            "local sensitivity by design row",
            &sensitivity.iter().copied().collect::<Vec<_>>(),
        );
        s.note("shared gradient", &partial.to_vec());
        s.note("optimized gradient", &total.to_vec());
        s.note("active set boundary", &[f64::from(boundary)]);
        y = s.analyze(&candidate, &y)?;
        let changes = [
            gradient.dot(&step),
            s.all_terms(&candidate, &y)?.cost - values[0],
        ];
        if changes.iter().any(|v| !v.is_finite()) {
            return s.stop("numerical_failure");
        }
        s.note("predicted and actual change", &changes);
        verified = s.check(&candidate, &y, norm, 0.)?;
        if verified && norm <= s.options.step_tolerance {
            return s.stop("converged");
        }
        x = candidate;
    }
    s.stop("max_iterations")
}
