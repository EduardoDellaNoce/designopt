//! Asymmetric subspace optimization (ASO) with coupled post-optimality sensitivity.
//!
//! The system chooses the designs outside one embedded discipline. During
//! each coupled sweep that discipline optimizes its own variables at fixed
//! incoming responses. It minimizes the total cost under its own requirements.
//! This architecture can reduce expensive peer analyses when local solves are cheap.
//!
//! Let v denote the outer design, y the responses and u*(v,y) the embedded
//! optimum. Differentiate its optimality conditions first. With u* moving,
//! the response map F then gives (I - F_y) dy/dv = F_v. The system uses this
//! derivative for the cost and remaining constraints. The method assumes a
//! smooth isolated local optimum, a regular active set and nonsingular feedback.
//! A nested optimum need not be stationary in the original full design space.
//!
//! See Chittick and Martins, [An asymmetric suboptimization approach to
//! aerostructural optimization](https://doi.org/10.1007/s11081-008-9046-2),
//! and Martins and Lambe, *A Survey of Architectures*, algorithm 11.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use crate::coordination::*;
use crate::{AnalysisMethod, SubproblemSolver, Term, optimal_sensitivity, scaled_difference};
use designopt_core::{DesignOptError, Result};
use designopt_point::{
    PointBounds,
    constrained::{
        ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
        NonlinearConstraints, SqpHessian, SqpOptions,
        sequential_quadratic_programming_with_callbacks,
    },
};
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView1, Axis, Slice, concatenate};
use serde::{Deserialize, Serialize};

/// Embed one discipline in a serial, fixed-relaxation Gauss-Seidel or Jacobi solve.
///
/// The system requires sequential quadratic programming with coupled gradients.
/// The smaller of the system and coordination iteration limits applies.
/// Only the embedded discipline accepts a local solver override.
/// The callbacks must be smooth on central difference probes near bounds.
///
/// Each check records a system linearization. The cost gradient and the
/// columns of both derivative matrices follow the outer design order.
/// Matrix rows follow local design or response order. The entries use
/// physical units and row-major order. Each feedback decision gives the
/// sweep number, scaled residual and scaled change, then designs and responses.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Aso {
    /// Discipline with at least one local design and positive bound widths.
    /// At least one free design must remain outside it.
    pub embedded: String,
    /// Positive relative difference step in scaled coordinates. Default 1e-4.
    pub step: f64,
    /// Positive tolerance for the local Karush-Kuhn-Tucker checks. Default 1e-5.
    pub kkt_tolerance: f64,
}

impl Aso {
    /// Set the embedded discipline by name and use the default derivative controls.
    pub fn new(embedded: impl Into<String>) -> Self {
        Self {
            embedded: embedded.into(),
            step: 1e-4,
            kkt_tolerance: 1e-5,
        }
    }
}

struct Partition {
    d: usize,
    inner: Vec<usize>,
    outer: Vec<usize>,
    own: Vec<usize>,
    inner_scale: Vector,
    outer_scale: Vector,
}

impl Partition {
    fn new(s: &Session<'_>, method: &Aso) -> Result<Self> {
        if s.options
            .discipline_solvers
            .keys()
            .any(|name| *name != method.embedded)
        {
            return Err(DesignOptError::InvalidInput(
                "Only the embedded discipline has a local solver in ASO.".into(),
            ));
        }
        if [method.step, method.kkt_tolerance]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(DesignOptError::InvalidInput(
                "ASO needs finite positive derivative controls.".into(),
            ));
        }
        let a = s.options.analysis;
        if !matches!(
            a.method,
            AnalysisMethod::GaussSeidel | AnalysisMethod::Jacobi
        ) || a.adaptive_relaxation
            || a.workers != 1
        {
            return Err(DesignOptError::InvalidInput(
                "ASO requires serial Gauss-Seidel or Jacobi with fixed relaxation.".into(),
            ));
        }
        let p = s.p;
        let d = p
            .disciplines
            .iter()
            .position(|m| m.name == method.embedded)
            .ok_or_else(|| DesignOptError::InvalidInput("Unknown embedded discipline.".into()))?;
        let inner = s.local(d);
        let outer: Vec<_> = (0..s.x.len())
            .filter(|&i| s.owners.designs[i] != Some(d))
            .collect();
        if inner.is_empty()
            || inner.iter().any(|&i| p.lower[i] == p.upper[i])
            || !outer.iter().any(|&i| p.lower[i] < p.upper[i])
        {
            return Err(DesignOptError::InvalidInput(
                "ASO needs free embedded variables and at least one free outer variable.".into(),
            ));
        }
        Ok(Self {
            d,
            own: s.outputs(d),
            inner_scale: p.design_scales.select(Axis(0), &inner),
            outer_scale: p.design_scales.select(Axis(0), &outer),
            inner,
            outer,
        })
    }

    fn design(&self, v: &Vector, u: &Vector) -> Vector {
        let mut x = Vector::zeros(v.len() + u.len());
        for (&j, &value) in self.outer.iter().zip(v) {
            x[j] = value;
        }
        for (&j, &value) in self.inner.iter().zip(u) {
            x[j] = value;
        }
        x
    }

    fn values(&self, s: &Session<'_>, x: &Vector, y: &Vector, embedded: bool) -> Result<Values> {
        // Both levels minimize the full cost. Evaluate only the requirements
        // assigned to this level, in their original order.
        let row = concatenate![Axis(0), x.view(), y.view()].insert_axis(Axis(0));
        let residuals = |terms: &[Term], owners: &[Option<usize>]| -> Result<Vector> {
            let mut values = Vec::new();
            for (term, owner) in terms.iter().zip(owners) {
                if (*owner == Some(self.d)) == embedded {
                    values.extend(term.evaluate(row.view())?);
                }
            }
            Ok(Vector::from_vec(values))
        };
        let mut cost = 0.;
        for term in &s.p.objectives {
            cost += term.evaluate(row.view())?[[0, 0]];
        }
        if !cost.is_finite() {
            return Err(DesignOptError::Numerical("ASO cost overflow.".into()));
        }
        Ok(Values {
            cost,
            inequalities: residuals(&s.p.inequalities, &s.owners.inequalities)?,
            equalities: residuals(&s.p.equalities, &s.owners.equalities)?,
        })
    }

    fn local(&self, s: &mut Session<'_>, v: &Vector, u: &Vector, y: &Vector) -> Result<Values> {
        let x = self.design(v, u);
        let mut outputs = y.clone();
        for (&i, value) in self.own.iter().zip(s.response(self.d, &x, y)?) {
            outputs[i] = value;
        }
        self.values(s, &x, &outputs, true)
    }

    fn solve(&self, s: &mut Session<'_>, v: &Vector, initial_y: &Vector) -> Result<Trial> {
        let p = s.p;
        let options = s.options.analysis;
        let start = p.initial_design.select(Axis(0), &self.inner);
        let lower = p.lower.select(Axis(0), &self.inner);
        let upper = p.upper.select(Axis(0), &self.inner);
        let mut x = self.design(v, &start);
        let mut y = initial_y.clone();
        for sweep in 1..=options.max_sweeps {
            let mut next = y.clone();
            for peer in 0..p.disciplines.len() {
                if peer == self.d {
                    continue;
                }
                let source = if options.method == AnalysisMethod::GaussSeidel {
                    &next
                } else {
                    &y
                };
                let response = s.response(peer, &x, source)?;
                for (j, value) in s.outputs(peer).into_iter().zip(response) {
                    next[j] = value;
                }
            }
            let source = if options.method == AnalysisMethod::GaussSeidel {
                &next
            } else {
                &y
            };
            let u = s.optimize(
                Some(self.d),
                &start,
                &lower,
                &upper,
                &self.inner_scale,
                |s, u| self.local(s, v, u, source),
            )?;
            x = self.design(v, &u);
            let fresh = s.response(self.d, &x, source)?;
            let previous = source.clone();
            for (&j, value) in self.own.iter().zip(fresh) {
                next[j] = value;
            }
            if options.relaxation < 1. {
                next = next * options.relaxation + &y * (1. - options.relaxation);
            }
            y = next;
            // Testing only the equations misses a local optimum computed at stale inputs.
            let error = distance(&y, &responses(s, &x, &y)?, &p.output_scales);
            let change = distance(&y, &previous, &p.output_scales);
            let mut feedback = vec![sweep as f64, error, change];
            feedback.extend(&x);
            feedback.extend(&y);
            s.note("feedback", &feedback);
            if error.max(change) <= options.tolerance {
                let values = self.values(s, &x, &y, false)?;
                return Ok(Trial {
                    x,
                    y,
                    values,
                    jacobian: None,
                    feasible: false,
                });
            }
        }
        Err(s.fail("analysis_failed"))
    }
}

fn responses(s: &mut Session<'_>, x: &Vector, y: &Vector) -> Result<Vector> {
    let mut values = Vec::with_capacity(y.len());
    for d in 0..s.p.disciplines.len() {
        values.extend(s.response(d, x, y)?);
    }
    Ok(Vector::from_vec(values))
}

fn distance(a: &Vector, b: &Vector, scale: &Vector) -> f64 {
    a.iter()
        .enumerate()
        .map(|(i, &v)| scaled_difference(v, b[i], scale[i]).abs())
        .fold(0., f64::max)
}

struct Trial {
    x: Vector,
    y: Vector,
    values: Values,
    jacobian: Option<Array2<f64>>,
    feasible: bool,
}

impl Partition {
    fn linearize(&self, s: &mut Session<'_>, method: &Aso, trial: &mut Trial) -> Result<()> {
        let p = s.p;
        let n = self.outer.len();
        let m = trial.y.len();
        let scale = concatenate![Axis(0), self.outer_scale.view(), p.output_scales.view()];
        let outer = trial.x.select(Axis(0), &self.outer);
        let inner = trial.x.select(Axis(0), &self.inner);
        let parameters = concatenate![Axis(0), outer.view(), trial.y.view()] / &scale;
        let lo = p.lower.select(Axis(0), &self.inner) / &self.inner_scale;
        let hi = p.upper.select(Axis(0), &self.inner) / &self.inner_scale;
        let mut callback_failed = false;
        let local = optimal_sensitivity(
            |u, z| {
                let params = z * &scale;
                self.local(
                    s,
                    &params.slice_axis(Axis(0), Slice::from(..n)).to_owned(),
                    &(u * &self.inner_scale),
                    &params.slice_axis(Axis(0), Slice::from(n..)).to_owned(),
                )
                .inspect_err(|_| callback_failed = true)
            },
            &(&inner / &self.inner_scale),
            &parameters,
            (&lo, &hi),
            method.kkt_tolerance,
            method.step,
        );
        let local = match local {
            Ok(local) => local,
            Err(e) if callback_failed => return Err(e),
            Err(_) => return Err(s.fail("sensitivity_unavailable")),
        };

        // Move the inner design along its optimal branch at each perturbation.
        let mut shifted = |delta: &Vector| -> Result<Vector> {
            let v = &outer + &self.outer_scale * &delta.slice_axis(Axis(0), Slice::from(..n));
            let u = &inner + &self.inner_scale * local.dx_dp.dot(delta);
            let x = self.design(&v, &u);
            let y = &trial.y + &p.output_scales * &delta.slice_axis(Axis(0), Slice::from(n..));
            let values = self.values(s, &x, &y, false)?;
            let mut out = (responses(s, &x, &y)? / &p.output_scales).to_vec();
            out.push(values.cost);
            out.extend(values.inequalities);
            out.extend(values.equalities);
            Ok(out.into())
        };
        let rows = m + 1 + trial.values.inequalities.len() + trial.values.equalities.len();
        let mut partials = Array2::zeros((rows, n + m));
        for j in 0..n + m {
            let mut delta = Vector::zeros(n + m);
            let h = method.step * parameters[j].abs().max(1.);
            if !h.is_finite() || parameters[j] + h == parameters[j] {
                return Err(s.fail("sensitivity_unavailable"));
            }
            delta[j] = h;
            let plus = shifted(&delta)?;
            delta[j] = -h;
            let minus = shifted(&delta)?;
            partials
                .column_mut(j)
                .assign(&((&plus - &minus) / (2. * h)));
        }

        // The feedback solve couples the local optimality sensitivity to every response.
        let feedback = DMatrix::from_fn(m, m, |i, j| f64::from(i == j) - partials[[i, n + j]]);
        if !feedback.iter().all(|v| v.is_finite()) {
            return Err(s.fail("sensitivity_unavailable"));
        }
        let singular = feedback.clone().singular_values();
        if singular.min() <= f64::EPSILON.sqrt() * singular.max().max(1.) {
            return Err(s.fail("sensitivity_unavailable"));
        }
        let direct = DMatrix::from_fn(m, n, |i, j| partials[[i, j]]);
        let dy = feedback
            .lu()
            .solve(&direct)
            .ok_or_else(|| s.fail("sensitivity_unavailable"))?;
        let chain = Array2::from_shape_fn((n + m, n), |(i, j)| {
            if i < n {
                f64::from(i == j)
            } else {
                dy[(i - n, j)]
            }
        });
        let total = partials.slice_axis(Axis(0), Slice::from(m..)).dot(&chain);
        let du = local.dx_dp.dot(&chain);
        let physical = |a: &Array2<f64>, scale: &Vector| -> Vec<f64> {
            a.indexed_iter()
                .map(|((i, j), &v)| v * scale[i] / self.outer_scale[j])
                .collect()
        };
        let gradient = (&total.row(0) / &self.outer_scale).to_vec();
        let local_derivative = physical(&du, &self.inner_scale);
        let response_derivative = physical(
            &chain.slice_axis(Axis(0), Slice::from(n..)).to_owned(),
            &p.output_scales,
        );
        if !total
            .iter()
            .chain(&gradient)
            .chain(&local_derivative)
            .chain(&response_derivative)
            .all(|v| v.is_finite())
        {
            return Err(s.fail("sensitivity_unavailable"));
        }
        s.note("gradient", &gradient);
        s.note("local_derivative", &local_derivative);
        s.note("response_derivative", &response_derivative);
        s.note("sensitivity_condition", &[singular.max() / singular.min()]);
        s.note("local_condition", &[local.condition_number]);
        for (constraint, &multiplier) in local.active.iter().zip(&local.multipliers) {
            s.note(&format!("local_multiplier:{constraint}"), &[multiplier]);
        }
        let step = distance(&s.x, &trial.x, &p.design_scales);
        trial.feasible = s.check(&trial.x, &trial.y, step, 0.)?;
        trial.jacobian = Some(total);
        Ok(())
    }
}

struct Nested<'a, 'p> {
    session: &'a mut Session<'p>,
    method: &'a Aso,
    partition: Partition,
    initial_y: Vector,
    trial: Option<Trial>,
}

impl Nested<'_, '_> {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>, final_check: bool) -> Result<&Trial> {
        let p = self.session.p;
        let block = &self.partition;
        let mut v = &point * &block.outer_scale;
        for (i, &j) in block.outer.iter().enumerate() {
            v[i] = v[i].clamp(p.lower[j], p.upper[j]);
        }
        if self
            .trial
            .as_ref()
            .is_none_or(|t| t.x.select(Axis(0), &block.outer) != v)
        {
            if !final_check {
                self.session.system_trial()?;
            }
            self.trial = Some(block.solve(self.session, &v, &self.initial_y)?);
        }
        Ok(self.trial.as_ref().unwrap())
    }

    fn derivative(
        &mut self,
        point: ArrayView1<'_, f64>,
        final_check: bool,
    ) -> Result<&Array2<f64>> {
        self.evaluate(point, final_check)?;
        let trial = self.trial.as_mut().unwrap();
        if trial.jacobian.is_none() {
            self.partition.linearize(self.session, self.method, trial)?;
        }
        Ok(trial.jacobian.as_ref().unwrap())
    }
}

pub(crate) fn run(s: &mut Session<'_>, method: &Aso) -> Result<()> {
    let SubproblemSolver::Sqp {
        max_iterations,
        objective_tolerance,
    } = s.options.system_solver
    else {
        return Err(DesignOptError::InvalidInput(
            "ASO requires sequential quadratic programming for the system solve.".into(),
        ));
    };
    let partition = Partition::new(s, method)?;
    let p = s.p;
    let scale = &partition.outer_scale;
    let initial = p.initial_design.select(Axis(0), &partition.outer) / scale;
    let lower = p.lower.select(Axis(0), &partition.outer) / scale;
    let upper = p.upper.select(Axis(0), &partition.outer) / scale;
    let bounds = PointBounds::new(lower, upper)?;
    let count = |terms: &[Term], owners: &[Option<usize>]| -> usize {
        terms
            .iter()
            .zip(owners)
            .filter(|(_, owner)| **owner != Some(partition.d))
            .map(|(term, _)| term.width)
            .sum()
    };
    let ng = count(&p.inequalities, &s.owners.inequalities);
    let nh = count(&p.equalities, &s.owners.equalities);
    let tolerance = s.tolerance;
    let mut options = SqpOptions {
        hessian: SqpHessian::DampedBfgs,
        objective_tolerance,
        ..Default::default()
    };
    options.common.max_iterations = s.options.max_iterations.min(max_iterations);
    let nested = RefCell::new(Nested {
        initial_y: s.y.clone(),
        session: s,
        method,
        partition,
        trial: None,
    });
    let mut objective =
        |z: ArrayView1<'_, f64>| Ok(nested.borrow_mut().evaluate(z, false)?.values.cost);
    let mut constraints = |z: ArrayView1<'_, f64>| {
        let mut problem = nested.borrow_mut();
        let v = &problem.evaluate(z, false)?.values;
        ConstraintResiduals::new(v.inequalities.clone(), v.equalities.clone())
    };
    let mut gradient =
        |z: ArrayView1<'_, f64>| Ok(nested.borrow_mut().derivative(z, false)?.row(0).to_owned());
    let mut jacobian = |z: ArrayView1<'_, f64>| {
        let mut problem = nested.borrow_mut();
        let jac = problem.derivative(z, false)?;
        Ok(ConstraintJacobians {
            inequality: jac.slice_axis(Axis(0), Slice::from(1..1 + ng)).to_owned(),
            equality: jac.slice_axis(Axis(0), Slice::from(1 + ng..)).to_owned(),
        })
    };
    let mut callbacks = ConstrainedCallbacks {
        gradient: Some(&mut gradient),
        ..Default::default()
    };
    let mut residuals = if ng + nh == 0 {
        NonlinearConstraints::bound_only(&mut constraints)
    } else {
        callbacks.jacobian = Some(&mut jacobian);
        NonlinearConstraints::new(
            &mut constraints,
            ConstraintTolerances::uniform(ng, nh, tolerance)?,
        )?
    };
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        initial.view(),
        &bounds,
        &mut residuals,
        &options,
        &mut callbacks,
        None,
    )?;
    let mut problem = nested.into_inner();
    problem
        .session
        .note(result.status.as_str(), &[result.n_iterations as f64]);
    problem.derivative(result.point.view(), true)?;
    let feasible = problem.trial.as_ref().unwrap().feasible;
    problem.session.stop(if !result.success {
        if result.status.as_str() == "max_iterations" {
            "max_iterations"
        } else {
            "system_failed"
        }
    } else if feasible {
        "converged"
    } else {
        "verification_failed"
    })
}
