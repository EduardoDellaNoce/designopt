//! Exact penalty decomposition (EPD) and inexact penalty decomposition (IPD).
//!
//! A master trial specifies the shared design and incoming response targets.
//! Each discipline optimizes a private copy of the shared design and its local
//! designs. It pays a penalty for discrepancies in copies and outgoing targets.
//! The master minimizes the sum of the optimized costs, including the penalties.
//! A master probe therefore requires new local solves.
//! A fixed incoming target can make a local problem infeasible before the
//! master can improve it. Optional input copies let that discipline move
//! the target within its bounds while paying for disagreement.
//!
//! IPD increases a quadratic weight. EPD keeps an absolute-value penalty
//! weight fixed and reduces a logarithmic barrier on positive elastic variables.
//! Exactness requires a weight above the relevant multiplier magnitudes.
//! A small barrier alone does not establish this. Both methods assume accurate
//! local solves. Multiple local optima can make the master objective nonsmooth.
//! A large offset can round a numerical derivative probe back to its center.
//! Both levels limit scale contraction to keep each probe distinguishable.
//!
//! See DeMiguel and Murray, [A Local Convergence Analysis of Bilevel
//! Decomposition Algorithms](https://optimization-online.org/wp-content/uploads/2004/04/866.pdf),
//! equations (4) and (29).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::coordination::{Session, Values, Vector};
use crate::scaled_difference;
use designopt_core::{DesignOptError, Result};
use designopt_point::differentiation::DEFAULT_GRADIENT_STEP;
use ndarray::Axis;
use serde::{Deserialize, Serialize};

/// Exact penalty decomposition with a decreasing elastic barrier.
///
/// Assign all cost and constraint terms to disciplines. Each discipline can
/// read shared designs, its own designs and responses, and incoming targets.
/// Each check records shared copy errors, target minus outgoing response,
/// then incoming copy errors. Each group follows model column order.
/// A copy error is the local value minus the system value. The excess minus
/// the slack equals the corresponding scaled discrepancy.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Epd {
    /// Positive finite coefficient of the absolute discrepancies. Default 10.
    pub weight: f64,
    /// Positive finite initial barrier. It must fall to the step tolerance before success. Default 0.1.
    pub barrier: f64,
    /// Factor in (0, 1) applied to the barrier each round. Default 0.1.
    pub decay: f64,
    /// Optimize bounded copies of incoming targets and penalize their errors.
    /// This adds one variable per distinct incoming scalar per discipline.
    /// Default false keeps incoming targets fixed during local solves.
    pub copy_inputs: bool,
}

impl Default for Epd {
    fn default() -> Self {
        Self {
            weight: 10.,
            barrier: 0.1,
            decay: 0.1,
            copy_inputs: false,
        }
    }
}

/// Inexact penalty decomposition with an increasing quadratic penalty.
///
/// Use the same ownership rules as [`Epd`]. A finite weight generally leaves
/// a gap, so convergence requires verification of the original discrepancies.
/// The master value adds the recorded penalties to the sum of local costs.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Ipd {
    /// Positive finite initial coefficient of the sum of squared discrepancies. Default 1.
    pub weight: f64,
    /// Finite factor greater than one applied to the weight each round. Default 10.
    pub growth: f64,
    /// Optimize bounded copies of incoming targets as in [`Epd::copy_inputs`]. Default false.
    pub copy_inputs: bool,
}

impl Default for Ipd {
    fn default() -> Self {
        Self {
            weight: 1.,
            growth: 10.,
            copy_inputs: false,
        }
    }
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

pub(crate) fn run_epd(s: &mut Session<'_>, method: &Epd) -> Result<()> {
    if !method.barrier.is_finite()
        || method.barrier <= 0.
        || !(method.decay > 0. && method.decay < 1.)
    {
        return Err(invalid(
            "EPD needs a positive finite barrier and decay in (0, 1).",
        ));
    }
    run(
        s,
        Parameters {
            weight: method.weight,
            barrier: method.barrier,
        },
        1.,
        method.decay,
        method.copy_inputs,
    )
}

pub(crate) fn run_ipd(s: &mut Session<'_>, method: &Ipd) -> Result<()> {
    if !method.growth.is_finite() || method.growth <= 1. {
        return Err(invalid("IPD needs finite growth greater than one."));
    }
    run(
        s,
        Parameters {
            weight: method.weight,
            barrier: 0.,
        },
        method.growth,
        1.,
        method.copy_inputs,
    )
}

// A local term can read a target even if the discipline callback does not.
// Both readers use the same copy. An owned term sees the actual local output.
fn incoming_columns(s: &Session<'_>, copy_inputs: bool) -> Result<Vec<Vec<usize>>> {
    let p = s.p;
    let mut incoming = vec![vec![]; p.disciplines.len()];
    let mut check = |owner: usize, inputs: &[usize], term: bool| -> Result<()> {
        for &col in inputs {
            if col < s.x.len() {
                if s.owners.designs[col].is_some_and(|d| d != owner) {
                    return Err(invalid("A local design can only be read by its owner."));
                }
            } else if !term || !p.disciplines[owner].outputs.contains(&col) {
                let j = col - s.x.len();
                if !s.coupled.contains(&j) {
                    return Err(invalid("A nonlocal response requires a coupling target."));
                }
                if copy_inputs {
                    incoming[owner].push(j);
                }
            }
        }
        Ok(())
    };
    for (index, d) in p.disciplines.iter().enumerate() {
        check(index, &d.inputs, false)?;
    }
    for (terms, owners) in [
        (&p.objectives, &s.owners.objectives),
        (&p.inequalities, &s.owners.inequalities),
        (&p.equalities, &s.owners.equalities),
    ] {
        for (term, owner) in terms.iter().zip(owners) {
            let d =
                owner.ok_or_else(|| invalid("Penalty decomposition requires local terms only."))?;
            check(d, &term.inputs, true)?;
        }
    }
    for columns in &mut incoming {
        columns.sort_unstable();
        columns.dedup();
    }
    Ok(incoming)
}

#[derive(Clone, Copy)]
struct Parameters {
    weight: f64,
    barrier: f64,
}

impl Parameters {
    // At agreement the curvature grows as weight²/barrier or weight.
    // Keep at least two floating-point spacings in a central difference.
    // If even nominal units are too small the user needs to re-center the model.
    fn unit(self, center: f64, nominal: f64, penalized: bool) -> Option<f64> {
        let r = if !penalized {
            1.
        } else if self.barrier > 0. {
            self.barrier.sqrt() / self.weight
        } else {
            1. / self.weight.sqrt()
        };
        let spacing = center.abs().next_up() - center.abs();
        let minimum = 2. * spacing / DEFAULT_GRADIENT_STEP;
        let unit = nominal * r.clamp(f64::EPSILON.sqrt().sqrt(), 1.);
        (minimum <= nominal).then_some(unit.max(minimum))
    }

    // The two positive elastic variables minimize the barrier penalty
    // under excess - slack = error. Compute the smaller without cancellation.
    fn elastic(self, error: f64) -> (f64, f64) {
        let ratio = self.barrier / self.weight;
        let small = ratio / (1. + error.abs() / (ratio + ratio.hypot(error)));
        (small + (-error).max(0.), small + error.max(0.))
    }

    fn penalty(self, error: f64) -> f64 {
        if self.barrier > 0. {
            let (slack, excess) = self.elastic(error);
            self.weight * (slack + excess) - self.barrier * (slack.ln() + excess.ln())
        } else {
            self.weight * error * error
        }
    }
}

struct Local {
    design: Vector,
    input_copies: Vector,
    mismatch: Vector,
    terms: Values,
    penalty: f64,
}

fn solve_local(
    s: &mut Session<'_>,
    d: usize,
    x: &Vector,
    y: &Vector,
    incoming: &[usize],
    parameters: Parameters,
) -> Result<Local> {
    let columns: Vec<_> = s.shared.iter().copied().chain(s.local(d)).collect();
    let outputs = s.outputs(d);
    let outgoing: Vec<_> = outputs
        .iter()
        .copied()
        .filter(|j| s.coupled.contains(j))
        .collect();
    let pack = |x: &Vector, y: &Vector| {
        Vector::from_iter(
            columns
                .iter()
                .map(|&j| x[j])
                .chain(incoming.iter().map(|&j| y[j])),
        )
    };
    let start = pack(x, y);
    let lower = pack(&s.p.lower, &s.p.output_lower);
    let upper = pack(&s.p.upper, &s.p.output_upper);
    let mut scales = pack(&s.p.design_scales, &s.p.output_scales);
    // A private design affects the penalty only through outgoing targets.
    for (i, u) in scales.iter_mut().enumerate() {
        if lower[i] != upper[i] {
            let penalized = i < s.shared.len() || i >= columns.len() || !outgoing.is_empty();
            *u = parameters
                .unit(start[i], *u, penalized)
                .ok_or_else(|| s.fail("unresolved_derivative"))?;
        }
    }
    let observe = |s: &mut Session<'_>, trial: &Vector| -> Result<Local> {
        let mut design = x.clone();
        for (&j, &value) in columns.iter().zip(trial) {
            design[j] = value;
        }
        let input_copies = Vector::from_iter(trial.iter().skip(columns.len()).copied());
        let mut response = y.clone();
        for (&j, &value) in incoming.iter().zip(&input_copies) {
            response[j] = value;
        }
        for (&j, value) in outputs.iter().zip(s.response(d, &design, &response)?) {
            response[j] = value;
        }
        let terms = s.terms(&design, &response, Some(d))?;
        let copies = s
            .shared
            .iter()
            .map(|&j| scaled_difference(design[j], x[j], s.p.design_scales[j]));
        let sent = outgoing
            .iter()
            .map(|&j| scaled_difference(y[j], response[j], s.p.output_scales[j]));
        let received = incoming
            .iter()
            .zip(&input_copies)
            .map(|(&j, &value)| scaled_difference(value, y[j], s.p.output_scales[j]));
        let mismatch = Vector::from_iter(copies.chain(sent).chain(received));
        let penalty: f64 = mismatch
            .iter()
            .map(|&error| parameters.penalty(error))
            .sum();
        if !penalty.is_finite() || !(terms.cost + penalty).is_finite() {
            return Err(s.fail("penalty_range"));
        }
        Ok(Local {
            design,
            input_copies,
            mismatch,
            terms,
            penalty,
        })
    };
    let optimum = s.optimize_centered(Some(d), &start, &lower, &upper, &scales, |s, z| {
        let mut local = observe(s, z)?;
        local.terms.cost += local.penalty;
        Ok(local.terms)
    })?;
    let local = observe(s, &optimum)?;
    // Keep the targets with the solver endpoint so a master probe can be replayed.
    let name = &s.p.disciplines[d].name;
    s.note(
        &format!("{name} trial targets"),
        &y.select(Axis(0), &s.coupled).to_vec(),
    );
    s.note(
        &format!("{name} trial discrepancies"),
        &local.mismatch.to_vec(),
    );
    s.note(&format!("{name} trial cost"), &[local.terms.cost]);
    s.note(&format!("{name} trial penalty"), &[local.penalty]);
    Ok(local)
}

fn master(
    s: &mut Session<'_>,
    params: Parameters,
    incoming: &[Vec<usize>],
) -> Result<(Vector, Vector, Vec<Local>)> {
    let pack = |x: &Vector, y: &Vector| {
        Vector::from_iter(
            s.shared
                .iter()
                .map(|&j| x[j])
                .chain(s.coupled.iter().map(|&j| y[j])),
        )
    };
    let start = pack(&s.x, &s.y);
    let lower = pack(&s.p.lower, &s.p.output_lower);
    let upper = pack(&s.p.upper, &s.p.output_upper);
    let mut scales = pack(&s.p.design_scales, &s.p.output_scales);
    for (i, u) in scales.iter_mut().enumerate() {
        if lower[i] != upper[i] {
            *u = params
                .unit(start[i], *u, true)
                .ok_or_else(|| s.fail("unresolved_derivative"))?;
        }
    }

    let evaluate = |s: &mut Session<'_>, z: &Vector| -> Result<_> {
        let (mut x, mut y) = (s.x.clone(), s.y.clone());
        for (&j, &v) in s.shared.iter().zip(z) {
            x[j] = v;
        }
        for (&j, &v) in s.coupled.iter().zip(z.iter().skip(s.shared.len())) {
            y[j] = v;
        }
        let locals = incoming
            .iter()
            .enumerate()
            .map(|(i, inputs)| solve_local(s, i, &x, &y, inputs, params))
            .collect::<Result<Vec<_>>>()?;
        Ok((x, y, locals))
    };

    let optimum = s.optimize_centered(None, &start, &lower, &upper, &scales, |s, z| {
        let (_, _, locals) = evaluate(s, z)?;
        let cost: f64 = locals.iter().map(|l| l.terms.cost + l.penalty).sum();
        if !cost.is_finite() {
            return Err(s.fail("penalty_range"));
        }
        Ok(Values::cost(cost))
    })?;
    evaluate(s, &optimum)
}

fn run(
    s: &mut Session<'_>,
    mut params: Parameters,
    growth: f64,
    decay: f64,
    copy_inputs: bool,
) -> Result<()> {
    if !params.weight.is_finite() || params.weight <= 0. {
        return Err(invalid("The penalty weight must be positive and finite."));
    }
    let incoming = incoming_columns(s, copy_inputs)?;
    for _ in 0..s.options.max_iterations {
        let ratio = params.barrier / params.weight;
        if !params.weight.is_finite() || (decay < 1. && !(ratio.is_finite() && ratio > 0.)) {
            return s.stop("penalty_range");
        }
        s.note("penalty weight", &[params.weight]);
        if decay < 1. {
            s.note("barrier", &[params.barrier]);
        }
        let (mut x, mut y, locals) = master(s, params, &incoming)?;
        let mut error = 0.0_f64;
        for (d, local) in locals.iter().enumerate() {
            for j in s.local(d) {
                x[j] = local.design[j];
            }
            let outputs = s.outputs(d);
            if outputs.iter().any(|j| !s.coupled.contains(j)) {
                // A private output has no target. Recompute it at the shared design.
                for (&j, v) in outputs.iter().zip(s.response(d, &x, &y)?) {
                    if !s.coupled.contains(&j) {
                        y[j] = v;
                    }
                }
            }
            let name = s.p.disciplines[d].name.clone();
            let copies: Vec<_> = s.shared.iter().map(|&j| local.design[j]).collect();
            let gaps = local.mismatch.to_vec();
            error = gaps.iter().fold(error, |a, b| a.max(b.abs()));
            s.note(&format!("{name} local cost"), &[local.terms.cost]);
            s.note(&format!("{name} penalty"), &[local.penalty]);
            s.note(&format!("{name} shared copies"), &copies);
            if !local.input_copies.is_empty() {
                s.note(
                    &format!("{name} input copies"),
                    &local.input_copies.to_vec(),
                );
            }
            s.note(&format!("{name} discrepancies"), &gaps);
            if params.barrier > 0. {
                let (slack, excess): (Vec<_>, Vec<_>) =
                    gaps.iter().map(|&v| params.elastic(v)).unzip();
                s.note(&format!("{name} slack"), &slack);
                s.note(&format!("{name} excess"), &excess);
            }
        }
        let cost: f64 = locals.iter().map(|l| l.terms.cost).sum();
        let penalty: f64 = locals.iter().map(|l| l.penalty).sum();
        s.note("local cost", &[cost]);
        s.note("penalty", &[penalty]);
        s.note("master value", &[cost + penalty]);
        let step = x
            .iter()
            .zip(&s.x)
            .zip(&s.p.design_scales)
            .chain(y.iter().zip(&s.y).zip(&s.p.output_scales))
            .map(|((&a, &b), &scale)| scaled_difference(a, b, scale).abs())
            .fold(0., f64::max);
        if s.check(&x, &y, step, error)? && params.barrier <= s.options.step_tolerance {
            return s.stop("converged");
        }
        params.weight *= growth;
        params.barrier *= decay;
    }
    s.stop("max_iterations")
}
