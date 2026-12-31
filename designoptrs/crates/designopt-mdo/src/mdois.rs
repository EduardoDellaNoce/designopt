//! Multidisciplinary design optimization of independent subspaces (MDOIS).
//!
//! A coupled analysis supplies one set of incoming responses. Each discipline
//! optimizes its own variables under its own requirements with these inputs
//! frozen. The next coupled analysis combines all updates. A fixed point
//! need not be stationary for the total cost of the coupled model.
//!
//! See Martins and Lambe, *Multidisciplinary Design Optimization: A Survey
//! of Architectures*, algorithm 9 and equation (22).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::coordination::*;
use crate::scaled_difference;
use designopt_core::{DesignOptError, Result};
use ndarray::Axis;
use serde::{Deserialize, Serialize};

/// Solve independent local problems with simultaneous design updates.
///
/// Every design and term must have a discipline owner. Disciplines and terms
/// can read another discipline's responses but cannot read its designs.
/// Only local solvers apply. Leave the system solver at its default.
/// Each check records the frozen responses, full design proposal and local
/// costs at the updated equilibrium, in model order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mdois {
    /// Fraction of each proposed design step in (0, 1]. Default 1.
    /// The stopping test uses the full scaled proposal before relaxation.
    pub relaxation: f64,
}

impl Default for Mdois {
    fn default() -> Self {
        Self { relaxation: 1. }
    }
}

fn validate(s: &Session<'_>, options: &Mdois) -> Result<()> {
    if !s.options.system_solver.is_default() {
        return Err(DesignOptError::InvalidInput(
            "MDOIS has no system optimization. Configure only discipline solvers.".into(),
        ));
    }
    if !(0. < options.relaxation && options.relaxation <= 1.) {
        return Err(DesignOptError::InvalidInput(
            "MDOIS relaxation must be in (0, 1].".into(),
        ));
    }
    if !s.shared.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "MDOIS requires local designs.".into(),
        ));
    }
    let inputs_allowed = |owner: usize, inputs: &[usize]| {
        inputs
            .iter()
            .all(|&i| i >= s.x.len() || s.owners.designs[i] == Some(owner))
    };
    for (d, model) in s.p.disciplines.iter().enumerate() {
        if !inputs_allowed(d, &model.inputs) {
            return Err(DesignOptError::InvalidInput(
                "A discipline cannot read another discipline's design in MDOIS.".into(),
            ));
        }
    }
    for (terms, owners) in [
        (&s.p.objectives, &s.owners.objectives),
        (&s.p.inequalities, &s.owners.inequalities),
        (&s.p.equalities, &s.owners.equalities),
    ] {
        for (term, owner) in terms.iter().zip(owners) {
            if !owner.is_some_and(|d| inputs_allowed(d, &term.inputs)) {
                return Err(DesignOptError::InvalidInput(
                    "MDOIS requires local terms that read only their owner's designs.".into(),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn run(s: &mut Session<'_>, options: &Mdois) -> Result<()> {
    validate(s, options)?;
    let p = s.p;
    let mut x = s.x.clone();
    let mut y = s.analyze(&x, &s.y.clone())?;
    for _ in 0..s.options.max_iterations {
        let mut proposal = x.clone();
        for d in 0..p.disciplines.len() {
            let indices = s.local(d);
            let outputs = s.outputs(d);
            let optimum = s.optimize(
                Some(d),
                &x.select(Axis(0), &indices),
                &p.lower.select(Axis(0), &indices),
                &p.upper.select(Axis(0), &indices),
                &p.design_scales.select(Axis(0), &indices),
                |s, u| {
                    let mut trial = x.clone();
                    for (&j, &value) in indices.iter().zip(u) {
                        trial[j] = value;
                    }
                    let mut responses = y.clone();
                    for (&j, value) in outputs.iter().zip(s.response(d, &trial, &y)?) {
                        responses[j] = value;
                    }
                    s.terms(&trial, &responses, Some(d))
                },
            )?;
            for (&j, value) in indices.iter().zip(optimum) {
                proposal[j] = value;
            }
        }
        let step = proposal
            .iter()
            .enumerate()
            .map(|(i, &target)| scaled_difference(target, x[i], p.design_scales[i]).abs())
            .fold(0., f64::max);
        s.note("incoming", &y.to_vec());
        s.note("proposal", &proposal.to_vec());
        if options.relaxation == 1. {
            x = proposal;
        } else {
            for (i, &target) in proposal.iter().enumerate() {
                x[i] = ((1. - options.relaxation) * x[i] + options.relaxation * target)
                    .clamp(p.lower[i], p.upper[i]);
            }
        }
        y = s.analyze(&x, &y)?;
        let costs = (0..p.disciplines.len())
            .map(|d| Ok(s.terms(&x, &y, Some(d))?.cost))
            .collect::<Result<Vec<_>>>()?;
        s.note("local_costs", &costs);
        let feasible = s.check(&x, &y, step, 0.)?;
        if feasible && step <= s.options.step_tolerance {
            return s.stop("converged");
        }
    }
    s.stop("max_iterations")
}
