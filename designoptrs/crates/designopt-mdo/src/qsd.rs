//! Quasiseparable decomposition (QSD) by optimized local margins.
//!
//! The system minimizes its own cost plus a budget per discipline. Each
//! discipline maximizes a common slack on its inequalities and cost budget.
//! It must also match its outgoing targets and satisfy its equalities.
//! Nonnegative margins therefore certify that all local requirements fit
//! the proposed budgets. A fixed discipline has no design to optimize.
//! Its margin is the least scaled slack. The system enforces its equations.
//!
//! The optimal margin can change slope when the limiting requirement changes.
//! A local solver may find only a local maximum on a nonconvex subproblem.
//! See Martins and Lambe, *Multidisciplinary Design Optimization: A Survey
//! of Architectures*, algorithm 10 and equations (23) and (24).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::coordination::{Decomposition, Session, Values, Vector};
use crate::{Problem, scaled_difference};
use designopt_core::{DesignOptError, Result};
use serde::{Deserialize, Serialize};

/// Allocate objective budgets and enforce nonnegative local margins.
///
/// The system may read only shared designs and coupling targets. Each discipline
/// may also use its own local designs and responses. A proposed target can
/// make a local problem infeasible even with a large budget.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Qsd {
    /// Finite budgets in discipline order. None uses the initial local costs.
    pub initial_budgets: Option<Vec<f64>>,
    /// Positive finite margin scales in discipline order. None uses ones.
    pub objective_scales: Option<Vec<f64>>,
    /// Positive finite scales in local inequality column order. Omit system
    /// inequalities. None uses ones.
    pub inequality_scales: Option<Vec<f64>>,
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(format!("QSD: {message}"))
}

pub(crate) fn validate(p: &Problem, owners: &Decomposition, method: &Qsd) -> Result<()> {
    let count = p.disciplines.len();
    let local_count = p
        .inequalities
        .iter()
        .zip(&owners.inequalities)
        .filter(|(_, o)| o.is_some())
        .map(|(t, _)| t.width)
        .sum();
    for (name, values, width, positive) in [
        ("initial_budgets", &method.initial_budgets, count, false),
        ("objective_scales", &method.objective_scales, count, true),
        (
            "inequality_scales",
            &method.inequality_scales,
            local_count,
            true,
        ),
    ] {
        if let Some(v) = values
            && (v.len() != width || v.iter().any(|a| !a.is_finite() || (positive && *a <= 0.)))
        {
            return Err(invalid(&format!(
                "Invalid {name}. Expected {width} finite values and positive scales."
            )));
        }
    }
    let check = |inputs: &[usize], owner: Option<usize>| -> Result<()> {
        for &c in inputs {
            if c < p.initial_design.len() {
                if owners.designs[c].is_some() && owners.designs[c] != owner {
                    return Err(invalid("Only the owner can read a local design."));
                }
            } else if !p.coupling_columns.contains(&c)
                && !owner.is_some_and(|d| p.disciplines[d].outputs.contains(&c))
            {
                return Err(invalid("A nonlocal response needs a coupling target."));
            }
        }
        Ok(())
    };
    for (i, d) in p.disciplines.iter().enumerate() {
        check(&d.inputs, Some(i))?;
    }
    for (terms, assignment) in [
        (&p.objectives, &owners.objectives),
        (&p.inequalities, &owners.inequalities),
        (&p.equalities, &owners.equalities),
    ] {
        for (t, &owner) in terms.iter().zip(assignment) {
            check(&t.inputs, owner)?;
        }
    }
    Ok(())
}

struct Block {
    discipline: usize,
    local: Vec<usize>,
    outputs: Vec<usize>,
    cost_scale: f64,
    scales: Vec<f64>,
}

impl Block {
    // All incoming targets remain fixed. Local terms use fresh responses.
    fn evaluate(&self, s: &mut Session<'_>, x: &Vector, y: &Vector) -> Result<(Values, Vector)> {
        let response = s.response(self.discipline, x, y)?;
        let mut actual = y.clone();
        let mut matching = Vec::new();
        for (&c, &value) in self.outputs.iter().zip(&response) {
            actual[c] = value;
            if s.coupled.contains(&c) {
                matching.push(scaled_difference(y[c], value, s.p.output_scales[c]));
            }
        }
        let mut terms = s.terms(x, &actual, Some(self.discipline))?;
        let mut equations = terms.equalities.to_vec();
        equations.extend(matching);
        terms.equalities = equations.into();
        Ok((terms, response))
    }

    fn margin(
        &self,
        s: &mut Session<'_>,
        x: &mut Vector,
        y: &mut Vector,
        budget: f64,
        equations: &mut Vec<f64>,
    ) -> Result<(f64, f64)> {
        let n = self.local.len();
        let fixed = self.local.iter().all(|&i| s.p.lower[i] == s.p.upper[i]);
        if !fixed {
            let append = |v: &Vector, last: f64| {
                Vector::from_iter(self.local.iter().map(|&i| v[i]).chain([last]))
            };
            let start = append(x, 0.);
            let lower = append(&s.p.lower, f64::NEG_INFINITY);
            let upper = append(&s.p.upper, f64::INFINITY);
            let scales = append(&s.p.design_scales, 1.);
            let point = s.optimize(
                Some(self.discipline),
                &start,
                &lower,
                &upper,
                &scales,
                |s, point| {
                    for (&c, &v) in self.local.iter().zip(point) {
                        x[c] = v;
                    }
                    let (terms, _) = self.evaluate(s, x, y)?;
                    let margin = point[n];
                    let tightened = terms
                        .inequalities
                        .iter()
                        .zip(&self.scales)
                        .map(|(&g, &scale)| g + scale * margin)
                        .chain([terms.cost - budget + self.cost_scale * margin]);
                    Ok(Values {
                        cost: -margin,
                        inequalities: Vector::from_iter(tightened),
                        equalities: terms.equalities,
                    })
                },
            )?;
            for (&c, &v) in self.local.iter().zip(&point) {
                x[c] = v;
            }
        }

        // Recompute the limiting slack at the submitted design. This is the
        // exact margin for a fixed discipline and checks a numerical optimum.
        let (terms, response) = self.evaluate(s, x, y)?;
        if fixed {
            let name = &s.p.disciplines[self.discipline].name;
            s.note(
                &format!("fixed_equations:{name}"),
                &terms.equalities.to_vec(),
            );
            equations.extend(terms.equalities.iter().copied());
        }
        for (&c, &v) in self.outputs.iter().zip(&response) {
            if !s.coupled.contains(&c) {
                y[c] = v;
            }
        }
        let margin = terms
            .inequalities
            .iter()
            .zip(&self.scales)
            .map(|(&g, &scale)| scaled_difference(0., g, scale))
            .fold(
                scaled_difference(budget, terms.cost, self.cost_scale),
                f64::min,
            );
        if !margin.is_finite() {
            return Err(DesignOptError::Numerical(
                "QSD margin exceeds the supported range.".into(),
            ));
        }
        Ok((terms.cost, margin))
    }
}

pub(crate) fn run(s: &mut Session<'_>, method: &Qsd) -> Result<()> {
    validate(s.p, s.owners, method)?;
    let x0 = s.x.clone();
    let y0 = s.y.clone();
    if s.coupled
        .iter()
        .any(|&c| !(s.p.output_lower[c]..=s.p.output_upper[c]).contains(&y0[c]))
    {
        return Err(invalid("Starting targets must be inside their bounds."));
    }
    let count = s.p.disciplines.len();
    let mut blocks: Vec<_> = (0..count)
        .map(|d| Block {
            discipline: d,
            local: s.local(d),
            outputs: s.outputs(d),
            cost_scale: method.objective_scales.as_ref().map_or(1., |v| v[d]),
            scales: Vec::new(),
        })
        .collect();
    let mut j = 0;
    for (t, owner) in s.p.inequalities.iter().zip(&s.owners.inequalities) {
        if let Some(d) = *owner {
            for _ in 0..t.width {
                blocks[d]
                    .scales
                    .push(method.inequality_scales.as_ref().map_or(1., |v| v[j]));
                j += 1;
            }
        }
    }
    let budgets = match &method.initial_budgets {
        Some(b) => b.clone(),
        None => blocks
            .iter()
            .map(|b| Ok(b.evaluate(s, &x0, &y0)?.0.cost))
            .collect::<Result<Vec<_>>>()?,
    };
    let pack = |x: &Vector, y: &Vector, b: Vec<f64>| {
        Vector::from_iter(
            s.shared
                .iter()
                .map(|&i| x[i])
                .chain(s.coupled.iter().map(|&i| y[i]))
                .chain(b),
        )
    };
    let initial = pack(&x0, &y0, budgets);
    let lower = pack(
        &s.p.lower,
        &s.p.output_lower,
        vec![f64::NEG_INFINITY; count],
    );
    let upper = pack(&s.p.upper, &s.p.output_upper, vec![f64::INFINITY; count]);
    let scales = pack(&s.p.design_scales, &s.p.output_scales, vec![1.; count]);
    let mut last: Option<(Vector, bool)> = None;
    let system = |s: &mut Session<'_>,
                  point: &Vector,
                  last: &mut Option<(Vector, bool)>|
     -> Result<Values> {
        let (mut x, mut y) = (x0.clone(), y0.clone());
        for (&c, &v) in s.shared.iter().zip(point) {
            x[c] = v;
        }
        for (&c, &v) in s.coupled.iter().zip(point.iter().skip(s.shared.len())) {
            y[c] = v;
        }
        let budgets = point
            .iter()
            .skip(s.shared.len() + s.coupled.len())
            .copied()
            .collect::<Vec<_>>();
        let terms = s.terms(&x, &y, None)?;
        let mut equations = terms.equalities.to_vec();
        let mut margins = Vec::with_capacity(count);
        let mut costs = Vec::with_capacity(count);
        for (block, &budget) in blocks.iter().zip(&budgets) {
            let (cost, margin) = block.margin(s, &mut x, &mut y, budget, &mut equations)?;
            costs.push(cost);
            margins.push(margin);
        }
        let cost = terms.cost + budgets.iter().sum::<f64>();
        s.note("budgets", &budgets);
        s.note("local_costs", &costs);
        s.note("margins", &margins);
        s.note(
            "minimum_margin",
            &[margins.iter().copied().fold(f64::INFINITY, f64::min)],
        );
        s.note("system_cost", &[cost]);
        let mut inequalities = terms.inequalities.to_vec();
        inequalities.extend(margins.iter().map(|m| -m));
        // Feasibility concerns the physical design. A proposed budget can
        // still be too tight, so test the system constraints separately.
        let previous = last.as_ref().map_or(&initial, |(p, _)| p);
        let step = point
            .iter()
            .enumerate()
            .map(|(i, &v)| scaled_difference(v, previous[i], scales[i]).abs())
            .fold(0., f64::max);
        let checked = s.check(&x, &y, step, 0.)?;
        let values = Values {
            cost,
            inequalities: inequalities.into(),
            equalities: equations.into(),
        };
        *last = Some((point.clone(), checked && values.violation() <= s.tolerance));
        Ok(values)
    };
    let (optimum, success) =
        s.optimize_trial(None, &initial, &lower, &upper, &scales, |s, p| {
            s.system_trial()?;
            system(s, p, &mut last)
        })?;
    if last.as_ref().is_none_or(|(p, _)| *p != optimum) {
        system(s, &optimum, &mut last)?;
    }
    s.stop(if !success {
        "subproblem_failed"
    } else if last.is_some_and(|(_, ok)| ok) {
        "converged"
    } else {
        "verification_failed"
    })
}
