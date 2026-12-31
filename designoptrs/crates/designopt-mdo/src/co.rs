//! Collaborative optimization (CO) by independent discipline projections.
//!
//! The system chooses design values and response targets. Each discipline
//! minimizes its squared distance to this proposal within its own constraints.
//! The system then optimizes the original cost subject to agreement with
//! the projections. See Martins and Lambe, *Multidisciplinary Design
//! Optimization: A Survey of Architectures*, equations (9) and (10).
//!
//! CO1 passes each signed mismatch as two opposite inequalities. Its
//! constraints can be redundant. CO2 passes one squared distance per
//! discipline. Its gradient can vanish at agreement. Both formulations
//! require a separate check of the unsquared differences. A local solver
//! may overestimate the distance to a nonconvex feasible set.
//!
//! Continuation lets the system move along a wider feasible region before
//! it tightens the agreement bounds. Each stage costs more projections
//! and can change which local solution the system finds. All stages
//! share the work limits and the original verification tolerance.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::coordination::{Session, Values, Vector};
use crate::scaled_difference;
use designopt_core::{DesignOptError, Result};
use ndarray::Axis;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Enforce agreement separately for each design copy and response target.
///
/// The system owns the objective. Each discipline can read shared designs,
/// its own designs and incoming targets. Both [Co1] and [Co2] record each
/// projection as scaled differences in model order, shared designs first,
/// then system-visible local designs and response targets. The columns
/// index the concatenated vector of designs and outputs from zero.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Co1 {
    /// Finite nonnegative bound on each absolute scaled mismatch. Default zero.
    /// Final verification always applies the original coordination tolerance.
    pub relaxation: f64,
    /// Optional strictly decreasing finite bounds above `relaxation`.
    /// Each preliminary system solution starts the next tighter solve.
    #[serde(default)]
    pub relaxation_schedule: Vec<f64>,
}

/// Enforce agreement through the sum of squared mismatches in each discipline.
///
/// See [Co1] for ownership rules and recorded projections.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Co2 {
    /// Finite nonnegative bound on each minimized squared distance. Default zero.
    /// Final verification always checks the unsquared mismatches.
    pub relaxation: f64,
    /// Optional strictly decreasing finite bounds above `relaxation`.
    /// Each preliminary system solution starts the next tighter solve.
    #[serde(default)]
    pub relaxation_schedule: Vec<f64>,
}

pub(crate) fn run_co1(s: &mut Session<'_>, options: &Co1) -> Result<()> {
    coordinate(
        s,
        Agreement::Components,
        options.relaxation,
        &options.relaxation_schedule,
    )
}

pub(crate) fn run_co2(s: &mut Session<'_>, options: &Co2) -> Result<()> {
    coordinate(
        s,
        Agreement::Squared,
        options.relaxation,
        &options.relaxation_schedule,
    )
}

#[derive(Clone, Copy)]
enum Agreement {
    Components,
    Squared,
}

struct Block {
    discipline: usize,
    variables: Vec<usize>,
    copies: Vec<usize>,
    private: Vec<usize>,
    outputs: Vec<usize>,
    targets: Vec<usize>,
}

struct Layout {
    designs: Vec<usize>,
    targets: Vec<usize>,
    blocks: Vec<Block>,
}

impl Layout {
    fn new(s: &Session<'_>) -> Result<Self> {
        let p = s.p;
        if p.objectives.is_empty() || s.owners.objectives.iter().any(Option::is_some) {
            return Err(DesignOptError::InvalidInput(
                "Collaborative optimization needs system-owned objectives.".into(),
            ));
        }
        let nx = s.x.len();
        let mut designs: BTreeSet<_> = s.shared.iter().copied().collect();
        let mut targets: BTreeSet<_> = s.coupled.iter().copied().collect();
        let mut used: Vec<BTreeSet<_>> = p
            .disciplines
            .iter()
            .map(|d| d.inputs.iter().copied().collect())
            .collect();

        // A system term may reference a local design. Only that design
        // then needs a system copy. Any externally read output needs a target.
        for (term, &owner) in p
            .objectives
            .iter()
            .zip(&s.owners.objectives)
            .chain(p.inequalities.iter().zip(&s.owners.inequalities))
            .chain(p.equalities.iter().zip(&s.owners.equalities))
        {
            for &i in &term.inputs {
                if let Some(d) = owner {
                    used[d].insert(i);
                } else if i < nx {
                    designs.insert(i);
                }
                if i >= nx && !owner.is_some_and(|d| p.disciplines[d].outputs.contains(&i)) {
                    targets.insert(i - nx);
                }
            }
        }

        let mut blocks = Vec::new();
        for (d, inputs) in used.iter().enumerate() {
            let local = s.local(d);
            if inputs
                .range(..nx)
                .any(|i| !s.shared.contains(i) && !local.contains(i))
            {
                return Err(DesignOptError::InvalidInput(format!(
                    "{} reads a design owned by another discipline.",
                    p.disciplines[d].name
                )));
            }
            let mut variables: Vec<_> = s
                .shared
                .iter()
                .copied()
                .filter(|i| inputs.contains(i))
                .collect();
            variables.extend_from_slice(&local);
            let outputs = s.outputs(d);
            blocks.push(Block {
                discipline: d,
                copies: variables
                    .iter()
                    .copied()
                    .filter(|i| designs.contains(i))
                    .collect(),
                private: local.into_iter().filter(|i| !designs.contains(i)).collect(),
                variables,
                targets: outputs
                    .iter()
                    .copied()
                    .filter(|i| targets.contains(i))
                    .collect(),
                outputs,
            });
        }
        Ok(Self {
            designs: designs.into_iter().collect(),
            targets: targets.into_iter().collect(),
            blocks,
        })
    }

    fn pack(&self, x: &Vector, y: &Vector) -> Vector {
        Vector::from_iter(
            self.designs
                .iter()
                .map(|&i| x[i])
                .chain(self.targets.iter().map(|&i| y[i])),
        )
    }
}

impl Block {
    fn project(&self, s: &mut Session<'_>, x: &mut Vector, y: &Vector) -> Result<Vector> {
        let d = self.discipline;
        let idx = &self.variables;
        let lower = s.p.lower.select(Axis(0), idx);
        let upper = s.p.upper.select(Axis(0), idx);
        let scales = s.p.design_scales.select(Axis(0), idx);
        let start = Vector::from_iter(
            idx.iter()
                .enumerate()
                .map(|(i, &j)| x[j].clamp(lower[i], upper[i])),
        );

        // Only the local designs vary. All incoming responses are frozen.
        let evaluate = |s: &mut Session<'_>, point: &Vector| -> Result<_> {
            let mut trial = x.clone();
            for (&i, &v) in idx.iter().zip(point) {
                trial[i] = v;
            }
            let mut values = y.clone();
            let response = s.response(d, &trial, y)?;
            for (&i, &v) in self.outputs.iter().zip(&response) {
                values[i] = v;
            }
            let gap = Vector::from_iter(
                self.copies
                    .iter()
                    .map(|&i| scaled_difference(trial[i], x[i], s.p.design_scales[i]))
                    .chain(
                        self.targets
                            .iter()
                            .map(|&i| scaled_difference(values[i], y[i], s.p.output_scales[i])),
                    ),
            );
            Ok((trial, values, gap))
        };

        let optimum = s.optimize(Some(d), &start, &lower, &upper, &scales, |s, point| {
            let (trial, values, gap) = evaluate(s, point)?;
            let mut terms = s.terms(&trial, &values, Some(d))?;
            terms.cost = gap.dot(&gap);
            Ok(terms)
        })?;
        let (trial, _, gap) = evaluate(s, &optimum)?;
        let name = &s.p.disciplines[d].name;
        let columns: Vec<_> = self
            .copies
            .iter()
            .map(|&i| i as f64)
            .chain(self.targets.iter().map(|&i| (x.len() + i) as f64))
            .collect();
        s.note(&format!("projection_columns:{name}"), &columns);
        s.note(&format!("projection:{name}"), &gap.to_vec());
        for &i in &self.private {
            x[i] = trial[i];
        }
        Ok(gap)
    }
}

fn coordinate(
    s: &mut Session<'_>,
    agreement: Agreement,
    relaxation: f64,
    schedule: &[f64],
) -> Result<()> {
    if !relaxation.is_finite() || relaxation < 0. {
        return Err(DesignOptError::InvalidInput(
            "CO relaxation must be finite and nonnegative.".into(),
        ));
    }
    let mut previous = f64::INFINITY;
    for &bound in schedule {
        if !bound.is_finite() || bound >= previous || bound <= relaxation {
            return Err(DesignOptError::InvalidInput(
                "Preliminary CO bounds must decrease and exceed the final relaxation.".into(),
            ));
        }
        previous = bound;
    }
    let layout = Layout::new(s)?;
    let (x0, y0) = (s.x.clone(), s.y.clone());
    let mut start = layout.pack(&x0, &y0);
    let lower = layout.pack(&s.p.lower, &s.p.output_lower);
    let upper = layout.pack(&s.p.upper, &s.p.output_upper);
    let scales = layout.pack(&s.p.design_scales, &s.p.output_scales);
    if start
        .iter()
        .enumerate()
        .any(|(i, x)| !(lower[i]..=upper[i]).contains(x))
    {
        return Err(DesignOptError::InvalidInput(
            "Initial CO targets exceed their bounds.".into(),
        ));
    }

    let mut verified = false;
    for &bound in schedule.iter().chain(std::iter::once(&relaxation)) {
        let mut last: Option<(Vector, bool)> = None;
        let system = |s: &mut Session<'_>,
                      point: &Vector,
                      last: &mut Option<(Vector, bool)>|
         -> Result<Values> {
            let (mut x, mut y) = (x0.clone(), y0.clone());
            for (&i, &v) in layout.designs.iter().zip(point) {
                x[i] = v;
            }
            for (&i, &v) in layout
                .targets
                .iter()
                .zip(point.iter().skip(layout.designs.len()))
            {
                y[i] = v;
            }

            let mut terms = s.terms(&x, &y, None)?;
            let mut inequalities = terms.inequalities.to_vec();
            let mut distances = Vec::new();
            let mut mismatch = 0.0_f64;
            for block in &layout.blocks {
                let gap = block.project(s, &mut x, &y)?;
                let squared = gap.dot(&gap);
                distances.push(squared);
                mismatch = gap.iter().map(|v| v.abs()).fold(mismatch, f64::max);
                match agreement {
                    Agreement::Components => {
                        inequalities.extend(gap.iter().map(|g| g - bound));
                        inequalities.extend(gap.iter().map(|g| -g - bound));
                    }
                    Agreement::Squared => inequalities.push(squared - bound),
                }
            }
            terms.inequalities = inequalities.into();
            s.note("relaxation", &[bound]);
            s.note("system_cost", &[terms.cost]);
            s.note("squared_distances", &distances);

            // Private outputs belong to the system design at verification,
            // even if a projection changed a shared copy.
            for block in &layout.blocks {
                if block.targets.len() < block.outputs.len() {
                    let response = s.response(block.discipline, &x, &y)?;
                    for (&i, &v) in block.outputs.iter().zip(&response) {
                        if !block.targets.contains(&i) {
                            y[i] = v;
                        }
                    }
                }
            }
            let previous = last.as_ref().map_or(&start, |(p, _)| p);
            let step = point
                .iter()
                .enumerate()
                .map(|(i, &value)| scaled_difference(value, previous[i], scales[i]).abs())
                .fold(0., f64::max);
            let verified = s.check(&x, &y, step, mismatch)?;
            *last = Some((point.clone(), verified));
            Ok(terms)
        };

        let (optimum, success) =
            s.optimize_trial(None, &start, &lower, &upper, &scales, |s, z| {
                s.system_trial()?;
                system(s, z, &mut last)
            })?;
        if last.as_ref().is_none_or(|(z, _)| *z != optimum) {
            system(s, &optimum, &mut last)?;
        }
        if !success {
            return s.stop("subproblem_failed");
        }
        start = optimum;
        verified = last.is_some_and(|(_, ok)| ok);
    }
    s.stop(if verified {
        "converged"
    } else {
        "verification_failed"
    })
}
