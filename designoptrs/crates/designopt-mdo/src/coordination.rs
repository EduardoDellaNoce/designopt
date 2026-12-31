//! Coordinate optimizers around one physical model.
//!
//! An assignment gives each design component and term to the system or
//! one discipline. Each method decides which quantities to copy and how
//! to reconcile them. Local convergence alone does not establish feasibility.
//! The system checks both the submitted and cost-bearing responses when a
//! small feedback discrepancy could be amplified by another evaluation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    AnalysisOptions, Distributed, HistoryOptions, ModelRecord, Problem, SubproblemSolver, Term,
    Work, scaled_difference,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, Axis, Slice, concatenate};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

pub(crate) type Vector = Array1<f64>;

/// Ownership in model order. None denotes the system. Indices start at zero.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decomposition {
    /// One owner per scalar design component.
    pub designs: Vec<Option<usize>>,
    /// One owner per objective term.
    pub objectives: Vec<Option<usize>>,
    /// One owner per inequality term.
    pub inequalities: Vec<Option<usize>>,
    /// One owner per equality term.
    pub equalities: Vec<Option<usize>>,
}
impl Decomposition {
    /// Assign every design and term to the system.
    pub fn shared(p: &Problem) -> Self {
        Self {
            designs: vec![None; p.initial_design.len()],
            objectives: vec![None; p.objectives.len()],
            inequalities: vec![None; p.inequalities.len()],
            equalities: vec![None; p.equalities.len()],
        }
    }
    fn validate(&self, p: &Problem) -> Result<()> {
        for (owners, n) in [
            (&self.designs, p.initial_design.len()),
            (&self.objectives, p.objectives.len()),
            (&self.inequalities, p.inequalities.len()),
            (&self.equalities, p.equalities.len()),
        ] {
            if owners.len() != n || owners.iter().flatten().any(|&i| i >= p.disciplines.len()) {
                return Err(invalid(
                    "Check the assignment dimensions and discipline indices.",
                ));
            }
        }
        Ok(())
    }
}

/// Controls for the system and local optimizers.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CoordinationOptions {
    /// Positive sweep limit. Default 30.
    pub max_iterations: usize,
    /// Positive limit for distinct system trials in nested optimizations. Default 30.
    pub max_system_evaluations: usize,
    /// Nonnegative threshold for a coordination step. Default 1e-6.
    pub step_tolerance: f64,
    /// Nonnegative feasibility and agreement threshold. Default 1e-6.
    pub tolerance: f64,
    /// Total discipline rows including local probes and system verification.
    pub max_discipline_rows: Option<usize>,
    /// Coupled analysis controls for methods that require equilibrium.
    pub analysis: AnalysisOptions,
    /// Sweep and evaluation retention.
    pub history_options: HistoryOptions,
    /// Solver for replaceable system optimizations.
    pub system_solver: SubproblemSolver,
    /// Solver overrides by discipline name.
    pub discipline_solvers: BTreeMap<String, SubproblemSolver>,
}
impl Default for CoordinationOptions {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            max_system_evaluations: 30,
            step_tolerance: 1e-6,
            tolerance: 1e-6,
            max_discipline_rows: None,
            analysis: Default::default(),
            history_options: Default::default(),
            system_solver: Default::default(),
            discipline_solvers: Default::default(),
        }
    }
}

/// Responses of a scalar minimization problem.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Values {
    /// Scalar cost to minimize.
    pub cost: f64,
    /// Positive entries violate requirements.
    pub inequalities: Array1<f64>,
    /// Signed equality residuals.
    pub equalities: Array1<f64>,
}
impl Values {
    /// A cost without constraints.
    pub fn cost(cost: f64) -> Self {
        Self {
            cost,
            inequalities: Array1::zeros(0),
            equalities: Array1::zeros(0),
        }
    }
    /// Largest positive inequality or absolute equality residual.
    pub fn violation(&self) -> f64 {
        self.inequalities
            .iter()
            .copied()
            .chain(self.equalities.iter().map(|x| x.abs()))
            .fold(0., |a, b| {
                if b.is_finite() {
                    a.max(b)
                } else {
                    f64::INFINITY
                }
            })
    }
}

/// A method decision or a nested solver observation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordinationDecision {
    /// Role and quantity, supplied by the method.
    pub label: String,
    /// Scalars in the order stated by the method.
    #[serde(with = "crate::results::diagnostic_array")]
    pub values: Array1<f64>,
    /// Work spent through this decision.
    pub discipline_rows: usize,
}

/// A complete system check, including the values used to evaluate the cost.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordinationStep {
    /// One-based check number before thinning.
    pub number: usize,
    /// Physical design.
    pub design: Array1<f64>,
    /// Submitted response values.
    pub outputs: Array1<f64>,
    /// Computed responses used by the terms.
    pub responses: Array1<f64>,
    /// Independent check at changed feedback inputs, if needed.
    pub response_check: Option<Array1<f64>>,
    /// Sum of original objectives.
    pub objective_value: f64,
    /// Original inequality residuals.
    pub inequalities: Array1<f64>,
    /// Original equality residuals.
    pub equalities: Array1<f64>,
    /// Largest violation of an original term.
    pub violation: f64,
    /// Maximum absolute scaled agreement error, including local equations and copies.
    #[serde(with = "crate::coordination_archive::measure")]
    pub scaled_error: f64,
    /// Maximum error in copies or algorithm-specific consistency conditions.
    #[serde(with = "crate::coordination_archive::measure")]
    pub extra_error: f64,
    /// Largest scaled local equation residual.
    #[serde(with = "crate::coordination_archive::measure")]
    pub local_error: f64,
    /// Method-specific step measure. Positive infinity denotes an unavailable measure.
    #[serde(with = "crate::coordination_archive::measure")]
    pub step: f64,
    /// The design passed bounds, constraints and agreement tests.
    pub feasible: bool,
    /// Work spent through this check.
    pub discipline_rows: usize,
    /// Local solves and method decisions since the preceding check.
    pub decisions: Vec<CoordinationDecision>,
    /// Elapsed wall time from the start in seconds.
    pub elapsed_seconds: f64,
}

/// Verified system evidence for a distributed solve.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordinationResult {
    /// Method and method-specific settings.
    pub architecture: Distributed,
    /// Original variable and term assignments.
    pub decomposition: Decomposition,
    /// Solver and recording options.
    pub options: CoordinationOptions,
    /// Physical model connections and design bounds.
    pub model: ModelRecord,
    /// Ordered design labels.
    pub design_names: Vec<String>,
    /// Ordered response labels.
    pub output_names: Vec<String>,
    /// Physical design scales.
    pub design_scales: Array1<f64>,
    /// Starting response vector.
    pub initial_outputs: Array1<f64>,
    /// True only after a method converges and the last system check passes.
    pub success: bool,
    /// Stop reason. Only `converged` indicates success.
    ///
    /// The `max_iterations`, `max_system_evaluations` and `max_discipline_rows`
    /// limits preserve completed checks. A `subproblem_failed` stop means a
    /// nested optimization failed. The decisions identify its solver.
    /// A `local_solve_failed` or `analysis_failed` stop identifies an equation
    /// solve that did not converge. See the architecture for other stops.
    pub status: String,
    /// Feasibility at the last completed exchange. None before any check.
    pub feasible: Option<bool>,
    /// Last completed exchange, if any.
    pub final_observation: Option<CoordinationStep>,
    /// Earliest feasible check, independent of history retention.
    pub first_feasible: Option<CoordinationStep>,
    /// Least costly feasible check, including probes.
    pub best_feasible: Option<CoordinationStep>,
    /// Retained checks in evaluation order.
    pub history: Vec<CoordinationStep>,
    /// Decisions after the last complete exchange.
    pub pending: Vec<CoordinationDecision>,
    /// Uncached system solver trials.
    pub system_evaluations: usize,
    /// Discipline sample and call counts.
    pub work: Work,
    /// Wall time in seconds.
    pub elapsed_seconds: f64,
}
impl CoordinationResult {
    /// Physical design of the last completed check.
    pub fn design(&self) -> Option<Vector> {
        self.final_observation.as_ref().map(|v| v.design.clone())
    }
    /// Cost of the last completed check.
    pub fn objective_value(&self) -> Option<f64> {
        self.final_observation.as_ref().map(|v| v.objective_value)
    }
}

pub(crate) struct Session<'a> {
    pub p: &'a Problem,
    pub owners: &'a Decomposition,
    pub options: &'a CoordinationOptions,
    pub x: Vector,
    pub y: Vector,
    pub shared: Vec<usize>,
    pub coupled: Vec<usize>,
    pub work: Work,
    pub history: Vec<CoordinationStep>,
    pub tolerance: f64,
    pending: Vec<CoordinationDecision>,
    status: Option<String>,
    started: Instant,
    system_evaluations: usize,
    last: Option<CoordinationStep>,
    first: Option<CoordinationStep>,
    best: Option<CoordinationStep>,
}
fn invalid(s: &str) -> DesignOptError {
    DesignOptError::InvalidInput(s.into())
}
impl Session<'_> {
    pub fn local(&self, d: usize) -> Vec<usize> {
        self.owners
            .designs
            .iter()
            .enumerate()
            .filter_map(|(i, &o)| (o == Some(d)).then_some(i))
            .collect()
    }
    pub fn outputs(&self, d: usize) -> Vec<usize> {
        self.p.disciplines[d]
            .outputs
            .iter()
            .map(|&j| j - self.x.len())
            .collect()
    }
    pub fn response(&mut self, d: usize, x: &Vector, y: &Vector) -> Result<Vector> {
        let row = concatenate![Axis(0), x.view(), y.view()];
        Ok(self
            .p
            .evaluate_discipline(
                d,
                row.view().insert_axis(Axis(0)),
                &mut self.work,
                &mut Array1::zeros(1),
            )?
            .row(0)
            .to_owned())
    }
    fn values(&self, x: &Vector, y: &Vector, filter: Option<Option<usize>>) -> Result<Values> {
        let row = concatenate![Axis(0), x.view(), y.view()];
        let collect = |terms: &[Term], owners: &[Option<usize>]| -> Result<Vector> {
            let mut out = Vec::new();
            for (term, &owner) in terms.iter().zip(owners) {
                if filter.is_none_or(|o| o == owner) {
                    out.extend(
                        term.evaluate(row.view().insert_axis(Axis(0)))?
                            .iter()
                            .copied(),
                    );
                }
            }
            Ok(out.into())
        };
        let cost = collect(&self.p.objectives, &self.owners.objectives)?.sum();
        if !cost.is_finite() {
            return Err(DesignOptError::Numerical(
                "Objective sum overflowed.".into(),
            ));
        }
        Ok(Values {
            cost,
            inequalities: collect(&self.p.inequalities, &self.owners.inequalities)?,
            equalities: collect(&self.p.equalities, &self.owners.equalities)?,
        })
    }
    pub fn terms(&self, x: &Vector, y: &Vector, owner: Option<usize>) -> Result<Values> {
        self.values(x, y, Some(owner))
    }
    pub fn all_terms(&self, x: &Vector, y: &Vector) -> Result<Values> {
        self.values(x, y, None)
    }
    pub fn analyze(&mut self, x: &Vector, y: &Vector) -> Result<Vector> {
        let a = crate::analysis::analyze_with_work(
            self.p,
            x.view().insert_axis(Axis(0)),
            y.view(),
            &self.options.analysis,
            &self.options.history_options,
            &mut self.work,
        )?;
        self.note(
            "Feedback sweeps and scaled error",
            &[a.sweeps[0] as f64, a.scaled_error[0]],
        );
        if !a.converged[0] {
            return Err(self.fail("analysis_failed"));
        }
        Ok(a.values
            .row(0)
            .slice_axis(Axis(0), Slice::from(x.len()..))
            .to_owned())
    }
    pub fn note(&mut self, label: &str, values: &[f64]) {
        let h = self.options.history_options;
        if h.retain_evaluations && h.history_limit != Some(0) {
            self.pending.push(CoordinationDecision {
                label: label.into(),
                values: values.to_vec().into(),
                discipline_rows: self.work.total(),
            });
        }
    }
    pub fn system_trial(&mut self) -> Result<()> {
        if self.system_evaluations >= self.options.max_system_evaluations {
            return Err(self.fail("max_system_evaluations"));
        }
        self.system_evaluations += 1;
        Ok(())
    }
    pub fn stop(&mut self, status: &str) -> Result<()> {
        self.status.get_or_insert_with(|| status.into());
        Ok(())
    }
    pub fn fail(&mut self, status: &str) -> DesignOptError {
        self.status.get_or_insert_with(|| status.into());
        DesignOptError::Numerical(status.into())
    }
    fn verify(&mut self, x: &Vector, y: &Vector, error: &mut Vector) -> Result<Vector> {
        let row = concatenate![Axis(0), x.view(), y.view()];
        let mut out = Vec::new();
        for d in 0..self.p.disciplines.len() {
            let v = self.p.evaluate_discipline(
                d,
                row.view().insert_axis(Axis(0)),
                &mut self.work,
                error,
            )?;
            out.extend(v.iter().copied());
        }
        Ok(out.into())
    }
    pub fn check(&mut self, x: &Vector, y: &Vector, step: f64, extra_error: f64) -> Result<bool> {
        if x.len() != self.x.len()
            || y.len() != self.y.len()
            || x.iter().chain(y).any(|v| !v.is_finite())
            || extra_error.is_nan()
            || extra_error < 0.
            || step.is_nan()
        {
            return Err(self.fail("numerical_failure"));
        }
        let mut local = Array1::zeros(1);
        let responses = self.verify(x, y, &mut local)?;
        let scales = &self.p.output_scales;
        let discrepancy = |a: &Vector, b: &Vector| {
            a.iter()
                .zip(b)
                .zip(scales)
                .map(|((&u, &v), &scale)| scaled_difference(u, v, scale).abs())
                .fold(0., f64::max)
        };
        let mut error = discrepancy(y, &responses).max(extra_error).max(local[0]);
        let mut response_check = None;
        // A small incoming mismatch can grow after evaluating a strongly coupled model.
        if error <= self.tolerance && self.coupled.iter().any(|&i| y[i] != responses[i]) {
            let checked = self.verify(x, &responses, &mut local)?;
            error = error.max(discrepancy(&responses, &checked)).max(local[0]);
            response_check = Some(checked);
        }
        let v = self.all_terms(x, &responses)?;
        let violation = v.violation();
        let feasible = error <= self.tolerance
            && violation <= self.tolerance
            && x.iter()
                .enumerate()
                .all(|(i, z)| (self.p.lower[i]..=self.p.upper[i]).contains(z));
        let number = self.last.as_ref().map_or(1, |t| t.number + 1);
        let t = CoordinationStep {
            number,
            design: x.clone(),
            outputs: y.clone(),
            responses,
            response_check,
            objective_value: v.cost,
            inequalities: v.inequalities,
            equalities: v.equalities,
            scaled_error: error,
            extra_error,
            local_error: local[0],
            step,
            violation,
            feasible,
            discipline_rows: self.work.total(),
            decisions: std::mem::take(&mut self.pending),
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
        };
        if feasible {
            self.first.get_or_insert_with(|| t.clone());
            if self
                .best
                .as_ref()
                .is_none_or(|old| t.objective_value < old.objective_value)
            {
                self.best = Some(t.clone());
            }
        }
        self.x.assign(x);
        self.y.assign(y);
        let h = self.options.history_options;
        if h.retain_evaluations && h.history_limit != Some(0) {
            if self
                .history
                .last()
                .is_some_and(|o| o.number != 1 && !o.number.is_multiple_of(h.history_stride))
            {
                self.history.pop();
            }
            self.history.push(t.clone());
            if h.history_limit
                .is_some_and(|limit| self.history.len() > limit)
            {
                self.history.remove(0);
            }
        }
        self.last = Some(t);
        Ok(feasible)
    }
}

/// Optimize a model using one distributed architecture and ownership assignment.
///
/// Supply initial physical responses in output order. Each architecture
/// validates its own ownership requirements before its first local solve.
///
/// # Errors
/// Invalid inputs, unsupported models or callback errors. Numerical stops
/// return a result with the last completed check when available.
pub fn coordinate(
    p: &Problem,
    method: Distributed,
    owners: &Decomposition,
    initial_outputs: ArrayView1<'_, f64>,
    options: &CoordinationOptions,
) -> Result<CoordinationResult> {
    if p.objectives.is_empty() {
        return Err(invalid("Distributed optimization requires an objective."));
    }
    owners.validate(p)?;
    p.require_responses()?;
    options.history_options.validate()?;
    options.analysis.validate()?;
    options.system_solver.validate()?;
    for (name, solver) in &options.discipline_solvers {
        if !p.disciplines.iter().any(|d| d.name == *name) {
            return Err(invalid("Unknown local solver owner."));
        }
        solver.validate()?;
    }
    if options.max_iterations == 0
        || options.max_system_evaluations == 0
        || [options.tolerance, options.step_tolerance]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        || initial_outputs.len() != p.output_scales.len()
        || initial_outputs.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "Check the coordination controls and initial outputs.",
        ));
    }
    let mut session = Session {
        p,
        owners,
        options,
        x: p.initial_design.clone(),
        y: initial_outputs.to_owned(),
        shared: owners
            .designs
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.is_none().then_some(i))
            .collect(),
        coupled: p
            .coupling_columns
            .iter()
            .map(|&c| c - p.initial_design.len())
            .collect(),
        work: Work::new(p, options.max_discipline_rows),
        history: vec![],
        tolerance: options.tolerance,
        pending: vec![],
        status: None,
        started: Instant::now(),
        system_evaluations: 0,
        last: None,
        first: None,
        best: None,
    };
    let outcome = method.run(&mut session);
    let mut status = if session.work.exhausted {
        "max_discipline_rows".to_owned()
    } else if session.work.local_failure.is_some() {
        "local_solve_failed".to_owned()
    } else if let Some(reason) = session.status {
        reason
    } else {
        outcome?;
        "max_iterations".to_owned()
    };
    let feasible = session.last.as_ref().map(|v| v.feasible);
    if status == "converged" && feasible != Some(true) {
        status = "verification_failed".into();
    }
    Ok(CoordinationResult {
        architecture: method,
        decomposition: owners.clone(),
        options: options.clone(),
        model: ModelRecord::new(p, p.lower.clone(), p.upper.clone()),
        design_names: p.design_names().to_vec(),
        output_names: p.output_names().to_vec(),
        design_scales: p.design_scales.clone(),
        initial_outputs: initial_outputs.to_owned(),
        success: status == "converged",
        status,
        feasible,
        final_observation: session.last,
        first_feasible: session.first,
        best_feasible: session.best,
        history: session.history,
        pending: session.pending,
        system_evaluations: session.system_evaluations,
        work: session.work,
        elapsed_seconds: session.started.elapsed().as_secs_f64(),
    })
}
