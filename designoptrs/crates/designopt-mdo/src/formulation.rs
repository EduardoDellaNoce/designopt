//! Assemble one monolithic formulation over the physical model.
//!
//! The optimizer uses design variables divided by their scales. Response
//! variables retain their physical units. A target replaces the incoming
//! quantity only when a discipline runs. Objective and constraint terms
//! always see the responses at the current design. Equality rows are ordered
//! as original equalities, governing residuals and target consistency.
//!
//! Full-state formulations use the supplied governing equations directly.
//! For an explicit model, declaring it algebraic makes output minus the
//! function value its governing equation. Reduced methods solve for the
//! responses before evaluating costs and constraints.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    AnalysisAttempt, AnalysisOptions, AnalysisResult, Architecture, Derivatives, HistoryOptions,
    MdoResult, Observation, Problem, Term, Work, analysis::analyze_with_work, derivatives,
    scaled_difference,
};
use designopt_core::{DesignOptError, Result};
use designopt_point::{
    PointBounds,
    constrained::{ConstrainedOptimizationResult, SqpHessian, SqpOptions},
};
use ndarray::{Array1, ArrayView1, Axis, Slice};
use std::time::Instant;

/// Numerical controls for one solve. The default uses cold analyses and numerical derivatives.
#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// Sequential quadratic programming options. The default uses damped BFGS curvature.
    pub sqp: SqpOptions,
    /// Use declared partial derivatives for both cost and constraint rows.
    pub analytical: bool,
    /// Finite nonnegative bound on original violations and scaled agreement. Default 1e-6.
    pub tolerance: f64,
    /// Total discipline samples, including derivative probes. None leaves work unlimited.
    pub max_discipline_rows: Option<usize>,
    /// Inner feedback settings for the multidisciplinary feasible formulation.
    pub analysis: AnalysisOptions,
    /// Thinning and retention of trial and sweep records.
    pub history_options: HistoryOptions,
    /// Start from the last successful feedback solution. This may select another equilibrium.
    pub warm_start: bool,
    /// Retry a failed feedback solve once from the original values, at equal or tighter tolerance.
    pub fallback: Option<AnalysisOptions>,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            sqp: SqpOptions {
                hessian: SqpHessian::DampedBfgs,
                ..Default::default()
            },
            analytical: false,
            tolerance: 1e-6,
            max_discipline_rows: None,
            analysis: AnalysisOptions::default(),
            history_options: HistoryOptions::default(),
            warm_start: false,
            fallback: None,
        }
    }
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

impl Architecture {
    fn full(self) -> bool {
        matches!(self, Self::Sand | Self::Aao)
    }
    fn targets(self) -> bool {
        matches!(self, Self::Idf | Self::Aao)
    }
}

fn terms(model: &[Term], values: &Array1<f64>) -> Result<Array1<f64>> {
    let mut row = Vec::new();
    for term in model {
        let v = term.evaluate(values.view().insert_axis(Axis(0)))?;
        row.extend(v.iter().copied());
    }
    Ok(row.into())
}

fn maximum(values: &Array1<f64>) -> f64 {
    values.iter().map(|v| v.abs()).fold(0., f64::max)
}

/// A model, its packed variables, and a single solve's work and cache.
pub struct Formulation<'a> {
    p: &'a Problem,
    method: Architecture,
    opts: SolveOptions,
    start: Array1<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
    bounds: PointBounds,
    initial_outputs: Array1<f64>,
    work: Work,
    history: Vec<Observation>,
    attempts: Vec<AnalysisAttempt>,
    evaluations: usize,
    hits: usize,
    last: Option<Observation>,
    partials: Option<Derivatives>,
    first: Option<Observation>,
    best: Option<Observation>,
    failed: Option<AnalysisResult>,
    started: Instant,
}

impl<'a> Formulation<'a> {
    /// Prepare a problem without calling any model functions.
    ///
    /// Supply finite initial outputs in discipline order. Only coordinates used
    /// as optimizer variables must be inside their output bounds.
    ///
    /// # Errors
    /// Invalid dimensions, controls, scales, missing derivatives or incomplete equations.
    pub fn new(
        p: &'a Problem,
        method: Architecture,
        initial_outputs: ArrayView1<'_, f64>,
        options: &SolveOptions,
    ) -> Result<Self> {
        if p.objectives.is_empty() {
            return Err(invalid("Optimization needs an objective."));
        }
        if !options.tolerance.is_finite() || options.tolerance < 0. {
            return Err(invalid("Invalid constraint tolerance."));
        }
        options.history_options.validate()?;
        options.analysis.validate()?;
        if method != Architecture::Mdf
            && (options.warm_start
                || options.fallback.is_some()
                || options.analysis != AnalysisOptions::default())
        {
            return Err(invalid("Feedback settings require MDF."));
        }
        if let Some(retry) = options.fallback {
            retry.validate()?;
            if retry.tolerance > options.analysis.tolerance {
                return Err(invalid("A retry cannot loosen the feedback tolerance."));
            }
        }
        if method.full()
            && p.disciplines
                .iter()
                .any(|d| !d.algebraic && !d.has_residual())
        {
            return Err(invalid(
                "Declare each governing equation with algebraic or residual for SAND or AAO.",
            ));
        }
        if !method.full() {
            p.require_responses()?;
        }
        if options.analytical {
            crate::derivatives::require_jacobians(p, method.full())?;
        }
        if initial_outputs.len() != p.output_scales.len()
            || !initial_outputs.iter().all(|v| v.is_finite())
        {
            return Err(invalid(
                "Supply one finite initial value per output component.",
            ));
        }
        let n = p.initial_design.len();
        let mut start = p.initial_design.to_vec();
        let mut lower = p.lower.to_vec();
        let mut upper = p.upper.to_vec();
        if method.full() {
            start.extend(initial_outputs.iter().chain(&p.initial_states));
            lower.extend(p.output_lower.iter().chain(&p.state_lower));
            upper.extend(p.output_upper.iter().chain(&p.state_upper));
        }
        if method.targets() {
            for &c in &p.coupling_columns {
                start.push(initial_outputs[c - n]);
                lower.push(p.output_lower[c - n]);
                upper.push(p.output_upper[c - n]);
            }
        }
        let mut lo = lower.clone();
        let mut hi = upper.clone();
        for i in 0..start.len() {
            let x = start[i];
            if !(lower[i]..=upper[i]).contains(&x) {
                return Err(invalid("Initial point outside bounds."));
            }
            if i >= n {
                continue;
            }
            let scale = p.design_scales[i];
            start[i] /= scale;
            lo[i] /= scale;
            hi[i] /= scale;
            if !start[i].is_finite()
                || (lower[i].is_finite() && !lo[i].is_finite())
                || (upper[i].is_finite() && !hi[i].is_finite())
                || (x != lower[i] && start[i] == lo[i])
                || (x != upper[i] && start[i] == hi[i])
                || (x != 0. && start[i] == 0.)
            {
                return Err(invalid(
                    "The scaled design cannot represent its start and bounds.",
                ));
            }
        }
        Ok(Self {
            p,
            method,
            opts: options.clone(),
            start: start.into(),
            lower: lower.into(),
            upper: upper.into(),
            bounds: PointBounds::new(lo.into(), hi.into())?,
            initial_outputs: initial_outputs.to_owned(),
            work: Work::new(p, options.max_discipline_rows),
            history: Vec::new(),
            attempts: Vec::new(),
            evaluations: 0,
            hits: 0,
            last: None,
            partials: None,
            first: None,
            best: None,
            failed: None,
            started: Instant::now(),
        })
    }

    /// Initial packed point in solver coordinates.
    pub fn initial_point(&self) -> &Array1<f64> {
        &self.start
    }
    /// Closed bounds in solver coordinates.
    pub fn bounds(&self) -> &PointBounds {
        &self.bounds
    }
    /// Actual discipline work including interrupted attempts.
    pub fn work(&self) -> &Work {
        &self.work
    }
    /// Number of inequalities and equalities, including generated rows.
    pub fn constraint_counts(&self) -> (usize, usize) {
        let count = |terms: &[Term]| terms.iter().map(|t| t.width).sum::<usize>();
        (
            count(&self.p.inequalities),
            count(&self.p.equalities)
                + if self.method.full() {
                    self.p.output_scales.len() + self.p.initial_states.len()
                } else {
                    0
                }
                + if self.method.targets() {
                    self.p.coupling_columns.len()
                } else {
                    0
                },
        )
    }

    /// Convert solver coordinates to physical units, preserving exact starts and endpoints.
    ///
    /// # Errors
    /// Wrong width or an unrepresentable physical value.
    pub fn to_physical(&self, z: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        if z.len() != self.start.len() {
            return Err(invalid("Incorrect packed width."));
        }
        physical_coordinates(
            z,
            &self.p.design_scales,
            &self.p.initial_design,
            &self.lower,
            &self.upper,
        )
    }

    pub(crate) fn trial(&mut self, point: ArrayView1<'_, f64>) -> Result<&Observation> {
        let x = self.to_physical(point)?;
        self.evaluate(x.view())
    }

    fn coupled(&mut self, design: ArrayView1<'_, f64>) -> Result<AnalysisResult> {
        let number = self.evaluations + 1;
        let history = self.opts.history_options;
        let warm =
            self.opts.warm_start && self.last.is_some() && self.p.groups.iter().any(|g| g.cyclic());
        let mut seed = if warm {
            self.last
                .as_ref()
                .unwrap()
                .values
                .slice_axis(Axis(0), Slice::from(design.len()..))
                .to_owned()
        } else {
            self.initial_outputs.clone()
        };
        let mut options = self.opts.analysis;
        let mut fallback = false;
        loop {
            let start = self.work.total();
            let attempt = analyze_with_work(
                self.p,
                design.insert_axis(Axis(0)),
                seed.view(),
                &options,
                &history,
                &mut self.work,
            );
            if history.retain_evaluations && history.history_limit != Some(0) {
                if !fallback {
                    let stride = history.history_stride;
                    self.attempts
                        .retain(|a| a.number == 1 || a.number.is_multiple_of(stride));
                    if let Some(cap) = history.history_limit {
                        while self.attempts.iter().filter(|a| !a.fallback).count() >= cap {
                            let first = self.attempts[0].number;
                            self.attempts.retain(|a| a.number != first);
                        }
                    }
                }
                self.attempts.push(AnalysisAttempt {
                    number,
                    warm: warm && !fallback,
                    fallback,
                    initial_outputs: seed.clone(),
                    discipline_rows: self.work.total() - start,
                    analysis: attempt.as_ref().ok().cloned(),
                });
            }
            let run = attempt?;
            if run.converged[0] {
                return Ok(run);
            }
            if !fallback && let Some(retry) = self.opts.fallback {
                options = retry;
                seed = self.initial_outputs.clone();
                fallback = true;
                continue;
            }
            self.failed = Some(run);
            return Err(DesignOptError::Numerical(
                "Feedback analysis did not converge.".into(),
            ));
        }
    }

    /// Evaluate one physical trial without changing the model or repairing its targets.
    ///
    /// The order is designs, then responses and states for SAND and AAO, then coupling
    /// targets for IDF and AAO. A repeat at the same point reuses the last trial.
    ///
    /// # Errors
    /// Invalid packed row, model failure, failed feedback or exhausted discipline work.
    pub fn evaluate(&mut self, packed: ArrayView1<'_, f64>) -> Result<&Observation> {
        if self.work.exhausted || self.work.local_failure.is_some() || self.failed.is_some() {
            return Err(invalid("This evaluation session has stopped."));
        }
        if packed.len() != self.start.len() || !packed.iter().all(|v| v.is_finite()) {
            return Err(invalid("Supply one finite value per packed variable."));
        }
        if self.last.as_ref().is_some_and(|t| t.packed == packed) {
            self.hits += 1;
            return Ok(self.last.as_ref().unwrap());
        }
        let started = Instant::now();
        let p = self.p;
        let n = p.initial_design.len();
        let m = p.output_scales.len();
        let mut values = Array1::zeros(n + m);
        let mut scaled_governing = Array1::zeros(0);
        let mut scaled_consistency = Array1::zeros(0);
        let mut analysis = None;
        let mut local_error = Array1::zeros(1);
        if self.method == Architecture::Mdf {
            let run = self.coupled(packed.slice_axis(Axis(0), Slice::from(..n)))?;
            values.assign(&run.values.row(0));
            local_error.assign(&run.local_error);
            analysis = Some(run);
        } else {
            // In IDF and AAO only the incoming columns use the optimizer's targets.
            values
                .slice_axis_mut(Axis(0), Slice::from(..n))
                .assign(&packed.slice_axis(Axis(0), Slice::from(..n)));
            if self.method.full() {
                values.assign(&packed.slice_axis(Axis(0), Slice::from(..n + m)));
                scaled_governing = Array1::zeros(m + p.initial_states.len());
            }
            let mut inputs = values.clone();
            let offset = if self.method.full() {
                n + m + p.initial_states.len()
            } else {
                n
            };
            if self.method.targets() {
                for (j, &column) in p.coupling_columns.iter().enumerate() {
                    inputs[column] = packed[offset + j];
                }
            }
            let mut row = 0;
            for (index, d) in p.disciplines.iter().enumerate() {
                if self.method.full() {
                    self.work.reserve(index, 1)?;
                    if d.has_residual() {
                        let local = d.equation_inputs(inputs.view(), packed, n + m);
                        let raw = d.raw_residual(local.view().insert_axis(Axis(0)))?;
                        for (j, &v) in raw.row(0).iter().enumerate() {
                            scaled_governing[row + j] =
                                scaled_difference(v, 0., d.residual_scales[j]);
                        }
                    } else {
                        let response = d.evaluate(inputs.view().insert_axis(Axis(0)))?;
                        for (j, &c) in d.outputs.iter().enumerate() {
                            scaled_governing[row + j] = scaled_difference(
                                values[c],
                                response[[0, j]],
                                d.residual_scales[j],
                            );
                        }
                    }
                    row += d.residual_scales.len();
                } else {
                    let response = p.evaluate_discipline(
                        index,
                        inputs.view().insert_axis(Axis(0)),
                        &mut self.work,
                        &mut local_error,
                    )?;
                    for (j, &c) in d.outputs.iter().enumerate() {
                        values[c] = response[[0, j]];
                    }
                }
            }
            if self.method.targets() {
                scaled_consistency = Array1::from_iter(
                    p.coupling_columns
                        .iter()
                        .map(|&c| scaled_difference(inputs[c], values[c], p.output_scales[c - n])),
                );
            }
        }
        let objective_value = terms(&p.objectives, &values)?.sum();
        let inequalities = terms(&p.inequalities, &values)?;
        let equalities = terms(&p.equalities, &values)?;
        let violation = maximum(&equalities).max(inequalities.iter().copied().fold(0., f64::max));
        let scaled_error = analysis
            .as_ref()
            .map_or_else(
                || maximum(&scaled_governing).max(maximum(&scaled_consistency)),
                |a| a.scaled_error[0],
            )
            .max(local_error[0]);
        if !objective_value.is_finite() || !scaled_error.is_finite() {
            return Err(DesignOptError::Numerical(
                "Cost or scaled residual exceeds the supported range.".into(),
            ));
        }
        let bounded = packed
            .iter()
            .enumerate()
            .all(|(i, x)| (self.lower[i]..=self.upper[i]).contains(x));
        let feasible =
            bounded && scaled_error <= self.opts.tolerance && violation <= self.opts.tolerance;
        self.evaluations += 1;
        let observation = Observation {
            number: self.evaluations,
            packed: packed.to_owned(),
            values,
            objective_value,
            inequalities,
            equalities,
            scaled_governing,
            scaled_consistency,
            local_error: local_error[0],
            scaled_error,
            violation,
            feasible,
            discipline_rows: self.work.total(),
            analysis,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        };
        if feasible {
            self.first.get_or_insert_with(|| observation.clone());
            if self
                .best
                .as_ref()
                .is_none_or(|old| objective_value < old.objective_value)
            {
                self.best = Some(observation.clone());
            }
        }
        let history = self.opts.history_options;
        if history.retain_evaluations && history.history_limit != Some(0) {
            if self
                .history
                .last()
                .is_some_and(|t| t.number != 1 && !t.number.is_multiple_of(history.history_stride))
            {
                self.history.pop();
            }
            self.history.push(observation.clone());
            if history
                .history_limit
                .is_some_and(|cap| self.history.len() > cap)
            {
                self.history.remove(0);
            }
        }
        self.partials = None;
        Ok(self.last.insert(observation))
    }

    pub(crate) fn solver_derivatives(&mut self, point: ArrayView1<'_, f64>) -> Result<Derivatives> {
        self.trial(point)?;
        if let Some(d) = &self.partials {
            return Ok(d.clone());
        }
        let trial = self.last.as_ref().unwrap();
        let mut partials = derivatives(
            self.p,
            self.method,
            trial.packed.view(),
            trial.values.view(),
            &mut self.work,
        )?;
        for (i, &unit) in self.p.design_scales.iter().enumerate() {
            let scale = |v: &mut f64| -> Result<()> {
                let value = *v * unit;
                if !value.is_finite() || (value == 0. && *v != 0.) {
                    return Err(DesignOptError::Numerical(
                        "Unrepresentable scaled derivative.".into(),
                    ));
                }
                *v = value;
                Ok(())
            };
            scale(&mut partials.gradient[i])?;
            for v in partials.inequalities.column_mut(i) {
                scale(v)?;
            }
            for v in partials.equalities.column_mut(i) {
                scale(v)?;
            }
        }
        self.partials = Some(partials.clone());
        Ok(partials)
    }

    pub(crate) fn finish(
        mut self,
        run: Result<ConstrainedOptimizationResult>,
    ) -> Result<MdoResult> {
        let mut final_observation = None;
        let mut outside = false;
        let mut status = String::new();
        if let Ok(result) = &run {
            status = result.status.as_str().to_owned();
            outside = !result
                .point
                .iter()
                .enumerate()
                .all(|(i, x)| (self.bounds.lower()[i]..=self.bounds.upper()[i]).contains(x));
            if !outside
                && self.evaluations > 0
                && self.failed.is_none()
                && !self.work.exhausted
                && self.work.local_failure.is_none()
            {
                match self.trial(result.point.view()).cloned() {
                    Ok(value) => final_observation = Some(value),
                    Err(e)
                        if self.failed.is_none()
                            && !self.work.exhausted
                            && self.work.local_failure.is_none() =>
                    {
                        return Err(e);
                    }
                    Err(_) => {}
                }
            }
        }
        let consistent = final_observation
            .as_ref()
            .map(|t| t.scaled_error <= self.opts.tolerance);
        let constraints_satisfied = final_observation
            .as_ref()
            .map(|t| t.violation <= self.opts.tolerance);
        let feasible = if outside {
            Some(false)
        } else {
            final_observation.as_ref().map(|t| t.feasible)
        };
        let point = run.as_ref().ok().map(Into::into);
        let mut success = false;
        if self.work.exhausted {
            status = "max_discipline_rows".into();
        } else if self.work.local_failure.is_some() {
            status = "local_solve_failed".into();
        } else if self.failed.is_some() {
            status = "analysis_failed".into();
        } else if run?.success {
            success = feasible == Some(true);
            if !success {
                status = "verification_failed".into();
            }
        }
        Ok(MdoResult {
            architecture: self.method,
            model: crate::ModelRecord::new(self.p, self.lower, self.upper),
            design_names: self.p.design_names().to_vec(),
            output_names: self.p.output_names().to_vec(),
            design_scales: self.p.design_scales.clone(),
            initial_outputs: self.initial_outputs,
            tolerance: self.opts.tolerance,
            success,
            status,
            consistent,
            constraints_satisfied,
            feasible,
            work: self.work,
            n_evaluations: self.evaluations,
            cache_hits: self.hits,
            first_feasible: self.first,
            best_feasible: self.best,
            final_observation,
            failed_analysis: self.failed,
            history: self.history,
            attempts: self.attempts,
            settings: (&self.opts).into(),
            point,
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
        })
    }
}

/// Undo design scaling exactly at the start and at finite bounds.
pub(crate) fn physical_coordinates(
    z: ArrayView1<'_, f64>,
    scales: &Array1<f64>,
    initial: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Result<Array1<f64>> {
    let mut x = z.to_owned();
    for (i, &unit) in scales.iter().enumerate() {
        x[i] = if z[i] == initial[i] / unit {
            initial[i]
        } else if z[i] == lower[i] / unit {
            lower[i]
        } else if z[i] == upper[i] / unit {
            upper[i]
        } else {
            z[i] * unit
        };
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(invalid("Nonfinite physical design."));
    }
    Ok(x)
}
