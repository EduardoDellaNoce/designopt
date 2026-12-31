//! Evaluate coupled disciplines at fixed designs.
//!
//! Each feedback group solves y = F(y). Gauss-Seidel uses fresh responses
//! within a sweep. Jacobi, Newton, Broyden and Anderson freeze the inputs.
//! The last three methods accelerate a fixed-point update in scaled coordinates.
//! They assume locally regular equations and revert to relaxation when a correction
//! is unavailable. Initial values can select a branch when equilibria coexist.
//! The check at the proposed feedback determines which rows may proceed.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod iteration;

use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};

use self::iteration::{FeedbackStep, Iteration, relax};
use crate::{Problem, Work, scaled_difference};

/// Update used to propose feedback values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AnalysisMethod {
    /// Update disciplines in declaration order.
    #[default]
    GaussSeidel,
    /// Compute every response from the same input values.
    Jacobi,
    /// Solve the linearized residual equations.
    Newton,
    /// Approximate the residual Jacobian with rank-one secant updates.
    Broyden,
    /// Mix previous updates by a least-squares fit to the residual.
    Anderson,
}

impl AnalysisMethod {
    /// Methods available for coupled analysis.
    pub const ALL: [Self; 5] = [
        Self::GaussSeidel,
        Self::Jacobi,
        Self::Newton,
        Self::Broyden,
        Self::Anderson,
    ];

    /// Return the method name used in saved runs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GaussSeidel => "gauss-seidel",
            Self::Jacobi => "jacobi",
            Self::Newton => "newton",
            Self::Broyden => "broyden",
            Self::Anderson => "anderson",
        }
    }
}

designopt_core::choice_deserialize!(AnalysisMethod);

/// Source of the feedback derivatives in Newton's method.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Differentiation {
    /// Probe one feedback column at a time.
    #[default]
    FiniteDifference,
    /// Assemble the declared discipline Jacobians.
    Analytical,
}

impl Differentiation {
    /// Derivative sources available for Newton's method.
    pub const ALL: [Self; 2] = [Self::FiniteDifference, Self::Analytical];

    /// Return the derivative source used in saved runs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FiniteDifference => "finite-difference",
            Self::Analytical => "analytical",
        }
    }
}

designopt_core::choice_deserialize!(Differentiation);

/// Settings for one coupled analysis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalysisOptions {
    /// Update method. Defaults to Gauss-Seidel.
    pub method: AnalysisMethod,
    /// Nonnegative finite upper bound on the largest absolute scaled residual.
    pub tolerance: f64,
    /// Positive sweep limit per row in each feedback group.
    pub max_sweeps: usize,
    /// Step fraction in (0, 1]. Initial weight for adaptive relaxation.
    pub relaxation: f64,
    /// Adapt the Gauss-Seidel or Jacobi weight using vector Aitken relaxation.
    pub adaptive_relaxation: bool,
    /// Newton derivative source. Analytical derivatives require all cyclic Jacobians.
    pub differentiation: Differentiation,
    /// Positive finite forward step relative to the larger of magnitude and scale.
    pub difference_step: f64,
    /// Positive maximum number of differences in the Anderson fit.
    pub anderson_depth: usize,
    /// Positive thread limit for independent evaluations. One runs serially.
    pub workers: usize,
}

impl Default for AnalysisOptions {
    fn default() -> Self {
        Self {
            method: AnalysisMethod::GaussSeidel,
            tolerance: 1e-10,
            max_sweeps: 100,
            relaxation: 1.0,
            adaptive_relaxation: false,
            differentiation: Differentiation::FiniteDifference,
            difference_step: 1e-6,
            anderson_depth: 5,
            workers: 1,
        }
    }
}

impl AnalysisOptions {
    /// Check controls without evaluating a model.
    ///
    /// # Errors
    /// Returns [`DesignOptError::InvalidInput`] for an invalid value or combination.
    pub fn validate(&self) -> Result<()> {
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "tolerance must be finite and nonnegative".into(),
            ));
        }
        if self.max_sweeps == 0 || self.workers == 0 || self.anderson_depth == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_sweeps, workers and anderson_depth must be positive".into(),
            ));
        }
        if !(self.relaxation > 0.0 && self.relaxation <= 1.0) {
            return Err(DesignOptError::InvalidInput(
                "relaxation must be in (0, 1]".into(),
            ));
        }
        if !self.difference_step.is_finite() || self.difference_step <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "difference_step must be finite and positive".into(),
            ));
        }
        if self.adaptive_relaxation
            && !matches!(
                self.method,
                AnalysisMethod::GaussSeidel | AnalysisMethod::Jacobi
            )
        {
            return Err(DesignOptError::InvalidInput(
                "adaptive relaxation requires Gauss-Seidel or Jacobi".into(),
            ));
        }
        if self.differentiation == Differentiation::Analytical
            && self.method != AnalysisMethod::Newton
        {
            return Err(DesignOptError::InvalidInput(
                "only Newton uses analytical feedback Jacobians".into(),
            ));
        }
        Ok(())
    }
}

/// Retention controls. Thinning never changes convergence tests or counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HistoryOptions {
    /// Keep the first, the last and each multiple of this positive stride.
    pub history_stride: usize,
    /// Keep at most this many recent selected records per history. Zero omits all.
    pub history_limit: Option<usize>,
    /// Retain the selected feedback sweeps.
    pub retain_sweeps: bool,
    /// Retain the selected optimizer evaluations.
    pub retain_evaluations: bool,
}

impl Default for HistoryOptions {
    fn default() -> Self {
        Self {
            history_stride: 1,
            history_limit: None,
            retain_sweeps: true,
            retain_evaluations: true,
        }
    }
}

impl HistoryOptions {
    /// Check retention controls.
    ///
    /// # Errors
    /// Returns [`DesignOptError::InvalidInput`] for a zero stride.
    pub fn validate(&self) -> Result<()> {
        if self.history_stride == 0 {
            return Err(DesignOptError::InvalidInput(
                "history_stride must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// A checked sweep in the group's feedback column order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sweep {
    /// Zero-based group index.
    pub group: usize,
    /// One-based sweep within this group.
    pub number: usize,
    /// Original zero-based design indices of the active rows.
    pub rows: Vec<usize>,
    /// Feedback values before the update.
    pub incoming: Array2<f64>,
    /// Proposed feedback values.
    pub outgoing: Array2<f64>,
    /// Outgoing minus checked responses in original units. May overflow.
    #[serde(with = "crate::results::diagnostic_array")]
    pub residuals: Array2<f64>,
    /// Largest absolute scaled discrepancy per active row. Infinity indicates overflow.
    #[serde(with = "crate::results::diagnostic_array")]
    pub scaled_error: Array1<f64>,
}

/// Coupled analysis evidence, including rows that reached a sweep limit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisResult {
    /// Design and output columns. Skipped downstream outputs are NaN.
    #[serde(with = "crate::results::diagnostic_array")]
    pub values: Array2<f64>,
    /// True for each row whose feedback equations passed. This excludes design constraints.
    pub converged: Vec<bool>,
    /// Worst final scaled error per row. Positive infinity cannot pass the test.
    #[serde(with = "crate::results::diagnostic_array")]
    pub scaled_error: Array1<f64>,
    /// Largest scaled equation error at the final local solutions per row.
    pub local_error: Array1<f64>,
    /// Total completed sweeps per row across all feedback groups.
    pub sweeps: Vec<usize>,
    /// Checked sweeps in execution order.
    pub history: Vec<Sweep>,
    /// Callback counts by discipline, including derivative probes and checks.
    pub calls: Vec<usize>,
    /// Evaluated row counts by discipline.
    pub rows: Vec<usize>,
    /// Wall time in seconds.
    pub elapsed_seconds: f64,
    /// Feedback vector in group order and then feedback column order.
    pub initial_couplings: Array1<f64>,
    /// Feedback controls used in this run.
    pub options: AnalysisOptions,
    /// Retention settings used in this run.
    pub history_options: HistoryOptions,
}

/// Evaluate design rows and solve only the cyclic groups.
///
/// Supply finite design rows and a common starting vector in full output order.
/// Only feedback entries initialize a cycle. The result includes a convergence flag per row.
///
/// # Errors
/// Returns an error for invalid controls, dimensions, inputs, probes or model responses.
pub fn analyze(
    problem: &Problem,
    designs: ArrayView2<'_, f64>,
    initial_outputs: ArrayView1<'_, f64>,
    options: &AnalysisOptions,
    history: &HistoryOptions,
) -> Result<AnalysisResult> {
    analyze_with_work(
        problem,
        designs,
        initial_outputs,
        options,
        history,
        &mut Work::new(problem, None),
    )
}

pub(crate) fn analyze_with_work(
    problem: &Problem,
    designs: ArrayView2<'_, f64>,
    initial_outputs: ArrayView1<'_, f64>,
    options: &AnalysisOptions,
    history: &HistoryOptions,
    work: &mut Work,
) -> Result<AnalysisResult> {
    analyze_with_models(
        problem,
        designs,
        initial_outputs,
        options,
        history,
        work,
        None,
    )
}

type Models<'a> = dyn FnMut(usize, &Array2<f64>) -> Result<Array2<f64>> + 'a;

pub(crate) fn analyze_with_models(
    problem: &Problem,
    designs: ArrayView2<'_, f64>,
    initial_outputs: ArrayView1<'_, f64>,
    options: &AnalysisOptions,
    history: &HistoryOptions,
    work: &mut Work,
    models: Option<&mut Models<'_>>,
) -> Result<AnalysisResult> {
    let start = Instant::now();
    if models.is_some()
        && (options.workers != 1 || options.differentiation == Differentiation::Analytical)
    {
        return Err(DesignOptError::InvalidInput(
            "Substitute models require serial analysis without analytical Newton.".into(),
        ));
    }
    problem.require_responses()?;
    options.validate()?;
    history.validate()?;
    let nx = problem.initial_design.len();
    let ny = problem.output_scales.len();
    if designs.ncols() != nx
        || initial_outputs.len() != ny
        || !designs
            .iter()
            .chain(initial_outputs.iter())
            .all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(format!(
            "expected {nx} finite design columns and {ny} finite starting outputs"
        )));
    }
    if options.differentiation == Differentiation::Analytical {
        for group in problem.groups.iter().filter(|g| !g.feedback.is_empty()) {
            for &d in &group.disciplines {
                if !problem.disciplines[d].has_jacobian() {
                    return Err(DesignOptError::InvalidInput(format!(
                        "{} needs a Jacobian for analytical Newton",
                        problem.disciplines[d].name
                    )));
                }
            }
        }
    }
    let n = designs.nrows();
    let mut values = Array2::from_elem((n, nx + ny), f64::NAN);
    values
        .slice_axis_mut(Axis(1), Slice::from(..nx))
        .assign(&designs);
    let mut result = AnalysisResult {
        values,
        converged: vec![true; n],
        scaled_error: Array1::zeros(n),
        local_error: Array1::zeros(n),
        sweeps: vec![0; n],
        history: Vec::new(),
        calls: work.calls.clone(),
        rows: work.rows.clone(),
        elapsed_seconds: 0.0,
        initial_couplings: Array1::from_iter(
            problem
                .groups
                .iter()
                .flat_map(|g| &g.feedback)
                .map(|&j| initial_outputs[j - nx]),
        ),
        options: *options,
        history_options: *history,
    };
    let mut evaluator = Evaluator {
        problem,
        work,
        options,
        models,
        local_errors: vec![None; problem.disciplines.len()],
    };
    let mut index = 0;
    while index < problem.groups.len() {
        let active: Vec<_> = (0..n).filter(|&i| result.converged[i]).collect();
        if active.is_empty() {
            break;
        }
        let group = &problem.groups[index];
        let mut current = result.values.select(Axis(0), &active);
        if group.feedback.is_empty() {
            let mut ready = group.disciplines.clone();
            index += 1;
            // Group adjacent independent disciplines without reordering callbacks.
            while options.workers > 1 && index < problem.groups.len() {
                let next = &problem.groups[index];
                if !next.feedback.is_empty()
                    || next.disciplines.iter().any(|&d| {
                        problem.disciplines[d].inputs.iter().any(|col| {
                            ready.iter().any(|&producer| {
                                problem.disciplines[producer].outputs.contains(col)
                            })
                        })
                    })
                {
                    break;
                }
                ready.extend(&next.disciplines);
                index += 1;
            }
            let mut batch = current.clone();
            evaluator.simultaneous(&ready, &current, &mut batch)?;
            for (i, &row) in active.iter().enumerate() {
                result.values.row_mut(row).assign(&batch.row(i));
                result.local_error[row] =
                    result.local_error[row].max(evaluator.local_error(&ready, i));
            }
        } else {
            for &j in &group.feedback {
                current.column_mut(j).fill(initial_outputs[j - nx]);
            }
            evaluator.cycle(index, active, current, &mut result)?;
            index += 1;
        }
    }
    for d in 0..problem.disciplines.len() {
        result.calls[d] = work.calls[d] - result.calls[d];
        result.rows[d] = work.rows[d] - result.rows[d];
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

struct Evaluator<'a, 'b, 'c> {
    models: Option<&'b mut Models<'c>>,
    local_errors: Vec<Option<Array1<f64>>>,
    problem: &'a Problem,
    work: &'a mut Work,
    options: &'a AnalysisOptions,
}

impl Evaluator<'_, '_, '_> {
    fn local_error(&self, disciplines: &[usize], i: usize) -> f64 {
        disciplines
            .iter()
            .filter_map(|&d| self.local_errors[d].as_ref().map(|e| e[i]))
            .fold(0., f64::max)
    }
    fn call(&mut self, d: usize, values: &Array2<f64>) -> Result<Array2<f64>> {
        if let Some(models) = &mut self.models {
            let outputs = models(d, values)?;
            if outputs.dim() != (values.nrows(), self.problem.disciplines[d].outputs.len())
                || outputs.iter().any(|v| !v.is_finite())
            {
                return Err(DesignOptError::Evaluation(
                    "Invalid substitute model values.".into(),
                ));
            }
            return Ok(outputs);
        }
        if self.problem.disciplines[d].residual_only {
            let errors = self.local_errors[d].insert(Array1::zeros(values.nrows()));
            return self
                .problem
                .evaluate_discipline(d, values.view(), self.work, errors);
        }
        self.work.reserve(d, values.nrows())?;
        self.problem.disciplines[d].evaluate(values.view())
    }

    fn simultaneous(
        &mut self,
        disciplines: &[usize],
        source: &Array2<f64>,
        target: &mut Array2<f64>,
    ) -> Result<()> {
        for chunk in disciplines.chunks(self.options.workers) {
            // Charge implicit root probes serially so that a row limit
            // cannot be crossed by an unknown number of nested evaluations.
            if chunk.len() == 1
                || chunk
                    .iter()
                    .any(|&d| self.problem.disciplines[d].residual_only)
            {
                for &d in chunk {
                    let response = self.call(d, source)?;
                    self.publish(d, &response, target);
                }
                continue;
            }
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::new();
                let mut budget = Ok(());
                // Reserve in declaration order before sending each frozen batch.
                for &d in chunk {
                    budget = self.work.reserve(d, source.nrows());
                    if budget.is_err() {
                        break;
                    }
                    let discipline = &self.problem.disciplines[d];
                    handles.push((d, scope.spawn(move || discipline.evaluate(source.view()))));
                }
                // A later budget stop cannot hide an earlier callback failure.
                let mut completed = Ok(());
                for (d, handle) in handles {
                    let response = handle.join().unwrap_or_else(|_| {
                        Err(DesignOptError::Evaluation(format!(
                            "{} worker panicked",
                            self.problem.disciplines[d].name
                        )))
                    });
                    completed = completed.and(response.map(|out| self.publish(d, &out, target)));
                }
                if completed.is_err() {
                    // The callback failed before the denied reservation. Preserve
                    // the earlier failure when the optimizer reports its stop.
                    self.work.exhausted = false;
                    return completed;
                }
                budget
            })?;
        }
        Ok(())
    }

    fn publish(&self, d: usize, response: &Array2<f64>, target: &mut Array2<f64>) {
        for (k, &column) in self.problem.disciplines[d].outputs.iter().enumerate() {
            target.column_mut(column).assign(&response.column(k));
        }
    }

    fn cycle(
        &mut self,
        group: usize,
        mut active: Vec<usize>,
        mut current: Array2<f64>,
        result: &mut AnalysisResult,
    ) -> Result<()> {
        let options = self.options;
        let model = &self.problem.groups[group];
        let feedback = &model.feedback;
        let nx = self.problem.initial_design.len();
        let scales: Vec<_> = feedback
            .iter()
            .map(|&j| self.problem.output_scales[j - nx])
            .collect();
        let sequential = options.method == AnalysisMethod::GaussSeidel;
        let mut updated = Vec::new();
        let mut reuse = Vec::new();
        let mut recheck = Vec::new();
        // An update using only old inputs can reuse the preceding check.
        // An update using only new inputs already checks the proposal.
        for &d in &model.disciplines {
            let discipline = &self.problem.disciplines[d];
            let mut reads = discipline.inputs.iter().filter(|j| feedback.contains(j));
            reuse.push(!reads.clone().any(|j| updated.contains(j)));
            if options.adaptive_relaxation || reads.any(|j| !updated.contains(j)) {
                recheck.push(d);
            }
            if sequential {
                updated.extend_from_slice(&discipline.outputs);
            }
        }
        let mut checked = current.clone();
        let mut memory: Vec<_> = if options.adaptive_relaxation
            || matches!(
                options.method,
                AnalysisMethod::Broyden | AnalysisMethod::Anderson
            ) {
            (0..result.values.nrows())
                .map(|_| Iteration::new(options.relaxation))
                .collect()
        } else {
            Vec::new()
        };
        for number in 1..=options.max_sweeps {
            let mut candidate = current.clone();
            if sequential {
                for (i, &d) in model.disciplines.iter().enumerate() {
                    if number == 1 || !reuse[i] {
                        let response = self.call(d, &candidate)?;
                        self.publish(d, &response, &mut checked);
                    }
                    for &j in &self.problem.disciplines[d].outputs {
                        candidate.column_mut(j).assign(&checked.column(j));
                        if options.relaxation < 1.0
                            && !options.adaptive_relaxation
                            && feedback.contains(&j)
                        {
                            for i in 0..active.len() {
                                candidate[[i, j]] =
                                    relax(current[[i, j]], checked[[i, j]], options.relaxation);
                            }
                        }
                    }
                }
            } else if number == 1 {
                self.simultaneous(&model.disciplines, &current, &mut checked)?;
            }
            if !sequential || options.adaptive_relaxation {
                let step = FeedbackStep {
                    group,
                    scales: &scales,
                    active: &active,
                    current: &current,
                    checked: &checked,
                };
                self.update(step, &mut candidate, &mut memory)?;
            }

            self.simultaneous(&recheck, &candidate, &mut checked)?;
            let mut errors = Array1::<f64>::zeros(active.len());
            for (i, error) in errors.iter_mut().enumerate() {
                for (j, &col) in feedback.iter().enumerate() {
                    let scaled =
                        scaled_difference(candidate[[i, col]], checked[[i, col]], scales[j]);
                    *error = error.max(scaled.abs());
                }
            }
            let last =
                number == options.max_sweeps || errors.iter().all(|&v| v <= options.tolerance);
            let controls = result.history_options;
            if controls.retain_sweeps
                && controls.history_limit != Some(0)
                && (number == 1 || last || number % controls.history_stride == 0)
            {
                if controls.history_limit == Some(result.history.len()) {
                    result.history.remove(0);
                }
                let outgoing = candidate.select(Axis(1), feedback);
                result.history.push(Sweep {
                    group,
                    number,
                    rows: active.clone(),
                    incoming: current.select(Axis(1), feedback),
                    residuals: &outgoing - &checked.select(Axis(1), feedback),
                    outgoing,
                    scaled_error: errors.clone(),
                });
            }

            // Keep each finished row at the actual candidate, including its
            // responses outside the feedback block. Only unresolved rows continue.
            let mut remaining = Vec::new();
            for (i, &row) in active.iter().enumerate() {
                result.sweeps[row] += 1;
                let done = errors[i] <= options.tolerance;
                if !done && !last {
                    remaining.push(i);
                    continue;
                }
                result.values.row_mut(row).assign(&checked.row(i));
                for &j in feedback {
                    result.values[[row, j]] = candidate[[i, j]];
                }
                result.scaled_error[row] = result.scaled_error[row].max(errors[i]);
                result.local_error[row] =
                    result.local_error[row].max(self.local_error(&model.disciplines, i));
                result.converged[row] = done;
            }
            if last {
                break;
            }
            for &d in &model.disciplines {
                if let Some(errors) = &mut self.local_errors[d] {
                    *errors = errors.select(Axis(0), &remaining);
                }
            }
            active = remaining.iter().map(|&i| active[i]).collect();
            current = candidate.select(Axis(0), &remaining);
            checked = checked.select(Axis(0), &remaining);
        }
        Ok(())
    }
}
