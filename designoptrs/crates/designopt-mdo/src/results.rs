//! Retain solver decisions and model evaluations as separate numerical evidence.
//!
//! A trial can be a finite difference probe. Only the Point history identifies
//! iteration endpoints. The archive stores numerical records without model callbacks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{ConstrainedOptimizationResult, SqpHessian};
use designopt_point::line_search::LineSearchOptions;
use ndarray::{Array1, Axis, concatenate};
use serde::{Deserialize, Serialize};

use crate::{AnalysisOptions, AnalysisResult, Architecture, HistoryOptions, SolveOptions, Work};

/// One completed evaluation in physical coordinates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    /// One-based evaluation number before history thinning.
    pub number: usize,
    /// Design, then independent responses and states if present, then coupling targets.
    pub packed: Array1<f64>,
    /// Design followed by computed or proposed outputs in declaration order.
    pub values: Array1<f64>,
    /// Sum of the objective terms.
    pub objective_value: f64,
    /// Original inequality residuals. Positive values violate the requirements.
    pub inequalities: Array1<f64>,
    /// Original signed equality residuals.
    pub equalities: Array1<f64>,
    /// Governing residuals divided by their equation scales.
    pub scaled_governing: Array1<f64>,
    /// Target minus response divided by its output scale.
    pub scaled_consistency: Array1<f64>,
    /// Largest scaled equation error after local solves. Zero in full formulations.
    pub local_error: f64,
    /// Largest absolute scaled discrepancy, including feedback and local solves.
    pub scaled_error: f64,
    /// Largest positive inequality or absolute equality residual among original terms.
    pub violation: f64,
    /// Whether this trial met the bounds, original requirements and agreement tests.
    pub feasible: bool,
    /// Cumulative discipline rows through this evaluation.
    pub discipline_rows: usize,
    /// Feedback solution when the formulation solves the equations internally.
    pub analysis: Option<AnalysisResult>,
    /// Wall time of this evaluation in seconds.
    pub elapsed_seconds: f64,
}

impl Observation {
    /// Return all signed equalities in solver order.
    pub fn all_equalities(&self) -> Array1<f64> {
        concatenate![
            Axis(0),
            self.equalities,
            self.scaled_governing,
            self.scaled_consistency
        ]
    }
}

// JSON numbers cannot distinguish skipped downstream values from overflow.
// Keep both recognizable without changing ndarray's shape and data fields.
pub(crate) mod diagnostic_array {
    use ndarray::{Array, Dimension};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Clone, Copy, Serialize, Deserialize)]
    #[serde(untagged)]
    enum Value {
        Finite(f64),
        Missing(Special),
    }

    #[derive(Clone, Copy, Serialize, Deserialize)]
    enum Special {
        NaN,
        #[serde(rename = "+inf")]
        Positive,
        #[serde(rename = "-inf")]
        Negative,
    }

    pub fn serialize<D: Dimension + Serialize, S: Serializer>(
        values: &Array<f64, D>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if values.iter().all(|v| v.is_finite()) {
            return values.serialize(serializer);
        }
        values
            .mapv(|v| match v {
                f64::INFINITY => Value::Missing(Special::Positive),
                f64::NEG_INFINITY => Value::Missing(Special::Negative),
                _ if v.is_nan() => Value::Missing(Special::NaN),
                _ => Value::Finite(v),
            })
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Dimension + Deserialize<'de>, S: Deserializer<'de>>(
        deserializer: S,
    ) -> Result<Array<f64, D>, S::Error> {
        Ok(
            Array::<Value, D>::deserialize(deserializer)?.mapv(|value| match value {
                Value::Missing(Special::Positive) => f64::INFINITY,
                Value::Missing(Special::Negative) => f64::NEG_INFINITY,
                Value::Missing(Special::NaN) => f64::NAN,
                Value::Finite(v) => v,
            }),
        )
    }
}

/// One feedback attempt. A retry shares its primary attempt's number.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnalysisAttempt {
    /// One-based trial number, including a trial interrupted before completion.
    pub number: usize,
    /// True when the previous solution supplied the initial feedback.
    pub warm: bool,
    /// True for a retry from the original output values.
    pub fallback: bool,
    /// Starting values in full output order.
    pub initial_outputs: Array1<f64>,
    /// Discipline rows charged to this attempt.
    pub discipline_rows: usize,
    /// Completed analysis, including a failed convergence check. None on interruption.
    pub analysis: Option<AnalysisResult>,
}

/// Analysis controls and the principal sequential quadratic programming (SQP) settings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunSettings {
    /// Use supplied first derivatives.
    pub analytical: bool,
    /// Initial feedback strategy.
    pub analysis: AnalysisOptions,
    /// Sweep and evaluation retention.
    pub history_options: HistoryOptions,
    /// Reuse a previous feedback solution when available.
    pub warm_start: bool,
    /// Feedback settings for one retry after nonconvergence.
    pub fallback: Option<AnalysisOptions>,
    /// Maximum number of SQP iterations.
    pub max_iterations: usize,
    /// Combined objective and constraint row limit for Point.
    pub max_evaluations: Option<usize>,
    /// Absolute objective change threshold.
    pub objective_tolerance: f64,
    /// Relative part of the objective change test.
    pub objective_relative_tolerance: f64,
    /// Numerical first derivative stencil.
    pub difference_scheme: String,
    /// Objective gradient probe step.
    pub gradient_step: f64,
    /// Constraint Jacobian probe step.
    pub jacobian_step: f64,
    /// Numerical Hessian step. None selects damped quasi-Newton updates.
    pub hessian_step: Option<f64>,
    /// Line search policy.
    pub line_search: String,
    /// Whether Point checks first-order stationarity.
    pub check_stationarity: bool,
}

impl From<&SolveOptions> for RunSettings {
    fn from(options: &SolveOptions) -> Self {
        let sqp = &options.sqp;
        Self {
            analytical: options.analytical,
            analysis: options.analysis,
            history_options: options.history_options,
            warm_start: options.warm_start,
            fallback: options.fallback,
            max_iterations: sqp.common.max_iterations,
            max_evaluations: sqp.common.max_evaluations,
            objective_tolerance: sqp.objective_tolerance,
            objective_relative_tolerance: sqp.objective_relative_tolerance,
            difference_scheme: sqp.common.difference_scheme.as_str().into(),
            gradient_step: sqp.common.gradient_step,
            jacobian_step: sqp.common.jacobian_step,
            hessian_step: match &sqp.hessian {
                SqpHessian::FiniteDifferences { step, .. } => Some(*step),
                SqpHessian::DampedBfgs => None,
            },
            line_search: match &sqp.line_search_options {
                LineSearchOptions::GoldenSection(_) => "golden-section",
                LineSearchOptions::Armijo(_) => "armijo",
                LineSearchOptions::StrongWolfe(_) => "strong-wolfe",
                LineSearchOptions::ApproximateWolfe(_) => "approximate-wolfe",
            }
            .into(),
            check_stationarity: sqp.stationarity.is_some(),
        }
    }
}

/// One retained SQP iteration in solver coordinates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointStep {
    /// One-based outer iteration number.
    pub iteration: usize,
    /// Endpoint with scaled design coordinates.
    pub point: Array1<f64>,
    /// Original objective at the endpoint.
    pub objective_value: f64,
    /// Largest constraint violation before applying tolerances.
    pub constraint_violation: f64,
    /// Step length when Point recorded the line search decision.
    pub step_size: Option<f64>,
    /// Diagonal shift of the curvature matrix when available.
    pub curvature_shift: Option<f64>,
    /// Cumulative Point callback rows and derivative counts.
    pub counts: BTreeMap<String, Option<usize>>,
    /// Wall time since the start of Point.
    pub elapsed_seconds: f64,
}

/// Point solver evidence before the final multidisciplinary checks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointSummary {
    /// Solver coordinates. Multiply the design prefix by the design scales.
    pub point: Array1<f64>,
    /// Point stop reason.
    pub status: String,
    /// Original Point verdict.
    pub success: bool,
    /// Point explanation of the stop.
    pub message: String,
    /// Total completed outer iterations before history thinning.
    pub n_iterations: usize,
    /// Point callback rows and derivative counts. None marks unavailable counters.
    pub counts: BTreeMap<String, Option<usize>>,
    /// Retained iteration endpoints.
    pub history: Vec<PointStep>,
    /// Final inequality multipliers in solver residual order.
    pub inequality_multipliers: Array1<f64>,
    /// Final equality multipliers in solver residual order.
    pub equality_multipliers: Array1<f64>,
    /// Point wall time in seconds.
    pub elapsed_seconds: f64,
}

impl From<&ConstrainedOptimizationResult> for PointSummary {
    fn from(run: &ConstrainedOptimizationResult) -> Self {
        let counts = |c: &designopt_point::EvaluationCounts| {
            c.named_counts()
                .map(|(key, value)| (key.to_owned(), value))
                .collect()
        };
        Self {
            point: run.point.clone(),
            status: run.status.as_str().into(),
            success: run.success,
            message: run.message.clone(),
            n_iterations: run.n_iterations,
            counts: counts(&run.counts),
            history: run
                .history
                .iter()
                .map(|step| PointStep {
                    iteration: step.iteration,
                    point: step.point.clone(),
                    objective_value: step.objective_value,
                    constraint_violation: step.constraint_violation,
                    step_size: step.sqp.as_ref().map(|s| s.step_size),
                    curvature_shift: step.sqp.as_ref().map(|s| s.curvature_shift),
                    counts: counts(&step.counts),
                    elapsed_seconds: step.elapsed_seconds,
                })
                .collect(),
            inequality_multipliers: run.inequality_multipliers.clone(),
            equality_multipliers: run.equality_multipliers.clone(),
            elapsed_seconds: run.elapsed_seconds,
        }
    }
}

/// Column numbers index the physical row of designs followed by responses.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DisciplineRecord {
    /// Name used to identify the work counters for this discipline.
    pub name: String,
    /// Columns passed to the function, including repeated components.
    pub inputs: Vec<usize>,
    /// Columns computed by the function.
    pub outputs: Vec<usize>,
    /// Whether response minus prediction is a complete governing equation.
    pub algebraic: bool,
    /// Whether a supplied function defines the governing equations.
    pub residual: bool,
    /// Whether a reduced evaluation must obtain the outputs by root finding.
    pub residual_only: bool,
    /// Private state components in the model's state vector.
    pub state_range: std::ops::Range<usize>,
    /// Positive equation divisors, states first and outputs second.
    pub residual_scales: Array1<f64>,
    /// Controls for a local root solve if the reduced model needs one.
    pub local_solve: Option<crate::LocalSolveOptions>,
}

/// The inputs and row count of a cost or constraint term.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TermRecord {
    /// Physical columns passed to the term in callback order.
    pub inputs: Vec<usize>,
    /// Number of scalar results per sample.
    pub width: usize,
}

/// Numerical layout for interpreting a saved study without its functions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelRecord {
    /// Physical starting design.
    pub initial_design: Array1<f64>,
    /// Internal state labels in discipline order.
    pub state_names: Vec<String>,
    /// Physical state starting values.
    pub initial_states: Array1<f64>,
    /// Private state lower limits, including reduced models.
    #[serde(with = "diagnostic_array")]
    pub state_lower: Array1<f64>,
    /// Private state upper limits, including reduced models.
    #[serde(with = "diagnostic_array")]
    pub state_upper: Array1<f64>,
    /// Lower bounds of the packed physical optimizer variables.
    #[serde(with = "diagnostic_array")]
    pub lower: Array1<f64>,
    /// Upper bounds of the packed physical optimizer variables.
    #[serde(with = "diagnostic_array")]
    pub upper: Array1<f64>,
    /// Physical divisors for governing and consistency checks.
    pub output_scales: Array1<f64>,
    /// Absolute physical columns copied to independent targets in IDF and AAO.
    pub coupling_columns: Vec<usize>,
    /// Disciplines in work counter order.
    pub disciplines: Vec<DisciplineRecord>,
    /// Groups in analysis order, including their feedback columns.
    pub groups: Vec<crate::Group>,
    /// Contributions summed to form the cost.
    pub objectives: Vec<TermRecord>,
    /// Original inequality terms in residual order.
    pub inequalities: Vec<TermRecord>,
    /// Original equality terms before the formulation equations.
    pub equalities: Vec<TermRecord>,
}

impl ModelRecord {
    pub(crate) fn new(p: &crate::Problem, lower: Array1<f64>, upper: Array1<f64>) -> Self {
        let terms = |ts: &[crate::Term]| {
            ts.iter()
                .map(|t| TermRecord {
                    inputs: t.inputs.clone(),
                    width: t.width,
                })
                .collect()
        };
        Self {
            initial_design: p.initial_design.clone(),
            state_names: p.state_names().to_vec(),
            initial_states: p.initial_states.clone(),
            state_lower: p.state_lower.clone(),
            state_upper: p.state_upper.clone(),
            lower,
            upper,
            output_scales: p.output_scales.clone(),
            coupling_columns: p.coupling_columns.clone(),
            disciplines: p
                .disciplines
                .iter()
                .map(|d| DisciplineRecord {
                    name: d.name.clone(),
                    inputs: d.inputs.clone(),
                    outputs: d.outputs.clone(),
                    algebraic: d.algebraic,
                    residual: d.has_residual(),
                    residual_only: d.residual_only,
                    state_range: d.state_range.clone(),
                    residual_scales: d.residual_scales.clone(),
                    local_solve: d.local.clone(),
                })
                .collect(),
            groups: p.groups.clone(),
            objectives: terms(&p.objectives),
            inequalities: terms(&p.inequalities),
            equalities: terms(&p.equalities),
        }
    }
}

/// Outcome and replay data for a multidisciplinary design optimization.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MdoResult {
    /// Formulation that determined the solver variables and agreement equations.
    pub architecture: Architecture,
    /// Discipline connections, physical bounds and equation scales.
    pub model: ModelRecord,
    /// Ordered scalar design labels.
    pub design_names: Vec<String>,
    /// Ordered scalar output labels.
    pub output_names: Vec<String>,
    /// Positive physical magnitudes used to scale the design for Point.
    pub design_scales: Array1<f64>,
    /// Nonnegative tolerance for original requirements and scaled agreement.
    pub tolerance: f64,
    /// Physical output starts in declaration order.
    pub initial_outputs: Array1<f64>,
    /// Point stop reason unless a local equation solve failed (`local_solve_failed`),
    /// feedback failed (`analysis_failed`), a row cap
    /// stopped work (`max_discipline_rows`), or verification withdrew Point
    /// success (`verification_failed`).
    pub status: String,
    /// True when Point succeeded and the final design passed verification.
    pub success: bool,
    /// Combined final verdict. None means no check. An out-of-bounds point fails immediately.
    pub feasible: Option<bool>,
    /// Agreement at the final observation, when available.
    pub consistent: Option<bool>,
    /// Original requirements at the final observation, when available.
    pub constraints_satisfied: Option<bool>,
    /// Discipline work, including retries, derivative probes and verification.
    pub work: Work,
    /// Completed evaluations before thinning.
    pub n_evaluations: usize,
    /// Requests served by the most recent evaluation.
    pub cache_hits: usize,
    /// First feasible trial, even if Point later stopped during a probe.
    pub first_feasible: Option<Observation>,
    /// Least costly feasible trial, including probes.
    pub best_feasible: Option<Observation>,
    /// Checked evaluation at the returned Point coordinates.
    pub final_observation: Option<Observation>,
    /// Feedback evidence when a failed analysis stopped the optimizer.
    pub failed_analysis: Option<AnalysisResult>,
    /// Retained model trials in execution order.
    pub history: Vec<Observation>,
    /// Retained feedback attempts, including retries and interruptions.
    pub attempts: Vec<AnalysisAttempt>,
    /// Solver diagnostics, when Point returned a result.
    pub point: Option<PointSummary>,
    /// Wall time of the entire run in seconds.
    pub elapsed_seconds: f64,
    /// Numerical controls used in this run.
    pub settings: RunSettings,
}

impl MdoResult {
    /// Return the physical design at the final observation, if checked.
    pub fn design(&self) -> Option<Array1<f64>> {
        self.final_observation.as_ref().map(|trial| {
            Array1::from_iter(trial.values.iter().take(self.design_names.len()).copied())
        })
    }

    /// Return private states in declaration order when the optimizer controls them.
    pub fn states(&self) -> Option<Array1<f64>> {
        let start = self.design_names.len() + self.output_names.len();
        if !matches!(self.architecture, Architecture::Sand | Architecture::Aao) {
            return None;
        }
        self.final_observation.as_ref().map(|t| {
            Array1::from_iter(
                t.packed
                    .iter()
                    .skip(start)
                    .take(self.model.state_names.len())
                    .copied(),
            )
        })
    }
    /// Return the cost at the final observation, if checked.
    pub fn objective_value(&self) -> Option<f64> {
        self.final_observation
            .as_ref()
            .map(|trial| trial.objective_value)
    }
}

const FORMAT: &str = "designopt-rs.mdo/2";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive<T> {
    format: String,
    result: T,
}

fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(format!("Invalid result archive. {message}"))
}

fn total_width(terms: &[TermRecord]) -> Result<usize> {
    terms
        .iter()
        .try_fold(0usize, |sum, t| sum.checked_add(t.width))
        .ok_or_else(|| invalid("Invalid residual width."))
}

fn total_rows(rows: &[usize]) -> Result<usize> {
    rows.iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
        .ok_or_else(|| invalid("Discipline rows overflow."))
}

fn nonnegative(v: f64) -> bool {
    v.is_finite() && v >= 0.
}

impl ModelRecord {
    pub(crate) fn check_local_failure(&self, failure: &crate::LocalFailure) -> Result<()> {
        if failure.row != 0
            || !self.disciplines.iter().any(|d| {
                d.name == failure.name
                    && d.local_solve.is_some()
                    && d.residual_scales.len() == failure.point.len()
            })
            || failure.status.is_empty()
            || failure.message.is_empty()
            || !nonnegative(failure.elapsed_seconds)
            || failure.point.iter().any(|v| !v.is_finite())
            || failure
                .residuals
                .as_ref()
                .is_some_and(|r| r.len() != failure.point.len() || r.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("Invalid local solve failure."));
        }
        Ok(())
    }

    pub(crate) fn check_model(
        &self,
        nx: usize,
        ny: usize,
        n: usize,
        architecture: Option<Architecture>,
    ) -> Result<()> {
        let model = self;
        let mut names = std::collections::BTreeSet::new();
        let wire = |&col: &usize| col < nx + ny;
        if model.initial_design.len() != nx
            || model.output_scales.len() != ny
            || model
                .output_scales
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || model.disciplines.len() != n
            || model.disciplines.iter().any(|d| {
                d.name.trim().is_empty()
                    || !names.insert(&d.name)
                    || d.outputs.is_empty()
                    || !d.inputs.iter().all(wire)
            })
            || !model
                .disciplines
                .iter()
                .flat_map(|d| d.outputs.iter().copied())
                .eq(nx..nx + ny)
            || model.objectives.is_empty()
            || model.objectives.iter().any(|t| t.width != 1)
            || model
                .objectives
                .iter()
                .chain(&model.inequalities)
                .chain(&model.equalities)
                .any(|t| t.width == 0 || !t.inputs.iter().all(wire))
        {
            return Err(invalid("Inconsistent model columns."));
        }
        let wiring: Vec<_> = model
            .disciplines
            .iter()
            .map(|d| (d.inputs.as_slice(), d.outputs.len()))
            .collect();
        let (couplings, groups) = crate::problem::schedule_columns(&wiring, nx);
        if couplings != model.coupling_columns || groups != model.groups {
            return Err(invalid("Inconsistent discipline schedule."));
        }
        let full = matches!(architecture, Some(Architecture::Sand | Architecture::Aao));
        let targets = matches!(architecture, Some(Architecture::Idf | Architecture::Aao));
        let ns = model.state_names.len();
        let mut next = 0;
        for d in &model.disciplines {
            if d.state_range.start != next
                || d.state_range.end > ns
                || d.state_range.end < next
                || d.residual_scales.len() != d.outputs.len() + d.state_range.len()
                || d.residual_scales.iter().any(|v| !v.is_finite() || *v <= 0.)
                || d.algebraic && d.residual
                || !d.residual && (!d.state_range.is_empty() || d.residual_only)
                || d.local_solve.is_some() && !d.residual_only
                || !full && d.residual_only && d.local_solve.is_none()
                || d.local_solve.as_ref().is_some_and(|options| {
                    !nonnegative(options.tolerance)
                        || options.initial_outputs.len() != d.outputs.len()
                        || options.initial_outputs.iter().any(|v| !v.is_finite())
                })
            {
                return Err(invalid("Invalid local equation layout."));
            }
            next = d.state_range.end;
        }
        if next != ns
            || model.initial_states.len() != ns
            || model.state_lower.len() != ns
            || model.state_upper.len() != ns
            || !full
                && model.disciplines.iter().any(|d| {
                    !d.residual_only
                        && d.state_range.clone().any(|i| {
                            model.state_lower[i].is_finite() || model.state_upper[i].is_finite()
                        })
                })
            || model.initial_states.iter().enumerate().any(|(i, x)| {
                !x.is_finite() || !(model.state_lower[i]..=model.state_upper[i]).contains(x)
            })
        {
            return Err(invalid("Invalid internal states."));
        }
        let width = nx + if full { ny + ns } else { 0 } + if targets { couplings.len() } else { 0 };
        if model.lower.len() != width
            || model.upper.len() != width
            || model
                .lower
                .iter()
                .zip(&model.upper)
                .any(|(&l, &h)| l.is_nan() || h.is_nan() || l > h)
            || model
                .initial_design
                .iter()
                .enumerate()
                .any(|(i, x)| !x.is_finite() || !(model.lower[i]..=model.upper[i]).contains(x))
            || full
                && model
                    .disciplines
                    .iter()
                    .any(|d| !d.algebraic && !d.residual)
            || full
                && (0..ns).any(|i| {
                    model.lower[nx + ny + i] != model.state_lower[i]
                        || model.upper[nx + ny + i] != model.state_upper[i]
                })
        {
            return Err(invalid("Invalid packed bounds or starting design."));
        }
        Ok(())
    }
}
impl MdoResult {
    fn check_endpoint(&self, p: &PointSummary, last: Option<&Observation>) -> Result<()> {
        let m = &self.model;
        if p.point.len() != m.lower.len() {
            return Err(invalid("Invalid Point width."));
        }
        if let Some(trial) = last {
            let physical = crate::formulation::physical_coordinates(
                p.point.view(),
                &self.design_scales,
                &m.initial_design,
                &m.lower,
                &m.upper,
            )?;
            if physical != trial.packed {
                return Err(invalid("Point and physical endpoint disagree."));
            }
        }
        Ok(())
    }

    fn valid_local_error(&self, error: f64) -> bool {
        let cap = self
            .model
            .disciplines
            .iter()
            .filter_map(|d| d.local_solve.as_ref().map(|options| options.tolerance))
            .fold(0., f64::max);
        (0.0..=cap).contains(&error)
    }

    fn check_analysis(&self, analysis: &AnalysisResult, converged: bool) -> Result<()> {
        let nx = self.design_names.len();
        let ny = self.output_names.len();
        analysis.options.validate()?;
        analysis.history_options.validate()?;
        if self.architecture != Architecture::Mdf
            || analysis.values.dim() != (1, nx + ny)
            || analysis.converged != [converged]
            || analysis.local_error.len() != 1
            || !self.valid_local_error(analysis.local_error[0])
            || analysis.scaled_error.len() != 1
            || analysis.scaled_error[0].is_nan()
            || analysis.scaled_error[0] < 0.
            || (analysis.scaled_error[0] <= analysis.options.tolerance) != converged
            || analysis
                .values
                .iter()
                .enumerate()
                .any(|(i, x)| x.is_infinite() || (x.is_nan() && (converged || i < nx)))
            || analysis.sweeps.len() != 1
            || analysis.calls.len() != self.work.calls.len()
            || analysis.rows.len() != self.work.rows.len()
            || total_rows(&analysis.rows)? > self.work.total()
            || !nonnegative(analysis.elapsed_seconds)
        {
            return Err(invalid("Inconsistent feedback analysis."));
        }
        for sweep in &analysis.history {
            if sweep.rows != [0]
                || sweep.number == 0
                || sweep.incoming.nrows() != 1
                || !self.model.groups.get(sweep.group).is_some_and(|group| {
                    group.cyclic() && group.feedback.len() == sweep.incoming.ncols()
                })
                || sweep.outgoing.dim() != sweep.incoming.dim()
                || sweep.residuals.dim() != sweep.incoming.dim()
                || sweep.residuals.iter().any(|v| v.is_nan())
                || sweep.scaled_error.len() != 1
                || sweep.scaled_error[0].is_nan()
                || sweep.scaled_error[0] < 0.
            {
                return Err(invalid("Inconsistent sweep dimensions or errors."));
            }
        }
        Ok(())
    }

    fn check_trial(&self, trial: &Observation, total: usize) -> Result<()> {
        let nx = self.design_names.len();
        let ny = self.output_names.len();
        let full = matches!(self.architecture, Architecture::Sand | Architecture::Aao);
        let targets = matches!(self.architecture, Architecture::Idf | Architecture::Aao);
        let ng = if full {
            ny + self.model.state_names.len()
        } else {
            0
        };
        let nt = if targets {
            self.model.coupling_columns.len()
        } else {
            0
        };
        if trial.number == 0
            || trial.number > self.n_evaluations
            || trial.discipline_rows > total
            || trial.values.len() != nx + ny
            || trial.scaled_governing.len() != ng
            || trial.scaled_consistency.len() != nt
            || trial.inequalities.len() != total_width(&self.model.inequalities)?
            || trial.equalities.len() != total_width(&self.model.equalities)?
            || trial.packed.len() != nx + ng + nt
            || !trial
                .packed
                .iter()
                .take(nx + ng.min(ny))
                .eq(trial.values.iter().take(nx + ng.min(ny)))
            || !trial.objective_value.is_finite()
            || !nonnegative(trial.elapsed_seconds)
            || !self.valid_local_error(trial.local_error)
            || full && trial.local_error != 0.
            || !nonnegative(trial.scaled_error)
            || !nonnegative(trial.violation)
            || trial.analysis.is_some() != (self.architecture == Architecture::Mdf)
        {
            return Err(invalid("Invalid trial dimensions, counts or values."));
        }
        let error = if let Some(a) = &trial.analysis {
            self.check_analysis(a, true)?;
            if a.values.row(0) != trial.values || a.local_error[0] != trial.local_error {
                return Err(invalid("Trial differs from its feedback solution."));
            }
            a.scaled_error[0]
        } else {
            trial
                .scaled_governing
                .iter()
                .chain(&trial.scaled_consistency)
                .map(|v| v.abs())
                .fold(0., f64::max)
        };
        let violation = trial
            .equalities
            .iter()
            .map(|v| v.abs())
            .chain(trial.inequalities.iter().copied())
            .fold(0., f64::max);
        let bounded = trial
            .packed
            .iter()
            .enumerate()
            .all(|(i, x)| (self.model.lower[i]..=self.model.upper[i]).contains(x));
        if targets
            && self
                .model
                .coupling_columns
                .iter()
                .enumerate()
                .any(|(i, &c)| {
                    crate::scaled_difference(
                        trial.packed[nx + ng + i],
                        trial.values[c],
                        self.model.output_scales[c - nx],
                    ) != trial.scaled_consistency[i]
                })
        {
            return Err(invalid("Target residual disagrees with physical values."));
        }
        if error.max(trial.local_error) != trial.scaled_error
            || violation != trial.violation
            || trial.feasible != (bounded && trial.scaled_error.max(violation) <= self.tolerance)
        {
            return Err(invalid("Trial diagnostics disagree with its residuals."));
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        let total = total_rows(&self.work.rows)?;
        self.settings.analysis.validate()?;
        self.settings.history_options.validate()?;
        if let Some(controls) = self.settings.fallback {
            controls.validate()?;
            if controls.tolerance > self.settings.analysis.tolerance {
                return Err(invalid("The fallback loosens the feedback tolerance."));
            }
        }
        let mut names = std::collections::BTreeSet::new();
        if self.design_names.is_empty()
            || self.output_names.is_empty()
            || self
                .design_names
                .iter()
                .chain(&self.output_names)
                .chain(&self.model.state_names)
                .any(|s| s.trim().is_empty() || !names.insert(s))
            || self.design_scales.len() != self.design_names.len()
            || self
                .design_scales
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.)
            || self.initial_outputs.len() != self.output_names.len()
            || self.initial_outputs.iter().any(|x| !x.is_finite())
            || !nonnegative(self.tolerance)
            || !nonnegative(self.elapsed_seconds)
            || self.work.rows.is_empty()
            || self.work.rows.len() != self.work.calls.len()
            || self.work.max_discipline_rows.is_some_and(|cap| total > cap)
            || self.work.exhausted && self.work.max_discipline_rows.is_none()
        {
            return Err(invalid(
                "Invalid layout, numerical settings or work counts.",
            ));
        }
        self.model.check_model(
            self.design_names.len(),
            self.output_names.len(),
            self.work.rows.len(),
            Some(self.architecture),
        )?;
        self.check_verdict()?;
        self.check_history(total)?;
        self.check_attempts(total)
    }

    fn check_verdict(&self) -> Result<()> {
        let last = self.final_observation.as_ref();
        let point = self.point.as_ref();
        if let Some(p) = point {
            self.check_endpoint(p, last)?;
        }
        let expected_status = if self.work.exhausted {
            "max_discipline_rows"
        } else if let Some(failure) = &self.work.local_failure {
            if matches!(self.architecture, Architecture::Sand | Architecture::Aao) {
                return Err(invalid(
                    "Full formulations do not solve private equations locally.",
                ));
            }
            self.model.check_local_failure(failure)?;
            "local_solve_failed"
        } else if self.failed_analysis.is_some() {
            "analysis_failed"
        } else if let Some(p) = point {
            if p.success && self.feasible != Some(true) {
                "verification_failed"
            } else {
                p.status.as_str()
            }
        } else {
            return Err(invalid("Missing Point result without a model stop."));
        };
        if self.status != expected_status
            || self.status.trim().is_empty()
            || (self.work.exhausted || self.failed_analysis.is_some()) && last.is_some()
            || self.work.exhausted && self.failed_analysis.is_some()
            || self.work.local_failure.is_some()
                && (self.work.exhausted || self.failed_analysis.is_some() || last.is_some())
            || self.consistent != last.map(|v| v.scaled_error <= self.tolerance)
            || self.constraints_satisfied != last.map(|v| v.violation <= self.tolerance)
            || last.is_some_and(|v| self.feasible != Some(v.feasible))
            || self.feasible == Some(true) && last.is_none()
            || self.success != (self.feasible == Some(true) && point.is_some_and(|p| p.success))
        {
            return Err(invalid("Inconsistent final verdict."));
        }
        if let Some(p) = point
            && (p.status.trim().is_empty()
                || p.point.len() < self.design_names.len()
                || last.is_some_and(|v| p.point.len() != v.packed.len())
                || p.history.iter().any(|step| {
                    step.iteration == 0
                        || step.iteration > p.n_iterations
                        || step.point.len() != p.point.len()
                        || !nonnegative(step.elapsed_seconds)
                        || step.step_size.is_some_and(|s| !s.is_finite())
                        || step.curvature_shift.is_some_and(|s| !s.is_finite())
                })
                || !p
                    .history
                    .windows(2)
                    .all(|pair| pair[0].iteration < pair[1].iteration)
                || !nonnegative(p.elapsed_seconds))
        {
            return Err(invalid("Invalid Point history."));
        }
        Ok(())
    }

    fn check_history(&self, total: usize) -> Result<()> {
        let last = self.final_observation.as_ref();
        let mut observed = BTreeMap::<usize, &Observation>::new();
        for trial in self
            .history
            .iter()
            .chain(last)
            .chain(&self.first_feasible)
            .chain(&self.best_feasible)
        {
            self.check_trial(trial, total)?;
            if let Some(old) = observed.insert(trial.number, trial)
                && (old.packed != trial.packed
                    || old.values != trial.values
                    || old.feasible != trial.feasible
                    || old.objective_value != trial.objective_value
                    || old.discipline_rows != trial.discipline_rows
                    || old.local_error != trial.local_error
                    || old.scaled_error != trial.scaled_error
                    || old.violation != trial.violation
                    || old.inequalities != trial.inequalities
                    || old.equalities != trial.equalities
                    || old.scaled_governing != trial.scaled_governing
                    || old.scaled_consistency != trial.scaled_consistency)
            {
                return Err(invalid("Two records disagree about the same evaluation."));
            }
        }
        if self.history.windows(2).any(|pair| {
            pair[0].number >= pair[1].number || pair[0].discipline_rows > pair[1].discipline_rows
        }) || self.first_feasible.is_some() != self.best_feasible.is_some()
            || self
                .history
                .iter()
                .chain(last)
                .filter(|v| v.feasible)
                .any(|v| {
                    self.first_feasible
                        .as_ref()
                        .is_none_or(|first| first.number > v.number)
                        || self
                            .best_feasible
                            .as_ref()
                            .is_none_or(|best| best.objective_value > v.objective_value)
                })
            || self
                .first_feasible
                .as_ref()
                .zip(self.best_feasible.as_ref())
                .is_some_and(|(first, best)| {
                    !first.feasible
                        || !best.feasible
                        || first.number > best.number
                        || best.objective_value > first.objective_value
                })
        {
            return Err(invalid("Contradictory trial history."));
        }
        Ok(())
    }

    fn check_attempts(&self, total: usize) -> Result<()> {
        if let Some(run) = &self.failed_analysis {
            self.check_analysis(run, false)?;
        }
        for (i, attempt) in self.attempts.iter().enumerate() {
            if self.architecture != Architecture::Mdf
                || attempt.initial_outputs.len() != self.output_names.len()
                || attempt.number == 0
                || attempt.number > self.n_evaluations.saturating_add(1)
                || attempt.warm && (!self.settings.warm_start || attempt.fallback)
                || attempt.discipline_rows > total
                || attempt.fallback
                    && (i == 0
                        || self.settings.fallback.is_none()
                        || self.attempts[i - 1].number != attempt.number
                        || self.attempts[i - 1].fallback
                        || !self.attempts[i - 1]
                            .analysis
                            .as_ref()
                            .is_some_and(|a| a.converged == [false]))
                || !attempt.fallback && i > 0 && self.attempts[i - 1].number >= attempt.number
            {
                return Err(invalid("Invalid feedback attempt order or dimensions."));
            }
            if let Some(run) = &attempt.analysis {
                self.check_analysis(run, run.converged == [true])?;
                if total_rows(&run.rows)? != attempt.discipline_rows {
                    return Err(invalid("Attempt work differs from the feedback analysis."));
                }
            } else if (!self.work.exhausted && self.work.local_failure.is_none())
                || i + 1 != self.attempts.len()
            {
                return Err(invalid("Missing feedback result without interruption."));
            }
        }
        Ok(())
    }
}

/// Write one versioned JSON file at a new path.
///
/// Save the complete numerical record, including failed attempts. The parent
/// directory must exist. Reload the result with [`read_results`].
///
/// # Errors
/// Returns an error for inconsistent evidence, an existing file or failed input/output.
pub fn write_results(path: impl AsRef<Path>, result: &MdoResult) -> Result<()> {
    result.validate()?;
    let data = serde_json::to_vec(&Archive {
        format: FORMAT.into(),
        result,
    })
    .map_err(|e| invalid(&e.to_string()))?;
    // Refuse to save a nonfinite value that JSON would silently replace with null.
    let _: Archive<MdoResult> =
        serde_json::from_slice(&data).map_err(|e| invalid(&e.to_string()))?;
    File::create_new(path)
        .and_then(|mut file| file.write_all(&data))
        .map_err(|e| DesignOptError::Io(e.to_string()))
}

/// Read a native numerical archive without constructing or calling a model.
///
/// # Errors
/// Returns an error for failed input/output, an unknown format or inconsistent records.
pub fn read_results(path: impl AsRef<Path>) -> Result<MdoResult> {
    let data = fs::read(path).map_err(|e| DesignOptError::Io(e.to_string()))?;
    let archive: Archive<MdoResult> =
        serde_json::from_slice(&data).map_err(|e| invalid(&e.to_string()))?;
    if archive.format != FORMAT {
        return Err(invalid("Unsupported format."));
    }
    archive.result.validate()?;
    Ok(archive.result)
}
