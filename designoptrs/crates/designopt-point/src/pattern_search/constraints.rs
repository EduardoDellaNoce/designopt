//! Bounded polling with inequality and equality residuals.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1};
mod barrier;
use barrier::Barrier;

use super::{Mesh, Move, PatternSearchOptions, Poll, design_key};
use crate::constrained::{ConstraintResiduals, NonlinearConstraints};
use crate::evaluation::{objective_channel, validate_point};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, Objective, ObservationWitness,
    OptimizationStatus, PointBounds, QualificationEvidence, qualify_result,
};

/// Configure constrained polling with one total physical callback-row cap.
#[derive(Clone, Debug, Default)]
pub struct ConstrainedPatternSearchOptions {
    /// Mesh, constraint rule, total callback-row cap, poll order, and history controls.
    /// Default: [`PatternSearchOptions::default`].
    pub search: PatternSearchOptions,
    /// Skip the constraint row of a poll candidate that its objective already rules out.
    /// Default: `false`.
    ///
    /// The progressive barrier requires both centers, so no objective alone rules out a row there.
    /// Under feasibility-first ranking, a candidate replaces a feasible incumbent only if it is feasible
    /// and its objective is below `incumbent - objective_tolerance`. A candidate whose objective
    /// fails this test cannot be selected, whatever its residuals are. With this switch, such a
    /// candidate gets no constraint callback, and its poll record has no residuals, violation, or
    /// feasibility. The selected designs stay the same while no budget binds. Tradeoff: constraint
    /// counts fall by up to about half near convergence, so budget stops come later.
    /// `rejected_evaluations` then misses residual rejections of skipped candidates, a constraint
    /// error at a skipped candidate is not seen, and `reuse_poll_values` stores no skipped candidate.
    pub skip_ruled_out_constraints: bool,
}

/// Retain one actual objective/residual pair, or one ruling-out objective, for an evaluated physical design.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConstrainedPollEvaluation {
    /// Actual finite bounded callback design.
    pub point: Array1<f64>,
    /// Original scalar; positive infinity explicitly rejects the observation.
    pub objective_value: f64,
    /// Original signed residuals, including inactive or rejecting infinities.
    /// None when `skip_ruled_out_constraints` skipped the constraint row of this candidate.
    pub constraints: Option<ConstraintResiduals>,
    /// Sum of violation excesses beyond physical tolerances; rejection uses positive infinity.
    /// None when the constraint row was skipped.
    pub violation: Option<f64>,
    /// True only for a nonrejected observation meeting physical residual tolerances.
    /// None when the constraint row was skipped.
    pub feasible: Option<bool>,
    /// True if this row became a center. The barrier can select two rows or restore an older row.
    pub accepted: bool,
}

/// Explain one constrained poll independently of retained history.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConstrainedPatternSearchIteration {
    /// One-based attempted poll.
    pub iteration: usize,
    /// Incumbent before this poll.
    pub starting_point: Array1<f64>,
    /// Retained physical design after this poll.
    pub point: Array1<f64>,
    /// Actual original scalar at the retained design; infinity signals rejection.
    pub objective_value: f64,
    /// Actual retained residuals, never finite surrogate residuals.
    pub constraints: ConstraintResiduals,
    /// Retained violation beyond physical tolerances, or infinity for raw rejection.
    pub violation: f64,
    /// True only for verified nonrejected physical feasibility at the retained design.
    pub feasible: bool,
    /// Relative mesh used by this poll.
    pub mesh_size: f64,
    /// Relative frame radius before the update. Coordinate polls use the mesh size.
    pub frame_size: f64,
    /// Barrier limit after the poll. Infinity while unbounded, absent without the barrier.
    pub h_max: Option<f64>,
    /// Infeasible barrier center after the poll, if available.
    pub infeasible_point: Option<Array1<f64>>,
    /// Mesh after acceptance or a complete unsuccessful poll.
    pub next_mesh_size: f64,
    /// True only if every distinct bounded candidate was evaluated.
    pub poll_complete: bool,
    /// Candidates of this poll with an objective/residual pair, independent of retention.
    /// Pairs reused by `reuse_poll_values` count. Candidates whose objective alone ruled them out
    /// under `skip_ruled_out_constraints` also count, because the poll examined them completely.
    pub n_poll_evaluations: usize,
    /// Number of those pairs that `reuse_poll_values` reused without callbacks.
    pub n_reused_values: usize,
    /// Optional owned original poll observations in actual evaluation order.
    pub poll_evaluations: Vec<ConstrainedPollEvaluation>,
    /// True if at least one center changed, including restoration of an older observation.
    pub accepted: bool,
    /// Actual cumulative objective and residual calls; derivative counts are zero.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds including model and progress callback work.
    pub elapsed_seconds: f64,
}

/// Observe each attempted physical poll and return true for an ordinary non-successful stop.
pub type ConstrainedPatternSearchProgressCallback<'a> =
    dyn FnMut(&ConstrainedPatternSearchIteration) -> bool + 'a;

/// Return actual retained physical evidence and geometric termination, without stationarity claims.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConstrainedPatternSearchResult {
    /// Retained finite design inside the supplied box.
    pub point: Array1<f64>,
    /// Actual scalar, absent when no complete initial callback pair could be admitted.
    pub objective_value: Option<f64>,
    /// Original validated starting design.
    pub initial_point: Array1<f64>,
    /// Actual initial scalar, or None when no complete initial endpoint was observed.
    pub initial_objective_value: Option<f64>,
    /// Actual initial residuals, aligned with the initial scalar.
    pub initial_constraints: Option<ConstraintResiduals>,
    /// Actual retained residuals; no independent final callback pair is implied.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Actual violation beyond physical tolerances, or None without a complete observation.
    pub violation: Option<f64>,
    /// Geometric convergence, callback stop, work limit, or unsupported mesh arithmetic.
    pub status: OptimizationStatus,
    /// Algorithm termination before accepted-witness, rejection, and shared-budget qualification.
    pub solver_status: OptimizationStatus,
    /// True only for geometric convergence and verified nonrejected physical feasibility.
    pub success: bool,
    /// Accepted constraint/domain verdict, independent of objective rejection. None means no complete initial observation.
    pub feasible: Option<bool>,
    /// Largest raw residual excess (tolerance zero) of the retained residuals:
    /// `final_constraints.violation()`, or None without a complete observation. Unlike
    /// `violation`, it applies no tolerance, so a feasible design can report a small positive value
    /// up to its tolerance.
    pub constraint_violation: Option<f64>,
    /// Human-readable termination and physical-evidence limits.
    pub message: String,
    /// Attempted polls, including a budget-interrupted poll.
    pub n_iterations: usize,
    /// Actual objective and combined residual callback rows and batches from one total ledger.
    pub counts: EvaluationCounts,
    /// Number of evaluated pairs rejected by objective or residual infinity.
    pub rejected_evaluations: usize,
    /// Final relative mesh.
    pub final_mesh_size: f64,
    /// Total wall-clock seconds including user callbacks.
    pub elapsed_seconds: f64,
    /// Optional selected owned poll records.
    pub history: Vec<ConstrainedPatternSearchIteration>,
}

/// Keep original evidence for a single evaluated pair, including its physical comparison data.
#[derive(Clone)]
struct Observation {
    objective: f64,
    constraints: ConstraintResiduals,
    violation: f64,
    feasible: bool,
    witness: ObservationWitness,
}

/// Name the result of one evaluated poll candidate.
#[derive(Clone)]
enum Polled {
    /// A complete objective/residual observation.
    Observed(Observation),
    /// An objective that cannot beat the feasible incumbent. Its constraint row was skipped.
    RuledOut(f64),
}

/// Copy candidate designs into a matrix with one design per row, in order.
fn rows_matrix(points: &[Array1<f64>]) -> ndarray::Array2<f64> {
    let mut matrix = ndarray::Array2::zeros((points.len(), points[0].len()));
    for (mut target, point) in matrix.rows_mut().into_iter().zip(points) {
        target.assign(point);
    }
    matrix
}

/// Count actual physical callbacks in target order: objective admission, then combined residual admission.
struct PollCalls<'a, 'c> {
    objective: &'a mut dyn Objective,
    constraints: &'a mut NonlinearConstraints<'c>,
    ledger: EvaluationLedger,
    rejected: usize,
    adaptive: bool,
}

impl PollCalls<'_, '_> {
    /// Report a sticky denial or no remaining physical rows. One remaining row can still observe the objective.
    fn exhausted(&self) -> bool {
        self.ledger.exhausted() || self.ledger.remaining() == Some(0)
    }

    /// Report whether either physical callback accepts row batches.
    fn accepts_row_batches(&self) -> bool {
        self.objective.accepts_row_batches() || self.constraints.accepts_row_batches()
    }

    /// Return an actual paired observation, None at a cap, or an explicit callback/data error.
    ///
    /// `cutoff` is the objective that a candidate must stay below to beat a feasible incumbent.
    /// A candidate whose objective is not below it cannot be selected, so its constraint row is
    /// skipped and only its objective returns. `None` always evaluates the constraints.
    fn evaluate(&mut self, point: &Array1<f64>, cutoff: Option<f64>) -> Result<Option<Polled>> {
        if self.exhausted() {
            return Ok(None);
        }
        let Ok(mut objective_reservation) = self.ledger.reserve(1, 0) else {
            return Ok(None);
        };
        objective_reservation.begin_objective(1)?;
        let objective = self.objective.evaluate(point.view())?;
        let objective = self.constraints.checked_objective(objective)?;
        if self.ruled_out(objective, cutoff) {
            return Ok(Some(Polled::RuledOut(objective)));
        }
        let Ok(mut constraint_reservation) = self.ledger.reserve(0, 1) else {
            return Ok(None);
        };
        constraint_reservation.begin_constraints(1)?;
        let constraints = self.constraints.evaluate(point.view())?;
        self.observe(point, objective, constraints)
            .map(|observation| Some(Polled::Observed(observation)))
    }

    /// Return whether `cutoff` rules out an objective, and count an objective rejection then.
    /// A ruled-out candidate has no constraint row, so only its objective can reject it.
    fn ruled_out(&mut self, objective: f64, cutoff: Option<f64>) -> bool {
        // Neither value is NaN: the objective passed its check, and a feasible incumbent is finite.
        let ruled_out = cutoff.is_some_and(|cutoff| objective >= cutoff);
        self.rejected += usize::from(ruled_out && objective == f64::INFINITY);
        ruled_out
    }

    /// Return the results of independent poll candidates, channel by channel.
    ///
    /// Admit all objective rows and evaluate them. Then admit and evaluate the constraint rows of
    /// the candidates that `cutoff` does not rule out. A row-batch callback receives its channel in
    /// one call. Return no results when either admission fails; charged objective work stays
    /// counted, as for one candidate.
    fn evaluate_rows(
        &mut self,
        points: &[Array1<f64>],
        cutoff: Option<f64>,
    ) -> Result<Vec<Polled>> {
        if points.is_empty() || self.exhausted() {
            return Ok(Vec::new());
        }
        let matrix = rows_matrix(points);
        let Ok(mut objective_reservation) = self.ledger.reserve(points.len(), 0) else {
            return Ok(Vec::new());
        };
        let objectives =
            objective_channel(self.objective, matrix.view(), &mut objective_reservation)?;
        let objectives = objectives
            .iter()
            .map(|&value| self.constraints.checked_objective(value))
            .collect::<Result<Vec<_>>>()?;
        let kept: Vec<usize> = (0..points.len())
            .filter(|&row| !self.ruled_out(objectives[row], cutoff))
            .collect();
        let Ok(mut constraint_reservation) = self.ledger.reserve(0, kept.len()) else {
            return Ok(Vec::new());
        };
        let mut residuals = self
            .constraints
            .evaluate_channel(
                matrix.select(ndarray::Axis(0), &kept).view(),
                &mut constraint_reservation,
            )?
            .into_iter();
        let mut results = Vec::with_capacity(points.len());
        for (row, (point, objective)) in points.iter().zip(objectives).enumerate() {
            if kept.binary_search(&row).is_err() {
                results.push(Polled::RuledOut(objective));
                continue;
            }
            let constraints = residuals.next().expect("one residual record per kept row");
            results.push(Polled::Observed(self.observe(
                point,
                objective,
                constraints,
            )?));
        }
        Ok(results)
    }

    /// Classify one objective/residual pair: rejection, physical feasibility, and violation.
    fn observe(
        &mut self,
        point: &Array1<f64>,
        objective: f64,
        constraints: ConstraintResiduals,
    ) -> Result<Observation> {
        let rejected = objective == f64::INFINITY
            || constraints.inequality.iter().any(|&c| c == f64::INFINITY)
            || constraints.equality.iter().any(|h| !h.is_finite());
        self.rejected += usize::from(rejected);
        let physical_feasible = constraints.feasible(&self.constraints.tolerances)?;
        let feasible = !rejected && physical_feasible;
        let violation = if rejected {
            f64::INFINITY
        } else {
            constraints
                .inequality
                .iter()
                .zip(&self.constraints.tolerances.inequality)
                .map(|(c, t)| (c - t).max(0.0))
                .chain(
                    constraints
                        .equality
                        .iter()
                        .zip(&self.constraints.tolerances.equality)
                        .map(|(h, t)| (h.abs() - t).max(0.0)),
                )
                .sum::<f64>()
        };
        if !self.adaptive && !rejected && !violation.is_finite() {
            return Err(DesignOptError::Numerical(
                "sum of physical constraint violations exceeded the finite supported range".into(),
            ));
        }
        Ok(Observation {
            witness: ObservationWitness::new(
                point.clone(),
                Some(objective),
                physical_feasible,
                None,
            )?,
            objective,
            constraints,
            violation,
            feasible,
        })
    }
}

/// Evaluate the leading candidates of a complete poll that need callbacks as paired row batches.
///
/// A candidate needs callbacks when `reuse` is false or no observation is stored for it. Each
/// candidate needs at most one objective row and one constraint row, so admit as many candidates
/// as half the remaining rows hold. The row-by-row poll evaluates the same leading candidates
/// completely. Return one result per admitted candidate, in poll order. The poll loop evaluates any
/// later candidate row by row, which records the budget stop and any partial objective work.
fn complete_poll_observations(
    calls: &mut PollCalls<'_, '_>,
    current: &Array1<f64>,
    moves: &[Move],
    known: &HashMap<Vec<u64>, Observation>,
    reuse: bool,
    cutoff: Option<f64>,
) -> Result<Vec<Polled>> {
    let mut points = Vec::new();
    for step in moves {
        let candidate = step.point(current);
        if !(reuse && known.contains_key(&design_key(&candidate))) {
            points.push(candidate);
        }
    }
    let admitted = calls
        .ledger
        .remaining()
        .map_or(points.len(), |rest| (rest / 2).min(points.len()));
    points.truncate(admitted);
    calls.evaluate_rows(&points, cutoff)
}

/// Compare actual physical feasibility first, then tolerance-adjusted violation and objective.
/// Two infeasible violations are close within 1e-8 absolute plus 1e-5 relative.
fn improves(candidate: &Observation, current: &Observation, objective_tolerance: f64) -> bool {
    if candidate.feasible != current.feasible {
        return candidate.feasible;
    }
    if candidate.feasible {
        return candidate.objective < current.objective - objective_tolerance;
    }
    if candidate.violation < current.violation - f64::EPSILON {
        return true;
    }
    // The near-tie band has a fixed absolute part 1e-8 in violation units and a relative part
    // 1e-5. The absolute part dominates below a violation of 1e-3. Below about 1e-8, all
    // violations are close, so the objective ranks them.
    let close = candidate.violation == current.violation
        || (candidate.violation.is_finite()
            && current.violation.is_finite()
            && (candidate.violation - current.violation).abs()
                <= 1e-8 + 1e-5 * current.violation.abs());
    close && candidate.objective < current.objective - objective_tolerance
}

/// Minimize a finite or explicitly rejected scalar by bounded polling.
///
/// The [module](mod@crate::pattern_search) describes the polls and the progressive barrier.
/// The default rule uses one center and compares feasibility first.
///
/// 1. a feasible observation beats an infeasible one, whatever the objectives;
/// 2. two feasible observations compare the objective decrease against `objective_tolerance`;
/// 3. two infeasible observations compare the summed residual excess beyond the tolerances;
/// 4. close violations (absolute `1e-8` plus relative `1e-5`) let the objective break the tie.
///
/// This ranking needs no penalty weight, so objective and residual units never mix. A candidate is
/// feasible when every inequality meets `c <= tolerance` and every equality `|h| <= tolerance`.
/// Under [`NonfiniteModelPolicy::Reject`](crate::constrained::NonfiniteModelPolicy::Reject), a
/// `+inf` objective or residual or an infinite equality rejects the observation, and a `-inf`
/// inequality is inactive; under the default policy, a nonfinite value is an error. Success
/// requires the geometric stop and a nonrejected feasible retained observation; a converged run
/// whose retained objective is `+inf` reports
/// [`OptimizationStatus::RejectedDesign`](crate::OptimizationStatus::RejectedDesign). The final
/// residuals come from that retained observation; no fresh final callback runs. Failure to find a
/// feasible design does not prove infeasibility.
///
/// Each candidate admits its objective row before its constraint row; a later denial keeps the
/// charged objective work, and a denied trial keeps the preceding accepted witness. With
/// `complete_poll` and a callback that accepts row batches, all objective rows of a poll are
/// evaluated before all its constraint rows, so a stateful callback sees this other order.
///
/// # Errors
///
/// - `InvalidInput` for invalid options, a start that is not finite or lies outside `bounds`, or
///   tolerances that are not finite and nonnegative.
/// - `Evaluation` for a NaN residual, a NaN or `-inf` objective, or another nonfinite value that
///   the nonfinite policy of `constraints` refuses.
/// - `Numerical` when a summed violation overflows in ordinary coordinate search.
///   Adaptive polls return `NumericalError` for nonfinite ranking data.
/// - Errors of the callbacks pass through.
pub fn pattern_search_with_constraints(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    constraints: &mut NonlinearConstraints<'_>,
    options: &ConstrainedPatternSearchOptions,
    mut progress: Option<&mut ConstrainedPatternSearchProgressCallback<'_>>,
) -> Result<ConstrainedPatternSearchResult> {
    let start = Instant::now();
    options.search.validate()?;
    validate_point(initial_point, &PointBounds::from(bounds))?;
    let widths = bounds.lengths();
    if widths.iter().any(|w| !w.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "constrained pattern search requires finite representable box widths".into(),
        ));
    }
    let tolerances = &constraints.tolerances;
    if constraints.rows_known()
        && tolerances.inequality.is_empty()
        && tolerances.equality.is_empty()
        || tolerances
            .inequality
            .iter()
            .chain(&tolerances.equality)
            .any(|t| !t.is_finite() || *t < 0.0)
    {
        return Err(DesignOptError::InvalidInput("constrained pattern search requires at least one residual and finite nonnegative tolerances".into()));
    }
    let search = &options.search;
    let mut calls = PollCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: search.max_evaluations,
        }),
        rejected: 0,
        adaptive: search.adaptive(),
    };
    let mut current = initial_point.to_owned();
    // The initial point has no incumbent, so its constraint row is always evaluated.
    let initial = match calls.evaluate(&current, None)? {
        Some(Polled::Observed(observation)) => Some(observation),
        Some(Polled::RuledOut(_)) => unreachable!("no cutoff rules out the initial point"),
        None => None,
    };
    let mut observation = initial.clone();
    let mut mesh = Mesh::new(search, bounds, widths)?;
    let mut barrier = initial
        .as_ref()
        .filter(|_| search.barrier())
        .map(Barrier::new);
    let mut n_iterations = 0;
    let mut history = VecDeque::new();
    let mut known = HashMap::new();
    if search.reuse_poll_values
        && let Some(observed) = &initial
    {
        known.insert(design_key(&current), observed.clone());
    }
    let mut status = if initial.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let mut message = "Maximum constrained poll iterations reached.";
    let diagnostics = search.retain_history || progress.is_some();

    for iteration in 1..=search.max_iterations {
        let Some(incumbent) = observation.as_ref() else {
            break;
        };
        if calls.exhausted() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if search.adaptive() && !incumbent.violation.is_finite() {
            status = OptimizationStatus::NumericalError;
            message = "The initial objective or violation is not finite.";
            break;
        }
        let old_infeasible = barrier.as_ref().and_then(Barrier::infeasible).cloned();
        let second = old_infeasible
            .as_ref()
            .filter(|_| incumbent.feasible)
            .map(|row| &row.witness.point);
        let (moves, lost_motion) = match mesh.poll(&current, second)? {
            Poll::Ready { moves, lost_motion } => (moves, lost_motion),
            Poll::Stop(reason, explanation) => {
                status = reason;
                message = explanation;
                break;
            }
        };
        let candidate_count = moves.len();
        // A candidate whose objective is not below this cutoff cannot beat the feasible incumbent.
        let cutoff =
            (options.skip_ruled_out_constraints && incumbent.feasible && barrier.is_none())
                .then_some(incumbent.objective - search.objective_tolerance);
        // A complete poll evaluates every candidate. With a row-batch callback, the candidates that
        // need callbacks form one objective batch and then one constraint batch. The loop reads
        // those observations in poll order. A candidate after the batch uses the row-by-row call.
        let mut batch_observations = if search.complete_poll && calls.accepts_row_batches() {
            complete_poll_observations(
                &mut calls,
                &current,
                &moves,
                &known,
                search.reuse_poll_values,
                cutoff,
            )?
        } else {
            Vec::new()
        }
        .into_iter();
        let mut evaluated = 0;
        let mut reused = 0;
        let mut selected = incumbent.clone();
        let mut selected_index = None;
        let mut evaluations = Vec::new();
        let mut budget = false;
        let mut finite = true;
        for (index, step) in moves.into_iter().enumerate() {
            let candidate_point = step.point(&current);
            let key = search
                .reuse_poll_values
                .then(|| design_key(&candidate_point));
            let stored = key.as_ref().and_then(|key| known.get(key).cloned());
            let polled = if let Some(stored) = stored {
                reused += 1;
                Polled::Observed(stored)
            } else {
                let observed = match batch_observations.next() {
                    Some(observed) => Some(observed),
                    None => calls.evaluate(&candidate_point, cutoff)?,
                };
                let Some(observed) = observed else {
                    budget = true;
                    break;
                };
                if let (Some(key), Polled::Observed(observation)) = (key, &observed) {
                    known.insert(key, observation.clone());
                }
                observed
            };
            evaluated += 1;
            let candidate = match polled {
                Polled::Observed(candidate) => candidate,
                Polled::RuledOut(objective) => {
                    finite &= objective.is_finite();
                    // The objective alone shows that this candidate cannot be selected.
                    if diagnostics {
                        evaluations.push(ConstrainedPollEvaluation {
                            point: candidate_point,
                            objective_value: objective,
                            constraints: None,
                            violation: None,
                            feasible: None,
                            accepted: false,
                        });
                    }
                    continue;
                }
            };
            if diagnostics {
                evaluations.push(ConstrainedPollEvaluation {
                    point: candidate_point,
                    objective_value: candidate.objective,
                    constraints: Some(candidate.constraints.clone()),
                    violation: Some(candidate.violation),
                    feasible: Some(candidate.feasible),
                    accepted: false,
                });
            }
            finite &= candidate.violation.is_finite();
            // The barrier ranks infeasible observations separately. A feasible
            // candidate still qualifies against the original incumbent only once.
            let qualifies = if let Some(barrier) = barrier.as_mut()
                && !candidate.feasible
            {
                barrier.consider(
                    candidate,
                    index,
                    old_infeasible.as_ref(),
                    search.objective_tolerance,
                )
            } else if improves(&candidate, incumbent, search.objective_tolerance) {
                if selected_index.is_none() || improves(&candidate, &selected, 0.0) {
                    selected = candidate;
                    selected_index = Some(index);
                }
                true
            } else {
                false
            };
            if qualifies && !search.complete_poll {
                break;
            }
        }
        let complete = evaluated == candidate_count;
        let (expand, accepted, infeasible_index) = if let Some(barrier) = barrier.as_mut() {
            let update = barrier.update(selected_index.is_some());
            if !selected.feasible {
                selected = barrier.infeasible().expect("infeasible incumbent").clone();
            }
            update
        } else {
            (selected_index.is_some(), selected_index.is_some(), None)
        };
        let selected_point = selected.witness.point.clone();
        if diagnostics {
            for index in [selected_index, infeasible_index].into_iter().flatten() {
                evaluations[index].accepted = true;
            }
        }
        let old_mesh = mesh.size;
        let frame_size = mesh.frame;
        let termination = if search.adaptive() && !finite {
            Some((
                OptimizationStatus::NumericalError,
                "A poll objective or violation is not finite.",
            ))
        } else if !accepted && lost_motion {
            Some((
                OptimizationStatus::NoRepresentableProgress,
                "A free coordinate cannot move in this poll frame.",
            ))
        } else {
            mesh.update(expand, !accepted && complete)
        };
        n_iterations = iteration;
        let record = ConstrainedPatternSearchIteration {
            iteration,
            starting_point: current,
            point: selected_point.clone(),
            objective_value: selected.objective,
            constraints: selected.constraints.clone(),
            violation: selected.violation,
            feasible: selected.feasible,
            mesh_size: old_mesh,
            frame_size,
            h_max: barrier.as_ref().map(|b| b.h_max),
            infeasible_point: barrier
                .as_ref()
                .and_then(Barrier::infeasible)
                .map(|row| row.witness.point.clone()),
            next_mesh_size: mesh.size,
            poll_complete: complete,
            n_poll_evaluations: evaluated,
            n_reused_values: reused,
            poll_evaluations: evaluations,
            accepted,
            counts: calls.ledger.counts(),
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        current = selected_point;
        observation = Some(selected);
        let stop = progress.as_mut().is_some_and(|callback| callback(&record));
        if search.retain_history {
            crate::results::retain_record(
                &mut history,
                record,
                search.history_stride,
                search.history_limit,
                |r| r.iteration,
            );
        }
        if stop && (search.adaptive() || !budget) {
            status = OptimizationStatus::Stopped;
            message = "Stopped by progress callback without a convergence certificate.";
            break;
        }
        if budget && (!accepted || !search.adaptive()) {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if let Some((reason, explanation)) = termination {
            status = reason;
            message = explanation;
            break;
        }
        if budget || calls.exhausted() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
    }
    let evidence = observation
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |accepted| {
            QualificationEvidence::Known(accepted.witness.feasible)
        });
    let mut qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged && observation.as_ref().is_some_and(|v| v.feasible),
        evidence,
        calls.ledger.exhausted(),
    );
    if qualified.solver_status == OptimizationStatus::Converged
        && qualified.status != OptimizationStatus::MaxEvaluations
        && observation
            .as_ref()
            .is_some_and(|accepted| accepted.objective == f64::INFINITY)
    {
        qualified.status = OptimizationStatus::RejectedDesign;
        qualified.success = false;
    }
    if qualified.status == OptimizationStatus::MaxEvaluations {
        message = "Total callback-row budget exhausted; no incomplete poll certified convergence.";
    }
    let mut message = message.to_owned();
    if qualified.status == OptimizationStatus::RejectedDesign {
        message.push_str(
            " The accepted objective explicitly rejected this design with positive infinity.",
        );
    } else if qualified.feasible == Some(false) {
        message.push_str(" The accepted physical residuals violate a required constraint.");
    } else if qualified.feasible.is_none() {
        message
            .push_str(" No complete initial observation supplies physical feasibility evidence.");
    }
    Ok(ConstrainedPatternSearchResult {
        point: current,
        objective_value: observation.as_ref().map(|v| v.objective),
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial.as_ref().map(|v| v.objective),
        initial_constraints: initial.map(|v| v.constraints),
        final_constraints: observation.as_ref().map(|v| v.constraints.clone()),
        violation: observation.as_ref().map(|v| v.violation),
        constraint_violation: observation.as_ref().map(|v| v.constraints.violation()),
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message,
        n_iterations,
        counts: calls.ledger.counts(),
        rejected_evaluations: calls.rejected,
        final_mesh_size: mesh.size,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}
