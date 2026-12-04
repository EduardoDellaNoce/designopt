//! Minimize bounded finite scalars by evaluating adaptive coordinate polls.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use crate::evaluation::{CountedObjective, validate_point};
use crate::{
    EvaluationCounts, Objective, ObservationWitness, OptimizationStatus, PointBounds,
    QualificationEvidence, qualify_result,
};

mod constraints;
pub use constraints::{
    ConstrainedPatternSearchIteration, ConstrainedPatternSearchOptions,
    ConstrainedPatternSearchProgressCallback, ConstrainedPatternSearchResult,
    ConstrainedPollEvaluation, pattern_search_with_constraints,
};

/// Configure box-constrained coordinate polling without objective derivatives.
///
/// Mesh sizes are relative to box widths.
#[derive(Clone, Debug)]
pub struct PatternSearchOptions {
    /// Maximum attempted coordinate polls, including a budget-interrupted poll. Default: `100`.
    pub max_iterations: usize,
    /// Total objective and nonlinear-constraint row cap; `None` means no cap. Zero prevents initial
    /// model work. Default: `Some(10_000)`.
    pub max_evaluations: Option<usize>,
    /// Positive finite initial mesh relative to each coordinate's box width. Default: `0.1`.
    pub initial_mesh_size: f64,
    /// Finite factor greater than one applied after improvement. Default: `2.0`.
    pub mesh_expansion: f64,
    /// Finite factor in `(0, 1)` applied after a complete unsuccessful poll. Default: `0.5`.
    pub mesh_contraction: f64,
    /// Positive finite relative mesh tolerance for geometric convergence. Default: `1e-6`.
    pub mesh_tolerance: f64,
    /// Required finite nonnegative objective decrease beyond the current scalar. Default: `0.0`.
    pub objective_tolerance: f64,
    /// Evaluate every poll direction and select the best qualifying point. Default: `false`
    /// (first improvement).
    ///
    /// An objective that accepts row batches then receives the candidates of one poll in one call.
    /// Tradeoff: first-improvement polling costs fewer rows per poll but can follow a different
    /// optimization path.
    pub complete_poll: bool,
    /// Shuffle each poll; false uses lexicographic coordinate-point order. Default: `false`.
    pub randomize_poll: bool,
    /// Reproducible ChaCha8 seed, used only when poll order is randomized. Default: `0`.
    pub random_seed: u64,
    /// Reuse the stored value of a candidate whose coordinates repeat exactly. Default: `false`.
    ///
    /// A coordinate near a bound clips to the same candidate in every poll while the incumbent
    /// stays and the mesh is larger than the distance to the bound. Revisited mesh points can
    /// also repeat bit for bit. With this switch, the search keeps one value per evaluated
    /// design and reuses it. The callback counts and the budget stops change. A nondeterministic
    /// objective is not sampled again at a repeated design. The store holds one design per value.
    pub reuse_poll_values: bool,
    /// Keep diagnostic records independently of progress callbacks. Default: `true`.
    pub retain_history: bool,
    /// Positive history spacing. First and latest records are also selected. Default: `1`.
    pub history_stride: usize,
    /// Positive cap retaining the most recent selected records. Default: `None` (no cap).
    pub history_limit: Option<usize>,
}

impl Default for PatternSearchOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: Some(10_000),
            initial_mesh_size: 0.1,
            mesh_expansion: 2.0,
            mesh_contraction: 0.5,
            mesh_tolerance: 1e-6,
            objective_tolerance: 0.0,
            complete_poll: false,
            randomize_poll: false,
            random_seed: 0,
            reuse_poll_values: false,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl PatternSearchOptions {
    /// Validate finite mesh controls, objective tolerance, and positive retention controls.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("initial_mesh_size", self.initial_mesh_size),
            ("mesh_tolerance", self.mesh_tolerance),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if !self.mesh_expansion.is_finite() || self.mesh_expansion <= 1.0 {
            return Err(DesignOptError::InvalidInput(
                "mesh_expansion must be finite and greater than one".into(),
            ));
        }
        if !self.mesh_contraction.is_finite()
            || self.mesh_contraction <= 0.0
            || self.mesh_contraction >= 1.0
        {
            return Err(DesignOptError::InvalidInput(
                "mesh_contraction must lie in (0, 1)".into(),
            ));
        }
        if !self.objective_tolerance.is_finite() || self.objective_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "objective_tolerance must be finite and nonnegative".into(),
            ));
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_stride and supplied history_limit must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Store one evaluated coordinate-poll candidate and its acceptance decision.
#[derive(Clone, Debug)]
pub struct PollEvaluation {
    /// Finite evaluated candidate inside the box.
    pub point: Array1<f64>,
    /// Finite candidate scalar.
    pub objective_value: f64,
    /// True for the selected candidate, at most once within each poll.
    pub accepted: bool,
}

/// Explain an attempted coordinate poll independently of history retention.
#[derive(Clone, Debug)]
pub struct PatternSearchIteration {
    /// One-based attempted poll number.
    pub iteration: usize,
    /// Incumbent design before polling. The incumbent is the best retained candidate.
    pub starting_point: Array1<f64>,
    /// Selected design after the poll, or the previous incumbent.
    pub point: Array1<f64>,
    /// Scalar at the selected design.
    pub objective_value: f64,
    /// Relative mesh used to generate this poll.
    pub mesh_size: f64,
    /// Relative mesh after acceptance or a complete unsuccessful poll.
    pub next_mesh_size: f64,
    /// True only when all nonzero unique bounded coordinate candidates were evaluated.
    pub poll_complete: bool,
    /// Number of candidates with a value, independent of diagnostic storage. Reused values count.
    pub n_poll_evaluations: usize,
    /// Number of those candidates whose stored value `reuse_poll_values` reused without a callback.
    pub n_reused_values: usize,
    /// Evaluated candidates in their actual order when diagnostics are requested.
    pub poll_evaluations: Vec<PollEvaluation>,
    /// True when this poll selected a strictly improving candidate.
    pub accepted: bool,
    /// Actual cumulative model work. Gradient work is always zero.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe each attempted poll and return true to request an ordinary non-successful stop.
pub type PatternSearchProgressCallback<'a> = dyn FnMut(&PatternSearchIteration) -> bool + 'a;

/// Return a bounded derivative-free endpoint with mesh and model-work evidence.
///
/// `Converged` means a complete unsuccessful poll reduced the mesh to tolerance,
/// or every variable was fixed. Mesh convergence does not certify gradient stationarity.
/// The feasibility flag covers the supplied box only. General constraints are not evaluated.
#[derive(Clone, Debug)]
pub struct PatternSearchResult {
    /// Finite retained design inside the supplied box.
    pub point: Array1<f64>,
    /// Finite retained scalar, or None when a zero budget prevents the initial call.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, or None when the initial call cannot be made.
    pub initial_objective_value: Option<f64>,
    /// Ordinary termination reason, independent of retained records.
    pub status: OptimizationStatus,
    /// Algorithm termination before shared-budget and accepted-observation qualification.
    pub solver_status: OptimizationStatus,
    /// True only after geometric convergence and verified box feasibility.
    pub success: bool,
    /// Accepted observation's box verdict. None means initialization supplied no observation.
    pub feasible: Option<bool>,
    /// Human-readable termination evidence and convergence limitations.
    pub message: String,
    /// Attempted polls, including a budget-interrupted poll.
    pub n_iterations: usize,
    /// Invoked objective work; no gradients are calculated.
    pub counts: EvaluationCounts,
    /// Relative mesh after the final attempted poll.
    pub final_mesh_size: f64,
    /// Total wall-clock seconds, including callback time.
    pub elapsed_seconds: f64,
    /// Optional selected diagnostic records.
    pub history: Vec<PatternSearchIteration>,
}

/// Minimize a bounded finite scalar through adaptive positive and negative coordinate polling.
///
/// `initial_point` is a finite design inside `bounds`. Box widths must be finite and
/// representable; fixed coordinates are valid. `progress` observes each attempted poll and can
/// request a stop. The result holds the best retained design, scalar, box feasibility,
/// termination, counts, time, and history. Budget exhaustion is an ordinary result, and no
/// objective call exceeds `max_evaluations`, including an interrupted complete poll.
///
/// # Algorithm and limits
///
/// Each poll evaluates the incumbent (the best retained design) plus and minus `mesh_size *
/// box_width` along each free coordinate, clipped to the box, without duplicates or unchanged
/// points. First-improvement polling stops at the first qualifying decrease in the selected
/// order. Complete polling compares every qualifying candidate and selects the best scalar. Both
/// policies compare the objective tolerance against the incumbent only once. The mesh expands
/// after an accepted poll and contracts only after a complete unsuccessful poll. The search stops
/// geometrically when that contraction reaches `mesh_tolerance`. A nonfixed box with no
/// representable coordinate motion returns `NoRepresentableProgress`.
///
/// For an objective with a Lipschitz-continuous gradient and zero `objective_tolerance`, a complete
/// unsuccessful poll on a small mesh bounds the projected gradient by a multiple of the mesh size. `Converged` therefore requires that contraction; an
/// incomplete unsuccessful poll cannot justify it. Geometric convergence does not certify
/// stationarity of a nonsmooth objective, and no global-optimum certificate is produced.
///
/// # Errors
///
/// `InvalidInput` when `options` fails [`PatternSearchOptions::validate`], or when
/// `initial_point` is not finite, lies outside `bounds`, or a box width is not finite. Errors of
/// the callbacks pass through.
///
/// # Examples
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_point::{PatternSearchOptions, pattern_search};
/// use ndarray::{ArrayView1, array};
///
/// // A nonsmooth objective: coordinate polling needs no derivatives.
/// let mut objective = |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> {
///     Ok((x[0] - 0.5).abs() + (x[1] + 0.25).abs())
/// };
/// let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
/// let options = PatternSearchOptions::default();
/// let result = pattern_search(&mut objective, array![0.0, 0.0].view(), &bounds, &options, None)?;
/// assert!(result.success);
/// assert!((result.point[0] - 0.5).abs() < 1e-5 && (result.point[1] + 0.25).abs() < 1e-5);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn pattern_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &PatternSearchOptions,
    progress: Option<&mut PatternSearchProgressCallback<'_>>,
) -> Result<PatternSearchResult> {
    let mut calls = CountedObjective::new(objective, options.max_evaluations);
    pattern_search_counted(
        &mut calls,
        initial_point,
        &PointBounds::from(bounds),
        options,
        progress,
    )
}

/// Poll finite-width bounds through an existing physical or transformed scalar boundary.
///
/// The adapter owns work limits and count scope. Ignore options.max_evaluations here.
/// A transformed adapter counts merit rows locally; its callback owns physical admission.
/// Retain the accepted observation for qualification. Do not invoke a fresh final callback.
pub(crate) fn pattern_search_counted(
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &PatternSearchOptions,
    mut progress: Option<&mut PatternSearchProgressCallback<'_>>,
) -> Result<PatternSearchResult> {
    let start = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
    let finite_bounds = bounds.finite_box()?;
    let bounds = &finite_bounds;
    let widths = bounds.lengths();
    if widths.iter().any(|width| !width.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "pattern_search requires finite representable box widths".into(),
        ));
    }
    let all_fixed = widths.iter().all(|&width| width == 0.0);
    let mut current = initial_point.to_owned();
    let initial_value = calls.evaluate(current.view())?;
    let mut value = initial_value;
    let mut witness = initial_value
        .map(|scalar| ObservationWitness::new(current.clone(), Some(scalar), true, None))
        .transpose()?;
    let mut mesh = options.initial_mesh_size;
    let mut history = VecDeque::new();
    let mut known = HashMap::new();
    if options.reuse_poll_values
        && let Some(scalar) = initial_value
    {
        known.insert(design_key(&current), scalar);
    }
    let mut n_iterations = 0;
    let mut status = if value.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let mut message = "Maximum coordinate-poll iterations reached.";
    let diagnostics = options.retain_history || progress.is_some();
    let mut generator = ChaCha8Rng::seed_from_u64(options.random_seed);

    for iteration in 1..=options.max_iterations {
        let Some(current_value) = value else { break };
        if calls.remaining() == Some(0) || calls.ledger().exhausted() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let mut moves = poll_moves(&current, &widths, bounds, mesh);
        if moves.is_empty() {
            if all_fixed {
                status = OptimizationStatus::Converged;
                message = "Every coordinate is fixed. No bounded design motion is available.";
            } else {
                status = OptimizationStatus::NoRepresentableProgress;
                message = "No different bounded coordinate poll is representable. Stationarity was not verified.";
            }
            break;
        }
        if options.randomize_poll {
            moves.shuffle(&mut generator);
        }
        let candidate_count = moves.len();
        // A complete poll evaluates every candidate, so a row-batch objective receives the
        // candidates that need a callback in one admitted batch. The loop below reads those
        // values in poll order. A candidate after the batch uses the row-by-row call.
        let mut batch_values = if options.complete_poll && calls.accepts_row_batches() {
            complete_poll_values(calls, &current, &moves, &known, options.reuse_poll_values)?
        } else {
            Vec::new()
        }
        .into_iter();
        let mut evaluations = Vec::new();
        let mut evaluated = 0;
        let mut reused = 0;
        let mut selected_point = current.clone();
        let mut selected_value = current_value;
        let mut selected_index = None;
        let mut budget_exhausted = false;
        for (index, (coordinate, coordinate_value)) in moves.into_iter().enumerate() {
            let mut candidate = current.clone();
            candidate[coordinate] = coordinate_value;
            let key = options.reuse_poll_values.then(|| design_key(&candidate));
            let stored = key.as_ref().and_then(|key| known.get(key).copied());
            let candidate_value = if let Some(stored) = stored {
                reused += 1;
                stored
            } else {
                let observed = match batch_values.next() {
                    Some(value) => Some(value),
                    None => calls.evaluate(candidate.view())?,
                };
                let Some(observed) = observed else {
                    budget_exhausted = true;
                    break;
                };
                if let Some(key) = key {
                    known.insert(key, observed);
                }
                observed
            };
            evaluated += 1;
            if diagnostics {
                evaluations.push(PollEvaluation {
                    point: candidate.clone(),
                    objective_value: candidate_value,
                    accepted: false,
                });
            }
            let qualifies = candidate_value < current_value - options.objective_tolerance;
            if qualifies && (selected_index.is_none() || candidate_value < selected_value) {
                selected_point = candidate;
                selected_value = candidate_value;
                selected_index = Some(index);
                if !options.complete_poll {
                    break;
                }
            }
        }
        let poll_complete = evaluated == candidate_count;
        let accepted = selected_index.is_some();
        if diagnostics && let Some(index) = selected_index {
            evaluations[index].accepted = true;
        }
        let old_mesh = mesh;
        if accepted {
            mesh *= options.mesh_expansion;
        } else if poll_complete {
            mesh *= options.mesh_contraction;
        }
        n_iterations = iteration;
        let record = PatternSearchIteration {
            iteration,
            starting_point: current,
            point: selected_point.clone(),
            objective_value: selected_value,
            mesh_size: old_mesh,
            next_mesh_size: mesh,
            poll_complete,
            n_poll_evaluations: evaluated,
            n_reused_values: reused,
            poll_evaluations: evaluations,
            accepted,
            counts: calls.refresh_counts(),
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        current = selected_point;
        value = Some(selected_value);
        if accepted {
            witness = Some(ObservationWitness::new(current.clone(), value, true, None)?);
        }
        let requested_stop = progress.as_mut().is_some_and(|callback| callback(&record));
        if options.retain_history {
            retain_record(&mut history, record, options);
        }
        if budget_exhausted {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if requested_stop {
            status = OptimizationStatus::Stopped;
            message =
                "Stopped by the progress callback without a geometric-convergence certificate.";
            break;
        }
        if !mesh.is_finite() {
            status = OptimizationStatus::NumericalError;
            message = "Mesh expansion overflowed. No convergence certificate was produced.";
            break;
        }
        if !accepted && poll_complete && mesh <= options.mesh_tolerance {
            status = OptimizationStatus::Converged;
            message = "A complete unsuccessful coordinate poll reduced the mesh to tolerance. This is geometric convergence, without a gradient-stationarity or global-optimum certificate.";
            break;
        }
        if calls.remaining() == Some(0) || calls.ledger().exhausted() {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
    }

    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |accepted| {
            QualificationEvidence::Known(accepted.feasible)
        });
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        calls.ledger().exhausted(),
    );
    if qualified.status == OptimizationStatus::MaxEvaluations {
        message = "Shared callback-row or inner merit budget exhausted. An incomplete poll does not certify geometric convergence.";
    }
    Ok(PatternSearchResult {
        point: current,
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial_value,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message: message.into(),
        n_iterations,
        counts: calls.refresh_counts(),
        final_mesh_size: mesh,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}

/// Generate the bounded coordinate poll for a finite mesh in lexicographic design order.
///
/// Return one (coordinate, value) move per candidate. The candidate is the point with that one
/// coordinate replaced. A step clipped back onto the point is omitted.
/// Each candidate changes exactly one coordinate. In lexicographic order, a minus move of
/// coordinate i precedes every design that keeps coordinate i, and a plus move follows it.
/// The order is therefore the minus moves of coordinates 0 to n-1, then the plus moves of
/// coordinates n-1 to 0. Two moves never give the same design, so no duplicate removal is needed.
fn poll_moves(
    point: &Array1<f64>,
    widths: &Array1<f64>,
    bounds: &DesignBox,
    mesh: f64,
) -> Vec<(usize, f64)> {
    let mut minus = Vec::new();
    let mut plus = Vec::new();
    for i in 0..point.len() {
        let delta = mesh * widths[i];
        if delta <= 0.0 {
            continue;
        }
        for (sign, moves) in [(-1.0, &mut minus), (1.0, &mut plus)] {
            let value = (point[i] + sign * delta).clamp(bounds.lower()[i], bounds.upper()[i]);
            if value != point[i] {
                moves.push((i, value));
            }
        }
    }
    minus.extend(plus.into_iter().rev());
    minus
}

/// Evaluate the leading candidates of a complete poll that need a callback as one row batch.
///
/// The inputs are the counted boundary, the incumbent, the poll moves in poll order, and the
/// stored values. A candidate needs a callback when `reuse` is false or no value is stored for it.
/// Admit as many of these candidates as the remaining allowance of the boundary holds, so a poll
/// under a budget evaluates the same leading candidates as the row-by-row poll. Return one value per
/// admitted candidate, in poll order. Return no values when the boundary denies the batch.
/// The poll loop evaluates any later candidate row by row, which records a budget denial.
fn complete_poll_values(
    calls: &mut CountedObjective<'_>,
    current: &Array1<f64>,
    moves: &[(usize, f64)],
    known: &HashMap<Vec<u64>, f64>,
    reuse: bool,
) -> Result<Vec<f64>> {
    let mut rows = Vec::new();
    for &(coordinate, value) in moves {
        let mut candidate = current.clone();
        candidate[coordinate] = value;
        if !(reuse && known.contains_key(&design_key(&candidate))) {
            rows.push(candidate);
        }
    }
    let admitted = calls
        .remaining()
        .map_or(rows.len(), |rest| rest.min(rows.len()));
    if admitted == 0 {
        return Ok(Vec::new());
    }
    let mut points = Array2::zeros((admitted, current.len()));
    for (mut target, row) in points.rows_mut().into_iter().zip(&rows) {
        target.assign(row);
    }
    Ok(calls
        .evaluate_batch(points.view())?
        .map_or_else(Vec::new, |values| values.to_vec()))
}

/// Return the exact bit pattern of a design, the key of reused poll values.
fn design_key(point: &Array1<f64>) -> Vec<u64> {
    point.iter().map(|value| value.to_bits()).collect()
}

/// Keep first, stride-aligned, and latest poll records, then apply the recent-record cap.
///
/// The working history is a double-ended queue, so the cap drops the oldest record in constant time.
fn retain_record(
    history: &mut VecDeque<PatternSearchIteration>,
    record: PatternSearchIteration,
    options: &PatternSearchOptions,
) {
    if history
        .back()
        .is_some_and(|last| last.iteration != 1 && last.iteration % options.history_stride != 0)
    {
        history.pop_back();
    }
    history.push_back(record);
    if options
        .history_limit
        .is_some_and(|limit| history.len() > limit)
    {
        history.pop_front();
    }
}

#[cfg(test)]
#[path = "../tests/unit/pattern_counted_budget_behavior.rs"]
mod counted_budget_tests;
