//! Bounded Subplex search with adaptive groups of coordinates.
//!
//! Rowan's Subplex method orders free coordinates by decreasing absolute displacement
//! in the previous cycle. Each group maximizes the difference between its mean movement
//! and that of the remaining coordinates. This keeps active coordinates together.
//! Strong interactions across groups can slow progress.
//!
//! Each group starts a fresh [Nelder-Mead](crate::nelder_mead) simplex at the current
//! best design. Its search ends when the best-to-worst vertex distance falls to a
//! fraction of its initial value. A cycle visits each free coordinate once.
//! Steps follow the displacement and reverse where no motion occurred. Their scale
//! follows the ratio of displacement to step length in the sum norm. With one group,
//! each restart simply reduces the scale.
//!
//! Coordinates use fractions of finite bound widths. Initial offsets turn inward
//! when necessary. Later trials reflect at the bounds. Constraints affect the search
//! through the merit policy. The accepted observation supplies the feasibility evidence.
//! Small displacements and reduced steps can occur on a plateau or in noise.
//! They do not prove stationarity.
//!
//! Reference: T. Rowan, *Functional Stability Analysis of Numerical Algorithms*,
//! PhD thesis, University of Texas at Austin, 1990.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1};

use crate::constrained::{ConstraintResiduals, NonlinearConstraints};
use crate::evaluation::validate_point;
use crate::nelder_mead::{
    NelderMeadOperation, NelderMeadOptions, SimplexStep, Vertex, best_index, nelder_mead_step,
};
use crate::results::retain_record;
use crate::{
    EvaluationCounts, EvaluationOptions, Objective, ObjectiveEvaluation, ObjectiveEvaluator,
    ObservationWitness, OptimizationStatus, PointBounds, QualificationEvidence, qualify_result,
};

/// Controls for [`subplex`].
#[derive(Clone, Debug)]
pub struct SubplexOptions {
    /// Maximum full cycles. Zero evaluates only the start. Default: 500.
    pub max_iterations: usize,
    /// Positive combined objective and nonlinear constraint row cap. Default: 10,000.
    pub max_evaluations: usize,
    /// Starting fraction of each free width, in (0, 1]. Default: 0.05.
    pub initial_step: f64,
    /// Finite nonnegative limit on [`SubplexIteration::step_norm`]. Default: 1e-7.
    pub step_tolerance: f64,
    /// Target fraction of the initial best-to-worst distance, in (0, 1). Default: 0.25.
    /// Tradeoff: a larger fraction can save evaluations but reduces local refinement.
    pub simplex_reduction: f64,
    /// Minimum step scale factor for multiple groups, in (0, 1). Default: 0.1.
    /// Its reciprocal limits growth. Steps never exceed the bound width.
    pub step_reduction: f64,
    /// Positive cycle spacing. Also keep the first and latest cycles. Default: 1.
    pub history_stride: usize,
    /// Positive cap on recent records. Default: `None` keeps all selected records.
    pub history_limit: Option<usize>,
    /// Keep the accepted merit decomposition at cycle ends. Default: false.
    /// Tradeoff: this requires extra storage and merit policy work.
    pub retain_evaluations: bool,
    /// Merit policy. The default assigns zero weight to constraint terms.
    pub evaluation: EvaluationOptions,
}

impl Default for SubplexOptions {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            max_evaluations: 10_000,
            initial_step: 0.05,
            step_tolerance: 1e-7,
            simplex_reduction: 0.25,
            step_reduction: 0.1,
            history_stride: 1,
            history_limit: None,
            retain_evaluations: false,
            evaluation: EvaluationOptions::default(),
        }
    }
}

impl SubplexOptions {
    /// Check the cycle controls and merit policy before any evaluation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for any field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if self.max_evaluations == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_evaluations must be positive.".into(),
            ));
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_stride and history_limit must be positive.".into(),
            ));
        }
        if !(0.0 < self.initial_step && self.initial_step <= 1.0) {
            return Err(DesignOptError::InvalidInput(
                "initial_step must lie in (0, 1].".into(),
            ));
        }
        if !self.step_tolerance.is_finite() || self.step_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "step_tolerance must be finite and nonnegative.".into(),
            ));
        }
        for (name, factor) in [
            ("simplex_reduction", self.simplex_reduction),
            ("step_reduction", self.step_reduction),
        ] {
            if !(0.0 < factor && factor < 1.0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must lie in (0, 1)."
                )));
            }
        }
        self.evaluation.validate()
    }
}

/// One completed cycle of subspace searches.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SubplexIteration {
    /// One-based cycle number.
    pub iteration: usize,
    /// Best physical design at the end of the cycle.
    pub point: Array1<f64>,
    /// Merit observed at this design.
    pub objective_value: f64,
    /// Accepted merit decomposition when [`SubplexOptions::retain_evaluations`] is true.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Groups in search order. Each holds two to five zero-based coordinate indices,
    /// or one index when only one coordinate is free.
    pub subspaces: Vec<Vec<usize>>,
    /// Signed changes divided by the bound widths. Fixed coordinates have zero changes.
    pub displacement: Array1<f64>,
    /// Signed steps proposed for this cycle, in the same units as displacement.
    pub steps: Array1<f64>,
    /// Larger of the maximum absolute displacement and the maximum absolute step
    /// times [`SubplexOptions::simplex_reduction`].
    pub step_norm: f64,
    /// Cumulative callback work and subspace searches.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Observe each completed cycle. Return true to stop before the convergence test.
pub type SubplexProgressCallback<'a> = dyn FnMut(&SubplexIteration) -> bool + 'a;

/// Best observation and cycle diagnostics from [`subplex`].
///
/// `Converged` requires a finite merit and a small normalized step norm or all coordinates fixed.
/// `NoFiniteCandidate` means the geometric test passed with infinite merit.
/// `NoRepresentableProgress` means a simplex offset vanished or the step reduction underflowed.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SubplexResult {
    /// Best observed physical design, or the start when no complete observation fits.
    pub point: Array1<f64>,
    /// Best merit, unavailable without a complete observation.
    pub objective_value: Option<f64>,
    /// Original starting design.
    pub initial_point: Array1<f64>,
    /// Merit observed at the start, if available.
    pub initial_objective_value: Option<f64>,
    /// Residuals observed with the accepted merit, if constraints were evaluated.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Termination reason after final feasibility qualification.
    pub status: OptimizationStatus,
    /// Solver decision as defined by [`qualify_result`].
    pub solver_status: OptimizationStatus,
    /// Whether the solver converged at a feasible design.
    pub success: bool,
    /// Feasibility at the returned design, unavailable without a complete observation.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess, unavailable without a complete observation.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Number of completed cycles.
    pub n_iterations: usize,
    /// Callback work. `subproblems` counts all subspace searches started, including interrupted searches.
    pub counts: EvaluationCounts,
    /// Total wall-clock seconds.
    pub elapsed_seconds: f64,
    /// Completed cycles kept by the retention policy.
    pub history: Vec<SubplexIteration>,
}

/// Apply Rowan's mean-gap rule. Choose the shorter group on a tie.
fn partition(free: &[usize], displacement: &Array1<f64>) -> Vec<Vec<usize>> {
    let mut order = free.to_vec();
    order.sort_by(|&i, &j| displacement[j].abs().total_cmp(&displacement[i].abs()));
    // Scaling gives exactly equal means when all initial steps are equal.
    let scale = displacement[order[0]].abs();
    let changes: Vec<_> = order
        .iter()
        .map(|&i| {
            if scale > 0.0 {
                displacement[i].abs() / scale
            } else {
                0.0
            }
        })
        .collect();
    let mut suffix = vec![0.0; order.len() + 1];
    for i in (0..order.len()).rev() {
        suffix[i] = suffix[i + 1] + changes[i];
    }
    let mut groups = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut size = (order.len() - start).min(2);
        let mut best_gap = f64::NEG_INFINITY;
        for end in start + size..=(start + 5).min(order.len()) {
            let remaining = order.len() - end;
            if remaining == 1 {
                continue; // Every other positive remainder fits groups of two and three.
            }
            let rest_mean = if remaining == 0 {
                0.0
            } else {
                suffix[end] / remaining as f64
            };
            let gap = changes[start..end].iter().sum::<f64>() / (end - start) as f64 - rest_mean;
            if gap > best_gap {
                best_gap = gap;
                size = end - start;
            }
        }
        groups.push(order[start..start + size].to_vec());
        start += size;
    }
    groups
}

/// One evaluator and row budget serve all subspaces.
struct Search<'a, 'c, 'p> {
    evaluator: ObjectiveEvaluator<'a, 'c>,
    rows: usize,
    limit: usize,
    bounds: &'p PointBounds,
    widths: Array1<f64>,
    options: &'p SubplexOptions,
}

impl Search<'_, '_, '_> {
    /// Count only designs for which the objective and its residuals can both run.
    fn remaining(&self) -> usize {
        (self.limit - self.evaluator.counts().total()) / self.rows
    }

    /// Keep a vertex's residuals and optional decomposition from the same observation.
    fn observe(&mut self, candidates: Vec<(Array1<f64>, Array1<f64>)>) -> Result<Vec<Vertex>> {
        let points = Array2::from_shape_fn((candidates.len(), self.widths.len()), |(i, j)| {
            candidates[i].1[j]
        });
        if self.options.retain_evaluations {
            let (_, records) = self.evaluator.evaluate(points.view())?;
            Ok(candidates
                .into_iter()
                .zip(records)
                .map(|((normalized, point), record)| Vertex {
                    normalized,
                    point,
                    value: record.objective,
                    residuals: record.constraints.clone(),
                    evaluation: Some(record),
                })
                .collect())
        } else {
            let (values, residuals) = self.evaluator.values_and_constraints(points.view())?;
            Ok(candidates
                .into_iter()
                .zip(values)
                .zip(residuals)
                .map(|(((normalized, point), value), residuals)| Vertex {
                    normalized,
                    point,
                    value,
                    residuals: (self.rows > 1).then_some(residuals),
                    evaluation: None,
                })
                .collect())
        }
    }

    /// Reduce one simplex. An interrupted group still returns its best observation.
    fn search_subspace(
        &mut self,
        best: &mut Vertex,
        indices: &[usize],
        steps: &Array1<f64>,
    ) -> Result<Option<OptimizationStatus>> {
        let origin = best.point.clone();
        let lower = self.bounds.lower();
        let upper = self.bounds.upper();
        let widths = self.widths.select(ndarray::Axis(0), indices);
        let base = Array1::from_iter(
            indices
                .iter()
                .enumerate()
                .map(|(j, &i)| (origin[i] - lower[i]) / widths[j]),
        );
        let physical = |vertex: &Array1<f64>| {
            let mut point = origin.clone();
            for (j, &i) in indices.iter().enumerate() {
                if vertex[j] != base[j] {
                    // Decode from the nearer endpoint to avoid cancellation at a face.
                    let coordinate = if vertex[j] <= 0.5 {
                        lower[i] + vertex[j] * widths[j]
                    } else {
                        upper[i] - (1.0 - vertex[j]) * widths[j]
                    };
                    point[i] = coordinate.clamp(lower[i], upper[i]);
                }
            }
            point
        };

        let count = indices.len().min(self.remaining());
        let mut offsets = Vec::with_capacity(count);
        for (j, &i) in indices.iter().take(count).enumerate() {
            let mut vertex = base.clone();
            vertex[j] += steps[i];
            if !(0.0..=1.0).contains(&vertex[j]) {
                vertex[j] = (base[j] - steps[i]).clamp(0.0, 1.0);
            }
            let point = physical(&vertex);
            if point[i] == origin[i] {
                return Ok(Some(OptimizationStatus::NoRepresentableProgress));
            }
            offsets.push((vertex, point));
        }
        best.normalized = base.clone();
        let mut simplex = Vec::with_capacity(count + 1);
        simplex.push(best.clone());
        simplex.extend(self.observe(offsets)?);
        let mut target = None;
        let simplex_options = NelderMeadOptions::default();
        let status = loop {
            simplex.sort_by(|a, b| a.value.partial_cmp(&b.value).expect("merits cannot be NaN"));
            let distance = (&simplex[count].normalized - &simplex[0].normalized)
                .iter()
                .fold(0.0_f64, |norm, &x| norm.hypot(x));
            if let Some(limit) = target {
                if distance <= limit {
                    break None;
                }
            } else {
                target = Some(self.options.simplex_reduction * distance);
            }
            if self.remaining() == 0 {
                break Some(OptimizationStatus::MaxEvaluations);
            }
            let step = nelder_mead_step(&mut simplex, &simplex_options, |mut candidate| {
                candidate.mapv_inplace(|x| {
                    let folded = x.rem_euclid(2.0);
                    folded.min(2.0 - folded)
                });
                let point = physical(&candidate);
                let mut observed = self.observe(vec![(candidate, point)])?;
                Ok(Some((
                    observed.pop().expect("one trial"),
                    self.remaining() == 0,
                )))
            })?;
            if matches!(
                step,
                SimplexStep::Completed(NelderMeadOperation::PartialShrink) | SimplexStep::Denied(_)
            ) {
                break Some(OptimizationStatus::MaxEvaluations);
            }
        };
        *best = simplex.swap_remove(best_index(&simplex));
        Ok(status)
    }
}

/// Minimize a scalar merit by repeated Nelder-Mead searches in adaptive subspaces.
///
/// `initial_point` is one continuous design inside finite `bounds` with finite widths.
/// The objective and optional constraints receive physical designs. `progress` observes
/// every completed cycle and can stop the run. The result retains the best observation.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds or start. Evaluation errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, subplex::{subplex, SubplexOptions}};
/// use ndarray::{Array1, ArrayView1};
///
/// let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
/// let bounds = PointBounds::new(Array1::from_elem(6, -1.0), Array1::ones(6))?;
/// let start = Array1::from_elem(6, 0.8);
/// let result = subplex(&mut sphere, start.view(), &bounds, None, &SubplexOptions::default(), None)?;
/// assert!(result.success && result.point.iter().all(|x| x.abs() < 1e-5));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn subplex(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &SubplexOptions,
    progress: Option<&mut SubplexProgressCallback<'_>>,
) -> Result<SubplexResult> {
    subplex_with_budget(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        progress,
        None,
    )
}

/// The workflow can have no rows left even though the method's own cap must be positive.
pub(crate) fn subplex_with_budget(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    mut constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &SubplexOptions,
    mut progress: Option<&mut SubplexProgressCallback<'_>>,
    remaining: Option<usize>,
) -> Result<SubplexResult> {
    let start = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
    let widths = bounds.lengths();
    if widths.iter().any(|width| !width.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "subplex requires finite bounds and widths.".into(),
        ));
    }
    let free: Vec<_> = widths
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0).then_some(i))
        .collect();
    let mut search = Search {
        rows: 1 + usize::from(constraints.is_some()),
        limit: remaining.map_or(options.max_evaluations, |n| n.min(options.max_evaluations)),
        evaluator: ObjectiveEvaluator::new(
            objective,
            constraints.as_deref_mut(),
            options.evaluation.clone(),
        )?,
        bounds,
        widths,
        options,
    };
    let mut accepted = if search.remaining() > 0 {
        search
            .observe(vec![(Array1::zeros(0), initial_point.to_owned())])?
            .pop()
    } else {
        None
    };
    let initial_objective_value = accepted.as_ref().map(|v| v.value);
    let mut completed = 0;
    let mut subproblems = 0;
    let mut history = VecDeque::new();
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Maximum cycles reached.";
    if accepted.is_none() {
        status = OptimizationStatus::MaxEvaluations;
    } else if free.is_empty() {
        status = OptimizationStatus::Converged;
        message = "All coordinates are fixed.";
    } else if let Some(best) = &mut accepted {
        let mut steps = Array1::zeros(initial_point.len());
        for &i in &free {
            steps[i] = options.initial_step;
        }
        let mut displacement = steps.clone();
        'cycles: for iteration in 1..=options.max_iterations {
            let groups = partition(&free, &displacement);
            let origin = best.point.clone();
            for group in &groups {
                if search.remaining() == 0 {
                    status = OptimizationStatus::MaxEvaluations;
                    break 'cycles;
                }
                subproblems += 1;
                if let Some(stop) = search.search_subspace(best, group, &steps)? {
                    status = stop;
                    message = "A simplex offset cannot change the design.";
                    break 'cycles;
                }
            }

            for &i in &free {
                displacement[i] = (best.point[i] - origin[i]) / search.widths[i];
            }
            let reduced =
                options.simplex_reduction * steps.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let step_norm = displacement.iter().fold(reduced, |m, x| m.max(x.abs()));
            let multiple = groups.len() > 1;
            retain_record(
                &mut history,
                SubplexIteration {
                    iteration,
                    point: best.point.clone(),
                    objective_value: best.value,
                    evaluation: best.evaluation.clone(),
                    subspaces: groups,
                    displacement: displacement.clone(),
                    steps: steps.clone(),
                    step_norm,
                    counts: EvaluationCounts {
                        subproblems,
                        ..search.evaluator.counts()
                    },
                    elapsed_seconds: start.elapsed().as_secs_f64(),
                },
                options.history_stride,
                options.history_limit,
                |r| r.iteration,
            );
            completed = iteration;
            if progress
                .as_mut()
                .is_some_and(|callback| callback(history.back().expect("latest cycle")))
            {
                status = OptimizationStatus::Stopped;
                message = "Stopped by callback.";
                break;
            }
            if reduced == 0.0 {
                status = OptimizationStatus::NoRepresentableProgress;
                message = "The simplex reduction underflowed.";
                break;
            }
            if step_norm <= options.step_tolerance {
                status = OptimizationStatus::Converged;
                message = "Step norm within tolerance.";
                break;
            }
            if search.remaining() == 0 {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }

            let factor = if multiple {
                let ratio = displacement.iter().map(|x| x.abs()).sum::<f64>()
                    / steps.iter().map(|x| x.abs()).sum::<f64>();
                ratio.clamp(options.step_reduction, 1.0 / options.step_reduction)
            } else {
                options.simplex_reduction
            };
            for &i in &free {
                let direction = if displacement[i] == 0.0 {
                    -steps[i]
                } else {
                    displacement[i]
                };
                steps[i] = (steps[i].abs() * factor).min(1.0).copysign(direction);
            }
        }
    }
    let counts = EvaluationCounts {
        subproblems,
        ..search.evaluator.counts()
    };
    if status == OptimizationStatus::MaxEvaluations {
        message = "Evaluation budget exhausted before the next complete observation.";
    }
    let final_constraints = accepted.as_mut().and_then(|v| v.residuals.take());
    let witness = if let Some(best) = accepted {
        if status == OptimizationStatus::Converged && !best.value.is_finite() {
            status = OptimizationStatus::NoFiniteCandidate;
            message = "No finite merit observed.";
        }
        let feasible = match (&constraints, &final_constraints) {
            (Some(source), Some(residuals)) => residuals.feasible(&source.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "Subplex lost the accepted constraint witness.".into(),
                ));
            }
        };
        let violation = final_constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation);
        Some(ObservationWitness::new(
            best.point,
            Some(best.value),
            feasible,
            Some(violation),
        )?)
    } else {
        None
    };
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |w| {
            QualificationEvidence::Known(w.feasible)
        });
    let qualification = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        false,
    );
    if qualification.status == OptimizationStatus::Infeasible {
        message = "The accepted observation violates nonlinear tolerances.";
    }
    Ok(SubplexResult {
        objective_value: witness.as_ref().and_then(|w| w.objective_value),
        constraint_violation: witness.as_ref().and_then(|w| w.constraint_violation),
        point: witness.map_or_else(|| initial_point.to_owned(), |w| w.point),
        initial_point: initial_point.to_owned(),
        initial_objective_value,
        final_constraints,
        status: qualification.status,
        solver_status: qualification.solver_status,
        success: qualification.success,
        feasible: qualification.feasible,
        message: message.into(),
        n_iterations: completed,
        counts,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}
