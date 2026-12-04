//! Minimize finite box-bounded scalars with mirrored Nelder-Mead geometric simplex updates.
//!
//! The method keeps a geometric simplex, a set of `n + 1` vertices for `n` free
//! coordinates. (It is unrelated to the simplex method of linear programming.) Each free coordinate
//! is normalized to `[0, 1]` by its box width; fixed coordinates stay fixed. The initial simplex is
//! the start plus one inward step per free coordinate, toward the face with more room. Each update
//! sorts the vertices stably, takes the centroid of all but the worst, and then:
//!
//! 1. reflects the worst vertex through the centroid;
//! 2. expands a reflection that beats the best vertex;
//! 3. keeps a reflection that beats the second-worst vertex;
//! 4. otherwise tries an outside or inside contraction;
//! 5. shrinks all non-best vertices toward the best when the contraction fails.
//!
//! Every trial is mirrored into the normalized box (`1 - |mod(u, 2) - 1|`) before evaluation.
//! When the singular values of the edge matrix show that the simplex no longer spans every free
//! direction, the method rebuilds coordinate vertices around the best vertex.
//!
//! The method compares objective values only, so it needs no derivatives and tolerates nonsmooth
//! objectives. Mirroring keeps every trial feasible without clipping many trials onto one face,
//! which would collapse the simplex. Optional constraints qualify the returned vertex; they do not
//! change the compared values, so the search can return an infeasible vertex (`Infeasible`).
//! `Converged` means a small normalized diameter and a small objective spread. That describes a
//! contracted simplex, not a stationary point or a global minimum.
//!
//! Limits: mirroring, bounds, and rebuilds change the classical unconstrained trajectory, and dense
//! geometry costs quadratic storage and cubic work per rank check.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1};

use crate::constrained::{ConstraintResiduals, NonlinearConstraints};
use crate::differentiation::stable_norm;
use crate::evaluation::{CountedObjective, box_feasible, validate_point};
use crate::merit::{EvaluationOptions, ObjectiveEvaluation, merit_record};
use crate::results::{QualificationEvidence, qualify_result};
use crate::{EvaluationCounts, Objective, OptimizationStatus, PointBounds};

/// Configure mirrored bounded Nelder-Mead geometry, initialization budgets, and optional diagnostics.
#[derive(Clone, Debug)]
pub struct NelderMeadOptions {
    /// Maximum recorded simplex updates. Zero still initializes the simplex. Default: `500`.
    pub max_iterations: usize,
    /// Shared objective and constraint row cap; `None` means no cap. Zero prevents all callbacks.
    /// Default: `Some(10_000)`.
    pub max_evaluations: Option<usize>,
    /// Initial inward coordinate step relative to bound width, in `(0, 1]`. Default: `0.05`.
    pub initial_step: f64,
    /// Finite nonnegative normalized maximum distance from the best vertex. Default: `1e-7`.
    pub point_tolerance: f64,
    /// Finite nonnegative scalar spread required together with point tolerance. Default: `1e-10`.
    pub objective_tolerance: f64,
    /// Positive finite reflection coefficient through the non-worst centroid. Default: `1.0`.
    pub reflection: f64,
    /// Finite expansion coefficient exceeding both one and reflection. Default: `2.0`.
    pub expansion: f64,
    /// Inside/outside contraction factor in `(0, 1)`. Default: `0.5`.
    pub contraction: f64,
    /// Unsuccessful-simplex shrink factor in `(0, 1)`. Default: `0.5`.
    pub shrink: f64,
    /// Positive number of updates between simplex rank checks. Default: `1` (every update).
    ///
    /// Each check computes the singular values of the d by d edge matrix, which costs O(d^3).
    /// The rest of an ordinary update costs O(d^2). A larger interval saves that work, but a
    /// collapsed simplex can then wait up to `rank_check_interval - 1` updates for its rebuild.
    /// The operation history, the path, and the counts can therefore change.
    pub rank_check_interval: usize,
    /// Evaluate nonlinear constraints only for the returned vertex. Default: `false`.
    ///
    /// The search compares raw objective values, so it never reads trial residuals. With this
    /// switch, each design costs one objective row, and one constraint row stays reserved for a
    /// final callback at the returned vertex. The default instead evaluates the constraints with
    /// every objective row and needs no final callback. With the switch, the constraint counts
    /// and the budget stops change, and a constraint callback error at a trial is not seen.
    pub defer_constraints: bool,
    /// Retain optional iteration records independently of progress callbacks. Default: `true`.
    pub retain_history: bool,
    /// Retain physical simplex matrices in records and the final result. Default: `true`.
    pub retain_simplex: bool,
    /// Retain evaluated rejected and accepted trial points in observed records. Default: `true`.
    pub retain_trials: bool,
    /// Whether the records keep the objective decomposition ([`ObjectiveEvaluation`]) of the
    /// evaluated vertices and trials. Default: `false`.
    ///
    /// True builds one record per evaluated design with the default merit policy
    /// (`EvaluationOptions::default()`), because Nelder-Mead minimizes the raw objective: the
    /// design, the objective as `base_objectives`, `unconstrained_objective`, and `objective`,
    /// the residuals of the same observation (`None` without constraints, and under
    /// `defer_constraints`, where no vertex has residuals), and the default penalty sums
    /// `sum(max(c, 0)^2)` and `sum(h^2)` (barrier 0), which are nonzero at a violated constraint.
    /// The records fill [`NelderMeadTrial::evaluation`], [`NelderMeadIteration::evaluation`] (the
    /// best vertex), and the three initial-simplex fields of [`NelderMeadResult`]. It changes no
    /// callback row count, no design, and no status. Tradeoff: memory grows with the evaluated
    /// designs.
    pub retain_evaluations: bool,
    /// Positive history spacing; first and latest records are also selected. Default: `1`.
    pub history_stride: usize,
    /// Positive cap on the most recent selected records. Default: `None` (no cap).
    pub history_limit: Option<usize>,
}

impl Default for NelderMeadOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            max_iterations: 500,
            max_evaluations: Some(10_000),
            initial_step: 0.05,
            point_tolerance: 1e-7,
            objective_tolerance: 1e-10,
            reflection: 1.0,
            expansion: 2.0,
            contraction: 0.5,
            shrink: 0.5,
            rank_check_interval: 1,
            defer_constraints: false,
            retain_history: true,
            retain_simplex: true,
            retain_trials: true,
            retain_evaluations: false,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl NelderMeadOptions {
    /// Validate finite geometry factors, nonnegative tolerances, and positive retention settings.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        if !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || self.initial_step > 1.0
            || !self.point_tolerance.is_finite()
            || self.point_tolerance < 0.0
            || !self.objective_tolerance.is_finite()
            || self.objective_tolerance < 0.0
            || !self.reflection.is_finite()
            || self.reflection <= 0.0
            || !self.expansion.is_finite()
            || self.expansion <= 1.0_f64.max(self.reflection)
            || !self.contraction.is_finite()
            || self.contraction <= 0.0
            || self.contraction >= 1.0
            || !self.shrink.is_finite()
            || self.shrink <= 0.0
            || self.shrink >= 1.0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput("Nelder-Mead requires initial_step in (0,1], finite nonnegative tolerances, positive reflection, larger expansion above one, contraction/shrink in (0,1), and positive retention settings".into()));
        }
        if self.rank_check_interval == 0 {
            return Err(DesignOptError::InvalidInput(
                "Nelder-Mead rank_check_interval must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Identify the completed bounded geometric simplex operation, including a budget-limited shrink.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NelderMeadOperation {
    /// Reflect the worst vertex through the centroid of all other vertices.
    Reflection,
    /// Expand a reflection that improves the current best vertex.
    Expansion,
    /// Contract a reflection that improves the worst vertex but not the second-worst vertex.
    OutsideContraction,
    /// Contract the old worst vertex toward the non-worst centroid.
    InsideContraction,
    /// Move every non-best vertex toward the best after failed contraction.
    Shrink,
    /// The budget prevented completing all non-best shrink evaluations.
    PartialShrink,
    /// Replace rank-deficient directions with inward coordinate vertices at the current scale.
    Rebuild,
}

impl NelderMeadOperation {
    /// Return the stable lowercase operation name for external diagnostic interfaces.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reflection => "reflection",
            Self::Expansion => "expansion",
            Self::OutsideContraction => "outside_contraction",
            Self::InsideContraction => "inside_contraction",
            Self::Shrink => "shrink",
            Self::PartialShrink => "partial_shrink",
            Self::Rebuild => "rebuild",
        }
    }
}

/// Store an evaluated physical trial, including rejected reflection, expansion, and contraction points.
#[derive(Clone, Debug)]
pub struct NelderMeadTrial {
    /// Finite bounded physical design sent to the objective.
    pub point: Array1<f64>,
    /// Finite scalar returned at that design.
    pub objective_value: f64,
    /// Decomposition record of this trial when `NelderMeadOptions::retain_evaluations` is true,
    /// else `None`. `record.objective` equals `objective_value`, the compared value, except for a
    /// trial whose residual rejects it (a `+inf` inequality or an infinite equality under
    /// `NonlinearConstraints::with_rejection`): that record holds the default-policy merit `+inf`
    /// and zero sums, while the simplex compares the raw objective.
    pub evaluation: Option<ObjectiveEvaluation>,
}

/// Explain a geometric simplex update independently of history thinning.
#[derive(Clone, Debug)]
pub struct NelderMeadIteration {
    /// One-based recorded simplex update number.
    pub iteration: usize,
    /// Best retained physical vertex after this update.
    pub point: Array1<f64>,
    /// Finite scalar at the retained best vertex.
    pub objective_value: f64,
    /// Optional physical simplex before this update, with one vertex per row.
    pub starting_simplex: Option<Array2<f64>>,
    /// Optional physical simplex after this update, with one vertex per row.
    pub simplex: Option<Array2<f64>>,
    /// Optional scalars aligned with the retained physical simplex rows.
    pub simplex_objectives: Option<Array1<f64>>,
    /// Optional evaluated proposals, in actual objective-call order.
    pub trial_evaluations: Vec<NelderMeadTrial>,
    /// Decomposition record of the retained best vertex (`point`) when
    /// `NelderMeadOptions::retain_evaluations` is true, else `None`. `record.objective` equals
    /// `objective_value`, with the residual-rejection exception of `NelderMeadTrial::evaluation`.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Reflection, expansion, contraction, shrink, or coordinate repair performed.
    pub operation: NelderMeadOperation,
    /// Largest normalized Euclidean distance from the current best vertex.
    pub simplex_diameter: f64,
    /// Largest minus smallest scalar over the retained simplex.
    pub objective_spread: f64,
    /// Actual cumulative objective and optional constraint rows/batches. No derivatives are evaluated.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe recorded simplex updates and return true for a non-successful requested stop.
pub type NelderMeadProgressCallback<'a> = dyn FnMut(&NelderMeadIteration) -> bool + 'a;

/// Return a best evaluated bounded vertex with geometric convergence and budget evidence.
///
/// `Converged` requires both normalized vertex spread and objective spread tolerances.
/// This geometric criterion does not certify gradient stationarity or a global minimum.
#[derive(Clone, Debug)]
pub struct NelderMeadResult {
    /// Best completely observed vertex, or the start when no complete observation fits.
    pub point: Array1<f64>,
    /// Best retained scalar, unavailable without a complete initial observation.
    pub objective_value: Option<f64>,
    /// Original validated starting design.
    pub initial_point: Array1<f64>,
    /// Scalar evaluated at the original start, unavailable when no call was possible.
    pub initial_objective_value: Option<f64>,
    /// Residuals of the retained vertex. By default they come from the observation of its scalar,
    /// with no final callback. With `defer_constraints` they come from one final callback there.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Geometric, budget, numerical, or requested termination reason. `NumericalError` means a
    /// nonfinite simplex diameter or spread; `NoRepresentableProgress` means a rank-deficient simplex
    /// with no positive repair scale.
    pub status: OptimizationStatus,
    /// Algorithm termination before later final qualification.
    pub solver_status: OptimizationStatus,
    /// True only after geometric convergence and verified inclusive box feasibility.
    pub success: bool,
    /// Observed bound and optional nonlinear feasibility, unavailable without a complete observation.
    pub feasible: Option<bool>,
    /// Largest raw residual excess (tolerance zero) of `final_constraints`: its `violation()`, or
    /// `Some(0.0)` for a run without constraints and an evaluated design. `None` when `feasible` is
    /// `None`, for example after a denied deferred final callback. The vertex lies inside the box,
    /// so the bound excess is zero.
    pub constraint_violation: Option<f64>,
    /// Human-readable convergence evidence and limitations.
    pub message: String,
    /// Recorded simplex updates, including a budget-limited partial shrink.
    pub n_iterations: usize,
    /// Actual invoked scalar work, including initialization and rejected trials.
    pub counts: EvaluationCounts,
    /// Indices of free coordinates retained by the normalized geometric search.
    pub free_coordinates: Vec<usize>,
    /// Final normalized vertex diameter, unavailable when no vertex was evaluated.
    pub simplex_diameter: Option<f64>,
    /// Final scalar spread, unavailable when no vertex was evaluated.
    pub objective_spread: Option<f64>,
    /// Optional final physical simplex, including a budget-limited partial initialization.
    pub simplex: Option<Array2<f64>>,
    /// Optional scalars aligned with final simplex rows.
    pub simplex_objectives: Option<Array1<f64>>,
    /// Physical vertices of the initial simplex, one design per row, in construction order:
    /// row 0 is the validated start, and row `k + 1` moves the `k`-th free coordinate.
    ///
    /// `Some` exactly when `NelderMeadOptions::retain_evaluations` is true; `retain_history`,
    /// `retain_simplex`, and history thinning do not affect it. It holds only the completely
    /// observed vertices: `min(free + 1, designs that fit the budget)` rows, and zero rows (shape
    /// `(0, n_variables)`) when the budget admits no design or a late constraint denial keeps no
    /// vertex. Zero rows mean "nothing evaluated"; `None` means "not retained". All coordinates
    /// fixed give one row, the start.
    ///
    /// In normalized coordinates `u = (x - lower) / width`, vertex `k + 1` moves free
    /// coordinate `k` by `min(initial_step, max(u_k, 1 - u_k))` toward the farther face. The first
    /// update sorts the vertices, best first, so the update records show the initial simplex only
    /// after sorting; this field keeps the construction order. The best initial vertex is the
    /// row of the first minimum of `initial_simplex_objectives`.
    pub initial_simplex: Option<Array2<f64>>,
    /// Scalars of `initial_simplex`, aligned with its rows: the raw objective values that the
    /// simplex compares, as Nelder-Mead has no merit policy. Entry 0 equals
    /// `initial_objective_value`. `Some` and zero rows as `initial_simplex`.
    pub initial_simplex_objectives: Option<Array1<f64>>,
    /// Decomposition records of `initial_simplex`, aligned with its rows: the records of
    /// `NelderMeadTrial::evaluation`, with the residuals of the same observation (`None` under
    /// `defer_constraints`) and the default penalty sums. `record.objective` equals the aligned
    /// value, except for a vertex that a rejecting residual rejects (merit `+inf`, zero sums).
    /// `Some` and empty as `initial_simplex`.
    pub initial_simplex_evaluations: Option<Vec<ObjectiveEvaluation>>,
    /// Total wall-clock seconds, including objective and progress callbacks.
    pub elapsed_seconds: f64,
    /// Optional selected update records.
    pub history: Vec<NelderMeadIteration>,
}

/// Retain one normalized geometric vertex with its actual evaluated physical design and scalar.
#[derive(Clone)]
struct Vertex {
    normalized: Array1<f64>,
    point: Array1<f64>,
    value: f64,
    /// Residuals from the same accepted observation as value.
    residuals: Option<ConstraintResiduals>,
    /// Decomposition record of the same observation, under `retain_evaluations`.
    evaluation: Option<ObjectiveEvaluation>,
}

/// Map finite free-coordinate geometry to a finite box while preserving fixed coordinates.
struct NormalizedBox<'a> {
    initial: &'a Array1<f64>,
    bounds: &'a DesignBox,
    widths: Array1<f64>,
    free: Vec<usize>,
}

impl NormalizedBox<'_> {
    /// Convert the original finite bounded start into normalized free coordinates.
    fn initial_normalized(&self) -> Array1<f64> {
        Array1::from_iter(self.free.iter().map(|&i| {
            ((self.initial[i] - self.bounds.lower()[i]) / self.widths[i]).clamp(0.0, 1.0)
        }))
    }

    /// Convert normalized free coordinates to bounded physical coordinates, removing last-bit excursions.
    fn decode(&self, normalized: &Array1<f64>) -> Array1<f64> {
        let mut point = self.initial.clone();
        for (j, &i) in self.free.iter().enumerate() {
            point[i] = if normalized[j] == 0.0 {
                self.bounds.lower()[i]
            } else if normalized[j] == 1.0 {
                self.bounds.upper()[i]
            } else {
                (self.bounds.lower()[i] + self.widths[i] * normalized[j])
                    .clamp(self.bounds.lower()[i], self.bounds.upper()[i])
            };
        }
        point
    }
}

/// Minimize a finite scalar with mirrored, normalized, box-bounded Nelder-Mead updates.
///
/// `initial_point` is a finite design inside `bounds`, and every bound width must be finite and
/// representable. `constraints` qualify the accepted vertices without changing the compared
/// values. `progress` observes each recorded update and returns true to stop. The result holds the
/// best evaluated vertex, the counts, the geometric convergence evidence, and optional
/// diagnostics. The [module docs](crate::nelder_mead) explain the simplex updates and their limits.
///
/// Initialization admits as many complete designs as the row cap permits, in one objective batch
/// then one constraint batch. An incomplete initialization returns its best complete vertex with
/// `MaxEvaluations` and zero updates. A zero budget leaves the starting scalar unavailable.
///
/// # Errors
///
/// `InvalidInput` when `options` fails [`NelderMeadOptions::validate`], or when `initial_point`
/// is not finite, lies outside `bounds`, or a bound width is not finite. `Numerical` when the
/// simplex arithmetic gives a nonfinite trial. Errors of the callbacks pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::nelder_mead::{NelderMeadOptions, nelder_mead};
/// use ndarray::{ArrayView1, array};
///
/// // A nonsmooth objective: the method needs no derivatives.
/// let mut objective = |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> {
///     Ok((x[0] - 0.5).abs() + (x[1] + 0.25).abs())
/// };
/// let bounds = PointBounds::new(array![-1.0, -1.0], array![1.0, 1.0])?;
/// let options = NelderMeadOptions::default();
/// let start = array![0.0, 0.0];
/// let result = nelder_mead(&mut objective, start.view(), &bounds, None, &options, None)?;
/// assert!(result.success);
/// assert!((result.point[0] - 0.5).abs() < 1e-4 && (result.point[1] + 0.25).abs() < 1e-4);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn nelder_mead(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    mut constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &NelderMeadOptions,
    mut progress: Option<&mut NelderMeadProgressCallback<'_>>,
) -> Result<NelderMeadResult> {
    let start = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
    let finite_bounds = bounds.finite_box()?;
    let initial = initial_point.to_owned();
    let widths = bounds.lengths();
    if widths.iter().any(|width| !width.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "Nelder-Mead requires finite representable box widths".into(),
        ));
    }
    let free = widths
        .iter()
        .enumerate()
        .filter_map(|(i, &width)| (width > 0.0).then_some(i))
        .collect::<Vec<_>>();
    let dimension = free.len();
    let domain = NormalizedBox {
        initial: &initial,
        bounds: &finite_bounds,
        widths,
        free,
    };
    let normalized = domain.initial_normalized();
    let mut calls = CountedObjective::new(objective, options.max_evaluations);
    // Deferred constraints keep one constraint row back for the returned vertex.
    let defer = options.defer_constraints && constraints.is_some();
    let plan = RowPlan {
        per_design: 1 + usize::from(constraints.is_some() && !defer),
        reserved: usize::from(defer),
    };
    let mut deferred: Option<&mut NonlinearConstraints<'_>> = None;
    let trial_constraints = if defer {
        &mut deferred
    } else {
        &mut constraints
    };
    let records = options.retain_evaluations;
    let initialized = remaining_designs(&calls, plan)
        .map_or(dimension + 1, |remaining| remaining.min(dimension + 1));
    let mut candidates = Vec::with_capacity(initialized);
    if initialized > 0 {
        candidates.push((normalized.clone(), initial.clone()));
        for coordinate in 0..initialized - 1 {
            let mut candidate = normalized.clone();
            let direction = if candidate[coordinate] <= 0.5 {
                1.0
            } else {
                -1.0
            };
            let step = options
                .initial_step
                .min(candidate[coordinate].max(1.0 - candidate[coordinate]));
            candidate[coordinate] += direction * step;
            let point = domain.decode(&candidate);
            candidates.push((candidate, point));
        }
    }
    let mut vertices = if candidates.is_empty() {
        Vec::new()
    } else {
        evaluate_vertices(&mut calls, trial_constraints, candidates, records)?.unwrap_or_default()
    };
    // Copy the initial simplex in construction order, before the first update sorts it.
    let initial_simplex = records.then(|| physical_simplex(&vertices, initial.len()));
    let initial_simplex_objectives =
        records.then(|| Array1::from_iter(vertices.iter().map(|vertex| vertex.value)));
    let initial_simplex_evaluations = records.then(|| {
        vertices
            .iter()
            .map(|vertex| {
                vertex
                    .evaluation
                    .clone()
                    .expect("records give every vertex an evaluation")
            })
            .collect::<Vec<_>>()
    });
    let initial_value = vertices.first().map(|vertex| vertex.value);
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Maximum geometric simplex updates reached.";
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let diagnostics = options.retain_history || progress.is_some();
    if vertices.len() < dimension + 1 {
        status = OptimizationStatus::MaxEvaluations;
        message = "The row budget prevented complete simplex initialization; complete observed vertices are retained.";
    } else if dimension == 0 {
        status = OptimizationStatus::Converged;
        message = "All coordinates are fixed. No bounded design motion is available.";
    } else {
        'updates: for iteration in 1..=options.max_iterations {
            vertices.sort_by(|a, b| a.value.total_cmp(&b.value));
            let (diameter, spread) = simplex_measures(&vertices);
            if !diameter.is_finite() || !spread.is_finite() {
                status = OptimizationStatus::NumericalError;
                message = "Simplex diameter or scalar spread left its supported finite range.";
                break;
            }
            if diameter <= options.point_tolerance && spread <= options.objective_tolerance {
                status = OptimizationStatus::Converged;
                message = "Normalized simplex diameter and scalar spread meet tolerance. This is geometric convergence without a stationarity or global-optimum certificate.";
                break;
            }
            if budget_empty(&calls, plan) {
                status = OptimizationStatus::MaxEvaluations;
                message = "Objective-call budget reached before the next simplex update.";
                break;
            }
            let starting = (diagnostics && options.retain_simplex)
                .then(|| physical_simplex(&vertices, initial.len()));
            let mut trials = Vec::new();
            let keep_trials = diagnostics && options.retain_trials;
            let mut operation = NelderMeadOperation::Reflection;
            let mut budget = false;

            // A rank check costs O(d^3), so it can run only on every rank_check_interval-th update.
            let check_rank = (iteration - 1) % options.rank_check_interval == 0;
            if check_rank && simplex_rank(&vertices) < dimension {
                if remaining_designs(&calls, plan).is_some_and(|remaining| remaining < dimension) {
                    status = OptimizationStatus::MaxEvaluations;
                    message = "The remaining row budget cannot admit a complete coordinate-simplex rebuild.";
                    break;
                }
                let scale = diameter.max(options.point_tolerance).min(0.5);
                if scale == 0.0 {
                    status = OptimizationStatus::NoRepresentableProgress;
                    message = "A rank-deficient simplex has no positive coordinate repair scale.";
                    break;
                }
                let mut candidates = Vec::with_capacity(dimension);
                for coordinate in 0..dimension {
                    let mut candidate = vertices[0].normalized.clone();
                    candidate[coordinate] += if candidate[coordinate] <= 0.5 {
                        scale
                    } else {
                        -scale
                    };
                    let point = domain.decode(&candidate);
                    candidates.push((candidate, point));
                }
                let Some(rebuilt) =
                    evaluate_vertices(&mut calls, trial_constraints, candidates, records)?
                else {
                    status = OptimizationStatus::MaxEvaluations;
                    message = "A callback channel denied coordinate rebuilding; the accepted simplex remains.";
                    break 'updates;
                };
                for (coordinate, vertex) in rebuilt.into_iter().enumerate() {
                    if keep_trials {
                        trials.push(NelderMeadTrial {
                            point: vertex.point.clone(),
                            objective_value: vertex.value,
                            evaluation: vertex.evaluation.clone(),
                        });
                    }
                    vertices[coordinate + 1] = vertex;
                }
                operation = NelderMeadOperation::Rebuild;
            } else {
                let mut centroid = Array1::<f64>::zeros(dimension);
                for vertex in vertices.iter().take(dimension) {
                    centroid += &vertex.normalized;
                }
                centroid /= dimension as f64;
                let reflection = &centroid
                    + &((&centroid - &vertices[dimension].normalized) * options.reflection);
                let Some(reflected) = evaluate_trial(
                    &mut calls,
                    trial_constraints,
                    &domain,
                    reflection,
                    &mut trials,
                    keep_trials,
                    records,
                )?
                else {
                    status = OptimizationStatus::MaxEvaluations;
                    message = "Objective budget prevented the next reflection.";
                    break;
                };
                if reflected.value < vertices[0].value && !budget_empty(&calls, plan) {
                    let expansion =
                        &centroid + &((&reflected.normalized - &centroid) * options.expansion);
                    vertices[dimension] = reflected;
                    let Some(expanded) = evaluate_trial(
                        &mut calls,
                        trial_constraints,
                        &domain,
                        expansion,
                        &mut trials,
                        keep_trials,
                        records,
                    )?
                    else {
                        status = OptimizationStatus::MaxEvaluations;
                        message =
                            "The shared budget denied expansion; the accepted reflection remains.";
                        break;
                    };
                    if expanded.value < vertices[dimension].value {
                        vertices[dimension] = expanded;
                        operation = NelderMeadOperation::Expansion;
                    }
                } else if reflected.value < vertices[dimension - 1].value
                    || budget_empty(&calls, plan)
                {
                    if reflected.value < vertices[dimension].value {
                        vertices[dimension] = reflected;
                    }
                } else {
                    let outside = reflected.value < vertices[dimension].value;
                    let anchor = if outside {
                        &reflected.normalized
                    } else {
                        &vertices[dimension].normalized
                    };
                    let contraction = &centroid + &((anchor - &centroid) * options.contraction);
                    let Some(contracted) = evaluate_trial(
                        &mut calls,
                        trial_constraints,
                        &domain,
                        contraction,
                        &mut trials,
                        keep_trials,
                        records,
                    )?
                    else {
                        status = OptimizationStatus::MaxEvaluations;
                        message = "The shared budget denied contraction before a completed update.";
                        break;
                    };
                    let threshold = if outside {
                        reflected.value
                    } else {
                        vertices[dimension].value
                    };
                    let accepted = if outside {
                        contracted.value <= threshold
                    } else {
                        contracted.value < threshold
                    };
                    if accepted {
                        vertices[dimension] = contracted;
                        operation = if outside {
                            NelderMeadOperation::OutsideContraction
                        } else {
                            NelderMeadOperation::InsideContraction
                        };
                    } else {
                        operation = NelderMeadOperation::Shrink;
                        let best = vertices[0].normalized.clone();
                        for vertex in vertices.iter_mut().skip(1) {
                            if budget_empty(&calls, plan) {
                                operation = NelderMeadOperation::PartialShrink;
                                budget = true;
                                break;
                            }
                            let candidate =
                                &best + &((&vertex.normalized - &best) * options.shrink);
                            match evaluate_trial(
                                &mut calls,
                                trial_constraints,
                                &domain,
                                candidate,
                                &mut trials,
                                keep_trials,
                                records,
                            )? {
                                Some(updated) => *vertex = updated,
                                None => {
                                    status = OptimizationStatus::MaxEvaluations;
                                    message = "A callback channel denied shrink work before a completed update.";
                                    break 'updates;
                                }
                            }
                        }
                    }
                }
            }
            budget |= budget_empty(&calls, plan);
            let best = best_index(&vertices);
            let (diameter, spread) = simplex_measures(&vertices);
            n_iterations = iteration;
            let record = NelderMeadIteration {
                iteration,
                point: vertices[best].point.clone(),
                objective_value: vertices[best].value,
                starting_simplex: starting,
                simplex: (diagnostics && options.retain_simplex)
                    .then(|| physical_simplex(&vertices, initial.len())),
                simplex_objectives: (diagnostics && options.retain_simplex)
                    .then(|| Array1::from_iter(vertices.iter().map(|vertex| vertex.value))),
                trial_evaluations: trials,
                evaluation: vertices[best].evaluation.clone(),
                operation,
                simplex_diameter: diameter,
                objective_spread: spread,
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            let requested_stop = progress.as_mut().is_some_and(|callback| callback(&record));
            if options.retain_history {
                retain_record(&mut history, record, options);
            }
            if requested_stop {
                status = OptimizationStatus::Stopped;
                message =
                    "Stopped by progress callback without a geometric-convergence certificate.";
                break;
            }
            if !diameter.is_finite() || !spread.is_finite() {
                status = OptimizationStatus::NumericalError;
                message = "Simplex diameter or scalar spread left its supported finite range.";
                break;
            }
            if diameter <= options.point_tolerance && spread <= options.objective_tolerance {
                status = OptimizationStatus::Converged;
                message = "Normalized simplex diameter and scalar spread meet tolerance. This is geometric convergence without a stationarity or global-optimum certificate.";
                break;
            }
            if budget {
                status = OptimizationStatus::MaxEvaluations;
                message = "Objective budget reached during a simplex update; the best evaluated vertex is retained.";
                break;
            }
        }
    }
    let best = (!vertices.is_empty()).then(|| best_index(&vertices));
    let point = best.map_or_else(|| initial.clone(), |i| vertices[i].point.clone());
    let objective_value = best.map(|i| vertices[i].value);
    let measures = best.map(|_| simplex_measures(&vertices));
    let mut final_constraints = best.and_then(|i| vertices[i].residuals.clone());
    let mut final_denied = false;
    if defer && let (Some(i), Some(callback)) = (best, constraints.as_deref_mut()) {
        // The reserved row observes the returned vertex once.
        match calls.ledger().reserve(0, 1) {
            Ok(mut reservation) => {
                reservation.begin_constraints(1)?;
                calls.refresh_counts();
                let observed = callback.evaluate(vertices[i].point.view());
                calls.refresh_counts();
                final_constraints = Some(observed?);
            }
            Err(_) => final_denied = true,
        }
    }
    let evidence = if best.is_some() && !final_denied {
        let nonlinear_feasible = match (&constraints, &final_constraints) {
            (Some(callback), Some(residuals)) => residuals.feasible(&callback.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "accepted simplex vertex lost its constraint witness".into(),
                ));
            }
        };
        QualificationEvidence::Known(box_feasible(point.view(), bounds) && nonlinear_feasible)
    } else {
        QualificationEvidence::BudgetDenied
    };
    let qualification = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        calls.ledger().exhausted(),
    );
    if qualification.status == OptimizationStatus::Infeasible {
        message = "The simplex converged geometrically, but the retained observation violates nonlinear tolerances.";
    }
    calls.refresh_counts();
    let constraint_violation = qualification.feasible.map(|_| {
        final_constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation)
    });
    Ok(NelderMeadResult {
        point,
        objective_value,
        initial_point: initial.clone(),
        initial_objective_value: initial_value,
        final_constraints,
        status: qualification.status,
        solver_status: qualification.solver_status,
        success: qualification.success,
        feasible: qualification.feasible,
        constraint_violation,
        message: message.into(),
        n_iterations,
        counts: calls.counts,
        free_coordinates: domain.free,
        simplex_diameter: measures.map(|pair| pair.0),
        objective_spread: measures.map(|pair| pair.1),
        simplex: options
            .retain_simplex
            .then(|| physical_simplex(&vertices, initial.len())),
        simplex_objectives: options
            .retain_simplex
            .then(|| Array1::from_iter(vertices.iter().map(|vertex| vertex.value))),
        initial_simplex,
        initial_simplex_objectives,
        initial_simplex_evaluations,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}

/// Admit objective rows first, then constraint rows, and retain only complete vertex observations.
/// Late constraint denial preserves charged objective work but supplies no invented residuals.
/// With `records`, each vertex keeps the decomposition record of its observation under the
/// default merit policy, built from the same values and residuals, so no callback runs again.
fn evaluate_vertices(
    calls: &mut CountedObjective<'_>,
    constraints: &mut Option<&mut NonlinearConstraints<'_>>,
    candidates: Vec<(Array1<f64>, Array1<f64>)>,
    records: bool,
) -> Result<Option<Vec<Vertex>>> {
    if candidates.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let dimension = candidates[0].1.len();
    let points = Array2::from_shape_fn((candidates.len(), dimension), |(i, j)| candidates[i].1[j]);
    let Some(values) = calls.evaluate_batch(points.view())? else {
        return Ok(None);
    };
    let mut residuals = Vec::with_capacity(candidates.len());
    if let Some(callback) = constraints.as_deref_mut() {
        let Ok(mut reservation) = calls.ledger().reserve(0, candidates.len()) else {
            calls.refresh_counts();
            return Ok(None);
        };
        if callback.accepts_row_batches() {
            // A row-batch residual callback evaluates all vertices in one call.
            let observed = callback.evaluate_channel(points.view(), &mut reservation);
            calls.refresh_counts();
            residuals.extend(observed?.into_iter().map(Some));
        } else {
            for point in points.rows() {
                reservation.begin_constraints(1)?;
                calls.refresh_counts();
                residuals.push(Some(callback.evaluate(point)?));
            }
        }
        calls.refresh_counts();
    } else {
        residuals.resize_with(candidates.len(), || None);
    }
    // Nelder-Mead compares the raw objective, so its records use the policy without a term.
    let policy = records.then(EvaluationOptions::default);
    let mut vertices = Vec::with_capacity(candidates.len());
    for (((normalized, point), value), residuals) in
        candidates.into_iter().zip(values).zip(residuals)
    {
        let evaluation = match &policy {
            Some(policy) => Some(merit_record(
                point.view(),
                Array1::from_elem(1, value).view(),
                residuals.as_ref(),
                policy,
                true,
            )?),
            None => None,
        };
        vertices.push(Vertex {
            normalized,
            point,
            value,
            residuals,
            evaluation,
        });
    }
    Ok(Some(vertices))
}

/// Mirror one finite normalized proposal and observe its objective followed by optional constraints.
/// `retain` keeps the trial in `trials`; `records` builds its decomposition record.
fn evaluate_trial(
    calls: &mut CountedObjective<'_>,
    constraints: &mut Option<&mut NonlinearConstraints<'_>>,
    domain: &NormalizedBox<'_>,
    mut candidate: Array1<f64>,
    trials: &mut Vec<NelderMeadTrial>,
    retain: bool,
    records: bool,
) -> Result<Option<Vertex>> {
    if candidate.iter().any(|coordinate| !coordinate.is_finite()) {
        return Err(DesignOptError::Numerical(
            "Nelder-Mead proposal is not finite".into(),
        ));
    }
    for coordinate in &mut candidate {
        let folded = (*coordinate % 2.0).abs();
        *coordinate = if folded <= 1.0 { folded } else { 2.0 - folded };
    }
    let point = domain.decode(&candidate);
    let Some(mut observed) =
        evaluate_vertices(calls, constraints, vec![(candidate, point)], records)?
    else {
        return Ok(None);
    };
    let vertex = observed.pop().expect("one complete vertex observation");
    if retain {
        trials.push(NelderMeadTrial {
            point: vertex.point.clone(),
            objective_value: vertex.value,
            evaluation: vertex.evaluation.clone(),
        });
    }
    Ok(Some(vertex))
}

/// Describe the callback rows of one design and the rows kept back for the final observation.
#[derive(Clone, Copy)]
struct RowPlan {
    /// One objective row, plus one constraint row when constraints run with every design.
    per_design: usize,
    /// One constraint row reserved for the returned vertex when constraints are deferred.
    reserved: usize,
}

/// Return complete physical designs that fit the remaining rows after the reserved final rows.
fn remaining_designs(calls: &CountedObjective<'_>, plan: RowPlan) -> Option<usize> {
    calls
        .remaining()
        .map(|remaining| remaining.saturating_sub(plan.reserved) / plan.per_design)
}

/// Stop planning when no complete physical design fits, or any shared channel request was denied.
fn budget_empty(calls: &CountedObjective<'_>, plan: RowPlan) -> bool {
    calls.ledger().exhausted()
        || remaining_designs(calls, plan).is_some_and(|remaining| remaining == 0)
}

/// Choose the first best finite scalar vertex, preserving exact objective ties.
fn best_index(vertices: &[Vertex]) -> usize {
    (1..vertices.len()).fold(0, |best, index| {
        if vertices[index].value < vertices[best].value {
            index
        } else {
            best
        }
    })
}

/// Return normalized maximum distance from the best vertex and its scalar spread.
fn simplex_measures(vertices: &[Vertex]) -> (f64, f64) {
    let best = best_index(vertices);
    let diameter = vertices
        .iter()
        .map(|vertex| stable_norm(&(&vertex.normalized - &vertices[best].normalized)))
        .fold(0.0_f64, f64::max);
    let maximum = vertices
        .iter()
        .map(|vertex| vertex.value)
        .fold(f64::NEG_INFINITY, f64::max);
    (diameter, maximum - vertices[best].value)
}

/// Calculate free-coordinate numerical rank using singular values and a relative rounding threshold.
fn simplex_rank(vertices: &[Vertex]) -> usize {
    let dimension = vertices[0].normalized.len();
    let differences = DMatrix::from_fn(dimension, dimension, |i, j| {
        vertices[i + 1].normalized[j] - vertices[0].normalized[j]
    });
    let singular = differences.svd(false, false).singular_values;
    let maximum = singular.iter().copied().fold(0.0_f64, f64::max);
    let tolerance = maximum * dimension as f64 * f64::EPSILON;
    singular.iter().filter(|&&value| value > tolerance).count()
}

/// Copy physical simplex vertices into a sample-major matrix, including an empty initialization.
fn physical_simplex(vertices: &[Vertex], dimension: usize) -> Array2<f64> {
    Array2::from_shape_fn((vertices.len(), dimension), |(i, j)| vertices[i].point[j])
}

/// Keep first, stride-aligned, and latest simplex records, then apply the recent-record cap.
///
/// The working history is a double-ended queue, so the cap drops the oldest record in constant time.
fn retain_record(
    history: &mut VecDeque<NelderMeadIteration>,
    record: NelderMeadIteration,
    options: &NelderMeadOptions,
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
