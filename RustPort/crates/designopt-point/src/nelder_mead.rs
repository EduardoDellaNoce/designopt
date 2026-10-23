//! Minimize finite box-bounded scalars with mirrored Nelder-Mead geometric simplex updates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1};

use crate::differentiation::stable_norm;
use crate::evaluation::{CountedObjective, box_feasible, validate_point};
use crate::{EvaluationCounts, Objective, OptimizationStatus};

/// Configure mirrored bounded Nelder-Mead geometry, initialization budgets, and optional diagnostics.
#[derive(Clone, Debug)]
pub struct NelderMeadOptions {
    /// Maximum recorded simplex updates. Zero still initializes the simplex.
    pub max_iterations: usize,
    /// Optional hard scalar-call cap, including simplex initialization. Zero prevents all calls.
    pub max_evaluations: Option<usize>,
    /// Initial inward coordinate step relative to bound width, in `(0,1]`.
    pub initial_step: f64,
    /// Finite nonnegative normalized maximum distance from the best vertex.
    pub point_tolerance: f64,
    /// Finite nonnegative scalar spread required together with point tolerance.
    pub objective_tolerance: f64,
    /// Positive finite reflection coefficient through the non-worst centroid.
    pub reflection: f64,
    /// Finite expansion coefficient exceeding both one and reflection.
    pub expansion: f64,
    /// Inside/outside contraction factor in `(0,1)`.
    pub contraction: f64,
    /// Unsuccessful-simplex shrink factor in `(0,1)`.
    pub shrink: f64,
    /// Retain optional iteration records independently of progress callbacks.
    pub retain_history: bool,
    /// Retain physical simplex matrices in records and the final result.
    pub retain_simplex: bool,
    /// Retain evaluated rejected and accepted trial points in observed records.
    pub retain_trials: bool,
    /// Positive history spacing; first and latest records are also selected.
    pub history_stride: usize,
    /// Positive optional recent-record cap.
    pub history_limit: Option<usize>,
}

impl Default for NelderMeadOptions {
    /// Return the Python bounded-simplex defaults with retained optional diagnostics.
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
            retain_history: true,
            retain_simplex: true,
            retain_trials: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl NelderMeadOptions {
    /// Validate finite geometry factors, nonnegative tolerances, and positive retention settings.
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
    /// Reflection, expansion, contraction, shrink, or coordinate repair performed.
    pub operation: NelderMeadOperation,
    /// Largest normalized Euclidean distance from the current best vertex.
    pub simplex_diameter: f64,
    /// Largest minus smallest scalar over the retained simplex.
    pub objective_spread: f64,
    /// Actual cumulative scalar calls. No gradients, Hessians, or constraints are evaluated.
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
    /// Best evaluated physical vertex, or the unevaluated start for a zero budget.
    pub point: Array1<f64>,
    /// Best retained scalar, unavailable only after a zero-budget initial stop.
    pub objective_value: Option<f64>,
    /// Original validated starting design.
    pub initial_point: Array1<f64>,
    /// Scalar evaluated at the original start, unavailable when no call was possible.
    pub initial_objective_value: Option<f64>,
    /// Geometric, budget, numerical, or requested termination reason.
    pub status: OptimizationStatus,
    /// True only after geometric convergence and verified inclusive box feasibility.
    pub success: bool,
    /// Inclusive feasibility of the retained design in the supplied box only.
    pub feasible: bool,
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
/// Supply a mutable objective, one finite bounded starting vector, validated options, and an
/// optional mutable progress callback. Bounds must have finite representable widths.
/// Return the best evaluated vertex, counts, geometric convergence evidence, and optional diagnostics.
/// An incomplete initialization returns its best available vertex with `MaxEvaluations` and zero updates.
/// A zero budget leaves the starting scalar unavailable. Invalid inputs and callback failures return `Err`.
///
/// A geometric simplex has one more vertex than free coordinates. Fixed coordinates are excluded.
/// Reflect the worst vertex through the centroid of the other vertices. Expand a good reflection,
/// contract an unsuitable reflection, and shrink after failed contraction.
/// Repeated mirroring keeps each normalized proposal inside `[0,1]`.
/// Rebuild inward coordinate vertices if the simplex loses numerical rank before convergence.
/// Require both a small normalized vertex diameter and a small scalar spread.
/// These geometric conditions do not certify gradient stationarity or a global minimum.
/// This geometric simplex is distinct from the linear-programming simplex method.
pub fn nelder_mead(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &NelderMeadOptions,
    mut progress: Option<&mut NelderMeadProgressCallback<'_>>,
) -> Result<NelderMeadResult> {
    let start = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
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
        bounds,
        widths,
        free,
    };
    let normalized = domain.initial_normalized();
    let mut calls = CountedObjective {
        objective,
        limit: options.max_evaluations,
        counts: EvaluationCounts::default(),
    };
    let initial_value = calls.evaluate(&initial)?;
    let mut vertices = Vec::with_capacity(dimension + 1);
    if let Some(value) = initial_value {
        vertices.push(Vertex {
            normalized: normalized.clone(),
            point: initial.clone(),
            value,
        });
    }
    let mut initialization_trials = Vec::new();
    if initial_value.is_some() {
        for coordinate in 0..dimension {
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
            let Some(vertex) = evaluate_trial(
                &mut calls,
                &domain,
                candidate,
                &mut initialization_trials,
                false,
            )?
            else {
                break;
            };
            vertices.push(vertex);
        }
    }
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Maximum geometric simplex updates reached.";
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let diagnostics = options.retain_history || progress.is_some();
    if vertices.len() < dimension + 1 {
        status = OptimizationStatus::MaxEvaluations;
        message = "Objective budget interrupted simplex initialization; the best evaluated vertex is retained.";
    } else if dimension == 0 {
        status = OptimizationStatus::Converged;
        message = "All coordinates are fixed. No bounded design motion is available.";
    } else {
        for iteration in 1..=options.max_iterations {
            vertices.sort_by(|a, b| {
                a.value
                    .partial_cmp(&b.value)
                    .expect("finite objective values")
            });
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
            if budget_empty(&calls) {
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

            if simplex_rank(&vertices) < dimension {
                if calls
                    .limit
                    .is_some_and(|limit| limit - calls.counts.objective < dimension)
                {
                    status = OptimizationStatus::MaxEvaluations;
                    message = "The remaining objective budget cannot admit a complete coordinate-simplex rebuild.";
                    break;
                }
                let scale = diameter.max(options.point_tolerance).min(0.5);
                if scale == 0.0 {
                    status = OptimizationStatus::NoRepresentableProgress;
                    message = "A rank-deficient simplex has no positive coordinate repair scale.";
                    break;
                }
                for coordinate in 0..dimension {
                    let mut candidate = vertices[0].normalized.clone();
                    candidate[coordinate] += if candidate[coordinate] <= 0.5 {
                        scale
                    } else {
                        -scale
                    };
                    let vertex =
                        evaluate_trial(&mut calls, &domain, candidate, &mut trials, keep_trials)?
                            .expect("complete rebuild budget was reserved");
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
                let Some(reflected) =
                    evaluate_trial(&mut calls, &domain, reflection, &mut trials, keep_trials)?
                else {
                    status = OptimizationStatus::MaxEvaluations;
                    message = "Objective budget prevented the next reflection.";
                    break;
                };
                if reflected.value < vertices[0].value && !budget_empty(&calls) {
                    let expansion =
                        &centroid + &((&reflected.normalized - &centroid) * options.expansion);
                    let expanded =
                        evaluate_trial(&mut calls, &domain, expansion, &mut trials, keep_trials)?
                            .expect("one expansion call is available");
                    if expanded.value < reflected.value {
                        vertices[dimension] = expanded;
                        operation = NelderMeadOperation::Expansion;
                    } else {
                        vertices[dimension] = reflected;
                    }
                } else if reflected.value < vertices[dimension - 1].value || budget_empty(&calls) {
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
                    let contracted =
                        evaluate_trial(&mut calls, &domain, contraction, &mut trials, keep_trials)?
                            .expect("a contraction call is available");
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
                            let candidate =
                                &best + &((&vertex.normalized - &best) * options.shrink);
                            match evaluate_trial(
                                &mut calls,
                                &domain,
                                candidate,
                                &mut trials,
                                keep_trials,
                            )? {
                                Some(updated) => *vertex = updated,
                                None => {
                                    operation = NelderMeadOperation::PartialShrink;
                                    budget = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            budget |= budget_empty(&calls);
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
            if budget {
                status = OptimizationStatus::MaxEvaluations;
                message = "Objective budget reached during a simplex update; the best evaluated vertex is retained.";
                break;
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
        }
    }
    let best = (!vertices.is_empty()).then(|| best_index(&vertices));
    let point = best.map_or_else(|| initial.clone(), |i| vertices[i].point.clone());
    let objective_value = best.map(|i| vertices[i].value);
    let measures = best.map(|_| simplex_measures(&vertices));
    let feasible = box_feasible(point.view(), bounds);
    Ok(NelderMeadResult {
        point,
        objective_value,
        initial_point: initial.clone(),
        initial_objective_value: initial_value,
        status,
        success: status == OptimizationStatus::Converged && feasible,
        feasible,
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
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history,
    })
}

/// Mirror one finite normalized proposal into the box and count one actual objective evaluation.
fn evaluate_trial(
    calls: &mut CountedObjective<'_>,
    domain: &NormalizedBox<'_>,
    mut candidate: Array1<f64>,
    trials: &mut Vec<NelderMeadTrial>,
    retain: bool,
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
    let Some(value) = calls.evaluate(&point)? else {
        return Ok(None);
    };
    if retain {
        trials.push(NelderMeadTrial {
            point: point.clone(),
            objective_value: value,
        });
    }
    Ok(Some(Vertex {
        normalized: candidate,
        point,
        value,
    }))
}

/// Report whether the next scalar call would exceed the enclosing hard objective cap.
fn budget_empty(calls: &CountedObjective<'_>) -> bool {
    calls
        .limit
        .is_some_and(|limit| calls.counts.objective >= limit)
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
fn retain_record(
    history: &mut Vec<NelderMeadIteration>,
    record: NelderMeadIteration,
    options: &NelderMeadOptions,
) {
    if history
        .last()
        .is_some_and(|last| last.iteration != 1 && last.iteration % options.history_stride != 0)
    {
        history.pop();
    }
    history.push(record);
    if let Some(limit) = options.history_limit
        && history.len() > limit
    {
        history.drain(..history.len() - limit);
    }
}
