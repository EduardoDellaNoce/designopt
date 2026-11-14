//! Vectorized bounded-ray probes retain observed endpoint states and explicit refinement limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::region_distances::{checked_matrix_size, validate_points};
use crate::{BoxRegionCriterion, DesignBox, DesignOptError, RaySearchStrategy, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Controls for a vectorized initial ray search followed by binary bracket refinement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionLineSearchOptions {
    /// Positive iteration cap, applied separately to additional initial probes and binary refinement. Defaults to twenty.
    pub max_iterations: usize,
    /// Bracketing, linear probing, or boundary-only initial probing. Defaults to bracketing.
    pub first_search: RaySearchStrategy,
    /// Optional positive finite absolute step-width tolerance. Steps use the supplied direction's units.
    pub tolerance: Option<f64>,
    /// Retain every evaluated point, state, step, originating ray index, and evaluation phase.
    pub retain_history: bool,
    /// Evaluate the complete initial probe ladder of every ray in one criterion call. Defaults to false.
    /// The ladder uses the same probe steps as the sequential initial search. For a deterministic criterion
    /// that labels each row independently, the brackets, endpoints, and stop reasons do not change.
    /// The option makes fewer criterion calls but evaluates more rows: the ladder rows after the first state
    /// change are also evaluated, counted, and kept in the optional history, ordered by ray.
    /// It helps when the fixed cost of one call dominates, for example a host-language callback.
    /// A criterion with a high cost per row can become slower. A nonfinite ladder point keeps the sequential search.
    pub batched_first_search: bool,
}

impl Default for RegionLineSearchOptions {
    /// Use the source's twenty-iteration bracketing search without an absolute tolerance or retained trace.
    fn default() -> Self {
        Self {
            max_iterations: 20,
            first_search: RaySearchStrategy::Bracketing,
            tolerance: None,
            retain_history: false,
            batched_first_search: false,
        }
    }
}

/// Per-ray stopping evidence. A sampled transition does not establish the nearest physical boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionLineSearchTermination {
    /// No predicate was supplied; only the finite box-boundary step was calculated.
    BoxBoundaryOnly,
    /// Probes reached the box boundary without observing a state different from the initial state.
    NoSampledChange,
    /// The initial probing cap ended before a sampled change or a box-boundary probe.
    InitialSearchLimit,
    /// The observed opposite-state endpoints satisfy the requested absolute step-width tolerance.
    ToleranceReached,
    /// Opposite-state endpoints remain after the configured binary-refinement work.
    RefinementLimit,
    /// No representable interior midpoint remains; no stricter width certificate is asserted.
    PrecisionLimit,
}

/// Phase of an actual vectorized predicate evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionLineSearchPhase {
    Initial,
    Probe,
    Refinement,
}

/// Optional sampled evidence in callback order, with one entry per evaluated row.
#[derive(Debug, Clone, Serialize)]
pub struct RegionLineSearchHistory {
    /// Finite physical design rows passed to the predicate.
    pub points: Array2<f64>,
    /// Nonnegative step for each evaluated row.
    pub steps: Array1<f64>,
    /// Observed Boolean states, without interpreting a numerical score as a label.
    pub states: Array1<bool>,
    /// Original ray-row index for every evaluated point.
    pub ray_indices: Array1<usize>,
    /// Evaluation phase for every row.
    pub phases: Vec<RegionLineSearchPhase>,
}

/// Source-compatible endpoint arrays plus observed work, optional trace, and truthful per-ray stop reasons.
#[derive(Debug, Clone, Serialize)]
pub struct RegionLineSearchResult {
    /// Initial-state endpoint for a detected bracket. Otherwise the box-boundary step, without a membership certificate there.
    pub inside_step: Array1<f64>,
    /// Changed-state endpoint, with NaN for undetected transitions. None means no predicate was supplied.
    pub outside_step: Option<Array1<f64>>,
    /// Nonnegative finite box-boundary step for every ray; zero directions have step zero.
    pub maximum_step: Array1<f64>,
    /// Initial observed predicate states, absent when no predicate was supplied.
    pub initial_state: Option<Array1<bool>>,
    /// Whether any probe actually evaluated the box-boundary step for each ray.
    pub box_boundary_probed: Array1<bool>,
    /// Actual completed predicate calls, including empty batches when supplied.
    pub criterion_calls: usize,
    /// Actual total evaluated predicate rows.
    pub criterion_rows: usize,
    /// Actual predicate rows for each original ray, including its initial observation.
    pub evaluations_per_ray: Array1<usize>,
    /// Actual binary-refinement evaluations per original ray.
    pub refinement_iterations: Array1<usize>,
    /// Stop reason for every input ray.
    pub termination: Vec<RegionLineSearchTermination>,
    /// Optional complete predicate trace.
    pub history: Option<RegionLineSearchHistory>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Find and refine sampled state changes along finite bounded rays, preserving the source probing rules.
///
/// Equally shaped finite matrices contain initial points and directions, with one ray per row.
/// Every initial point must lie in the finite inclusive design box. Its ray is `initial + step * direction`.
/// An optional mutable Boolean criterion receives full initial batches, active probe rows, and detected-bracket refinement rows.
/// None returns only box-boundary steps without predicate calls. Zero directions have maximum step zero.
/// Return source endpoint arrays, actual callback work, per-ray stop reasons, and optional complete evidence.
///
/// Bracketing starts at the box step divided by `2^min(max_iterations,52)` and doubles toward the box.
/// Linear probing advances by box step divided by `max_iterations`. None probes the box boundary directly.
/// The optional batched first search evaluates all those initial probes in one call; see `batched_first_search`.
/// A detected change brackets two observed states; bisection narrows their step interval.
/// Names describe agreement with the initial state, which can be true or false.
/// Geometric bracket interpretation requires a deterministic predicate; the trace itself records only observed states.
/// Multiple crossings or narrow intervals can be missed. An undetected transition does not prove constant membership.
/// At most 52 initial halvings avoid unresolvable probes when the iteration budget is large.
/// Unrepresentable finite step calculations return numerical errors before those points reach the predicate.
pub fn region_limit_line_search(
    mut criterion: Option<&mut BoxRegionCriterion<'_>>,
    initial: ArrayView2<'_, f64>,
    directions: ArrayView2<'_, f64>,
    design_space: &DesignBox,
    options: &RegionLineSearchOptions,
) -> Result<RegionLineSearchResult> {
    let started = Instant::now();
    validate_points(initial)?;
    validate_points(directions)?;
    if initial.dim() != directions.dim()
        || initial.ncols() != design_space.dimension()
        || design_space.contains(initial)?.iter().any(|inside| !inside)
        || options.max_iterations == 0
        || options
            .tolerance
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
    {
        return Err(DesignOptError::InvalidInput("line search requires matching in-box finite rays, positive iteration limits, and a positive finite optional tolerance".into()));
    }
    let count = initial.nrows();
    let maximum = Array1::from_iter(
        initial
            .rows()
            .into_iter()
            .zip(directions.rows())
            .map(|(origin, direction)| box_ray_limit(origin, direction, design_space))
            .collect::<Result<Vec<_>>>()?,
    );
    if criterion.is_none() {
        return Ok(RegionLineSearchResult {
            inside_step: maximum.clone(),
            outside_step: None,
            maximum_step: maximum,
            initial_state: None,
            box_boundary_probed: Array1::from_elem(count, false),
            criterion_calls: 0,
            criterion_rows: 0,
            evaluations_per_ray: Array1::zeros(count),
            refinement_iterations: Array1::zeros(count),
            termination: vec![RegionLineSearchTermination::BoxBoundaryOnly; count],
            history: options
                .retain_history
                .then(|| empty_history(design_space.dimension())),
            elapsed_seconds: started.elapsed().as_secs_f64(),
        });
    }
    let mut upper = maximum.mapv(|value| match options.first_search {
        RaySearchStrategy::Bracketing => {
            value * 2.0_f64.powi(-(options.max_iterations.min(52) as i32))
        }
        RaySearchStrategy::Linear => value / options.max_iterations as f64,
        RaySearchStrategy::None => value,
    });
    if upper
        .iter()
        .zip(&maximum)
        .any(|(step, limit)| *step == 0.0 && *limit != 0.0)
    {
        return Err(DesignOptError::Numerical("a positive initial ray probe underflowed; choose fewer iterations or a boundary-only search".into()));
    }
    let increments = upper.clone();
    let mut lower = Array1::zeros(count);
    let all: Vec<_> = (0..count).collect();
    let mut evaluator = LineSearchEvaluator {
        criterion: criterion.take().expect("predicate presence checked"),
        initial,
        directions,
        retain_history: options.retain_history,
        calls: 0,
        rows: 0,
        evaluations: Array1::zeros(count),
        refinements: Array1::zeros(count),
        points: Vec::new(),
        steps: Vec::new(),
        states: Vec::new(),
        indices: Vec::new(),
        phases: Vec::new(),
    };
    let initial_state =
        evaluator.evaluate(&all, &lower.to_vec(), RegionLineSearchPhase::Initial)?;
    let next_probe = |row: usize, step: f64| match options.first_search {
        RaySearchStrategy::Bracketing => {
            if step >= maximum[row] * 0.5 {
                maximum[row]
            } else {
                step * 2.0
            }
        }
        RaySearchStrategy::Linear => {
            if increments[row] >= maximum[row] - step {
                maximum[row]
            } else {
                step + increments[row]
            }
        }
        RaySearchStrategy::None => maximum[row],
    };
    let mut changed = Array1::from_elem(count, false);
    let mut box_probed = Array1::from_elem(count, false);
    let ladders = if options.batched_first_search {
        initial_ladders(initial, directions, &upper, &maximum, options, next_probe)
    } else {
        None
    };
    if let Some(ladders) = ladders {
        // One call evaluates every initial probe the sequential search can reach.
        let rays: Vec<usize> = ladders
            .iter()
            .enumerate()
            .flat_map(|(row, ladder)| std::iter::repeat_n(row, ladder.len()))
            .collect();
        let steps: Vec<f64> = ladders.iter().flatten().copied().collect();
        let states = evaluator.evaluate(&rays, &steps, RegionLineSearchPhase::Probe)?;
        let mut offset = 0;
        for (row, ladder) in ladders.iter().enumerate() {
            let ray_states =
                &states.as_slice().expect("contiguous states")[offset..offset + ladder.len()];
            offset += ladder.len();
            // The first changed state ends the sequential search; later rows are evidence only.
            let stop = ray_states
                .iter()
                .position(|state| *state != initial_state[row]);
            let last = stop.unwrap_or(ladder.len() - 1);
            if last > 0 {
                lower[row] = ladder[last - 1];
            }
            upper[row] = ladder[last];
            changed[row] = stop.is_some();
            box_probed[row] = ladder[..=last].contains(&maximum[row]);
        }
    } else {
        let first_state =
            evaluator.evaluate(&all, &upper.to_vec(), RegionLineSearchPhase::Probe)?;
        for row in 0..count {
            changed[row] = first_state[row] != initial_state[row];
            box_probed[row] = upper[row] == maximum[row];
        }
        for _ in 0..options.max_iterations {
            let active: Vec<_> = (0..count)
                .filter(|row| !changed[*row] && upper[*row] < maximum[*row])
                .collect();
            if active.is_empty() {
                break;
            }
            for &row in &active {
                lower[row] = upper[row];
                upper[row] = next_probe(row, upper[row]);
            }
            let steps: Vec<f64> = active.iter().map(|row| upper[*row]).collect();
            let states = evaluator.evaluate(&active, &steps, RegionLineSearchPhase::Probe)?;
            for (&row, state) in active.iter().zip(states) {
                changed[row] = state != initial_state[row];
                box_probed[row] |= upper[row] == maximum[row];
            }
        }
    }
    let boundary: Vec<_> = (0..count).filter(|row| changed[*row]).collect();
    for _ in 0..options.max_iterations {
        if boundary.is_empty()
            || options.tolerance.is_some_and(|tolerance| {
                boundary
                    .iter()
                    .all(|row| upper[*row] - lower[*row] <= tolerance)
            })
        {
            break;
        }
        let mut middle = lower.clone();
        for &row in &boundary {
            middle[row] = lower[row] + (upper[row] - lower[row]) * 0.5;
        }
        if boundary
            .iter()
            .all(|&row| middle[row] == lower[row] || middle[row] == upper[row])
        {
            break;
        }
        let steps: Vec<f64> = boundary.iter().map(|row| middle[*row]).collect();
        let states = evaluator.evaluate(&boundary, &steps, RegionLineSearchPhase::Refinement)?;
        for (&row, state) in boundary.iter().zip(states) {
            if state == initial_state[row] {
                lower[row] = middle[row];
            } else {
                upper[row] = middle[row];
            }
        }
    }
    let mut outside = Array1::from_elem(count, f64::NAN);
    let mut termination = Vec::with_capacity(count);
    for row in 0..count {
        if changed[row] {
            outside[row] = upper[row];
            let width = upper[row] - lower[row];
            let middle = lower[row] + width * 0.5;
            termination.push(
                if options
                    .tolerance
                    .is_some_and(|tolerance| width <= tolerance)
                {
                    RegionLineSearchTermination::ToleranceReached
                } else if middle == lower[row] || middle == upper[row] {
                    RegionLineSearchTermination::PrecisionLimit
                } else {
                    RegionLineSearchTermination::RefinementLimit
                },
            );
        } else {
            lower[row] = maximum[row];
            termination.push(if box_probed[row] {
                RegionLineSearchTermination::NoSampledChange
            } else {
                RegionLineSearchTermination::InitialSearchLimit
            });
        }
    }
    let history = if options.retain_history {
        Some(RegionLineSearchHistory {
            points: Array2::from_shape_vec(
                (evaluator.rows, design_space.dimension()),
                evaluator.points,
            )
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?,
            steps: Array1::from_vec(evaluator.steps),
            states: Array1::from_vec(evaluator.states),
            ray_indices: Array1::from_vec(evaluator.indices),
            phases: evaluator.phases,
        })
    } else {
        None
    };
    Ok(RegionLineSearchResult {
        inside_step: lower,
        outside_step: Some(outside),
        maximum_step: maximum,
        initial_state: Some(initial_state),
        box_boundary_probed: box_probed,
        criterion_calls: evaluator.calls,
        criterion_rows: evaluator.rows,
        evaluations_per_ray: evaluator.evaluations,
        refinement_iterations: evaluator.refinements,
        termination,
        history,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Vectorized callback state keeps actual work and optional evidence together without imposing shared callback lifetimes.
struct LineSearchEvaluator<'borrow, 'callback, 'data> {
    criterion: &'borrow mut BoxRegionCriterion<'callback>,
    initial: ArrayView2<'data, f64>,
    directions: ArrayView2<'data, f64>,
    retain_history: bool,
    calls: usize,
    rows: usize,
    evaluations: Array1<usize>,
    refinements: Array1<usize>,
    points: Vec<f64>,
    steps: Vec<f64>,
    states: Vec<bool>,
    indices: Vec<usize>,
    phases: Vec<RegionLineSearchPhase>,
}

impl LineSearchEvaluator<'_, '_, '_> {
    /// Evaluate ray rows at finite steps and record completed Boolean observations.
    /// `indices[k]` names the ray of row `k` and `steps[k]` its step. A ray can appear more than once.
    fn evaluate(
        &mut self,
        indices: &[usize],
        steps: &[f64],
        phase: RegionLineSearchPhase,
    ) -> Result<Array1<bool>> {
        checked_matrix_size(indices.len(), self.initial.ncols())?;
        let mut points = Array2::zeros((indices.len(), self.initial.ncols()));
        for (local, (&ray, &step)) in indices.iter().zip(steps).enumerate() {
            for column in 0..self.initial.ncols() {
                let value = self.initial[(ray, column)] + step * self.directions[(ray, column)];
                if !value.is_finite() {
                    return Err(DesignOptError::Numerical(
                        "a ray point is not finite; rescale the coordinates".into(),
                    ));
                }
                points[(local, column)] = value;
            }
        }
        let states = (self.criterion)(points.view())?;
        if states.len() != indices.len() {
            return Err(DesignOptError::Evaluation(
                "line-search criterion must return one Boolean per evaluated row".into(),
            ));
        }
        self.calls = self.calls.checked_add(1).ok_or_else(|| {
            DesignOptError::Numerical("line-search callback counter overflowed".into())
        })?;
        self.rows = self.rows.checked_add(indices.len()).ok_or_else(|| {
            DesignOptError::Numerical("line-search row counter overflowed".into())
        })?;
        for &ray in indices {
            self.evaluations[ray] += 1;
            if phase == RegionLineSearchPhase::Refinement {
                self.refinements[ray] += 1;
            }
        }
        if self.retain_history {
            checked_matrix_size(self.rows, self.initial.ncols())?;
            self.points.extend(points.iter().copied());
            self.steps.extend(steps.iter().copied());
            self.states.extend(states.iter().copied());
            self.indices.extend(indices);
            self.phases
                .extend(std::iter::repeat_n(phase, indices.len()));
        }
        Ok(states)
    }
}

/// Return, for each ray, every initial probe step that the sequential search can test, or None.
///
/// Each ladder starts at the ray's first probe step in `first`. It applies `next_probe` until it reaches the
/// box step in `maximum` or adds `max_iterations` further probes, as the sequential loop does.
/// None means that a ladder point is not finite. The caller then keeps the sequential search,
/// which reports that point's numerical error only if the search reaches it.
fn initial_ladders(
    initial: ArrayView2<'_, f64>,
    directions: ArrayView2<'_, f64>,
    first: &Array1<f64>,
    maximum: &Array1<f64>,
    options: &RegionLineSearchOptions,
    next_probe: impl Fn(usize, f64) -> f64,
) -> Option<Vec<Vec<f64>>> {
    let mut ladders = Vec::with_capacity(first.len());
    for row in 0..first.len() {
        let mut ladder = vec![first[row]];
        let mut step = first[row];
        while ladder.len() <= options.max_iterations && step < maximum[row] {
            step = next_probe(row, step);
            ladder.push(step);
        }
        let finite = ladder.iter().all(|&step| {
            (0..initial.ncols()).all(|column| {
                (initial[(row, column)] + step * directions[(row, column)]).is_finite()
            })
        });
        if !finite {
            return None;
        }
        ladders.push(ladder);
    }
    Some(ladders)
}

/// Calculate the finite nonnegative box-boundary step for an in-box finite ray, including zero and fixed directions.
fn box_ray_limit(
    origin: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    bounds: &DesignBox,
) -> Result<f64> {
    if direction.iter().all(|value| *value == 0.0) {
        return Ok(0.0);
    }
    let mut maximum = f64::INFINITY;
    for column in 0..origin.len() {
        if direction[column] == 0.0 {
            continue;
        }
        let boundary = if direction[column] > 0.0 {
            bounds.upper()[column]
        } else {
            bounds.lower()[column]
        };
        let difference = if direction[column] > 0.0 {
            boundary - origin[column]
        } else {
            origin[column] - boundary
        };
        if !difference.is_finite() {
            return Err(DesignOptError::Numerical(
                "a distance to a box face is not finite; rescale the coordinates".into(),
            ));
        }
        let step = difference / direction[column].abs();
        maximum = maximum.min(step);
    }
    if !maximum.is_finite() || maximum < 0.0 {
        return Err(DesignOptError::Numerical(
            "box-boundary ray step is not finite and nonnegative".into(),
        ));
    }
    Ok(maximum)
}

/// Return an available empty trace when history is requested without predicate evaluation.
fn empty_history(dimension: usize) -> RegionLineSearchHistory {
    RegionLineSearchHistory {
        points: Array2::zeros((0, dimension)),
        steps: Array1::zeros(0),
        states: Array1::from_elem(0, false),
        ray_indices: Array1::zeros(0),
        phases: Vec::new(),
    }
}
