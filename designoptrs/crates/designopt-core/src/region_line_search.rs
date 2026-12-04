//! Line search for state changes of a Boolean criterion along rays in a box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::region_distances::{checked_matrix_size, validate_points};
use crate::{BoxRegionCriterion, DesignBox, DesignOptError, RaySearchStrategy, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Options of [`region_limit_line_search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionLineSearchOptions {
    /// Largest number of further initial probes, and separately of bisection steps, at least 1. Default: `20`.
    pub max_iterations: usize,
    /// Initial probe strategy. Default: [`RaySearchStrategy::Bracketing`].
    pub first_search: RaySearchStrategy,
    /// Bisection stops when every bracket is at most this wide, positive and finite, in step units (multiples of
    /// the direction). Default: `None`, which bisects for `max_iterations` steps or to the precision limit.
    pub tolerance: Option<f64>,
    /// Keep every evaluated row in [`RegionLineSearchResult::history`]. Default: `false`.
    pub retain_history: bool,
    /// Evaluate all initial probes of every ray in one criterion call. Default: `false`.
    ///
    /// The probes are those of the sequential initial search. For a deterministic criterion that labels each
    /// row independently, the brackets, endpoints, and stop reasons do not change. Tradeoff: fewer criterion
    /// calls, but more rows. The probes after the first state change are also evaluated, counted, and kept in
    /// the history, ordered by ray. It helps when the fixed cost of one call dominates, for example a
    /// host-language callback; a criterion with a high cost per row can become slower. A nonfinite probe point
    /// selects the sequential search.
    pub batched_first_search: bool,
}

impl Default for RegionLineSearchOptions {
    /// Twenty-iteration bracketing search without tolerance or history.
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

/// Why the search of one ray stopped. A sampled state change does not prove that it is the nearest one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionLineSearchTermination {
    /// No criterion was given; only the box-boundary step was calculated.
    BoxBoundaryOnly,
    /// The probes reached the box boundary without a state different from the initial state.
    NoSampledChange,
    /// The initial probe limit ended the search before a state change or a box-boundary probe.
    InitialSearchLimit,
    /// The bracket of the state change is at most `tolerance` wide.
    ToleranceReached,
    /// The bisection limit ended the search; the bracket is wider than any requested tolerance.
    RefinementLimit,
    /// The bracket has no representable midpoint, so bisection cannot continue. The bracket is still wider
    /// than any requested tolerance.
    PrecisionLimit,
}

/// The search phase of one evaluated row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionLineSearchPhase {
    /// The initial point, at step zero.
    Initial,
    /// An initial probe toward the box boundary.
    Probe,
    /// A bisection midpoint inside a bracket.
    Refinement,
}

/// Every row that the criterion evaluated, in call order.
#[derive(Debug, Clone, Serialize)]
pub struct RegionLineSearchHistory {
    /// Design rows passed to the criterion.
    pub points: Array2<f64>,
    /// Step of each row along its ray, at least 0.
    pub steps: Array1<f64>,
    /// State that the criterion returned for each row.
    pub states: Array1<bool>,
    /// Index of the ray of each row.
    pub ray_indices: Array1<usize>,
    /// Search phase of each row.
    pub phases: Vec<RegionLineSearchPhase>,
}

/// Result of [`region_limit_line_search`], one entry per ray.
///
/// "Inside" means the initial state of the ray, which can be true or false; "outside" means the other state.
#[derive(Debug, Clone, Serialize)]
pub struct RegionLineSearchResult {
    /// Largest step with the initial state that the bracket keeps. Without a state change: the box-boundary
    /// step, which does not certify the state there.
    pub inside_step: Array1<f64>,
    /// Smallest step with the other state that the bracket keeps, or NaN without a state change. `None` when no
    /// criterion was given.
    pub outside_step: Option<Array1<f64>>,
    /// Step to the box boundary, finite and at least 0. A zero direction has step zero.
    pub maximum_step: Array1<f64>,
    /// State of each initial point, or `None` when no criterion was given.
    pub initial_state: Option<Array1<bool>>,
    /// True when a probe evaluated the box-boundary step of the ray.
    pub box_boundary_probed: Array1<bool>,
    /// Number of criterion calls, also calls with zero rows.
    pub criterion_calls: usize,
    /// Number of evaluated rows.
    pub criterion_rows: usize,
    /// Number of evaluated rows of each ray, the initial point included.
    pub evaluations_per_ray: Array1<usize>,
    /// Number of bisection rows of each ray.
    pub refinement_iterations: Array1<usize>,
    /// Stop reason of each ray.
    pub termination: Vec<RegionLineSearchTermination>,
    /// Every evaluated row, with [`RegionLineSearchOptions::retain_history`]; otherwise `None`.
    pub history: Option<RegionLineSearchHistory>,
    /// Total execution time in seconds.
    pub elapsed_seconds: f64,
}

/// Search each ray `initial + step * direction` for a change of the criterion state, up to the box boundary.
///
/// The search has two phases. First, probes walk from the initial point toward the box boundary until the state
/// differs from the initial state. [`RaySearchStrategy::Bracketing`] starts at the box step divided by
/// `2^min(max_iterations, 52)` and doubles the step; the cap of 52 halvings keeps the first probe resolvable.
/// [`RaySearchStrategy::Linear`] advances by the box step divided by `max_iterations`.
/// [`RaySearchStrategy::None`] probes the box boundary directly. A state change brackets two observed states.
/// Second, bisection narrows all brackets together, one criterion call per step.
///
/// The bracket means a boundary only for a deterministic criterion. Probes can miss multiple crossings or a
/// narrow interval, so a ray without a sampled change can still cross a boundary.
///
/// Inputs: `initial` and `directions`, finite matrices of equal shape with one ray per row; each initial point
/// lies in `design_space`. `criterion` receives the rows of each phase in one call. `None` calculates only the
/// box-boundary steps, without a call.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for nonfinite or mismatched matrices, an initial point outside the box,
///   zero `max_iterations`, or an invalid tolerance.
/// - [`DesignOptError::Numerical`] when a positive first probe underflows to zero or a step is not
///   representable; the point does not reach the criterion.
/// - Errors of `criterion` propagate.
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

/// The criterion with its work counts and optional history.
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
