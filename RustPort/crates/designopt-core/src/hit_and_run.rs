//! Hybrid hit-and-run and adaptive shell moves produce sampled feasible chains with explicit work evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::{DesignBox, DesignOptError, DistanceMetric, PreparedDistanceMetric, Result};

/// Initial strategy for detecting a sampled state change along a bounded ray.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RaySearchStrategy {
    /// Start near the origin and double the step toward the box boundary.
    #[default]
    Bracketing,
    /// Test equally spaced steps toward the box boundary.
    Linear,
    /// Test the box boundary before binary refinement.
    None,
}

/// Selection among the chain transitions generated between returned sample rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitAndRunThinning {
    /// Return the final transition state in each group.
    Last,
    /// Return the transition state farthest from previously returned rows under the configured metric.
    #[default]
    MaxDistance,
}

/// Hybrid chain controls. Defaults follow the Python hit-and-run and adaptive ball-walk sampler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HitAndRunOptions {
    /// Preferred finite physical start. An omitted start uses the box midpoint.
    pub initial_point: Option<Array1<f64>>,
    /// Uniform candidates used after the preferred point fails. Must be positive.
    pub initial_random_draws: usize,
    /// Random bounded rays scanned when uniform initialization fails. Must be positive.
    pub initial_line_scans: usize,
    /// Points per initialization ray. One point uses the ray midpoint. Must be positive.
    pub initial_line_scan_grid_points: usize,
    /// Number of discarded initial transitions. May be zero.
    pub burn_in_steps: usize,
    /// Positive number of transitions between returned sample rows.
    pub thinning_steps: usize,
    /// Optional hard chain-transition budget. Preflight burn-in plus count times thinning before predicate work.
    pub max_steps: Option<usize>,
    /// Final-state or distance-based selection from each thinning group.
    pub thinning_criterion: HitAndRunThinning,
    /// Probability of a local shell move, from zero through one.
    pub ball_walk_probability: f64,
    /// Initial shell radius as a fraction of each free box width.
    pub ball_walk_initial_radius_factor: f64,
    /// Positive lower bound for the adaptive shell radius factor.
    pub ball_walk_minimum_radius_factor: f64,
    /// Finite upper bound for the adaptive shell radius factor.
    pub ball_walk_maximum_radius_factor: f64,
    /// Positive number of shell proposals between adaptation updates.
    pub ball_walk_update_frequency: usize,
    /// Lower acceptance threshold in `(0, 1]`.
    pub ball_walk_minimum_acceptance_ratio: f64,
    /// Upper acceptance threshold in `(0, 1]`.
    pub ball_walk_maximum_acceptance_ratio: f64,
    /// Target shell acceptance ratio in `(0, 1]`.
    pub ball_walk_target_acceptance_ratio: f64,
    /// Finite multiplicative adaptation factor, greater than one.
    pub ball_walk_radius_update_factor: f64,
    /// Shorten shell displacements that would cross the box boundary.
    pub ball_walk_ensure_in_box: bool,
    /// Positive cap for initial ray probing and binary refinement, separately.
    pub line_search_iterations: usize,
    /// Initial ray probing rule.
    pub line_search_first_search: RaySearchStrategy,
    /// Optional positive finite step-width tolerance in normalized box coordinates for binary refinement.
    pub line_search_tolerance: Option<f64>,
    /// Normalize pooled physical reference and thinning points by their bounding box before distance selection.
    pub thinning_normalize_dimensions: bool,
    /// Fixed distance settings. Statistical metrics require explicit variance or inverse covariance.
    pub thinning_distance_metric: DistanceMetric,
    /// Hard cap on actual region-predicate sample rows. `None` leaves the finite algorithm budgets in control.
    pub max_evaluations: Option<usize>,
    /// Retain evaluated model points, their labels, and every transition state.
    pub retain_history: bool,
}

impl Default for HitAndRunOptions {
    fn default() -> Self {
        Self {
            initial_point: None,
            initial_random_draws: 100,
            initial_line_scans: 100,
            initial_line_scan_grid_points: 100,
            burn_in_steps: 100,
            thinning_steps: 10,
            max_steps: None,
            thinning_criterion: HitAndRunThinning::MaxDistance,
            ball_walk_probability: 0.2,
            ball_walk_initial_radius_factor: 0.1,
            ball_walk_minimum_radius_factor: 1e-6,
            ball_walk_maximum_radius_factor: 0.5,
            ball_walk_update_frequency: 10,
            ball_walk_minimum_acceptance_ratio: 0.3,
            ball_walk_maximum_acceptance_ratio: 0.7,
            ball_walk_target_acceptance_ratio: 0.5,
            ball_walk_radius_update_factor: 1.5,
            ball_walk_ensure_in_box: false,
            line_search_iterations: 20,
            line_search_first_search: RaySearchStrategy::Bracketing,
            line_search_tolerance: None,
            thinning_normalize_dimensions: true,
            thinning_distance_metric: DistanceMetric::Euclidean,
            max_evaluations: None,
            retain_history: false,
        }
    }
}

/// Ordinary chain termination. Initialization failure is sampled evidence, not a proof of an empty region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitAndRunTermination {
    /// Every requested returned row was produced.
    SampleCountReached,
    /// The predicate budget could not complete the current initialization or thinning group.
    EvaluationBudgetExhausted,
    /// Bounded initialization found no accepted point.
    InitializationFailed,
}

/// Proposal rule used for a recorded chain transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitAndRunProposal {
    /// Draw a point along a sampled feasible interval through the current state.
    Directional,
    /// Propose a point on the current scaled sphere surface.
    BallWalkShell,
}

/// Optional state and acceptance evidence for one chain transition.
#[derive(Debug, Clone, Serialize)]
pub struct HitAndRunTransition {
    /// Zero-based transition count, including burn-in.
    pub transition: usize,
    /// True for discarded startup transitions.
    pub burn_in: bool,
    /// Proposal rule chosen for this transition.
    pub proposal: HitAndRunProposal,
    /// Whether the proposal passed the region criterion and replaced the current state.
    pub accepted: bool,
    /// Whether the accepted state differs numerically from the previous state.
    pub moved: bool,
    /// Current finite physical design after the transition.
    pub point: Array1<f64>,
    /// Effective shell radius factor after any adaptation update.
    pub ball_radius_factor: f64,
}

/// Optional predicate evaluations and chain transitions.
#[derive(Debug, Clone, Serialize)]
pub struct HitAndRunHistory {
    /// Physical design rows actually passed to the predicate, including initialization and ray probes.
    pub evaluated_points: Array2<f64>,
    /// Predicate label paired with each evaluated row.
    pub labels: Array1<bool>,
    /// All completed chain transitions, including discarded burn-in states.
    pub transitions: Vec<HitAndRunTransition>,
}

/// Returned feasible chain rows with counts, timing, and explicit partial-result signals.
#[derive(Debug, Clone, Serialize)]
pub struct HitAndRunResult {
    /// Returned finite physical design rows. This can contain a completed prefix of the requested count.
    pub samples: Array2<f64>,
    /// Latest accepted physical chain point, or unavailable when initialization did not succeed.
    pub current_point: Option<Array1<f64>>,
    /// Reason sampling stopped.
    pub termination: HitAndRunTermination,
    /// Actual predicate sample rows evaluated.
    pub evaluations: usize,
    /// Number of predicate batch calls.
    pub calls: usize,
    /// Completed transitions, including burn-in.
    pub transitions: usize,
    /// Number of accepted proposals, including numerically unchanged accepted points.
    pub accepted_transitions: usize,
    /// Number of numerically changed accepted points.
    pub moved_transitions: usize,
    /// Last adaptive shell radius factor.
    pub ball_radius_factor: f64,
    /// Total time in seconds.
    pub elapsed_seconds: f64,
    /// Optional evaluated-point and transition evidence.
    pub history: Option<HitAndRunHistory>,
}

/// Sample an accepted box region with directional moves and adaptive local shell proposals.
///
/// The mutable predicate receives finite physical rows and returns one Boolean label per row.
/// Bounds are inclusive. Fixed coordinates remain exact. The caller owns and seeds the random number generator.
/// Return samples, actual predicate-work counts, and an ordinary termination status.
/// Initialization tests a preferred point, uniform candidates, then bounded ray scans.
/// Failure to initialize does not establish that the region is empty.
///
/// Free coordinates are mapped to `[0, 1]`. Normalized Gaussian vectors give rotation-invariant directions.
/// A directional move probes both bounded rays, refines sampled state changes by bisection, then samples the resulting interval.
/// The proposed point is checked again, so missed holes cannot enter the returned accepted chain.
/// Ray probes can miss earlier transitions in nonconvex regions. They do not certify a nearest boundary.
/// A shell move uses a fixed-radius sphere surface, not a uniformly drawn interior radius.
/// Acceptance feedback adapts that radius within explicit limits. Burn-in discards initial moves; thinning selects later states.
/// Adaptation and distance-based thinning mean returned rows are not guaranteed independent or uniformly distributed.
/// Predicate membership is assumed deterministic when interpreting feasibility and ray evidence.
pub fn sample_hit_and_run<F>(
    bounds: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
    criterion: &mut F,
    options: &HitAndRunOptions,
) -> Result<HitAndRunResult>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    validate_options(bounds, count, options)?;
    let required_steps = count
        .checked_mul(options.thinning_steps)
        .and_then(|steps| steps.checked_add(options.burn_in_steps))
        .ok_or_else(|| {
            DesignOptError::InvalidInput("hit-and-run chain step count overflowed".into())
        })?;
    if count > 0 && options.max_steps.is_some_and(|cap| required_steps > cap) {
        return Err(DesignOptError::InvalidInput(format!(
            "step limit exceeded: burn-in and thinning need {required_steps} chain steps, more than max_steps={}",
            options.max_steps.unwrap()
        )));
    }
    let metric =
        PreparedDistanceMetric::new(options.thinning_distance_metric.clone(), bounds.dimension())?;
    let started = Instant::now();
    let free: Vec<bool> = (0..bounds.dimension())
        .map(|coordinate| bounds.lower()[coordinate] != bounds.upper()[coordinate])
        .collect();
    let mut context = CriterionContext {
        bounds,
        free,
        criterion,
        budget: options.max_evaluations.unwrap_or(usize::MAX),
        evaluations: 0,
        calls: 0,
        points: options.retain_history.then(Vec::new),
        labels: Vec::new(),
    };
    let initial = if count == 0 {
        InitialOutcome::Empty
    } else {
        initialize(&mut context, rng, options)?
    };
    let mut termination = match initial {
        InitialOutcome::NotFound => HitAndRunTermination::InitializationFailed,
        InitialOutcome::Budget => HitAndRunTermination::EvaluationBudgetExhausted,
        _ => HitAndRunTermination::SampleCountReached,
    };
    let mut returned = Vec::<Array1<f64>>::new();
    let mut current_point = None;
    let mut transitions = 0;
    let mut accepted_transitions = 0;
    let mut moved_transitions = 0;
    let mut radius = options.ball_walk_initial_radius_factor;
    let mut ball_proposals = 0usize;
    let mut ball_accepted = 0usize;
    let mut transition_history = Vec::new();
    if let InitialOutcome::Found(mut current) = initial {
        if context.free.iter().all(|free| !free) {
            returned.resize(count, current.clone());
        } else {
            'groups: for group in 0..=count {
                let burn_in = group == 0;
                let steps = if burn_in {
                    options.burn_in_steps
                } else {
                    options.thinning_steps
                };
                let mut thinning = Vec::new();
                for _ in 0..steps {
                    if context.remaining() == 0 {
                        termination = HitAndRunTermination::EvaluationBudgetExhausted;
                        break 'groups;
                    }
                    let direction = unit_direction(&context.free, rng)?;
                    let shell = rng.random::<f64>() < options.ball_walk_probability;
                    let proposal = if shell {
                        ball_proposals += 1;
                        let displacement = direction.mapv(|value| radius * value);
                        let scale = if options.ball_walk_ensure_in_box {
                            box_ray_limit(&current, &displacement).min(1.0)
                        } else {
                            1.0
                        };
                        let mut proposal = &current + &(displacement * scale);
                        if options.ball_walk_ensure_in_box {
                            clip_unit(&mut proposal, &context.free);
                        }
                        proposal
                    } else {
                        let negative = direction.mapv(|value| -value);
                        let Some(lower) = ray_endpoint(&mut context, &current, &negative, options)?
                        else {
                            termination = HitAndRunTermination::EvaluationBudgetExhausted;
                            break 'groups;
                        };
                        let Some(upper) =
                            ray_endpoint(&mut context, &current, &direction, options)?
                        else {
                            termination = HitAndRunTermination::EvaluationBudgetExhausted;
                            break 'groups;
                        };
                        let first = ray_point(&current, &negative, lower, &context.free);
                        let second = ray_point(&current, &direction, upper, &context.free);
                        let fraction = rng.random::<f64>();
                        &first * (1.0 - fraction) + &second * fraction
                    };
                    let Some(accepted) = context.evaluate_one(&proposal)? else {
                        termination = HitAndRunTermination::EvaluationBudgetExhausted;
                        break 'groups;
                    };
                    let moved = accepted && proposal != current;
                    if accepted {
                        current = proposal;
                        accepted_transitions += 1;
                        if shell {
                            ball_accepted += 1;
                        }
                        if moved {
                            moved_transitions += 1;
                        }
                    }
                    if shell && ball_proposals == options.ball_walk_update_frequency {
                        let acceptance = ball_accepted as f64 / ball_proposals as f64;
                        if acceptance < options.ball_walk_minimum_acceptance_ratio {
                            radius /= options.ball_walk_radius_update_factor;
                        } else if acceptance > options.ball_walk_maximum_acceptance_ratio {
                            radius *= options.ball_walk_radius_update_factor;
                        } else {
                            radius *= acceptance / options.ball_walk_target_acceptance_ratio;
                        }
                        radius = radius.clamp(
                            options.ball_walk_minimum_radius_factor,
                            options.ball_walk_maximum_radius_factor,
                        );
                        ball_proposals = 0;
                        ball_accepted = 0;
                    }
                    if options.retain_history {
                        transition_history.push(HitAndRunTransition {
                            transition: transitions,
                            burn_in,
                            proposal: if shell {
                                HitAndRunProposal::BallWalkShell
                            } else {
                                HitAndRunProposal::Directional
                            },
                            accepted,
                            moved,
                            point: physical_point(bounds, &current)?,
                            ball_radius_factor: radius,
                        });
                    }
                    transitions += 1;
                    if !burn_in {
                        thinning.push(current.clone());
                    }
                }
                if !burn_in {
                    let selected = if options.thinning_criterion == HitAndRunThinning::MaxDistance
                        && !returned.is_empty()
                    {
                        select_thinning(
                            bounds,
                            &returned,
                            &thinning,
                            &metric,
                            options.thinning_normalize_dimensions,
                        )?
                    } else {
                        current.clone()
                    };
                    returned.push(selected);
                }
            }
        }
        current_point = Some(physical_point(bounds, &current)?);
    }
    let mut unit_samples = Array2::zeros((returned.len(), bounds.dimension()));
    for (row, point) in returned.iter().enumerate() {
        unit_samples.row_mut(row).assign(point);
    }
    let samples = bounds.interpolate(unit_samples.view())?;
    let history = if let Some(points) = context.points.take() {
        Some(HitAndRunHistory {
            evaluated_points: Array2::from_shape_vec(
                (context.evaluations, bounds.dimension()),
                points,
            )
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?,
            labels: Array1::from_vec(context.labels),
            transitions: transition_history,
        })
    } else {
        None
    };
    Ok(HitAndRunResult {
        samples,
        current_point,
        termination,
        evaluations: context.evaluations,
        calls: context.calls,
        transitions,
        accepted_transitions,
        moved_transitions,
        ball_radius_factor: radius,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history,
    })
}

/// Validate chain settings and allocation size before random draws or model evaluation.
fn validate_options(bounds: &DesignBox, count: usize, options: &HitAndRunOptions) -> Result<()> {
    if [
        options.initial_random_draws,
        options.initial_line_scans,
        options.initial_line_scan_grid_points,
        options.thinning_steps,
        options.ball_walk_update_frequency,
        options.line_search_iterations,
    ]
    .contains(&0)
        || !options.ball_walk_probability.is_finite()
        || !(0.0..=1.0).contains(&options.ball_walk_probability)
        || [
            options.ball_walk_minimum_acceptance_ratio,
            options.ball_walk_maximum_acceptance_ratio,
            options.ball_walk_target_acceptance_ratio,
        ]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0 || *value > 1.0)
        || options.ball_walk_minimum_acceptance_ratio > options.ball_walk_maximum_acceptance_ratio
        || [
            options.ball_walk_minimum_radius_factor,
            options.ball_walk_initial_radius_factor,
            options.ball_walk_maximum_radius_factor,
        ]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
        || options.ball_walk_minimum_radius_factor > options.ball_walk_initial_radius_factor
        || options.ball_walk_initial_radius_factor > options.ball_walk_maximum_radius_factor
        || !options.ball_walk_radius_update_factor.is_finite()
        || options.ball_walk_radius_update_factor <= 1.0
        || options
            .line_search_tolerance
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        || options.initial_point.as_ref().is_some_and(|point| {
            point.len() != bounds.dimension() || point.iter().any(|value| !value.is_finite())
        })
    {
        return Err(DesignOptError::InvalidInput("hit-and-run counts, start, probabilities, radii, acceptance ratios, or ray controls are invalid".into()));
    }
    if count
        .checked_mul(bounds.dimension())
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "hit-and-run sample matrix exceeds addressable memory".into(),
        ));
    }
    Ok(())
}

/// Predicate work state and optional row-aligned evaluation evidence.
struct CriterionContext<'a, F> {
    bounds: &'a DesignBox,
    free: Vec<bool>,
    criterion: &'a mut F,
    budget: usize,
    evaluations: usize,
    calls: usize,
    points: Option<Vec<f64>>,
    labels: Vec<bool>,
}

impl<F> CriterionContext<'_, F>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    /// Return remaining predicate rows without counting out-of-box proposals as model work.
    fn remaining(&self) -> usize {
        self.budget.saturating_sub(self.evaluations)
    }

    /// Test unit-coordinate rows, mapping only in-box rows to physical predicate inputs.
    /// Return unavailable when the remaining budget cannot admit the complete in-box batch.
    fn evaluate(&mut self, unit: ArrayView2<'_, f64>) -> Result<Option<Array1<bool>>> {
        let inside: Vec<usize> = unit
            .rows()
            .into_iter()
            .enumerate()
            .filter(|(_, row)| {
                row.iter().enumerate().all(|(coordinate, value)| {
                    value.is_finite()
                        && *value >= 0.0
                        && *value <= if self.free[coordinate] { 1.0 } else { 0.0 }
                })
            })
            .map(|(index, _)| index)
            .collect();
        let mut labels = Array1::from_elem(unit.nrows(), false);
        if inside.is_empty() {
            return Ok(Some(labels));
        }
        if inside.len() > self.remaining() {
            return Ok(None);
        }
        let mut accepted_unit = Array2::zeros((inside.len(), self.bounds.dimension()));
        for (row, &index) in inside.iter().enumerate() {
            accepted_unit.row_mut(row).assign(&unit.row(index));
        }
        let physical = self.bounds.interpolate(accepted_unit.view())?;
        let evaluated = (self.criterion)(physical.view())?;
        self.evaluations += inside.len();
        self.calls += 1;
        if evaluated.len() != inside.len() {
            return Err(DesignOptError::Evaluation(
                "region predicate must return one Boolean per input row".into(),
            ));
        }
        for (&row, &label) in inside.iter().zip(evaluated.iter()) {
            labels[row] = label;
        }
        if let Some(points) = &mut self.points {
            points.extend(physical.iter().copied());
            self.labels.extend(evaluated.iter().copied());
        }
        Ok(Some(labels))
    }

    /// Evaluate one unit-coordinate point within the remaining predicate-row budget.
    fn evaluate_one(&mut self, point: &Array1<f64>) -> Result<Option<bool>> {
        Ok(self
            .evaluate(point.view().insert_axis(Axis(0)))?
            .map(|labels| labels[0]))
    }
}

/// Initialization evidence, including an empty success when no samples are requested.
enum InitialOutcome {
    Found(Array1<f64>),
    NotFound,
    Budget,
    Empty,
}

/// Try a preferred point, uniform rows, then random bounded scans without claiming an empty region on failure.
fn initialize<F>(
    context: &mut CriterionContext<'_, F>,
    rng: &mut impl Rng,
    options: &HitAndRunOptions,
) -> Result<InitialOutcome>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    let preferred = if let Some(point) = &options.initial_point {
        if context.bounds.contains(point.view().insert_axis(Axis(0)))?[0] {
            Some(
                context
                    .bounds
                    .unit_coordinates(point.view().insert_axis(Axis(0)))?
                    .row(0)
                    .to_owned(),
            )
        } else {
            None
        }
    } else {
        Some(Array1::from_iter(
            context
                .free
                .iter()
                .map(|free| if *free { 0.5 } else { 0.0 }),
        ))
    };
    if let Some(point) = preferred {
        match context.evaluate_one(&point)? {
            Some(true) => return Ok(InitialOutcome::Found(point)),
            None => return Ok(InitialOutcome::Budget),
            Some(false) => {}
        }
    }
    let draws = options.initial_random_draws.min(context.remaining());
    if draws == 0 {
        return Ok(InitialOutcome::Budget);
    }
    let candidates =
        Array2::from_shape_fn((draws, context.bounds.dimension()), |(_, coordinate)| {
            if context.free[coordinate] {
                rng.random::<f64>()
            } else {
                0.0
            }
        });
    let Some(labels) = context.evaluate(candidates.view())? else {
        return Ok(InitialOutcome::Budget);
    };
    if let Some(index) = labels.iter().position(|label| *label) {
        return Ok(InitialOutcome::Found(candidates.row(index).to_owned()));
    }
    if draws < options.initial_random_draws {
        return Ok(InitialOutcome::Budget);
    }
    if context.free.iter().all(|free| !free) {
        return Ok(InitialOutcome::NotFound);
    }
    for _ in 0..options.initial_line_scans {
        if context.remaining() == 0 {
            return Ok(InitialOutcome::Budget);
        }
        let start = candidates.row(rng.random_range(0..draws)).to_owned();
        let direction = unit_direction(&context.free, rng)?;
        let limit = box_ray_limit(&start, &direction);
        let count = options
            .initial_line_scan_grid_points
            .min(context.remaining());
        let mut points = Array2::zeros((count, context.bounds.dimension()));
        for row in 0..count {
            let fraction = if options.initial_line_scan_grid_points == 1 {
                0.5
            } else {
                row as f64 / (options.initial_line_scan_grid_points - 1) as f64
            };
            points.row_mut(row).assign(&ray_point(
                &start,
                &direction,
                fraction * limit,
                &context.free,
            ));
        }
        let Some(labels) = context.evaluate(points.view())? else {
            return Ok(InitialOutcome::Budget);
        };
        if let Some(index) = labels.iter().position(|label| *label) {
            return Ok(InitialOutcome::Found(points.row(index).to_owned()));
        }
        if count < options.initial_line_scan_grid_points {
            return Ok(InitialOutcome::Budget);
        }
    }
    Ok(InitialOutcome::NotFound)
}

/// Return a sampled accepted ray endpoint, or unavailable when predicate work exhausts its budget.
/// Probes can miss nonconvex crossings. Returned steps do not certify the nearest boundary.
fn ray_endpoint<F>(
    context: &mut CriterionContext<'_, F>,
    origin: &Array1<f64>,
    direction: &Array1<f64>,
    options: &HitAndRunOptions,
) -> Result<Option<f64>>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    let maximum = box_ray_limit(origin, direction);
    if maximum == 0.0 {
        return Ok(Some(0.0));
    }
    let mut low = 0.0;
    let mut high = match options.line_search_first_search {
        RaySearchStrategy::Bracketing => (maximum
            * (-(options.line_search_iterations as f64)).exp2())
        .max(f64::from_bits(1))
        .min(maximum),
        RaySearchStrategy::Linear => maximum / options.line_search_iterations as f64,
        RaySearchStrategy::None => maximum,
    };
    let mut found = false;
    for probe in 0..=options.line_search_iterations {
        let point = ray_point(origin, direction, high, &context.free);
        let Some(accepted) = context.evaluate_one(&point)? else {
            return Ok(None);
        };
        if !accepted {
            found = true;
            break;
        }
        if high >= maximum {
            return Ok(Some(maximum));
        }
        low = high;
        high = match options.line_search_first_search {
            RaySearchStrategy::Bracketing => (2.0 * high).min(maximum),
            RaySearchStrategy::Linear => {
                maximum * ((probe as f64 + 2.0) / options.line_search_iterations as f64).min(1.0)
            }
            RaySearchStrategy::None => maximum,
        };
    }
    if !found {
        return Ok(Some(maximum));
    }
    for _ in 0..options.line_search_iterations {
        if options
            .line_search_tolerance
            .is_some_and(|tolerance| high - low <= tolerance)
        {
            break;
        }
        let middle = low + (high - low) * 0.5;
        if middle == low || middle == high {
            break;
        }
        let point = ray_point(origin, direction, middle, &context.free);
        let Some(accepted) = context.evaluate_one(&point)? else {
            return Ok(None);
        };
        if accepted {
            low = middle;
        } else {
            high = middle;
        }
    }
    Ok(Some(low))
}

/// Calculate the nonnegative box-boundary step along a finite unit-coordinate direction.
fn box_ray_limit(origin: &Array1<f64>, direction: &Array1<f64>) -> f64 {
    let mut limit = f64::INFINITY;
    for (&point, &direction) in origin.iter().zip(direction.iter()) {
        if direction > 0.0 {
            limit = limit.min((1.0 - point) / direction);
        } else if direction < 0.0 {
            limit = limit.min(point / -direction);
        }
    }
    if limit == f64::INFINITY {
        0.0
    } else {
        limit.max(0.0)
    }
}

/// Construct a finite bounded ray point and clip only coordinate rounding at box faces.
fn ray_point(
    origin: &Array1<f64>,
    direction: &Array1<f64>,
    step: f64,
    free: &[bool],
) -> Array1<f64> {
    let mut point = origin + &(direction * step);
    clip_unit(&mut point, free);
    point
}

/// Clip a finite unit-coordinate proposal to free intervals while restoring exact fixed coordinates.
fn clip_unit(point: &mut Array1<f64>, free: &[bool]) {
    for (coordinate, value) in point.iter_mut().enumerate() {
        *value = if free[coordinate] {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
}

/// Draw a rotation-invariant free-coordinate unit direction using normalized Gaussian pairs.
/// Bound retries diagnose a degenerate supplied generator instead of looping forever.
fn unit_direction(free: &[bool], rng: &mut impl Rng) -> Result<Array1<f64>> {
    for _ in 0..32 {
        let mut direction = Array1::zeros(free.len());
        let mut spare = None;
        let mut norm: f64 = 0.0;
        for (coordinate, active) in free.iter().enumerate() {
            if !active {
                continue;
            }
            let value = if let Some(value) = spare.take() {
                value
            } else {
                let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
                let angle = std::f64::consts::TAU * rng.random::<f64>();
                spare = Some(radius * angle.sin());
                radius * angle.cos()
            };
            direction[coordinate] = value;
            norm = norm.hypot(value);
        }
        if norm > 0.0 && norm.is_finite() {
            direction /= norm;
            return Ok(direction);
        }
    }
    Err(DesignOptError::Numerical(
        "supplied random generator did not produce a nonzero finite Gaussian direction".into(),
    ))
}

/// Map one unit-coordinate chain point into an owned finite physical coordinate vector.
fn physical_point(bounds: &DesignBox, unit: &Array1<f64>) -> Result<Array1<f64>> {
    Ok(bounds
        .interpolate(unit.view().insert_axis(Axis(0)))?
        .row(0)
        .to_owned())
}

/// Choose the thinning state with the largest nearest distance to previous returned physical points.
/// Pooled normalization, when requested, is fixed for this entire candidate comparison. Ties keep the first candidate.
fn select_thinning(
    bounds: &DesignBox,
    references: &[Array1<f64>],
    candidates: &[Array1<f64>],
    metric: &PreparedDistanceMetric,
    normalize: bool,
) -> Result<Array1<f64>> {
    let mut unit = Array2::zeros((references.len() + candidates.len(), bounds.dimension()));
    for (row, point) in references.iter().chain(candidates.iter()).enumerate() {
        unit.row_mut(row).assign(point);
    }
    let physical = bounds.interpolate(unit.view())?;
    let points = if normalize {
        let lower = Array1::from_iter((0..bounds.dimension()).map(|column| {
            physical
                .column(column)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        }));
        let upper = Array1::from_iter((0..bounds.dimension()).map(|column| {
            physical
                .column(column)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        }));
        DesignBox::new(lower, upper)?.unit_coordinates(physical.view())?
    } else {
        physical
    };
    let mut selected = 0;
    let mut best = f64::NEG_INFINITY;
    for candidate in 0..candidates.len() {
        let mut nearest = f64::INFINITY;
        for reference in 0..references.len() {
            nearest = nearest.min(metric.distance(
                points.row(references.len() + candidate),
                points.row(reference),
            )?);
        }
        if nearest > best {
            best = nearest;
            selected = candidate;
        }
    }
    Ok(candidates[selected].clone())
}
