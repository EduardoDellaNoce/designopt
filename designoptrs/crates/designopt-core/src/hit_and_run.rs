//! Hybrid hit-and-run and adaptive shell moves produce sampled chains in an accepted region with explicit work evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::region_distances::nearest_distances;
use crate::{
    DesignBox, DesignOptError, DistanceMetricSource, PreparedDistanceMetric, RegionDistanceOptions,
    Result, StatisticalDistance, prepare_distance_metric,
};

/// Initial strategy for detecting a sampled state change along a bounded ray.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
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
#[serde(rename_all = "kebab-case")]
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
    /// Evaluate the complete initial probe ladder of both rays in one predicate call. Defaults to false.
    /// The ladder uses the same probe steps as the sequential initial search. For a deterministic predicate
    /// that labels each row independently, the brackets and the returned samples do not change.
    /// The option makes fewer predicate calls but evaluates more rows: the ladder rows after the first state
    /// change are also evaluated, counted in `evaluations`, and kept in the optional history.
    /// It helps when the fixed cost of one call dominates, for example a host-language callback.
    /// A predicate with a high cost per row can become slower.
    pub line_search_batched_first_search: bool,
    /// Normalize pooled physical reference and thinning points by their bounding box before distance selection.
    pub thinning_normalize_dimensions: bool,
    /// Distance settings of max-distance thinning. Default: supplied Euclidean distance.
    ///
    /// `Supplied` parameters stay authoritative. They are checked once before the chain, so invalid
    /// parameters return an input error before any predicate call.
    /// `Pooled(StandardizedEuclidean)` or `Pooled(Mahalanobis)` estimates the unbiased variance or covariance
    /// at each max-distance selection, from the earlier returned rows and the states of that thinning group
    /// (in this order), after the optional `thinning_normalize_dimensions` mapping. The estimate therefore
    /// changes from one selection to the next. A singular estimate returns an input error at that selection
    /// and stops the chain; a fixed box coordinate, for example, has zero pooled variance.
    /// This equals the DesignOptPy metrics `"seuclidean"` and `"mahalanobis"` without `V` or `VI`.
    pub thinning_distance_metric: DistanceMetricSource,
    /// Retain evaluated model points, their labels, and every transition state.
    pub retain_history: bool,
}

impl Default for HitAndRunOptions {
    /// Return the Python defaults: 100 burn-in steps, 10 thinning steps, no step cap, distance-based thinning,
    /// and 100 initialization draws, ray scans, and points per ray.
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
            line_search_batched_first_search: false,
            thinning_normalize_dimensions: true,
            thinning_distance_metric: DistanceMetricSource::default(),
            retain_history: false,
        }
    }
}

/// Ordinary chain termination. Initialization failure is sampled evidence, not a proof of an empty region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HitAndRunTermination {
    /// Every requested returned row was produced.
    SampleCountReached,
    /// Bounded initialization found no accepted point.
    InitializationFailed,
}

/// Proposal rule used for a recorded chain transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HitAndRunProposal {
    /// Draw a point along a sampled accepted interval through the current state.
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

/// Returned accepted chain rows with counts, timing, and an explicit initialization signal.
#[derive(Debug, Clone, Serialize)]
pub struct HitAndRunResult {
    /// Returned finite physical design rows. This is empty when initialization failed.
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
/// The two rays advance together: each predicate call holds the next probe of each unfinished ray, one or two rows.
/// Each ray keeps its own probing and bisection rule. `calls` counts these shared calls.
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
    if let Some(cap) = options.max_steps
        && count > 0
        && required_steps > cap
    {
        return Err(DesignOptError::InvalidInput(format!(
            "step limit exceeded: burn-in and thinning need {required_steps} chain steps, more than max_steps={cap}"
        )));
    }
    // A supplied metric is checked before any predicate call. A pooled metric has no statistic yet:
    // each max-distance selection estimates it from its own rows.
    let metric = match &options.thinning_distance_metric {
        DistanceMetricSource::Supplied(metric) => ThinningMetric::Supplied(
            PreparedDistanceMetric::new(metric.clone(), bounds.dimension())?,
        ),
        DistanceMetricSource::Pooled(statistic) => ThinningMetric::Pooled(*statistic),
    };
    let started = Instant::now();
    let free: Vec<bool> = (0..bounds.dimension())
        .map(|coordinate| bounds.lower()[coordinate] != bounds.upper()[coordinate])
        .collect();
    let mut context = CriterionContext {
        bounds,
        free,
        criterion,
        evaluations: 0,
        calls: 0,
        points: options.retain_history.then(Vec::new),
        labels: Vec::new(),
        physical: Vec::new(),
    };
    let initial = if count == 0 {
        InitialOutcome::Empty
    } else {
        initialize(&mut context, rng, options)?
    };
    let termination = match initial {
        InitialOutcome::NotFound => HitAndRunTermination::InitializationFailed,
        _ => HitAndRunTermination::SampleCountReached,
    };
    let mut returned = Vec::<Array1<f64>>::new();
    // Physical copies of the returned rows, kept only for distance-based thinning.
    let mut returned_physical = Vec::<Array1<f64>>::new();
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
            for group in 0..=count {
                let burn_in = group == 0;
                let steps = if burn_in {
                    options.burn_in_steps
                } else {
                    options.thinning_steps
                };
                let mut thinning = Vec::new();
                for _ in 0..steps {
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
                        let [lower, upper] = ray_endpoints(
                            &mut context,
                            &current,
                            [&negative, &direction],
                            options,
                        )?;
                        let first = ray_point(&current, &negative, lower, &context.free);
                        let second = ray_point(&current, &direction, upper, &context.free);
                        let fraction = rng.random::<f64>();
                        &first * (1.0 - fraction) + &second * fraction
                    };
                    let accepted = context.evaluate_one(&proposal)?;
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
                            &returned_physical,
                            &thinning,
                            &metric,
                            options.thinning_normalize_dimensions,
                        )?
                    } else {
                        current.clone()
                    };
                    if options.thinning_criterion == HitAndRunThinning::MaxDistance {
                        returned_physical.push(physical_point(bounds, &selected)?);
                    }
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
    evaluations: usize,
    calls: usize,
    points: Option<Vec<f64>>,
    labels: Vec<bool>,
    /// Reused physical rows for the one- and two-point calls of the chain.
    physical: Vec<f64>,
}

impl<F> CriterionContext<'_, F>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    /// Test unit-coordinate rows, mapping only in-box rows to physical predicate inputs.
    /// Out-of-box rows get the label false and are not counted as model work.
    fn evaluate(&mut self, unit: ArrayView2<'_, f64>) -> Result<Array1<bool>> {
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
            return Ok(labels);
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
        Ok(labels)
    }

    /// Evaluate one unit-coordinate point and return its label. An out-of-box point is false without model work.
    fn evaluate_one(&mut self, point: &Array1<f64>) -> Result<bool> {
        let mut label = [false];
        self.evaluate_points(&[point], &mut label)?;
        Ok(label[0])
    }

    /// Evaluate a few unit-coordinate points in one predicate call and write one label per point.
    ///
    /// This is the small-batch form of `evaluate`, with the same labels, counts, and history.
    /// In-box points are mapped into one reused physical buffer, so a probe allocates no matrices.
    /// Out-of-box points get the label false. No call is made when every point is outside the box.
    fn evaluate_points(&mut self, points: &[&Array1<f64>], labels: &mut [bool]) -> Result<()> {
        let dimension = self.bounds.dimension();
        self.physical.clear();
        let mut inside = 0;
        for (point, label) in points.iter().zip(labels.iter_mut()) {
            *label = point.iter().enumerate().all(|(coordinate, value)| {
                value.is_finite()
                    && *value >= 0.0
                    && *value <= if self.free[coordinate] { 1.0 } else { 0.0 }
            });
            if *label {
                inside += 1;
                for (coordinate, value) in point.iter().enumerate() {
                    self.physical
                        .push(self.bounds.interpolate_coordinate(coordinate, *value));
                }
            }
        }
        if inside == 0 {
            return Ok(());
        }
        let physical = ArrayView2::from_shape((inside, dimension), &self.physical)
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
        let evaluated = (self.criterion)(physical)?;
        self.evaluations += inside;
        self.calls += 1;
        if evaluated.len() != inside {
            return Err(DesignOptError::Evaluation(
                "region predicate must return one Boolean per input row".into(),
            ));
        }
        let mut results = evaluated.iter();
        for label in labels.iter_mut().filter(|label| **label) {
            *label = *results.next().expect("one result per in-box point");
        }
        if let Some(points) = &mut self.points {
            points.extend(self.physical.iter().copied());
            self.labels.extend(evaluated.iter().copied());
        }
        Ok(())
    }
}

/// Initialization evidence, including an empty success when no samples are requested.
enum InitialOutcome {
    Found(Array1<f64>),
    NotFound,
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
    if let Some(point) = preferred
        && context.evaluate_one(&point)?
    {
        return Ok(InitialOutcome::Found(point));
    }
    let draws = options.initial_random_draws;
    let candidates =
        Array2::from_shape_fn((draws, context.bounds.dimension()), |(_, coordinate)| {
            if context.free[coordinate] {
                rng.random::<f64>()
            } else {
                0.0
            }
        });
    let labels = context.evaluate(candidates.view())?;
    if let Some(index) = labels.iter().position(|label| *label) {
        return Ok(InitialOutcome::Found(candidates.row(index).to_owned()));
    }
    if context.free.iter().all(|free| !free) {
        return Ok(InitialOutcome::NotFound);
    }
    for _ in 0..options.initial_line_scans {
        let start = candidates.row(rng.random_range(0..draws)).to_owned();
        let direction = unit_direction(&context.free, rng)?;
        let limit = box_ray_limit(&start, &direction);
        let count = options.initial_line_scan_grid_points;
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
        let labels = context.evaluate(points.view())?;
        if let Some(index) = labels.iter().position(|label| *label) {
            return Ok(InitialOutcome::Found(points.row(index).to_owned()));
        }
    }
    Ok(InitialOutcome::NotFound)
}

/// Progress of one bounded ray search: initial probing, binary refinement, or a final accepted step.
#[derive(Clone, Copy)]
enum RayStage {
    InitialSearch,
    Refinement,
    Done(f64),
}

/// Search state of one bounded ray `origin + step * direction` in unit coordinates.
///
/// `low` is the largest step observed with the label true. During initial probing, `high` is the next
/// step to test. During refinement, `high` is the smallest step observed with the label false.
#[derive(Clone, Copy)]
struct RaySearch {
    maximum: f64,
    low: f64,
    high: f64,
    probe: usize,
    refinements: usize,
    stage: RayStage,
}

impl RaySearch {
    /// Start a search at the first probe step of the selected strategy. A zero box step is done at once.
    fn new(origin: &Array1<f64>, direction: &Array1<f64>, options: &HitAndRunOptions) -> Self {
        let maximum = box_ray_limit(origin, direction);
        let high = match options.line_search_first_search {
            RaySearchStrategy::Bracketing => (maximum
                * (-(options.line_search_iterations as f64)).exp2())
            .max(f64::from_bits(1))
            .min(maximum),
            RaySearchStrategy::Linear => maximum / options.line_search_iterations as f64,
            RaySearchStrategy::None => maximum,
        };
        Self {
            maximum,
            low: 0.0,
            high,
            probe: 0,
            refinements: 0,
            stage: if maximum == 0.0 {
                RayStage::Done(0.0)
            } else {
                RayStage::InitialSearch
            },
        }
    }

    /// Return the initial probe step after probe number `probe`, which tested the step `high`.
    /// Bracketing doubles toward the box step, linear probing adds equal steps, and None tests the box step.
    fn next_initial_step(&self, probe: usize, high: f64, options: &HitAndRunOptions) -> f64 {
        match options.line_search_first_search {
            RaySearchStrategy::Bracketing => (2.0 * high).min(self.maximum),
            RaySearchStrategy::Linear => {
                self.maximum
                    * ((probe as f64 + 2.0) / options.line_search_iterations as f64).min(1.0)
            }
            RaySearchStrategy::None => self.maximum,
        }
    }

    /// Return the next step to test, or None when the search is done.
    /// Refinement stops at its iteration cap, at the optional width tolerance, or when no
    /// representable midpoint remains. The accepted step is then `low`.
    fn next_step(&mut self, options: &HitAndRunOptions) -> Option<f64> {
        match self.stage {
            RayStage::InitialSearch => Some(self.high),
            RayStage::Refinement => {
                let middle = self.low + (self.high - self.low) * 0.5;
                if self.refinements == options.line_search_iterations
                    || options
                        .line_search_tolerance
                        .is_some_and(|tolerance| self.high - self.low <= tolerance)
                    || middle == self.low
                    || middle == self.high
                {
                    self.stage = RayStage::Done(self.low);
                    return None;
                }
                Some(middle)
            }
            RayStage::Done(_) => None,
        }
    }

    /// Record the label of the step that `next_step` returned.
    /// During initial probing, false starts refinement. True at the box step, or true after the last of
    /// the `line_search_iterations + 1` probes, accepts the box step. During refinement, the label moves
    /// one end of the bracket to the tested step.
    fn record(&mut self, step: f64, label: bool, options: &HitAndRunOptions) {
        match self.stage {
            RayStage::InitialSearch => {
                if !label {
                    self.stage = RayStage::Refinement;
                } else if self.high >= self.maximum || self.probe == options.line_search_iterations
                {
                    self.stage = RayStage::Done(self.maximum);
                } else {
                    self.low = self.high;
                    self.high = self.next_initial_step(self.probe, self.high, options);
                    self.probe += 1;
                }
            }
            RayStage::Refinement => {
                if label {
                    self.low = step;
                } else {
                    self.high = step;
                }
                self.refinements += 1;
            }
            RayStage::Done(_) => {}
        }
    }

    /// Return every initial probe step that the sequential search can test, in order.
    /// The ladder ends at the box step or after `line_search_iterations + 1` probes.
    /// A finished search has an empty ladder.
    fn initial_ladder(&self, options: &HitAndRunOptions) -> Vec<f64> {
        let mut ladder = Vec::new();
        if !matches!(self.stage, RayStage::InitialSearch) {
            return ladder;
        }
        let mut high = self.high;
        for probe in 0..=options.line_search_iterations {
            ladder.push(high);
            if high >= self.maximum {
                break;
            }
            high = self.next_initial_step(probe, high, options);
        }
        ladder
    }

    /// Apply the labels of a complete initial ladder as if its probes had been tested one by one.
    /// The first false label starts refinement between the previous step and that step.
    /// Later labels are evidence only. Without a false label, the box step is accepted.
    fn record_ladder(&mut self, ladder: &[f64], labels: &[bool]) {
        match labels.iter().position(|label| !label) {
            Some(index) => {
                if index > 0 {
                    self.low = ladder[index - 1];
                }
                self.high = ladder[index];
                self.probe = index;
                self.stage = RayStage::Refinement;
            }
            None => self.stage = RayStage::Done(self.maximum),
        }
    }

    /// Return the accepted step of a finished search.
    fn result(&self) -> f64 {
        match self.stage {
            RayStage::Done(step) => step,
            _ => self.low,
        }
    }
}

/// Search the two opposite rays of a directional move and return their sampled accepted steps.
///
/// Each predicate call holds the next probe of every unfinished ray, so one call has one or two rows.
/// Each ray follows the sequential rule: initial probes until a false label, then bisection.
/// With `line_search_batched_first_search`, the first call holds the complete initial ladders of both rays.
/// Probes can miss nonconvex crossings. Returned steps do not certify the nearest boundary.
fn ray_endpoints<F>(
    context: &mut CriterionContext<'_, F>,
    origin: &Array1<f64>,
    directions: [&Array1<f64>; 2],
    options: &HitAndRunOptions,
) -> Result<[f64; 2]>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> Result<Array1<bool>>,
{
    let mut rays = directions.map(|direction| RaySearch::new(origin, direction, options));
    if options.line_search_batched_first_search {
        let ladders = rays.map(|ray| ray.initial_ladder(options));
        let mut points = Vec::new();
        for (ladder, direction) in ladders.iter().zip(directions) {
            for &step in ladder {
                points.push(ray_point(origin, direction, step, &context.free));
            }
        }
        let mut labels = vec![false; points.len()];
        let references: Vec<&Array1<f64>> = points.iter().collect();
        context.evaluate_points(&references, &mut labels)?;
        let (first_labels, second_labels) = labels.split_at(ladders[0].len());
        for (ray, (ladder, labels)) in rays
            .iter_mut()
            .zip(ladders.iter().zip([first_labels, second_labels]))
        {
            if !ladder.is_empty() {
                ray.record_ladder(ladder, labels);
            }
        }
    }
    let mut points = [Array1::zeros(origin.len()), Array1::zeros(origin.len())];
    loop {
        let steps = [rays[0].next_step(options), rays[1].next_step(options)];
        let mut active = [0usize; 2];
        let mut count = 0;
        for (index, step) in steps.iter().enumerate() {
            if let Some(step) = step {
                ray_point_into(
                    origin,
                    directions[index],
                    *step,
                    &context.free,
                    &mut points[index],
                );
                active[count] = index;
                count += 1;
            }
        }
        if count == 0 {
            break;
        }
        let mut labels = [false; 2];
        let references: Vec<&Array1<f64>> = active[..count]
            .iter()
            .map(|&index| &points[index])
            .collect();
        context.evaluate_points(&references, &mut labels[..count])?;
        for (&index, &label) in active[..count].iter().zip(&labels[..count]) {
            let step = steps[index].expect("active rays have a probe step");
            rays[index].record(step, label, options);
        }
    }
    Ok(rays.map(|ray| ray.result()))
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
    let mut point = Array1::zeros(origin.len());
    ray_point_into(origin, direction, step, free, &mut point);
    point
}

/// Write the bounded ray point `origin + step * direction` into `point`, which has the origin's length.
/// Free coordinates are clipped to `[0, 1]` and fixed coordinates are exact zero, as in `clip_unit`.
fn ray_point_into(
    origin: &Array1<f64>,
    direction: &Array1<f64>,
    step: f64,
    free: &[bool],
    point: &mut Array1<f64>,
) {
    for (coordinate, value) in point.iter_mut().enumerate() {
        *value = if free[coordinate] {
            (origin[coordinate] + direction[coordinate] * step).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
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

/// Distance settings of max-distance thinning after the checks before the chain.
enum ThinningMetric {
    /// Supplied parameters, checked once before the first predicate call and reused at every selection.
    Supplied(PreparedDistanceMetric),
    /// A pooled statistic, estimated at each selection from the rows of that selection.
    Pooled(StatisticalDistance),
}

/// Choose the thinning state with the largest nearest distance to previous returned physical points.
///
/// `references` holds the physical returned rows. `candidates` holds the unit-coordinate thinning states.
/// The pooled rows are the references, then the candidates in physical coordinates. Pooled normalization,
/// when requested, maps them to their common bounding box; it is fixed for this entire candidate comparison.
/// A `Pooled` metric estimates its variance or covariance from these pooled rows, after the normalization,
/// and a singular estimate returns an input error. A `Supplied` metric is reused unchanged.
/// Ties keep the first candidate.
/// The batched nearest-distance routine validates the pooled rows once and reuses one workspace.
/// It returns the same scalar minimum per candidate as one `metric.distance` call per pair, in the same pair order.
fn select_thinning(
    bounds: &DesignBox,
    references: &[Array1<f64>],
    candidates: &[Array1<f64>],
    metric: &ThinningMetric,
    normalize: bool,
) -> Result<Array1<f64>> {
    let mut unit = Array2::zeros((candidates.len(), bounds.dimension()));
    for (row, point) in candidates.iter().enumerate() {
        unit.row_mut(row).assign(point);
    }
    let candidate_physical = bounds.interpolate(unit.view())?;
    let mut physical = Array2::zeros((references.len() + candidates.len(), bounds.dimension()));
    for (row, point) in references.iter().enumerate() {
        physical.row_mut(row).assign(point);
    }
    physical
        .slice_axis_mut(Axis(0), Slice::from(references.len()..))
        .assign(&candidate_physical);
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
    let pooled;
    let metric = match metric {
        ThinningMetric::Supplied(metric) => metric,
        ThinningMetric::Pooled(statistic) => {
            pooled = prepare_distance_metric(
                points.view(),
                &RegionDistanceOptions {
                    metric: DistanceMetricSource::Pooled(*statistic),
                },
            )?;
            &pooled
        }
    };
    let mut pairs = 0;
    let nearest = nearest_distances(
        points.slice_axis(Axis(0), Slice::from(references.len()..)),
        points.slice_axis(Axis(0), Slice::from(..references.len())),
        metric,
        &mut pairs,
    )?;
    let mut selected = 0;
    let mut best = f64::NEG_INFINITY;
    for (candidate, &distance) in nearest.iter().enumerate() {
        if distance > best {
            best = distance;
            selected = candidate;
        }
    }
    Ok(candidates[selected].clone())
}
