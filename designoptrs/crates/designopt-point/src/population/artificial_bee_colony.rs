//! Artificial bee colony search for a scalar minimum in a finite box.
//!
//! Each food source represents a design. An employed bee visits each source `i`
//! once per cycle. It draws a distinct partner `k` and a free coordinate `j`
//! uniformly. The neighbor changes that coordinate to
//! `x[i,j] + phi * (x[i,j] - x[k,j])`, with `phi` uniform on `[-1, 1]`.
//! The difference sets the step scale. Projection clips the trial to the box
//! and rounds integer variables. An unchanged trial still costs an evaluation.
//!
//! Onlookers choose sources with replacement after the employed bees finish.
//! They use the same neighbor rule. Each phase draws its trials from one snapshot.
//! Trials compete in draw order, so several onlookers can improve one source.
//! A strict improvement resets the source's failure count. Every other trial adds
//! a failure. When the largest count reaches the limit, one scout replaces that
//! source with a projected uniform draw. The best observation survives separately.
//!
//! Feasible-first selection compares the largest tolerance-adjusted constraint
//! excess, then the objective. Scalar-merit selection compares only the merit.
//! For ranked value `f`, fitness is `1/(1+f)` for nonnegative `f` and `1-f` otherwise.
//! Without positive selection excess, probabilities are proportional to fitness.
//! With positive excess, feasible sources get weight one plus their share of feasible
//! fitness. Infeasible sources get one minus their share of total excess. This adapts
//! the feasibility rule of Karaboga and Akay to the shared population comparison.
//! An unavailable ranked value receives no weight.
//!
//! The search needs no derivatives. Coordinate moves can stall on a narrow feasible
//! region or when sources coincide. A scout can restore diversity. The best value
//! gives no certificate of stationarity or global optimality.
//!
//! Karaboga and Basturk, Journal of Global Optimization 39 (2007), 459-471.
//! Karaboga and Akay, Applied Soft Computing 11 (2011), 3021-3031.
//!
//! # Example
//!
//! ```
//! use designopt_core::DesignBox;
//! use designopt_point::population::*;
//! use ndarray::{array, ArrayView1};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let bounds = DesignBox::new(array![-1.0], array![1.0])?;
//! let mut f = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.25).powi(2));
//! let result = artificial_bee_colony(
//!     &mut PopulationProblem::new(&mut f, &bounds), None,
//!     &mut ChaCha8Rng::seed_from_u64(3), &Default::default(), &Default::default(),
//!     &mut Default::default(), None,
//! )?;
//! assert!(result.objective_value.unwrap() < 1e-5);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use rand::distr::{Distribution, weighted::WeightedIndex};

/// Controls of [artificial_bee_colony()].
#[derive(Clone, Debug)]
pub struct ArtificialBeeColonyOptions {
    /// At least two sources, one employed bee and one onlooker per source.
    /// Defaults to 20 sources, 100 cycles, 100000 callback rows and no spread tolerance.
    /// Other fields use [PopulationOptions] defaults. Spread is diagnostic only.
    pub population: PopulationOptions,
    /// Positive failure count for scout replacement. Default `None` uses the
    /// source count times the number of free coordinates.
    pub limit: Option<usize>,
}

impl Default for ArtificialBeeColonyOptions {
    fn default() -> Self {
        Self {
            population: PopulationOptions {
                population_size: 20,
                max_evaluations: Some(100_000),
                population_tolerance: None,
                ..Default::default()
            },
            limit: None,
        }
    }
}

impl ArtificialBeeColonyOptions {
    /// Check the controls that do not depend on the problem.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid population controls, a zero `limit`,
    /// or an objective threshold. The method has no objective target.
    pub fn validate(&self) -> Result<()> {
        validate_population_controls(&self.population, 2)?;
        if self.limit == Some(0) {
            return input_error("limit must be positive");
        }
        if self.population.objective_threshold.is_some() {
            return input_error("artificial bee colony requires objective_threshold=None");
        }
        Ok(())
    }
}

/// Source choices and replacement decisions of a completed cycle.
///
/// All trial matrices have one row per source and one column per variable.
/// The onlooker rows follow draw order and can refer to the same source.
#[derive(Clone, Debug, Serialize)]
pub struct ArtificialBeeColonyIteration {
    /// Source designs before the employed bees move.
    pub starting_population: Array2<f64>,
    /// Projected neighbors in source order.
    pub employed_trials: Array2<f64>,
    /// Strict improvements in source order.
    pub employed_accepted: Vec<bool>,
    /// Selection probability per source after the employed bees finish.
    pub onlooker_probabilities: Vec<f64>,
    /// Zero-based source index of each onlooker.
    pub onlooker_sources: Vec<usize>,
    /// Projected neighbors in draw order.
    pub onlooker_trials: Array2<f64>,
    /// Strict improvements in draw order.
    pub onlooker_accepted: Vec<bool>,
    /// Index of the source replaced by the scout, or `None` without a replacement.
    pub scout_source: Option<usize>,
    /// Consecutive failures per source after the scout phase.
    pub failures: Vec<usize>,
}

/// Search a bounded domain with employed bees, onlookers and a scout.
///
/// `initial` supplies at most one row per source. The sampler fills missing
/// rows using `rng`. A fixed domain needs just its sole design. Each phase
/// reserves a full batch. A denial preserves the updates of preceding phases.
/// `progress` receives every complete cycle and can request a stop.
/// The returned [FeasiblePopulationResult] keeps the best observation.
/// A completed fixed-domain sweep gives [FeasiblePopulationStop::SamplesExhausted]
/// below the row limits. No stop claims convergence.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, initial rows, integer
/// coordinates, or sampler output. The method rejects convergence and velocity
/// callbacks, early stopping by spread, skipped objectives and design reuse.
/// Model errors propagate. A rejected objective follows the population policy.
pub fn artificial_bee_colony(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ArtificialBeeColonyOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    options.validate()?;
    validate_feasibility_options(feasibility, true)?;
    if feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
        || feasibility.reuse_equal_designs
    {
        return input_error(
            "artificial bee colony evaluates every visit without skipping or reuse",
        );
    }
    if feasibility.infeasible_spread != InfeasibleSpreadPolicy::ContinueSearch {
        return input_error("artificial bee colony has no population spread stop");
    }
    if callbacks.convergence.is_some() || callbacks.velocity_sampling.is_some() {
        return input_error("artificial bee colony supports only the initial sampling callback");
    }
    let bounds = problem.bounds;
    validate_population(bounds, initial, &options.population, 2)?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let lower = domain.project(bounds.lower().view(), bounds)?;
    let upper = domain.project(bounds.upper().view(), bounds)?;
    let free: Vec<_> = (0..bounds.dimension())
        .filter(|&j| lower[j] < upper[j])
        .collect();
    let size = options.population.population_size;
    let limit = options.limit.unwrap_or(size * free.len());
    let mut population = options.population.clone();
    let initial = if free.is_empty() {
        population.population_size = 1;
        Some(lower.view().insert_axis(Axis(0)))
    } else {
        initial
    };
    let mut run = PhysicalPopulationRun::new(&population, feasibility);
    run.initial_rng_state = copy_rng_state(rng);
    let (mut state, initial_stop) =
        initialize_physical(problem, initial, rng, &domain, &mut run, callbacks)?;
    if state.is_empty() {
        return Ok(run.finish(problem, vec![], state, initial_stop.expect("denied batch")));
    }
    for source in &state {
        remember(&mut run, source);
    }
    let initial_state = state.clone();
    let constrained = problem.constraints.is_some();
    if let Some(stop) = completed_stop(&run, &state, constrained) {
        return Ok(run.finish(problem, initial_state, state, stop));
    }
    if free.is_empty() {
        return Ok(run.finish(
            problem,
            initial_state,
            state,
            FeasiblePopulationStop::SamplesExhausted,
        ));
    }

    let mut status = FeasiblePopulationStop::MaxIterations;
    let employed: Vec<usize> = (0..size).collect();
    let mut failures = vec![0usize; size];
    for iteration in 1..=population.max_iterations {
        let starting = physical_points(&state, bounds.dimension());

        // Employed bees visit each source once.
        let employed_trials = neighbors(&starting, &employed, &free, bounds, &domain, rng)?;
        if let Some(stop) = run.reserve_batch(size, constrained) {
            status = stop;
            break;
        }
        let employed_accepted = visit(
            &mut run,
            problem,
            &domain,
            &mut state,
            &mut failures,
            &employed,
            &employed_trials,
        )?;

        // Onlookers draw independently from the updated sources.
        let probabilities = onlooker_probabilities(&state, feasibility.constraint_selection);
        let distribution = WeightedIndex::new(&probabilities)
            .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
        let onlookers: Vec<_> = (0..size).map(|_| distribution.sample(rng)).collect();
        let onlooker_trials = neighbors(
            &physical_points(&state, bounds.dimension()),
            &onlookers,
            &free,
            bounds,
            &domain,
            rng,
        )?;
        if let Some(stop) = run.reserve_batch(size, constrained) {
            status = stop;
            break;
        }
        let onlooker_accepted = visit(
            &mut run,
            problem,
            &domain,
            &mut state,
            &mut failures,
            &onlookers,
            &onlooker_trials,
        )?;

        // One scout replaces the first source with the largest eligible count.
        let stalled = (1..size).fold(0, |best, i| {
            if failures[i] > failures[best] {
                i
            } else {
                best
            }
        });
        let scout_source = (failures[stalled] >= limit).then_some(stalled);
        if let Some(index) = scout_source {
            let draw = sample_box(bounds, 1, rng)?;
            let point = domain.project(draw.row(0), bounds)?;
            if let Some(stop) = run.reserve_batch(1, constrained) {
                status = stop;
                break;
            }
            state[index] = run.evaluate(problem, &domain, point)?;
            remember(&mut run, &state[index]);
            failures[index] = 0;
        }

        let details = population.history.algorithm_details.then(|| {
            PopulationDetails::ArtificialBeeColony(Box::new(ArtificialBeeColonyIteration {
                starting_population: starting,
                employed_trials,
                employed_accepted,
                onlooker_probabilities: probabilities,
                onlooker_sources: onlookers,
                onlooker_trials,
                onlooker_accepted,
                scout_source,
                failures: failures.clone(),
            }))
        });
        if run.record(iteration, &state, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        if let Some(stop) = completed_stop(&run, &state, constrained) {
            status = stop;
            break;
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}

/// Give exact cap exhaustion precedence over completion and unavailable fitness.
fn completed_stop(
    run: &PhysicalPopulationRun<'_>,
    state: &[FeasiblePopulationCandidate],
    constrained: bool,
) -> Option<FeasiblePopulationStop> {
    let counts = run.ledger.counts();
    if run.ledger.exhausted()
        || run.ledger.remaining() == Some(0)
        || run
            .options
            .max_evaluations
            .is_some_and(|cap| counts.total() >= cap)
    {
        return Some(FeasiblePopulationStop::MaxTotalEvaluations);
    }
    if constrained
        && run
            .feasibility
            .max_constraint_evaluations
            .is_some_and(|cap| counts.constraints >= cap)
    {
        return Some(FeasiblePopulationStop::MaxConstraintEvaluations);
    }
    let selection = run.feasibility.constraint_selection;
    (!state
        .iter()
        .any(|row| finite_value(row, selection).is_some()))
    .then_some(FeasiblePopulationStop::NoFiniteCandidate)
}

/// Clip before projection because extrapolation can exceed the finite box by a full width.
fn neighbors(
    population: &Array2<f64>,
    sources: &[usize],
    free: &[usize],
    bounds: &DesignBox,
    domain: &IntegerDomain,
    rng: &mut impl Rng,
) -> Result<Array2<f64>> {
    let mut trials = population.select(Axis(0), sources);
    for (mut trial, &i) in trials.rows_mut().into_iter().zip(sources) {
        let k = draw_index_excluding(population.nrows(), Some(i), rng);
        let j = free[rng.random_range(0..free.len())];
        let phi = rng.random_range(-1.0..1.0);
        trial[j] = (trial[j] + phi * (trial[j] - population[(k, j)]))
            .clamp(bounds.lower()[j], bounds.upper()[j]);
        let projected = domain.project(trial.view(), bounds)?;
        trial.assign(&projected);
    }
    Ok(trials)
}

/// An explicitly rejecting residual or an unavailable merit supplies no selection weight.
fn finite_value(row: &FeasiblePopulationCandidate, selection: ConstraintSelection) -> Option<f64> {
    ranked_value(row, selection).filter(|f| f.is_finite() && row.violation.is_finite())
}

/// A rejected objective with a smaller violation cannot replace a finite observation.
fn improves(
    candidate: &FeasiblePopulationCandidate,
    previous: &FeasiblePopulationCandidate,
    selection: ConstraintSelection,
) -> bool {
    finite_value(candidate, selection).is_some()
        && (finite_value(previous, selection).is_none()
            || candidate_better(candidate, previous, selection))
}

/// Carry the exact winning observation independently of scout replacement.
fn remember(run: &mut PhysicalPopulationRun<'_>, source: &FeasiblePopulationCandidate) {
    if run
        .selected_incumbent
        .as_ref()
        .is_none_or(|old| improves(source, old, run.feasibility.constraint_selection))
    {
        run.selected_incumbent = Some(source.clone());
    }
}

/// Compete in draw order so every trial contributes to its source's failure count.
fn visit(
    run: &mut PhysicalPopulationRun<'_>,
    problem: &mut PopulationProblem<'_, '_>,
    domain: &IntegerDomain,
    state: &mut [FeasiblePopulationCandidate],
    failures: &mut [usize],
    sources: &[usize],
    trials: &Array2<f64>,
) -> Result<Vec<bool>> {
    let observed = run.evaluate_rows(problem, domain, trials.view())?;
    let mut accepted = Vec::with_capacity(sources.len());
    for (&source, trial) in sources.iter().zip(observed) {
        let better = improves(&trial, &state[source], run.feasibility.constraint_selection);
        if better {
            remember(run, &trial);
            state[source] = trial;
            failures[source] = 0;
        } else {
            failures[source] += 1;
        }
        accepted.push(better);
    }
    Ok(accepted)
}

/// Normalize fitness and violation separately to keep the sums inside the finite range.
fn onlooker_probabilities(
    state: &[FeasiblePopulationCandidate],
    selection: ConstraintSelection,
) -> Vec<f64> {
    let mut fitness = vec![0.0; state.len()];
    let mut excess = vec![0.0; state.len()];
    for (i, source) in state.iter().enumerate() {
        let Some(f) = finite_value(source, selection) else {
            continue;
        };
        if selection == ConstraintSelection::FeasibleFirst && source.violation > 0.0 {
            excess[i] = source.violation;
        } else {
            fitness[i] = if f < 0.0 { 1.0 - f } else { 1.0 / (1.0 + f) };
        }
    }
    normalize(&mut fitness);
    if normalize(&mut excess) {
        for (i, source) in state.iter().enumerate() {
            if finite_value(source, selection).is_some() {
                fitness[i] = if source.violation == 0.0 {
                    1.0 + fitness[i]
                } else {
                    1.0 - excess[i]
                };
            }
        }
        if !normalize(&mut fitness) {
            // A sole finite infeasible source accounts for all excess and gets every draw.
            return excess;
        }
    }
    fitness
}

/// Convert positive weights to shares and leave an empty group at zero.
fn normalize(weights: &mut [f64]) -> bool {
    let scale = weights.iter().copied().fold(0.0, f64::max);
    if scale == 0.0 {
        return false;
    }
    for weight in weights.iter_mut() {
        *weight /= scale;
    }
    let sum = weights.iter().sum::<f64>();
    for weight in weights {
        *weight /= sum;
    }
    true
}
