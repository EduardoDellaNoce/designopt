//! Strength Pareto Evolutionary Algorithm 2 (SPEA2) for bounded minimization.
//!
//! The external archive starts empty. Each generation scores the previous archive
//! and the new population together, counting repeated observations separately.
//! Each feasible member dominates every infeasible member. Among feasible members,
//! dominance requires improvement in one objective without worsening another.
//! Among infeasible members, smaller summed raw violation wins.
//!
//! - Strength counts the members a row dominates. Raw fitness sums the strengths
//!   of that row's dominators. Nondominated rows have zero raw fitness.
//! - Density is the reciprocal of two plus the distance to neighbor k. The integer
//!   square root of the combined count gives k. Euclidean distances use raw
//!   objective units, so the objectives should have comparable scales.
//! - Copy the nondominated members. Fill vacancies by increasing raw fitness
//!   plus density. For an overflow, remove the row with the nearest neighbor.
//!   Compare second neighbors to break a tie, then third neighbors, and so on.
//!   Update the lists after each removal to account for the new spacing.
//! - Binary tournaments draw with replacement from this archive alone. Lower
//!   fitness wins. Convex crossover and Gaussian mutation produce offspring.
//!   Projection clips to the box and rounds integer variables.
//!
//! Truncation can discard tradeoffs. Nondominance describes only the returned
//! archive. It cannot certify Pareto optimality or coverage of the full front.
//!
//! Zitzler, Laumanns and Thiele (2001), SPEA2: Improving the Strength Pareto
//! Evolutionary Algorithm, section 3, doi:10.3929/ethz-a-004284029.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array2, ArrayView2};
use rand::Rng;

use super::{
    ConstraintTolerances, FeasibleParetoCandidate, FeasibleParetoResult, FeasiblePopulationStop,
    IntegerDomain, ParetoOutcome, ParetoProblem, ParetoSearchOptions, ParetoViolationTies,
    PhysicalParetoRun, PopulationFeasibilityOptions, PopulationHistoryOptions, PopulationSampling,
    archived_objectives, copy_rng_state, dominates, initial_designs, input_error, nonnegative,
    pareto_tournament, probability, standard_normal, validate_history, validate_initial,
    validate_matrix_size, validate_widths,
};
use crate::{EvaluationCounts, EvaluationLedger};

/// Controls for [`strength_pareto_evolution()`].
#[derive(Clone, Debug)]
pub struct StrengthParetoEvolutionOptions {
    /// Initial population size and offspring per generation, at least two. Default is 100.
    pub population_size: usize,
    /// Mating archive size from one to `population_size`. The default `None` uses that upper limit.
    /// Tradeoff: a smaller archive reduces distance calculations but can lose tradeoffs.
    pub archive_size: Option<usize>,
    /// Maximum completed generations. Zero selects only the initial archive. Default is 100.
    pub max_iterations: usize,
    /// Combined objective and constraint row cap including the final check. Default is unlimited.
    pub max_evaluations: Option<usize>,
    /// Shared work ledger. The default `None` starts a fresh ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Probability in `[0, 1]` of combining parents instead of copying the first. Default is 0.8.
    pub crossover_rate: f64,
    /// Mutation probability per coordinate in `[0, 1]`. Default is 0.2.
    pub mutation_rate: f64,
    /// Finite nonnegative mutation standard deviation relative to the box width. Default is 0.1.
    pub mutation_scale: f64,
    /// Keep all observations used for each fitness calculation. Default is false.
    pub retain_pool: bool,
    /// Retention of generation records. Defaults to [`PopulationHistoryOptions::default`].
    pub history: PopulationHistoryOptions,
}

impl Default for StrengthParetoEvolutionOptions {
    fn default() -> Self {
        Self {
            population_size: 100,
            archive_size: None,
            max_iterations: 100,
            max_evaluations: None,
            evaluation_ledger: None,
            crossover_rate: 0.8,
            mutation_rate: 0.2,
            mutation_scale: 0.1,
            retain_pool: false,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl StrengthParetoEvolutionOptions {
    /// Validate the options before sampling or calling the model.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or an unaddressable distance matrix.
    pub fn validate(&self) -> Result<()> {
        if self.population_size < 2 {
            return input_error("population_size must be at least two");
        }
        let size = self.archive_size.unwrap_or(self.population_size);
        if size == 0 || size > self.population_size {
            return input_error("archive_size must be positive and cannot exceed population_size");
        }
        let rows = self.population_size.checked_add(size).ok_or_else(|| {
            DesignOptError::InvalidInput("combined population size overflowed".into())
        })?;
        validate_matrix_size(rows, rows)?;
        probability(self.crossover_rate, "crossover_rate")?;
        probability(self.mutation_rate, "mutation_rate")?;
        nonnegative(self.mutation_scale, "mutation_scale")?;
        validate_history(&self.history)
    }
}

/// Evidence for one generation. The pool holds the previous mating archive followed by offspring.
///
/// `history.populations` controls the three population records. `history.algorithm_details`
/// controls the fitness, index, violation and nondominance vectors.
#[derive(Clone, Debug, serde::Serialize)]
pub struct StrengthParetoEvolutionIteration {
    /// One-based generation number.
    pub iteration: usize,
    /// Invoked callback rows and batches so far.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
    /// Hausdorff distance between successive fronts, infinite for an empty or resized front.
    pub front_change: f64,
    /// Consecutive generations with zero front change.
    pub stall_iterations: usize,
    /// Evaluated children in generation order.
    pub offspring: Option<Vec<FeasibleParetoCandidate>>,
    /// Mating archive after selection, including any dominated parents.
    pub population: Option<Vec<FeasibleParetoCandidate>>,
    /// Distinct feasible nondominated observations of the mating archive.
    pub archive: Option<Vec<FeasibleParetoCandidate>>,
    /// Complete pool observations when `retain_pool` is true.
    pub pool: Option<Vec<FeasibleParetoCandidate>>,
    /// Number of members dominated by each pool member.
    pub strength: Option<Vec<usize>>,
    /// Sum of dominator strengths for each pool member.
    pub raw_fitness: Option<Vec<usize>>,
    /// Density of each pool member before truncation.
    pub density: Option<Vec<f64>>,
    /// Zero-based pool indices in mating archive order.
    pub selected_indices: Option<Vec<usize>>,
    /// Sum of positive inequality and absolute equality residuals for each survivor.
    pub population_violations: Option<Vec<f64>>,
    /// Feasible nondominated survivors before removing duplicate observations.
    pub nondominated: Option<Vec<bool>>,
}

/// Receive each complete generation. Returning true requests a stop.
pub type StrengthParetoEvolutionProgressCallback<'a> =
    dyn FnMut(&StrengthParetoEvolutionIteration) -> bool + 'a;

/// The final population holds mating parents with their original constraint observations.
/// The reported archive contains only distinct feasible nondominated observations.
pub type StrengthParetoEvolutionResult = FeasibleParetoResult<StrengthParetoEvolutionIteration>;

struct Fitness {
    strength: Vec<usize>,
    raw: Vec<usize>,
    neighbor: Vec<f64>,
    distances: Array2<f64>,
    violations: Vec<f64>,
}

/// Score each observation against the entire combined population.
fn fitness(pool: &[FeasibleParetoCandidate]) -> Result<Fitness> {
    let n = pool.len();
    let mut violations = Vec::with_capacity(n);
    for candidate in pool {
        let residuals = &candidate.residuals;
        let sum = residuals.inequality.iter().map(|x| x.max(0.0)).sum::<f64>()
            + residuals.equality.iter().map(|x| x.abs()).sum::<f64>();
        if !sum.is_finite() {
            return input_error("summed constraint violation exceeds the finite range");
        }
        violations.push(sum);
    }
    let mut distances = Array2::zeros((n, n));
    let mut dominated = vec![Vec::new(); n];
    for i in 0..n {
        let a = archived_objectives(&pool[i]);
        for j in 0..i {
            let b = archived_objectives(&pool[j]);
            let distance = a.iter().zip(b).fold(0.0_f64, |d, (x, y)| d.hypot(x - y));
            if !distance.is_finite() {
                return input_error("objective distances exceed the finite range");
            }
            distances[[i, j]] = distance;
            distances[[j, i]] = distance;
            let (i_wins, j_wins) = match (pool[i].physically_feasible, pool[j].physically_feasible)
            {
                (true, true) => (
                    dominates(a.view(), b.view(), 0.0),
                    dominates(b.view(), a.view(), 0.0),
                ),
                (false, false) => (violations[i] < violations[j], violations[j] < violations[i]),
                (left, right) => (left, right),
            };
            if i_wins {
                dominated[i].push(j);
            } else if j_wins {
                dominated[j].push(i);
            }
        }
    }
    let strength: Vec<_> = dominated.iter().map(Vec::len).collect();
    let mut raw = vec![0; n];
    for (i, rows) in dominated.iter().enumerate() {
        for &j in rows {
            raw[j] += strength[i];
        }
    }
    // The zero self-distance occupies position zero, also for coincident rows.
    let k = n.isqrt();
    let neighbor = distances
        .rows()
        .into_iter()
        .map(|row| {
            let mut gaps = row.to_vec();
            *gaps.select_nth_unstable_by(k, f64::total_cmp).1
        })
        .collect();
    Ok(Fitness {
        strength,
        raw,
        neighbor,
        distances,
        violations,
    })
}

/// Fill by fitness or truncate the nondominated front by neighbor order.
fn select_archive(fitness: &Fitness, size: usize) -> Vec<usize> {
    let mut selected: Vec<_> = (0..fitness.raw.len())
        .filter(|&i| fitness.raw[i] == 0)
        .collect();
    if selected.len() <= size {
        // Density decreases with distance and is at most one half. Separate
        // keys avoid losing a small density in a rounded fitness sum.
        let mut order: Vec<_> = (0..fitness.raw.len()).collect();
        order.sort_by(|&i, &j| {
            fitness.raw[i]
                .cmp(&fitness.raw[j])
                .then_with(|| fitness.neighbor[j].total_cmp(&fitness.neighbor[i]))
        });
        order.truncate(size);
        return order;
    }

    // Removing a neighbor preserves the order of the remaining entries.
    let distances = &fitness.distances;
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); fitness.raw.len()];
    for &i in &selected {
        neighbors[i] = selected.iter().copied().filter(|&j| j != i).collect();
        neighbors[i].sort_unstable_by(|&a, &b| distances[[i, a]].total_cmp(&distances[[i, b]]));
    }
    while selected.len() > size {
        let mut remove = 0;
        for position in 1..selected.len() {
            let (i, j) = (selected[position], selected[remove]);
            let order = neighbors[i]
                .iter()
                .zip(&neighbors[j])
                .map(|(&a, &b)| distances[[i, a]].total_cmp(&distances[[j, b]]))
                .find(|order| !order.is_eq());
            // A complete tie retains the earlier observation.
            if order.is_none_or(|order| order.is_lt()) {
                remove = position;
            }
        }
        let discarded = selected.remove(remove);
        for &i in &selected {
            neighbors[i].retain(|&j| j != discarded);
        }
    }
    selected
}

/// The previous archive starts the pool, so both fronts index the same distance matrix.
fn front_change(previous: &[usize], current: &[usize], distances: &Array2<f64>) -> f64 {
    if previous.is_empty() || previous.len() != current.len() {
        return f64::INFINITY;
    }
    let directed = |a: &[usize], b: &[usize]| {
        a.iter()
            .map(|&i| {
                b.iter()
                    .map(|&j| distances[[i, j]])
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max)
    };
    directed(previous, current).max(directed(current, previous))
}

/// Approximate a feasible front by strength Pareto evolution.
///
/// Supply at most `population_size` initial rows inside the box. Uniform samples
/// fill vacancies. Each model call must return a finite objective vector with
/// at least two columns, even at infeasible designs. Each residual uses its own
/// tolerance. SPEA2 compares summed violations exactly, independently of the
/// rank grouping used by the nondominated sorting methods.
///
/// The loop stops only for a budget or a progress request. Neither establishes
/// convergence. A denied batch preserves the last completed population. The
/// final archive check follows [`ParetoProblem::verify_final_archive`].
///
/// # Errors
///
/// Returns an error for invalid options, bounds, initial rows, integer indices
/// or model outputs. Mutation scales, summed violations and objective distances
/// must fit in finite `f64` values. Callback errors propagate.
pub fn strength_pareto_evolution(
    problem: &mut ParetoProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &StrengthParetoEvolutionOptions,
    mut progress: Option<&mut StrengthParetoEvolutionProgressCallback<'_>>,
) -> Result<StrengthParetoEvolutionResult> {
    let bounds = problem.bounds;
    let n = options.population_size;
    let size = options.archive_size.unwrap_or(n);
    options.validate()?;
    validate_widths(bounds)?;
    validate_initial(bounds, initial, n)?;
    let widths = bounds.lengths();
    if widths
        .iter()
        .any(|w| !(options.mutation_scale * w).is_finite())
    {
        return input_error("mutation_scale times the bound width exceeds the finite range");
    }
    if let Some(constraints) = problem.constraints.as_ref() {
        ConstraintTolerances::new(
            constraints.tolerances.inequality.clone(),
            constraints.tolerances.equality.clone(),
        )?;
    }
    let controls = ParetoSearchOptions {
        evaluation_ledger: options.evaluation_ledger.clone(),
        max_evaluations: options.max_evaluations,
        ..Default::default()
    };
    let feasibility = PopulationFeasibilityOptions::default();
    let domain = IntegerDomain::from_parts(
        bounds,
        &problem.integer_variables,
        feasibility.integer_projection,
    )?;
    let mut run = PhysicalParetoRun::new(&controls, &feasibility);
    let initial_rng_state = copy_rng_state(&*rng);
    let mut batch = initial_designs(bounds, initial, n, PopulationSampling::Uniform, rng)?;
    for mut row in batch.rows_mut() {
        let projected = domain.project(row.view(), bounds)?;
        row.assign(&projected);
    }
    let initial_plan = batch.clone();
    let mut initial_state = Vec::new();
    let mut state: Vec<FeasibleParetoCandidate> = Vec::new();
    let mut front: Vec<usize> = Vec::new();
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut stall = 0;
    let mut status = FeasiblePopulationStop::MaxIterations;
    for iteration in 0..=options.max_iterations {
        if let Some(stop) = run.reserve_batch(n, problem.constraints.is_some()) {
            status = stop;
            break;
        }
        let offspring = run.evaluate_rows(problem, &domain, batch.view())?;
        if iteration == 0 {
            initial_state = offspring.clone();
        }
        let mut pool = state;
        let first_child = pool.len();
        pool.extend(offspring);
        let scores = fitness(&pool)?;
        let selected = select_archive(&scores, size);
        state = selected.iter().map(|&i| pool[i].clone()).collect();

        // Every dominator of a survivor also survives, unless truncation
        // selected only nondominated rows. Raw fitness zero still identifies the front.
        let nondominated: Vec<_> = selected
            .iter()
            .map(|&i| pool[i].physically_feasible && scores.raw[i] == 0)
            .collect();
        let previous = std::mem::take(&mut front);
        for (i, row) in state.iter().enumerate() {
            if nondominated[i]
                && !front
                    .iter()
                    .any(|&j| state[j].point == row.point && state[j].objectives == row.objectives)
            {
                front.push(i);
            }
        }
        completed = iteration;
        if iteration > 0 && (options.history.retain || progress.is_some()) {
            let current: Vec<_> = front.iter().map(|&i| selected[i]).collect();
            let change = front_change(&previous, &current, &scores.distances);
            stall = if change == 0.0 { stall + 1 } else { 0 };
            let populations = options.history.populations;
            let details = options.history.algorithm_details;
            let record = StrengthParetoEvolutionIteration {
                iteration,
                counts: run.counts,
                elapsed_seconds: run.started.elapsed().as_secs_f64(),
                front_change: change,
                stall_iterations: stall,
                offspring: populations.then(|| pool[first_child..].to_vec()),
                population: populations.then(|| state.clone()),
                archive: populations.then(|| front.iter().map(|&i| state[i].clone()).collect()),
                pool: options.retain_pool.then_some(pool),
                strength: details.then_some(scores.strength),
                raw_fitness: details.then(|| scores.raw.clone()),
                density: details.then(|| scores.neighbor.iter().map(|d| 1.0 / (2.0 + d)).collect()),
                selected_indices: details.then(|| selected.clone()),
                population_violations: details
                    .then(|| selected.iter().map(|&i| scores.violations[i]).collect()),
                nondominated: details.then_some(nondominated),
            };
            let stop = progress.as_mut().is_some_and(|callback| callback(&record));
            if options.history.retain {
                crate::results::retain_record(
                    &mut history,
                    record,
                    options.history.stride,
                    options.history.limit,
                    |row| row.iteration,
                );
            }
            if stop {
                status = FeasiblePopulationStop::Stopped;
                break;
            }
        }
        if iteration == options.max_iterations {
            break;
        }
        // Parent tournaments use the pre-truncation scores of archive members only.
        // Lower raw fitness wins, then larger neighbor distance (lower density).
        let raw: Vec<_> = selected.iter().map(|&i| scores.raw[i]).collect();
        let neighbor: Vec<_> = selected.iter().map(|&i| scores.neighbor[i]).collect();
        for mut row in batch.rows_mut() {
            let a = pareto_tournament(&raw, &neighbor, rng);
            let b = pareto_tournament(&raw, &neighbor, rng);
            row.assign(&state[a].point);
            if rng.random::<f64>() < options.crossover_rate {
                for (j, value) in row.iter_mut().enumerate() {
                    let weight = rng.random::<f64>();
                    *value = weight * state[a].point[j] + (1.0 - weight) * state[b].point[j];
                }
            }
            for (j, value) in row.iter_mut().enumerate() {
                if rng.random::<f64>() < options.mutation_rate {
                    *value += standard_normal(rng) * (options.mutation_scale * widths[j]);
                }
            }
            let projected = domain.project(row.view(), bounds)?;
            row.assign(&projected);
        }
    }
    let archive = front.into_iter().map(|i| state[i].clone()).collect();
    let mut result = run.finish(
        problem,
        &domain,
        ParetoOutcome {
            initial_plan,
            initial_state,
            state,
            archive,
            status,
            completed,
            history: history.into(),
            hypervolume: None,
            initial_rng_state,
        },
    )?;
    result.violation_ties = ParetoViolationTies::Exact;
    Ok(result)
}
