//! Evolutionary strategy with Cauchy distribution (ESCH) for a finite box.
//!
//! ESCH searches without derivatives. Supplied designs seed the population.
//! Independent Cauchy draws fill its remaining rows. Each coordinate distribution
//! has its center at the interval midpoint and is truncated to that interval.
//! The Cauchy tails allow draws far from the center. Integer intervals run from
//! the first to the last admissible integer. Draws round to the nearest integer
//! there, with ties to even.
//!
//! Each offspring draws two parents uniformly with replacement. Single-point
//! recombination copies a nonempty prefix from the first and the rest from the
//! second. A cut at the end copies the first parent. Mutation replaces a random
//! free coordinate of a random offspring with a fresh bounded Cauchy draw.
//! Every offspring is eligible. Repeated draws can overwrite a previous mutation.
//! This replacement can introduce values that no parent carries.
//!
//! Elitist selection keeps the best rows from parents and evaluated offspring
//! together. Finite merits rank ahead of rejected observations. Among finite
//! observations, [`ConstraintSelection`] defines the order. Ties keep earlier
//! rows, with parents first. The best observation gives no stationarity or
//! global optimality certificate.
//!
//! See Arnoud, Guvenen and Kleineberg (2022), *Benchmarking Global Optimizers*,
//! Appendix A.3, for the strategy of da Silva Santos and coauthors.
//!
//! # Examples
//!
//! ```
//! use designopt_core::DesignBox;
//! use designopt_point::population::{EschOptions, PopulationProblem, esch};
//! use ndarray::{ArrayView1, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let bounds = DesignBox::new(array![0.], array![4.])?;
//! let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2));
//! let mut problem = PopulationProblem::new(&mut cost, &bounds);
//! problem.integer_variables.push(0);
//! let options = EschOptions {
//!     population_size: 2, mutation_count: Some(20), max_iterations: 1,
//!     ..Default::default()
//! };
//! let result = esch(
//!     &mut problem, Some(array![[0.], [4.]].view()), &mut ChaCha8Rng::seed_from_u64(3),
//!     &options, &Default::default(), &mut Default::default(), None,
//! )?;
//! assert_eq!(result.point, Some(array![2.]));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ConstraintSelection, FeasiblePopulationCandidate, FeasiblePopulationProgressCallback,
    FeasiblePopulationResult, FeasiblePopulationStop, InfeasibleObjectiveEvaluation,
    InfeasibleSpreadPolicy, IntegerDomain, IntegerProjection, InvalidObjectivePolicy,
    PhysicalPopulationRun, PopulationCallbacks, PopulationDetails, PopulationFeasibilityOptions,
    PopulationHistoryOptions, PopulationOptions, PopulationProblem, candidate_order,
    copy_rng_state, input_error, physical_points, positive, rows_left,
    validate_feasibility_options, validate_history, validate_initial, validate_matrix_size,
    validate_widths,
};
use crate::accounting::EvaluationLedger;
use designopt_core::Result;
use ndarray::{Array2, ArrayView2};
use rand::Rng;

/// Controls for [`esch()`].
#[derive(Clone, Debug)]
pub struct EschOptions {
    /// Parents retained per generation. At least two and enough for all supplied rows. Default 40.
    /// Fewer parents cost less to initialize but can lose diversity.
    pub population_size: usize,
    /// Positive offspring count per generation. Default 60.
    /// Fewer offspring cost less to evaluate but explore fewer combinations.
    pub offspring_count: usize,
    /// Replacement draws per generation. Default `None` uses `ceil(offspring_count * d / 10)`
    /// for d free coordinates. Zero limits the search to combinations of initial values.
    pub mutation_count: Option<usize>,
    /// Finite positive scale as a fraction of each admissible interval width. Default 0.1.
    /// A smaller scale concentrates draws near the midpoint.
    pub cauchy_scale: f64,
    /// Maximum generations after initialization. Default 200. Zero evaluates only the parents.
    pub max_iterations: usize,
    /// Combined objective and constraint row limit. Default 100000. Zero admits no observations.
    pub max_evaluations: usize,
    /// Shared ledger. Its spent rows count toward the cap. Default `None` starts a fresh ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// History retention. The default keeps all generations, populations and trial details.
    pub history: PopulationHistoryOptions,
}

impl Default for EschOptions {
    fn default() -> Self {
        Self {
            population_size: 40,
            offspring_count: 60,
            mutation_count: None,
            cauchy_scale: 0.1,
            max_iterations: 200,
            max_evaluations: 100_000,
            evaluation_ledger: None,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl EschOptions {
    /// Check the population, variation and history controls.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if self.population_size < 2 {
            return input_error("population_size must be at least two");
        }
        if self.offspring_count == 0 {
            return input_error("offspring_count must be positive");
        }
        positive(self.cauchy_scale, "cauchy_scale")?;
        validate_history(&self.history)
    }
}

/// Check the domain policies that the ESCH operators require.
pub(crate) fn validate_feasibility(feasibility: &PopulationFeasibilityOptions) -> Result<()> {
    if feasibility.integer_projection != IntegerProjection::TiesToEven {
        return input_error("ESCH requires integer_projection with ties to even");
    }
    if feasibility.infeasible_spread != InfeasibleSpreadPolicy::ContinueSearch {
        return input_error("ESCH has no population spread stop");
    }
    if feasibility.reuse_equal_designs
        || feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
    {
        return input_error("ESCH requires fresh, complete observations");
    }
    Ok(())
}

/// One generation from parent selection through survival.
///
/// All indices are zero-based. Only the m evaluated offspring enter a partial generation.
#[derive(Clone, Debug, serde::Serialize)]
pub struct EschIteration {
    /// Parents before this generation, one design per row, even in a thinned history.
    pub starting_population: Array2<f64>,
    /// Pairs of parent rows in `starting_population`, shape (m, 2).
    pub parent_indices: Array2<usize>,
    /// Number of leading coordinates copied from each first parent.
    pub crossover_points: Vec<usize>,
    /// Designs after crossover and before mutation, shape (m, n_variables).
    pub offspring: Array2<f64>,
    /// Offspring row and coordinate of each replacement, in draw order, shape (k, 2).
    pub mutation_indices: Array2<usize>,
    /// Projected replacement values. The last draw at each pair wins.
    pub mutation_values: Vec<f64>,
    /// Evaluated designs after all replacements, shape (m, n_variables).
    pub mutated: Array2<f64>,
    /// Merit of each row of `mutated`. Positive infinity marks a rejection.
    pub offspring_objectives: Vec<f64>,
    /// Selection excess of each row of `mutated`. Scalar merit selection uses zero.
    pub offspring_constraint_excess: Vec<f64>,
    /// Rows retained in rank order, indexing the starting population followed by `mutated`.
    pub survivor_indices: Vec<usize>,
}

/// Rank finite merits first, then apply the same policy to parents and survivors.
pub(crate) fn selection_order(
    a: &FeasiblePopulationCandidate,
    b: &FeasiblePopulationCandidate,
    selection: ConstraintSelection,
) -> std::cmp::Ordering {
    let finite = |x: &FeasiblePopulationCandidate| x.merit.is_some_and(f64::is_finite);
    finite(b)
        .cmp(&finite(a))
        .then_with(|| candidate_order(a, b, selection))
}

/// Restrict the angle before taking its tangent so no tail mass accumulates at the bounds.
fn bounded_cauchy(rng: &mut impl Rng, lower: f64, upper: f64, scale: f64) -> f64 {
    let limit = 0.5_f64.atan2(scale);
    let angle = (2. * rng.random::<f64>() - 1.) * limit;
    let unit = (0.5 + scale * angle.tan()).clamp(0., 1.);
    (lower + (upper - lower) * unit).clamp(lower, upper)
}

/// Count unreserved callback rows and complete observations under both caps.
fn available(run: &PhysicalPopulationRun<'_>, constrained: bool) -> (usize, usize) {
    let spent = run.ledger.counts();
    let rows = rows_left(run.options.max_evaluations, spent.total())
        .min(run.ledger.remaining().unwrap_or(usize::MAX));
    if constrained {
        let constraints = rows_left(
            run.feasibility.max_constraint_evaluations,
            spent.constraints,
        );
        (rows, (rows / 2).min(constraints))
    } else {
        (rows, rows)
    }
}

/// Minimize a scalar objective with single-point crossover and Cauchy mutation.
///
/// `initial` supplies the first parent rows. `rng` supplies all draws. `feasibility` sets
/// selection, merit terms, the constraint budget and evaluation retention. Every offspring
/// gets a fresh observation, including repeats. A short budget admits only the prefix
/// of complete observations. With none, the first planned point has no value.
/// `progress` receives every selection, including a partial generation. True requests a stop.
///
/// The result keeps the winning observation and its residuals. A fixed domain with
/// unused budget gives `SamplesExhausted` for finite merit. Otherwise a limit, callback
/// or absence of finite initial merits can stop the run. No stop certifies optimality.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, integer domains or initial designs.
/// ESCH requires finite widths and ties-to-even projection. It rejects custom population
/// callbacks, spread stops, skipped objectives and reuse of equal designs.
/// Evaluation and callback errors propagate.
pub fn esch(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &EschOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    options.validate()?;
    validate_feasibility_options(feasibility, true)?;
    validate_feasibility(feasibility)?;
    if callbacks.sampling.is_some()
        || callbacks.velocity_sampling.is_some()
        || callbacks.convergence.is_some()
    {
        return input_error("ESCH supports only the progress callback");
    }
    let bounds = problem.bounds;
    validate_widths(bounds)?;
    validate_initial(bounds, initial, options.population_size)?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let lower = domain.project(bounds.lower().view(), bounds)?;
    let upper = domain.project(bounds.upper().view(), bounds)?;
    let d = bounds.dimension();
    let free: Vec<_> = (0..d).filter(|&j| lower[j] < upper[j]).collect();
    let controls = PopulationOptions {
        population_size: options.population_size,
        max_iterations: options.max_iterations,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        invalid_objective: InvalidObjectivePolicy::PositiveInfinity,
        population_tolerance: None,
        history: options.history.clone(),
        ..Default::default()
    };
    let mut run = PhysicalPopulationRun::new(&controls, feasibility);
    run.initial_rng_state = copy_rng_state(rng);
    let constrained = problem.constraints.is_some();
    let (rows, capacity) = available(&run, constrained);
    let size = if free.is_empty() {
        1
    } else {
        options.population_size.min(capacity.max(1))
    };
    validate_matrix_size(size, d)?;
    let count = options.offspring_count;
    validate_matrix_size(count, d.max(2))?;
    let mutations = options
        .mutation_count
        .unwrap_or_else(|| (count * free.len()).div_ceil(10));
    validate_matrix_size(mutations, 2)?;

    // Keep the first planned row even if the budget denies the first observation.
    let mut planned = Array2::zeros((size, d));
    for (i, mut row) in planned.outer_iter_mut().enumerate() {
        if let Some(supplied) = initial.filter(|p| i < p.nrows()) {
            row.assign(&supplied.row(i));
        } else {
            for j in 0..d {
                row[j] = bounded_cauchy(rng, lower[j], upper[j], options.cauchy_scale);
            }
        }
        let projected = domain.project(row.view(), bounds)?;
        row.assign(&projected);
    }
    run.initial_plan = Some(planned.clone());
    if let Some(stop) = run.reserve_batch(size, constrained) {
        return Ok(run.finish(problem, Vec::new(), Vec::new(), stop));
    }
    let mut state = run.evaluate_rows(problem, &domain, planned.view())?;
    let initial_state = state.clone();
    let selection = feasibility.constraint_selection;
    let compare = |a: &FeasiblePopulationCandidate, b: &FeasiblePopulationCandidate| {
        selection_order(a, b, selection)
    };
    let best = state
        .iter()
        .min_by(|a, b| compare(a, b))
        .expect("nonempty population");
    run.selected_incumbent = Some(best.clone());
    let mut status =
        if capacity == size && (!free.is_empty() || rows == 1 + usize::from(constrained)) {
            run.budget_stop(1, constrained)
                .or(Some(FeasiblePopulationStop::MaxTotalEvaluations))
        } else if !best.merit.is_some_and(f64::is_finite) {
            Some(FeasiblePopulationStop::NoFiniteCandidate)
        } else if free.is_empty() {
            Some(FeasiblePopulationStop::SamplesExhausted)
        } else {
            None
        };
    for iteration in 1..=options.max_iterations {
        if status.is_some() {
            break;
        }
        let admitted = count.min(available(&run, constrained).1);
        if let Some(stop) = run.reserve_batch(admitted, constrained) {
            status = Some(stop);
            break;
        }
        // Draw the same complete plan under every budget. Only the evaluated
        // prefix needs storage, and its mutations keep their original order.
        let mut parents = Array2::zeros((admitted, 2));
        let mut cuts = Vec::with_capacity(admitted);
        let mut offspring = Array2::zeros((admitted, d));
        for i in 0..count {
            let first = rng.random_range(0..size);
            let second = rng.random_range(0..size);
            let cut = rng.random_range(1..=d);
            if i < admitted {
                parents[(i, 0)] = first;
                parents[(i, 1)] = second;
                cuts.push(cut);
                for j in 0..d {
                    offspring[(i, j)] = state[if j < cut { first } else { second }].point[j];
                }
            }
        }
        let mut mutated = offspring.clone();
        let mut indices = Vec::new();
        let mut replacements = Vec::new();
        for _ in 0..mutations {
            let i = rng.random_range(0..count);
            let j = free[rng.random_range(0..free.len())];
            let draw = bounded_cauchy(rng, lower[j], upper[j], options.cauchy_scale);
            if i < admitted {
                let value = if problem.integer_variables.contains(&j) {
                    draw.round_ties_even()
                } else {
                    draw
                };
                mutated[(i, j)] = value;
                indices.extend([i, j]);
                replacements.push(value);
            }
        }
        let children = run.evaluate_rows(problem, &domain, mutated.view())?;
        let mut combined = state;
        combined.extend(children);
        let mut survivors: Vec<_> = (0..combined.len()).collect();
        survivors.sort_by(|&a, &b| compare(&combined[a], &combined[b]));
        survivors.truncate(size);
        state = survivors.iter().map(|&i| combined[i].clone()).collect();
        run.selected_incumbent = Some(state[0].clone());
        let details = options.history.algorithm_details.then(|| {
            let trials = &combined[size..];
            PopulationDetails::Esch(Box::new(EschIteration {
                starting_population: physical_points(&combined[..size], d),
                parent_indices: parents,
                crossover_points: cuts,
                offspring,
                mutation_indices: Array2::from_shape_vec((replacements.len(), 2), indices)
                    .expect("one row and coordinate per mutation"),
                mutation_values: replacements,
                mutated,
                offspring_objectives: trials
                    .iter()
                    .map(|x| x.merit.expect("evaluated merit"))
                    .collect(),
                offspring_constraint_excess: trials
                    .iter()
                    .map(|x| match selection {
                        ConstraintSelection::FeasibleFirst => x.violation,
                        ConstraintSelection::ScalarMerit => 0.,
                    })
                    .collect(),
                survivor_indices: survivors,
            }))
        });
        if run.record(iteration, &state, details, &mut progress) {
            status = Some(FeasiblePopulationStop::Stopped);
        } else if available(&run, constrained).1 == 0 {
            status = run
                .budget_stop(1, constrained)
                .or(Some(FeasiblePopulationStop::MaxTotalEvaluations));
        }
    }
    Ok(run.finish(
        problem,
        initial_state,
        state,
        status.unwrap_or(FeasiblePopulationStop::MaxIterations),
    ))
}
