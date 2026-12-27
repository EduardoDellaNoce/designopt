//! Remove a design by the hypervolume that its front would lose.
//!
//! The S metric selection evolutionary multiobjective algorithm (SMS-EMOA)
//! adds one child per generation. Uniformly selected parents undergo bounded
//! simulated binary crossover and polynomial mutation. Projection enforces the
//! box and integer coordinates. The largest sum of residual excesses over
//! their tolerances loses first if any design is physically infeasible.
//! Only equal sums tie.
//!
//! Among physically feasible designs, successive removal of nondominated rows
//! defines fronts. Only the last front competes for deletion. Each design
//! covers the box from its objective vector to a worse reference point.
//! Its exclusive contribution measures the part covered by no other member
//! **of that front**. Including earlier fronts would give every dominated
//! design zero contribution.
//!
//! With exact geometry and a fixed reference, deleting the smallest contributor
//! cannot decrease population hypervolume. Deleting the child would recover
//! the previous population. The archive reports nondominance only among
//! physically feasible survivors. It provides no certificate of Pareto optimality.
//!
//! Beume, Naujoks and Emmerich (2007), SMS-EMOA: Multiobjective selection
//! based on dominated hypervolume, section 2.1, doi:10.1016/j.ejor.2006.08.008.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::multiobjective::hypervolume_contributions;

/// Options for [`hypervolume_evolution()`].
#[derive(Clone, Debug)]
pub struct HypervolumeEvolutionOptions {
    /// Shared objective and constraint row ledger. Default: `None` starts a fresh ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Number of survivors, at least two. Default: 100.
    pub population_size: usize,
    /// Maximum number of children. Zero evaluates only the initial population. Default: 1000.
    pub max_iterations: usize,
    /// Total callback row cap including the final archive check. Default: `None` adds no cap.
    pub max_evaluations: Option<usize>,
    /// Fixed selection reference in raw units, one finite entry per objective.
    /// Rows outside its open box contribute zero. Default: `None` protects a copy
    /// of each extreme when a two-objective front has more than two members.
    /// Its coordinate maxima bound the interior rectangles. Otherwise `None`
    /// uses the combined population maxima plus one in each objective.
    pub hypervolume_reference_point: Option<Array1<f64>>,
    /// Positive sample count per comparison. Default: `None` uses exact geometry.
    /// Tradeoff: sampling can reduce cost but miss small contributions,
    /// change the survivors and consume additional random draws.
    pub monte_carlo_samples: Option<usize>,
    /// Crossover probability per child in `[0, 1]`. Default: 0.9.
    pub crossover_rate: f64,
    /// Mutation probability per coordinate in `[0, 1]`.
    /// Default: `None` uses the reciprocal of the dimension.
    pub mutation_rate: Option<f64>,
    /// Finite nonnegative crossover index. Larger values favor offspring
    /// closer to their parents. Default: 15.
    pub crossover_index: f64,
    /// Finite nonnegative mutation index. Larger values favor shorter steps.
    /// Default: 20.
    pub mutation_index: f64,
    /// Retain the initial and final populations. Default: true.
    pub retain_populations: bool,
    /// Retention of generation records. Default: [`PopulationHistoryOptions::default`].
    pub history: PopulationHistoryOptions,
}

impl Default for HypervolumeEvolutionOptions {
    fn default() -> Self {
        Self {
            evaluation_ledger: None,
            population_size: 100,
            max_iterations: 1000,
            max_evaluations: None,
            hypervolume_reference_point: None,
            monte_carlo_samples: None,
            crossover_rate: 0.9,
            mutation_rate: None,
            crossover_index: 15.0,
            mutation_index: 20.0,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl HypervolumeEvolutionOptions {
    /// Validate the options before drawing parents or invoking callbacks.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an option outside its domain. The first
    /// objective evaluation determines the required reference width.
    pub fn validate(&self) -> Result<()> {
        if self.population_size < 2 {
            return input_error("population_size must be at least two");
        }
        if self.monte_carlo_samples == Some(0) {
            return input_error("monte_carlo_samples must be positive");
        }
        if let Some(point) = &self.hypervolume_reference_point
            && (point.len() < 2 || point.iter().any(|x| !x.is_finite()))
        {
            return input_error("hypervolume_reference_point needs at least two finite values");
        }
        probability(self.crossover_rate, "crossover_rate")?;
        if let Some(rate) = self.mutation_rate {
            probability(rate, "mutation_rate")?;
        }
        nonnegative(self.crossover_index, "crossover_index")?;
        nonnegative(self.mutation_index, "mutation_index")?;
        validate_history(&self.history)
    }
}

/// One completed deletion. Indices refer to the parents followed by the child.
#[derive(Clone, Debug, Serialize)]
pub struct HypervolumeEvolutionIteration {
    /// One-based generation number.
    pub iteration: usize,
    /// Cumulative objective and constraint work through this generation.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since initialization.
    pub elapsed_seconds: f64,
    /// Symmetric nearest-neighbor distance in objective space.
    /// Infinity for an empty or resized archive, or unrepresentable distance.
    pub front_change: f64,
    /// Number of successive generations with zero archive movement.
    pub stall_iterations: usize,
    /// Observed child before selection, when `history.populations` is true.
    pub offspring: Option<FeasibleParetoCandidate>,
    /// Survivors in population order, when `history.populations` is true.
    pub population: Option<Vec<FeasibleParetoCandidate>>,
    /// Summed excess over the residual tolerances per survivor, when
    /// `history.populations` is true. This sum ranks infeasible designs.
    pub population_violations: Option<Vec<f64>>,
    /// First feasible front membership per survivor, when `history.populations` is true.
    pub nondominated: Option<Vec<bool>>,
    /// Distinct nondominated observations before the final constraint check,
    /// when `history.populations` is true.
    pub archive: Option<Vec<FeasibleParetoCandidate>>,
    /// Zero-based indices eligible for deletion, when `history.algorithm_details` is true.
    pub candidate_indices: Option<Vec<usize>>,
    /// Exclusive volumes in candidate order. Absent for a single candidate,
    /// a decision by constraint violation or disabled algorithm details.
    pub contributions: Option<Array1<f64>>,
    /// Selection reference, present with the contributions.
    pub reference_point: Option<Array1<f64>>,
    /// Zero-based index of the discarded member. The last row loses an exact tie.
    pub removed_index: usize,
}

/// Return true to stop after the completed generation.
pub type HypervolumeEvolutionProgressCallback<'a> =
    dyn FnMut(&HypervolumeEvolutionIteration) -> bool + 'a;

/// Pareto archive, survivor observations and deletion records of [`hypervolume_evolution()`].
pub type HypervolumeEvolutionResult = FeasibleParetoResult<HypervolumeEvolutionIteration>;

/// Approximate a front by adding one child and removing one member per generation.
///
/// Minimize at least two finite objectives in a finite box. Supply up to
/// `population_size` initial rows. The caller's generator supplies all random
/// draws, including uniform samples for missing initial designs. Exact
/// contributions cost little for two objectives. Their cost grows quickly
/// for four or more. The progress callback sees every completed deletion.
///
/// A limit or callback ends the search without a convergence claim.
/// An unavailable reference margin, volume or summed violation gives
/// [`FeasiblePopulationStop::NumericalError`] and keeps the previous population.
/// The archive follows [`ParetoProblem::verify_final_archive`].
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, initial rows, integer
/// coordinates, tolerances or reference width. Callback errors propagate.
/// Nonfinite objectives or changes of objective width give `Evaluation`.
///
/// # Examples
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_point::population::{hypervolume_evolution, HypervolumeEvolutionOptions, ParetoProblem};
/// use ndarray::{array, ArrayView1};
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let bounds = DesignBox::new(array![0.0], array![1.0])?;
/// let mut costs = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0]]);
/// let mut problem = ParetoProblem::new(&mut costs, &bounds);
/// let options = HypervolumeEvolutionOptions {
///     population_size: 5, max_iterations: 10, ..Default::default()
/// };
/// let result = hypervolume_evolution(
///     &mut problem, Some(array![[0.0], [1.0]].view()),
///     &mut ChaCha8Rng::seed_from_u64(3), &options, None,
/// )?;
/// assert_eq!(result.counts.objective, 15);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn hypervolume_evolution(
    problem: &mut ParetoProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &HypervolumeEvolutionOptions,
    mut progress: Option<&mut HypervolumeEvolutionProgressCallback<'_>>,
) -> Result<HypervolumeEvolutionResult> {
    options.validate()?;
    let bounds = problem.bounds;
    validate_widths(bounds)?;
    validate_initial(bounds, initial, options.population_size)?;
    let feasibility = PopulationFeasibilityOptions::default();
    let domain = IntegerDomain::from_parts(
        bounds,
        &problem.integer_variables,
        feasibility.integer_projection,
    )?;
    if let Some(c) = &problem.constraints {
        ConstraintTolerances::new(
            c.tolerances.inequality.clone(),
            c.tolerances.equality.clone(),
        )?;
    }
    let controls = ParetoSearchOptions {
        evaluation_ledger: options.evaluation_ledger.clone(),
        max_evaluations: options.max_evaluations,
        retain_populations: options.retain_populations,
        front_tolerance: 0.0,
        ..Default::default()
    };
    let mut run = PhysicalParetoRun::new(&controls, &feasibility);
    let initial_rng_state = copy_rng_state(&*rng);
    let mut initial_plan = initial_designs(
        bounds,
        initial,
        options.population_size,
        PopulationSampling::Uniform,
        rng,
    )?;
    for mut row in initial_plan.rows_mut() {
        let projected = domain.project(row.view(), bounds)?;
        row.assign(&projected);
    }

    let constrained = problem.constraints.is_some();
    let mut status = FeasiblePopulationStop::MaxIterations;
    let mut state = if let Some(stop) = run.reserve_batch(options.population_size, constrained) {
        status = stop;
        Vec::new()
    } else {
        run.evaluate_rows(problem, &domain, initial_plan.view())?
    };
    if let (Some(reference), Some(width)) = (&options.hypervolume_reference_point, run.expected)
        && reference.len() != width
    {
        return input_error("hypervolume_reference_point needs one value per objective");
    }
    let initial_state = state.clone();
    let mut archive = survivor_archive(&state, &front_ranks(&state));
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut stall = 0;
    for iteration in 1..=options.max_iterations {
        if state.is_empty() {
            break;
        }
        if let Some(stop) = run.reserve_batch(1, constrained) {
            status = stop;
            break;
        }
        let proposal = child(&state, bounds, options, rng);
        if proposal.iter().any(|x| !x.is_finite()) {
            status = FeasiblePopulationStop::NumericalError;
            break;
        }
        let point = domain.project(proposal.view(), bounds)?;
        let offspring = run.evaluate(problem, &domain, point)?;
        state.push(offspring);
        let mut ranks = front_ranks(&state);
        let mut excesses =
            summed_excesses(&state, problem.constraints.as_ref().map(|c| &c.tolerances));
        let Some(deletion) = select_deletion(&state, &ranks, &excesses, options, rng)? else {
            state.pop();
            status = FeasiblePopulationStop::NumericalError;
            break;
        };
        let snapshots =
            options.history.populations && (options.history.retain || progress.is_some());
        let offspring = snapshots.then(|| state.last().unwrap().clone());
        state.remove(deletion.removed_index);
        ranks.remove(deletion.removed_index);
        excesses.remove(deletion.removed_index);
        // No deleted row dominates a survivor, so all survivor ranks still hold.
        let previous = archive;
        archive = survivor_archive(&state, &ranks);
        completed = iteration;
        if options.history.retain || progress.is_some() {
            let change = front_change(&previous, &archive);
            stall = if change == 0.0 { stall + 1 } else { 0 };
            let details = options.history.algorithm_details;
            let record = HypervolumeEvolutionIteration {
                iteration,
                counts: run.counts,
                elapsed_seconds: run.started.elapsed().as_secs_f64(),
                front_change: change,
                stall_iterations: stall,
                offspring,
                population: snapshots.then(|| state.clone()),
                population_violations: snapshots.then_some(excesses),
                nondominated: snapshots.then(|| ranks.iter().map(|&rank| rank == 0).collect()),
                archive: snapshots.then(|| archive.clone()),
                candidate_indices: details.then_some(deletion.indices),
                contributions: deletion.contributions.filter(|_| details),
                reference_point: deletion.reference.filter(|_| details),
                removed_index: deletion.removed_index,
            };
            let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
            if options.history.retain {
                crate::results::retain_record(
                    &mut history,
                    record,
                    options.history.stride,
                    options.history.limit,
                    |row| row.iteration,
                );
            }
            if stopped {
                status = FeasiblePopulationStop::Stopped;
                break;
            }
        }
    }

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

/// Draw a child from two distinct uniformly chosen parents.
fn child(
    population: &[FeasibleParetoCandidate],
    bounds: &DesignBox,
    options: &HypervolumeEvolutionOptions,
    rng: &mut impl Rng,
) -> Array1<f64> {
    let a = rng.random_range(0..population.len());
    let b = rng.random_range(0..population.len() - 1);
    let mut point = population[a].point.clone();
    let other = &population[b + usize::from(b >= a)].point;
    let (lower, upper) = (bounds.lower(), bounds.upper());
    if rng.random::<f64>() < options.crossover_rate {
        // Choose one side of the midpoint. Truncate the distribution of
        // spread factors at its bound before inverting the distribution.
        let power = options.crossover_index + 1.0;
        for (j, x) in point.iter_mut().enumerate() {
            if *x == other[j] || rng.random::<bool>() {
                continue;
            }
            let left = x.min(other[j]);
            let right = x.max(other[j]);
            let gap = right - left;
            let towards_left = rng.random::<bool>();
            let room = if towards_left {
                left - lower[j]
            } else {
                upper[j] - right
            };
            let inverse_limit = 1.0 / (1.0 + 2.0 * (room / gap));
            let draw = rng.random::<f64>() * (2.0 - inverse_limit.powf(power));
            let spread = if draw <= 1.0 {
                draw
            } else {
                1.0 / (2.0 - draw)
            }
            .powf(power.recip());
            let shift = (spread - 1.0) * 0.5 * gap;
            *x = if towards_left {
                left - shift
            } else {
                right + shift
            };
        }
    }

    let rate = options.mutation_rate.unwrap_or(1.0 / point.len() as f64);
    let power = options.mutation_index + 1.0;
    for (j, x) in point.iter_mut().enumerate() {
        let width = upper[j] - lower[j];
        if width > 0.0 && rng.random::<f64>() < rate {
            // The available fraction of the interval truncates the polynomial tail.
            let (sign, bound) = if rng.random::<bool>() {
                (-1.0, lower[j])
            } else {
                (1.0, upper[j])
            };
            let fraction = (bound - *x).abs() / width;
            let tail = (1.0 - fraction).max(0.0).powf(power);
            let step = 1.0 - (tail + (1.0 - tail) * rng.random::<f64>()).powf(power.recip());
            *x += sign * step * width;
        }
    }
    point
}

/// Rank only the feasible rows. All other rows follow the last feasible front.
fn front_ranks(state: &[FeasibleParetoCandidate]) -> Vec<usize> {
    let values: Vec<_> = state
        .iter()
        .map(|row| row.objectives.as_ref().filter(|_| row.physically_feasible))
        .collect();
    nondominated_ranks(&values, &lexicographic_order(&values), 0.0)
}

/// Retain distinct design and objective pairs on the first feasible front.
fn survivor_archive(
    state: &[FeasibleParetoCandidate],
    ranks: &[usize],
) -> Vec<FeasibleParetoCandidate> {
    let mut archive: Vec<FeasibleParetoCandidate> = Vec::new();
    for (row, &rank) in state.iter().zip(ranks) {
        if rank == 0
            && !archive
                .iter()
                .any(|old| old.point == row.point && old.objectives == row.objectives)
        {
            archive.push(row.clone());
        }
    }
    archive
}

/// Only the child can enter the archive. For equal sizes at most one row changed.
fn front_change(previous: &[FeasibleParetoCandidate], current: &[FeasibleParetoCandidate]) -> f64 {
    if previous.is_empty() || previous.len() != current.len() {
        return f64::INFINITY;
    }
    // Survivors keep their order and the child comes last.
    let Some((removed, _)) = previous
        .iter()
        .zip(current)
        .find(|(old, new)| old.point != new.point || old.objectives != new.objectives)
    else {
        return 0.0;
    };
    let update = ArchiveUpdate {
        removed: vec![archived_objectives(removed).clone()],
        inserted: vec![current.len() - 1],
        added: true,
    };
    archive_change(previous.len(), &update, current, archived_objectives)
}

/// Deletion and the evidence used to choose it.
struct Deletion {
    indices: Vec<usize>,
    contributions: Option<Array1<f64>>,
    reference: Option<Array1<f64>>,
    removed_index: usize,
}

/// Break a tie in favor of the earlier members.
fn without_volume(indices: Vec<usize>) -> Deletion {
    Deletion {
        removed_index: *indices.last().expect("at least one member can leave"),
        indices,
        contributions: None,
        reference: None,
    }
}

/// Sum each positive excess separately, retaining the units of the original residuals.
fn summed_excesses(
    state: &[FeasibleParetoCandidate],
    tolerances: Option<&ConstraintTolerances>,
) -> Vec<f64> {
    let Some(t) = tolerances else {
        return vec![0.0; state.len()];
    };
    state
        .iter()
        .map(|row| {
            let residuals = &row.residuals;
            residuals
                .inequality
                .iter()
                .zip(&t.inequality)
                .map(|(c, t)| (c - t).max(0.0))
                .chain(
                    residuals
                        .equality
                        .iter()
                        .zip(&t.equality)
                        .map(|(h, t)| (h.abs() - t).max(0.0)),
                )
                .sum()
        })
        .collect()
}

/// Return the largest summed excesses, or the smallest exclusive contribution.
/// An unavailable numerical comparison leaves the previous population intact.
fn select_deletion(
    state: &[FeasibleParetoCandidate],
    ranks: &[usize],
    excesses: &[f64],
    options: &HypervolumeEvolutionOptions,
    rng: &mut impl Rng,
) -> Result<Option<Deletion>> {
    let largest = excesses.iter().copied().fold(0.0, f64::max);
    if !largest.is_finite() {
        return Ok(None);
    }
    if largest > 0.0 {
        let indices = (0..state.len())
            .filter(|&i| excesses[i] == largest)
            .collect();
        return Ok(Some(without_volume(indices)));
    }

    let last = *ranks.iter().max().expect("the population includes a child");
    let worst: Vec<_> = (0..state.len()).filter(|&i| ranks[i] == last).collect();
    if worst.len() == 1 {
        return Ok(Some(without_volume(worst)));
    }

    let width = archived_objectives(&state[0]).len();
    let front = Array2::from_shape_fn((worst.len(), width), |(i, j)| {
        archived_objectives(&state[worst[i]])[j]
    });
    let mut eligible: Vec<_> = (0..worst.len()).collect();
    let reference = if let Some(reference) = &options.hypervolume_reference_point {
        reference.clone()
    } else if width == 2 && worst.len() > 2 {
        // Preserve the first copy of each extreme. At the coordinate maxima
        // their boxes have zero area, but interior neighbor gaps stay intact.
        for column in front.columns() {
            let minimum = column.fold(f64::INFINITY, |m, &x| m.min(x));
            let first = column.iter().position(|&x| x == minimum).unwrap();
            eligible.retain(|&i| i != first);
        }
        if eligible.len() == 1 {
            return Ok(Some(without_volume(vec![worst[eligible[0]]])));
        }
        front.fold_axis(Axis(0), f64::NEG_INFINITY, |m, &x| m.max(x))
    } else {
        let mut reference = Array1::zeros(width);
        for j in 0..width {
            let maximum = state
                .iter()
                .map(|row| archived_objectives(row)[j])
                .fold(f64::NEG_INFINITY, f64::max);
            reference[j] = maximum + 1.0;
            if reference[j] <= maximum {
                return Ok(None);
            }
        }
        reference
    };
    let samples = options.monte_carlo_samples;
    let Some(shares) = hypervolume_contributions(
        front.view(),
        reference.view(),
        samples,
        samples.map(|_| rng as &mut dyn RngCore),
    )?
    else {
        return Ok(None);
    };
    if shares.iter().any(|x| !x.is_finite()) {
        return Ok(None);
    }
    let indices: Vec<_> = eligible.iter().map(|&i| worst[i]).collect();
    let contributions = shares.select(Axis(0), &eligible);
    let minimum = contributions.iter().copied().fold(f64::INFINITY, f64::min);
    let loser = contributions.iter().rposition(|&x| x == minimum).unwrap();
    Ok(Some(Deletion {
        removed_index: indices[loser],
        indices,
        contributions: Some(contributions),
        reference: Some(reference),
    }))
}
