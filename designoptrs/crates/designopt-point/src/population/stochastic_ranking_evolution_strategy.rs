//! Stochastic ranking evolution strategy (SRES) and its improved variant (ISRES).
//!
//! Feasible-first selection always prefers feasible designs. Scalar-merit selection
//! combines the objective and constraint terms into one score. Stochastic ranking
//! instead shuffles the population and compares neighbors in successive bubble sort
//! passes. Two feasible neighbors compete on objective. Otherwise a fresh draw
//! chooses objective or violation. The Euclidean norm of the excesses beyond the
//! column tolerances orders violations like their sum of squares. Constraint
//! scaling still matters. Objectives must exist outside the feasible region.
//!
//! The first mu ranked designs produce lambda offspring. Only offspring compete
//! for parenthood in the next generation. Each design carries a Gaussian step size
//! per coordinate. Its initial and maximum value is the box width divided by the
//! square root of the free dimension. A log-normal multiplier combines a shared
//! normal draw with independent coordinate draws. Selection thus adapts both
//! designs and step sizes.
//!
//! SRES averages each step size with that of a random parent before mutation.
//! ISRES smooths step sizes along each lineage. Each parent except the last also
//! gets a differential trial in the direction from the next parent to the first.
//! This can follow a slanted feasible region. An out-of-box coordinate gets fresh
//! Gaussian trials, then falls back to its parent. Fixed coordinates never move.
//! See Runarsson and Yao (2000, doi:10.1109/4235.873238 and 2005,
//! doi:10.1109/TSMCC.2004.841906).
//!
//! The best feasible observation survives independently of parent selection.
//! Neither its rank nor its value certifies a global minimum.
//!
//! # Example
//!
//! ```
//! use designopt_core::DesignBox;
//! use designopt_point::population::*;
//! use ndarray::{ArrayView1, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//! let bounds = DesignBox::new(array![-2.0], array![2.0])?;
//! let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
//! let mut problem = PopulationProblem::new(&mut objective, &bounds);
//! let mut options = StochasticRankingEvolutionStrategyOptions::default();
//! options.population.max_iterations = 3;
//! let result = stochastic_ranking_evolution_strategy(
//!     &mut problem, Some(array![[0.5]].view()), &mut ChaCha8Rng::seed_from_u64(7),
//!     &options, &Default::default(), &mut Default::default(), None,
//! )?;
//! assert!(result.objective_value.unwrap() <= 0.25);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use rand::seq::SliceRandom;

/// Variation rule for stochastic ranking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StochasticRankingVariant {
    /// Improved strategy with differential trials and exponential smoothing.
    #[default]
    Isres,
    /// Original strategy with recombination of parental step sizes.
    Sres,
}

impl StochasticRankingVariant {
    /// All strategies in declaration order.
    pub const ALL: [Self; 2] = [Self::Isres, Self::Sres];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Isres => "isres",
            Self::Sres => "sres",
        }
    }

    /// Parse a strategy name. Return `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["isres", "sres"]) {
            Some("isres") => Some(Self::Isres),
            Some("sres") => Some(Self::Sres),
            _ => None,
        }
    }
}
designopt_core::assert_choice_names!(StochasticRankingVariant);

/// Controls for [stochastic_ranking_evolution_strategy()].
#[derive(Debug, Clone)]
pub struct StochasticRankingEvolutionStrategyOptions {
    /// Shared controls. Defaults to 200 members, 200 generations and no spread tolerance.
    /// The population needs at least three members. Spread tolerances control diagnostics
    /// only. The objective threshold must remain unset.
    pub population: PopulationOptions,
    /// Variation rule. Defaults to [StochasticRankingVariant::Isres].
    pub variant: StochasticRankingVariant,
    /// Number of parents, at least two and below the population size. The default
    /// `None` uses `max(2, population_size / 7)` with integer division.
    /// Only members with finite objective and violation can supply parents.
    pub parent_count: Option<usize>,
    /// Probability of comparing objectives when either neighbor is infeasible.
    /// In [0, 1], default 0.45. Values below one half favor lower violation.
    pub objective_probability: f64,
}

impl Default for StochasticRankingEvolutionStrategyOptions {
    fn default() -> Self {
        Self {
            population: PopulationOptions {
                population_size: 200,
                max_iterations: 200,
                population_tolerance: None,
                ..Default::default()
            },
            variant: StochasticRankingVariant::Isres,
            parent_count: None,
            objective_probability: 0.45,
        }
    }
}

impl StochasticRankingEvolutionStrategyOptions {
    /// Check all options independent of the problem.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid shared controls, an objective threshold,
    /// an unsupported parent count or a probability outside its domain.
    pub fn validate(&self) -> Result<()> {
        validate_population_controls(&self.population, 3)?;
        if self.population.objective_threshold.is_some() {
            return input_error("stochastic ranking requires objective_threshold=None");
        }
        if self
            .parent_count
            .is_some_and(|mu| !(2..self.population.population_size).contains(&mu))
        {
            return input_error("parent_count must be at least 2 and smaller than population_size");
        }
        probability(self.objective_probability, "objective_probability")
    }
}

/// Evidence for one generation, stored in [FeasiblePopulationIteration::details].
#[derive(Debug, Clone)]
pub struct StochasticRankingEvolutionStrategyIteration {
    /// Designs before selection, one member per row.
    pub starting_population: Array2<f64>,
    /// Zero-based rows of `starting_population` in parent rank order.
    pub selected_indices: Vec<usize>,
    /// Adapted scales of each offspring, one column per variable in design units.
    pub step_sizes: Array2<f64>,
    /// Euclidean norm of the tolerance-adjusted constraint excesses of each offspring.
    pub ranking_violation: Array1<f64>,
}

/// Compute the norm without squaring large excesses. An infinite residual rejects its row.
fn norm(
    row: &FeasiblePopulationCandidate,
    tolerances: Option<&ConstraintTolerances>,
) -> Result<f64> {
    let Some(t) = tolerances else { return Ok(0.0) };
    if !row.violation.is_finite() {
        return Ok(f64::INFINITY);
    }
    let value = row
        .residuals
        .inequality
        .iter()
        .zip(&t.inequality)
        .map(|(c, limit)| (c - limit).max(0.0))
        .chain(
            row.residuals
                .equality
                .iter()
                .zip(&t.equality)
                .map(|(h, limit)| (h.abs() - limit).max(0.0)),
        )
        .fold(0.0, f64::hypot);
    if !value.is_finite() {
        return Err(DesignOptError::Numerical(
            "constraint violation norm exceeds the f64 range".into(),
        ));
    }
    Ok(value)
}

/// Choose the incumbent by norm instead of the maximum excess used by the shared evaluator.
fn observe(
    state: &[FeasiblePopulationCandidate],
    tolerances: Option<&ConstraintTolerances>,
    run: &mut PhysicalPopulationRun<'_>,
    previous: Option<FeasiblePopulationCandidate>,
) -> Result<Array1<f64>> {
    let mut best = previous;
    let mut best_norm = match &best {
        Some(row) if row.objective_value.is_some_and(f64::is_finite) => norm(row, tolerances)?,
        _ => f64::INFINITY,
    };
    let mut violations = Array1::zeros(state.len());
    for (i, row) in state.iter().enumerate() {
        let value = norm(row, tolerances)?;
        violations[i] = value;
        if value.is_finite()
            && row.objective_value.is_some_and(f64::is_finite)
            && (value < best_norm
                || (value == best_norm
                    && best
                        .as_ref()
                        .is_some_and(|old| row.objective_value < old.objective_value)))
        {
            best_norm = value;
            best = Some(row.clone());
        }
    }
    run.best_violation = best.or_else(|| state.first().cloned());
    Ok(violations)
}

/// Sort available members by shuffled, stochastic bubble sort.
fn rank(
    state: &[FeasiblePopulationCandidate],
    violations: &Array1<f64>,
    probability: f64,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let mut order: Vec<_> = (0..state.len())
        .filter(|&i| {
            violations[i].is_finite() && state[i].objective_value.is_some_and(f64::is_finite)
        })
        .collect();
    order.shuffle(rng);
    if probability == 1.0 || order.iter().all(|&i| violations[i] == 0.0) {
        order.sort_by(|&a, &b| {
            state[a]
                .objective_value
                .partial_cmp(&state[b].objective_value)
                .expect("only finite objectives compete")
        });
        return order;
    }
    for _ in 0..order.len() {
        let mut swapped = false;
        for j in 1..order.len() {
            let (a, b) = (order[j - 1], order[j]);
            let both_feasible = violations[a] == 0.0 && violations[b] == 0.0;
            let swap = if both_feasible || rng.random::<f64>() < probability {
                state[a].objective_value > state[b].objective_value
            } else {
                violations[a] > violations[b]
            };
            if swap {
                order.swap(j - 1, j);
                swapped = true;
            }
        }
        if !swapped {
            break;
        }
    }
    order
}

/// Replicate parents cyclically and adapt each offspring's step sizes.
fn offspring(
    bounds: &DesignBox,
    state: &[FeasiblePopulationCandidate],
    scales: &Array2<f64>,
    selected: &[usize],
    maximum: &Array1<f64>,
    variant: StochasticRankingVariant,
    rng: &mut impl Rng,
) -> (Array2<f64>, Array2<f64>) {
    let mut children = Array2::zeros(scales.dim());
    let mut sizes = Array2::zeros(scales.dim());
    let free = bounds
        .lower()
        .iter()
        .zip(bounds.upper())
        .filter(|(l, h)| l < h)
        .count() as f64;
    let shared_rate = 1.0 / (2.0 * free).sqrt();
    let local_rate = 1.0 / (2.0 * free.sqrt()).sqrt();
    for i in 0..state.len() {
        let parent = selected[i % selected.len()];
        let differential = variant == StochasticRankingVariant::Isres && i + 1 < selected.len();
        let shared = if differential {
            0.0
        } else {
            shared_rate * standard_normal(rng)
        };
        for j in 0..bounds.dimension() {
            let origin = state[parent].point[j];
            let mut base = scales[[parent, j]];
            if variant == StochasticRankingVariant::Sres {
                let partner = selected[rng.random_range(0..selected.len())];
                base += 0.5 * (scales[[partner, j]] - base);
            }
            let (trial, mut x) = if differential {
                let direction = state[selected[0]].point[j] - state[selected[i + 1]].point[j];
                (base, origin + 0.85 * direction)
            } else {
                let trial =
                    (base * (shared + local_rate * standard_normal(rng)).exp()).min(maximum[j]);
                (trial, origin + trial * standard_normal(rng))
            };
            let interval = bounds.lower()[j]..=bounds.upper()[j];
            for _ in 0..10 {
                if interval.contains(&x) {
                    break;
                }
                x = origin + trial * standard_normal(rng);
            }
            children[[i, j]] = if interval.contains(&x) { x } else { origin };
            // Smoothing affects future generations only. Differential trials keep their scales.
            sizes[[i, j]] = match variant {
                StochasticRankingVariant::Isres => base + 0.2 * (trial - base),
                StochasticRankingVariant::Sres => trial,
            };
        }
    }
    (children, sizes)
}

/// Minimize a scalar objective in a continuous finite box with stochastic ranking.
///
/// The supplied initial designs come first. The sampler fills missing rows.
/// Use feasible-first options without merit terms and evaluate infeasible objectives.
/// Progress receives every complete generation and may request an early stop.
/// The result keeps the best feasible observation. Before feasibility, the smallest
/// Euclidean excess norm wins, with objective as tie breaker. The candidate's
/// `violation` still reports its maximum excess. A fixed box costs one observation.
/// Completing that observation below the caps gives [FeasiblePopulationStop::SamplesExhausted].
///
/// # Errors
///
/// Returns `InvalidInput` for invalid options or initial rows, integer variables,
/// nonfinite widths, custom convergence or velocity callbacks, skipped objectives
/// or scalar merit. Propagates callback errors and reports a norm overflow as `Numerical`.
pub fn stochastic_ranking_evolution_strategy(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &StochasticRankingEvolutionStrategyOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    options.validate()?;
    validate_population(problem.bounds, initial, &options.population, 3)?;
    if !problem.integer_variables.is_empty() {
        return input_error("stochastic ranking requires continuous variables");
    }
    if callbacks.velocity_sampling.is_some() || callbacks.convergence.is_some() {
        return input_error(
            "stochastic ranking supports only initial sampling and progress callbacks",
        );
    }
    if feasibility.constraint_selection != ConstraintSelection::FeasibleFirst
        || feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
        || !merit_term_names(&feasibility.evaluation).is_empty()
    {
        return input_error("stochastic ranking requires all objectives and no scalar merit terms");
    }
    validate_feasibility_options(feasibility, true)?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let fixed = domain.is_fixed(problem.bounds);
    let mut population = options.population.clone();
    let only = fixed.then(|| problem.bounds.lower().clone().insert_axis(Axis(0)));
    if fixed {
        population.population_size = 1;
    }
    let mut run = PhysicalPopulationRun::new(&population, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);
    let (mut state, initial_stop) = initialize_physical(
        problem,
        only.as_ref().map(|x| x.view()).or(initial),
        rng,
        &domain,
        &mut run,
        callbacks,
    )?;
    let initial_state = state.clone();
    if state.is_empty() {
        return Ok(run.finish(
            problem,
            initial_state,
            state,
            initial_stop.expect("denied initialization"),
        ));
    }
    let tolerances = problem.constraints.as_ref().map(|c| c.tolerances.clone());
    let mut violations = observe(&state, tolerances.as_ref(), &mut run, None)?;
    let available = |state: &[FeasiblePopulationCandidate], norms: &Array1<f64>| {
        state
            .iter()
            .zip(norms)
            .any(|(row, norm)| norm.is_finite() && row.objective_value.is_some_and(f64::is_finite))
    };
    let has_constraints = problem.constraints.is_some();
    if fixed {
        let counts = run.ledger.counts();
        let stop = if population.max_evaluations == Some(counts.total())
            || run.ledger.remaining() == Some(0)
        {
            FeasiblePopulationStop::MaxTotalEvaluations
        } else if has_constraints
            && feasibility.max_constraint_evaluations == Some(counts.constraints)
        {
            FeasiblePopulationStop::MaxConstraintEvaluations
        } else if !available(&state, &violations) {
            FeasiblePopulationStop::NoFiniteCandidate
        } else {
            FeasiblePopulationStop::SamplesExhausted
        };
        return Ok(run.finish(problem, initial_state, state, stop));
    }
    if !available(&state, &violations) {
        return Ok(run.finish(
            problem,
            initial_state,
            state,
            FeasiblePopulationStop::NoFiniteCandidate,
        ));
    }
    let n = population.population_size;
    let mu = options.parent_count.unwrap_or((n / 7).max(2));
    let widths = problem.bounds.lengths();
    let free = widths.iter().filter(|&&w| w > 0.0).count();
    let maximum = widths / (free as f64).sqrt();
    let mut scales = Array2::from_shape_fn((n, maximum.len()), |(_, j)| maximum[j]);
    let mut status = FeasiblePopulationStop::MaxIterations;
    for iteration in 1..=population.max_iterations {
        let mut selected = rank(&state, &violations, options.objective_probability, rng);
        selected.truncate(mu);
        let (children, sizes) = offspring(
            problem.bounds,
            &state,
            &scales,
            &selected,
            &maximum,
            options.variant,
            rng,
        );
        let required = run
            .reuse_flags(children.rows())
            .into_iter()
            .filter(|&reused| !reused)
            .count();
        if let Some(stop) = run.reserve_batch(required, has_constraints) {
            status = stop;
            break;
        }
        let previous = run.best_violation.take();
        let next = run.evaluate_rows(problem, &domain, children.view())?;
        violations = observe(&next, tolerances.as_ref(), &mut run, previous)?;
        scales = sizes;
        let details = population.history.algorithm_details.then(|| {
            PopulationDetails::StochasticRankingEvolutionStrategy(Box::new(
                StochasticRankingEvolutionStrategyIteration {
                    starting_population: physical_points(&state, maximum.len()),
                    selected_indices: selected,
                    step_sizes: scales.clone(),
                    ranking_violation: violations.clone(),
                },
            ))
        });
        state = next;
        if run.record(iteration, &state, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        if !available(&state, &violations) {
            status = FeasiblePopulationStop::NoFiniteCandidate;
            break;
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}
