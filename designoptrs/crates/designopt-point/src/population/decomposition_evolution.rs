//! Multiobjective evolutionary algorithm based on decomposition (MOEA/D).
//!
//! A weight vector defines a scalar minimization problem and a population slot.
//! Nearby weights often favor similar designs. Each slot mates locally among
//! its nearest weights or globally to explore other regions. Polynomial mutation
//! favors small steps. A uniform draw repairs each coordinate outside the box.
//! Projection then enforces the integer restrictions.
//!
//! The ideal point tracks the smallest physically feasible observation of each
//! objective. Each physically feasible child updates this point before selection.
//! Each neighbor scores both designs with its own weights and the updated ideal.
//! Scores use raw objective units, so the objectives need comparable scales.
//! Physical feasibility takes priority. Between physically infeasible designs,
//! the smaller sum of residual excesses over their tolerances wins.
//!
//! Only neighbors can change, even after global mating. Limiting replacements
//! preserves diversity. Later slots use earlier replacements immediately.
//! A separate archive considers every physically feasible observation, including
//! rejected children. Nondominance holds within the archive. The search cannot
//! certify Pareto optimality or coverage of the full front.
//!
//! Zhang and Li (2007), sections II and III. Li and Zhang (2009), section III-A.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashSet, VecDeque};

use designopt_core::{DesignBox, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{Rng, distr::Open01, seq::SliceRandom};
use serde::{Deserialize, Serialize};

use super::{
    ArchiveUpdate, ConstraintTolerances, FeasibleParetoCandidate, FeasibleParetoResult,
    FeasiblePopulationStop, IntegerDomain, ParetoOutcome, ParetoProblem, ParetoSearchOptions,
    ParetoViolationTies, PhysicalParetoRun, PopulationFeasibilityOptions, PopulationHistoryOptions,
    PopulationSampling, archive_change, archived_objectives, cap_archive, copy_rng_state,
    dominates, draw_index_excluding, initial_designs, input_error, owned_design_key, positive,
    probability, validate_history, validate_initial, validate_matrix_size, validate_widths,
};
use crate::multiobjective::reference_directions;
use crate::{EvaluationCounts, EvaluationLedger};

/// Scalar objective minimized in each neighborhood.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecompositionScalarization {
    /// Largest weighted deviation from the ideal point. Zero weights omit objectives.
    #[default]
    Tchebycheff,
    /// Sum of weighted objectives. Zero weights omit objectives. This can miss nonconvex regions.
    WeightedSum,
    /// Distance along the weight ray from the ideal point plus a penalty for perpendicular distance.
    PenaltyBoundaryIntersection,
}

impl DecompositionScalarization {
    /// Supported scalarizations in declaration order.
    pub const ALL: [Self; 3] = [
        Self::Tchebycheff,
        Self::WeightedSum,
        Self::PenaltyBoundaryIntersection,
    ];

    /// Return the canonical option value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tchebycheff => "tchebycheff",
            Self::WeightedSum => "weighted-sum",
            Self::PenaltyBoundaryIntersection => "penalty-boundary-intersection",
        }
    }

    /// Match a name under [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|x| designopt_core::choice_names::choice_name_matches(name, x.as_str()))
    }
}
designopt_core::assert_choice_names!(DecompositionScalarization);

/// Construction of a child before mutation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecompositionVariation {
    /// Mix two distinct parents with one uniform fraction for all coordinates.
    #[default]
    Crossover,
    /// Add the scaled difference of two other designs to the current design.
    Differential,
}

impl DecompositionVariation {
    /// Supported variations in declaration order.
    pub const ALL: [Self; 2] = [Self::Crossover, Self::Differential];

    /// Return the canonical option value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Crossover => "crossover",
            Self::Differential => "differential",
        }
    }

    /// Match a name under [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|x| designopt_core::choice_names::choice_name_matches(name, x.as_str()))
    }
}
designopt_core::assert_choice_names!(DecompositionVariation);

/// Controls for [`decomposition_evolution()`].
#[derive(Clone, Debug)]
pub struct DecompositionEvolutionOptions {
    /// At least two slots, or three for differential variation.
    /// The default `None` uses the number of supplied weights, or 100 without weights.
    pub population_size: Option<usize>,
    /// One finite nonnegative nonzero row per slot and one column per objective.
    /// Rows must differ after normalization to unit sum. The default `None` uses the
    /// largest Das-Dennis lattice that fits, then uniform simplex draws for remaining slots.
    pub weights: Option<Array2<f64>>,
    /// Nearest slots including the current slot, with earlier slots first in distance ties.
    /// The same minimum as for `population_size` applies. The default `None` uses up to 20 slots.
    pub neighborhood_size: Option<usize>,
    /// Probability in `[0, 1]` of local mating. Default is 0.9.
    pub neighborhood_probability: f64,
    /// Maximum replacements per child, from one to the neighborhood size. Default is two.
    /// The child replaces a random subset when it improves more slots.
    pub max_replacements: usize,
    /// Score for physically feasible neighbors. Default is Tchebycheff.
    pub scalarization: DecompositionScalarization,
    /// Positive finite multiplier for penalty boundary intersection only.
    /// The default `None` uses 5 for this score.
    pub boundary_penalty: Option<f64>,
    /// Parent combination rule. Default is crossover.
    pub variation: DecompositionVariation,
    /// Parent difference multiplier in `(0, 2]` for differential variation only.
    /// The default `None` uses 0.5 for this variation.
    pub differential_weight: Option<f64>,
    /// Mutation probability per coordinate in `[0, 1]`. The default `None` uses the reciprocal dimension.
    pub mutation_rate: Option<f64>,
    /// Positive finite polynomial index. Larger values favor smaller steps. Default is 20.
    pub mutation_index: f64,
    /// Generation limit. Zero evaluates only the initial population. Default is 100.
    pub max_iterations: usize,
    /// Objective and constraint row cap including the final archive check. Default is unlimited.
    pub max_evaluations: Option<usize>,
    /// Shared row budget and callback counts. The default `None` starts a fresh ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Positive archive limit. The default `None` keeps all distinct nondominated observations.
    /// A cap saves memory but can lose tradeoffs with smaller crowding distances.
    pub archive_size_limit: Option<usize>,
    /// Generation records. Defaults to [`PopulationHistoryOptions::default`].
    pub history: PopulationHistoryOptions,
}

impl Default for DecompositionEvolutionOptions {
    fn default() -> Self {
        Self {
            population_size: None,
            weights: None,
            neighborhood_size: None,
            neighborhood_probability: 0.9,
            max_replacements: 2,
            scalarization: DecompositionScalarization::default(),
            boundary_penalty: None,
            variation: DecompositionVariation::default(),
            differential_weight: None,
            mutation_rate: None,
            mutation_index: 20.0,
            max_iterations: 100,
            max_evaluations: None,
            evaluation_ledger: None,
            archive_size_limit: None,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl DecompositionEvolutionOptions {
    fn size(&self) -> usize {
        self.population_size
            .unwrap_or_else(|| self.weights.as_ref().map_or(100, Array2::nrows))
    }

    fn neighbors(&self) -> usize {
        self.neighborhood_size
            .unwrap_or_else(|| self.size().min(20))
    }

    /// Check all controls independent of the objective width.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls, incompatible sizes or indistinguishable weights.
    pub fn validate(&self) -> Result<()> {
        self.validated_weights().map(drop)
    }

    fn validated_weights(&self) -> Result<Option<Array2<f64>>> {
        let minimum = if self.variation == DecompositionVariation::Differential {
            3
        } else {
            2
        };
        if self.size() < minimum {
            return input_error("population_size or weights provide too few slots for variation");
        }
        if !(minimum..=self.size()).contains(&self.neighbors()) {
            return input_error("neighborhood_size must fit the variation and population_size");
        }
        if !(1..=self.neighbors()).contains(&self.max_replacements) {
            return input_error("max_replacements must be positive and at most neighborhood_size");
        }
        validate_matrix_size(self.size(), self.neighbors())?;
        probability(self.neighborhood_probability, "neighborhood_probability")?;
        if let Some(rate) = self.mutation_rate {
            probability(rate, "mutation_rate")?;
        }
        positive(self.mutation_index, "mutation_index")?;
        if let Some(weight) = self.differential_weight
            && (self.variation != DecompositionVariation::Differential
                || !(weight > 0.0 && weight <= 2.0))
        {
            return input_error(
                "differential_weight requires differential variation and a value in (0, 2]",
            );
        }
        if let Some(penalty) = self.boundary_penalty {
            if self.scalarization != DecompositionScalarization::PenaltyBoundaryIntersection {
                return input_error("boundary_penalty requires penalty-boundary-intersection");
            }
            positive(penalty, "boundary_penalty")?;
        }
        if self.archive_size_limit == Some(0) {
            return input_error("archive_size_limit must be positive");
        }
        validate_history(&self.history)?;
        let Some(weights) = &self.weights else {
            return Ok(None);
        };
        if weights.nrows() != self.size() || weights.ncols() < 2 {
            return input_error("weights must have population_size rows and at least two columns");
        }
        let mut normalized = weights.clone();
        let mut seen = HashSet::new();
        for (mut row, original) in normalized.rows_mut().into_iter().zip(weights.rows()) {
            // Scaling first keeps the row sum finite even for very large weights.
            let scale = row.iter().copied().fold(0.0_f64, f64::max);
            if scale == 0.0 || row.iter().any(|&x| !x.is_finite() || x < 0.0) {
                return input_error("weights must have finite nonnegative nonzero rows");
            }
            row /= scale;
            row /= row.sum();
            if row.iter().zip(original).any(|(&w, &x)| w == 0.0 && x > 0.0) {
                return input_error("a positive entry of weights underflows after normalization");
            }
            if !seen.insert(owned_design_key(row.view())) {
                return input_error("weights must differ after normalization");
            }
        }
        Ok(Some(normalized))
    }
}

/// One full generation. Population snapshots follow `history.populations`.
/// The weights, ideal point, indices, violations and flags follow `history.algorithm_details`.
#[derive(Clone, Debug, Serialize)]
pub struct DecompositionEvolutionIteration {
    /// One-based generation number.
    pub iteration: usize,
    /// Cumulative callback work and number of initialized weight vectors.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since initialization.
    pub elapsed_seconds: f64,
    /// Hausdorff distance in objective units. Infinity indicates an empty or resized front or overflow.
    pub front_change: f64,
    /// Consecutive generations with zero front change.
    pub stall_iterations: usize,
    /// Children in slot order before selection.
    pub offspring: Option<Vec<FeasibleParetoCandidate>>,
    /// Population after all replacements.
    pub population: Option<Vec<FeasibleParetoCandidate>>,
    /// Nondominated archive before the final constraint check.
    pub archive: Option<Vec<FeasibleParetoCandidate>>,
    /// Unit-sum weight rows in slot order.
    pub weights: Option<Array2<f64>>,
    /// Smallest observed value per objective. Absent before the first physically feasible observation.
    pub ideal_point: Option<Array1<f64>>,
    /// Two zero-based parent indices per child. Differential variation also uses the child's slot.
    pub parents: Option<Array2<usize>>,
    /// Zero-based slots replaced by each child in update order. Unused entries hold -1.
    pub replacements: Option<Array2<i64>>,
    /// Sum of residual excesses beyond the tolerances for each survivor.
    pub population_violations: Option<Vec<f64>>,
    /// Physically feasible survivors nondominated within the population, including ties.
    pub nondominated: Option<Vec<bool>>,
}

/// Return true to stop after the completed generation.
pub type DecompositionEvolutionProgressCallback<'a> =
    dyn FnMut(&DecompositionEvolutionIteration) -> bool + 'a;

/// Each initialized weight vector counts as one subproblem. The final population
/// keeps the residuals of the accepted observations, including partial generations.
pub type DecompositionEvolutionResult = FeasibleParetoResult<DecompositionEvolutionIteration>;

/// Fit the largest lattice, then normalize independent exponential draws for uniform simplex rows.
fn default_weights(size: usize, columns: usize, rng: &mut impl Rng) -> Result<Array2<f64>> {
    validate_matrix_size(size, columns)?;
    // Adding a partition multiplies the binomial row count by (p + columns) / (p + 1).
    let mut partitions = 0;
    let mut count = 1_u128;
    loop {
        count = count * (partitions + columns) as u128 / (partitions + 1) as u128;
        if count > size as u128 {
            break;
        }
        partitions += 1;
    }
    let mut weights = Array2::zeros((size, columns));
    let mut rows = weights.rows_mut().into_iter();
    if partitions > 0 {
        let lattice = reference_directions(columns, partitions, None)?;
        for (direction, mut row) in lattice.rows().into_iter().zip(rows.by_ref()) {
            row.assign(&direction);
        }
    }
    for mut row in rows {
        row.mapv_inplace(|_| -rng.sample::<f64, _>(Open01).ln());
        let sum = row.sum();
        row /= sum;
    }
    Ok(weights)
}

/// Stable Euclidean ordering resolves equal distances in population order.
fn neighborhoods(weights: &Array2<f64>, size: usize) -> Vec<Vec<usize>> {
    weights
        .rows()
        .into_iter()
        .map(|weight| {
            let mut distances: Vec<_> = weights
                .rows()
                .into_iter()
                .enumerate()
                .map(|(i, other)| {
                    let distance = weight
                        .iter()
                        .zip(other)
                        .fold(0.0_f64, |d, (a, b)| d.hypot(a - b));
                    (i, distance)
                })
                .collect();
            distances.sort_by(|a, b| a.1.total_cmp(&b.1));
            distances.into_iter().take(size).map(|(i, _)| i).collect()
        })
        .collect()
}

/// Draw two different parents, excluding the base design for differential variation.
fn parents(
    pool: &[usize],
    slot: usize,
    variation: DecompositionVariation,
    rng: &mut impl Rng,
) -> [usize; 2] {
    let excluded = if variation == DecompositionVariation::Differential {
        pool.iter().position(|&i| i == slot)
    } else {
        None
    };
    let count = pool.len() - usize::from(excluded.is_some());
    let first = rng.random_range(0..count);
    let second = draw_index_excluding(count, Some(first), rng);
    [first, second].map(|i| pool[i + usize::from(excluded.is_some_and(|j| i >= j))])
}

/// Combine the parents and apply the inverse distribution of a symmetric polynomial step.
fn offspring(
    target: &Array1<f64>,
    first: &Array1<f64>,
    second: &Array1<f64>,
    bounds: &DesignBox,
    options: &DecompositionEvolutionOptions,
    rng: &mut impl Rng,
) -> Array1<f64> {
    let mut child = match options.variation {
        DecompositionVariation::Crossover => {
            let fraction = rng.random::<f64>();
            (1.0 - fraction) * first + fraction * second
        }
        DecompositionVariation::Differential => {
            target + options.differential_weight.unwrap_or(0.5) * (first - second)
        }
    };
    let rate = options.mutation_rate.unwrap_or(1.0 / child.len() as f64);
    let power = (options.mutation_index + 1.0).recip();
    for (j, x) in child.iter_mut().enumerate() {
        let (lo, hi) = (bounds.lower()[j], bounds.upper()[j]);
        if rng.random::<f64>() < rate {
            let draw = rng.random_range(-1.0_f64..1.0);
            let step = draw.signum() * (1.0 - (1.0 - draw.abs()).powf(power));
            *x += (hi - lo) * step;
        }
        if *x < lo || *x > hi {
            *x = lo + rng.random::<f64>() * (hi - lo);
        }
    }
    child
}

fn score(
    values: &Array1<f64>,
    weights: ArrayView1<'_, f64>,
    ideal: &Array1<f64>,
    options: &DecompositionEvolutionOptions,
) -> Result<f64> {
    let value = match options.scalarization {
        DecompositionScalarization::WeightedSum => weights.dot(values),
        DecompositionScalarization::Tchebycheff => {
            let mut largest = 0.0_f64;
            for ((&w, &f), &best) in weights.iter().zip(values).zip(ideal) {
                let term = w * (f - best);
                if !term.is_finite() {
                    return input_error(
                        "Tchebycheff deviation overflowed. Rescale the objectives.",
                    );
                }
                largest = largest.max(term);
            }
            largest
        }
        DecompositionScalarization::PenaltyBoundaryIntersection => {
            let norm = weights.dot(&weights).sqrt();
            let along = weights
                .iter()
                .zip(values)
                .zip(ideal)
                .map(|((&w, &f), &best)| (w / norm) * (f - best))
                .sum::<f64>();
            let perpendicular = weights
                .iter()
                .zip(values)
                .zip(ideal)
                .fold(0.0_f64, |d, ((&w, &f), &best)| {
                    d.hypot((f - best) - along * (w / norm))
                });
            along + options.boundary_penalty.unwrap_or(5.0) * perpendicular
        }
    };
    if !value.is_finite() {
        return input_error("scalarization overflowed. Rescale the objectives.");
    }
    Ok(value)
}

/// Each excess contributes, even when another residual has a larger excess.
fn total_violation(
    candidate: &FeasibleParetoCandidate,
    problem: &ParetoProblem<'_, '_>,
) -> Result<f64> {
    let Some(constraints) = problem.constraints.as_ref() else {
        return Ok(0.0);
    };
    let t = &constraints.tolerances;
    let r = &candidate.residuals;
    let sum = r
        .inequality
        .iter()
        .zip(&t.inequality)
        .map(|(c, t)| (c - t).max(0.0))
        .sum::<f64>()
        + r.equality
            .iter()
            .zip(&t.equality)
            .map(|(h, t)| (h.abs() - t).max(0.0))
            .sum::<f64>();
    if !sum.is_finite() {
        return input_error("total constraint violation exceeds the finite range");
    }
    Ok(sum)
}

fn update_ideal(ideal: &mut Option<Array1<f64>>, candidate: &FeasibleParetoCandidate) {
    if candidate.physically_feasible {
        let values = archived_objectives(candidate);
        if let Some(best) = ideal {
            best.zip_mut_with(values, |x, &y| *x = x.min(y));
        } else {
            *ideal = Some(values.clone());
        }
    }
}

/// Population membership can differ from archive membership after a rejection or an archive cap.
fn population_front(state: &[FeasibleParetoCandidate]) -> Vec<bool> {
    let feasible = state.iter().filter(|row| row.physically_feasible);
    state
        .iter()
        .map(|row| {
            row.physically_feasible
                && !feasible.clone().any(|other| {
                    dominates(
                        archived_objectives(other).view(),
                        archived_objectives(row).view(),
                        0.0,
                    )
                })
        })
        .collect()
}

/// Keep distinct designs with identical objectives. Only duplicate observation pairs collapse.
fn update_archive(
    archive: &mut Vec<FeasibleParetoCandidate>,
    observations: &[FeasibleParetoCandidate],
    limit: Option<usize>,
) -> Result<ArchiveUpdate> {
    let previous = archive.len();
    let mut old = previous;
    let mut removed = Vec::new();
    let mut added = false;
    for row in observations.iter().filter(|row| row.physically_feasible) {
        let value = archived_objectives(row);
        if archive.iter().any(|other| {
            let y = archived_objectives(other);
            (y == value && other.point == row.point) || dominates(y.view(), value.view(), 0.0)
        }) {
            continue;
        }
        // Only removals from the previous generation contribute to front movement.
        let dominated = |other: &mut FeasibleParetoCandidate| {
            dominates(value.view(), archived_objectives(other).view(), 0.0)
        };
        removed.extend(
            archive
                .extract_if(..old, dominated)
                .map(|r| r.objectives.unwrap()),
        );
        old = previous - removed.len();
        archive.extract_if(old.., dominated).for_each(drop);
        archive.push(row.clone());
        added = true;
    }
    let inserted = cap_archive(
        archive,
        limit,
        old,
        &mut removed,
        archived_objectives,
        |r| r.objectives.unwrap(),
    )?;
    Ok(ArchiveUpdate {
        removed,
        inserted,
        added,
    })
}

/// Search for tradeoffs by replacing neighboring scalar subproblem solutions.
///
/// Supply up to `population_size` initial designs inside the finite box. Uniform
/// samples fill vacancies. The model must return at least two finite minimized
/// objectives at every design. Each child runs separately. The progress callback
/// receives only full generations, even when history retention is off.
/// A row limit can interrupt a generation. Completed observations still update
/// the population and archive. The final check follows [`ParetoProblem::verify_final_archive`].
///
/// # Errors
///
/// Returns an error for invalid controls, bounds, initial rows, integer indices,
/// residual tolerances or callback outputs. Bound widths, scalar scores and
/// summed violations must fit in finite `f64` values. Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_point::population::{decomposition_evolution, DecompositionEvolutionOptions, ParetoProblem};
/// use ndarray::{array, ArrayView1};
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let bounds = DesignBox::new(array![0.0], array![1.0])?;
/// let mut costs = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2), (1.0 - x[0]).powi(2)]);
/// let options = DecompositionEvolutionOptions {
///     population_size: Some(6), max_iterations: 2, ..Default::default()
/// };
/// let result = decomposition_evolution(
///     &mut ParetoProblem::new(&mut costs, &bounds), Some(array![[0.0], [1.0]].view()),
///     &mut ChaCha8Rng::seed_from_u64(3), &options, None,
/// )?;
/// assert_eq!(result.history[1].ideal_point, Some(array![0.0, 0.0]));
/// assert_eq!(result.counts.objective, 18);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn decomposition_evolution(
    problem: &mut ParetoProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &DecompositionEvolutionOptions,
    mut progress: Option<&mut DecompositionEvolutionProgressCallback<'_>>,
) -> Result<DecompositionEvolutionResult> {
    let supplied = options.validated_weights()?;
    let size = options.size();
    let bounds = problem.bounds;
    validate_widths(bounds)?;
    validate_initial(bounds, initial, size)?;
    if let Some(c) = &problem.constraints {
        ConstraintTolerances::new(
            c.tolerances.inequality.clone(),
            c.tolerances.equality.clone(),
        )?;
    }
    let feasibility = PopulationFeasibilityOptions::default();
    let domain = IntegerDomain::from_parts(
        bounds,
        &problem.integer_variables,
        feasibility.integer_projection,
    )?;
    let controls = ParetoSearchOptions {
        max_evaluations: options.max_evaluations,
        evaluation_ledger: options.evaluation_ledger.clone(),
        ..Default::default()
    };
    let mut run = PhysicalParetoRun::new(&controls, &feasibility);
    let initial_rng_state = copy_rng_state(&*rng);
    let mut initial_plan =
        initial_designs(bounds, initial, size, PopulationSampling::Uniform, rng)?;
    for mut row in initial_plan.rows_mut() {
        let projected = domain.project(row.view(), bounds)?;
        row.assign(&projected);
    }

    let constrained = problem.constraints.is_some();
    let mut status = FeasiblePopulationStop::MaxIterations;
    let mut state = if let Some(stop) = run.reserve_batch(size, constrained) {
        status = stop;
        Vec::new()
    } else {
        run.evaluate_rows(problem, &domain, initial_plan.view())?
    };
    let initial_state = state.clone();
    let weights = match (run.expected, supplied) {
        (None, _) => Array2::zeros((0, 0)),
        (Some(columns), Some(weights)) if weights.ncols() != columns => {
            return input_error("weights must hold one column per objective");
        }
        (Some(_), Some(weights)) => weights,
        (Some(columns), None) => default_weights(size, columns, rng)?,
    };
    let neighbors = neighborhoods(&weights, options.neighbors());
    let all_slots: Vec<_> = (0..state.len()).collect();
    let mut ideal = None;
    let mut violations = Vec::with_capacity(state.len());
    for row in &state {
        violations.push(total_violation(row, problem)?);
        update_ideal(&mut ideal, row);
    }
    let mut archive = Vec::new();
    update_archive(&mut archive, &state, options.archive_size_limit)?;
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut stall = 0;
    let record_generation = options.history.retain || progress.is_some();
    let details = record_generation && options.history.algorithm_details;
    for iteration in 1..=options.max_iterations {
        if state.is_empty() {
            break;
        }
        let mut children = Vec::with_capacity(size);
        let mut parent_indices = details.then(|| Array2::zeros((size, 2)));
        let mut replacements =
            details.then(|| Array2::from_elem((size, options.max_replacements), -1));
        for (slot, neighborhood) in neighbors.iter().enumerate() {
            if let Some(stop) = run.reserve_batch(1, constrained) {
                status = stop;
                break;
            }
            let pool = if rng.random::<f64>() < options.neighborhood_probability {
                neighborhood
            } else {
                &all_slots
            };
            let [a, b] = parents(pool, slot, options.variation, rng);
            if let Some(indices) = &mut parent_indices {
                indices[[slot, 0]] = a;
                indices[[slot, 1]] = b;
            }
            let proposal = offspring(
                &state[slot].point,
                &state[a].point,
                &state[b].point,
                bounds,
                options,
                rng,
            );
            let point = domain.project(proposal.view(), bounds)?;
            let child = run.evaluate(problem, &domain, point)?;
            let violation = total_violation(&child, problem)?;
            update_ideal(&mut ideal, &child);

            // The new ideal can change the incumbent score even when its design did not change.
            let mut improved = Vec::new();
            for &j in neighborhood {
                let better = if child.physically_feasible && state[j].physically_feasible {
                    let best = ideal
                        .as_ref()
                        .expect("a physically feasible child sets the ideal");
                    let incumbent = score(
                        archived_objectives(&state[j]),
                        weights.row(j),
                        best,
                        options,
                    )?;
                    let candidate =
                        score(archived_objectives(&child), weights.row(j), best, options)?;
                    candidate < incumbent
                } else {
                    violation < violations[j]
                };
                if better {
                    improved.push(j);
                }
            }
            improved.shuffle(rng);
            for (k, &j) in improved.iter().take(options.max_replacements).enumerate() {
                state[j] = child.clone();
                violations[j] = violation;
                if let Some(indices) = &mut replacements {
                    indices[[slot, k]] = j as i64;
                }
            }
            children.push(child);
        }

        // The archive supplies no parents. Merge once, including children of an interrupted generation.
        let previous = archive.len();
        let update = update_archive(&mut archive, &children, options.archive_size_limit)?;
        if children.len() != size {
            break;
        }
        completed = iteration;
        if record_generation {
            let change = archive_change(previous, &update, &archive, archived_objectives);
            stall = if change == 0.0 { stall + 1 } else { 0 };
            let snapshots = options.history.populations;
            let record = DecompositionEvolutionIteration {
                iteration,
                counts: EvaluationCounts {
                    subproblems: size,
                    ..run.counts
                },
                elapsed_seconds: run.started.elapsed().as_secs_f64(),
                front_change: change,
                stall_iterations: stall,
                offspring: snapshots.then_some(children),
                population: snapshots.then(|| state.clone()),
                archive: snapshots.then(|| archive.clone()),
                weights: details.then(|| weights.clone()),
                ideal_point: ideal.as_ref().filter(|_| details).cloned(),
                parents: parent_indices,
                replacements,
                population_violations: details.then(|| violations.clone()),
                nondominated: details.then(|| population_front(&state)),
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
    result.counts.subproblems = weights.nrows();
    result.violation_ties = ParetoViolationTies::Exact;
    Ok(result)
}
