//! Ant colony optimization for continuous domains (ACOR).
//!
//! A ranked archive represents the pheromone that guides the ants. Each
//! stored design centers one Gaussian kernel. Better ranks receive more weight.
//!
//! 1. Fill the archive from supplied designs and uniform draws in the box.
//!    Among finite observations, feasible-first selection minimizes the
//!    largest tolerance-adjusted constraint excess, then the objective.
//!    Scalar-merit selection compares merits alone and can favor an infeasible
//!    design. Unavailable values rank last.
//! 2. Each ant selects one center for its entire design. For zero-based rank
//!    r and archive size k, the weight is proportional to
//!    `exp(-0.5 * (r / (q * k))^2)`.
//! 3. Draw independent normal displacements along the sampling directions.
//!    Each standard deviation is xi times the mean absolute distance to the
//!    other archive members along that direction.
//! 4. Reflect trials at the box faces. Evaluate them together and keep the
//!    best k observations of the combined archive and trials. Ties favor
//!    earlier observations.
//!
//! Distances use fractions of the free bound widths. Rotation lets each ant
//! follow correlations such as a diagonal valley. It draws an archive offset
//! with probability proportional to the fourth power of its length. Removing
//! its direction from all offsets leaves the orthogonal subspace for the next
//! draw. When the offsets do not span the free coordinates, the ant uses
//! the original axes.
//!
//! The kernels narrow as the archive contracts. They can collapse on repeated
//! designs or concentrate in a local basin. This gives no optimality certificate.
//!
//! K. Socha and M. Dorigo, [Ant colony optimization for continuous domains](https://doi.org/10.1016/j.ejor.2006.06.046),
//! sections 3.2 and 3.3 and Appendix A.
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
//! let bounds = DesignBox::new(array![0.0], array![1.0])?;
//! let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2));
//! let options = AntColonyOptions { archive_size: 8, ants: 4, max_evaluations: 14,
//!     ..Default::default() };
//! let result = ant_colony(
//!     &mut PopulationProblem::new(&mut cost, &bounds), None,
//!     &mut ChaCha8Rng::seed_from_u64(7), &options, &Default::default(), None,
//! )?;
//! // The budget admits four ants, then two in the last generation.
//! assert_eq!(result.n_iterations, 2);
//! assert_eq!(result.counts.objective, 14);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ConstraintSelection, FeasiblePopulationCandidate, FeasiblePopulationProgressCallback,
    FeasiblePopulationResult, FeasiblePopulationStop, GeneticSelection,
    InfeasibleObjectiveEvaluation, IntegerDomain, InvalidObjectivePolicy, PhysicalPopulationRun,
    PopulationDetails, PopulationFeasibilityOptions, PopulationHistoryOptions, PopulationOptions,
    PopulationProblem, PopulationSampling, candidate_order, copy_rng_state, initial_designs,
    input_error, physical_points, positive, rows_left, select_parent, standard_normal,
    validate_feasibility_options, validate_history, validate_initial, validate_matrix_size,
    validate_widths,
};
use crate::accounting::EvaluationLedger;
use crate::merit::ObjectiveEvaluation;
use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use rand::Rng;

/// Search controls for [`ant_colony()`].
#[derive(Clone, Debug)]
pub struct AntColonyOptions {
    /// Retained designs, at least two. Default is 50. More members can maintain
    /// diversity but require more initial evaluations.
    pub archive_size: usize,
    /// New trials per generation, at least one. Default is 20.
    pub ants: usize,
    /// Positive finite rank scale. Smaller values favor the best ranks. Default is 0.1.
    pub q: f64,
    /// Positive finite distance multiplier. Larger values widen the search. Default is 0.85.
    pub xi: f64,
    /// Draw sampling directions from the archive when its offsets span the free
    /// coordinates. Default is true. Disabling rotation saves work but can miss
    /// progress along a narrow valley.
    pub rotate: bool,
    /// Generations after initialization, possibly zero. Default is 100.
    pub max_iterations: usize,
    /// Total objective and constraint rows, possibly zero. Default is 100000.
    pub max_evaluations: usize,
    /// Shared row budget and counts. None starts a fresh ledger by default.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Retain the planned, initial and final archive rows. Default is true.
    pub retain_populations: bool,
    /// Record retention. The default keeps all generations and details.
    pub history: PopulationHistoryOptions,
}

impl Default for AntColonyOptions {
    fn default() -> Self {
        Self {
            archive_size: 50,
            ants: 20,
            q: 0.1,
            xi: 0.85,
            rotate: true,
            max_iterations: 100,
            max_evaluations: 100_000,
            evaluation_ledger: None,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl AntColonyOptions {
    /// Check sampling and history controls before the first draw.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if self.archive_size < 2 {
            return input_error("archive_size must be at least two");
        }
        if self.ants == 0 {
            return input_error("ants must be positive");
        }
        positive(self.q, "q")?;
        positive(self.xi, "xi")?;
        validate_history(&self.history)
    }
}

/// Sampling evidence for one generation. The population record holds the updated archive.
#[derive(Clone, Debug)]
pub struct AntColonyIteration {
    /// Archive before sampling, in rank order, one design per row.
    pub starting_population: Array2<f64>,
    /// Probability of choosing each starting row.
    pub rank_probabilities: Array1<f64>,
    /// Zero-based row of the center for each ant.
    pub center_indices: Vec<usize>,
    /// One matrix per ant. Rows are directions in normalized free coordinates.
    /// None for fixed axes when rotation is disabled or the dimension is one
    /// or at least the archive size. An identity matrix marks a fallback.
    pub directions: Option<Vec<Array2<f64>>>,
    /// Standard deviations before reflection, one row per ant and one column per direction.
    pub standard_deviations: Array2<f64>,
    /// Evaluated trials after reflection, one row per ant.
    pub trials: Array2<f64>,
    /// Ranked scalar per trial. Positive infinity means unavailable.
    pub trial_objectives: Array1<f64>,
    /// Tolerance-adjusted excess per trial, zero under scalar-merit selection.
    pub trial_constraint_excess: Array1<f64>,
    /// Merit decompositions in trial order when retained.
    pub trial_evaluations: Option<Vec<Option<ObjectiveEvaluation>>>,
}

/// Build an orthonormal basis by randomized Gram-Schmidt on the archive offsets.
fn sampling_directions(offsets: &Array2<f64>, rng: &mut impl Rng) -> Array2<f64> {
    let d = offsets.ncols();
    let scale = offsets
        .iter()
        .fold(0.0_f64, |largest, x| largest.max(x.abs()));
    if scale == 0.0 {
        return Array2::eye(d);
    }
    // A common scale preserves probabilities even for narrow kernels.
    let mut residuals = offsets / scale;
    let tolerance = f64::EPSILON * d as f64;
    let mut axes = Array2::<f64>::zeros((d, d));
    for i in 0..d {
        let mut lengths: Vec<_> = residuals
            .rows()
            .into_iter()
            .map(|r| r.dot(&r).sqrt())
            .collect();
        let maximum = lengths.iter().copied().fold(0.0, f64::max);
        if maximum <= tolerance {
            return Array2::eye(d);
        }
        for length in &mut lengths {
            *length = (*length / maximum).powi(4);
        }
        let chosen = select_parent(&lengths, None, GeneticSelection::RouletteWheel, rng);
        let mut direction = residuals.row(chosen).to_owned();
        // Reproject to keep nearly parallel choices orthogonal in a thin valley.
        for axis in axes.rows().into_iter().take(i) {
            let projection = direction.dot(&axis);
            direction.scaled_add(-projection, &axis);
        }
        let length = direction.dot(&direction).sqrt();
        if length <= tolerance {
            return Array2::eye(d);
        }
        direction /= length;
        axes.row_mut(i).assign(&direction);
        for mut residual in residuals.rows_mut() {
            let projection = residual.dot(&direction);
            residual.scaled_add(-projection, &direction);
        }
    }
    axes
}

/// Count complete observations admitted by both the shared ledger and the local limits.
/// A completed fixed sweep only needs to check whether a cap was reached exactly.
fn capacity(
    run: &PhysicalPopulationRun<'_>,
    constrained: bool,
    fixed_done: bool,
) -> std::result::Result<usize, FeasiblePopulationStop> {
    let counts = run.ledger.counts();
    let remaining = rows_left(run.options.max_evaluations, counts.total())
        .min(run.ledger.remaining().unwrap_or(usize::MAX));
    let available = remaining / if constrained && !fixed_done { 2 } else { 1 };
    if available == 0 || run.ledger.exhausted() {
        return Err(FeasiblePopulationStop::MaxTotalEvaluations);
    }
    if constrained {
        let limit = rows_left(
            run.feasibility.max_constraint_evaluations,
            counts.constraints,
        );
        if limit == 0 {
            return Err(FeasiblePopulationStop::MaxConstraintEvaluations);
        }
        return Ok(available.min(limit));
    }
    Ok(available)
}

/// A stable sort keeps the exact observation on a tie, even for repeated designs.
fn rank(archive: &mut [FeasiblePopulationCandidate], selection: ConstraintSelection) {
    let finite = |x: &FeasiblePopulationCandidate| x.merit.is_some_and(f64::is_finite);
    archive.sort_by(|a, b| {
        finite(b)
            .cmp(&finite(a))
            .then_with(|| candidate_order(a, b, selection))
    });
}

/// Search a finite continuous box using the ranked Gaussian mixture.
///
/// `initial` supplies at most `archive_size` in-box designs as rows. None uses uniform
/// draws for all rows. `rng` supplies every draw. `feasibility` controls the ranking,
/// constraint budget and merit records. `progress` receives every completed generation
/// and stops the search when it returns true.
///
/// The row budget can shorten initialization or the last generation. The result keeps
/// the best observation with its residuals. A fixed box gives `SamplesExhausted` after
/// one finite observation below the caps. An archive without finite merits
/// gives `NoFiniteCandidate` unless a budget stopped initialization. No stop claims success.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds or initial designs,
/// integer variables, skipped objectives or reuse of equal designs.
/// Objective, constraint and merit errors propagate.
pub fn ant_colony(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &AntColonyOptions,
    feasibility: &PopulationFeasibilityOptions,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    options.validate()?;
    validate_feasibility_options(feasibility, true)?;
    if !problem.integer_variables.is_empty() {
        return input_error("ant_colony requires continuous variables");
    }
    if feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
        || feasibility.reuse_equal_designs
    {
        return input_error("ant_colony evaluates every trial without skipping or reuse");
    }
    let bounds = problem.bounds;
    validate_widths(bounds)?;
    validate_initial(bounds, initial, options.archive_size)?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let constrained = problem.constraints.is_some();
    let selection = feasibility.constraint_selection;
    let widths = bounds.lengths();
    let free: Vec<_> = (0..bounds.dimension())
        .filter(|&j| widths[j] > 0.0)
        .collect();
    let d = free.len();
    let controls = PopulationOptions {
        population_size: options.archive_size,
        max_iterations: options.max_iterations,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        invalid_objective: if problem.objective.allows_positive_infinity() {
            InvalidObjectivePolicy::PositiveInfinity
        } else {
            InvalidObjectivePolicy::Error
        },
        population_tolerance: None,
        retain_populations: options.retain_populations,
        history: options.history.clone(),
        ..Default::default()
    };
    let mut run = PhysicalPopulationRun::new(&controls, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);

    // Plan at least one row so a denied start still identifies the proposed design.
    let available = capacity(&run, constrained, false);
    let k = if d == 0 {
        1
    } else {
        options.archive_size.min(available.unwrap_or(1))
    };
    let supplied = initial
        .as_ref()
        .map(|a| a.slice_axis(Axis(0), Slice::from(..k.min(a.nrows()))));
    let planned = initial_designs(bounds, supplied, k, PopulationSampling::Uniform, rng)?;
    run.initial_plan = Some(planned.clone());
    if let Some(stop) = available
        .err()
        .or_else(|| run.reserve_batch(k, constrained))
    {
        return Ok(run.finish(problem, Vec::new(), Vec::new(), stop));
    }
    let mut archive = run.evaluate_rows(problem, &domain, planned.view())?;
    rank(&mut archive, selection);
    run.selected_incumbent = Some(archive[0].clone());
    let initial_archive = archive.clone();
    let mut remaining = match capacity(&run, constrained, d == 0) {
        Err(stop) => return Ok(run.finish(problem, initial_archive, archive, stop)),
        Ok(n) => n,
    };
    if !archive[0].merit.is_some_and(f64::is_finite) {
        return Ok(run.finish(
            problem,
            initial_archive,
            archive,
            FeasiblePopulationStop::NoFiniteCandidate,
        ));
    }
    if d == 0 {
        return Ok(run.finish(
            problem,
            initial_archive,
            archive,
            FeasiblePopulationStop::SamplesExhausted,
        ));
    }

    // Only the archive rank matters. The first weight stays one even for tiny q.
    let mut weights = Array1::from_shape_fn(k, |r| {
        let scaled = r as f64 / k as f64 / options.q;
        (-0.5 * scaled.powi(2)).exp()
    });
    weights /= weights.sum();
    let rotate = options.rotate && 1 < d && d < k;
    let keep_details =
        options.history.algorithm_details && (options.history.retain || progress.is_some());
    let mut status = FeasiblePopulationStop::MaxIterations;
    'generations: for iteration in 1..=options.max_iterations {
        let count = options.ants.min(remaining);
        validate_matrix_size(count, bounds.dimension())?;
        let starting = physical_points(&archive, bounds.dimension());
        let centers: Vec<_> = (0..count)
            .map(|_| {
                select_parent(
                    weights.as_slice().expect("contiguous weights"),
                    None,
                    GeneticSelection::RouletteWheel,
                    rng,
                )
            })
            .collect();
        let mut trials = starting.select(Axis(0), &centers);
        let mut sigma = Array2::zeros((count, d));
        let mut directions = (rotate && keep_details).then(|| Vec::with_capacity(count));
        let normals = Array2::from_shape_fn((count, d), |_| standard_normal(rng));

        for (ant, &center) in centers.iter().enumerate() {
            // The chosen center contributes a zero offset. Exclude it from the divisor.
            let offsets = Array2::from_shape_fn((k, d), |(row, j)| {
                let col = free[j];
                (starting[[row, col]] - starting[[center, col]]) / widths[col]
            });
            let axes = rotate.then(|| sampling_directions(&offsets, rng));
            let projections = match &axes {
                Some(basis) => offsets.dot(&basis.t()),
                None => offsets,
            };
            for (j, column) in projections.columns().into_iter().enumerate() {
                let distance = column.iter().map(|x| x.abs()).sum::<f64>() / (k - 1) as f64;
                sigma[[ant, j]] = options.xi * distance;
            }
            let mut steps = &sigma.row(ant) * &normals.row(ant);
            if let Some(basis) = axes {
                steps = steps.dot(&basis);
                if let Some(list) = &mut directions {
                    list.push(basis);
                }
            }
            for (&col, &step) in free.iter().zip(&steps) {
                if !step.is_finite() {
                    status = FeasiblePopulationStop::NumericalError;
                    break 'generations;
                }
                // Add directly inside the box. A distant bound can erase small offsets
                // if the center first takes a round trip through normalized coordinates.
                let start = starting[[center, col]];
                let (lo, hi) = (bounds.lower()[col], bounds.upper()[col]);
                let moved = start + step * widths[col];
                trials[[ant, col]] = if (lo..=hi).contains(&moved) {
                    moved
                } else {
                    let folded = ((start - lo) / widths[col] + step).rem_euclid(2.0);
                    (lo + widths[col] * folded.min(2.0 - folded)).clamp(lo, hi)
                };
            }
        }

        if let Some(stop) = run.reserve_batch(count, constrained) {
            status = stop;
            break;
        }
        let observed = run.evaluate_rows(problem, &domain, trials.view())?;
        let details = keep_details.then(|| {
            PopulationDetails::AntColony(Box::new(AntColonyIteration {
                starting_population: starting,
                rank_probabilities: weights.clone(),
                center_indices: centers,
                directions,
                standard_deviations: sigma,
                trials,
                trial_objectives: Array1::from_iter(
                    observed.iter().map(|x| x.merit.unwrap_or(f64::INFINITY)),
                ),
                trial_constraint_excess: Array1::from_iter(observed.iter().map(
                    |x| match selection {
                        ConstraintSelection::FeasibleFirst => x.violation,
                        ConstraintSelection::ScalarMerit => 0.0,
                    },
                )),
                trial_evaluations: feasibility
                    .retain_evaluations
                    .then(|| observed.iter().map(|x| x.evaluation.clone()).collect()),
            }))
        });
        archive.extend(observed);
        rank(&mut archive, selection);
        archive.truncate(k);
        run.selected_incumbent = Some(archive[0].clone());
        if run.record(iteration, &archive, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
        match capacity(&run, constrained, false) {
            Ok(n) => remaining = n,
            Err(stop) => {
                status = stop;
                break;
            }
        }
    }
    Ok(run.finish(problem, initial_archive, archive, status))
}
