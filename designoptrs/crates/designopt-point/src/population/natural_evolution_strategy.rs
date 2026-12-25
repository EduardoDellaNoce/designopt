//! Natural evolution strategies (NES) for a finite continuous box.
//!
//! NES adapts a Gaussian to the ranks of the sampled designs. Its natural gradient
//! measures the step by the change in the distribution, using the Fisher information
//! metric. A given step in standard deviations travels farther along a wide axis.
//! Covariance matrix adaptation evolution strategy (CMA-ES) also learns directions
//! from ranks. Its rank-based covariance update resembles the first-order expansion
//! of the exponential update below. NES uses only the current generation, without
//! the evolution paths of CMA-ES.
//!
//! In normalized free coordinates a sample is `mean + sigma * B * z` with standard
//! normal vector z. A utility is the weight of a rank. The best ranks get positive
//! weights, tied ranks share their weights, and all weights sum to zero. The weighted
//! sums of z and `z zᵀ - I` give the natural gradients of mean and covariance.
//! Exponential NES (xNES) uses the average diagonal of the covariance gradient for
//! the log scale. The remaining matrix has zero trace and changes the shape factor B.
//! The matrix exponential preserves positive definite covariance in exact arithmetic.
//! Separable NES (SNES) uses only the diagonal to adapt each deviation independently.
//!
//! The solver reflects proposals at the box faces for evaluation and keeps the original
//! normal draws for the update. The mean may leave the box. Finite ranked values
//! come first. Feasible-first selection compares the largest tolerance-adjusted
//! constraint excess, then the objective. Scalar-merit selection uses only the merit
//! policy and can favor an infeasible design. The best observation gives no
//! stationarity or global optimality certificate.
//!
//! See Wierstra et al. (2014), Natural Evolution Strategies, Journal of Machine Learning
//! Research 15, 949–980, Algorithms 5 and 6 and Table 1.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use ndarray::ArrayD;

/// Covariance model for a natural evolution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NaturalEvolutionCovariance {
    /// Full covariance with learned correlations (xNES).
    Full,
    /// Independent coordinate scales (SNES).
    Separable,
}

impl NaturalEvolutionCovariance {
    /// All covariance choices in declaration order.
    pub const ALL: [Self; 2] = [Self::Full, Self::Separable];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Separable => "separable",
        }
    }
}
designopt_core::assert_choice_names!(NaturalEvolutionCovariance);

/// Controls for [`natural_evolution_strategy()`].
#[derive(Debug, Clone)]
pub struct NaturalEvolutionStrategyOptions {
    /// Covariance model. Defaults to [`NaturalEvolutionCovariance::Full`].
    /// For d free coordinates, SNES uses the scale rate `(3 + ln(d)) / (5 * sqrt(d))`.
    /// Both xNES scale and shape rates are `3 / d` times this rate. Both use a unit mean rate.
    /// Tradeoff: SNES takes linear work per sample but can miss narrow rotated valleys.
    pub covariance: NaturalEvolutionCovariance,
    /// Initial standard deviation as a fraction of each free width. Finite and positive.
    /// Defaults to 0.2.
    pub initial_step_size: f64,
    /// Samples per generation, at least two. The default `None` uses `4 + floor(3 ln(d))`.
    /// Tradeoff: fewer samples reduce the cost but increase gradient noise.
    pub population_size: Option<usize>,
    /// Maximum completed generations. Defaults to 300. Zero evaluates the initial design only.
    pub max_iterations: usize,
    /// Total objective and constraint rows including the initial design. Defaults to 100,000.
    /// Zero admits no evaluation. Each generation must fit in full.
    pub max_evaluations: usize,
    /// Shared evaluation ledger. The default `None` starts a new ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Handling of nonfinite objective observations. Defaults to [`InvalidObjectivePolicy::Error`].
    pub invalid_objective: InvalidObjectivePolicy,
    /// Keep the initial mean and the final evaluated population. Defaults to true.
    pub retain_populations: bool,
    /// Record retention. Defaults to [`PopulationHistoryOptions::default`].
    pub history: PopulationHistoryOptions,
}

impl Default for NaturalEvolutionStrategyOptions {
    fn default() -> Self {
        Self {
            covariance: NaturalEvolutionCovariance::Full,
            initial_step_size: 0.2,
            population_size: None,
            max_iterations: 300,
            max_evaluations: 100_000,
            evaluation_ledger: None,
            invalid_objective: InvalidObjectivePolicy::Error,
            retain_populations: true,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl NaturalEvolutionStrategyOptions {
    /// Validate the options independently of the box.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an invalid initial scale, population size or history setting.
    pub fn validate(&self) -> Result<()> {
        positive(self.initial_step_size, "initial_step_size")?;
        if self.population_size.is_some_and(|n| n < 2) {
            return input_error("population_size must be at least two");
        }
        validate_history(&self.history)
    }
}

/// One distribution update, in normalized free coordinates.
#[derive(Debug, Clone)]
pub struct NaturalEvolutionStrategyIteration {
    /// Zero-based indices of the d free coordinates.
    pub free_indices: Vec<usize>,
    /// Standard normal draws, one row per sample and one column per free coordinate.
    pub natural_samples: Array2<f64>,
    /// Rank weights in population row order.
    pub utilities: Array1<f64>,
    /// Gaussian mean that generated the samples, length d.
    pub starting_mean: Array1<f64>,
    /// Updated Gaussian mean, length d. This need not be an evaluated design.
    pub mean: Array1<f64>,
    /// Geometric mean of the principal standard deviations before adaptation.
    pub starting_step_size: f64,
    /// Geometric mean of the principal standard deviations after adaptation.
    pub step_size: f64,
    /// Unit-determinant factor B before adaptation. Full stores a square matrix.
    /// Separable stores its diagonal, length d.
    pub starting_shape_factor: ArrayD<f64>,
    /// Updated factor B, with the same shape as `starting_shape_factor`.
    pub shape_factor: ArrayD<f64>,
}

/// Assign the centered logarithmic weights to the samples, sharing each group of tied ranks.
fn rank_utilities(
    state: &[FeasiblePopulationCandidate],
    order: &[usize],
    selection: ConstraintSelection,
) -> DVector<f64> {
    let n = order.len();
    let mut utilities = DVector::zeros(n);
    let offset = (n as f64 / 2.0 + 1.0).ln();
    let weights: Vec<f64> = (1..=n)
        .map(|i| (offset - (i as f64).ln()).max(0.0))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut start = 0;
    for group in order.chunk_by(|&a, &b| candidate_order(&state[a], &state[b], selection).is_eq()) {
        if group.len() == n {
            return utilities;
        }
        let end = start + group.len();
        let sum: f64 = weights[start..end].iter().sum();
        let utility = sum / total / group.len() as f64 - 1.0 / n as f64;
        for &i in group {
            utilities[i] = utility;
        }
        start = end;
    }
    utilities
}

/// The sampling factor excludes the common scale. Separable storage stays linear in d.
enum Shape {
    Full(DMatrix<f64>),
    Separable(DVector<f64>),
}

impl Shape {
    fn snapshot(&self) -> ArrayD<f64> {
        match self {
            Self::Full(matrix) => matrix_to_array(matrix).into_dyn(),
            Self::Separable(diagonal) => Array1::from_iter(diagonal.iter().copied()).into_dyn(),
        }
    }

    /// Apply the exponential update and return the new common scale.
    /// Internally each column of `draws` is one natural coordinate vector.
    fn adapt(
        &mut self,
        draws: &DMatrix<f64>,
        utilities: &DVector<f64>,
        sigma: f64,
        rate: f64,
    ) -> Option<f64> {
        let d = draws.nrows();
        let scale_gradient;
        match self {
            Self::Full(shape) => {
                let identity = DMatrix::identity(d, d);
                let gradient = scaled_columns(draws, utilities) * draws.transpose()
                    - utilities.sum() * &identity;
                scale_gradient = gradient.trace() / d as f64;
                let shape_gradient = gradient - scale_gradient * identity;
                // Exponentiate the symmetric gradient along its principal axes.
                let (eigenvalues, axes) = symmetric_eigensystem(&shape_gradient)?;
                let factors = eigenvalues.map(|value| (0.5 * rate * value).exp());
                *shape *= scaled_columns(&axes, &factors) * axes.transpose();
                if shape.iter().any(|x| !x.is_finite()) {
                    return None;
                }
            }
            Self::Separable(shape) => {
                // Removing the common log scale leaves the relative axis changes.
                let diagonal = draws.map(|z| z * z - 1.0) * utilities;
                scale_gradient = diagonal.sum() / d as f64;
                for (value, gradient) in shape.iter_mut().zip(diagonal.iter()) {
                    *value *= (0.5 * rate * (gradient - scale_gradient)).exp();
                    if !value.is_finite() || *value <= 0.0 {
                        return None;
                    }
                }
            }
        }
        let updated = sigma * (0.5 * rate * scale_gradient).exp();
        (updated.is_finite() && updated > 0.0).then_some(updated)
    }
}

/// Minimize a scalar objective with a natural evolution strategy.
///
/// Supply one initial row inside the continuous box. The residual callback is optional.
/// [`PopulationFeasibilityOptions`] controls ranking and retention of evaluated observations.
/// The progress callback receives each complete generation. Returning true stops the search.
/// No sampling, velocity or convergence callback applies to this search.
///
/// The result keeps the initial mean and the latest evaluated generation when requested.
/// A fixed box gives [`FeasiblePopulationStop::SamplesExhausted`] below the row limits.
/// A fixed box or a generation without finite merits can give
/// [`FeasiblePopulationStop::NoFiniteCandidate`]. No stop establishes optimality.
///
/// # Errors
///
/// Returns `InvalidInput` for nonfinite widths, an invalid initial row, integer variables,
/// invalid options, a skipped objective policy or unsupported callbacks. Callback errors
/// propagate. The objective must follow the configured nonfinite policy.
pub fn natural_evolution_strategy(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &NaturalEvolutionStrategyOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    use FeasiblePopulationStop as Stop;

    options.validate()?;
    validate_feasibility_options(feasibility, true)?;
    if callbacks.sampling.is_some()
        || callbacks.velocity_sampling.is_some()
        || callbacks.convergence.is_some()
    {
        return input_error("natural_evolution_strategy accepts only a progress callback");
    }
    if feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip {
        return input_error("natural_evolution_strategy requires an objective at every sample");
    }
    if !problem.integer_variables.is_empty() {
        return input_error("natural_evolution_strategy requires continuous variables");
    }
    let bounds = problem.bounds;
    validate_widths(bounds)?;
    let Some(initial) = initial.filter(|rows| rows.nrows() == 1) else {
        return input_error("natural_evolution_strategy requires exactly one initial design");
    };
    validate_initial(bounds, Some(initial), 1)?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let widths = bounds.lengths();
    let free: Vec<usize> = (0..bounds.dimension())
        .filter(|&j| widths[j] > 0.0)
        .collect();
    let d = free.len();
    let n = options
        .population_size
        .unwrap_or_else(|| 4 + (3.0 * (d.max(1) as f64).ln()) as usize);
    validate_matrix_size(n, bounds.dimension())?;
    if options.covariance == NaturalEvolutionCovariance::Full {
        validate_matrix_size(d, d)?;
    }
    let shared = PopulationOptions {
        population_size: n,
        max_iterations: options.max_iterations,
        max_evaluations: Some(options.max_evaluations),
        evaluation_ledger: options.evaluation_ledger.clone(),
        invalid_objective: options.invalid_objective,
        population_tolerance: None,
        retain_populations: options.retain_populations,
        history: options.history.clone(),
        ..Default::default()
    };
    let mut run = PhysicalPopulationRun::new(&shared, feasibility);
    run.initial_rng_state = copy_rng_state(&*rng);
    run.initial_plan = Some(initial.to_owned());
    let constrained = problem.constraints.is_some();
    if let Some(stop) = run.reserve_batch(1, constrained) {
        return Ok(run.finish(problem, vec![], vec![], stop));
    }
    let selection = feasibility.constraint_selection;
    let finite = |row: &FeasiblePopulationCandidate| row.merit.is_some_and(f64::is_finite);
    let initial_state = run.evaluate_rows(problem, &domain, initial)?;
    let mut state = initial_state.clone();
    run.selected_incumbent = Some(state[0].clone());
    if d == 0 {
        let counts = run.ledger.counts();
        let stop = if counts.total() >= options.max_evaluations || run.ledger.remaining() == Some(0)
        {
            Stop::MaxTotalEvaluations
        } else if constrained
            && feasibility
                .max_constraint_evaluations
                .is_some_and(|limit| counts.constraints >= limit)
        {
            Stop::MaxConstraintEvaluations
        } else if !finite(&state[0]) {
            Stop::NoFiniteCandidate
        } else {
            Stop::SamplesExhausted
        };
        return Ok(run.finish(problem, initial_state, state, stop));
    }

    let dimension = d as f64;
    let mut rate = (3.0 + dimension.ln()) / (5.0 * dimension.sqrt());
    if options.covariance == NaturalEvolutionCovariance::Full {
        rate *= 3.0 / dimension;
    }
    let mut mean = DVector::from_iterator(
        d,
        free.iter()
            .map(|&j| (initial[(0, j)] - bounds.lower()[j]) / widths[j]),
    );
    let mut sigma = options.initial_step_size;
    let mut distribution = None;
    let mut status = Stop::MaxIterations;
    'generations: for iteration in 1..=options.max_iterations {
        if let Some(stop) = run.reserve_batch(n, constrained) {
            status = stop;
            break;
        }
        let shape = distribution.get_or_insert_with(|| match options.covariance {
            NaturalEvolutionCovariance::Full => Shape::Full(DMatrix::identity(d, d)),
            NaturalEvolutionCovariance::Separable => {
                Shape::Separable(DVector::from_element(d, 1.0))
            }
        });
        let draws = DMatrix::from_fn(d, n, |_, _| standard_normal(rng));
        let steps = match &*shape {
            Shape::Full(matrix) => matrix * &draws,
            Shape::Separable(diagonal) => {
                DMatrix::from_fn(d, n, |i, j| diagonal[i] * draws[(i, j)])
            }
        };
        let mut points = Array2::from_shape_fn((n, bounds.dimension()), |(_, j)| initial[(0, j)]);
        for (i, &j) in free.iter().enumerate() {
            for row in 0..n {
                let sample = mean[i] + sigma * steps[(i, row)];
                if !sample.is_finite() {
                    status = Stop::NumericalError;
                    break 'generations;
                }
                // Only evaluation sees the reflected coordinates.
                let folded = sample.rem_euclid(2.0);
                let unit = folded.min(2.0 - folded);
                points[(row, j)] = (bounds.lower()[j] + widths[j] * unit)
                    .clamp(bounds.lower()[j], bounds.upper()[j]);
            }
        }
        state = run.evaluate_rows(problem, &domain, points.view())?;
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&a, &b| {
            finite(&state[b])
                .cmp(&finite(&state[a]))
                .then_with(|| candidate_order(&state[a], &state[b], selection))
        });
        let winner = &state[order[0]];
        if !finite(winner) {
            status = Stop::NoFiniteCandidate;
            break;
        }
        if run
            .selected_incumbent
            .as_ref()
            .is_none_or(|old| !finite(old) || candidate_better(winner, old, selection))
        {
            run.selected_incumbent = Some(winner.clone());
        }

        let utilities = rank_utilities(&state, &order, selection);
        let keep =
            options.history.algorithm_details && (options.history.retain || progress.is_some());
        let starting_shape = keep.then(|| shape.snapshot());
        let starting_sigma = sigma;
        let starting_mean = mean;
        mean = &starting_mean + sigma * (steps * &utilities);
        let Some(updated) = shape.adapt(&draws, &utilities, sigma, rate) else {
            status = Stop::NumericalError;
            break;
        };
        sigma = updated;
        if mean.iter().any(|v| !v.is_finite()) {
            status = Stop::NumericalError;
            break;
        }
        let details = starting_shape.map(|starting_shape_factor| {
            PopulationDetails::NaturalEvolutionStrategy(Box::new(
                NaturalEvolutionStrategyIteration {
                    free_indices: free.clone(),
                    natural_samples: matrix_to_array(&draws.transpose()),
                    utilities: Array1::from_iter(utilities.iter().copied()),
                    starting_mean: Array1::from_iter(starting_mean.iter().copied()),
                    mean: Array1::from_iter(mean.iter().copied()),
                    starting_step_size: starting_sigma,
                    step_size: sigma,
                    starting_shape_factor,
                    shape_factor: shape.snapshot(),
                },
            ))
        });
        if run.record(iteration, &state, details, &mut progress) {
            status = Stop::Stopped;
            break;
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}
