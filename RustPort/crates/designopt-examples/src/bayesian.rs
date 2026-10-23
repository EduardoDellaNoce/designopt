//! Compose native Gaussian-process fitting and bounded acquisition search for expensive point optimization.
//! Only physically evaluated, feasible observations can become the returned incumbent.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use designopt_surrogate::{
    AcquisitionOptimizationResult, AcquisitionOptimizerOptions, GaussianProcessFitDiagnostics,
    GaussianProcessOptions, GaussianProcessSurrogate, OptimizationDirection, Prediction,
    TrainableModel, UncertaintyKind, expected_improvement, normal_cdf, optimize_acquisition,
};
use ndarray::{Array1, Array2, ArrayView2};
use rand::Rng;

/// Separate scientific budgets and explicit numerical choices for Bayesian point search.
#[derive(Debug, Clone)]
pub struct BayesianPointOptions {
    /// Maximum sequential proposal rounds after initialization. Zero keeps initial observations only.
    pub maximum_rounds: usize,
    /// Hard total expensive callback-row cap, including supplied initial designs.
    pub physical_row_budget: usize,
    /// Hard cap on calls to the Gaussian-process `fit` method. Each fit can perform several likelihood trials.
    pub fit_budget: usize,
    /// Hard cap on acquisition predictor rows. Each row predicts all declared response channels together.
    pub acquisition_row_budget: usize,
    /// Positive number of randomized bounded starts per acquisition search.
    pub acquisition_starts: usize,
    /// Bounded coordinate-search controls. The remaining query budget can reduce this iteration allowance.
    pub acquisition: AcquisitionOptimizerOptions,
    /// Native Gaussian-process fitting controls, including its independent likelihood-search limits.
    pub model: GaussianProcessOptions,
    /// Consistent predictive deviation convention for objective improvement and residual feasibility.
    pub uncertainty_kind: UncertaintyKind,
    /// Finite nonnegative absolute inequality tolerance. Residuals at or below it satisfy the requirement.
    pub inequality_tolerance: f64,
    /// Finite nonnegative objective improvement required by expected improvement.
    pub exploration: f64,
    /// Retain proposal-search evidence and fitting diagnostics. Detailed likelihood history uses `model.retain_history`.
    pub retain_history: bool,
}

impl Default for BayesianPointOptions {
    /// Use 12 proposal rounds with independent limits of 16 physical rows, 12 fit calls, and 4000 predictor rows.
    fn default() -> Self {
        Self {
            maximum_rounds: 12,
            physical_row_budget: 16,
            fit_budget: 12,
            acquisition_row_budget: 4000,
            acquisition_starts: 4,
            acquisition: AcquisitionOptimizerOptions {
                maximum_iterations: 40,
                ..Default::default()
            },
            model: GaussianProcessOptions::default(),
            uncertainty_kind: UncertaintyKind::Latent,
            inequality_tolerance: 0.0,
            exploration: 0.0,
            retain_history: false,
        }
    }
}

/// Why Bayesian search stopped. None of these signals certifies a local or global optimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayesianStop {
    /// Every requested sequential round completed.
    RoundLimit,
    /// No further expensive response row fits its independent budget.
    PhysicalBudget,
    /// Another model fit would exceed the fit-call budget. Earlier physical evidence remains available.
    FitBudget,
    /// No further acquisition start fits the predictor-row budget.
    AcquisitionBudget,
    /// The bounded proposal search supplied no novel design within its declared finite search.
    NoNovelDesigns,
}

/// One actual expensive observation, with an objective and declared physical inequality residuals.
#[derive(Debug, Clone)]
pub struct BayesianObservation {
    /// Finite coordinates inside the supplied box.
    pub point: Array1<f64>,
    /// Finite scalar to minimize.
    pub objective: f64,
    /// Finite residuals. Empty means no general inequalities.
    pub inequalities: Array1<f64>,
    /// Actual residual classification under the supplied absolute tolerance.
    pub feasible: bool,
}

/// Acquisition purpose. Objective improvement is used only after actual feasible evidence exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayesianAcquisition {
    /// Maximize modeled joint inequality satisfaction before a feasible incumbent exists.
    SeekFeasibility,
    /// Maximize expected objective improvement multiplied by modeled inequality satisfaction.
    ExpectedFeasibleImprovement,
}

/// Optional evidence from one completed proposal-and-physical-evaluation round.
#[derive(Debug, Clone)]
pub struct BayesianIteration {
    /// Zero-based index of the new actual observation.
    pub observation: usize,
    /// Incumbent used to define expected improvement, or None during feasibility search.
    pub prior_feasible_incumbent: Option<usize>,
    /// Which acquisition formula selected this proposal.
    pub acquisition_kind: BayesianAcquisition,
    /// Actual bounded local search evidence, including any nonconverged iteration-limited proposals.
    pub search: AcquisitionOptimizationResult,
    /// Elapsed wall time since the entire workflow began, in seconds.
    pub elapsed_seconds: f64,
}

/// Physical evidence and separate work counters from native Bayesian point search.
#[derive(Debug, Clone)]
pub struct BayesianPointResult {
    /// Every actual evaluated observation, including physically infeasible designs.
    pub observations: Vec<BayesianObservation>,
    /// Index of the best actual feasible observation. None means no feasible observation was obtained.
    pub best_feasible: Option<usize>,
    /// Actual expensive response rows, including initialization.
    pub physical_rows: usize,
    /// Actual calls to the surrogate fit method. A call can include several likelihood trials and a fallback.
    pub model_fits: usize,
    /// Actual covariance likelihood evaluations, including failed primary trials before a successful fallback.
    pub likelihood_evaluations: usize,
    /// Successful fits that used the explicitly configured reduced-model fallback after a numerical primary failure.
    pub fitting_fallbacks: usize,
    /// Actual acquisition predictor rows, independent of physical work.
    pub acquisition_rows: usize,
    /// Actual bounded acquisition optimizer calls.
    pub acquisition_searches: usize,
    /// Ordinary stop reason. An incumbent can survive any budget stop.
    pub termination: BayesianStop,
    /// Optional proposal evidence. Physical observations are always retained for truthful incumbent selection.
    pub history: Option<Vec<BayesianIteration>>,
    /// Optional diagnostics from every completed fit, including primary failures, fallback use, and fitting termination.
    pub fit_diagnostics: Option<Vec<GaussianProcessFitDiagnostics>>,
    /// Full elapsed wall time in seconds.
    pub elapsed_seconds: f64,
}

impl BayesianPointResult {
    /// Return the best actual physically feasible observation, or None when one has not been observed.
    pub fn incumbent(&self) -> Option<&BayesianObservation> {
        self.best_feasible.map(|index| &self.observations[index])
    }
}

/// Minimize a finite expensive scalar while observing a fixed number of finite inequality residuals.
///
/// `evaluate` receives finite box-contained rows. It returns one row per design, with objective first, then inequalities.
/// The output width is `1 + inequality_count`. Every value must be finite. Equalities are outside this workflow's contract.
/// `initial` supplies at least one finite bounded design. Exact duplicates are removed before model evaluation.
/// A short physical-row budget admits only a prefix. Zero budgets keep truthful earlier observations and optional incumbents.
/// Return all actual observations, their best feasible member, separate work counts, termination, and optional diagnostics.
///
/// Fit one multi-output Gaussian process to the objective and physical residual observations after each new response batch.
/// Without a feasible incumbent, maximize the modeled joint probability of satisfying inequalities.
/// Once one exists, multiply expected objective improvement by that modeled probability.
/// All acquisition channels use the same declared latent or response deviation convention.
/// Marginal Gaussian feasibility probabilities are multiplied under a conditional output-independence assumption.
/// This probability and the kernel uncertainty are model assumptions, not physical feasibility certificates.
///
/// Bounded coordinate searches use several randomized starts. They can miss a better acquisition location.
/// A conservative work preflight reduces search iterations before a predictor-row budget could be exceeded.
/// Reject repeated proposed coordinates. Only a new physical response can update the incumbent.
/// Search termination and fitted uncertainty do not establish optimality or feasibility at unsampled designs.
pub fn bayesian_point<F, R>(
    mut evaluate: F,
    bounds: &DesignBox,
    initial: ArrayView2<'_, f64>,
    inequality_count: usize,
    options: &BayesianPointOptions,
    rng: &mut R,
) -> Result<BayesianPointResult>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    R: Rng,
{
    if initial.nrows() == 0
        || initial.ncols() != bounds.dimension()
        || initial.iter().any(|value| !value.is_finite())
        || !bounds.contains(initial)?.iter().all(|value| *value)
        || options.acquisition_starts == 0
        || bounds.lengths().iter().any(|width| !width.is_finite())
        || !options.acquisition.initial_step.is_finite()
        || options.acquisition.initial_step <= 0.0
        || options.acquisition.initial_step > 1.0
        || !options.acquisition.step_tolerance.is_finite()
        || options.acquisition.step_tolerance <= 0.0
        || !options.inequality_tolerance.is_finite()
        || options.inequality_tolerance < 0.0
        || !options.exploration.is_finite()
        || options.exploration < 0.0
    {
        return Err(DesignOptError::InvalidInput("Bayesian search requires finite nonempty bounded initial rows, representable box widths, valid positive acquisition controls, and nonnegative finite tolerances".into()));
    }
    let response_width = inequality_count
        .checked_add(1)
        .ok_or_else(|| DesignOptError::InvalidInput("Bayesian response width overflowed".into()))?;
    let started = Instant::now();
    let mut result = BayesianPointResult {
        observations: Vec::new(),
        best_feasible: None,
        physical_rows: 0,
        model_fits: 0,
        likelihood_evaluations: 0,
        fitting_fallbacks: 0,
        acquisition_rows: 0,
        acquisition_searches: 0,
        termination: BayesianStop::RoundLimit,
        history: options.retain_history.then(Vec::new),
        fit_diagnostics: options.retain_history.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    let mut initial_points = Vec::new();
    for point in initial.rows() {
        if initial_points.len() == options.physical_row_budget {
            break;
        }
        if !initial_points
            .iter()
            .any(|previous: &Array1<f64>| previous.view() == point)
        {
            initial_points.push(point.to_owned());
        }
    }
    if !initial_points.is_empty() {
        let samples = Array2::from_shape_fn(
            (initial_points.len(), bounds.dimension()),
            |(row, column)| initial_points[row][column],
        );
        observe(
            &mut evaluate,
            samples.view(),
            response_width,
            options.inequality_tolerance,
            &mut result,
        )?;
    }
    let free = bounds
        .lengths()
        .iter()
        .filter(|width| **width > 0.0)
        .count();
    for _ in 0..options.maximum_rounds {
        if result.physical_rows == options.physical_row_budget {
            result.termination = BayesianStop::PhysicalBudget;
            break;
        }
        if result.model_fits == options.fit_budget {
            result.termination = BayesianStop::FitBudget;
            break;
        }
        let remaining = options
            .acquisition_row_budget
            .saturating_sub(result.acquisition_rows);
        if remaining == 0 {
            result.termination = BayesianStop::AcquisitionBudget;
            break;
        }
        let Some(starts) = novel_starts(
            bounds,
            options.acquisition_starts.min(remaining),
            &result.observations,
            rng,
        )?
        else {
            result.termination = BayesianStop::NoNovelDesigns;
            break;
        };
        let samples = Array2::from_shape_fn(
            (result.observations.len(), bounds.dimension()),
            |(row, column)| result.observations[row].point[column],
        );
        let responses = Array2::from_shape_fn(
            (result.observations.len(), response_width),
            |(row, column)| {
                if column == 0 {
                    result.observations[row].objective
                } else {
                    result.observations[row].inequalities[column - 1]
                }
            },
        );
        let mut model = GaussianProcessSurrogate::new(options.model.clone());
        result.model_fits += 1;
        model.fit(samples.view(), responses.view())?;
        let fitting = model
            .diagnostics
            .as_ref()
            .expect("a successful native Gaussian-process fit retains diagnostics");
        result.likelihood_evaluations += fitting.likelihood_evaluations;
        result.fitting_fallbacks += usize::from(fitting.used_fallback);
        if let Some(diagnostics) = &mut result.fit_diagnostics {
            diagnostics.push(fitting.clone());
        }
        let prior_incumbent = result.best_feasible;
        let incumbent_value = result.incumbent().map(|observation| observation.objective);
        let kind = if incumbent_value.is_some() {
            BayesianAcquisition::ExpectedFeasibleImprovement
        } else {
            BayesianAcquisition::SeekFeasibility
        };
        let per_iteration = 2usize
            .checked_mul(free)
            .and_then(|value| value.checked_mul(starts.nrows()))
            .ok_or_else(|| {
                DesignOptError::InvalidInput("acquisition work preflight overflowed".into())
            })?;
        let mut search_options = options.acquisition.clone();
        if let Some(iterations_allowed) = (remaining - starts.nrows()).checked_div(per_iteration) {
            search_options.maximum_iterations =
                search_options.maximum_iterations.min(iterations_allowed);
        }
        search_options.retain_history = options.retain_history;
        let mut predictor_rows = 0usize;
        result.acquisition_searches += 1;
        let search = optimize_acquisition(
            |queries| {
                if queries.nrows() > remaining.saturating_sub(predictor_rows) {
                    return Err(DesignOptError::Numerical(
                        "acquisition optimizer exceeded its preflight row allowance".into(),
                    ));
                }
                predictor_rows += queries.nrows();
                let prediction =
                    model.predict_with_uncertainty(queries, options.uncertainty_kind)?;
                let probability = modeled_feasibility(&prediction, options.inequality_tolerance)?;
                if let Some(best) = incumbent_value {
                    Ok(expected_improvement(
                        &prediction,
                        0,
                        best,
                        options.exploration,
                        OptimizationDirection::Minimize,
                    )? * probability)
                } else {
                    Ok(probability)
                }
            },
            bounds,
            starts.view(),
            &search_options,
        )?;
        result.acquisition_rows += predictor_rows;
        let selected = (0..search.designs.nrows())
            .filter(|&row| {
                !result
                    .observations
                    .iter()
                    .any(|observation| observation.point.view() == search.designs.row(row))
            })
            .max_by(|&first, &second| {
                search.acquisition[first].total_cmp(&search.acquisition[second])
            });
        let Some(selected) = selected else {
            result.termination = BayesianStop::NoNovelDesigns;
            break;
        };
        let proposal = search
            .designs
            .row(selected)
            .to_owned()
            .insert_axis(ndarray::Axis(0));
        observe(
            &mut evaluate,
            proposal.view(),
            response_width,
            options.inequality_tolerance,
            &mut result,
        )?;
        if let Some(history) = &mut result.history {
            history.push(BayesianIteration {
                observation: result.observations.len() - 1,
                prior_feasible_incumbent: prior_incumbent,
                acquisition_kind: kind,
                search,
                elapsed_seconds: started.elapsed().as_secs_f64(),
            });
        }
    }
    if result.observations.is_empty() {
        result.termination = BayesianStop::PhysicalBudget;
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Evaluate a bounded batch and retain every finite response row before updating its feasible incumbent.
/// Return an evaluation error for a changed width, wrong row count, or nonfinite scalar/residual response.
fn observe<F>(
    evaluate: &mut F,
    samples: ArrayView2<'_, f64>,
    width: usize,
    tolerance: f64,
    result: &mut BayesianPointResult,
) -> Result<()>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
{
    result.physical_rows += samples.nrows();
    let responses = evaluate(samples)?;
    if responses.dim() != (samples.nrows(), width)
        || responses.iter().any(|value| !value.is_finite())
    {
        return Err(DesignOptError::Evaluation("Bayesian response rows require a finite objective followed by the declared finite inequality residuals".into()));
    }
    for (point, response) in samples.rows().into_iter().zip(responses.rows()) {
        let inequalities = Array1::from_iter(response.iter().skip(1).copied());
        let feasible = inequalities.iter().all(|residual| *residual <= tolerance);
        let index = result.observations.len();
        let objective = response[0];
        if feasible
            && result
                .incumbent()
                .is_none_or(|old| objective < old.objective)
        {
            result.best_feasible = Some(index);
        }
        result.observations.push(BayesianObservation {
            point: point.to_owned(),
            objective,
            inequalities,
            feasible,
        });
    }
    Ok(())
}

/// Produce at most `count` distinct unobserved starts using at most 32 finite uniform proposal batches.
/// A failed finite novelty search returns None. It does not prove a nontrivial continuous domain is exhausted.
fn novel_starts(
    bounds: &DesignBox,
    count: usize,
    observed: &[BayesianObservation],
    rng: &mut impl Rng,
) -> Result<Option<Array2<f64>>> {
    let mut points: Vec<Array1<f64>> = Vec::new();
    for _ in 0..32 {
        for point in sample_box(bounds, count, rng)?.rows() {
            if !observed
                .iter()
                .any(|observation| observation.point.view() == point)
                && !points.iter().any(|old| old.view() == point)
            {
                points.push(point.to_owned());
                if points.len() == count {
                    break;
                }
            }
        }
        if points.len() == count {
            break;
        }
    }
    Ok((!points.is_empty()).then(|| {
        Array2::from_shape_fn((points.len(), bounds.dimension()), |(row, column)| {
            points[row][column]
        })
    }))
}

/// Multiply marginal Gaussian inequality-satisfaction probabilities using the same supplied predictive deviation convention.
/// Zero deviations give deterministic inclusive labels. The result is a model acquisition weight, not physical evidence.
fn modeled_feasibility(prediction: &Prediction, tolerance: f64) -> Result<Array1<f64>> {
    let deviation = prediction.standard_deviation.as_ref().ok_or_else(|| {
        DesignOptError::Numerical(
            "Bayesian feasibility acquisition needs predictive deviations".into(),
        )
    })?;
    Ok(Array1::from_shape_fn(prediction.mean.nrows(), |row| {
        (1..prediction.mean.ncols())
            .map(|column| {
                if deviation[(row, column)] == 0.0 {
                    f64::from(prediction.mean[(row, column)] <= tolerance)
                } else {
                    normal_cdf(
                        (tolerance - prediction.mean[(row, column)]) / deviation[(row, column)],
                    )
                }
            })
            .product()
    }))
}
