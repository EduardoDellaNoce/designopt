//! Controlled random search with local mutation (CRS2-LM) in a finite box.
//!
//! Price's controlled random search (1977, 1983) improves a population by replacing its
//! worst member. In n dimensions the best member and n other distinct rows form a random
//! simplex. Reflecting the last vertex v through the centroid c of the other vertices
//! gives c + (c - v). This explores the opposite side of the face containing the best member.
//!
//! When the reflection r fails to improve on the worst member, local mutation
//! (Kaelo and Ali, 2006) tries b + u * (b - r) around the best member b.
//! Each coordinate has an independent uniform multiplier u in [0, 1).
//! The step contracts as the population concentrates.
//!
//! Both trials undergo box projection and integer rounding. Projection can collapse
//! distinct trials to the same design. A finite merit ranks ahead of any rejection.
//! Among finite observations, [`ConstraintSelection`] defines the order.
//! Only a strict improvement replaces the worst row. The best member keeps its own
//! residuals. The method uses no derivatives. Concentration of the population proves
//! neither stationarity nor global optimality.
//!
//! # Examples
//!
//! ```
//! use designopt_core::DesignBox;
//! use designopt_point::population::{controlled_random_search, PopulationProblem};
//! use ndarray::{ArrayView1, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//! let bounds = DesignBox::new(array![0.0], array![1.0])?;
//! let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2));
//! let result = controlled_random_search(
//!     &mut PopulationProblem::new(&mut cost, &bounds),
//!     Some(array![[0.8]].view()), &mut ChaCha8Rng::seed_from_u64(3),
//!     &Default::default(), &Default::default(), &mut Default::default(), None,
//! )?;
//! assert!(result.objective_value.unwrap() < 1e-4);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ConstraintSelection, FeasiblePopulationCandidate, FeasiblePopulationProgressCallback,
    FeasiblePopulationResult, FeasiblePopulationStop, InfeasibleObjectiveEvaluation,
    InfeasibleSpreadPolicy, IntegerDomain, InvalidObjectivePolicy, PhysicalPopulationRun,
    PopulationCallbacks, PopulationDetails, PopulationFeasibilityOptions, PopulationHistoryOptions,
    PopulationOptions, PopulationProblem, candidate_order, copy_rng_state, initialize_physical,
    input_error, physical_points, rows_left, validate_feasibility_options, validate_history,
    validate_initial, validate_matrix_size, validate_widths,
};
use crate::accounting::EvaluationLedger;
use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use rand::{Rng, seq::index::sample};
use std::cmp::Ordering;

/// Controls for [`controlled_random_search()`].
#[derive(Clone, Debug)]
pub struct ControlledRandomSearchOptions {
    /// Number of members, at least n + 1 in n dimensions. Default `None` uses 10 * (n + 1).
    /// Tradeoff: a smaller population costs fewer initial evaluations but can miss a basin.
    pub population_size: Option<usize>,
    /// Maximum number of simplex reflections. Default 1000. Zero evaluates only the initial rows.
    pub max_iterations: usize,
    /// Maximum combined objective and constraint rows, including initialization. Default 100000.
    /// Zero admits no observations.
    pub max_evaluations: usize,
    /// Ledger shared with other calls. Its spent rows count toward the cap.
    /// Default `None` starts a fresh ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Iteration retention. The default keeps all records with population and trial details.
    pub history: PopulationHistoryOptions,
}

impl Default for ControlledRandomSearchOptions {
    fn default() -> Self {
        Self {
            population_size: None,
            max_iterations: 1000,
            max_evaluations: 100_000,
            evaluation_ledger: None,
            history: PopulationHistoryOptions::default(),
        }
    }
}

impl ControlledRandomSearchOptions {
    /// Check the controls that do not depend on the box dimension.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for fewer than two members or a zero history stride or limit.
    pub fn validate(&self) -> Result<()> {
        if self.population_size.is_some_and(|size| size < 2) {
            return input_error("population_size must be at least two");
        }
        validate_history(&self.history)
    }
}

/// One random simplex and its trials in physical coordinates.
#[derive(Clone, Debug)]
pub struct ControlledRandomSearchIteration {
    /// Population before this step, even in a thinned history.
    pub starting_population: Array2<f64>,
    /// Row indices in `starting_population`, best first and reflected vertex last.
    pub simplex_indices: Vec<usize>,
    /// Index of the member that both trials must beat.
    pub worst_index: usize,
    /// Projected reflection followed by the local mutation if needed, one design per row.
    pub trials: Array2<f64>,
    /// Merits in trial order. Positive infinity marks a rejection.
    pub trial_objectives: Vec<f64>,
    /// Selection excesses in trial order. Scalar merit selection uses zero.
    pub trial_constraint_excess: Vec<f64>,
    /// True when the last trial replaced the worst member.
    pub accepted: bool,
}

/// Compare finite merits first, even if a rejected design has smaller constraint excess.
fn order(
    a: &FeasiblePopulationCandidate,
    b: &FeasiblePopulationCandidate,
    selection: ConstraintSelection,
) -> Ordering {
    b.merit
        .is_some_and(f64::is_finite)
        .cmp(&a.merit.is_some_and(f64::is_finite))
        .then_with(|| candidate_order(a, b, selection))
}

/// Return the first best and last worst row, matching a stable sort on the current rows.
fn extremes(
    state: &[FeasiblePopulationCandidate],
    selection: ConstraintSelection,
) -> (usize, usize) {
    let (mut best, mut worst) = (0, 0);
    for i in 1..state.len() {
        if order(&state[i], &state[best], selection).is_lt() {
            best = i;
        }
        if !order(&state[i], &state[worst], selection).is_lt() {
            worst = i;
        }
    }
    (best, worst)
}

/// Minimize a scalar objective by controlled random search with local mutation.
///
/// The finite box must have finite widths. Each row of `initial` supplies one member.
/// Missing rows use uniform samples from `rng` or the optional population sampler.
/// `feasibility` sets constraint selection, merit terms, integer projection, the constraint
/// budget and evaluation retention. The method evaluates every trial, including repeats.
/// Positive infinity rejects a trial. A short budget admits the prefix of complete observations.
/// With none, the first planned point has no value and qualification is unavailable.
///
/// `progress` receives every completed iteration. A true return requests a stop.
/// A denied mutation leaves the iteration incomplete. Only a budget or the callback stops
/// the search. Neither stop certifies an optimum. The result keeps the selected observation
/// even when an earlier observation tied it or a rejected observation had lower violation.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, integer domains, or starting rows.
/// The population must hold the simplex and all starting rows. Spread stops, custom convergence,
/// velocity sampling, skipping infeasible objectives and reusing equal designs are unsupported.
/// Callback errors propagate. Invalid callback values produce an evaluation error.
pub fn controlled_random_search(
    problem: &mut PopulationProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &ControlledRandomSearchOptions,
    feasibility: &PopulationFeasibilityOptions,
    callbacks: &mut PopulationCallbacks<'_>,
    mut progress: Option<&mut FeasiblePopulationProgressCallback<'_>>,
) -> Result<FeasiblePopulationResult> {
    options.validate()?;
    validate_feasibility_options(feasibility, true)?;
    if feasibility.infeasible_spread != InfeasibleSpreadPolicy::ContinueSearch {
        return input_error("controlled random search has no population spread stop");
    }
    if callbacks.convergence.is_some() || callbacks.velocity_sampling.is_some() {
        return input_error(
            "controlled random search supports only the sampling callback and progress",
        );
    }
    if feasibility.reuse_equal_designs
        || feasibility.infeasible_objective == InfeasibleObjectiveEvaluation::Skip
    {
        return input_error("controlled random search requires fresh, complete observations");
    }
    let dimension = problem.bounds.dimension();
    let size = options.population_size.unwrap_or(10 * (dimension + 1));
    if size <= dimension {
        return input_error("population_size must exceed the number of variables");
    }
    validate_widths(problem.bounds)?;
    validate_initial(problem.bounds, initial, size)?;
    let domain = IntegerDomain::new(problem, feasibility.integer_projection)?;
    let selection = feasibility.constraint_selection;

    // Plan only the prefix that fits. Reserve objective and constraint rows together.
    let constrained = problem.constraints.is_some();
    let ledger = options.evaluation_ledger.as_ref();
    let spent = ledger.map(EvaluationLedger::counts).unwrap_or_default();
    let remaining = options.max_evaluations.saturating_sub(spent.total()).min(
        ledger
            .and_then(EvaluationLedger::remaining)
            .unwrap_or(usize::MAX),
    );
    let capacity = if constrained {
        (remaining / 2).min(rows_left(
            feasibility.max_constraint_evaluations,
            spent.constraints,
        ))
    } else {
        remaining
    };
    let count = size.min(capacity).max(1);
    validate_matrix_size(count, dimension)?;
    let controls = PopulationOptions {
        population_size: count,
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
    let prefix = initial.map(|rows| {
        let length = count.min(rows.nrows());
        rows.slice_axis_move(Axis(0), Slice::from(..length))
    });
    let (mut state, initial_stop) =
        initialize_physical(problem, prefix, rng, &domain, &mut run, callbacks)?;
    let initial_state = state.clone();
    if state.is_empty() {
        return Ok(run.finish(
            problem,
            initial_state,
            state,
            initial_stop.expect("initial batch denied"),
        ));
    }
    let (mut best, mut worst) = extremes(&state, selection);
    run.selected_incumbent = Some(state[best].clone());
    if count < size {
        let stop = run
            .budget_stop(1, constrained)
            .unwrap_or(FeasiblePopulationStop::MaxTotalEvaluations);
        return Ok(run.finish(problem, initial_state, state, stop));
    }

    let mut status = FeasiblePopulationStop::MaxIterations;
    for iteration in 1..=options.max_iterations {
        if let Some(stop) = run.reserve_batch(1, constrained) {
            status = stop;
            break;
        }
        // Draw distinct indices from a range that skips the best row.
        let mut simplex = vec![best];
        for index in sample(rng, size - 1, dimension) {
            simplex.push(index + usize::from(index >= best));
        }
        let face = &simplex[..dimension];
        let vertex = &state[simplex[dimension]].point;
        let reflection = Array1::from_shape_fn(dimension, |j| {
            let coordinates = face.iter().map(|&i| state[i].point[j]);
            let mut center = coordinates.clone().sum::<f64>() / dimension as f64;
            if !center.is_finite() {
                // The sum can overflow even though the mean fits.
                let scale = coordinates.clone().map(f64::abs).fold(1.0, f64::max);
                center = scale * (coordinates.map(|x| x / scale).sum::<f64>() / dimension as f64);
            }
            (center + (center - vertex[j]))
                .clamp(problem.bounds.lower()[j], problem.bounds.upper()[j])
        });
        let reflected = domain.project(reflection.view(), problem.bounds)?;
        let mut trials = vec![run.evaluate(problem, &domain, reflected)?];
        let improves = |trial: &FeasiblePopulationCandidate| {
            trial.merit.is_some_and(f64::is_finite)
                && order(trial, &state[worst], selection).is_lt()
        };
        let mut accepted = improves(&trials[0]);
        if !accepted {
            if let Some(stop) = run.reserve_batch(1, constrained) {
                status = stop;
                break;
            }
            // Reflect the failed trial through the best point, contracting each axis independently.
            let mutation = Array1::from_shape_fn(dimension, |j| {
                let b = state[best].point[j];
                (b + rng.random::<f64>() * (b - trials[0].point[j]))
                    .clamp(problem.bounds.lower()[j], problem.bounds.upper()[j])
            });
            let mutated = domain.project(mutation.view(), problem.bounds)?;
            let trial = run.evaluate(problem, &domain, mutated)?;
            accepted = improves(&trial);
            trials.push(trial);
        }

        let details = options.history.algorithm_details.then(|| {
            PopulationDetails::ControlledRandomSearch(Box::new(ControlledRandomSearchIteration {
                starting_population: physical_points(&state, dimension),
                simplex_indices: simplex,
                worst_index: worst,
                trials: physical_points(&trials, dimension),
                trial_objectives: trials
                    .iter()
                    .map(|trial| trial.merit.expect("evaluated merit"))
                    .collect(),
                trial_constraint_excess: trials
                    .iter()
                    .map(|trial| match selection {
                        ConstraintSelection::FeasibleFirst => trial.violation,
                        ConstraintSelection::ScalarMerit => 0.0,
                    })
                    .collect(),
                accepted,
            }))
        });
        if accepted {
            state[worst] = trials.pop().expect("at least the reflection was evaluated");
            (best, worst) = extremes(&state, selection);
            run.selected_incumbent = Some(state[best].clone());
        }
        if run.record(iteration, &state, details, &mut progress) {
            status = FeasiblePopulationStop::Stopped;
            break;
        }
    }
    Ok(run.finish(problem, initial_state, state, status))
}
