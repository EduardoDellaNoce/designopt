//! Use native differential evolution through the owned compensation objective.
//!
//! In solution-compensation spaces, each fixed A-space design needs a B-space (compensation) design that makes the
//! complete design valid. The SSO crate searches the B-space with a local method by default.
//! [`GlobalCompensationOptimizer`] replaces it with a population search, differential evolution, which can reach
//! valid designs that a local search started at one point misses.
//!
//! Differential evolution ranks members by one scalar. The adapter maps each candidate to a scalar in three
//! disjoint bands: valid candidates first, then physically feasible candidates, then physically infeasible ones.
//! Inside the two feasible bands the scalar ranks the performance score; inside the infeasible band it ranks the
//! physical violation. The arctangent bounds each score, so a large score cannot move a candidate into another
//! band; equal bounded scores can tie in the replacement rule. Independently of the scalar, the adapter keeps the
//! best candidate under the complete order: validity, physical feasibility, physical violation when both are
//! infeasible, then performance. It returns that candidate.
//!
//! A finite population can miss narrow or disconnected sets of valid designs. More population work can improve
//! discovery without guaranteeing it.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::Cell, cmp::Ordering, time::Instant};

use designopt_core::Result;
use designopt_core::{DesignBox, DesignOptError};
use designopt_point::population::{
    DifferentialEvolutionOptions, PopulationResult, PopulationStop, differential_evolution,
};
use designopt_sso::evaluation::{
    CompensationCandidate, CompensationObjective, CompensationOptimizer, CompensationSearchResult,
    CompensationSearchTermination,
};
use ndarray::{Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Settings of [`GlobalCompensationOptimizer`]. The SSO crate keeps its local default; this policy applies only
/// where a caller installs the adapter.
#[derive(Debug, Clone)]
pub struct GlobalCompensationOptions {
    /// Differential-evolution settings, including its own objective-call budget. Default: 24 members, 40
    /// generations, at most 2000 objective calls, no population tolerance, and the other library defaults.
    pub global: DifferentialEvolutionOptions,
    /// Initial population rows in B-space coordinates, inside the bounds. Missing members use the sampler of the
    /// point solver. Default `None`: the `initial` design is the one given row, and the sampler draws the other
    /// members.
    pub initial_population: Option<Array2<f64>>,
    /// Seed of a new generator for each fixed A-space design, so paired comparisons repeat. Default 0.
    pub seed: u64,
    /// Request a stop at the next generation callback after a valid design is found. A valid `initial`
    /// design skips the population search. False keeps searching for a better margin. Default true.
    pub stop_when_valid: bool,
    /// Retain the population result and its configured histories in
    /// [`GlobalCompensationDiagnostics::global_result`]. The work counts are always kept. Default false.
    pub retain_diagnostics: bool,
}

impl Default for GlobalCompensationOptions {
    /// Return the settings that the field docs of [`GlobalCompensationOptions`] state.
    fn default() -> Self {
        let mut global = DifferentialEvolutionOptions::default();
        global.population.population_size = 24;
        global.population.max_iterations = 40;
        global.population.max_evaluations = Some(2000);
        global.population.population_tolerance = None;
        Self {
            global,
            initial_population: None,
            seed: 0,
            stop_when_valid: true,
            retain_diagnostics: false,
        }
    }
}

/// Work of the latest optimizer call.
///
/// The counts are requests to the objective. The SSO compensation search counts the model rows that it admits.
#[derive(Debug, Clone)]
pub struct GlobalCompensationDiagnostics {
    /// Calls through `CompensationObjective`, including memoized requests when deterministic reuse is enabled.
    pub oracle_requests: usize,
    /// Objective calls of differential evolution. Each one is also a `CompensationObjective` request.
    pub global_objective_calls: usize,
    /// Completed differential-evolution generations.
    pub global_generations: usize,
    /// Stop reason of differential evolution. `None` when the search did not run (a valid `initial` design with
    /// [`GlobalCompensationOptions::stop_when_valid`]) or when an error interrupted it.
    pub global_stop: Option<PopulationStop>,
    /// Whether the call returned a design. This does not establish optimality.
    pub completed: bool,
    /// Wall-clock seconds of the whole call.
    pub elapsed_seconds: f64,
    /// Population result and history, with the retention settings of [`GlobalCompensationOptions::global`].
    /// `None` without [`GlobalCompensationOptions::retain_diagnostics`].
    pub global_result: Option<PopulationResult>,
}

/// Differential-evolution search of the B-space for the SSO compensation search ([module](self)).
#[derive(Debug, Clone, Default)]
pub struct GlobalCompensationOptimizer {
    /// Population, initialization, and retention settings.
    pub options: GlobalCompensationOptions,
    /// Work of the latest optimizer call, also of a failed call. `None` before the first call.
    pub diagnostics: Option<GlobalCompensationDiagnostics>,
}

/// Count the requests and keep the best candidate, without a cache and without a second model call.
struct TrackedObjective<'a> {
    inner: &'a mut dyn CompensationObjective,
    requests: usize,
    best: Option<CompensationCandidate>,
}

impl CompensationObjective for TrackedObjective<'_> {
    /// Evaluate one B-space design and keep the candidate when it is better under the complete order.
    /// An evaluation error propagates unchanged.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<CompensationCandidate> {
        self.requests += 1;
        let candidate = self.inner.evaluate(point)?;
        if self
            .best
            .as_ref()
            .is_none_or(|old| compare_candidates(&candidate, old) == Ordering::Less)
        {
            self.best = Some(candidate.clone());
        }
        Ok(candidate)
    }
}

impl CompensationOptimizer for GlobalCompensationOptimizer {
    /// Search the bounded finite B-space with differential evolution and return the best evaluated candidate.
    ///
    /// `initial` and the population rows use the B-space coordinate order. The ranking follows the
    /// [module](self). The SSO compensation search resolves the returned design and runs its configured final
    /// verification. Set `CompensationOptions.selection_policy = PhysicalViolationThenPerformance` so that its
    /// ranking matches this adapter. The termination is always `CustomReturned`.
    ///
    /// # Errors
    ///
    /// A model error propagates unchanged; the errors of `differential_evolution`.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
    ) -> Result<CompensationSearchResult> {
        let started = Instant::now();
        let mut diagnostics = GlobalCompensationDiagnostics {
            oracle_requests: 0,
            global_objective_calls: 0,
            global_generations: 0,
            global_stop: None,
            completed: false,
            elapsed_seconds: 0.0,
            global_result: None,
        };
        let mut tracked = TrackedObjective {
            inner: objective,
            requests: 0,
            best: None,
        };
        let stop_when_valid = self.options.stop_when_valid;
        let outcome = (|| -> Result<CompensationSearchResult> {
            let initial_evidence = tracked.evaluate(initial)?;
            if stop_when_valid && initial_evidence.valid {
                return Ok(CompensationSearchResult {
                    design: initial_evidence.design,
                    termination: CompensationSearchTermination::CustomReturned,
                    iterations: 0,
                });
            }
            let fallback_population = initial.to_owned().insert_axis(ndarray::Axis(0));
            let population = self
                .options
                .initial_population
                .as_ref()
                .unwrap_or(&fallback_population);
            let mut options = self.options.global.clone();
            if !self.options.retain_diagnostics {
                options.population.retain_populations = false;
                options.population.history.retain = false;
            }
            let found_valid = Cell::new(false);
            let mut model_failure: Option<DesignOptError> = None;
            let global = {
                let mut scalar = |point: ArrayView1<'_, f64>| {
                    diagnostics.global_objective_calls += 1;
                    match tracked.evaluate(point) {
                        Ok(candidate) => {
                            found_valid.set(found_valid.get() || candidate.valid);
                            Ok(population_rank(&candidate))
                        }
                        Err(error) => {
                            model_failure = Some(error.clone());
                            Err(error)
                        }
                    }
                };
                let mut progress = |_record: &designopt_point::population::PopulationIteration| {
                    stop_when_valid && found_valid.get()
                };
                differential_evolution(
                    &mut scalar,
                    bounds,
                    Some(population.view()),
                    &mut ChaCha8Rng::seed_from_u64(self.options.seed),
                    &options,
                    Some(&mut progress),
                )
            };
            if let Some(failure) = model_failure {
                return Err(failure);
            }
            let global = global?;
            diagnostics.global_stop = Some(global.status);
            diagnostics.global_generations = global.n_iterations;
            if self.options.retain_diagnostics {
                diagnostics.global_result = Some(global.clone());
            }
            let best = tracked
                .best
                .as_ref()
                .expect("owned evidence exists after all searches");
            Ok(CompensationSearchResult {
                design: best.design.clone(),
                termination: CompensationSearchTermination::CustomReturned,
                iterations: global.n_iterations,
            })
        })();
        diagnostics.oracle_requests = tracked.requests;
        diagnostics.completed = outcome.is_ok();
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        self.diagnostics = Some(diagnostics);
        outcome
    }
}

/// Return the bounded ranking scalar of a candidate ([module](self)): valid in `[-4.5, -3.5]`, physically
/// feasible in `[-2.5, -1.5]`, physically infeasible in `[-0.5, 0.5]`.
/// An infinite score keeps its limiting arctangent rank. The labels always determine the band.
fn population_rank(candidate: &CompensationCandidate) -> f64 {
    if candidate.valid {
        -4.0 + candidate.score.atan() / std::f64::consts::PI
    } else if candidate.physically_feasible {
        -2.0 + candidate.score.atan() / std::f64::consts::PI
    } else {
        candidate.physical_score.atan() / std::f64::consts::PI
    }
}

/// Compare candidates: validity, physical feasibility, physical violation when both are infeasible, then performance.
fn compare_candidates(first: &CompensationCandidate, second: &CompensationCandidate) -> Ordering {
    (!first.valid)
        .cmp(&!second.valid)
        .then_with(|| (!first.physically_feasible).cmp(&!second.physically_feasible))
        .then_with(|| {
            if !first.physically_feasible && !second.physically_feasible {
                first.physical_score.total_cmp(&second.physical_score)
            } else {
                Ordering::Equal
            }
        })
        .then_with(|| first.score.total_cmp(&second.score))
}
