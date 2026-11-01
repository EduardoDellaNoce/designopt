//! Use native differential evolution and optional local polishing through the owned compensation objective.
//! All actual model probes remain under the enclosing SSO model-work ledger.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::Cell, cmp::Ordering, time::Instant};

use designopt_core::{DesignBox, DesignOptError};
use designopt_point::population::{
    DifferentialEvolutionOptions, PopulationResult, PopulationStop, differential_evolution,
};
use designopt_sso::evaluation::{
    CompensationCandidate, CompensationObjective, CompensationOptimizer, CompensationSearchOptions,
    CompensationSearchResult, CompensationSearchTermination, CoordinateCompensationOptimizer,
};
use designopt_sso::model_work::{EvaluationFailure, EvaluationResult};
use ndarray::{Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Explicit global compensation policy. It does not replace the SSO crate's available local default.
#[derive(Debug, Clone)]
pub struct GlobalCompensationOptions {
    /// Native differential-evolution settings, including its independent objective-call budget.
    pub global: DifferentialEvolutionOptions,
    /// Optional bounded B-space initialization rows. Missing members use the point solver's sampler.
    pub initial_population: Option<Array2<f64>>,
    /// Native seed used afresh for each fixed A row. This permits reproducible paired comparisons.
    pub seed: u64,
    /// Run the existing local coordinate optimizer if global evidence has not satisfied the requested stopping policy.
    pub local_polish: bool,
    /// Retain the native population result and its configured histories. Work summaries always remain available.
    pub retain_diagnostics: bool,
}

impl Default for GlobalCompensationOptions {
    /// Use 24 members, 40 generations, at most 2000 global objective calls, and optional local polishing.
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
            local_polish: true,
            retain_diagnostics: false,
        }
    }
}

/// Latest adapter attempt. These counts are requests; the enclosing ledger counts actual admitted leaf rows.
#[derive(Debug, Clone)]
pub struct GlobalCompensationDiagnostics {
    /// Calls through CompensationObjective, including memoized requests when deterministic reuse is enabled.
    pub oracle_requests: usize,
    /// Actual point-solver objective calls. Its supplied callbacks always route through CompensationObjective.
    pub global_objective_calls: usize,
    /// Completed native differential-evolution generations.
    pub global_generations: usize,
    /// Native global stopping evidence. None means that a typed callback or configuration failure interrupted it.
    pub global_stop: Option<PopulationStop>,
    /// Whether local coordinate polishing was invoked.
    pub local_polish_attempted: bool,
    /// Whether a final owned-evidence proposal was returned. This does not establish optimality.
    pub completed: bool,
    /// Full adapter elapsed seconds.
    pub elapsed_seconds: f64,
    /// Optional global populations and history, using the caller's configured native retention controls.
    pub global_result: Option<PopulationResult>,
}

/// Native global-then-local adapter with optional latest-call diagnostics.
#[derive(Debug, Clone, Default)]
pub struct GlobalCompensationOptimizer {
    /// Explicit population, initialization, polishing, and retention policy.
    pub options: GlobalCompensationOptions,
    /// Evidence from the latest attempted optimizer call, including failed work-limit attempts.
    pub diagnostics: Option<GlobalCompensationDiagnostics>,
}

/// Track all owned candidate evidence without caching or charging model work a second time.
struct TrackedObjective<'a> {
    inner: &'a mut dyn CompensationObjective,
    requests: usize,
    best: Option<CompensationCandidate>,
}

impl CompensationObjective for TrackedObjective<'_> {
    /// Request one bounded actual candidate and retain its full lexicographic evidence if better.
    /// Propagate the original typed evaluation failure unchanged. The owned inner objective handles leaf accounting.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> EvaluationResult<CompensationCandidate> {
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
    /// Search bounded finite B coordinates using native differential evolution, then optional native coordinate polling.
    /// `initial` and optional population rows use B-coordinate order. Return a proposal backed by owned actual candidate evidence.
    /// Enclosing model-work exhaustion propagates its original typed error, counts, and available partial evidence.
    ///
    /// Separate scalar bands prioritize satisfying candidates, then physical feasibility, then physical violation reduction.
    /// Within a physical-feasibility band, the scalar ranks the declared performance score.
    /// Arctangent bounds each score so score magnitude cannot overturn a class priority.
    /// Equal compressed scores can tie in the population replacement rule, including secondary performance ties for infeasible designs.
    /// Independently retain the best actual candidate using the complete satisfaction/physical-violation/performance ordering.
    /// The SSO adapter independently resolves the returned proposal and performs its configured final verification.
    /// Use `CompensationOptions.selection_policy = PhysicalViolationThenPerformance` to align its outer evidence ranking with this adapter.
    ///
    /// A finite population can miss narrow or disconnected satisfying sets. More population work can improve discovery without guaranteeing it.
    fn optimize(
        &mut self,
        objective: &mut dyn CompensationObjective,
        initial: ArrayView1<'_, f64>,
        bounds: &DesignBox,
        search: &CompensationSearchOptions,
    ) -> EvaluationResult<CompensationSearchResult> {
        let started = Instant::now();
        let mut diagnostics = GlobalCompensationDiagnostics {
            oracle_requests: 0,
            global_objective_calls: 0,
            global_generations: 0,
            global_stop: None,
            local_polish_attempted: false,
            completed: false,
            elapsed_seconds: 0.0,
            global_result: None,
        };
        let mut tracked = TrackedObjective {
            inner: objective,
            requests: 0,
            best: None,
        };
        let outcome = (|| -> EvaluationResult<CompensationSearchResult> {
            let initial_evidence = tracked.evaluate(initial)?;
            if search.stop_when_satisfied && initial_evidence.satisfying {
                return Ok(CompensationSearchResult {
                    design: initial_evidence.design,
                    termination: CompensationSearchTermination::Satisfied,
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
            let found_satisfying = Cell::new(false);
            let mut typed_failure: Option<EvaluationFailure> = None;
            let global = {
                let mut scalar = |point: ArrayView1<'_, f64>| {
                    diagnostics.global_objective_calls += 1;
                    match tracked.evaluate(point) {
                        Ok(candidate) => {
                            found_satisfying.set(found_satisfying.get() || candidate.satisfying);
                            Ok(population_rank(&candidate))
                        }
                        Err(error) => {
                            // Point objectives use the core error type. Keep the original richer failure for the caller.
                            typed_failure = Some(error);
                            Err(DesignOptError::Evaluation("owned compensation objective interrupted global search; typed failure is retained".into()))
                        }
                    }
                };
                let mut progress = |_record: &designopt_point::population::PopulationIteration| {
                    search.stop_when_satisfied && found_satisfying.get()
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
            if let Some(failure) = typed_failure {
                return Err(failure);
            }
            let global = global.map_err(EvaluationFailure::from)?;
            diagnostics.global_stop = Some(global.status);
            diagnostics.global_generations = global.n_iterations;
            if self.options.retain_diagnostics {
                diagnostics.global_result = Some(global.clone());
            }
            let mut iterations = global.n_iterations;
            let best = tracked
                .best
                .as_ref()
                .expect("initial owned evidence exists")
                .clone();
            if self.options.local_polish && !(search.stop_when_satisfied && best.satisfying) {
                diagnostics.local_polish_attempted = true;
                let local = CoordinateCompensationOptimizer.optimize(
                    &mut tracked,
                    best.design.view(),
                    bounds,
                    search,
                )?;
                iterations += local.iterations;
                // Re-request the local proposal through the same owned objective; deterministic memoization remains its policy.
                tracked.evaluate(local.design.view())?;
            }
            let best = tracked
                .best
                .as_ref()
                .expect("owned evidence exists after all searches");
            Ok(CompensationSearchResult {
                design: best.design.clone(),
                termination: CompensationSearchTermination::CustomReturned,
                iterations,
            })
        })();
        diagnostics.oracle_requests = tracked.requests;
        diagnostics.completed = outcome.is_ok();
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        self.diagnostics = Some(diagnostics);
        outcome
    }
}

/// Return a bounded scalar with disjoint satisfaction and physical-feasibility classes.
/// Positive or negative infinity keeps its limiting arctangent rank. Labels always determine the class.
fn population_rank(candidate: &CompensationCandidate) -> f64 {
    if candidate.satisfying {
        -4.0 + candidate.score.atan() / std::f64::consts::PI
    } else if candidate.physically_feasible {
        -2.0 + candidate.score.atan() / std::f64::consts::PI
    } else {
        candidate.physical_score.atan() / std::f64::consts::PI
    }
}

/// Compare complete actual evidence: satisfaction, physical feasibility, physical violation when needed, then performance.
fn compare_candidates(first: &CompensationCandidate, second: &CompensationCandidate) -> Ordering {
    (!first.satisfying)
        .cmp(&!second.satisfying)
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
