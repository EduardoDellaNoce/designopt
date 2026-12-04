//! Run box solution space optimization: grow, sample, evaluate, label, and trim a box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::*;
use crate::trimming::{
    checked_measure, default_box_measure, make_box_lean, trim_box_with_measure,
    trim_box_with_sync_measure, trimming_order_with,
};
use designopt_core::{
    DeficitScore, DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignEvaluator,
    DesignOptError, Result, box_relative_change, format_general, label_deficits, sample_box,
    score_deficits_with_callbacks,
};
use ndarray::{Array1, ArrayView1};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Label the rows of an evaluation and score their performance deficits with the default policy.
///
/// This is [`label_evaluation_with_policy`] with `DeficitScoringPolicy::default()` and unit weights.
///
/// # Errors
///
/// The errors of [`label_evaluation_with_callbacks`].
pub fn label_evaluation(
    evaluation: &DesignEvaluation,
    space: RequirementSpace,
) -> Result<DesignLabels> {
    label_evaluation_with_policy(evaluation, space, &DeficitScoringPolicy::default(), None)
}

/// Label the rows of an evaluation and score their performance deficits with a ranking policy.
///
/// This is [`label_evaluation_with_callbacks`] without callbacks. `performance_weights` holds finite
/// positive weights: one scalar, or one per performance requirement. `None` uses unit weights.
///
/// # Errors
///
/// The errors of [`label_evaluation_with_callbacks`].
pub fn label_evaluation_with_policy(
    evaluation: &DesignEvaluation,
    space: RequirementSpace,
    performance: &DeficitScoringPolicy,
    performance_weights: Option<ArrayView1<'_, f64>>,
) -> Result<DesignLabels> {
    label_evaluation_with_callbacks(
        evaluation,
        space,
        performance,
        performance_weights,
        None,
        None,
    )
}

/// Label the rows of an evaluation, and rank its performance rows with optional good and bad callbacks.
///
/// A row is good when every performance deficit is nonpositive, and physically feasible when every physical
/// feasibility deficit is nonpositive ([`designopt_core::label_deficits`]). `space` combines the two labels
/// into the acceptable and useful labels ([`RequirementSpace`]). The scores rank the performance rows for
/// trimming and leanness only, and can have either sign. A callback receives the prepared rows and the
/// expanded weights, and returns one finite score per row. A row with a `+inf` deficit bypasses the
/// callbacks and scores `+inf`. No physical score exists, because no label or output would read it.
///
/// # Errors
///
/// - `InvalidInput` for a NaN deficit, or for weights that are not finite and positive or have another
///   width than one or the requirement count.
/// - The scoring errors of [`designopt_core::score_deficits`], and callback errors and invalid callback
///   scores.
pub fn label_evaluation_with_callbacks(
    evaluation: &DesignEvaluation,
    space: RequirementSpace,
    performance: &DeficitScoringPolicy,
    performance_weights: Option<ArrayView1<'_, f64>>,
    performance_good: Option<&mut dyn DeficitScore>,
    performance_bad: Option<&mut dyn DeficitScore>,
) -> Result<DesignLabels> {
    let (good, score) = score_deficits_with_callbacks(
        evaluation.performance_deficit().view(),
        performance_weights,
        performance,
        performance_good,
        performance_bad,
    )?;
    let feasible = label_deficits(evaluation.physical_feasibility_deficit().view())?;
    let mut acceptable = Array1::from_elem(good.len(), false);
    let mut useful = Array1::from_elem(good.len(), false);
    for index in 0..good.len() {
        (acceptable[index], useful[index]) = match space {
            RequirementSpace::Omega0 => (good[index], true),
            RequirementSpace::Omega1 => (good[index] && feasible[index], true),
            RequirementSpace::Omega2 => (good[index], feasible[index]),
            RequirementSpace::Omega3 => (good[index] || !feasible[index], feasible[index]),
        };
    }
    Ok(DesignLabels {
        score,
        is_good_performance: good,
        is_physically_feasible: feasible,
        is_acceptable: acceptable,
        is_useful: useful,
    })
}

/// Build the one leanness visit order with the mode `BoxSsoOptions::leanness_order`.
/// A `random` mode draws from the run generator. A custom ordering takes precedence and must return one order,
/// because leanness accepts one. An empty selection returns no visits.
fn leanness_order(
    exclude: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    mode: TrimmingOrderMode,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<Vec<usize>> {
    let orders = trimming_order_with(exclude, scores, mode, rng, ordering)?;
    if orders.len() > 1 {
        return Err(DesignOptError::InvalidInput(
            "a leanness ordering must return one order".into(),
        ));
    }
    Ok(orders.into_iter().next().unwrap_or_default())
}

/// Compute a growth multiplier from clipped purity, target, dimension and accepted added-volume fraction.
///
/// Inputs: purity `p` in `[0, 1)`, target `t` in `(0, 1]`, a positive design dimension `n`, the acceptable
/// fraction `f` of the added volume (normally in `[0, 1]`), the built-in policy, and the minimum growth
/// exponent `m` (finite and positive, normally at most `n`; see [`BoxSsoOptions::minimum_growth_exponent`]).
/// Output: a finite nonnegative multiplier of the growth rate. The workflows clip it afterwards.
///
/// The volume policies set the effective exponent `e = n - (n - m) * f`, which lies between `m` and `n`
/// for `f` in `[0, 1]`. `Volume` returns `(((1 - t) * p) / ((1 - p) * t)) ** (1 / e)`: the ratio of accepted
/// to rejected volume, divided by the target ratio, translated into a rate change by the `e`-th root.
/// `VolumeConservative` returns `((1 - t) / (1 - p)) ** (1 / e)`, the rejected-fraction ratio only.
/// `Linear` returns `p / t` and ignores `n`, `f`, and `m`. The exponent interpolation is a heuristic model of
/// how the boundary responds to growth, not a geometric identity. The function has no fallback for an
/// unavailable added volume: `f` must be finite.
///
/// # Errors
///
/// - `InvalidInput` for inputs outside these domains, also for a nonfinite or nonpositive `m` with any
///   policy.
/// - `Numerical` when the multiplier is not finite or is negative.
pub fn growth_rate_multiplier(
    purity: f64,
    target: f64,
    dimension: usize,
    accepted_increase: f64,
    strategy: GrowthAdaptation,
    minimum_growth_exponent: f64,
) -> Result<f64> {
    if !purity.is_finite()
        || !(0.0..1.0).contains(&purity)
        || !target.is_finite()
        || target <= 0.0
        || target > 1.0
        || dimension == 0
    {
        return Err(DesignOptError::InvalidInput(
            "growth multiplier needs purity in [0,1), target in (0,1], and a positive dimension"
                .into(),
        ));
    }
    validate_minimum_growth_exponent(minimum_growth_exponent)?;
    let multiplier = if strategy == GrowthAdaptation::Linear {
        purity / target
    } else {
        let exponent =
            dimension as f64 - (dimension as f64 - minimum_growth_exponent) * accepted_increase;
        let ratio = match strategy {
            GrowthAdaptation::Volume => ((1.0 - target) * purity) / ((1.0 - purity) * target),
            GrowthAdaptation::VolumeConservative => (1.0 - target) / (1.0 - purity),
            GrowthAdaptation::Linear => unreachable!(),
        };
        ratio.powf(1.0 / exponent)
    };
    if multiplier.is_finite() && multiplier >= 0.0 {
        Ok(multiplier)
    } else {
        Err(DesignOptError::Numerical(
            "growth adaptation returned a nonfinite or negative multiplier".into(),
        ))
    }
}

/// Adapt and clip a rate using prior sampled purity and a positive measured growth.
/// `update_box_growth` owns the rollback, full-purity, and no-growth decisions.
fn adapt_growth(
    rate: f64,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &BoxSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<f64> {
    let purity = purity.clamp(
        options.minimum_purity_for_adaptation,
        options.maximum_purity_for_adaptation,
    );
    let fraction = (grown * purity - previous).max(0.0) / (grown - previous);
    let factor = if let Some(callback) = custom.as_mut() {
        callback(
            purity,
            options.target_accepted_fraction,
            dimension,
            fraction,
        )?
    } else {
        growth_rate_multiplier(
            purity,
            options.target_accepted_fraction,
            dimension,
            fraction,
            options.growth_adaptation,
            options.minimum_growth_exponent,
        )?
    };
    if !factor.is_finite() || factor < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "custom growth adaptation must return a finite nonnegative multiplier".into(),
        ));
    }
    let factor = factor.clamp(options.minimum_growth_factor, options.maximum_growth_factor);
    Ok((rate * factor).clamp(options.minimum_growth_rate, options.maximum_growth_rate))
}

/// Find a large box of acceptable designs around a finite initial box inside a finite domain.
///
/// The evaluator receives one design per matrix row. `rng` is the run generator; its type must own its
/// state (`'static`), so the run can record a `ChaCha8Rng` start state in `initial_rng_state`. This is
/// [`optimize_box_with`] without callbacks.
///
/// # Algorithm
///
/// 1. During exploration, move each face outward by the growth rate times its domain side length.
/// 2. Sample the grown box uniformly and evaluate every requested row.
/// 3. Score the deficits and label each row good, physically feasible, acceptable, and useful.
/// 4. Keep the prior box when the sample cannot support a valid trim.
/// 5. Trim the rejected rows (`trim_box`) and protect jointly acceptable and useful rows when possible.
/// 6. Adapt the growth rate only when purity and the measured geometric increase support the calculation.
/// 7. During consolidation, repeat sampling and trimming without growth.
///
/// Sampled purity is the acceptable fraction of the evaluated rows. It is evidence about evaluated designs,
/// not a proof that every unsampled design in the box is acceptable. An iteration or evaluation limit does
/// not imply convergence. [`BoxOptimizationResult`] holds the result and the stop reasons.
///
/// # Progress records
///
/// The run writes records through the `log` facade with the target `designopt_sso::workflow`. `PHASE` is
/// `exploration` or `consolidation`, `N` is the one-based iteration of the phase, and numbers use
/// [`designopt_core::format_general`] with six significant digits (the `%.6g` format). The records change
/// no decision, count, result, or seeded draw, and they do not depend on `retain_history`. The application
/// selects them through its `log` backend; there is no per-run option.
/// - `Debug`, after labeling: `box SSO PHASE iteration N counts: samples=S good=G physically_feasible=F acceptable=A useful=U joint=J`.
/// - `Warn`, on a rollback: `box SSO PHASE iteration N kept the prior box because the sample was unsuitable for
///   trimming`, with `; the growth rate is reduced to RATE` when the rate fell.
/// - `Info`, after the iteration record: `box SSO PHASE iteration N: purity=P measure=M`, where `M` is the
///   measure that the run keeps after the iteration.
/// - `Warn`, once at the end of a `NoValidSample` run without any acceptable row: `box SSO found no acceptable
///   sampled design in any iteration; check that the initial design satisfies the requirements`.
///
/// # Errors
///
/// The errors of [`optimize_box_with`].
pub fn optimize_box<E: DesignEvaluator + ?Sized, R: Rng + 'static>(
    evaluator: &mut E,
    initial: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    rng: &mut R,
) -> Result<BoxOptimizationResult> {
    optimize_box_with(
        evaluator,
        initial,
        domain,
        options,
        rng,
        &mut BoxSsoCallbacks::default(),
    )
}

/// Run [`optimize_box`] with a `ChaCha8Rng` generator seeded from `seed`, and record the provenance.
///
/// Equal seeds repeat the run for equal inputs, options, a deterministic evaluator, and equal dependency
/// versions.
/// `random_provenance` holds the seed and the algorithm, and `initial_rng_state` holds
/// `ChaCha8Rng::seed_from_u64(seed)`.
///
/// # Errors
///
/// The errors of [`optimize_box_with`].
pub fn optimize_box_seeded<E: DesignEvaluator + ?Sized>(
    evaluator: &mut E,
    initial: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    seed: u64,
) -> Result<BoxOptimizationResult> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut result = optimize_box(evaluator, initial, domain, options, &mut rng)?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    });
    Ok(result)
}

/// Run box solution space optimization with optional callbacks.
///
/// The steps are those of [`optimize_box`]. `callbacks` can replace the measure, the sampler, the trimmer,
/// the growth policy, the orders, and the geometry change ([`BoxSsoCallbacks`]). A custom measure receives
/// a box and an optional useful fraction, where `None` marks a lean box without sample rows. The progress
/// callback sees every completed iteration, also without history retention; `true` stops the run with
/// [`SsoTerminationReason::Stopped`] after that iteration. `options.trimming.workers` above one runs the
/// anchored trimming passes of [`TrimmingPasses::Full`] on threads, with the same results.
///
/// After the checks and before the first draw, the run copies a `ChaCha8Rng` generator into
/// `initial_rng_state`; another generator type gives `None`. It then records `options.effective_options()`
/// in `effective_options`, and calls `evaluator.snapshot()` once for `evaluator_snapshot`.
///
/// # Errors
///
/// - `InvalidInput`, before any evaluation, for invalid options ([`BoxSsoOptions::validate`]), for an
///   initial box of another dimension or outside the domain, and for more than one trimming worker with a
///   custom measure and without a custom trimmer (a custom measure runs on the calling thread).
/// - `InvalidInput` when a callback returns invalid output, such as sampler rows outside the box.
/// - Evaluator, snapshot, and callback errors propagate. `Numerical` for an invalid measure or an
///   overflowing count.
pub fn optimize_box_with<E: DesignEvaluator + ?Sized, R: Rng + 'static>(
    evaluator: &mut E,
    initial: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    rng: &mut R,
    callbacks: &mut BoxSsoCallbacks<'_>,
) -> Result<BoxOptimizationResult> {
    options.validate()?;
    if !options.trimming.workers.is_serial()
        && callbacks.measure.is_some()
        && callbacks.trimmer.is_none()
    {
        return Err(DesignOptError::InvalidInput(
            "box trimming with more than one worker needs the built-in measure, because a custom measure runs on the calling thread".into(),
        ));
    }
    if initial.dimension() != domain.dimension()
        || initial
            .lower()
            .iter()
            .zip(domain.lower())
            .any(|(a, b)| a < b)
        || initial
            .upper()
            .iter()
            .zip(domain.upper())
            .any(|(a, b)| a > b)
    {
        return Err(DesignOptError::InvalidInput(
            "initial box must have the domain dimension and lie inside the domain".into(),
        ));
    }
    let initial_rng_state = initial_generator_state(rng);
    let start_run = Instant::now();
    // The run record states the executed options next to the requested ones.
    let effective_options = options.effective_options()?;
    // The snapshot records evaluator values before the first batch, also when no batch runs.
    let evaluator_snapshot = evaluator.snapshot()?;
    let measure: &BoxMeasure<'_> = callbacks.measure.unwrap_or(&default_box_measure);
    let mut current = initial.clone();
    let mut current_measure = checked_measure(measure(&current, Some(1.0))?)?;
    let mut rate = if options.adaptive_growth {
        options
            .growth_rate
            .clamp(options.minimum_growth_rate, options.maximum_growth_rate)
    } else {
        options.growth_rate
    };
    let mut history = vec![];
    let mut total_rows = 0usize;
    let mut total_iterations = 0usize;
    let mut evaluation_batches = 0usize;
    let mut facts = TerminationFacts::default();
    let mut incomplete_trim = false;
    let mut last_valid: Option<(ndarray::Array2<f64>, DesignLabels)> = None;
    // Whether any completed iteration had an acceptable row. It decides the final warning, also without history.
    let mut any_acceptable = false;
    let (exploration, consolidation) = options.phase_iterations()?;
    facts.has_consolidation = consolidation > 0;
    'phases: for (phase_index, phase, maximum) in [
        (0usize, OptimizationPhase::Exploration, exploration),
        (1usize, OptimizationPhase::Consolidation, consolidation),
    ] {
        let mut phase_rows = 0usize;
        let phase_cap = if phase == OptimizationPhase::Exploration {
            options.maximum_exploration_evaluations
        } else {
            options.maximum_consolidation_evaluations
        };
        for iteration in 0..maximum {
            let start_iteration = Instant::now();
            let mut timings = IterationTimings::default();
            let requested = options.sample_count(phase, iteration);
            // Whole-batch admission: the batch runs only when it fits every remaining cap. Both caps are tested,
            // so the classification and the summary know each cap that refused it.
            let phase_refused =
                phase_cap.is_some_and(|cap| requested > cap.saturating_sub(phase_rows));
            let total_refused = options
                .maximum_function_evaluations
                .is_some_and(|cap| requested > cap.saturating_sub(total_rows));
            if phase_refused || total_refused {
                facts.phase_refused[phase_index] |= phase_refused;
                facts.total_refused |= total_refused;
                break;
            }
            let before = if phase == OptimizationPhase::Exploration {
                let stage = Instant::now();
                let grown = current.grow(domain, rate)?;
                timings.grow = Some(stage.elapsed().as_secs_f64());
                grown
            } else {
                current.clone()
            };
            let stage = Instant::now();
            let samples = if let Some(sampler) = callbacks.sampler.as_mut() {
                sampler.sample(&before, requested, rng)?
            } else {
                sample_box(&before, requested, rng)?
            };
            if samples.nrows() != requested
                || samples.ncols() != before.dimension()
                || before
                    .contains(samples.view())?
                    .iter()
                    .any(|inside| !inside)
            {
                return Err(DesignOptError::InvalidInput(
                    "sampler must return the requested finite rows inside the candidate box".into(),
                ));
            }
            timings.generate = Some(stage.elapsed().as_secs_f64());
            let stage = Instant::now();
            evaluation_batches = evaluation_batches.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("evaluation batch count overflow".into())
            })?;
            let evaluation = evaluator.evaluate(samples.view())?;
            if evaluation.n_samples() != requested {
                return Err(DesignOptError::Evaluation(
                    "evaluator must return exactly one row per sampled design".into(),
                ));
            }
            timings.evaluate = Some(stage.elapsed().as_secs_f64());
            total_rows = total_rows
                .checked_add(requested)
                .ok_or_else(|| DesignOptError::Numerical("evaluated row count overflow".into()))?;
            phase_rows = phase_rows
                .checked_add(requested)
                .ok_or_else(|| DesignOptError::Numerical("phase row count overflow".into()))?;
            facts.phase_rows[phase_index] = phase_rows;
            // The batch reached the evaluator, so it is an evaluated batch of its phase.
            facts.phase_iterations[phase_index] += 1;
            let stage = Instant::now();
            let labels = label_evaluation_with_callbacks(
                &evaluation,
                options.requirement_space,
                &options.performance_scoring,
                options
                    .performance_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                callbacks
                    .scorers
                    .performance_good
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn DeficitScore),
                callbacks
                    .scorers
                    .performance_bad
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn DeficitScore),
            )?;
            timings.label = Some(stage.elapsed().as_secs_f64());
            let stage = Instant::now();
            let good_count = labels.is_good_performance.iter().filter(|v| **v).count();
            let feasible_count = labels.is_physically_feasible.iter().filter(|v| **v).count();
            let acceptable_count = labels.is_acceptable.iter().filter(|v| **v).count();
            let useful_count = labels.is_useful.iter().filter(|v| **v).count();
            let joint = Array1::from_iter(
                labels
                    .is_acceptable
                    .iter()
                    .zip(&labels.is_useful)
                    .map(|(a, b)| *a && *b),
            );
            let joint_count = joint.iter().filter(|v| **v).count();
            let purity = acceptable_count as f64 / requested as f64;
            let useful_fraction = useful_count as f64 / requested as f64;
            timings.count = Some(stage.elapsed().as_secs_f64());
            facts.last_batch_invalid = joint_count == 0;
            log::debug!(
                "box SSO {} iteration {} counts: samples={} good={} physically_feasible={} acceptable={} useful={} joint={}",
                phase.as_str(),
                iteration + 1,
                requested,
                good_count,
                feasible_count,
                acceptable_count,
                useful_count,
                joint_count
            );
            let rollback = joint_count == 0
                || (phase == OptimizationPhase::Exploration
                    && options.adaptive_growth
                    && purity < options.minimum_purity_reset);
            // Every batch records its own measure before the trim. An invalid batch records the accepted measure after its rollback.
            let stage = Instant::now();
            let measure_before = checked_measure(measure(&before, Some(useful_fraction))?)?;
            timings.measure = Some(stage.elapsed().as_secs_f64());
            let purity_satisfied = phase == OptimizationPhase::Consolidation
                && purity >= options.consolidation_purity
                && !rollback;
            if phase == OptimizationPhase::Consolidation {
                facts.consolidation_pure = purity_satisfied;
            }
            let mut next_rate = rate;
            let mut growth_rate_update = None;
            let mut growth_rate_after_rollback = None;
            if phase == OptimizationPhase::Exploration {
                let stage = Instant::now();
                let (next, update) = update_box_growth(
                    rate,
                    rollback,
                    purity,
                    &before,
                    &current,
                    domain,
                    options,
                    &mut callbacks.growth_adaptation,
                )?;
                next_rate = next;
                growth_rate_update = Some(update);
                if update == GrowthRateUpdate::ReducedAfterRollback {
                    growth_rate_after_rollback = Some(next);
                }
                timings.adapt_growth_rate = Some(stage.elapsed().as_secs_f64());
            }
            if rollback {
                log::warn!(
                    "box SSO {} iteration {} kept the prior box because the sample was unsuitable for trimming{}",
                    phase.as_str(),
                    iteration + 1,
                    rollback_rate_text(growth_rate_after_rollback)
                );
            }
            let mut trimming = None;
            let mut after = current.clone();
            let mut measure_after = current_measure;
            if !rollback {
                if purity_satisfied {
                    measure_after = measure_before;
                    if options.apply_leanness == LeannessPolicy::Always {
                        let stage = Instant::now();
                        let excluded = labels.is_useful.mapv(|value| !value);
                        let order = leanness_order(
                            excluded.view(),
                            labels.score.view(),
                            options.leanness_order,
                            rng,
                            callbacks
                                .leanness_ordering
                                .as_mut()
                                .map(|callback| &mut **callback as &mut dyn BoxOrdering),
                        )?;
                        after = make_box_lean(
                            samples.view(),
                            joint.view(),
                            &order,
                            &after,
                            options.trimming.slack,
                        )?;
                        timings.leanness = Some(stage.elapsed().as_secs_f64());
                        let stage = Instant::now();
                        let inside = after.contains(samples.view())?;
                        let count = inside.iter().filter(|inside| **inside).count();
                        let useful = inside
                            .iter()
                            .zip(&labels.is_useful)
                            .filter(|(inside, useful)| **inside && **useful)
                            .count();
                        // A lean box without sample rows has no sampled fraction, so its fraction is unavailable.
                        measure_after = checked_measure(measure(
                            &after,
                            (count > 0).then(|| useful as f64 / count as f64),
                        )?)?;
                        *timings.measure.get_or_insert(0.0) += stage.elapsed().as_secs_f64();
                    }
                } else {
                    let stage = Instant::now();
                    let excluded = labels.is_acceptable.mapv(|v| !v);
                    let orders = trimming_order_with(
                        excluded.view(),
                        labels.score.view(),
                        options.trimming_order,
                        rng,
                        callbacks
                            .ordering
                            .as_mut()
                            .map(|callback| &mut **callback as &mut dyn BoxOrdering),
                    )?;
                    timings.trimming_order = Some(stage.elapsed().as_secs_f64());
                    let stage = Instant::now();
                    // A batch without a rejected row needs no trimming, so no trimmer runs for it.
                    let mut raw = if acceptable_count == requested {
                        TrimResult {
                            candidate_box: before.clone(),
                            measure: measure_before,
                            passes_completed: 0,
                            search_complete: true,
                            residual_exclusions: 0,
                            residual_exclusion_indices: Vec::new(),
                        }
                    } else if let Some(trimmer) = callbacks.trimmer.as_mut() {
                        trimmer.trim(
                            samples.view(),
                            joint.view(),
                            &orders,
                            &before,
                            &options.trimming,
                            measure,
                        )?
                    } else if let Some(custom) = callbacks.measure {
                        // A custom measure can need the calling thread, so its passes run there.
                        trim_box_with_measure(
                            samples.view(),
                            joint.view(),
                            &orders,
                            &before,
                            &options.trimming,
                            custom,
                        )?
                    } else {
                        // The built-in measure is a plain function, so `options.trimming.workers` applies.
                        trim_box_with_sync_measure(
                            samples.view(),
                            joint.view(),
                            &orders,
                            &before,
                            &options.trimming,
                            &default_box_measure,
                        )?
                    };
                    if raw.candidate_box.dimension() != before.dimension()
                        || raw
                            .candidate_box
                            .lower()
                            .iter()
                            .zip(before.lower())
                            .any(|(a, b)| a < b)
                        || raw
                            .candidate_box
                            .upper()
                            .iter()
                            .zip(before.upper())
                            .any(|(a, b)| a > b)
                        || options
                            .trimming
                            .maximum_passes
                            .is_some_and(|cap| raw.passes_completed > cap)
                    {
                        return Err(DesignOptError::InvalidInput("custom trimmer must preserve box containment and the configured pass cap".into()));
                    }
                    checked_measure(raw.measure)?;
                    let mut requested_exclusions = vec![false; requested];
                    for index in orders.iter().flatten() {
                        requested_exclusions[*index] = true;
                    }
                    // Recount the residual rows for every trimmer, so a custom trimmer reports them too.
                    raw.residual_exclusion_indices = raw
                        .candidate_box
                        .contains(samples.view())?
                        .iter()
                        .zip(&requested_exclusions)
                        .enumerate()
                        .filter(|(_, (inside, excluded))| **inside && **excluded)
                        .map(|(row, _)| row)
                        .collect();
                    raw.residual_exclusions = raw.residual_exclusion_indices.len();
                    after = raw.candidate_box.clone();
                    measure_after = raw.measure;
                    incomplete_trim |= !raw.search_complete;
                    trimming = Some(raw);
                    timings.trim = Some(stage.elapsed().as_secs_f64());
                    if options.apply_leanness == LeannessPolicy::Always {
                        let stage = Instant::now();
                        let lean_exclude = labels.is_useful.mapv(|v| !v);
                        let order = leanness_order(
                            lean_exclude.view(),
                            labels.score.view(),
                            options.leanness_order,
                            rng,
                            callbacks
                                .leanness_ordering
                                .as_mut()
                                .map(|callback| &mut **callback as &mut dyn BoxOrdering),
                        )?;
                        after = make_box_lean(
                            samples.view(),
                            joint.view(),
                            &order,
                            &after,
                            options.trimming.slack,
                        )?;
                        timings.leanness = Some(stage.elapsed().as_secs_f64());
                        let stage = Instant::now();
                        let inside = after.contains(samples.view())?;
                        let n_inside = inside.iter().filter(|v| **v).count();
                        let n_useful = inside
                            .iter()
                            .zip(&labels.is_useful)
                            .filter(|(a, b)| **a && **b)
                            .count();
                        let fraction = (n_inside > 0).then(|| n_useful as f64 / n_inside as f64);
                        measure_after = checked_measure(measure(&after, fraction)?)?;
                        *timings.measure.get_or_insert(0.0) += stage.elapsed().as_secs_f64();
                        // The trimming evidence keeps the trimmed box. The after-trim fields hold the lean box.
                    }
                }
            }
            // A rolled-back or invalid batch cannot converge, so its convergence test does not run and its time
            // stays `None`.
            let mut geometry_change = None;
            let mut converged = false;
            if !rollback {
                let stage = Instant::now();
                let successful = trimming.as_ref().is_none_or(|trim| trim.search_complete);
                // The comparison serves exploration convergence, so it runs only for a batch that can
                // converge, as in component SSO. `save_geometry_change` runs it for every accepted
                // exploration batch; the extra comparisons change no decision.
                let can_converge = !options.fixed_exploration_iterations
                    && successful
                    && purity >= options.exploration_purity;
                if phase == OptimizationPhase::Exploration
                    && (can_converge || options.save_geometry_change)
                {
                    let change = if let Some(callback) = callbacks.geometry_change.as_mut() {
                        callback(&current, &after)?
                    } else {
                        box_relative_change(&current, &after, domain)?
                    };
                    if !change.is_finite() || change < 0.0 {
                        return Err(DesignOptError::InvalidInput(
                            "geometry_change must return a finite nonnegative scalar".into(),
                        ));
                    }
                    geometry_change = Some(change);
                }
                converged = successful
                    && match phase {
                        OptimizationPhase::Exploration => {
                            !options.fixed_exploration_iterations
                                && purity >= options.exploration_purity
                                && geometry_change.is_some_and(|change| {
                                    change <= options.exploration_geometry_tolerance
                                })
                        }
                        OptimizationPhase::Consolidation => {
                            !options.fixed_consolidation_iterations
                                && purity >= options.consolidation_purity
                        }
                    };
                timings.convergence = Some(stage.elapsed().as_secs_f64());
            }
            timings.total = start_iteration.elapsed().as_secs_f64();
            let record = BoxIterationRecord {
                iteration: iteration + 1,
                phase,
                number_samples: requested,
                number_good: good_count,
                number_physically_feasible: feasible_count,
                number_acceptable: acceptable_count,
                number_useful: useful_count,
                number_joint: joint_count,
                purity,
                growth_rate: if phase == OptimizationPhase::Exploration {
                    Some(rate)
                } else {
                    None
                },
                growth_rate_update,
                growth_rate_after_rollback,
                geometry_change,
                rolled_back: rollback,
                measure_before,
                measure_after,
                timings,
                interval_size_before_trim: before.lengths(),
                interval_size_after_trim: after.lengths(),
                candidate_box_before_trim: options
                    .save_candidate_box_before_trim
                    .then(|| before.clone()),
                candidate_box_after_trim: options
                    .save_candidate_box_after_trim
                    .then(|| after.clone()),
                samples: options.save_evaluated_samples.then(|| samples.clone()),
                evaluation: options.save_evaluation.then(|| evaluation.clone()),
                evaluation_metadata: (options.save_evaluation_metadata || options.save_evaluation)
                    .then(|| evaluation.metadata().cloned())
                    .flatten(),
                labels: options.save_labels.then(|| labels.clone()),
                trimming,
            };
            // The last batch without a rollback feeds final leanness and the useful-witness test.
            // The record holds its own copies, so the batch moves here without another copy.
            if !rollback {
                last_valid = Some((samples, labels));
            }
            total_iterations += 1;
            any_acceptable |= acceptable_count > 0;
            log::info!(
                "box SSO {} iteration {}: purity={} measure={}",
                record.phase.as_str(),
                record.iteration,
                format_general(record.purity, 6),
                format_general(record.measure_after, 6)
            );

            let requested_stop = callbacks
                .progress
                .as_mut()
                .is_some_and(|callback| callback(&record));
            if options.retain_history {
                history.push(record);
            }
            rate = next_rate;
            if !rollback {
                current = after;
                current_measure = measure_after;
            }
            // Each phase sets only its own fact, so a consolidation stop keeps the exploration convergence that came
            // before it. The fact is recorded before the stop check, so a requested stop in the iteration that met the
            // criterion keeps it, as in component runs.
            if converged {
                match phase {
                    OptimizationPhase::Exploration => facts.exploration_converged = true,
                    OptimizationPhase::Consolidation => facts.consolidation_converged = true,
                }
            }
            if requested_stop {
                facts.stopped = true;
                break 'phases;
            }
            if converged {
                break;
            }
            if rollback && phase == OptimizationPhase::Consolidation {
                facts.invalid_sample = true;
                break;
            }
        }
    }
    // Final processing: final leanness, the witness check, the stop classification, and the final measures.
    // `FinalizationTimings` keeps its seconds apart from the iteration records.
    let finalization_start = Instant::now();
    let mut final_leanness_seconds = None;
    // A box search is incomplete only when the pass cap stopped it, so an incomplete box trim is a work limit.
    if incomplete_trim {
        facts.incomplete_trim = Some(SsoTerminationReason::WorkLimit);
        facts.trimming_search_incomplete = true;
    }
    if options.apply_leanness != LeannessPolicy::Never
        && let Some((samples, labels)) = &last_valid
    {
        let stage = Instant::now();
        let joint = Array1::from_iter(
            labels
                .is_acceptable
                .iter()
                .zip(&labels.is_useful)
                .map(|(a, b)| *a && *b),
        );
        let excluded = labels.is_useful.mapv(|v| !v);
        let order = leanness_order(
            excluded.view(),
            labels.score.view(),
            options.leanness_order,
            rng,
            callbacks
                .leanness_ordering
                .as_mut()
                .map(|callback| &mut **callback as &mut dyn BoxOrdering),
        )?;
        current = make_box_lean(
            samples.view(),
            joint.view(),
            &order,
            &current,
            options.trimming.slack,
        )?;
        final_leanness_seconds = Some(stage.elapsed().as_secs_f64());
    }
    if let Some((samples, labels)) = &last_valid {
        let inside = current.contains(samples.view())?;
        facts.useful_witness = (0..samples.nrows())
            .any(|row| inside[row] && labels.is_acceptable[row] && labels.is_useful[row]);
    }
    let termination_reasons = facts.classify(
        options.maximum_function_evaluations,
        [
            options.maximum_exploration_evaluations,
            options.maximum_consolidation_evaluations,
        ],
    );
    let termination_reason = TerminationFacts::primary(&termination_reasons);
    let operation_summary = facts.summary(
        options.maximum_function_evaluations,
        [
            options.maximum_exploration_evaluations,
            options.maximum_consolidation_evaluations,
        ],
        (exploration, consolidation),
    );
    if termination_reason == SsoTerminationReason::NoValidSample && !any_acceptable {
        log::warn!(
            "box SSO found no acceptable sampled design in any iteration; check that the initial design satisfies the requirements"
        );
    }
    let final_measure = checked_measure(measure(&current, Some(1.0))?)?;
    // A summary failure keeps the completed run, so an unrepresentable domain measure is unavailable.
    // A negative value breaks the measure contract, and another callback error is the caller's own failure.
    let domain_measure = match measure(domain, Some(1.0)) {
        Ok(value) if value < 0.0 => {
            return Err(DesignOptError::InvalidInput(
                "box measure must be nonnegative".into(),
            ));
        }
        Ok(value) => Some(value).filter(|value| value.is_finite()),
        Err(DesignOptError::Numerical(_)) => None,
        Err(error) => return Err(error),
    };
    let finalization_timings = FinalizationTimings {
        leanness: final_leanness_seconds,
        total: finalization_start.elapsed().as_secs_f64(),
    };
    Ok(BoxOptimizationResult {
        initial_design: initial.clone(),
        design_space: domain.clone(),
        candidate_box: current,
        options: options.clone(),
        effective_options,
        evaluator_snapshot,
        iterations: history,
        n_iterations: total_iterations,
        evaluated_rows: total_rows,
        evaluation_batches,
        termination_reason,
        termination_reasons,
        operation_summary,
        has_useful_retained_evidence: facts.useful_witness,
        final_measure,
        domain_measure,
        elapsed_seconds: start_run.elapsed().as_secs_f64(),
        finalization_timings,
        random_provenance: None,
        initial_rng_state,
    })
}

/// Update the next rate from rollback first, then sampled purity and normalized geometric growth.
/// Return the finite nonnegative next rate and its diagnostic decision. Custom measures never enter this calculation.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep rollback, purity, both boxes, the reference domain, and the mutable growth policy explicit."
)]
fn update_box_growth(
    rate: f64,
    rollback: bool,
    purity: f64,
    grown: &DesignBox,
    previous: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<(f64, GrowthRateUpdate)> {
    if !options.adaptive_growth {
        return Ok((rate, GrowthRateUpdate::NotAdaptive));
    }
    if rollback {
        let factor = rollback_growth_factor(options.minimum_growth_factor);
        return Ok((
            (rate * factor).clamp(options.minimum_growth_rate, options.maximum_growth_rate),
            GrowthRateUpdate::ReducedAfterRollback,
        ));
    }
    if purity >= 1.0 && options.do_not_adapt_on_full_purity {
        return Ok((rate, GrowthRateUpdate::SkippedFullPurity));
    }
    let volume = |bounds: &DesignBox| -> Result<f64> {
        if domain
            .lower()
            .iter()
            .zip(domain.upper())
            .any(|(lower, upper)| lower == upper)
        {
            return Ok(0.0);
        }
        crate::trimming::box_measure_volume_with_reference(
            bounds,
            1.0,
            ndarray::ArrayView1::from(&[1.0][..]),
            domain,
        )
    };
    let before = volume(previous)?;
    let after = volume(grown)?;
    if !(after - before).is_finite() {
        return Ok((rate, GrowthRateUpdate::SkippedUnavailableMeasure));
    }
    if after <= before {
        return Ok((rate, GrowthRateUpdate::SkippedNoMeasuredIncrease));
    }
    Ok((
        adapt_growth(
            rate,
            purity,
            after,
            before,
            domain.dimension(),
            options,
            custom,
        )?,
        GrowthRateUpdate::Adapted,
    ))
}

/// Return the suffix of a rollback record: empty, or `; the growth rate is reduced to RATE` when the growth
/// policy reduced the rate after the rollback. RATE has six significant digits (`%.6g`).
pub(crate) fn rollback_rate_text(reduced_rate: Option<f64>) -> String {
    reduced_rate.map_or_else(String::new, |rate| {
        format!(
            "; the growth rate is reduced to {}",
            format_general(rate, 6)
        )
    })
}

/// Return the rollback multiplier for a finite nonnegative minimum factor.
/// A zero configured minimum still reduces the rate by one half, rather than stopping growth.
pub(crate) fn rollback_growth_factor(minimum: f64) -> f64 {
    let factor = minimum.min(0.5);
    if factor == 0.0 { 0.5 } else { factor }
}
