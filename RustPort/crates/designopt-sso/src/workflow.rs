//! Grow, sample, evaluate, label, and trim finite boxes with optional diagnostic retention.
//! Sampled purity is evidence about evaluated designs. It is not a proof over a continuous box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::model_work::{
    EvaluationFailure, EvaluationResult, ModelWorkContext, ModelWorkSummary, WorkChannel,
    WorkEvaluator,
};
use crate::models::*;
use crate::trimming::{
    box_measure_volume, checked_measure, make_box_lean, trim_box_with_measure, trimming_order_with,
};
use designopt_core::{
    DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignEvaluator, DesignOptError, Result,
    box_relative_change, sample_box, score_deficits_with_callbacks,
};
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Score performance deficits and combine both deficit groups under the selected requirement space.
/// Return aligned score, good-performance, physical-feasibility, acceptable and useful arrays.
/// Every nonpositive deficit satisfies its requirement. Infinity retains its explicit rejection meaning.
pub fn label_evaluation(
    evaluation: &DesignEvaluation,
    space: RequirementSpace,
) -> Result<DesignLabels> {
    label_evaluation_with_policy(
        evaluation,
        space,
        &DeficitScoringPolicy::default(),
        &DeficitScoringPolicy::default(),
        None,
        None,
    )
}

/// Label an evaluation using independent performance/physical ranking policies and optional positive weights.
/// Return deficit-derived Boolean labels and performance scores. Ranking never overrides satisfaction.
pub fn label_evaluation_with_policy(
    evaluation: &DesignEvaluation,
    space: RequirementSpace,
    performance: &DeficitScoringPolicy,
    physical: &DeficitScoringPolicy,
    performance_weights: Option<ArrayView1<'_, f64>>,
    physical_weights: Option<ArrayView1<'_, f64>>,
) -> Result<DesignLabels> {
    label_evaluation_with_callbacks(
        evaluation,
        space,
        performance,
        physical,
        performance_weights,
        physical_weights,
        &mut LabelScorers::default(),
    )
}

/// Label both deficit groups and apply optional mutable good and bad ranking callbacks.
/// Numerical inputs follow `label_evaluation_with_policy`. Callbacks receive prepared rows and expanded positive weights.
/// Scores may have either sign. Deficit signs alone determine all satisfaction and requirement-space labels.
/// Explicit rejection rows bypass callbacks. Their scores remain positive infinity.
pub fn label_evaluation_with_callbacks(
    evaluation: &DesignEvaluation,
    space: RequirementSpace,
    performance: &DeficitScoringPolicy,
    physical: &DeficitScoringPolicy,
    performance_weights: Option<ArrayView1<'_, f64>>,
    physical_weights: Option<ArrayView1<'_, f64>>,
    scorers: &mut LabelScorers<'_>,
) -> Result<DesignLabels> {
    let (good, score) = score_deficits_with_callbacks(
        evaluation.performance_deficit().view(),
        performance_weights,
        performance,
        scorers
            .performance_good
            .as_mut()
            .map(|callback| &mut **callback as &mut dyn designopt_core::DeficitScore),
        scorers
            .performance_bad
            .as_mut()
            .map(|callback| &mut **callback as &mut dyn designopt_core::DeficitScore),
    )?;
    let (feasible, _) = score_deficits_with_callbacks(
        evaluation.physical_feasibility_deficit().view(),
        physical_weights,
        physical,
        scorers
            .physical_good
            .as_mut()
            .map(|callback| &mut **callback as &mut dyn designopt_core::DeficitScore),
        scorers
            .physical_bad
            .as_mut()
            .map(|callback| &mut **callback as &mut dyn designopt_core::DeficitScore),
    )?;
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

/// Build leanness visits from complete exclusion orders, interleaving columns by selected row.
/// Built-in leanness uses ascending scores. A custom ordering replaces that preference for all visits.
fn leanness_order(
    exclude: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<Vec<usize>> {
    let orders = trimming_order_with(exclude, scores, TrimmingOrderMode::LowToHigh, rng, ordering)?;
    let rows = orders.first().map_or(0, Vec::len);
    Ok((0..rows)
        .flat_map(|row| orders.iter().map(move |order| order[row]))
        .collect())
}

/// Compute a growth multiplier from clipped purity, target, dimension and accepted added-volume fraction.
/// A nonfinite added-volume fraction selects the documented dimension-independent fallback.
pub fn growth_rate_multiplier(
    purity: f64,
    target: f64,
    dimension: usize,
    accepted_increase: f64,
    strategy: GrowthAdaptation,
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
    let multiplier = if strategy == GrowthAdaptation::Linear {
        purity / target
    } else if !accepted_increase.is_finite() {
        if purity <= target {
            (1.0 - target) / (1.0 - purity)
        } else {
            purity / target
        }
    } else {
        let exponent = dimension as f64 - (dimension as f64 - 1.0) * accepted_increase;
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

/// Adapt and clip a rate using prior sampled purity and pre/post-growth measures.
fn adapt_growth(
    rate: f64,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &BoxSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<f64> {
    if purity >= 1.0 && options.do_not_adapt_on_full_purity {
        return Ok(rate);
    }
    let purity = purity.clamp(
        options.minimum_purity_for_adaptation,
        options.maximum_purity_for_adaptation,
    );
    let increase = grown - previous;
    let fraction = if increase == 0.0 {
        f64::NAN
    } else {
        (grown * purity - previous).max(0.0) / increase
    };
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

/// Approximate a large acceptable box from one finite initial box inside a finite domain.
/// The caller owns the random generator. A mutable evaluator receives one design per matrix row.
/// Return candidate geometry, truthful termination, actual row counts and optional diagnostic history.
/// Exploration grows before sampling. Consolidation repeats sampling/trimming without growth.
pub fn optimize_box<E: DesignEvaluator + ?Sized, R: Rng>(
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

/// Run the native box workflow with a reproducible ChaCha8 seed and recorded algorithm provenance.
/// Equal seeds replay the native workflow for identical options, callbacks and dependency versions.
/// Native seed values do not reproduce NumPy's random samples.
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

/// Run box SSO with a checked custom measure and an optional live progress callback.
/// Inputs follow optimize_box. A callback returning true requests Stopped after that completed iteration.
/// Custom measures receive geometry and useful fraction. They must return a finite nonnegative value.
/// Progress observes every completed iteration independently of history retention.
pub fn optimize_box_with<E: DesignEvaluator + ?Sized, R: Rng>(
    evaluator: &mut E,
    initial: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    rng: &mut R,
    callbacks: &mut BoxSsoCallbacks<'_>,
) -> Result<BoxOptimizationResult> {
    let mut evaluate =
        |samples: ArrayView2<'_, f64>| evaluator.evaluate(samples).map_err(EvaluationFailure::from);
    run_box(&mut evaluate, initial, domain, options, rng, callbacks)
}

/// Run box SSO with explicit actual-model accounting shared through nested composite evaluations.
/// The context admits complete leaf batches before invoking their callbacks.
/// Work limits return prior geometry, WorkLimit termination and available partial evidence.
/// Other model errors propagate. Returned work counts describe this run's increase in the context.
pub fn optimize_box_with_work<E: WorkEvaluator + ?Sized, R: Rng>(
    evaluator: &mut E,
    initial: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    rng: &mut R,
    context: &mut ModelWorkContext,
    callbacks: &mut BoxSsoCallbacks<'_>,
) -> Result<BoxOptimizationResult> {
    let before = context.summary();
    let mut evaluate = |samples: ArrayView2<'_, f64>| {
        evaluator.evaluate_with_context(samples, context, WorkChannel::Base)
    };
    let mut result = run_box(&mut evaluate, initial, domain, options, rng, callbacks)?;
    let after = context.summary();
    result.model_work = Some(ModelWorkSummary {
        total_rows: after.total_rows - before.total_rows,
        low_rows: after.low_rows - before.low_rows,
        high_rows: after.high_rows - before.high_rows,
        base_rows: after.base_rows - before.base_rows,
    });
    Ok(result)
}

/// Execute the defining box algorithm with either an ordinary or a contextual evaluation boundary.
/// The callback returns row-aligned deficits or a typed failure with partial work evidence.
fn run_box<F, R: Rng>(
    evaluate: &mut F,
    initial: &DesignBox,
    domain: &DesignBox,
    options: &BoxSsoOptions,
    rng: &mut R,
    callbacks: &mut BoxSsoCallbacks<'_>,
) -> Result<BoxOptimizationResult>
where
    F: for<'a> FnMut(ArrayView2<'a, f64>) -> EvaluationResult<DesignEvaluation>,
{
    options.validate()?;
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
    let start_run = Instant::now();
    let measure: &BoxMeasure<'_> = callbacks.measure.unwrap_or(&box_measure_volume);
    let mut current = initial.clone();
    let mut current_measure = checked_measure(measure(&current, 1.0)?)?;
    let mut rate = options.growth_rate;
    let mut previous_purity = 1.0;
    let mut previous_grown_measure = current_measure;
    let mut previous_pre_growth_measure = current_measure;
    let mut history = vec![];
    let mut reason = SsoTerminationReason::NotRun;
    let mut total_rows = 0usize;
    let mut total_iterations = 0usize;
    let mut evaluation_batches = 0usize;
    let mut partial_evaluation = vec![];
    let mut completed_by_phase = [0usize; 2];
    let mut incomplete_trim = false;
    let mut last_valid: Option<(ndarray::Array2<f64>, DesignLabels)> = None;
    let (exploration, consolidation) = options.phase_iterations()?;
    if exploration == 0
        && consolidation == 0
        && options.maximum_function_evaluations.is_some()
        && (options.maximum_exploration_iterations.is_none()
            || options.maximum_consolidation_iterations.is_none())
    {
        reason = SsoTerminationReason::EvaluationLimit;
    }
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
            if phase == OptimizationPhase::Exploration && iteration > 0 && options.adaptive_growth {
                rate = adapt_growth(
                    rate,
                    previous_purity,
                    previous_grown_measure,
                    previous_pre_growth_measure,
                    current.dimension(),
                    options,
                    &mut callbacks.growth_adaptation,
                )?;
            }
            let before = if phase == OptimizationPhase::Exploration {
                current.grow(domain, rate)?
            } else {
                current.clone()
            };
            let requested = options.sample_count(phase, iteration);
            if phase_cap.is_some_and(|cap| requested > cap.saturating_sub(phase_rows))
                || options
                    .maximum_function_evaluations
                    .is_some_and(|cap| requested > cap.saturating_sub(total_rows))
            {
                reason = SsoTerminationReason::EvaluationLimit;
                break;
            }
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
            timings.generate = stage.elapsed().as_secs_f64();
            let stage = Instant::now();
            evaluation_batches = evaluation_batches.checked_add(1).ok_or_else(|| {
                DesignOptError::Numerical("evaluation batch count overflow".into())
            })?;
            let evaluation = match evaluate(samples.view()) {
                Ok(evaluation) => evaluation,
                Err(failure) if failure.work_limit().is_some() => {
                    reason = SsoTerminationReason::WorkLimit;
                    partial_evaluation = failure.partial_evidence;
                    break 'phases;
                }
                Err(failure) => return Err(failure.into_core_error()),
            };
            if evaluation.n_samples() != requested {
                return Err(DesignOptError::Evaluation(
                    "evaluator must return exactly one row per sampled design".into(),
                ));
            }
            timings.evaluate = stage.elapsed().as_secs_f64();
            total_rows = total_rows
                .checked_add(requested)
                .ok_or_else(|| DesignOptError::Numerical("evaluated row count overflow".into()))?;
            phase_rows = phase_rows
                .checked_add(requested)
                .ok_or_else(|| DesignOptError::Numerical("phase row count overflow".into()))?;
            reason = SsoTerminationReason::IterationLimit;
            let stage = Instant::now();
            let labels = label_evaluation_with_callbacks(
                &evaluation,
                options.requirement_space,
                &options.performance_scoring,
                &options.physical_scoring,
                options
                    .performance_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                options
                    .physical_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                &mut callbacks.scorers,
            )?;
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
            timings.label = stage.elapsed().as_secs_f64();
            let measure_before = checked_measure(measure(&before, useful_fraction)?)?;
            let rollback = acceptable_count == 0
                || useful_count == 0
                || joint_count == 0
                || (phase == OptimizationPhase::Exploration
                    && options.adaptive_growth
                    && purity < options.minimum_purity_reset);
            let purity_satisfied = phase == OptimizationPhase::Consolidation
                && purity >= options.consolidation_purity
                && !rollback;
            let stage = Instant::now();
            let mut trimming = None;
            let mut after = current.clone();
            let mut measure_after = current_measure;
            if !rollback {
                if purity_satisfied {
                    measure_after = measure_before;
                } else {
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
                    let mut raw = if let Some(trimmer) = callbacks.trimmer.as_mut() {
                        trimmer.trim(
                            samples.view(),
                            joint.view(),
                            &orders,
                            &before,
                            &options.trimming,
                            measure,
                        )?
                    } else {
                        trim_box_with_measure(
                            samples.view(),
                            joint.view(),
                            &orders,
                            &before,
                            &options.trimming,
                            measure,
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
                    raw.residual_exclusions = raw
                        .candidate_box
                        .contains(samples.view())?
                        .iter()
                        .zip(&requested_exclusions)
                        .filter(|(inside, excluded)| **inside && **excluded)
                        .count();
                    after = raw.candidate_box.clone();
                    measure_after = raw.measure;
                    incomplete_trim |= !raw.search_complete;
                    trimming = Some(raw);
                    if options.apply_leanness == LeannessPolicy::Always {
                        let lean_exclude = labels.is_useful.mapv(|v| !v);
                        let order = leanness_order(
                            lean_exclude.view(),
                            labels.score.view(),
                            rng,
                            callbacks
                                .ordering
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
                        let inside = after.contains(samples.view())?;
                        let n_inside = inside.iter().filter(|v| **v).count();
                        let n_useful = inside
                            .iter()
                            .zip(&labels.is_useful)
                            .filter(|(a, b)| **a && **b)
                            .count();
                        let fraction = if n_inside == 0 {
                            0.0
                        } else {
                            n_useful as f64 / n_inside as f64
                        };
                        measure_after = checked_measure(measure(&after, fraction)?)?;
                        if let Some(trimming) = &mut trimming {
                            trimming.candidate_box = after.clone();
                            trimming.measure = measure_after;
                            trimming.residual_exclusions = inside
                                .iter()
                                .zip(&requested_exclusions)
                                .filter(|(included, excluded)| **included && **excluded)
                                .count();
                        }
                    }
                }
                if options.apply_leanness != LeannessPolicy::Never {
                    last_valid = Some((samples.clone(), labels.clone()));
                }
            }
            timings.trim = stage.elapsed().as_secs_f64();
            let successful = !rollback && trimming.as_ref().is_none_or(|trim| trim.search_complete);
            let converged = successful
                && match phase {
                    OptimizationPhase::Exploration => {
                        !options.fixed_exploration_iterations
                            && purity >= options.exploration_purity
                            && box_relative_change(&current, &after, domain)?
                                <= options.exploration_geometry_tolerance
                    }
                    OptimizationPhase::Consolidation => {
                        !options.fixed_consolidation_iterations
                            && purity >= options.consolidation_purity
                    }
                };
            timings.total = start_iteration.elapsed().as_secs_f64();
            let record = BoxIterationRecord {
                iteration: iteration + 1,
                phase,
                number_samples: requested,
                number_acceptable: acceptable_count,
                number_useful: useful_count,
                number_joint: joint_count,
                purity,
                growth_rate: if phase == OptimizationPhase::Exploration {
                    Some(rate)
                } else {
                    None
                },
                rolled_back: rollback,
                measure_before,
                measure_after,
                timings,
                candidate_box_before_trim: options
                    .save_candidate_box_before_trim
                    .then(|| before.clone()),
                candidate_box_after_trim: options
                    .save_candidate_box_after_trim
                    .then(|| after.clone()),
                samples: options.save_evaluated_samples.then(|| samples.clone()),
                evaluation: options.save_evaluation.then(|| evaluation.clone()),
                labels: options.save_labels.then(|| labels.clone()),
                trimming,
            };
            total_iterations += 1;
            completed_by_phase[phase_index] += 1;
            let requested_stop = callbacks
                .progress
                .as_mut()
                .is_some_and(|callback| callback(&record));
            if options.retain_history {
                history.push(record);
            }
            previous_purity = purity;
            previous_pre_growth_measure = current_measure;
            previous_grown_measure = measure_before;
            if !rollback {
                current = after;
                current_measure = measure_after;
            }
            if requested_stop {
                reason = SsoTerminationReason::Stopped;
                break 'phases;
            }
            if converged {
                reason = SsoTerminationReason::Converged;
                break;
            }
            if rollback && phase == OptimizationPhase::Consolidation {
                reason = SsoTerminationReason::InvalidConsolidationSample;
                break;
            }
        }
    }
    if matches!(
        reason,
        SsoTerminationReason::IterationLimit | SsoTerminationReason::EvaluationLimit
    ) && incomplete_trim
    {
        reason = SsoTerminationReason::WorkLimit;
    } else if reason == SsoTerminationReason::IterationLimit
        && let Some(cap) = options.maximum_function_evaluations
    {
        let next = options
            .sample_count(OptimizationPhase::Exploration, completed_by_phase[0])
            .min(options.sample_count(OptimizationPhase::Consolidation, completed_by_phase[1]));
        if cap.saturating_sub(total_rows) < next {
            reason = SsoTerminationReason::EvaluationLimit;
        }
    }
    if options.apply_leanness != LeannessPolicy::Never
        && let Some((samples, labels)) = &last_valid
    {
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
            rng,
            callbacks
                .ordering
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
    }
    let final_measure = checked_measure(measure(&current, 1.0)?)?;
    Ok(BoxOptimizationResult {
        initial_design: initial.clone(),
        design_space: domain.clone(),
        candidate_box: current,
        options: options.clone(),
        iterations: history,
        n_iterations: total_iterations,
        evaluated_rows: total_rows,
        evaluation_batches,
        termination_reason: reason,
        final_measure,
        elapsed_seconds: start_run.elapsed().as_secs_f64(),
        random_provenance: None,
        model_work: None,
        partial_evaluation,
    })
}
