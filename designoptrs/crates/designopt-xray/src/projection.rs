//! Inspect two-coordinate sections and preserve aligned labels, source rows, and numerical channels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::evaluator::{masked_deficits, validate_batch};
use crate::sampling::validate_projection_samples;
use crate::{
    BuiltinProjectionSampler, ConfigurationStamp, EvaluatorMetadata, JobControl, MarkerCriterion,
    NumericChannel, NumericChannelLayout, ProjectionSampler, Result, SamplingDiagnostics,
    SamplingOutcome, XRayConfig, XRayDomain, XRayError, XRayEvaluation, XRayEvaluator,
    XRayWorkPlan,
};
use designopt_core::DesignBox;
use designopt_core::parallel::{WorkerCount, map_ordered};
use designopt_sso::label_evaluation;
use ndarray::{Array2, ArrayView1, Axis, Slice};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    panic::AssertUnwindSafe,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

/// One aligned two-variable projection. Primary deficits retain the raw normalized model output.
/// Only labels, scores, and markers use performance activation. Every physical deficit remains mandatory.
///
/// Every row-aligned array is a shared, read-only value (`Arc`). A clone of a projection copies
/// pointers, not rows. So a pair that reuses the samples of its transposed pair, stored panels
/// with the same eligible rows, and a relabeled result share one copy of each unchanged array.
/// `Arc::ptr_eq` tells whether two projections share an array. `Arc::make_mut` gives a private
/// copy to change. The serialized form holds the values, so sharing never changes a written record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Projection {
    pub pair: [usize; 2],
    #[serde(with = "crate::wire::shared_matrix")]
    pub samples: Arc<Array2<f64>>,
    #[serde(with = "crate::wire::shared_matrix")]
    pub performance_deficit: Arc<Array2<f64>>,
    #[serde(with = "crate::wire::shared_matrix")]
    pub physical_deficit: Arc<Array2<f64>>,
    pub performance_active: Vec<bool>,
    #[serde(with = "crate::wire::shared")]
    pub numeric_channels: Arc<BTreeMap<String, NumericChannel>>,
    pub chunk_lengths: Vec<usize>,
    #[serde(with = "crate::wire::shared")]
    pub batch_metadata: Arc<Vec<EvaluatorMetadata>>,
    #[serde(with = "crate::wire::shared_optional_matrix")]
    pub performance_measure: Option<Arc<Array2<f64>>>,
    #[serde(with = "crate::wire::shared_optional_matrix")]
    pub physical_measure: Option<Arc<Array2<f64>>>,
    #[serde(with = "crate::wire::shared_vector")]
    pub score: Arc<Vec<f64>>,
    #[serde(with = "crate::wire::shared")]
    pub is_good_performance: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub is_physically_feasible: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub is_acceptable: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub is_useful: Arc<Vec<bool>>,
    #[serde(with = "crate::wire::shared")]
    pub model_rejected: Arc<Vec<bool>>,
    /// Zero-based violated performance column. None means no ordinary violation or model rejection.
    #[serde(with = "crate::wire::shared")]
    pub violated_requirement: Arc<Vec<Option<usize>>>,
    /// Original stored row indices, or None for newly sampled model rows.
    /// A record without this field reads as None, as for a plain optional field.
    #[serde(default, with = "crate::wire::shared_optional")]
    pub source_indices: Option<Arc<Vec<usize>>>,
}

/// Complete projections with declared producing inputs, resolved work, native seed, timing, and exact call count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectionResult {
    pub projections: Vec<Projection>,
    pub producing_configuration: ConfigurationStamp,
    pub configuration: XRayConfig,
    pub work_plan: XRayWorkPlan,
    pub seed: u64,
    pub random_algorithm: String,
    pub evaluation_batches: usize,
    pub sampling: SamplingDiagnostics,
    pub elapsed_seconds: f64,
    /// None for a model run or a stored selection. Some for labels that `relabel_projections`
    /// computed again from an earlier model run: the record names that run. A record without
    /// this field reads as None, and None is not written, so other records keep their form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relabel: Option<crate::RelabelRecord>,
}

/// Compute every configured pair using uniform sampling and bounded evaluator batches.
/// Projected coordinates span the design space. All other coordinates remain inside the selected solution box.
/// Return complete copied evidence only. Cancellation, deadline, or model errors return no partial result.
/// Native ChaCha8 seeds replay native draws; they do not reproduce NumPy's generator sequence.
/// Stored domains select existing observations instead and invoke neither supplied evaluator nor sampler.
pub fn compute_projections<E: XRayEvaluator + ?Sized>(
    domain: &XRayDomain,
    evaluator: &mut E,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    if domain.config().sample_data.is_some() {
        return crate::compute_stored_projections(domain, seed, control);
    }
    compute_projections_with_sampler(
        domain,
        evaluator,
        &mut BuiltinProjectionSampler,
        seed,
        control,
    )
}

/// Compute projections with an explicitly supplied native sampling policy and copied declared options.
/// The mixed box uses outer bounds for displayed coordinates and selected solution bounds for every hidden coordinate.
/// The pairs come from `XRayConfig::projection_pairs`. With `reuse_samples_of_equivalent_pairs`, a pair
/// whose two variables an earlier pair already holds in the swapped axis order shares the samples and
/// evaluations of that pair and only swaps its axes; it calls neither the sampler nor the model.
/// Both pairs have the same sampling box, so the shared draw is valid for both. The pair copies
/// pointers to the shared arrays, not their rows.
/// Validate the complete returned sample shape, finite coordinates, and membership before the first model call for each pair.
/// Record actual sampler calls and optional reported predictor work. Unknown predictor work remains unavailable.
/// Stored domains invoke neither collaborator and use their source-aware projection path.
pub fn compute_projections_with_sampler<
    E: XRayEvaluator + ?Sized,
    S: ProjectionSampler + ?Sized,
>(
    domain: &XRayDomain,
    evaluator: &mut E,
    sampler: &mut S,
    seed: u64,
    control: &JobControl,
) -> Result<ProjectionResult> {
    if domain.config().sample_data.is_some() {
        return crate::compute_stored_projections(domain, seed, control);
    }
    let config = domain.config();
    config.validate()?;
    let mut plan = config.plan_workload()?;
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let pairs = config.projection_pairs();
    let sources = config.sample_sources();
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    let mut batches = 0;
    let mut sampling = SamplingDiagnostics::default();
    let solution = config.solution_box()?;
    let design = config.design_space()?;
    let mut expected_schema = None;
    for (&pair, source) in pairs.iter().zip(&sources) {
        control.check()?;
        if let Some(&source) = source.as_ref() {
            // A clone shares every row-aligned array of the source pair.
            let mut copy = projections[source].clone();
            copy.pair = pair;
            projections.push(copy);
            control.advance(0, 1, 0)?;
            continue;
        }
        let bounds = pair_sampling_box(&solution, &design, pair)?;
        let outcome = sampler.sample(
            &bounds,
            config.samples_per_pair,
            &mut rng,
            &config.projection_sampling,
            control,
        )?;
        sampling.record(&outcome)?;
        control.record_sampling(&outcome)?;
        control.check()?;
        validate_projection_samples(&outcome.samples, &bounds, config.samples_per_pair)?;
        if !domain.stamp_matches_checked(&producing_configuration, control)? {
            return Err(XRayError::StaleResult);
        }
        let samples = outcome.samples;
        let n = samples.nrows();
        let mut arrays = PairArrays::new(n, config);
        for offset in (0..n).step_by(config.batch_size) {
            control.check()?;
            if !domain.stamp_matches_checked(&producing_configuration, control)? {
                return Err(XRayError::StaleResult);
            }
            let end = (offset + config.batch_size.min(n - offset)).min(n);
            let output = evaluator.evaluate(
                samples.slice_axis(Axis(0), Slice::from(offset..end)),
                config,
            )?;
            control.advance(end - offset, 0, 0)?;
            control.check()?;
            validate_batch(&output, end - offset, config)?;
            arrays.join_batch(output, offset..end, &mut expected_schema, &mut plan, config)?;
            batches += 1;
        }
        // The raw deficits come from evaluations, which reject NaN, so a separate NaN check of
        // the raw matrices could never fail.
        let labels = label_panel(&arrays.raw_p, &arrays.raw_f, config, &mut rng)?;
        projections.push(arrays.into_projection(pair, Arc::new(samples), labels, config));
        control.advance(0, 1, 0)?;
    }
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluation_batches: batches,
        sampling,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: None,
    })
}

/// Compute projections as `compute_projections` does, with the model work of the drawn pairs
/// spread over `workers` threads.
///
/// Inputs: `domain`; `evaluator`, the model instance of the first worker; `more_evaluators`, which
/// makes one more independent model instance for each further worker; `seed`; `control`; and
/// `workers`, the largest number of threads. Output: the result of `compute_projections` with
/// `evaluator`, or the same first error. As in `compute_projections`, the samples come from
/// `BuiltinProjectionSampler`. A custom sampler runs only in the serial loop of
/// `compute_projections_with_sampler` (see "Serial cases" below).
///
/// Behavior: this function is `compute_projections` with `evaluator`, and `more_evaluators` is never
/// called, in three cases: one worker, stored observations, and a live evaluator or sampler input
/// observer on `domain`. In every other case, the run has three phases.
/// 1. The calling thread makes one model instance per thread, at most one per drawn pair. Then it
///    draws and checks the samples of every drawn pair, in pair order, from the one seeded stream.
/// 2. Worker threads evaluate the drawn pairs. Each item is one whole pair, evaluated batch by
///    batch with one model instance. Before every batch, a worker checks cancellation, the
///    deadline, and the inputs, as the serial loop does. After a pair fails, every pair with a
///    higher index stops before it borrows a model instance and before its next batch. A pair with
///    a lower index always continues.
/// 3. The calling thread replays the pairs in pair order: it joins the batches, labels the pairs,
///    copies the reused pairs, and reports the progress. Between two changes of the progress
///    counts, it checks cancellation and the deadline wherever the serial loop checks them. It
///    returns the first error of that order.
///
/// Theory: after its samples exist, a drawn pair depends on no other pair. Its model instance gives
/// outputs that depend only on its input rows, so the pairs are independent work items. The Worst
/// marker criterion draws no random value, so phase 1 takes the values of the stream in the order
/// of the serial loop. So the samples, labels, markers, records, and counts equal those of one
/// worker. The Random criterion draws its markers from the same stream between the samples of two
/// pairs, so the samples of a later pair depend on the labels of an earlier one. When the three
/// phases run, the Random criterion is therefore an input error.
///
/// Stops: phase 3 changes the progress counts in the order of the serial loop, so on an error
/// `control` holds the counts that the serial loop holds at that error. Every pair below the first
/// failed pair runs to its end, because only pairs with a higher index stop early. So a model error
/// or panic gives the error and the counts of one worker. Phase 3 also makes the control checks of
/// the serial loop at the same points, before it records or counts the work that follows them.
/// So a cancellation or a deadline that phase 3 sees stops it at the same pair and batch as one
/// worker, with the same error and counts. A caller sees only the progress that phase 3 reports.
/// For example, an observer of `JobControl::with_progress_observer` that cancels after the first
/// completed pair stops both runs before the second pair, with the counts of that one pair. A stop
/// in phases 1 or 2, before any progress is reported, stops phase 3 at its first check, as the
/// serial loop stops before its first pair. The work that the workers did for the pairs after the
/// stop, sampler calls included, is not counted, and its output is dropped. A panic of model or
/// sampler code is held with its pair, and phase 3 continues it on the calling thread at the place
/// of the serial loop.
///
/// Serial cases: a live input observer is caller code that the serial loop calls before every
/// batch. On worker threads it would run at the same time as other calls and out of pair order, so
/// it runs only in the serial loop. A custom sampler receives `control`. It can cancel the run or
/// use up the deadline, and the moment of that stop then depends on the sampler, not on timing.
/// Phase 1 draws all samples before the first model call, so that stop would come before the
/// evaluation of the earlier pairs, which the serial loop evaluates first. This function therefore
/// draws only with `BuiltinProjectionSampler`, which never cancels `control`.
///
/// Requirements and limits: `evaluator` and every instance of `more_evaluators` must be
/// independent: no shared hidden state, no dependence on earlier calls, and no call of
/// `JobControl::cancel`. A model that cancels `control` stops the earlier pairs on other workers,
/// so the run can stop at an earlier pair than the serial loop. With independent instances, the
/// result does not depend on the worker count. A factory failure of `more_evaluators` stops the run
/// before the first sample. The progress counts advance only in phase 3, so a live progress display
/// stays still while the workers evaluate.
pub fn compute_projections_in_parallel(
    domain: &XRayDomain,
    evaluator: &mut (dyn XRayEvaluator + Send),
    more_evaluators: &(dyn Fn() -> Result<Box<dyn XRayEvaluator + Send>> + Sync),
    seed: u64,
    control: &JobControl,
    workers: WorkerCount,
) -> Result<ProjectionResult> {
    let live_observer =
        domain.evaluator_input_observer_live() || domain.sampler_input_observer_live();
    if workers.is_serial() || domain.config().sample_data.is_some() || live_observer {
        return compute_projections(domain, evaluator, seed, control);
    }
    let config = domain.config();
    config.validate()?;
    let mut plan = config.plan_workload()?;
    if config.marker_criterion == MarkerCriterion::Random {
        return Err(XRayError::InvalidInput(
            "more than one projection worker needs the worst marker criterion; the random criterion draws its markers from the sample stream between pairs".into(),
        ));
    }
    control.check()?;
    let start = Instant::now();
    let producing_configuration = domain.stamp_checked(control)?;
    let pairs = config.projection_pairs();
    let sources = config.sample_sources();

    // Phase 1: one model instance per thread, then the samples of every drawn pair in pair order.
    let drawn_count = sources.iter().filter(|source| source.is_none()).count();
    let threads = workers.get().min(drawn_count);
    let mut extra_evaluators = Vec::with_capacity(threads.saturating_sub(1));
    for _ in 1..threads {
        extra_evaluators.push(more_evaluators()?);
    }
    let mut instances: Vec<&mut (dyn XRayEvaluator + Send)> = Vec::with_capacity(threads);
    instances.push(evaluator);
    for instance in &mut extra_evaluators {
        instances.push(instance.as_mut());
    }
    let instances = Mutex::new(instances);
    let mut sampler = BuiltinProjectionSampler;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sampling = SamplingDiagnostics::default();
    let solution = config.solution_box()?;
    let design = config.design_space()?;
    let mut drawn = Vec::with_capacity(drawn_count);
    let mut draw_failure = None;
    for (&pair, source) in pairs.iter().zip(&sources) {
        if source.is_some() {
            continue;
        }
        // A panic of sampler code stops phase 1 like an error. Phase 3 raises it again after the
        // earlier pairs, where the serial loop raises it.
        let draw = std::panic::catch_unwind(AssertUnwindSafe(|| {
            draw_pair(
                domain,
                [&solution, &design],
                pair,
                &mut sampler,
                &mut rng,
                &mut sampling,
                &producing_configuration,
                control,
            )
        }));
        match draw.unwrap_or_else(|payload| {
            Err(DrawFailure {
                recorded: None,
                cause: Stop::Panic(payload),
            })
        }) {
            Ok(outcome) => drawn.push(outcome),
            Err(failure) => {
                draw_failure = Some(failure);
                break;
            }
        }
    }

    // Phase 2: each drawn pair reads only its own samples and uses one model instance at a time,
    // so the pairs are independent and the order in which the workers finish changes no output.
    // `first_failure` holds the lowest index of a failed pair. Phase 3 stops at that pair, so a
    // pair above it can stop early, and every pair below it must run to its end.
    let first_failure = AtomicUsize::new(usize::MAX);
    let evaluations = map_ordered(workers, &drawn, |index, outcome| {
        let evaluation = evaluate_drawn_pair(
            &instances,
            index,
            &first_failure,
            &outcome.samples,
            domain,
            &producing_configuration,
            control,
        );
        if evaluation.failure.is_some() {
            // A pair that stopped early has a higher index, so this leaves the minimum unchanged.
            first_failure.fetch_min(index, Ordering::AcqRel);
        }
        evaluation
    });

    // Phase 3: join, label, and report in pair order, as the serial loop does. Between two changes
    // of the counts, this loop checks the control wherever the serial loop checks it, so a stop
    // seen here returns at the step of the serial loop, with its counts.
    let mut evaluated = drawn.into_iter().zip(evaluations);
    let mut projections: Vec<Projection> = Vec::with_capacity(pairs.len());
    let mut batches = 0;
    let mut expected_schema = None;
    for (&pair, source) in pairs.iter().zip(&sources) {
        // The serial check before every pair, and the check of the built-in sampler.
        control.check()?;
        if let Some(&source) = source.as_ref() {
            let mut copy = projections[source].clone();
            copy.pair = pair;
            projections.push(copy);
            control.advance(0, 1, 0)?;
            continue;
        }
        let Some((outcome, evaluation)) = evaluated.next() else {
            // Phase 1 stopped at this pair. The serial loop records a returned sampler call
            // and checks the control before it checks the samples.
            let failure = draw_failure.take().ok_or_else(|| {
                XRayError::Worker("a drawn pair has neither samples nor a sampling failure".into())
            })?;
            if let Some(outcome) = &failure.recorded {
                control.record_sampling(outcome)?;
                control.check()?;
            }
            return Err(failure.cause.raise());
        };
        control.record_sampling(&outcome)?;
        // The serial checks after the sampler call, around the input check, and before batch one.
        control.check()?;
        let samples = outcome.samples;
        let mut arrays = PairArrays::new(samples.nrows(), config);
        for batch in evaluation.batches {
            // The serial check before every evaluator batch: after the pair arrays exist, and after
            // the join of the previous batch. A stop there leaves this batch uncounted, as in the
            // serial loop. Checks with no counted work between them act as one check, because a
            // cancellation or a passed deadline stays in effect.
            control.check()?;
            control.advance(batch.rows.len(), 0, 0)?;
            // The serial check after the evaluator return.
            control.check()?;
            arrays.join_batch(
                batch.output,
                batch.rows,
                &mut expected_schema,
                &mut plan,
                config,
            )?;
            batches += 1;
        }
        // Only a pair above the first failed pair stops early. This loop returns at the first
        // failed pair, so it never reaches a pair that stopped early.
        if let Some(failure) = evaluation.failure {
            // The serial loop checks the control before it calls the evaluator for the failed batch.
            control.check()?;
            if let Some(rows) = failure.returned_rows {
                control.advance(rows, 0, 0)?;
                control.check()?;
            }
            return Err(failure.cause.raise());
        }
        // The Worst criterion draws nothing, so the stream stays as the serial loop leaves it.
        let labels = label_panel(&arrays.raw_p, &arrays.raw_f, config, &mut rng)?;
        projections.push(arrays.into_projection(pair, Arc::new(samples), labels, config));
        control.advance(0, 1, 0)?;
    }
    control.check()?;
    if !domain.stamp_matches_checked(&producing_configuration, control)? {
        return Err(XRayError::StaleResult);
    }
    Ok(ProjectionResult {
        projections,
        producing_configuration,
        configuration: config.clone(),
        work_plan: plan,
        seed,
        random_algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        evaluation_batches: batches,
        sampling,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        relabel: None,
    })
}

/// Why a pair stops `compute_projections_in_parallel`: an error, or a panic of model or sampler
/// code. Phase 3 returns the error, or continues the panic, at the place of the serial loop.
enum Stop {
    Error(XRayError),
    Panic(Box<dyn std::any::Any + Send>),
}

impl Stop {
    /// Return the error, or continue the panic on the calling thread.
    fn raise(self) -> XRayError {
        match self {
            Self::Error(error) => error,
            Self::Panic(payload) => std::panic::resume_unwind(payload),
        }
    }
}

/// The first failure of phase 1 of `compute_projections_in_parallel`.
struct DrawFailure {
    /// The sampler return of the failed pair when the serial loop records it before the failure.
    recorded: Option<SamplingOutcome>,
    cause: Stop,
}

/// Draw and check the samples of one pair, with the steps and checks of the serial loop.
///
/// Inputs: the domain, the solution box and the design space, the pair, the built-in sampler, the
/// shared stream, the sampling record of the result, the producing stamp, and the job control.
/// Output: the sampler return, or the failure. Unlike the serial loop, this function does not
/// record the call in `control`; phase 3 of `compute_projections_in_parallel` records it in pair
/// order, so the progress counts on an error equal those of the serial loop.
#[allow(clippy::too_many_arguments)]
fn draw_pair(
    domain: &XRayDomain,
    [solution, design]: [&DesignBox; 2],
    pair: [usize; 2],
    sampler: &mut BuiltinProjectionSampler,
    rng: &mut ChaCha8Rng,
    sampling: &mut SamplingDiagnostics,
    stamp: &ConfigurationStamp,
    control: &JobControl,
) -> std::result::Result<SamplingOutcome, DrawFailure> {
    let config = domain.config();
    let unrecorded = |error| DrawFailure {
        recorded: None,
        cause: Stop::Error(error),
    };
    control.check().map_err(unrecorded)?;
    let bounds = pair_sampling_box(solution, design, pair).map_err(unrecorded)?;
    let outcome = sampler
        .sample(
            &bounds,
            config.samples_per_pair,
            rng,
            &config.projection_sampling,
            control,
        )
        .map_err(unrecorded)?;
    sampling.record(&outcome).map_err(unrecorded)?;
    let checked = control
        .check()
        .and_then(|()| {
            validate_projection_samples(&outcome.samples, &bounds, config.samples_per_pair)
        })
        .and_then(|()| inputs_unchanged(domain, stamp, control));
    match checked {
        Ok(()) => Ok(outcome),
        Err(error) => Err(DrawFailure {
            recorded: Some(outcome),
            cause: Stop::Error(error),
        }),
    }
}

/// One evaluator return of a drawn pair that `validate_batch` accepted.
struct EvaluatedBatch {
    rows: std::ops::Range<usize>,
    output: XRayEvaluation,
}

/// The first failure of a drawn pair in phase 2.
struct BatchFailure {
    /// The rows of an evaluator call that returned before the failure. The serial loop counts them.
    returned_rows: Option<usize>,
    cause: Stop,
}

/// The evaluated batches of one drawn pair, up to its first failure.
struct PairEvaluation {
    batches: Vec<EvaluatedBatch>,
    failure: Option<BatchFailure>,
}

/// The failure of a pair that stopped because a pair with a lower index failed. Phase 3 returns at
/// that lower pair first, so this error is never returned while the stop rule holds.
fn stopped_early() -> BatchFailure {
    BatchFailure {
        returned_rows: None,
        cause: Stop::Error(XRayError::Worker(
            "a projection pair after a failed pair stopped early".into(),
        )),
    }
}

/// Evaluate one drawn pair with a free model instance of `instances`, and return the instance.
///
/// Inputs: the model instances, the index of the pair among the drawn pairs, the lowest index of a
/// failed pair (`usize::MAX` for none), the samples, the domain, the producing stamp, and the job
/// control. Output: the accepted batches and the first failure, as `evaluate_pair_batches` gives.
/// A panic of model code becomes the failure of this pair, and the instance that panicked is not
/// used again.
///
/// A pair above a failed pair stops before it borrows an instance. So a pair below every failure
/// always finds a free instance. `compute_projections_in_parallel` makes one instance per thread,
/// and a thread holds at most one instance at a time. A thread whose pair panicked loses its
/// instance, but it borrows no other: its later pairs lie above its own failure, which it records
/// before it takes a new pair. So the lost instances never exceed the threads that borrow no more.
fn evaluate_drawn_pair(
    instances: &Mutex<Vec<&mut (dyn XRayEvaluator + Send)>>,
    index: usize,
    first_failure: &AtomicUsize,
    samples: &Array2<f64>,
    domain: &XRayDomain,
    stamp: &ConfigurationStamp,
    control: &JobControl,
) -> PairEvaluation {
    if index > first_failure.load(Ordering::Acquire) {
        return PairEvaluation {
            batches: Vec::new(),
            failure: Some(stopped_early()),
        };
    }
    let taken = instances
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop();
    let Some(evaluator) = taken else {
        return PairEvaluation {
            batches: Vec::new(),
            failure: Some(BatchFailure {
                returned_rows: None,
                cause: Stop::Error(XRayError::Worker(
                    "no free model instance for a projection pair".into(),
                )),
            }),
        };
    };
    let mut batches = Vec::new();
    let finished = std::panic::catch_unwind(AssertUnwindSafe(|| {
        evaluate_pair_batches(
            &mut *evaluator,
            index,
            first_failure,
            samples,
            domain,
            stamp,
            control,
            &mut batches,
        )
    }));
    let failure = match finished {
        Ok(failure) => {
            instances
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(evaluator);
            failure
        }
        Err(payload) => Some(BatchFailure {
            returned_rows: None,
            cause: Stop::Panic(payload),
        }),
    };
    PairEvaluation { batches, failure }
}

/// Evaluate the batches of one pair with the checks of the serial loop, up to the first failure.
///
/// Inputs: the model instance, the index of the pair among the drawn pairs, the lowest index of a
/// failed pair, the samples, the domain, the producing stamp, the job control, and the list that
/// receives the accepted batches. Before each batch: the failed pairs, cancellation, the deadline,
/// and the inputs. After each evaluator return: the deadline and `validate_batch`. Output: the
/// accepted batches in `batches`, and the failure, if any. The schema check across batches and
/// pairs needs the earlier pairs, so phase 3 does it.
///
/// A pair stops before its next batch when a pair with a lower index has failed. Phase 3 returns
/// at that lower pair, so it never reads the stopped pair, and the stop saves model work. A failed
/// pair with a higher index never stops this pair, because phase 3 needs this pair first.
#[allow(clippy::too_many_arguments)]
fn evaluate_pair_batches(
    evaluator: &mut dyn XRayEvaluator,
    index: usize,
    first_failure: &AtomicUsize,
    samples: &Array2<f64>,
    domain: &XRayDomain,
    stamp: &ConfigurationStamp,
    control: &JobControl,
    batches: &mut Vec<EvaluatedBatch>,
) -> Option<BatchFailure> {
    let config = domain.config();
    let n = samples.nrows();
    for offset in (0..n).step_by(config.batch_size) {
        if index > first_failure.load(Ordering::Acquire) {
            return Some(stopped_early());
        }
        let end = (offset + config.batch_size.min(n - offset)).min(n);
        let returned = control
            .check()
            .and_then(|()| inputs_unchanged(domain, stamp, control))
            .and_then(|()| {
                evaluator.evaluate(
                    samples.slice_axis(Axis(0), Slice::from(offset..end)),
                    config,
                )
            });
        let output = match returned {
            Ok(output) => output,
            Err(error) => {
                return Some(BatchFailure {
                    returned_rows: None,
                    cause: Stop::Error(error),
                });
            }
        };
        if let Err(error) = control
            .check()
            .and_then(|()| validate_batch(&output, end - offset, config))
        {
            return Some(BatchFailure {
                returned_rows: Some(end - offset),
                cause: Stop::Error(error),
            });
        }
        batches.push(EvaluatedBatch {
            rows: offset..end,
            output,
        });
    }
    None
}

/// Return `Ok` when `stamp` still describes the domain, and `XRayError::StaleResult` otherwise.
/// The checks and errors are those of `stamp_matches_checked`.
fn inputs_unchanged(
    domain: &XRayDomain,
    stamp: &ConfigurationStamp,
    control: &JobControl,
) -> Result<()> {
    if domain.stamp_matches_checked(stamp, control)? {
        Ok(())
    } else {
        Err(XRayError::StaleResult)
    }
}

/// Return the sampling box of one pair.
///
/// Input: the selected solution box, the outer design space, and the pair of shown coordinates.
/// Output: a box whose two shown coordinates span the design space and whose other coordinates
/// stay inside the solution box.
fn pair_sampling_box(
    solution: &DesignBox,
    design: &DesignBox,
    pair: [usize; 2],
) -> Result<DesignBox> {
    let mut lower = solution.lower().clone();
    let mut upper = solution.upper().clone();
    for &i in &pair {
        lower[i] = design.lower()[i];
        upper[i] = design.upper()[i];
    }
    Ok(DesignBox::new(lower, upper)?)
}

/// The row-aligned arrays of one model pair, filled one evaluator batch after another.
struct PairArrays {
    raw_p: Array2<f64>,
    raw_f: Array2<f64>,
    measure_p: Option<Array2<f64>>,
    measure_f: Option<Array2<f64>>,
    numeric_channels: BTreeMap<String, NumericChannel>,
    chunk_lengths: Vec<usize>,
    batch_metadata: Vec<EvaluatorMetadata>,
}

impl PairArrays {
    /// Return zero deficit matrices for `rows` samples and no batch yet.
    fn new(rows: usize, config: &XRayConfig) -> Self {
        Self {
            raw_p: Array2::zeros((rows, config.quantities.len())),
            raw_f: Array2::zeros((rows, config.physical_quantities.len())),
            measure_p: None,
            measure_f: None,
            numeric_channels: BTreeMap::new(),
            chunk_lengths: Vec::new(),
            batch_metadata: Vec::new(),
        }
    }

    /// Join one evaluator batch that `validate_batch` accepted for the sample rows `rows`.
    ///
    /// The first batch of a run fixes the numeric channel schema in `expected_schema` and writes
    /// the retained channel layout and its byte count into `plan`. Every later batch, also of a
    /// later pair, must have the same schema. Output: an error for a changed schema or an
    /// overflowing channel row count; otherwise the batch rows are copied into the arrays.
    fn join_batch(
        &mut self,
        output: XRayEvaluation,
        rows: std::ops::Range<usize>,
        expected_schema: &mut Option<Vec<NumericChannelLayout>>,
        plan: &mut XRayWorkPlan,
        config: &XRayConfig,
    ) -> Result<()> {
        let (qp, qf) = (config.quantities.len(), config.physical_quantities.len());
        let n = self.raw_p.nrows();
        let schema = numeric_layout(
            qp,
            qf,
            output.performance_measure.as_ref().map(Array2::ncols),
            output.physical_measure.as_ref().map(Array2::ncols),
            &output.numeric_channels,
        )?;
        if expected_schema
            .as_ref()
            .is_some_and(|expected| expected != &schema)
        {
            return Err(XRayError::InvalidInput(
                "numeric channel schema changed between evaluator batches or projection pairs"
                    .into(),
            ));
        }
        if expected_schema.is_none() {
            plan.numeric_channel_layout = numeric_layout(
                qp,
                qf,
                output
                    .performance_measure
                    .as_ref()
                    .filter(|_| config.retain_raw_measures)
                    .map(Array2::ncols),
                output
                    .physical_measure
                    .as_ref()
                    .filter(|_| config.retain_raw_measures)
                    .map(Array2::ncols),
                &output.numeric_channels,
            )?;
            plan.retained_numeric_bytes =
                retained_numeric_bytes(&plan.numeric_channel_layout, plan.sample_count)?;
            *expected_schema = Some(schema);
        }
        self.chunk_lengths.push(rows.len());
        self.batch_metadata.push(output.metadata);
        for (name, channel) in output.numeric_channels {
            let aggregate = self
                .numeric_channels
                .entry(name)
                .or_insert_with(|| NumericChannel {
                    rows: 0,
                    columns: channel.columns,
                    dtype: channel.dtype.clone(),
                    bytes: Vec::new(),
                });
            aggregate.rows = aggregate.rows.checked_add(channel.rows).ok_or_else(|| {
                XRayError::InvalidInput("numeric channel row count overflows".into())
            })?;
            aggregate.bytes.extend_from_slice(&channel.bytes);
        }
        let rows = Slice::from(rows);
        self.raw_p
            .slice_axis_mut(Axis(0), rows)
            .assign(output.evaluation.performance_deficit());
        self.raw_f
            .slice_axis_mut(Axis(0), rows)
            .assign(output.evaluation.physical_feasibility_deficit());
        if config.retain_raw_measures {
            if let Some(data) = output.performance_measure {
                self.measure_p
                    .get_or_insert_with(|| Array2::zeros((n, qp)))
                    .slice_axis_mut(Axis(0), rows)
                    .assign(&data);
            }
            if let Some(data) = output.physical_measure {
                self.measure_f
                    .get_or_insert_with(|| Array2::zeros((n, qf)))
                    .slice_axis_mut(Axis(0), rows)
                    .assign(&data);
            }
        }
        Ok(())
    }

    /// Return the projection of `pair` with these arrays, its `samples`, and its `labels`.
    fn into_projection(
        self,
        pair: [usize; 2],
        samples: Arc<Array2<f64>>,
        labels: PanelLabels,
        config: &XRayConfig,
    ) -> Projection {
        Projection {
            pair,
            samples,
            performance_deficit: Arc::new(self.raw_p),
            physical_deficit: Arc::new(self.raw_f),
            performance_active: config
                .quantities
                .iter()
                .map(|quantity| quantity.active)
                .collect(),
            numeric_channels: Arc::new(self.numeric_channels),
            chunk_lengths: self.chunk_lengths,
            batch_metadata: Arc::new(self.batch_metadata),
            performance_measure: self.measure_p.map(Arc::new),
            physical_measure: self.measure_f.map(Arc::new),
            score: labels.score,
            is_good_performance: labels.is_good_performance,
            is_physically_feasible: labels.is_physically_feasible,
            is_acceptable: labels.is_acceptable,
            is_useful: labels.is_useful,
            model_rejected: labels.model_rejected,
            violated_requirement: labels.violated_requirement,
            source_indices: None,
        }
    }
}

/// The labels, scores, rejection flags, and markers of one model panel.
pub(crate) struct PanelLabels {
    pub(crate) score: Arc<Vec<f64>>,
    pub(crate) is_good_performance: Arc<Vec<bool>>,
    pub(crate) is_physically_feasible: Arc<Vec<bool>>,
    pub(crate) is_acceptable: Arc<Vec<bool>>,
    pub(crate) is_useful: Arc<Vec<bool>>,
    pub(crate) model_rejected: Arc<Vec<bool>>,
    pub(crate) violated_requirement: Arc<Vec<Option<usize>>>,
}

/// Label the rows of one model panel from its raw deficits and the current configuration.
///
/// Input: aligned raw performance and physical deficits without NaN, and the generator of the
/// Random marker criterion. Output: the labels of `label_evaluation` on the effective deficits
/// (inactive finite performance deficits masked to negative infinity), the rejection flag of each
/// row (some raw deficit is positive infinity), and the marker of each bad row that is not rejected.
/// The Random criterion draws one value per marked row, in row order. Worst draws nothing.
/// `compute_projections` and `relabel_projections` both use this function, so a relabel computes
/// the labels with the same steps as a model run.
pub(crate) fn label_panel(
    raw_p: &Array2<f64>,
    raw_f: &Array2<f64>,
    config: &XRayConfig,
    rng: &mut impl Rng,
) -> Result<PanelLabels> {
    let n = raw_p.nrows();
    // The labels need an owned evaluation, and the projection keeps the raw deficits, so this
    // makes one copy of each deficit matrix.
    let effective = masked_deficits(raw_p, raw_f, config)?;
    let labels = label_evaluation(&effective, config.requirement_space)?;
    let rejected: Vec<bool> = (0..n)
        .map(|r| {
            raw_p
                .row(r)
                .iter()
                .chain(raw_f.row(r).iter())
                .any(|&x| x == f64::INFINITY)
        })
        .collect();
    let violated = (0..n)
        .map(|r| {
            if rejected[r] || labels.is_good_performance[r] {
                return None;
            }
            marked_requirement(
                effective.performance_deficit().row(r),
                config.marker_criterion,
                rng,
            )
        })
        .collect();
    Ok(PanelLabels {
        score: Arc::new(labels.score.to_vec()),
        is_good_performance: Arc::new(labels.is_good_performance.to_vec()),
        is_physically_feasible: Arc::new(labels.is_physically_feasible.to_vec()),
        is_acceptable: Arc::new(labels.is_acceptable.to_vec()),
        is_useful: Arc::new(labels.is_useful.to_vec()),
        model_rejected: Arc::new(rejected),
        violated_requirement: Arc::new(violated),
    })
}

/// Return the performance requirement that marks one bad sample, or `None` when no deficit is positive.
///
/// Input: the effective performance deficits of one row that is not rejected, without NaN.
/// Inactive quantities hold negative infinity there, so they are never marked.
/// `Worst` returns the first column with the largest positive deficit: a later column replaces the
/// kept one only when its deficit is strictly larger. `Random` draws one positive column uniformly
/// with one call `rng.random_range(0..count)`, where `count` is the number of positive columns.
/// So both criteria need no list of the violated columns, and the random stream is one draw per
/// row with a violation, in row order.
pub(crate) fn marked_requirement(
    deficits: ArrayView1<'_, f64>,
    criterion: MarkerCriterion,
    rng: &mut impl Rng,
) -> Option<usize> {
    match criterion {
        MarkerCriterion::Worst => {
            let mut worst: Option<(usize, f64)> = None;
            for (column, &deficit) in deficits.iter().enumerate() {
                if deficit > 0.0 && worst.is_none_or(|(_, largest)| deficit > largest) {
                    worst = Some((column, deficit));
                }
            }
            worst.map(|(column, _)| column)
        }
        MarkerCriterion::Random => {
            let count = deficits.iter().filter(|&&deficit| deficit > 0.0).count();
            if count == 0 {
                return None;
            }
            let ordinal = rng.random_range(0..count);
            deficits
                .iter()
                .enumerate()
                .filter(|&(_, &deficit)| deficit > 0.0)
                .nth(ordinal)
                .map(|(column, _)| column)
        }
    }
}

/// Describe retained evaluator arrays without counting samples, labels, or arbitrary metadata.
/// Every extra channel keeps its exact dtype. Deficits and native raw measures use little-endian f64.
pub(crate) fn numeric_layout(
    performance_columns: usize,
    physical_columns: usize,
    performance_measure_columns: Option<usize>,
    physical_measure_columns: Option<usize>,
    extra: &BTreeMap<String, NumericChannel>,
) -> Result<Vec<NumericChannelLayout>> {
    let mut layout = Vec::new();
    for (name, columns) in [
        ("performance_deficit", Some(performance_columns)),
        ("physical_deficit", Some(physical_columns)),
        ("performance_measure", performance_measure_columns),
        ("physical_measure", physical_measure_columns),
    ] {
        if let Some(columns) = columns {
            layout.push(NumericChannelLayout {
                name: name.into(),
                columns,
                element_bytes: 8,
                dtype: "<f8".into(),
            });
        }
    }
    for (name, channel) in extra {
        if matches!(
            name.as_str(),
            "performance_deficit"
                | "physical_deficit"
                | "physical_feasibility_deficit"
                | "performance_measure"
                | "physical_measure"
        ) {
            return Err(XRayError::InvalidInput(
                "extra numeric channels must not duplicate primary channel names".into(),
            ));
        }
        channel.validate()?;
        layout.push(NumericChannelLayout {
            name: name.clone(),
            columns: channel.columns,
            element_bytes: channel.element_bytes()?,
            dtype: channel.dtype.clone(),
        });
    }
    Ok(layout)
}

/// Count the bytes of the declared retained numeric channels with checked integer arithmetic.
/// The count is rows times bytes per row. It counts each panel row, also where panels share one
/// array, so it can exceed the memory that the shared arrays use.
pub(crate) fn retained_numeric_bytes(
    layout: &[NumericChannelLayout],
    rows: usize,
) -> Result<usize> {
    let bytes_per_row = layout.iter().try_fold(0usize, |total, channel| {
        channel
            .columns
            .checked_mul(channel.element_bytes)
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| XRayError::InvalidInput("numeric channel byte count overflows".into()))
    })?;
    bytes_per_row
        .checked_mul(rows)
        .ok_or_else(|| XRayError::InvalidInput("retained numeric byte count overflows".into()))
}
