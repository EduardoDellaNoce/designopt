//! Background jobs: one calculation at a time, with cooperative cancellation and deadline.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    BuiltinProjectionSampler, EvaluatorRegistry, OptimizationResult, ProjectionResult,
    RelabelScope, Result, SamplingDiagnostics, SamplingOutcome, StoredTrimResult, XRayDomain,
    XRayError, compute_optimization, compute_projections_in_parallel, compute_projections_reusing,
    compute_projections_with_sampler, relabel_projections,
};
use designopt_core::parallel::WorkerCount;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// The completed work of a job. The counts never estimate work inside a running model call or solver stage.
#[derive(Debug, Clone, Default)]
pub struct JobProgress {
    /// Rows of evaluator calls that returned, also rows discarded after a later cancellation.
    pub evaluated_rows: usize,
    /// Completed projection pairs.
    pub completed_pairs: usize,
    /// Completed optimization iterations.
    pub completed_iterations: usize,
    /// Seconds since the control was created.
    pub elapsed_seconds: f64,
    /// The sampler calls that returned, also calls whose output was later discarded.
    pub sampling: SamplingDiagnostics,
}

/// A caller function that receives a copy of the progress counts after each change of them.
/// [`JobControl::with_progress_observer`] attaches one.
pub type ProgressObserver = Arc<dyn Fn(&JobProgress) + Send + Sync>;

/// The shared cancellation flag, progress counts, elapsed-time limit, and progress observer of one calculation.
///
/// Cancellation and the deadline are cooperative: a calculation calls [`check`](Self::check) between batches,
/// pairs, and stages, and stops with no partial result. No check interrupts an evaluator call that is running.
/// Clones share the flag and the counts.
#[derive(Clone)]
pub struct JobControl {
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<JobProgress>>,
    start: Instant,
    limit: Duration,
    /// Called after each change of the progress counts. Default: none.
    observer: Option<ProgressObserver>,
}

impl JobControl {
    /// Start the clock with an elapsed-time limit of `maximum_seconds`, positive and finite.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for zero, a negative or nonfinite value, or a value that does not fit a
    /// [`Duration`].
    pub fn new(maximum_seconds: f64) -> Result<Self> {
        let limit = Duration::try_from_secs_f64(maximum_seconds).map_err(|_| {
            XRayError::InvalidInput(
                "deadline seconds must be finite, nonnegative, and representable".into(),
            )
        })?;
        if limit.is_zero() {
            return Err(XRayError::InvalidInput(
                "deadline seconds must be positive".into(),
            ));
        }
        Ok(Self {
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(Mutex::new(JobProgress::default())),
            start: Instant::now(),
            limit,
            observer: None,
        })
    }
    /// Return this control with a progress observer.
    ///
    /// The control calls `observer` with a copy of the progress counts and the elapsed seconds after each change of the counts: a
    /// returned sampler call, returned evaluator rows, a completed pair, or a completed iteration.
    /// The call runs on the thread that changes the counts, before that thread checks the control
    /// again. So an observer that cancels a clone of this control stops the calculation at its next
    /// check. A projection run makes the same changes and checks in the same order for every worker
    /// count, so such a stop gives the same error and counts for every worker count. The calculation
    /// waits for the observer, so the observer must return quickly. Clones made after this call keep
    /// the observer; clones made before it do not get it.
    pub fn with_progress_observer(mut self, observer: ProgressObserver) -> Self {
        self.observer = Some(observer);
        self
    }
    /// Request cancellation. The calculation stops at its next [`check`](Self::check).
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
    /// Return whether cancellation was requested. The deadline does not change this answer.
    pub fn cancellation_requested(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
    /// Return `Ok` while the calculation can continue.
    ///
    /// # Errors
    ///
    /// [`XRayError::Cancelled`] after [`cancel`](Self::cancel), otherwise [`XRayError::DeadlineExceeded`] when the
    /// elapsed time reaches the limit.
    pub fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(XRayError::Cancelled);
        }
        if self.start.elapsed() >= self.limit {
            return Err(XRayError::DeadlineExceeded);
        }
        Ok(())
    }
    /// Return a copy of the completed counts with the current elapsed seconds.
    ///
    /// # Errors
    ///
    /// [`XRayError::Worker`] when a panic poisoned the progress lock.
    pub fn progress(&self) -> Result<JobProgress> {
        let mut progress = self
            .progress
            .lock()
            .map_err(|_| XRayError::Worker("progress lock poisoned".into()))?
            .clone();
        progress.elapsed_seconds = self.start.elapsed().as_secs_f64();
        Ok(progress)
    }
    /// Increment returned evaluator work or a completed algorithm stage, including returned work discarded after cancellation.
    /// Then pass the new counts to the progress observer, if any.
    pub(crate) fn advance(&self, rows: usize, pairs: usize, iterations: usize) -> Result<()> {
        let changed = {
            let mut p = self
                .progress
                .lock()
                .map_err(|_| XRayError::Worker("progress lock poisoned".into()))?;
            p.evaluated_rows = p
                .evaluated_rows
                .checked_add(rows)
                .ok_or_else(|| XRayError::Worker("row count overflow".into()))?;
            p.completed_pairs += pairs;
            p.completed_iterations += iterations;
            self.observer.as_ref().map(|_| p.clone())
        };
        self.notify(changed);
        Ok(())
    }
    /// Record one returned sampler call, including work later discarded after cancellation or invalid output.
    /// Then pass the new counts to the progress observer, if any.
    pub(crate) fn record_sampling(&self, outcome: &SamplingOutcome) -> Result<()> {
        let changed = {
            let mut p = self
                .progress
                .lock()
                .map_err(|_| XRayError::Worker("progress lock poisoned".into()))?;
            p.sampling.record(outcome)?;
            self.observer.as_ref().map(|_| p.clone())
        };
        self.notify(changed);
        Ok(())
    }
    /// Pass `changed`, a copy of the new counts, with the elapsed seconds to the observer.
    /// The progress lock is free during the call, so the observer can read `progress`.
    fn notify(&self, changed: Option<JobProgress>) {
        if let (Some(observer), Some(mut progress)) = (&self.observer, changed) {
            progress.elapsed_seconds = self.start.elapsed().as_secs_f64();
            observer(&progress);
        }
    }
}

/// The calculation of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    /// Compute every projection: [`compute_projections`](crate::compute_projections), or the selection of stored
    /// rows.
    Projections,
    /// Box solution space optimization, or the trim of stored rows ([`trim_stored_box`](crate::trim_stored_box)).
    Optimization,
    /// A relabel of retained model projections ([`relabel_projections`](crate::relabel_projections)). No sampler
    /// or model runs. [`XRayWorker::start_relabel`] starts it; [`XRayWorker::start`] rejects it.
    Relabel,
}

/// The complete result of a job. A commit to the session still checks its producing inputs.
#[derive(Debug)]
pub enum JobResult {
    /// The result of a projection or relabel job.
    Projections(Box<ProjectionResult>),
    /// The result of an optimization job on a model.
    Optimization(Box<OptimizationResult>),
    /// The result of an optimization job on stored observations, where no model or sampler runs.
    StoredTrim(Box<StoredTrimResult>),
}

/// The result of a finished job and its final progress.
///
/// The worker captures the progress after the calculation, before it returns. A cancellation or an error keeps
/// the completed counts.
#[derive(Debug)]
pub struct JobCompletion {
    /// The same success or failure that [`XRayWorker::poll`] returns.
    pub result: Result<JobResult>,
    /// Final counts and elapsed seconds, or an independent progress failure.
    /// A poisoned progress lock or an uncaught shutdown panic makes this evidence unavailable.
    pub progress: Result<JobProgress>,
}

/// A job that builds on retained projections instead of starting from the inputs alone.
enum RetainedWork {
    /// A relabel of the retained projections with the admitted scope (see `relabel_projections`).
    Relabel(Box<ProjectionResult>, RelabelScope),
    /// A projection run that copies the unchanged pairs of the retained projections
    /// (see `compute_projections_reusing`).
    Reuse(Box<ProjectionResult>),
}

struct ActiveJob {
    receiver: Receiver<Result<JobResult>>,
    handle: JoinHandle<Result<JobProgress>>,
    control: JobControl,
    kind: JobKind,
    /// The worker ran `check_projection_record` on a projection result before it returned it.
    /// Only the native window reads it, so a build without the `gui` feature does not.
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    checked_records: bool,
}

/// A background worker that runs at most one job at a time.
///
/// A job computes on a snapshot of the domain with its own model instance, so the live session stays editable
/// while it runs. A result reaches the session only through an explicit commit, which checks that its producing
/// inputs still match. The deadline of a job is [`XRayConfig::limits`](crate::XRayConfig::limits). Cancellation
/// and the deadline are cooperative (see [`JobControl`]); a model call that never returns keeps the worker busy.
#[derive(Default)]
pub struct XRayWorker {
    active: Option<ActiveJob>,
    /// Threads for the model evaluation of a projection job. Default: one.
    workers: WorkerCount,
}

impl XRayWorker {
    /// Choose the number of threads that a model projection job uses for its pairs.
    ///
    /// Input: `workers`, the largest number of threads. Default: `WorkerCount::ONE`, the serial loop
    /// of [`compute_projections_with_sampler`](crate::compute_projections_with_sampler) on the job thread. With
    /// more workers, a later model projection job with a built-in sampler runs
    /// [`compute_projections_in_parallel`](crate::compute_projections_in_parallel), which makes one
    /// more model instance per further thread with the registry factory of the model. Its result
    /// equals the serial result, for both marker criteria, when the factory makes independent
    /// instances; see that function for the conditions. That function stays serial for a domain
    /// with a live evaluator or sampler input observer. A job with a custom sampler always runs the
    /// serial loop, because the sampler receives the job control and can cancel the job or use up
    /// its deadline between two pairs. Optimization, relabel, reusing
    /// ([`start_reusing`](Self::start_reusing)), and stored-data jobs stay serial. A running job
    /// keeps the count that it started with.
    pub fn set_workers(&mut self, workers: WorkerCount) {
        self.workers = workers;
    }
    /// Return the number of threads of a model projection job (see [`set_workers`](Self::set_workers)).
    pub fn workers(&self) -> WorkerCount {
        self.workers
    }
    /// Return whether a job still owns this worker, also a cancelled job whose model call has not returned.
    pub fn is_busy(&self) -> bool {
        self.active.is_some()
    }
    /// Return the kind of the active job, or `None` when idle.
    pub fn kind(&self) -> Option<JobKind> {
        self.active.as_ref().map(|x| x.kind)
    }
    /// Return the progress of the active job, or `None` when idle.
    ///
    /// # Errors
    ///
    /// As [`JobControl::progress`].
    pub fn progress(&self) -> Result<Option<JobProgress>> {
        self.active
            .as_ref()
            .map(|x| x.control.progress())
            .transpose()
    }
    /// Request cancellation of the active job. The call does not wait, and a running model call continues.
    pub fn cancel(&self) {
        if let Some(job) = &self.active {
            job.control.cancel();
        }
    }
    /// Start a projection or optimization job on a snapshot of `domain` with a new model instance from
    /// `registry`.
    ///
    /// The worker thread builds the model; a panic there becomes an error of the job. A model projection job with
    /// a built-in sampler uses the thread count of [`set_workers`](Self::set_workers). A stored projection job is
    /// planned by the worker, so the calling thread does no pass over the stored rows; its errors have the same
    /// text.
    ///
    /// # Errors
    ///
    /// [`XRayError::Worker`] while a job owns the worker; `InvalidInput` for [`JobKind::Relabel`], an invalid
    /// configuration, or a model projection request that [`XRayConfig::plan_workload`](crate::XRayConfig::plan_workload)
    /// refuses; and the errors of the input snapshot.
    pub fn start(
        &mut self,
        kind: JobKind,
        domain: &XRayDomain,
        registry: &EvaluatorRegistry,
        seed: u64,
    ) -> Result<()> {
        if kind == JobKind::Relabel {
            return Err(XRayError::InvalidInput(
                "a relabel needs retained projections; use start_relabel".into(),
            ));
        }
        self.start_job(kind, domain, registry, seed, false, None)
    }

    /// Start a model projection job that copies the pairs of `previous` whose sampling box did
    /// not change, and draws and evaluates the other pairs (see
    /// [`compute_projections_reusing`](crate::compute_projections_reusing)).
    ///
    /// Inputs: the domain, the registry, the retained model projections of this domain, and the
    /// seed of the new draws. [`XRayConfig::reuse_unchanged_projections`](crate::XRayConfig::reuse_unchanged_projections)
    /// declares that the model responses do not depend on the box bounds. The calling thread checks the edit with
    /// [`reusable_pairs`](crate::reusable_pairs) first, so an inadmissible edit fails here, and no job starts. The
    /// job runs serially, for every worker count. The worker also runs the record checks of
    /// [`XRaySession::commit_projections`](crate::XRaySession::commit_projections) on the result.
    /// `previous` is a cheap copy: its arrays are shared.
    ///
    /// # Errors
    ///
    /// The errors of [`reusable_pairs`](crate::reusable_pairs) and of [`start`](Self::start).
    pub fn start_reusing(
        &mut self,
        domain: &XRayDomain,
        registry: &EvaluatorRegistry,
        previous: ProjectionResult,
        seed: u64,
    ) -> Result<()> {
        crate::reusable_pairs(domain, &previous)?;
        self.start_job(
            JobKind::Projections,
            domain,
            registry,
            seed,
            true,
            Some(RetainedWork::Reuse(Box::new(previous))),
        )
    }

    /// Start a relabel of `previous` for the current inputs of a snapshot of `domain` (see
    /// [`relabel_projections`](crate::relabel_projections)). The job calls neither the sampler nor the model.
    ///
    /// The worker also runs the record checks of
    /// [`XRaySession::commit_projections`](crate::XRaySession::commit_projections) on the result, and returns a
    /// failed check as its error. An inadmissible edit fails in the worker with the error of
    /// [`relabel_scope`](crate::relabel_scope). `previous` is a cheap copy: its arrays are shared.
    ///
    /// # Errors
    ///
    /// The start errors of [`start`](Self::start).
    pub fn start_relabel(
        &mut self,
        domain: &XRayDomain,
        registry: &EvaluatorRegistry,
        previous: ProjectionResult,
        scope: RelabelScope,
        seed: u64,
    ) -> Result<()> {
        self.start_job(
            JobKind::Relabel,
            domain,
            registry,
            seed,
            true,
            Some(RetainedWork::Relabel(Box::new(previous), scope)),
        )
    }

    /// Start a job as `start` does. A projection job also runs `check_projection_record` on its
    /// result in the worker thread, and returns a failed check as its error. Commit such a result
    /// with `XRaySession::commit_checked_projections`, which then only checks staleness.
    /// The window uses this form, so its thread does not validate the samples of a result.
    #[cfg(feature = "gui")]
    pub(crate) fn start_with_checked_records(
        &mut self,
        kind: JobKind,
        domain: &XRayDomain,
        registry: &EvaluatorRegistry,
        seed: u64,
    ) -> Result<()> {
        self.start_job(kind, domain, registry, seed, true, None)
    }

    /// Start a job; `checked_records` selects the record check of a projection result in the worker.
    /// `retained` holds the retained projections of a relabel job or of a reusing projection job.
    fn start_job(
        &mut self,
        kind: JobKind,
        domain: &XRayDomain,
        registry: &EvaluatorRegistry,
        seed: u64,
        checked_records: bool,
        retained: Option<RetainedWork>,
    ) -> Result<()> {
        if self.is_busy() {
            return Err(XRayError::Worker(
                "a previous calculation still owns the worker".into(),
            ));
        }
        domain.config().validate()?;
        if kind == JobKind::Projections && domain.config().sample_data.is_none() {
            domain.config().plan_workload()?;
        }
        let control = JobControl::new(domain.config().limits.maximum_wall_time_seconds)?;
        let domain = registry.snapshot_for_job(domain)?;
        control.check()?;
        let registry = registry.clone();
        let worker_control = control.clone();
        let workers = self.workers;
        let (sender, receiver) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("designopt-xray".into())
            .spawn(move || {
                // A checked projection result passes `check_projection_record` before it is returned.
                let projections = |result: Result<ProjectionResult>| {
                    let result = result?;
                    if checked_records {
                        crate::session::check_projection_record(&result)?;
                    }
                    Ok(JobResult::Projections(Box::new(result)))
                };
                let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    match &retained {
                        Some(RetainedWork::Relabel(previous, scope)) => {
                            return projections(relabel_projections(
                                &domain,
                                previous,
                                *scope,
                                seed,
                                &worker_control,
                            ));
                        }
                        Some(RetainedWork::Reuse(previous)) => {
                            // A copied pair calls no collaborator, so the job stays serial.
                            let mut evaluator = registry.create_for_domain(&domain)?;
                            let result = if domain.config().projection_sampling.is_builtin() {
                                compute_projections_reusing(
                                    &domain,
                                    evaluator.as_mut(),
                                    &mut BuiltinProjectionSampler,
                                    previous,
                                    seed,
                                    &worker_control,
                                )
                            } else {
                                let mut sampler = registry.samplers.create_for_domain(&domain)?;
                                compute_projections_reusing(
                                    &domain,
                                    evaluator.as_mut(),
                                    sampler.as_mut(),
                                    previous,
                                    seed,
                                    &worker_control,
                                )
                            };
                            return projections(result);
                        }
                        None => {}
                    }
                    if domain.config().sample_data.is_some() {
                        return match kind {
                            JobKind::Projections | JobKind::Relabel => projections(
                                crate::compute_stored_projections(&domain, seed, &worker_control),
                            ),
                            JobKind::Optimization => {
                                crate::compute_stored_trim(&domain, seed, &worker_control)
                                    .map(|result| JobResult::StoredTrim(Box::new(result)))
                            }
                        };
                    }
                    let mut evaluator = registry.create_for_domain(&domain)?;
                    match kind {
                        JobKind::Projections | JobKind::Relabel
                            if domain.config().projection_sampling.is_builtin() =>
                        {
                            // With one worker, this is `compute_projections`. Each further worker
                            // gets its own instance from the registry factory.
                            let more_evaluators = || registry.create_for_domain(&domain);
                            projections(compute_projections_in_parallel(
                                &domain,
                                evaluator.as_mut(),
                                &more_evaluators,
                                seed,
                                &worker_control,
                                workers,
                            ))
                        }
                        JobKind::Projections | JobKind::Relabel => {
                            // A custom sampler can cancel the job or use up its deadline between
                            // two pairs, so it stays in the serial loop for every worker count.
                            let mut sampler = registry.samplers.create_for_domain(&domain)?;
                            projections(compute_projections_with_sampler(
                                &domain,
                                evaluator.as_mut(),
                                sampler.as_mut(),
                                seed,
                                &worker_control,
                            ))
                        }
                        JobKind::Optimization => {
                            compute_optimization(&domain, evaluator.as_mut(), seed, &worker_control)
                                .map(|result| JobResult::Optimization(Box::new(result)))
                        }
                    }
                }))
                .unwrap_or_else(|_| {
                    Err(XRayError::Worker(
                        "registered evaluator or calculation panicked".into(),
                    ))
                });
                let _ = sender.send(answer);
                // Return the final snapshot through join, independently of the calculation result.
                // The caller's later polling delay must not increase completion elapsed time.
                worker_control.progress()
            })
            .map_err(|e| XRayError::Worker(e.to_string()))?;
        self.active = Some(ActiveJob {
            receiver,
            handle,
            control,
            kind,
            checked_records,
        });
        Ok(())
    }
    /// Read a completed result as `poll` does, with whether the worker checked a projection record.
    /// `true` means that the job was started with `start_with_checked_records`.
    #[cfg(feature = "gui")]
    pub(crate) fn poll_with_checked_records(&mut self) -> Option<(Result<JobResult>, bool)> {
        let checked_records = self.active.as_ref()?.checked_records;
        self.poll().map(|result| (result, checked_records))
    }
    /// Return the result of a finished job without waiting, or `None` when idle or unfinished.
    ///
    /// A cancellation request turns any finished result into [`XRayError::Cancelled`]. The deadline is checked
    /// when the job completes, not when the caller reads the result. A model call that never returns keeps the
    /// worker busy without end.
    pub fn poll(&mut self) -> Option<Result<JobResult>> {
        self.poll_completion().map(|completion| completion.result)
    }
    /// Return the result and the final progress of a finished job without waiting, or `None` when idle or
    /// unfinished.
    ///
    /// The result is that of [`poll`](Self::poll). The progress is independent of the result, and its elapsed
    /// time excludes the polling delay of the caller. A panic of the model or the calculation gives a
    /// [`XRayError::Worker`] result and keeps the progress; a panic after the calculation gives
    /// [`XRayError::Worker`] for both. The worker is free after this call returns `Some`.
    pub fn poll_completion(&mut self) -> Option<JobCompletion> {
        let active = self.active.as_ref()?;
        if !active.handle.is_finished() {
            return None;
        }
        let result = match active.receiver.try_recv() {
            Ok(value) => value,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(XRayError::Worker(
                "worker disconnected before returning a result".into(),
            )),
        };
        let job = self.active.take().expect("active job was just inspected");
        let result = if job.control.cancellation_requested() {
            Err(XRayError::Cancelled)
        } else {
            result
        };
        Some(match job.handle.join() {
            Ok(progress) => JobCompletion { result, progress },
            Err(_) => JobCompletion {
                result: Err(XRayError::Worker("worker panicked before shutdown".into())),
                progress: Err(XRayError::Worker(
                    "final progress unavailable because worker panicked before shutdown".into(),
                )),
            },
        })
    }
}

impl Drop for XRayWorker {
    /// Request cancellation without waiting. A running model call continues to its end.
    fn drop(&mut self) {
        self.cancel();
    }
}
